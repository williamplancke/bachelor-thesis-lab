import json
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch

from Architecture.Classifier import architecture_config, build_model
from Architecture.Tokenizers.WordTokenizer import Tokenizer as WordTokenizer
from Architecture.Tokenizers.BytePairTokenizer import SubwordBPETokenizer
from Training.evaluation import evaluate_dataset
from Training.data import encode_dataset
from Training.device import require_cuda
from Training.load import load_run
from Training.runs import run_name, staged_run
from Experiments.provenance import capture, digest, runtime_identity, sha256
from Training.checkpoints import (
    CheckpointStore, TrainingPaused, data_hash, tokenizer_config, restore_tokenizer, restore_rng,
)


def main(df_train, df_val, params, run_dir=None, label_col_name="label", checkpoint=None,
         checkpoint_dir=None, checkpoint_every=10000, pause_requested=None, on_checkpoint=None):
    """Train, fine-tune from a parent, or resume a saved in-run training state.

    `checkpoint` is a warm-start parent: preserve model/tokenizer/labels, initially
    reset SGD. `checkpoint_dir` is separate recovery state: automatically restore
    model, optimizer, RNG, cursor, and history if latest.pt exists. It never resets
    a partially completed run's update budget.
    Optional max_updates overrides epochs with an exact optimizer-step budget;
    the last shuffled pass may be partial. Saved epochs counts passes started.
    Validate after each pass and save history.json; no early stopping or automatic
    best-checkpoint selection is applied. model.pt always contains final weights.
    """
    if df_train.empty:
        raise ValueError("The training dataset must not be empty.")

    max_updates = params.get("max_updates")
    if max_updates is not None and (
        not isinstance(max_updates, int) or isinstance(max_updates, bool) or max_updates < 1
    ):
        raise ValueError("max_updates must be a positive integer.")
    training_epochs = (max_updates + len(df_train) - 1) // len(df_train) if max_updates is not None else params["epochs"]

    device = require_cuda(params.get("device"))
    loaded = None
    if checkpoint is not None:
        loaded = load_run(checkpoint, device=device)
        # Never reinterpret a checkpoint using a newly fitted vocabulary or model.
        saved_settings = ("sequence_length", "architecture", "architecture_params",
                          "embedding_dim", "tokenizer_instance", "tokenizer_params")
        params = {**params, **{key: loaded.config[key] for key in saved_settings
                             if key in loaded.config},
                  "parent_checkpoint": str(Path(checkpoint).resolve())}

    if type(checkpoint_every) is not int or checkpoint_every < 1:
        raise ValueError("checkpoint_every must be a positive integer.")
    if pause_requested is not None and checkpoint_dir is None:
        raise ValueError("A checkpoint_dir is required for safe in-run pausing.")

    # Use the hyperparameters supplied by the caller.
    torch.manual_seed(params["seed"])
    sequence_length = params["sequence_length"]
    architecture, model_params = architecture_config(params)
    learning_rate = params["learning_rate"]

    # Derive class IDs from this dataset rather than hard-coding its labels.
    labels = loaded.labels if loaded else sorted(df_train[label_col_name].unique().tolist())
    label_to_id = {label: index for index, label in enumerate(labels)}

    # Reject existing destinations now, but don't create a folder until saving.
    if run_dir is not None:
        run_dir = Path(run_dir)
        if run_dir.exists():
            raise FileExistsError(f"Run already exists: {run_dir}")

    # 2. Build the vocabulary before creating the embedding layer.
    print("Creating tokenizer")
    tokenizer_params = params.get("tokenizer_params", {})
    tokenizer = loaded.tokenizer if loaded else get_tokenizer(params.get("tokenizer_instance", "word"), tokenizer_params)
    budget = max_updates if max_updates is not None else len(df_train) * training_epochs
    execution = params.get("reproducibility")
    store = saved = None
    if checkpoint_dir is not None:
        execution = execution or capture()
        parent_hashes = ({name: sha256(Path(checkpoint) / name) for name in ("config.json", "model.pt", "tokenizer.json")}
                         if checkpoint is not None else None)
        binding_data = {
            "seed": params["seed"], "sequence_length": sequence_length, "architecture": architecture,
            "model_params": model_params, "learning_rate": learning_rate, "budget": budget,
            "tokenizer": "subword-bpe" if isinstance(tokenizer, SubwordBPETokenizer) else "word",
            "tokenizer_params": tokenizer_params, "labels": labels, "label_column": label_col_name,
            "train_sha256": data_hash(df_train, label_col_name), "validation_sha256": data_hash(df_val, label_col_name),
            "parent_hashes": parent_hashes, "condition_id": params.get("condition_id"),
            "phase": params.get("experiment_phase", "development"), "protocol": params.get("protocol_sha256"),
            "runtime": runtime_identity(execution),
        }
        store = CheckpointStore(checkpoint_dir, digest(binding_data), on_checkpoint, identity=binding_data)
        saved = store.load(len(df_train), budget)
        if saved is not None:
            if saved["progress"]["epoch"] > training_epochs:
                raise ValueError("Training checkpoint is beyond the configured epoch budget.")
            if saved["labels"] != labels:
                raise ValueError("Training checkpoint labels differ from the original mapping.")
            tokenizer = restore_tokenizer(saved["tokenizer"])
    for text in ([] if loaded or saved else df_train["text"]):
        words = tokenizer.prepare_input(text)
        if isinstance(tokenizer, SubwordBPETokenizer):
            # BPE needs corpus-wide pair counts before it can encode text.
            tokenizer.words_to_characters(words)
        else:
            # Collect word counts; fit() then selects the final vocabulary.
            tokenizer.encode(words)
    print("Building vocabulary")
    if loaded is None and saved is None:
        tokenizer.fit()
        tokenizer.freeze_vocabulary()
    padding_id = tokenizer.obtain_token("<PAD>")
    # Encode both splits once, before model creation or any optimization steps.
    # Validation uses the frozen training vocabulary and training label mapping.
    train_dataset = encode_dataset(
        df_train, tokenizer, label_to_id, sequence_length, padding_id, label_col_name, device=device,
    )
    validation_dataset = encode_dataset(
        df_val, tokenizer, label_to_id, sequence_length, padding_id, label_col_name, device=device,
    )
    print("Tokenizer ready")
    # 3. Create the model, loss function, and optimizer.
    classifier = loaded.model if loaded else build_model(
        architecture,
        vocabulary_size=len(tokenizer.vocabulary),
        number_of_classes=len(label_to_id),
        padding_id=padding_id,
        architecture_params=model_params,
    )
    for parameter in classifier.parameters():
        parameter.requires_grad_(True)
    loss_function = torch.nn.CrossEntropyLoss()
    classifier.to(device)
    optimizer = torch.optim.SGD(classifier.parameters(), lr=learning_rate)
    if saved is not None:
        current_state = classifier.state_dict()
        if any(current_state[key].dtype != value.dtype for key, value in saved["model"].items()):
            raise ValueError("Training checkpoint tensor dtype differs from the current model.")
        classifier.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        # Restore AFTER model construction, tokenizer restoration, and re-encoding.
        restore_rng(saved["rng"])
        print(f"Resuming {store.path} at update {saved['progress']['training_updates']}")

    # 4. Make one training pass, updating the model after each sentence.
    print(f"Model is on {device}")
    classifier.train() # Enable training mode
    resumed_updates = saved["progress"]["training_updates"] if saved else 0
    progress = saved["progress"] if saved else {
        "epoch": 0, "position": 0, "order": None, "loss_sum": 0.0,
        "epoch_training_seconds": 0.0, "training_updates": 0, "history": [], "validation_metrics": None,
    }
    frozen_tokenizer = tokenizer_config(tokenizer) if store else None

    def save_progress():
        if store:
            return store.save(classifier, optimizer, frozen_tokenizer, labels, progress)

    def pause_if_requested():
        if pause_requested and pause_requested():
            path = save_progress()
            raise TrainingPaused(path, progress["training_updates"])

    if store and saved is None:
        save_progress()  # Preserve initialization too; never checkpoint inside optimizer.step().
    pause_if_requested()
    while progress["epoch"] < training_epochs:
        epoch = progress["epoch"]
        if progress["order"] is None:
            progress["order"] = pd.Series(range(len(train_dataset))).sample(
                frac=1, random_state=params["seed"] + epoch,
            ).tolist()
        segment_start = perf_counter()
        while progress["position"] < len(train_dataset) and progress["training_updates"] < budget:
            index = progress["order"][progress["position"]]
            input_ids, attention_mask, target = train_dataset[index]
            optimizer.zero_grad()
            logits = classifier(input_ids.unsqueeze(0), attention_mask.unsqueeze(0))
            loss = loss_function(logits, target.unsqueeze(0))
            loss.backward()
            optimizer.step()
            progress["loss_sum"] += loss.item()
            progress["training_updates"] += 1
            progress["position"] += 1
            requested = pause_requested and pause_requested()
            if store and (progress["training_updates"] % checkpoint_every == 0 or requested):
                progress["epoch_training_seconds"] += perf_counter() - segment_start
                path = save_progress()
                segment_start = perf_counter()
                if requested:
                    raise TrainingPaused(path, progress["training_updates"])
        progress["epoch_training_seconds"] += perf_counter() - segment_start
        epoch_updates = progress["position"]
        average_loss = progress["loss_sum"] / epoch_updates
        validation_start = perf_counter()
        validation_metrics = evaluate_dataset(classifier, validation_dataset, labels)
        progress["history"].append({
            "epoch": epoch + 1, "epoch_updates": epoch_updates,
            "training_updates": progress["training_updates"],
            "epoch_complete": epoch_updates == len(train_dataset),
            "training_loss": average_loss, "validation_loss": validation_metrics["loss"],
            "validation_accuracy": validation_metrics["accuracy"],
            "validation_macro_f1": validation_metrics["macro_f1"],
            "training_seconds": progress["epoch_training_seconds"],
            "validation_seconds": perf_counter() - validation_start,
        })
        progress.update(epoch=epoch + 1, position=0, order=None, loss_sum=0.0,
                        epoch_training_seconds=0.0, validation_metrics=validation_metrics)
        save_progress()  # Epoch boundary: histories/validation are not appended twice after resume.
        print(f"Epoch {epoch + 1}: train loss = {average_loss:.4f}, "
              f"val loss = {validation_metrics['loss']:.4f}, "
              f"val accuracy = {validation_metrics['accuracy']:.3f}, "
              f"val macro F1 = {validation_metrics['macro_f1']:.3f}")
        pause_if_requested()
    training_updates = progress["training_updates"]
    history = progress["history"]
    validation_metrics = progress["validation_metrics"]
    classifier.eval()
    # Zero-epoch checkpoint checks still need final validation metrics.
    if validation_metrics is None:
        validation_metrics = evaluate_dataset(classifier, validation_dataset, labels)
    # metrics.json always describes the FINAL weights, not the best history row.
    print("Confusion matrix (rows = actual, columns = predicted):")
    print(pd.DataFrame(validation_metrics["confusion_matrix"], index=labels, columns=labels))
    print(f"Validation accuracy: {validation_metrics['accuracy']:.3f}")
    print(f"Validation macro F1: {validation_metrics['macro_f1']:.3f}")
    print(pd.DataFrame.from_dict(validation_metrics["per_class"], orient="index"))
    # 5. Save everything needed to recreate the trained classifier.
    config = {
        **params,
        "run_format_version": 1,
        "experiment_phase": params.get("experiment_phase", "development"),
        "reproducibility": execution or capture(),
        "architecture": architecture,
        "architecture_params": model_params,
        "embedding_dim": model_params["embedding_dim"],
        "total_parameters": sum(parameter.numel() for parameter in classifier.parameters()),
        "trainable_parameters": sum(
            parameter.numel() for parameter in classifier.parameters() if parameter.requires_grad
        ),
        "labels": labels,
        "tokenizer_instance": "subword-bpe" if isinstance(tokenizer, SubwordBPETokenizer) else "word",
        "tokenizer_params": tokenizer_params,
        "vocabulary_size": len(tokenizer.vocabulary),
        "number_of_classes": len(label_to_id),
        "padding_id": padding_id,
        "label_to_id": label_to_id,
        "optimizer": "SGD",
        "training_examples": len(df_train),
        "epochs": training_epochs,
        "completed_epochs": training_updates // len(df_train),
        "training_updates": training_updates,
        "batch_size": 1,
        "device": str(device),
        "history_file": "history.json",
        "validation_frequency": "after every full or partial epoch",
        "checkpoint_interval_updates": checkpoint_every if store else None,
        "resumed_from_updates": resumed_updates,
    }
    if run_dir is None:
        project_root = Path(__file__).resolve().parent.parent
        run_dir = project_root / "Runs" / run_name(config)
    # A failed/interrupted save never exposes a partially written run.
    with staged_run(run_dir) as staging_dir:
        with (staging_dir / "metrics.json").open("w", encoding="utf-8") as file:
            json.dump(validation_metrics, file, ensure_ascii=False, indent=2)
        with (staging_dir / "history.json").open("w", encoding="utf-8") as file:
            json.dump(history, file, ensure_ascii=False, indent=2)
        torch.save(classifier.state_dict(), staging_dir / "model.pt")
        tokenizer.save(staging_dir / "tokenizer.json")
        with (staging_dir / "config.json").open("w", encoding="utf-8") as file:
            json.dump(config, file, ensure_ascii=False, indent=2)

    if store:
        store.clear()
    print(f"Saved run to {run_dir}")
    return run_dir

def get_tokenizer(variation, params=None):
    """Create a fresh supported tokenizer from its name or class."""
    params = {} if params is None else params
    tokenizers = {"word": WordTokenizer, "subword-bpe": SubwordBPETokenizer}
    if isinstance(variation, str):
        name = variation.strip().lower()
        if name not in tokenizers:
            raise ValueError(f"Unknown tokenizer: {variation!r}. Choose 'word' or 'subword-bpe'.")
        return tokenizers[name](**params)
    if variation is WordTokenizer or variation is SubwordBPETokenizer:
        return variation(**params)
    raise ValueError("Pass a supported tokenizer name or class, not an instance.")
if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    df_train = pd.read_csv(project_root / "Data" / "train_intents.csv")
    df_val = pd.read_csv(project_root / "Data" / "val_intents.csv")
    params = {
        "seed": 42,
        "sequence_length": 20,
        "embedding_dim": 64,
        "learning_rate": 0.01,
        "epochs": 20,
    }
    main(df_train, df_val, params)

