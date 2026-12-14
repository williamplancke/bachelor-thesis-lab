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
from Experiments.provenance import capture


def main(df_train, df_val, params, run_dir=None, label_col_name="label", checkpoint=None):
    """Train or fully fine-tune a saved checkpoint with a fresh SGD optimizer.

    Checkpoint mode preserves the model, frozen tokenizer, and original labels.
    Only optimization/experiment settings come from params in that mode.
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
    for text in ([] if loaded else df_train["text"]):
        words = tokenizer.prepare_input(text)
        if isinstance(tokenizer, SubwordBPETokenizer):
            # BPE needs corpus-wide pair counts before it can encode text.
            tokenizer.words_to_characters(words)
        else:
            # Collect word counts; fit() then selects the final vocabulary.
            tokenizer.encode(words)
    print("Building vocabulary")
    if loaded is None:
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
    optimizer = torch.optim.SGD(classifier.parameters(), lr=learning_rate)

    # 4. Make one training pass, updating the model after each sentence.
    classifier.to(device)
    print(f"Model is on {device}")
    classifier.train() # Enable training mode
    training_updates = 0
    history = []
    validation_metrics = None
    for epoch in range(training_epochs):
        epoch_start = perf_counter()
        total_loss = 0.0
        epoch_updates = 0
        # Sample row positions with the same pandas shuffle as the old pipeline.
        shuffled_indices = pd.Series(range(len(train_dataset))).sample(
            frac=1,
            random_state=params["seed"] + epoch,
        )
        for index in shuffled_indices:
            input_ids, attention_mask, target = train_dataset[index]
            # Add the batch dimension: [1, sequence_length] and [1].
            optimizer.zero_grad()  # Clear gradients from the previous sentence.
            logits = classifier(input_ids.unsqueeze(0), attention_mask.unsqueeze(0))
            loss = loss_function(logits, target.unsqueeze(0))
            loss.backward()       # Calculate gradients; weights are unchanged yet.
            optimizer.step()      # Update the embedding and classifier weights.
            total_loss += loss.item() # Extract tensor content as 1 scaler value
            training_updates += 1
            epoch_updates += 1
            if max_updates is not None and training_updates >= max_updates:
                break
        average_loss = total_loss / epoch_updates
        training_seconds = perf_counter() - epoch_start
        validation_start = perf_counter()
        validation_metrics = evaluate_dataset(classifier, validation_dataset, labels)
        history.append({
            "epoch": epoch + 1, "epoch_updates": epoch_updates,
            "training_updates": training_updates,
            "epoch_complete": epoch_updates == len(train_dataset),
            "training_loss": average_loss, "validation_loss": validation_metrics["loss"],
            "validation_accuracy": validation_metrics["accuracy"],
            "validation_macro_f1": validation_metrics["macro_f1"],
            "training_seconds": training_seconds,
            "validation_seconds": perf_counter() - validation_start,
        })
        print(f"Epoch {epoch + 1}: train loss = {average_loss:.4f}, "
              f"val loss = {validation_metrics['loss']:.4f}, "
              f"val accuracy = {validation_metrics['accuracy']:.3f}, "
              f"val macro F1 = {validation_metrics['macro_f1']:.3f}")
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
        "reproducibility": params.get("reproducibility") or capture(),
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

