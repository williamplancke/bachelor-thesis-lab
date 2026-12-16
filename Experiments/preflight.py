"""Read-only matrix readiness checks. Never load test data or train a model."""
from datetime import datetime, timezone
import hashlib
import json
from math import isfinite
from numbers import Real
from pathlib import Path
import warnings

import pandas as pd
import pyarrow.parquet as pq
import torch

from Architecture.Classifier import architecture_config
from Architecture.Tokenizers.BytePairTokenizer import SubwordBPETokenizer
from Experiments.common import PARAMS, PROJECT_ROOT, validate_synthetic_data
from Experiments.Synthetic_data_finetuned import replay_mixture
from Training.train import get_tokenizer
from Experiments.provenance import generation_provenance


class PreflightError(ValueError):
    def __init__(self, report):
        self.report = report
        super().__init__("Preflight failed before training:\n- " + "\n- ".join(report["errors"]))


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def frame_sha256(frame):
    """Fingerprint effective text/labels and row order, excluding pandas indices."""
    payload = frame[["text", "intent"]].to_json(orient="split", index=False, force_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def real_source_paths(dataset):
    directory = PROJECT_ROOT / "Data" / dataset
    paths = [directory / "train-00000-of-00001.parquet"]
    if dataset != "AG-News":
        paths.append(directory / "validation-00000-of-00001.parquet")
    # AG-News's holdout is derived from train using these settings, not test.
    settings = PROJECT_ROOT / "Scripts" / "DataGeneration" / dataset / "settings.py"
    if settings.is_file():
        paths.append(settings)
    return paths


def verify_inputs(dataset_report):
    """Reject source changes between preflight and each condition's execution."""
    for path, expected in dataset_report["files"].items():
        if not Path(path).is_file() or file_sha256(path) != expected:
            raise ValueError(f"Input changed after preflight: {path}. Run preflight again.")


def source_class_names(paths):
    """Check imported ClassLabel mappings, when Parquet metadata supplies them."""
    names = None
    for path in paths:
        if Path(path).suffix != ".parquet":
            continue
        metadata = pq.read_schema(path).metadata or {}
        if b"huggingface" not in metadata:
            continue
        features = json.loads(metadata[b"huggingface"])["info"]["features"]
        mapping = features.get("intent", features.get("label", {})).get("names")
        if mapping is not None:
            if names is not None and mapping != names:
                raise ValueError("Imported train/validation class-name mappings disagree.")
            names = mapping
    return names


def verify_frame(frame, name, params):
    expected = params.get("input_fingerprints", {}).get("frames", {}).get(name)
    if expected is not None and frame_sha256(frame) != expected:
        raise ValueError(f"{name} rows changed after preflight. Run preflight again.")


def normalized(frame):
    return frame["text"].str.casefold().str.split().str.join(" ")


def integer(value, name, minimum=1):
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")


def positive(value, name):
    if not isinstance(value, Real) or isinstance(value, bool) or not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite.")


def validate_params(params):
    """Validate settings without constructing a model or allocating CUDA memory."""
    integer(params["seed"], "seed", 0)
    if params["seed"] >= 2**32:
        raise ValueError("seed must be less than 2**32 (pandas shuffle limit).")
    integer(params["epochs"], "epochs")
    integer(params["sequence_length"], "sequence_length")
    positive(params["learning_rate"], "learning_rate")
    if params.get("max_updates") is not None:
        integer(params["max_updates"], "max_updates")
    if torch.device(params.get("device") or "cuda").type != "cuda":
        raise ValueError("CUDA is required; CPU devices are not supported.")
    integer(params.get("batch_size", 1), "batch_size")
    if params.get("batch_size", 1) != 1 or params.get("optimizer", "SGD") != "SGD":
        raise ValueError("The trainer currently supports only batch_size=1 and optimizer=SGD.")
    architecture, model_params = architecture_config(params)
    allowed = {"embedding_dim"}
    if architecture == "transformer-encoder":
        allowed |= {"number_of_heads", "number_of_layers", "feedforward_dim", "dropout", "max_sequence_length"}
    if set(model_params) - allowed:
        raise ValueError(f"Unsupported {architecture} parameters: {sorted(set(model_params) - allowed)}")
    integer(model_params["embedding_dim"], "embedding_dim")
    if architecture == "transformer-encoder":
        for key in ("number_of_heads", "number_of_layers", "feedforward_dim", "max_sequence_length"):
            integer(model_params[key], key)
        if model_params["embedding_dim"] % model_params["number_of_heads"]:
            raise ValueError("embedding_dim must be divisible by number_of_heads.")
        if model_params["max_sequence_length"] < params["sequence_length"]:
            raise ValueError("max_sequence_length must accommodate the configured padded sequence_length.")
        dropout = model_params["dropout"]
        if not isinstance(dropout, Real) or isinstance(dropout, bool) or not isfinite(dropout) or not 0 <= dropout <= 1:
            raise ValueError("dropout must be finite and between zero and one.")
    options = params.get("tokenizer_params", {})
    if not isinstance(options, dict):
        raise ValueError("tokenizer_params must be an object.")
    allowed_options = {"vocabulary_limit"}
    if params["tokenizer_instance"] == "subword-bpe":
        allowed_options.add("lowercase")
    if set(options) - allowed_options:
        raise ValueError(f"Unsupported tokenizer parameters: {sorted(set(options) - allowed_options)}")
    limit = options.get("vocabulary_limit", 300 if params["tokenizer_instance"] == "subword-bpe" else -1)
    if not isinstance(limit, int) or isinstance(limit, bool) or limit == 1:
        raise ValueError("vocabulary_limit must be an integer accommodating two special tokens.")
    if params["tokenizer_instance"] == "subword-bpe" and limit < 2:
        raise ValueError("BPE vocabulary_limit must be >= 2.")
    if "lowercase" in options and not isinstance(options["lowercase"], bool):
        raise ValueError("lowercase must be boolean.")
    get_tokenizer(params["tokenizer_instance"], options)


def inspect_frame(frame):
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("Dataset must be a nonempty DataFrame.")
    if frame.columns.duplicated().any() or not {"text", "intent"}.issubset(frame.columns):
        raise ValueError("Dataset needs unambiguous text and intent columns.")
    if "label" in frame.columns:
        raise ValueError("Dataset contains both label and intent columns; choose one label column.")
    if frame[["text", "intent"]].isna().any().any():
        raise ValueError("Dataset contains missing text or labels.")
    if not frame["text"].map(lambda text: isinstance(text, str) and bool(text.strip())).all():
        raise ValueError("Text must contain nonempty strings.")
    if (not pd.api.types.is_integer_dtype(frame["intent"].dtype)
            or pd.api.types.is_bool_dtype(frame["intent"].dtype) or (frame["intent"] < 0).any()):
        raise ValueError("Labels must be nonnegative integer class IDs.")
    keys = normalized(frame)
    return {
        "rows": len(frame), "sha256": frame_sha256(frame),
        "class_counts": {str(label): int(count) for label, count in frame["intent"].value_counts().sort_index().items()},
        "duplicate_text_rows": int(keys.duplicated().sum()),
        "conflicting_label_texts": int(frame.groupby(keys)["intent"].nunique().gt(1).sum()),
    }


def fit_tokenizer(params, frame):
    tokenizer = get_tokenizer(params["tokenizer_instance"], params.get("tokenizer_params", {}))
    for text in frame["text"]:
        words = tokenizer.prepare_input(text)
        if isinstance(tokenizer, SubwordBPETokenizer):
            tokenizer.words_to_characters(words)
        else:
            tokenizer.encode(words)
    tokenizer.fit()
    tokenizer.freeze_vocabulary()
    return tokenizer


def measure_tokens(tokenizer, frame, units):
    """Cache word encodings; BPE encoding is independent for each prepared word."""
    lengths = []
    total = unknown = 0
    unknown_id = tokenizer.obtain_token("<UNK>")
    for text in frame["text"]:
        length = 0
        for word in tokenizer.prepare_input(text):
            if word not in units:
                ids = tokenizer.encode([word])
                units[word] = (len(ids), ids.count(unknown_id))
            count, missing = units[word]
            length += count
            unknown += missing
        total += length
        lengths.append(length)
    return {
        "lengths": lengths, "rows": len(frame), "max_tokens": max(lengths),
        "total_tokens": total, "unknown_tokens": unknown,
        "unknown_token_rate": unknown / total if total else 0.0,
    }


def check_matrix(specs, config, *, load_data, paths_for, read_synthetic, continuation_settings):
    """Return a JSON-safe audit, or raise with the failed report attached."""
    report = {
        "format_version": 1, "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "checking", "matrix_sha256": None,
        "datasets": {}, "conditions": [], "warnings": [], "errors": [],
    }
    # Invalid numeric values are reported by validation below, not JSON hashing.
    try:
        report["matrix_sha256"] = hashlib.sha256(
            json.dumps({"specs": specs, "config": config}, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
    except (ValueError, TypeError):
        report["errors"].append("Configuration must be JSON-serializable with finite numeric values.")
    if not isinstance(config.get("finetuning", {}), dict):
        report["errors"].append("finetuning must be an object.")
    else:
        unknown = set(config.get("finetuning", {})) - {"epochs", "learning_rate_factor", "supplement_fraction", "max_updates"}
        if unknown:
            report["errors"].append(f"Unknown finetuning settings: {sorted(unknown)}")
    supported = set(PARAMS) | {"device", "max_updates", "architecture_params", "classifier_params", "optimizer", "batch_size"}
    for section in ("defaults", "hyperparameters"):
        if not isinstance(config.get(section, {}), dict):
            report["errors"].append(f"{section} must be an object.")
        else:
            unknown = set(config.get(section, {})) - supported
            if unknown:
                report["errors"].append(f"Unknown {section} settings (would be ignored by training): {sorted(unknown)}")
    data = config.get("data", {})
    if not isinstance(data, dict):
        report["errors"].append("data must be an object.")
    else:
        for dataset, paths in data.items():
            if (dataset not in ("CLINC150", "AG-News", "SST-2") or not isinstance(paths, dict)
                    or set(paths) - {"synthetic", "supplement"}
                    or any(not isinstance(path, str) or not path.strip() for path in paths.values())):
                report["errors"].append(f"Invalid data paths for {dataset}.")
    options = config.get("preflight", {})
    if not isinstance(options, dict):
        report["errors"].append("preflight must be an object.")
        report["status"] = "failed"
        raise PreflightError(report)
    overlap_policy = options.get("overlap_policy", "error")
    real_overlap_policy = options.get("real_overlap_policy", overlap_policy)
    duplicates_policy = options.get("real_duplicates_policy", "warn")
    threshold = options.get("unknown_token_warning_threshold", 0.2)
    if set(options) - {"overlap_policy", "real_overlap_policy", "real_duplicates_policy", "unknown_token_warning_threshold"}:
        report["errors"].append("Unknown preflight option(s).")
    if any(policy not in ("error", "warn") for policy in (overlap_policy, real_overlap_policy, duplicates_policy)):
        report["errors"].append("Overlap and real-duplicate policies must be 'error' or 'warn'.")
    if not isinstance(threshold, Real) or isinstance(threshold, bool) or not isfinite(threshold) or not 0 <= threshold <= 1:
        report["errors"].append("unknown_token_warning_threshold must be between zero and one.")
    if report["errors"]:
        report["status"] = "failed"
        raise PreflightError(report)
    report["policies"] = {"overlap_policy": overlap_policy, "real_overlap_policy": real_overlap_policy,
                          "real_duplicates_policy": duplicates_policy,
                          "unknown_token_warning_threshold": threshold}

    def issue(message, policy="error"):
        target = report["errors" if policy == "error" else "warnings"]
        if message not in target:
            target.append(message)

    # Check every required path before reading any data.
    required = set()
    for spec in specs:
        required.update(real_source_paths(spec["dataset"]))
        paths = paths_for(config, spec["dataset"])
        if spec["version"] != "real":
            required.add(paths["synthetic"])
        if spec["version"] == "fake-finetuned":
            required.add(paths["supplement"])
    missing = sorted(str(path) for path in required if not Path(path).is_file())
    if missing:
        report["status"] = "failed"
        report["errors"] = [f"Missing input: {path}" for path in missing]
        error = FileNotFoundError("Generate/configure these inputs before training:\n" + "\n".join(missing))
        error.report = report
        raise error

    valid_specs = []
    for index, spec in enumerate(specs, 1):
        try:
            validate_params(spec)
            valid_specs.append((index, spec))
        except (ValueError, TypeError, KeyError) as error:
            issue(f"Condition {index}: {error}")

    for dataset in dict.fromkeys(spec["dataset"] for spec in specs):
        selected = [(index, spec) for index, spec in valid_specs if spec["dataset"] == dataset]
        if not selected:
            continue
        print(f"Preflight: auditing {dataset}", flush=True)
        frames = {}
        dataset_report = {"files": {}, "frames": {}, "overlaps": {}}
        report["datasets"][dataset] = dataset_report
        try:
            frames["real_train"], frames["validation"] = load_data(dataset)
            paths = paths_for(config, dataset)
            source_paths = real_source_paths(dataset)
            if any(spec["version"] != "real" for _, spec in selected):
                frames["synthetic"] = read_synthetic(paths["synthetic"])
                source_paths.append(paths["synthetic"])
            if any(spec["version"] == "fake-finetuned" for _, spec in selected):
                frames["supplement"] = read_synthetic(paths["supplement"])
                source_paths.append(paths["supplement"])
            dataset_report["generation_provenance"] = {}
            for role in ("synthetic", "supplement"):
                if role in frames:
                    info = generation_provenance(paths[role])
                    dataset_report["generation_provenance"][role] = info
                    if info["available"]:
                        source_paths.append(Path(info["path"]))
                        status = info["metadata"].get("status")
                        if status is not None and status not in ("completed", "completed_unreviewed"):
                            raise ValueError(f"{role} generation is not complete (status={status}).")
                        expected_hash = info["metadata"].get("data_sha256")
                        if expected_hash is not None and file_sha256(paths[role]) != expected_hash:
                            raise ValueError(f"{role} data does not match its completed generation manifest.")
            dataset_report["files"] = {str(Path(path).resolve()): file_sha256(path) for path in source_paths}
            for name, frame in frames.items():
                try:
                    stats = inspect_frame(frame)
                    dataset_report["frames"][name] = stats
                    if stats["duplicate_text_rows"]:
                        policy = duplicates_policy if name in ("real_train", "validation") else "error"
                        issue(f"{dataset}/{name}: {stats['duplicate_text_rows']} duplicate text rows "
                              f"({stats['conflicting_label_texts']} texts have conflicting labels).", policy)
                except ValueError as error:
                    issue(f"{dataset}/{name}: {error}")
            if len(dataset_report["frames"]) != len(frames):
                continue
            train_labels = set(frames["real_train"]["intent"])
            names = source_class_names(real_source_paths(dataset))
            dataset_report["class_names"] = names
            if names is not None and train_labels != set(range(len(names))):
                raise ValueError("Real training class IDs do not match the imported ClassLabel mapping.")
            validation_labels = set(frames["validation"]["intent"])
            if validation_labels - train_labels:
                raise ValueError("Validation contains class IDs absent from real training data.")
            if train_labels - validation_labels:
                issue(f"{dataset}: validation has no examples for some training classes.", "warn")
            if "synthetic" in frames:
                validate_synthetic_data(frames["synthetic"], frames["real_train"])
            if "supplement" in frames:
                # Validate full supplement before initial training; no source files are altered.
                replay_mixture(frames["synthetic"], frames["supplement"],
                               fraction=config.get("finetuning", {}).get("supplement_fraction", 0.2))
            comparisons = [(name, "validation") for name in frames if name != "validation"]
            comparisons += [(name, "real_train") for name in ("synthetic", "supplement") if name in frames]
            for first, second in comparisons:
                overlap = len(set(normalized(frames[first])) & set(normalized(frames[second])))
                dataset_report["overlaps"][f"{first}/{second}"] = overlap
                if overlap:
                    policy = overlap_policy if second == "validation" else "error"
                    if (first, second) == ("real_train", "validation"):
                        policy = real_overlap_policy
                    issue(f"{dataset}/{first}/{second}: {overlap} normalized overlapping texts; source data is unchanged.", policy)
        except (ValueError, TypeError, KeyError, OSError) as error:
            issue(f"{dataset}: {error}")
            continue

        tokenizers = {}
        for index, spec in selected:
            condition = {"index": index, "dataset": dataset, "version": spec["version"],
                         "tokenizer": spec["tokenizer_instance"], "architecture": spec["architecture"],
                         "sequence_length": spec["sequence_length"], "tokenizer_params": spec.get("tokenizer_params", {}),
                         "parameters": dict(spec)}
            report["conditions"].append(condition)
            try:
                source = "real_train" if spec["version"] == "real" else "synthetic"
                training_count = len(frames[source])
                initial_updates = spec.get("max_updates") or spec["epochs"] * training_count
                condition["initial_updates"] = initial_updates
                max_passes = (initial_updates + training_count - 1) // training_count
                if spec["version"] in ("fake-finetuned", "fake-replay-control"):
                    settings = continuation_settings(spec, config.get("finetuning", {}), training_count)
                    positive(settings["learning_rate"], "continuation learning_rate")
                    condition["continuation"] = settings
                    count = settings["continuation_budget_reference_examples"] if spec["version"] == "fake-finetuned" else training_count
                    max_passes = max(max_passes, (settings["max_updates"] + count - 1) // count)
                if spec["seed"] + max_passes - 1 >= 2**32:
                    raise ValueError("seed + epoch exceeds the pandas shuffle limit.")
                key = (source, spec["tokenizer_instance"], json.dumps(spec.get("tokenizer_params", {}), sort_keys=True))
                if key not in tokenizers:
                    tokenizer = fit_tokenizer(spec, frames[source])
                    # Training word symbols already have exactly the learned merges applied.
                    units = {word: (len(symbols), 0) for word, symbols in tokenizer.word_symbols.items()} if isinstance(tokenizer, SubwordBPETokenizer) else {}
                    tokenizers[key] = (tokenizer, units, {})
                tokenizer, units, measurements = tokenizers[key]
                condition["vocabulary_size"] = len(tokenizer.vocabulary)
                condition["splits"] = {}
                names = [source, "validation"]
                if spec["version"] == "fake-finetuned":
                    names.append("supplement")
                for name in names:
                    if name not in measurements:
                        measurements[name] = measure_tokens(tokenizer, frames[name], units)
                    stats = measurements[name]
                    summary = {k: v for k, v in stats.items() if k != "lengths"}
                    summary["overlength_rows"] = sum(length > spec["sequence_length"] for length in stats["lengths"])
                    condition["splits"][name] = summary
                    context = f"{dataset}/{source}/{spec['tokenizer_instance']}/{key[2]}/{name}"
                    if summary["overlength_rows"]:
                        issue(f"Condition {index} {context}: {summary['overlength_rows']} rows exceed sequence_length="
                              f"{spec['sequence_length']} (max={stats['max_tokens']}); no truncation is performed.")
                    if stats["unknown_token_rate"] > threshold:
                        issue(f"{context}: unknown-token rate {stats['unknown_token_rate']:.2%} exceeds {threshold:.2%}.", "warn")
            except (ValueError, TypeError, KeyError, OSError) as error:
                issue(f"Condition {index} ({dataset}/{spec['version']}): {error}")
    report["status"] = "failed" if report["errors"] else "passed"
    for message in report["warnings"]:
        warnings.warn(message, UserWarning)
    if report["errors"]:
        raise PreflightError(report)
    return report
