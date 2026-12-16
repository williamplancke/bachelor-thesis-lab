"""Configuration-driven experiment matrix: python -m Experiments.run --dry-run."""
import argparse
from copy import deepcopy
from datetime import datetime
from itertools import product
import json
from math import isfinite
from pathlib import Path
import warnings

import pandas as pd

from Experiments.common import (
    PARAMS, PROJECT_ROOT, load_training_data, validate_synthetic_data,
)
from Experiments.Synthetic_data_finetuned import replay_mixture, supplement_sample_count
from Experiments.preflight import check_matrix, file_sha256, frame_sha256, verify_inputs, verify_frame
from Training.train import main as train
from Training.device import require_cuda
from Experiments.batch import PersistentBatch, plan_conditions, base_settings
from Experiments.provenance import capture
from Training.checkpoints import PauseControl, TrainingPaused

DATASETS = ("CLINC150", "AG-News", "SST-2")
VERSIONS = ("real", "fake", "fake-replay-control", "fake-finetuned")
TOKENIZERS = ("word", "subword-bpe")
CLASSIFIERS = ("mean-pooling", "transformer-encoder")
DEFAULT_CONFIG = Path(__file__).parent / "configs" / "matrix.json"


def _named_options(options, supported, field, *, allow_shared=False):
    """Normalize a mapping or a list of named parameter objects."""
    if isinstance(options, dict):
        if allow_shared and not any(name in supported or isinstance(value, dict) for name, value in options.items()):
            return dict.fromkeys(supported, options)
        entries = [options]
    else:
        entries = options if isinstance(options, list) else [options]
    by_name = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError(f"{field} must contain names mapped to parameter objects.")
        for name, params in entry.items():
            if name not in supported or not isinstance(params, dict):
                raise ValueError(f"Invalid {field} entry for {name!r}: expected a supported name and a parameter object.")
            if name in by_name:
                raise ValueError(f"Duplicate {field} entry for {name!r}.")
            by_name[name] = params
    return by_name


def _classifier_options(options, field, *, sweep=False):
    by_classifier = _named_options(options, CLASSIFIERS, field)
    for classifier, settings in by_classifier.items():
        allowed = {"embedding_dim", "sequence_length"}
        if classifier == "transformer-encoder":
            allowed.add("number_of_heads")
        unknown = set(settings) - allowed
        if unknown:
            raise ValueError(f"Unsupported {field} settings for {classifier}: {sorted(unknown)}")
        if sweep and any(not isinstance(values, list) or not values for values in settings.values()):
            raise ValueError(f"Each {field} setting for {classifier} must have a nonempty list of values.")
    return by_classifier


def _apply_classifier_options(params, settings):
    settings = deepcopy(settings)
    if "number_of_heads" in settings:
        params["architecture_params"] = {
            **params.get("architecture_params", {}), "number_of_heads": settings.pop("number_of_heads"),
        }
    params.update(settings)


def expand_matrix(config):
    """Cartesian product of axes and hyperparameters (nested params are atomic)."""
    axes = []
    for key, supported in (("datasets", DATASETS), ("versions", VERSIONS),
                           ("tokenizers", TOKENIZERS), ("classifiers", CLASSIFIERS)):
        values = config.get(key, list(supported))
        if not isinstance(values, list) or not values or any(v not in supported for v in values):
            raise ValueError(f"{key} must be a nonempty list drawn from {supported}.")
        axes.append(values)
    grid = dict(config.get("hyperparameters", {}))
    classifier_grids = _classifier_options(grid.pop("classifier_params", {}), "hyperparameters.classifier_params", sweep=True)
    reserved = {"dataset", "version", "architecture", "tokenizer_instance", "experiment"}
    if reserved.intersection(grid):
        raise ValueError("Use matrix axes, not hyperparameters, for dataset/version/classifier/tokenizer.")
    if any(not isinstance(values, list) or not values for values in grid.values()):
        raise ValueError("Each hyperparameter must have a nonempty list of values.")
    defaults = dict(config.get("defaults", {}))
    tokenizer_defaults = _named_options(defaults.pop("tokenizer_params", PARAMS["tokenizer_params"]),
                                        TOKENIZERS, "defaults.tokenizer_params", allow_shared=True)
    classifier_defaults = _classifier_options(defaults.pop("classifier_params", {}), "defaults.classifier_params")
    specs = []
    for dataset, version, tokenizer, classifier in product(*axes):
        classifier_grid = classifier_grids.get(classifier, {})
        shared_grid = {key: values for key, values in grid.items() if key not in classifier_grid}
        split = len(shared_grid)
        for values in product(*shared_grid.values(), *classifier_grid.values()):
            params = deepcopy(PARAMS)
            params.update(deepcopy(defaults))
            if tokenizer in tokenizer_defaults:
                params["tokenizer_params"] = deepcopy(tokenizer_defaults[tokenizer])
            _apply_classifier_options(params, classifier_defaults.get(classifier, {}))
            params.update(deepcopy(dict(zip(shared_grid, values[:split]))))
            _apply_classifier_options(params, dict(zip(classifier_grid, values[split:])))
            params.update(dataset=dataset, version=version,
                          tokenizer_instance=tokenizer, architecture=classifier,
                          experiment=f"{dataset}_{version}")
            specs.append(params)
    return specs


def data_paths(config, dataset):
    """Paths in configuration are relative to the project root, not the shell."""
    directory = PROJECT_ROOT / "Data" / dataset
    overrides = config.get("data", {}).get(dataset, {})
    synthetic = directory / "synthetic_train_with_definition" / "data.parquet"
    legacy = directory / "synthetic_train_with_definition.parquet"
    if not synthetic.exists() and legacy.is_file():
        synthetic = legacy
    return {
        "synthetic": PROJECT_ROOT / overrides.get("synthetic", str(synthetic)),
        "supplement": PROJECT_ROOT / overrides.get(
            "supplement", str(directory / ("finetuning_candidates_v6" if dataset == "CLINC150" else "finetuning_supplement_v1") / "data.parquet")),
    }


def read_synthetic(path):
    frame = pd.read_parquet(path)
    if "label" in frame.columns and "intent" not in frame.columns:
        frame = frame.rename(columns={"label": "intent"})
    return frame


def continuation_settings(params, tuning, original_count):
    """Use the treatment's epoch budget for BOTH branches unless steps are explicit."""
    factor = tuning.get("learning_rate_factor", 0.1)
    epochs = tuning.get("epochs", 3)
    if not isinstance(factor, (int, float)) or isinstance(factor, bool) or not isfinite(factor) or factor <= 0:
        raise ValueError("Fine-tuning learning_rate_factor must be positive and finite.")
    if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs < 1:
        raise ValueError("Fine-tuning epochs must be a positive integer.")
    reference_size = original_count + supplement_sample_count(
        original_count, tuning.get("supplement_fraction", 0.2),
    )
    updates = tuning.get("max_updates", epochs * reference_size)
    if not isinstance(updates, int) or isinstance(updates, bool) or updates < 1:
        raise ValueError("Fine-tuning max_updates must be a positive integer.")
    return {
        "learning_rate": params["learning_rate"] * factor,
        "max_updates": updates, "optimizer_reset": True,
        "continuation_budget_reference_examples": reference_size,
        "continuation_budget_reference_epochs": epochs,
    }


def run_experiment(params, config, initial_runs=None, executor=None):
    """One condition; reuse initial checkpoints within this matrix invocation.

    Control and treatment independently reload the same immutable checkpoint.
    The optional cache is process-local; a persistent executor additionally
    verifies/reuses stage publications across invocations of the same batch.
    """
    params = deepcopy(params)
    params.setdefault("base_settings", base_settings(params))
    train_call = executor or train
    real, validation = load_training_data(params["dataset"])
    verify_frame(real, "real_train", params)
    verify_frame(validation, "validation", params)
    params["validation_frame_sha256"] = frame_sha256(validation)
    paths = data_paths(config, params["dataset"])
    if params["version"] == "real":
        params["training_frame_sha256"] = frame_sha256(real)
        return train_call(real, validation, params, label_col_name="intent")
    original = read_synthetic(paths["synthetic"])
    verify_frame(original, "synthetic", params)
    validate_synthetic_data(original, real)
    params["training_data"] = str(paths["synthetic"])
    params["training_frame_sha256"] = frame_sha256(original)
    tuning = config.get("finetuning", {})
    continuation = {}
    training_frame = original
    info = {}
    if params["version"] != "fake":
        continuation = continuation_settings(params, tuning, len(original))
        if params["version"] == "fake-finetuned":
            supplement = read_synthetic(paths["supplement"])
            verify_frame(supplement, "supplement", params)
            training_frame, info = replay_mixture(
                original, supplement,
                fraction=tuning.get("supplement_fraction", 0.2), seed=params["seed"],
            )
            info["supplement_data"] = str(paths["supplement"])
            warnings.warn("Supplement labels are generator-assigned; mechanical checks do not ensure semantic correctness.")
        else:
            info = {"replay_examples_per_epoch": len(original),
                    "supplement_examples_per_epoch": 0, "actual_supplement_fraction": 0.0}

    initial_params = {
        **params, "version": "fake", "experiment": f"{params['dataset']}_fake",
        "training_stage": "initial",
    }
    key = json.dumps(initial_params, sort_keys=True)
    initial_runs = {} if initial_runs is None else initial_runs
    if key not in initial_runs:
        initial_runs[key] = train_call(original, validation, initial_params, label_col_name="intent")
    initial = initial_runs[key]
    if params["version"] == "fake":
        return initial
    return train_call(training_frame, validation, {
        **params, **continuation, **info,
        "training_frame_sha256": frame_sha256(training_frame),
        "training_stage": "replay_control" if params["version"] == "fake-replay-control" else "full_finetuning",
    }, label_col_name="intent", checkpoint=initial)


def preflight(specs, config):
    """Audit all selected conditions before any model initialization/optimization."""
    return check_matrix(specs, config, load_data=load_training_data,
                        paths_for=data_paths, read_synthetic=read_synthetic,
                        continuation_settings=continuation_settings)


def save_preflight_report(report, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"Preflight {report['status']}: {path}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS)
    parser.add_argument("--versions", nargs="+", choices=VERSIONS)
    parser.add_argument("--tokenizers", nargs="+", choices=TOKENIZERS)
    parser.add_argument("--classifiers", nargs="+", choices=CLASSIFIERS)
    parser.add_argument("--dry-run", action="store_true", help="Print combinations without reading data or training")
    parser.add_argument("--preflight-only", action="store_true", help="Audit selected inputs/tokenizers without training")
    parser.add_argument("--preflight-report", type=Path, help="JSON audit destination (default: Runs/preflight/<timestamp>.json)")
    parser.add_argument("--batch-dir", type=Path, help="Persistent batch directory; reuse it to skip verified completed stages")
    parser.add_argument("--protocol", type=Path, help="Frozen protocol directory; required for a final experiment")
    parser.add_argument("--checkpoint-every", type=int, default=10000, help="Save in-run state every N updates (default: 10000), and each epoch")
    parser.add_argument("--request-pause", choices=("update", "run"), help="Write a safe pause request for --batch-dir, without starting training")
    parser.add_argument("--resume", action="store_true", help="Acknowledge/clear a pause request after acquiring the batch lock")
    args = parser.parse_args(argv)
    if args.checkpoint_every < 1:
        parser.error("--checkpoint-every must be positive")
    if (args.request_pause or args.resume) and args.batch_dir is None:
        parser.error("--request-pause/--resume require an explicit --batch-dir")
    if args.request_pause:
        if args.resume:
            parser.error("--request-pause and --resume are mutually exclusive")
        pause = PauseControl(args.batch_dir)
        pause.request(args.request_pause)
        print(f"Pause request written to {pause.path}; the worker will stop at the next safe {'update' if args.request_pause == 'update' else 'run'} boundary.")
        return {"status": "pause_requested", "mode": args.request_pause}
    if args.batch_dir and not args.resume and PauseControl(args.batch_dir).mode():
        print("Batch has a pause request. Repeat the command with --resume to continue.")
        return {"status": "paused", "batch_dir": str(args.batch_dir)}
    config = json.loads(args.config.read_text(encoding="utf-8"))
    for key in ("datasets", "versions", "tokenizers", "classifiers"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    specs = expand_matrix(config)
    print(f"{len(specs)} conditions (synthetic conditions share initial checkpoints within this run)")
    if args.dry_run:
        for index, spec in enumerate(specs, 1):
            print(f"{index}: {json.dumps(spec, sort_keys=True)}")
        return specs
    # Fail before reading datasets or starting any selected condition.
    for spec in specs:
        require_cuda(spec.get("device"))
    report_path = (args.preflight_report or PROJECT_ROOT / "Runs" / "preflight" /
                   f"{datetime.now():%Y%m%d_%H%M%S_%f}.json").resolve()
    try:
        audit = preflight(specs, config)
    except (ValueError, FileNotFoundError) as error:
        if hasattr(error, "report"):
            save_preflight_report(error.report, report_path)
        raise
    save_preflight_report(audit, report_path)
    if args.preflight_only:
        return audit
    report_hash = file_sha256(report_path)
    provenance = capture()
    metadata = {"experiment_phase": "development", "reproducibility": provenance}
    if args.protocol:
        from Experiments.protocol import authorize_batch
        metadata.update(authorize_batch(args.protocol, config, audit, provenance))
    plan = plan_conditions(specs, config, audit, metadata, continuation_settings)
    batch_dir = args.batch_dir or PROJECT_ROOT / "Runs" / "batches" / report_path.stem
    results = []
    initial_runs = {}
    try:
        with PersistentBatch(batch_dir, plan, config, audit, provenance, train,
                             checkpoint_every=args.checkpoint_every, resume=args.resume) as batch, batch.pause.signals():
            for index, spec in enumerate(specs, 1):
                print(f"\nExperiment {index}/{len(specs)}: {spec['experiment']} / "
                      f"{spec['tokenizer_instance']} / {spec['architecture']}", flush=True)
                inputs = audit["datasets"][spec["dataset"]]
                verify_inputs(inputs)
                params = {
                    **spec, **metadata, "generation_provenance": inputs.get("generation_provenance", {}),
                    "preflight_report": str(report_path), "preflight_report_sha256": report_hash,
                    "input_fingerprints": {"files": inputs["files"], "frames": {
                        name: stats["sha256"] for name, stats in inputs["frames"].items()
                    }},
                }
                results.append(run_experiment(params, config, initial_runs, batch.execute))
    except TrainingPaused as paused:
        print(f"{paused}\nResume with the same config/protocol/--batch-dir and --resume.", flush=True)
        return {"status": "paused", "batch_dir": str(batch_dir), "checkpoint": paused.checkpoint,
                "training_updates": paused.updates}
    return results


if __name__ == "__main__":
    main()
