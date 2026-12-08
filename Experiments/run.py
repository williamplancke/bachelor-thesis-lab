"""Configuration-driven experiment matrix: python -m Experiments.run --dry-run."""
import argparse
from copy import deepcopy
from itertools import product
import json
from pathlib import Path
import warnings

import pandas as pd

from Experiments.common import (
    PARAMS, PROJECT_ROOT, load_training_data, validate_synthetic_data,
)
from Experiments.Synthetic_data_finetuned import replay_mixture
from Training.train import main as train

DATASETS = ("CLINC150", "AG-News", "SST-2")
VERSIONS = ("real", "fake", "fake-finetuned")
TOKENIZERS = ("word", "subword-bpe")
CLASSIFIERS = ("mean-pooling", "transformer-encoder")
DEFAULT_CONFIG = Path(__file__).parent / "configs" / "matrix.json"


def expand_matrix(config):
    """Cartesian product of axes and hyperparameters (nested params are atomic)."""
    axes = []
    for key, supported in (("datasets", DATASETS), ("versions", VERSIONS),
                           ("tokenizers", TOKENIZERS), ("classifiers", CLASSIFIERS)):
        values = config.get(key, list(supported))
        if not isinstance(values, list) or not values or any(v not in supported for v in values):
            raise ValueError(f"{key} must be a nonempty list drawn from {supported}.")
        axes.append(values)
    grid = config.get("hyperparameters", {})
    reserved = {"dataset", "version", "architecture", "tokenizer_instance", "experiment"}
    if reserved.intersection(grid):
        raise ValueError("Use matrix axes, not hyperparameters, for dataset/version/classifier/tokenizer.")
    if any(not isinstance(values, list) or not values for values in grid.values()):
        raise ValueError("Each hyperparameter must have a nonempty list of values.")
    specs = []
    for dataset, version, tokenizer, classifier in product(*axes):
        for values in product(*grid.values()):
            params = deepcopy(PARAMS)
            params.update(deepcopy(config.get("defaults", {})))
            params.update(deepcopy(dict(zip(grid, values))))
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
            "supplement", str(directory / "finetuning_candidates_v6" / "data.parquet")),
    }


def read_synthetic(path):
    frame = pd.read_parquet(path)
    if "label" in frame.columns and "intent" not in frame.columns:
        frame = frame.rename(columns={"label": "intent"})
    return frame


def run_experiment(params, config):
    """One condition; fine-tuning saves both stages and retains its parent link."""
    params = deepcopy(params)
    real, validation = load_training_data(params["dataset"])
    paths = data_paths(config, params["dataset"])
    if params["version"] == "real":
        return train(real, validation, params, label_col_name="intent")
    original = read_synthetic(paths["synthetic"])
    validate_synthetic_data(original, real)
    params["training_data"] = str(paths["synthetic"])
    if params["version"] == "fake":
        return train(original, validation, params, label_col_name="intent")

    tuning = config.get("finetuning", {})
    factor = tuning.get("learning_rate_factor", 0.1)
    epochs = tuning.get("epochs", 3)
    if not isinstance(factor, (int, float)) or factor <= 0:
        raise ValueError("Fine-tuning learning_rate_factor must be positive.")
    if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs < 1:
        raise ValueError("Fine-tuning epochs must be a positive integer.")
    mixture, info = replay_mixture(
        original, read_synthetic(paths["supplement"]),
        fraction=tuning.get("supplement_fraction", 0.2), seed=params["seed"],
    )
    warnings.warn("Supplement labels are generator-assigned; mechanical checks do not ensure semantic correctness.")
    initial = train(original, validation, {
        **params, "experiment": params["experiment"] + "_initial", "training_stage": "initial",
    }, label_col_name="intent")
    return train(mixture, validation, {
        **params, **info, "training_stage": "full_finetuning", "optimizer_reset": True,
        "supplement_data": str(paths["supplement"]),
        "learning_rate": params["learning_rate"] * factor, "epochs": epochs,
    }, label_col_name="intent", checkpoint=initial)


def preflight(specs, config):
    """Reject absent generated inputs before starting any expensive training."""
    required = set()
    for spec in specs:
        paths = data_paths(config, spec["dataset"])
        if spec["version"] != "real":
            required.add(paths["synthetic"])
        if spec["version"] == "fake-finetuned":
            required.add(paths["supplement"])
    missing = sorted(str(path) for path in required if not path.is_file())
    if missing:
        raise FileNotFoundError("Generate these inputs or configure data paths first:\n" + "\n".join(missing))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS)
    parser.add_argument("--versions", nargs="+", choices=VERSIONS)
    parser.add_argument("--tokenizers", nargs="+", choices=TOKENIZERS)
    parser.add_argument("--classifiers", nargs="+", choices=CLASSIFIERS)
    parser.add_argument("--dry-run", action="store_true", help="Print combinations without reading data or training")
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    for key in ("datasets", "versions", "tokenizers", "classifiers"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    specs = expand_matrix(config)
    print(f"{len(specs)} experiments (fine-tuned conditions each train two stages)")
    if args.dry_run:
        for index, spec in enumerate(specs, 1):
            print(f"{index}: {json.dumps(spec, sort_keys=True)}")
        return specs
    preflight(specs, config)
    results = []
    for index, spec in enumerate(specs, 1):
        print(f"\nExperiment {index}/{len(specs)}: {spec['experiment']} / "
              f"{spec['tokenizer_instance']} / {spec['architecture']}", flush=True)
        results.append(run_experiment(spec, config))
    return results


if __name__ == "__main__":
    main()
