"""Freeze an explicitly approved protocol/grid before the final experiment."""
import argparse
import json
from pathlib import Path

import pandas as pd

from Experiments.common import PROJECT_ROOT
from Experiments.provenance import atomic_json, archive_sources, capture, digest, now, sha256, source_hashes, runtime_identity
from Training.runs import staged_run
from Experiments.preflight import source_class_names


def load_frozen(directory, check_code=True):
    directory = Path(directory).resolve()
    snapshot = json.loads((directory / "protocol.json").read_text(encoding="utf-8"))
    if snapshot.get("status") != "frozen" or snapshot.get("seal") != digest({k: v for k, v in snapshot.items() if k != "seal"}):
        raise ValueError("Invalid or modified frozen protocol.")
    for name, expected in snapshot["archive_hashes"].items():
        if sha256(directory / name) != expected:
            raise ValueError(f"Protocol archive changed: {name}")
    if check_code and source_hashes() != snapshot["provenance"]["source_files"]:
        raise ValueError("Code/config files changed after protocol freeze; restore the archived source before final execution.")
    return snapshot


def frame_hashes(audit):
    return {dataset: {name: stats["sha256"] for name, stats in data["frames"].items()}
            for dataset, data in audit["datasets"].items()}


def authorize_batch(directory, config, audit, provenance):
    frozen = load_frozen(directory)
    if digest(config) != digest(frozen["matrix"]):
        raise ValueError("Final matrix differs from the frozen matrix (including filters).")
    if frame_hashes(audit) != frame_hashes(frozen["preflight"]):
        raise ValueError("Effective datasets changed since protocol freeze.")
    if runtime_identity(provenance) != runtime_identity(frozen["provenance"]):
        raise ValueError("Execution environment changed since protocol freeze.")
    if {d: x["files"] for d, x in audit["datasets"].items()} != {d: x["files"] for d, x in frozen["preflight"]["datasets"].items()}:
        raise ValueError("Input files changed since protocol freeze.")
    return {"experiment_phase": "final", "protocol_sha256": frozen["seal"],
            "protocol_directory": str(Path(directory).resolve())}


def validate_design(protocol, config, specs):
    from Experiments.batch import base_settings

    if protocol.get("primary_metric") != "macro_f1" or protocol.get("checkpoint_rule") != "final":
        raise ValueError("This workflow implements primary macro_f1 and final-weight checkpoint selection.")
    if protocol.get("selection_rule") != "joint_real_fake_mean_macro_f1" or protocol.get("tie_break") != "canonical_settings_ascending":
        raise ValueError("Unsupported selection/tie-break rule.")
    seeds = protocol["seeds"]
    if len(seeds) < 3 or len(set(seeds)) != len(seeds) or any(type(seed) is not int or seed < 0 for seed in seeds):
        raise ValueError("Declare at least three distinct nonnegative training seeds.")
    if set(protocol["versions"]) != {"real", "fake", "fake-replay-control", "fake-finetuned"}:
        raise ValueError("Final protocol must include both baselines and both matched continuation branches.")
    if {spec["dataset"] for spec in specs} != set(protocol["datasets"]):
        raise ValueError("Protocol dataset scope differs from matrix.")
    groups = {}
    for spec in specs:
        group = (spec["dataset"], spec["architecture"], spec["tokenizer_instance"])
        candidates = groups.setdefault(group, {})
        key = digest(base_settings(spec))
        cell = candidates.setdefault((spec["version"], spec["seed"]), set())
        if key in cell:
            raise ValueError("Duplicate condition in final grid.")
        cell.add(key)
    expected = {(version, seed) for version in protocol["versions"] for seed in seeds}
    for group, cells in groups.items():
        if set(cells) != expected or any(values != next(iter(cells.values())) for values in cells.values()):
            raise ValueError(f"Incomplete/unmatched search grid or seeds for {group}.")


def freeze(config_path, protocol_path, output, approve=False):
    if not approve:
        raise ValueError("Review the protocol/grid, then explicitly pass --approve. No training or evaluation is launched.")
    from Experiments.run import expand_matrix, preflight
    from Training.device import require_cuda

    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    protocol = json.loads(Path(protocol_path).read_text(encoding="utf-8"))
    specs = expand_matrix(config)
    validate_design(protocol, config, specs)
    for spec in specs:
        require_cuda(spec.get("device"))
    audit = preflight(specs, config)  # Test text is NEVER used for training/preflight/model selection.
    evaluation = {}
    for dataset in protocol["datasets"]:
        spec = dict(protocol["evaluation"][dataset])
        path = (PROJECT_ROOT / spec["path"]).resolve()
        if spec["mode"] not in ("labeled", "submission"):
            raise ValueError("Test mode must be labeled or submission.")
        if not path.is_file():
            raise FileNotFoundError(path)
        if str(path) in audit["datasets"][dataset]["files"]:
            raise ValueError("Test source cannot be a training/validation input.")
        if spec["mode"] == "labeled":
            # Availability check only: never evaluate a model or inspect test text at freeze time.
            labels = pd.read_parquet(path, columns=[spec["label_column"]]).iloc[:, 0]
            if labels.empty or labels.isna().any() or not pd.api.types.is_integer_dtype(labels.dtype) or (labels < 0).any():
                raise ValueError(f"{dataset} has missing/hidden test labels. Use submission mode or declare a genuine labeled test source.")
        elif dataset != "SST-2":
            raise ValueError("Official TSV prediction export is currently implemented for SST-2 only.")
        names = source_class_names([path])
        expected_names = audit["datasets"][dataset].get("class_names")
        if names is not None and expected_names is not None and names != expected_names:
            raise ValueError(f"{dataset} test class-name mapping differs from training.")
        spec.update(path=str(path), sha256=sha256(path))
        if spec.get("provenance_file"):
            evidence = (PROJECT_ROOT / spec["provenance_file"]).resolve()
            metadata = json.loads(evidence.read_text(encoding="utf-8"))
            if metadata.get("output_sha256") != spec["sha256"]:
                raise ValueError(f"{dataset} scoring provenance does not match the labeled test artifact.")
            spec.update(provenance_file=str(evidence), provenance_sha256=sha256(evidence), provenance=metadata)
        evaluation[dataset] = spec
    provenance = capture()
    with staged_run(output) as directory:
        archive_sources(directory)
        snapshot = {"format_version": 1, "status": "frozen", "approved_at": now(),
                    "protocol": protocol, "matrix": config, "preflight": audit, "evaluation": evaluation,
                    "provenance": provenance, "archive_hashes": {
                        name: sha256(directory / name) for name in ("source.zip", "environment.lock.txt")}}
        snapshot["seal"] = digest(snapshot)
        atomic_json(directory / "protocol.json", snapshot)
    return snapshot


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=PROJECT_ROOT / "Experiments/configs/protocol.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--approve", action="store_true")
    args = parser.parse_args(argv)
    snapshot = freeze(args.config, args.protocol, args.output, args.approve)
    print(f"Frozen protocol {snapshot['seal']}: {args.output}. No training/test evaluation performed.")


if __name__ == "__main__":
    main()
