"""Validation-only selection, then separate held-out evaluation of frozen models."""
import argparse
import json
from math import isfinite
from numbers import Real
from pathlib import Path
import shutil

import pandas as pd
import torch

from Experiments.preflight import frame_sha256, inspect_frame
from Experiments.protocol import load_frozen
from Experiments.provenance import atomic_json, digest, now, sha256
from Experiments.results import load_records
from Training.data import encode_dataset, prepare_input
from Training.device import require_cuda
from Training.evaluation import evaluate_dataset
from Training.load import load_run
from Training.runs import staged_run


def select_models(manifest_path, protocol_dir, output):
    frozen = load_frozen(protocol_dir)
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if digest(manifest["matrix"]) != digest(frozen["matrix"]):
        raise ValueError("Batch grid differs from the frozen selection grid.")
    records, _ = load_records([manifest_path], require_complete=True)
    if len(records) != len(manifest["conditions"]):
        raise ValueError("Every planned stage must belong to the completed final matrix.")
    if any(r["protocol_sha256"] != frozen["seal"] for r in records):
        raise ValueError("Run does not belong to this final protocol.")
    expected_seeds = set(frozen["protocol"]["seeds"])
    expected_versions = set(frozen["protocol"]["versions"])
    groups = {}
    for row in records:
        settings = row["settings"]
        group = (row["dataset"], settings["architecture"], settings["tokenizer_instance"])
        candidate = json.dumps(settings, sort_keys=True)
        groups.setdefault(group, {}).setdefault(candidate, []).append(row)
    selected, decisions, validation_candidates = [], [], []
    for group, candidates in sorted(groups.items()):
        ranked = []
        for candidate, rows in candidates.items():
            if {(r["version"], r["seed"]) for r in rows} != {(v, s) for v in expected_versions for s in expected_seeds}:
                raise ValueError("Selection candidate has missing conditions/seeds.")
            if len({r["validation_sha256"] for r in rows}) != 1:
                raise ValueError("Selection mixes different validation splits.")
            # Equal weight to both initial conditions and all seeds. Never use test/history maxima.
            scores = [r["metrics"]["macro_f1"] for r in rows if r["version"] in ("real", "fake")]
            selection_score = sum(scores) / len(scores)
            ranked.append((-selection_score, candidate, rows))
            validation_candidates.append({"dataset": group[0], "classifier": group[1], "tokenizer": group[2],
                                          "settings": json.loads(candidate), "mean_macro_f1": selection_score,
                                          "seed_scores": [{"version": r["version"], "seed": r["seed"],
                                                           "macro_f1": r["metrics"]["macro_f1"]}
                                                          for r in rows if r["version"] in ("real", "fake")]})
        score, candidate, rows = min(ranked, key=lambda x: (x[0], x[1]))
        decisions.append({"dataset": group[0], "classifier": group[1], "tokenizer": group[2],
                          "settings": json.loads(candidate), "validation_selection_macro_f1": -score})
        selected.extend({k: row[k] for k in ("condition_id", "run_dir", "artifacts", "dataset", "version", "seed")} for row in rows)
    payload = {"format_version": 1, "protocol_directory": str(Path(protocol_dir).resolve()),
               "protocol_sha256": frozen["seal"], "selection_rule": frozen["protocol"]["selection_rule"],
               "batch_manifest": str(Path(manifest_path).resolve()), "batch_manifest_sha256": sha256(manifest_path),
               "validation_candidates": validation_candidates,
               "decisions": decisions, "runs": sorted(selected, key=lambda row: row["condition_id"])}
    payload["selection_id"] = digest(payload)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, allow_nan=False)
    return payload


def load_selection(path):
    selection = json.loads(Path(path).read_text(encoding="utf-8"))
    if selection["selection_id"] != digest({k: v for k, v in selection.items() if k != "selection_id"}):
        raise ValueError("Selection file changed after validation-only selection.")
    frozen = load_frozen(selection["protocol_directory"])
    if frozen["seal"] != selection["protocol_sha256"]:
        raise ValueError("Selection protocol changed.")
    for row in selection["runs"]:
        for name, expected in row["artifacts"].items():
            if sha256(Path(row["run_dir"]) / name) != expected:
                raise ValueError("Selected model artifacts changed.")
    return selection, frozen


def prediction_export(loaded, frame, text_column, id_column, output):
    """Official SST-2 TSV format; no local score is calculated from hidden labels."""
    if set(loaded.labels) != {0, 1}:
        raise ValueError("SST-2 export requires original class IDs 0/1.")
    ids = frame[id_column]
    if ids.isna().any() or ids.duplicated().any() or not pd.api.types.is_integer_dtype(ids.dtype) or (ids < 0).any():
        raise ValueError("Submission indices must be unique nonmissing integers.")
    device = require_cuda(next(loaded.model.parameters()).device)
    predictions = []
    loaded.model.eval()
    with torch.no_grad():
        for text in frame[text_column]:
            tokens, mask = prepare_input(loaded.tokenizer, text, loaded.config["sequence_length"], loaded.config["padding_id"], device)
            index = loaded.model(tokens.unsqueeze(0), mask.unsqueeze(0)).argmax(dim=1).item()
            predictions.append(loaded.labels[index])
    pd.DataFrame({"index": ids.tolist(), "prediction": predictions}).to_csv(output, sep="\t", index=False)


def evaluate_selection(selection_path, dataset, output):
    require_cuda()
    selection, frozen = load_selection(selection_path)
    rows = [r for r in selection["runs"] if r["dataset"] == dataset]
    if not rows:
        raise ValueError("Dataset is absent from the validation-selected models.")
    spec = frozen["evaluation"][dataset]
    source = Path(spec["path"])
    if sha256(source) != spec["sha256"]:
        raise ValueError("Test source changed since protocol freeze.")
    if spec.get("provenance_file") and sha256(spec["provenance_file"]) != spec["provenance_sha256"]:
        raise ValueError("Test scoring provenance changed since protocol freeze.")
    if Path(output).exists():
        raise FileExistsError(output)
    protocol_dir = Path(selection["protocol_directory"])
    registry_path, lock = protocol_dir / "evaluations.json", protocol_dir / ".evaluation.lock"
    try:
        lock.open("x").close()
    except FileExistsError:
        raise RuntimeError(f"Evaluation is locked: {lock}. Inspect any interrupted process before removing a stale lock.")
    try:
        registry = json.loads(registry_path.read_text()) if registry_path.exists() else {}
        previous = registry.get(dataset)
        if previous and previous["selection_id"] != selection["selection_id"]:
            raise ValueError("Test access already bound to another selection. Retuning after test feedback is not allowed in this protocol.")
        if previous and previous["status"] == "completed":
            raise ValueError(f"Evaluation already completed: {previous['output']}. Reuse that report.")
        registry[dataset] = {"selection_id": selection["selection_id"], "status": "running", "output": str(Path(output).resolve())}
        atomic_json(registry_path, registry)
        try:
            frame = pd.read_parquet(source)
            text_column = spec["text_column"]
            if frame.empty or not frame[text_column].map(lambda text: isinstance(text, str) and bool(text.strip())).all():
                raise ValueError("Test text must be nonempty strings.")
            labeled = spec["mode"] == "labeled"
            if labeled:
                frame = frame[[text_column, spec["label_column"]]].rename(columns={text_column: "text", spec["label_column"]: "intent"})
                inspect_frame(frame)  # Reject -1/unknown hidden labels, not just missing values.
                frame_hash = frame_sha256(frame)
            else:
                if dataset != "SST-2":
                    raise ValueError("Submission mode is implemented only for SST-2.")
                frame_hash = None
            evaluation = {"format_version": 1, "created_at": now(), "dataset": dataset,
                          "mode": spec["mode"], "split": "test", "protocol_sha256": frozen["seal"],
                          "selection_id": selection["selection_id"], "test_source": str(source),
                          "test_sha256": sha256(source), "test_frame_sha256": frame_hash, "runs": []}
            with staged_run(output) as directory:
                for row in rows:
                    run_dir = Path(row["run_dir"])
                    config = json.loads((run_dir / "config.json").read_text())
                    if frame_hash is not None and frame_hash in (
                        config["validation_frame_sha256"], config["training_frame_sha256"]
                    ):
                        raise ValueError("Refusing to evaluate a training/validation frame as held-out test data.")
                    loaded = load_run(run_dir)
                    destination = directory / row["condition_id"]
                    destination.mkdir()
                    record = dict(row)
                    if labeled:
                        label_map = {label: index for index, label in enumerate(loaded.labels)}
                        if not frame["intent"].isin(loaded.labels).all():
                            raise ValueError("Test labels do not match saved original class IDs.")
                        encoded = encode_dataset(frame, loaded.tokenizer, label_map, loaded.config["sequence_length"],
                                                 loaded.config["padding_id"], "intent")
                        metrics = evaluate_dataset(loaded.model, encoded, loaded.labels)
                        path = destination / "test_metrics.json"
                        atomic_json(path, metrics)
                        record.update(metrics_file=str(path.relative_to(directory)), metrics_sha256=sha256(path))
                    else:
                        path = destination / "SST-2.tsv"
                        prediction_export(loaded, frame, text_column, spec["id_column"], path)
                        record.update(predictions_file=str(path.relative_to(directory)), predictions_sha256=sha256(path),
                                      score_status="external_benchmark_access_required")
                    evaluation["runs"].append(record)
                    del loaded
                atomic_json(directory / "evaluation.json", evaluation)
            registry[dataset]["status"] = "completed"
            atomic_json(registry_path, registry)
            return evaluation
        except BaseException as error:
            registry[dataset].update(status="failed", error=f"{type(error).__name__}: {error}")
            atomic_json(registry_path, registry)
            raise
    finally:
        lock.unlink(missing_ok=True)


def import_external_scores(evaluation_path, scores_path, output):
    """Import declared benchmark accuracies with evidence; never infer hidden labels."""
    evaluation_path, scores_path = Path(evaluation_path), Path(scores_path)
    exported = json.loads(evaluation_path.read_text(encoding="utf-8"))
    scores = json.loads(scores_path.read_text(encoding="utf-8"))
    if exported["mode"] != "submission":
        raise ValueError("External score import requires an existing submission export.")
    expected = {row["condition_id"] for row in exported["runs"]}
    supplied = {row["condition_id"]: row["accuracy"] for row in scores["scores"]}
    if set(supplied) != expected or len(supplied) != len(scores["scores"]):
        raise ValueError("External scores must cover every exported condition exactly once.")
    if any(not isinstance(value, Real) or isinstance(value, bool) or not isfinite(value) or not 0 <= value <= 1
           for value in supplied.values()):
        raise ValueError("External accuracy must be a finite proportion from zero to one.")
    evidence = (scores_path.parent / scores["evidence_file"]).resolve()
    if not evidence.is_file() or not scores.get("source"):
        raise ValueError("Supply an external report file and its benchmark/source description.")
    for row in exported["runs"]:
        prediction = evaluation_path.parent / row["predictions_file"]
        if sha256(prediction) != row["predictions_sha256"]:
            raise ValueError("Exported predictions changed.")
        for name, expected_hash in row["artifacts"].items():
            if sha256(Path(row["run_dir"]) / name) != expected_hash:
                raise ValueError("Exported model artifacts changed.")
    with staged_run(output) as directory:
        result = {**exported, "mode": "external_scores", "created_at": now(), "runs": [],
                  "external_source": scores["source"], "evidence_sha256": sha256(evidence),
                  "submission_manifest_sha256": sha256(evaluation_path)}
        shutil.copyfile(evidence, directory / "external_evidence.bin")
        atomic_json(directory / "external_scores.json", scores)
        result["external_scores_sha256"] = sha256(directory / "external_scores.json")
        for row in exported["runs"]:
            path = directory / row["condition_id"] / "test_metrics.json"
            atomic_json(path, {"accuracy": supplied[row["condition_id"]], "macro_f1": None,
                               "score_origin": "externally_reported_accuracy_manual_import"})
            result["runs"].append({**row, "metrics_file": str(path.relative_to(directory)),
                                   "metrics_sha256": sha256(path)})
        atomic_json(directory / "evaluation.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    select = commands.add_parser("select", help="Freeze hyperparameters using final-batch validation metrics only")
    select.add_argument("--batch", type=Path, required=True)
    select.add_argument("--protocol", type=Path, required=True)
    select.add_argument("--output", type=Path, required=True)
    evaluate = commands.add_parser("test", help="Evaluate selected models or export SST-2 benchmark predictions")
    evaluate.add_argument("--selection", type=Path, required=True)
    evaluate.add_argument("--dataset", choices=("CLINC150", "AG-News", "SST-2"), required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    external = commands.add_parser("import-scores", help="Import official benchmark accuracies with an evidence file")
    external.add_argument("--evaluation", type=Path, required=True)
    external.add_argument("--scores", type=Path, required=True)
    external.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "select":
        selected = select_models(args.batch, args.protocol, args.output)
        print(f"Selected {len(selected['runs'])} saved models without reading test data: {args.output}")
    else:
        result = (evaluate_selection(args.selection, args.dataset, args.output) if args.command == "test"
                  else import_external_scores(args.evaluation, args.scores, args.output))
        print(f"Saved {result['mode']} evaluation for {len(result['runs'])} models: {args.output}")


if __name__ == "__main__":
    main()
