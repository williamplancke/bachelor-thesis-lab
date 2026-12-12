"""Read-only pilot summaries: python -m Experiments.pilot --help."""
import argparse
import json
from pathlib import Path

import pandas as pd


def vocabulary_summary(report):
    """One row per dataset/condition/tokenizer/vocabulary, independent of classifier."""
    rows = []
    for condition in report["conditions"]:
        if condition["version"] not in ("real", "fake"):
            continue
        source = "real_train" if condition["version"] == "real" else "synthetic"
        splits = condition.get("splits", {})
        if source not in splits or "validation" not in splits:
            continue
        training, validation = splits[source], splits["validation"]
        rows.append({
            "dataset": condition["dataset"], "version": condition["version"],
            "tokenizer": condition["tokenizer"],
            "vocabulary_limit": condition.get("tokenizer_params", {}).get("vocabulary_limit"),
            "vocabulary_size": condition["vocabulary_size"],
            "training_unknown_pct": 100 * training["unknown_token_rate"],
            "validation_unknown_pct": 100 * validation["unknown_token_rate"],
            "training_max_tokens": training["max_tokens"],
            "validation_max_tokens": validation["max_tokens"],
            "sequence_length": condition["sequence_length"],
            "overlength_rows": training["overlength_rows"] + validation["overlength_rows"],
        })
    if not rows:
        raise ValueError("Report contains no initial real/fake token diagnostics.")
    return pd.DataFrame(rows).drop_duplicates().sort_values(
        ["dataset", "version", "tokenizer", "vocabulary_limit"], ignore_index=True,
    )


def training_summary(run_paths):
    """Summarize explicit saved runs; best history scores do not imply best weights saved."""
    rows = []
    for run_path in run_paths:
        run_path = Path(run_path)
        config = json.loads((run_path / "config.json").read_text(encoding="utf-8"))
        metrics = json.loads((run_path / "metrics.json").read_text(encoding="utf-8"))
        history_path = run_path / config.get("history_file", "history.json")
        history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.is_file() else []
        best = max(history, key=lambda row: row["validation_macro_f1"]) if history else None
        last = history[-1] if history else {}
        rows.append({
            "run": str(run_path), "dataset": config.get("dataset"), "version": config.get("version"),
            "classifier": config.get("architecture"), "tokenizer": config.get("tokenizer_instance"),
            "seed": config["seed"], "vocabulary_limit": config.get("tokenizer_params", {}).get("vocabulary_limit"),
            "vocabulary_size": config["vocabulary_size"], "epochs": config["epochs"],
            "training_updates": config["training_updates"],
            "best_epoch_by_macro_f1": best["epoch"] if best else None,
            "best_validation_macro_f1": best["validation_macro_f1"] if best else None,
            "final_validation_accuracy": metrics["accuracy"],
            "final_validation_macro_f1": metrics["macro_f1"],
            "final_training_loss": last.get("training_loss"), "final_validation_loss": metrics.get("loss"),
            "training_seconds": sum(row["training_seconds"] for row in history) if history else None,
            "validation_seconds": sum(row["validation_seconds"] for row in history) if history else None,
        })
    if not rows:
        raise ValueError("Supply at least one saved run directory.")
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    audit = subparsers.add_parser("preflight", help="Summarize vocabulary diagnostics from a JSON preflight report")
    audit.add_argument("report", type=Path)
    audit.add_argument("--output", type=Path, help="Optional CSV destination")
    runs = subparsers.add_parser("runs", help="Summarize convergence from saved run directories")
    runs.add_argument("paths", nargs="+", type=Path)
    runs.add_argument("--output", type=Path, help="Optional CSV destination")
    args = parser.parse_args(argv)
    if args.command == "preflight":
        report = json.loads(args.report.read_text(encoding="utf-8"))
        print(f"Preflight status: {report['status']}; errors: {len(report['errors'])}; warnings: {len(report['warnings'])}")
        frame = vocabulary_summary(report)
    else:
        frame = training_summary(args.paths)
    print(frame.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(args.output, index=False)
        print(f"Saved summary to {args.output}")
    return frame


if __name__ == "__main__":
    main()
