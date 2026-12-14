"""Seed-level summaries and matched comparisons, without reading held-out data."""
import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import mean, stdev

from Experiments.batch import base_settings, verify_completed
from Experiments.provenance import atomic_json, digest, sha256


def load_records(manifest_paths, phase="final", duplicates="error", require_complete=False):
    records, repeated = [], []
    seen = {}
    for path in manifest_paths:
        manifest = json.loads(Path(path).read_text(encoding="utf-8"))
        if require_complete and any(entry["status"] != "completed" for entry in manifest["conditions"].values()):
            raise ValueError("Selection requires a fully completed matrix, not a successful subset.")
        for entry in manifest["conditions"].values():
            if entry["status"] != "completed":
                continue
            run = verify_completed(entry)
            config = json.loads((run / "config.json").read_text(encoding="utf-8"))
            if config.get("experiment_phase", "development") != phase:
                continue
            metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
            if any(not isfinite(metrics[key]) for key in ("accuracy", "macro_f1")):
                raise ValueError(f"Non-finite metrics: {run}")
            settings = config.get("base_settings") or base_settings(config)
            comparison = {"dataset": config["dataset"], "settings": settings,
                          "validation_sha256": config["validation_frame_sha256"],
                          "phase": phase, "protocol_sha256": config.get("protocol_sha256"), "split": "validation"}
            key = (digest(comparison), config["version"], config["seed"])
            row = {**comparison, "version": config["version"], "seed": config["seed"],
                   "condition_id": entry["condition_id"], "run_dir": str(run), "metrics": metrics,
                   "config": config, "artifacts": entry["artifacts"]}
            if key in seen:
                previous = seen[key]
                identical = previous["metrics"] == metrics and previous["artifacts"]["model.pt"] == entry["artifacts"]["model.pt"]
                if duplicates != "deduplicate-identical" or not identical:
                    raise ValueError(f"Duplicate setting/seed: {previous['run_dir']} and {run}. Never count repeat runs as new seeds.")
                repeated.append({"kept": previous["run_dir"], "ignored": str(run), "seed": config["seed"]})
                continue
            seen[key] = row
            records.append(row)
    if not records:
        raise ValueError(f"No completed {phase} runs. Existing unmarked pilots are development runs, not final results.")
    return records, repeated


def statistics(values):
    return {"n": len(values), "mean": mean(values) if values else None,
            "sample_sd": stdev(values) if len(values) > 1 else None}


def summarize(records):
    groups = {}
    for record in records:
        key = digest({k: record[k] for k in ("dataset", "settings", "validation_sha256", "phase", "protocol_sha256", "split")})
        groups.setdefault(key, []).append(record)
    summary, paired, unpaired, paired_seeds = [], [], [], []
    for gid, group in groups.items():
        common = {k: group[0][k] for k in ("dataset", "settings", "phase", "protocol_sha256", "split")}
        for version in sorted({r["version"] for r in group}):
            rows = [r for r in group if r["version"] == version]
            if len({r["seed"] for r in rows}) != len(rows):
                raise ValueError("Duplicate seed in summary group.")
            summary.append({**common, "group_id": gid, "version": version,
                            "seeds": sorted(r["seed"] for r in rows),
                            **{metric: statistics([r["metrics"].get(metric) for r in rows if r["metrics"].get(metric) is not None])
                               for metric in ("accuracy", "macro_f1")}})
        for treatment, control in (("fake", "real"), ("fake-finetuned", "fake-replay-control")):
            left = {r["seed"]: r for r in group if r["version"] == treatment}
            right = {r["seed"]: r for r in group if r["version"] == control}
            values = {metric: [] for metric in ("accuracy", "macro_f1")}
            for seed in sorted(set(left) | set(right)):
                if seed not in left or seed not in right:
                    unpaired.append({"group_id": gid, "seed": seed, "comparison": f"{treatment} - {control}"})
                    continue
                a, b = left[seed]["config"], right[seed]["config"]
                if a["training_updates"] != b["training_updates"]:
                    raise ValueError("Paired comparisons require matched optimizer updates.")
                if treatment == "fake-finetuned" and (
                    not a.get("parent_condition_id") or a.get("parent_condition_id") != b.get("parent_condition_id")
                    or a["learning_rate"] != b["learning_rate"] or not a.get("optimizer_reset") or not b.get("optimizer_reset")
                ):
                    raise ValueError("Continuation comparison does not share a parent/LR/optimizer-reset policy.")
                differences = {metric: (left[seed]["metrics"][metric] - right[seed]["metrics"][metric])
                               if left[seed]["metrics"].get(metric) is not None and right[seed]["metrics"].get(metric) is not None
                               else None for metric in values}
                paired_seeds.append({**common, "group_id": gid, "seed": seed,
                                     "comparison": f"{treatment} - {control}", **differences})
                for metric in values:
                    if differences[metric] is not None:
                        values[metric].append(differences[metric])
            if any(values.values()):
                paired.append({**common, "group_id": gid, "comparison": f"{treatment} - {control}",
                               "paired_seeds": sorted(set(left) & set(right)),
                               **{metric: statistics(scores) for metric, scores in values.items()}})
    per_seed = [{**{k: row[k] for k in ("dataset", "version", "seed", "settings", "phase", "split")},
                 "condition_id": row.get("condition_id"), "run_dir": row.get("run_dir"),
                 **{metric: row["metrics"].get(metric) for metric in ("accuracy", "macro_f1")}}
                for row in records]
    return {"per_seed": per_seed, "groups": summary, "paired_differences": paired,
            "paired_seed_differences": paired_seeds, "unpaired": unpaired,
            "units": "Scores and differences are proportions; multiply by 100 for percentages/percentage points."}


def evaluation_records(path):
    evaluation = json.loads(Path(path).read_text(encoding="utf-8"))
    if evaluation["mode"] not in ("labeled", "external_scores"):
        raise ValueError("Prediction export has no local test scores. Do not invent SST-2 accuracy.")
    if evaluation["mode"] == "external_scores":
        if (sha256(Path(path).parent / "external_evidence.bin") != evaluation["evidence_sha256"]
                or sha256(Path(path).parent / "external_scores.json") != evaluation["external_scores_sha256"]):
            raise ValueError("External score evidence changed.")
    records = []
    for row in evaluation["runs"]:
        run = Path(row["run_dir"])
        for name, expected in row["artifacts"].items():
            if sha256(run / name) != expected:
                raise ValueError("Evaluated training artifacts changed.")
        config = json.loads((run / "config.json").read_text(encoding="utf-8"))
        metric_path = Path(path).parent / row["metrics_file"]
        if sha256(metric_path) != row["metrics_sha256"]:
            raise ValueError("Test metrics changed.")
        records.append({"dataset": evaluation["dataset"], "version": config["version"], "seed": config["seed"],
                        "condition_id": row["condition_id"], "run_dir": str(run),
                        "settings": config["base_settings"], "validation_sha256": config["validation_frame_sha256"],
                        "phase": "final", "protocol_sha256": evaluation["protocol_sha256"],
                        "split": "test", "config": config,
                        "metrics": json.loads(metric_path.read_text(encoding="utf-8"))})
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--batch", nargs="+", type=Path, help="Batch manifest.json files")
    source.add_argument("--evaluation", type=Path, help="Held-out evaluation.json")
    parser.add_argument("--phase", choices=("development", "final"), default="final")
    parser.add_argument("--duplicates", choices=("error", "deduplicate-identical"), default="error")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.batch:
        records, duplicates = load_records(args.batch, args.phase, args.duplicates)
    else:
        records, duplicates = evaluation_records(args.evaluation), []
    result = summarize(records)
    result["duplicate_runs"] = duplicates
    atomic_json(args.output, result)
    # Flat tables are convenient for thesis figures; detailed settings stay in JSON.
    import pandas as pd
    for key in ("groups", "paired_differences"):
        flat = []
        for row in result[key]:
            flat.append({**{k: row[k] for k in ("dataset", "phase", "split", "group_id")},
                         "version_or_comparison": row.get("version", row.get("comparison")),
                         "settings": json.dumps(row["settings"], sort_keys=True),
                         **{f"{m}_{s}": row[m][s] for m in ("accuracy", "macro_f1") for s in ("n", "mean", "sample_sd")}})
        pd.DataFrame(flat).to_csv(args.output.with_name(args.output.stem + f"_{key}.csv"), index=False)
    for key in ("per_seed", "paired_seed_differences"):
        flat = [{**row, "settings": json.dumps(row["settings"], sort_keys=True)} for row in result[key]]
        pd.DataFrame(flat).to_csv(args.output.with_name(args.output.stem + f"_{key}.csv"), index=False)
    print(f"Saved {len(result['groups'])} groups; {len(result['unpaired'])} unmatched seed pairs: {args.output}")


if __name__ == "__main__":
    main()
