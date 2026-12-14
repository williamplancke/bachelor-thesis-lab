"""Recover public SST-2 labels by exact sentence matching, never by model prediction."""
import argparse
import json
from pathlib import Path
from urllib.request import urlopen

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from Experiments.common import PROJECT_ROOT
from Experiments.provenance import atomic_json, now, sha256
from Training.runs import staged_run

REVISION = "84b5b4c1c1ca20b6af19fc78cae005a1818ec571"
URL_ROOT = f"https://raw.githubusercontent.com/PrincetonML/SIF/{REVISION}/data"
SOURCE_HASHES = {
    "sentiment-dev": "9a6c7403b71a9b762158387afe4431253ae10cdfb2319b5275289f3766f48291",
    "sentiment-test": "4fefd1cd67526cf87ebc7fafc3afc21cc7cfa6ae53b45e74f77f9456e3c62752",
}


def normalize(text):
    return " ".join(text.casefold().split())


def read_labels(path):
    rows = []
    mapping = {}
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            text, label = line.rsplit("\t", 1)
            label = int(label.strip())
        except ValueError as error:
            raise ValueError(f"Invalid source row {number} in {path}.") from error
        if not text.strip() or label not in (0, 1):
            raise ValueError("Source needs nonempty sentences and original binary class IDs.")
        key = normalize(text)
        mapping.setdefault(key, set()).add(label)
        rows.append((key, label))
    if not rows or any(len(labels) != 1 for labels in mapping.values()):
        raise ValueError("Empty or ambiguous labeled source; fuzzy/positional matching is refused.")
    return rows, {text: next(iter(labels)) for text, labels in mapping.items()}


def align(frame, source):
    rows, lookup = read_labels(source)
    if len(rows) != len(frame):
        raise ValueError("Source/local row counts differ.")
    keys = frame["sentence"].map(normalize)
    if not set(keys).issubset(lookup) or set(keys) != set(lookup):
        raise ValueError("Source/local sentences do not match exactly under case/whitespace normalization.")
    return keys.map(lookup).astype("int64")


def download_sources(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, expected in SOURCE_HASHES.items():
        path = directory / name
        if not path.exists():
            with urlopen(f"{URL_ROOT}/{name}", timeout=60) as response:
                data = response.read()
            import hashlib
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Downloaded pinned source hash differs: {name}")
            with path.open("xb") as file:
                file.write(data)
        if sha256(path) != expected:
            raise ValueError(f"Pinned source changed: {path}")


def prepare(source_dir, validation_path, hidden_test_path, output, expected_hashes=SOURCE_HASHES):
    """Use validation only to verify source/class mapping, never to infer test labels."""
    source_dir = Path(source_dir)
    for name, expected in expected_hashes.items():
        if sha256(source_dir / name) != expected:
            raise ValueError(f"Unexpected source bytes: {name}")
    validation = pd.read_parquet(validation_path)
    verification = align(validation, source_dir / "sentiment-dev")
    if not verification.equals(validation["label"].astype("int64")):
        raise ValueError("Public source disagrees with known validation labels; no labeled test is produced.")
    hidden = pd.read_parquet(hidden_test_path)
    if not hidden["label"].eq(-1).all():
        raise ValueError("Expected the unchanged original hidden-label SST-2 test file.")
    labeled = hidden.copy()
    labeled["label"] = align(hidden, source_dir / "sentiment-test")
    # Text, row order, and original benchmark IDs must be untouched.
    if not labeled.drop(columns="label").equals(hidden.drop(columns="label")):
        raise AssertionError("Non-label test columns changed.")
    with staged_run(output) as directory:
        table = pa.Table.from_pandas(labeled, preserve_index=False)
        original_metadata = pq.read_schema(hidden_test_path).metadata or {}
        if b"huggingface" in original_metadata:
            table = table.replace_schema_metadata({**(table.schema.metadata or {}), b"huggingface": original_metadata[b"huggingface"]})
        destination = directory / "test_labeled.parquet"
        pq.write_table(table, destination)
        report = {
            "created_at": now(), "source_repository": "https://github.com/PrincetonML/SIF",
            "source_revision": REVISION, "source_role": "public academic SST-2 labeled release mirror",
            "source_files": {name: {"url": f"{URL_ROOT}/{name}", "sha256": sha256(source_dir / name)}
                             for name in SOURCE_HASHES},
            "original_validation_sha256": sha256(validation_path),
            "original_hidden_test_sha256": sha256(hidden_test_path),
            "validation_rows_verified": len(validation), "validation_label_mismatches": 0,
            "test_rows_matched": len(hidden), "unmatched_test_rows": 0, "ambiguous_matches": 0,
            "alignment": "exact casefold/whitespace-normalized sentence keys; no fuzzy or positional matching",
            "class_mapping": {"0": "negative", "1": "positive"},
            "test_text_order_ids_preserved": True, "model_test_evaluation_performed": False,
            "use": "Local held-out evaluation; not an official GLUE server score. Never use for training/generation/tuning.",
            "output_sha256": sha256(destination), "builder_sha256": sha256(__file__),
        }
        atomic_json(directory / "provenance.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=PROJECT_ROOT / "Data/SST-2/source")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "Data/SST-2/evaluation")
    parser.add_argument("--download", action="store_true", help="Download checksum-pinned public release files if missing")
    parser.add_argument("--prepare", action="store_true", help="Verify alignment and create a NEW labeled test artifact")
    args = parser.parse_args(argv)
    if args.download:
        download_sources(args.source_dir)
    if not args.prepare:
        print(f"Plan: verify public SST-2 labels and create {args.output}; no model evaluation.")
        return
    report = prepare(args.source_dir, PROJECT_ROOT / "Data/SST-2/validation-00000-of-00001.parquet",
                     PROJECT_ROOT / "Data/SST-2/test-00000-of-00001.parquet", args.output)
    print(f"Verified {report['validation_rows_verified']} validation labels and aligned {report['test_rows_matched']} test rows.")
    print(f"Prepared {args.output}; no test predictions or model scores were computed.")


if __name__ == "__main__":
    main()
