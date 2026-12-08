"""Shared dataset loading/validation and backward-compatible CLINC150 defaults."""
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "Data" / "CLINC150"
SYNTHETIC_PATH = DATA_DIR / "synthetic_train_length_enforced.parquet"
SYNTHETIC_WITH_DEFINITION_PATH = DATA_DIR / "synthetic_train_with_definition" / "data.parquet"
# Prefer the new directory layout, but preserve access to earlier generated data.
_legacy_definition_path = DATA_DIR / "synthetic_train_with_definition.parquet"
if not SYNTHETIC_WITH_DEFINITION_PATH.exists() and _legacy_definition_path.is_file():
    SYNTHETIC_WITH_DEFINITION_PATH = _legacy_definition_path
# Use the same settings for both conditions. Repeat with other seeds later.
PARAMS = {
    "seed": 42,
    "sequence_length": 1200,
    "architecture": "transformer-encoder",
    "embedding_dim": 64,
    "learning_rate": 0.01,
    "epochs": 20,
    "tokenizer_instance": "subword-bpe",
    "tokenizer_params": {"vocabulary_limit": 500}
}


def load_training_data(dataset="CLINC150"):
    """Load consistent real splits, normalized to text/intent; never open test data."""
    if dataset in ("AG-News", "SST-2"):
        from importlib import import_module
        from Scripts.DataGeneration.text_classification import load_training_data as load_splits

        settings = import_module(f"Scripts.DataGeneration.{dataset}.settings").SETTINGS
        train, validation = load_splits(settings)
        return tuple(frame.rename(columns={"label": "intent"}) for frame in (train, validation))
    if dataset != "CLINC150":
        raise ValueError(f"Unknown dataset: {dataset!r}")
    train = pd.read_parquet(DATA_DIR / "train-00000-of-00001.parquet")
    validation = pd.read_parquet(DATA_DIR / "validation-00000-of-00001.parquet")
    return train, validation


def validate_synthetic_data(synthetic, real_train):
    """Require usable, unique text and exactly matching per-class counts."""
    if not {"text", "intent"}.issubset(synthetic.columns):
        raise ValueError("Synthetic data needs text and intent columns (numeric IDs).")
    if synthetic[["text", "intent"]].isna().any().any():
        raise ValueError("Synthetic data contains missing text or labels.")
    if not synthetic["text"].map(lambda text: isinstance(text, str) and bool(text.strip())).all():
        raise ValueError("Synthetic text must contain non-empty strings.")
    normalized = synthetic["text"].str.lower().str.split().str.join(" ")
    if normalized.duplicated().any():
        raise ValueError("Synthetic data contains duplicate sentences; regenerate them.")
    expected = real_train["intent"].value_counts().sort_index()
    actual = synthetic["intent"].value_counts().sort_index()
    if not actual.equals(expected):
        raise ValueError("Synthetic class IDs/counts do not match the real training set.")
