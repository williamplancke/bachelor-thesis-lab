import pandas as pd
from pathlib import Path
import os, json
PROJECT_ROOT = Path(__file__).resolve().parent
RUNS_DIR = PROJECT_ROOT / "Runs"
FINAL_STUDY_DIR = RUNS_DIR / "batches" / "final-study"
FINAL_RUN_DIR = FINAL_STUDY_DIR / "runs"
FINAL_RUN_CONFIG_MATRIX = FINAL_STUDY_DIR / "manifest.json"
DESIRED_CONFIG_VALUES = ["seed",
  "sequence_length",
  "architecture",
  "embedding_dim",
  "learning_rate",
  "epochs",
  "tokenizer_instance",
  "tokenizer_params",
  "architecture_params",
  "dataset",
  "version",
  "experiment",
  "experiment_phase"]
DESIRED_METRIC_VALUES = [
    "accuracy",
    "macro_f1"
]
metrics = []

for run in os.listdir(FINAL_RUN_DIR):
    result = {}
    with open(FINAL_RUN_DIR / run / "config.json", "r") as f:
        cfg = json.load(f)
        for key, value in cfg.items():
            if key in DESIRED_CONFIG_VALUES:
                result[key] = value
    with open(FINAL_RUN_DIR / run / "metrics.json", "r") as f:
        mts = json.load(f)
        for key, value in mts.items():
            if key in DESIRED_METRIC_VALUES:
                result[key] = value
    metrics.append(result)

df_results = pd.DataFrame(metrics)
df_results.to_csv("./results.csv", index=False)
print(df_results.head(20))