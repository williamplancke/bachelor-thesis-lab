"""Pilot configs and read-only summaries; no full-dataset training."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from Experiments import pilot, run
from Experiments.preflight import validate_params


class PilotTests(unittest.TestCase):
    def test_vocabulary_grid_and_training_shortlist(self):
        configs = run.DEFAULT_CONFIG.parent
        audit = json.loads((configs / "pilot_vocabulary.json").read_text())
        specs = run.expand_matrix(audit)
        self.assertEqual(len(specs), 18)
        self.assertEqual({spec["tokenizer_params"]["vocabulary_limit"] for spec in specs}, {2000, 5000, 10000})
        self.assertEqual({spec["version"] for spec in specs}, {"real", "fake"})
        training = json.loads((configs / "pilot_training.json").read_text())
        shortlist = run.expand_matrix(training)
        self.assertEqual(len(shortlist), 4)
        self.assertEqual({spec["dataset"] for spec in shortlist}, {"AG-News"})
        self.assertEqual({spec["epochs"] for spec in shortlist}, {5})
        self.assertEqual({spec["tokenizer_params"]["vocabulary_limit"] for spec in shortlist}, {5000, 10000})
        for spec in specs + shortlist:
            self.assertEqual(spec["tokenizer_instance"], "word")
            validate_params(spec)
        # Pilot settings must not silently change the full experiment defaults.
        defaults = run.expand_matrix(json.loads(run.DEFAULT_CONFIG.read_text()))
        self.assertEqual({spec["tokenizer_params"]["vocabulary_limit"] for spec in defaults}, {500})

    def vocabulary_report(self):
        training = {"unknown_token_rate": 0.1, "max_tokens": 30, "overlength_rows": 0}
        validation = {"unknown_token_rate": 0.2, "max_tokens": 40, "overlength_rows": 0}
        condition = {"dataset": "AG-News", "version": "real", "tokenizer": "word",
                     "tokenizer_params": {"vocabulary_limit": 2000}, "vocabulary_size": 1800,
                     "sequence_length": 320, "splits": {"real_train": training, "validation": validation}}
        return {"status": "passed", "errors": [], "warnings": [], "conditions": [condition, deepcopy(condition)]}

    def test_vocabulary_summary_reports_requested_and_actual_sizes(self):
        frame = pilot.vocabulary_summary(self.vocabulary_report())
        self.assertEqual(len(frame), 1)
        self.assertEqual(frame.iloc[0]["vocabulary_limit"], 2000)
        self.assertEqual(frame.iloc[0]["vocabulary_size"], 1800)
        self.assertEqual(frame.iloc[0]["training_unknown_pct"], 10.0)
        self.assertEqual(frame.iloc[0]["validation_unknown_pct"], 20.0)

    def write_run(self, root):
        config = {"dataset": "AG-News", "version": "fake", "architecture": "mean-pooling",
                  "tokenizer_instance": "word", "tokenizer_params": {"vocabulary_limit": 5000},
                  "vocabulary_size": 4900, "seed": 42, "epochs": 2, "training_updates": 4,
                  "history_file": "history.json"}
        metrics = {"accuracy": 0.7, "macro_f1": 0.6, "loss": 0.9}
        history = [{"epoch": 1, "validation_macro_f1": 0.8, "training_loss": 1.0,
                    "training_seconds": 1.0, "validation_seconds": 0.1},
                   {"epoch": 2, "validation_macro_f1": 0.6, "training_loss": 0.5,
                    "training_seconds": 1.2, "validation_seconds": 0.1}]
        for filename, value in (("config.json", config), ("metrics.json", metrics), ("history.json", history)):
            (root / filename).write_text(json.dumps(value))

    def test_convergence_summary_distinguishes_best_history_from_final_weights(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_run(root)
            row = pilot.training_summary([root]).iloc[0]
            self.assertEqual(row["best_epoch_by_macro_f1"], 1)
            self.assertEqual(row["best_validation_macro_f1"], 0.8)
            self.assertEqual(row["final_validation_macro_f1"], 0.6)
            self.assertEqual(row["final_validation_loss"], 0.9)
            self.assertEqual(row["training_seconds"], 2.2)
            self.assertEqual(row["validation_seconds"], 0.2)
            (root / "history.json").unlink()
            row = pilot.training_summary([root]).iloc[0]
            self.assertTrue(pd.isna(row["best_epoch_by_macro_f1"]))
            self.assertEqual(row["final_validation_macro_f1"], 0.6)

    def test_cli_writes_csv_without_model_loading(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            root = Path(directory)
            report = root / "preflight.json"
            report.write_text(json.dumps(self.vocabulary_report()))
            output = root / "summary.csv"
            pilot.main(["preflight", str(report), "--output", str(output)])
            self.assertEqual(len(pd.read_csv(output)), 1)
            self.write_run(root)
            pilot.main(["runs", str(root), "--output", str(output)])
            self.assertIn("best_epoch_by_macro_f1", pd.read_csv(output).columns)

    def test_missing_diagnostics_fail_clearly(self):
        with self.assertRaisesRegex(ValueError, "no initial"):
            pilot.vocabulary_summary({"conditions": []})
        with self.assertRaises(ValueError):
            pilot.training_summary([])


if __name__ == "__main__":
    unittest.main()
