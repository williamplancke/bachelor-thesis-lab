"""Tiny CUDA checks for shared checkpoints and exact continuation budgets."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import warnings

import pandas as pd
import torch

from Experiments import preflight, run
from Training.train import main as train
from Training.load import load_run


class MatchedContinuationTests(unittest.TestCase):
    def setUp(self):
        self.original = pd.DataFrame({"text": ["hello customer", "goodbye customer", "hello friend"],
                                      "intent": [0, 1, 0]})
        self.extra = pd.DataFrame({"text": ["hi visitor", "bye visitor"], "intent": [0, 1]})
        self.params = {"seed": 42, "sequence_length": 16, "embedding_dim": 4,
                       "architecture": "mean-pooling", "tokenizer_instance": "word",
                       "learning_rate": 0.01, "epochs": 1, "device": "cuda"}

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for training")
    def test_exact_updates_including_partial_and_multiple_passes(self):
        for budget in (1, 4, 7):
            with self.subTest(budget=budget), TemporaryDirectory() as directory, redirect_stdout(StringIO()):
                original_step = torch.optim.SGD.step
                steps = []

                def step(optimizer, *args, **kwargs):
                    steps.append(1)
                    return original_step(optimizer, *args, **kwargs)

                with patch.object(torch.optim.SGD, "step", step):
                    saved = train(self.original, self.original,
                                  {**self.params, "max_updates": budget}, Path(directory) / "run", "intent")
                config = json.loads((saved / "config.json").read_text())
                self.assertEqual(len(steps), budget)
                self.assertEqual(config["training_updates"], budget)
                self.assertEqual(config["epochs"], (budget + 2) // 3)
                self.assertEqual(config["completed_epochs"], budget // 3)

    def test_invalid_budget_rejected_before_training(self):
        for budget in (0, -1, True, 1.5, "7"):
            with self.subTest(budget=budget), patch("Training.train.get_tokenizer") as tokenizer:
                with self.assertRaisesRegex(ValueError, "max_updates"):
                    train(self.original, self.original, {**self.params, "max_updates": budget})
                tokenizer.assert_not_called()
        for budget in (0, -1, True, None, 1.5):
            with self.subTest(continuation_budget=budget), self.assertRaisesRegex(ValueError, "max_updates"):
                run.continuation_settings(self.params, {"max_updates": budget}, 3)

    def test_default_budget_uses_treatment_size_for_both_branches(self):
        settings = run.continuation_settings(self.params, {"epochs": 3, "supplement_fraction": 0.2}, 3)
        # Three originals plus one sampled supplement row, times three epochs.
        self.assertEqual(settings["max_updates"], 12)
        self.assertEqual(settings["learning_rate"], 0.001)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for training")
    def test_matrix_shares_parent_and_matches_actual_optimizer_updates(self):
        # Treatment first also works: selecting/reordering conditions never changes the parent.
        for tokenizer in run.TOKENIZERS:
            for classifier in run.CLASSIFIERS:
                with self.subTest(tokenizer=tokenizer, classifier=classifier), \
                     TemporaryDirectory() as directory, redirect_stdout(StringIO()):
                    root = Path(directory)
                    original_path, extra_path = root / "fake.parquet", root / "extra.parquet"
                    self.original.to_parquet(original_path)
                    self.extra.to_parquet(extra_path)
                    config = {
                        "datasets": ["CLINC150"],
                        "versions": ["fake-finetuned", "fake-replay-control", "fake"],
                        "tokenizers": [tokenizer], "classifiers": [classifier],
                        "defaults": {**self.params, "tokenizer_params": {"vocabulary_limit": 100}},
                        "finetuning": {"max_updates": 7, "epochs": 3, "supplement_fraction": 0.5},
                        "data": {"CLINC150": {"synthetic": str(original_path), "supplement": str(extra_path)}},
                    }
                    config_path = root / "matrix.json"
                    config_path.write_text(json.dumps(config))
                    calls = []
                    steps = []
                    original_step = torch.optim.SGD.step

                    def step(optimizer, *args, **kwargs):
                        steps.append(1)
                        return original_step(optimizer, *args, **kwargs)

                    def train_tiny(frame, validation, params, **kwargs):
                        before = len(steps)
                        saved = train(frame, validation, params, **kwargs)
                        calls.append((saved, len(steps) - before))
                        return saved

                    real = self.original.assign(text=["real alpha", "real beta", "real gamma"])
                    validation = self.original.assign(text=["hi", "bye", "ok"])
                    real_path, validation_path = root / "real.parquet", root / "validation.parquet"
                    real.to_parquet(real_path)
                    validation.to_parquet(validation_path)
                    with patch.object(preflight, "real_source_paths", return_value=[real_path, validation_path]), \
                         patch.object(run, "load_training_data", return_value=(real, validation)), \
                         patch.object(run, "train", side_effect=train_tiny), \
                         patch.object(torch.optim.SGD, "step", step), warnings.catch_warnings():
                        warnings.simplefilter("ignore", UserWarning)
                        treatment_path, control_path, base_path = run.main([
                            "--config", str(config_path), "--preflight-report", str(root / "preflight.json"),
                            "--batch-dir", str(root / "batch"),
                        ])
                    self.assertEqual(len(calls), 3)  # Initial training occurs exactly once.
                    self.assertEqual([count for _, count in calls], [3, 7, 7])
                    base, control, treatment = map(load_run, (base_path, control_path, treatment_path))
                    for loaded in (control, treatment):
                        self.assertEqual(loaded.config["parent_checkpoint"], str(base_path.resolve()))
                        self.assertEqual(loaded.config["training_updates"], 7)
                        self.assertEqual(loaded.config["max_updates"], 7)
                        self.assertEqual(loaded.config["learning_rate"], 0.001)
                        self.assertTrue(loaded.config["optimizer_reset"])
                        self.assertEqual(loaded.labels, base.labels)
                        self.assertEqual(loaded.config["seed"], base.config["seed"])
                    self.assertEqual(control.config["training_stage"], "replay_control")
                    self.assertEqual(treatment.config["training_stage"], "full_finetuning")
                    self.assertEqual(control.config["training_examples"], 3)
                    self.assertEqual(treatment.config["training_examples"], 6)
                    self.assertEqual(control.config["supplement_examples_per_epoch"], 0)
                    for saved in (control_path, treatment_path):
                        self.assertEqual((base_path / "tokenizer.json").read_bytes(),
                                         (saved / "tokenizer.json").read_bytes())

    def test_control_does_not_require_a_supplement(self):
        config = {"versions": ["fake-replay-control"], "datasets": ["CLINC150"]}
        with TemporaryDirectory() as directory:
            fake_path = Path(directory) / "fake.parquet"
            self.original.to_parquet(fake_path)
            config["data"] = {"CLINC150": {"synthetic": str(fake_path),
                                            "supplement": str(Path(directory) / "missing.parquet")}}
            spec = run.expand_matrix(config)[0]
            real = self.original.assign(text=["real alpha", "real beta", "real gamma"])
            validation = self.original.assign(text=["hi", "bye", "ok"])
            real_path, validation_path = Path(directory) / "real.parquet", Path(directory) / "validation.parquet"
            real.to_parquet(real_path)
            validation.to_parquet(validation_path)
            with patch.object(preflight, "real_source_paths", return_value=[real_path, validation_path]), \
                 patch.object(run, "load_training_data", return_value=(real, validation)), \
                 patch.object(run, "train", return_value=Path(directory) / "run") as trainer, \
                 warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                run.preflight([spec], config)
                run.run_experiment(spec, config)
            self.assertEqual(trainer.call_count, 2)
            self.assertEqual(trainer.call_args.args[2]["max_updates"], 12)

    def test_cache_keeps_seeds_separate(self):
        config = {"datasets": ["CLINC150"], "versions": ["fake"],
                  "tokenizers": ["word"], "classifiers": ["mean-pooling"],
                  "hyperparameters": {"seed": [42, 43]}}
        cache = {}
        with patch.object(run, "load_training_data", return_value=(self.original, self.original)), \
             patch.object(run, "read_synthetic", return_value=self.original), \
             patch.object(run, "train", side_effect=[Path("seed42"), Path("seed43")]) as trainer:
            for spec in run.expand_matrix(config):
                run.run_experiment(spec, config, cache)
                run.run_experiment(spec, config, cache)
        self.assertEqual(trainer.call_count, 2)


if __name__ == "__main__":
    unittest.main()
