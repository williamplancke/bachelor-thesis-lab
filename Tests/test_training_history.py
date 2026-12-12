"""Per-epoch validation must not alter optimization or final-weight semantics."""
from contextlib import redirect_stdout
from io import StringIO
import json
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd
import torch

from Training.data import encode_dataset
from Training.evaluation import evaluate_dataset
from Training.load import load_run
from Training.train import main as train


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for training history tests")
class TrainingHistoryTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({"text": ["happy customer", "sad customer"], "label": [0, 1]})
        self.params = {"seed": 42, "sequence_length": 32, "embedding_dim": 4,
                       "learning_rate": 0.01, "epochs": 2, "device": "cuda"}

    def test_epoch_history_matches_final_metrics_and_reloaded_model(self):
        for architecture in ("mean-pooling", "transformer-encoder"):
            for tokenizer in ("word", "subword-bpe"):
                with self.subTest(architecture=architecture, tokenizer=tokenizer), \
                     TemporaryDirectory() as directory, redirect_stdout(StringIO()):
                    params = {**self.params, "architecture": architecture, "tokenizer_instance": tokenizer}
                    saved = train(self.frame, self.frame, params, Path(directory) / "run")
                    history = json.loads((saved / "history.json").read_text())
                    metrics = json.loads((saved / "metrics.json").read_text())
                    model = load_run(saved)
                    self.assertEqual(len(history), 2)
                    self.assertEqual([row["training_updates"] for row in history], [2, 4])
                    self.assertTrue(all(row["epoch_complete"] for row in history))
                    for row in history:
                        for key in ("training_loss", "validation_loss", "validation_accuracy", "validation_macro_f1",
                                    "training_seconds", "validation_seconds"):
                            self.assertTrue(isfinite(row[key]), key)
                            self.assertGreaterEqual(row[key], 0, key)
                    self.assertEqual(history[-1]["validation_loss"], metrics["loss"])
                    self.assertEqual(history[-1]["validation_accuracy"], metrics["accuracy"])
                    self.assertEqual(history[-1]["validation_macro_f1"], metrics["macro_f1"])
                    encoded = encode_dataset(self.frame, model.tokenizer, {0: 0, 1: 1}, 32, 0)
                    fresh = evaluate_dataset(model.model, encoded, model.labels)
                    self.assertAlmostEqual(fresh["loss"], metrics["loss"])
                    self.assertEqual(fresh["confusion_matrix"], metrics["confusion_matrix"])
                    self.assertFalse(model.model.training)
                    # Validation neither consumes dropout RNG nor leaves training disabled.
                    model.model.train()
                    before_rng = torch.cuda.get_rng_state()
                    evaluate_dataset(model.model, encoded, model.labels)
                    self.assertTrue(model.model.training)
                    self.assertTrue(torch.equal(before_rng, torch.cuda.get_rng_state()))

    def test_partial_epoch_records_only_actual_updates(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            original_step = torch.optim.SGD.step
            calls = []

            def step(optimizer, *args, **kwargs):
                calls.append(1)
                return original_step(optimizer, *args, **kwargs)

            with patch.object(torch.optim.SGD, "step", step):
                saved = train(self.frame, self.frame, {**self.params, "max_updates": 5}, Path(directory) / "run")
            history = json.loads((saved / "history.json").read_text())
            self.assertEqual(len(calls), 5)
            self.assertEqual([row["epoch_updates"] for row in history], [2, 2, 1])
            self.assertEqual([row["epoch_complete"] for row in history], [True, True, False])
            self.assertEqual(history[-1]["training_updates"], 5)

    def test_zero_epoch_run_has_final_metrics_but_empty_history(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            saved = train(self.frame, self.frame, {**self.params, "epochs": 0}, Path(directory) / "run")
            self.assertEqual(json.loads((saved / "history.json").read_text()), [])
            self.assertTrue(isfinite(json.loads((saved / "metrics.json").read_text())["loss"]))

    def test_validation_restores_training_mode_on_error(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            saved = train(self.frame, self.frame, self.params, Path(directory) / "run")
            model = load_run(saved).model
            model.train()
            wrong_device = [(torch.tensor([2]), torch.tensor([1]), torch.tensor(0))]
            with self.assertRaisesRegex(ValueError, "same CUDA device"):
                evaluate_dataset(model, wrong_device, [0, 1])
            self.assertTrue(model.training)


if __name__ == "__main__":
    unittest.main()
