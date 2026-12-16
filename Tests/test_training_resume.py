"""Atomic recovery and exact update/RNG resumption on tiny CUDA models."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import random
import signal
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import warnings
from unittest.mock import patch
import zipfile

import numpy as np
import pandas as pd
import torch

from Architecture.Tokenizers.WordTokenizer import Tokenizer as WordTokenizer
from Architecture.Tokenizers.BytePairTokenizer import SubwordBPETokenizer
from Experiments import preflight, run
from Experiments.provenance import capture
from Training import train as training
from Training import checkpoints
from Training.checkpoints import CheckpointStore, PauseControl, TrainingPaused


class CheckpointFileTests(unittest.TestCase):
    def test_interrupted_checkpoint_write_keeps_previous_publication(self):
        with TemporaryDirectory() as directory, patch.object(checkpoints, "rng_state", return_value={"fixture": True}):
            store = CheckpointStore(directory, "binding")
            model = SimpleNamespace(state_dict=lambda: {"weight": torch.tensor([1.0])})
            optimizer = SimpleNamespace(state_dict=lambda: {"state": {}, "param_groups": []})
            progress = {"epoch": 0, "position": 0, "order": None, "history": [], "training_updates": 0}
            store.save(model, optimizer, {}, [0], progress)
            before = store.path.read_bytes()

            def fail_write(payload, file):
                file.write(b"partial checkpoint")
                raise OSError("simulated disk failure")

            with patch.object(checkpoints.torch, "save", side_effect=fail_write), self.assertRaises(OSError):
                store.save(model, optimizer, {}, [0], progress)
            self.assertEqual(store.path.read_bytes(), before)
            self.assertEqual(store.load(3, 3)["progress"]["training_updates"], 0)
            self.assertFalse(list(Path(directory).glob(".writing-*")))
            with self.assertRaisesRegex(ValueError, "changed"):
                CheckpointStore(directory, "wrong-binding").load(3, 3)
            store.path.write_bytes(before[:32])
            with self.assertRaises(zipfile.BadZipFile):
                store.load(3, 3)

    def test_pause_requests_work_without_cuda_or_loading_config(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()), \
             patch.object(run, "require_cuda") as gpu:
            response = run.main(["--batch-dir", directory, "--config", "not-a-real-config", "--request-pause", "update"])
            self.assertEqual(response["status"], "pause_requested")
            self.assertEqual(PauseControl(directory).mode(), "update")
            self.assertEqual(run.main(["--batch-dir", directory, "--config", "not-a-real-config"])["status"], "paused")
            gpu.assert_not_called()
            PauseControl(directory).clear()
            self.assertIsNone(PauseControl(directory).mode())

    def test_signal_handler_requests_pause_but_never_serializes_model(self):
        with TemporaryDirectory() as directory, patch.object(checkpoints.os, "write"):
            control = PauseControl(directory)
            original = signal.getsignal(signal.SIGINT)
            with control.signals():
                handler = signal.getsignal(signal.SIGINT)
                handler(signal.SIGINT, None)
                self.assertFalse(control.path.exists())  # Handler sets memory flag only; polling persists it.
                self.assertEqual(control.mode(), "update")
                with self.assertRaises(KeyboardInterrupt):
                    handler(signal.SIGINT, None)
            self.assertEqual(signal.getsignal(signal.SIGINT), original)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for training resumption")
class TrainingResumeTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({"text": ["happy customer", "sad customer", "happy visitor", "sad visitor", "hello customer"],
                                   "label": [0, 1, 0, 1, 0]})
        self.validation = pd.DataFrame({"text": ["happy friend", "sad friend"], "label": [0, 1]})
        self.params = {"seed": 42, "sequence_length": 32, "embedding_dim": 8,
                       "learning_rate": 0.01, "epochs": 3, "max_updates": 13,
                       "device": "cuda", "tokenizer_params": {"vocabulary_limit": 100},
                       "reproducibility": capture()}

    def execute(self, root, params, pause_after=None, momentum=0.9, crash_after=None):
        original_sgd = torch.optim.SGD
        count = []
        should_pause = pause_after == 0

        class CountingSGD(original_sgd):
            def __init__(self, parameters, lr):
                super().__init__(parameters, lr=lr, momentum=momentum)

            def step(self, *args, **kwargs):
                nonlocal should_pause
                result = super().step(*args, **kwargs)
                count.append(1)
                if crash_after is not None and len(count) == crash_after:
                    raise RuntimeError("crash after an unsafe partially committed optimizer step")
                if pause_after is not None and len(count) == pause_after:
                    should_pause = True
                return result

        with patch.object(training.torch.optim, "SGD", CountingSGD):
            if pause_after is not None:
                with self.assertRaises(TrainingPaused) as caught:
                    training.main(self.frame, self.validation, params, run_dir=root / "run",
                                  checkpoint_dir=root / "state", checkpoint_every=2,
                                  pause_requested=lambda: should_pause)
                self.assertEqual(caught.exception.updates, pause_after)
                self.assertFalse((root / "run").exists())
                return len(count)
            return training.main(self.frame, self.validation, params, run_dir=root / "run",
                                 checkpoint_dir=root / "state", checkpoint_every=2), len(count)

    def assert_equivalent(self, baseline, resumed):
        first = torch.load(baseline / "model.pt", map_location="cpu", weights_only=True)
        second = torch.load(resumed / "model.pt", map_location="cpu", weights_only=True)
        for name in first:
            torch.testing.assert_close(first[name], second[name], rtol=0, atol=0)
        self.assertEqual((baseline / "tokenizer.json").read_bytes(), (resumed / "tokenizer.json").read_bytes())
        self.assertEqual(json.loads((baseline / "metrics.json").read_text()), json.loads((resumed / "metrics.json").read_text()))
        histories = [json.loads((path / "history.json").read_text()) for path in (baseline, resumed)]
        for history in histories:
            for row in history:
                row.pop("training_seconds")
                row.pop("validation_seconds")
        self.assertEqual(*histories)

    def test_uninterrupted_equals_resumed_with_dropout_and_optimizer_state(self):
        for architecture in ("mean-pooling", "transformer-encoder"):
            for tokenizer in ("word", "subword-bpe"):
                with self.subTest(architecture=architecture, tokenizer=tokenizer), \
                     TemporaryDirectory() as directory, redirect_stdout(StringIO()):
                    root = Path(directory)
                    params = {**self.params, "architecture": architecture, "tokenizer_instance": tokenizer}
                    if architecture == "transformer-encoder":
                        params["architecture_params"] = {"number_of_heads": 2, "feedforward_dim": 16, "dropout": 0.3}
                    baseline, steps = self.execute(root / "baseline", params)
                    self.assertEqual(steps, 13)
                    self.assertEqual(self.execute(root / "resumed", params, pause_after=4), 4)
                    checkpoint = torch.load(root / "resumed/state/latest.pt", map_location="cpu", weights_only=True)
                    self.assertTrue(checkpoint["optimizer"]["state"])  # Nonempty momentum state, not just weights.
                    self.assertEqual(checkpoint["progress"]["position"], 4)
                    self.assertEqual(len(checkpoint["progress"]["order"]), 5)
                    random.seed(999)
                    np.random.seed(999)
                    torch.manual_seed(999)
                    cls = WordTokenizer if tokenizer == "word" else SubwordBPETokenizer
                    with patch.object(cls, "fit", side_effect=AssertionError("Resume must not refit tokenizers")):
                        resumed, steps = self.execute(root / "resumed", params)
                    self.assertEqual(steps, 9)
                    self.assert_equivalent(baseline, resumed)
                    self.assertEqual(json.loads((resumed / "config.json").read_text())["resumed_from_updates"], 4)
                    self.assertFalse((root / "resumed/state/latest.pt").exists())

    def test_pause_at_initialization_epoch_end_and_budget_end(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            root = Path(directory)
            params = {**self.params, "architecture": "transformer-encoder", "tokenizer_instance": "word",
                      "architecture_params": {"number_of_heads": 2, "feedforward_dim": 16, "dropout": 0.3}}
            baseline, _ = self.execute(root / "baseline", params)
            for boundary in (0, 5, 13):
                with self.subTest(boundary=boundary):
                    self.execute(root / str(boundary), params, pause_after=boundary)
                    resumed, steps = self.execute(root / str(boundary), params)
                    self.assertEqual(steps, 13 - boundary)
                    self.assert_equivalent(baseline, resumed)

    def test_abrupt_mid_step_failure_resumes_only_last_atomic_checkpoint(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            root = Path(directory)
            params = {**self.params, "architecture": "transformer-encoder", "tokenizer_instance": "word",
                      "architecture_params": {"number_of_heads": 2, "feedforward_dim": 16, "dropout": 0.3}}
            baseline, _ = self.execute(root / "baseline", params)
            with self.assertRaisesRegex(RuntimeError, "unsafe"):
                self.execute(root / "failed", params, crash_after=4)
            checkpoint = torch.load(root / "failed/state/latest.pt", map_location="cpu", weights_only=True)
            self.assertEqual(checkpoint["progress"]["training_updates"], 2)
            resumed, steps = self.execute(root / "failed", params)
            self.assertEqual(steps, 11)  # Lost steps are replayed; final budget is still 13, not 15.
            self.assert_equivalent(baseline, resumed)

    def test_resume_rejects_changed_settings_or_data_before_updates(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            root = Path(directory)
            self.execute(root, self.params, pause_after=4)
            for change in ({"seed": 43}, {"learning_rate": 0.1}, {"max_updates": 14}, {"sequence_length": 33}):
                with self.subTest(change=change), self.assertRaisesRegex(ValueError, "changed"):
                    self.execute(root, {**self.params, **change})
            self.frame = self.frame.iloc[::-1]
            with self.assertRaisesRegex(ValueError, "changed"):
                self.execute(root, self.params)

    def test_matrix_ctrl_c_pause_and_cli_resume_preserve_total_budget(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            root = Path(directory)
            real = self.frame.rename(columns={"label": "intent"})
            validation = self.validation.rename(columns={"label": "intent"})
            real_path, validation_path = root / "train.parquet", root / "validation.parquet"
            real.to_parquet(real_path)
            validation.to_parquet(validation_path)
            config = {"datasets": ["CLINC150"], "versions": ["real"], "classifiers": ["mean-pooling"],
                      "tokenizers": ["word"], "defaults": {"seed": 42, "sequence_length": 32,
                          "embedding_dim": 8, "learning_rate": 0.01, "epochs": 3, "max_updates": 13,
                          "tokenizer_params": {"vocabulary_limit": 100}}}
            config_path = root / "matrix.json"
            config_path.write_text(json.dumps(config))
            args = ["--config", str(config_path), "--batch-dir", str(root / "batch"),
                    "--preflight-report", str(root / "audit.json"), "--checkpoint-every", "2"]
            original_step = torch.optim.SGD.step
            updates = []

            def step(optimizer, *a, **k):
                result = original_step(optimizer, *a, **k)
                updates.append(1)
                if len(updates) == 2:
                    signal.raise_signal(signal.SIGINT)
                return result

            with patch.object(preflight, "real_source_paths", return_value=[real_path, validation_path]), \
                 patch.object(run, "load_training_data", return_value=(real, validation)), \
                 patch.object(torch.optim.SGD, "step", step), patch.object(checkpoints.os, "write"):
                paused = run.main(args)
                self.assertEqual(paused["status"], "paused")
                self.assertEqual(paused["training_updates"], 2)
                self.assertEqual(run.main(args)["status"], "paused")
                saved = run.main(args + ["--resume"])[0]
            self.assertEqual(len(updates), 13)
            config = json.loads((saved / "config.json").read_text())
            self.assertEqual(config["training_updates"], 13)
            self.assertEqual(config["resumed_from_updates"], 2)
            self.assertFalse((root / "batch/PAUSE.json").exists())
            self.assertFalse((root / "batch/.lock").exists())

    def test_python_numpy_and_cuda_rng_roundtrip(self):
        random.seed(41)
        np.random.seed(41)
        torch.manual_seed(41)
        random.gauss(0, 1)  # Populate the cached Gaussian fields too.
        np.random.randn()
        state = checkpoints.rng_state()
        expected = (random.gauss(0, 1), np.random.randn(4), torch.rand(4), torch.rand(4, device="cuda"))
        random.seed(99)
        np.random.seed(99)
        torch.manual_seed(99)
        checkpoints.restore_rng(state)
        self.assertEqual(random.gauss(0, 1), expected[0])
        np.testing.assert_array_equal(np.random.randn(4), expected[1])
        torch.testing.assert_close(torch.rand(4), expected[2], rtol=0, atol=0)
        torch.testing.assert_close(torch.rand(4, device="cuda"), expected[3], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
