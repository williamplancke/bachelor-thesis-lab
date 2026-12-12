"""CUDA-only execution, with early failure instead of silent CPU fallback."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd
import torch

from Architecture.Classifier import IntentClassifier
from Architecture.Tokenizers.WordTokenizer import Tokenizer
from Experiments import run, Real_data, Synthetic_data_raw, Synthetic_data_with_definition, Synthetic_data_finetuned
from Training.data import encode_dataset
from Training.device import require_cuda
from Training.load import load_run
from Training.train import main as train


class DevicePolicyTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({"text": ["happy customer", "sad customer"], "label": [0, 1]})
        self.params = {"seed": 42, "sequence_length": 16, "embedding_dim": 4,
                       "learning_rate": 0.01, "epochs": 1}

    def test_cpu_device_is_rejected(self):
        for device in ("cpu", torch.device("cpu")):
            with self.subTest(device=device), self.assertRaisesRegex(ValueError, "CUDA is required"):
                require_cuda(device)
        with patch("Training.train.get_tokenizer") as tokenizer:
            with self.assertRaisesRegex(ValueError, "CPU devices"):
                train(self.frame, self.frame, {**self.params, "device": "cpu"})
            tokenizer.assert_not_called()
        with self.assertRaisesRegex(ValueError, "CPU devices"):
            load_run("nonexistent-checkpoint", device="cpu")

    def test_unavailable_cuda_fails_before_tokenization_or_checkpoint_io(self):
        with patch("torch.cuda.is_available", return_value=False), \
             patch("Training.train.get_tokenizer") as tokenizer:
            with self.assertRaisesRegex(RuntimeError, "CUDA is required"):
                train(self.frame, self.frame, self.params)
            with self.assertRaisesRegex(RuntimeError, "CUDA is required"):
                load_run("nonexistent-checkpoint")
            with self.assertRaisesRegex(RuntimeError, "CUDA is required"):
                encode_dataset(self.frame, Tokenizer(), {0: 0, 1: 1}, 16, 0)
            tokenizer.assert_not_called()

    def test_matrix_checks_cuda_before_loading_datasets(self):
        with TemporaryDirectory() as directory:
            config = Path(directory) / "matrix.json"
            config.write_text(json.dumps({"datasets": ["CLINC150"], "versions": ["real"],
                                          "tokenizers": ["word"], "classifiers": ["mean-pooling"]}))
            with patch("torch.cuda.is_available", return_value=False), \
                 patch.object(run, "load_training_data") as loader, \
                 redirect_stdout(StringIO()):
                with self.assertRaisesRegex(RuntimeError, "CUDA is required"):
                    run.main(["--config", str(config)])
                loader.assert_not_called()
                # A configuration preview must remain possible without a GPU.
                specs = run.main(["--config", str(config), "--dry-run"])
                self.assertEqual(len(specs), 1)

    def test_all_legacy_entrypoints_check_cuda_before_loading_data(self):
        for module in (Real_data, Synthetic_data_raw, Synthetic_data_with_definition, Synthetic_data_finetuned):
            with self.subTest(module=module.__name__), \
                 patch("torch.cuda.is_available", return_value=False), \
                 patch.object(module, "load_training_data") as loader:
                with self.assertRaisesRegex(RuntimeError, "CUDA is required"):
                    module.main()
                loader.assert_not_called()

    def test_invalid_cuda_index_is_rejected(self):
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.device_count", return_value=1):
            self.assertEqual(require_cuda("cuda:0"), torch.device("cuda:0"))
            with self.assertRaisesRegex(RuntimeError, "unavailable"):
                require_cuda("cuda:1")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA hardware is required for execution checks")
    def test_training_validation_and_inference_use_cuda(self):
        original_forward = IntentClassifier.forward
        modes = []

        def forward(model, ids, mask):
            self.assertEqual(next(model.parameters()).device.type, "cuda")
            self.assertEqual(ids.device.type, "cuda")
            self.assertEqual(mask.device.type, "cuda")
            modes.append(model.training)
            return original_forward(model, ids, mask)

        with TemporaryDirectory() as directory, redirect_stdout(StringIO()), \
             patch.object(IntentClassifier, "forward", forward):
            saved = train(self.frame, self.frame, self.params, Path(directory) / "run")
            model = load_run(saved)
            self.assertEqual(model.config["device"], "cuda")
            self.assertTrue(torch.isfinite(model.logits("happy customer")).all())
        self.assertIn(True, modes)
        self.assertIn(False, modes)


if __name__ == "__main__":
    unittest.main()
