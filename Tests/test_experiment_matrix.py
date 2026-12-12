"""Matrix orchestration tests without full-dataset training."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from Experiments import run
from Experiments.common import load_training_data


class MatrixTests(unittest.TestCase):
    def setUp(self):
        self.original = pd.DataFrame({"text": ["first", "second"], "intent": [0, 1]})
        self.fake = pd.DataFrame({"text": ["fake first", "fake second"], "label": [0, 1]})
        self.supplement = pd.DataFrame({"text": ["extra first", "extra second"], "label": [0, 1]})

    def test_relocated_configuration_and_generation_paths(self):
        from Scripts.DataGeneration.CLINC150 import (
            definitions, finetuning_pipeline, finetuning_trial, intent_samples,
        )

        self.assertTrue(run.DEFAULT_CONFIG.is_file())
        self.assertTrue(finetuning_pipeline.DEFAULT_SPEC.is_file())
        self.assertTrue(finetuning_trial.PILOT.is_file())
        self.assertEqual(finetuning_pipeline.ROOT, run.PROJECT_ROOT)
        self.assertEqual(finetuning_trial.ROOT, run.PROJECT_ROOT)
        for module in (definitions, intent_samples):
            self.assertEqual(module.PROJECT_ROOT, run.PROJECT_ROOT)
            self.assertEqual(module.DATA_DIR, run.PROJECT_ROOT / "Data" / "CLINC150")
            self.assertTrue((module.DATA_DIR / "audit" / "intent_names.json").is_file())
        self.assertTrue(definitions.MAPPING_PATH.is_file())
        # Loading the spec also verifies that dataset-relative paths still work.
        spec, _ = finetuning_pipeline.load_spec(finetuning_pipeline.DEFAULT_SPEC)
        self.assertTrue(spec["intents"])

    def test_default_matrix_and_hyperparameter_product(self):
        config = json.loads(run.DEFAULT_CONFIG.read_text())
        self.assertEqual(len(run.expand_matrix(config)), 48)
        config["hyperparameters"] = {"seed": [42, 43], "learning_rate": [0.01, 0.1]}
        specs = run.expand_matrix(config)
        self.assertEqual(len(specs), 192)
        specs[0]["tokenizer_params"]["vocabulary_limit"] = 1
        self.assertEqual(specs[1]["tokenizer_params"]["vocabulary_limit"], 500)

    def test_invalid_axes_and_grid(self):
        for config in ({"datasets": ["unknown"]}, {"versions": []},
                       {"hyperparameters": {"seed": 42}},
                       {"hyperparameters": {"architecture": ["mean-pooling"]}}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                run.expand_matrix(config)

    def test_dry_run_never_loads_data(self):
        with patch.object(run, "load_training_data") as loader, \
             patch.object(run, "train") as trainer, redirect_stdout(StringIO()):
            specs = run.main(["--dry-run", "--datasets", "SST-2", "--versions", "real"])
        self.assertEqual(len(specs), 4)
        loader.assert_not_called()
        trainer.assert_not_called()

    def test_generation_split_loader_normalizes_labels(self):
        from Scripts.DataGeneration import text_classification
        for dataset in ("AG-News", "SST-2"):
            with patch.object(text_classification, "load_training_data",
                              return_value=(self.fake, self.fake)) as loader:
                training, validation = load_training_data(dataset)
            self.assertIn("intent", training)
            self.assertIn("intent", validation)
            self.assertEqual(loader.call_args.args[0]["name"], dataset)

    def test_all_conditions_and_stages(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fake_path, extra_path = root / "fake.parquet", root / "extra.parquet"
            self.fake.to_parquet(fake_path)
            self.supplement.to_parquet(extra_path)
            config = {"data": {dataset: {"synthetic": str(fake_path), "supplement": str(extra_path)}
                               for dataset in run.DATASETS}}
            specs = run.expand_matrix(config)
            for dataset in run.DATASETS:
                for version in run.VERSIONS:
                    spec = next(s for s in specs if s["dataset"] == dataset and s["version"] == version)
                    with self.subTest(dataset=dataset, version=version), \
                         patch.object(run, "load_training_data", return_value=(self.original, self.original)), \
                         patch.object(run, "train", side_effect=[root / "initial", root / "final"]) as trainer:
                        if version in ("fake-replay-control", "fake-finetuned"):
                            if version == "fake-finetuned":
                                with self.assertWarns(UserWarning):
                                    result = run.run_experiment(spec, config)
                            else:
                                result = run.run_experiment(spec, config)
                            self.assertEqual(trainer.call_count, 2)
                            final = trainer.call_args
                            self.assertEqual(final.kwargs["checkpoint"], root / "initial")
                            self.assertEqual(final.args[2]["max_updates"], 9)
                            self.assertEqual(final.args[2]["learning_rate"], spec["learning_rate"] * 0.1)
                            self.assertEqual(result, root / "final")
                        else:
                            run.run_experiment(spec, config)
                            self.assertEqual(trainer.call_count, 1)
                        self.assertEqual(trainer.call_args.args[2]["dataset"], dataset)
                        pd.testing.assert_frame_equal(trainer.call_args.args[1], self.original)

    def test_missing_supplement_fails_preflight(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "missing.parquet"
            config = {"datasets": ["AG-News"], "versions": ["fake-finetuned"],
                      "data": {"AG-News": {"synthetic": str(path), "supplement": str(path)}}}
            with self.assertRaisesRegex(FileNotFoundError, "missing.parquet"):
                run.preflight(run.expand_matrix(config), config)


if __name__ == "__main__":
    unittest.main()
