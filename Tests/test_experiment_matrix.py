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
from Experiments.preflight import validate_params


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
        self.assertEqual(len(run.expand_matrix(config)), 48 * len(config["hyperparameters"]["seed"]))
        config["hyperparameters"] = {"seed": [42, 43], "learning_rate": [0.01, 0.1]}
        specs = run.expand_matrix(config)
        self.assertEqual(len(specs), 192)
        specs[0]["tokenizer_params"]["vocabulary_limit"] = 1
        self.assertEqual(specs[1]["tokenizer_params"]["vocabulary_limit"], 500)

    def test_tokenizer_specific_defaults(self):
        config = {"datasets": ["SST-2"], "versions": ["real"],
                  "classifiers": ["mean-pooling"], "tokenizers": ["word", "subword-bpe"]}
        expected = {"word": {"vocabulary_limit": 500},
                    "subword-bpe": {"vocabulary_limit": 2000, "lowercase": False}}
        for options in (expected, [{"subword-bpe": expected["subword-bpe"]}, {"word": expected["word"]}]):
            with self.subTest(options=options):
                config["defaults"] = {"tokenizer_params": options}
                specs = run.expand_matrix(config)
                self.assertEqual(len(specs), 2)
                self.assertEqual({s["tokenizer_instance"]: s["tokenizer_params"] for s in specs}, expected)
                specs[1]["tokenizer_params"]["vocabulary_limit"] = 1
                self.assertEqual(expected["subword-bpe"]["vocabulary_limit"], 2000)

    def test_tokenizer_defaults_and_grid_precedence(self):
        config = {"datasets": ["SST-2"], "versions": ["real"],
                  "classifiers": ["mean-pooling"], "tokenizers": ["word", "subword-bpe"],
                  "defaults": {"tokenizer_params": {"subword-bpe": {"vocabulary_limit": 2000, "lowercase": False}}}}
        word, _ = run.expand_matrix(config)
        self.assertEqual(word["tokenizer_params"], {"vocabulary_limit": 500})

        config["defaults"]["tokenizer_params"] = {"vocabulary_limit": 300}
        self.assertEqual([s["tokenizer_params"] for s in run.expand_matrix(config)],
                         [{"vocabulary_limit": 300}] * 2)

        config["defaults"]["tokenizer_params"] = {"subword-bpe": {"lowercase": False}}
        config["hyperparameters"] = {"tokenizer_params": [{"vocabulary_limit": 100}, {"vocabulary_limit": 200}]}
        self.assertEqual([s["tokenizer_params"] for s in run.expand_matrix(config)],
                         [{"vocabulary_limit": 100}, {"vocabulary_limit": 200}] * 2)

    def test_invalid_tokenizer_defaults(self):
        for options in ([{"unknown": {}}], [{"word": 500}], [{"word": {}}, {"word": {}}]):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "defaults.tokenizer_params"):
                run.expand_matrix({"defaults": {"tokenizer_params": options}})

    def test_classifier_specific_defaults_and_sweeps(self):
        config = {
            "datasets": ["SST-2"], "versions": ["real"], "tokenizers": ["word"],
            "defaults": {"embedding_dim": 32, "classifier_params": [
                {"mean-pooling": {"embedding_dim": 48, "sequence_length": 320}},
                {"transformer-encoder": {"embedding_dim": 128, "sequence_length": 512, "number_of_heads": 8}},
            ]},
        }
        mean, transformer = run.expand_matrix(config)
        self.assertEqual((mean["embedding_dim"], mean["sequence_length"]), (48, 320))
        self.assertNotIn("architecture_params", mean)
        self.assertEqual((transformer["embedding_dim"], transformer["sequence_length"]), (128, 512))
        self.assertEqual(transformer["architecture_params"], {"number_of_heads": 8})

        config["hyperparameters"] = {"seed": [42, 43], "embedding_dim": [64, 80], "classifier_params": {
            "transformer-encoder": {"embedding_dim": [96], "number_of_heads": [4, 8]},
        }}
        specs = run.expand_matrix(config)
        self.assertEqual(len(specs), 8)
        mean, transformer = specs[:4], specs[4:]
        self.assertEqual({s["embedding_dim"] for s in mean}, {64, 80})
        self.assertEqual({s["embedding_dim"] for s in transformer}, {96})
        self.assertEqual([s["architecture_params"]["number_of_heads"] for s in transformer], [4, 8, 4, 8])
        for spec in specs:
            self.assertNotIn("classifier_params", spec)
            validate_params(spec)

    def test_invalid_classifier_settings(self):
        for section, options in (
            ("defaults", {"mean-pooling": {"number_of_heads": 4}}),
            ("defaults", {"unknown": {"sequence_length": 320}}),
            ("hyperparameters", {"transformer-encoder": {"number_of_heads": []}}),
        ):
            with self.subTest(section=section, options=options), self.assertRaisesRegex(ValueError, "classifier_params"):
                run.expand_matrix({section: {"classifier_params": options}})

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
        config = json.loads(run.DEFAULT_CONFIG.read_text())
        self.assertEqual(len(specs), 4 * len(config["hyperparameters"]["seed"]))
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
