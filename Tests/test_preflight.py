"""Readiness audits use tiny fixtures and never initialize/train a classifier."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import warnings

import pandas as pd

from Experiments import preflight, run


class PreflightTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.real = pd.DataFrame({"text": ["real red", "real blue"], "intent": [0, 1]})
        self.validation = self.real.assign(text=["check red", "check blue"])
        self.fake = self.real.assign(text=["fake red", "fake blue"])
        self.supplement = self.real.assign(text=["extra red", "extra blue"])
        self.paths = {name: self.root / f"{name}.parquet" for name in ("real", "validation", "fake", "supplement")}
        for name, frame in (("real", self.real), ("validation", self.validation),
                            ("fake", self.fake), ("supplement", self.supplement)):
            frame.to_parquet(self.paths[name], index=False)
        self.config = {
            "datasets": ["CLINC150"], "versions": ["real"], "tokenizers": ["word"],
            "classifiers": ["mean-pooling"],
            "defaults": {"embedding_dim": 4, "sequence_length": 64, "epochs": 1,
                         "tokenizer_params": {"vocabulary_limit": 100}},
            "data": {"CLINC150": {"synthetic": str(self.paths["fake"]),
                                    "supplement": str(self.paths["supplement"])}}
        }
        patcher = patch.object(preflight, "real_source_paths", return_value=[self.paths["real"], self.paths["validation"]])
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = patch.object(run, "load_training_data", side_effect=self.load_data)
        patcher.start()
        self.addCleanup(patcher.stop)

    def load_data(self, dataset):
        self.assertEqual(dataset, "CLINC150")
        return pd.read_parquet(self.paths["real"]), pd.read_parquet(self.paths["validation"])

    def audit(self, config=None):
        config = self.config if config is None else config
        with redirect_stdout(StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            return run.preflight(run.expand_matrix(config), config)

    def failure(self, config=None):
        with self.assertRaises(preflight.PreflightError) as caught:
            self.audit(config)
        self.assertEqual(caught.exception.report["status"], "failed")
        return caught.exception.report

    def test_valid_matrix_has_counts_hashes_and_diagnostics(self):
        self.config["versions"] = list(run.VERSIONS)
        report = self.audit()
        self.assertEqual(report["status"], "passed")
        dataset = report["datasets"]["CLINC150"]
        self.assertEqual(dataset["frames"]["real_train"]["class_counts"], {"0": 1, "1": 1})
        for path, digest in dataset["files"].items():
            self.assertEqual(digest, preflight.file_sha256(path))
        self.assertEqual(dataset["frames"]["synthetic"]["sha256"], preflight.frame_sha256(self.fake))
        self.assertEqual(len(report["matrix_sha256"]), 64)
        control, treatment = report["conditions"][2:]
        self.assertEqual(control["continuation"]["max_updates"], treatment["continuation"]["max_updates"])
        self.assertEqual(control["continuation"]["max_updates"], 9)
        self.assertEqual(report["conditions"][0]["splits"]["real_train"]["max_tokens"], 2)
        # JSON report contains counts/hashes, not held-out utterances.
        serialized = json.dumps(report, allow_nan=False)
        self.assertNotIn("check red", serialized)
        self.assertNotIn("fake red", serialized)

    def test_schema_missing_blank_and_bad_labels(self):
        invalid = [pd.DataFrame(), self.real.drop(columns="intent"),
                   self.real.assign(text=[None, "valid"]), self.real.assign(text=[" ", "valid"]),
                   self.real.assign(text=[3, "valid"]), self.real.assign(intent=[0.0, 1.0]),
                   self.real.assign(intent=[True, False]), self.real.assign(intent=[0, -1]),
                   self.real.assign(intent=[0, None]), self.real.assign(label=[0, 1])]
        for frame in invalid:
            with self.subTest(frame=frame), self.assertRaises(ValueError):
                preflight.inspect_frame(frame)

    def test_validation_unknown_classes_fail(self):
        self.validation.assign(intent=[0, 99]).to_parquet(self.paths["validation"], index=False)
        self.assertIn("absent", " ".join(self.failure()["errors"]))

    def test_missing_validation_class_warns(self):
        self.validation.iloc[:1].to_parquet(self.paths["validation"], index=False)
        self.assertTrue(any("no examples" in message for message in self.audit()["warnings"]))

    def test_synthetic_counts_and_duplicates_fail(self):
        self.config["versions"] = ["fake"]
        for frame in (self.fake.assign(intent=[0, 0]), self.fake.assign(text=["same", " SAME "])):
            with self.subTest(frame=frame):
                frame.to_parquet(self.paths["fake"], index=False)
                self.assertTrue(self.failure()["errors"])

    def test_native_duplicates_warn_without_mutating_sources(self):
        pd.concat([self.real, self.real.iloc[:1]], ignore_index=True).to_parquet(self.paths["real"], index=False)
        before = self.paths["real"].read_bytes()
        report = self.audit()
        self.assertTrue(any("duplicate" in message for message in report["warnings"]))
        self.assertEqual(self.paths["real"].read_bytes(), before)
        self.config["preflight"] = {"real_duplicates_policy": "error"}
        self.failure()

    def test_conflicting_native_labels_are_reported(self):
        pd.concat([self.real, self.real.iloc[:1].assign(intent=1)], ignore_index=True).to_parquet(
            self.paths["real"], index=False)
        stats = self.audit()["datasets"]["CLINC150"]["frames"]["real_train"]
        self.assertEqual(stats["conflicting_label_texts"], 1)

    def test_overlap_blocks_by_default_and_warn_requires_explicit_policy(self):
        self.validation.assign(text=[" REAL   RED ", "check blue"]).to_parquet(self.paths["validation"], index=False)
        before = self.paths["validation"].read_bytes()
        self.assertIn("overlapping", " ".join(self.failure()["errors"]))
        self.config["preflight"] = {"overlap_policy": "warn"}
        report = self.audit()
        self.assertEqual(report["datasets"]["CLINC150"]["overlaps"]["real_train/validation"], 1)
        self.assertTrue(any("overlapping" in message for message in report["warnings"]))
        self.assertEqual(self.paths["validation"].read_bytes(), before)

    def test_native_overlap_warning_does_not_relax_generated_overlap_checks(self):
        self.config["versions"] = ["fake-finetuned"]
        self.config["preflight"] = {"real_overlap_policy": "warn", "overlap_policy": "error"}
        self.validation.assign(text=["real red", "check blue"]).to_parquet(self.paths["validation"], index=False)
        report = self.audit()
        self.assertEqual(report["policies"]["real_overlap_policy"], "warn")
        self.assertTrue(any("real_train/validation" in message for message in report["warnings"]))
        self.fake.assign(text=["check blue", "fake blue"]).to_parquet(self.paths["fake"], index=False)
        self.assertTrue(any("synthetic/validation" in message for message in self.failure()["errors"]))
        self.fake.to_parquet(self.paths["fake"], index=False)
        self.supplement.assign(text=["check blue", "extra blue"]).to_parquet(self.paths["supplement"], index=False)
        self.assertTrue(any("supplement/validation" in message for message in self.failure()["errors"]))

    def test_synthetic_validation_and_real_training_overlaps_fail(self):
        self.config["versions"] = ["fake"]
        for text in ("check red", "real red"):
            with self.subTest(text=text):
                self.fake.assign(text=[text, "fake blue"]).to_parquet(self.paths["fake"], index=False)
                self.assertIn("overlapping", " ".join(self.failure()["errors"]))

    def test_incomplete_or_inconsistent_generation_sidecar_blocks_training(self):
        self.config["versions"] = ["fake"]
        sidecar = self.paths["fake"].parent / "config.json"
        sidecar.write_text(json.dumps({"status": "in_progress"}))
        self.assertIn("generation is not complete", " ".join(self.failure()["errors"]))
        sidecar.write_text(json.dumps({"status": "completed_unreviewed", "data_sha256": "incorrect"}))
        self.assertIn("generation manifest", " ".join(self.failure()["errors"]))
        sidecar.write_text(json.dumps({"status": "completed_unreviewed", "data_sha256": preflight.file_sha256(self.paths["fake"])}))
        self.assertEqual(self.audit()["status"], "passed")

    def test_supplement_validated_before_training(self):
        self.config["versions"] = ["fake-finetuned"]
        for frame in (self.supplement.assign(intent=99), self.fake,
                      self.supplement.assign(text=["check red", "extra blue"])):
            with self.subTest(frame=frame):
                frame.to_parquet(self.paths["supplement"], index=False)
                self.failure()

    def test_invalid_hyperparameters_are_rejected(self):
        invalid = [{"seed": True}, {"seed": -1}, {"seed": 2**32}, {"epochs": 0},
                   {"sequence_length": 0}, {"learning_rate": 0}, {"learning_rate": float("nan")},
                   {"learning_rate": float("inf")}, {"embedding_dim": 0}, {"max_updates": True},
                   {"device": "cpu"}, {"batch_size": True}, {"batch_size": 2},
                   {"tokenizer_params": {"vocabulary_limit": 1}},
                   {"tokenizer_params": {"vocabulary_limit": 3.5}},
                   {"architecture_params": {"unknown_setting": 1}}]
        for changes in invalid:
            with self.subTest(changes=changes):
                config = deepcopy(self.config)
                config["defaults"].update(changes)
                self.failure(config)

    def test_ignored_setting_typos_fail_instead_of_silently_changing_the_experiment(self):
        for section, changes in (("defaults", {"lr": 0.1}),
                                 ("hyperparameters", {"epoch": [3]}),
                                 ("finetuning", {"steps": 100})):
            with self.subTest(section=section):
                config = deepcopy(self.config)
                config.setdefault(section, {}).update(changes)
                self.assertIn("Unknown", " ".join(self.failure(config)["errors"]))

    def test_invalid_transformer_settings_are_rejected(self):
        for changes in ({"number_of_heads": 3}, {"number_of_layers": 0}, {"dropout": 1.5},
                        {"max_sequence_length": 1}, {"feedforward_dim": True}):
            with self.subTest(changes=changes):
                config = deepcopy(self.config)
                config["classifiers"] = ["transformer-encoder"]
                config["defaults"]["architecture_params"] = changes
                self.failure(config)

    def test_invalid_continuation_budget(self):
        self.config["versions"] = ["fake-replay-control"]
        for tuning in ({"max_updates": 0}, {"epochs": -1}, {"learning_rate_factor": 0},
                       {"supplement_fraction": 1}, {"max_updates": 1.2},
                       {"learning_rate_factor": 1e308}):
            with self.subTest(tuning=tuning):
                config = deepcopy(self.config)
                config["finetuning"] = tuning
                if tuning.get("learning_rate_factor") == 1e308:
                    config["defaults"]["learning_rate"] = 1e308
                self.failure(config)

    def test_long_rows_rejected_for_training_validation_and_supplement(self):
        self.config["versions"] = ["fake-finetuned"]
        for role in ("fake", "validation", "supplement"):
            with self.subTest(role=role):
                before = self.paths[role].read_bytes()
                frame = pd.read_parquet(self.paths[role])
                frame.loc[0, "text"] = "long " * 65
                frame.to_parquet(self.paths[role], index=False)
                self.assertIn("exceed sequence_length", " ".join(self.failure()["errors"]))
                self.paths[role].write_bytes(before)

    def test_unknown_token_warning_does_not_fit_on_validation(self):
        self.config["defaults"]["tokenizer_params"] = {"vocabulary_limit": 4}
        self.config["preflight"] = {"unknown_token_warning_threshold": 0.5}
        report = self.audit()
        condition = report["conditions"][0]
        self.assertEqual(condition["splits"]["validation"]["unknown_token_rate"], 0.75)
        self.assertEqual(condition["splits"]["real_train"]["unknown_token_rate"], 0.25)
        self.assertTrue(any("75.00%" in message for message in report["warnings"]))

    def test_token_statistics_match_real_encoding_for_both_tokenizers(self):
        for name in run.TOKENIZERS:
            with self.subTest(name=name):
                params = run.expand_matrix(self.config)[0]
                params["tokenizer_instance"] = name
                tokenizer = preflight.fit_tokenizer(params, self.real)
                measured = preflight.measure_tokens(tokenizer, self.validation, {})
                ids = [tokenizer.encode(tokenizer.prepare_input(text)) for text in self.validation.text]
                self.assertEqual(measured["lengths"], [len(row) for row in ids])
                self.assertEqual(measured["unknown_tokens"], sum(row.count(tokenizer.obtain_token("<UNK>")) for row in ids))

    def test_bpe_alphabet_capacity_checked_before_training(self):
        self.config["tokenizers"] = ["subword-bpe"]
        self.config["defaults"]["tokenizer_params"] = {"vocabulary_limit": 2}
        self.assertIn("alphabet", " ".join(self.failure()["errors"]))

    def test_tokenizer_audit_cached_across_architectures_and_seeds(self):
        self.config["classifiers"] = list(run.CLASSIFIERS)
        self.config["hyperparameters"] = {"seed": [42, 43]}
        with patch.object(preflight, "fit_tokenizer", wraps=preflight.fit_tokenizer) as fit:
            report = self.audit()
        self.assertEqual(len(report["conditions"]), 4)
        self.assertEqual(fit.call_count, 1)

    def test_imported_class_mapping_and_cross_split_mapping_are_checked(self):
        def set_names(path, names):
            table = preflight.pq.read_table(path)
            metadata = {b"huggingface": json.dumps({"info": {"features": {
                "intent": {"names": names}
            }}}).encode()}
            preflight.pq.write_table(table.replace_schema_metadata(metadata), path)

        set_names(self.paths["real"], ["red", "blue", "missing"])
        self.assertIn("ClassLabel", " ".join(self.failure()["errors"]))
        set_names(self.paths["validation"], ["blue", "red"])
        self.assertIn("mappings disagree", " ".join(self.failure()["errors"]))

    def test_effective_frame_mutation_is_rejected(self):
        params = {"input_fingerprints": {"frames": {"real_train": preflight.frame_sha256(self.real)}}}
        preflight.verify_frame(self.real, "real_train", params)
        with self.assertRaisesRegex(ValueError, "rows changed"):
            preflight.verify_frame(self.real.iloc[::-1], "real_train", params)

    def test_hashes_detect_content_and_row_order_changes(self):
        report = self.audit()
        dataset = report["datasets"]["CLINC150"]
        preflight.verify_inputs(dataset)
        self.assertNotEqual(preflight.frame_sha256(self.real), preflight.frame_sha256(self.real.iloc[::-1]))
        self.assertEqual(preflight.frame_sha256(self.real), preflight.frame_sha256(self.real.set_axis([7, 9])))
        self.paths["real"].write_bytes(self.paths["real"].read_bytes() + b"changed")
        with self.assertRaisesRegex(ValueError, "Input changed"):
            preflight.verify_inputs(dataset)

    def test_preflight_only_and_failures_write_reports_without_training(self):
        config_path = self.root / "matrix.json"
        report_path = self.root / "preflight.json"
        config_path.write_text(json.dumps(self.config))
        with patch.object(run, "require_cuda"), patch.object(run, "train") as trainer, \
             redirect_stdout(StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            report = run.main(["--config", str(config_path), "--preflight-only", "--preflight-report", str(report_path)])
            self.assertEqual(report["status"], "passed")
            self.assertEqual(json.loads(report_path.read_text())["status"], "passed")
            self.validation.assign(text=["real red", "check blue"]).to_parquet(self.paths["validation"], index=False)
            with self.assertRaises(preflight.PreflightError):
                run.main(["--config", str(config_path), "--preflight-report", str(report_path)])
            self.assertEqual(json.loads(report_path.read_text())["status"], "failed")
            trainer.assert_not_called()

    def test_missing_inputs_also_have_a_report(self):
        self.config["versions"] = ["fake-finetuned"]
        self.paths["supplement"].unlink()
        with self.assertRaises(FileNotFoundError) as caught:
            self.audit()
        self.assertEqual(caught.exception.report["status"], "failed")

    def test_training_receives_fingerprints_and_report_link(self):
        config_path, report_path = self.root / "matrix.json", self.root / "preflight.json"
        config_path.write_text(json.dumps(self.config))
        with patch.object(run, "require_cuda"), patch.object(run, "train", return_value=self.root / "saved") as trainer, \
             patch.object(run, "PersistentBatch") as batch, redirect_stdout(StringIO()), warnings.catch_warnings():
            batch.return_value.__enter__.return_value.execute.side_effect = lambda *a, **k: trainer(*a, **k)
            warnings.simplefilter("ignore", UserWarning)
            run.main(["--config", str(config_path), "--preflight-report", str(report_path)])
        params = trainer.call_args.args[2]
        self.assertEqual(params["preflight_report_sha256"], preflight.file_sha256(report_path))
        self.assertEqual(params["input_fingerprints"]["frames"]["real_train"], preflight.frame_sha256(self.real))
        self.assertEqual(params["training_frame_sha256"], preflight.frame_sha256(self.real))
        self.assertEqual(params["validation_frame_sha256"], preflight.frame_sha256(self.validation))


if __name__ == "__main__":
    unittest.main()
