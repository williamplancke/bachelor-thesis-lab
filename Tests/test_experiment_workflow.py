"""Workflow tests use tiny fixtures; no real held-out data or full training runs."""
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
import torch

from Experiments import run, protocol, results, evaluate
from Experiments.batch import PersistentBatch, plan_conditions, condition_id
from Experiments.preflight import frame_sha256
from Experiments.provenance import atomic_json, capture, sha256
from Training.train import main as train
from Training.checkpoints import PauseControl, TrainingPaused


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.dataset = "CLINC150"
        self.real = pd.DataFrame({"text": ["real red", "real blue"], "intent": [0, 1]})
        self.validation = self.real.assign(text=["val red", "val blue"])
        self.fake = self.real.assign(text=["fake red", "fake blue"])
        self.extra = self.real.assign(text=["extra red", "extra blue"])
        self.fake_path, self.extra_path = self.root / "fake.parquet", self.root / "extra.parquet"
        self.fake.to_parquet(self.fake_path)
        self.extra.to_parquet(self.extra_path)
        self.config = {"datasets": [self.dataset], "versions": list(run.VERSIONS),
                       "tokenizers": ["word"], "classifiers": ["mean-pooling"],
                       "defaults": {"embedding_dim": 4, "sequence_length": 16, "epochs": 1},
                       "hyperparameters": {"seed": [42, 43, 44],
                                           "tokenizer_params": [{"vocabulary_limit": 10}]},
                       "data": {self.dataset: {"synthetic": str(self.fake_path), "supplement": str(self.extra_path)}}}
        self.audit = {"datasets": {self.dataset: {"files": {}, "frames": {
            name: {"sha256": frame_sha256(frame), "rows": len(frame)}
            for name, frame in (("real_train", self.real), ("validation", self.validation),
                                ("synthetic", self.fake), ("supplement", self.extra))}}}}
        self.provenance = capture()
        self.metadata = {"experiment_phase": "development", "reproducibility": self.provenance}
        self.calls = []
        self.fail_once = False
        self.batch_dir = self.root / "batch"

    def fake_train(self, frame, validation, params, run_dir, **kwargs):
        self.calls.append((params["version"], params["seed"]))
        if self.fail_once and params["version"] == "fake-replay-control":
            self.fail_once = False
            raise RuntimeError("simulated interruption")
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True)
        steps = params.get("max_updates") or len(frame) * params["epochs"]
        config = {**params, "epochs": (steps + len(frame) - 1) // len(frame),
                  "training_updates": steps, "vocabulary_size": 2, "labels": [0, 1]}
        cap = params["tokenizer_params"]["vocabulary_limit"]
        score = 0.6 if params["version"] in ("real", "fake") else 0.7
        if cap == 20:
            score += 0.1
        atomic_json(run_dir / "config.json", config)
        atomic_json(run_dir / "metrics.json", {"accuracy": score, "macro_f1": score})
        atomic_json(run_dir / "history.json", [])
        atomic_json(run_dir / "tokenizer.json", {"vocabulary": ["<PAD>", "<UNK>"], "vocabulary_limit": cap})
        torch.save({"fixture": torch.tensor([1])}, run_dir / "model.pt")
        return run_dir

    def execute(self, train_fn=None, resume=False):
        specs = run.expand_matrix(self.config)
        plan = plan_conditions(specs, self.config, self.audit, self.metadata, run.continuation_settings)
        inputs = {"frames": {name: stats["sha256"] for name, stats in self.audit["datasets"][self.dataset]["frames"].items()}}
        with PersistentBatch(self.batch_dir, plan, self.config, self.audit, self.provenance, train_fn or self.fake_train,
                             resume=resume) as batch, \
             patch.object(run, "load_training_data", return_value=(self.real, self.validation)), \
             redirect_stdout(StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            cache = {}
            for spec in specs:
                run.run_experiment({**spec, **self.metadata, "input_fingerprints": inputs}, self.config, cache, batch.execute)
        return self.batch_dir / "manifest.json"

    def freeze_fixture(self, dataset="CLINC150", mode="labeled", with_provenance=False):
        if dataset != self.dataset:
            self.config["datasets"] = [dataset]
            self.config["data"] = {dataset: self.config["data"].pop(self.dataset)}
            self.audit["datasets"][dataset] = self.audit["datasets"].pop(self.dataset)
            self.dataset = dataset
        test = self.root / "test.parquet"
        if mode == "submission" or dataset == "SST-2":
            pd.DataFrame({"sentence": ["held red", "held blue"], "idx": [0, 1], "label": [-1, -1]}).to_parquet(test)
            test_spec = {"mode": mode, "path": str(test), "text_column": "sentence", "label_column": "label", "id_column": "idx"}
        else:
            self.real.assign(text=["held red", "held blue"]).to_parquet(test)
            test_spec = {"mode": mode, "path": str(test), "text_column": "text", "label_column": "intent"}
        if with_provenance:
            evidence = self.root / "scoring_provenance.json"
            atomic_json(evidence, {"output_sha256": sha256(test), "model_test_evaluation_performed": False})
            test_spec["provenance_file"] = str(evidence)
        draft = json.loads((run.DEFAULT_CONFIG.parent / "protocol.json").read_text())
        draft.update(datasets=[dataset], evaluation={dataset: test_spec})
        config_path, draft_path = self.root / "matrix.json", self.root / "draft.json"
        atomic_json(config_path, self.config)
        atomic_json(draft_path, draft)
        directory = self.root / "protocol"
        with patch.object(run, "preflight", return_value=self.audit), patch("Training.device.require_cuda"):
            snapshot = protocol.freeze(config_path, draft_path, directory, approve=True)
        self.provenance = capture()
        self.metadata = {"reproducibility": self.provenance,
                         **protocol.authorize_batch(directory, self.config, self.audit, self.provenance)}
        return directory, snapshot

    def test_pause_between_runs_keeps_finished_stage_and_stops_before_next(self):
        def finish_then_pause(*args, **kwargs):
            saved = self.fake_train(*args, **kwargs)
            PauseControl(self.batch_dir).request("run")
            return saved

        with self.assertRaises(TrainingPaused):
            self.execute(train_fn=finish_then_pause)
        state = json.loads((self.batch_dir / "manifest.json").read_text())
        self.assertEqual(sum(e["status"] == "completed" for e in state["conditions"].values()), 1)
        self.assertEqual(len(self.calls), 1)
        with self.assertRaises(TrainingPaused):
            self.execute()
        self.execute(resume=True)
        self.assertEqual(len(self.calls), 12)
        self.assertFalse((self.batch_dir / "PAUSE.json").exists())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for in-run continuation recovery")
    def test_paused_continuation_reuses_its_parent_and_finishes_same_budget(self):
        for version in ("fake-replay-control", "fake-finetuned"):
            with self.subTest(version=version):
                self._assert_continuation_resume(version)

    def _assert_continuation_resume(self, version):
        self.config["classifiers"] = ["transformer-encoder"]
        baseline_dir = self.root / f"uninterrupted-{version}"
        self.batch_dir = baseline_dir
        baseline_path = self.execute(train_fn=train)
        baseline = json.loads(baseline_path.read_text())
        self.batch_dir = self.root / f"paused-{version}"
        stop_once = True
        old_point = None
        original_step = torch.optim.SGD.step

        def train_with_pause(frame, validation, params, **kwargs):
            nonlocal stop_once, old_point
            if params["version"] != version or not stop_once:
                return train(frame, validation, params, **kwargs)
            stop_once = False
            updates = []

            def step(optimizer, *a, **k):
                nonlocal old_point
                result = original_step(optimizer, *a, **k)
                updates.append(1)
                if len(updates) == 2:
                    state = json.loads((self.batch_dir / "manifest.json").read_text())
                    item = next(e for e in state["conditions"].values()
                                if e["identity"]["version"] == version and e["identity"]["seed"] == params["seed"])
                    old_point = deepcopy(item["checkpoint"])
                    PauseControl(self.batch_dir).request("update")
                return result

            with patch.object(torch.optim.SGD, "step", step):
                return train(frame, validation, params, **kwargs)

        with self.assertRaises(TrainingPaused):
            self.execute(train_fn=train_with_pause)
        paused = json.loads((self.batch_dir / "manifest.json").read_text())
        items = [e for e in paused["conditions"].values() if e["status"] == "paused"]
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["checkpoint"]["updates"], 2)
        self.assertTrue(Path(items[0]["checkpoint"]["path"]).is_file())
        if version == "fake-replay-control":
            # Simulate death after atomic point publication but before its manifest callback.
            items[0]["checkpoint"] = old_point
            items[0]["status"] = "running"
            atomic_json(self.batch_dir / "manifest.json", paused)
        resumed_path = self.execute(train_fn=train, resume=True)
        resumed = json.loads(resumed_path.read_text())
        for cid, entry in baseline["conditions"].items():
            other = resumed["conditions"][cid]
            self.assertEqual(other["status"], "completed")
            before = torch.load(Path(entry["run_dir"]) / "model.pt", map_location="cpu", weights_only=True)
            after = torch.load(Path(other["run_dir"]) / "model.pt", map_location="cpu", weights_only=True)
            for name in before:
                torch.testing.assert_close(before[name], after[name], rtol=0, atol=0)
            first = json.loads((Path(entry["run_dir"]) / "config.json").read_text())
            second = json.loads((Path(other["run_dir"]) / "config.json").read_text())
            self.assertEqual(first["training_updates"], second["training_updates"])
            self.assertEqual(first.get("parent_condition_id"), second.get("parent_condition_id"))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for checkpoint integrity fixtures")
    def test_missing_or_changed_checkpoint_never_silently_restarts_stage(self):
        def pause_initial(frame, validation, params, **kwargs):
            kwargs["pause_requested"] = lambda: True
            return train(frame, validation, params, **kwargs)

        with self.assertRaises(TrainingPaused):
            self.execute(train_fn=pause_initial)
        state = json.loads((self.batch_dir / "manifest.json").read_text())
        item = next(e for e in state["conditions"].values() if e["status"] == "paused")
        path = Path(item["checkpoint"]["path"])
        original = path.read_bytes()
        path.unlink()
        with self.assertRaisesRegex(ValueError, "checkpoint is missing"):
            self.execute(train_fn=train, resume=True)
        path.write_bytes(original)
        payload = torch.load(path, map_location="cpu", weights_only=True)
        next(iter(payload["model"].values())).add_(1)
        torch.save(payload, path)  # Valid ZIP/binding, but a different state at the same cursor.
        with self.assertRaisesRegex(ValueError, "changed or rolled back"):
            self.execute(train_fn=train, resume=True)
        path.write_bytes(original)
        self.execute(train_fn=train, resume=True)

    def test_batch_resume_reuses_verified_stages_and_shared_parents(self):
        manifest_path = self.execute()
        self.assertEqual(len(self.calls), 12)
        self.execute()
        self.assertEqual(len(self.calls), 12)
        manifest = json.loads(manifest_path.read_text())
        self.assertTrue(all(e["status"] == "completed" for e in manifest["conditions"].values()))
        configs = [json.loads((Path(e["run_dir"]) / "config.json").read_text()) for e in manifest["conditions"].values()]
        for seed in [42, 43, 44]:
            branches = [c for c in configs if c["seed"] == seed and c["version"] in ("fake-finetuned", "fake-replay-control")]
            self.assertEqual(branches[0]["parent_condition_id"], branches[1]["parent_condition_id"])
        self.assertTrue((self.batch_dir / "source.zip").is_file())
        self.assertTrue((self.batch_dir / "environment.lock.txt").is_file())

    def test_failed_stage_is_recorded_and_restart_does_not_repeat_completed_work(self):
        self.fail_once = True
        with self.assertRaisesRegex(RuntimeError, "interruption"):
            self.execute()
        manifest = json.loads((self.batch_dir / "manifest.json").read_text())
        self.assertTrue(any(e["status"] == "failed" for e in manifest["conditions"].values()))
        self.execute()
        self.assertEqual(len(self.calls), 13)

    def test_changed_artifacts_and_settings_are_not_reused(self):
        manifest_path = self.execute()
        manifest = json.loads(manifest_path.read_text())
        entry = next(iter(manifest["conditions"].values()))
        path = Path(entry["run_dir"]) / "metrics.json"
        path.write_text(path.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "artifacts changed"):
            self.execute()
        self.config["defaults"]["learning_rate"] = 0.002
        with self.assertRaisesRegex(ValueError, "changed"):
            self.execute()

    def test_atomic_publication_before_manifest_update_is_recovered(self):
        path = self.execute()
        manifest = json.loads(path.read_text())
        entry = next(iter(manifest["conditions"].values()))
        entry["status"] = "running"
        entry.pop("artifacts")
        atomic_json(path, manifest)
        self.execute()
        self.assertEqual(len(self.calls), 12)
        self.assertTrue(json.loads(path.read_text())["conditions"][entry["condition_id"]]["recovered"])

    def test_duplicate_seed_detection_and_paired_summary(self):
        path = self.execute()
        records, _ = results.load_records([path], phase="development")
        summary = results.summarize(records)
        self.assertEqual(len(summary["groups"]), 4)
        self.assertEqual(len(summary["paired_differences"]), 2)
        self.assertTrue(all(g["macro_f1"]["n"] == 3 for g in summary["groups"]))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            results.load_records([path, path], phase="development")
        records, duplicates = results.load_records([path, path], phase="development", duplicates="deduplicate-identical")
        self.assertEqual(len(records), 12)
        self.assertEqual(len(duplicates), 12)
        with self.assertRaisesRegex(ValueError, "No completed final"):
            results.load_records([path])
        branches = [r for r in records if r["version"] in ("fake-finetuned", "fake-replay-control")]
        branches[0]["config"]["parent_condition_id"] = "wrong"
        with self.assertRaisesRegex(ValueError, "parent"):
            results.summarize(branches)

    def test_batch_lock_and_runtime_changes_fail_without_overwriting(self):
        path = self.execute()
        lock = self.batch_dir / ".lock"
        lock.touch()
        with self.assertRaisesRegex(RuntimeError, "locked"):
            self.execute()
        lock.unlink()
        self.provenance["python"] = "different-runtime"
        with self.assertRaisesRegex(ValueError, "runtime changed"):
            self.execute()
        self.assertTrue(path.is_file())

    def test_unmatched_and_single_seed_statistics_are_explicit(self):
        path = self.execute()
        records, _ = results.load_records([path], phase="development")
        partial = [row for row in records if row["seed"] == 42 and row["version"] == "real"]
        summary = results.summarize(partial)
        self.assertIsNone(summary["groups"][0]["accuracy"]["sample_sd"])
        self.assertEqual(len(summary["unpaired"]), 1)

    def test_freeze_is_explicit_and_hidden_labels_cannot_be_scored(self):
        with self.assertRaisesRegex(ValueError, "approve"):
            protocol.freeze("absent", "absent", self.root / "protocol")
        with self.assertRaisesRegex(ValueError, "hidden test labels"):
            self.freeze_fixture("SST-2", "labeled")

    def test_protocol_detects_changed_grid_inputs_and_archive(self):
        directory, snapshot = self.freeze_fixture()
        protocol.load_frozen(directory)
        altered = deepcopy(self.config)
        altered["defaults"]["epochs"] = 2
        with self.assertRaisesRegex(ValueError, "matrix"):
            protocol.authorize_batch(directory, altered, self.audit, self.provenance)
        altered_audit = deepcopy(self.audit)
        altered_audit["datasets"][self.dataset]["frames"]["validation"]["sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "datasets"):
            protocol.authorize_batch(directory, self.config, altered_audit, self.provenance)
        with (directory / "source.zip").open("ab") as file:
            file.write(b"changed")
        with self.assertRaisesRegex(ValueError, "archive"):
            protocol.load_frozen(directory)

    def test_scoring_provenance_is_pinned_before_test_inference(self):
        directory, snapshot = self.freeze_fixture(with_provenance=True)
        manifest = self.execute()
        selection_path = self.root / "selection.json"
        evaluate.select_models(manifest, directory, selection_path)
        evidence = Path(snapshot["evaluation"][self.dataset]["provenance_file"])
        self.assertEqual(snapshot["evaluation"][self.dataset]["provenance_sha256"], sha256(evidence))
        evidence.write_text(evidence.read_text() + " ")
        with patch.object(evaluate, "require_cuda"), self.assertRaisesRegex(ValueError, "scoring provenance changed"):
            evaluate.evaluate_selection(selection_path, self.dataset, self.root / "test-results")

    def test_selection_is_validation_only_and_requires_complete_replication(self):
        self.config["hyperparameters"]["tokenizer_params"].append({"vocabulary_limit": 20})
        directory, snapshot = self.freeze_fixture()
        manifest = self.execute()
        with patch.object(pd, "read_parquet", side_effect=AssertionError("selection must not read test data")):
            selection = evaluate.select_models(manifest, directory, self.root / "selection.json")
        self.assertEqual(len(selection["runs"]), 12)
        self.assertEqual(selection["decisions"][0]["settings"]["tokenizer_params"]["vocabulary_limit"], 20)
        evaluate.load_selection(self.root / "selection.json")
        state = json.loads(manifest.read_text())
        next(iter(state["conditions"].values()))["status"] = "failed"
        atomic_json(manifest, state)
        with self.assertRaisesRegex(ValueError, "completed matrix"):
            evaluate.select_models(manifest, directory, self.root / "second.json")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for held-out fixture inference")
    def test_end_to_end_test_evaluation_is_separate_and_locked(self):
        directory, _ = self.freeze_fixture()
        manifest = self.execute(train_fn=train)
        selection_path = self.root / "selection.json"
        selection = evaluate.select_models(manifest, directory, selection_path)
        before = {row["run_dir"]: (Path(row["run_dir"]) / "metrics.json").read_bytes() for row in selection["runs"]}
        output = self.root / "test-results"
        result = evaluate.evaluate_selection(selection_path, self.dataset, output)
        self.assertEqual(result["mode"], "labeled")
        self.assertEqual(len(result["runs"]), 12)
        records = results.evaluation_records(output / "evaluation.json")
        self.assertEqual(len(results.summarize(records)["groups"]), 4)
        self.assertTrue(all(r["split"] == "test" for r in records))
        for path, content in before.items():
            self.assertEqual((Path(path) / "metrics.json").read_bytes(), content)
        with self.assertRaisesRegex(ValueError, "already completed"):
            evaluate.evaluate_selection(selection_path, self.dataset, self.root / "another-test")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for prediction export")
    def test_sst_hidden_labels_export_predictions_but_never_fake_metrics(self):
        directory, _ = self.freeze_fixture("SST-2", "submission")
        manifest = self.execute(train_fn=train)
        selection_path = self.root / "selection.json"
        evaluate.select_models(manifest, directory, selection_path)
        output = self.root / "submission"
        result = evaluate.evaluate_selection(selection_path, "SST-2", output)
        self.assertTrue(all("metrics_file" not in row for row in result["runs"]))
        table = pd.read_csv(output / result["runs"][0]["predictions_file"], sep="\t")
        self.assertEqual(list(table.columns), ["index", "prediction"])
        self.assertEqual(table["index"].tolist(), [0, 1])
        self.assertTrue(table["prediction"].isin([0, 1]).all())
        with self.assertRaisesRegex(ValueError, "no local test scores"):
            results.evaluation_records(output / "evaluation.json")
        evidence = self.root / "official_fixture.txt"
        evidence.write_text("Toy benchmark evidence for software testing, not a real submission.")
        scores_path = self.root / "scores.json"
        scores = {"source": "fixture", "evidence_file": evidence.name,
                  "scores": [{"condition_id": row["condition_id"], "accuracy": 0.5} for row in result["runs"]]}
        atomic_json(scores_path, scores)
        scored = self.root / "external-scores"
        evaluate.import_external_scores(output / "evaluation.json", scores_path, scored)
        summary = results.summarize(results.evaluation_records(scored / "evaluation.json"))
        self.assertTrue(all(row["accuracy"]["n"] == 3 for row in summary["groups"]))
        self.assertTrue(all(row["macro_f1"]["n"] == 0 and row["macro_f1"]["mean"] is None for row in summary["groups"]))
        scores["scores"].pop()
        atomic_json(scores_path, scores)
        with self.assertRaisesRegex(ValueError, "every exported"):
            evaluate.import_external_scores(output / "evaluation.json", scores_path, self.root / "invalid-scores")


if __name__ == "__main__":
    unittest.main()
