"""Bounded supplement generation with mocked Ollama, no held-out text access."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pandas as pd

from Scripts.DataGeneration import supplements


class SupplementGenerationTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.settings = {"name": "AG-News", "labels": ["left", "right"], "definitions": ["left meaning", "right meaning"]}
        self.spec = {"version": "test-v1", "dataset": "AG-News", "model": "qwen3.5:9b",
                     "seed": 42, "temperature": 0.8, "examples_per_class": 2, "batch_size": 2,
                     "max_retries": 1, "max_characters": 100, "max_words": 20,
                     "instructions": "Only test examples.", "styles": ["short"],
                     "coverage": {"0": ["left task"], "1": ["right task"]}}
        self.spec_path = self.root / "spec.json"
        self.spec_path.write_text(json.dumps(self.spec))
        data = self.root / "Data/AG-News"
        (data / "synthetic_train_with_definition").mkdir(parents=True)
        self.real = pd.DataFrame({"text": ["real one", "real two"], "label": [0, 1]})
        self.real.to_parquet(data / "train-00000-of-00001.parquet")
        pd.DataFrame({"text": ["replay one", "replay two"], "label": [0, 1]}).to_parquet(
            data / "synthetic_train_with_definition/data.parquet")
        self.output = self.root / "supplement"
        self.calls = 0

    def fake_chat(self, **kwargs):
        self.calls += 1
        count = kwargs["format"]["properties"]["examples"]["minItems"]
        content = {"examples": [{"text": f"fresh batch {self.calls} item {i}", "label_cue": "test clue"} for i in range(count)]}
        return SimpleNamespace(message=SimpleNamespace(content=json.dumps(content)))

    def generate(self, resume=False):
        with patch.object(supplements, "PROJECT_ROOT", self.root), \
             patch.dict(supplements.SPECS, {"AG-News": self.spec_path}), \
             patch.object(supplements, "import_module", return_value=SimpleNamespace(SETTINGS=self.settings)), \
             patch.object(supplements, "training_partition", return_value=(self.real, None)), \
             patch.object(supplements, "require_cuda"), \
             patch.object(supplements.ollama, "list", return_value=SimpleNamespace(models=[SimpleNamespace(model=self.spec["model"], digest="test-digest")])), \
             patch.object(supplements.ollama, "generate"), \
             patch.object(supplements.ollama, "ps", return_value=SimpleNamespace(models=[SimpleNamespace(model=self.spec["model"], size=10, size_vram=10)])), \
             patch.object(supplements.ollama, "chat", side_effect=self.fake_chat), redirect_stdout(StringIO()):
            return supplements.generate("AG-News", self.output, generate=True, resume=resume)

    def test_plan_is_no_inference(self):
        with patch.dict(supplements.SPECS, {"AG-News": self.spec_path}), \
             patch.object(supplements, "import_module", return_value=SimpleNamespace(SETTINGS=self.settings)), \
             patch.object(supplements.ollama, "chat") as chat, redirect_stdout(StringIO()):
            plan = supplements.generate("AG-News", self.output)
        chat.assert_not_called()
        self.assertEqual(plan["total_examples"], 4)
        self.assertFalse(self.output.exists())

    def test_export_is_balanced_unique_and_keeps_review_fields_separate(self):
        self.generate()
        frame = pd.read_parquet(self.output / "data.parquet")
        self.assertEqual(list(frame.columns), ["text", "label"])
        self.assertEqual(frame.label.value_counts().to_dict(), {0: 2, 1: 2})
        config = json.loads((self.output / "config.json").read_text())
        self.assertEqual(config["status"], "completed_unreviewed")
        self.assertFalse(config["semantic_review_performed"])
        self.assertFalse(config["validation_and_test_used_for_generation"])
        self.assertEqual(len(json.loads((self.output / "candidates.json").read_text())), 4)
        before_calls = self.calls
        self.generate(resume=True)
        self.assertEqual(self.calls, before_calls)
        with self.assertRaises(FileExistsError):
            self.generate()

    def test_resume_rejects_changed_spec(self):
        self.generate()
        self.spec["seed"] = 43
        self.spec_path.write_text(json.dumps(self.spec))
        with self.assertRaisesRegex(ValueError, "changed"):
            self.generate(resume=True)

    def test_filters_training_overlap_duplicates_and_invalid_text(self):
        rows = ["real one", "new text!", "NEW TEXT.", "left: label annotation"]
        payload = json.dumps({"examples": [{"text": text, "label_cue": "cue"} for text in rows]})
        accepted, reasons = supplements.valid_candidates(payload, 4, self.spec, self.settings, {"real one"}, set())
        self.assertEqual([row["text"] for row in accepted], ["new text!"])
        self.assertEqual(reasons, {"training_overlap": 1, "generated_duplicate": 1, "invalid_text": 1})

    def test_gpu_offload_is_rejected(self):
        model = SimpleNamespace(model=self.spec["model"], size=10, size_vram=5)
        with patch.object(supplements.ollama, "ps", return_value=SimpleNamespace(models=[model])):
            with self.assertRaisesRegex(RuntimeError, "GPU-resident"):
                supplements.assert_gpu_model(self.spec["model"])


if __name__ == "__main__":
    unittest.main()
