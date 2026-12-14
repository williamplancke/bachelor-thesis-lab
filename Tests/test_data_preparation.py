"""Public SST-2 alignment uses exact text/known validation labels, not prediction."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from Scripts.DataPreparation import sst2_test


class ScoringPreparationTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.validation = self.root / "validation.parquet"
        self.hidden = self.root / "hidden.parquet"
        pd.DataFrame({"sentence": ["good film", "bad film"], "label": [1, 0]}).to_parquet(self.validation)
        pd.DataFrame({"idx": [10, 20], "sentence": ["A nice movie", "A bad movie"], "label": [-1, -1]}).to_parquet(self.hidden)
        (self.root / "sentiment-dev").write_text("GOOD film\t1\nbad film\t0\n")
        # Reversed source order proves that matching is by sentence, not row number.
        (self.root / "sentiment-test").write_text("a bad movie\t0\na nice movie\t1\n")

    def prepare(self):
        return sst2_test.prepare(self.root, self.validation, self.hidden, self.root / "evaluation", expected_hashes={})

    def test_exact_alignment_preserves_original_test_and_orders(self):
        before = self.hidden.read_bytes()
        report = self.prepare()
        frame = pd.read_parquet(self.root / "evaluation/test_labeled.parquet")
        self.assertEqual(frame.label.tolist(), [1, 0])
        self.assertEqual(frame.idx.tolist(), [10, 20])
        self.assertEqual(frame.sentence.tolist(), ["A nice movie", "A bad movie"])
        self.assertEqual(self.hidden.read_bytes(), before)
        self.assertEqual(report["validation_label_mismatches"], 0)
        self.assertFalse(report["model_test_evaluation_performed"])
        with self.assertRaises(FileExistsError):
            self.prepare()

    def test_source_disagreement_with_known_validation_fails(self):
        (self.root / "sentiment-dev").write_text("good film\t0\nbad film\t1\n")
        with self.assertRaisesRegex(ValueError, "disagrees"):
            self.prepare()
        self.assertFalse((self.root / "evaluation").exists())

    def test_unmatched_and_ambiguous_test_sources_fail(self):
        for content in ("a different movie\t0\na nice movie\t1\n",
                        "a bad movie\t0\na bad movie\t1\n"):
            with self.subTest(content=content):
                (self.root / "sentiment-test").write_text(content)
                with self.assertRaises(ValueError):
                    self.prepare()

    def test_hidden_or_invalid_source_labels_fail(self):
        for label in (-1, 2):
            with self.subTest(label=label):
                (self.root / "sentiment-test").write_text(f"a bad movie\t{label}\na nice movie\t1\n")
                with self.assertRaises(ValueError):
                    self.prepare()

    def test_checksum_guard_refuses_unpinned_sources(self):
        with self.assertRaisesRegex(ValueError, "Unexpected source bytes"):
            sst2_test.prepare(self.root, self.validation, self.hidden, self.root / "evaluation")


if __name__ == "__main__":
    unittest.main()
