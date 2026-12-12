"""Frequency-based vocabulary selection and frozen inference behavior."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from Architecture.Tokenizers.WordTokenizer import Tokenizer


class WordTokenizerTests(unittest.TestCase):
    def fit_tokenizer(self, texts, limit=4):
        tokenizer = Tokenizer(vocabulary_limit=limit)
        for text in texts:
            tokenizer.encode(tokenizer.prepare_input(text))
        tokenizer.fit()
        tokenizer.freeze_vocabulary()
        return tokenizer

    def test_counts_include_known_words_and_words_seen_after_capacity(self):
        tokenizer = Tokenizer(vocabulary_limit=3)
        tokenizer.encode(["early", "late", "late", "late", "early"])
        self.assertEqual(tokenizer.word_frequency, {"early": 2, "late": 3})
        self.assertFalse(tokenizer.frozen_vocabulary)
        tokenizer.fit()
        self.assertEqual(tokenizer.vocabulary, ["<PAD>", "<UNK>", "late"])
        tokenizer.freeze_vocabulary()
        self.assertEqual(tokenizer.encode(["early", "late"]), [1, 2])

    def test_most_frequent_words_not_first_words(self):
        tokenizer = self.fit_tokenizer(["rare first", "common common frequent", "frequent common"])
        self.assertEqual(tokenizer.vocabulary, ["<PAD>", "<UNK>", "common", "frequent"])
        self.assertEqual(tokenizer.encode(["rare", "common", "frequent"]), [1, 2, 3])

    def test_order_independent_selection_and_alphabetical_ties(self):
        texts = ["zebra zebra ant", "bee bee ant"]
        first = self.fit_tokenizer(texts)
        second = self.fit_tokenizer(list(reversed(texts)))
        self.assertEqual(first.vocabulary, ["<PAD>", "<UNK>", "ant", "bee"])
        self.assertEqual(first.vocabulary, second.vocabulary)
        self.assertEqual(first.encode(["ant", "bee", "zebra"]), second.encode(["ant", "bee", "zebra"]))

    def test_nonpositive_limits_keep_all_words(self):
        for limit in (-1, 0):
            with self.subTest(limit=limit):
                tokenizer = self.fit_tokenizer(["zebra ant ant bee"], limit)
                self.assertEqual(tokenizer.vocabulary, ["<PAD>", "<UNK>", "ant", "bee", "zebra"])

    def test_special_tokens_and_empty_corpus(self):
        for limit in (2, 4):
            with self.subTest(limit=limit):
                tokenizer = self.fit_tokenizer([], limit)
                self.assertEqual(tokenizer.vocabulary, ["<PAD>", "<UNK>"])
                self.assertEqual(tokenizer.encode(["missing"]), [1])
        tokenizer = self.fit_tokenizer(["hello hello"], 2)
        self.assertEqual(tokenizer.vocabulary, ["<PAD>", "<UNK>"])
        with self.assertRaises(ValueError):
            Tokenizer(vocabulary_limit=1)

    def test_validation_cannot_change_vocabulary_or_counts(self):
        tokenizer = self.fit_tokenizer(["happy customer sad customer"])
        before = deepcopy(tokenizer.__dict__)
        tokenizer.encode(tokenizer.prepare_input("visitor visitor happy"))
        tokenizer.fit()
        self.assertEqual(tokenizer.__dict__, before)

    def test_save_load_preserves_ids_and_freezes_vocabulary(self):
        tokenizer = self.fit_tokenizer(["happy customer sad customer"])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "tokenizer.json"
            tokenizer.save(path)
            restored = Tokenizer.load(path)
        self.assertTrue(restored.frozen_vocabulary)
        self.assertEqual(restored.vocabulary, tokenizer.vocabulary)
        self.assertEqual(restored.encode(["customer", "happy", "unseen"]),
                         tokenizer.encode(["customer", "happy", "unseen"]))

    def test_lookup_index_tracks_fitted_and_loaded_vocabulary(self):
        tokenizer = Tokenizer(vocabulary_limit=10000)
        tokenizer.encode(["early", "late", "late"])
        tokenizer.fit()
        tokenizer.freeze_vocabulary()
        expected = {token: index for index, token in enumerate(tokenizer.vocabulary)}
        self.assertEqual(tokenizer.token_to_id, expected)
        self.assertEqual(tokenizer.encode(["late", "early"]), [2, 3])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "tokenizer.json"
            tokenizer.save(path)
            restored = Tokenizer.load(path)
        self.assertEqual(restored.token_to_id, expected)

    def test_legacy_vocabulary_preserves_saved_order(self):
        tokenizer = Tokenizer(vocabulary=["<PAD>", "<UNK>", "zebra", "ant"], vocabulary_limit=4)
        tokenizer.freeze_vocabulary()
        tokenizer.fit()
        self.assertEqual(tokenizer.encode(["zebra", "ant", "unknown"]), [2, 3, 1])


if __name__ == "__main__":
    unittest.main()
