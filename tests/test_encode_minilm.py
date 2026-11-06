import csv
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from project.encode_minilm import DIMENSION, clean_text, encode_partition, split_texts


class CorpusTests(unittest.TestCase):
    def make_corpus(self, folder, texts):
        data, split_path = folder / "input.csv", folder / "split.json"
        partitions = {"train": list(reversed(range(len(texts) - 1))), "test": [len(texts) - 1]}
        with data.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["id", "text"])  # Features must not require gold.
            writer.writerows(enumerate(texts))
        split = {"records": []}
        for name, positions in partitions.items():
            split[name + "_ids"] = [str(i) for i in positions]
            for i in positions:
                split["records"].append({"id": str(i), "partition": name,
                    "raw_text_sha256": hashlib.sha256(texts[i].encode()).hexdigest(),
                    "clean_text_sha256": hashlib.sha256(clean_text(texts[i]).encode()).hexdigest()})
        split_path.write_text(json.dumps(split), encoding="utf-8")
        return data, split_path

    def test_only_text_and_ids_in_saved_order(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = self.make_corpus(Path(folder), ["Three small words!", "Fourth & fifth here", "Last held out."])
            parts = split_texts(*paths)
            self.assertEqual(parts["train"], (["1", "0"], ["fourth   fifth here", "three small words!"]))
            self.assertEqual(parts["test"], (["2"], ["last held out."]))

    def test_cross_partition_duplicate_after_cleaning(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = self.make_corpus(Path(folder), ["ONE two Three", "one two three"])
            with self.assertRaisesRegex(ValueError, "overlaps"):
                split_texts(*paths)

    def test_changed_raw_text_with_same_cleaned_text(self):
        with tempfile.TemporaryDirectory() as folder:
            data, split = self.make_corpus(Path(folder), ["ONE two Three", "different text here"])
            data.write_text(data.read_text(encoding="utf-8").replace("ONE", "one"), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "record disagrees"):
                split_texts(data, split)

    def test_encoder_masks_padding_and_restores_row_order(self):
        if importlib.util.find_spec("torch") is None:
            self.skipTest("encoder runtime unavailable")
        import torch

        class Batch(dict):
            def to(self, device):
                return self

        def tokenize(texts, **kwargs):
            self.assertEqual(kwargs["max_length"], 256)
            lengths = [len(t) for t in texts]
            width = max(lengths)
            mask = torch.tensor([[1] * n + [0] * (width - n) for n in lengths])
            return Batch(attention_mask=mask)

        def model(attention_mask):
            rows, cols = attention_mask.shape
            hidden = torch.zeros((rows, cols, DIMENSION), dtype=torch.float32)
            hidden[:, :, 0] = 1
            hidden[:, :, 1] = torch.arange(cols, dtype=torch.float32)
            return SimpleNamespace(last_hidden_state=hidden)

        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "test.npy"
            texts = ["abcd", "a", "abc"]
            encode_partition(texts, output, tokenize, model, "cpu", 2, torch)
            got = np.load(output, allow_pickle=False)
            expected = np.array([[1, (len(t) - 1) / 2] for t in texts])
            expected /= np.linalg.norm(expected, axis=1, keepdims=True)
            self.assertEqual(got.shape, (3, 384))
            np.testing.assert_allclose(got[:, :2], expected, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
