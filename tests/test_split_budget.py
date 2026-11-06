import tempfile
import unittest
from pathlib import Path

from project import run_split_budget as split


class SplitBudgetTests(unittest.TestCase):
    def test_protocol_is_exactly_the_original_with_second_seed_and_new_name(self):
        base = split.v2.load_protocol()
        protocol = split.split_protocol()
        self.assertEqual(protocol["protocol_version"], split.VERSION)
        self.assertEqual(protocol["split"]["seed"], 20261104)
        protocol["protocol_version"] = base["protocol_version"]
        protocol["split"]["seed"] = base["split"]["seed"]
        self.assertEqual(protocol, base)

    def test_overlap_counts_moved_examples_and_rejects_changed_corpus(self):
        old = {"train_ids": ["a", "b", "c"], "test_ids": ["d", "e"], "split_seed": 20261012}
        new = {"train_ids": ["b", "c", "d"], "test_ids": ["a", "e"], "split_seed": 20261104}
        counts = split.split_overlap(old, new)
        self.assertEqual([counts[k] for k in ("old_train_new_train", "old_train_new_test",
                                              "old_test_new_train", "old_test_new_test")], [2, 1, 1, 1])
        for invalid in (dict(new, test_ids=["a", "f"]), dict(old, split_seed=20261104),
                        dict(new, train_ids=["a", "b", "c", "d"])):
            with self.assertRaises(ValueError):
                split.split_overlap(old, invalid)

    def test_reference_output_cannot_be_nested(self):
        with tempfile.TemporaryDirectory() as temp:
            ref = Path(temp)
            out = ref / "accidental_nested_run"
            with self.assertRaisesRegex(ValueError, "outside the original"):
                split.main(["--dataset", "sms", "--data", str(ref / "input"),
                            "--reference", str(ref), "--output", str(out)])
            self.assertFalse(out.exists())
