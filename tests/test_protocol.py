"""Synthetic protocol checks: these tests never inspect benchmark labels."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from project.run_experiments import (
    QueryOracle, clean_text, feature_frame, global_label_metrics,
    grouped_split, partition_indices, random_order, training_targets, train_predict,
)


class ProtocolTests(unittest.TestCase):
    def synthetic_features(self):
        return pd.DataFrame({"id": [str(i) for i in range(30)], "cid": range(30),
                             "text": [f"duplicate sentence group {i // 2}" for i in range(30)]})

    def test_cleaner_matches_author_corner_cases(self):
        self.assertIsNone(clean_text("too short"))
        self.assertEqual(clean_text("FREE £100 offer!!!"), "free 100 offer!!!")
        self.assertEqual(clean_text("One  two"), "one  two")

    def test_duplicate_group_split_never_crosses_boundary(self):
        features = self.synthetic_features()
        train, test = grouped_split(features)
        self.assertFalse(set(features.iloc[train].text) & set(features.iloc[test].text))
        np.testing.assert_array_equal(train, grouped_split(features)[0])
        with self.assertRaises(ValueError):
            grouped_split(features.assign(label=0))

    def test_feature_interface_removes_all_labels(self):
        frame = self.synthetic_features().assign(label=1, expected_label=1)
        self.assertEqual(list(feature_frame(frame)), ["id", "cid", "text"])
        with self.assertRaises(ValueError):
            random_order(frame, 1)

    def test_official_split_retained_and_training_overlap_removed(self):
        features = pd.DataFrame({"id": ["a", "b", "c", "d"], "cid": range(4),
                                 "text": ["shared cleaned text", "train only text",
                                          "shared cleaned text", "test only text"]})
        train, test, excluded, _ = partition_indices(features, ["train", "train", "test", "test"])
        self.assertEqual(train.tolist(), [1])
        self.assertEqual(test.tolist(), [2, 3])
        self.assertEqual(excluded.tolist(), [0])

    def test_queries_charge_unique_training_ids_at_first_reveal(self):
        with tempfile.TemporaryDirectory() as temp:
            ledger = Path(temp) / "queries.jsonl"
            oracle = QueryOracle({"train_a": 0, "train_b": 1}, ledger, 7)
            self.assertEqual(oracle.query(["train_a"], purpose="first", checkpoint=1), {"train_a": 0})
            self.assertEqual(len(ledger.read_text().splitlines()), 1)
            oracle.query(["train_a", "train_b", "train_b"], purpose="reuse", checkpoint=2)
            self.assertEqual(oracle.query_count, 2)
            entries = [json.loads(x) for x in ledger.read_text().splitlines()]
            self.assertEqual([x["cumulative_unique_queries"] for x in entries], [1, 2])
            self.assertEqual(entries[0]["purpose"], "first")
            with self.assertRaises(ValueError):
                oracle.query(["heldout_test"], purpose="invalid", checkpoint=3)
            self.assertEqual(oracle.query_count, 2)

    def test_random_queries_are_nested_and_reproducible(self):
        features = self.synthetic_features()
        order = random_order(features, 7)
        np.testing.assert_array_equal(order, random_order(features, 7))
        self.assertEqual(len(np.unique(order)), len(features))
        self.assertTrue(set(order[:5]).issubset(set(order[:10])))

    def test_gold_replaces_pseudo_and_uncovered_examples_stay_excluded(self):
        weak = np.array([0, 1, -1, 0, -1])
        gold = {0: 1, 2: 0}
        positions, labels, weights, detail = training_targets(weak, gold, "Weak+Gold")
        self.assertEqual(positions.tolist(), [0, 2, 1, 3])
        self.assertEqual(labels.tolist(), [1, 0, 1, 0])
        self.assertNotIn(4, positions)
        self.assertEqual(len(set(positions)), len(positions))
        self.assertAlmostEqual(weights[:2].sum(), 0.5)
        self.assertAlmostEqual(weights[2:].sum(), 0.5)
        self.assertEqual(detail["n_gold"], 2)
        direct = training_targets(weak, gold, "Direct")
        self.assertEqual(direct[0].tolist(), [0, 2])
        self.assertAlmostEqual(direct[2].sum(), 1.0)
        original_weak = training_targets(weak, gold, "Weak")
        self.assertEqual(original_weak[0].tolist(), [0, 1, 3])
        self.assertEqual(original_weak[1].tolist(), [0, 1, 0])

    def test_one_class_and_empty_training_have_explicit_behavior(self):
        train = csr_matrix(np.eye(4))
        test = csr_matrix(np.ones((2, 4)))
        prediction, detail = train_predict(train, test, np.full(4, -1), {0: 1}, "Direct")
        self.assertEqual(prediction.tolist(), [1, 1])
        self.assertEqual(detail["classifier_status"], "one_class_constant")
        prediction, detail = train_predict(train, test, np.full(4, -1), {}, "Weak")
        self.assertEqual(prediction.tolist(), [-1, -1])
        self.assertEqual(detail["classifier_status"], "no_training_labels_abstain")

    def test_paper_global_accuracy_counts_abstention_in_denominator(self):
        result = global_label_metrics(np.array([0, 1, 0, 1]), np.array([0, 1, -1, 0]))
        self.assertEqual(result["global_accuracy"], 0.5)
        self.assertEqual(result["coverage"], 0.75)
        self.assertAlmostEqual(result["accuracy_on_covered"], 2 / 3)


if __name__ == "__main__":
    unittest.main()
