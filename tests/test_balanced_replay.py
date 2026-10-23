"""Synthetic tests of class/source mass and reuse of paid label prefixes."""
import unittest

import numpy as np
from scipy.sparse import csr_matrix

from project.replay_class_balanced import balanced_training_targets, fit_downstream, gold_prefix


class BalancedReplayTests(unittest.TestCase):
    def test_class_balance_preserves_both_source_masses_after_gold_replacement(self):
        # Gold replaces the wrong weak labels at positions 0,1,2. The weak
        # source then contains a 3:1 imbalance, including an uncovered row.
        weak = np.array([1, 1, 0, 0, 0, 0, 1, -1])
        positions, targets, weights, detail = balanced_training_targets(
            weak, {0: 0, 1: 0, 2: 1}, "Weak+Gold")
        np.testing.assert_array_equal(positions, [0, 1, 2, 3, 4, 5, 6])
        np.testing.assert_array_equal(targets[:3], [0, 0, 1])
        self.assertAlmostEqual(weights[:3].sum(), .5)
        self.assertAlmostEqual(weights[3:].sum(), .5)
        self.assertAlmostEqual(weights[:3][targets[:3] == 0].sum(), .25)
        self.assertAlmostEqual(weights[:3][targets[:3] == 1].sum(), .25)
        self.assertAlmostEqual(weights[3:][targets[3:] == 0].sum(), .25)
        self.assertAlmostEqual(weights[3:][targets[3:] == 1].sum(), .25)
        self.assertNotIn(7, positions)
        self.assertAlmostEqual(sum(source["weight_total"] for source in detail["source_class_counts_and_weights"].values()), 1)

    def test_missing_gold_class_does_not_steal_weak_mass_or_invent_labels(self):
        weak = np.array([1, 0, 0, 0, 1])
        positions, targets, weights, detail = balanced_training_targets(weak, {0: 0}, "Repair+Gold")
        self.assertEqual(positions[0], 0)
        self.assertEqual(targets[0], 0)
        self.assertAlmostEqual(weights[0], .5)
        self.assertAlmostEqual(weights[1:][targets[1:] == 0].sum(), .25)
        self.assertAlmostEqual(weights[1:][targets[1:] == 1].sum(), .25)
        self.assertEqual(detail["source_class_counts_and_weights"]["gold"]["present_classes"], 1)

    def test_single_source_gets_total_mass_one_and_weak_ignores_gold(self):
        weak = np.array([0, 0, 0, 1, -1])
        positions, targets, weights, _ = balanced_training_targets(weak, {0: 1}, "Weak")
        self.assertEqual(targets[0], 0)
        self.assertEqual(positions.tolist(), [0, 1, 2, 3])
        self.assertAlmostEqual(weights[targets == 0].sum(), .5)
        self.assertAlmostEqual(weights[targets == 1].sum(), .5)
        positions, targets, weights, _ = balanced_training_targets(weak, {0: 1}, "Direct")
        self.assertEqual(positions.tolist(), [0])
        self.assertEqual(targets.tolist(), [1])
        self.assertEqual(weights.tolist(), [1])

    def test_prefix_reuse_does_not_expose_later_paid_labels_or_increase_budget(self):
        entries = [{"id": "a", "label": 0}, {"id": "b", "label": 1}, {"id": "c", "label": 1}]
        positions = {"a": 4, "b": 2, "c": 0}
        self.assertEqual(gold_prefix(entries, 1, positions), {4: 0})
        self.assertEqual(gold_prefix(entries, 2, positions), {4: 0, 2: 1})
        self.assertEqual(len(entries), 3)
        with self.assertRaises(ValueError):
            gold_prefix(entries, 4, positions)
        with self.assertRaises(ValueError):
            gold_prefix(entries, 2, {"a": 4})

    def test_training_only_anchor_has_no_test_output_and_uses_only_provided_gold(self):
        train = csr_matrix(np.eye(4))
        prediction, detail = fit_downstream(train, None, np.array([0, 0, 0, 1]),
                                            {0: 0, 1: 1}, "Direct", balance=False)
        self.assertIsNone(prediction)
        self.assertEqual(detail["additional_training_queries"], 0)
        self.assertEqual(detail["queried_gold_positive_count"], 1)
        self.assertIsNotNone(detail["queried_gold_train_recall_positive"])


if __name__ == "__main__":
    unittest.main()
