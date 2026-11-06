import unittest

import numpy as np

from project import summarize_snorkel_holdout as summary


class SnorkelHoldoutScoreTests(unittest.TestCase):
    def test_two_class_macro_f1_counts_abstention_as_a_miss(self):
        truth = np.array([0, 0, 1, 1])
        scores = summary.binary_metrics(truth, np.array([0, -1, 1, 0]))
        self.assertEqual(scores["coverage"], 0.75)
        self.assertEqual(scores["global_accuracy"], 0.5)
        self.assertAlmostEqual(scores["accuracy_on_covered"], 2 / 3)
        self.assertAlmostEqual(scores["macro_f1"], (0.5 + 2 / 3) / 2)
        self.assertEqual(scores["recall_class_1"], 0.5)
        all_abstain = summary.binary_metrics(truth, np.full(4, -1))
        self.assertIsNone(all_abstain["accuracy_on_covered"])
        self.assertEqual(all_abstain["macro_f1"], 0.0)

    def test_added_supervision_vs_flips_and_lost_supervision(self):
        truth = np.array([1, 0, 1, 1, 0, 0, 0, 1])
        original = np.array([-1, -1, 0, 1, 0, 1, -1, 1])
        repaired = np.array([1, 1, 1, 0, -1, -1, -1, 1])
        change = summary.transitions(truth, original, repaired)
        self.assertEqual(change, dict.fromkeys(summary.TRANSITIONS, 1))

    def test_agreement_is_conditional_on_coverage(self):
        snorkel = np.array([-1, -1, 0, 1])
        for lr in (np.array([0, 0, 0, 0]), np.array([1, 1, 0, 0])):
            self.assertEqual(summary.covered_agreement(snorkel, lr), (1, 0.5))
        self.assertEqual(summary.covered_agreement(snorkel[:2], snorkel[:2]), (0, None))

    def test_per_seed_agreement_and_sign_of_mean_are_distinct(self):
        pairs = []
        for split in summary.SPLITS:
            for d in summary.rep.DATASETS:
                for b in summary.rep.BUDGETS:
                    for seed, label, downstream in zip(summary.rep.SEEDS, (0.9, -0.1, 1e-15), (0.3, 0.2, 0)):
                        row = dict(dataset=d, seed=seed, split_seed=split, budget=b)
                        for metric in ("macro_f1", "global_accuracy"):
                            row[f"snorkel_delta_{metric}"] = label
                            for rep in summary.rep.REPRESENTATIONS:
                                row[f"{rep}_delta_{metric}"] = downstream
                                row[f"snorkel_repaired_minus_{rep}_direct_{metric}"] = downstream
                                a, z = summary.sign(label), summary.sign(downstream)
                                row[f"{rep}_{metric}_direction"] = summary.direction(a, z)
                        pairs.append(row)
        table = summary.summarize_groups(pairs)
        self.assertEqual(len(table), 16)
        self.assertTrue(all(r["tfidf_macro_f1_direction_opposite"] == 1
                            and r["tfidf_macro_f1_direction_both_tied"] == 1
                            and r["tfidf_macro_f1_direction_same_nonzero"] == 1
                            and r["tfidf_macro_f1_mean_direction"] == "same_nonzero"
                            and r["snorkel_repaired_minus_minilm_direct_macro_f1_positive"] == 2 for r in table))
        self.assertEqual(summary.direction(0, 1), "one_tied")
        with self.assertRaisesRegex(ValueError, "Incomplete per-seed pairs"):
            summary.summarize_groups(pairs[1:])
