import unittest

import numpy as np

from project import summarize_split_check as check


class SplitSummaryTests(unittest.TestCase):
    def test_false_positives_and_false_negatives_have_different_denominators(self):
        counts = check.confusions(np.array([1, 1, 1, 0, 0]), np.array([1, 0, -1, 0, 1]))
        self.assertEqual(counts, dict(positive_test=3, negative_test=2, false_positives=1,
                                      false_negatives=2, abstentions=1))

    def test_order_requires_both_differences_for_same_seed(self):
        rows = [dict(split_seed=seed, dataset="sms", representation="minilm", budget=100,
                     direct=d, repair=r, original=w)
                for seed, values in ((check.OLD_SEED, [(0.8, 0.7, 0.6)] * 3),
                                     (check.NEW_SEED, [(0.9, 0.7, 0.6), (0.7, 0.8, 0.7), (0.9, 0.8, 0.8)]))
                for d, r, w in values]
        self.assertEqual(check.strict_order_count(rows, check.OLD_SEED, 100), 3)
        self.assertEqual(check.strict_order_count(rows, check.NEW_SEED, 100), 1)

    def test_pairs_stay_within_split(self):
        by_split = {}
        for s in (check.OLD_SEED, check.NEW_SEED):
            # Identical query-seed index need not have the same supervision across splits.
            indexed = {}
            for d in check.rep.DATASETS:
                for r in check.rep.REPRESENTATIONS:
                    for b in check.rep.BUDGETS:
                        for q in check.rep.SEEDS:
                            for m, score in zip(check.rep.METHODS, (0.7, 0.6, 0.65 if s == check.OLD_SEED else 0.55)):
                                indexed[(d, r, q, b, m)] = dict(macro_f1=score, recall_class_1=0.5, C=100)
            by_split[s] = indexed
        paired, summary = check.comparison_tables(by_split)
        self.assertEqual((len(paired), len(summary)), (96, 32))
        for item in summary:
            expected = 0.05 if item["split_seed"] == check.OLD_SEED else -0.05
            self.assertAlmostEqual(item["repair_minus_original_mean"], expected)
            self.assertEqual(item["n_pairs"], 3)
