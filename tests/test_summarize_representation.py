import unittest

import numpy as np

from project import summarize_representation as report


def fixture_rows():
    rows = []
    for dataset in report.DATASETS:
        for rep in report.REPRESENTATIONS:
            jobs = [(None, 0, "Weak")] + [(s, b, m) for s in report.SEEDS
                                           for b in report.BUDGETS for m in report.METHODS]
            for seed, budget, method in jobs:
                f1 = .5
                if rep == "minilm" and method == "Direct":
                    f1 += .3
                if rep == "minilm" and method == "Repair+Gold":
                    f1 += .1 * (seed - 2)
                rows.append(dict(dataset=dataset, representation=rep, seed=seed, budget=budget, method=method,
                                 query_count=budget, n_gold=budget, additional_training_queries=0, C=1000,
                                 macro_f1=f1, recall_class_1=.3))
    return rows


class RepresentationReportTests(unittest.TestCase):
    def test_pair_before_aggregate_and_report_each_representation(self):
        indexed = report.index_grid(reversed(fixture_rows()))
        paired, summaries = report.paired_tables(indexed)
        self.assertEqual(len(paired), 48)
        self.assertEqual(len(summaries), 16)
        row = next(r for r in summaries if r["representation"] == "minilm")
        self.assertAlmostEqual(row["repair_minus_original_mean"], 0)
        self.assertAlmostEqual(row["repair_minus_original_sd"], .1)
        self.assertAlmostEqual(row["direct_change_mean"], .3)
        self.assertAlmostEqual(row["repair_minus_direct_mean"], -.3)
        self.assertAlmostEqual(row["repair_increment_change_mean"], 0)
        for sign in ("positive", "negative", "tied"):
            self.assertEqual(row[f"repair_minus_original_{sign}"], 1)
        self.assertIn("0.5000", report.report(indexed, summaries))

    def test_duplicate_missing_or_wrong_budget_must_fail(self):
        rows = fixture_rows()
        with self.assertRaises(ValueError):
            report.index_grid(rows[:-1])
        with self.assertRaises(ValueError):
            report.index_grid(rows[:-1] + rows[:1])
        rows[-1]["n_gold"] -= 1
        with self.assertRaises(ValueError):
            report.index_grid(rows)

    def test_recall_macro_f1_and_abstention(self):
        y, p = np.array([0, 0, 1, 1, 1]), np.array([-1, 0, 0, 1, 1])
        scores = report.scores(y, p)
        self.assertAlmostEqual(scores["macro_f1"], (.5 + .8) / 2)
        self.assertAlmostEqual(scores["accuracy"], .6)
        self.assertAlmostEqual(scores["recall_class_1"], 2 / 3)
        self.assertAlmostEqual(scores["recall_class_0"], .5)
