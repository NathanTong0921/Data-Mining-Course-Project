"""Synthetic checks: weight scale, paid prefixes, grouped CV and fallbacks."""
import io
import hashlib
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from project.classifier_stability import (
    choose_smallest_best, fit_model, load_text_only, main, paid_group_folds, read_paid_prefix,
    select_c_from_paid_gold, source_targets, training_diagnostic, validate_saved_query_prefix,
)


class ClassifierStabilityTests(unittest.TestCase):
    def test_csv_loader_explicitly_excludes_truth_column(self):
        content = "id,text,label\na,alpha beta gamma,DO_NOT_PARSE\nb,delta epsilon zeta,DO_NOT_PARSE\n"
        data = pd.DataFrame({"id": ["a", "b"], "text": ["alpha beta gamma", "delta epsilon zeta"]})
        fingerprint = hashlib.sha256(data.to_json(orient="records", force_ascii=False).encode()).hexdigest()
        config = {"data": {"source_sha256": hashlib.sha256(content.encode()).hexdigest(),
                           "cleaned_id_text_sha256": fingerprint}}
        split = {"train_ids": ["a"], "test_ids": ["b"], "records": [
            {"id": row.id, "raw_text_sha256": hashlib.sha256(row.text.encode()).hexdigest(),
             "clean_text_sha256": hashlib.sha256(row.text.encode()).hexdigest()}
            for row in data.itertuples(index=False)]}
        real_read_csv = pd.read_csv
        with patch("project.classifier_stability.sha256", return_value=config["data"]["source_sha256"]), \
             patch("project.classifier_stability.pd.read_csv", side_effect=lambda path, **kwargs:
                   real_read_csv(io.StringIO(content), **kwargs)) as reader:
            train = load_text_only(Path("synthetic.csv"), config, split)
        self.assertEqual(reader.call_args.kwargs["usecols"], ["id", "text"])
        self.assertEqual(train.id.tolist(), ["a"])
        self.assertNotIn("label", train.columns)

    def test_weight_and_c_inverse_scaling_preserves_predictions(self):
        x = csr_matrix([[1., 0.], [2., .2], [.8, .1], [0., 1.], [.2, 2.], [.1, .8]])
        y = np.array([0, 0, 0, 1, 1, 1])
        weights = np.array([.1, .15, .25, .1, .15, .25])
        a, _ = fit_model(x, y, weights, 100.)
        b, _ = fit_model(x, y, weights * 6, 100. / 6)
        np.testing.assert_allclose(a.decision_function(x), b.decision_function(x), atol=1e-8, rtol=1e-8)

    def test_source_class_balance_preserves_gold_weak_mass(self):
        positions, y, weights, detail = source_targets(
            np.array([1, 0, 0, 0, 1, -1]), {0: 0, 1: 1}, "Weak+Gold", True)
        self.assertEqual(positions.tolist(), [0, 1, 2, 3, 4])
        self.assertAlmostEqual(weights[:2].sum(), .5)
        self.assertAlmostEqual(weights[2:].sum(), .5)
        self.assertAlmostEqual(weights[2:][y[2:] == 0].sum(), .25)
        self.assertAlmostEqual(weights[2:][y[2:] == 1].sum(), .25)
        self.assertAlmostEqual(weights.sum(), 1.)
        self.assertEqual(detail["n_gold"], 2)

    def test_paid_reader_never_parses_beyond_requested_prefix(self):
        lines = [json.dumps({"id": "a", "label": 0, "cumulative_unique_queries": 1}),
                 "THIS FUTURE LINE IS INVALID JSON"]
        with patch("project.classifier_stability.repo_path", side_effect=Path), \
             patch.object(Path, "open", return_value=io.StringIO("\n".join(lines))):
            paid = read_paid_prefix(Path("synthetic.jsonl"), 1, ["a", "b"], ["a", "b"])
        self.assertEqual(paid, [{"id": "a", "position": 0, "label": 0}])

    def test_saved_order_is_valid_maximum_budget_prefix_not_full_permutation(self):
        train_ids = [f"row_{i}" for i in range(20)]
        positions = np.random.default_rng(1).permutation(len(train_ids))[:5]
        saved_order = [train_ids[pos] for pos in positions]
        self.assertLess(len(saved_order), len(train_ids))
        validate_saved_query_prefix(saved_order, train_ids, 5, 1)

    def test_saved_prefix_rejects_duplicates_outsiders_length_and_changed_order(self):
        train_ids = [f"row_{i}" for i in range(20)]
        order = [train_ids[pos] for pos in np.random.default_rng(1).permutation(20)[:5]]
        for invalid in (order[:-1], order + ["row_19"], order[:-1] + [order[0]],
                        order[:-1] + ["outside_pool"], list(reversed(order))):
            with self.subTest(order=invalid):
                with self.assertRaises(ValueError):
                    validate_saved_query_prefix(invalid, train_ids, 5, 1)

    def test_paid_reader_rejects_duplicate_queries_and_wrong_order(self):
        entries = [{"id": "a", "label": 0, "cumulative_unique_queries": 1},
                   {"id": "a", "label": 1, "cumulative_unique_queries": 2}]
        text = "\n".join(map(json.dumps, entries))
        with patch("project.classifier_stability.repo_path", side_effect=Path), \
             patch.object(Path, "open", return_value=io.StringIO(text)):
            with self.assertRaisesRegex(ValueError, "duplicate"):
                read_paid_prefix(Path("synthetic.jsonl"), 2, ["a", "b"])
        with patch("project.classifier_stability.repo_path", side_effect=Path), \
             patch.object(Path, "open", return_value=io.StringIO(text)):
            with self.assertRaisesRegex(ValueError, "query-order"):
                read_paid_prefix(Path("synthetic.jsonl"), 1, ["a", "b"], ["b", "a"])

    def test_duplicate_text_groups_never_cross_cv_folds(self):
        groups = np.repeat([f"g{i}" for i in range(12)], 2)
        y = np.repeat([0, 1] * 6, 2)
        folds, info = paid_group_folds(y, groups, 4)
        self.assertIsNone(info["reason"])
        self.assertLessEqual(len(folds), 3)
        covered = []
        for train, valid in folds:
            self.assertFalse(set(groups[train]) & set(groups[valid]))
            self.assertEqual(set(y[train]), {0, 1})
            self.assertEqual(set(y[valid]), {0, 1})
            covered.extend(valid.tolist())
        self.assertEqual(sorted(covered), list(range(len(y))))

    def test_single_class_prefix_falls_back_without_fitting(self):
        x = csr_matrix(np.eye(4))
        paid = [{"id": "a", "position": 0, "label": 0}, {"id": "b", "position": 1, "label": 0}]
        with patch("project.classifier_stability.fit_model", side_effect=AssertionError("Must not fit")):
            result = select_c_from_paid_gold(x, ["a", "b", "c", "d"], paid, seed=1)
        self.assertEqual(result["selected_C"], 1000.)
        self.assertEqual(result["status"], "fallback")
        self.assertEqual(result["candidate_results"], [])
        self.assertEqual(result["paid_count"], 2)
        self.assertEqual(result["new_label_queries"], 0)

    def test_one_group_minority_falls_back_even_with_many_rows(self):
        folds, info = paid_group_folds([0, 0, 1, 1, 1, 1], ["a", "b", "c", "c", "c", "c"], 1)
        self.assertFalse(folds)
        self.assertEqual(info["reason"], "fewer_than_two_distinct_paid_groups_in_a_class")

    def test_cv_records_every_candidate_and_uses_only_paid_rows(self):
        x = csr_matrix(np.tile([[1., 0.], [0., 1.]], (6, 1)))
        # Two extra unqueried rows are available as features but never labels.
        groups = [f"g{i}" for i in range(12)]
        paid = [{"id": str(i), "position": i, "label": i % 2} for i in range(10)]
        result = select_c_from_paid_gold(x, groups, paid, seed=2)
        self.assertEqual(result["status"], "selected")
        self.assertEqual(result["selected_C"], 100.)
        self.assertEqual(len(result["candidate_results"]), 3)
        for candidate in result["candidate_results"]:
            self.assertEqual(len(candidate["fold_results"]), len(result["folds"]))
            for fold in candidate["fold_results"]:
                self.assertAlmostEqual(fold["training_weight_sum"], 1.)
        for fold in result["folds"]:
            self.assertNotIn("10", fold["train_paid_ids"] + fold["validation_paid_ids"])
            self.assertNotIn("11", fold["train_paid_ids"] + fold["validation_paid_ids"])

    def test_tie_policy_and_training_only_single_class_anchor(self):
        self.assertEqual(choose_smallest_best({1000.: .5, 100.: .5 + 1e-14, 10000.: .4}), 100.)
        result = training_diagnostic(csr_matrix(np.eye(3)), np.array([0, 0, 1]),
                                     {0: 0}, "Direct", 1000., True)
        self.assertEqual(result["classifier_status"], "one_class_constant")
        self.assertEqual(result["training_pool_positive_prediction_fraction"], 0.)
        self.assertEqual(result["queried_gold_training_recall"]["1"]["count"], 0)
        self.assertNotIn("test_predictions", result)

    def test_failure_marks_only_newly_created_output(self):
        with patch.object(Path, "exists", return_value=False), \
             patch.object(Path, "mkdir") as mkdir, \
             patch("project.classifier_stability.read_json", return_value={}), \
             patch("project.classifier_stability.run_diagnostics", side_effect=ValueError("synthetic failure")), \
             patch("project.classifier_stability.save_json") as save:
            with self.assertRaisesRegex(ValueError, "synthetic failure"):
                main(["--output", "synthetic_uncreated_output"])
        mkdir.assert_called_once_with(parents=True, exist_ok=False)
        self.assertEqual(save.call_args.args[1]["status"], "failed")
        self.assertEqual(save.call_args.args[1]["error"], "ValueError: synthetic failure")

    def test_existing_output_refusal_does_not_touch_its_status(self):
        with patch.object(Path, "exists", return_value=True), \
             patch.object(Path, "mkdir") as mkdir, \
             patch("project.classifier_stability.save_json") as save:
            with self.assertRaises(FileExistsError):
                main(["--output", "synthetic_preexisting_output"])
        mkdir.assert_not_called()
        save.assert_not_called()


if __name__ == "__main__":
    unittest.main()
