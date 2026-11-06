"""Mechanism checks, with synthetic labels only (no experiment-budget use)."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import pulp

from project.adapter import (
    apply_rules, build_rules, repair_rules, tree_node_count,
    validate_milp_solution,
)
from rulecleaner_src.lfs_tree import keyword_labelling_func_builder


class AdapterTests(unittest.TestCase):
    def test_original_rule_counts_and_binary_mapping(self):
        self.assertEqual(len(build_rules("sms")), 17)
        rules = build_rules("agnews")
        self.assertEqual(len(rules), 9)
        outputs = apply_rules(rules, pd.DataFrame({"text": ["microsoft", "oil"]}))
        self.assertEqual(outputs[0, 0], 0)  # technology
        self.assertEqual(outputs[1, 1], 1)  # business

    def test_imdb_original_rules_and_sentiment_mapping(self):
        rules = build_rules("imdb")
        self.assertEqual(len(rules), 7)
        outputs = apply_rules(rules, pd.DataFrame({"text": [
            "the worst movie ever", "a wonderful movie", "the plot was ordinary",
        ]}))
        self.assertEqual(outputs[0, 0], 0)
        self.assertEqual(outputs[1, 3], 1)
        np.testing.assert_array_equal(outputs[2], np.full(7, -1))

    def test_solver_validation_rejects_fractional_and_infeasible(self):
        problem = pulp.LpProblem("check", pulp.LpMinimize)
        variable = pulp.LpVariable("label", 0, 1, cat="Integer")
        problem += variable
        problem += variable >= 1
        variable.varValue = 0.5
        self.assertFalse(validate_milp_solution(problem)["valid"])
        variable.varValue = 0
        self.assertFalse(validate_milp_solution(problem)["valid"])
        variable.varValue = 1
        self.assertTrue(validate_milp_solution(problem)["valid"])

    def test_synthetic_repair_changes_outputs_without_mutating_input(self):
        rules = [keyword_labelling_func_builder(["common"], 1)]
        frame = pd.DataFrame({"id": ["a", "b"], "text": ["common apple", "common orange"], "label": [0, 1]})
        original = apply_rules(rules, frame).copy()
        repaired, info = repair_rules(rules, frame, time_limit=15, lf_acc_thresh=1, instance_acc_thresh=1, min_non_abstain_thresh=1)
        self.assertEqual(info["status"], "repaired", info)
        self.assertTrue(info["solver"]["valid"])
        self.assertEqual(info["target_match_rate"], 1)
        np.testing.assert_array_equal(apply_rules(repaired, frame)[:, 0], frame["label"])
        np.testing.assert_array_equal(apply_rules(rules, frame), original)
        self.assertGreater(tree_node_count(repaired[0]), tree_node_count(rules[0]))

    def test_indistinguishable_text_targets_are_diagnosed(self):
        rules = [keyword_labelling_func_builder(["common"], 1)]
        frame = pd.DataFrame({"id": ["a", "b"], "text": ["common apple", "common apple"], "label": [0, 1]})
        repaired, info = repair_rules(rules, frame, time_limit=15, lf_acc_thresh=1, instance_acc_thresh=1, min_non_abstain_thresh=1)
        self.assertEqual(info["status"], "partial_target_realization", info)
        self.assertEqual(info["target_match_rate"], 0.5)
        self.assertEqual(info["unresolved_leaves"][0]["reason"], "no_available_keyword_candidate")

    def test_invalid_solver_falls_back_instead_of_counting_repair(self):
        rules = [keyword_labelling_func_builder(["common"], 1)]
        frame = pd.DataFrame({"text": ["common apple"], "label": [0]})
        with patch("project.adapter._solve", return_value=(None, {"valid": False, "status": "Not Solved"})):
            repaired, info = repair_rules(rules, frame)
        self.assertEqual(info["status"], "fallback_original")
        np.testing.assert_array_equal(apply_rules(repaired, frame), apply_rules(rules, frame))


if __name__ == "__main__":
    unittest.main()
