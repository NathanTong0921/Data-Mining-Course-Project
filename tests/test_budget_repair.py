"""Paid-feedback boundary and worker outcome checks for the v2 repair path."""
from copy import deepcopy
import json
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from project.adapter import apply_rules, _solve
from project.budget_repair import repair_in_worker, DEFAULT_PARAMETERS
from project.repair_worker import atomic_json, atomic_pickle, tree_fingerprint
from rulecleaner_src.lfs_tree import keyword_labelling_func_builder


class BudgetRepairTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.output = Path(self.temporary.name) / "repair"
        self.rules = [keyword_labelling_func_builder(["common"], 1)]
        self.frame = pd.DataFrame({"id": ["a", "b"], "cid": [0, 1],
                                   "text": ["common apple", "common orange"], "label": [0, 1]})
        self.target = np.array([[0], [1]], dtype=np.int8)
        self.solver = {"valid": True, "proven_optimal": True, "objective_flips": 1}

    def run_case(self):
        return repair_in_worker("sms", self.frame, seed=1, output=self.output,
                                solver_seconds=15, startup_seconds=15, repair_seconds=15)

    def test_rejects_extra_label_sources_and_existing_artifacts(self):
        with self.assertRaises(ValueError):
            repair_in_worker("sms", self.frame.assign(test_label=0), seed=1, output=self.output)
        self.assertFalse(self.output.exists())
        self.output.mkdir()
        (self.output / "prior.txt").write_text("preserve")
        with self.assertRaises(FileExistsError):
            self.run_case()
        self.assertEqual((self.output / "prior.txt").read_text(), "preserve")

    def test_invalid_solver_keeps_original_and_never_starts_worker(self):
        before = self.frame.copy(deep=True)
        with patch("project.budget_repair.build_rules", return_value=deepcopy(self.rules)), \
             patch("project.budget_repair._solve", return_value=(None, {"valid": False})), \
             patch("project.budget_repair.supervise") as supervise:
            rules, info = self.run_case()
        supervise.assert_not_called()
        self.assertEqual(info["status"], "fallback_original")
        self.assertIsNone(info["target_match_rate"])
        np.testing.assert_array_equal(apply_rules(rules, self.frame), [[1], [1]])
        pd.testing.assert_frame_equal(before, self.frame)

    def test_timeout_keeps_original_and_target_is_frozen_before_worker(self):
        def timeout(command, directory, **kwargs):
            manifest = json.loads((self.output / "manifest.json").read_text())
            self.assertTrue(manifest["target_frozen_before_worker"])
            np.testing.assert_array_equal(np.load(self.output / "target.npy"), self.target)
            with (self.output / "payload.pkl").open("rb") as handle:
                payload = pickle.load(handle)
            self.assertEqual(set(payload["queried"].columns), {"id", "cid", "text", "label"})
            self.assertEqual(payload["queried"].id.tolist(), ["a", "b"])
            return {"status": "repair_timeout"}
        with patch("project.budget_repair.build_rules", return_value=deepcopy(self.rules)), \
             patch("project.budget_repair._solve", return_value=(self.target, self.solver)), \
             patch("project.budget_repair.supervise", side_effect=timeout):
            rules, info = self.run_case()
        self.assertEqual(info["fallback_reason"], "tree_worker_repair_timeout")
        self.assertEqual(info["actual_output_flips"], 0)
        self.assertEqual(info["target_match_rate"], .5)
        self.assertEqual(info["modification_examples"], [])
        np.testing.assert_array_equal(apply_rules(rules, self.frame), [[1], [1]])

    def fake_partial_worker(self, command, directory, **kwargs):
        directory.mkdir(parents=True)
        rules = [keyword_labelling_func_builder(["common"], 0)]
        outputs = apply_rules(rules, self.frame)
        atomic_pickle(directory / "rules.pkl", rules)
        np.save(directory / "query_outputs.npy", outputs, allow_pickle=False)
        atomic_json(directory / "result.json", {
            "status": "partial_target_realization", "tree_seconds": .01,
            "tree_sha256": tree_fingerprint(rules)["sha256"], "target_mismatch_count": 1})
        return {"status": "completed"}

    def test_partial_result_retained_and_case_uses_paid_row(self):
        with patch("project.budget_repair.build_rules", return_value=deepcopy(self.rules)), \
             patch("project.budget_repair._solve", return_value=(self.target, self.solver)), \
             patch("project.budget_repair.supervise", side_effect=self.fake_partial_worker):
            rules, info = self.run_case()
        self.assertEqual(info["status"], "partial_target_realization")
        self.assertEqual(info["target_mismatch_count"], 1)
        np.testing.assert_array_equal(apply_rules(rules, self.frame), [[0], [0]])
        example = info["modification_examples"][0]["queried_example"]
        self.assertEqual(example["id"], "a")
        self.assertEqual(example["gold_label"], 0)
        self.assertEqual((example["before_rule_output"], example["after_rule_output"]), (1, 0))
        case = info["modification_examples"][0]
        self.assertEqual(case["before_path"]["output"], 1)
        self.assertEqual(case["after_path"]["output"], 0)
        self.assertTrue(case["after_path"]["steps"][0]["matched"])

    def test_inconsistent_worker_artifact_falls_back(self):
        def bad_worker(command, directory, **kwargs):
            result = self.fake_partial_worker(command, directory, **kwargs)
            np.save(directory / "query_outputs.npy", np.ones((2, 1), dtype=np.int8))
            return result
        with patch("project.budget_repair.build_rules", return_value=deepcopy(self.rules)), \
             patch("project.budget_repair._solve", return_value=(self.target, self.solver)), \
             patch("project.budget_repair.supervise", side_effect=bad_worker):
            rules, info = self.run_case()
        self.assertEqual(info["status"], "fallback_original")
        self.assertIn("do not reproduce", info["error"])
        np.testing.assert_array_equal(apply_rules(rules, self.frame), [[1], [1]])

    def test_author_profile_preserves_upstream_column_order(self):
        # Synthetic labels only: the profile must change naming/options, not
        # reorder the returned LF columns or change feasible target semantics.
        before = np.array([[1, -1], [-1, 0]], dtype=np.int8)
        labels = np.array([0, 1])
        for profile, columns in (("author", ["lf_1", "lf_2"]), ("project", ["lf_0", "lf_1"])):
            target, info = _solve(before, labels, time_limit=15, seed=1,
                                   parameters=DEFAULT_PARAMETERS, solver_profile=profile)
            self.assertTrue(info["valid"], info)
            self.assertEqual(info["lf_columns"], columns)
            self.assertEqual(info["added_seed_thread_options"], profile == "project")
            np.testing.assert_array_equal(target, [[0, 0], [1, 1]])


if __name__ == "__main__":
    unittest.main()
