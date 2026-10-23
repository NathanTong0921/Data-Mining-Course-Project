"""Synthetic tests for external deadlines and unchanged traced tree outputs."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import pickle
import shutil
import sys
import unittest
from unittest.mock import patch
import uuid

import numpy as np
import pandas as pd

from project.adapter import _clear_feedback, apply_rules
from project.repair_worker import atomic_pickle, supervise, tree_fingerprint
from project.stability_repairs import load_features_only
from rulecleaner_src.lfs_tree import keyword_labelling_func_builder


ROOT = Path(__file__).resolve().parents[1]


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.directory = ROOT / ".test_artifacts" / ("repair-worker-" + uuid.uuid4().hex)
        self.directory.mkdir(parents=True)

    def tearDown(self):
        shutil.rmtree(self.directory)

    def fake_command(self, directory, *, ready, sleep, result=True):
        # The fake worker has no child processes, matching supervise's contract.
        code = (
            "import json,pathlib,sys,time; p=pathlib.Path(sys.argv[1]); "
            + ("(p/'ready.json').write_text('{}'); " if ready else "")
            + f"time.sleep({sleep}); "
            + ("(p/'result.json').write_text('{}')" if result else "")
        )
        return [sys.executable, "-c", code, str(directory)]

    def test_startup_timeout_is_not_success_and_process_is_reaped(self):
        run = self.directory / "startup"
        info = supervise(self.fake_command(run, ready=False, sleep=3), run,
                         startup_timeout=0.15, repair_timeout=0.15)
        self.assertEqual(info["status"], "startup_timeout")
        self.assertTrue(info["process_reaped"])
        self.assertIsNotNone(info["returncode"])
        self.assertFalse((run / "result.json").exists())

    def test_stage_timeout_kills_worker_and_never_reports_completion(self):
        run = self.directory / "stage"
        info = supervise(self.fake_command(run, ready=True, sleep=3), run,
                         startup_timeout=5, repair_timeout=0.15)
        self.assertEqual(info["status"], "repair_timeout")
        self.assertTrue(info["process_reaped"])
        self.assertTrue((run / "go.json").exists())
        self.assertFalse((run / "result.json").exists())

    def test_success_requires_result_and_existing_output_is_refused(self):
        run = self.directory / "missing"
        info = supervise(self.fake_command(run, ready=True, sleep=0.2, result=False), run,
                         startup_timeout=5, repair_timeout=5)
        self.assertEqual(info["status"], "missing_result")
        with self.assertRaises(FileExistsError):
            supervise(self.fake_command(run, ready=True, sleep=0), run)

    def test_traced_and_untraced_original_algorithm_have_same_tree_and_outputs(self):
        rules = [keyword_labelling_func_builder(["common"], 1)]
        queried = pd.DataFrame({"id": ["a", "b"], "cid": [0, 1],
                                "text": ["common apple", "common orange"], "label": [0, 1]})
        repaired, originals = deepcopy(rules), deepcopy(rules)
        for rule in repaired + originals:
            _clear_feedback(rule)
        payload = self.directory / "payload.pkl"
        target = np.array([[0], [1]], dtype=np.int8)
        atomic_pickle(payload, {"rules": repaired, "queried": queried, "target": target,
                                "before": apply_rules(originals, queried), "seed": 1})
        results = []
        for traced in [False, True]:
            run = self.directory / str(traced)
            command = [sys.executable, "-X", "utf8", "-m", "project.repair_worker",
                       "--payload", str(payload), "--output", str(run)]
            if traced:
                command.append("--trace")
            watch = supervise(command, run, cwd=ROOT, startup_timeout=60, repair_timeout=15)
            self.assertEqual(watch["status"], "completed", (run / "worker.log").read_text())
            result = json.loads((run / "result.json").read_text())
            self.assertEqual(result["status"], "repaired")
            self.assertEqual(result["target_match_rate"], 1)
            self.assertEqual(len(result["per_rule_timing"]), 1)
            np.testing.assert_array_equal(np.load(run / "query_outputs.npy"), target)
            with (run / "rules.pkl").open("rb") as handle:
                returned_rules = pickle.load(handle)
            np.testing.assert_array_equal(apply_rules(returned_rules, queried), target)
            results.append(result)
        self.assertEqual(results[0]["tree_sha256"], results[1]["tree_sha256"])
        self.assertEqual(results[0]["trace_events"], 0)
        self.assertGreater(results[1]["trace_events"], 0)

    def test_fingerprint_ignores_process_counter_and_feedback(self):
        first = [keyword_labelling_func_builder(["common"], 1)]
        second = deepcopy(first)
        second[0].id += 1000
        second[0].root.right.pairs = {0: ["different feedback"]}
        self.assertEqual(tree_fingerprint(first), tree_fingerprint(second))
        second[0].root.right.label = 0
        self.assertNotEqual(tree_fingerprint(first)["sha256"], tree_fingerprint(second)["sha256"])

    def test_feature_loader_excludes_gold_and_verifies_bytes(self):
        source = self.directory / "data.csv"
        source.write_text('id,text,label,split\na,alpha beta gamma,DO_NOT_READ,train\n', encoding="utf-8")
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        with patch("project.stability_repairs.pd.read_csv", wraps=pd.read_csv) as reader:
            features = load_features_only(source, digest)
        self.assertNotIn("label", features)
        self.assertFalse(reader.call_args.kwargs["usecols"]("label"))
        with self.assertRaises(ValueError):
            load_features_only(source, "incorrect checksum")


if __name__ == "__main__":
    unittest.main()
