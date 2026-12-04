"""Cross-dataset comparisons keep independent, hand-computed dataset statistics."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from project import compare_budget_v2 as comparison
from project import summarize_budget_v2 as single
from tests.test_summarize_budget_v2 import fixture, read_json, write_json


BUDGETS = [2, 4]
SEEDS = [1, 2, 3]


def agnews_fixture(root):
    """Change corpus, IDs, split sizes and scores, retaining the same protocol."""
    fixture(root)
    values = {"Direct": [.4, .5, .6], "Weak+Gold": [.7, .8, .9], "Repair+Gold": [.6, .7, .8]}

    def convert(value):
        if isinstance(value, dict):
            result = {key: item if key == "protocol" else convert(item) for key, item in value.items()}
            if result.get("dataset") == "sms":
                result["dataset"] = "agnews"
            if result.get("method") in values:
                metric = values[result["method"]][result["seed"] - 1]
                metric += .05 if result["budget"] == 4 else 0
                result.update(macro_f1=metric, recall_class_1=metric / 2)
            elif result.get("method") == "Weak":
                result.update(macro_f1=.3, recall_class_1=.15)
            if "n_rows" in result:
                result["n_rows"] = 10
            return result
        if isinstance(value, list):
            return [convert(item) for item in value]
        if isinstance(value, str) and value.startswith(("train_", "test_")):
            return "agnews_" + value
        return value

    for path in root.rglob("*.json"):
        # Preserve exact protocol snapshot bytes, not just the parsed object.
        if path.name != "protocol_snapshot.json":
            write_json(path, convert(read_json(path)))
    split = read_json(root / "split.json")
    split["train_ids"].extend(["agnews_train_8", "agnews_train_9"])
    split["test_ids"].append("agnews_test_2")
    split.update(train_rows=10, test_rows=3)
    write_json(root / "split.json", split)


class CompareBudgetV2Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.sms, self.agnews = self.directory / "sms", self.directory / "agnews"
        fixture(self.sms)
        agnews_fixture(self.agnews)
        for root in (self.sms, self.agnews):
            config = read_json(root / "config.json")
            config["source_sha256"]["project/run_budget_v2.py"] = "a" * 64
            write_json(root / "config.json", config)

    def runs(self):
        return comparison.validate_pair(self.sms, self.agnews, BUDGETS, SEEDS)

    def test_dataset_specific_ids_counts_and_scores_are_allowed(self):
        runs = self.runs()
        self.assertEqual(set(runs), {"sms", "agnews"})
        self.assertEqual(runs["sms"]["dataset"], "sms")
        self.assertEqual(runs["agnews"]["dataset"], "agnews")
        self.assertNotEqual(runs["sms"]["input_sha256"]["split.json"],
                            runs["agnews"]["input_sha256"]["split.json"])
        self.assertNotEqual(runs["sms"]["input_sha256"]["results.json"],
                            runs["agnews"]["input_sha256"]["results.json"])

    def test_method_statistics_remain_separate_with_three_observations(self):
        tables = comparison.aggregate_pair(self.runs())
        method_rows = tables["method_summary"]
        # Each dataset contributes one Weak and two budgets x three methods.
        self.assertEqual(len(method_rows), 14)
        direct = {row["dataset"]: row for row in method_rows if row["method"] == "Direct" and row["budget"] == 2}
        self.assertAlmostEqual(direct["sms"]["macro_f1_mean"], .6)
        self.assertAlmostEqual(direct["agnews"]["macro_f1_mean"], .5)
        for row in direct.values():
            self.assertAlmostEqual(row["macro_f1_sd"], .1)
            self.assertEqual(row["n_observations"], 3)
            self.assertEqual(row["n_query_seeds"], 3)
        for rows in tables.values():
            self.assertEqual({row["dataset"] for row in rows}, {"sms", "agnews"})
        weak = [row for row in method_rows if row["method"] == "Weak"]
        self.assertEqual(len(weak), 2)
        self.assertEqual({row["dataset"]: row["macro_f1_mean"] for row in weak}, {"sms": .4, "agnews": .3})
        self.assertTrue(all(row["n_observations"] == 1 and row["n_query_seeds"] == 0
                            and row["macro_f1_sd"] is None for row in weak))

    def test_known_paired_deltas_are_not_pooled_across_datasets(self):
        tables = comparison.aggregate_pair(self.runs())
        paired = {(row["dataset"], row["comparison"]): row for row in tables["paired_deltas"]
                  if row["budget"] == 2 and row["metric"] == "macro_f1"}
        sms = paired[("sms", "Repair+Gold - Weak+Gold")]  # [.1, 0, -.1]
        self.assertAlmostEqual(sms["delta_mean"], 0)
        self.assertAlmostEqual(sms["delta_sd"], .1)
        self.assertEqual([sms[key] for key in ("wins", "ties", "losses")], [1, 1, 1])
        ag = paired[("agnews", "Repair+Gold - Weak+Gold")]  # [-.1, -.1, -.1]
        self.assertAlmostEqual(ag["delta_mean"], -.1)
        self.assertAlmostEqual(ag["delta_sd"], 0)
        self.assertEqual([ag[key] for key in ("wins", "ties", "losses")], [0, 0, 3])
        ag_direct = paired[("agnews", "Repair+Gold - Direct")]  # [.2, .2, .2]
        self.assertAlmostEqual(ag_direct["delta_mean"], .2)
        self.assertAlmostEqual(ag_direct["delta_sd"], 0)
        self.assertEqual([ag_direct[key] for key in ("wins", "ties", "losses")], [3, 0, 0])
        self.assertTrue(all(row["n_pairs"] == 3 for row in tables["paired_deltas"]))
        ag_recall = next(row for row in tables["paired_deltas"] if row["dataset"] == "agnews"
                         and row["comparison"] == "Repair+Gold - Weak+Gold"
                         and row["metric"] == "recall_class_1" and row["budget"] == 2)
        self.assertAlmostEqual(ag_recall["delta_mean"], -.05)
        self.assertEqual(len(tables["paired_deltas_per_seed"]), 2 * 2 * 2 * 4 * 3)

    def test_partial_and_fallback_diagnostics_survive_for_both_datasets(self):
        diagnostics = comparison.aggregate_pair(self.runs())["cell_diagnostics"]
        self.assertEqual(len(diagnostics), 12)
        for dataset in ("sms", "agnews"):
            rows = [row for row in diagnostics if row["dataset"] == dataset]
            self.assertEqual(sum(row["repair_status"] == "partial_target_realization" for row in rows), 2)
            self.assertEqual(sum(row["fallback"] for row in rows), 2)
        self.assertTrue(all(row["gold_spam_count"] is None for row in diagnostics if row["dataset"] == "agnews"))

    def test_swapped_dataset_roles_are_refused(self):
        with self.assertRaisesRegex(ValueError, "Expected sms input"):
            comparison.validate_pair(self.agnews, self.sms, BUDGETS, SEEDS)

    def test_default_grid_rejects_a_smaller_grid(self):
        with self.assertRaisesRegex(ValueError, "Configured grid differs"):
            comparison.validate_pair(self.sms, self.agnews)

    def test_protocol_object_mismatch_is_refused_after_individual_validation(self):
        protocol = read_json(self.agnews / "protocol_snapshot.json")
        protocol["research_question"] = "A different research question"
        write_json(self.agnews / "protocol_snapshot.json", protocol)
        config = read_json(self.agnews / "config.json")
        config["protocol"] = protocol
        config["source_sha256"]["project/budget_protocol_v2.json"] = hashlib.sha256(
            (self.agnews / "protocol_snapshot.json").read_bytes()).hexdigest()
        write_json(self.agnews / "config.json", config)
        single.validate_run(self.agnews, BUDGETS, SEEDS)
        with self.assertRaisesRegex(ValueError, "Cross-dataset protocol snapshots differ"):
            self.runs()

    def test_snapshot_byte_mismatch_is_refused_even_when_objects_match(self):
        path = self.agnews / "protocol_snapshot.json"
        path.write_text(json.dumps(read_json(path), separators=(",", ":")), encoding="utf-8")
        config = read_json(self.agnews / "config.json")
        config["source_sha256"]["project/budget_protocol_v2.json"] = hashlib.sha256(path.read_bytes()).hexdigest()
        write_json(self.agnews / "config.json", config)
        self.assertEqual(config["protocol"], read_json(self.sms / "config.json")["protocol"])
        single.validate_run(self.agnews, BUDGETS, SEEDS)
        with self.assertRaisesRegex(ValueError, "Cross-dataset protocol snapshots differ"):
            self.runs()

    def test_runtime_mismatch_is_refused_after_individual_validation(self):
        # Label-model epochs are a recorded CLI override; no repair field uses it.
        config = read_json(self.agnews / "config.json")
        config["arguments"]["label_model_epochs"] = 501
        config["runtime_overrides"]["label_model_epochs"] = 501
        write_json(self.agnews / "config.json", config)
        single.validate_run(self.agnews, BUDGETS, SEEDS)
        with self.assertRaisesRegex(ValueError, "Cross-dataset runtime settings differ"):
            self.runs()

    def test_experiment_source_mismatch_is_refused(self):
        config = read_json(self.agnews / "config.json")
        config["source_sha256"]["project/run_budget_v2.py"] = "b" * 64
        write_json(self.agnews / "config.json", config)
        single.validate_run(self.agnews, BUDGETS, SEEDS)
        with self.assertRaisesRegex(ValueError, "Cross-dataset source hashes differ"):
            self.runs()

    def test_end_to_end_tracks_both_sources_and_protects_destinations(self):
        output = self.directory / "comparison"
        results_hashes = {dataset: hashlib.sha256((root / "results.json").read_bytes()).hexdigest()
                          for dataset, root in (("sms", self.sms), ("agnews", self.agnews))}
        tables = comparison.compare(self.sms, self.agnews, output, BUDGETS, SEEDS)
        payload = read_json(output / "summary.json")
        self.assertEqual(payload["datasets"], ["sms", "agnews"])
        self.assertEqual(payload["method_summary"], tables["method_summary"])
        manifest = read_json(output / "manifest.json")
        self.assertEqual(manifest["status"], "completed")
        self.assertEqual(set(manifest["input_sha256"]), {"sms", "agnews"})
        for dataset, root in (("sms", self.sms), ("agnews", self.agnews)):
            self.assertEqual(manifest["input_sha256"][dataset]["results.json"], results_hashes[dataset])
            self.assertEqual(hashlib.sha256((root / "results.json").read_bytes()).hexdigest(), results_hashes[dataset])
            self.assertIn("seed_3/budget_4/repair.json", manifest["input_sha256"][dataset])
        for name, digest in manifest["output_sha256"].items():
            self.assertEqual(hashlib.sha256((output / name).read_bytes()).hexdigest(), digest)
        for stem in ("compare_macro_f1", "compare_paired_macro_f1"):
            self.assertTrue((output / f"{stem}.png").read_bytes().startswith(b"\x89PNG"))
            self.assertTrue((output / f"{stem}.pdf").read_bytes().startswith(b"%PDF"))
        text = (output / "SUMMARY.md").read_text(encoding="utf-8")
        self.assertIn("not a confidence interval", text)
        self.assertIn("Business", text)
        self.assertIn("spam", text)
        self.assertIn("no cross-dataset mean F1", text)
        with self.assertRaises(FileExistsError):
            comparison.compare(self.sms, self.agnews, output, BUDGETS, SEEDS)
        empty = self.directory / "existing_empty"
        empty.mkdir()
        with self.assertRaises(FileExistsError):
            comparison.compare(self.sms, self.agnews, empty, BUDGETS, SEEDS)

    def test_output_is_not_allowed_inside_either_input(self):
        for root in (self.sms, self.agnews):
            with self.subTest(root=root), self.assertRaisesRegex(ValueError, "outside both immutable"):
                comparison.compare(self.sms, self.agnews, root / "report", BUDGETS, SEEDS)


if __name__ == "__main__":
    unittest.main()
