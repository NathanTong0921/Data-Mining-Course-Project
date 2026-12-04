"""Hand-computed aggregation and provenance checks; no experiment is rerun."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from project import summarize_budget_v2 as summary


ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fixture(root):
    """Two budgets, three seeds; paired deltas are deliberately correlated."""
    protocol_path = ROOT / "project/budget_protocol_v2.json"
    protocol = read_json(protocol_path)
    runtime = {"solver_profile": "author", "solver_seconds": 600, "startup_seconds": 60,
               "repair_seconds": 600, "label_model_epochs": 500}
    root.mkdir()
    (root / "protocol_snapshot.json").write_bytes(protocol_path.read_bytes())
    write_json(root / "config.json", {
        "mode": "budget", "protocol_version": summary.VERSION, "protocol": protocol,
        "source_sha256": {"project/budget_protocol_v2.json": hashlib.sha256(protocol_path.read_bytes()).hexdigest()},
        "arguments": {"dataset": "sms", "budgets": [2, 4], "seeds": [1, 2, 3], **runtime},
        "runtime_overrides": runtime, "development_label_queries": 0})
    train_ids = [f"train_{i}" for i in range(8)]
    write_json(root / "split.json", {"split_seed": protocol["split"]["seed"],
        "stratified_using_labels": False, "train_ids": train_ids, "test_ids": ["test_0", "test_1"],
        "train_rows": 8, "test_rows": 2})
    original = {"n_rows": 8, "n_rules": 1, "coverage": .5, "conflict_rate": .125}
    write_json(root / "baseline.json", {"rule_stats": original})
    rows = [{"mode": "budget", "protocol_version": summary.VERSION, "dataset": "sms", "seed": None,
             "budget": 0, "query_count": 0, "n_gold": 0, "method": "Weak", "C": 1000,
             "additional_training_queries": 0, "classifier_seconds": .1, "macro_f1": .4,
             "recall_class_1": .2, "accuracy": .6, "recall_class_0": .9}]
    values = {"Direct": [.5, .6, .7], "Weak+Gold": [.6, .5, .7], "Repair+Gold": [.7, .5, .6]}
    statuses = ("repaired", "partial_target_realization", "fallback_original")
    for seed in (1, 2, 3):
        for budget in (2, 4):
            folder = root / f"seed_{seed}/budget_{budget}"
            ids = train_ids[:budget]
            write_json(folder / "paid_prefix.json", {"query_count": budget,
                "entries": [{"id": value, "position": pos, "label": pos % 2} for pos, value in enumerate(ids)]})
            selection = {"paid_ids": ids, "paid_count": budget, "new_label_queries": 0,
                         "selected_C": 100, "status": "selected"}
            write_json(folder / "C_selection.json", selection)
            repair = {"dataset": "sms", "seed": seed, "query_count": budget, "queried_ids": ids,
                "solver_profile": "author", "solver_seconds": 600, "worker_startup_seconds": 60,
                "repair_time_limit_seconds": 600, "status": statuses[seed - 1],
                "parameters": {key: protocol["repair"][key] for key in (
                    "lf_acc_thresh", "instance_acc_thresh", "min_non_abstain_thresh",
                    "instance_acc_on_valid", "use_non_abstain")},
                "nodes_before": [3], "nodes_before_total": 3, "nodes_after": [3 if seed == 3 else 5],
                "nodes_after_total": 3 if seed == 3 else 5, "target_match_rate": {1: 1, 2: .75, 3: None}[seed],
                "total_seconds": seed * 2, "solver": {"status": "Optimal" if seed != 3 else "Invalid",
                    "valid": seed != 3, "total_seconds": .5}, "worker": None}
            if seed == 3:
                repair["fallback_reason"] = "invalid_or_missing_solver_solution"
            write_json(folder / "repair.json", {"repair": repair, "before_rule_stats": original,
                "after_rule_stats": original if seed == 3 else {**original, "coverage": .8, "conflict_rate": .2},
                "label_model_seconds": .2})
            for method in summary.METHODS:
                metric = values[method][seed - 1] + (.1 if budget == 4 else 0)
                row = {"mode": "budget", "protocol_version": summary.VERSION, "dataset": "sms",
                    "seed": seed, "budget": budget, "method": method, "query_count": budget, "n_gold": budget,
                    "C": 100, "C_selection_status": "selected", "additional_training_queries": 0,
                    "source_class_counts_and_weights": {"gold": {"class_0": budget // 2, "class_1": budget // 2}},
                    "classifier_seconds": .1, "classifier_status": "fitted", "macro_f1": metric,
                    "recall_class_1": metric / 2, "accuracy": .8, "recall_class_0": .9,
                    "repair": repair if method == "Repair+Gold" else None}
                rows.append(row)
                write_json(folder / f"{method.replace('+', '_')}_training.json", {**row, "paid_ids": ids})
    write_json(root / "results.json", rows)
    write_json(root / "status.json", {"status": "completed", "result_rows": len(rows), "elapsed_seconds": 50,
        "repair_statuses": [row["repair"]["status"] for row in rows if row.get("repair")]})
    write_json(root / "evaluation_boundary.json", {"all_requested_fits_completed": True,
        "evaluated_after_all_fits": True, "test_labels_used_for_selection_or_tuning": False,
        "fitted_method_count": len(rows), "requested_budgets": [2, 4], "requested_seeds": [1, 2, 3]})


class SummaryV2Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "run"
        fixture(self.root)

    def validate(self):
        return summary.validate_run(self.root, [2, 4], [1, 2, 3])

    def edit(self, filename, change):
        path = self.root / filename
        obj = read_json(path)
        change(obj)
        write_json(path, obj)

    def test_hand_calculated_mean_and_sample_sd(self):
        tables = summary.aggregate(self.validate())
        direct = next(row for row in tables["method_summary"] if row["method"] == "Direct" and row["budget"] == 2)
        self.assertAlmostEqual(direct["macro_f1_mean"], .6)
        self.assertAlmostEqual(direct["macro_f1_sd"], .1)
        self.assertAlmostEqual(direct["recall_class_1_mean"], .3)
        self.assertAlmostEqual(direct["recall_class_1_sd"], .05)
        weak = [row for row in tables["method_summary"] if row["method"] == "Weak"]
        self.assertEqual(len(weak), 1)
        self.assertEqual(weak[0]["budget"], 0)
        self.assertEqual(weak[0]["n_observations"], 1)
        self.assertEqual(weak[0]["n_query_seeds"], 0)
        self.assertIsNone(weak[0]["macro_f1_sd"])

    def test_paired_deltas_use_same_seed_not_difference_of_error_bars(self):
        tables = summary.aggregate(self.validate())
        rows = {row["comparison"]: row for row in tables["paired_deltas"]
                if row["budget"] == 2 and row["metric"] == "macro_f1"}
        vs_weak = rows["Repair+Gold - Weak+Gold"]  # [.1, 0, -.1]
        self.assertAlmostEqual(vs_weak["delta_mean"], 0)
        self.assertAlmostEqual(vs_weak["delta_sd"], .1)
        self.assertEqual([vs_weak[k] for k in ("wins", "ties", "losses")], [1, 1, 1])
        vs_direct = rows["Repair+Gold - Direct"]  # [.2, -.1, -.1]
        self.assertAlmostEqual(vs_direct["delta_mean"], 0)
        self.assertAlmostEqual(vs_direct["delta_sd"], .03 ** .5)
        self.assertEqual([vs_direct[k] for k in ("wins", "ties", "losses")], [1, 0, 2])
        self.assertEqual(len(tables["paired_deltas_per_seed"]), 2 * 2 * 4 * 3)

    def test_partial_and_fallback_cells_are_kept_with_null_diagnostics(self):
        run = self.validate()
        self.assertEqual(len(run["diagnostics"]), 6)
        fallback = [row for row in run["diagnostics"] if row["fallback"]]
        self.assertEqual(len(fallback), 2)
        self.assertTrue(all(row["target_match_rate"] is None for row in fallback))
        self.assertTrue(all(row["tree_seconds"] is None for row in fallback))
        self.assertEqual([row["gold_spam_count"] for row in fallback], [1, 2])
        repaired = [row for row in summary.aggregate(run)["method_summary"] if row["method"] == "Repair+Gold"]
        self.assertTrue(all(row["n_query_seeds"] == 3 for row in repaired))

    def test_missing_result_cell_is_refused(self):
        self.edit("results.json", lambda rows: rows.pop())
        with self.assertRaisesRegex(ValueError, "Incomplete grid"):
            self.validate()

    def test_duplicate_result_cell_is_refused(self):
        self.edit("results.json", lambda rows: rows.append(deepcopy(rows[1])))
        with self.assertRaisesRegex(ValueError, "Duplicate result cell"):
            self.validate()

    def test_duplicate_zero_query_reference_is_refused(self):
        self.edit("results.json", lambda rows: rows.append(deepcopy(rows[0])))
        with self.assertRaisesRegex(ValueError, "Duplicate result cell"):
            self.validate()

    def test_mixed_protocol_is_refused(self):
        self.edit("results.json", lambda rows: rows[-1].update(protocol_version="old-v1"))
        with self.assertRaisesRegex(ValueError, "Mixed dataset/mode/protocol"):
            self.validate()

    def test_unfinished_root_status_is_refused_even_with_all_rows(self):
        self.edit("status.json", lambda status: status.update(status="running"))
        with self.assertRaisesRegex(ValueError, "must be completed"):
            self.validate()

    def test_default_grid_does_not_silently_accept_small_run(self):
        with self.assertRaisesRegex(ValueError, "Configured grid differs"):
            summary.validate_run(self.root)

    def test_missing_diagnostic_artifact_is_refused(self):
        (self.root / "seed_1/budget_2/repair.json").unlink()
        with self.assertRaises(FileNotFoundError):
            self.validate()

    def test_protocol_snapshot_hash_is_checked(self):
        self.edit("config.json", lambda config: config["source_sha256"].update({"project/budget_protocol_v2.json": "wrong"}))
        with self.assertRaisesRegex(ValueError, "source hash mismatch"):
            self.validate()

    def test_nan_metric_is_refused(self):
        self.edit("results.json", lambda rows: rows[1].update(macro_f1=float("nan")))
        with self.assertRaisesRegex(ValueError, "Invalid macro_f1"):
            self.validate()

    def test_shared_c_mismatch_is_refused(self):
        self.edit("results.json", lambda rows: rows[1].update(C=1000))
        with self.assertRaisesRegex(ValueError, "Shared C mismatch"):
            self.validate()

    def test_diagnostic_tamper_is_refused(self):
        self.edit("seed_1/budget_2/repair.json", lambda repair: repair["repair"].update(total_seconds=999))
        with self.assertRaisesRegex(ValueError, "Repair/results diagnostics mismatch"):
            self.validate()

    def test_duplicate_expected_grid_values_are_not_silently_deduplicated(self):
        with self.assertRaisesRegex(ValueError, "Duplicate expected budgets"):
            summary.validate_run(self.root, [2, 2, 4], [1, 2, 3])

    def test_non_nested_prefix_is_refused(self):
        self.edit("seed_1/budget_4/paid_prefix.json", lambda paid: paid["entries"].reverse())
        with self.assertRaisesRegex(ValueError, "Non-nested paid prefixes"):
            self.validate()

    def test_single_value_sd_is_undefined(self):
        self.assertEqual(summary.numeric_summary([.5]), {"n": 1, "mean": .5, "sd": None})

    def test_end_to_end_outputs_hashes_figures_and_overwrite_protection(self):
        output = self.root.parent / "report"
        original_hash = hashlib.sha256((self.root / "results.json").read_bytes()).hexdigest()
        tables = summary.summarize(self.root, output, [2, 4], [1, 2, 3])
        manifest = read_json(output / "manifest.json")
        self.assertEqual(manifest["status"], "completed")
        self.assertEqual(manifest["input_sha256"]["results.json"], original_hash)
        self.assertEqual(hashlib.sha256((self.root / "results.json").read_bytes()).hexdigest(), original_hash)
        self.assertIn("seed_3/budget_4/repair.json", manifest["input_sha256"])
        self.assertEqual(read_json(output / "summary.json")["method_summary"], tables["method_summary"])
        self.assertIn("not a confidence interval", (output / "SUMMARY.md").read_text(encoding="utf-8"))
        for metric in ("macro_f1", "recall_class_1"):
            self.assertTrue((output / f"budget_{metric}.png").read_bytes().startswith(b"\x89PNG"))
            self.assertTrue((output / f"budget_{metric}.pdf").read_bytes().startswith(b"%PDF"))
        for name, digest in manifest["output_sha256"].items():
            self.assertEqual(hashlib.sha256((output / name).read_bytes()).hexdigest(), digest)
        with self.assertRaises(FileExistsError):
            summary.summarize(self.root, output, [2, 4], [1, 2, 3])
        empty = self.root.parent / "empty"
        empty.mkdir()
        with self.assertRaises(FileExistsError):
            summary.summarize(self.root, empty, [2, 4], [1, 2, 3])

    def test_output_cannot_change_input_run(self):
        with self.assertRaisesRegex(ValueError, "outside the immutable input"):
            summary.summarize(self.root, self.root / "summary", [2, 4], [1, 2, 3])


if __name__ == "__main__":
    unittest.main()
