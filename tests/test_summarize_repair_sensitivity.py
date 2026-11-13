"""Hand-computed contrasts verify the fixed-C report without model training."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from project import summarize_repair_sensitivity as report


def fixture_rows():
    rows = []
    for dataset in report.DATASETS:
        for c_value in report.C_VALUES:
            rows.append({"dataset": dataset, "budget": 0, "seed": None, "C": c_value,
                         "method": "Weak", "query_count": 0, "macro_f1": .4,
                         "accuracy": .5, "recall_class_1": .2})
            for budget in report.BUDGETS:
                for seed in report.SEEDS:
                    # SMS has genuine within-cell C reversals; AG News never does.
                    delta = seed / 10 * (-1 if c_value == 10000 else 1) if dataset == "sms" else -.1
                    values = {"Direct": .3, "Weak+Gold": .5, "Repair+Gold": .5 + delta}
                    for method in report.METHODS:
                        rows.append({"dataset": dataset, "budget": budget, "seed": seed,
                                     "C": c_value, "method": method, "query_count": budget,
                                     "macro_f1": values[method], "accuracy": .6,
                                     "recall_class_1": .5 + delta if method == "Repair+Gold" else .5,
                                     "n_gold": budget, "additional_training_queries": 0})
    return rows


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def fixture_run(root):
    root.mkdir()
    protocol = report.read_json(Path(report.__file__).with_name("repair_sensitivity_protocol.json"))
    write_json(root / "results.json", fixture_rows())
    write_json(root / "status.json", {"status": "completed", "result_rows": 222})
    write_json(root / "protocol_snapshot.json", protocol)
    write_json(root / "config.json", {"protocol_version": report.VERSION, "protocol": protocol,
                                      "source_sha256": {"project/run_repair_sensitivity.py": "a" * 64}})


class SensitivitySummaryTests(unittest.TestCase):
    def setUp(self):
        self.rows = fixture_rows()

    def test_complete_grid_and_independent_mean_sd(self):
        tables = report.aggregate(self.rows)
        self.assertEqual(len(tables["paired_deltas"]), 72)
        self.assertEqual(len(tables["repair_delta_summary"]), 24)
        self.assertEqual(len(tables["method_summary"]), 78)
        self.assertEqual(len(tables["per_cell_C_signs"]), 24)
        sms = next(row for row in tables["repair_delta_summary"]
                   if row["dataset"] == "sms" and row["budget"] == 20 and row["C"] == 100)
        self.assertAlmostEqual(sms["delta_mean"], .2)
        self.assertAlmostEqual(sms["delta_sd"], .1)
        self.assertEqual(sms["positive_seeds"], 3)
        self.assertAlmostEqual(sms["repair_minus_direct_mean"], .4)
        self.assertAlmostEqual(sms["weak_gold_minus_direct_mean"], .2)
        agnews = next(row for row in tables["repair_delta_summary"]
                      if row["dataset"] == "agnews" and row["budget"] == 20 and row["C"] == 100)
        self.assertAlmostEqual(agnews["delta_mean"], -.1)
        self.assertAlmostEqual(agnews["delta_sd"], 0)
        self.assertEqual(agnews["negative_seeds"], 3)

    def test_all_C_pairs_and_seed_sign_reversals_are_retained(self):
        tables = report.aggregate(list(reversed(self.rows)))
        sms = [row for row in tables["per_cell_C_signs"] if row["dataset"] == "sms"]
        agnews = [row for row in tables["per_cell_C_signs"] if row["dataset"] == "agnews"]
        self.assertTrue(all(row["sign_flip"] for row in sms))
        self.assertTrue(all(row["positive_C"] == 2 and row["negative_C"] == 1 for row in sms))
        self.assertTrue(all(not row["sign_flip"] and row["negative_C"] == 3 for row in agnews))
        self.assertEqual({row["C"] for row in tables["paired_deltas"]}, {100, 1000, 10000})

    def test_zero_and_positive_are_not_a_sign_reversal(self):
        for row in self.rows:
            if row["dataset"] == "sms" and row["C"] == 10000 and row["method"] == "Repair+Gold":
                row["macro_f1"] = .5 + 5e-13
        changes = report.aggregate(self.rows)["per_cell_C_signs"]
        sms = [row for row in changes if row["dataset"] == "sms"]
        self.assertTrue(all(not row["sign_flip"] and row["zero_C"] == 1 for row in sms))

    def test_weak_is_not_repeated_as_three_seeds(self):
        weak = [row for row in report.aggregate(self.rows)["method_summary"] if row["method"] == "Weak"]
        self.assertEqual(len(weak), 6)
        self.assertTrue(all(row["budget"] == 0 and row["n_seeds"] == 1 for row in weak))
        self.assertTrue(all(row["macro_f1_sd"] is None for row in weak))

    def test_reject_missing_duplicate_and_incompatible_cells(self):
        with self.assertRaisesRegex(ValueError, "222"):
            report.aggregate(self.rows[:-1])
        duplicate = copy.deepcopy(self.rows)
        duplicate[-1] = duplicate[-2]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            report.aggregate(duplicate)
        incompatible = copy.deepcopy(self.rows)
        incompatible[-1]["C"] = 25
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            report.aggregate(incompatible)

    def test_reject_malformed_metrics_and_budget_accounting(self):
        for field, value in (("macro_f1", float("nan")), ("accuracy", float("inf")),
                             ("recall_class_1", 1.01), ("macro_f1", True),
                             ("query_count", 1), ("n_gold", 1),
                             ("additional_training_queries", 1), ("budget", 150.0),
                             ("seed", True), ("protocol_version", "other")):
            with self.subTest(field=field, value=value):
                rows = copy.deepcopy(self.rows)
                rows[-1][field] = value
                with self.assertRaises(ValueError):
                    report.aggregate(rows)

    def test_reject_unfinished_or_changed_protocol(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "input"
            fixture_run(root)
            report.validate_run(root)
            write_json(root / "status.json", {"status": "running"})
            with self.assertRaisesRegex(ValueError, "not completed"):
                report.validate_run(root)
            write_json(root / "status.json", {"status": "completed"})
            protocol = report.read_json(root / "protocol_snapshot.json")
            protocol["C_values"] = [100, 1000]
            write_json(root / "protocol_snapshot.json", protocol)
            with self.assertRaisesRegex(ValueError, "C_values"):
                report.validate_run(root)

    def test_report_manifest_and_overwrite_protection(self):
        with tempfile.TemporaryDirectory() as temp:
            root, output = Path(temp) / "input", Path(temp) / "report"
            fixture_run(root)
            input_hash = report.sha256(root / "results.json")
            with patch.object(report, "make_figure") as figure:
                tables = report.summarize(root, output)
            figure.assert_called_once()
            self.assertEqual(len(tables["paired_deltas"]), 72)
            manifest = report.read_json(output / "manifest.json")
            self.assertEqual(manifest["input_sha256"][report.repo_relative(root / "results.json")], input_hash)
            self.assertEqual(manifest["new_label_queries"], 0)
            self.assertEqual(manifest["refits"], 0)
            for name, digest in manifest["output_sha256"].items():
                self.assertEqual(report.sha256(name), digest)
            self.assertEqual(report.sha256(root / "results.json"), input_hash)
            with self.assertRaises(FileExistsError):
                report.summarize(root, output)
            with self.assertRaisesRegex(ValueError, "outside"):
                report.summarize(root, root / "nested_report")

    def test_source_mutation_during_report_is_not_certified(self):
        with tempfile.TemporaryDirectory() as temp:
            root, output = Path(temp) / "input", Path(temp) / "report"
            fixture_run(root)
            def change_input(*_):
                (root / "results.json").write_text("[]", encoding="utf-8")
            with patch.object(report, "make_figure", side_effect=change_input):
                with self.assertRaisesRegex(ValueError, "Source changed"):
                    report.summarize(root, output)
            self.assertFalse((output / "manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
