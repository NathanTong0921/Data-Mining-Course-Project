"""Independent known factorial responses and invalid bookkeeping examples."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from project import summarize_repair_mechanism as report


def fixture_rows():
    rows = []
    for dataset in report.DATASETS:
        for budget in report.BUDGETS:
            for seed in report.SEEDS:
                for weighting in report.WEIGHTINGS:
                    # Genuine interactions; changing weighting reverses the isolated old effect.
                    old_effect = .05 * seed * (1 if weighting == "class_balanced" else -1)
                    full_score = .5 if dataset == "sms" else .3
                    scores = (.4, .4 + old_effect, .6, full_score)
                    for arm, score in zip(report.ARMS, scores):
                        n_old, n_new = 60, (40 if arm in ("new_only", "full") else 0)
                        old_mass = (.5 if n_new == 0 else .35 if weighting == "class_balanced" else .3)
                        rows.append({"dataset": dataset, "budget": budget, "seed": seed,
                                     "weighting": weighting, "arm": arm, "C": 1000,
                                     "query_count": budget, "macro_f1": score, "accuracy": .7,
                                     "recall_class_1": .8, "n_gold": budget, "n_weak": n_old + n_new,
                                     "n_old_weak": n_old, "n_new_weak": n_new,
                                     "weight_gold": .5, "weight_weak": .5,
                                     "weight_old_weak": old_mass, "weight_new_weak": .5 - old_mass,
                                     "additional_training_queries": 0})
    return rows


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def fixture_run(root):
    root.mkdir()
    protocol = report.read_json(Path(report.__file__).with_name("repair_mechanism_protocol.json"))
    write_json(root / "results.json", fixture_rows())
    write_json(root / "status.json", {"status": "completed", "result_rows": 192, "factorial_rows": 48,
                                       "new_label_queries": 0})
    write_json(root / "protocol_snapshot.json", protocol)
    write_json(root / "config.json", {"protocol_version": report.VERSION, "protocol": protocol,
                                      "source_sha256": {"project/run_repair_mechanism.py": "a" * 64}})


class MechanismSummaryTests(unittest.TestCase):
    def setUp(self):
        self.rows = fixture_rows()

    def test_complete_grid_known_six_contrasts_and_nonadditivity(self):
        tables = report.aggregate(self.rows)
        self.assertEqual(len(tables["factorial_deltas"]), 48)
        self.assertEqual(len(tables["contrast_summary"]), 96)
        self.assertEqual(len(tables["method_summary"]), 64)
        self.assertEqual(len(tables["cohort_summary"]), 64)
        block = next(row for row in tables["factorial_deltas"] if row["dataset"] == "sms"
                     and row["budget"] == 20 and row["seed"] == 1 and row["weighting"] == "class_balanced")
        expected = {"total": .1, "old_without_new": .05, "new_without_old": .2,
                    "old_with_new": -.1, "new_with_old": .05, "interaction": -.15}
        for key, value in expected.items():
            self.assertAlmostEqual(block[key], value)
        self.assertNotAlmostEqual(block["old_without_new"] + block["new_without_old"], block["total"])
        self.assertAlmostEqual(block["old_without_new"] + block["new_without_old"] + block["interaction"], block["total"])
        self.assertAlmostEqual(block["old_without_new"] + block["new_with_old"], block["total"])
        self.assertAlmostEqual(block["new_without_old"] + block["old_with_new"], block["total"])

    def test_seed_sd_weight_tracks_and_datasets_stay_separate(self):
        stats = report.aggregate(list(reversed(self.rows)))["contrast_summary"]
        def entry(dataset, weighting, contrast):
            return next(row for row in stats if row["dataset"] == dataset and row["budget"] == 20
                        and row["weighting"] == weighting and row["contrast"] == contrast)
        old = entry("sms", "class_balanced", "old_without_new")
        self.assertAlmostEqual(old["mean"], .1)
        self.assertAlmostEqual(old["sd"], .05)
        self.assertEqual(old["n_seeds"], 3)
        self.assertEqual(old["positive_seeds"], 3)
        uniform = entry("sms", "uniform_weak", "old_without_new")
        self.assertAlmostEqual(uniform["mean"], -.1)
        self.assertEqual(uniform["negative_seeds"], 3)
        self.assertAlmostEqual(entry("sms", "class_balanced", "total")["mean"], .1)
        self.assertAlmostEqual(entry("agnews", "class_balanced", "total")["mean"], -.1)

    def test_cohort_summary_and_empty_weak_source(self):
        tables = report.aggregate(self.rows)
        full = next(row for row in tables["cohort_summary"] if row["arm"] == "full"
                    and row["dataset"] == "sms" and row["budget"] == 20 and row["weighting"] == "uniform_weak")
        self.assertEqual(full["n_old_weak_mean"], 60)
        self.assertEqual(full["n_new_weak_mean"], 40)
        self.assertAlmostEqual(full["weight_old_weak_mean"], .3)
        self.assertAlmostEqual(full["weight_new_weak_mean"], .2)
        for row in self.rows:
            row.update(n_weak=0, n_old_weak=0, n_new_weak=0,
                       weight_gold=1., weight_weak=0., weight_old_weak=0., weight_new_weak=0.)
        report.validate_rows(self.rows)

    def test_generic_old_support_losses_are_retained(self):
        for row in self.rows:
            if row["arm"] in ("old_only", "full"):
                row["n_old_weak"] = 50
                row["n_weak"] = 50 + row["n_new_weak"]
                if row["weighting"] == "uniform_weak":
                    row["weight_old_weak"] = .5 * 50 / row["n_weak"]
                    row["weight_new_weak"] = .5 - row["weight_old_weak"]
        self.assertTrue(all(row["old_lost"] == 10 for row in report.aggregate(self.rows)["factorial_deltas"]))

    def test_reject_missing_duplicate_and_mismatched_C(self):
        with self.assertRaisesRegex(ValueError, "192"):
            report.aggregate(self.rows[:-1])
        rows = copy.deepcopy(self.rows)
        rows[-1] = rows[-2]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            report.aggregate(rows)
        rows = copy.deepcopy(self.rows)
        rows[-1]["C"] = 100
        with self.assertRaisesRegex(ValueError, "C differs"):
            report.aggregate(rows)

    def test_reject_invalid_metrics_counts_and_source_masses(self):
        changes = (("macro_f1", float("nan")), ("accuracy", 1.1), ("recall_class_1", True),
                   ("query_count", 1), ("n_gold", 1), ("n_weak", -1), ("seed", True),
                   ("n_old_weak", 59), ("weight_gold", .6), ("weight_new_weak", .1),
                   ("additional_training_queries", 1), ("protocol_version", "other"))
        for field, value in changes:
            with self.subTest(field=field):
                rows = copy.deepcopy(self.rows)
                rows[-1][field] = value
                with self.assertRaises(ValueError):
                    report.validate_rows(rows)

    def test_reject_uniform_weak_weighting_and_cross_arm_cohort_errors(self):
        rows = copy.deepcopy(self.rows)
        rows[-1].update(weight_old_weak=.35, weight_new_weak=.15)
        with self.assertRaisesRegex(ValueError, "Uniform-weak"):
            report.validate_rows(rows)
        rows = copy.deepcopy(self.rows)
        for row in rows:
            if row["arm"] == "original":
                row.update(n_old_weak=59, n_new_weak=1, weight_old_weak=.5 * 59 / 60, weight_new_weak=.5 / 60)
        with self.assertRaisesRegex(ValueError, "Old-only arms"):
            report.validate_rows(rows)
        rows = copy.deepcopy(self.rows)
        rows[-1].update(n_old_weak=70, n_weak=110, weight_old_weak=.5 * 70 / 110, weight_new_weak=.5 * 40 / 110)
        with self.assertRaisesRegex(ValueError, "Counts differ"):
            report.validate_rows(rows)

    def test_tolerance_ties_without_dropping_blocks(self):
        for row in self.rows:
            if row["arm"] == "full":
                row["macro_f1"] = .4 + 5e-13
        totals = [row for row in report.aggregate(self.rows)["contrast_summary"] if row["contrast"] == "total"]
        self.assertEqual(len(totals), 16)
        self.assertTrue(all(row["tied_seeds"] == 3 for row in totals))

    def test_protocol_grid_and_contrast_formula_are_checked(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "input"
            fixture_run(source)
            report.validate_run(source)
            protocol = report.read_json(source / "protocol_snapshot.json")
            protocol["contrasts"]["interaction"] = "F11 - F00"
            write_json(source / "protocol_snapshot.json", protocol)
            with self.assertRaisesRegex(ValueError, "Contrast definition"):
                report.validate_run(source)

    def test_report_manifest_scope_and_overwrite_protection(self):
        with tempfile.TemporaryDirectory() as temp:
            source, output = Path(temp) / "input", Path(temp) / "report"
            fixture_run(source)
            digest = report.sha256(source / "results.json")
            with patch.object(report, "make_figure") as plot:
                tables = report.summarize(source, output)
            plot.assert_called_once()
            self.assertEqual(len(tables["factorial_deltas"]), 48)
            manifest = report.read_json(output / "manifest.json")
            self.assertEqual(manifest["new_label_queries"], 0)
            self.assertEqual(manifest["refits"], 0)
            self.assertEqual(manifest["input_sha256"][report.repo_relative(source / "results.json")], digest)
            for name, expected in manifest["output_sha256"].items():
                self.assertEqual(report.sha256(name), expected)
            summary = (output / "SUMMARY.md").read_text(encoding="utf-8")
            self.assertIn("0 / 24 source cells", summary)
            self.assertIn("not known corrections", summary)
            self.assertEqual(report.sha256(source / "results.json"), digest)
            with self.assertRaises(FileExistsError):
                report.summarize(source, output)
            with self.assertRaisesRegex(ValueError, "outside"):
                report.summarize(source, source / "report")

    def test_unfinished_or_mutating_source_is_not_certified(self):
        with tempfile.TemporaryDirectory() as temp:
            source, output = Path(temp) / "input", Path(temp) / "report"
            fixture_run(source)
            write_json(source / "status.json", {"status": "running"})
            with self.assertRaisesRegex(ValueError, "not completed"):
                report.validate_run(source)
            write_json(source / "status.json", {"status": "completed"})
            def mutate(*_):
                (source / "results.json").write_text("[]", encoding="utf-8")
            with patch.object(report, "make_figure", side_effect=mutate):
                with self.assertRaisesRegex(ValueError, "Source changed"):
                    report.summarize(source, output)
            self.assertFalse((output / "manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
