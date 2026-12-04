import unittest

from project.portable_paths import repo_path
from project.summarize_label_efficiency import read_rows
from project.summarize_report_main import DEFAULT_INPUT, summarize


class ReportMainTests(unittest.TestCase):
    def setUp(self):
        self.rows = read_rows(repo_path(DEFAULT_INPUT))

    def test_matches_published_sms_and_imdb_results(self):
        scores, counts = summarize(self.rows)
        self.assertEqual((len(scores), len(counts)), (24, 6))
        sms = next(s for s in scores if (s["dataset"], s["representation"], s["budget"]) == ("sms", "tfidf", 100))
        self.assertEqual(sms["settings"], 10)
        self.assertAlmostEqual(sms["delta_macro_f1_points"], 30.82, places=2)
        imdb = next(s for s in counts if (s["dataset"], s["representation"]) == ("imdb", "tfidf"))
        self.assertEqual((imdb["positive"], imdb["tie"], imdb["negative"]), (0, 1, 39))

    def test_rejects_incomplete_and_duplicate_grids(self):
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            summarize(self.rows[:-1])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            summarize(self.rows[:-1] + [self.rows[0]])

    def test_rejects_a_different_policy_or_broken_pair(self):
        self.rows[0]["policy"] = "uncertainty"
        with self.assertRaisesRegex(ValueError, "policy"):
            summarize(self.rows)
        self.rows[0].update(policy="random", minilm_delta_macro_f1="nan")
        with self.assertRaisesRegex(ValueError, "paired delta"):
            summarize(self.rows)
