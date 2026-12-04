import hashlib
import unittest

import pandas as pd

from project.verify_report_predictions import compare_number, score_saved_csv


class VerifyReportPredictionTests(unittest.TestCase):
    def setUp(self):
        self.test_rows = pd.DataFrame({"id": ["a", "b", "c", "d"], "label": [0, 1, 1, 0]})

    def score(self, data):
        return score_saved_csv(data, hashlib.sha256(data).hexdigest(), self.test_rows)

    def test_abstention_affects_full_set_macro_f1(self):
        score = self.score(b"id,prediction\na,0\nb,-1\nc,1\nd,1\n")
        self.assertAlmostEqual(score["macro_f1"], (2/3 + 1/2)/2)
        self.assertAlmostEqual(score["accuracy_on_covered"], 2/3)
        self.assertEqual(score["abstained"], 1)
        self.assertEqual(score["recall_class_1"], 0.5)

    def test_rejects_duplicate_holdout_id(self):
        with self.assertRaisesRegex(ValueError, "Prediction IDs"):
            self.score(b"id,prediction\na,0\nb,0\nc,1\nc,1\n")

    def test_rejects_changed_digest_and_discrepant_published_metric(self):
        with self.assertRaisesRegex(ValueError, "Changed prediction"):
            score_saved_csv(b"bad", "wrong", self.test_rows)
        with self.assertRaisesRegex(ValueError, "macro-F1"):
            compare_number(0.6, "0.5", "macro-F1")
