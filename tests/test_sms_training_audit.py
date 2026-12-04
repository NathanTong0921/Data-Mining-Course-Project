import unittest

import numpy as np

from project.audit_sms_training_labels import KEYWORDS, audit_seed, summarize


class SmsTrainingAuditTests(unittest.TestCase):
    def test_cohorts_exclude_paid_ham_and_newly_covered_rows(self):
        texts = ["Claim!", "prizes", "PRIZE", "claim", "claim", "ordinary", "reclaim"]
        rows = audit_seed(1, np.array([0, 0, -1, 0, 0, 1, 0]),
                          np.array([1, 1, 1, 1, 1, 0, 1]),
                          np.array([1, 1, 1, 0, 1, 1, 1]),
                          np.array([bool(KEYWORDS.search(text)) for text in texts]), [4])
        self.assertEqual([(r["n"], r["original_spam"], r["repaired_spam"]) for r in rows],
                         [(4, 1, 3), (1, 0, 1)])

    def test_percentages_average_seeds_before_rounding(self):
        rows = [{"group": "covered spam", "n": 10, "original_spam": 1, "repaired_spam": 8},
                {"group": "covered spam", "n": 20, "original_spam": 0, "repaired_spam": 4}]
        item, = summarize(rows)
        self.assertEqual(item["original_spam_mean_pct"], 5.0)
        self.assertEqual(item["repaired_spam_mean_pct"], 50.0)
