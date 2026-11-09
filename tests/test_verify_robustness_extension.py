import unittest
import numpy as np
from project.verify_robustness_extension import metrics


class IndependentRobustnessMetricsTests(unittest.TestCase):
    def test_abstention_is_false_negative_not_removed_row(self):
        truth = np.array([0,0,1,1])
        pred = np.array([0,-1,1,-1])
        result = metrics(truth,pred)
        self.assertAlmostEqual(result['macro_f1'], 2/3)
        self.assertEqual(result['coverage'],0.5)
        self.assertEqual(result['global_accuracy'],0.5)
        self.assertEqual(result['recall_class_0'],0.5)

    def test_all_abstain_has_zero_macro_f1(self):
        result = metrics(np.array([0,1]), np.array([-1,-1]))
        self.assertEqual(result['macro_f1'],0)
        self.assertEqual(result['coverage'],0)

    def test_rejects_wrong_prediction_domain(self):
        with self.assertRaises(ValueError):
            metrics(np.array([0,1]),np.array([0,2]))


if __name__ == '__main__':
    unittest.main()
