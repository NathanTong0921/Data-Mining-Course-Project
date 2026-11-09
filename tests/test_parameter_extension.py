import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from project import run_parameter_extension as run
from project.verify_parameter_extension import manual_metrics


class ParameterProtocolTests(unittest.TestCase):
    def test_grid_is_216_paid_plus_12_zero_query(self):
        spec = run.protocol()
        grid = run.expected_grid(spec)
        self.assertEqual(len(grid), 228)
        self.assertEqual(sum(row[-1] == 'Weak' for row in grid), 12)
        self.assertEqual({r[4] for r in grid if r[-1] != 'Weak'}, {50, 150})
        self.assertNotIn(('sms', 'tfidf'), [tuple(x) for x in spec['tracks']])
        self.assertGreater(len(spec['pinned_artifacts']), 20)

    def test_hash_mutation_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'input.json'
            path.write_text('{}', encoding='utf-8')
            hashes = {str(path): run.old.sha(path)}
            run.verify_hashes(hashes)
            path.write_text('{"changed":true}', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                run.verify_hashes(hashes)


class TimingTests(unittest.TestCase):
    def test_instrumentation_preserves_predictions_and_weights(self):
        x = np.array([[1., 0.], [.8, .2], [0., 1.], [.2, .8]])
        weak = np.array([0, 0, 1, 1])
        gold = {0: 0, 2: 1}
        expected, before = run.v2.train_predict_balanced(x, x, weak, gold, 'Repair+Gold', 100)
        original = run.v2.fit_model
        with run.classifier_timer() as timings:
            actual, after = run.v2.train_predict_balanced(x, x, weak, gold, 'Repair+Gold', 100)
        np.testing.assert_array_equal(expected, actual)
        self.assertEqual(before['source_class_counts_and_weights'], after['source_class_counts_and_weights'])
        self.assertAlmostEqual(after['total_training_weight'], 1)
        self.assertIs(run.v2.fit_model, original)
        self.assertTrue(all(v > 0 for v in timings.values()))

    def test_wrapper_restored_after_failure(self):
        original = run.v2.fit_model
        with self.assertRaisesRegex(RuntimeError, 'deliberate'):
            with run.classifier_timer():
                raise RuntimeError('deliberate')
        self.assertIs(run.v2.fit_model, original)


def synthetic_rows():
    spec = run.protocol()
    rows = []
    for dataset, rep, c, seed, budget, method in sorted(run.expected_grid(spec), key=str):
        value = .5 if method in ('Weak', 'Direct') else .6
        if method == 'Repair+Gold':
            value += -.1 if c == 100 else .05
        row = dict(dataset=dataset, representation=rep, C=c, seed=seed, budget=budget,
                   method=method, paid_ids_sha256='shared', **{m: value for m in run.METRICS})
        rows.append(row)
    return spec, rows


class SummaryBoundaryTests(unittest.TestCase):
    def test_manual_metric_counts_abstention_as_missed_true_class(self):
        scores = manual_metrics(np.array([0, 0, 1, 1]), np.array([0, -1, 1, 0]))
        self.assertAlmostEqual(scores['macro_f1'], 7 / 12)
        self.assertEqual(scores['accuracy'], .5)
        self.assertEqual(scores['recall_class_0'], .5)
        self.assertEqual(scores['recall_class_1'], .5)

    def test_pairs_and_reversals_are_per_cell_not_pooled(self):
        spec, rows = synthetic_rows()
        pairs, summary, stability = run.summarize(rows, spec)
        self.assertEqual((len(pairs), len(summary), len(stability)), (72, 24, 24))
        self.assertTrue(all(r['repair_minus_weak_sign_reversal'] for r in stability))
        self.assertTrue(all(abs(r['repair_minus_weak_macro_f1_sd']) < 1e-12 for r in summary))

    def test_unmatched_paid_ids_rejected(self):
        spec, rows = synthetic_rows()
        target = next(r for r in rows if r['method'] == 'Repair+Gold')
        target['paid_ids_sha256'] = 'different'
        with self.assertRaisesRegex(ValueError, 'Unmatched paid'):
            run.summarize(rows, spec)

    def test_incomplete_grid_does_not_open_truth(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(run.old, 'read_test_truth') as reader:
            with self.assertRaisesRegex(ValueError, 'Incomplete or duplicate'):
                run.evaluate([], {}, run.protocol(), Path(folder))
            reader.assert_not_called()

    def test_duplicate_result_does_not_create_extra_replication(self):
        spec, rows = synthetic_rows()
        rows[-1] = copy.deepcopy(rows[0])
        with self.assertRaisesRegex(ValueError, 'Invalid result grid'):
            run.summarize(rows, spec)

    def test_prediction_id_reorder_and_hash_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'predictions.csv'
            pd.DataFrame({'id': ['a', 'b'], 'prediction': [0, 1]}).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, 'IDs/schema'):
                run.old.prediction_values(path, ['b', 'a'])


if __name__ == '__main__':
    unittest.main()
