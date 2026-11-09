import copy
from pathlib import Path
import tempfile
import unittest
from project import summarize_compute_cost as costs
from project import run_cost_benchmarks as launch


def active_rows():
    rows = []
    for policy in costs.POLICIES:
        for budget, batches in [(50, 4), (150, 10)]:
            context = dict(dataset='sms', split_seed=20261012, policy=policy, seed=1,
                           budget=budget, cpu_threads=1, machine_exclusive=False)
            rows.append({**context, 'stage': 'selection_setup', 'method': 'controller', 'seconds': 2})
            rows.extend([{**context, 'stage': 'selection', 'method': 'controller', 'seconds': 1,
                          'controller_timings': {'cv_seconds': .4, 'fit_seconds': .3}} for _ in range(batches)])
            for stage, method in [('paid_cv', 'shared'), ('rule_repair', 'repaired'), ('rule_application', 'repaired'),
                    ('label_model_fit', 'repaired'), ('label_model_predict', 'repaired')]:
                rows.append({**context, 'stage': stage, 'method': method, 'representation': 'snorkel', 'seconds': 1})
            for method in costs.METHODS:
                for stage in ('classifier_fit', 'classifier_predict'):
                    rows.append({**context, 'stage': stage, 'method': method, 'representation': 'tfidf', 'seconds': 1})
    return rows


def robust_rows():
    rows = []
    for budget in (50, 150):
        context = dict(dataset='imdb', split_seed=20261012, seed=1, budget=budget,
            policy='random', host='same-host', numeric_threads=1,
            timing_mode='serial_benchmark', timing_origin='new')
        for stage, rep in [('selection_random_and_query_receipt', None), ('paid_cv', 'tfidf'),
            ('repair', None), ('repaired_lf_apply', 'snorkel'), ('label_model_fit_train_predict', 'snorkel'),
            ('label_model_test_predict', 'snorkel')]:
            rows.append({**context, 'stage': stage, 'representation': rep, 'seconds': 1})
        for rep in ('tfidf', 'minilm'):
            for method in costs.METHODS:
                rows.append({**context, 'stage': 'classifier_fit_and_train_test_predict',
                             'representation': rep, 'method': method, 'seconds': 1})
    return rows


class ComponentTests(unittest.TestCase):
    def test_handshake_io_is_distinct_from_algorithm_timeout(self):
        self.assertTrue(costs.handshake_io_failure({'status': 'fallback_original',
            'error': "PermissionError: [Errno 13] Permission denied: 'worker/ready.json'"}))
        self.assertTrue(costs.handshake_io_failure({'worker': {'error': 'PermissionError on worker/go.json'}}))
        self.assertFalse(costs.handshake_io_failure({'status': 'fallback_original',
            'fallback_reason': 'tree_worker_repair_timeout'}))
        self.assertFalse(costs.handshake_io_failure({'status': 'partial_target_realization'}))

    def test_repair_outcome_guard_keeps_timeout_but_rejects_io(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            costs.write_json(folder / 'config.json', {'dataset': 'imdb'})
            for budget in (50, 150):
                cell = folder / f'seed_1/budget_{budget}'
                cell.mkdir(parents=True)
                costs.write_json(cell / 'repair.json', {'repair': {'status': 'fallback_original',
                    'query_count': budget, 'queried_ids': [str(i) for i in range(budget)],
                    'fallback_reason': 'tree_worker_repair_timeout'}})
            records = costs.repair_outcomes(folder)
            self.assertEqual(len(records), 2)
            path = folder / 'seed_1/budget_50/repair.json'
            value = costs.read(path)
            value['repair']['error'] = 'PermissionError: worker/ready.json'
            costs.write_json(path, value)
            with self.assertRaisesRegex(ValueError, 'infrastructure failure'):
                costs.repair_outcomes(folder)

    def test_selection_accumulates_once_and_other_work_is_checkpoint_only(self):
        rows, _ = costs.active_components(active_rows(), 'sms', 'same-host')
        self.assertEqual(len(rows), 72)
        selection = [r for r in rows if r['component'] == 'recorded_acquisition' and r['policy'] == 'direct_uncertainty']
        self.assertEqual([r['seconds'] for r in selection], [6, 18])
        cv = [r for r in rows if r['component'] == 'paid_cv' and r['policy'] == 'direct_uncertainty']
        self.assertEqual([r['seconds'] for r in cv], [1, 1])
        self.assertTrue(all(r['is_endpoint_total'] is False for r in rows))

    def test_duplicate_batches_rejected(self):
        rows = active_rows()
        rows.append(copy.deepcopy(next(r for r in rows if r['stage'] == 'selection')))
        with self.assertRaisesRegex(ValueError, 'acquisition batches'):
            costs.active_components(rows, 'sms', 'same-host')

    def test_classifier_scope_is_not_collapsed_across_runners(self):
        rows, _ = costs.robustness_components(robust_rows(), 'imdb', 'same-host')
        self.assertEqual(len(rows), 24)
        self.assertEqual(sum(r['component'] == 'classifier_fit_and_train_test_predict' for r in rows), 12)
        acquisition = [r for r in rows if r['component'] == 'recorded_acquisition']
        self.assertEqual([r['seconds'] for r in acquisition], [1, 2])
        self.assertIn('OUTSIDE', acquisition[0]['measurement_notes'])

    def test_historical_or_resumed_cost_rejected(self):
        for flag in ('historical', 'resumed'):
            rows = robust_rows()
            if flag == 'historical':
                rows[0]['timing_origin'] = 'historical_replay'
            else:
                rows[0]['resumed'] = True
            with self.assertRaises(ValueError):
                costs.robustness_components(rows, 'imdb', 'same-host')


class ReceiptTests(unittest.TestCase):
    def fixture(self, base, name, start, finish, host='same-host'):
        folder = base / name
        folder.mkdir()
        costs.write_json(folder / 'status.json', {'status': 'completed'})
        costs.write_json(folder / 'config.json', {})
        costs.write_json(folder / 'timings.json', [])
        costs.write_benchmark_receipt(folder, start, finish, host=host)
        return folder

    def test_overlap_and_different_host_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            a = self.fixture(base, 'a', '2026-11-10T00:00:00Z', '2026-11-10T00:01:00Z')
            b = self.fixture(base, 'b', '2026-11-10T00:00:59Z', '2026-11-10T00:02:00Z')
            with self.assertRaisesRegex(ValueError, 'overlap'):
                costs.validate_receipts([a, b], {})
            c = self.fixture(base, 'c', '2026-11-10T00:01:01Z', '2026-11-10T00:02:00Z', 'different-host')
            with self.assertRaisesRegex(ValueError, 'different hosts'):
                costs.validate_receipts([a, c], {})

    def test_receipt_detects_changed_timing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = self.fixture(Path(tmp), 'a', '2026-11-10T00:00:00Z', '2026-11-10T00:01:00Z')
            costs.validate_receipts([folder], {})
            costs.write_json(folder / 'timings.json', [{'seconds': 0}])
            with self.assertRaisesRegex(ValueError, 'changed after receipt'):
                costs.validate_receipts([folder], {})

    def test_launcher_forces_new_repairs_and_explicit_three_policies(self):
        jobs = launch.commands(Path.cwd() / 'outputs' / 'test_cost_plan', executable='python')
        self.assertEqual(len(jobs), 3)
        for _, command in jobs[:2]:
            self.assertIn('direct_uncertainty', command)
            self.assertIn('disagreement_diversity', command)
            self.assertNotIn('--resume', command)
        self.assertIn('--force-fresh', jobs[2][1])
        self.assertIn('serial_benchmark', jobs[2][1])


if __name__ == '__main__':
    unittest.main()
