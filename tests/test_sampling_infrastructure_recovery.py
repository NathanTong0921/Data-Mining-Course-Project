"""Score-blind recovery guards; no repair, solver or classifier is launched."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from project import retry_sampling_infrastructure as recovery


class SamplingInfrastructureRecoveryTests(unittest.TestCase):
    def test_historical_source_allowlist_keeps_the_sealed_data_digest_strict(self):
        from project.portable_paths import PortablePaths
        with tempfile.TemporaryDirectory(dir=recovery.ROOT / '.test_artifacts') as directory:
            root = Path(directory)
            source = root / 'project/example.py'
            source.parent.mkdir()
            source.write_text('archived', encoding='utf-8')
            old = recovery.sha(source)
            source.write_text('translated display', encoding='utf-8')
            current = recovery.sha(source)
            registry = {'version': 1, 'files': {'project/example.py': {
                'historical_sha256': [old], 'current_sha256': current}}}
            (source.parent / 'path_source_compatibility.json').write_text(json.dumps(registry))
            prediction = root / 'outputs/imdb_completion/prediction.csv'
            prediction.parent.mkdir(parents=True)
            prediction.write_text('untouched', encoding='utf-8')
            plan = {'source_identity': {'source_sha256': {'project/example.py': old}},
                    'input_sha256': {'project/example.py': old,
                        'outputs/imdb_completion_20261110/prediction.csv': recovery.sha(prediction)}}
            with patch.object(recovery, 'PATHS', PortablePaths(root)), patch.object(recovery, 'ROOT', root):
                recovery.verify_frozen(plan)
                prediction.write_text('changed', encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'Artifact SHA256 mismatch'):
                    recovery.verify_frozen(plan)

    def test_only_handshake_io_is_eligible(self):
        valid = {'status': 'fallback_original', 'fallback_reason': 'tree_worker_error',
                 'error': "PermissionError: [Errno 13] Permission denied: 'x/worker/ready.json'"}
        self.assertTrue(recovery.eligible_error(valid))
        self.assertTrue(recovery.eligible_error({**valid, 'error': 'Sharing violation: x/worker/go.json'}))
        for change in ({'status': 'partial_target_realization'}, {'status': 'repaired'},
                       {'fallback_reason': 'tree_worker_repair_timeout'},
                       {'fallback_reason': 'invalid_or_missing_solver_solution'},
                       {'error': 'PermissionError: x/effective_rules.pkl'},
                       {'error': 'PermissionError: x/payload.pkl\nready.json already exists'}):
            with self.subTest(change=change):
                self.assertIsNone(recovery.eligible_error({**valid, **change}))
        self.assertTrue(recovery.eligible_error({'status': 'fallback_original',
            'fallback_reason': 'tree_worker_worker_failed'}, 'PermissionError: x/worker/go.json'))

    def test_live_run_rejected_before_any_input_or_score_read(self):
        with tempfile.TemporaryDirectory(dir=recovery.ROOT / '.test_artifacts') as name:
            source = Path(name)
            (source / 'status.json').write_text(json.dumps({'status': 'running'}), encoding='utf-8')
            with patch.object(recovery, 'prepare_inputs') as prepare, patch.object(recovery, 'run_attempt') as execute:
                with self.assertRaisesRegex(ValueError, 'completed before planning'):
                    recovery.main(['--input', str(source), '--execute'])
                prepare.assert_not_called()
                execute.assert_not_called()
            self.assertFalse(recovery.recovery_directory(source).exists())

    def test_process_guard_excludes_only_ancestors_and_rejects_workers(self):
        processes = [
            {'ProcessId': 1, 'ParentProcessId': 0, 'Name': 'powershell.exe', 'CommandLine': 'launch'},
            {'ProcessId': 2, 'ParentProcessId': 1, 'Name': 'python.exe', 'CommandLine': '-m project.retry_sampling_infrastructure'},
            {'ProcessId': 3, 'ParentProcessId': 2, 'Name': 'python.exe', 'CommandLine': '-m project.retry_sampling_infrastructure'},
            {'ProcessId': 4, 'ParentProcessId': 3, 'Name': 'python.exe', 'CommandLine': '-m project.repair_worker'},
            {'ProcessId': 5, 'ParentProcessId': 1, 'Name': 'python.exe', 'CommandLine': '-m project.run_imdb_sampling_completion'},
            {'ProcessId': 6, 'ParentProcessId': 1, 'Name': 'cbc.exe', 'CommandLine': 'cbc'},
            {'ProcessId': 7, 'ParentProcessId': 1, 'Name': 'python.exe', 'CommandLine': '-m unittest'},
        ]
        self.assertEqual([r['pid'] for r in recovery.process_conflicts(processes, 3)], [4, 5, 6])

    def exercise_attempts(self, outcomes):
        temp = tempfile.TemporaryDirectory(dir=recovery.ROOT / '.test_artifacts')
        self.addCleanup(temp.cleanup)
        output = Path(temp.name)
        calls, progress = [], []
        def execute(folder):
            outcome = outcomes[len(calls)]
            calls.append(folder)
            (folder / 'retained.txt').write_text('evidence', encoding='utf-8')
            if isinstance(outcome, Exception):
                raise outcome
            return {'eligible_io_failure': outcome[0], 'repair_status': outcome[1], 'rows': [], 'timings': [], 'controls': {}}
        with patch.object(recovery, 'write_report', side_effect=AssertionError('Scores cannot be read during selection')):
            record = recovery.bounded_attempts({'policy': 'predicted_stratified', 'seed': 4, 'budget': 50},
                output, execute, lambda: None, lambda r: progress.append(json.loads(json.dumps(r))))
        return record, calls, progress

    def test_first_non_io_result_is_final_even_partial_or_timeout(self):
        for terminal in ('partial_target_realization', 'fallback_original', 'repaired'):
            with self.subTest(terminal=terminal):
                record, calls, _ = self.exercise_attempts([('PermissionError ready.json', 'fallback_original'), (None, terminal)])
                self.assertEqual(len(calls), 2)
                self.assertEqual(record['accepted_attempt'], recovery.PATHS.serialize(calls[1]))
                self.assertEqual(record['status'], 'completed')
                self.assertTrue(all((folder / 'complete.json').exists() for folder in calls))

    def test_terminal_first_attempt_does_not_launch_second(self):
        record, calls, _ = self.exercise_attempts([(None, 'fallback_original')])
        self.assertEqual(len(calls), 1)
        self.assertEqual(record['accepted_attempt'], recovery.PATHS.serialize(calls[0]))

    def test_two_io_failures_are_retained_and_stop_unresolved(self):
        record, calls, progress = self.exercise_attempts([('ready.json', 'fallback_original'), ('go.json', 'fallback_original')])
        self.assertIsNone(record['accepted_attempt'])
        self.assertEqual(record['status'], 'unresolved_handshake_io')
        self.assertEqual(len(calls), 2)
        self.assertTrue(all((folder / 'retained.txt').exists() for folder in calls))
        self.assertEqual(progress[1]['attempts'][0]['status'], 'started')

    def test_unregistered_exception_does_not_get_another_retry(self):
        with self.assertRaisesRegex(RuntimeError, 'unregistered'):
            self.exercise_attempts([RuntimeError('unregistered')])

    def test_duplicate_original_prediction_map_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Duplicate prediction'):
            recovery.prediction_map([{'method': 'Direct'}, {'method': 'Direct'}])

    def test_existing_output_cannot_relaunch_even_under_new_cli_invocation(self):
        with tempfile.TemporaryDirectory(dir=recovery.ROOT / '.test_artifacts') as name:
            source = Path(name) / 'source'
            source.mkdir()
            recovery.recovery_directory(source).mkdir()
            with patch.object(recovery, 'build_plan', return_value={}), patch.object(recovery, 'require_idle'), \
                    patch.object(recovery, 'prepare_inputs') as prepare:
                with self.assertRaisesRegex(ValueError, 'already exists'):
                    recovery.main(['--input', str(source), '--execute'])
                prepare.assert_not_called()

    def test_report_metrics_views_and_sensitivity_independently_verified(self):
        with tempfile.TemporaryDirectory(dir=recovery.ROOT / '.test_artifacts') as name:
            source = Path(name) / 'source'
            source.mkdir()
            output = recovery.recovery_directory(source)
            output.mkdir()
            ids = ['a', 'b', 'c', 'd']
            recovery.save_json(source / 'split.json', {'test_ids': ids})
            manifest = []
            for seed in range(1, 6):
                for budget in (20, 50, 100, 150):
                    folder = source / f'policy_predicted_stratified/seed_{seed}/budget_{budget}/attempt_000'
                    folder.mkdir(parents=True)
                    context = {'policy': 'predicted_stratified', 'seed': seed, 'budget': budget, 'fair_query_budget': True}
                    for method in recovery.METHODS:
                        manifest.append(recovery.sampling.prediction_row(source, folder, context, method,
                            'snorkel' if method == 'repaired' else 'tfidf', np.array([0, 0, 1, 1]), ids))
            recovery.save_json(source / 'predictions_manifest.json', manifest)
            original = source / 'policy_predicted_stratified/seed_4/budget_50/attempt_000'
            recovery.save_json(original / 'repair.json', {'status': 'fallback_original', 'fallback_reason': 'tree_worker_error'})
            changed = [r for r in manifest if r['seed'] == 4 and r['budget'] == 50]
            attempt = output / 'attempt_01'
            attempt.mkdir()
            new_rows = [recovery.sampling.prediction_row(output, attempt,
                {'policy': 'predicted_stratified', 'seed': 4, 'budget': 50, 'fair_query_budget': True},
                r['method'], r['representation'], np.array([0, 1, 0, 1]), ids) for r in changed]
            record = {'policy': 'predicted_stratified', 'seed': 4, 'budget': 50, 'original_attempt': recovery.PATHS.serialize(original),
                'original_prediction_map': recovery.prediction_map(changed), 'accepted_attempt': recovery.PATHS.serialize(attempt),
                'attempts': [{'path': recovery.PATHS.serialize(attempt), 'rows': new_rows, 'repair_status': 'partial_target_realization',
                              'fallback_reason': None}]}
            plan = {'source_identity': {'data_file': 'data/imdb.csv'}}
            index = {'status': 'completed', 'cells': [record], 'setup_wall_seconds': 1.0}
            data = pd.DataFrame({'id': ids, 'label': [0, 1, 0, 1]})
            with patch.object(recovery, 'load_data', return_value=(data, {})):
                recovery.write_report(source, output, plan, index)
                self.assertEqual(recovery.verify_report(source, output, plan, index), 84 * 4)
                table = pd.read_csv(output / 'affected_policies_all_seed_results.csv')
                self.assertEqual(len(table), 160)
                self.assertEqual(table.loc[table.view == 'as_executed', 'macro_f1'].unique().tolist(), [0.5])
                means = pd.read_csv(output / 'sensitivity_mean_by_budget.csv')
                self.assertTrue((means['count'] == 5).all())
                self.assertTrue((means.loc[(means.view == 'recovery_sensitivity') & (means.budget == 50), 'mean'] == .6).all())
                auc = pd.read_csv(output / 'sensitivity_auc_per_seed.csv')
                auc.loc[0, 'normalized_macro_f1_auc_20_150'] = .99
                auc.to_csv(output / 'sensitivity_auc_per_seed.csv', index=False)
                with self.assertRaises(AssertionError):
                    recovery.verify_report(source, output, plan, index)
                recovery.write_report(source, output, plan, index)
                comparison = recovery.read(output / 'comparison.json')
                comparison[0]['macro_f1'] = .99
                recovery.save_json(output / 'comparison.json', comparison)
                with self.assertRaisesRegex(ValueError, 'Comparison value changed'):
                    recovery.verify_report(source, output, plan, index)

    def test_reconstructed_frames_hide_truth_and_worker_receives_only_paid_prefix(self):
        with tempfile.TemporaryDirectory(dir=recovery.ROOT / '.test_artifacts') as name:
            source = Path(name) / 'source'
            old = source / 'cell/attempt_000'
            old.mkdir(parents=True)
            (source / 'baseline').mkdir()
            data = pd.DataFrame({'id': ['a', 'b', 'c'], 'cid': [0, 1, 2],
                                 'text': ['first text', 'second text', 'holdout text'], 'label': [0, 1, 1]})
            recovery.save_json(source / 'config.json', {'identity': {'data_file': 'data/imdb.csv'}})
            recovery.save_json(source / 'split.json', {'split_seed': 20261012, 'method': 'synthetic', 'train_ids': ['a', 'b'], 'test_ids': ['c']})
            recovery.save_json(old / 'paid_prefix.json', [{'id': 'a', 'position': 0, 'label': 0}])
            recovery.save_json(old / 'C_selection.json', {'selected_C': 100})
            recovery.save_json(old / 'repair_execution/initial_tree_fingerprint.json', {'sha256': 'same'})
            original_diag = {'parameters': {'lf_acc_thresh': .7}, 'solver_profile': 'author', 'solver_seconds': 600,
                             'worker_startup_seconds': 60, 'repair_time_limit_seconds': 600}
            recovery.save_json(old / 'repair.json', original_diag)
            np.savez(source / 'baseline/cache.npz', ids=np.array(['a', 'b']), weak_labels=np.array([0, 1]), lf_matrix=np.array([[0], [1]]))
            cell = {'original_attempt': recovery.PATHS.serialize(old), 'seed': 4, 'budget': 1, 'paid_ids_sha256': 'same',
                    'original_prediction_map': {'repaired': {'policy': 'predicted_stratified', 'seed': 4, 'budget': 1}}}
            with patch.object(recovery, 'load_data', return_value=(data, {})), \
                    patch.object(recovery, 'partition_indices', return_value=(np.array([0, 1]), np.array([2]), None, 'synthetic')), \
                    patch.object(recovery, 'TfidfVectorizer') as vectorizer, \
                    patch.object(recovery, 'build_rules', return_value=[]), \
                    patch.object(recovery, 'tree_fingerprint', return_value={'sha256': 'same'}), \
                    patch.object(recovery, 'apply_rules', return_value=np.array([[0], [1]])):
                vectorizer.return_value.fit_transform.return_value = np.ones((2, 1))
                vectorizer.return_value.transform.return_value = np.ones((1, 1))
                inputs = recovery.prepare_inputs(source, {'cells': [cell]})
            self.assertNotIn('label', inputs[0])
            self.assertNotIn('label', inputs[1])
            output = recovery.recovery_directory(source)
            attempt = output / 'attempt_01'
            attempt.mkdir(parents=True)
            with patch.object(recovery, 'repair_in_worker', return_value=([], {'status': 'partial_target_realization'})) as worker, \
                    patch.object(recovery, 'apply_rules', return_value=np.array([[0]])), \
                    patch.object(recovery.sampling, 'normalize_new_repair', side_effect=lambda folder, diagnostic: diagnostic), \
                    patch.object(recovery.sampling.active, 'fit_snorkel', return_value=(np.array([0, 1]), np.array([1]))), \
                    patch.object(recovery.sampling.active, 'fit_lr', return_value=(np.array([1]), {})), \
                    patch.object(recovery, 'verify_controls', return_value={}):
                recovery.run_attempt(source, output, cell, attempt, inputs)
            queried = worker.call_args.args[1]
            self.assertEqual(queried.columns.tolist(), ['id', 'cid', 'text', 'label'])
            self.assertEqual(queried.id.tolist(), ['a'])
            self.assertEqual(queried.label.tolist(), [0])
            self.assertEqual(worker.call_args.kwargs['parameters'], original_diag['parameters'])
            self.assertEqual(worker.call_args.kwargs['repair_seconds'], 600)

    def test_verification_exports_each_new_attempt_seal_and_actual_artifact_hash(self):
        with tempfile.TemporaryDirectory(dir=recovery.ROOT / '.test_artifacts') as name:
            source = Path(name) / 'source'
            source.mkdir()
            old = source / 'original_input.txt'
            old.write_text('original', encoding='utf-8')
            output = recovery.recovery_directory(source)
            folder = output / 'policy_predicted_stratified/seed_4/budget_50/attempt_01'
            folder.mkdir(parents=True)
            prediction = folder / 'saved_predictions.csv'
            prediction.write_text('id,prediction\na,1\n', encoding='utf-8')
            recovery.save_json(folder / 'repair.json', {'status': 'partial_target_realization'})
            payload = {'rows': [], 'eligible_io_failure': None, 'repair_status': 'partial_target_realization', 'fallback_reason': None}
            recovery.sampling.seal(folder, payload)
            cell = {'policy': 'predicted_stratified', 'seed': 4, 'budget': 50}
            plan = {'source': recovery.PATHS.serialize(source), 'input_sha256': {recovery.PATHS.serialize(old): recovery.sha(old)}, 'cells': [cell]}
            recovery.save_json(output / 'recovery_plan.json', plan)
            attempt = {**payload, 'path': recovery.PATHS.serialize(folder), 'status': 'completed',
                       'seal_sha256': recovery.sha(folder / 'complete.json')}
            recovery.save_json(output / 'recovery_index.json', {'status': 'completed',
                'plan_sha256': recovery.sha(output / 'recovery_plan.json'), 'cells': [
                    {**cell, 'status': 'completed', 'attempts': [attempt], 'accepted_attempt': attempt['path']}]})
            with patch.object(recovery, 'verify_controls', return_value={}), patch.object(recovery, 'verify_report', return_value=4):
                result = recovery.verify_recovery(source)
                for artifact in (old, folder / 'complete.json', folder / 'repair.json', prediction):
                    self.assertEqual(result['input_sha256'][recovery.PATHS.serialize(artifact)], recovery.sha(artifact))
                self.assertEqual(result['input_sha256_path_base'], 'repository')
                self.assertEqual(result['output_sha256_path_base'], 'recovery_output')
                self.assertEqual(result['output_root'], recovery.PATHS.serialize(output))
                recovery.save_json(output / 'verification.json', result)
                self.assertEqual(recovery.verify_recovery(source)['status'], 'passed')
                prediction.write_text('id,prediction\na,0\n', encoding='utf-8')
                with self.assertRaises(ValueError):
                    recovery.verify_recovery(source)


if __name__ == '__main__':
    unittest.main()
