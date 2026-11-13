"""Budget isolation, replay boundaries, parity and paired sensitivity summaries."""
import csv
import copy
import json
from pathlib import Path
from project.portable_paths import artifact_path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from project import run_repair_sensitivity as replay


class SensitivityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def miniature(self):
        protocol = {'protocol_version': replay.VERSION, 'datasets': ['sms', 'agnews'],
            'budgets': [2, 3], 'seeds': [1, 2], 'C_values': [100, 1000, 10000],
            'model_rows': 78, 'primary_paired_rows': 24,
            'analysis': {'sign_zero_tolerance': 1e-12}}
        prepared = {}
        for dataset in protocol['datasets']:
            source = self.root / f'{dataset}_source'
            source.mkdir()
            train = pd.DataFrame({'id': [f'{dataset}_t{i}' for i in range(6)],
                'text': ['normal meeting tomorrow', 'claim free prize', 'normal dinner plans',
                         'win prize today', 'meeting dinner tonight', 'claim lottery reward']})
            test = pd.DataFrame({'id': [f'{dataset}_v{i}' for i in range(4)],
                'text': ['normal meeting dinner', 'claim free reward', 'dinner tonight', 'win prize']})
            data_path = self.root / f'{dataset}.csv'
            # Deliberately invalid TRAINING truth: a reader that parses all labels will fail.
            pd.concat([train.assign(label='FORBIDDEN'), test.assign(label=[0, 1, 0, 1])]).to_csv(data_path, index=False)
            cells = {}
            for seed in protocol['seeds']:
                for budget in protocol['budgets']:
                    paid = [{'id': train.id.iloc[i], 'position': i, 'label': i % 2} for i in range(budget)]
                    cells[(seed, budget)] = {'paid': paid, 'repaired': np.array([0, 1, 0, 1, 0, 1]),
                        'source_selected_C': 1000, 'source_C_selection_status': 'selected', 'repair_status': 'repaired'}
            prepared[dataset] = {'dataset': dataset, 'source': source, 'data_path': data_path,
                'split': {'train_ids': train.id.tolist(), 'test_ids': test.id.tolist()},
                'train': train, 'test': test, 'original': np.array([0, 1, 0, 1, -1, 0]), 'cells': cells,
                'config': {'protocol': {'features': {'tfidf_ngrams': [1, 2], 'tfidf_min_df': 1,
                    'tfidf_max_features': 20000, 'tfidf_sublinear_tf': True}}}}
        return prepared, protocol

    def test_protocol_pins_existing_candidate_grid(self):
        protocol = replay.load_protocol()
        self.assertEqual(protocol['model_rows'], 222)
        self.assertEqual(protocol['primary_paired_rows'], 72)
        self.assertEqual(protocol['C_values'], [100, 1000, 10000])
        self.assertEqual(replay.sha(replay.ROOT / 'project/budget_protocol_v2.json'), replay.BASE_SHA)

    def test_features_exclude_csv_gold_and_holdout_vocabulary(self):
        path = self.root / 'text.csv'
        pd.DataFrame({'id': ['a', 'b'], 'text': ['training regular words', 'holdout exclusive words'],
                      'label': ['cannot parse', 'secret']}).to_csv(path, index=False)
        train = pd.DataFrame({'id': ['a'], 'text': ['training regular words'], 'clean_text_sha256': ['x']})
        real_read = pd.read_csv
        read_calls = []
        def watched_read(*args, **kwargs):
            self.assertEqual(kwargs['usecols'], ['id', 'text'])
            read_calls.append(kwargs)
            return real_read(*args, **kwargs)
        with patch.object(replay, 'load_text_only', return_value=train), patch.object(replay.pd, 'read_csv', side_effect=watched_read):
            got_train, got_test = replay.load_feature_frames(path, {}, {'test_ids': ['b']})
        self.assertEqual(got_train.id.tolist(), ['a'])
        self.assertEqual(got_test.id.tolist(), ['b'])
        self.assertNotIn('label', got_test)
        self.assertEqual(len(read_calls), 1)

    def test_test_truth_parses_only_requested_ids(self):
        prepared, _ = self.miniature()
        item = prepared['sms']
        self.assertEqual(replay.read_test_truth(item['data_path'], item['split']['test_ids']).tolist(), [0, 1, 0, 1])
        with self.assertRaisesRegex(ValueError, 'missing'):
            replay.read_test_truth(item['data_path'], ['absent'])
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            replay.read_test_truth(item['data_path'], [item['test'].id.iloc[0]] * 2)

    def test_fit_then_evaluate_keeps_labels_and_weights_fixed(self):
        prepared, protocol = self.miniature()
        output = self.root / 'result'
        output.mkdir()
        with (patch.object(replay, 'read_test_truth', side_effect=AssertionError('early truth')),
              patch('project.run_experiments.QueryOracle.query', side_effect=AssertionError('new query')),
              patch('project.run_budget_v2.repair_in_worker', side_effect=AssertionError('rule refit'))):
            pending = replay.fit_all(prepared, protocol, output)
        self.assertEqual(len(pending), 78)
        for row in pending:
            self.assertEqual(row['additional_training_queries'], 0)
            self.assertEqual(row['n_gold'], row['budget'])
            self.assertAlmostEqual(row['total_training_weight'], 1)
            self.assertTrue((artifact_path(row['prediction_file'], output)).exists())
        seen_truth_calls = []
        original_truth = replay.read_test_truth
        def guarded_truth(*args):
            self.assertEqual(len(list(output.rglob('*_test_predictions.csv'))), 78)
            self.assertTrue((output / 'evaluation_boundary.json').exists())
            seen_truth_calls.append(args)
            return original_truth(*args)
        with patch.object(replay, 'read_test_truth', side_effect=guarded_truth):
            rows = replay.evaluate(pending, prepared, protocol, output)
        self.assertEqual(len(seen_truth_calls), 2)
        paired, summary = replay.summarize(rows, protocol)
        self.assertEqual(len(paired), 24)
        self.assertEqual(len(summary['repair_delta_summary']), 12)
        self.assertFalse(summary['best_test_C_selected'])
        self.assertEqual(summary['new_label_queries'], 0)
        # Original/source-selected C comparisons are exact, and corruption is rejected.
        for row in pending:
            if row['C'] != 1000:
                continue
            folder = prepared[row['dataset']]['source']
            if row['method'] != 'Weak':
                folder = folder / f"seed_{row['seed']}" / f"budget_{row['budget']}"
            folder.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(artifact_path(row['prediction_file'], output), folder / Path(row['prediction_file']).name)
        checks = replay.verify_parity(pending, prepared, output)
        self.assertEqual(len(checks), 26)
        path = prepared['sms']['source'] / 'Weak_test_predictions.csv'
        frame = pd.read_csv(path)
        frame.loc[0, 'prediction'] = 1 - frame.loc[0, 'prediction']
        frame.to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, 'parity failed'):
            replay.verify_parity(pending, prepared, output)

    def test_evaluation_rejects_incomplete_or_tampered_predictions(self):
        with self.assertRaisesRegex(ValueError, 'complete fits'):
            replay.evaluate([], {}, {'model_rows': 1}, self.root)
        path = self.root / 'pred.csv'
        path.write_text('id,prediction\na,0\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'changed'):
            replay.evaluate([{'prediction_file': 'pred.csv', 'prediction_sha256': 'wrong'}], {},
                            {'model_rows': 1}, self.root)
        self.assertFalse((self.root / 'evaluation_boundary.json').exists())

    def full_rows(self):
        protocol = replay.load_protocol()
        rows = []
        for dataset in protocol['datasets']:
            for c_value in protocol['C_values']:
                rows.append(dict(dataset=dataset, C=c_value, seed=None, budget=0, method='Weak',
                                 macro_f1=.5, recall_class_1=.4, accuracy=.5))
                for seed in protocol['seeds']:
                    for budget in protocol['budgets']:
                        for method in replay.METHODS:
                            value = .4 if method == 'Direct' else .5
                            if method == 'Repair+Gold':
                                value += {100: -.1, 1000: 0, 10000: .2}[c_value] * seed / 3
                            rows.append(dict(dataset=dataset, C=c_value, seed=seed, budget=budget,
                                method=method, macro_f1=value, recall_class_1=.4, accuracy=.5))
        return rows, protocol

    def test_full_grid_pairing_statistics_and_sign_flips(self):
        rows, protocol = self.full_rows()
        pairs, summary = replay.summarize(rows, protocol)
        self.assertEqual(len(rows), 222)
        self.assertEqual(len(pairs), 72)
        self.assertEqual(len(summary['per_cell_C_signs']), 24)
        for item in summary['per_cell_C_signs']:
            self.assertEqual(item['positive_C'], [10000])
            self.assertEqual(item['negative_C'], [100])
            self.assertEqual(item['zero_C'], [1000])
            self.assertTrue(item['sign_flip'])
        group = next(r for r in summary['repair_delta_summary'] if (r['dataset'], r['budget'], r['C']) == ('sms', 20, 100))
        self.assertAlmostEqual(group['delta_mean'], -.2 / 3)
        self.assertAlmostEqual(group['delta_sd'], .1 / 3)
        self.assertEqual(group['negative_seeds'], 3)
        for item in summary['method_summary']:
            if item['method'] == 'Weak':
                self.assertEqual(item['n'], 1)
                self.assertIsNone(item['macro_f1_sd'])

    def test_summary_refuses_missing_duplicate_and_nonfinite_cells(self):
        rows, protocol = self.full_rows()
        with self.assertRaisesRegex(ValueError, 'Missing'):
            replay.summarize(rows[:-1], protocol)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            replay.summarize(rows + [rows[0]], protocol)
        bad = copy.deepcopy(rows)
        bad[0]['macro_f1'] = float('nan')
        with self.assertRaisesRegex(ValueError, 'Invalid metric'):
            replay.summarize(bad, protocol)

    def test_existing_output_refused_before_any_source_read(self):
        (self.root / 'important.txt').write_text('keep', encoding='utf-8')
        args = ['--sms-input', 'missing', '--sms-data', 'missing', '--agnews-input', 'missing',
                '--agnews-data', 'missing', '--output', str(self.root)]
        with patch.object(replay, 'prepare_dataset', side_effect=AssertionError('must not read')):
            with self.assertRaises(FileExistsError):
                replay.main(args)
        self.assertEqual((self.root / 'important.txt').read_text(), 'keep')

    def test_invalid_base_snapshot_rejected_before_features(self):
        (self.root / 'protocol_snapshot.json').write_text('{}', encoding='utf-8')
        checked = {'config': {}, 'dataset': 'sms'}
        with patch.object(replay, 'validate_run', return_value=checked), patch.object(
                replay, 'load_feature_frames', side_effect=AssertionError('must not expose features')):
            with self.assertRaisesRegex(ValueError, 'base protocol'):
                replay.prepare_dataset('sms', self.root, self.root / 'data.csv', replay.load_protocol())


if __name__ == '__main__':
    unittest.main()
