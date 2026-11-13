"""Hard-label arms, source weights, gold isolation and factorial replay checks."""
import copy
from pathlib import Path
from project.portable_paths import artifact_path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import sparse

from project import run_repair_mechanism as mechanism
from project.run_budget_v2 import train_predict_balanced


class MechanismTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.w = np.array([0, 1, 0, -1, -1, 1, 0, -1])
        self.r = np.array([1, 1, -1, 0, -1, -1, 0, 1])
        self.gold = {5: 1, 7: 0}

    def tearDown(self):
        self.temp.cleanup()

    def test_protocol_grid(self):
        protocol = mechanism.load_protocol()
        self.assertEqual(protocol['model_rows'], 192)
        self.assertEqual(protocol['factorial_rows'], 48)
        self.assertEqual(protocol['endpoint_parities'], 48)
        self.assertEqual(mechanism.common.sha(mechanism.ROOT / 'project/budget_protocol_v2.json'), mechanism.common.BASE_SHA)

    def test_arm_definition_loss_and_no_input_mutation(self):
        old_w, old_r = self.w.copy(), self.r.copy()
        arms, support = mechanism.construct_arms(self.w, self.r)
        self.assertEqual(arms['old_only'].tolist(), [1, 1, -1, -1, -1, -1, 0, -1])
        self.assertEqual(arms['new_only'].tolist(), [0, 1, 0, 0, -1, 1, 0, 1])
        np.testing.assert_array_equal(arms['original'], old_w)
        np.testing.assert_array_equal(arms['full'], old_r)
        self.w[0] = 1
        self.r[0] = -1
        self.assertEqual(arms['original'][0], 0)
        self.assertEqual(arms['full'][0], 1)
        with self.assertRaises(ValueError):
            arms['original'][0] = 1
        with self.assertRaisesRegex(ValueError, 'shape mismatch'):
            mechanism.construct_arms([0], [0, 1])
        with self.assertRaisesRegex(ValueError, 'Invalid'):
            mechanism.construct_arms([.5], [0])

    def test_transitions_exclude_paid_and_partition_every_eligible_sample(self):
        transition = mechanism.label_transitions(self.w, self.r, self.gold)
        for key, expected in {'paid_excluded': 2, 'eligible_count': 6, 'original_support_count': 4,
                              'old_same': 2, 'old_flip': 1, 'old_lost': 1, 'new_added': 1, 'still_uncovered': 1}.items():
            self.assertEqual(transition[key], expected)
        self.assertEqual(transition['transition_counts']['0']['1'], 1)
        self.assertEqual(transition['transition_counts']['1']['-1'], 0)  # Paid loss is excluded.
        self.assertEqual(transition['cohort_label_counts']['new_added']['repaired']['0'], 1)

    def test_gold_override_and_known_class_and_uniform_weights(self):
        arms, support = mechanism.construct_arms(self.w, self.r)
        balanced, bdetail = mechanism.build_training_targets(arms['original'], self.gold, support, 'class_balanced')
        uniform, udetail = mechanism.build_training_targets(arms['original'], self.gold, support, 'uniform_weak')
        self.assertEqual(balanced['positions'].tolist(), [5, 7, 0, 1, 2, 6])
        self.assertEqual(balanced['targets'].tolist(), [1, 0, 0, 1, 0, 0])
        np.testing.assert_allclose(balanced['weights'], [.25, .25, 1/12, .25, 1/12, 1/12])
        np.testing.assert_allclose(uniform['weights'], [.25, .25, .125, .125, .125, .125])
        self.assertEqual(bdetail['n_old_weak'], 4)
        self.assertEqual(udetail['n_new_weak'], 0)
        self.assertAlmostEqual(udetail['weight_old_weak'], .5)
        self.assertAlmostEqual(udetail['source_class_counts_and_weights']['weak']['class_0_weight'], .375)
        for arm in mechanism.ARMS:
            for weighting in mechanism.WEIGHTINGS:
                arrays, detail = mechanism.build_training_targets(arms[arm], self.gold, support, weighting)
                self.assertEqual(arrays['positions'][:2].tolist(), [5, 7])
                self.assertEqual(arrays['targets'][:2].tolist(), [1, 0])
                self.assertEqual(detail['n_old_weak'] + detail['n_new_weak'], detail['n_weak'])
                self.assertAlmostEqual(detail['weight_old_weak'] + detail['weight_new_weak'], detail['weight_weak'])
                self.assertAlmostEqual(detail['total_training_weight'], 1)

    def test_weight_controls_losses_and_fixed_support(self):
        for repaired, no_losses in [(self.r, False), (np.array([1, 1, 0, 0, -1, 1, 0, 1]), True)]:
            arms, support = mechanism.construct_arms(self.w, repaired)
            targets = {(w, a): mechanism.build_training_targets(arms[a], self.gold, support, w)[0]
                       for w in mechanism.WEIGHTINGS for a in mechanism.ARMS}
            controls = mechanism.weight_controls(targets, mechanism.label_transitions(self.w, repaired, self.gold))
            self.assertEqual(len(controls['gold_weight_controls']), 7)
            self.assertTrue(all(row['applicable_no_old_losses'] == no_losses for row in controls['uniform_old_label_controls']))
            if no_losses:
                self.assertTrue(all(row['identical_positions_and_weights'] for row in controls['uniform_old_label_controls']))
                targets[('uniform_weak', 'old_only')]['weights'][0] += .01
                with self.assertRaisesRegex(ValueError, 'control changed'):
                    mechanism.weight_controls(targets, mechanism.label_transitions(self.w, repaired, self.gold))

    def test_empty_single_class_and_missing_weak_class(self):
        x = sparse.csr_matrix([[1., 0], [0, 1.]])
        for weak, gold, expected, status in [([-1, -1], {}, -1, 'no_training_labels_abstain'),
            ([-1, -1], {0: 1}, 1, 'one_class_constant'), ([0, 0], {}, 0, 'one_class_constant')]:
            for weighting in mechanism.WEIGHTINGS:
                arrays, detail = mechanism.build_training_targets(weak, gold, np.array(weak) != -1, weighting)
                predicted, fitted = mechanism.fit_targets(x, x, arrays, detail, gold, 100)
                self.assertEqual(predicted.tolist(), [expected, expected])
                self.assertEqual(fitted['classifier_status'], status)
                self.assertAlmostEqual(detail['total_training_weight'], 0 if not len(arrays['positions']) else 1)
        arrays, detail = mechanism.build_training_targets([0, 0], {0: 1}, [True, True], 'class_balanced')
        np.testing.assert_allclose(arrays['weights'], [.5, .5])
        self.assertEqual(detail['source_class_counts_and_weights']['weak']['present_classes'], 1)
        with self.assertRaisesRegex(ValueError, 'Invalid paid gold'):
            mechanism.build_training_targets([0], {2: 1}, [True], 'uniform_weak')

    def test_class_balanced_endpoints_match_unmodified_v2_fitter(self):
        x_train = sparse.csr_matrix(np.random.default_rng(42).random((8, 5)))
        x_test = sparse.csr_matrix(np.random.default_rng(43).random((3, 5)))
        support = self.w != -1
        for weak, method in [(self.w, 'Weak+Gold'), (self.r, 'Repair+Gold')]:
            arrays, detail = mechanism.build_training_targets(weak, self.gold, support, 'class_balanced')
            predicted, fitted = mechanism.fit_targets(x_train, x_test, arrays, detail, self.gold, 1000)
            expected, old_detail = train_predict_balanced(x_train, x_test, weak, self.gold, method, 1000)
            np.testing.assert_array_equal(predicted, expected)
            self.assertEqual(fitted['coefficient_l2_norm'], old_detail['coefficient_l2_norm'])
            self.assertEqual(fitted['intercept'], old_detail['intercept'])

    def miniature(self):
        protocol = {'protocol_version': mechanism.VERSION, 'datasets': ['sms', 'agnews'],
            'budgets': [2, 3], 'seeds': [1], 'arms': list(mechanism.ARMS), 'weightings': list(mechanism.WEIGHTINGS),
            'model_rows': 32, 'factorial_rows': 8, 'endpoint_parities': 8}
        prepared = {}
        for dataset in protocol['datasets']:
            source = self.root / f'{dataset}_source'
            source.mkdir()
            train = pd.DataFrame({'id': [f'{dataset}_t{i}' for i in range(8)],
                'text': ['normal meeting tomorrow', 'claim free prize', 'normal dinner plans', 'win prize today',
                         'meeting dinner tonight', 'claim lottery reward', 'family friends dinner', 'reward free lottery']})
            test = pd.DataFrame({'id': [f'{dataset}_v{i}' for i in range(4)],
                'text': ['normal meeting dinner', 'claim free reward', 'dinner tonight', 'win prize']})
            data_path = self.root / f'{dataset}.csv'
            pd.concat([train.assign(label='FORBIDDEN'), test.assign(label=[0, 1, 0, 1])]).to_csv(data_path, index=False)
            cells = {}
            for budget in protocol['budgets']:
                paid = [{'id': train.id.iloc[i], 'position': i, 'label': i % 2} for i in range(budget)]
                cells[(1, budget)] = {'paid': paid, 'repaired': self.r.copy(), 'source_selected_C': 1000,
                    'source_C_selection_status': 'selected', 'repair_status': 'repaired'}
            prepared[dataset] = {'dataset': dataset, 'source': source, 'data_path': data_path,
                'split': {'train_ids': train.id.tolist(), 'test_ids': test.id.tolist()},
                'train': train, 'test': test, 'original': self.w.copy(), 'cells': cells,
                'config': {'protocol': {'features': {'tfidf_ngrams': [1, 2], 'tfidf_min_df': 1,
                    'tfidf_max_features': 20000, 'tfidf_sublinear_tf': True}}}}
        return prepared, protocol

    def test_complete_fits_precede_truth_no_queries_no_refits_and_saved_targets(self):
        prepared, protocol = self.miniature()
        output = self.root / 'run'
        output.mkdir()
        with (patch.object(mechanism.common, 'read_test_truth', side_effect=AssertionError('early truth')),
              patch('project.run_experiments.QueryOracle.query', side_effect=AssertionError('new query')),
              patch('project.run_budget_v2.repair_in_worker', side_effect=AssertionError('repair refit')),
              patch('project.run_budget_v2.fit_weak_labels', side_effect=AssertionError('label-model refit'))):
            pending = mechanism.fit_all(prepared, protocol, output)
        self.assertEqual(len(pending), 32)
        for row in pending:
            path = artifact_path(row['targets_file'], output)
            with np.load(path, allow_pickle=False) as saved:
                self.assertEqual(saved['is_gold'].sum(), row['budget'])
                self.assertEqual(len(saved['ids']), len(set(saved['ids'].tolist())))
                self.assertEqual(saved['is_old_weak'].sum(), row['n_old_weak'])
            if row['weighting'] == 'class_balanced' and row['arm'] in ('original', 'full'):
                folder = prepared[row['dataset']]['source'] / f"seed_{row['seed']}" / f"budget_{row['budget']}"
                folder.mkdir(parents=True, exist_ok=True)
                name = 'Weak_Gold' if row['arm'] == 'original' else 'Repair_Gold'
                shutil.copyfile(artifact_path(row['prediction_file'], output), folder / f'{name}_test_predictions.csv')
        self.assertEqual(len(mechanism.verify_parity(pending, prepared, protocol, output)), 8)
        real_truth = mechanism.common.read_test_truth
        def checked_truth(*args):
            self.assertEqual(len(list(output.rglob('test_predictions.csv'))), 32)
            self.assertTrue((output / 'evaluation_boundary.json').exists())
            return real_truth(*args)
        with patch.object(mechanism.common, 'read_test_truth', side_effect=checked_truth):
            rows = mechanism.common.evaluate(pending, prepared, protocol, output)
        self.assertEqual(len(mechanism.factorial(rows, protocol)), 8)
        np.testing.assert_array_equal(prepared['sms']['original'], self.w)
        np.testing.assert_array_equal(prepared['sms']['cells'][(1, 2)]['repaired'], self.r)
        path = prepared['sms']['source'] / 'seed_1/budget_2/Weak_Gold_test_predictions.csv'
        frame = pd.read_csv(path)
        frame.loc[0, 'prediction'] = 1 - frame.loc[0, 'prediction']
        frame.to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, 'endpoint prediction mismatch'):
            mechanism.verify_parity(pending, prepared, protocol, output)

    def full_rows(self):
        protocol = mechanism.load_protocol()
        values = {'original': .4, 'old_only': .5, 'new_only': .6, 'full': .9}
        rows = [dict(dataset=d, seed=s, budget=b, weighting=w, arm=a, C=1000, macro_f1=values[a])
            for d in protocol['datasets'] for s in protocol['seeds'] for b in protocol['budgets']
            for w in protocol['weightings'] for a in protocol['arms']]
        return rows, protocol

    def test_all_factorial_contrasts_and_interaction_not_additivity(self):
        rows, protocol = self.full_rows()
        contrasts = mechanism.factorial(rows, protocol)
        self.assertEqual(len(rows), 192)
        self.assertEqual(len(contrasts), 48)
        for row in contrasts:
            for key, value in {'total': .5, 'old_without_new': .1, 'new_without_old': .2,
                               'old_with_new': .3, 'new_with_old': .4, 'interaction': .2}.items():
                self.assertAlmostEqual(row[key], value)
            self.assertAlmostEqual(row['total'], row['old_without_new'] + row['new_without_old'] + row['interaction'])
            self.assertAlmostEqual(row['total'], row['old_without_new'] + row['new_with_old'])
            self.assertAlmostEqual(row['total'], row['new_without_old'] + row['old_with_new'])
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            mechanism.factorial(rows[:-1], protocol)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            mechanism.factorial(rows + [rows[0]], protocol)
        bad = copy.deepcopy(rows)
        bad[0]['C'] = 100
        with self.assertRaisesRegex(ValueError, 'C differs'):
            mechanism.factorial(bad, protocol)

    def test_source_validator_delegation_and_refuse_overwrite(self):
        output = self.root / 'new'
        args = ['--sms-input', 's', '--sms-data', 'sd', '--agnews-input', 'a', '--agnews-data', 'ad', '--output', str(output)]
        with patch.object(mechanism.common, 'prepare_dataset', side_effect=ValueError('source protocol incompatible')) as prepare:
            with self.assertRaisesRegex(ValueError, 'source protocol incompatible'):
                mechanism.main(args)
            self.assertEqual(prepare.call_args.args[0], 'sms')
            self.assertEqual(prepare.call_args.args[3]['base_protocol_sha256'], mechanism.common.BASE_SHA)
        self.assertEqual(mechanism.common.read_json(output / 'status.json')['status'], 'failed')
        with patch.object(mechanism.common, 'prepare_dataset', side_effect=AssertionError('must not read')):
            with self.assertRaises(FileExistsError):
                mechanism.main(args)


if __name__ == '__main__':
    unittest.main()
