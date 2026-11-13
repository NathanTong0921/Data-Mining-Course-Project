import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from project import run_full_gold_reference as run
from project import verify_full_gold_reference as verify


class FullGoldBoundaryTests(unittest.TestCase):
    def test_imdb_cli_uses_own_data_and_ag_defaults_remain_compatible(self):
        self.assertEqual(run.parse_args([]).dataset, 'agnews')
        self.assertEqual(run.parse_args([]).data, 'data/agnews.csv')
        args = run.parse_args(['--dataset', 'imdb', '--representations', 'tfidf'])
        self.assertEqual(args.data, 'data/imdb.csv')
        self.assertEqual(run.parse_args(['--dataset', 'imdb', '--data', 'custom.csv']).data, 'custom.csv')

    def test_dataset_routes_manifest_and_protocol_without_agnews_fallback(self):
        evidence = Mock()
        path = Path('data/imdb.csv')
        with patch.object(run.v2, 'validate_data_manifest', return_value={'sha256': 'digest'}) as validate, \
                patch.object(run.v2, 'load_protocol', return_value={'dataset': 'imdb'}) as protocol:
            self.assertEqual(run.dataset_inputs(path, 'imdb', evidence), {'dataset': 'imdb'})
            validate.assert_called_once_with(path, 'imdb')
            evidence.check.assert_called_once_with(path.parent / 'imdb_manifest.json', 'digest')
            protocol.assert_called_once_with('imdb')
        with self.assertRaisesRegex(ValueError, 'Unsupported dataset'):
            run.dataset_inputs(path, 'unknown', evidence)

    def test_train_labels_do_not_parse_holdout_truth(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'data.csv'
            path.write_text('id,text,label\na,some train text,0\nb,some test text,not-a-label\n', encoding='utf-8')
            np.testing.assert_array_equal(run.read_labels(path, ['a']), [0])
            with self.assertRaises(ValueError):
                run.read_labels(path, ['b'])

    def test_duplicate_missing_or_invalid_gold_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'data.csv'
            path.write_text('id,text,label\na,text first,0\na,text second,1\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Duplicate requested'):
                run.read_labels(path, ['a'])
            with self.assertRaisesRegex(ValueError, 'Missing requested'):
                run.read_labels(path, ['missing'])
            with self.assertRaisesRegex(ValueError, 'unique'):
                run.read_labels(path, ['a', 'a'])

    def test_grouped_split_no_label_or_duplicate_text_leakage(self):
        frame = pd.DataFrame({'id': [str(i) for i in range(40)],
            'text': [f'group {i // 2} text' for i in range(40)], 'cid': range(40)})
        train, test = run.split_frames(frame, 20261012)
        self.assertFalse(set(train.text) & set(test.text))
        self.assertEqual(len(train) + len(test), 40)
        reference = {'split_seed': 20261012, 'train_ids': train.id.tolist(), 'test_ids': test.id.tolist()}
        run.split_frames(frame, 20261012, reference)
        reference['train_ids'].reverse()
        with self.assertRaisesRegex(ValueError, 'Reference split'):
            run.split_frames(frame, 20261012, reference)
        with self.assertRaisesRegex(ValueError, 'feature-only'):
            run.split_frames(frame.assign(label=0), 20261012)

    def test_ngram_fit_uses_training_text_only(self):
        train = pd.DataFrame({'text': ['not good review', 'good useful thing', 'bad failed thing']})
        test = pd.DataFrame({'text': ['holdoutonlytoken future']})
        settings = run.v2.load_protocol('agnews')['features']
        (x, xt), info = run.fixed_tfidf(train, test, settings)
        self.assertEqual(xt.nnz, 0)
        self.assertGreater(info['vocabulary_size'], 7)
        self.assertEqual(info['ngram_range'], [1, 2])
        self.assertFalse(info['fit_on_test'])
        self.assertEqual(x.shape[0], 3)

    def test_full_gold_matches_existing_direct_classifier_and_weights(self):
        x = np.array([[1., 0.], [.8, .2], [.9, .1], [0., 1.]])
        labels = np.array([0, 0, 0, 1])
        actual, detail = run.fit_full_gold((x, x), labels, 100)
        expected, _ = run.v2.train_predict_balanced(x, x, np.full(4, -1), dict(enumerate(labels)), 'Direct', 100)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual((detail['n_gold'], detail['n_weak']), (4, 0))
        self.assertAlmostEqual(detail['total_training_weight'], 1)
        self.assertAlmostEqual(detail['source_class_counts_and_weights']['gold']['class_0_weight'], .5)
        self.assertAlmostEqual(detail['source_class_counts_and_weights']['gold']['class_1_weight'], .5)

    def test_incomplete_grid_never_reads_test_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = run.PortablePaths(Path(directory).resolve())
            with patch.object(run, 'read_labels') as reader:
                with self.assertRaisesRegex(ValueError, 'Incomplete or duplicate'):
                    run.evaluate([], {}, ['tfidf'], Path(directory) / 'data.csv', Path(directory), paths)
                reader.assert_not_called()

    def test_prediction_ids_and_hash_changes_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            paths = run.PortablePaths(base.resolve())
            split_items = {s: {'train': pd.DataFrame({'id': ['train']}),
                              'test': pd.DataFrame({'id': ['test']})} for s in run.SPLITS}
            rows = []
            for s in run.SPLITS:
                for c in run.C_VALUES:
                    path = base / f'{s}_{c}.csv'
                    pd.DataFrame({'id': ['test'], 'prediction': [0]}).to_csv(path, index=False)
                    rows.append({'split_seed': s, 'representation': 'tfidf', 'C': c,
                        'training_labels_used': 1, 'not_label_budget_matched': True,
                        'prediction_file': paths.serialize(path), 'prediction_sha256': run.file_hash(path)})
            run.verify_pending(rows, split_items, ['tfidf'], paths)
            wrong = copy.deepcopy(rows)
            wrong[0]['training_labels_used'] = 50
            with self.assertRaisesRegex(ValueError, 'Misreported'):
                run.verify_pending(wrong, split_items, ['tfidf'], paths)
            path.write_text('id,prediction\nwrong,0\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                run.verify_pending(rows, split_items, ['tfidf'], paths)
            with self.assertRaisesRegex(ValueError, 'IDs/schema'):
                run.prediction_values(path, ['test'])

    def test_metrics_independently_match_sklearn_including_missed_class(self):
        truth = np.array([0, 0, 1, 1])
        for prediction in (np.array([0, 1, 1, 1]), np.array([0, 0, 0, 0])):
            actual = run.manual_metrics(truth, prediction)
            expected = run.classification_metrics(truth, prediction, 'agnews')
            for key in run.METRICS:
                self.assertAlmostEqual(actual[key], expected[key], places=12)

    def test_train_diagnostic_reconstruction_and_inconsistent_rate_rejection(self):
        labels = np.array([0, 0, 0, 1])
        x = np.array([[1., 0.], [.8, .2], [.9, .1], [0., 1.]])
        pred, detail = run.fit_full_gold((x, x), labels, 100)
        derived = verify.derive_training(detail, labels.tolist())
        direct = run.classification_metrics(labels, pred, 'agnews')
        for key in run.METRICS:
            self.assertAlmostEqual(derived[key], direct[key], places=12)
        detail['train_prediction_positive_rate'] += .1
        with self.assertRaisesRegex(ValueError, 'positive-rate'):
            verify.derive_training(detail, labels.tolist())

    def test_independent_count_metrics_handle_all_one_class_predictions(self):
        scores = verify.metrics_from_counts(2, 2, 2, 0)
        self.assertAlmostEqual(scores['macro_f1'], 1 / 3)
        self.assertEqual(scores['accuracy'], .5)


class VectorEvidenceTests(unittest.TestCase):
    def test_reindex_and_corrupted_cache_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            data = base / 'data.csv'
            data.write_text('source bytes', encoding='utf-8')
            frame = pd.DataFrame({'id': ['b', 'a', 'c'], 'text': ['beta text', 'alpha text', 'gamma text']})
            manifest = {'status': 'completed', 'model_id': run.MODEL_ID, 'revision': run.REVISION,
                'model_sha256': run.ASSET_SHA256, 'data_sha256': run.file_hash(data), 'dimension': 384,
                'max_length': 256, 'pooling': 'attention_mask_mean_l2', 'dtype': 'float32',
                'fine_tuned': False, 'new_label_queries': 0, 'partitions': {}}
            for part, ids, columns in [('train', ['a', 'c'], [0, 2]), ('test', ['b'], [1])]:
                array = np.zeros((len(ids), 384), dtype=np.float32)
                array[np.arange(len(ids)), columns] = 1
                path = base / f'{part}.npy'
                np.save(path, array)
                manifest['partitions'][part] = {'ids': ids, 'ids_sha256': run.list_hash(ids),
                    'texts_sha256': run.list_hash(frame.set_index('id').loc[ids].text.tolist()),
                    'shape': [len(ids), 384], 'file': path.name, 'sha256': run.file_hash(path)}
            run.save_json(base / 'manifest.json', manifest)
            paths = run.PortablePaths(base)
            index, array = run.load_vectors(base, data, frame, run.Evidence(paths))
            self.assertEqual(np.argmax(array[index.get_indexer(frame.id)], axis=1).tolist(), [1, 0, 2])
            changed = frame.copy()
            changed.loc[0, 'text'] = 'different text'
            with self.assertRaisesRegex(ValueError, 'text hash'):
                run.load_vectors(base, data, changed, run.Evidence(paths))
            with (base / 'train.npy').open('ab') as handle:
                handle.write(b'corrupted')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                run.load_vectors(base, data, frame, run.Evidence(paths))


if __name__ == '__main__':
    unittest.main()
