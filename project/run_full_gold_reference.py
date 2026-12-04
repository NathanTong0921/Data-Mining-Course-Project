"""Full-training-gold references, separate from label-budget experiments.

Every fixed C is reported. This is neither a mathematical upper bound nor an
explanation of why rule repair changes performance. No historical predictions,
weak labels, repair outputs, or test labels enter classifier fitting.
"""
from __future__ import annotations
from project.portable_paths import repo_path, repo_relative, artifact_path, project_paths, source_compatible

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shutil
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from threadpoolctl import threadpool_info, threadpool_limits

from project import run_budget_v2 as v2
from project.encode_minilm import ASSET_SHA256, MODEL_ID, REVISION, file_hash, list_hash
from project.portable_paths import PortablePaths
from project.run_experiments import clean_text, classification_metrics, grouped_split, save_json

ROOT = Path(__file__).resolve().parents[1]
SPLITS = (20261012, 20261104)
C_VALUES = (100, 1000, 10000)
METRICS = ('macro_f1', 'accuracy', 'recall_class_0', 'recall_class_1')
VERSION = '2026-11-10-full-gold-reference-v2'
DATASETS = {
    'sms': ('SMS', 'Ordinary', 'Spam'),
    'agnews': ('AG News', 'Technology', 'Business'),
    'imdb': ('IMDb', 'Negative', 'Positive'),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def utc():
    return datetime.now(timezone.utc).isoformat()


class Evidence:
    def __init__(self, paths):
        self.paths, self.hashes = paths, {}

    def check(self, path, expected=None):
        key = self.paths.serialize(path)
        digest = file_hash(self.paths.resolve(key, must_exist=True))
        require(expected is None or digest == expected, f'Input hash mismatch: {key}')
        require(key not in self.hashes or self.hashes[key] == digest, f'Input changed: {key}')
        self.hashes[key] = digest
        return digest

    def json(self, path):
        self.check(path)
        return read(path)


def text_only(path):
    frame = pd.read_csv(path, usecols=['id', 'text'], dtype={'id': str, 'text': str})
    require(not frame.isna().any().any() and not frame.id.duplicated().any(), 'Missing or duplicate ID/text')
    frame['text'] = frame.text.map(clean_text)
    frame = frame.loc[frame.text.notna()].reset_index(drop=True)
    require(len(frame) >= 10, 'Too few cleaned records')
    frame['cid'] = np.arange(len(frame))
    return frame


def dataset_inputs(data_path, dataset, evidence):
    """Bind the supplied corpus to its own author manifest and fixed protocol."""
    require(dataset in DATASETS, f'Unsupported dataset: {dataset}')
    author_manifest = v2.validate_data_manifest(data_path, dataset)
    evidence.check(data_path.parent / f'{dataset}_manifest.json', author_manifest['sha256'])
    return v2.load_protocol(dataset)


def read_labels(path, ids):
    """Parse labels only for the explicitly authorized partition IDs."""
    wanted = set(ids)
    require(len(wanted) == len(ids) and bool(ids), 'Label request IDs must be unique and nonempty')
    result = {}
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        for row in csv.DictReader(handle):
            if row['id'] not in wanted:
                continue
            require(row['id'] not in result, 'Duplicate requested label ID')
            value = int(row['label'])
            require(value in (0, 1), 'Expected binary label')
            result[row['id']] = value
    require(set(result) == wanted, 'Missing requested labels')
    return np.array([result[key] for key in ids], dtype=int)


def split_frames(frame, seed, reference=None):
    train_index, test_index = grouped_split(frame, seed)
    train, test = [frame.iloc[index].reset_index(drop=True) for index in (train_index, test_index)]
    require(not set(train.id) & set(test.id) and not set(train.text) & set(test.text), 'Train/test overlap')
    require(set(train.id) | set(test.id) == set(frame.id), 'Split does not cover cleaned corpus')
    if reference is not None:
        require(reference['split_seed'] == seed and reference['train_ids'] == train.id.tolist()
                and reference['test_ids'] == test.id.tolist(), 'Reference split differs')
    return train, test


def load_vectors(base, data_path, frame, evidence):
    manifest = evidence.json(base / 'manifest.json')
    require(manifest['status'] == 'completed' and manifest['model_id'] == MODEL_ID
            and manifest['revision'] == REVISION and manifest['model_sha256'] == ASSET_SHA256
            and manifest['data_sha256'] == file_hash(data_path) and manifest['dimension'] == 384
            and manifest['max_length'] == 256 and manifest['pooling'] == 'attention_mask_mean_l2'
            and manifest['dtype'] == 'float32' and manifest['fine_tuned'] is False
            and manifest['new_label_queries'] == 0, 'Wrong frozen encoder export')
    indexed = frame.set_index('id')
    ids, arrays = [], []
    require(set(manifest['partitions']) == {'train', 'test'}, 'Unexpected vector partitions')
    for part in ('train', 'test'):
        record = manifest['partitions'][part]
        order = record['ids']
        require(list_hash(order) == record['ids_sha256'] and len(set(order)) == len(order)
                and set(order) <= set(indexed.index), 'Vector IDs differ')
        require(list_hash(indexed.loc[order, 'text'].tolist()) == record['texts_sha256'], 'Vector text hash differs')
        path = evidence.paths.resolve(base / record['file'], must_exist=True)
        require(path.is_relative_to(base.resolve()), 'Vector path escapes cache')
        evidence.check(path, record['sha256'])
        array = np.load(path, allow_pickle=False)
        require(record['shape'] == [len(order), 384] and array.shape == (len(order), 384)
                and array.dtype == np.float32 and np.isfinite(array).all()
                and np.allclose(np.linalg.norm(array, axis=1), 1, atol=1e-5, rtol=0), 'Invalid vectors')
        ids.extend(order)
        arrays.append(array)
    require(len(set(ids)) == len(ids) and set(ids) == set(frame.id), 'Vectors must cover corpus exactly')
    return pd.Index(ids), np.concatenate(arrays)


def fixed_tfidf(train, test, settings):
    vectorizer = TfidfVectorizer(ngram_range=tuple(settings['tfidf_ngrams']), lowercase=False,
        min_df=settings['tfidf_min_df'], max_features=settings['tfidf_max_features'],
        sublinear_tf=settings['tfidf_sublinear_tf'])
    matrices = vectorizer.fit_transform(train.text), vectorizer.transform(test.text)
    return matrices, {'vocabulary_size': len(vectorizer.vocabulary_), 'fit_on_test': False,
        'ngram_range': [1, 2], 'max_features': 20000, 'min_df': 1, 'sublinear_tf': True,
        'vocabulary_sha256': hashlib.sha256(json.dumps(vectorizer.vocabulary_, sort_keys=True,
            default=int).encode()).hexdigest(), 'idf_sha256': hashlib.sha256(vectorizer.idf_.tobytes()).hexdigest()}


def fit_full_gold(matrices, labels, c_value):
    require(len(labels) == matrices[0].shape[0] and np.isin(labels, (0, 1)).all(), 'Training labels differ')
    gold = dict(enumerate(map(int, labels)))
    pred, detail = v2.train_predict_balanced(*matrices, np.full(len(labels), -1), gold, 'Direct', c_value)
    require(detail['n_gold'] == len(labels) and detail['n_weak'] == 0
            and abs(detail['total_training_weight'] - 1) < 1e-10, 'Unexpected full-gold weights')
    return pred, detail


def prediction_values(path, expected_ids):
    frame = pd.read_csv(path, dtype={'id': str})
    require(frame.columns.tolist() == ['id', 'prediction'] and frame.id.tolist() == expected_ids
            and np.isin(frame.prediction, (0, 1)).all(), 'Prediction IDs/schema/labels differ')
    return frame.prediction.to_numpy(dtype=int)


def manual_metrics(truth, pred):
    require(len(truth) > 0 and truth.shape == pred.shape and np.isin(truth, (0, 1)).all()
            and np.isin(pred, (0, 1)).all(), 'Invalid evaluation labels')
    f1, recalls = [], []
    for label in (0, 1):
        tp = int(np.count_nonzero((truth == label) & (pred == label)))
        fp = int(np.count_nonzero((truth != label) & (pred == label)))
        fn = int(np.count_nonzero((truth == label) & (pred != label)))
        f1.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)
        recalls.append(tp / (tp + fn) if tp + fn else 0.0)
    return {'macro_f1': sum(f1) / 2, 'accuracy': float(np.mean(truth == pred)),
            'recall_class_0': recalls[0], 'recall_class_1': recalls[1]}


def verify_pending(rows, split_items, representations, paths):
    expected = {(s, r, c) for s in SPLITS for r in representations for c in C_VALUES}
    actual = [(r['split_seed'], r['representation'], r['C']) for r in rows]
    require(len(actual) == len(expected) and set(actual) == expected, 'Incomplete or duplicate model grid')
    for row in rows:
        item = split_items[row['split_seed']]
        require(row['training_labels_used'] == len(item['train']) and row['not_label_budget_matched'] is True,
                'Misreported full-label budget')
        path = paths.resolve(row['prediction_file'], must_exist=True)
        require(file_hash(path) == row['prediction_sha256'], 'Prediction hash mismatch')
        prediction_values(path, item['test'].id.tolist())


def evaluate(rows, split_items, representations, data_path, output, paths, dataset='agnews'):
    verify_pending(rows, split_items, representations, paths)
    save_json(output / 'evaluation_boundary.json', {'all_predictions_saved': True,
        'saved_models': len(rows), 'test_labels_used_for_fitting_or_C_selection': False,
        'started_utc': utc(), 'note': 'Read each holdout for scoring only after the complete grid was saved.'})
    truths = {seed: read_labels(data_path, item['test'].id.tolist()) for seed, item in split_items.items()}
    result = []
    for row in rows:
        pred = prediction_values(paths.resolve(row['prediction_file']), split_items[row['split_seed']]['test'].id.tolist())
        truth = truths[row['split_seed']]
        scores = classification_metrics(truth, pred, dataset)
        manual = manual_metrics(truth, pred)
        require(all(abs(scores[key] - manual[key]) < 1e-12 for key in METRICS), 'Metric recomputation differs')
        result.append({**row, **scores})
    return result


def run(args):
    paths = project_paths(ROOT)
    dataset = args.dataset
    require(dataset in DATASETS, f'Unsupported dataset: {dataset}')
    data_path = paths.resolve(args.data, must_exist=True)
    output, report = paths.resolve(args.output), paths.resolve(args.report)
    require(output != report and not output.is_relative_to(report) and not report.is_relative_to(output),
            'Output and report must be separate directories')
    require(not output.exists() and not report.exists(), 'Use fresh output and report directories')
    require('minilm' not in args.representations or args.vectors is not None, '--vectors is required for MiniLM')
    representations = tuple(args.representations)
    require(len(set(representations)) == len(representations) and 'tfidf' in representations, 'TF-IDF must be included once')
    evidence = Evidence(paths)
    evidence.check(data_path)
    protocol = dataset_inputs(data_path, dataset, evidence)
    source_files = set(v2.SOURCE_FILES) | {'project/run_full_gold_reference.py', 'project/portable_paths.py',
        'project/encode_minilm.py'}
    if dataset == 'imdb':
        source_files.add('project/budget_protocol_imdb.json')
    source_files.update(p.relative_to(ROOT).as_posix() for p in (ROOT / 'rulecleaner_src').glob('*.py'))
    source_hashes = {rel: file_hash(ROOT / rel) for rel in sorted(source_files)}
    frame = text_only(data_path)
    references = {}
    for value in args.reference_splits:
        path = paths.resolve(value, must_exist=True)
        reference = evidence.json(path)
        require(reference['split_seed'] in SPLITS and reference['split_seed'] not in references, 'Invalid split reference')
        references[reference['split_seed']] = reference
    require(not references or set(references) == set(SPLITS), 'Provide both reference splits or neither')
    dense = load_vectors(paths.resolve(args.vectors, must_exist=True), data_path, frame, evidence) if 'minilm' in representations else None
    output.mkdir(parents=True)
    started = time.perf_counter()
    save_json(output / 'status.json', {'status': 'running', 'started_utc': utc()})
    config = {'version': VERSION, 'dataset': dataset, 'split_seeds': list(SPLITS), 'C_values': list(C_VALUES),
        'representations': list(representations), 'expected_fits': 2 * len(representations) * 3,
        'data_path': paths.serialize(data_path), 'vectors': paths.serialize(args.vectors) if dense is not None else None,
        'input_sha256': evidence.hashes, 'source_sha256': source_hashes, 'numeric_threads': 1,
        'features': protocol['features'], 'downstream': {
            'classifier': 'LogisticRegression liblinear', 'max_iter': 1000, 'random_state': 123,
            'class_balance': protocol['downstream']['class_balance'], 'gold_mass': 1.0,
            'weak_mass': 0.0, 'total_weight': 1.0, 'one_row_per_training_id': True},
        'C_policy': 'All fixed C values reported; no CV or best-test-C selection.',
        'not_label_budget_matched': True, 'mathematical_upper_bound': False,
        'causal_explanation_of_repair_degradation': False, 'rule_refits': 0, 'label_model_refits': 0,
        'pretraining_note': 'MiniLM is an optional frozen pretrained reference; TF-IDF uses no pretrained encoder.',
        'evaluation_note': 'Existing holdouts were seen during earlier development; this is descriptive follow-up evidence.'}
    save_json(output / 'config.json', config)
    save_json(output / 'environment.json', {'python': platform.python_version(), 'numpy': np.__version__,
        'pandas': pd.__version__, 'sklearn': sklearn.__version__, 'platform': platform.platform(),
        'host': platform.node(), 'numeric_threads': 1,
        'timing_note': 'Wall time of fit plus test/train prediction, not an isolated performance benchmark.'})
    rows, split_items = [], {}
    with threadpool_limits(limits=1):
        save_json(output / 'threadpools.json', threadpool_info())
        for seed in SPLITS:
            train, test = split_frames(frame, seed, references.get(seed))
            split_items[seed] = {'train': train, 'test': test}
            folder = output / f'split_{seed}'
            folder.mkdir()
            save_json(folder / 'split.json', {'split_seed': seed, 'train_ids': train.id.tolist(),
                'test_ids': test.id.tolist(), 'train_rows': len(train), 'test_rows': len(test),
                'labels_used_for_splitting': False, 'train_ids_sha256': list_hash(train.id.tolist()),
                'test_ids_sha256': list_hash(test.id.tolist()), 'reference_split_parity': seed in references})
            labels = read_labels(data_path, train.id.tolist())
            save_json(folder / 'training_labels.json', {'ids': train.id.tolist(), 'labels': labels.tolist(),
                'training_labels_used': len(labels), 'scope': 'All outer training labels; not a low-budget paid prefix.'})
            feature_started = time.perf_counter()
            sparse, feature_info = fixed_tfidf(train, test, protocol['features'])
            feature_info['seconds'] = time.perf_counter() - feature_started
            save_json(folder / 'tfidf_features.json', feature_info)
            matrices = {'tfidf': sparse}
            if dense is not None:
                index, array = dense
                train_order, test_order = index.get_indexer(train.id), index.get_indexer(test.id)
                require((train_order >= 0).all() and (test_order >= 0).all(), 'Missing reindexed vector IDs')
                matrices['minilm'] = array[train_order], array[test_order]
            for representation in representations:
                for c in C_VALUES:
                    pred, detail = fit_full_gold(matrices[representation], labels, c)
                    stem = folder / f'{representation}_C_{c}'
                    prediction = stem.with_name(stem.name + '_test_predictions.csv')
                    pd.DataFrame({'id': test.id, 'prediction': pred}).to_csv(prediction, index=False)
                    row = {'dataset': dataset, 'split_seed': seed, 'representation': representation,
                        'method': 'FullGold', 'C': c, 'training_labels_used': len(labels), 'test_rows': len(test),
                        'not_label_budget_matched': True, 'prediction_file': paths.serialize(prediction),
                        'prediction_sha256': file_hash(prediction), 'test_ids_sha256': list_hash(test.id.tolist()),
                        'training_ids_sha256': list_hash(train.id.tolist()), 'classifier_seconds': detail['classifier_seconds'],
                        'classifier_status': detail['classifier_status'], 'total_training_weight': detail['total_training_weight']}
                    save_json(stem.with_name(stem.name + '_training.json'), {**row, 'details': detail})
                    rows.append(row)
                    print(f'{DATASETS[dataset][0]} split={seed} {representation} C={c}: fitted with {len(labels)} gold labels', flush=True)
    save_json(output / 'predictions_manifest.json', rows)
    paths.verify_fingerprints(evidence.hashes)
    paths.verify_fingerprints(source_hashes)
    results = evaluate(rows, split_items, representations, data_path, output, paths, dataset)
    pd.DataFrame(results).to_csv(output / 'model_scores.csv', index=False)
    paths.verify_fingerprints(evidence.hashes)
    paths.verify_fingerprints(source_hashes)
    verify_pending(results, split_items, representations, paths)
    save_json(output / 'status.json', {'status': 'completed', 'completed_utc': utc(), 'models': len(results),
        'seconds': time.perf_counter() - started, 'not_label_budget_matched': True})
    output_hashes = {paths.serialize(p): file_hash(p) for p in output.rglob('*') if p.is_file()}
    verification = {'status': 'passed', 'models_checked': len(results), 'metrics_recomputed': len(results) * len(METRICS),
        'split_reference_checks': len(references), 'input_sha256': evidence.hashes, 'source_sha256': source_hashes,
        'output_sha256': output_hashes, 'not_label_budget_matched': True, 'mathematical_upper_bound': False,
        'test_labels_used_for_fitting_or_C_selection': False, 'all_C_reported': True,
        'convergence_warning_models': sum(r['classifier_status'] != 'fitted' for r in results)}
    save_json(output / 'verification.json', verification)
    report.mkdir(parents=True)
    for name in ('model_scores.csv', 'predictions_manifest.json', 'config.json', 'verification.json'):
        shutil.copyfile(output / name, report / name)
    title, class_0, class_1 = DATASETS[dataset]
    lines = [f'# {title} all-gold training reference', '',
        'This reference uses every training label within each split. The 20–150-label budget study uses a different supervision level.',
        'TF-IDF uses word unigrams and bigrams. MiniLM, when enabled, uses a frozen pretrained encoder. Results are reported for every C.', '',
        f'| Split | Representation | C | Training labels | Macro-F1 | Accuracy | {class_0} recall | {class_1} recall |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in results:
        lines.append(f"| {r['split_seed']} | {r['representation']} | {r['C']} | {r['training_labels_used']} | "
                     + ' | '.join(f"{r[m]:.4f}" for m in METRICS) + ' |')
    lines += ['', 'This reference measures each representation and fixed-C classifier with ample supervision. Differences from the budget study also reflect the number of labels.',
        'The splits use the same corpus. Settings of C reuse the same training and test examples within a split.',
        'Direct uses only gold labels, balanced by class with total weight one. Held-out labels are read for scoring after all predictions are saved.',
        'Run `python -m project.run_full_gold_reference --help`. Paths are relative to the repository root. MiniLM requires `--vectors`. Environment diagnostics may contain local library paths.',
        'See `model_scores.csv` for scores and `verification.json` for input, source and output hashes and prediction checks. Each prediction file is listed under `prediction_file`.', '']
    (report / 'README.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps({'status': 'passed', 'models': len(results), 'report': paths.serialize(report)}), flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=tuple(DATASETS), default='agnews')
    parser.add_argument('--data', help='Defaults to data/<dataset>.csv')
    parser.add_argument('--representations', nargs='+', choices=['tfidf', 'minilm'], default=['tfidf', 'minilm'])
    parser.add_argument('--vectors', help='Repository-relative frozen vector directory for this dataset; explicit for MiniLM')
    parser.add_argument('--reference-splits', nargs='*', default=[], help='Optional two existing split.json paths for exact parity')
    parser.add_argument('--output', default='outputs/full_gold_reference_revision')
    parser.add_argument('--report', default='reports/full_gold_reference_revision')
    args = parser.parse_args(argv)
    if args.data is None:
        args.data = f'data/{args.dataset}.csv'
    return args


def main(argv=None):
    run(parse_args(argv))


if __name__ == '__main__':
    main()
