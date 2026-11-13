"""A2: two grouped splits and five paid-label seeds, with resumable checkpoints.

Existing supervision is replayed under its recorded C and checked against saved
predictions. New cells retain the original repair/classifier settings. No source
module from earlier experiments is modified. All scoring follows saved fits.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import pickle
import platform
import statistics
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from threadpoolctl import threadpool_limits

from project import run_budget_v2 as v2
from project.classifier_stability import read_paid_prefix, select_c_from_paid_gold
from project.encode_minilm import ASSET_SHA256, REVISION, file_hash, list_hash
from project.repair_worker import tree_fingerprint
from project.run_experiments import QueryOracle, feature_frame, grouped_split, load_data, random_order, save_json, environment_record
from project.run_snorkel_holdout import hard_labels
from project.summarize_snorkel_holdout import binary_metrics
from project.portable_paths import repo_path, repo_relative, artifact_path, source_compatible

ROOT = Path(__file__).resolve().parents[1]
VERSION = '2026-11-10-robustness-extension-v1'
BUDGETS = [20, 50, 100, 150]
SPLITS = [20261012, 20261104]
METHODS = list(v2.METHODS)
# Historical data/IMDb support edits have explicit identities; unknown changes fail.
KNOWN_EXTENSIONS = {
    'project/run_budget_v2.py': ('18763cb19afaaa2927efddc3d93ea787a0c9d8f6c6fef5872b729732b276ed5f', '2734e5b2640417bba8c55f7caf90692dd224b5dd6e79e09b05e01f0ce8ecc979'),
    'project/adapter.py': ('b8528ac76a1c35bc8655cf10662dfb8e1e37745b15e0c0f59ca4559d140a5b21', '6015422e3706891a3beb934a3f84794f1b88887f35ae920748006a8dadde5b39'),
    'project/run_experiments.py': ('0b63232debd33e6851e496e140ab236193b09ba232dacb66efb7ae7a69635308', '383480bfee9279a2ce4f42637579a0eec0e54a5c994c60d266b584b23c1f5a8e'),
    'project/prepare_data.py': ('bff9ebca03a7bf3a3e98631e34604edc2b8141fd53c015f21d027739cbcd2602', 'c939299926292b44fae31697c897ecdbc8b419bfaf3391554ad345001500919b'),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(repo_path(path, root=ROOT).read_text(encoding='utf-8-sig'))


def sources():
    paths = set(v2.SOURCE_FILES) | {'project/run_snorkel_holdout.py', 'project/encode_minilm.py',
        'project/summarize_snorkel_holdout.py', 'project/summarize_representation.py',
        'project/budget_protocol_imdb.json', 'project/run_robustness_extension.py',
        'project/portable_paths.py', 'project/path_roots.json'}
    paths.update(p.relative_to(ROOT).as_posix() for p in (ROOT / 'rulecleaner_src').glob('*.py'))
    return {p: file_hash(ROOT / p) for p in sorted(paths)}


def historical_source(dataset, split):
    if split == 20261104:
        return None if dataset == 'imdb' else ROOT / 'outputs' / f'{dataset}_split_20261104'
    suffix = '20261106' if dataset == 'imdb' else '20261102'
    return ROOT / 'outputs' / f'{dataset}_budget_v2_random_s123_{suffix}'


def historical_prediction(dataset, split, seed, budget, rep, method):
    prefix = Path(f'seed_{seed}/budget_{budget}')
    if rep == 'snorkel':
        base = ROOT / 'outputs' / ('imdb_snorkel_20261106' if dataset == 'imdb' else
            f'snorkel_holdout_20261104/{"original" if split == 20261012 else "new"}/{dataset}')
        return base / (prefix if seed is not None else Path()) / f'{method}_test_predictions.csv', base
    if split == 20261104 and rep == 'tfidf':
        base = historical_source(dataset, split)
        return base / prefix / f'{method.replace("+", "_")}_test_predictions.csv', None
    base = ROOT / 'outputs' / ('imdb_representation_20261106' if dataset == 'imdb' else
        ('representation_20261104' if split == 20261012 else 'split_representation_20261104'))
    return base / dataset / rep / prefix / f'{method.replace("+", "_")}_test_predictions.csv', base


class Evidence:
    def __init__(self):
        self.hashes = {}
        self.manifests = {}

    def check(self, path, expected=None):
        path = repo_path(path, root=ROOT)
        key = repo_relative(path, root=ROOT)
        digest = file_hash(path)
        require(expected is None or digest == expected, f'Changed evidence: {path}')
        require(key not in self.hashes or self.hashes[key] == digest, f'Input changed during run: {path}')
        self.hashes[key] = digest
        return digest

    def json(self, path):
        self.check(path)
        return read(path)

    def manifest(self, base):
        base = repo_path(base, root=ROOT)
        key = repo_relative(base, root=ROOT)
        if key not in self.manifests:
            config = self.json(base / 'config.json')
            require(self.json(base / 'status.json')['status'] == 'completed', 'Incomplete historical predictions')
            for path, digest in config['input_sha256'].items():
                self.check(path, digest)
            rows = self.json(base / 'predictions_manifest.json')
            self.manifests[key] = {repo_relative(artifact_path(row['prediction_file'], base, root=ROOT), root=ROOT): row for row in rows}
        return self.manifests[key]


def check_legacy(source, dataset, split, data_manifest, train, test, evidence):
    config = evidence.json(source / 'config.json')
    require(evidence.json(source / 'status.json')['status'] == 'completed', 'Incomplete historical budget run')
    proto = v2.load_protocol(dataset)
    proto['split']['seed'] = split
    recorded = evidence.json(source / 'protocol_snapshot.json')
    for key in ('features', 'label_model', 'repair', 'downstream'):
        require(recorded[key] == proto[key], f'Historical training settings differ: {key}')
    require(config['protocol'] == recorded and recorded['split'] == proto['split'], 'Historical split protocol differs')
    require(config['data_manifest']['content'] == data_manifest['content'], 'Historical data changed')
    ids = evidence.json(source / 'split.json')
    require(ids['train_ids'] == train.id.tolist() and ids['test_ids'] == test.id.tolist(), 'Historical partition differs')
    differences = []
    for path, expected in config['source_sha256'].items():
        actual = file_hash(repo_path(path, root=ROOT))
        if actual != expected:
            require(KNOWN_EXTENSIONS.get(path) == (expected, actual)
                    or source_compatible(path, expected, actual, root=ROOT), f'Unrecognized historical source change: {path}')
            differences.append({'path': repo_relative(path, root=ROOT), 'historical_sha256': expected, 'current_sha256': actual})
    return {'source': repo_relative(source, root=ROOT), 'known_source_extensions': differences,
        'compatibility': 'Historical artifacts remain fingerprinted. Every replayed prediction and LF matrix must match; differences are not silently ignored.'}


def vectors(dataset, data_path, train, test, evidence):
    base = ROOT / 'outputs' / ('imdb_vectors_20261106' if dataset == 'imdb' else f'representation_vectors_20261104/{dataset}')
    manifest = evidence.json(base / 'manifest.json')
    require(manifest['status'] == 'completed' and manifest['model_sha256'] == ASSET_SHA256
        and manifest['revision'] == REVISION and manifest['data_sha256'] == file_hash(data_path)
        and manifest['dimension'] == 384 and manifest['max_length'] == 256
        and manifest['fine_tuned'] is False, 'Wrong frozen encoder export')
    combined = pd.concat([train, test], ignore_index=True).set_index('id')
    ids, arrays = [], []
    for part in ('train', 'test'):
        record = manifest['partitions'][part]
        order = record['ids']
        require(list_hash(order) == record['ids_sha256'] and set(order) <= set(combined.index), 'Vector IDs differ')
        require(list_hash(combined.loc[order, 'text'].tolist()) == record['texts_sha256'], 'Vector cleaned texts differ')
        path = artifact_path(record['file'], base, root=ROOT)
        evidence.check(path, record['sha256'])
        array = np.load(path, allow_pickle=False)
        require(array.shape == (len(order), 384) and array.dtype == np.float32 and np.isfinite(array).all()
            and np.allclose(np.linalg.norm(array, axis=1), 1, atol=1e-5), 'Invalid frozen vectors')
        ids.extend(order)
        arrays.append(array)
    require(len(set(ids)) == len(ids) and set(ids) == set(combined.index), 'Vectors do not cover corpus exactly')
    matrix = np.concatenate(arrays)
    index = pd.Index(ids)
    return [matrix[index.get_indexer(frame.id)] for frame in (train, test)]


def resume_oracle(labels, path, seed, order):
    if not path.exists() or not path.stat().st_size:
        return QueryOracle(labels, path, seed)
    entries = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    ids = [r['id'] for r in entries]
    require(ids == order[:len(ids)] and len(set(ids)) == len(ids), 'Invalid resumed query prefix')
    require(all(r['seed'] == seed and r['cumulative_unique_queries'] == i+1 and
        r['label'] == labels[r['id']] for i, r in enumerate(entries)), 'Invalid resumed query receipt')
    oracle = QueryOracle.__new__(QueryOracle)
    oracle._labels = labels
    oracle._seen = {r['id']: r['label'] for r in entries}
    oracle._ledger, oracle._seed = path, seed
    return oracle


class Timings:
    def __init__(self, common):
        self.common, self.rows = common, []

    @contextmanager
    def measure(self, stage, **extra):
        started = time.perf_counter()
        try:
            yield
        finally:
            self.rows.append({**self.common, **extra, 'stage': stage,
                'seconds': time.perf_counter()-started, 'clock': 'wall',
                'host': platform.node(), 'numeric_threads': 1})


def fit_snorkel(matrix, test_matrix, timer, expected=None):
    from snorkel.labeling.model import LabelModel
    with timer.measure('label_model_fit_train_predict', representation='snorkel'):
        model = None
        if np.any(matrix != -1):
            model = LabelModel(cardinality=2, verbose=False, device='cpu')
            model.fit(L_train=matrix, n_epochs=500, seed=123, log_freq=500)
        weak = hard_labels(model, matrix)
        if expected is not None:
            require(np.array_equal(weak, expected), 'Replayed training weak labels differ')
    with timer.measure('label_model_test_predict', representation='snorkel'):
        prediction = hard_labels(model, test_matrix)
    return weak, prediction


def load_cache(path, ids, evidence=None):
    if evidence:
        evidence.check(path)
    with np.load(path, allow_pickle=False) as cache:
        require(cache['ids'].tolist() == ids, 'Weak-cache ID order differs')
        return cache['lf_matrix'].astype(int), cache['weak_labels'].astype(int)


def save_prediction(folder, rep, method, ids, prediction, metadata, historical=None, evidence=None):
    name = f'{rep}_{method.replace("+", "_")}_test_predictions.csv'
    path = folder / name
    pd.DataFrame({'id': ids, 'prediction': prediction}).to_csv(path, index=False)
    row = {**metadata, 'representation': rep, 'method': method,
        'prediction_file': repo_relative(path, root=ROOT), 'prediction_sha256': file_hash(path)}
    if historical is not None:
        old_path, base = historical
        if base is not None:
            recorded = evidence.manifest(base)[repo_relative(old_path, root=ROOT)]
            evidence.check(old_path, recorded['prediction_sha256'])
            require(recorded['paid_ids_sha256'] == row['paid_ids_sha256'], 'Historical paid IDs differ')
        else:
            evidence.check(old_path)
        old = pd.read_csv(old_path, dtype={'id': str})
        require(old.id.tolist() == ids and np.array_equal(old.prediction.to_numpy(), prediction),
            f'Historical prediction parity failed: {old_path}')
        row.update(historical_prediction_file=repo_relative(old_path, root=ROOT), historical_prediction_sha256=file_hash(old_path), parity=True)
    return row


def seal(folder, rows, timing, extra=None):
    save_json(folder / 'predictions.json', rows)
    save_json(folder / 'timings.json', timing)
    hashes = {repo_relative(p, root=ROOT): file_hash(p) for p in folder.rglob('*')
              if p.is_file() and p.name != 'complete.json' and not p.name.endswith(('.log', '.tmp'))}
    save_json(folder / 'complete.json', {'status': 'completed', 'files': hashes, **(extra or {})})


def unseal(folder):
    marker = folder / 'complete.json'
    if not marker.exists():
        return None
    for path, digest in read(marker)['files'].items():
        require(file_hash(artifact_path(path, folder, root=ROOT)) == digest, f'Resumed artifact changed: {path}')
    rows = read(folder / 'predictions.json')
    for row in rows:
        for key in ('prediction_file', 'historical_prediction_file'):
            if row.get(key):
                row[key] = repo_relative(row[key], root=ROOT)
    return rows, read(folder / 'timings.json')


def compatible_resume(recorded, current):
    """Normalize only storage locators and explicitly audited source revisions."""
    before, after = dict(recorded), dict(current)
    before['data_path'] = repo_relative(before['data_path'], root=ROOT)
    after['data_path'] = repo_relative(after['data_path'], root=ROOT)
    old_sources, new_sources = before.pop('source_sha256'), after.pop('source_sha256')
    require(before == after, 'Resume configuration/source changed')
    for mapping in (old_sources, new_sources):
        for path, digest in mapping.items():
            require(source_compatible(path, digest, root=ROOT), f'Resume source changed: {path}')
    return True


def run(args):
    dataset, split, output = args.dataset, args.split_seed, repo_path(args.output, root=ROOT)
    data_path = repo_path(args.data or f'data/{dataset}.csv', root=ROOT)
    manifest = v2.validate_data_manifest(data_path, dataset)
    protocol = v2.load_protocol(dataset)
    protocol['split']['seed'] = split
    current = sources()
    config = {'version': VERSION, 'dataset': dataset, 'split_seed': split, 'seeds': args.seeds,
        'budgets': args.budgets, 'protocol': protocol, 'source_sha256': current,
        'data_path': repo_relative(data_path, root=ROOT), 'data_sha256': file_hash(data_path),
        'representations': ['tfidf', 'minilm'], 'policy': 'random', 'numeric_threads': 1,
        'force_fresh': args.force_fresh, 'timing_mode': args.timing_mode,
        'development_evaluation': True, 'new_initial_rules': False,
        'C_policy': 'Paid Direct-only TF-IDF CV, common to all six LR fits; unchanged from original experiments.'}
    if (output / 'config.json').exists():
        require(args.resume, 'Resume configuration/source changed')
        compatible_resume(read(output / 'config.json'), config)
    else:
        require(not output.exists() or not any(output.iterdir()), 'Use a fresh output or --resume')
        output.mkdir(parents=True, exist_ok=True)
        save_json(output / 'config.json', config)
    save_json(output / 'status.json', {'status': 'running'})
    save_json(output / 'environment.json', environment_record())
    evidence = Evidence()
    evidence.check(data_path, config['data_sha256'])
    data, info = load_data(data_path)
    features = feature_frame(data)
    train_index, test_index = grouped_split(features, split)
    train, test = (features.iloc[i].reset_index(drop=True) for i in (train_index, test_index))
    require(not set(train.text) & set(test.text), 'Text group leakage')
    train_truth = dict(zip(data.iloc[train_index].id, data.iloc[train_index].label))
    # Curator retains holdout labels; no fit/selection function receives this array.
    holdout_truth = data.iloc[test_index].label.to_numpy(copy=True)
    save_json(output / 'split.json', {'split_seed': split, 'train_ids': train.id.tolist(),
        'test_ids': test.id.tolist(), 'train_rows': len(train), 'test_rows': len(test),
        'cleaned_id_text_sha256': info['cleaned_id_text_sha256'], 'labels_used_for_splitting': False})
    del data, features
    common = {'dataset': dataset, 'split_seed': split, 'policy': 'random', 'timing_mode': args.timing_mode}
    setup = Timings({**common, 'seed': None, 'budget': 0, 'timing_origin': 'new_shared_setup'})
    settings = protocol['features']
    with setup.measure('tfidf_fit_transform', representation='tfidf'):
        vectorizer = TfidfVectorizer(ngram_range=tuple(settings['tfidf_ngrams']), lowercase=False,
            min_df=settings['tfidf_min_df'], max_features=settings['tfidf_max_features'], sublinear_tf=settings['tfidf_sublinear_tf'])
        sparse = [vectorizer.fit_transform(train.text), vectorizer.transform(test.text)]
    with setup.measure('cached_vector_reindex', representation='minilm'):
        dense = vectors(dataset, data_path, train, test, evidence)
    matrices = {'tfidf': sparse, 'minilm': dense}
    groups = np.array([hashlib.sha256(t.encode()).hexdigest() for t in train.text])
    legacy = historical_source(dataset, split)
    provenance = check_legacy(legacy, dataset, split, manifest, train, test, evidence) if legacy else None
    save_json(output / 'historical_compatibility.json', provenance)
    # Verify upstream manifest hashes before loading historical cached supervision.
    if legacy:
        _, snbase = historical_prediction(dataset, split, None, 0, 'snorkel', 'original')
        evidence.manifest(snbase)
    baseline_dir = output / 'baseline'
    baseline_dir.mkdir(exist_ok=True)
    restored = unseal(baseline_dir)
    if restored:
        pending, timing_rows = restored
        original_matrix, original_weak = load_cache(baseline_dir / 'train_baseline_labels.npz', train.id.tolist())
    else:
        original = v2.build_rules(dataset)
        with setup.measure('original_lf_apply', representation='snorkel'):
            original_matrix = v2.apply_rules(original, train)
            original_test = v2.apply_rules(original, test)
        expected = None
        if legacy:
            old_matrix, expected = load_cache(legacy / 'train_baseline_labels.npz', train.id.tolist(), evidence)
            require(np.array_equal(old_matrix, original_matrix), 'Original LF matrix changed')
        original_weak, original_prediction = fit_snorkel(original_matrix, original_test, setup, expected)
        np.savez_compressed(baseline_dir / 'train_baseline_labels.npz', ids=train.id.to_numpy(dtype=str), lf_matrix=original_matrix, weak_labels=original_weak)
        meta = {**common, 'seed': None, 'budget': 0, 'query_count': 0, 'paid_ids_sha256': list_hash([]),
            'timing_origin': 'new_shared_setup', 'repair_status': None}
        hist = historical_prediction(dataset, split, None, 0, 'snorkel', 'original') if legacy else None
        pending = [save_prediction(baseline_dir, 'snorkel', 'original', test.id.tolist(), original_prediction, meta, hist, evidence)]
        timing_rows = setup.rows
        seal(baseline_dir, pending, timing_rows)
    for seed in args.seeds:
        seed_dir = output / f'seed_{seed}'
        seed_dir.mkdir(exist_ok=True)
        order = train.iloc[random_order(train, seed)[:max(args.budgets)]].id.tolist()
        save_json(seed_dir / 'query_order.json', {'ids': order, 'policy': 'uniform random without replacement'})
        is_historical = legacy is not None and seed in (1, 2, 3) and not args.force_fresh
        oracle = None if is_historical else resume_oracle(train_truth, seed_dir / 'query_ledger.jsonl', seed, order)
        if is_historical:
            evidence.check(legacy / f'seed_{seed}/query_ledger.jsonl')
        for budget in args.budgets:
            folder = seed_dir / f'budget_{budget}'
            folder.mkdir(exist_ok=True)
            restored = unseal(folder)
            if restored:
                rows, times = restored
                pending.extend(rows); timing_rows.extend(times)
                continue
            ids = order[:budget]
            origin = 'historical_replay' if is_historical else 'new'
            cell = {**common, 'seed': seed, 'budget': budget, 'timing_origin': origin}
            timer = Timings(cell)
            if is_historical:
                src = legacy / f'seed_{seed}/budget_{budget}'
                paid = read_paid_prefix(legacy / f'seed_{seed}/query_ledger.jsonl', budget, train.id.tolist(), expected_order=ids)
                require(evidence.json(src / 'paid_prefix.json')['entries'] == paid, 'Paid prefix changed')
                selection = evidence.json(src / 'C_selection.json')
                require(selection['paid_ids'] == ids and selection['paid_count'] == budget and selection['new_label_queries'] == 0, 'Invalid historical C selection')
                diag = evidence.json(src / 'repair.json')['repair']
                require(diag['queried_ids'] == ids and diag['query_count'] == budget, 'Historical repair used other labels')
                artifact = src / 'repair_execution/effective_rules.pkl'
                evidence.check(artifact)
                with artifact.open('rb') as f:
                    repaired_rules = pickle.load(f)
                require(tree_fingerprint(repaired_rules)['sha256'] == diag['effective_tree_sha256'], 'Changed repaired trees')
                cached_matrix, expected = load_cache(src / 'train_repaired_labels.npz', train.id.tolist(), evidence)
                save_json(folder / 'historical_source.json', {'source': repo_relative(src, root=ROOT), 'query_ledger': repo_relative(legacy / f'seed_{seed}/query_ledger.jsonl', root=ROOT)})
            else:
                with timer.measure('selection_random_and_query_receipt'):
                    oracle.query(ids, purpose='A2_shared_CV_repair_and_all_classifiers', checkpoint=budget)
                paid = read_paid_prefix(seed_dir / 'query_ledger.jsonl', budget, train.id.tolist(), expected_order=ids)
                with timer.measure('paid_cv', representation='tfidf'):
                    selection = select_c_from_paid_gold(sparse[0], groups, paid, seed=seed,
                        candidates=protocol['downstream']['C_candidates'], fallback_c=1000)
                queried = train.iloc[[r['position'] for r in paid]].copy().reset_index(drop=True)
                queried['label'] = [r['label'] for r in paid]
                repair_dir = folder / 'repair_execution'
                if (repair_dir / 'diagnostics.json').exists():
                    diag = read(repair_dir / 'diagnostics.json')
                    require(diag['queried_ids'] == ids and diag['parameters'] == {k: protocol['repair'][k] for k in ('lf_acc_thresh', 'instance_acc_thresh', 'min_non_abstain_thresh', 'instance_acc_on_valid', 'use_non_abstain')}, 'Partial repair configuration changed')
                    with (repair_dir / 'effective_rules.pkl').open('rb') as f:
                        repaired_rules = pickle.load(f)
                    require(tree_fingerprint(repaired_rules)['sha256'] == diag['effective_tree_sha256'], 'Partial repair tree changed')
                    timer.rows.append({**cell, 'stage': 'repair', 'seconds': diag['total_seconds'], 'clock': 'wall', 'resumed': True, 'host': platform.node(), 'numeric_threads': 1})
                else:
                    if repair_dir.exists() and any(repair_dir.iterdir()):
                        repair_dir = folder / f'repair_attempt_{time.time_ns()}'
                    with timer.measure('repair'):
                        repaired_rules, diag = v2.repair_in_worker(dataset, queried, seed=seed, output=repair_dir,
                            solver_profile='author', solver_seconds=600, startup_seconds=60, repair_seconds=600,
                            parameters={k: protocol['repair'][k] for k in ('lf_acc_thresh', 'instance_acc_thresh', 'min_non_abstain_thresh', 'instance_acc_on_valid', 'use_non_abstain')})
                expected = None
            save_json(folder / 'paid_prefix.json', {'query_count': budget, 'entries': paid})
            save_json(folder / 'C_selection.json', selection)
            save_json(folder / 'repair.json', {'repair': diag})
            with timer.measure('repaired_lf_apply', representation='snorkel'):
                repaired_matrix = v2.apply_rules(repaired_rules, train)
                repaired_test = v2.apply_rules(repaired_rules, test)
                if is_historical:
                    require(np.array_equal(cached_matrix, repaired_matrix), 'Historical repaired LF matrix changed')
            repaired_weak, snorkel_prediction = fit_snorkel(repaired_matrix, repaired_test, timer, expected)
            np.savez_compressed(folder / 'train_repaired_labels.npz', ids=train.id.to_numpy(dtype=str), lf_matrix=repaired_matrix, weak_labels=repaired_weak)
            c_value = selection['selected_C']
            require(c_value in (100, 1000, 10000), 'Unexpected C')
            meta = {**cell, 'query_count': budget, 'paid_ids_sha256': list_hash(ids), 'C': c_value, 'repair_status': diag['status']}
            hist = historical_prediction(dataset, split, seed, budget, 'snorkel', 'repaired') if is_historical else None
            rows = [save_prediction(folder, 'snorkel', 'repaired', test.id.tolist(), snorkel_prediction, meta, hist, evidence)]
            gold = {r['position']: r['label'] for r in paid}
            for rep, (x_train, x_test) in matrices.items():
                for method in METHODS:
                    with timer.measure('classifier_fit_and_train_test_predict', representation=rep, method=method):
                        pred, detail = v2.train_predict_balanced(x_train, x_test,
                            repaired_weak if method == 'Repair+Gold' else original_weak, gold, method, c_value)
                    require(detail['n_gold'] == budget and detail['additional_training_queries'] == 0, 'Training budget changed')
                    save_json(folder / f'{rep}_{method.replace("+", "_")}_training.json', detail)
                    hist = historical_prediction(dataset, split, seed, budget, rep, method) if is_historical else None
                    rows.append(save_prediction(folder, rep, method, test.id.tolist(), pred, meta, hist, evidence))
            seal(folder, rows, timer.rows)
            pending.extend(rows); timing_rows.extend(timer.rows)
            print(f'A2 {dataset} split={split} seed={seed} B={budget}: {origin}, repair={diag["status"]}', flush=True)
    expected_count = 1 + 7*len(args.seeds)*len(args.budgets)
    require(len(pending) == expected_count, 'Incomplete A2 grid')
    require(sources() == current, 'Implementation changed during experiment')
    for path, digest in evidence.hashes.items():
        require(file_hash(repo_path(path, root=ROOT)) == digest, f'Historical evidence changed: {path}')
    save_json(output / 'predictions_manifest.json', pending)
    save_json(output / 'input_fingerprints.json', evidence.hashes)
    save_json(output / 'evaluation_boundary.json', {'all_requested_fits_saved': True, 'models': len(pending),
        'test_used_for_selection': False, 'truth_used_only_by_curator_scoring': True})
    rows = []
    for row in pending:
        path = repo_path(row['prediction_file'], root=ROOT)
        require(file_hash(path) == row['prediction_sha256'], 'Prediction file changed')
        frame = pd.read_csv(path, dtype={'id': str})
        require(frame.id.tolist() == test.id.tolist(), 'Prediction test IDs differ')
        rows.append({**row, **binary_metrics(holdout_truth, frame.prediction.to_numpy())})
    save_json(output / 'results.json', rows)
    pd.DataFrame(rows).to_csv(output / 'results.csv', index=False)
    save_json(output / 'timings.json', timing_rows)
    pd.DataFrame(timing_rows).to_csv(output / 'timings.csv', index=False)
    paired, summary = summarize(rows)
    pd.DataFrame(paired).to_csv(output / 'paired_changes.csv', index=False)
    pd.DataFrame(summary).to_csv(output / 'summary_by_budget.csv', index=False)
    save_json(output / 'verification.json', {'status': 'passed', 'cells': len(paired), 'models': len(rows),
        'historical_prediction_parities': sum(r.get('parity', False) for r in rows),
        'scored_after_all_fits': True, 'prediction_id_and_sha_checks': len(rows), 'input_sha_checks': len(evidence.hashes)})
    save_json(output / 'status.json', {'status': 'completed', 'cells': len(paired), 'models': len(rows)})
    return rows


def summarize(rows):
    original = next(r for r in rows if r['method'] == 'original')
    cells = sorted({(r['seed'], r['budget']) for r in rows if r['budget']})
    indexed = {(r['seed'], r['budget'], r['representation'], r['method']): r for r in rows}
    require(len(indexed) == len(rows), 'Duplicate score key')
    paired = []
    for seed, budget in cells:
        sn = indexed[(seed, budget, 'snorkel', 'repaired')]
        p = {k: sn[k] for k in ('dataset', 'split_seed', 'policy', 'seed', 'budget')}
        p.update(snorkel_original_macro_f1=original['macro_f1'], snorkel_repaired_macro_f1=sn['macro_f1'],
            snorkel_delta_macro_f1=sn['macro_f1']-original['macro_f1'])
        for rep in ('tfidf', 'minilm'):
            local = {m: indexed[(seed, budget, rep, m)] for m in METHODS}
            require(all(r['paid_ids_sha256'] == sn['paid_ids_sha256'] and r['query_count'] == budget
                and r['C'] == sn['C'] for r in local.values()), 'Unpaired methods')
            for label, method in (('direct', 'Direct'), ('original', 'Weak+Gold'), ('repaired', 'Repair+Gold')):
                p[f'{rep}_{label}_macro_f1'] = local[method]['macro_f1']
                p[f'{rep}_{label}_recall_class_1'] = local[method]['recall_class_1']
            p[f'{rep}_delta_macro_f1'] = local['Repair+Gold']['macro_f1']-local['Weak+Gold']['macro_f1']
            p[f'{rep}_repair_minus_direct_macro_f1'] = local['Repair+Gold']['macro_f1']-local['Direct']['macro_f1']
            p[f'snorkel_minus_{rep}_direct_macro_f1'] = sn['macro_f1']-local['Direct']['macro_f1']
        paired.append(p)
    summary = []
    for budget in sorted({p['budget'] for p in paired}):
        group = [p for p in paired if p['budget'] == budget]
        item = {k: group[0][k] for k in ('dataset', 'split_seed', 'policy', 'budget')}
        item['query_seeds'] = len(group)
        for key in group[0].keys() - {'dataset', 'split_seed', 'policy', 'budget', 'seed'}:
            values = [p[key] for p in group]
            item[key+'_mean'] = statistics.mean(values)
            item[key+'_sd'] = statistics.stdev(values) if len(values)>1 else None
            if 'delta' in key or 'minus' in key:
                item[key+'_positive'] = sum(v>1e-12 for v in values)
                item[key+'_negative'] = sum(v< -1e-12 for v in values)
        summary.append(item)
    return paired, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=['sms', 'agnews', 'imdb'])
    parser.add_argument('--split-seed', required=True, type=int, choices=SPLITS)
    parser.add_argument('--seeds', nargs='+', type=int, default=[1,2,3,4,5])
    parser.add_argument('--budgets', nargs='+', type=int, default=BUDGETS)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--force-fresh', action='store_true', help='Re-query and repair a fresh matched run instead of replaying historical supervision; useful for serial cost measurements.')
    parser.add_argument('--timing-mode', choices=['nonexclusive', 'serial_benchmark'], default='nonexclusive', help='Declaration of scheduling conditions; does not enforce machine exclusivity.')
    args = parser.parse_args(argv)
    require(args.seeds == sorted(set(args.seeds)) and set(args.seeds)<=set(range(1,6)), 'Seeds must be ordered unique subset of 1..5')
    require(args.budgets == sorted(set(args.budgets)) and set(args.budgets)<=set(BUDGETS), 'Unsupported budget grid')
    import torch
    torch.set_num_threads(1)
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[key] = '1'
    with threadpool_limits(limits=1):
        return run(args)


if __name__ == '__main__':
    main()
