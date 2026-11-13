"""Replay the frozen IMDb A2 supervision through the established factorial arms.

Only queried training labels are exposed to fitting. Historical source snapshots
are provenance, while all new operational paths are relative to this repository.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from project import run_repair_mechanism as mechanism
from project import run_repair_sensitivity as common
from project.classifier_stability import read_paid_prefix, validate_saved_query_prefix
from project.portable_paths import project_paths, repo_path, repo_relative, artifact_path, verify_source_fingerprints
from project.replay_class_balanced import cache_labels
from project.run_budget_v2 import load_protocol as base_protocol, validate_data_manifest
from project.run_experiments import clean_text, grouped_split, environment_record, save_json
from project.summarize_budget_v2 import require
from project.verify_robustness_extension import metrics as independent_metrics

ROOT = Path(__file__).resolve().parents[1]
PATHS = project_paths(ROOT)
PROTOCOL = Path(__file__).with_name('imdb_mechanism_protocol.json')
VERSION = '2026-11-10-imdb-mechanism-v1'
METRICS = ('macro_f1', 'recall_class_0', 'recall_class_1', 'global_accuracy', 'coverage')


def protocol():
    value = common.read_json(PROTOCOL)
    for key, expected in {'protocol_version': VERSION, 'datasets': ['imdb'],
        'split_seed': 20261012, 'seeds': [1, 2, 3, 4, 5], 'budgets': [20, 50, 100, 150],
        'arms': list(mechanism.ARMS), 'weightings': list(mechanism.WEIGHTINGS),
        'model_rows': 160, 'factorial_rows': 40, 'endpoint_parities': 40}.items():
        require(value.get(key) == expected, f'Unexpected IMDb mechanism protocol: {key}')
    return value


def prepare(source, data, spec):
    """Reusable A2 cache preparation: text, weak labels, and paid labels only.

    This validates sealed artifacts without invoking an evaluator that exposes
    all training truth. The input map contains portable repository-relative keys.
    """
    source, data = PATHS.resolve(source, must_exist=True), PATHS.resolve(data, must_exist=True)
    inputs = {}

    def record(path):
        path = PATHS.resolve(path, must_exist=True)
        inputs[PATHS.serialize(path)] = common.sha(path)
        return path

    def read(path):
        return common.read_json(record(path))

    config, split = read(source / 'config.json'), read(source / 'split.json')
    require(read(source / 'status.json')['status'] == 'completed', 'Incomplete A2 source')
    require(config['dataset'] == 'imdb' and config['split_seed'] == spec['split_seed'], 'Wrong A2 task/split')
    require(config['seeds'] == spec['seeds'] and config['budgets'] == spec['budgets'], 'Wrong A2 grid')
    require(config['protocol'] == base_protocol('imdb'), 'Changed IMDb base protocol')
    require(common.sha(data) == config['data_sha256'], 'Data differs from frozen A2')
    record(data)
    record(validate_data_manifest(data, 'imdb')['path'])
    for marker in source.rglob('complete.json'):
        sealed = read(marker)
        for rel, digest in sealed['files'].items():
            require(common.sha(record(marker.parent / rel)) == digest, 'Changed A2 sealed artifact')
    raw = pd.read_csv(data, usecols=['id', 'text'], dtype=str)
    raw['text'] = raw.text.map(clean_text)
    raw = raw.loc[raw.text.notna()].reset_index(drop=True)
    raw['cid'] = np.arange(len(raw))
    require(raw.id.is_unique, 'Duplicate corpus IDs')
    train_ix, test_ix = grouped_split(raw, spec['split_seed'])
    train, test = (raw.iloc[ix].reset_index(drop=True) for ix in (train_ix, test_ix))
    require(train.id.tolist() == split['train_ids'] and test.id.tolist() == split['test_ids'], 'Split differs')
    require(not (set(train.text) & set(test.text)), 'Train/test text leakage')
    original, shape = cache_labels(record(source / 'baseline/train_baseline_labels.npz'),
                                   train.id.tolist(), with_ids=True)
    references = {}
    for row in read(source / 'predictions_manifest.json'):
        if row['representation'] != 'tfidf':
            continue
        path = record(row['prediction_file'])
        require(common.sha(path) == row['prediction_sha256'], 'Changed A2 reference predictions')
        common.prediction_values(path, test.id.tolist())
        key = (row['seed'], row['budget'], row['method'])
        require(key not in references, 'Duplicate A2 reference')
        references[key] = path
    cells = {}
    for seed in spec['seeds']:
        seed_dir = source / f'seed_{seed}'
        order = read(seed_dir / 'query_order.json')['ids']
        validate_saved_query_prefix(order, train.id.tolist(), max(spec['budgets']), seed)
        for budget in spec['budgets']:
            folder = seed_dir / f'budget_{budget}'
            historical = folder / 'historical_source.json'
            ledger = (PATHS.resolve(read(historical)['query_ledger'], must_exist=True)
                      if historical.exists() else seed_dir / 'query_ledger.jsonl')
            paid = read_paid_prefix(record(ledger), budget, train.id.tolist(), expected_order=order[:budget])
            require(read(folder / 'paid_prefix.json')['entries'] == paid, 'Paid receipt differs from ledger')
            selection = read(folder / 'C_selection.json')
            require(selection['paid_ids'] == order[:budget] and selection['paid_count'] == budget
                    and selection['new_label_queries'] == 0, 'Paid CV inputs differ')
            repaired, _ = cache_labels(record(folder / 'train_repaired_labels.npz'),
                                       train.id.tolist(), expected_shape=shape, with_ids=True)
            repair = read(folder / 'repair.json')['repair']
            require(repair['queried_ids'] == order[:budget] and repair['query_count'] == budget,
                    'Repair paid labels differ')
            cells[(seed, budget)] = {'paid': paid, 'repaired': repaired,
                'source_selected_C': selection['selected_C'], 'source_C_selection_status': selection['status'],
                'repair_status': repair['status']}
    return {'dataset': 'imdb', 'source': source, 'data_path': data, 'config': config, 'split': split,
            'train': train, 'test': test, 'original': original, 'cells': cells,
            'reference': references, 'input_sha256': inputs}


def summary_tables(rows, spec):
    contrasts = mechanism.factorial(rows, spec)  # Also validates the full grid.
    methods, paired = [], []
    for budget in spec['budgets']:
        for weighting in spec['weightings']:
            for arm in spec['arms']:
                group = [r for r in rows if (r['budget'], r['weighting'], r['arm']) == (budget, weighting, arm)]
                require(sorted(r['seed'] for r in group) == spec['seeds'], 'Missing/repeated summary seed')
                out = {'dataset': 'imdb', 'split_seed': spec['split_seed'], 'budget': budget,
                       'weighting': weighting, 'arm': arm, 'query_seeds': len(group)}
                for name in METRICS:
                    values = [r[name] for r in group]
                    out.update({name + '_mean': statistics.mean(values), name + '_sd': statistics.stdev(values)})
                methods.append(out)
            group = [r for r in contrasts if (r['budget'], r['weighting']) == (budget, weighting)]
            for name in ('total', 'old_without_new', 'new_without_old', 'old_with_new', 'new_with_old', 'interaction'):
                values = [r[name] for r in group]
                paired.append({'dataset': 'imdb', 'split_seed': spec['split_seed'], 'budget': budget,
                    'weighting': weighting, 'contrast': name, 'query_seeds': len(values),
                    'mean': statistics.mean(values), 'sd': statistics.stdev(values),
                    'positive': sum(v > 1e-12 for v in values), 'negative': sum(v < -1e-12 for v in values),
                    'zero': sum(abs(v) <= 1e-12 for v in values)})
    return contrasts, methods, paired


def verify_outputs(output, item, spec):
    """Rebuild arms/targets, verify per-row weights, metrics and A2 endpoint parity."""
    config = common.read_json(output / 'config.json')
    PATHS.verify_fingerprints(config['input_sha256'])
    verify_source_fingerprints(config['source_sha256'], root=ROOT)
    rows = common.read_json(output / 'results.json')
    mechanism.factorial(rows, spec)
    truth = common.read_test_truth(item['data_path'], item['test'].id.tolist())
    parity, metric_count = [], 0
    for row in rows:
        path = artifact_path(row['prediction_file'], output)
        require(common.sha(path) == row['prediction_sha256'], 'Changed mechanism prediction')
        predicted = common.prediction_values(path, item['test'].id.tolist())
        scored = independent_metrics(truth, predicted)
        for name in METRICS:
            require(abs(row[name] - scored[name]) < 1e-12, f'Independent metric differs: {name}')
            metric_count += 1
        cell = item['cells'][(row['seed'], row['budget'])]
        gold = {r['position']: r['label'] for r in cell['paid']}
        arms, support = mechanism.construct_arms(item['original'], cell['repaired'])
        positions, targets, weights, is_gold = [], [], [], []
        weak = arms[row['arm']]
        for p in sorted(gold):
            positions.append(p); targets.append(gold[p]); is_gold.append(True)
        for p in np.flatnonzero(weak != -1):
            if p not in gold:
                positions.append(int(p)); targets.append(int(weak[p])); is_gold.append(False)
        positions, targets, is_gold = np.asarray(positions), np.asarray(targets), np.asarray(is_gold)
        weights = np.zeros(len(positions))
        present = [mask for mask in (is_gold, ~is_gold) if mask.any()]
        for mask in present:
            mass = 1 / len(present)
            if row['weighting'] == 'uniform_weak' and not np.any(is_gold[mask]):
                weights[mask] = mass / mask.sum()
            else:
                classes = np.unique(targets[mask])
                for cls in classes:
                    selected = mask & (targets == cls)
                    weights[selected] = mass / len(classes) / selected.sum()
        target_file = artifact_path(row['targets_file'], output)
        require(common.sha(target_file) == row['targets_sha256'], 'Changed targets')
        with np.load(target_file, allow_pickle=False) as saved:
            for name, expected in [('positions', positions), ('targets', targets), ('is_gold', is_gold),
                ('is_weak', ~is_gold), ('original_support', support[positions]),
                ('is_old_weak', ~is_gold & support[positions]), ('is_new_weak', ~is_gold & ~support[positions])]:
                require(np.array_equal(saved[name], expected), f'Independent target mismatch: {name}')
            require(np.array_equal(saved['ids'], item['train'].id.to_numpy(dtype=str)[positions]), 'Target IDs differ')
            require(np.allclose(saved['weights'], weights, rtol=0, atol=1e-15), 'Independent weights differ')
        require(row['n_gold'] == len(gold) == row['budget'] and row['C'] == cell['source_selected_C'],
                'Budget/C differs from frozen source')
        if row['weighting'] == 'class_balanced' and row['arm'] in ('original', 'full'):
            method = 'Weak+Gold' if row['arm'] == 'original' else 'Repair+Gold'
            reference = item['reference'][(row['seed'], row['budget'], method)]
            require(np.array_equal(predicted, common.prediction_values(reference, item['test'].id.tolist())),
                    'A2 endpoint parity mismatch')
            parity.append({k: row[k] for k in ('seed', 'budget', 'arm')})
    require(len(parity) == spec['endpoint_parities'], 'Incomplete A2 parity checks')
    for name, values in zip(('factorial', 'method_summary', 'contrast_summary'), summary_tables(rows, spec)):
        actual = pd.read_csv(output / f'{name}.csv')
        expected = pd.DataFrame(values)
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False, check_exact=False, atol=1e-12, rtol=0)
    audit = {'status': 'passed', 'models': len(rows), 'independent_metric_checks': metric_count,
             'independent_training_target_checks': len(rows), 'endpoint_parities': len(parity),
             'endpoint_checks': parity, 'per_seed_results_retained': True,
             'new_label_queries': 0, 'input_and_source_hashes_verified': True}
    save_json(output / 'verification.json', audit)
    return audit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='outputs/robustness_extension_20261110/imdb_20261012')
    parser.add_argument('--data', default='data/imdb.csv')
    parser.add_argument('--output', default='outputs/imdb_mechanism_completion_20261110')
    parser.add_argument('--report', default='reports/imdb_mechanism_completion_20261110')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args(argv)
    spec = protocol()
    item = prepare(args.source, args.data, spec)
    output, report = PATHS.resolve(args.output), PATHS.resolve(args.report)
    if args.verify_only:
        return verify_outputs(output, item, spec)
    require(not output.exists() or not any(output.iterdir()), 'Use a new/empty output directory')
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    sources = ['project/run_imdb_mechanism.py', 'project/imdb_mechanism_protocol.json',
        'project/run_repair_mechanism.py', 'project/run_repair_sensitivity.py',
        'project/classifier_stability.py', 'project/replay_class_balanced.py',
        'project/run_experiments.py', 'project/run_budget_v2.py', 'project/budget_protocol_imdb.json',
        'project/portable_paths.py', 'project/verify_robustness_extension.py']
    save_json(output / 'config.json', {'protocol': spec, 'source': PATHS.serialize(item['source']),
        'data': PATHS.serialize(item['data_path']), 'input_sha256': item['input_sha256'],
        'source_sha256': {p: common.sha(ROOT / p) for p in sources}, 'environment': environment_record(),
        'new_label_queries': 0, 'new_rule_repairs': 0, 'new_label_model_fits': 0,
        'new_C_selection': 0, 'cpu_threads': 1})
    save_json(output / 'protocol_snapshot.json', spec)
    save_json(output / 'status.json', {'status': 'running', 'started_utc': common.utc()})
    try:
        with threadpool_limits(limits=1):
            pending = mechanism.fit_all({'imdb': item}, spec, output)
        rows = common.evaluate(pending, {'imdb': item}, spec, output)
        # Obtain both class recalls independently; the legacy public metric only saves class 1.
        truth = common.read_test_truth(item['data_path'], item['test'].id.tolist())
        for row in rows:
            row.update(independent_metrics(truth, common.prediction_values(artifact_path(row['prediction_file'], output), item['test'].id.tolist())))
        save_json(output / 'results.json', rows)
        common.write_csv(output / 'results.csv', rows)
        for name, values in zip(('factorial', 'method_summary', 'contrast_summary'), summary_tables(rows, spec)):
            common.write_csv(output / f'{name}.csv', values)
        audit = verify_outputs(output, item, spec)
        report.mkdir(parents=True, exist_ok=True)
        for name in ('results', 'factorial', 'method_summary', 'contrast_summary'):
            (report / f'{name}.csv').write_bytes((output / f'{name}.csv').read_bytes())
        save_json(report / 'verification.json', audit)
        save_json(report / 'protocol_snapshot.json', spec)
        save_json(output / 'status.json', {'status': 'completed', 'models': len(rows),
            'factorial_blocks': spec['factorial_rows'], 'elapsed_seconds': time.perf_counter() - started,
            'completed_utc': common.utc(), 'new_label_queries': 0})
        print(json.dumps(audit), flush=True)
        return audit
    except BaseException as exc:
        save_json(output / 'status.json', {'status': 'failed', 'error': f'{type(exc).__name__}: {exc}',
                                          'elapsed_seconds': time.perf_counter() - started})
        raise


if __name__ == '__main__':
    main()
