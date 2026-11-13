"""Five-seed IMDb fixed-C replay of sealed A2 supervision and representations.

No queries, repairs, encoding or C selection are performed. All predictions must
be saved and selected-C parity verified before test labels are read for scoring.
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

from project import run_imdb_mechanism as cache
from project import run_parameter_extension as a3
from project import run_full_gold_reference as full
from project.classifier_stability import source_targets
from project.portable_paths import repo_path, repo_relative, artifact_path, verify_source_fingerprints
from project.verify_parameter_extension import manual_metrics

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = Path(__file__).with_name('imdb_parameter_completion_protocol.json')
common, require, save_json = a3.old, a3.require, a3.save_json


def protocol():
    spec = common.read_json(PROTOCOL)
    expected = {'version': '2026-11-10-imdb-parameter-v1', 'split_seed': 20261012,
        'seeds': [1, 2, 3, 4, 5], 'budgets': [20, 50, 100, 150],
        'C_values': [100, 1000, 10000], 'tracks': [['imdb', 'tfidf'], ['imdb', 'minilm']],
        'model_rows': 366, 'selected_C_parities': 122}
    for key, value in expected.items():
        require(spec.get(key) == value, f'Unexpected IMDb parameter protocol: {key}')
    return spec


def prepare(spec):
    a3.verify_hashes(spec['pinned_artifacts'])
    item = cache.prepare(spec['source'], spec['data'], spec)
    item['input_sha256'].update(spec['pinned_artifacts'])
    item['historical_source_sha256'] = item['config']['source_sha256']
    references = {}
    for row in common.read_json(item['source'] / 'predictions_manifest.json'):
        if row['representation'] not in ('tfidf', 'minilm'):
            continue
        key = (row['representation'], row['seed'], row['budget'], row['method'])
        require(key not in references, 'Duplicate A2 reference')
        path = repo_path(row['prediction_file'])
        require(common.sha(path) == row['prediction_sha256'], 'Changed A2 reference')
        common.prediction_values(path, item['test'].id.tolist())
        paid = [] if row['budget'] == 0 else item['cells'][(row['seed'], row['budget'])]['paid']
        require(row['paid_ids_sha256'] == a3.list_hash([p['id'] for p in paid])
                and row['query_count'] == row['budget'], 'Reference paid labels differ')
        item['input_sha256'][repo_relative(path)] = row['prediction_sha256']
        references[key] = path
    require(len(references) == spec['selected_C_parities'] - 2, 'Missing A2 paid references')
    zero_root = repo_path(spec['zero_query_reference'])
    zero_config = common.read_json(zero_root / 'config.json')
    require(common.read_json(zero_root / 'status.json')['status'] == 'completed'
            and all(zero_config[k] == 0 for k in ('new_label_queries', 'rule_refits', 'label_model_refits')),
            'Invalid historical zero-query reference')
    a3.verify_hashes(zero_config['input_sha256'])
    item['input_sha256'].update(cache.PATHS.normalize_fingerprints(zero_config['input_sha256']))
    zero_source = repo_path(zero_config['source_paths']['imdb'])
    zero_split = common.read_json(zero_source / 'split.json')
    require(zero_split['train_ids'] == item['train'].id.tolist()
            and zero_split['test_ids'] == item['test'].id.tolist()
            and repo_path(zero_config['data_paths']['imdb']) == item['data_path'], 'Zero-query source differs')
    zero_weak, _ = cache.cache_labels(zero_source / 'train_baseline_labels.npz',
                                     item['train'].id.tolist(), with_ids=True)
    require(np.array_equal(zero_weak, item['original']), 'Zero-query weak supervision differs')
    for row in common.read_json(zero_root / 'predictions_manifest.json'):
        if row['method'] != 'Weak':
            continue
        require(row['dataset'] == 'imdb' and row['seed'] is None and row['budget'] == 0
                and row['query_count'] == 0 and row['paid_ids_sha256'] == a3.list_hash([]),
                'Invalid zero-query model')
        key = (row['representation'], None, 0, 'Weak')
        require(key not in references and key[0] in ('tfidf', 'minilm'), 'Duplicate zero-query reference')
        path = artifact_path(row['prediction_file'], zero_root)
        require(common.sha(path) == row['prediction_sha256'], 'Changed zero-query prediction')
        common.prediction_values(path, item['test'].id.tolist())
        item['input_sha256'][repo_relative(path)] = row['prediction_sha256']
        references[key] = path
    require(len(references) == spec['selected_C_parities'], 'Missing zero-query references')
    item['reference'] = references
    for cell in item['cells'].values():
        cell['C'] = cell['source_selected_C']
    return item


def matrices(item, name, spec):
    if name == 'tfidf':
        return full.fixed_tfidf(item['train'], item['test'], item['config']['protocol']['features'])[0]
    evidence = full.Evidence(cache.PATHS)
    frame = pd.concat([item['train'], item['test']], ignore_index=True)
    ids, vectors = full.load_vectors(repo_path(spec['vectors']), item['data_path'], frame, evidence)
    item['input_sha256'].update(evidence.hashes)
    # The cached encoder split file is historical; exact IDs/texts and bytes are
    # checked by the loader, then vectors are aligned to the current frozen split.
    return [vectors[ids.get_indexer(item[part].id)] for part in ('train', 'test')]


def paid_and_weak(item, row):
    cell = item['cells'].get((row['seed'], row['budget']))
    paid = [] if cell is None else cell['paid']
    gold = {p['position']: p['label'] for p in paid}
    weak = cell['repaired'] if row['method'] == 'Repair+Gold' else item['original']
    return paid, gold, weak


def save_targets(item, pending):
    for row in pending:
        _, gold, weak = paid_and_weak(item, row)
        positions, targets, weights, _ = source_targets(weak, gold, row['method'], balance=True)
        path = repo_path(row['prediction_file']).with_name(row['method'].replace('+', '_') + '_targets.npz')
        is_gold = np.array([int(p) in gold for p in positions], dtype=bool)
        np.savez_compressed(path, positions=positions, targets=targets, weights=weights,
                            is_gold=is_gold, ids=item['train'].id.to_numpy(dtype=str)[positions])
        row.update(targets_file=repo_relative(path), targets_sha256=common.sha(path))


def independent_targets(weak, gold, method):
    """Reconstruct from source definitions, without calling the training helper."""
    require(method in ('Weak', *a3.METHODS), 'Unknown supervision method')
    require(method != 'Weak' or not gold, 'Weak must have no paid labels')
    positions = sorted(gold)
    targets = [gold[p] for p in positions]
    flags = [True] * len(positions)
    if method != 'Direct':
        for p, label in enumerate(weak):
            if label != -1 and p not in gold:
                positions.append(p); targets.append(int(label)); flags.append(False)
    positions = np.array(positions, dtype=int)
    targets = np.array(targets, dtype=int)
    flags = np.array(flags, dtype=bool)
    weights = np.zeros(len(positions))
    masks = [mask for mask in (flags, ~flags) if mask.any()]
    for mask in masks:
        classes = np.unique(targets[mask])
        for label in classes:
            local = mask & (targets == label)
            weights[local] = 1 / len(masks) / len(classes) / local.sum()
    return positions, targets, weights, flags


def verify(output, item, spec):
    config = common.read_json(output / 'config.json')
    require(config['protocol'] == spec, 'Protocol differs')
    a3.verify_hashes(config['input_sha256'])
    verify_source_fingerprints(config['source_sha256'])
    pending = common.read_json(output / 'predictions_manifest.json')
    rows = common.read_json(output / 'results.json')
    expected = a3.expected_grid(spec)
    by_key = {a3.row_key(row): row for row in rows}
    require(len(by_key) == len(rows) == len(pending) == len(expected) == spec['model_rows']
            and set(by_key) == expected, 'Incomplete or duplicate results')
    # This verifies every manifest prediction and selected-C parity before truth.
    parities = a3.verify_predictions(pending, {'imdb': item}, spec, output)
    truth = common.read_test_truth(item['data_path'], item['test'].id.tolist())
    recomputed = []
    for row in pending:
        scored = by_key[a3.row_key(row)]
        prediction = common.prediction_values(repo_path(row['prediction_file']), item['test'].id.tolist())
        computed = manual_metrics(truth, prediction)
        for key in a3.METRICS:
            require(abs(scored[key] - computed[key]) < 1e-12, f'Metric differs: {key}')
        recomputed.append({**row, **computed})
        paid, gold, weak = paid_and_weak(item, row)
        require(row['paid_ids_sha256'] == a3.list_hash([p['id'] for p in paid])
                and len(paid) == row['budget'] == row['n_gold'], 'Paid label mismatch')
        positions, targets, weights, flags = independent_targets(weak, gold, row['method'])
        path = repo_path(row['targets_file'])
        require(common.sha(path) == row['targets_sha256'], 'Changed targets')
        with np.load(path, allow_pickle=False) as saved:
            for name, value in [('positions', positions), ('targets', targets), ('is_gold', flags),
                                ('ids', item['train'].id.to_numpy(dtype=str)[positions])]:
                require(np.array_equal(saved[name], value), f'Training targets differ: {name}')
            require(np.allclose(saved['weights'], weights, rtol=0, atol=1e-15), 'Training weights differ')
        require(row['C'] in spec['C_values'] and row['new_label_queries'] == 0
                and row['additional_training_queries'] == 0, 'Unexpected training decisions')
    # Use manually recomputed scores, then check every persisted summary value.
    for name, values in zip(('paired_deltas', 'summary_by_C', 'C_sign_stability'), a3.summarize(recomputed, spec)):
        actual = pd.read_csv(output / f'{name}.csv')
        expected_frame = pd.DataFrame(values)
        for col in expected_frame:
            if col.endswith('_values_by_C'):
                expected_frame[col] = expected_frame[col].map(lambda v: json.dumps(v, ensure_ascii=False))
        require(set(actual.columns) == set(expected_frame.columns), 'Summary columns differ')
        expected_frame = expected_frame.loc[:, actual.columns]
        pd.testing.assert_frame_equal(actual, expected_frame, check_dtype=False, check_exact=False,
                                      atol=1e-12, rtol=0)
    # Independent arithmetic for the displayed five-seed means and paired SD.
    summary = pd.read_csv(output / 'summary_by_C.csv')
    for row in summary.to_dict('records'):
        group = [r for r in recomputed if (r['representation'], r['budget'], r['C']) ==
                 (row['representation'], row['budget'], row['C'])]
        require(row['query_seeds'] == 5, 'Expected five query seeds')
        for metric in a3.METRICS:
            by_seed = {seed: {r['method']: r[metric] for r in group if r['seed'] == seed}
                       for seed in spec['seeds']}
            for method in a3.METHODS:
                values = [r[metric] for r in group if r['method'] == method]
                require(len(values) == 5, 'Missing summary seed')
                require(abs(row[f'{method}_{metric}_mean'] - statistics.mean(values)) < 1e-12
                        and abs(row[f'{method}_{metric}_sd'] - statistics.stdev(values)) < 1e-12,
                        'Independent mean/SD differs')
            for label, left, right in [('repair_minus_weak', 'Repair+Gold', 'Weak+Gold'),
                                      ('repair_minus_direct', 'Repair+Gold', 'Direct'),
                                      ('weak_minus_direct', 'Weak+Gold', 'Direct')]:
                values = [v[left] - v[right] for v in by_seed.values()]
                field = f'{label}_{metric}'
                require(abs(row[field + '_mean'] - statistics.mean(values)) < 1e-12
                        and abs(row[field + '_sd'] - statistics.stdev(values)) < 1e-12,
                        'Independent paired mean/SD differs')
                require(row[field + '_positive'] == sum(v > 1e-12 for v in values)
                        and row[field + '_negative'] == sum(v < -1e-12 for v in values)
                        and row[field + '_tied'] == sum(abs(v) <= 1e-12 for v in values),
                        'Independent paired sign counts differ')
    audit = {'status': 'passed', 'models': len(rows), 'paid_models': 360, 'zero_query_models': 6,
        'selected_C_prediction_parities': len(parities), 'independent_metric_checks': 4 * len(rows),
        'independent_training_target_checks': len(rows), 'input_hash_checks': len(config['input_sha256']),
        'per_seed_results_retained': True, 'all_summary_groups_have_five_query_seeds': True,
        'new_label_queries': 0, 'new_rule_repairs': 0, 'new_label_model_fits': 0,
        'new_encodings': 0, 'new_C_selections': 0}
    save_json(output / 'verification.json', audit)
    return audit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='outputs/imdb_parameter_completion_20261110')
    parser.add_argument('--report', default='reports/imdb_parameter_completion_20261110')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args(argv)
    spec, output, report = protocol(), repo_path(args.output), repo_path(args.report)
    item = prepare(spec)
    if args.verify_only:
        return verify(output, item, spec)
    require(not output.exists() or not any(output.iterdir()), 'Use a new/empty output directory')
    require(not report.exists() or not any(report.iterdir()), 'Use a new/empty report directory')
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    save_json(output / 'status.json', {'status': 'running', 'started_utc': common.utc()})
    dependencies = [*a3.v2.SOURCE_FILES, 'project/run_imdb_parameter_completion.py',
        'project/imdb_parameter_completion_protocol.json', 'project/run_imdb_mechanism.py',
        'project/run_full_gold_reference.py', 'project/run_parameter_extension.py',
        'project/run_repair_sensitivity.py', 'project/verify_parameter_extension.py',
        'project/encode_minilm.py', 'project/budget_protocol_imdb.json',
        'project/summarize_budget_v2.py', 'project/summarize_snorkel_holdout.py']
    sources = {p: common.sha(ROOT / p) for p in sorted(set(dependencies))}
    try:
        save_json(output / 'protocol_snapshot.json', spec)
        pending, timings = [], []
        with threadpool_limits(limits=1):
            for _, rep in spec['tracks']:
                tick = time.perf_counter()
                features = matrices(item, rep, spec)
                timings.append({'representation': rep, 'seconds': time.perf_counter() - tick,
                                'stage': 'tfidf_fit_transform' if rep == 'tfidf' else 'frozen_vector_load_and_verify'})
                local = a3.fit_track(item, rep, features, spec, output)
                save_targets(item, local)
                pending.extend(local)
                save_json(output / 'partial_manifest.json', pending)
                del features
        save_json(output / 'predictions_manifest.json', pending)
        save_json(output / 'config.json', {'protocol': spec, 'source_sha256': sources,
            'historical_source_sha256': item['historical_source_sha256'],
            'input_sha256': item['input_sha256'], 'environment': a3.environment_record(),
            'numeric_threads': 1, 'new_label_queries': 0, 'new_rule_repairs': 0,
            'new_label_model_fits': 0, 'new_encodings': 0, 'new_C_selections': 0})
        rows = a3.evaluate(pending, {'imdb': item}, spec, output)
        save_json(output / 'results.json', rows)
        common.write_csv(output / 'results.csv', rows)
        for name, values in zip(('paired_deltas', 'summary_by_C', 'C_sign_stability'), a3.summarize(rows, spec)):
            common.write_csv(output / f'{name}.csv', values)
        common.write_csv(output / 'feature_timings.csv', timings)
        audit = verify(output, item, spec)
        report.mkdir(parents=True, exist_ok=True)
        for name in ('results.csv', 'paired_deltas.csv', 'summary_by_C.csv', 'C_sign_stability.csv',
                     'feature_timings.csv', 'verification.json', 'protocol_snapshot.json'):
            (report / name).write_bytes((output / name).read_bytes())
        save_json(output / 'status.json', {**audit, 'status': 'completed',
            'completed_utc': common.utc(), 'elapsed_seconds': time.perf_counter() - started})
        print(json.dumps(audit), flush=True)
        return audit
    except BaseException as exc:
        save_json(output / 'status.json', {'status': 'failed', 'error': f'{type(exc).__name__}: {exc}',
            'elapsed_seconds': time.perf_counter() - started})
        raise


if __name__ == '__main__':
    main()
