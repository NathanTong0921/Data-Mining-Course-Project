"""Independently recompute A3 saved-prediction scores and summary arithmetic."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
from project.portable_paths import project_paths, repo_path, repo_relative, artifact_path, verify_source_fingerprints
import statistics
import numpy as np
from project import run_parameter_extension as run


def manual_metrics(truth, predicted):
    require = run.require
    require(len(truth) > 0 and len(truth) == len(predicted), 'Unequal or empty predictions')
    f1, recall = [], []
    for label in (0, 1):
        tp = int(np.count_nonzero((truth == label) & (predicted == label)))
        fp = int(np.count_nonzero((truth != label) & (predicted == label)))
        fn = int(np.count_nonzero((truth == label) & (predicted != label)))
        f1.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.)
        recall.append(tp / (tp + fn) if tp + fn else 0.)
    return {'macro_f1': sum(f1) / 2, 'accuracy': float(np.mean(truth == predicted)),
            'recall_class_0': recall[0], 'recall_class_1': recall[1]}


def verify(root, report=None, *, write=True):
    root = repo_path(root)
    spec = run.old.read_json(root / 'protocol_snapshot.json')
    config = run.old.read_json(root / 'config.json')
    require = run.require
    require(run.old.read_json(root / 'status.json')['status'] == 'completed', 'Incomplete A3 run')
    require(config['protocol'] == spec, 'Protocol mismatch')
    run.verify_hashes(config['input_sha256'])
    verify_source_fingerprints(config['source_sha256'], root=run.ROOT)
    manifests = run.old.read_json(root / 'predictions_manifest.json')
    stored = run.old.read_json(root / 'results.json')
    expected = run.expected_grid(spec)
    require(len(stored) == len(manifests) == len(expected) == 228, 'Incomplete models')
    by_key = {run.row_key(r): r for r in stored}
    require(set(by_key) == expected and len(by_key) == len(stored), 'Duplicate/missing saved scores')
    refs, ids, truth = {}, {}, {}
    for dataset in ('sms', 'agnews', 'imdb'):
        paths = {k: repo_path(v, root=run.ROOT) for k, v in spec['sources'][dataset].items()}
        ids[dataset] = run.old.read_json(paths['budget'] / 'split.json')['test_ids']
        truth[dataset] = run.old.read_test_truth(paths['data'], ids[dataset])
        refs[dataset] = {(r['representation'], r['seed'], r['budget'], r['method']): artifact_path(r['prediction_file'], paths['representation'])
                         for r in run.old.read_json(paths['representation'] / 'predictions_manifest.json') if r['dataset'] == dataset}
    scores, parity_count = {}, 0
    for row in manifests:
        key = run.row_key(row)
        require(key in expected and key not in scores, 'Invalid manifest model')
        path = artifact_path(row['prediction_file'], root)
        require(run.old.sha(path) == row['prediction_sha256'], 'Changed prediction')
        values = run.old.prediction_values(path, ids[row['dataset']])
        computed = manual_metrics(truth[row['dataset']], values)
        for metric in run.METRICS:
            require(abs(computed[metric] - by_key[key][metric]) < 1e-12, f'Metric mismatch {key}: {metric}')
        require(row['C'] == by_key[key]['C'] and row['paid_ids_sha256'] == by_key[key]['paid_ids_sha256'],
                'Result/manifest condition differs')
        require(all(row[name] >= 0 for name in ('fit_seconds', 'test_predict_seconds', 'train_predict_seconds'))
                and row['classifier_seconds'] + 1e-9 >= row['fit_seconds'] + row['test_predict_seconds'] + row['train_predict_seconds'],
                'Invalid classifier timing')
        if row['C'] == row['source_selected_C']:
            ref_path = refs[row['dataset']][(row['representation'], row['seed'], row['budget'], row['method'])]
            require(np.array_equal(values, run.old.prediction_values(ref_path, ids[row['dataset']])), 'Reference mismatch')
            parity_count += 1
        scores[key] = computed
    require(set(scores) == expected and parity_count == 76, 'Missing comparisons')
    def csv_rows(name):
        with (root / name).open(encoding='utf-8-sig', newline='') as handle:
            return list(csv.DictReader(handle))
    pairs, summaries, stability = csv_rows('paired_deltas.csv'), csv_rows('summary_by_C.csv'), csv_rows('C_sign_stability.csv')
    require((len(pairs), len(summaries), len(stability)) == (72, 24, 24), 'Incomplete summary tables')
    contrasts = {'repair_minus_weak': ('Repair+Gold', 'Weak+Gold'),
                 'repair_minus_direct': ('Repair+Gold', 'Direct'), 'weak_minus_direct': ('Weak+Gold', 'Direct')}
    numeric = {}
    for row in pairs:
        key = (row['dataset'], row['representation'], int(row['C']), int(row['seed']), int(row['budget']))
        require(key not in numeric, 'Duplicate pair')
        values = {}
        for metric in run.METRICS:
            for method in run.METHODS:
                values[f'{method}_{metric}'] = scores[(*key, method)][metric]
            for name, (a, b) in contrasts.items():
                values[f'{name}_{metric}'] = scores[(*key, a)][metric] - scores[(*key, b)][metric]
        for field, expected_value in values.items():
            require(abs(float(row[field]) - expected_value) < 1e-12, f'Pair mismatch: {key}/{field}')
        numeric[key] = values
    seen_summary = set()
    for row in summaries:
        key = (row['dataset'], row['representation'], int(row['C']), int(row['budget']))
        require(key not in seen_summary, 'Duplicate summary')
        seen_summary.add(key)
        group = [numeric[(key[0], key[1], key[2], seed, key[3])] for seed in spec['seeds']]
        require(int(row['query_seeds']) == len(group), 'Wrong summary seeds')
        for field in group[0]:
            values = [x[field] for x in group]
            for suffix, answer in [('_mean', statistics.mean(values)), ('_sd', statistics.stdev(values))]:
                require(abs(float(row[field + suffix]) - answer) < 1e-12, 'Mean/SD mismatch')
            if '_minus_' in field:
                for suffix, count in [('_positive', sum(v > 1e-12 for v in values)),
                                      ('_negative', sum(v < -1e-12 for v in values)),
                                      ('_tied', sum(abs(v) <= 1e-12 for v in values))]:
                    require(int(row[field + suffix]) == count, 'Wrong sign count')
    seen_stability = set()
    for row in stability:
        key = (row['dataset'], row['representation'], int(row['seed']), int(row['budget']))
        require(key not in seen_stability, 'Duplicate stability row')
        seen_stability.add(key)
        for contrast in contrasts:
            values = [numeric[(key[0], key[1], c, key[2], key[3])][contrast + '_macro_f1'] for c in spec['C_values']]
            signs = [int(v > 1e-12) - int(v < -1e-12) for v in values]
            require(row[contrast + '_sign_reversal'] == str(-1 in signs and 1 in signs), 'Sign reversal mismatch')
            require(row[contrast + '_same_sign_including_ties'] == str(len(set(signs)) == 1), 'Same-sign mismatch')
            listed = json.loads(row[contrast + '_values_by_C'])
            require(all(abs(listed[str(c)] - v) < 1e-12 for c, v in zip(spec['C_values'], values, strict=True)),
                    'Per-C values mismatch')
    copied = 0
    if report:
        report = repo_path(report)
        for name in ('results.csv', 'paired_deltas.csv', 'summary_by_C.csv', 'C_sign_stability.csv',
                     'feature_timings.csv', 'classifier_timings.csv', 'verification.json', 'protocol_snapshot.json'):
            require(run.old.sha(report / name) == run.old.sha(root / name), 'Published table differs')
            copied += 1
    result = {'status': 'passed', 'models_rescored': len(scores), 'metrics_per_model': len(run.METRICS),
              'selected_C_prediction_parities': parity_count, 'paired_rows': len(pairs),
              'summary_rows': len(summaries), 'stability_rows': len(stability), 'copied_files': copied,
              'input_hash_checks': len(config['input_sha256']), 'current_source_hash_checks': len(config['source_sha256']),
              'verifier_sha256': run.old.sha(__file__), 'verification_scope': 'Saved predictions, metrics, paired summaries, C signs and immutable inputs; no refits.'}
    if write:
        run.save_json(root / 'independent_verification.json', result)
        if report:
            run.save_json(report / 'independent_verification.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--report', type=Path)
    parser.add_argument('--read-only', action='store_true', help='Verify without changing historical evidence')
    args = parser.parse_args()
    print(json.dumps(verify(args.input, args.report, write=not args.read_only)), flush=True)
