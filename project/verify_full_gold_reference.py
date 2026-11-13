"""Independently recount saved FullGold predictions and derive train diagnostics.

Training F1 is reconstructed from saved full-training class counts/recalls and
checked against the saved positive prediction rate. It is not claimed to be a
fresh recount of individual training predictions, which were not exported.
"""
from __future__ import annotations
from project.portable_paths import repo_path, repo_relative, artifact_path, project_paths, source_compatible

import argparse
import csv
import hashlib
import json
from pathlib import Path

from project.portable_paths import PortablePaths, verify_source_fingerprints

ROOT = Path(__file__).resolve().parents[1]


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def metrics_from_counts(n0, n1, correct0, correct1):
    require(n0 > 0 and n1 > 0 and 0 <= correct0 <= n0 and 0 <= correct1 <= n1, 'Invalid counts')
    wrong = n0 + n1 - correct0 - correct1
    return {'macro_f1': (2 * correct0 / (2 * correct0 + wrong) + 2 * correct1 / (2 * correct1 + wrong)) / 2,
        'accuracy': (correct0 + correct1) / (n0 + n1),
        'recall_class_0': correct0 / n0, 'recall_class_1': correct1 / n1}


def derive_training(detail, labels):
    counts = [sum(value == label for value in labels) for label in (0, 1)]
    correct = []
    require(detail['n_gold'] == len(labels) and detail['n_weak'] == 0
            and abs(detail['total_training_weight'] - 1) < 1e-10
            and detail['train_prediction_abstain_rate'] == 0, 'Unexpected training supervision')
    for label in (0, 1):
        saved = detail['queried_gold_training_recall'][str(label)]
        require(saved['count'] == counts[label], 'Training count mismatch')
        product = counts[label] * saved['training_recall']
        count = round(product)
        require(abs(product - count) < 1e-8 and 0 <= count <= counts[label], 'Recall does not recover an integer count')
        require(abs(detail['source_class_counts_and_weights']['gold'][f'class_{label}_weight'] - .5) < 1e-10,
                'Class weights differ')
        correct.append(count)
    positive = counts[0] - correct[0] + correct[1]
    require(abs(positive / len(labels) - detail['train_prediction_positive_rate']) < 1e-12,
            'Training positive-rate cross-check failed')
    return {**metrics_from_counts(*counts, *correct), 'class_0_count': counts[0], 'class_1_count': counts[1],
        'class_0_correct': correct[0], 'class_1_correct': correct[1],
        'basis': 'Derived from saved full-training class recalls/counts; positive prediction rate cross-checked.'}


def verify(source, report, paths, *, write=True):
    gate = read(source / 'verification.json')
    require(gate['status'] == 'passed', 'Run verification has not passed')
    inputs = {}
    for key in ('input_sha256', 'source_sha256', 'output_sha256'):
        inputs.update(verify_source_fingerprints(gate[key], paths.root) if key == 'source_sha256'
                      else paths.verify_fingerprints(gate[key]))
    inputs[paths.serialize(source / 'verification.json')] = sha(source / 'verification.json')
    for name in ('model_scores.csv', 'config.json', 'predictions_manifest.json', 'verification.json'):
        require(sha(source / name) == sha(report / name), f'Report copy differs: {name}')
        inputs[paths.serialize(report / name)] = sha(report / name)
    config = read(source / 'config.json')
    require(config['dataset'] in ('sms', 'agnews', 'imdb')
            and config['split_seeds'] == [20261012, 20261104] and config['C_values'] == [100, 1000, 10000]
            and config['not_label_budget_matched'] is True and config['mathematical_upper_bound'] is False,
            'Wrong FullGold design')
    expected = {(s, r, c) for s in config['split_seeds'] for r in config['representations'] for c in config['C_values']}
    scores = rows(source / 'model_scores.csv')
    require(all(row['dataset'] == config['dataset'] for row in scores), 'Score dataset differs from config')
    keys = [(int(r['split_seed']), r['representation'], int(r['C'])) for r in scores]
    require(len(keys) == len(expected) and set(keys) == expected, 'Incomplete or duplicate score grid')
    boundary = read(source / 'evaluation_boundary.json')
    require(boundary['all_predictions_saved'] and boundary['saved_models'] == len(scores)
            and boundary['test_labels_used_for_fitting_or_C_selection'] is False, 'Invalid evaluation boundary')
    data_rows = rows(paths.resolve(config['data_path'], must_exist=True))
    truth = {row['id']: int(row['label']) for row in data_rows}
    require(len(truth) == len(data_rows), 'Duplicate data IDs')
    diagnostics, confusion = [], []
    for row, (seed, rep, c) in zip(scores, keys):
        split = read(source / f'split_{seed}' / 'split.json')
        require(not set(split['train_ids']) & set(split['test_ids']), 'Train/test ID overlap')
        saved_gold = read(source / f'split_{seed}' / 'training_labels.json')
        require(saved_gold['ids'] == split['train_ids']
                and saved_gold['labels'] == [truth[key] for key in split['train_ids']]
                and len(saved_gold['labels']) == int(row['training_labels_used']), 'Training label records differ')
        pred_path = paths.resolve(row['prediction_file'], must_exist=True)
        require(sha(pred_path) == row['prediction_sha256'], 'Prediction hash differs')
        predicted = rows(pred_path)
        require([p['id'] for p in predicted] == split['test_ids'], 'Test prediction IDs differ')
        count = [[0, 0], [0, 0]]
        for prediction in predicted:
            y, p = truth[prediction['id']], int(prediction['prediction'])
            require(y in (0, 1) and p in (0, 1), 'Invalid labels')
            count[y][p] += 1
        metric = metrics_from_counts(sum(count[0]), sum(count[1]), count[0][0], count[1][1])
        for field, value in metric.items():
            require(abs(float(row[field]) - value) < 1e-12, f'Recount mismatch: {seed}/{rep}/{c}/{field}')
        detail = read(source / f'split_{seed}' / f'{rep}_C_{c}_training.json')['details']
        train = derive_training(detail, saved_gold['labels'])
        diagnostics.append({'dataset': config['dataset'], 'split_seed': seed, 'representation': rep, 'C': c,
            'training_labels_used': len(saved_gold['labels']), **{f'train_{k}': v for k, v in train.items()},
            **{f'test_{k}': v for k, v in metric.items()}, 'train_minus_test_macro_f1': train['macro_f1'] - metric['macro_f1']})
        confusion.append({'split_seed': seed, 'representation': rep, 'C': c, 'rows_truth_columns_prediction': count})
    diagnostic_path = report / 'training_diagnostics.csv'
    if write:
        with diagnostic_path.open('w', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(diagnostics[0]))
            writer.writeheader()
            writer.writerows(diagnostics)
    result = {'status': 'passed', 'dataset': config['dataset'], 'models_recounted': len(scores), 'test_metrics_recounted': len(scores) * 4,
        'training_diagnostics_derived': len(diagnostics), 'test_confusion_matrices': confusion,
        'input_sha256': inputs, 'auditor_sha256': {paths.serialize(__file__): sha(__file__)},
        'output_sha256': {paths.serialize(diagnostic_path): sha(diagnostic_path)} if write else {},
        'not_label_budget_matched': True, 'mathematical_upper_bound': False,
        'training_diagnostic_limit': 'Training confusion counts reconstructed from saved recalls, not individual training predictions.'}
    if write:
        (report / 'independent_verification.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'status': 'passed', 'models_recounted': len(scores), 'training_diagnostics_derived': len(diagnostics)}))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='outputs/full_gold_reference_revision_20261110')
    parser.add_argument('--report', default='reports/full_gold_reference_revision_20261110')
    parser.add_argument('--read-only', action='store_true')
    args = parser.parse_args(argv)
    paths = project_paths(ROOT)
    verify(paths.resolve(args.source, must_exist=True), paths.resolve(args.report, must_exist=True), paths, write=not args.read_only)


if __name__ == '__main__':
    main()
