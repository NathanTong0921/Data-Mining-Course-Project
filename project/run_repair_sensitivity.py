"""Replay frozen v2 supervision at fixed C values; no queries or rule refits.

This reports a sensitivity grid, never a best-test-C model selection. Existing
test results have been inspected; conclusions remain development evidence.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from project.portable_paths import project_paths, repo_path, repo_relative, artifact_path, source_compatible
import shutil
import statistics
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from project.classifier_stability import load_text_only, read_paid_prefix, validate_saved_query_prefix
from project.replay_class_balanced import cache_labels
from project.run_budget_v2 import train_predict_balanced, validate_data_manifest
from project.run_experiments import classification_metrics, clean_text, environment_record, save_json
from project.summarize_budget_v2 import validate_run, require

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = Path(__file__).with_name('repair_sensitivity_protocol.json')
BASE_SHA = 'da6c28c7a478b18ee3d6eca8587fcf941d8b30397a4d7590ba091a8b667eaa79'
METHODS = ('Direct', 'Weak+Gold', 'Repair+Gold')
VERSION = '2026-11-02-repair-C-sensitivity-v1'


def read_json(path):
    return json.loads(repo_path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(repo_path(path).read_bytes()).hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with repo_path(path).open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict))
                         else value for key, value in row.items()} for row in rows)


def load_protocol():
    protocol = read_json(PROTOCOL_PATH)
    expected = {'protocol_version': VERSION, 'base_protocol_sha256': BASE_SHA,
                'datasets': ['sms', 'agnews'], 'budgets': [20, 50, 100, 150],
                'seeds': [1, 2, 3], 'C_values': [100, 1000, 10000],
                'model_rows': 222, 'primary_paired_rows': 72,
                'methods': ['Weak', *METHODS]}
    for key, value in expected.items():
        require(protocol.get(key) == value, f'Unsupported sensitivity protocol: {key}')
    require(protocol['analysis']['sign_zero_tolerance'] == 1e-12, 'Unsupported sign tolerance')
    return protocol


def load_feature_frames(data_path, config, split):
    """Both reads exclude the CSV truth column; existing helper verifies hashes."""
    data_path = repo_path(data_path)
    train = load_text_only(data_path, config, split)
    raw = pd.read_csv(data_path, usecols=['id', 'text'], dtype={'id': str, 'text': str})
    raw['text'] = raw.text.map(clean_text)
    test = raw.set_index('id').loc[split['test_ids']].reset_index()[['id', 'text']]
    require(test.text.notna().all(), 'Missing test text after cleaning')
    return train, test


def prepare_dataset(dataset, source, data_path, protocol):
    """Validate completed source, then expose only text, weak labels and paid prefixes."""
    source, data_path = repo_path(source), repo_path(data_path)
    checked = validate_run(source, protocol['budgets'], protocol['seeds'])
    config = checked['config']
    require(checked['dataset'] == dataset, 'Source dataset differs from CLI argument')
    base_sha = sha(PROTOCOL_PATH.with_name('budget_protocol_imdb.json')) if dataset == 'imdb' else BASE_SHA
    require(protocol['base_protocol_sha256'] == base_sha
            and sha(source / 'protocol_snapshot.json') == base_sha, 'Unexpected base protocol')
    expected_source = config.get('source_sha256', {})
    require(bool(expected_source), 'Missing source fingerprints')
    for relative, digest in expected_source.items():
        require(source_compatible(relative, digest, root=ROOT), f'Source implementation changed: {relative}')
    require(config['runtime_overrides'] == {
        'solver_profile': 'author', 'solver_seconds': 600, 'startup_seconds': 60,
        'repair_seconds': 600, 'label_model_epochs': 500}, 'Unsupported source overrides')
    manifest = validate_data_manifest(data_path, dataset)
    require(manifest['content'] == config['data_manifest']['content'], 'Author manifest changed')
    split = read_json(source / 'split.json')
    train, test = load_feature_frames(data_path, config, split)
    files = {repo_relative(artifact_path(relative, source)): digest for relative, digest in checked['input_sha256'].items()}
    for path in (data_path, repo_path(manifest['path']), source / 'train_baseline_labels.npz',
                 source / 'Weak_test_predictions.csv'):
        files[repo_relative(path)] = sha(path)
    original, shape = cache_labels(source / 'train_baseline_labels.npz', train.id.tolist(), with_ids=True)
    cells = {}
    for seed in protocol['seeds']:
        seed_dir = source / f'seed_{seed}'
        order_path, ledger_path = seed_dir / 'query_order.json', seed_dir / 'query_ledger.jsonl'
        order = read_json(order_path)['ids']
        validate_saved_query_prefix(order, train.id.tolist(), max(protocol['budgets']), seed)
        for path in (order_path, ledger_path):
            files[repo_relative(path)] = sha(path)
        for budget in protocol['budgets']:
            folder = seed_dir / f'budget_{budget}'
            paid = read_paid_prefix(ledger_path, budget, train.id.tolist(), expected_order=order[:budget])
            require(read_json(folder / 'paid_prefix.json')['entries'] == paid, 'Paid snapshot differs from ledger')
            cache_path = folder / 'train_repaired_labels.npz'
            repaired, _ = cache_labels(cache_path, train.id.tolist(), expected_shape=shape, with_ids=True)
            selection = read_json(folder / 'C_selection.json')
            require(selection['paid_ids'] == order[:budget], 'CV paid prefix differs')
            for path in [cache_path] + [folder / f'{method.replace("+", "_")}_test_predictions.csv'
                                        for method in METHODS]:
                files[repo_relative(path)] = sha(path)
            cells[(seed, budget)] = {'paid': paid, 'repaired': repaired,
                'source_selected_C': selection['selected_C'], 'source_C_selection_status': selection['status'],
                'repair_status': read_json(folder / 'repair.json')['repair']['status']}
    return {'dataset': dataset, 'source': source, 'data_path': data_path, 'config': config,
            'split': split, 'train': train, 'test': test, 'original': original,
            'cells': cells, 'input_sha256': files}


def fit_all(prepared, protocol, output):
    """No test truth is accepted by this function or its fitting helpers."""
    pending = []
    for dataset in protocol['datasets']:
        item = prepared[dataset]
        settings = item['config']['protocol']['features']
        vectorizer = TfidfVectorizer(ngram_range=tuple(settings['tfidf_ngrams']),
            min_df=settings['tfidf_min_df'], max_features=settings['tfidf_max_features'],
            lowercase=False, sublinear_tf=settings['tfidf_sublinear_tf'])
        x_train = vectorizer.fit_transform(item['train'].text)
        x_test = vectorizer.transform(item['test'].text)
        dataset_dir = output / dataset
        dataset_dir.mkdir(parents=True, exist_ok=True)
        save_json(dataset_dir / 'features.json', {'fit_on_test': False, 'fitted_rows': x_train.shape[0],
            'test_rows': x_test.shape[0], 'vocabulary_size': len(vectorizer.vocabulary_),
            'train_id_sha256': hashlib.sha256(json.dumps(item['train'].id.tolist()).encode()).hexdigest(),
            'train_csr_sha256': hashlib.sha256(x_train.data.tobytes() + x_train.indices.tobytes()
                                             + x_train.indptr.tobytes()).hexdigest()})
        for c_value in protocol['C_values']:
            c_dir = dataset_dir / f'C_{c_value}'
            c_dir.mkdir()
            jobs = [(None, 0, 'Weak')] + [(seed, budget, method) for seed in protocol['seeds']
                    for budget in protocol['budgets'] for method in METHODS]
            for seed, budget, method in jobs:
                cell = item['cells'].get((seed, budget))
                folder = c_dir if method == 'Weak' else c_dir / f'seed_{seed}' / f'budget_{budget}'
                folder.mkdir(parents=True, exist_ok=True)
                paid = [] if cell is None else cell['paid']
                gold = {entry['position']: entry['label'] for entry in paid}
                weak = cell['repaired'] if method == 'Repair+Gold' else item['original']
                prediction, detail = train_predict_balanced(x_train, x_test, weak, gold, method, c_value)
                require(detail['additional_training_queries'] == 0 and detail['n_gold'] == budget,
                        'Fitting changed paid label count')
                prefix = method.replace('+', '_')
                prediction_path = folder / f'{prefix}_test_predictions.csv'
                pd.DataFrame({'id': item['test'].id, 'prediction': prediction}).to_csv(prediction_path, index=False)
                training = {**detail, 'paid_ids': [entry['id'] for entry in paid],
                            'new_label_queries': 0, 'trained_utc': utc()}
                save_json(folder / f'{prefix}_training.json', training)
                if method != 'Weak':
                    save_json(folder / 'paid_prefix.json', {'query_count': budget, 'entries': paid})
                pending.append({'protocol_version': protocol['protocol_version'], 'dataset': dataset,
                    'seed': seed, 'budget': budget, 'method': method, 'query_count': budget, **detail,
                    'source_selected_C': 1000 if cell is None else cell['source_selected_C'],
                    'source_C_selection_status': None if cell is None else cell['source_C_selection_status'],
                    'repair_status': cell['repair_status'] if method == 'Repair+Gold' else None,
                    'prediction_file': repo_relative(prediction_path),
                    'prediction_sha256': sha(prediction_path), 'prediction_saved_utc': utc()})
            print(f'{dataset} fixed C={c_value}: fitted {len(jobs)} models; no new labels', flush=True)
    require(len(pending) == protocol['model_rows'], 'Incomplete model grid')
    save_json(output / 'predictions_manifest.json', pending)
    return pending


def prediction_values(path, test_ids):
    path = repo_path(path)
    frame = pd.read_csv(path, dtype={'id': str})
    require(frame.columns.tolist() == ['id', 'prediction'] and frame.id.tolist() == test_ids,
            f'Prediction IDs/schema differ: {path}')
    values = frame.prediction.to_numpy()
    require(np.isin(values, [-1, 0, 1]).all(), f'Invalid prediction labels: {path}')
    return values.astype(int)


def verify_parity(pending, prepared, output):
    checks = []
    for row in pending:
        if row['C'] != row['source_selected_C']:
            continue
        item = prepared[row['dataset']]
        folder = item['source'] if row['method'] == 'Weak' else (
            item['source'] / f"seed_{row['seed']}" / f"budget_{row['budget']}")
        source_path = folder / f"{row['method'].replace('+', '_')}_test_predictions.csv"
        old = prediction_values(source_path, item['split']['test_ids'])
        new = prediction_values(artifact_path(row['prediction_file'], output), item['split']['test_ids'])
        require(np.array_equal(old, new), f'V2 prediction parity failed: {row["prediction_file"]}')
        checks.append({key: row[key] for key in ('dataset', 'seed', 'budget', 'method', 'C')})
    expected = sum(1 + len(item['cells']) * len(METHODS) for item in prepared.values())
    require(len(checks) == expected, 'Missing selected-C parity checks')
    save_json(output / 'parity_verification.json', {'status': 'passed', 'checked_models': len(checks), 'checks': checks})
    return checks


def read_test_truth(data_path, test_ids):
    """Evaluation-only: parse labels for test IDs, never return training truth."""
    needed, found = set(test_ids), {}
    require(len(needed) == len(test_ids), 'Duplicate test IDs')
    with repo_path(data_path).open(encoding='utf-8-sig', newline='') as handle:
        for row in csv.DictReader(handle):
            if row['id'] in needed:
                require(row['id'] not in found and row['label'] in ('0', '1'), 'Invalid test truth')
                found[row['id']] = int(row['label'])
    require(set(found) == needed, 'Test truth IDs missing')
    return np.array([found[sample_id] for sample_id in test_ids], dtype=int)


def evaluate(pending, prepared, protocol, output):
    require(len(pending) == protocol['model_rows'], 'Evaluation before complete fits')
    for row in pending:
        require(sha(artifact_path(row['prediction_file'], output)) == row['prediction_sha256'], 'Prediction changed before evaluation')
    save_json(output / 'evaluation_boundary.json', {'all_requested_fits_completed': True,
        'fitted_method_count': len(pending), 'new_label_queries': 0,
        'test_labels_used_for_selection_or_tuning': False, 'evaluation_started_utc': utc(),
        'evaluated_after_all_fits': True})
    truth = {dataset: read_test_truth(item['data_path'], item['split']['test_ids'])
             for dataset, item in prepared.items()}
    rows = []
    for row in pending:
        prediction = prediction_values(artifact_path(row['prediction_file'], output), prepared[row['dataset']]['split']['test_ids'])
        rows.append({**row, **classification_metrics(truth[row['dataset']], prediction, row['dataset']),
                     'test_prediction_positive_rate': float(np.mean(prediction == 1))})
    return rows


def summarize(rows, protocol):
    indexed = {}
    expected = {(d, c, s, b, m) for d in protocol['datasets'] for c in protocol['C_values']
                for s in protocol['seeds'] for b in protocol['budgets'] for m in METHODS}
    expected |= {(d, c, None, 0, 'Weak') for d in protocol['datasets'] for c in protocol['C_values']}
    for row in rows:
        key = tuple(row[k] for k in ('dataset', 'C', 'seed', 'budget', 'method'))
        require(key in expected and key not in indexed, f'Unexpected/duplicate cell: {key}')
        for metric in ('macro_f1', 'recall_class_1', 'accuracy'):
            require(np.isfinite(row[metric]) and 0 <= row[metric] <= 1, f'Invalid metric: {metric}')
        indexed[key] = row
    require(set(indexed) == expected, 'Missing sensitivity cells')
    paired, method_summary, delta_summary, sign_rows = [], [], [], []
    tolerance = protocol['analysis']['sign_zero_tolerance']
    for dataset in protocol['datasets']:
        for budget in protocol['budgets']:
            for c_value in protocol['C_values']:
                local = []
                for seed in protocol['seeds']:
                    direct, weak, repair = [indexed[(dataset, c_value, seed, budget, m)] for m in METHODS]
                    item = {'dataset': dataset, 'seed': seed, 'budget': budget, 'C': c_value,
                        'delta_repair_weak_gold': repair['macro_f1'] - weak['macro_f1'],
                        'delta_repair_direct': repair['macro_f1'] - direct['macro_f1'],
                        'delta_weak_gold_direct': weak['macro_f1'] - direct['macro_f1'],
                        'delta_recall_class_1': repair['recall_class_1'] - weak['recall_class_1']}
                    paired.append(item); local.append(item['delta_repair_weak_gold'])
                delta_summary.append({'dataset': dataset, 'budget': budget, 'C': c_value,
                    'n_pairs': len(local), 'delta_mean': statistics.mean(local),
                    'delta_sd': statistics.stdev(local) if len(local) > 1 else None,
                    'positive_seeds': sum(v > tolerance for v in local),
                    'negative_seeds': sum(v < -tolerance for v in local),
                    'tied_seeds': sum(abs(v) <= tolerance for v in local)})
            for seed in protocol['seeds']:
                local = [p for p in paired if (p['dataset'], p['budget'], p['seed']) == (dataset, budget, seed)]
                positive = [p['C'] for p in local if p['delta_repair_weak_gold'] > tolerance]
                negative = [p['C'] for p in local if p['delta_repair_weak_gold'] < -tolerance]
                sign_rows.append({'dataset': dataset, 'seed': seed, 'budget': budget,
                    'positive_C': positive, 'negative_C': negative,
                    'zero_C': [p['C'] for p in local if abs(p['delta_repair_weak_gold']) <= tolerance],
                    'sign_flip': bool(positive and negative)})
        for c_value in protocol['C_values']:
            for budget, method in [(0, 'Weak')] + [(b, m) for b in protocol['budgets'] for m in METHODS]:
                selected = [indexed[(dataset, c_value, s, budget, method)]
                            for s in ([None] if method == 'Weak' else protocol['seeds'])]
                item = {'dataset': dataset, 'budget': budget, 'method': method, 'C': c_value, 'n': len(selected)}
                for metric in ('macro_f1', 'recall_class_1', 'accuracy'):
                    values = [r[metric] for r in selected]
                    item[f'{metric}_mean'] = statistics.mean(values)
                    item[f'{metric}_sd'] = statistics.stdev(values) if len(values) > 1 else None
                method_summary.append(item)
    require(len(paired) == protocol['primary_paired_rows'], 'Incorrect primary pair count')
    return paired, {'method_summary': method_summary, 'repair_delta_summary': delta_summary,
                    'per_cell_C_signs': sign_rows,
                    'sd_definition': 'Sample SD across query seeds on one fixed split; not a confidence interval',
                    'new_label_queries': 0, 'best_test_C_selected': False}


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    for dataset in ('sms', 'agnews'):
        result.add_argument(f'--{dataset}-input', required=True, type=Path)
        result.add_argument(f'--{dataset}-data', required=True, type=Path)
    result.add_argument('--output', required=True, type=Path)
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    output = repo_path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Use a new/empty output directory; existing evidence is preserved')
    protocol = load_protocol()
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    save_json(output / 'status.json', {'status': 'running', 'started_utc': utc()})
    try:
        prepared = {dataset: prepare_dataset(dataset, getattr(args, f'{dataset}_input'),
                    getattr(args, f'{dataset}_data'), protocol) for dataset in protocol['datasets']}
        require(prepared['sms']['config']['source_sha256'] == prepared['agnews']['config']['source_sha256'],
                'Source experiment implementations differ between datasets')
        paths = {path: digest for item in prepared.values() for path, digest in item['input_sha256'].items()}
        sources = {relative: sha(ROOT / relative) for relative in prepared['sms']['config']['source_sha256']}
        for path in (Path(__file__), PROTOCOL_PATH, ROOT / 'project/summarize_budget_v2.py'):
            sources[path.relative_to(ROOT).as_posix()] = sha(path)
        config = {'protocol': protocol, 'protocol_version': VERSION, 'arguments': {k: repo_relative(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            'source_sha256': sources, 'input_sha256': paths, 'environment': environment_record(),
            'new_label_queries': 0, 'rule_refits': 0, 'label_model_refits': 0, 'started_utc': utc()}
        save_json(output / 'config.json', config)
        shutil.copyfile(PROTOCOL_PATH, output / 'protocol_snapshot.json')
        for dataset, item in prepared.items():
            destination = output / 'source_snapshots' / dataset
            destination.mkdir(parents=True)
            for name in ('config.json', 'protocol_snapshot.json', 'status.json', 'split.json'):
                shutil.copyfile(item['source'] / name, destination / name)
        pending = fit_all(prepared, protocol, output)
        verify_parity(pending, prepared, output)
        rows = evaluate(pending, prepared, protocol, output)
        paired, summary = summarize(rows, protocol)
        for path, digest in paths.items():
            require(sha(path) == digest, f'Source input changed during replay: {path}')
        for relative, digest in sources.items():
            require(sha(ROOT / relative) == digest, f'Implementation changed during replay: {relative}')
        for name, value in (('results', rows), ('paired_deltas', paired), ('summary', summary)):
            save_json(output / f'{name}.json', value)
            if isinstance(value, list):
                write_csv(output / f'{name}.csv', value)
        save_json(output / 'status.json', {'status': 'completed', 'result_rows': len(rows),
            'paired_rows': len(paired), 'new_label_queries': 0, 'elapsed_seconds': time.perf_counter() - started,
            'completed_utc': utc(), 'all_source_inputs_unchanged': True})
        print(f'Saved {len(rows)} model results and {len(paired)} primary pairs to {output}', flush=True)
        return rows
    except BaseException as exc:
        save_json(output / 'status.json', {'status': 'failed', 'error': f'{type(exc).__name__}: {exc}',
            'elapsed_seconds': time.perf_counter() - started})
        raise


if __name__ == '__main__':
    main()
