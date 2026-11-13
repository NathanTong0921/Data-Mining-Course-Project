"""A3: frozen-cache LR sensitivity; no new labels, rules, aggregation or encoding.

Historical source fingerprints describe their original runs, not current source.
This replay validates pinned artifact bytes and proves selected-C prediction parity.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from project.portable_paths import project_paths, repo_path, repo_relative, artifact_path
import platform
import statistics
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from threadpoolctl import threadpool_limits, threadpool_info

from project import run_budget_v2 as v2
from project import run_repair_sensitivity as old
from project import run_representation as representation
from project.classifier_stability import read_paid_prefix, validate_saved_query_prefix
from project.encode_minilm import list_hash
from project.replay_class_balanced import cache_labels
from project.run_experiments import classification_metrics, environment_record, save_json
from project.summarize_budget_v2 import require, validate_run
from project.summarize_snorkel_holdout import binary_metrics

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = Path(__file__).with_name('parameter_extension_protocol.json')
METHODS = ('Direct', 'Weak+Gold', 'Repair+Gold')
METRICS = ('macro_f1', 'recall_class_0', 'recall_class_1', 'accuracy')


def protocol():
    value = old.read_json(PROTOCOL)
    require(value['version'] == '2026-11-10-A3-v1' and value['budgets'] == [50, 150]
            and value['seeds'] == [1, 2, 3] and value['C_values'] == [100, 1000, 10000]
            and value['split_seed'] == 20261012 and value['model_rows'] == 228,
            'Unexpected A3 protocol')
    require(value['tracks'] == [['sms', 'minilm'], ['agnews', 'minilm'],
                                ['imdb', 'minilm'], ['imdb', 'tfidf']], 'Unexpected A3 tracks')
    return value


def verify_hashes(fingerprints):
    for path, digest in fingerprints.items():
        require(old.sha(path) == digest, f'Input hash mismatch: {path}')


def prepare(spec, dataset, fingerprints):
    """Expose only text, frozen weak labels and paid-prefix labels to training."""
    paths = {k: repo_path(v, root=ROOT) for k, v in spec['sources'][dataset].items()}
    source, data, reference = paths['budget'], paths['data'], paths['representation']
    checked = validate_run(source, [20, 50, 100, 150], [1, 2, 3])
    config = checked['config']
    require(checked['dataset'] == dataset, 'Wrong source dataset')
    require(config['protocol'] == v2.load_protocol(dataset), 'Changed frozen base protocol')
    manifest = v2.validate_data_manifest(data, dataset)
    require(manifest['content'] == config['data_manifest']['content'], 'Changed author data')
    split = old.read_json(source / 'split.json')
    require(split['split_seed'] == spec['split_seed'], 'Wrong split')
    train, test = old.load_feature_frames(data, config, split)
    require(not (set(train.text) & set(test.text)), 'Train/test text overlap')
    rep_config = old.read_json(reference / 'config.json')
    require(old.read_json(reference / 'status.json')['status'] == 'completed'
            and rep_config['new_label_queries'] == 0 and rep_config['rule_refits'] == 0
            and rep_config['label_model_refits'] == 0, 'Incomplete historical representation run')
    require(repo_path(rep_config['source_paths'][dataset]) == source
            and repo_path(rep_config['data_paths'][dataset]) == data,
            'Representation reference uses different source')
    verify_hashes(rep_config['input_sha256'])
    fingerprints.update(project_paths().normalize_fingerprints(rep_config['input_sha256']))
    for rel, digest in checked['input_sha256'].items():
        fingerprints[repo_relative(artifact_path(rel, source))] = digest
    for path in (data, repo_path(manifest['path']), reference / 'config.json', reference / 'status.json',
                 reference / 'protocol_snapshot.json', reference / 'predictions_manifest.json'):
        fingerprints[repo_relative(path)] = old.sha(path)
    require(rep_config['protocol'] == old.read_json(reference / 'protocol_snapshot.json'),
            'Representation protocol changed')
    original_path = source / 'train_baseline_labels.npz'
    original, shape = cache_labels(original_path, train.id.tolist(), with_ids=True)
    fingerprints[repo_relative(original_path)] = old.sha(original_path)
    cells = {}
    for seed in spec['seeds']:
        base = source / f'seed_{seed}'
        order = old.read_json(base / 'query_order.json')['ids']
        validate_saved_query_prefix(order, train.id.tolist(), 150, seed)
        for name in ('query_order.json', 'query_ledger.jsonl'):
            fingerprints[repo_relative(base / name)] = old.sha(base / name)
        for budget in spec['budgets']:
            folder = base / f'budget_{budget}'
            paid = read_paid_prefix(base / 'query_ledger.jsonl', budget, train.id.tolist(), expected_order=order[:budget])
            require(old.read_json(folder / 'paid_prefix.json')['entries'] == paid, 'Changed paid prefix')
            selection = old.read_json(folder / 'C_selection.json')
            require(selection['paid_ids'] == order[:budget], 'CV labels differ')
            cache = folder / 'train_repaired_labels.npz'
            repaired, _ = cache_labels(cache, train.id.tolist(), expected_shape=shape, with_ids=True)
            fingerprints[repo_relative(cache)] = old.sha(cache)
            cells[(seed, budget)] = {'paid': paid, 'repaired': repaired, 'C': selection['selected_C'],
                'repair_status': old.read_json(folder / 'repair.json')['repair']['status']}
    references = {}
    for row in old.read_json(reference / 'predictions_manifest.json'):
        if row['dataset'] != dataset:
            continue
        key = (row['representation'], row['seed'], row['budget'], row['method'])
        require(key not in references, 'Duplicate reference predictions')
        path = artifact_path(row['prediction_file'], reference)
        require(old.sha(path) == row['prediction_sha256'], 'Changed reference predictions')
        old.prediction_values(path, test.id.tolist())
        paid = [] if row['budget'] == 0 else old.read_json(
            source / f"seed_{row['seed']}/budget_{row['budget']}/paid_prefix.json")['entries']
        require(row['paid_ids_sha256'] == list_hash([e['id'] for e in paid])
                and row['query_count'] == row['budget'], 'Reference paid IDs differ')
        fingerprints[repo_relative(path)] = row['prediction_sha256']
        references[key] = path
    return {'dataset': dataset, 'source': source, 'data_path': data, 'train': train, 'test': test,
            'split': split, 'config': config, 'original': original, 'cells': cells,
            'reference': references, 'vectors': paths['vectors'],
            'historical_source_sha256': config['source_sha256']}


@contextmanager
def classifier_timer():
    """Instrument the unmodified training function without changing its decisions."""
    original = v2.fit_model
    timings = {'fit_seconds': 0.0, 'test_predict_seconds': 0.0, 'train_predict_seconds': 0.0}
    class Proxy:
        def __init__(self, model):
            self.model, self.calls = model, 0
        def __getattr__(self, name):
            return getattr(self.model, name)
        def predict(self, x):
            started = time.perf_counter()
            result = self.model.predict(x)
            field = 'test_predict_seconds' if self.calls == 0 else 'train_predict_seconds'
            timings[field] += time.perf_counter() - started
            self.calls += 1
            return result
    def wrapped(*args, **kwargs):
        started = time.perf_counter()
        model, warnings = original(*args, **kwargs)
        timings['fit_seconds'] += time.perf_counter() - started
        return Proxy(model), warnings
    v2.fit_model = wrapped
    try:
        yield timings
    finally:
        v2.fit_model = original


def fit_track(item, name, matrices, spec, output):
    pending = []
    jobs = [(None, 0, 'Weak')] + [(s, b, m) for s in spec['seeds'] for b in spec['budgets'] for m in METHODS]
    for c in spec['C_values']:
        for seed, budget, method in jobs:
            cell = item['cells'].get((seed, budget))
            paid = [] if cell is None else cell['paid']
            gold = {e['position']: e['label'] for e in paid}
            weak = cell['repaired'] if method == 'Repair+Gold' else item['original']
            with classifier_timer() as timings:
                prediction, detail = v2.train_predict_balanced(*matrices, weak, gold, method, c)
            require(detail['n_gold'] == budget and detail['additional_training_queries'] == 0
                    and abs(detail['total_training_weight'] - 1) < 1e-10, 'Budget or weighting changed')
            folder = output / item['dataset'] / name / f'C_{c}'
            if seed is not None:
                folder /= f'seed_{seed}/budget_{budget}'
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{method.replace('+', '_')}_test_predictions.csv"
            pd.DataFrame({'id': item['test'].id, 'prediction': prediction}).to_csv(path, index=False)
            row = {**detail, **timings, 'dataset': item['dataset'], 'representation': name,
                   'split_seed': spec['split_seed'], 'seed': seed, 'budget': budget, 'query_count': budget,
                   'method': method, 'source_selected_C': 1000 if cell is None else cell['C'],
                   'repair_status': None if cell is None else cell['repair_status'],
                   'paid_ids_sha256': list_hash([e['id'] for e in paid]),
                   'prediction_file': repo_relative(path), 'prediction_sha256': old.sha(path),
                   'new_label_queries': 0, 'saved_utc': old.utc()}
            save_json(path.with_name(path.name.replace('_test_predictions.csv', '_training.json')),
                      {**row, 'paid_ids': [e['id'] for e in paid]})
            pending.append(row)
        print(f"{item['dataset']} {name} C={c}: {len(jobs)} fits completed", flush=True)
    return pending


def expected_grid(spec):
    return {(d, r, c, s, b, m) for d, r in spec['tracks'] for c in spec['C_values']
            for s, b, m in [(None, 0, 'Weak')] + [(s, b, m) for s in spec['seeds']
                         for b in spec['budgets'] for m in METHODS]}


def row_key(row):
    return tuple(row[k] for k in ('dataset', 'representation', 'C', 'seed', 'budget', 'method'))


def verify_predictions(pending, prepared, spec, output):
    require(len(pending) == len(expected_grid(spec)) == spec['model_rows']
            and {row_key(r) for r in pending} == expected_grid(spec), 'Incomplete or duplicate grid')
    parity = []
    for row in pending:
        item = prepared[row['dataset']]
        path = artifact_path(row['prediction_file'], output)
        require(old.sha(path) == row['prediction_sha256'], 'Changed A3 prediction')
        values = old.prediction_values(path, item['test'].id.tolist())
        if row['C'] == row['source_selected_C']:
            reference = item['reference'][(row['representation'], row['seed'], row['budget'], row['method'])]
            expected = old.prediction_values(reference, item['test'].id.tolist())
            require(np.array_equal(values, expected), f'Selected-C parity failed: {row_key(row)}')
            parity.append({'key': row_key(row), 'reference': repo_relative(reference), 'prediction_file': row['prediction_file']})
    require(len(parity) == len(spec['tracks']) * (1 + len(spec['seeds']) * len(spec['budgets']) * 3),
            'Missing selected-C parity checks')
    save_json(output / 'parity_verification.json', {'status': 'passed', 'checked_models': len(parity), 'checks': parity})
    return parity


def evaluate(pending, prepared, spec, output):
    verify_predictions(pending, prepared, spec, output)
    save_json(output / 'evaluation_boundary.json', {'all_predictions_saved': True,
              'model_rows': len(pending), 'test_labels_used_for_selection_or_tuning': False,
              'new_label_queries': 0, 'started_utc': old.utc()})
    truth = {d: old.read_test_truth(item['data_path'], item['test'].id.tolist()) for d, item in prepared.items()}
    rows = []
    for row in pending:
        pred = old.prediction_values(artifact_path(row['prediction_file'], output), prepared[row['dataset']]['test'].id.tolist())
        y = truth[row['dataset']]
        scores = classification_metrics(y, pred, row['dataset'])
        independent = binary_metrics(y, pred)
        for key in ('macro_f1', 'recall_class_1'):
            require(abs(scores[key] - independent[key]) < 1e-12, 'Independent metric mismatch')
        require(abs(scores['accuracy'] - independent['global_accuracy']) < 1e-12, 'Accuracy mismatch')
        rows.append({**row, **scores})
    return rows


def summarize(rows, spec):
    indexed = {row_key(r): r for r in rows}
    require(len(indexed) == len(rows) and set(indexed) == expected_grid(spec), 'Invalid result grid')
    paired, summaries, stability = [], [], []
    contrasts = [('repair_minus_weak', 'Repair+Gold', 'Weak+Gold'),
                 ('repair_minus_direct', 'Repair+Gold', 'Direct'),
                 ('weak_minus_direct', 'Weak+Gold', 'Direct')]
    for dataset, rep in spec['tracks']:
        for budget in spec['budgets']:
            for c in spec['C_values']:
                group = []
                for seed in spec['seeds']:
                    models = {m: indexed[(dataset, rep, c, seed, budget, m)] for m in METHODS}
                    require(len({r['paid_ids_sha256'] for r in models.values()}) == 1, 'Unmatched paid labels')
                    row = {'dataset': dataset, 'representation': rep, 'budget': budget, 'seed': seed, 'C': c}
                    for metric in METRICS:
                        for method in METHODS:
                            row[f'{method}_{metric}'] = models[method][metric]
                        for label, a, b in contrasts:
                            row[f'{label}_{metric}'] = models[a][metric] - models[b][metric]
                    paired.append(row)
                    group.append(row)
                summary = {'dataset': dataset, 'representation': rep, 'budget': budget, 'C': c,
                           'query_seeds': len(group)}
                for key in group[0].keys() - {'dataset', 'representation', 'budget', 'seed', 'C'}:
                    values = [r[key] for r in group]
                    summary[key + '_mean'] = statistics.mean(values)
                    summary[key + '_sd'] = statistics.stdev(values)
                    if '_minus_' in key:
                        summary[key + '_positive'] = sum(v > 1e-12 for v in values)
                        summary[key + '_negative'] = sum(v < -1e-12 for v in values)
                        summary[key + '_tied'] = sum(abs(v) <= 1e-12 for v in values)
                summaries.append(summary)
            for seed in spec['seeds']:
                local = [r for r in paired if (r['dataset'], r['representation'], r['budget'], r['seed'])
                         == (dataset, rep, budget, seed)]
                result = {'dataset': dataset, 'representation': rep, 'budget': budget, 'seed': seed}
                for label, _, _ in contrasts:
                    values = [r[label + '_macro_f1'] for r in local]
                    signs = [int(v > 1e-12) - int(v < -1e-12) for v in values]
                    result[label + '_values_by_C'] = dict(zip(map(str, spec['C_values']), values, strict=True))
                    result[label + '_sign_reversal'] = -1 in signs and 1 in signs
                    result[label + '_same_sign_including_ties'] = len(set(signs)) == 1
                stability.append(result)
    return paired, summaries, stability


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args(argv)
    output = repo_path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    spec = protocol()
    started = time.perf_counter()
    save_json(output / 'status.json', {'status': 'running', 'started_utc': old.utc()})
    try:
        inputs = {repo_relative(ROOT / rel): digest for rel, digest in spec['pinned_artifacts'].items()}
        verify_hashes(inputs)
        save_json(output / 'protocol_snapshot.json', spec)
        prepared = {d: prepare(spec, d, inputs) for d in ('sms', 'agnews', 'imdb')}
        dependency_names = [*v2.SOURCE_FILES, 'project/run_parameter_extension.py',
            'project/run_representation.py', 'project/run_repair_sensitivity.py', 'project/encode_minilm.py',
            'project/summarize_budget_v2.py', 'project/summarize_snorkel_holdout.py',
            'project/summarize_representation.py', 'project/summarize_split_check.py',
            'project/summarize_repair_sensitivity.py']
        sources = {repo_relative(ROOT / rel): old.sha(ROOT / rel) for rel in sorted(set(dependency_names))}
        sources[repo_relative(PROTOCOL)] = old.sha(PROTOCOL)
        encoder = old.read_json(representation.PROTOCOL)['encoder']
        timings, pending = [], []
        with threadpool_limits(limits=1):
            for dataset, rep in spec['tracks']:
                item = prepared[dataset]
                tick = time.perf_counter()
                if rep == 'minilm':
                    matrices = representation.load_vectors(item['vectors'], item, encoder, inputs)
                    stage = 'cached_minilm_load_and_verify'
                else:
                    settings = item['config']['protocol']['features']
                    vec = TfidfVectorizer(ngram_range=tuple(settings['tfidf_ngrams']), lowercase=False,
                                         min_df=settings['tfidf_min_df'], max_features=settings['tfidf_max_features'],
                                         sublinear_tf=settings['tfidf_sublinear_tf'])
                    matrices = vec.fit_transform(item['train'].text), vec.transform(item['test'].text)
                    stage = 'tfidf_fit_train_and_transform_test'
                timings.append({'dataset': dataset, 'representation': rep, 'stage': stage,
                                'seconds': time.perf_counter() - tick})
                pending.extend(fit_track(item, rep, matrices, spec, output))
            pools = threadpool_info()
        save_json(output / 'predictions_manifest.json', pending)
        save_json(output / 'config.json', {'protocol': spec, 'input_sha256': inputs, 'source_sha256': sources,
                  'historical_source_sha256': {d: i['historical_source_sha256'] for d, i in prepared.items()},
                  'historical_code_note': 'Recorded separately; current selected-C predictions must match historical predictions exactly.',
                  'environment': environment_record(), 'host': platform.node(), 'threads': 1,
                  'threadpool_info': pools, 'new_label_queries': 0, 'rule_refits': 0,
                  'label_model_refits': 0, 'new_encodings': 0, 'new_C_selections': 0})
        rows = evaluate(pending, prepared, spec, output)
        paired, summaries, stability = summarize(rows, spec)
        verify_hashes(inputs)
        verify_hashes(sources)
        save_json(output / 'results.json', rows)
        old.write_csv(output / 'results.csv', rows)
        for name, data in [('paired_deltas.csv', paired), ('summary_by_C.csv', summaries),
                           ('C_sign_stability.csv', stability), ('feature_timings.csv', timings)]:
            old.write_csv(output / name, data)
        old.write_csv(output / 'classifier_timings.csv', [{k: r[k] for k in
            ('dataset', 'representation', 'seed', 'budget', 'C', 'method', 'fit_seconds',
             'test_predict_seconds', 'train_predict_seconds', 'classifier_seconds')} for r in rows])
        verification = {'status': 'passed', 'model_rows': len(rows), 'paired_rows': len(paired),
                        'summary_rows': len(summaries), 'stability_rows': len(stability),
                        'selected_C_prediction_parities': old.read_json(output / 'parity_verification.json')['checked_models'],
                        'independent_metric_recomputations': len(rows),
                        'input_hash_checks': len(inputs), 'new_label_queries': 0}
        save_json(output / 'verification.json', verification)
        if args.report:
            import shutil
            report = repo_path(args.report)
            report.mkdir(parents=True, exist_ok=False)
            for name in ('results.csv', 'paired_deltas.csv', 'summary_by_C.csv', 'C_sign_stability.csv',
                         'feature_timings.csv', 'classifier_timings.csv', 'verification.json', 'protocol_snapshot.json'):
                shutil.copyfile(output / name, report / name)
        save_json(output / 'status.json', {**verification, 'status': 'completed', 'completed_utc': old.utc(),
                  'elapsed_seconds': time.perf_counter() - started})
    except BaseException as exc:
        save_json(output / 'status.json', {'status': 'failed', 'error': f'{type(exc).__name__}: {exc}',
                  'elapsed_seconds': time.perf_counter() - started})
        raise


if __name__ == '__main__':
    main()
