"""Follow up A2's downstream comparison using its saved 100-label supervision."""
from __future__ import annotations

import argparse
import hashlib
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from project.classifier_stability import read_paid_prefix
from project.encode_minilm import list_hash
from project.portable_paths import artifact_path, project_paths, repo_path, repo_relative, verify_source_fingerprints
from project.run_experiments import clean_text, environment_record, grouped_split, random_order, save_json
from project.run_full_gold_reference import fixed_tfidf
from project.run_repair_mechanism import (
    ARMS, WEIGHTINGS, build_training_targets, construct_arms, fit_targets, label_transitions,
    weight_controls,
)
from project.run_repair_sensitivity import read_test_truth
from project.run_robustness_extension import ROOT, Evidence, require, vectors
from project.verify_robustness_extension import metrics

BUDGET = 100
TASKS = ('agnews', 'imdb')
SPLITS = (20261012, 20261104)
SEEDS = (1, 2, 3, 4, 5)
REPS = ('tfidf', 'minilm')
ENDPOINTS = {'original': 'Weak+Gold', 'full': 'Repair+Gold'}
TOL = 1e-12


def file_hash(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def sealed_files(folder, evidence):
    marker = evidence.json(folder / 'complete.json')
    require(marker['status'] == 'completed', f'Incomplete A2 checkpoint: {folder}')
    return {artifact_path(path, folder, root=ROOT): digest for path, digest in marker['files'].items()}


def weak_cache(path, hashes, ids, evidence):
    evidence.check(path, hashes[path])
    with np.load(path, allow_pickle=False) as cache:
        require(cache['ids'].tolist() == ids, f'Weak-cache ID order differs: {path}')
        return cache['weak_labels'].copy()


def load_a2_audit(report, evidence):
    audit = evidence.json(report / 'independent_verification.json')
    require(audit['status'] == 'passed', 'An independently verified A2 report is required')
    audit['input_sha256'] = project_paths(ROOT).normalize_fingerprints(audit['input_sha256'])
    return audit


def prepare_partition(folder, dataset, split, audit, evidence):
    require(any(row['dataset'] == dataset and row['split_seed'] == split
                and row['status'] == 'passed' and repo_path(row['path'], root=ROOT) == folder
                for row in audit['runs']), f'A2 audit does not cover {folder}')
    for name in ('config.json', 'split.json', 'predictions_manifest.json'):
        path = folder / name
        evidence.check(path, audit['input_sha256'][repo_relative(path, root=ROOT)])
    config = evidence.json(folder / 'config.json')
    verify_source_fingerprints(config['source_sha256'], root=ROOT)
    for path in config['source_sha256']:
        evidence.check(path)
    require(config['dataset'] == dataset and config['split_seed'] == split
            and set(SEEDS) <= set(config['seeds']) and BUDGET in config['budgets']
            and config['policy'] == 'random'
            and evidence.json(folder / 'status.json')['status'] == 'completed', 'Wrong A2 run')
    data = repo_path(config['data_path'], root=ROOT)
    evidence.check(data, config['data_sha256'])
    corpus = pd.read_csv(data, usecols=['id', 'text'], dtype=str)
    corpus['text'] = corpus.text.map(clean_text)
    corpus = corpus.loc[corpus.text.notna()].reset_index(drop=True)
    corpus['cid'] = np.arange(len(corpus))
    require(corpus.id.is_unique, 'Duplicate cleaned IDs')
    train_ix, test_ix = grouped_split(corpus, split)
    train, test = (corpus.iloc[ix].reset_index(drop=True) for ix in (train_ix, test_ix))
    saved = evidence.json(folder / 'split.json')
    require(saved['train_ids'] == train.id.tolist() and saved['test_ids'] == test.id.tolist()
            and not set(train.text) & set(test.text), 'Recomputed split differs')
    tfidf, _ = fixed_tfidf(train, test, config['protocol']['features'])
    matrices = {'tfidf': tfidf, 'minilm': vectors(dataset, data, train, test, evidence)}
    baseline = folder / 'baseline'
    original = weak_cache(baseline / 'train_baseline_labels.npz',
                          sealed_files(baseline, evidence), saved['train_ids'], evidence)
    return data, train, test, matrices, original


def prepare_cell(folder, seed, train, original, effective, evidence):
    seed_folder = folder / f'seed_{seed}'
    cell = seed_folder / f'budget_{BUDGET}'
    require(repo_path(effective.effective_cell_path, root=ROOT) == cell
            and effective.status == 'repaired', f'Expected a completed, unreplaced B100 cell: {cell}')
    hashes = sealed_files(cell, evidence)
    for name in ('paid_prefix.json', 'C_selection.json', 'repair.json'):
        path = cell / name
        evidence.check(path, hashes[path])
    evidence.check(cell / 'repair.json', effective.source_repair_sha256)
    train_ids = train.id.tolist()
    order = evidence.json(seed_folder / 'query_order.json')['ids']
    require(order == train.iloc[random_order(train, seed)[:len(order)]].id.tolist(),
            'Recorded query order differs from A2 random sampling')
    ledger = seed_folder / 'query_ledger.jsonl'
    historical = cell / 'historical_source.json'
    if historical.exists():
        evidence.check(historical, hashes[historical])
        ledger = repo_path(evidence.json(historical)['query_ledger'], root=ROOT)
    evidence.check(ledger)
    paid = read_paid_prefix(ledger, BUDGET, train_ids, expected_order=order[:BUDGET])
    receipt = evidence.json(cell / 'paid_prefix.json')
    cv = evidence.json(cell / 'C_selection.json')
    repair = evidence.json(cell / 'repair.json')['repair']
    require(receipt['entries'] == paid and receipt['query_count'] == BUDGET
            and cv['paid_ids'] == repair['queried_ids'] == order[:BUDGET]
            and cv['paid_count'] == repair['query_count'] == BUDGET and cv['new_label_queries'] == 0
            and repair['status'] == 'repaired', 'Paid targets or repair status differ')
    repaired = weak_cache(cell / 'train_repaired_labels.npz', hashes, train_ids, evidence)
    gold = {row['position']: row['label'] for row in paid}
    arms, support = construct_arms(original, repaired)
    transitions = label_transitions(original, repaired, gold)
    targets = {key: build_training_targets(arms[key[1]], gold, support, key[0])
               for key in product(WEIGHTINGS, ARMS)}
    controls = weight_controls({key: val[0] for key, val in targets.items()}, transitions)
    require(len(controls['gold_weight_controls']) == len(targets) - 1,
            'Ablation requires both Gold and weak supervision in all arms')
    require(all(abs(detail['weight_weak'] - 0.5) < TOL for _, detail in targets.values()),
            'Total weak weight changed')
    return cv['selected_C'], list_hash(order[:BUDGET]), gold, targets, transitions, controls, hashes


def reference(row, manifest, hashes, c_value, paid_hash, ids, evidence):
    path = repo_path(row.prediction_file, root=ROOT)
    require(row.prediction_sha256 == manifest['prediction_sha256'] == hashes[path]
            and path == repo_path(manifest['prediction_file'], root=ROOT)
            and row.C == manifest['C'] == c_value
            and row.paid_ids_sha256 == manifest['paid_ids_sha256'] == paid_hash,
            'Effective A2 endpoint differs from the sealed source cell')
    evidence.check(path, row.prediction_sha256)
    saved = pd.read_csv(path, dtype={'id': str})
    require(saved.id.tolist() == ids, 'A2 endpoint has different test IDs')
    return saved.prediction.to_numpy()


def fit_partition(folder, dataset, split, audit, a2_scores, repair_table, output, evidence):
    data, train, test, matrices, original = prepare_partition(folder, dataset, split, audit, evidence)
    ids = test.id.tolist()
    manifest = {(r['seed'], r['budget'], r['representation'], r['method']): r
                for r in evidence.json(folder / 'predictions_manifest.json')}
    records, transitions_all = [], []
    for seed in SEEDS:
        identity = {'dataset': dataset, 'split_seed': split, 'seed': seed, 'budget': BUDGET}
        c_value, paid_hash, gold, targets, transitions, controls, hashes = prepare_cell(
            folder, seed, train, original, repair_table.loc[(dataset, split, seed, BUDGET)], evidence)
        prefix = output / f'{dataset}_{split}'
        prefix.mkdir(exist_ok=True)
        prediction_file = prefix / f'seed_{seed}_predictions.csv'
        predictions, details = {'id': ids}, []
        cell_records = []
        for rep, weighting, arm in product(REPS, WEIGHTINGS, ARMS):
            arrays, detail = targets[(weighting, arm)]
            prediction, trained = fit_targets(*matrices[rep], arrays, detail, gold, c_value)
            require(trained['classifier_status'] in ('fitted', 'fitted_with_warnings'), 'LR fit missing')
            column = f'{rep}__{weighting}__{arm}'
            predictions[column] = prediction
            record = {**identity, 'representation': rep, 'weighting': weighting, 'arm': arm,
                      'C': c_value, 'paid_ids_sha256': paid_hash, 'column': column}
            details.append({**record, **trained})
            if weighting == 'class_balanced' and arm in ENDPOINTS:
                method = ENDPOINTS[arm]
                key = (seed, BUDGET, rep, method)
                row = a2_scores.loc[(dataset, split, *key)]
                expected = reference(row, manifest[key], hashes, c_value, paid_hash, ids, evidence)
                require(np.array_equal(prediction, expected), f'A2 prediction parity failed: {record}')
                record['a2_prediction_sha256'] = row.prediction_sha256
                record['a2_macro_f1'] = float(row.macro_f1)
            cell_records.append(record)
        pd.DataFrame(predictions).to_csv(prediction_file, index=False)
        digest = file_hash(prediction_file)
        records.extend({**row, 'prediction_file': prediction_file.relative_to(output).as_posix(),
                        'prediction_sha256': digest} for row in cell_records)
        save_json(prefix / f'seed_{seed}_training.json',
                  {'transitions': transitions, 'weight_controls': controls, 'models': details})
        transitions_all.append({**identity, 'C': c_value, 'paid_ids_sha256': paid_hash,
                                **{k: v for k, v in transitions.items() if isinstance(v, int)},
                                'uniform_old_label_controls': sum(
                                    c['identical_positions_and_weights']
                                    for c in controls['uniform_old_label_controls'])})
        print(f'{dataset} / {split} / seed {seed}: 16 fits, 4 A2 parity checks', flush=True)
    return data, ids, records, transitions_all


def score_partitions(partitions, output):
    rows = []
    for data, ids, records, _ in partitions:
        truth = read_test_truth(data, ids)
        by_file = pd.DataFrame(records).groupby('prediction_file', sort=False)
        for path, group in by_file:
            require(group.prediction_sha256.nunique() == 1
                    and file_hash(output / path) == group.prediction_sha256.iloc[0],
                    'Prediction bundle changed before scoring')
            saved = pd.read_csv(output / path, dtype={'id': str})
            require(saved.id.tolist() == ids and len(group) == 16, 'Saved prediction grid differs')
            for row in group.to_dict('records'):
                values = metrics(truth, saved[row['column']].to_numpy())
                expected = row.pop('a2_macro_f1')
                if pd.notna(expected):
                    require(abs(values['macro_f1'] - expected) < TOL, 'A2 macro-F1 parity failed')
                rows.append({**row, **values})
    return pd.DataFrame(rows)


def contrasts(scores):
    strata = ['dataset', 'representation', 'weighting', 'budget']
    paired = scores.pivot(index=[*strata, 'split_seed', 'seed'], columns='arm', values='macro_f1')
    paired = paired.rename(columns={'original': 'F00', 'old_only': 'F10', 'new_only': 'F01', 'full': 'F11'})
    paired['old_only_delta'] = paired.F10 - paired.F00
    paired['new_only_delta'] = paired.F01 - paired.F00
    paired['old_given_new_delta'] = paired.F11 - paired.F01
    paired['new_given_old_delta'] = paired.F11 - paired.F10
    paired['interaction'] = paired.old_given_new_delta - paired.old_only_delta
    paired['full_delta'] = paired.F11 - paired.F00
    require(np.allclose(paired.full_delta, paired.old_only_delta + paired.new_only_delta
                        + paired.interaction, atol=TOL, rtol=0), 'Factorial decomposition failed')
    paired = paired.reset_index()
    summary = []
    for columns in (strata + ['split_seed'], strata):
        for keys, group in paired.groupby(columns, sort=True):
            for contrast in paired.columns.difference([*strata, 'split_seed', 'seed'], sort=False):
                values = group[contrast]
                summary.append({**dict(zip(columns, keys)), 'split_seed': keys[-1] if len(keys) == 5 else 'both',
                                'measure': contrast, 'n_pairs': len(group), 'mean': values.mean(),
                                'sample_sd': values.std(ddof=1), 'negative': int((values < -TOL).sum()),
                                'zero': int((values.abs() <= TOL).sum()),
                                'positive': int((values > TOL).sum())})
    return paired, pd.DataFrame(summary)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'a2-report', 'output', 'report'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args(argv)
    source, a2_report = (repo_path(p, root=ROOT) for p in (args.source, args.a2_report))
    output, report = args.output.resolve(), args.report.resolve()
    require(output != report and output not in report.parents and report not in output.parents,
            'Use separate run and report folders')
    for path in (output, report):
        require(not path.exists() or (path.is_dir() and not any(path.iterdir())), f'Use a fresh folder: {path}')
    for path in (output, report):
        path.mkdir(parents=True, exist_ok=True)
    evidence = Evidence()
    audit = load_a2_audit(a2_report, evidence)
    tables = []
    for filename, columns in (
        ('model_scores.csv', ['dataset', 'split_seed', 'seed', 'budget', 'representation', 'method']),
        ('repair_outcomes.csv', ['dataset', 'split_seed', 'seed', 'budget']),
    ):
        path = a2_report / filename
        evidence.check(path)
        tables.append(pd.read_csv(path).set_index(columns, verify_integrity=True))
    for name in ('run_repair_mechanism.py', 'run_full_gold_reference.py', 'run_repair_sensitivity.py',
                 'verify_robustness_extension.py'):
        evidence.check(ROOT / 'project' / name)
    save_json(output / 'environment.json', environment_record())
    save_json(output / 'status.json', {'status': 'running'})
    with threadpool_limits(limits=1):
        partitions = [fit_partition(source / f'{task}_{split}', task, split, audit, *tables, output, evidence)
                      for task, split in product(TASKS, SPLITS)]
    records = [row for part in partitions for row in part[2]]
    require(len(records) == 320 and sum('a2_prediction_sha256' in r for r in records) == 80,
            'Incomplete model grid or A2 parity checks')
    save_json(output / 'predictions_manifest.json', records)
    save_json(output / 'evaluation_boundary.json',
              {'saved_before_reading_holdout_labels': len(records), 'new_label_queries': 0})
    scores = score_partitions(partitions, output)
    paired, summary = contrasts(scores)
    transitions = pd.DataFrame([row for part in partitions for row in part[3]])
    require((len(paired), len(summary), len(transitions)) == (80, 240, 20), 'Incomplete report grid')
    for path, expected in list(evidence.hashes.items()):
        evidence.check(path, expected)
    for name, table in [('model_scores', scores), ('paired_contrasts', paired),
                        ('contrast_summary', summary), ('training_transitions', transitions)]:
        table.to_csv(report / f'{name}.csv', index=False)
    verification = {
        'status': 'passed', 'budget': BUDGET, 'datasets': list(TASKS), 'split_seeds': list(SPLITS),
        'query_seeds': list(SEEDS), 'classifier_fits': len(scores), 'a2_exact_prediction_parities': 80,
        'paired_blocks': len(paired), 'training_cells': len(transitions),
        'fixed_support_and_weight_old_label_checks': int(transitions.uniform_old_label_controls.sum()),
        'new_label_queries': 0, 'development_follow_up': True, 'runner_sha256': file_hash(Path(__file__)),
        'input_sha256': evidence.hashes,
        'report_sha256': {p.name: file_hash(p) for p in sorted(report.glob('*.csv'))},
        'prediction_manifest_sha256': file_hash(output / 'predictions_manifest.json'),
    }
    save_json(report / 'verification.json', verification)
    save_json(output / 'status.json', {'status': 'completed', 'classifier_fits': len(scores)})
    print('Passed: 320 scored fits, 80 exact A2 endpoint parities, 80 paired blocks', flush=True)


if __name__ == '__main__':
    main()
