"""Audit frozen B=100 training weak labels against benchmark truth, after A2 scoring."""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from project.adapter import build_rules
from project.budget_repair import decision_path
from project.encode_minilm import list_hash
from project.portable_paths import repo_path
from project.replay_class_balanced import balanced_training_targets
from project.run_downstream_repair_ablation import sealed_files
from project.run_experiments import clean_text
from project.run_robustness_extension import Evidence, load_cache, require


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = {
    ('agnews', 20261012): 'agnews_budget_v2_random_s123_20261102',
    ('agnews', 20261104): 'agnews_split_20261104',
    ('imdb', 20261012): 'imdb_budget_v2_random_s123_20261106',
}
REFERENCE = ROOT / 'reports/downstream_repair_ablation_20261116'
LABEL_NAMES = {'agnews': ['Sci/Tech', 'Business'], 'imdb': ['Negative', 'Positive']}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def error_mass(weak, gold, method, training_detail):
    positions, _, weights, detail = balanced_training_targets(weak, gold, method)
    mass = np.zeros(len(weak))
    start = detail['n_gold']
    mass[positions[start:]] = weights[start:]
    require(start == 100 and np.isclose(mass.sum(), .5) and
            np.isclose(weights.sum(), 1) and not mass[list(gold)].any(),
            'Unexpected A2 supervision weights')
    if training_detail is not None:
        actual = training_detail['source_class_counts_and_weights']['weak']
        expected = detail['source_class_counts_and_weights']['weak']
        require(all(np.isclose(actual[k], expected[k]) for k in ('class_0', 'class_1',
                'class_0_weight', 'class_1_weight')), 'A2 weights do not match the audit')
    return mass


def measures(y, old, new, eligible, old_mass, new_mass):
    both = eligible & (old >= 0) & (new >= 0)
    flips = both & (old != new)
    added = eligible & (old < 0) & (new >= 0)
    lost = eligible & (old >= 0) & (new < 0)
    ow = eligible & (old >= 0) & (old != y)
    nw = eligible & (new >= 0) & (new != y)
    fixed, introduced = (flips & (new == y)).sum(), (flips & (old == y)).sum()
    require(fixed + introduced == flips.sum(), 'Flips do not partition by correctness')
    require(nw.sum() - ow.sum() == introduced - fixed + (added & nw).sum() - (lost & ow).sum(),
            'Error counts do not reconcile')
    old_error, new_error = old_mass[ow].sum(), new_mass[nw].sum()
    return dict(eligible=eligible.sum(), old_covered=(eligible & (old >= 0)).sum(),
                repaired_covered=(eligible & (new >= 0)).sum(), flips=flips.sum(),
                wrong_to_right=fixed, right_to_wrong=introduced,
                fixed_fraction_of_flips=fixed / flips.sum() if flips.any() else np.nan,
                coverage_lost=lost.sum(), new_coverage=added.sum(),
                newly_covered_correct=(added & (new == y)).sum(),
                newly_covered_wrong=(added & (new != y)).sum(),
                new_coverage_accuracy=(added & (new == y)).sum() / added.sum() if added.any() else np.nan,
                old_wrong=ow.sum(), repaired_wrong=nw.sum(), old_error_mass=old_error,
                repaired_error_mass=new_error, delta_error_mass=new_error - old_error,
                repaired_error_mass_on_new_coverage=new_mass[added & nw].sum())


def example(dataset, records, old, new, old_votes, new_votes, unpaid, cell):
    """Fixed first eligible train ID in lexical order for each predeclared direction."""
    y = records.label.to_numpy()
    fixed = dataset == 'agnews'
    candidates = np.flatnonzero(unpaid & (old >= 0) & (new >= 0) & (old != new)
                                & ((new == y) == fixed) & (old_votes != new_votes).any(axis=1))
    index = min(candidates, key=lambda i: records.index[i])
    changed = np.flatnonzero(old_votes[index] != new_votes[index])
    j = int(changed[0])
    row = SimpleNamespace(text=clean_text(records.text.iat[index]))
    rule_folder = (repo_path(read(cell / 'historical_source.json')['source'], root=ROOT)
                   if (cell / 'historical_source.json').exists() else cell)
    with (rule_folder / 'repair_execution/effective_rules.pkl').open('rb') as handle:
        repaired = pickle.load(handle)
    before = decision_path(build_rules(dataset)[j], row)
    after = decision_path(repaired[j], row)
    require(before['output'] == old_votes[index, j] and after['output'] == new_votes[index, j],
            'Case trace differs from saved vote')
    return dict(dataset=dataset, split_seed=20261012, seed=1, budget=100,
                sample_id=records.index[index], excerpt=' '.join(row.text.split()[:22]),
                label_names=LABEL_NAMES[dataset], abstain_code=-1,
                direction='wrong_to_right' if fixed else 'right_to_wrong',
                benchmark_label=int(y[index]), old_weak=int(old[index]), repaired_weak=int(new[index]),
                rule_index_zero_based=j, old_rule_path=before, repaired_rule_path=after,
                original_rule_votes=old_votes[index].tolist(), repaired_rule_votes=new_votes[index].tolist())


def audit(folder, dataset, split, archive, expected, transitions, rows, examples):
    config = read(folder / 'config.json')
    data = ROOT / 'data' / f'{dataset}.csv'
    if not archive:
        require(read(folder / 'verification.json')['status'] == 'passed' and
                read(folder / 'status.json')['status'] == 'completed', 'Finish A2 before post-hoc audit')
        require(config['dataset'] == dataset and config['split_seed'] == split and
                config['data_sha256'] == digest(data), 'A2 input mismatch')
    else:
        require(expected[f'data/{dataset}.csv'] == digest(data), 'Historical corpus mismatch')
    partition = read(folder / 'split.json')
    ids = partition['train_ids']
    require(partition['split_seed'] == split and not set(ids).intersection(partition['test_ids'])
            and len(ids) == len(set(ids)), 'Invalid training IDs')
    records = pd.read_csv(data, usecols=['id', 'label', 'text'], dtype={'id': str}).set_index(
        'id', verify_integrity=True).loc[ids]
    y = records.label.to_numpy()
    require(set(y) == {0, 1}, 'Invalid ground truth')
    base = folder if archive else folder / 'baseline'
    orig_path = base / 'train_baseline_labels.npz'
    original_votes, old = load_cache(orig_path, ids)
    hist_prefix = f'outputs/robustness_extension_a234_repro_20261114/{dataset}_{split}'
    if archive:
        require(digest(orig_path) == expected[f'{hist_prefix}/baseline/train_baseline_labels.npz'],
                'Historical baseline-label bytes differ')
    else:
        evidence = Evidence()
        require(digest(orig_path) == sealed_files(base, evidence)[orig_path],
                'A2 baseline-label bytes differ')
    for seed in range(1, 4 if archive else 6):
        cell = folder / f'seed_{seed}/budget_100'
        paid = read(cell / 'paid_prefix.json')['entries']
        selection = read(cell / 'C_selection.json')
        require([r['id'] for r in paid] == selection['paid_ids'] and
                all(ids[r['position']] == r['id'] and r['label'] == y[r['position']] for r in paid),
                'Receipt differs from training rows')
        if archive:
            ref = transitions.loc[(dataset, split, seed)]
            require(list_hash([r['id'] for r in paid]) == ref.paid_ids_sha256 and
                    selection['selected_C'] == ref.C, 'Historical paid IDs/C differ')
        gold = {r['position']: r['label'] for r in paid}
        require(len(gold) == 100 == len(paid), 'Wrong number of unique paid rows')
        unpaid = np.ones(len(y), dtype=bool)
        unpaid[list(gold)] = False
        new_path = cell / 'train_repaired_labels.npz'
        if archive:
            require(digest(new_path) == expected[f'{hist_prefix}/seed_{seed}/budget_100/train_repaired_labels.npz'],
                    'Historical repaired-label bytes differ')
        else:
            seal = sealed_files(cell, evidence)
            for item in (new_path, cell / 'paid_prefix.json', cell / 'C_selection.json',
                         cell / 'tfidf_Weak_Gold_training.json', cell / 'tfidf_Repair_Gold_training.json'):
                require(digest(item) == seal[item], f'A2 cell changed: {item}')
        votes, new = load_cache(new_path, ids)
        require(original_votes.shape == votes.shape and np.isin(old, [-1, 0, 1]).all()
                and np.isin(new, [-1, 0, 1]).all(), 'Invalid labels/votes')
        masses = [error_mass(labels, gold, method, None if archive else
                             read(cell / f'tfidf_{method.replace("+", "_")}_training.json'))
                  for labels, method in ((old, 'Weak+Gold'), (new, 'Repair+Gold'))]
        for label in ('all', 0, 1):
            active = unpaid if label == 'all' else unpaid & (y == label)
            rows.append(dict(source='nov16_exact_subset' if archive else 'fresh', dataset=dataset,
                             split_seed=split, seed=seed, budget=100, true_class=str(label),
                             **measures(y, old, new, active, *masses)))
        if not archive and seed == 1 and split == 20261012:
            examples.append(example(dataset, records, old, new, original_votes, votes, unpaid, cell))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('outputs/followup_a2'))
    parser.add_argument('--report', type=Path, default=Path('reports/repair_followup'))
    args = parser.parse_args()
    expected = read(REFERENCE / 'verification.json')['input_sha256']
    transitions = pd.read_csv(REFERENCE / 'training_transitions.csv').set_index(['dataset', 'split_seed', 'seed'])
    rows, cases = [], []
    for dataset in ('agnews', 'imdb'):
        for split in (20261012, 20261104):
            audit((ROOT / args.source / f'{dataset}_{split}').resolve(), dataset, split, False, expected, transitions, rows, cases)
            if (dataset, split) in ARCHIVE:
                audit(ROOT / 'outputs' / ARCHIVE[dataset, split], dataset, split, True, expected, transitions, rows, cases)
    detail = pd.DataFrame(rows)
    require(len(detail) == 29 * 3 and len(cases) == 2, 'Incomplete audit')
    indices = ['source', 'dataset', 'split_seed', 'seed', 'budget']
    tally = detail.set_index(indices + ['true_class'])
    for key in ('wrong_to_right', 'right_to_wrong', 'new_coverage', 'old_error_mass', 'repaired_error_mass'):
        by_class = tally[key].unstack()
        require(np.allclose(by_class['all'], by_class['0'] + by_class['1']), 'Class totals differ')
    metrics = detail.columns.drop([*indices, 'true_class']).tolist()
    summary = detail.groupby(['source', 'dataset', 'true_class']).agg(
        n_cells=('seed', 'size'), **{key: (key, 'mean') for key in metrics}).reset_index()
    report = ROOT / args.report
    report.mkdir(parents=True, exist_ok=True)
    detail.to_csv(report / 'error_cells.csv', index=False, float_format='%.8f')
    summary.to_csv(report / 'error_summary.csv', index=False, float_format='%.8f')
    (report / 'error_cases.json').write_text(json.dumps(cases, indent=2) + '\n', encoding='utf-8')
    print(summary.loc[summary.true_class == 'all'].to_string(index=False))


if __name__ == '__main__':
    main()
