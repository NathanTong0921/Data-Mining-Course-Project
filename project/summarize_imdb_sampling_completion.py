"""Audit and combine the frozen six-policy IMDb sampling comparison.

No fitting, rule repair or selection occurs here. Random controls are reused
from A2, while active and revised sampling keep their original sealed outputs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from project.portable_paths import project_paths, verify_source_fingerprints
from project.summarize_sampling_revision import (
    RunAudit, aggregate, paired_table, score, require, read, sha, value_sha,
    normalize_row, METRICS, METHODS, ORACLE,
)
from project.verify_robustness_extension import verify as verify_a2

ROOT = Path(__file__).resolve().parents[1]
MAIN = ('random', 'disagreement_diversity', 'direct_uncertainty', 'predicted_stratified')
SEEDS = (1, 2, 3, 4, 5)
BUDGETS = (20, 50, 100, 150)


def complete_grid(rows):
    expected = {(p, s, b, m) for p in MAIN + ORACLE for s in SEEDS for b in BUDGETS for m in METHODS}
    actual = {(r['policy'], r['seed'], r['budget'], r['method']) for r in rows}
    require(actual == expected and len(rows) == len(expected), 'Incomplete or duplicate six-policy grid')


def report_text(summary, diagnoses, warning_count):
    labels = {'random': 'Random', 'disagreement_diversity': 'Disagreement + diversity',
              'direct_uncertainty': 'Uncertainty', 'predicted_stratified': 'Predicted-class stratification',
              'oracle_true_stratified': 'Oracle: true class', 'oracle_paper_feedback': 'Oracle: original prediction correct/incorrect'}
    lines = ['# IMDb query strategy comparison', '',
             'The first grouped split covers six strategies, five seeds and budgets of 20, 50, 100 and 150 labels. '
             'The four budget-matched strategies cover 80 conditions and the two oracle comparisons cover 40. '
             'Each condition saves four prediction sets, giving 480 model records.', '',
             'This extension adds 40 active and 60 stratified/oracle conditions and reuses 20 verified A2 random conditions. '
             'Original Snorkel and zero-query Weak LR are reported separately.', '',
             'The four budget-matched policies start with the same 20 random labels and add batches of ten. Within each policy, '
             'Direct, Weak+Gold, Repair+Gold and repaired Snorkel share the feedback. All three logistic regressions use word '
             'unigram and bigram TF-IDF and share C selected on queried labels.', '',
             'Oracles inspect the true labels of all training texts or all texts that the original rules cover. Feedback counts '
             'only the selected texts. The table also lists how many labels were inspected. Oracle scores are reported separately.', '',
             '## 150 selected labels, mean across five seeds', '',
             'Strategies can select different examples, so their Direct scores can differ. F1 is macro-F1 on the full test set. '
             'An abstention counts as a miss for the true class.', '']
    for regime, heading in [('budget_matched', 'Budget-matched comparisons'), ('oracle_diagnostic', 'Oracle comparisons')]:
        lines += ['### ' + heading, '',
                  '| Query strategy | Labels inspected | Repaired Snorkel | Direct LR | Weak+Gold | Repair+Gold | R−W |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for _, row in summary.loc[(summary.budget == 150) & (summary.comparison_regime == regime)].iterrows():
            lines.append(f"| {labels[row.policy]} | {int(row.truth_inspected_count)} | {row.snorkel_repaired_mean:.4f} | "
                         f"{row.direct_mean:.4f} | {row.weak_gold_mean:.4f} | {row.repair_gold_mean:.4f} | "
                         f"{row.repair_gold_minus_weak_gold_mean:+.4f} |")
        lines.append('')
    counts = diagnoses.status.value_counts().to_dict()
    lines += ['## Execution and verification', '',
              'Repair outcomes: ' + ', '.join(f'{key}: {value}' for key, value in sorted(counts.items())) + '. '
              'Scores include timeouts, partial repairs and fallbacks. Incomplete attempts do not count as additional seeds.', '',
              f'Among 360 logistic regression fits using queried labels, {warning_count} recorded convergence warnings. '
              'Checks cover source and data hashes, completion records, query order and cost, shared starting labels, prediction IDs and recomputed metrics.', '',
              '- [Model scores per seed](model_scores.csv), [paired differences](paired_changes.csv), [zero-query references](zero_query_references.csv).',
              '- [Budget-matched means](main_summary_means.csv), [oracle means](oracle_summary_means.csv).',
              '- [Budget-matched means and SDs](main_summary.csv), [oracle means and SDs](oracle_summary.csv).',
              '- [Repair outcomes](repair_status_counts.csv), [selected attempts](selected_attempt_diagnostics.csv), '
              '[classifier warnings](classifier_warning_audit.csv), [verification](verification.json).', '',
              'All five seeds share a previously inspected test set. Sample SD describes variation under these policies, '
              'rules, representations and classifiers.', '']
    return '\n'.join(lines)


def summarize(random, active, revision, output):
    paths = project_paths(ROOT)
    random, active, revision = [paths.resolve(p, must_exist=True) for p in (random, active, revision)]
    output = paths.resolve(output)
    require(not output.exists(), 'Use a fresh report directory')
    fingerprints, records, provenance, cold, baselines = {}, [], [], {}, {}
    repair_diagnostics, fit_warnings = [], []
    truth_file = paths.resolve('data/imdb.csv', must_exist=True)
    truth = pd.read_csv(truth_file, usecols=['id', 'label'], dtype={'id': str}).set_index('id')
    require(truth.index.is_unique, 'Repeated data IDs')

    def record(path, expected=None):
        key, digest = paths.serialize(path), sha(path)
        require(expected is None or expected == digest, 'Artifact hash mismatch: ' + key)
        require(key not in fingerprints or fingerprints[key] == digest, 'Artifact changed: ' + key)
        fingerprints[key] = digest
        return key

    def load(path):
        record(path)
        return read(path)

    record(truth_file)
    canonical_split = load(random / 'split.json')
    test_ids, train_ids = canonical_split['test_ids'], canonical_split['train_ids']
    positions = {sid: p for p, sid in enumerate(train_ids)}
    test_truth = truth.loc[test_ids, 'label'].to_numpy()

    def append(row, predpath, selected, origin):
        row = dict(row)
        if row.get('historical_prediction_file'):
            row['historical_prediction_file'] = paths.serialize(row['historical_prediction_file'])
        predpath = paths.resolve(predpath, must_exist=True)
        key = record(predpath, row['prediction_sha256'])
        prediction = pd.read_csv(predpath, dtype={'id': str})
        require(prediction.id.tolist() == test_ids, 'Test order differs')
        measured = score(test_truth, prediction.prediction.to_numpy())
        for metric in METRICS:
            field = 'global_accuracy' if metric == 'accuracy' and 'accuracy' not in row else metric
            if field in row:
                require(abs(measured[metric] - float(row[field])) < 1e-12, 'Saved metric differs: ' + metric)
        if not row['budget']:
            method = row['method']
            values = prediction.prediction.tolist()
            if method in baselines:
                require(baselines[method]['values'] == values, 'Zero-query baseline predictions differ')
            else:
                baselines[method] = {'values': values, 'row': {**row, **measured, 'prediction_file': key}}
            return
        require(len(selected) == row['budget'] and len(set(selected)) == row['budget'], 'Bad feedback count')
        require(row['paid_ids_sha256'] == value_sha(selected), 'Paid IDs differ')
        if row['method'] == 'repaired':
            repair_path = predpath.parent / 'repair.json'
            diagnosis = load(repair_path)
            diagnosis = diagnosis.get('repair', diagnosis)
            require(diagnosis['status'] == row['repair_status'], 'Repair status differs from selected attempt')
            fields = ('status', 'rule_count', 'nodes_before_total', 'nodes_after_total', 'target_match_rate',
                      'target_mismatch_count', 'requested_flip_realization_rate', 'actual_output_flips',
                      'requested_output_flips', 'repair_seconds', 'tree_seconds', 'total_seconds',
                      'fallback_reason', 'error', 'repair_error_type')
            repair_diagnostics.append({k: row[k] for k in ('dataset', 'split_seed', 'policy', 'seed', 'budget')} |
                                      {k: diagnosis.get(k) for k in fields} |
                                      {'selected_attempt': paths.serialize(predpath.parent),
                                       'repair_record': paths.serialize(repair_path),
                                       'repair_record_sha256': sha(repair_path),
                                       'solver_status': diagnosis.get('solver', {}).get('status')})
        else:
            warnings = row.get('convergence_warnings')
            if origin == random:
                detail = load(predpath.parent / f"tfidf_{row['method'].replace('+', '_')}_training.json")
                warnings = detail['convergence_warnings']
            require(isinstance(warnings, list), 'Missing classifier warning record')
            fit_warnings.append({k: row[k] for k in ('policy', 'seed', 'budget', 'method')} |
                                {'warning_count': len(warnings), 'warnings': json.dumps(warnings, ensure_ascii=False)})
        if row['policy'] in MAIN:
            require(cold.setdefault(row['seed'], selected[:20]) == selected[:20], 'Main cold starts differ')
            normalized = {**row, 'fair_query_budget': True, 'selected_feedback_count': row['budget'],
                          'truth_inspected_count': row['budget'], 'comparison_regime': 'budget_matched'}
            require(row['query_count'] == row['budget'], 'Main budget mismatch')
        else:
            normalized = normalize_row(row, legacy=False)
        records.append({**normalized, **measured, 'source_run': paths.serialize(origin),
                        'prediction_file': key, 'provenance': 'A2_random_reused' if origin == random else 'IMDb_sampling_run'})

    # A2 independently checks all source/input/checkpoint hashes, ordered paid
    # prefixes, source/class weights, per-row predictions and summary metrics.
    a2_check = verify_a2(random)
    provenance.append({'kind': 'A2_random_reused', **a2_check})
    a2_config = load(random / 'config.json')
    for name in ('input_fingerprints.json', 'predictions_manifest.json', 'status.json', 'results.json'):
        record(random / name)
    require(a2_config['dataset'] == 'imdb' and a2_config['split_seed'] == 20261012, 'Wrong A2 dataset/split')
    for row in load(random / 'results.json'):
        if row['representation'] == 'minilm':
            continue
        selected = []
        if row['budget']:
            cell = random / f"seed_{row['seed']}/budget_{row['budget']}"
            paid = load(cell / 'paid_prefix.json')['entries']
            selected = [r['id'] for r in paid]
        append(row, row['prediction_file'], selected, random)

    for kind, run in (('active', active), ('revision', revision)):
        config, split, status = [load(run / n) for n in ('config.json', 'split.json', 'status.json')]
        require(status['status'] == 'completed', 'Incomplete ' + kind + ' source')
        require(all(split[key] == canonical_split[key] for key in ('split_seed', 'train_ids', 'test_ids')),
                'Source split differs')
        require(load(run / 'verification.json')['status'] == 'passed', 'Source audit not passed')
        require(config['identity']['dataset'] == 'imdb' and config['identity']['data_sha256'] == sha(truth_file), 'Wrong data')
        sources = verify_source_fingerprints(config['identity']['source_sha256'], root=ROOT)
        for name in sources:
            record(paths.resolve(name))
        audit = RunAudit(paths, run, kind == 'active', split, truth, 'imdb', fingerprints)
        if kind == 'active':
            for policy in ('disagreement_diversity', 'direct_uncertainty'):
                for seed in SEEDS:
                    ledger = audit.ledger(policy, seed)
                    require(len(ledger) == 150, 'Incomplete active ledger')
                    acquired = []
                    folder = run / f'policy_{policy}/seed_{seed}/acquisition'
                    for decision_path in sorted(folder.glob('batch_*.json')):
                        decision = load(decision_path)
                        receipt = load(decision_path.with_name(decision_path.name.replace('batch_', 'receipt_')))
                        require(decision['saved_before_query'] and decision['paid_ids_before'] == acquired,
                                'Active selection/payment boundary differs')
                        require(receipt['decision_sha256'] == sha(decision_path)
                                and receipt['selected_ids'] == decision['selected_ids']
                                and receipt['diagnostic_after_payment'], 'Active receipt differs')
                        require(decision['selected_positions'] == [positions[sid] for sid in decision['selected_ids']],
                                'Active selection positions differ')
                        acquired += decision['selected_ids']
                    require(acquired == [entry['id'] for entry in ledger], 'Active decisions/ledger order differs')
        original_cache = np.load(random / 'baseline/train_baseline_labels.npz', allow_pickle=False)
        try:
            require(original_cache['ids'].tolist() == train_ids and np.array_equal(original_cache['weak_labels'], audit.original),
                    'Original weak-label arrays differ across routes')
        finally:
            original_cache.close()
        all_rows = load(run / 'results.json')
        for row in all_rows:
            if not row['budget']:
                sealed, files = audit.seal(run / 'baseline')
                baseline_rows = {r['method']: r for r in sealed['rows']}
                require(row['method'] in baseline_rows, 'Baseline not sealed')
                audit.prediction(row, baseline_rows[row['method']], files)
                append(row, audit.pred_path(row), [], run)
                continue
            policy, seed, budget = row['policy'], row['seed'], row['budget']
            if kind == 'revision':
                sealed_rows, files, selected = audit.cell(row)
                audit.prediction(row, sealed_rows[row['method']], files)
            else:
                require(policy in ('disagreement_diversity', 'direct_uncertainty'), 'Unexpected active policy')
                ledger = audit.ledger(policy, seed)
                selected = [entry['id'] for entry in ledger[:budget]]
                folder = run / f'policy_{policy}/seed_{seed}/budget_{budget}'
                sealed, files = audit.seal(folder)
                require(sealed['paid_ids_sha256'] == value_sha(selected), 'Active seal prefix differs')
                sealed_rows = {r['method']: r for r in sealed['rows']}
                require(set(sealed_rows) == set(METHODS), 'Active cell incomplete')
                audit.prediction(row, sealed_rows[row['method']], files)
                attempt = audit.pred_path(row).parent
                require(all(paths.serialize(attempt / name) in files for name in ('paid_prefix.json', 'C_selection.json')),
                        'Active feedback/C selection is not sealed')
                paid, cv = load(attempt / 'paid_prefix.json'), load(attempt / 'C_selection.json')
                require([r['id'] for r in paid] == selected and cv['paid_ids'] == selected and cv['paid_count'] == budget,
                        'Active feedback/C prefix differs')
                require(cv['new_label_queries'] == 0 and cv['candidate_C'] == [100, 1000, 10000], 'Invalid active C selection')
                require(all(r['position'] == positions[r['id']] and r['label'] == truth.loc[r['id'], 'label'] for r in paid),
                        'Active paid labels/positions differ')
                if row['method'] != 'repaired':
                    require(row['C'] == cv['selected_C'], 'Active C differs between routes')
            append(row, audit.pred_path(row), selected, run)
        provenance.append({'kind': kind, 'path': paths.serialize(run), 'status': 'passed',
                           'audited_cells': len(audit.cells) if kind == 'revision' else 40})

    complete_grid(records)
    require(set(baselines) == {'original', 'Weak'}, 'Missing zero-query references')
    pairs = paired_table(records)
    summary = aggregate(pairs)
    require((summary.query_seeds == 5).all(), 'Five seeds required for every displayed mean')
    paths.verify_fingerprints(fingerprints)
    output.mkdir(parents=True)
    pd.DataFrame(records).to_csv(output / 'model_scores.csv', index=False)
    pd.DataFrame([value['row'] for value in baselines.values()]).to_csv(output / 'zero_query_references.csv', index=False)
    pairs.to_csv(output / 'paired_changes.csv', index=False)
    diagnoses = pd.DataFrame(repair_diagnostics)
    require(len(diagnoses) == 120, 'Repair diagnostic grid differs')
    diagnoses.to_csv(output / 'selected_attempt_diagnostics.csv', index=False)
    diagnoses.groupby(['policy', 'status'], dropna=False).size().rename('cells').reset_index().to_csv(
        output / 'repair_status_counts.csv', index=False)
    pd.DataFrame(fit_warnings).to_csv(output / 'classifier_warning_audit.csv', index=False)
    for name, regime in (('main_summary', 'budget_matched'), ('oracle_summary', 'oracle_diagnostic')):
        table = summary.loc[summary.comparison_regime == regime]
        table.to_csv(output / (name + '.csv'), index=False)
        columns = ['policy', 'budget', 'query_seeds', 'truth_inspected_count'] + [c for c in table if c.endswith('_mean')]
        table[columns].to_csv(output / (name + '_means.csv'), index=False)
    warning_count = sum(r['warning_count'] > 0 for r in fit_warnings)
    (output / 'README.md').write_text(report_text(summary, diagnoses, warning_count), encoding='utf-8')
    verification = {'status': 'passed', 'dataset': 'imdb', 'split_seed': 20261012, 'model_rows': len(records),
                    'paired_cells': len(pairs), 'main_cells': int((pairs.comparison_regime == 'budget_matched').sum()),
                    'oracle_cells': int((pairs.comparison_regime == 'oracle_diagnostic').sum()),
                    'zero_query_rows': len(baselines), 'seeds': list(SEEDS), 'budgets': list(BUDGETS),
                    'input_sha256': fingerprints, 'sources': provenance, 'shared_main_cold_start': True,
                    'metrics_recomputed_from_predictions': True, 'oracle_excluded_from_budget_comparison': True,
                    'classifier_models_with_convergence_warnings': warning_count,
                    'repair_diagnostic_cells': len(repair_diagnostics),
                    'limits': 'Previously inspected holdout; five query seeds share one grouped split. Random predictions are reused, not new repeats.',
                    'source_sha256': sha(__file__),
                    'output_sha256': {p.name: sha(p) for p in output.iterdir() if p.is_file()}}
    (output / 'verification.json').write_text(json.dumps(verification, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: verification[k] for k in ('status', 'model_rows', 'paired_cells', 'main_cells', 'oracle_cells')}))
    return verification


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--random', default='outputs/robustness_extension/imdb_20261012')
    parser.add_argument('--active', default='outputs/imdb_completion/active')
    parser.add_argument('--revision', default='outputs/imdb_completion/sampling')
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    return summarize(args.random, args.active, args.revision, args.output)


if __name__ == '__main__':
    main()
