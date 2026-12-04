"""Summarize completed, audited IMDb extensions without fitting or label access.

The aggregate checks full grids and report integrity, then computes five-seed
means and budget-curve areas. Per-run independent prediction audits remain the
source of metric validation. Historical SMS/AG reports are not modified.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
import statistics

from project.portable_paths import repo_path, repo_relative, artifact_path
from project import summarize_label_efficiency as efficiency

SEEDS = (1, 2, 3, 4, 5)
BUDGETS = (20, 50, 100, 150)
MAIN = ('random', 'disagreement_diversity', 'direct_uncertainty', 'predicted_stratified')
ORACLE = ('oracle_true_stratified', 'oracle_paper_feedback')
METHODS = ('repaired', 'Direct', 'Weak+Gold', 'Repair+Gold')
ARMS = ('original', 'old_only', 'new_only', 'full')
WEIGHTS = ('class_balanced', 'uniform_weak')
REPS = ('tfidf', 'minilm')
CS = (100, 1000, 10000)
SPLITS = (20261012, 20261104)
NAMES = {kind: f'imdb_{kind}_completion'
         for kind in ('sampling', 'mechanism', 'parameter', 'full_gold', 'cost')}
RECOVERY = 'outputs/imdb_completion/sampling_handshake_recovery'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(repo_path(path).read_bytes()).hexdigest()


def integer(value):
    return efficiency.integral(value)


def boolean(value):
    require(value in (True, False, 'True', 'False', 'true', 'false'), 'Invalid boolean')
    return value in (True, 'True', 'true')


def scored(rows):
    result = []
    for raw in rows:
        row = dict(raw)
        require(row['dataset'] == 'imdb', 'Unexpected dataset')
        for key in ('seed', 'budget', 'split_seed', 'C'):
            if key in row and row[key] not in ('', None):
                row[key] = integer(row[key])
        row['macro_f1'] = float(row['macro_f1'])
        require(math.isfinite(row['macro_f1']) and 0 <= row['macro_f1'] <= 1, 'Invalid macro-F1')
        result.append(row)
    return result


def exact_grid(rows, keys, dimensions):
    expected = set(itertools.product(*dimensions))
    actual = [tuple(row[k] for k in keys) for row in rows]
    require(len(actual) == len(expected) and set(actual) == expected,
            'Incomplete, duplicate or unexpected experiment grid')


def five_seed_means(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    require(bool(groups), 'No completed summary groups')
    result = []
    for key, group in sorted(groups.items()):
        require(sorted(row['seed'] for row in group) == list(SEEDS), 'Exactly five distinct seeds required')
        values = [row['macro_f1'] for row in group]
        result.append({**dict(zip(keys, key)), 'query_seeds': 5,
                       'macro_f1_mean': statistics.mean(values), 'macro_f1_sd': statistics.stdev(values)})
    return result


def sampling_tables(rows):
    rows = scored(rows)
    exact_grid(rows, ('policy', 'seed', 'budget', 'method'), (MAIN + ORACLE, SEEDS, BUDGETS, METHODS))
    for row in rows:
        require(row['split_seed'] == 20261012, 'Unexpected sampling split')
        require(row['representation'] == ('snorkel' if row['method'] == 'repaired' else 'tfidf'),
                'Unexpected sampling representation')
        main = row['policy'] in MAIN
        require(boolean(row['fair_query_budget']) == main, 'Oracle/main budget regimes mixed')
        require(integer(row['selected_feedback_count']) == row['budget'], 'Wrong feedback count')
        count = integer(row['truth_inspected_count'])
        require(count == row['budget'] if main else count > row['budget'], 'Wrong inspected-label count')
    for policy in ORACLE:
        require(len({integer(r['truth_inspected_count']) for r in rows if r['policy'] == policy}) == 1,
                'Oracle must record its full fixed training-pool inspection cost')
    means = five_seed_means(rows, ('policy', 'budget', 'method'))
    main_rows = [{**row, 'study': 'IMDb_sampling_completion'} for row in rows if row['policy'] in MAIN]
    curves = efficiency.curve_areas(main_rows)
    pairs = efficiency.paired_areas(curves)
    require(len(curves) == 80 and len(pairs) == 20, 'Incomplete main-policy AUC grid')
    summary = efficiency.summarize(curves,
        ('study', 'dataset', 'split_seed', 'policy', 'representation', 'method'), ['normalized_auc'])
    paired_summary = efficiency.summarize(pairs,
        ('study', 'dataset', 'split_seed', 'policy', 'representation'),
        ['repair_minus_weak_gold', 'repair_minus_direct', 'weak_gold_minus_direct', 'snorkel_repaired_minus_direct'])
    effects = efficiency.policy_differences(curves, ['normalized_auc'],
        ('study', 'dataset', 'split_seed', 'seed', 'representation', 'method'))
    effect_summary = efficiency.summarize(effects,
        ('study', 'dataset', 'split_seed', 'policy', 'representation', 'method'), ['normalized_auc_minus_random'])
    interactions = efficiency.policy_differences(pairs,
        ['repair_minus_weak_gold', 'repair_minus_direct', 'snorkel_repaired_minus_direct'],
        ('study', 'dataset', 'split_seed', 'seed', 'representation'))
    interaction_summary = efficiency.summarize(interactions,
        ('study', 'dataset', 'split_seed', 'policy', 'representation'),
        ['repair_minus_weak_gold_minus_random', 'repair_minus_direct_minus_random',
         'snorkel_repaired_minus_direct_minus_random'])
    require(all(row['n_seeds'] == 5 for group in (summary, paired_summary, effect_summary, interaction_summary)
                for row in group), 'Incomplete AUC seeds')
    for row in means:
        main = row['policy'] in MAIN
        count = {integer(r['truth_inspected_count']) for r in rows
                 if r['policy'] == row['policy'] and r['budget'] == row['budget']}
        require(len(count) == 1, 'Inspection cost varies within summary group')
        row.update(comparison_regime='budget_matched' if main else 'oracle_diagnostic',
                   fair_query_budget=main, truth_inspected_count=count.pop())
    tables = {'sampling_main_five_seed_means.csv': [r for r in means if r['policy'] in MAIN],
              'sampling_oracle_five_seed_means.csv': [r for r in means if r['policy'] in ORACLE],
              'auc_per_seed.csv': curves,
              'auc_summary.csv': summary, 'paired_auc_per_seed.csv': pairs,
              'paired_auc_summary.csv': paired_summary, 'policy_auc_effects_per_seed.csv': effects,
              'policy_auc_summary.csv': effect_summary, 'policy_interactions_per_seed.csv': interactions,
              'policy_interaction_summary.csv': interaction_summary}
    return rows, tables


def require_completed(audit, status=None):
    require(audit.get('status') == 'passed', 'Input has not passed independent verification')
    if status is not None:
        require(status.get('status') == 'completed', 'Partial/running input cannot be summarized as complete')


def repair_outcomes(model_rows, diagnostics, *, cost=False):
    """Count one selected repair attempt per condition, never per model/stage."""
    dimensions = (MAIN[:3], (1,), (50,150)) if cost else (MAIN+ORACLE, SEEDS, BUDGETS)
    normalized = []
    allowed = ('repaired', 'partial_target_realization', 'fallback_original')
    for raw in diagnostics:
        row = {**raw, 'seed':integer(raw['seed']), 'budget':integer(raw['budget']),
               'status':raw['repair_status'] if cost else raw['status']}
        require(row['status'] in allowed, 'Unknown selected repair status')
        row['fallback_reason'] = (raw.get('repair_fallback_reason') if cost else raw.get('fallback_reason')) or ''
        row['error_type'] = raw.get('repair_error_type') or ''
        if row['status'] == 'fallback_original':
            require(bool(row['fallback_reason'] or row['error_type']), 'Fallback reason must be disclosed')
        normalized.append(row)
    exact_grid(normalized, ('policy','seed','budget'), dimensions)
    selected = model_rows if cost else [r for r in model_rows if r['method']=='repaired']
    if not cost:
        exact_grid(selected, ('policy','seed','budget'), dimensions)
    indexed = {(r['policy'],r['seed'],r['budget']):r for r in normalized}
    for row in selected:
        key = (row['policy'],integer(row['seed']),integer(row['budget']))
        require(key in indexed and row['repair_status']==indexed[key]['status'],
                'Prediction/repair diagnostic status mismatch')
    counts = []
    for policy in dimensions[0]:
        group = [r for r in normalized if r['policy']==policy]
        counts.append({'policy':policy,'conditions':len(group),
                       **{status:sum(r['status']==status for r in group) for status in allowed}})
    return normalized, counts


def fallback_note(rows):
    counts = defaultdict(int)
    for row in rows:
        if row['status']=='fallback_original':
            counts[(row['policy'],row['budget'],row['fallback_reason'] or row['error_type'])] += 1
    return (', '.join(f'{p}, budget {b}, {reason}: {n} conditions' for (p,b,reason),n in sorted(counts.items()))
            if counts else 'No fallback to original rules')


def recovery_sensitivity(rows, original, recovered_cells):
    """Keep the observed run and an explicitly separate matched recovery view."""
    rows = scored(rows)
    policies = tuple(sorted({r['policy'] for r in rows}))
    require(bool(policies) and set(policies) <= set(MAIN + ORACLE), 'Unknown recovery policy')
    exact_grid(rows, ('view','policy','seed','budget','method'),
               (('as_executed','recovery_sensitivity'),policies,SEEDS,BUDGETS,METHODS))
    expected = {(r['policy'],r['seed'],r['budget'],r['method']):r for r in original}
    for row in rows:
        key = tuple(row[k] for k in ('policy','seed','budget','method'))
        require(key in expected, 'Recovery condition not in main sampling experiment')
        reference = expected[key]
        for field in ('split_seed','representation','selected_feedback_count','truth_inspected_count'):
            require(str(row[field]) == str(reference[field]), 'Recovery changed comparison regime')
        require(boolean(row['fair_query_budget']) == boolean(reference['fair_query_budget']),
                'Recovery changed budget regime')
        allowed = (row['view']=='recovery_sensitivity' and key[:3] in recovered_cells
                   and row['method'] in ('repaired','Repair+Gold'))
        if not allowed:
            require(abs(row['macro_f1']-reference['macro_f1']) < 1e-12,
                    'Recovery changed an unaffected or as-executed score')
    means = five_seed_means(rows, ('view','policy','budget','method'))
    auc_rows = []
    for view in ('as_executed','recovery_sensitivity'):
        main_rows = [{**row,'study':view} for row in rows
                     if row['view']==view and row['policy'] in MAIN]
        if main_rows:
            auc_rows.extend(efficiency.curve_areas(main_rows))
    auc_means = (efficiency.summarize(auc_rows,
        ('study','dataset','split_seed','policy','representation','method'), ['normalized_auc'])
        if auc_rows else [])
    return {'recovery_sensitivity_per_seed.csv':rows,
            'recovery_sensitivity_five_seed_means.csv':means,
            'recovery_sensitivity_auc_per_seed.csv':auc_rows,
            'recovery_sensitivity_auc_summary.csv':auc_means}


class Inputs:
    def __init__(self):
        self.hashes = {}

    def record(self, path, expected=None):
        path = repo_path(path, must_exist=True)
        key, digest = repo_relative(path), sha(path)
        require(expected is None or digest == expected, 'Changed verified input: ' + key)
        require(key not in self.hashes or self.hashes[key] == digest, 'Input changed while reading')
        self.hashes[key] = digest
        return path

    def read(self, path):
        return json.loads(self.record(path).read_text(encoding='utf-8-sig'))

    def rows(self, path):
        with self.record(path).open(encoding='utf-8-sig', newline='') as handle:
            return list(csv.DictReader(handle))

    def recovery(self, sampling):
        folder = repo_path(RECOVERY)
        audit = self.read(folder / 'verification.json')
        require_completed(audit)
        require(audit.get('input_sha256_path_base')=='repository'
                and audit.get('output_sha256_path_base')=='recovery_output'
                and repo_path(audit['output_root'])==folder, 'Unexpected recovery path bases')
        for name, digest in audit['output_sha256'].items():
            self.record(artifact_path(name, folder), digest)
        require({'affected_policies_all_seed_results.csv','recovery_plan.json','recovery_index.json'}
                <= set(audit['output_sha256']), 'Recovery score table, plan or index is not sealed')
        plan = self.read(folder / 'recovery_plan.json')
        index = self.read(folder / 'recovery_index.json')
        require(index['plan_sha256']==sha(folder/'recovery_plan.json'), 'Recovery plan binding changed')
        require(index['status'] in ('completed','unresolved_handshake_io'), 'Recovery is still incomplete')
        for path, digest in plan['input_sha256'].items():
            self.record(path, digest)
        for path, digest in audit.get('input_sha256', {}).items():
            self.record(path, digest)
        require(audit['cells']==len(index['cells'])==len(plan['cells']), 'Recovery cell count mismatch')
        accepted = {(r['policy'],integer(r['seed']),integer(r['budget'])) for r in index['cells']
                    if r['accepted_attempt']}
        rows = self.rows(folder / 'affected_policies_all_seed_results.csv')
        return recovery_sensitivity(rows, sampling, accepted), index

    def sampling_sources(self, audit):
        """Carry the sampling audit's exact input seals into the final report."""
        require_completed(audit)
        fingerprints = audit.get('input_sha256')
        require(isinstance(fingerprints, dict) and bool(fingerprints),
                'Missing sampling source input seals')
        sealed = {repo_relative(self.record(path, digest)) for path, digest in fingerprints.items()}
        sources = audit.get('sources', [])
        kinds = [source.get('kind') for source in sources]
        require(len(kinds) == 3 and set(kinds) == {'A2_random_reused', 'active', 'revision'},
                'Incomplete or duplicate sampling sources')
        for source in sources:
            path = source.get('path')
            if not path and source['kind'] == 'A2_random_reused':
                path = 'outputs/robustness_extension/imdb_20261012'
            require(bool(path), 'Missing sampling source path')
            status_path = repo_path(path) / 'status.json'
            require(repo_relative(status_path) in sealed, 'Sampling source status is not sealed')
            require_completed(source, self.read(status_path))

    def report(self, kind, filename):
        folder = repo_path('reports/' + NAMES[kind])
        audit = self.read(folder / 'verification.json')
        run = repo_path('outputs/' + NAMES[kind])
        require_completed(audit, None if kind == 'sampling' else self.read(run / 'status.json'))
        if kind == 'sampling':
            self.sampling_sources(audit)
        if kind in ('sampling', 'cost'):
            require(bool(audit.get('output_sha256')), 'Missing report output seals')
            for name, digest in audit['output_sha256'].items():
                self.record(artifact_path(name, folder), digest)
            require(filename in audit['output_sha256'], 'Requested CSV is not verified')
        else:
            raw = self.record(run / filename)
            self.record(folder / filename, sha(raw))
            if kind in ('mechanism', 'parameter'):
                self.record(run / 'verification.json', sha(folder / 'verification.json'))
            else:
                independent = self.read(folder / 'independent_verification.json')
                require_completed(independent)
                key = repo_relative(folder / filename)
                require(key in independent['input_sha256'], 'Missing full-gold report seal')
                self.record(folder / filename, independent['input_sha256'][key])
        return self.rows(folder / filename), audit


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                      '| ' + ' | '.join('---' for _ in headers) + ' |'] +
                     ['| ' + ' | '.join(str(x) for x in row) + ' |' for row in rows])


def build_readme(sampling, tables, mechanism, parameters, gold, cost, recovery):
    scores = {(r['policy'], r['budget'], r['method']): r['macro_f1_mean']
              for name in ('sampling_main_five_seed_means.csv', 'sampling_oracle_five_seed_means.csv')
              for r in tables[name]}
    def sampling_table(policies):
        return table(['Query strategy', 'Repaired Snorkel', 'Direct', 'Weak+Gold', 'Repair+Gold', 'R−W'],
            [[p] + [f'{scores[p,150,m]:.4f}' for m in METHODS] +
             [f'{scores[p,150,"Repair+Gold"] - scores[p,150,"Weak+Gold"]:+.4f}'] for p in policies])
    mech = {(r['weighting'],r['budget'],r['arm']):r['macro_f1_mean'] for r in mechanism}
    params = {(r['representation'],r['budget'],r['C'],r['method']):r['macro_f1_mean'] for r in parameters}
    auc = {(r['policy'],r['method']):r['normalized_auc_mean'] for r in tables['auc_summary.csv']}
    counts = {p: sorted({integer(r['truth_inspected_count']) for r in sampling if r['policy']==p}) for p in ORACLE}
    affected = {(r['policy'],r['budget']) for r in recovery['cells']}
    recovery_means = tables['recovery_sensitivity_five_seed_means.csv']
    recovery_table = table(['Strategy','Budget','Method','As executed (five-seed mean)','Recovery (five-seed mean)'],
        [[p,b,m]+[f'{next(r["macro_f1_mean"] for r in recovery_means if r["policy"]==p and r["budget"]==b and r["method"]==m and r["view"]==v):.4f}'
                   for v in ('as_executed','recovery_sensitivity')]
         for p,b in sorted(affected) for m in METHODS])
    return f'''# IMDb experiment index

This summary uses the verified experiment records. It reports five-seed means for stochastic comparisons. The CSV files retain per-seed scores and sample standard deviations.

## Experiment coverage

| Experiment | Records | Settings |
|---|---|---|
| Query policies | 6 policies × 5 seeds × 4 budgets × 4 methods = 480 scores | Reuses the verified A2 random run. The two oracles are separate. |
| Supervision and weights | 160 models in 40 four-arm blocks | 5 seeds, 4 budgets, 4 inputs and 2 weighting schemes |
| Fixed C | 360 budgeted models and 6 zero-query references | TF-IDF and MiniLM, C=100/1000/10000, four budgets and five seeds |
| All-gold reference | 12 models | 2 splits, 2 representations and 3 C values, with deterministic fitting |
| Label efficiency | 80 per-seed, per-method curves | 4 budget-matched query policies, integrated over 20–150 labels |
| Serial cost | 72 timing components | 3 policies, budgets 50 and 150, seed 1 |

The query, mechanism and fixed-C extensions use the first split. Random comparisons reuse existing results. The earlier SMS and AG News mechanism runs use three query seeds. See [two-split core verification](existing_core_verification.json).

## Query strategies at 150 gold labels

{sampling_table(MAIN)}

Direct trains on the gold labels alone. Weak+Gold and Repair+Gold use those same labels plus weak labels from the original and repaired rules, respectively. The three downstream methods use TF-IDF logistic regression. Repaired Snorkel classifies directly from repaired rule votes. The four budget-matched policies share their first 20 labels within a seed. They may choose different examples afterwards.

[Budget-matched means by budget](sampling_main_five_seed_means.csv) and [per-seed scores](../{NAMES['sampling']}/model_scores.csv) report the results. Direct shares labels with the other routes within each policy.

## Repair outcomes across 120 conditions

{table(['Strategy','Conditions','Repaired','Partial repair','Fallback to original'],
       [[r[k] for k in ('policy','conditions','repaired','partial_target_realization','fallback_original')]
        for r in tables['sampling_repair_status_counts.csv']])}

Fallback reasons: {fallback_note(tables['sampling_repair_outcomes.csv'])}. `partial_target_realization` indicates that only some solver targets were realized. `fallback_original` uses the original rules. Five-seed means include these outcomes and timeouts as executed.

Each condition counts once across the four classification methods. Prediction and input verification covers completed outputs, including fallbacks. [Status counts](sampling_repair_status_counts.csv) and [outcomes by condition](sampling_repair_outcomes.csv).

## Windows worker-handshake recovery

The main policy and AUC tables retain the as-executed results, including {len(recovery['cells'])} conditions with a Windows ready/go file-permission failure. Recovery uses the original queries, rules, C and timeout and accepts the first of up to two retries without the handshake failure. Algorithmic timeouts and partial repairs are retained. Recovery status: `{recovery['status']}`.

{recovery_table}

The recovery view changes only affected conditions. Both views share the remaining seeds, budgets and Direct/Weak+Gold controls. See [per-seed scores](recovery_sensitivity_per_seed.csv), [means](recovery_sensitivity_five_seed_means.csv) and [budget AUC](recovery_sensitivity_auc_summary.csv). The local `{RECOVERY}/` folder contains the original errors, retries and verification records.

## Oracle comparisons at 150 feedback examples

{sampling_table(ORACLE)}

The true-class oracle inspected {counts['oracle_true_stratified'][0]} training labels. The original-prediction correctness oracle inspected {counts['oracle_paper_feedback'][0]} covered training labels. Both selected 150 labels from those pools. Their unequal inspection costs exclude them from budget-matched rankings and AUC estimates. [Oracle means](sampling_oracle_five_seed_means.csv) and [all budgets and dispersion](../{NAMES['sampling']}/oracle_summary.csv).

## Supervision and sample weights at 150 labels

{table(['Weighting','Original weak labels','Edit existing coverage','Add new supervision','Full repair','Full minus original'],
       [[w]+[f'{mech[w,150,a]:.4f}' for a in ARMS]+[f'{mech[w,150,"full"]-mech[w,150,"original"]:+.4f}'] for w in WEIGHTS])}

`class_balanced` balances classes within each source. `uniform_weak` gives each weak example equal weight. Adding covered examples can also change the weights of previously covered examples. Compare each repair gain with the matching baseline. The comparison uses mixed inputs and does not inspect the true class of unqueried examples. [Per-seed scores and weights](../{NAMES['mechanism']}/results.csv).

## Fixed-C sensitivity at 150 labels

{table(['Representation','C','Direct','Weak+Gold','Repair+Gold','R−W'],
       [[rep,c]+[f'{params[rep,150,c,m]:.4f}' for m in METHODS[1:]]+
        [f'{params[rep,150,c,"Repair+Gold"]-params[rep,150,c,"Weak+Gold"]:+.4f}'] for rep in REPS for c in CS])}

All three C values are reported. Methods within a fixed C share settings and use existing frozen MiniLM vectors for that representation. [All budgets and C values](../{NAMES['parameter']}/summary_by_C.csv) and [per-seed results](../{NAMES['parameter']}/results.csv).

## All-gold supervised reference

{table(['Split seed','Representation','C','Training labels','Macro-F1'],
       [[r['split_seed'],r['representation'],r['C'],r['training_labels_used'],f'{r["macro_f1"]:.4f}']
        for r in sorted(gold,key=lambda r:(r['split_seed'],r['representation'],r['C']))])}

This deterministic reference trains the classifier on all gold training labels for its split. It uses a different supervision budget and does not repair the rules or provide a mathematical performance bound. [Model scores](../{NAMES['full_gold']}/model_scores.csv).

## Area under the budget curve, 20–150 labels

{table(['Query strategy','Repaired Snorkel','Direct','Weak+Gold','Repair+Gold'],
       [[p]+[f'{auc[p,m]:.4f}' for m in METHODS] for p in MAIN])}

For each seed, normalized area uses the trapezoidal rule with actual budget spacings, divided by 130. Higher values indicate higher average performance over the tested interval. The five seeds use the same test set and nested query prefixes.

[Per-seed areas](auc_per_seed.csv), [means and SDs](auc_summary.csv), [per-seed paired differences](paired_auc_per_seed.csv), [paired summaries](paired_auc_summary.csv), [effects versus random](policy_auc_summary.csv) and [policy effects on repair gains](policy_interaction_summary.csv).

## Runtime and evaluation scope

The serial benchmark contains {len(cost)} components. See [stage timings](../{NAMES['cost']}/cost_components.csv), [shared setup](../{NAMES['cost']}/shared_setup.csv) and [repair outcomes](../{NAMES['cost']}/repair_outcomes.csv). Selection time accumulates through the budget. Repair, aggregation and classifier training are reported for that checkpoint. Nested timings overlap. Costs use one machine, one numerical thread and seed 1. Earlier MiniLM encoding is reported separately in A4.

The six cost runs produced {sum(r['repaired'] for r in tables['cost_repair_status_counts.csv'])} repairs, {sum(r['partial_target_realization'] for r in tables['cost_repair_status_counts.csv'])} partial repairs and {sum(r['fallback_original'] for r in tables['cost_repair_status_counts.csv'])} fallbacks. Reasons: {fallback_note(tables['cost_repair_outcomes.csv'])}. The 72 timing components include repeated stages of these six runs. [Cost repair statuses](cost_repair_status_counts.csv).

The test sets were inspected during development. This summary checks input completeness, report hashes, the five-seed grid and summary statistics. Individual experiment verification records cover the underlying predictions. [Summary manifest and hashes](completion_verification.json).
'''


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='reports/imdb_completion')
    args = parser.parse_args(argv)
    inputs = Inputs()
    sampling, sa = inputs.report('sampling', 'model_scores.csv')
    mechanism, ma = inputs.report('mechanism', 'results.csv')
    parameters, pa = inputs.report('parameter', 'results.csv')
    gold, ga = inputs.report('full_gold', 'model_scores.csv')
    costs, ca = inputs.report('cost', 'cost_components.csv')
    diagnoses, _ = inputs.report('sampling', 'selected_attempt_diagnostics.csv')
    cost_diagnoses, _ = inputs.report('cost', 'repair_outcomes.csv')
    require(sa['model_rows']==480 and ma['models']==160 and pa['models']==366
            and ga['models_checked']==12 and ca['conditions']==6 and ca['components']==72,
            'Unexpected verified experiment inventory')
    sampling, tables = sampling_tables(sampling)
    recovery_tables, recovery = inputs.recovery(sampling)
    tables.update(recovery_tables)
    repairs, repair_counts = repair_outcomes(sampling, diagnoses)
    cost_repairs, cost_counts = repair_outcomes(costs, cost_diagnoses, cost=True)
    tables.update({'sampling_repair_outcomes.csv':repairs,'sampling_repair_status_counts.csv':repair_counts,
                   'cost_repair_outcomes.csv':cost_repairs,'cost_repair_status_counts.csv':cost_counts})
    mechanism, parameters, gold = map(scored, (mechanism, parameters, gold))
    exact_grid(mechanism, ('seed','budget','weighting','arm'), (SEEDS,BUDGETS,WEIGHTS,ARMS))
    paid = [row for row in parameters if row['budget']]
    zero = [row for row in parameters if not row['budget']]
    exact_grid(paid, ('seed','budget','representation','C','method'), (SEEDS,BUDGETS,REPS,CS,METHODS[1:]))
    exact_grid(zero, ('representation','C','method'), (REPS,CS,('Weak',)))
    require(all(row.get('seed') in ('',None) for row in zero), 'Zero-query references cannot have query seeds')
    exact_grid(gold, ('split_seed','representation','C'), (SPLITS,REPS,CS))
    require(all(row['method']=='FullGold' and boolean(row['not_label_budget_matched']) for row in gold),
            'Invalid full-gold regime')
    require(len(costs)==72 and all(row['dataset']=='imdb' and integer(row['seed'])==1 for row in costs),
            'Unexpected cost inventory')
    mm = five_seed_means(mechanism, ('weighting','budget','arm'))
    pm = five_seed_means(paid, ('representation','budget','C','method'))
    tables['mechanism_five_seed_means.csv'] = mm
    tables['parameter_five_seed_means.csv'] = pm
    readme = build_readme(sampling, tables, mm, pm, gold, costs, recovery)
    output = repo_path(args.output)
    outputs = list(tables) + ['README.md', 'completion_verification.json']
    require(all(not (output/name).exists() for name in outputs), 'Preserve existing aggregate; use fresh output names')
    for path, digest in inputs.hashes.items():
        require(sha(path)==digest, 'Input changed during summarization')
    output.mkdir(parents=True, exist_ok=True)
    for filename, rows in tables.items():
        efficiency.write_csv(output/filename, rows)
    (output/'README.md').write_text(readme,encoding='utf-8')
    audit = {'status':'passed','created_utc':datetime.now(timezone.utc).isoformat(),
        'sampling_model_rows':480,'mechanism_models':160,'parameter_models':366,'full_gold_models':12,
        'cost_components':72,'main_auc_curves':80,'main_auc_pairs':20,'query_seeds':list(SEEDS),
        'budgets':list(BUDGETS),'auc_normalizer':130,'oracle_excluded_from_label_efficiency':True,
        'sampling_repair_status_counts':repair_counts,'cost_repair_status_counts':cost_counts,
        'sampling_repair_conditions':120,'cost_repair_conditions':6,
        'infrastructure_recovery_cells':len(recovery['cells']),
        'infrastructure_recovery_status':recovery['status'],
        'main_sampling_is_as_executed':True,
        'new_model_fits':0,'new_rule_repairs':0,'new_label_queries':0,'new_encodings':0,
        'scope':'Report integrity, complete grids, means and AUC; existing independent per-run audits establish prediction metrics.',
        'input_sha256':inputs.hashes,
        'source_sha256':{repo_relative(__file__):sha(__file__),
            'project/summarize_label_efficiency.py':sha(efficiency.__file__)},
        'output_sha256':{name:sha(output/name) for name in outputs if name!='completion_verification.json'}}
    (output/'completion_verification.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in audit.items() if k not in ('input_sha256','source_sha256','output_sha256')}))
    return audit


if __name__ == '__main__':
    main()
