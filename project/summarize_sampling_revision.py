"""Combine audited A1 controls with new sampling policies, separating oracles.

All inputs are explicit repository-relative paths. Historical files remain
immutable; this report keeps selected feedback size separate from inspected gold.
"""
from __future__ import annotations

import argparse
from collections import deque
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from project.portable_paths import project_paths, verify_source_fingerprints

ROOT = Path(__file__).resolve().parents[1]
MAIN = ('random', 'predicted_stratified', 'direct_uncertainty')
ORACLE = ('oracle_true_stratified', 'oracle_paper_feedback')
METHODS = ('repaired', 'Direct', 'Weak+Gold', 'Repair+Gold')
METRICS = ('macro_f1', 'accuracy', 'recall_class_0', 'recall_class_1')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def value_sha(value):
    return hashlib.sha256(json.dumps(value, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()


def relative_file(paths, base, value):
    require(isinstance(value, str) and value and not Path(value).is_absolute()
            and '\\' not in value and ':' not in value and '..' not in value.split('/'), 'Unsafe relative artifact path')
    path = paths.resolve(base / value, must_exist=True)
    require(path.is_relative_to(base.resolve()), 'Artifact escapes declared path base')
    return path


class RunAudit:
    """Recheck sealed bytes and feedback semantics independently of old status."""
    def __init__(self, paths, run, legacy, split, truth, dataset, fingerprints):
        self.paths, self.run, self.legacy, self.split = paths, run, legacy, split
        self.truth, self.dataset, self.fingerprints = truth, dataset, fingerprints
        self.ids = split['train_ids']
        require(len(set(self.ids)) == len(self.ids) and len(set(split['test_ids'])) == len(split['test_ids'])
                and not set(self.ids) & set(split['test_ids']), 'Invalid train/test IDs')
        self.positions = {sid: p for p, sid in enumerate(self.ids)}
        self.seals, self.ledgers, self.plans, self.cells = {}, {}, {}, {}
        baseline, files = self.seal(run / 'baseline')
        require(len(baseline['rows']) == 2 and {r['method'] for r in baseline['rows']} == {'original', 'Weak'},
                'Incomplete baseline seal')
        self.baseline_rows = {r['method']: r for r in baseline['rows']}
        cache_path = run / 'baseline/cache.npz'
        require(paths.serialize(cache_path) in files, 'Baseline cache is not sealed')
        with np.load(cache_path, allow_pickle=False) as cache:
            require(cache['ids'].tolist() == self.ids, 'Baseline cache IDs differ')
            self.original = cache['weak_labels'].copy()
            matrix = cache['lf_matrix']
            require(self.original.shape == (len(self.ids),) and np.isin(self.original, [-1, 0, 1]).all()
                    and matrix.ndim == 2 and matrix.shape[0] == len(self.ids)
                    and np.array_equal(self.original != -1, (matrix != -1).any(axis=1)), 'Invalid original label cache')

    def check(self, path, expected=None):
        key, digest = self.paths.serialize(path), sha(path)
        require(expected is None or expected == digest, 'Artifact hash mismatch: ' + key)
        require(key not in self.fingerprints or self.fingerprints[key] == digest, 'Artifact changed during summary: ' + key)
        self.fingerprints[key] = digest
        return key

    def json(self, path):
        self.check(path)
        return read(path)

    def seal(self, folder):
        key = self.paths.serialize(folder)
        if key in self.seals:
            return self.seals[key]
        record = self.json(folder / 'complete.json')
        require(bool(record['files']), 'Empty completion seal')
        files = {}
        for recorded, digest in record['files'].items():
            path = relative_file(self.paths, folder if self.legacy else self.paths.root, recorded)
            require(path.is_relative_to(folder.resolve()), 'Seal references another cell')
            portable = self.check(path, digest)
            require(portable not in files, 'Duplicated sealed path')
            files[portable] = digest
        self.seals[key] = record, files
        return record, files

    def pred_path(self, row):
        if not self.legacy:
            require(row.get('prediction_path_base') == 'run_root', 'Wrong prediction path base')
        return relative_file(self.paths, self.run, row['prediction_file'])

    def prediction(self, row, sealed_row, files):
        require(all(row.get(k) == v for k, v in sealed_row.items()), 'Result metadata differs from completed prediction')
        require(row['dataset'] == self.dataset and int(row['split_seed']) == 20261012, 'Prediction source identity differs')
        expected_rep = 'snorkel' if row['method'] in ('original', 'repaired') else 'tfidf'
        require(row['representation'] == expected_rep, 'Prediction representation differs')
        path = self.pred_path(row)
        require(self.paths.serialize(path) in files, 'Prediction is not in the completion seal')
        self.check(path, row['prediction_sha256'])
        pred = pd.read_csv(path, dtype={'id': str})
        require(pred.columns.tolist() == ['id', 'prediction'] and pred.id.tolist() == self.split['test_ids'],
                'Prediction test IDs/schema differ')
        measured = score(self.truth.loc[self.split['test_ids'], 'label'].to_numpy(), pred.prediction.to_numpy())
        require(all(abs(measured[k] - float(row[k])) < 1e-12 for k in METRICS), 'Metrics differ from saved predictions')
        return path, pred

    def ledger(self, policy, seed):
        key = policy, seed
        if key in self.ledgers:
            return self.ledgers[key]
        path = self.run / f'policy_{policy}/seed_{seed}' / ('query_ledger.jsonl' if self.legacy else 'feedback_ledger.jsonl')
        self.check(path)
        entries = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
        require(len({r['id'] for r in entries}) == len(entries), 'Duplicate feedback ledger IDs')
        for i, row in enumerate(entries):
            require(row['id'] in self.positions and row['label'] == self.truth.loc[row['id'], 'label']
                    and row['seed'] == seed, 'Feedback ledger truth/partition/seed differs')
            counter = 'cumulative_unique_queries' if self.legacy else 'cumulative_selected_feedback_count'
            require(row[counter] == i + 1, 'Feedback ledger counter differs')
            if not self.legacy:
                require(row['policy'] == policy, 'Feedback ledger policy differs')
                cost = i + 1 if policy in MAIN else self.plan(policy, seed)['truth_inspected_count']
                require(row['truth_inspected_count'] == cost, 'Feedback ledger inspection cost differs')
        self.ledgers[key] = entries
        return entries

    def plan(self, policy, seed):
        key = policy, seed
        if key in self.plans:
            return self.plans[key]
        plan = self.json(self.run / f'policy_{policy}/seed_{seed}/oracle_plan.json')
        require(policy in ORACLE and plan['policy'] == policy and plan['seed'] == seed
                and plan['fair_query_budget'] is False and plan['test_truth_access'] is False
                and plan['information_access'] == 'training_truth_privileged', 'Invalid oracle metadata')
        inspected = list(range(len(self.ids))) if policy == 'oracle_true_stratified' else np.flatnonzero(self.original != -1).tolist()
        require(plan['truth_inspected_count'] == len(inspected)
                and plan['truth_inspected_ids_sha256'] == value_sha([self.ids[p] for p in inspected])
                and plan['training_ids_sha256'] == value_sha(self.ids)
                and plan['original_predictions_sha256'] == value_sha(self.original.tolist()), 'Oracle inspection identity/cost differs')
        labels = self.truth.loc[self.ids, 'label'].to_numpy()
        if policy == 'oracle_paper_feedback':
            correct = [p for p in inspected if self.original[p] == labels[p]]
            wrong = [p for p in inspected if self.original[p] != labels[p]]
            correct = pd.Series(correct, dtype=int).sample(frac=1, random_state=seed).tolist()
            wrong = pd.Series(wrong, dtype=int).sample(frac=1, random_state=seed).tolist()
            strata = {'correct': correct, 'wrong': wrong}
            sequence = [p for pair in zip(correct, wrong) for p in pair]
        else:
            order = np.random.default_rng(seed).permutation(len(self.ids)).tolist()
            queues = {v: deque(p for p in order if labels[p] == v) for v in (0, 1)}
            sequence = []
            while any(queues.values()):
                for v in (0, 1):
                    if queues[v]:
                        sequence.append(queues[v].popleft())
            strata = {str(v): [p for p in sequence if labels[p] == v] for v in (0, 1)}
        require(plan['order'] == sequence and plan['stratum_positions'] == strata, 'Oracle strata/order differ')
        self.plans[key] = plan
        return plan

    def selected(self, policy, seed, budget):
        ledger = self.ledger(policy, seed)
        if policy in MAIN:
            selected = [r['id'] for r in ledger[:budget]]
        else:
            plan = self.plan(policy, seed)
            if policy == 'oracle_paper_feedback':
                half = budget // 2
                require(budget % 2 == 0 and all(len(plan['stratum_positions'][v]) >= half for v in ('correct', 'wrong')),
                        'Insufficient paper-feedback strata')
                positions = plan['stratum_positions']['correct'][:half] + plan['stratum_positions']['wrong'][:half]
            else:
                positions = plan['order'][:budget]
            selected = [self.ids[p] for p in positions]
            choice = self.json(self.run / f'policy_{policy}/seed_{seed}/acquisition/feedback_{budget}.json')
            require(choice['selected_ids'] == selected and choice['selected_positions'] == positions
                    and choice['selected_feedback_count'] == budget and choice['policy'] == policy
                    and choice['seed'] == seed and choice['record']['fair_query_budget'] is False
                    and choice['record']['truth_inspected_count'] == plan['truth_inspected_count']
                    and choice['record']['oracle_plan_sha256'] == value_sha(plan), 'Oracle feedback choice differs')
            require(set(selected) <= {r['id'] for r in ledger}, 'Oracle feedback missing from ledger')
        require(len(selected) == budget and len(set(selected)) == budget, 'Feedback size/uniqueness differs')
        return selected

    def cell(self, row):
        policy, seed, budget = row['policy'], row['seed'], row['budget']
        key = policy, seed, budget
        if key in self.cells:
            return self.cells[key]
        folder = self.run / f'policy_{policy}/seed_{seed}/budget_{budget}'
        complete, files = self.seal(folder)
        saved_rows = complete['rows']
        require(len(saved_rows) == 4 and {r['method'] for r in saved_rows} == set(METHODS), 'Incomplete sealed cell')
        selected = self.selected(policy, seed, budget)
        signature = value_sha(selected)
        require(complete['paid_ids_sha256'] == signature, 'Completed feedback hash differs')
        parents = {self.pred_path(r).parent for r in saved_rows}
        require(len(parents) == 1, 'Cell routes point to different fit attempts')
        attempt = parents.pop()
        paid_path, cv_path = attempt / 'paid_prefix.json', attempt / 'C_selection.json'
        require(all(self.paths.serialize(p) in files for p in (paid_path, cv_path)), 'Feedback/C selection is not sealed')
        paid, cv = self.json(paid_path), self.json(cv_path)
        require([r['id'] for r in paid] == selected, 'Ordered paid prefix differs from selected feedback')
        require(all(r['position'] == self.positions[r['id']] and r['label'] == self.truth.loc[r['id'], 'label']
                    for r in paid), 'Paid feedback position/label differs')
        require(cv['paid_ids'] == selected and cv['paid_count'] == budget and cv['new_label_queries'] == 0,
                'C selection used different labels')
        require(cv['selected_C'] in (100, 1000, 10000) and cv['candidate_C'] == [100, 1000, 10000], 'Unexpected C grid')
        for saved in saved_rows:
            require((saved['policy'], saved['seed'], saved['budget']) == key
                    and saved['paid_ids_sha256'] == signature, 'Sealed route identity/feedback differs')
            normalized = normalize_row(saved, legacy=self.legacy)
            if policy in ORACLE:
                require(normalized['truth_inspected_count'] == self.plan(policy, seed)['truth_inspected_count'],
                        'Route oracle inspection cost differs')
            if saved['method'] != 'repaired':
                require(saved['C'] == cv['selected_C'], 'Route C differs from saved C selection')
        result = {r['method']: r for r in saved_rows}, files, selected
        self.cells[key] = result
        return result


def score(truth, prediction):
    truth, prediction = np.asarray(truth), np.asarray(prediction)
    require(truth.shape == prediction.shape and len(truth) > 0, 'Invalid scoring shapes')
    require(np.isin(truth, [0, 1]).all() and np.isin(prediction, [-1, 0, 1]).all(), 'Invalid labels')
    f1, recalls = [], []
    for label in (0, 1):
        tp = int(((truth == label) & (prediction == label)).sum())
        fp = int(((truth != label) & (prediction == label)).sum())
        fn = int(((truth == label) & (prediction != label)).sum())
        f1.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)
        recalls.append(tp / (tp + fn) if tp + fn else 0.0)
    return dict(zip(METRICS, (float(np.mean(f1)), float((truth == prediction).mean()), *recalls)))


def normalize_row(row, *, legacy):
    result = dict(row)
    b = int(row['budget'])
    if legacy:
        require(row['policy'] in ('random', 'direct_uncertainty'), 'Unrequested historical policy')
        require(int(row['query_count']) == b, 'Historical paid budget differs')
        result.update(fair_query_budget=True, selected_feedback_count=b,
                      truth_inspected_count=b, comparison_regime='budget_matched')
    require(result['policy'] in MAIN + ORACLE, 'Unexpected sampling policy')
    fair = result['policy'] in MAIN
    require(result['fair_query_budget'] is fair, 'Oracle must never be budget matched')
    require(result['comparison_regime'] == ('budget_matched' if fair else 'oracle_diagnostic'), 'Wrong comparison regime')
    require(int(result['selected_feedback_count']) == b, 'Selected feedback size differs')
    require(int(result['query_count']) == int(result['truth_inspected_count']), 'Hidden gold inspections')
    require(int(result['query_count']) == b if fair else int(result['query_count']) > b,
            'Main/oracle annotation accounting differs')
    return result


def paired_table(rows):
    table = pd.DataFrame(rows)
    keys = ['dataset', 'split_seed', 'comparison_regime', 'policy', 'seed', 'budget']
    require(not table.duplicated(keys + ['method']).any(), 'Duplicate method cell')
    records = []
    for identity, block in table.groupby(keys, sort=True):
        require(set(block.method) == set(METHODS) and len(block) == 4, 'Incomplete shared-feedback cell')
        for field in ('paid_ids_sha256', 'query_count', 'selected_feedback_count', 'truth_inspected_count', 'fair_query_budget'):
            require(block[field].nunique(dropna=False) == 1, 'Routes do not share ' + field)
        lr = block.loc[block.method != 'repaired']
        require(lr.C.nunique() == 1 and lr.C.notna().all(), 'LR routes do not share C')
        values = block.set_index('method').macro_f1.to_dict()
        first = block.iloc[0]
        records.append({**dict(zip(keys, identity)),
            **{f: first[f] for f in ('query_count', 'selected_feedback_count', 'truth_inspected_count', 'fair_query_budget')},
            'C': float(lr.C.iloc[0]), 'snorkel_repaired': values['repaired'], 'direct': values['Direct'],
            'weak_gold': values['Weak+Gold'], 'repair_gold': values['Repair+Gold'],
            'repair_snorkel_minus_direct': values['repaired'] - values['Direct'],
            'repair_gold_minus_weak_gold': values['Repair+Gold'] - values['Weak+Gold'],
            'repair_gold_minus_direct': values['Repair+Gold'] - values['Direct']})
    return pd.DataFrame(records)


def aggregate(pairs):
    metrics = ['snorkel_repaired', 'direct', 'weak_gold', 'repair_gold',
               'repair_snorkel_minus_direct', 'repair_gold_minus_weak_gold', 'repair_gold_minus_direct']
    keys = ['dataset', 'split_seed', 'comparison_regime', 'policy', 'budget']
    records = []
    for identity, block in pairs.groupby(keys, sort=True):
        require(block.seed.nunique() == len(block), 'Repeated query seed')
        record = dict(zip(keys, identity))
        record.update(query_seeds=len(block), selected_feedback_count=int(block.selected_feedback_count.iloc[0]),
                      truth_inspected_count=int(block.truth_inspected_count.iloc[0]),
                      fair_query_budget=bool(block.fair_query_budget.iloc[0]))
        require(block.truth_inspected_count.nunique() == 1, 'Inspection counts differ across seeds')
        for metric in metrics:
            record[metric + '_mean'] = float(block[metric].mean())
            record[metric + '_sd'] = float(block[metric].std(ddof=1)) if len(block) > 1 else None
            if '_minus_' in metric:
                record[metric + '_positive'] = int((block[metric] > 1e-12).sum())
                record[metric + '_negative'] = int((block[metric] < -1e-12).sum())
        records.append(record)
    return pd.DataFrame(records)


def summarize(sources, destination, *, seeds, budgets, root=ROOT):
    paths = project_paths(root)
    destination = paths.resolve(destination)
    require(not destination.exists(), 'Use a fresh report directory')
    require(seeds == sorted(set(seeds)) and bool(seeds) and set(seeds) <= {1, 2, 3, 4, 5}
            and budgets == sorted(set(budgets)) and bool(budgets) and set(budgets) <= {20, 50, 100, 150},
            'Unexpected or repeated requested seeds/budgets')
    records, fingerprints, split_records, cold, baseline_predictions = [], {}, {}, {}, {}
    provenance = []
    for dataset, kind, supplied in sources:
        run = paths.resolve(supplied, must_exist=True)
        legacy = kind == 'legacy'
        require(kind in ('legacy', 'revision'), 'Input kind must be legacy/revision')
        config, split, status = (read(run / name) for name in ('config.json', 'split.json', 'status.json'))
        require(status['status'] == 'completed', 'Source run not completed')
        require(read(run / 'verification.json')['status'] == 'passed', 'Source verifier has not passed')
        require(split_records.setdefault(dataset, split) == split, 'Test/train split differs between sources')
        truth_file = paths.resolve(f'data/{dataset}.csv', must_exist=True)
        require(config['identity']['dataset'] == dataset and
                config['identity']['data_sha256'] == sha(truth_file), 'Source data identity differs')
        checked_sources = verify_source_fingerprints(config['identity']['source_sha256'], root=root)
        source_migrations = {}
        for key, expected_digest in checked_sources.items():
            digest = sha(paths.resolve(key, must_exist=True))
            if digest != expected_digest:
                source_migrations[key] = {'recorded_sha256': expected_digest, 'current_sha256': digest}
            require(key not in fingerprints or fingerprints[key] == digest, 'Source versions differ')
            fingerprints[key] = digest
        truth_table = pd.read_csv(truth_file, usecols=['id', 'label'], dtype={'id': str}).set_index('id')
        require(truth_table.index.is_unique, 'Duplicate data IDs')
        truth = truth_table.loc[split['test_ids'], 'label'].to_numpy()
        fingerprints[paths.serialize(truth_file)] = sha(truth_file)
        for name in ('config.json', 'split.json', 'status.json', 'verification.json', 'results.json'):
            fingerprints[paths.serialize(run / name)] = sha(run / name)
        audit = RunAudit(paths, run, legacy, split, truth_table, dataset, fingerprints)
        local = read(run / 'results.json')
        baseline_rows = [r for r in local if not r['budget']]
        require(len(baseline_rows) == 2 and {r['method'] for r in baseline_rows} == {'original', 'Weak'},
                'Missing or repeated zero-query controls')
        provenance.append({'dataset': dataset, 'kind': kind, 'run': paths.serialize(run),
                           'path_only_source_migrations': source_migrations,
                           'selection': 'random/direct_uncertainty only' if legacy else 'all new requested policies'})
        for row in local:
            if not row['budget']:
                _, baseline_files = audit.seal(run / 'baseline')
                _, pred = audit.prediction(row, audit.baseline_rows[row['method']], baseline_files)
                key = (dataset, row['method'])
                signature = pred.to_json(orient='records')
                require(baseline_predictions.setdefault(key, signature) == signature, 'Original baseline predictions differ')
                continue
            if row['seed'] not in seeds or row['budget'] not in budgets:
                continue
            if legacy and row['policy'] not in ('random', 'direct_uncertainty'):
                continue
            if not legacy and row['policy'] not in ('predicted_stratified', *ORACLE):
                continue
            normalized = normalize_row(row, legacy=legacy)
            require(normalized['dataset'] == dataset and int(normalized['split_seed']) == 20261012, 'Source identity differs')
            sealed_rows, files, selected_ids = audit.cell(row)
            pred_file, _ = audit.prediction(row, sealed_rows[row['method']], files)
            normalized.update(source_run=paths.serialize(run), prediction_file=paths.serialize(pred_file),
                              provenance='historical_control_reused' if legacy else 'new_sampling_run')
            records.append(normalized)
            if normalized['fair_query_budget']:
                require(cold.setdefault((dataset, row['seed']), selected_ids[:20]) == selected_ids[:20],
                        'Main strategies do not share cold start')
    expected = {(d, p, s, b, m) for d in ('sms', 'agnews') for p in MAIN + ORACLE for s in seeds for b in budgets for m in METHODS}
    actual = {(r['dataset'], r['policy'], r['seed'], r['budget'], r['method']) for r in records}
    require(actual == expected and len(records) == len(expected), 'Incomplete requested policy grid')
    pairs = paired_table(records)
    summary = aggregate(pairs)
    paths.verify_fingerprints(fingerprints)
    destination.mkdir(parents=True)
    pd.DataFrame(records).to_csv(destination / 'model_scores.csv', index=False)
    pairs.to_csv(destination / 'paired_changes.csv', index=False)
    for name, regime in (('main_summary.csv', 'budget_matched'), ('oracle_summary.csv', 'oracle_diagnostic')):
        summary.loc[summary.comparison_regime == regime].to_csv(destination / name, index=False)
    outputs = {p.name: sha(p) for p in destination.iterdir() if p.is_file()}
    result = {'status': 'passed', 'model_rows': len(records), 'paired_cells': len(pairs),
              'main_cells': int((pairs.comparison_regime == 'budget_matched').sum()),
              'oracle_cells': int((pairs.comparison_regime == 'oracle_diagnostic').sum()),
              'seeds': seeds, 'budgets': budgets, 'input_sha256': fingerprints, 'sources': provenance,
              'output_sha256': outputs, 'source_sha256': sha(__file__),
              'metrics_recomputed_from_predictions': True, 'shared_main_cold_start': True,
              'oracle_excluded_from_budget_comparison': True,
              'baseline_and_cell_seals_checked': True, 'ordered_feedback_and_C_selection_checked': True,
              'oracle_plans_regenerated_with_full_inspection_costs': True,
              'limits': 'Same corpora and previously inspected holdout; SD across query seeds, not independent test confidence intervals.'}
    (destination / 'verification.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: result[k] for k in ('status', 'model_rows', 'paired_cells', 'main_cells', 'oracle_cells')}))
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', nargs='+', required=True, help='dataset:legacy|revision=repo/relative/run')
    p.add_argument('--output', required=True)
    p.add_argument('--seeds', nargs='+', type=int, default=[1, 2, 3, 4, 5])
    p.add_argument('--budgets', nargs='+', type=int, default=[20, 50, 100, 150])
    args = p.parse_args(argv)
    sources = []
    for value in args.input:
        identity, path = value.split('=', 1)
        dataset, kind = identity.split(':', 1)
        sources.append((dataset, kind, path))
    return summarize(sources, args.output, seeds=args.seeds, budgets=args.budgets)


if __name__ == '__main__':
    main()
