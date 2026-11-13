"""A4: paired, normalized budget-curve areas and explicitly scoped runtime records.

No fitting or label access. All areas use only the observed 20..150 interval.
"""
from __future__ import annotations
from project.portable_paths import repo_path, repo_relative, artifact_path, project_paths, source_compatible

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

BUDGETS = (20, 50, 100, 150)
CURVE_KEYS = ('study', 'dataset', 'split_seed', 'policy', 'seed', 'representation', 'method')


def integral(value):
    number = float(value)
    if not math.isfinite(number) or not number.is_integer():
        raise ValueError('Expected an integer identifier/budget')
    return int(number)


def read_rows(path):
    if path.suffix == '.csv':
        with path.open(encoding='utf-8-sig', newline='') as handle:
            return list(csv.DictReader(handle))
    value = json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(value, list):
        raise ValueError(f'Expected a row list: {path}')
    return value


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)


def curve_areas(rows):
    grouped = defaultdict(dict)
    for raw in rows:
        row = dict(raw)
        budget = integral(row['budget'])
        if budget == 0:
            continue
        if budget not in BUDGETS:
            raise ValueError('Unexpected budget; do not interpolate missing checkpoints')
        row.setdefault('policy', 'random')
        row.setdefault('study', 'unspecified')
        for field in ('split_seed', 'seed'):
            row[field] = integral(row[field])
        key = tuple(row[field] for field in CURVE_KEYS)
        if budget in grouped[key]:
            raise ValueError(f'Duplicate curve point: {key}, B={budget}')
        value = float(row['macro_f1'])
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError('Invalid macro-F1')
        grouped[key][budget] = value
    results = []
    for key, points in sorted(grouped.items()):
        if set(points) != set(BUDGETS):
            raise ValueError(f'Incomplete budget curve: {key}')
        area = sum((right-left)*(points[left]+points[right])/2
                   for left, right in zip(BUDGETS[:-1], BUDGETS[1:], strict=True))
        results.append({**dict(zip(CURVE_KEYS, key, strict=True)), 'budget_min': 20,
                        'budget_max': 150, 'area_f1_labels': area, 'normalized_auc': area/130,
                        **{f'macro_f1_B{b}': points[b] for b in BUDGETS}})
    if not results:
        raise ValueError('No complete paid-label curves')
    return results


def paired_areas(curves):
    grouped = defaultdict(dict)
    cell_keys = CURVE_KEYS[:5]
    for row in curves:
        key = tuple(row[field] for field in cell_keys)
        method = row['representation'], row['method']
        if method in grouped[key]:
            raise ValueError('Duplicate method in AUC pair')
        grouped[key][method] = row['normalized_auc']
    contrasts = []
    for key, methods in sorted(grouped.items()):
        reps = {rep for rep, method in methods if method == 'Direct'}
        for rep in sorted(reps):
            required = [(rep, name) for name in ('Direct', 'Weak+Gold', 'Repair+Gold')]
            if any(method not in methods for method in required):
                raise ValueError(f'Incomplete paired classifier methods: {key} {rep}')
            direct, weak, repaired = [methods[method] for method in required]
            row = {**dict(zip(cell_keys, key, strict=True)), 'representation': rep,
                   'repair_minus_weak_gold': repaired-weak,
                   'repair_minus_direct': repaired-direct,
                   'weak_gold_minus_direct': weak-direct}
            if ('snorkel', 'repaired') in methods:
                row['snorkel_repaired_minus_direct'] = methods[('snorkel', 'repaired')]-direct
            contrasts.append(row)
    return contrasts


def summarize(rows, keys, metrics):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in keys)].append(row)
    results = []
    for key, items in sorted(grouped.items()):
        seeds = [r['seed'] for r in items]
        if len(set(seeds)) != len(seeds):
            raise ValueError('Seed duplicated within summary group')
        row = {**dict(zip(keys, key, strict=True)), 'n_seeds': len(items),
               'seeds': ','.join(map(str, sorted(seeds)))}
        for metric in metrics:
            if not all(metric in r for r in items):
                continue
            values = [r[metric] for r in items]
            row.update({metric+'_mean': statistics.mean(values),
                        metric+'_sd': statistics.stdev(values) if len(values)>1 else 0,
                        metric+'_positive': sum(v>1e-12 for v in values),
                        metric+'_negative': sum(v < -1e-12 for v in values)})
        results.append(row)
    return results


def timing_summary(rows):
    grouped = defaultdict(list)
    for raw in rows:
        raw = dict(raw)
        raw.setdefault('timing_scope', ':'.join((str(raw.get('timing_mode', 'nonexclusive')),
                                               str(raw.get('timing_origin', 'new_execution')))))
        seconds = float(raw['seconds'])
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError('Invalid duration')
        keys = ('study', 'dataset', 'split_seed', 'budget', 'policy', 'stage', 'representation', 'method', 'timing_scope')
        key = tuple(str(raw.get(field, '')) for field in keys)
        grouped[key].append(seconds)
    result = []
    for key, values in sorted(grouped.items()):
        result.append({**dict(zip(keys, key, strict=True)), 'n_timed_calls': len(values),
                       'total_seconds': sum(values), 'median_seconds': statistics.median(values),
                       'min_seconds': min(values), 'max_seconds': max(values)})
    return result


def policy_differences(rows, metrics, identity):
    """Match policy effects by seed/start; never pretend later queried IDs match."""
    grouped = defaultdict(dict)
    for row in rows:
        key = tuple(row[field] for field in identity)
        if row['policy'] in grouped[key]:
            raise ValueError('Duplicate policy within a matched seed')
        grouped[key][row['policy']] = row
    result = []
    for key, policies in sorted(grouped.items()):
        if len(policies) == 1:
            continue
        if 'random' not in policies:
            raise ValueError('Policy comparison requires the matched random reference')
        reference = policies['random']
        for policy, row in sorted(policies.items()):
            if policy == 'random':
                continue
            differences = {metric+'_minus_random': row[metric]-reference[metric]
                           for metric in metrics if metric in row and metric in reference}
            result.append({**dict(zip(identity,key,strict=True)), 'policy':policy, **differences})
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', action='append', required=True,
                        help='STUDY=results.csv or results.json; repeat for shards')
    parser.add_argument('--timing-input', action='append', default=[], help='STUDY=timings.csv/json')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    args.output = repo_path(args.output)
    hashes = {}
    def collect(specs):
        combined = []
        for spec in specs:
            study, filename = spec.split('=', 1)
            path = repo_path(filename)
            hashes[repo_relative(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
            combined.extend({**row, 'study': study} for row in read_rows(path))
        return combined
    input_rows = collect(args.input)
    references = [{field: row.get(field) for field in ('study','dataset','split_seed','representation','method','macro_f1')}
                  for row in input_rows if integral(row['budget']) == 0]
    curves = curve_areas(input_rows)
    pairs = paired_areas(curves)
    summaries = summarize(curves, ('study','dataset','split_seed','policy','representation','method'), ['normalized_auc'])
    pair_summary = summarize(pairs, ('study','dataset','split_seed','policy','representation'),
                             ['repair_minus_weak_gold','repair_minus_direct','weak_gold_minus_direct',
                              'snorkel_repaired_minus_direct'])
    policy_effects = policy_differences(curves, ['normalized_auc'],
        ('study','dataset','split_seed','seed','representation','method'))
    policy_interactions = policy_differences(pairs,
        ['repair_minus_weak_gold','repair_minus_direct','snorkel_repaired_minus_direct'],
        ('study','dataset','split_seed','seed','representation'))
    policy_summary = summarize(policy_effects,
        ('study','dataset','split_seed','policy','representation','method'),
        ['normalized_auc_minus_random'])
    interaction_summary = summarize(policy_interactions,
        ('study','dataset','split_seed','policy','representation'),
        ['repair_minus_weak_gold_minus_random','repair_minus_direct_minus_random',
         'snorkel_repaired_minus_direct_minus_random'])
    timing_rows = collect(args.timing_input)
    timings = timing_summary(timing_rows)
    args.output.mkdir(parents=True, exist_ok=False)
    for filename, rows in [('zero_query_references.csv', references),
                           ('curves_per_seed.csv', curves), ('paired_auc.csv', pairs),
                           ('auc_summary.csv', summaries), ('paired_auc_summary.csv', pair_summary),
                           ('policy_auc_effects.csv', policy_effects),
                           ('policy_auc_summary.csv', policy_summary),
                           ('policy_interactions.csv', policy_interactions),
                           ('policy_interaction_summary.csv', interaction_summary),
                           ('timings.csv', timing_rows), ('timing_summary.csv', timings)]:
        write_csv(args.output/filename, rows)
    verification = {'status':'passed', 'curve_count':len(curves), 'paired_count':len(pairs),
                    'input_sha256': hashes, 'budgets':list(BUDGETS), 'normalizer':130,
                    'integration':'trapezoidal on actual unequal budget spacing; no extrapolation',
                    'uncertainty':'Sample SD across query seeds, not independent test-set confidence intervals',
                    'runtime':'Wall time, not CPU time. Inclusive stages must not be summed with their children. Historic measurements and frozen-encoder cost are reported separately.',
                    'new_label_queries':0, 'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    for filename, digest in hashes.items():
        if hashlib.sha256(repo_path(filename).read_bytes()).hexdigest() != digest:
            raise ValueError('Input changed during summarization')
    (args.output/'verification.json').write_text(json.dumps(verification, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({k:v for k,v in verification.items() if k not in ('input_sha256',)}))


if __name__ == '__main__':
    main()
