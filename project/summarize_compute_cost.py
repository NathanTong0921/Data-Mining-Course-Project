"""A4: report measured cost components from explicitly serial, fresh benchmarks.

No endpoint totals are constructed: A1 and A2 have different prediction and
acquisition timing boundaries. Historical encoder exports remain separate.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import platform
from project.portable_paths import repo_path, repo_relative, artifact_path, verify_source_fingerprints

ROOT = Path(__file__).resolve().parents[1]
POLICIES = ('random', 'disagreement_diversity', 'direct_uncertainty')
METHODS = ('Direct', 'Weak+Gold', 'Repair+Gold')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(repo_path(path, root=ROOT).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(repo_path(path, root=ROOT).read_bytes()).hexdigest()


def write_json(path, value):
    repo_path(path, root=ROOT).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with repo_path(path, root=ROOT).open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def instant(value):
    result = datetime.fromisoformat(value.replace('Z', '+00:00'))
    require(result.tzinfo is not None, 'Benchmark timestamps require timezone offsets')
    return result


def portable_command(command):
    """Store an interpreter-neutral command with repository-relative operands."""
    if command is None:
        return None
    result = list(command)
    result[0] = 'python'
    for flag in ('--data', '--output'):
        if flag in result:
            index = result.index(flag) + 1
            result[index] = repo_relative(result[index], root=ROOT)
    return result


def write_benchmark_receipt(folder, started_utc, finished_utc, *, host=None, command=None):
    """Called by the serial launcher with timestamps captured around subprocess.run.

This attests launcher sequencing, not exclusive access to the OS or CPU.
"""
    folder = repo_path(folder, root=ROOT)
    require(instant(started_utc) < instant(finished_utc), 'Invalid benchmark interval')
    require(read(folder / 'status.json')['status'] == 'completed', 'Cannot receipt incomplete benchmark')
    path = folder / 'benchmark_receipt.json'
    require(not path.exists(), 'Benchmark receipt already exists')
    receipt = {'run_path': repo_relative(folder, root=ROOT), 'host': host or platform.node(), 'started_utc': started_utc,
        'finished_utc': finished_utc, 'serial_experiment_execution': True, 'machine_exclusive': False,
        'command': portable_command(command), 'fresh_run': True,
        'files': {repo_relative(folder / name, root=ROOT): sha(folder / name)
                  for name in ('config.json', 'status.json', 'timings.json')}}
    write_json(path, receipt)
    return receipt


def validate_receipts(folders, fingerprints):
    receipts = []
    for folder in folders:
        folder = repo_path(folder, root=ROOT)
        path = folder / 'benchmark_receipt.json'
        receipt = read(path)
        fingerprints[repo_relative(path, root=ROOT)] = sha(path)
        require(receipt.get('serial_experiment_execution') is True and receipt.get('fresh_run') is True
                and receipt.get('machine_exclusive') is False, 'Require fresh serial benchmark receipt; OS exclusivity is not claimed')
        require(repo_path(receipt['run_path'], root=ROOT) == folder.resolve() and bool(receipt['host']), 'Receipt identity differs')
        expected = {folder / name for name in ('config.json', 'status.json', 'timings.json')}
        require({artifact_path(name, folder, root=ROOT) for name in receipt['files']} == expected, 'Incomplete receipt hashes')
        for name, digest in receipt['files'].items():
            evidence_path = artifact_path(name, folder, root=ROOT)
            require(sha(evidence_path) == digest, 'Benchmark artifact changed after receipt')
            fingerprints[repo_relative(evidence_path, root=ROOT)] = digest
        require(instant(receipt['started_utc']) < instant(receipt['finished_utc']), 'Invalid receipt duration')
        receipts.append(receipt)
    require(len({r['host'] for r in receipts}) == 1, 'Benchmarks came from different hosts')
    intervals = sorted((instant(r['started_utc']), instant(r['finished_utc'])) for r in receipts)
    require(all(left[1] <= right[0] for left, right in zip(intervals, intervals[1:])), 'Serial benchmark intervals overlap')
    return receipts


def check_seals(folder, fingerprints):
    markers = list(folder.rglob('complete.json'))
    require(bool(markers), 'No completed benchmark checkpoints')
    for marker in markers:
        record = read(marker)
        fingerprints[repo_relative(marker, root=ROOT)] = sha(marker)
        require(bool(record['files']), 'Empty checkpoint seal')
        for rel, digest in record['files'].items():
            path = artifact_path(rel, marker.parent, root=ROOT)
            require(path.is_relative_to(folder), 'Checkpoint path escapes benchmark')
            require(sha(path) == digest, f'Changed benchmark checkpoint: {path}')
            fingerprints[repo_relative(path, root=ROOT)] = digest


def valid_seconds(row):
    value = row['seconds']
    require(isinstance(value, (float, int)) and not isinstance(value, bool)
            and math.isfinite(value) and value >= 0, 'Invalid stage duration')
    return float(value)


def handshake_io_failure(diagnostic):
    text = json.dumps(diagnostic, ensure_ascii=False).lower()
    return 'permissionerror' in text and any(name in text for name in ('ready.json', 'go.json'))


def repair_outcomes(folder, fingerprints=None):
    """Reject known worker-handshake infrastructure failures, preserve algorithm outcomes."""
    folder = repo_path(folder, root=ROOT)
    config = read(folder / 'config.json')
    active = 'identity' in config
    dataset = config['identity']['dataset'] if active else config['dataset']
    policies = POLICIES if active else ('random',)
    outcomes = {}
    for policy in policies:
        for budget in (50, 150):
            cell = folder / (f'policy_{policy}/seed_1/budget_{budget}' if active else f'seed_1/budget_{budget}')
            paths = list(cell.glob('attempt_*/repair.json')) if active else [cell / 'repair.json']
            require(len(paths) == 1, 'Fresh cost benchmark must contain exactly one completed repair attempt per cell')
            stored = read(paths[0])
            diagnostic = stored if active else stored['repair']
            if fingerprints is not None:
                fingerprints[repo_relative(paths[0], root=ROOT)] = sha(paths[0])
            require(not handshake_io_failure(diagnostic),
                    f'Worker handshake PermissionError is an infrastructure failure, not normal repair cost: {paths[0]}')
            require(diagnostic['status'] in ('repaired', 'partial_target_realization', 'fallback_original')
                    and diagnostic['query_count'] == budget and len(diagnostic['queried_ids']) == budget,
                    'Unexpected repair status or paid budget in cost benchmark')
            outcomes[(policy, 1, budget)] = {'dataset': dataset, 'policy': policy, 'seed': 1, 'budget': budget,
                'repair_status': diagnostic['status'], 'repair_fallback_reason': diagnostic.get('fallback_reason'),
                'repair_error_type': diagnostic.get('error', '').split(':')[0] or None}
    return outcomes


def component(context, stage, seconds, *, method='shared', representation='shared', scope='checkpoint', note=''):
    return {**context, 'component': stage, 'method': method, 'representation': representation,
            'cost_scope': scope, 'seconds': seconds, 'clock': 'wall',
            'numeric_threads': 1, 'serial_experiment_execution': True, 'machine_exclusive': False,
            'measurement_notes': note, 'is_endpoint_total': False}


def active_components(rows, dataset, host, budgets=(50, 150)):
    """Selection includes controller training once, never also its nested sub-timers."""
    costs, setup = [], []
    require(dataset in ('sms', 'agnews'), 'A1 cost dataset must be SMS or AG News')
    for row in rows:
        valid_seconds(row)
        require(row['dataset'] == dataset and row.get('cpu_threads') == 1, 'Wrong A1 dataset or thread limit')
        require(row['split_seed'] == 20261012, 'Wrong A1 split')
        require(row.get('machine_exclusive') is False, 'Unexpected A1 exclusivity claim')
        if row['budget'] == 0:
            setup.append(component({'dataset': dataset, 'policy': 'shared', 'seed': None, 'budget': 0,
                'split_seed': row['split_seed'], 'runner': 'A1', 'host': host}, row['stage'], row['seconds'],
                method=row.get('method'), representation=row.get('representation'), scope='shared_setup',
                note='Computed once by runner; includes optional original-system/Weak references. No per-route cost allocation.'))
    for policy in POLICIES:
        selected = [r for r in rows if r['policy'] == policy]
        require(selected and {r['seed'] for r in selected} == {1}, 'Expected one A1 seed for every policy')
        require({r['budget'] for r in selected} == set(budgets), 'Wrong A1 benchmark budgets')
        previous = 0
        for budget in budgets:
            selections = [r for r in selected if r['budget'] == budget and r['stage'] == 'selection']
            expected_batches = (1 + (budget - 20) // 10) if not previous else (budget - previous) // 10
            require(len(selections) == expected_batches and sum(r['stage'] == 'selection_setup'
                    and r['budget'] == budget for r in selected) == 1, 'Missing/duplicated A1 acquisition batches or setup')
            previous = budget
        for budget in budgets:
            context = {'dataset': dataset, 'split_seed': 20261012, 'policy': policy, 'seed': 1,
                       'budget': budget, 'runner': 'A1', 'host': host}
            acquisition = [r for r in selected if r['budget'] <= budget and r['stage'] in ('selection', 'selection_setup')]
            require(any(r['stage'] == 'selection' for r in acquisition), 'Missing A1 acquisition timings')
            costs.append(component(context, 'recorded_acquisition', sum(r['seconds'] for r in acquisition),
                method='controller', representation='tfidf', scope='cumulative_to_budget',
                note='Includes selector setup and selection; entropy controller CV/fit/pool prediction/ranking already included. '
                     'Excludes random permutation construction, simulated query receipts and post-selection diagnostics/IO.'))
            local = [r for r in selected if r['budget'] == budget and r['stage'] not in ('selection', 'selection_setup')]
            expected = {('paid_cv', 'shared'), ('rule_repair', 'repaired'), ('rule_application', 'repaired'),
                        ('label_model_fit', 'repaired'), ('label_model_predict', 'repaired')} | {
                        (stage, method) for stage in ('classifier_fit', 'classifier_predict') for method in METHODS}
            keys = [(r['stage'], r['method']) for r in local]
            require(len(keys) == len(expected) and set(keys) == expected, 'Incomplete/duplicate A1 cost stages')
            for r in local:
                note = ('Test-only prediction; no training-pool prediction.' if r['stage'] == 'classifier_predict' else
                        'Label-model prediction includes both training pool and test set.' if r['stage'] == 'label_model_predict' else
                        'This checkpoint only; earlier checkpoint repair/fits are not included.')
                costs.append(component(context, r['stage'], r['seconds'], method=r['method'], representation=r['representation'], note=note))
    return costs, setup


def robustness_components(rows, dataset, host, budgets=(50, 150)):
    costs, setup = [], []
    require(dataset == 'imdb', 'A2 cost benchmark must be IMDb')
    for row in rows:
        valid_seconds(row)
        require(row['dataset'] == dataset and row.get('host') == host and row.get('numeric_threads') == 1,
                'A2 host/dataset/thread mismatch')
        require(row.get('timing_mode') == 'serial_benchmark' and row.get('timing_origin') != 'historical_replay',
                'Cannot mix historical replay/nonserial cost with fresh benchmark')
        require(not row.get('resumed'), 'A cost benchmark must not reuse partial repair timing')
        if row['budget'] == 0:
            setup.append(component({'dataset': dataset, 'policy': 'shared', 'seed': None, 'budget': 0,
                'split_seed': row['split_seed'], 'runner': 'A2', 'host': host}, row['stage'], row['seconds'],
                method=row.get('method'), representation=row.get('representation'), scope='shared_setup',
                note='Computed once by runner; cached MiniLM vector reindexing is not encoder cost.'))
    selected = [r for r in rows if r['budget']]
    require({r['seed'] for r in selected} == {1} and {r['budget'] for r in selected} == set(budgets),
            'Unexpected A2 cost seed/budget grid')
    for budget in budgets:
        context = {'dataset': dataset, 'split_seed': 20261012, 'policy': 'random', 'seed': 1,
                   'budget': budget, 'runner': 'A2', 'host': host}
        acquisition = [r for r in selected if r['budget'] <= budget and r['stage'] == 'selection_random_and_query_receipt']
        require(len(acquisition) == sum(b <= budget for b in budgets), 'Missing A2 receipt timings')
        costs.append(component(context, 'recorded_acquisition', sum(r['seconds'] for r in acquisition),
            method='controller', scope='cumulative_to_budget',
            note='Simulated query/receipt operation only. Seeded random permutation is constructed OUTSIDE the timer and is NOT measured; '
                 'not comparable to complete A1 selection time.'))
        local = [r for r in selected if r['budget'] == budget and r['stage'] != 'selection_random_and_query_receipt']
        expected = {('paid_cv', 'tfidf', None), ('repair', None, None), ('repaired_lf_apply', 'snorkel', None),
                    ('label_model_fit_train_predict', 'snorkel', None), ('label_model_test_predict', 'snorkel', None)} | {
                    ('classifier_fit_and_train_test_predict', rep, method) for rep in ('tfidf', 'minilm') for method in METHODS}
        keys = [(r['stage'], r.get('representation'), r.get('method')) for r in local]
        require(len(keys) == len(expected) and set(keys) == expected, 'Incomplete/duplicate A2 cost stages')
        for r in local:
            costs.append(component(context, r['stage'], r['seconds'], method=r.get('method', 'shared'),
                representation=r.get('representation', 'shared'),
                note='A2 retains bundled fit + TRAIN and test prediction timings. Do not equate with A1 test-only prediction scope.'
                     if r['stage'] == 'classifier_fit_and_train_test_predict' else 'Current checkpoint only; stage name defines timing boundary.'))
    return costs, setup


def encoder_costs(fingerprints):
    rows = []
    for dataset, rel in [('sms', 'representation_vectors_20261104/sms'),
                         ('agnews', 'representation_vectors_20261104/agnews'), ('imdb', 'imdb_vectors_20261106')]:
        folder = ROOT / 'outputs' / rel
        manifest_path = folder / 'manifest.json'
        item = read(manifest_path)
        fingerprints[repo_relative(manifest_path, root=ROOT)] = sha(manifest_path)
        require(item['status'] == 'completed' and item['device'] == 'cuda'
                and item['fine_tuned'] is False and item['new_label_queries'] == 0, 'Unexpected historical encoder run')
        for part in item['partitions'].values():
            path = artifact_path(part['file'], folder, root=ROOT)
            require(sha(path) == part['sha256'], 'Changed historical encoder output')
            fingerprints[repo_relative(path, root=ROOT)] = part['sha256']
        rows.append({'dataset': dataset, 'seconds': valid_seconds(item), 'device': item['device'],
            'gpu': item['runtime']['gpu'], 'cpu_threads': item['runtime']['cpu_threads'],
            'model_id': item['model_id'], 'revision': item['revision'], 'max_length': item['max_length'],
            'dimension': item['dimension'], 'batch_size': item['batch_size'],
            'encoded_rows': sum(p['shape'][0] for p in item['partitions'].values()),
            'timing_scope': 'Historical full export: asset verification, text preparation, model loading, encoding, saving and hashes.',
            'frequency': 'One-time frozen feature export, reused across seeds/budgets/methods/splits.',
            'same_serial_benchmark': False, 'host_recorded': False,
            'measurement_notes': 'Historical CUDA pipeline wall time, not pure GPU kernel time. CPU thread settings differ; '
                                 'exclude from same-host serial CPU comparisons and do not charge once per classifier.',
            'manifest_sha256': sha(manifest_path)})
    return rows


def summarize(active, robustness, output):
    active = [repo_path(p, root=ROOT) for p in active]
    robustness, output = repo_path(robustness, root=ROOT), repo_path(output, root=ROOT)
    require(len(active) == 2 and len(set([*active, robustness])) == 3, 'Need two A1 datasets and one distinct A2 run')
    fingerprints = {}
    folders = [*active, robustness]
    receipts = validate_receipts(folders, fingerprints)
    host = receipts[0]['host']
    costs, shared, repair_records = [], [], []
    datasets = set()
    for folder in folders:
        config, status = read(folder / 'config.json'), read(folder / 'status.json')
        require(status['status'] == 'completed', 'Incomplete benchmark')
        check_seals(folder, fingerprints)
        repairs = repair_outcomes(folder, fingerprints)
        repair_records.extend(repairs.values())
        rows = read(folder / 'timings.json')
        if folder in active:
            identity = config['identity']
            dataset = identity['dataset']
            require(identity['budgets'] == [50, 150] and set(identity['policies']) == set(POLICIES)
                    and status['seeds'] == [1], 'Not the declared A1 cost grid')
            datasets.add(dataset)
            c, s = active_components(rows, dataset, host)
            sources = identity['source_sha256']
            data_path, data_sha = ROOT / 'data' / (dataset + '.csv'), identity['data_sha256']
        else:
            require(config['dataset'] == 'imdb' and config['force_fresh'] is True
                    and config['timing_mode'] == 'serial_benchmark' and config['seeds'] == [1]
                    and config['budgets'] == [50, 150] and config['split_seed'] == 20261012,
                    'Not the declared fresh IMDb cost grid')
            c, s = robustness_components(rows, config['dataset'], host)
            sources = config['source_sha256']
            data_path, data_sha = repo_path(config['data_path'], root=ROOT), config['data_sha256']
        require(sha(data_path) == data_sha, 'Benchmark dataset changed')
        fingerprints[repo_relative(data_path, root=ROOT)] = data_sha
        verify_source_fingerprints(sources, root=ROOT)
        for rel in sources:
            path = repo_path(rel, root=ROOT)
            fingerprints[repo_relative(path, root=ROOT)] = sha(path)
        for row in c:
            outcome = repairs[(row['policy'], row['seed'], row['budget'])]
            row.update({k: outcome[k] for k in ('repair_status', 'repair_fallback_reason', 'repair_error_type')})
        costs.extend(c)
        shared.extend(s)
    require(datasets == {'sms', 'agnews'}, 'Missing SMS/AG News cost benchmark')
    encoders = encoder_costs(fingerprints)
    for path, digest in fingerprints.items():
        require(sha(path) == digest, 'Cost evidence changed during summary')
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / 'cost_components.csv', costs)
    write_csv(output / 'shared_setup.csv', shared)
    write_csv(output / 'encoder_costs.csv', encoders)
    result = {'status': 'passed', 'benchmarks': 3, 'host': host,
              'serial_launcher_intervals_nonoverlapping': True, 'machine_exclusive': False,
              'cost_component_rows': len(costs), 'shared_setup_rows': len(shared), 'encoder_rows': len(encoders),
              'repair_status_counts': dict(Counter(r['repair_status'] for r in repair_records)),
              'repair_outcomes': repair_records, 'handshake_io_failures_accepted': 0,
              'input_hash_checks': len(fingerprints), 'endpoint_totals_computed': False,
              'numeric_thread_limit': 1, 'input_sha256': fingerprints,
              'output_sha256': {repo_relative(output / name, root=ROOT): sha(output / name) for name in
                                ('cost_components.csv', 'shared_setup.csv', 'encoder_costs.csv')},
              'limitations': ['A1 and A2 acquisition timers cover different work; random permutation construction is unmeasured.',
                              'A1 classifier prediction is test-only; A2 classifier timing includes train predictions.',
                              'Shared setup and historical encoding must not be charged repeatedly per method.',
                              'One seed benchmark per task/policy is descriptive; no timing variance claim.'],
              'summarizer_sha256': sha(__file__)}
    write_json(output / 'verification.json', result)
    print(json.dumps({k: v for k, v in result.items() if k not in ('input_sha256', 'limitations')}, ensure_ascii=False))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--active', nargs=2, required=True, type=Path)
    parser.add_argument('--robustness', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    summarize(args.active, args.robustness, args.output)
