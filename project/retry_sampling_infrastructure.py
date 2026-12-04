"""Isolated, bounded handshake-I/O recovery supplement for a completed IMDb run.

This never modifies the source run or its seals. Only --execute starts work;
the default prints a frozen, score-blind plan. Each source run has one fixed
recovery directory, and an existing directory cannot launch more attempts.
"""
from __future__ import annotations

import argparse
from importlib.metadata import version
from io import StringIO
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from threadpoolctl import threadpool_limits

from project import run_sampling_revision as sampling
from project.adapter import apply_rules, build_rules
from project.budget_repair import repair_in_worker
from project.portable_paths import verify_source_fingerprints
from project.repair_worker import tree_fingerprint
from project.run_experiments import classification_metrics, feature_frame, load_data, partition_indices

ROOT, PATHS = sampling.ROOT, sampling.PATHS
read, sha, require, save_json = sampling.read, sampling.sha, sampling.require, sampling.save_json
METHODS = ('repaired', *sampling.METHODS)
MAX_ATTEMPTS = 2
POLICY = {
    'version': 'imdb-sampling-handshake-recovery-v1',
    'maximum_attempts': MAX_ATTEMPTS,
    'eligibility': 'fallback_original with tree_worker_error/worker_failed and explicit ready.json/go.json PermissionError or sharing violation only',
    'selection': 'First completed attempt without another eligible handshake error; retain partial, algorithm timeout, solver failure and low scores without another retry.',
    'evaluation': 'All attempts and selection decisions precede test scoring. Never select by test performance.',
    'reporting': 'Separate as_executed and infrastructure_recovery views. No overlay or replacement of main results.',
    'annotation': 'Exactly the original ordered paid prefix and saved C; no new labels, acquisition or CV.',
}
REPAIR_FIELDS = ('parameters', 'solver_profile', 'solver_seconds', 'worker_startup_seconds', 'repair_time_limit_seconds')


def eligible_error(diagnostic, worker_log=''):
    """Narrower than broad permission matching: timeout/partial never qualifies."""
    if diagnostic.get('status') != 'fallback_original' or diagnostic.get('fallback_reason') not in (
            'tree_worker_error', 'tree_worker_worker_failed'):
        return None
    text = str(diagnostic.get('error', ''))
    if diagnostic['fallback_reason'] == 'tree_worker_worker_failed':
        text += '\n' + worker_log
    # Require both tokens on the same exception line, not unrelated log lines.
    for line in text.splitlines():
        if re.search(r'PermissionError|sharing violation', line, re.I) and re.search(
                r'(?:[/\\]|\b)(?:ready|go)\.json\b', line, re.I):
            return line[-2000:]
    return None


def error_at(attempt):
    diagnostic = read(attempt / 'repair.json')
    log = attempt / 'repair_execution/worker/worker.log'
    return eligible_error(diagnostic, log.read_text(encoding='utf-8', errors='replace') if log.exists() else '')


def process_conflicts(processes, own_pid):
    """Ignore only this process and its launch ancestors, never live workers."""
    lookup = {int(p['ProcessId']): p for p in processes}
    excluded, current = set(), own_pid
    while current in lookup and current not in excluded:
        excluded.add(current)
        current = int(lookup[current].get('ParentProcessId') or 0)
    conflicts = []
    for process in processes:
        if int(process['ProcessId']) in excluded:
            continue
        name, command = process.get('Name', '').lower(), process.get('CommandLine') or ''
        if name in ('cbc.exe', 'cbc') or ('python' in name and re.search(
                r'project[.\\/](?:run_|retry_|repair_worker)', command)):
            conflicts.append({'pid': process['ProcessId'], 'name': process['Name'], 'command': command})
    return conflicts


def require_idle(source):
    require(read(source / 'status.json')['status'] == 'completed', 'Source run must be completed before recovery')
    require(os.name == 'nt', 'Windows process guard required for this Windows recovery')
    command = ('[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new(); '
               'Get-CimInstance Win32_Process -ErrorAction Stop | '
               'Select-Object ProcessId,ParentProcessId,Name,CommandLine | ConvertTo-Json -Compress')
    result = subprocess.run(['powershell', '-NoProfile', '-NonInteractive', '-Command', command],
                            check=True, capture_output=True, text=True, encoding='utf-8', timeout=30)
    processes = json.loads(result.stdout)
    require(isinstance(processes, list) and processes, 'Process inventory unavailable; refusing recovery')
    require(not process_conflicts(processes, os.getpid()), 'Another experiment/repair/solver process is still running')


def recovery_directory(source):
    return source.with_name(source.name + '_handshake_recovery')


def prediction_map(rows):
    result = {}
    for row in rows:
        key = row['method']
        require(key not in result, 'Duplicate prediction method in sealed cell')
        result[key] = row
    require(set(result) == set(METHODS), 'Incomplete prediction method map')
    return result


def build_plan(source):
    """Read no metric table: eligibility and all input bindings come from seals."""
    require(read(source / 'status.json')['status'] == 'completed', 'Source run must be completed before planning')
    config = read(source / 'config.json')
    require(config['identity']['dataset'] == 'imdb', 'Recovery currently scoped to IMDb sampling')
    archived_sources = verify_source_fingerprints(config['identity']['source_sha256'], root=ROOT)
    data = PATHS.resolve(config['identity']['data_file'], must_exist=True)
    require(sha(data) == config['identity']['data_sha256'], 'Dataset bytes changed')
    boundary = read(source / 'evaluation_boundary.json')
    require(boundary['all_requested_predictions_saved'] is True, 'Original evaluation boundary incomplete')
    require(boundary['seeds'] == [1, 2, 3, 4, 5] and boundary['budgets'] == [20, 50, 100, 150],
            'Recovery supplement requires the completed five-seed, four-budget run')
    require(config['environment']['python'] == sys.version, 'Python version changed')
    for package in ('numpy', 'pandas', 'scikit-learn', 'snorkel', 'torch', 'pulp', 'nltk'):
        require(config['environment'][package] == version(package), f'Package version changed: {package}')
    manifest = read(source / 'predictions_manifest.json')
    index = {}
    for row in manifest:
        key = (row['policy'], row['seed'], row['budget'], row['method'])
        require(key not in index, 'Duplicate original prediction manifest entry')
        index[key] = row
    require(len(index) == len(boundary['policies']) * 5 * 4 * len(METHODS) + 2, 'Original prediction manifest grid incomplete')
    # The original identity remains in the plan; freeze the checked current
    # source versions for this recovery, so further changes still fail closed.
    fingerprints = {name: sha(PATHS.resolve(name)) for name in archived_sources}
    for path in (data, Path(__file__), ROOT / 'project/infrastructure_retry_protocol.json',
                 ROOT / 'project/retry_robustness_infrastructure.py'):
        fingerprints[PATHS.serialize(path)] = sha(path)
    for name in ('config.json', 'split.json', 'status.json', 'predictions_manifest.json', 'evaluation_boundary.json'):
        fingerprints[PATHS.serialize(source / name)] = sha(source / name)
    baseline = sampling.verify_seal(source / 'baseline')
    baseline['files'] = PATHS.normalize_fingerprints(baseline['files'])
    fingerprints.update(baseline['files'])
    fingerprints[PATHS.serialize(source / 'baseline/complete.json')] = sha(source / 'baseline/complete.json')
    for row in baseline['rows']:
        require(index[(row['policy'], row['seed'], row['budget'], row['method'])] == row, 'Original baseline map differs from seal')
        require(baseline['files'][PATHS.serialize(sampling.prediction_path(source, row))] == row['prediction_sha256'],
                'Baseline prediction map hash differs from seal')
    cells = []
    for policy in boundary['policies']:
        for seed in boundary['seeds']:
            for budget in boundary['budgets']:
                cell = source / f'policy_{policy}/seed_{seed}/budget_{budget}'
                sealed = sampling.verify_seal(cell)
                sealed['files'] = PATHS.normalize_fingerprints(sealed['files'])
                fingerprints.update(sealed['files'])
                fingerprints[PATHS.serialize(cell / 'complete.json')] = sha(cell / 'complete.json')
                rows = prediction_map(sealed['rows'])
                attempts = {sampling.prediction_path(source, row).parent for row in rows.values()}
                require(len(attempts) == 1, 'Original cell mixes attempt paths')
                attempt = attempts.pop()
                for method, row in rows.items():
                    require(index[(policy, seed, budget, method)] == row, 'Original prediction map differs from seal')
                    require(sealed['files'][PATHS.serialize(sampling.prediction_path(source, row))] == row['prediction_sha256'],
                            'Prediction map hash differs from sealed hash')
                error = error_at(attempt)
                if error is None:
                    continue
                paid = read(attempt / 'paid_prefix.json')
                require(len(paid) == budget and len({r['id'] for r in paid}) == budget, 'Invalid original paid prefix')
                require(sampling.value_sha([r['id'] for r in paid]) == sealed['paid_ids_sha256'], 'Original paid hash mismatch')
                for name in ('paid_prefix.json', 'C_selection.json', 'repair.json', 'repair_execution/initial_tree_fingerprint.json'):
                    require(PATHS.serialize(attempt / name) in sealed['files'], 'Required recovery input is not sealed')
                cells.append({'policy': policy, 'seed': seed, 'budget': budget, 'original_cell': PATHS.serialize(cell),
                              'original_attempt': PATHS.serialize(attempt), 'error': error,
                              'paid_ids_sha256': sealed['paid_ids_sha256'], 'original_prediction_map': rows})
    return {'protocol': POLICY, 'eligibility_uses_test_scores': False, 'source': PATHS.serialize(source),
            'source_identity': config['identity'], 'original_baseline_map': baseline['rows'],
            'input_sha256': fingerprints, 'cells': cells}


def verify_frozen(plan):
    """Allow audited revisions only for source files identified by the frozen run."""
    files = PATHS.normalize_fingerprints(plan['input_sha256'])
    source_names = set(PATHS.normalize_fingerprints(plan.get('source_identity', {}).get('source_sha256', {})))
    source_names.update({'project/retry_sampling_infrastructure.py', 'project/retry_robustness_infrastructure.py'})
    source_files = {name: digest for name, digest in files.items() if name in source_names}
    verify_source_fingerprints(source_files, root=ROOT)
    PATHS.verify_fingerprints({name: digest for name, digest in files.items() if name not in source_files})


def prepare_inputs(source, plan):
    """Reconstruct feature-only frames in the exact frozen grouped split order."""
    config, split = read(source / 'config.json'), read(source / 'split.json')
    data, _ = load_data(PATHS.resolve(config['identity']['data_file']))
    features = feature_frame(data)
    ti, vi, _, method = partition_indices(features, split_seed=20261012)
    train, test = features.iloc[ti].reset_index(drop=True), features.iloc[vi].reset_index(drop=True)
    require(split == {'split_seed': 20261012, 'method': method, 'train_ids': train.id.tolist(), 'test_ids': test.id.tolist()},
            'Reconstructed split differs from original')
    train_truth = dict(zip(data.iloc[ti].id, data.iloc[ti].label))
    del data  # Test truth is loaded separately only after all retry choices freeze.
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=20000, min_df=1, lowercase=False, sublinear_tf=True)
    x_train, x_test = vectorizer.fit_transform(train.text), vectorizer.transform(test.text)
    with np.load(source / 'baseline/cache.npz', allow_pickle=False) as cache:
        require(cache['ids'].tolist() == train.id.tolist(), 'Original cache IDs changed')
        original_weak, original_matrix = cache['weak_labels'].copy(), cache['lf_matrix'].copy()
    rules = build_rules('imdb')
    require(np.array_equal(apply_rules(rules, train), original_matrix), 'Original rules differ from cached rule matrix')
    for cell in plan['cells']:
        attempt = PATHS.resolve(cell['original_attempt'])
        require(tree_fingerprint(rules) == read(attempt / 'repair_execution/initial_tree_fingerprint.json'), 'Initial rule trees changed')
        for row in read(attempt / 'paid_prefix.json'):
            require(train.id.iloc[row['position']] == row['id'] and train_truth[row['id']] == row['label'], 'Paid ID/position/label changed')
    return train, test, x_train, x_test, original_weak


def verify_controls(source, original, attempt, rows):
    """Exact prediction maps plus identical frozen feedback, C and repair input."""
    old = PATHS.resolve(original['original_attempt'])
    for name in ('paid_prefix.json', 'C_selection.json'):
        require(sha(old / name) == sha(attempt / name), f'Recovery changed {name}')
    before, after = read(old / 'repair.json'), read(attempt / 'repair.json')
    for field in (*REPAIR_FIELDS, 'dataset', 'seed', 'query_count', 'queried_ids'):
        require(before[field] == after[field], f'Recovery changed repair {field}')
    for name in ('initial_tree_fingerprint.json', 'before.npy', 'queried_feedback.csv'):
        require(sha(old / 'repair_execution' / name) == sha(attempt / 'repair_execution' / name), f'Repair input differs: {name}')
    new = prediction_map(rows)
    for method in ('Direct', 'Weak+Gold'):
        original_row = original['original_prediction_map'][method]
        old_prediction = pd.read_csv(sampling.prediction_path(source, original_row), dtype={'id': str})
        new_prediction = pd.read_csv(sampling.prediction_path(recovery_directory(source), new[method]), dtype={'id': str})
        require(old_prediction.equals(new_prediction), f'Unaffected control predictions changed: {method}')
        # Do not compare path or timing/provenance; model settings must match.
        for field in ('C', 'paid_ids_sha256', 'classifier_status'):
            require(original_row[field] == new[method][field], f'Unaffected control setting changed: {field}')
    return {'paid_prefix_byte_identical': True, 'C_selection_byte_identical': True,
            'repair_settings_identical': True, 'initial_rules_and_feedback_identical': True,
            'Direct_and_Weak_Gold_predictions_identical': True, 'original_prediction_map_verified': True}


def run_attempt(source, output, cell, attempt, inputs):
    train, test, x_train, x_test, original_weak = inputs
    old = PATHS.resolve(cell['original_attempt'])
    for name in ('paid_prefix.json', 'C_selection.json'):
        shutil.copyfile(old / name, attempt / name)
    paid, cv, diagnostic = read(attempt / 'paid_prefix.json'), read(attempt / 'C_selection.json'), read(old / 'repair.json')
    context = {key: value for key, value in cell['original_prediction_map']['repaired'].items() if key in (
        'dataset', 'split_seed', 'policy', 'seed', 'budget', 'fair_query_budget', 'selection_regime', 'comparison_regime',
        'selected_feedback_count', 'paid_budget', 'query_count', 'truth_inspected_count', 'budget_axis')}
    timer = sampling.Timer(context)
    queried = train.iloc[[r['position'] for r in paid]].reset_index(drop=True).copy()
    queried['label'] = [r['label'] for r in paid]
    with timer.measure('rule_repair', representation='snorkel', method='repaired'):
        rules, diag = repair_in_worker('imdb', queried, seed=cell['seed'], output=attempt / 'repair_execution',
            solver_profile=diagnostic['solver_profile'], solver_seconds=diagnostic['solver_seconds'],
            startup_seconds=diagnostic['worker_startup_seconds'], repair_seconds=diagnostic['repair_time_limit_seconds'],
            parameters=diagnostic['parameters'])
    diag = sampling.normalize_new_repair(attempt / 'repair_execution', diag)
    save_json(attempt / 'repair.json', diag)
    with timer.measure('rule_application', representation='snorkel', method='repaired'):
        matrix, test_matrix = apply_rules(rules, train), apply_rules(rules, test)
    weak, pred = sampling.active.fit_snorkel(matrix, test_matrix, timer, 'repaired')
    np.savez_compressed(attempt / 'train_repaired_labels.npz', ids=train.id.to_numpy(dtype=str), lf_matrix=matrix, weak_labels=weak)
    rows = [sampling.prediction_row(output, attempt, context, 'repaired', 'snorkel', pred, test.id,
        paid_ids_sha256=cell['paid_ids_sha256'], repair_status=diag['status'])]
    for route in sampling.METHODS:
        pred, detail = sampling.active.fit_lr(x_train, x_test, weak if route == 'Repair+Gold' else original_weak,
                                             paid, route, cv['selected_C'], timer)
        rows.append(sampling.prediction_row(output, attempt, context, route, 'tfidf', pred, test.id,
                    repair_status=diag['status'] if route == 'Repair+Gold' else None, **detail))
    controls = verify_controls(source, cell, attempt, rows)
    return {'rows': rows, 'timings': timer.rows, 'controls': controls, 'eligible_io_failure': error_at(attempt),
            'repair_status': diag['status'], 'fallback_reason': diag.get('fallback_reason')}


def bounded_attempts(cell, output, execute, before_attempt, on_progress):
    """Crash fail-closed; a completed timeout/partial is terminal, even if bad."""
    record = {**cell, 'attempts': [], 'accepted_attempt': None, 'status': 'pending'}
    on_progress(record)
    for number in range(1, MAX_ATTEMPTS + 1):
        before_attempt()
        folder = output / f'policy_{cell["policy"]}/seed_{cell["seed"]}/budget_{cell["budget"]}/attempt_{number:02d}'
        folder.mkdir(parents=True, exist_ok=False)
        attempt = {'number': number, 'path': PATHS.serialize(folder), 'status': 'started'}
        record['attempts'].append(attempt)
        on_progress(record)
        started = time.perf_counter()
        try:
            result = execute(folder)
            result['whole_attempt_wall_seconds'] = time.perf_counter() - started
            sampling.seal(folder, result)
            attempt.update(status='completed', seal_sha256=sha(folder / 'complete.json'), **result)
        except BaseException as error:
            attempt.update(status='failed', error=f'{type(error).__name__}: {error}', whole_attempt_wall_seconds=time.perf_counter() - started)
            record['status'] = 'execution_failed_no_automatic_retry'
            on_progress(record)
            raise
        if not result['eligible_io_failure']:
            record.update(accepted_attempt=attempt['path'], status='completed')
            on_progress(record)
            return record
        on_progress(record)
    record['status'] = 'unresolved_handshake_io'
    on_progress(record)
    return record


def write_report(source, output, plan, index):
    """Only called after all attempts/choices have been persisted; no selection."""
    split = read(source / 'split.json')
    data, _ = load_data(PATHS.resolve(plan['source_identity']['data_file']))
    truth = data.set_index('id').loc[split['test_ids'], 'label'].to_numpy()
    rows = []
    for cell in index['cells']:
        original_diag = read(PATHS.resolve(cell['original_attempt']) / 'repair.json')
        views = [('as_executed', source, cell['original_prediction_map'].values(), original_diag['status'], original_diag.get('fallback_reason'), False)]
        for attempt in cell['attempts']:
            views.append(('infrastructure_recovery', output, attempt['rows'], attempt['repair_status'], attempt['fallback_reason'], attempt['path'] == cell['accepted_attempt']))
        for view, run, predictions, status, reason, selected in views:
            for row in predictions:
                path = sampling.prediction_path(run, row)
                require(sha(path) == row['prediction_sha256'], 'Report prediction changed')
                frame = pd.read_csv(path, dtype={'id': str})
                require(frame.id.tolist() == split['test_ids'], 'Report prediction IDs differ')
                rows.append({**row, 'view': view, 'selected_recovery': selected, 'cell_repair_status': status,
                             'cell_fallback_reason': reason, 'prediction_run': PATHS.serialize(run),
                             **classification_metrics(truth, frame.prediction.to_numpy(), 'imdb')})
    save_json(output / 'comparison.json', rows)
    pd.DataFrame(rows).to_csv(output / 'comparison.csv', index=False)
    sensitivity = []
    policies = {cell['policy'] for cell in index['cells']}
    selected = {(row['policy'], row['seed'], row['budget'], row['method']): row for row in rows if row['selected_recovery']}
    for row in read(source / 'predictions_manifest.json'):
        if row['policy'] not in policies:
            continue
        path = sampling.prediction_path(source, row)
        require(sha(path) == row['prediction_sha256'], 'Original sensitivity prediction changed')
        frame = pd.read_csv(path, dtype={'id': str})
        require(frame.id.tolist() == split['test_ids'], 'Sensitivity test IDs changed')
        original = {**row, 'prediction_run': PATHS.serialize(source),
                    **classification_metrics(truth, frame.prediction.to_numpy(), 'imdb')}
        key = (row['policy'], row['seed'], row['budget'], row['method'])
        recovery = selected.get(key, original)
        sensitivity.extend([{**original, 'view': 'as_executed', 'recovered_cell': False},
                            {**recovery, 'view': 'recovery_sensitivity', 'recovered_cell': key in selected}])
    table = pd.DataFrame(sensitivity)
    table.to_csv(output / 'affected_policies_all_seed_results.csv', index=False)
    if not table.empty:
        means = table.groupby(['view', 'policy', 'budget', 'method']).macro_f1.agg(['mean', 'std', 'count']).reset_index()
        require((means['count'] == 5).all(), 'Sensitivity means require exactly five seeds')
        means.to_csv(output / 'sensitivity_mean_by_budget.csv', index=False)
        aucs = []
        for keys, group in table.loc[table.fair_query_budget].groupby(['view', 'policy', 'seed', 'method']):
            group = group.sort_values('budget')
            require(group.budget.tolist() == [20, 50, 100, 150], 'Sensitivity AUC requires the complete budget grid')
            aucs.append(dict(zip(('view', 'policy', 'seed', 'method'), keys),
                             normalized_macro_f1_auc_20_150=float(np.trapezoid(group.macro_f1, group.budget) / 130)))
        pd.DataFrame(aucs, columns=['view', 'policy', 'seed', 'method', 'normalized_macro_f1_auc_20_150']).to_csv(
            output / 'sensitivity_auc_per_seed.csv', index=False)
    else:
        pd.DataFrame(columns=['view', 'policy', 'budget', 'method', 'mean', 'std', 'count']).to_csv(
            output / 'sensitivity_mean_by_budget.csv', index=False)
        pd.DataFrame(columns=['view', 'policy', 'seed', 'method', 'normalized_macro_f1_auc_20_150']).to_csv(
            output / 'sensitivity_auc_per_seed.csv', index=False)
    lines = ['# IMDb sampling handshake recovery supplement', '',
        'The original run and main results are unchanged. `as_executed` preserves the observed infrastructure fallback. '
        '`infrastructure_recovery` is a separate controlled supplement; the Windows handshake failure is not an algorithm timeout.', '',
        'Exactly the original paid labels and saved C are reused. Every attempt is retained. The first attempt without another '
        'eligible handshake I/O failure is selected regardless of repair status or score; partial realization and 600-second '
        'timeouts receive no additional retry. No extra annotation queries are charged.', '',
        f'Status: {index["status"]}. Eligible cells: {len(index["cells"])}. Setup wall seconds: {index["setup_wall_seconds"]:.3f}.', '',
        'Retry wall time is supplemental execution overhead and must not replace main-run or serial benchmark timing.', '',
        f'[Original unchanged run](../{source.name}/) · [Frozen recovery plan](recovery_plan.json) · '
        '[All attempts and controls](recovery_index.json) · [Affected-cell comparisons](comparison.csv) · '
        '[All five seeds and four budgets, both views](affected_policies_all_seed_results.csv).', '',
        'The explicit `recovery_sensitivity` view substitutes only accepted recovery cells in a separate table. '
        'It never changes `as_executed`. [Five-seed means](sensitivity_mean_by_budget.csv) and '
        '[per-seed normalized trapezoid AUC over budgets 20–150](sensitivity_auc_per_seed.csv) provide the replacement sensitivity. '
        'AUC is reported only for matched paid-budget policies; oracle controls remain separate feedback-size diagnostics and are excluded from AUC.', '',
        '| Policy | Seed | Budget | Original cause | Attempts | Recovery status |', '|---|---:|---:|---|---:|---|']
    for cell in index['cells']:
        status = cell['attempts'][-1]['repair_status'] if cell['accepted_attempt'] else cell['status']
        lines.append(f'| {cell["policy"]} | {cell["seed"]} | {cell["budget"]} | handshake PermissionError/sharing violation | {len(cell["attempts"])} | {status} |')
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def verify_recovery(source):
    output = recovery_directory(source)
    plan, index = read(output / 'recovery_plan.json'), read(output / 'recovery_index.json')
    verify_frozen(plan)
    input_hashes = PATHS.normalize_fingerprints(plan['input_sha256'])
    require(PATHS.resolve(plan['source']) == source.resolve(), 'Recovery source changed')
    require(index['plan_sha256'] == sha(output / 'recovery_plan.json'), 'Frozen recovery plan changed')
    require(index['status'] in ('completed', 'unresolved_handshake_io'), 'Recovery execution is incomplete')
    require(len(index['cells']) == len(plan['cells']), 'Recovery cell grid incomplete')
    for planned, cell in zip(plan['cells'], index['cells']):
        require(all(cell[key] == value for key, value in planned.items()), 'Recovery plan cell changed')
        require(1 <= len(cell['attempts']) <= MAX_ATTEMPTS, 'Retry attempt cap exceeded')
        selected = None
        for number, attempt in enumerate(cell['attempts'], 1):
            folder = PATHS.resolve(attempt['path'])
            require(folder.is_relative_to(output) and folder.name == f'attempt_{number:02d}', 'Invalid retry attempt path/order')
            require(attempt['status'] == 'completed' and sha(folder / 'complete.json') == attempt['seal_sha256'], 'Attempt seal changed')
            sealed = sampling.verify_seal(folder)
            # Downstream reports must rehash the actual recovered predictions,
            # rules and diagnostics, not only the index containing their hashes.
            input_hashes.update(PATHS.normalize_fingerprints(sealed['files']))
            input_hashes[PATHS.serialize(folder / 'complete.json')] = attempt['seal_sha256']
            require(all(attempt[key] == value for key, value in sealed.items() if key != 'files'), 'Index differs from attempt seal')
            verify_controls(source, cell, folder, sealed['rows'])
            diagnostic = read(folder / 'repair.json')
            require(attempt['repair_status'] == diagnostic['status'] and
                    attempt['fallback_reason'] == diagnostic.get('fallback_reason') and
                    attempt['eligible_io_failure'] == error_at(folder), 'Attempt status differs from diagnostic evidence')
            require(selected is None, 'Another attempt occurred after a terminal result')
            if error_at(folder) is None:
                selected = attempt['path']
        require(selected == cell['accepted_attempt'], 'Recovery did not select the first non-I/O result')
        require(cell['status'] == ('completed' if selected else 'unresolved_handshake_io'), 'Cell recovery status inconsistent')
        require(selected is not None or len(cell['attempts']) == MAX_ATTEMPTS, 'Unresolved recovery did not exhaust its bounded attempts')
    expected_status = 'completed' if all(c['accepted_attempt'] for c in index['cells']) else 'unresolved_handshake_io'
    require(index['status'] == expected_status, 'Global recovery status inconsistent')
    score_count = verify_report(source, output, plan, index)
    verify_frozen({**plan, 'input_sha256': input_hashes})
    output_hashes = {p.name: sha(p) for p in output.iterdir() if p.is_file() and p.name != 'verification.json'}
    if (output / 'verification.json').exists():
        previous = read(output / 'verification.json')
        require(previous['output_sha256'] == output_hashes, 'Sealed recovery report changed')
        require(PATHS.normalize_fingerprints(previous['input_sha256']) == input_hashes,
                'Sealed recovery artifact bindings changed')
    return {'status': 'passed', 'cells': len(index['cells']), 'original_fingerprints_verified': True,
            'independent_metric_values_checked': score_count, 'input_sha256': input_hashes,
            'input_sha256_path_base': 'repository', 'output_sha256': output_hashes,
            'output_sha256_path_base': 'recovery_output', 'output_root': PATHS.serialize(output)}


def verify_report(source, output, plan, index):
    """Recompute confusion counts and validate both report views without fitting."""
    split = read(source / 'split.json')
    data, _ = load_data(PATHS.resolve(plan['source_identity']['data_file']))
    truth = data.set_index('id').loc[split['test_ids'], 'label'].to_numpy()
    cached = {}
    def metrics(run, row):
        key = (str(run), row['prediction_file'], row['prediction_sha256'])
        if key not in cached:
            path = sampling.prediction_path(run, row)
            require(sha(path) == row['prediction_sha256'], 'Audit prediction hash mismatch')
            frame = pd.read_csv(path, dtype={'id': str})
            require(frame.id.tolist() == split['test_ids'], 'Audit prediction ID mismatch')
            pred, f1 = frame.prediction.to_numpy(), []
            values = {'accuracy': float(np.mean(pred == truth))}
            for label in (0, 1):
                tp = int(((pred == label) & (truth == label)).sum())
                fp = int(((pred == label) & (truth != label)).sum())
                fn = int(((pred != label) & (truth == label)).sum())
                f1.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)
                values[f'recall_class_{label}'] = tp / (tp + fn) if tp + fn else 0.0
            values['macro_f1'] = sum(f1) / 2
            cached[key] = values
        return cached[key]
    def check_csv(name, expected):
        if not len(expected.columns):
            require(not (output / name).read_text(encoding='utf-8').strip(), f'Unexpected nonempty report: {name}')
            return
        # Compare parsed forms to account only for CSV's null/string conversion.
        normalized = pd.read_csv(StringIO(expected.to_csv(index=False)))
        actual = pd.read_csv(output / name)
        if 'prediction_run' in normalized and 'prediction_run' in actual:
            for table in (actual, normalized):
                table['prediction_run'] = table['prediction_run'].map(PATHS.serialize)
        pd.testing.assert_frame_equal(actual, normalized, check_exact=False, rtol=1e-12, atol=1e-12)
    expected = []
    for cell in index['cells']:
        diagnostic = read(PATHS.resolve(cell['original_attempt']) / 'repair.json')
        variants = [(source, 'as_executed', cell['original_prediction_map'].values(), diagnostic['status'], diagnostic.get('fallback_reason'), False)]
        variants.extend((output, 'infrastructure_recovery', attempt['rows'], attempt['repair_status'], attempt['fallback_reason'],
                         attempt['path'] == cell['accepted_attempt']) for attempt in cell['attempts'])
        for run, view, predictions, status, reason, selected in variants:
            for row in predictions:
                expected.append({**row, 'view': view, 'selected_recovery': selected, 'cell_repair_status': status,
                                 'cell_fallback_reason': reason, 'prediction_run': PATHS.serialize(run), **metrics(run, row)})
    actual = read(output / 'comparison.json')
    require(len(actual) == len(expected), 'Comparison row count changed')
    for before, after in zip(expected, actual):
        require(before.keys() == after.keys(), 'Comparison schema changed')
        after = {**after, 'prediction_run': PATHS.serialize(after['prediction_run'])}
        for key, value in before.items():
            require(abs(value - after[key]) < 1e-12 if key in ('macro_f1', 'accuracy', 'recall_class_0', 'recall_class_1')
                    else value == after[key], f'Comparison value changed: {key}')
    # Preserve the JSON's column order while testing its separately serialized CSV.
    check_csv('comparison.csv', pd.DataFrame(actual))
    policies = {cell['policy'] for cell in index['cells']}
    selected = {(r['policy'], r['seed'], r['budget'], r['method']): r for r in actual if r['selected_recovery']}
    all_seeds = []
    for row in read(source / 'predictions_manifest.json'):
        if row['policy'] not in policies:
            continue
        original = {**row, 'prediction_run': PATHS.serialize(source), **metrics(source, row)}
        key = (row['policy'], row['seed'], row['budget'], row['method'])
        all_seeds.extend([{**original, 'view': 'as_executed', 'recovered_cell': False},
                          {**selected.get(key, original), 'view': 'recovery_sensitivity', 'recovered_cell': key in selected}])
    table = pd.DataFrame(all_seeds)
    # Metric ordering differs intentionally between the independent calculations.
    if not table.empty:
        ordered_columns = pd.read_csv(output / 'affected_policies_all_seed_results.csv', nrows=0).columns.tolist()
        require(set(ordered_columns) == set(table.columns), 'Sensitivity table schema changed')
        table = table[ordered_columns]
    check_csv('affected_policies_all_seed_results.csv', table)
    if not table.empty:
        means = table.groupby(['view', 'policy', 'budget', 'method']).macro_f1.agg(['mean', 'std', 'count']).reset_index()
        require((means['count'] == 5).all(), 'Audit requires five seeds for every mean')
        check_csv('sensitivity_mean_by_budget.csv', means)
        aucs = []
        for keys, group in table.loc[table.fair_query_budget].groupby(['view', 'policy', 'seed', 'method']):
            group = group.sort_values('budget')
            budgets, scores = group.budget.tolist(), group.macro_f1.tolist()
            require(budgets == [20, 50, 100, 150], 'Audit AUC grid mismatch')
            auc = sum((budgets[i + 1] - budgets[i]) * (scores[i + 1] + scores[i]) / 2 for i in range(3)) / 130
            aucs.append(dict(zip(('view', 'policy', 'seed', 'method'), keys), normalized_macro_f1_auc_20_150=auc))
        check_csv('sensitivity_auc_per_seed.csv', pd.DataFrame(aucs,
                  columns=['view', 'policy', 'seed', 'method', 'normalized_macro_f1_auc_20_150']))
    else:
        check_csv('sensitivity_mean_by_budget.csv', pd.DataFrame(columns=['view', 'policy', 'budget', 'method', 'mean', 'std', 'count']))
        check_csv('sensitivity_auc_per_seed.csv', pd.DataFrame(columns=['view', 'policy', 'seed', 'method', 'normalized_macro_f1_auc_20_150']))
    return len(cached) * 4


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--execute', action='store_true')
    group.add_argument('--verify-only', action='store_true')
    args = parser.parse_args(argv)
    source = PATHS.resolve(args.input, must_exist=True)
    if args.verify_only:
        result = verify_recovery(source)
        print(json.dumps(result))
        return result
    plan = build_plan(source)
    if not args.execute:
        print(json.dumps(plan, indent=2))
        return plan
    require_idle(source)
    output = recovery_directory(source)
    require(not output.exists(), 'Recovery directory already exists; use --verify-only. Never relaunch or exceed the frozen attempt cap.')
    execution_started = time.perf_counter()
    output.mkdir()
    save_json(output / 'recovery_plan.json', plan)
    index = {'status': 'running', 'plan_sha256': sha(output / 'recovery_plan.json'), 'cells': [], 'setup_wall_seconds': 0.0}
    save_json(output / 'recovery_index.json', index)
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = '1'
    import torch
    torch.set_num_threads(1)
    try:
        with threadpool_limits(limits=1):
            started = time.perf_counter()
            inputs = prepare_inputs(source, plan) if plan['cells'] else None
            index['setup_wall_seconds'] = time.perf_counter() - started
            for cell in plan['cells']:
                position = len(index['cells'])
                def progress(record):
                    if len(index['cells']) == position:
                        index['cells'].append(record)
                    else:
                        index['cells'][position] = record
                    save_json(output / 'recovery_index.json', index)
                def guard():
                    require_idle(source)
                    verify_frozen(plan)
                bounded_attempts(cell, output, lambda attempt: run_attempt(source, output, cell, attempt, inputs), guard, progress)
            verify_frozen(plan)
            index['status'] = 'completed' if all(c['accepted_attempt'] for c in index['cells']) else 'unresolved_handshake_io'
            index['execution_wall_seconds_before_report'] = time.perf_counter() - execution_started
            save_json(output / 'recovery_index.json', index)
            write_report(source, output, plan, index)
            verification = verify_recovery(source)
            save_json(output / 'verification.json', verification)
            verify_frozen(plan)
    except BaseException as error:
        index.update(status='failed_no_automatic_retry', error=f'{type(error).__name__}: {error}')
        save_json(output / 'recovery_index.json', index)
        raise
    print(json.dumps({'status': index['status'], 'cells': len(index['cells']), 'output': PATHS.serialize(output)}))
    return index


if __name__ == '__main__':
    main()
