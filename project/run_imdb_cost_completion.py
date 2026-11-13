"""Fresh, serial IMDb counterpart of the SMS/AG active-selection CPU cost run.

Launch only after all other project training jobs have stopped. This records
sequencing within this launcher, not exclusive use of the operating system.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
import platform
import subprocess
import sys

from project import summarize_compute_cost as common
from project.portable_paths import repo_path, repo_relative, verify_source_fingerprints


def utc():
    return datetime.now(timezone.utc).isoformat()


def components(rows, host):
    """Validate every recorded stage before aggregating cumulative acquisition."""
    result, setup = [], []
    for row in rows:
        common.valid_seconds(row)
        common.require(row['dataset'] == 'imdb' and row['split_seed'] == 20261012
                       and row['cpu_threads'] == 1 and row['machine_exclusive'] is False,
                       'Wrong IMDb timing context')
        if row['budget'] == 0:
            common.require(row['policy'] == 'shared', 'Unexpected setup policy')
            setup.append(common.component(
                {'dataset': 'imdb', 'split_seed': 20261012, 'policy': 'shared',
                 'seed': None, 'budget': 0, 'runner': 'A1', 'host': host},
                row['stage'], row['seconds'], method=row.get('method'),
                representation=row.get('representation'), scope='shared_setup',
                note='Computed once per fresh runner; not assigned to individual routes.'))
    setup_keys = [(row['stage'], row.get('method')) for row in rows if row['budget'] == 0]
    expected_setup = {('text_representation', None), ('rule_application', 'original'),
        ('label_model_fit', 'original'), ('label_model_predict', 'original'),
        ('classifier_fit', 'Weak'), ('classifier_predict', 'Weak')}
    common.require(len(setup_keys) == len(expected_setup) and set(setup_keys) == expected_setup,
                   'Missing or duplicate shared setup stages')
    paid = [row for row in rows if row['budget']]
    common.require({row['policy'] for row in paid} == set(common.POLICIES), 'Incomplete cost policy grid')
    expected = {('paid_cv', 'shared'), ('rule_repair', 'repaired'), ('rule_application', 'repaired'),
                ('label_model_fit', 'repaired'), ('label_model_predict', 'repaired')} | {
                (stage, method) for stage in ('classifier_fit', 'classifier_predict') for method in common.METHODS}
    for policy in common.POLICIES:
        selected = [row for row in paid if row['policy'] == policy]
        common.require({row['seed'] for row in selected} == {1}
                       and {row['budget'] for row in selected} == {50, 150}, 'Wrong cost seed/budgets')
        for budget, batches in ((50, 4), (150, 10)):
            local = [row for row in selected if row['budget'] == budget]
            common.require(sum(row['stage'] == 'selection' for row in local) == batches
                           and sum(row['stage'] == 'selection_setup' for row in local) == 1,
                           'Missing or duplicate acquisition timings')
            context = {'dataset': 'imdb', 'split_seed': 20261012, 'policy': policy,
                       'seed': 1, 'budget': budget, 'runner': 'A1', 'host': host}
            acquisition = [row for row in selected if row['budget'] <= budget
                           and row['stage'] in ('selection', 'selection_setup')]
            result.append(common.component(context, 'recorded_acquisition',
                sum(row['seconds'] for row in acquisition), method='controller',
                representation='tfidf', scope='cumulative_to_budget',
                note='Selector setup and selection, including entropy-controller CV/fit/predict; '
                     'excludes simulated label receipts, post-selection diagnostics, and IO.'))
            stages = [row for row in local if row['stage'] not in ('selection', 'selection_setup')]
            keys = [(row['stage'], row['method']) for row in stages]
            common.require(len(keys) == len(expected) and set(keys) == expected, 'Incomplete or duplicate fit stages')
            for row in stages:
                note = ('Test-only prediction.' if row['stage'] == 'classifier_predict' else
                        'Prediction on training pool and test set.' if row['stage'] == 'label_model_predict' else
                        'This checkpoint only; earlier checkpoint repairs/fits are excluded.')
                result.append(common.component(context, row['stage'], row['seconds'],
                    method=row['method'], representation=row['representation'], note=note))
    common.require(len(result) == 72 and bool(setup), 'Wrong component count or missing shared setup')
    return result, setup


def summarize(folder, report):
    folder, report = repo_path(folder), repo_path(report)
    fingerprints = {}
    receipt = common.validate_receipts([folder], fingerprints)[0]
    common.check_seals(folder, fingerprints)
    outcomes = common.repair_outcomes(folder, fingerprints)
    config, status = common.read(folder / 'config.json'), common.read(folder / 'status.json')
    identity = config['identity']
    common.require(status['status'] == 'completed' and status['seeds'] == [1]
                   and identity['dataset'] == 'imdb' and identity['budgets'] == [50, 150]
                   and set(identity['policies']) == set(common.POLICIES), 'Wrong serial benchmark grid')
    verify_source_fingerprints(identity['source_sha256'])
    data = repo_path('data/imdb.csv')
    common.require(common.sha(data) == identity['data_sha256'], 'Changed benchmark data')
    fingerprints[repo_relative(data)] = identity['data_sha256']
    rows, setup = components(common.read(folder / 'timings.json'), receipt['host'])
    for row in rows:
        row.update(outcomes[(row['policy'], row['seed'], row['budget'])])
    report.mkdir(parents=True, exist_ok=True)
    common.write_csv(report / 'cost_components.csv', rows)
    common.write_csv(report / 'shared_setup.csv', setup)
    common.write_csv(report / 'repair_outcomes.csv', list(outcomes.values()))
    prior_receipt = repo_path('outputs/cost_benchmarks_retry1_20261110/active_sms/benchmark_receipt.json')
    prior_host = common.read(prior_receipt)['host'] if prior_receipt.exists() else None
    audit = {'status': 'passed', 'benchmark': repo_relative(folder), 'components': len(rows),
        'shared_setup_components': len(setup), 'conditions': len(outcomes),
        'host': receipt['host'], 'same_host_as_previous_sms_benchmark': receipt['host'] == prior_host,
        'serial_experiment_execution': True, 'machine_exclusive': False, 'numeric_threads': 1,
        'new_label_budget_comparison': False, 'per_policy_seeds': [1], 'budgets': [50, 150],
        'scope': 'Measured components; not summed endpoint cost. New fresh repair executions, not cached replay.',
        'input_sha256': fingerprints, 'source_sha256': {repo_relative(__file__): common.sha(__file__),
            'project/summarize_compute_cost.py': common.sha(common.__file__)},
        'output_sha256': {name: common.sha(report / name) for name in
            ('cost_components.csv', 'shared_setup.csv', 'repair_outcomes.csv')}}
    common.write_json(report / 'verification.json', audit)
    return audit


def run(output, report):
    output, report = repo_path(output), repo_path(report)
    common.require(not output.exists(), 'Fresh cost run requires a new directory; preserve failed runs')
    output.mkdir(parents=True)
    folder = output / 'active_imdb'
    command = [sys.executable, '-X', 'utf8', '-m', 'project.run_imdb_sampling_completion',
        '--stage', 'active', '--data', 'data/imdb.csv', '--output', repo_relative(folder),
        '--seeds', '1', '--budgets', '50', '150', '--policies', *common.POLICIES]
    environment = os.environ.copy()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        environment[name] = '1'
    temporary = repo_path('.test_artifacts')
    temporary.mkdir(exist_ok=True)
    environment['TEMP'] = environment['TMP'] = str(temporary)
    started = utc()
    common.write_json(output / 'launch_plan.json', {'started_utc': started, 'host': platform.node(),
        'command': common.portable_command(command), 'numeric_threads': 1,
        'sequencing_requirement': 'Caller must confirm other project training has stopped before launch; '
                                  'the launcher does not detect unrelated processes.',
        'machine_exclusive': False,
        'launcher_sha256': common.sha(__file__)})
    common.write_json(output / 'status.json', {'status': 'running', 'started_utc': started})
    try:
        with (output / 'active_imdb.log').open('w', encoding='utf-8') as stream:
            completed = subprocess.run(command, cwd=common.ROOT, env=environment,
                                       stdout=stream, stderr=subprocess.STDOUT, check=False)
        finished = utc()
        common.require(completed.returncode == 0, f'IMDb cost worker failed: {completed.returncode}')
        common.repair_outcomes(folder)
        common.write_benchmark_receipt(folder, started, finished, command=command)
        audit = summarize(folder, report)
        common.write_json(output / 'status.json', {'status': 'completed', 'finished_utc': utc(),
            'report': repo_relative(report), 'conditions': 6})
        return audit
    except BaseException as error:
        common.write_json(output / 'status.json', {'status': 'failed', 'finished_utc': utc(),
            'error': f'{type(error).__name__}: {error}'})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='outputs/imdb_cost_completion_20261110')
    parser.add_argument('--report', default='reports/imdb_cost_completion_20261110')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args(argv)
    if args.verify_only:
        return summarize(repo_path(args.output) / 'active_imdb', args.report)
    return run(args.output, args.report)


if __name__ == '__main__':
    print(main(), flush=True)
