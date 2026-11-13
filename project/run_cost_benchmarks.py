"""Launch fresh A4 cost runs sequentially and attest their actual process intervals.

Run only after other project experiments have stopped. This launcher prevents
overlap among its own jobs, not unrelated OS activity. Incomplete jobs are never
silently reused as fresh benchmarks; completed, hash-verified jobs may be skipped.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import platform
import subprocess
import sys

from project import summarize_compute_cost as costs
from project.portable_paths import repo_path, repo_relative, artifact_path, verify_source_fingerprints, source_compatible


def utc():
    return datetime.now(timezone.utc).isoformat()


def commands(output, executable=None):
    executable = executable or sys.executable
    output = repo_path(output, root=costs.ROOT)
    result = []
    for dataset in ('sms', 'agnews'):
        folder = output / ('active_' + dataset)
        result.append((folder, [executable, '-X', 'utf8', '-m', 'project.run_active_extension',
            '--dataset', dataset, '--data', f'data/{dataset}.csv',
            '--seeds', '1', '--budgets', '50', '150', '--policies', *costs.POLICIES, '--output', repo_relative(folder, root=costs.ROOT)]))
    folder = output / 'robustness_imdb'
    result.append((folder, [executable, '-X', 'utf8', '-m', 'project.run_robustness_extension',
        '--dataset', 'imdb', '--split-seed', '20261012', '--seeds', '1', '--budgets', '50', '150',
        '--force-fresh', '--timing-mode', 'serial_benchmark', '--output', repo_relative(folder, root=costs.ROOT)]))
    return result


def verified_completed(folder, command):
    if not folder.exists():
        return False
    receipt_path = folder / 'benchmark_receipt.json'
    costs.require(receipt_path.exists(), f'Incomplete/unreceipted benchmark {folder}; preserve it and use a fresh --output root.')
    fingerprints = {}
    receipt = costs.validate_receipts([folder], fingerprints)[0]
    costs.require(costs.portable_command(receipt['command']) == costs.portable_command(command)
                  and receipt['host'] == platform.node(), 'Completed benchmark command/host differs')
    costs.check_seals(folder, fingerprints)
    costs.repair_outcomes(folder, fingerprints)
    config = costs.read(folder / 'config.json')
    source_hashes = config['identity']['source_sha256'] if 'identity' in config else config['source_sha256']
    verify_source_fingerprints(source_hashes, root=costs.ROOT)
    return True


def run(output):
    output = repo_path(output, root=costs.ROOT)
    output.mkdir(parents=True, exist_ok=True)
    jobs = commands(output)
    environment = os.environ.copy()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        environment[name] = '1'
    temporary = costs.ROOT / '.test_artifacts'
    temporary.mkdir(exist_ok=True)
    environment['TEMP'] = environment['TMP'] = str(temporary)
    plan = {'host': platform.node(), 'job_order': [p.name for p, _ in jobs],
            'commands': [costs.portable_command(c) for _, c in jobs], 'numeric_threads': 1,
            'serial_experiment_execution': True, 'machine_exclusive': False,
            'launcher_sha256': costs.sha(__file__), 'summarizer_sha256': costs.sha(costs.__file__)}
    plan_path = output / 'launch_plan.json'
    if plan_path.exists():
        recorded = costs.read(plan_path)
        recorded['commands'] = [costs.portable_command(command) for command in recorded['commands']]
        for field, source in [('launcher_sha256', __file__), ('summarizer_sha256', costs.__file__)]:
            costs.require(source_compatible(source, recorded[field], root=costs.ROOT), 'Launch implementation changed')
            recorded[field] = plan[field]
        costs.require(recorded == plan, 'Launch plan/implementation changed')
    else:
        costs.write_json(plan_path, plan)
    costs.write_json(output / 'status.json', {'status': 'running', 'started_utc': utc()})
    try:
        for folder, command in jobs:
            if verified_completed(folder, command):
                print(f'A4 verified existing benchmark: {folder.name}', flush=True)
                continue
            log = output / (folder.name + '.log')
            started = utc()
            costs.write_json(output / (folder.name + '_launch.json'), {'command': costs.portable_command(command), 'started_utc': started,
                                                                     'host': platform.node(), 'log': repo_relative(log, root=costs.ROOT)})
            print(f'A4 starting serial benchmark: {folder.name}', flush=True)
            # No files are put inside the child's fresh output directory beforehand.
            with log.open('w', encoding='utf-8') as stream:
                completed = subprocess.run(command, cwd=costs.ROOT, env=environment,
                                           stdout=stream, stderr=subprocess.STDOUT, check=False)
            finished = utc()
            costs.require(completed.returncode == 0, f'Benchmark failed ({completed.returncode}): {folder.name}; see {log}')
            # The core deliberately catches repair errors and may exit zero with
            # original-rule fallback. Do not mistake a ready.json PermissionError
            # for a fast, valid repair benchmark; retain the artifacts and stop.
            costs.repair_outcomes(folder)
            costs.write_benchmark_receipt(folder, started, finished, command=command)
            print(f'A4 completed serial benchmark: {folder.name}', flush=True)
        summary = output / 'summary'
        if summary.exists():
            verified = costs.read(summary / 'verification.json')
            costs.require(verified['status'] == 'passed' and source_compatible(costs.__file__, verified['summarizer_sha256'], root=costs.ROOT),
                          'Existing cost summary differs')
            for path, digest in verified['input_sha256'].items():
                name = repo_relative(path, root=costs.ROOT)
                if name.startswith(('project/', 'rulecleaner_src/')):
                    costs.require(source_compatible(path, digest, root=costs.ROOT), 'Cost summary source changed')
                else:
                    costs.require(costs.sha(path) == digest, 'Cost summary input changed')
            for name, digest in verified['output_sha256'].items():
                costs.require(costs.sha(artifact_path(name, summary, root=costs.ROOT)) == digest, 'Cost summary table changed')
        else:
            costs.summarize([jobs[0][0], jobs[1][0]], jobs[2][0], summary)
        costs.write_json(output / 'status.json', {'status': 'completed', 'finished_utc': utc(),
                         'benchmarks': 3, 'summary': repo_relative(summary, root=costs.ROOT), 'machine_exclusive': False})
        return summary
    except BaseException as exc:
        costs.write_json(output / 'status.json', {'status': 'failed', 'failed_utc': utc(),
                         'error': f'{type(exc).__name__}: {exc}'})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    print(run(args.output), flush=True)
