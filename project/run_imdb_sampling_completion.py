"""Extend frozen sampling implementations to IMDb without editing historical code.

Run from the repository root with relative --data / --output paths. The active
stage retains the original joint policy and uncertainty controller; the sampling
stage retains the prediction-stratified and privileged feedback controls.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import os
from pathlib import Path

from threadpoolctl import threadpool_limits

from project import run_active_extension as active
from project import run_sampling_revision as sampling
from project.portable_paths import project_paths

ROOT = Path(__file__).resolve().parents[1]
PATHS = project_paths(ROOT)
STAGE_POLICIES = {'active': active.POLICIES, 'sampling': sampling.POLICIES}
DEFAULT_POLICIES = {
    'active': ['disagreement_diversity', 'direct_uncertainty'],
    'sampling': ['predicted_stratified', 'oracle_true_stratified', 'oracle_paper_feedback'],
}
EXTENSION_SOURCES = (
    'project/run_imdb_sampling_completion.py',
    'project/imdb_active_completion_protocol.json',
    'project/imdb_sampling_completion_protocol.json',
    'project/budget_protocol_imdb.json',
)


@contextmanager
def imdb_implementation(stage):
    """Pin extension sources while retaining the unmodified algorithm modules."""
    runner = active if stage == 'active' else sampling
    prior_protocol, prior_sources = runner.PROTOCOL, runner.base.SOURCE_FILES
    runner.PROTOCOL = ROOT / f'project/imdb_{stage}_completion_protocol.json'
    runner.base.SOURCE_FILES = tuple(sorted(set(prior_sources) | set(EXTENSION_SOURCES)))
    try:
        yield runner
    finally:
        runner.PROTOCOL, runner.base.SOURCE_FILES = prior_protocol, prior_sources


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=STAGE_POLICIES)
    parser.add_argument('--data', default='data/imdb.csv')
    parser.add_argument('--output', required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3, 4, 5])
    parser.add_argument('--budgets', type=int, nargs='+', default=[20, 50, 100, 150])
    parser.add_argument('--policies', nargs='+')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args(argv)
    args.dataset = 'imdb'
    args.policies = args.policies or DEFAULT_POLICIES[args.stage].copy()
    active.require(args.budgets in ([20], [20, 50], [50, 150], [20, 50, 100, 150]), 'Unexpected budget grid')
    active.require(args.seeds == sorted(set(args.seeds)) and set(args.seeds) <= set(range(1, 6)), 'Unexpected query seeds')
    active.require(len(args.policies) == len(set(args.policies)) and
                   set(args.policies) <= set(STAGE_POLICIES[args.stage]), 'Policy not implemented by this stage')
    args.data, args.output = PATHS.resolve(args.data, must_exist=True), PATHS.resolve(args.output)
    return args


def main(argv=None):
    args = parse_args(argv)
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = '1'
    import torch
    torch.set_num_threads(1)
    with imdb_implementation(args.stage) as runner, threadpool_limits(limits=1):
        if args.verify_only:
            return runner.verify(args.output, args.data)
        try:
            return runner.run(args)
        except BaseException as error:
            if getattr(args, '_started', False) or getattr(args, '_run_started', False):
                active.save_json(args.output / 'status.json', {'status': 'failed', 'error': f'{type(error).__name__}: {error}'})
            raise


if __name__ == '__main__':
    main()
