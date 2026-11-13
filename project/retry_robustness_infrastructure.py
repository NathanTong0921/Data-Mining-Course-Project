"""Retry only prespecified handshake I/O failures; never select by test score."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import pandas as pd
from project.run_experiments import save_json
from project.encode_minilm import file_hash
from project.portable_paths import repo_path, repo_relative, verify_source_fingerprints

PROTOCOL = Path(__file__).with_name('infrastructure_retry_protocol.json')
ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(repo_path(path, root=ROOT).read_text(encoding='utf-8-sig'))


def eligible_error(diag, worker_log=''):
    """Do not turn timeouts, solver failures, arbitrary permissions or partial repair into retries."""
    if diag.get('status') != 'fallback_original':
        return None
    texts = [diag.get('error','')]
    if diag.get('fallback_reason') == 'tree_worker_worker_failed':
        texts.append(worker_log)
    for text in texts:
        if not isinstance(text, str):
            continue
        if re.search(r'PermissionError|sharing violation', text, re.I) and re.search(r'(?:ready|go)\.json',text,re.I):
            return text[-2000:]
    return None


def reason(cell):
    cell = repo_path(cell, root=ROOT)
    diag = read(cell/'repair.json')['repair']
    log = cell/'repair_execution/worker/worker.log'
    return eligible_error(diag, log.read_text(encoding='utf-8',errors='replace') if log.exists() else '')


def portable_retry(record):
    """Normalize a copy; historical retry receipts are never rewritten."""
    result = dict(record)
    for field in ('original', 'accepted_retry'):
        if result.get(field):
            result[field] = repo_relative(result[field], root=ROOT)
    if 'attempts' in result:
        result['attempts'] = [{**item, 'path': repo_relative(item['path'], root=ROOT)}
                              for item in result['attempts']]
    return result


def verify_controls(original, retry, seed, budget):
    original, retry = repo_path(original, root=ROOT), repo_path(retry, root=ROOT)
    old_config,new_config = read(original/'config.json'),read(retry/'config.json')
    for field in ('dataset','split_seed','data_sha256','protocol'):
        if old_config[field] != new_config[field]:
            raise ValueError(f'Retry changed {field}')
    # Only explicitly registered path migrations may differ between revisions.
    for config in (old_config, new_config):
        verify_source_fingerprints(config['source_sha256'], root=ROOT)
    if read(original/'split.json') != read(retry/'split.json'):
        raise ValueError('Retry changed split')
    suffix = Path(f'seed_{seed}/budget_{budget}')
    for name in ('paid_prefix.json','C_selection.json'):
        if read(original/suffix/name) != read(retry/suffix/name):
            raise ValueError(f'Retry changed {name}')
    old_repair,new_repair = (read(p/suffix/'repair.json')['repair'] for p in (original,retry))
    for field in ('parameters','solver_profile','solver_seconds','repair_time_limit_seconds','worker_startup_seconds'):
        if old_repair[field] != new_repair[field]:
            raise ValueError(f'Retry changed repair setting {field}')
    predictions = [Path('baseline/snorkel_original_test_predictions.csv')] + [
        suffix/f'{rep}_{method}_test_predictions.csv' for rep in ('tfidf','minilm') for method in ('Direct','Weak_Gold')]
    for path in predictions:
        old,new = (pd.read_csv(p/path,dtype={'id':str}) for p in (original,retry))
        if not old.equals(new):
            raise ValueError(f'Unaffected control changed in retry: {path}')
    return {'paid_prefix_identical':True,'C_selection_identical':True,'split_identical':True,
        'unchanged_control_prediction_sets':len(predictions),'repair_parameters_identical':True}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    output=repo_path(args.output, root=ROOT)
    output.mkdir(parents=True,exist_ok=True)
    protocol=read(PROTOCOL)
    plan_path=output/'retry_plan.json'
    plan=[]
    # No score file is read while deciding eligibility or freezing the retry plan.
    for config_path in sorted(repo_path(args.input, root=ROOT).glob('*/config.json')):
        original=config_path.parent
        config=read(config_path)
        if read(original/'status.json')['status']!='completed':
            raise ValueError(f'Incomplete original run: {original}')
        for seed in config['seeds']:
            for budget in config['budgets']:
                cell=original/f'seed_{seed}/budget_{budget}'
                error=reason(cell)
                if error:
                    plan.append({'dataset':config['dataset'],'split_seed':config['split_seed'],
                        'seed':seed,'budget':budget,'original':repo_relative(original, root=ROOT), 'error':error,
                        'repair_json_sha256':file_hash(cell/'repair.json'),
                        'paid_prefix_sha256':file_hash(cell/'paid_prefix.json'),
                        'C_selection_sha256':file_hash(cell/'C_selection.json')})
    frozen={'protocol':protocol,'protocol_sha256':file_hash(PROTOCOL),'eligibility_uses_test_scores':False,'cells':plan}
    if plan_path.exists():
        previous_plan = read(plan_path)
        previous_plan['cells'] = [portable_retry(row) for row in previous_plan['cells']]
        if previous_plan != frozen:
            raise ValueError('Retry eligibility/protocol changed')
    else:
        save_json(plan_path,frozen)
    index_path=output/'retry_index.json'
    previous=[portable_retry(row) for row in read(index_path)['cells']] if index_path.exists() else []
    index=[]
    env=os.environ.copy()
    env.update(TEMP=str(ROOT/'.test_artifacts'),TMP=str(ROOT/'.test_artifacts'),OMP_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    for cell in plan:
        key=(cell['dataset'],cell['split_seed'],cell['seed'],cell['budget'])
        old=next((r for r in previous if tuple(r[k] for k in ('dataset','split_seed','seed','budget'))==key),None)
        if old:
            if old.get('accepted_retry'):
                verify_controls(repo_path(cell['original'], root=ROOT),repo_path(old['accepted_retry'], root=ROOT),cell['seed'],cell['budget'])
                index.append(old)
                continue
            raise ValueError('Previous unresolved/incomplete retry requires inspection; will not silently exceed attempt limit')
        record={**cell,'attempts':[],'accepted_retry':None}
        index.append(record)
        for attempt in range(1,protocol['maximum_attempts']+1):
            name=f'{cell["dataset"]}_{cell["split_seed"]}_s{cell["seed"]}_b{cell["budget"]}_attempt{attempt}'
            run=output/name
            if run.exists():
                raise ValueError(f'Retry directory already exists without completed receipt: {run}')
            command=[sys.executable,'-X','utf8','-m','project.run_robustness_extension',
                '--dataset',cell['dataset'],'--split-seed',str(cell['split_seed']),
                '--seeds',str(cell['seed']),'--budgets',str(cell['budget']),
                '--data',repo_relative(read(repo_path(cell['original'], root=ROOT)/'config.json')['data_path'], root=ROOT),
                '--force-fresh','--output',repo_relative(run, root=ROOT)]
            started=time.perf_counter()
            log_path=output/f'{name}.log'
            with log_path.open('w',encoding='utf-8') as log:
                process=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            attempt_record={'attempt':attempt,'path':repo_relative(run, root=ROOT),'whole_attempt_wall_seconds':time.perf_counter()-started,
                'exit_code':process.returncode,'log_sha256':file_hash(log_path)}
            record['attempts'].append(attempt_record)
            if process.returncode:
                save_json(index_path,{'status':'unresolved','protocol':protocol,'cells':index})
                raise RuntimeError(f'Retry process failed before completed results: {run}')
            controls=verify_controls(repo_path(cell['original'], root=ROOT),run,cell['seed'],cell['budget'])
            error=reason(run/f'seed_{cell["seed"]}/budget_{cell["budget"]}')
            attempt_record.update(controls=controls,eligible_io_failure=error)
            if not error:
                record['accepted_retry']=repo_relative(run, root=ROOT)
                record['controls']=controls
                break
        status='completed' if all(r['accepted_retry'] for r in index) else 'unresolved'
        save_json(index_path,{'status':status,'protocol':protocol,'cells':index})
        if not record['accepted_retry']:
            raise RuntimeError('Both prespecified retries failed with handshake I/O errors')
    save_json(index_path,{'status':'completed','protocol':protocol,'cells':index})
    print(json.dumps({'status':'completed','retried_cells':len(index),'index':repo_relative(index_path, root=ROOT)}))


if __name__=='__main__':
    main()
