"""Portable, resumable main acquisition policies and separate oracle controls.

The previous active-extension implementation and all historical evidence remain
unchanged. Main policies share a paid random-20 start. Oracle feedback counts
must never be interpreted as matched annotation-query budgets.
"""
from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from threadpoolctl import threadpool_limits

from project import run_active_extension as active
from project import run_budget_v2 as base
from project.adapter import apply_rules, build_rules
from project.budget_repair import repair_in_worker
from project.classifier_stability import select_c_from_paid_gold
from project.portable_paths import project_paths, verify_source_fingerprints
from project.run_experiments import (classification_metrics, environment_record,
    feature_frame, load_data, partition_indices, random_order, save_json)

ROOT = Path(__file__).resolve().parents[1]
PATHS = project_paths(ROOT)
PROTOCOL = Path(__file__).with_name('sampling_revision_protocol.json')
MAIN_POLICIES = ('random', 'predicted_stratified', 'direct_uncertainty')
ORACLE_POLICIES = ('oracle_true_stratified', 'oracle_paper_feedback')
POLICIES = MAIN_POLICIES + ORACLE_POLICIES
BUDGETS = (20, 50, 100, 150)
METHODS = active.METHODS
read, sha, value_sha, require = active.read, active.sha, active.value_sha, active.require
Timer = active.Timer


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def balanced_order(strata, order, values, excluded=()):
    """Equal cyclic allocation; exhausted strata are skipped, never duplicated."""
    strata, order = np.asarray(strata), np.asarray(order, dtype=int)
    require(len(set(order.tolist())) == len(order), 'Repeated candidate positions')
    require(all(0 <= p < len(strata) for p in order), 'Candidate position outside pool')
    require(len(set(values)) == len(values), 'Repeated stratum')
    excluded = set(excluded)
    queues = {v: deque(int(p) for p in order if p not in excluded and strata[p] == v) for v in values}
    result = []
    while any(queues.values()):
        for value in values:
            if queues[value]:
                result.append(queues[value].popleft())
    return result


def fair_choice(policy, ids, original_predictions, paid, order, x, groups, seed, size):
    """No truth store accepted. Predictions must be frozen ORIGINAL Snorkel."""
    require(policy in MAIN_POLICIES, 'Privileged policy cannot use the fair selector')
    paid_positions = [r['position'] for r in paid]
    require(all(ids[p] == r['id'] for p, r in zip(paid_positions, paid)), 'Paid IDs misaligned')
    require(len(set(paid_positions)) == len(paid_positions), 'Repeated paid IDs')
    if not paid:
        require(size == 20, 'Main policies require the shared random 20')
        selected, record = list(map(int, order[:20])), {'phase': 'shared_random_cold_start'}
    elif policy == 'direct_uncertainty':
        return active.uncertainty_choice(ids, x, groups, paid, order, seed, size)
    else:
        require(len(paid) >= 20 and paid_positions[:20] == list(order[:20]), 'Cold start changed')
        available = set(range(len(ids))) - set(paid_positions)
        if policy == 'random':
            selected = [int(p) for p in order if p in available][:size]
            record = {'phase': 'random_continuation'}
        else:
            prediction = np.asarray(original_predictions)
            require(prediction.shape == (len(ids),) and np.isin(prediction, [-1, 0, 1]).all(), 'Invalid frozen predictions')
            sequence = balanced_order(prediction, order, (-1, 0, 1), paid_positions[:20])
            selected = [p for p in sequence if p in available][:size]
            record = {'phase': 'predicted_stratified', 'strata': [-1, 0, 1],
                'allocation': 'equal_round_robin_skip_exhausted', 'frozen_predictions_sha256': value_sha(prediction.tolist()),
                'selected_strata': prediction[selected].tolist(),
                'remaining_counts': {str(v): int(sum(prediction[p] == v for p in available)) for v in (-1, 0, 1)}}
    require(len(selected) == size and len(set(selected)) == size, 'Candidate pool exhausted')
    return {'selected_positions': selected, 'selected_ids': [ids[p] for p in selected], 'record': record}


def build_oracle_plan(policy, ids, original_predictions, training_truth, order, seed):
    """Explicit privileged TRAINING-truth boundary; never accepts test examples."""
    require(policy in ORACLE_POLICIES, 'Not an oracle control')
    prediction = np.asarray(original_predictions)
    require(prediction.shape == (len(ids),), 'Prediction shape mismatch')
    inspected = list(range(len(ids))) if policy == 'oracle_true_stratified' else np.flatnonzero(prediction != -1).tolist()
    labels = {p: int(training_truth[ids[p]]) for p in inspected}
    require(all(y in (0, 1) for y in labels.values()), 'Nonbinary training truth')
    if policy == 'oracle_true_stratified':
        strata = np.array([labels[p] for p in range(len(ids))])
        sequence = balanced_order(strata, order, (0, 1))
        stratum_positions = {str(v): [p for p in sequence if strata[p] == v] for v in (0, 1)}
    else:
        correct = [p for p in inspected if prediction[p] == labels[p]]
        wrong = [p for p in inspected if prediction[p] != labels[p]]
        # pandas' fixed-seed full permutation has the same prefix as .sample(n).
        correct = pd.Series(correct, dtype=int).sample(frac=1, random_state=seed).tolist()
        wrong = pd.Series(wrong, dtype=int).sample(frac=1, random_state=seed).tolist()
        stratum_positions = {'correct': correct, 'wrong': wrong}
        sequence = [p for pair in zip(correct, wrong) for p in pair]
    return {'policy': policy, 'seed': seed, 'fair_query_budget': False,
        'truth_inspected_count': len(inspected), 'truth_inspected_ids_sha256': value_sha([ids[p] for p in inspected]),
        'training_ids_sha256': value_sha(ids), 'original_predictions_sha256': value_sha(prediction.tolist()),
        'order': sequence, 'stratum_positions': stratum_positions,
        'information_access': 'training_truth_privileged', 'test_truth_access': False}


def oracle_feedback(plan, ids, budget):
    require(budget > 0 and budget % 2 == 0, 'Oracle feedback budget must be positive/even')
    require(len(plan['order']) >= budget, 'Insufficient oracle stratum capacity for requested feedback')
    if plan['policy'] == 'oracle_paper_feedback':
        selected = plan['stratum_positions']['correct'][:budget // 2] + plan['stratum_positions']['wrong'][:budget // 2]
    else:
        selected = plan['order'][:budget]
    return {'selected_positions': selected, 'selected_ids': [ids[p] for p in selected],
        'record': {'phase': plan['policy'], 'fair_query_budget': False,
                   'truth_inspected_count': plan['truth_inspected_count'], 'oracle_plan_sha256': value_sha(plan)}}


class FeedbackLedger:
    """Main: first-query charges. Oracle: selected-feedback log, full access cost."""
    def __init__(self, truth, path, seed, policy, inspected_count=0):
        self.__truth, self.path, self.seed, self.policy = truth, path, seed, policy
        self.inspected_count = inspected_count
        self.entries = [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines()] if path.exists() else []
        require(len({r['id'] for r in self.entries}) == len(self.entries), 'Repeated feedback ledger IDs')
        for i, r in enumerate(self.entries):
            require(r['seed'] == seed and r['policy'] == policy and r['label'] == truth[r['id']] and
                    r['cumulative_selected_feedback_count'] == i + 1, 'Invalid resumed feedback ledger')
            expected = i + 1 if policy in MAIN_POLICIES else inspected_count
            require(r['truth_inspected_count'] == expected, 'Invalid information cost in ledger')

    def reveal(self, ids, checkpoint):
        seen = {r['id'] for r in self.entries}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open('a', encoding='utf-8') as stream:
            for sid in ids:
                if sid in seen:
                    continue
                require(sid in self.__truth, 'Feedback outside training pool')
                n = len(self.entries) + 1
                row = {'id': sid, 'label': int(self.__truth[sid]), 'seed': self.seed, 'policy': self.policy,
                       'checkpoint': checkpoint, 'cumulative_selected_feedback_count': n,
                       'truth_inspected_count': n if self.policy in MAIN_POLICIES else self.inspected_count,
                       'access': 'paid_query' if self.policy in MAIN_POLICIES else 'privileged_feedback',
                       'first_selected_utc': utc_now()}
                stream.write(json.dumps(row) + '\n'); stream.flush(); os.fsync(stream.fileno())
                self.entries.append(row); seen.add(sid)


def entries_in_order(ledger, ids, positions):
    lookup = {r['id']: r for r in ledger.entries}
    require(set(ids) <= set(lookup), 'Unrevealed feedback requested')
    return [{**lookup[sid], 'position': positions[sid]} for sid in ids]


def acquire_main(folder, ledger, train, x, groups, original_predictions, seed, policy, budget, timer):
    ids, acquired, batch = train.id.tolist(), [], 0
    positions = {sid: p for p, sid in enumerate(ids)}
    order = random_order(train, seed)
    while len(acquired) < budget:
        size = 20 if not acquired else min(10, budget - len(acquired))
        path = folder/'acquisition'/f'batch_{batch:03d}.json'
        if path.exists():
            choice = read(path)
            require(choice['paid_ids_before'] == acquired and choice['policy'] == policy and choice['seed'] == seed,
                    'Resumed acquisition changed')
        else:
            require([r['id'] for r in ledger.entries] == acquired, 'Unexpected unpaid decision tail')
            with timer.measure('selection', method='controller'):
                choice = fair_choice(policy, ids, original_predictions,
                    entries_in_order(ledger, acquired, positions), order, x, groups, seed, size)
            choice.update(policy=policy, seed=seed, paid_ids_before=acquired.copy(),
                saved_before_query=True, selected_utc=utc_now(), selection_checkpoint=budget,
                selection_seconds=timer.rows[-1]['seconds'], fair_query_budget=True)
            save_json(path, choice)
        selected = choice['selected_ids']
        require(len(selected) == size and len(set(selected)) == size and not set(selected)&set(acquired), 'Invalid batch')
        require(choice['selected_positions'] == [positions[sid] for sid in selected], 'Decision IDs misaligned')
        existing = [r['id'] for r in ledger.entries]
        require(existing[:len(acquired)] == acquired and
                existing[len(acquired):len(acquired)+size] == selected[:max(0,min(size,len(existing)-len(acquired)))],
                'Ledger is not a prefix of selected decisions')
        ledger.reveal(selected, budget)
        acquired += selected
        paid = entries_in_order(ledger, acquired, positions)
        save_json(path.with_name(f'receipt_{batch:03d}.json'), {'decision_sha256': sha(path),
            'selected_ids': selected, 'query_count': len(acquired), 'saved_after_payment': True})
        batch += 1
    return paid


def acquire_oracle(folder, ledger, plan, train, budget):
    ids = train.id.tolist(); positions = {sid: p for p, sid in enumerate(ids)}
    choice = oracle_feedback(plan, ids, budget)
    path = folder/'acquisition'/f'feedback_{budget}.json'
    choice.update(policy=plan['policy'], seed=plan['seed'], selected_feedback_count=budget,
                  saved_before_feedback_delivery=True, selection_regime='privileged_oracle')
    if path.exists():
        require(read(path) == choice, 'Oracle plan or selected feedback changed')
    else:
        save_json(path, choice)
    ledger.reveal(choice['selected_ids'], budget)
    return entries_in_order(ledger, choice['selected_ids'], positions)


def information_fields(policy, budget, plan=None):
    fair = policy in MAIN_POLICIES
    return {'fair_query_budget': fair, 'selection_regime': 'matched_paid_budget' if fair else 'privileged_oracle',
        'comparison_regime': 'budget_matched' if fair else 'oracle_diagnostic',
        'selected_feedback_count': budget, 'paid_budget': budget if fair else None,
        'query_count': budget if fair else plan['truth_inspected_count'],
        'truth_inspected_count': budget if fair else plan['truth_inspected_count'],
        'budget_axis': 'paid_labels' if fair else 'selected_feedback_count'}


def prediction_row(root, folder, context, method, representation, prediction, test_ids, **extra):
    path = folder/f'{representation}_{method.replace("+", "_")}_predictions.csv'
    pd.DataFrame({'id': test_ids, 'prediction': prediction}).to_csv(path, index=False)
    return {**context, 'method': method, 'representation': representation,
            'prediction_file': path.relative_to(root).as_posix(), 'prediction_path_base': 'run_root',
            'prediction_sha256': sha(path), **extra}


def prediction_path(output, row):
    require(row.get('prediction_path_base') == 'run_root', 'Unknown prediction path base')
    value = row['prediction_file']
    require(not Path(value).is_absolute() and '\\' not in value and '..' not in value.split('/'), 'Unsafe prediction path')
    path = PATHS.resolve(output/value, must_exist=True)
    require(path.is_relative_to(output.resolve()), 'Prediction escapes run directory')
    return path


def seal(folder, payload):
    files = {PATHS.serialize(p): sha(p) for p in folder.rglob('*') if p.is_file() and p.name != 'complete.json'}
    save_json(folder/'complete.json', {**payload, 'files': files})


def verify_seal(folder):
    record = read(folder/'complete.json')
    PATHS.verify_fingerprints(record['files'])
    return record


def portable_watchdog(info):
    if not info or 'command' not in info:
        return info
    info = dict(info); command = info.pop('command')
    template = list(command); template[0] = 'python'
    for flag in ('--payload', '--output'):
        if flag in template:
            i = template.index(flag) + 1; template[i] = PATHS.serialize(template[i])
    info.update(executed_command_sha256=value_sha(command), portable_command_template=template,
                command_note='Template uses the active environment python; actual absolute command is hashed, not claimed identical.')
    return info


def normalize_new_repair(folder, diagnostic):
    """Portable outer record; keep raw worker records byte-for-byte as evidence."""
    diagnostic = dict(diagnostic)
    if 'manifest' in diagnostic:
        diagnostic['manifest'] = PATHS.serialize(diagnostic['manifest'])
    diagnostic['worker'] = portable_watchdog(diagnostic.get('worker'))
    diagnostic['raw_worker_evidence'] = {PATHS.serialize(p): sha(p) for p in
        (folder/'diagnostics.json', folder/'worker'/'watchdog.json') if p.exists()}
    diagnostic['path_note'] = 'Raw worker JSON/log paths are execution provenance only; portable outer record is used for artifact access.'
    save_json(folder/'portable_diagnostics.json', diagnostic)
    return diagnostic


def baseline(args, train, test, x_train, x_test):
    folder = args.output/'baseline'
    if (folder/'complete.json').exists():
        record = verify_seal(folder)
        with np.load(folder/'cache.npz', allow_pickle=False) as cache:
            require(cache['ids'].tolist() == train.id.tolist(), 'Baseline IDs changed')
            return cache['lf_matrix'], cache['weak_labels'], record['rows'], record['timings']
    folder.mkdir(parents=True, exist_ok=True)
    context = dict(dataset=args.dataset, split_seed=20261012, seed=None, policy='shared', budget=0,
                   selection_regime='zero_query_reference', comparison_regime='zero_query_reference', fair_query_budget=True, query_count=0,
                   selected_feedback_count=0, truth_inspected_count=0, paid_budget=0, budget_axis='paid_labels')
    timer = Timer(context)
    with timer.measure('rule_application', method='original', representation='snorkel'):
        rules = build_rules(args.dataset)
        matrix, test_matrix = apply_rules(rules, train), apply_rules(rules, test)
    weak, pred = active.fit_snorkel(matrix, test_matrix, timer, 'original')
    np.savez_compressed(folder/'cache.npz', ids=train.id.to_numpy(dtype=str), lf_matrix=matrix, weak_labels=weak)
    rows = [prediction_row(args.output, folder, context, 'original', 'snorkel', pred, test.id, paid_ids_sha256=value_sha([]))]
    pred, detail = active.fit_lr(x_train, x_test, weak, [], 'Weak', 1000, timer)
    rows.append(prediction_row(args.output, folder, context, 'Weak', 'tfidf', pred, test.id, **detail))
    seal(folder, {'rows': rows, 'timings': timer.rows})
    return matrix, weak, rows, timer.rows


def summarize(output, rows):
    for regime, filename in [('matched_paid_budget', 'main'), ('privileged_oracle', 'oracle')]:
        selected = [r for r in rows if r['selection_regime'] == regime]
        pd.DataFrame(selected).to_csv(output/f'{filename}_results.csv', index=False)
        if not selected:
            continue
        keys = ['dataset', 'split_seed', 'policy', 'seed', 'budget']
        pairs = pd.DataFrame(selected).pivot(index=keys, columns='method', values='macro_f1').reset_index()
        for name,left,right in [('repair_snorkel_minus_direct','repaired','Direct'),
            ('repair_gold_minus_weak_gold','Repair+Gold','Weak+Gold'),('repair_gold_minus_direct','Repair+Gold','Direct')]:
            pairs[name] = pairs[left] - pairs[right]
        pairs.to_csv(output/f'{filename}_paired_changes.csv', index=False)
        metrics = ['repaired','Direct','Weak+Gold','Repair+Gold','repair_snorkel_minus_direct',
                   'repair_gold_minus_weak_gold','repair_gold_minus_direct']
        summary = pairs.groupby(['dataset','split_seed','policy','budget'])[metrics].agg(['mean','std','count'])
        summary.columns = ['_'.join(c) for c in summary.columns]
        summary.reset_index().to_csv(output/f'{filename}_summary_by_budget.csv', index=False)


def run(args):
    protocol, base_protocol = read(PROTOCOL), base.load_protocol(args.dataset)
    sources = sorted(set(base.SOURCE_FILES) | {'project/run_active_extension.py','project/active_extension_protocol.json',
        'project/query_selection.py','project/run_snorkel_holdout.py','project/run_sampling_revision.py',
        'project/sampling_revision_protocol.json','project/portable_paths.py'})
    sources += [PATHS.serialize(p) for p in (ROOT/'rulecleaner_src').glob('*.py')]
    manifest = dict(base.validate_data_manifest(args.data, args.dataset))
    if 'path' in manifest:
        manifest['path'] = PATHS.serialize(manifest['path'])
    identity = {'dataset': args.dataset, 'data_file': PATHS.serialize(args.data), 'data_sha256': sha(args.data),
        'protocol_sha256': sha(PROTOCOL), 'source_sha256': {p: sha(ROOT/p) for p in sources},
        'budgets': args.budgets, 'policies': args.policies}
    args.output.mkdir(parents=True, exist_ok=True)
    config = args.output/'config.json'
    if config.exists():
        require(args.resume, 'Existing output requires --resume')
        old = read(config); active.validate_resume_identity(args.output, old['identity'], identity)
        require(set(old['requested_seeds']) <= set(args.seeds), 'Resume cannot omit completed/requested seeds')
    else:
        require(not any(args.output.iterdir()), 'New output must be empty')
        environment = environment_record()
        # Environment provenance has no operational path fields used by readers.
        save_json(config, {'identity': identity, 'requested_seeds': args.seeds, 'protocol': protocol,
            'base_protocol': base_protocol, 'data_manifest': manifest, 'environment': environment,
            'output_directory': PATHS.serialize(args.output), 'cpu_threads': 1, 'machine_exclusive': False})
    updated_config = read(config); updated_config['requested_seeds'] = args.seeds; save_json(config, updated_config)
    args._started = True
    started = time.perf_counter()
    save_json(args.output/'status.json', {'status':'running','seeds':args.seeds,'budgets':args.budgets,'policies':args.policies})
    data,_ = load_data(args.data)
    features = feature_frame(data)
    ti,vi,_,method = partition_indices(features, split_seed=20261012)
    train,test = features.iloc[ti].reset_index(drop=True),features.iloc[vi].reset_index(drop=True)
    require(not set(train.id)&set(test.id) and not set(train.text)&set(test.text), 'Holdout overlap')
    split = {'split_seed':20261012,'method':method,'train_ids':train.id.tolist(),'test_ids':test.id.tolist()}
    if (args.output/'split.json').exists(): require(read(args.output/'split.json') == split,'Split changed')
    else: save_json(args.output/'split.json',split)
    train_truth = dict(zip(data.iloc[ti].id,data.iloc[ti].label))
    test_truth = data.iloc[vi].label.to_numpy(copy=True)
    del data
    common = Timer(dict(dataset=args.dataset,split_seed=20261012,seed=None,budget=0,policy='shared'))
    with common.measure('text_representation'):
        vectorizer = TfidfVectorizer(ngram_range=(1,2),max_features=20000,min_df=1,lowercase=False,sublinear_tf=True)
        x_train,x_test = vectorizer.fit_transform(train.text),vectorizer.transform(test.text)
    groups = np.array([hashlib.sha256(t.encode()).hexdigest() for t in train.text])
    original_matrix,original_weak,pending,timings = baseline(args,train,test,x_train,x_test)
    timings = common.rows + timings
    parameters = {k:base_protocol['repair'][k] for k in ('lf_acc_thresh','instance_acc_thresh','min_non_abstain_thresh','instance_acc_on_valid','use_non_abstain')}
    for seed in args.seeds:
        for policy in args.policies:
            folder = args.output/f'policy_{policy}'/f'seed_{seed}'
            plan = None
            if policy in ORACLE_POLICIES:
                plan = build_oracle_plan(policy,train.id.tolist(),original_weak,train_truth,random_order(train,seed),seed)
                plan_path = folder/'oracle_plan.json'
                if plan_path.exists(): require(read(plan_path) == plan,'Oracle selection changed')
                else: save_json(plan_path,plan)
            ledger = FeedbackLedger(train_truth,folder/'feedback_ledger.jsonl',seed,policy,
                                    plan['truth_inspected_count'] if plan else 0)
            for budget in args.budgets:
                context = dict(dataset=args.dataset,split_seed=20261012,policy=policy,seed=seed,budget=budget,
                               **information_fields(policy,budget,plan))
                timer,cell = Timer(context),folder/f'budget_{budget}'
                cell.mkdir(parents=True,exist_ok=True)
                if plan:
                    with timer.measure('selection',method='oracle_controller'):
                        paid = acquire_oracle(folder,ledger,plan,train,budget)
                else:
                    paid = acquire_main(folder,ledger,train,x_train,groups,original_weak,seed,policy,budget,timer)
                paid_hash = value_sha([r['id'] for r in paid])
                if (cell/'complete.json').exists():
                    record = verify_seal(cell); require(record['paid_ids_sha256'] == paid_hash,'Feedback changed')
                    pending.extend(record['rows']); timings.extend(record['timings']); continue
                attempt = cell/f'attempt_{len(list(cell.glob("attempt_*"))):03d}'; attempt.mkdir()
                save_json(attempt/'paid_prefix.json',paid)
                with timer.measure('paid_cv',method='shared'):
                    cv = select_c_from_paid_gold(x_train,groups,paid,seed=seed,candidates=[100,1000,10000],fallback_c=1000)
                save_json(attempt/'C_selection.json',cv)
                queried = train.iloc[[r['position'] for r in paid]].reset_index(drop=True).copy()
                queried['label'] = [r['label'] for r in paid]
                with timer.measure('rule_repair',representation='snorkel',method='repaired'):
                    rules,diag = repair_in_worker(args.dataset,queried,seed=seed,output=attempt/'repair_execution',
                        solver_profile='author',solver_seconds=600,startup_seconds=60,repair_seconds=600,parameters=parameters)
                diag = normalize_new_repair(attempt/'repair_execution',diag)
                save_json(attempt/'repair.json',diag)
                with timer.measure('rule_application',representation='snorkel',method='repaired'):
                    matrix,test_matrix = apply_rules(rules,train),apply_rules(rules,test)
                weak,pred = active.fit_snorkel(matrix,test_matrix,timer,'repaired')
                np.savez_compressed(attempt/'train_repaired_labels.npz',ids=train.id.to_numpy(dtype=str),lf_matrix=matrix,weak_labels=weak)
                rows = [prediction_row(args.output,attempt,context,'repaired','snorkel',pred,test.id,
                        paid_ids_sha256=paid_hash,repair_status=diag['status'])]
                for route in METHODS:
                    pred,detail = active.fit_lr(x_train,x_test,weak if route=='Repair+Gold' else original_weak,
                                                paid,route,cv['selected_C'],timer)
                    rows.append(prediction_row(args.output,attempt,context,route,'tfidf',pred,test.id,
                        repair_status=diag['status'] if route=='Repair+Gold' else None,**detail))
                if not plan: timer.rows = [r for r in timer.rows if r['stage'] != 'selection']
                seal(cell,{'rows':rows,'timings':timer.rows,'paid_ids_sha256':paid_hash})
                pending.extend(rows); timings.extend(timer.rows)
                save_json(args.output/'pending_predictions.json',pending)
                print(f'Sampling {args.dataset} {policy} seed={seed} B={budget}: {diag["status"]}',flush=True)
    save_json(args.output/'predictions_manifest.json',pending)
    save_json(args.output/'evaluation_boundary.json',{'all_requested_predictions_saved':True,
        'seeds':args.seeds,'budgets':args.budgets,'policies':args.policies,'test_ids_sha256':value_sha(test.id.tolist())})
    rows = []
    for row in pending:
        path = prediction_path(args.output,row)
        require(sha(path) == row['prediction_sha256'],'Prediction changed before scoring')
        prediction = pd.read_csv(path,dtype={'id':str})
        require(prediction.id.tolist() == test.id.tolist(),'Test IDs changed')
        rows.append({**row,**classification_metrics(test_truth,prediction.prediction.to_numpy(),args.dataset)})
    save_json(args.output/'results.json',rows); pd.DataFrame(rows).to_csv(args.output/'results.csv',index=False)
    for seed in args.seeds:
        for policy in args.policies:
            if policy not in MAIN_POLICIES: continue
            for path in sorted((args.output/f'policy_{policy}'/f'seed_{seed}'/'acquisition').glob('batch_*.json')):
                record = read(path)
                timings.append({'dataset':args.dataset,'split_seed':20261012,'policy':policy,'seed':seed,
                    'budget':record['selection_checkpoint'],'stage':'selection','seconds':record['selection_seconds'],
                    'method':'controller','representation':'tfidf','inclusive':True,'cpu_threads':1,
                    'machine_exclusive':False,'clock':'wall_perf_counter','includes':'controller CV/fit/pool prediction when needed'})
    save_json(args.output/'timings.json',timings); pd.DataFrame(timings).to_csv(args.output/'timings.csv',index=False)
    summarize(args.output,rows)
    verify(args.output,args.data)
    PATHS.verify_fingerprints(identity['source_sha256'])
    require(sha(args.data) == identity['data_sha256'],'Data changed during execution')
    updated = read(config); updated['requested_seeds'] = args.seeds; save_json(config,updated)
    save_json(args.output/'status.json',{'status':'completed','cells':len(args.seeds)*len(args.budgets)*len(args.policies),
              'models':len(rows),'elapsed_seconds':time.perf_counter()-started})
    return rows


def verify(output,data_path):
    """Independent metric counts, sealed artifacts, complete grid and label costs."""
    split,config,rows = read(output/'split.json'),read(output/'config.json'),read(output/'results.json')
    require(PATHS.serialize(data_path) == config['identity']['data_file'],'Audit data path differs from declared input')
    require(sha(data_path) == config['identity']['data_sha256'],'Audit data fingerprint mismatch')
    verify_source_fingerprints(config['identity']['source_sha256'], root=ROOT)
    data,_ = load_data(data_path)
    boundary = read(output/'evaluation_boundary.json')
    indexed = data.set_index('id'); test_truth = indexed.loc[split['test_ids'],'label'].to_numpy()
    train_truth = indexed.loc[split['train_ids'],'label'].to_dict()
    ids = split['train_ids']; positions = {sid:p for p,sid in enumerate(ids)}
    baseline_record = verify_seal(output/'baseline')
    with np.load(output/'baseline'/'cache.npz',allow_pickle=False) as cache:
        require(cache['ids'].tolist() == ids,'Audit original IDs changed'); original_weak = cache['weak_labels']
    expected = {(p,s,b,m) for p in boundary['policies'] for s in boundary['seeds'] for b in boundary['budgets'] for m in (*METHODS,'repaired')}
    seen,cold,cells,metric_count = set(),{},0,0
    for row in rows:
        path = prediction_path(output,row)
        require(row['prediction_file'] == path.relative_to(output).as_posix(),'Noncanonical prediction path')
        require(sha(path) == row['prediction_sha256'],'Prediction hash mismatch')
        frame = pd.read_csv(path,dtype={'id':str}); require(frame.id.tolist() == split['test_ids'],'Audit test IDs differ')
        pred = frame.prediction.to_numpy(); f1=[]
        for label in (0,1):
            tp = int(((pred==label)&(test_truth==label)).sum()); fp = int(((pred==label)&(test_truth!=label)).sum()); fn = int(((pred!=label)&(test_truth==label)).sum())
            f1.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0)
            require(abs((tp/(tp+fn) if tp+fn else 0)-row[f'recall_class_{label}'])<1e-12,'Recall mismatch')
        require(abs(np.mean(f1)-row['macro_f1'])<1e-12 and abs(np.mean(pred==test_truth)-row['accuracy'])<1e-12,'Metric mismatch')
        metric_count += 4
        if not row['budget']: continue
        key = (row['policy'],row['seed'],row['budget'],row['method'])
        require(key not in seen,'Repeated result'); seen.add(key)
        require(row['representation'] == ('snorkel' if row['method']=='repaired' else 'tfidf'),'Representation mismatch')
    require(seen == expected and len(rows) == len(expected)+2,'Incomplete or unexpected result grid')
    for policy in boundary['policies']:
        for seed in boundary['seeds']:
            folder = output/f'policy_{policy}'/f'seed_{seed}'
            ledger = [json.loads(s) for s in (folder/'feedback_ledger.jsonl').read_text(encoding='utf-8').splitlines()]
            require(len(ledger) == max(boundary['budgets']) and len({r['id'] for r in ledger}) == len(ledger),'Ledger size/uniqueness mismatch')
            require(all(r['id'] in positions and r['label'] == train_truth[r['id']] for r in ledger),'Ledger truth or partition mismatch')
            plan = read(folder/'oracle_plan.json') if policy in ORACLE_POLICIES else None
            for i, entry in enumerate(ledger):
                require(entry['seed']==seed and entry['policy']==policy and entry['cumulative_selected_feedback_count']==i+1,
                        'Audit ledger metadata mismatch')
                expected_cost = i+1 if not plan else plan['truth_inspected_count']
                require(entry['truth_inspected_count']==expected_cost,'Audit ledger information cost mismatch')
            if plan:
                expected_n = len(ids) if policy=='oracle_true_stratified' else int((original_weak!=-1).sum())
                require(plan['truth_inspected_count']==expected_n and plan['test_truth_access'] is False,'Oracle truth-access mismatch')
                train_stub=pd.DataFrame({'id':ids})
                regenerated = build_oracle_plan(policy,ids,original_weak,train_truth,random_order(train_stub,seed),seed)
                require(regenerated == plan,'Oracle membership/order mismatch')
            else:
                start=[r['id'] for r in ledger[:20]]
                require(cold.setdefault(seed,start)==start,'Main cold starts differ')
                acquired=[]
                for path in sorted((folder/'acquisition').glob('batch_*.json')):
                    decision,receipt = read(path),read(path.with_name(path.name.replace('batch_','receipt_')))
                    require(decision['saved_before_query'] and decision['paid_ids_before']==acquired,'Decision boundary mismatch')
                    require(receipt['decision_sha256']==sha(path) and receipt['selected_ids']==decision['selected_ids'],'Receipt mismatch')
                    if policy in ('random','predicted_stratified') or not acquired:
                        prior = [{**r,'position':positions[r['id']]} for r in ledger[:len(acquired)]]
                        replay = fair_choice(policy,ids,original_weak,prior,
                            np.random.default_rng(seed).permutation(len(ids)),None,None,seed,len(decision['selected_ids']))
                        require(replay['selected_ids']==decision['selected_ids'],'Label-free acquisition replay differs')
                    elif decision['record'].get('status')=='entropy':
                        require(decision['record']['paid_ids_sha256']==value_sha(acquired) and
                                decision['record']['paid_count']==len(acquired),'Uncertainty controller prefix mismatch')
                    acquired += decision['selected_ids']
                require(acquired == [r['id'] for r in ledger],'Decision/ledger order mismatch')
            for budget in boundary['budgets']:
                cell=folder/f'budget_{budget}'; complete=verify_seal(cell); cells+=1
                selected = oracle_feedback(plan,ids,budget)['selected_ids'] if plan else [r['id'] for r in ledger[:budget]]
                require(complete['paid_ids_sha256']==value_sha(selected),'Complete feedback IDs mismatch')
                model_rows=[r for r in rows if r['policy']==policy and r['seed']==seed and r['budget']==budget]
                require(len(model_rows)==4,'Cell model count mismatch')
                require(len({r['C'] for r in model_rows if r['representation']=='tfidf'})==1,'LR routes use different C')
                for r in model_rows:
                    require(r['paid_ids_sha256']==value_sha(selected),'Route feedback IDs mismatch')
                    for k,v in information_fields(policy,budget,plan).items(): require(r[k]==v,'Information-cost field mismatch: '+k)
                paid_path=prediction_path(output,model_rows[0]).parent/'paid_prefix.json'
                paid=read(paid_path); require([r['id'] for r in paid]==selected,'Saved ordered feedback mismatch')
                require(all(r['label']==train_truth[r['id']] and r['position']==positions[r['id']] for r in paid),'Saved feedback label/position mismatch')
    result={'status':'passed','cells':cells,'models':len(rows),'metrics_recomputed':metric_count,
        'checks':['complete grid','prediction hashes/IDs','direct confusion counts','all complete seals','training-only feedback truth',
                  'main shared cold start','decision-before-reveal receipts','shared route IDs/C','oracle full-inspection costs',
                  'oracle strata regenerated','repository-relative prediction and fingerprint paths'],
        'input_sha256':{PATHS.serialize(data_path):sha(data_path)},
        'limitations':'Interface isolation is tested separately; this audit does not infer information-flow correctness from metrics.'}
    save_json(output/'verification.json',result)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',required=True,choices=['sms','agnews'])
    parser.add_argument('--data',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--seeds',type=int,nargs='+',default=[1,2,3,4,5])
    parser.add_argument('--budgets',type=int,nargs='+',default=list(BUDGETS))
    parser.add_argument('--policies',nargs='+',choices=POLICIES,default=list(POLICIES))
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args(argv)
    args.data,args.output=PATHS.resolve(args.data,must_exist=True),PATHS.resolve(args.output)
    require(args.budgets in ([20],[20,50],list(BUDGETS)),'Use the fixed grid or technical prefix')
    require(args.seeds==sorted(set(args.seeds)) and set(args.seeds)<=set(range(1,6)),'Unexpected query seeds')
    require(len(set(args.policies))==len(args.policies),'Repeated policy')
    if args.verify_only: return verify(args.output,args.data)
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[key]='1'
    import torch
    torch.set_num_threads(1)
    try:
        with threadpool_limits(limits=1): return run(args)
    except BaseException as exc:
        if getattr(args,'_started',False): save_json(args.output/'status.json',{'status':'failed','error':f'{type(exc).__name__}: {exc}'})
        raise


if __name__=='__main__':
    main()
