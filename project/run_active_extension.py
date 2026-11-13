"""A1: three acquisition policies, shared-budget LR and direct Snorkel.

Existing modules are imported unchanged. Checkpoint hashes allow deterministic
resume without replacing completed experiments. Test labels belong only to the
curator's final evaluation, never to acquisition, repair, CV or model fitting.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import pickle
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from threadpoolctl import threadpool_limits

from project import run_budget_v2 as base
from project.adapter import apply_rules, build_rules
from project.budget_repair import repair_in_worker
from project.classifier_stability import fit_model, source_targets, select_c_from_paid_gold
from project.query_selection import FrozenRuleSelector
from project.run_experiments import (classification_metrics, environment_record,
    feature_frame, load_data, partition_indices, random_order, save_json)
from project.run_snorkel_holdout import hard_labels
from project.portable_paths import repo_path, repo_relative, verify_source_fingerprints

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = Path(__file__).with_name('active_extension_protocol.json')
POLICIES = ('random', 'disagreement_diversity', 'direct_uncertainty')
METHODS = ('Direct', 'Weak+Gold', 'Repair+Gold')
BUDGETS = (20, 50, 100, 150)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def value_sha(value):
    return hashlib.sha256(json.dumps(value, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_resume_identity(output, recorded, current):
    """Keep old evidence immutable; authorize only registered path-only edits."""
    old_fields = {k: v for k, v in recorded.items() if k != 'source_sha256'}
    new_fields = {k: v for k, v in current.items() if k != 'source_sha256'}
    for fields in (old_fields, new_fields):
        if 'data_file' in fields:
            fields['data_file'] = repo_relative(fields['data_file'])
    require(old_fields == new_fields, 'Resume input/config changed')
    old_sources = recorded['source_sha256']
    added = set(current['source_sha256']) - set(old_sources)
    require(set(old_sources) <= set(current['source_sha256']) and added <= {'project/portable_paths.py'},
            'Resume source dependency set changed')
    verify_source_fingerprints(old_sources, root=ROOT)
    migrated = {name: {'recorded_sha256': digest, 'current_sha256': current['source_sha256'][name]}
                for name, digest in old_sources.items() if digest != current['source_sha256'][name]}
    if migrated or added:
        receipt = {'kind': 'registered_path_only_source_migration', 'source_changes': migrated,
                   'added_path_dependencies': {name: current['source_sha256'][name] for name in sorted(added)},
                   'original_identity_sha256': value_sha(recorded), 'current_identity_sha256': value_sha(current),
                   'original_identity_preserved': True, 'model_protocol_changed': False}
        path = output / 'source_migrations' / (value_sha(receipt) + '.json')
        if path.exists():
            require(read(path) == receipt, 'Source migration receipt changed')
        else:
            save_json(path, receipt)


class Timer:
    def __init__(self, context):
        self.context, self.rows = context, []

    @contextmanager
    def measure(self, stage, method=None, representation='tfidf'):
        started = time.perf_counter()
        try:
            yield
        finally:
            self.rows.append({**self.context, 'stage': stage, 'seconds': time.perf_counter()-started,
                'method': method, 'representation': representation, 'inclusive': False,
                'clock': 'wall_perf_counter', 'cpu_threads': 1, 'machine_exclusive': False})


def uncertainty_choice(ids, x, groups, paid, order, seed, size):
    """The only labels accepted are explicit paid entries, never a truth store."""
    positions = np.array([entry['position'] for entry in paid], dtype=int)
    require(len(set(positions)) == len(positions), 'Duplicate paid positions')
    require(all(ids[p] == entry['id'] for p, entry in zip(positions, paid)), 'Paid IDs misaligned')
    available = np.ones(len(ids), dtype=bool)
    available[positions] = False
    pool = np.flatnonzero(available)
    labels = np.array([entry['label'] for entry in paid], dtype=int)
    require(np.isin(labels, [0, 1]).all(), 'Invalid paid labels')
    record = {'version': 'direct-entropy-v1', 'paid_count': len(paid), 'pool_size': len(pool),
              'paid_ids_sha256': value_sha([entry['id'] for entry in paid]), 'controller_timings': {}}
    if len(np.unique(labels)) < 2:
        chosen = np.asarray(order)[available[order]][:size]
        record.update(status='single_class_random_fallback', selected_entropy=[None]*len(chosen))
    else:
        start = time.perf_counter()
        cv = select_c_from_paid_gold(x, groups, paid, seed=seed, candidates=[100, 1000, 10000], fallback_c=1000)
        record['controller_timings']['cv_seconds'] = time.perf_counter()-start
        record['C_selection'] = cv
        gold = {entry['position']: entry['label'] for entry in paid}
        pos, targets, weights, _ = source_targets(np.full(len(ids), -1), gold, 'Direct', balance=True)
        start = time.perf_counter()
        model, warnings = fit_model(x[pos], targets, weights, cv['selected_C'])
        record['controller_timings']['fit_seconds'] = time.perf_counter()-start
        start = time.perf_counter()
        probabilities = model.predict_proba(x[pool])
        entropy = -(probabilities*np.log(np.clip(probabilities, 1e-300, 1))).sum(axis=1)
        require(np.isfinite(entropy).all(), 'Nonfinite entropy')
        ranks = np.empty(len(ids), dtype=int)
        ranks[order] = np.arange(len(ids))
        ranked = np.lexsort((ranks[pool], -entropy))[:size]
        chosen = pool[ranked]
        record['controller_timings']['pool_prediction_and_sort_seconds'] = time.perf_counter()-start
        record.update(status='entropy', warnings=warnings, selected_entropy=entropy[ranked].tolist(),
                      pool_entropy_quantiles=np.quantile(entropy, [0, .25, .5, .75, 1]).tolist())
    return {'selected_positions': chosen.tolist(), 'selected_ids': [ids[p] for p in chosen], 'record': record}


class PaidOracle:
    """Append-only first-query ledger with crash recovery from paid entries."""
    def __init__(self, truth, path, seed):
        self.__truth, self.path, self.seed = truth, path, seed
        self.entries = []
        if path.exists():
            self.entries = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
        require(len({r['id'] for r in self.entries}) == len(self.entries), 'Repeated ledger IDs')
        require(all(r['seed'] == seed and r['label'] == truth[r['id']] and
                    r['cumulative_unique_queries'] == i+1 for i,r in enumerate(self.entries)), 'Invalid resumed ledger')

    def reveal(self, ids, checkpoint):
        seen = {r['id'] for r in self.entries}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open('a', encoding='utf-8') as stream:
            for sid in ids:
                require(sid in self.__truth, 'Query outside training pool')
                if sid in seen:
                    continue
                row = {'id': sid, 'label': int(self.__truth[sid]), 'seed': self.seed,
                       'checkpoint': checkpoint, 'cumulative_unique_queries': len(self.entries)+1,
                       'purpose': 'shared_routes_and_paid_cv', 'first_query_utc': datetime.now(timezone.utc).isoformat()}
                stream.write(json.dumps(row)+'\n')
                stream.flush()
                os.fsync(stream.fileno())
                self.entries.append(row)
                seen.add(sid)


def summarize_disagreement(matrix, positions):
    matrix = matrix[np.asarray(positions, dtype=int)]
    counts = (matrix != -1).sum(axis=1)
    covered = counts > 0
    values = 1 - np.abs((matrix[covered] == 1).sum(axis=1)-(matrix[covered] == 0).sum(axis=1))/counts[covered]
    return {'count': len(matrix), 'uncovered': int((~covered).sum()), 'covered': int(covered.sum()),
            'positive_disagreement': int((values > 0).sum()),
            'mean_disagreement_covered': float(values.mean()) if len(values) else None}


def compact_choice(choice):
    """Keep decision evidence while avoiding copies of the entire pool per batch."""
    record = choice['record']
    candidates = record.get('candidates')
    if candidates:
        for name in ('remaining_ids', 'remaining_positions', 'disagreement'):
            values = candidates.pop(name, [])
            candidates[name+'_sha256'] = value_sha(values)
        # Scores are retained for each selected point; all deterministic inputs
        # are hashed and the complete frozen selector can reconstruct the scan.
        for step in record.get('selection_sequence', []):
            values = step.pop('diversity_scores', None)
            if values is not None:
                step['diversity_scores_sha256'] = value_sha(values)
    return choice


def paid_entries(oracle, positions, count=None):
    entries = oracle.entries if count is None else oracle.entries[:count]
    return [{**row, 'position': positions[row['id']]} for row in entries]


def acquire(seed_dir, oracle, train, x, groups, matrix, original_weak, seed, policy, budget, timer):
    ids = train.id.tolist()
    positions = {sid:i for i,sid in enumerate(ids)}
    order = random_order(train, seed)
    with timer.measure('selection_setup',method='controller'):
        selector = None if policy == 'direct_uncertainty' else FrozenRuleSelector(
            ids, x, matrix, seed=seed, policy=policy, random_order=order)
    acquired = []
    batch = 0
    while len(acquired) < budget:
        size = 20 if not acquired else min(10, budget-len(acquired))
        path = seed_dir / 'acquisition' / f'batch_{batch:03d}.json'
        if path.exists():
            choice = read(path)
            require(choice['paid_ids_before'] == acquired and choice['policy'] == policy and
                    choice['seed'] == seed and choice['selected_positions'] == [positions[sid] for sid in choice['selected_ids']],
                    'Resumed acquisition differs')
        else:
            # Controller sees only entries paid BEFORE this batch.
            require(len(oracle.entries) == len(acquired), 'Uncommitted acquisition ledger tail')
            with timer.measure('selection', method='controller'):
                if not acquired:
                    selected = order[:20].tolist()
                    choice = {'selected_positions': selected, 'selected_ids': [ids[p] for p in selected],
                              'record': {'phase': 'shared_random_cold_start'}}
                elif policy == 'direct_uncertainty':
                    choice = uncertainty_choice(ids, x, groups, paid_entries(oracle, positions), order, seed, size)
                else:
                    choice = compact_choice(selector.select(acquired, size, batch_index=batch))
            paid_set = set(acquired)
            remaining = [p for p,sid in enumerate(ids) if sid not in paid_set]
            choice.update(policy=policy, seed=seed, paid_ids_before=acquired.copy(),
                pool_diagnostic=summarize_disagreement(matrix, remaining),
                selected_diagnostic=summarize_disagreement(matrix, choice['selected_positions']),
                selection_seconds=timer.rows[-1]['seconds'], selection_checkpoint=budget, saved_before_query=True,
                selected_utc=datetime.now(timezone.utc).isoformat())
            save_json(path, choice)
        selected = choice['selected_ids']
        require(len(selected) == size and len(set(selected)) == size and not set(selected)&set(acquired), 'Invalid batch')
        existing = [r['id'] for r in oracle.entries]
        require(existing[:len(acquired)] == acquired and
                existing[len(acquired):len(acquired)+size] == selected[:max(0,min(size,len(existing)-len(acquired)))],
                'Ledger is not a prefix of recorded decisions')
        oracle.reveal(selected, budget)
        acquired += selected
        paid = paid_entries(oracle, positions, len(acquired))[-size:]
        labels = np.array([r['label'] for r in paid])
        pred = original_weak[[r['position'] for r in paid]]
        receipt = {'decision_sha256': sha(path), 'query_count': len(acquired), 'selected_ids': selected,
                   'class_0': int((labels==0).sum()), 'class_1': int((labels==1).sum()),
                   'original_abstentions': int((pred==-1).sum()),
                   'original_wrong_covered': int(((pred!=-1)&(pred!=labels)).sum()),
                   'diagnostic_after_payment': True}
        save_json(path.with_name(f'receipt_{batch:03d}.json'), receipt)
        batch += 1
    require([r['id'] for r in oracle.entries[:budget]] == acquired, 'Budget prefix differs')
    save_json(seed_dir/'query_order.json', {'policy': policy, 'ids': [r['id'] for r in oracle.entries]})
    return paid_entries(oracle, positions, budget)


def fit_snorkel(matrix, test_matrix, timer, method):
    from snorkel.labeling.model import LabelModel
    with timer.measure('label_model_fit', method=method, representation='snorkel'):
        model = None
        if np.any(matrix != -1):
            model = LabelModel(cardinality=2, verbose=False, device='cpu')
            model.fit(L_train=matrix, n_epochs=500, seed=123, log_freq=500)
    with timer.measure('label_model_predict', method=method, representation='snorkel'):
        return hard_labels(model, matrix), hard_labels(model, test_matrix)


def fit_lr(x_train, x_test, weak, paid, method, c, timer):
    gold = {r['position']:r['label'] for r in paid}
    positions, targets, weights, detail = source_targets(weak, gold, method, balance=True)
    with timer.measure('classifier_fit', method=method):
        model, warnings = None, []
        classes = np.unique(targets)
        if len(classes)>1:
            model, warnings = fit_model(x_train[positions], targets, weights, c)
    with timer.measure('classifier_predict', method=method):
        prediction = model.predict(x_test).astype(int) if model is not None else np.full(x_test.shape[0], int(classes[0]) if len(classes) else -1)
    return prediction, {**detail, 'C': c, 'convergence_warnings': warnings,
        'classifier_status': 'fitted' if model is not None else 'constant_or_abstain',
        'paid_ids_sha256': value_sha([r['id'] for r in paid])}


def prediction_row(root, folder, context, method, representation, prediction, test_ids, **extra):
    path = folder / f'{representation}_{method.replace("+", "_")}_predictions.csv'
    pd.DataFrame({'id':test_ids, 'prediction':prediction}).to_csv(path, index=False)
    return {**context, 'method': method, 'representation': representation, 'prediction_file':path.relative_to(root).as_posix(),
            'prediction_sha256':sha(path), **extra}


def seal(folder, payload):
    files = {path.relative_to(folder).as_posix():sha(path) for path in folder.rglob('*') if path.is_file() and path.name!='complete.json'}
    save_json(folder/'complete.json', {**payload, 'files': files})


def verify_seal(folder):
    record = read(folder/'complete.json')
    for name, digest in record['files'].items():
        require(sha(folder/name)==digest, 'Completed artifact changed: '+str(folder/name))
    return record


def baseline(args, train, test, x_train, x_test, protocol):
    folder = args.output/'baseline'
    context = dict(dataset=args.dataset, split_seed=20261012, policy='shared', seed=None, budget=0)
    if (folder/'complete.json').exists():
        record = verify_seal(folder)
        with np.load(folder/'cache.npz', allow_pickle=False) as cache:
            require(cache['ids'].tolist()==train.id.tolist(), 'Baseline ID mismatch')
            return cache['lf_matrix'], cache['weak_labels'], record['rows'], record['timings']
    folder.mkdir(parents=True, exist_ok=True)
    timer = Timer(context)
    with timer.measure('rule_application', representation='snorkel', method='original'):
        rules = build_rules(args.dataset)
        matrix, test_matrix = apply_rules(rules, train), apply_rules(rules, test)
    weak, prediction = fit_snorkel(matrix, test_matrix, timer, 'original')
    np.savez_compressed(folder/'cache.npz', ids=train.id.to_numpy(dtype=str), lf_matrix=matrix, weak_labels=weak)
    rows = [prediction_row(args.output, folder, context, 'original', 'snorkel', prediction, test.id,
                           query_count=0, paid_ids_sha256=value_sha([]))]
    prediction, detail = fit_lr(x_train,x_test,weak,[], 'Weak',1000,timer)
    rows.append(prediction_row(args.output,folder,context,'Weak','tfidf',prediction,test.id,query_count=0,**detail))
    seal(folder, {'rows':rows,'timings':timer.rows})
    return matrix, weak, rows, timer.rows


def run(args):
    protocol = read(PROTOCOL)
    base_protocol = base.load_protocol(args.dataset)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = base.validate_data_manifest(args.data, args.dataset)
    sources = sorted(set(base.SOURCE_FILES) | {'project/run_active_extension.py','project/active_extension_protocol.json',
        'project/query_selection.py','project/run_snorkel_holdout.py','project/portable_paths.py'})
    sources += [p.relative_to(ROOT).as_posix() for p in (ROOT/'rulecleaner_src').glob('*.py')]
    identity = {'dataset':args.dataset,'data_sha256':sha(args.data),'protocol_sha256':sha(PROTOCOL),
                'source_sha256':{p:sha(ROOT/p) for p in sources}, 'budgets':args.budgets,'policies':args.policies}
    config_path = args.output/'config.json'
    if config_path.exists():
        require(args.resume, 'Existing run requires --resume')
        validate_resume_identity(args.output, read(config_path)['identity'], identity)
    else:
        save_json(config_path, {'identity':identity,'protocol':protocol,'base_protocol':base_protocol,
            'data_manifest':manifest,'environment':environment_record(),'cpu_threads':1,'machine_exclusive':False})
        save_json(args.output/'protocol_snapshot.json', protocol)
    args._run_started = True
    started = time.perf_counter()
    save_json(args.output/'status.json',{'status':'running','seeds':args.seeds,'budgets':args.budgets,
        'policies':args.policies,'started_utc':datetime.now(timezone.utc).isoformat(),
        'resume':args.resume})
    data, _ = load_data(args.data)
    features = feature_frame(data)
    train_index, test_index, _, split_method = partition_indices(features, split_seed=20261012)
    train, test = features.iloc[train_index].reset_index(drop=True), features.iloc[test_index].reset_index(drop=True)
    require(not set(train.text)&set(test.text) and not set(train.id)&set(test.id), 'Holdout leakage')
    split = {'split_seed':20261012,'train_ids':train.id.tolist(),'test_ids':test.id.tolist(),'method':split_method}
    split_path = args.output/'split.json'
    if split_path.exists():
        require(read(split_path)==split,'Resume split changed')
    else:
        save_json(split_path, split)
    # Private curator stores, never passed to selection/fitting interfaces.
    train_truth = dict(zip(data.iloc[train_index].id,data.iloc[train_index].label))
    test_truth = data.iloc[test_index].label.to_numpy(copy=True)
    del data
    common = Timer(dict(dataset=args.dataset,split_seed=20261012,seed=None,budget=0,policy='shared'))
    with common.measure('text_representation'):
        vectorizer = TfidfVectorizer(ngram_range=(1,2),max_features=20000,min_df=1,lowercase=False,sublinear_tf=True)
        x_train, x_test = vectorizer.fit_transform(train.text), vectorizer.transform(test.text)
    groups = np.array([hashlib.sha256(t.encode()).hexdigest() for t in train.text])
    original_matrix, original_weak, pending, baseline_times = baseline(args,train,test,x_train,x_test,base_protocol)
    timings = common.rows + baseline_times
    parameters = {key:base_protocol['repair'][key] for key in ('lf_acc_thresh','instance_acc_thresh','min_non_abstain_thresh','instance_acc_on_valid','use_non_abstain')}
    for seed in args.seeds:
        for policy in args.policies:
            seed_dir = args.output/f'policy_{policy}'/f'seed_{seed}'
            oracle = PaidOracle(train_truth, seed_dir/'query_ledger.jsonl', seed)
            for budget in args.budgets:
                context = dict(dataset=args.dataset,split_seed=20261012,policy=policy,seed=seed,budget=budget)
                timer = Timer(context)
                cell = seed_dir/f'budget_{budget}'
                cell.mkdir(parents=True,exist_ok=True)
                paid = acquire(seed_dir,oracle,train,x_train,groups,original_matrix,original_weak,seed,policy,budget,timer)
                if (cell/'complete.json').exists():
                    record = verify_seal(cell)
                    require(record['paid_ids_sha256']==value_sha([r['id'] for r in paid]),'Completed paid prefix changed')
                    pending.extend(record['rows'])
                    timings.extend(record['timings'])
                    continue
                attempt = cell/f'attempt_{len(list(cell.glob("attempt_*"))):03d}'
                attempt.mkdir()
                save_json(attempt/'paid_prefix.json',paid)
                with timer.measure('paid_cv',method='shared'):
                    cv = select_c_from_paid_gold(x_train,groups,paid,seed=seed,candidates=[100,1000,10000],fallback_c=1000)
                save_json(attempt/'C_selection.json',cv)
                queried = train.iloc[[r['position'] for r in paid]].reset_index(drop=True).copy()
                queried['label'] = [r['label'] for r in paid]
                with timer.measure('rule_repair',representation='snorkel',method='repaired'):
                    rules, diag = repair_in_worker(args.dataset,queried,seed=seed,output=attempt/'repair_execution',
                        solver_profile='author',solver_seconds=600,startup_seconds=60,repair_seconds=600,parameters=parameters)
                save_json(attempt/'repair.json',diag)
                with timer.measure('rule_application',representation='snorkel',method='repaired'):
                    repaired_matrix,test_matrix = apply_rules(rules,train),apply_rules(rules,test)
                weak,prediction = fit_snorkel(repaired_matrix,test_matrix,timer,'repaired')
                np.savez_compressed(attempt/'train_repaired_labels.npz',ids=train.id.to_numpy(dtype=str),lf_matrix=repaired_matrix,weak_labels=weak)
                paid_hash = value_sha([r['id'] for r in paid])
                rows = [prediction_row(args.output,attempt,context,'repaired','snorkel',prediction,test.id,
                    query_count=budget,paid_ids_sha256=paid_hash,repair_status=diag['status'])]
                for method in METHODS:
                    prediction,detail = fit_lr(x_train,x_test,weak if method=='Repair+Gold' else original_weak,
                                              paid,method,cv['selected_C'],timer)
                    rows.append(prediction_row(args.output,attempt,context,method,'tfidf',prediction,test.id,
                        query_count=budget,repair_status=diag['status'] if method=='Repair+Gold' else None,**detail))
                # Acquisition timings live in durable decision records so an
                # interrupted post-acquisition fit cannot lose their cost.
                timer.rows=[r for r in timer.rows if r['stage']!='selection']
                seal(cell,{'paid_ids_sha256':paid_hash,'rows':rows,'timings':timer.rows})
                pending.extend(rows)
                timings.extend(timer.rows)
                save_json(args.output/'pending_predictions.json',pending)
                print(f'A1 {args.dataset} {policy} seed={seed} B={budget}: {diag["status"]}',flush=True)
    save_json(args.output/'predictions_manifest.json',pending)
    save_json(args.output/'evaluation_boundary.json',{'all_requested_predictions_saved':True,
        'seeds':args.seeds,'budgets':args.budgets,'policies':args.policies,'test_ids_sha256':value_sha(test.id.tolist())})
    rows=[]
    for row in pending:
        path=args.output/row['prediction_file']
        require(sha(path)==row['prediction_sha256'],'Prediction changed before evaluation')
        prediction=pd.read_csv(path,dtype={'id':str})
        require(prediction.id.tolist()==test.id.tolist(),'Test IDs differ')
        rows.append({**row,**classification_metrics(test_truth,prediction.prediction.to_numpy(),args.dataset)})
    save_json(args.output/'results.json',rows)
    pd.DataFrame(rows).to_csv(args.output/'results.csv',index=False)
    for seed in args.seeds:
        for policy in args.policies:
            for path in sorted((args.output/f'policy_{policy}'/f'seed_{seed}'/'acquisition').glob('batch_*.json')):
                record=read(path)
                timings.append({'dataset':args.dataset,'split_seed':20261012,'policy':policy,'seed':seed,
                    'budget':record['selection_checkpoint'],'stage':'selection','seconds':record['selection_seconds'],
                    'method':'controller','representation':'tfidf','inclusive':True,
                    'includes':'controller CV, fit, pool prediction, ranking and diversity where applicable',
                    'cpu_threads':1,'machine_exclusive':False,'clock':'wall_perf_counter'})
    save_json(args.output/'timings.json',timings)
    pd.DataFrame(timings).to_csv(args.output/'timings.csv',index=False)
    summarize(args.output,rows)
    verify(args.output,args.data)
    for name,digest in identity['source_sha256'].items():
        require(sha(ROOT/name)==digest,'Source changed during execution')
    require(sha(args.data)==identity['data_sha256'],'Data changed during execution')
    save_json(args.output/'status.json',{'status':'completed','rows':len(rows),'seeds':args.seeds,
              'budgets':args.budgets,'policies':args.policies,'elapsed_seconds':time.perf_counter()-started})
    return rows


def summarize(output,rows):
    table=pd.DataFrame([r for r in rows if r['budget']>0])
    keys=['dataset','split_seed','policy','seed','budget']
    scores=table.pivot(index=keys,columns='method',values='macro_f1')
    pairs=scores.reset_index()
    for name,left,right in [('repair_snorkel_minus_direct','repaired','Direct'),
        ('repair_gold_minus_weak_gold','Repair+Gold','Weak+Gold'),('repair_gold_minus_direct','Repair+Gold','Direct')]:
        pairs[name]=pairs[left]-pairs[right]
    pairs.to_csv(output/'paired_changes.csv',index=False)
    metrics=['repaired','Direct','Weak+Gold','Repair+Gold','repair_snorkel_minus_direct','repair_gold_minus_weak_gold','repair_gold_minus_direct']
    summary=pairs.groupby(['dataset','split_seed','policy','budget'])[metrics].agg(['mean','std','count'])
    summary.columns=['_'.join(col) for col in summary.columns]
    summary.reset_index().to_csv(output/'summary_by_budget.csv',index=False)


def verify(output,data_path):
    """Independent confusion-count recomputation plus ledger/checkpoint audit."""
    data,_=load_data(data_path)
    split=read(output/'split.json')
    truth=data.set_index('id').loc[split['test_ids'],'label'].to_numpy()
    rows=read(output/'results.json')
    checks=0
    cold={}
    for row in rows:
        prediction=pd.read_csv(output/row['prediction_file'],dtype={'id':str})
        require(prediction.id.tolist()==split['test_ids'],'Audit test ID mismatch')
        p=prediction.prediction.to_numpy()
        f1=[]
        for label in (0,1):
            tp=int(((p==label)&(truth==label)).sum()); fp=int(((p==label)&(truth!=label)).sum()); fn=int(((p!=label)&(truth==label)).sum())
            f1.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0)
        require(abs(np.mean(f1)-row['macro_f1'])<1e-12,'Independent macro-F1 mismatch')
        require(abs(np.mean(p==truth)-row['accuracy'])<1e-12,'Independent accuracy mismatch')
        for label in (0,1):
            actual=truth==label
            recall=float((p[actual]==label).mean()) if actual.any() else 0.0
            require(abs(recall-row[f'recall_class_{label}'])<1e-12,'Independent recall mismatch')
        require(sha(output/row['prediction_file'])==row['prediction_sha256'],'Prediction hash mismatch')
        checks+=5
        if row['budget']:
            seed_dir=output/f'policy_{row["policy"]}'/f'seed_{row["seed"]}'
            ledger=[json.loads(line) for line in (seed_dir/'query_ledger.jsonl').read_text().splitlines()]
            ids=[r['id'] for r in ledger[:row['budget']]]
            require(len(ids)==row['budget'] and len(set(ids))==row['budget'],'Budget mismatch')
            require(value_sha(ids)==row['paid_ids_sha256'],'Method paid IDs differ')
            key=row['seed']
            start=ids[:20]
            require(cold.setdefault(key,start)==start,'Policies differ at cold start')
            checks+=3
    save_json(output/'verification.json',{'status':'passed','independent_checks':checks,'prediction_rows':len(rows),
        'test_rows':len(truth),'checks':['direct confusion counts','fixed two classes with abstentions as FN',
        'test IDs','prediction hashes','unique paid prefixes','shared cold start','same paid IDs across methods']})


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',required=True,choices=['sms','agnews'])
    parser.add_argument('--data',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--seeds',type=int,nargs='+',default=[1,2,3,4,5])
    parser.add_argument('--budgets',type=int,nargs='+',default=list(BUDGETS))
    parser.add_argument('--policies',nargs='+',choices=POLICIES,default=list(POLICIES))
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args(argv)
    require(args.budgets in ([20],[20,50],[50,150],list(BUDGETS)),
            'Use full grid, technical prefixes, or prespecified 50/150 cost replay; all acquisitions keep batch size 10')
    require(len(set(args.seeds))==len(args.seeds) and set(args.seeds)<=set(range(1,6)),'Unexpected query seeds')
    require(len(set(args.policies))==len(args.policies),'Repeated policy')
    args.output,args.data=repo_path(args.output),repo_path(args.data)
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[name]='1'
    import torch
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        try:
            return run(args)
        except BaseException as error:
            if getattr(args,'_run_started',False):
                save_json(args.output/'status.json',{'status':'failed','error':f'{type(error).__name__}: {error}'})
            raise


if __name__=='__main__':
    main()
