"""Independently score A2 predictions and check paired summaries/paid supervision."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics

import numpy as np
import pandas as pd

from project.encode_minilm import file_hash, list_hash
from project.run_experiments import clean_text, feature_frame, grouped_split, random_order, save_json
from project.classifier_stability import read_paid_prefix, source_targets
from project.portable_paths import repo_path, repo_relative, artifact_path, verify_source_fingerprints

ROOT = Path(__file__).resolve().parents[1]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(repo_path(path, root=ROOT).read_text(encoding='utf-8-sig'))


def metrics(truth, prediction):
    require(truth.shape == prediction.shape and np.isin(truth, [0,1]).all()
            and np.isin(prediction, [-1,0,1]).all(), 'Invalid scoring arrays')
    f1, recall = [], []
    for label in (0, 1):
        tp = int(((truth == label) & (prediction == label)).sum())
        fp = int(((truth != label) & (prediction == label)).sum())
        fn = int(((truth == label) & (prediction != label)).sum())
        f1.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.0)
        recall.append(tp/(tp+fn) if tp+fn else 0.0)
    return {'macro_f1': sum(f1)/2, 'recall_class_0': recall[0], 'recall_class_1': recall[1],
            'global_accuracy': float(np.mean(truth == prediction)), 'coverage': float(np.mean(prediction != -1))}


def verify(folder):
    folder = repo_path(folder, root=ROOT)
    config, split = read(folder/'config.json'), read(folder/'split.json')
    require(read(folder/'status.json')['status'] == 'completed', 'Incomplete run')
    verify_source_fingerprints(config['source_sha256'], root=ROOT)
    for path, digest in read(folder/'input_fingerprints.json').items():
        require(file_hash(repo_path(path, root=ROOT)) == digest, f'Changed input {path}')
    for marker in folder.rglob('complete.json'):
        for rel, digest in read(marker)['files'].items():
            require(file_hash(artifact_path(rel, marker.parent, root=ROOT)) == digest, f'Changed checkpoint {rel}')
    data_path = repo_path(config['data_path'], root=ROOT)
    require(file_hash(data_path) == config['data_sha256'], 'Changed data')
    # Text-only reconstruction precedes loading evaluation labels.
    corpus = pd.read_csv(data_path, usecols=['id','text'], dtype=str)
    corpus['text'] = corpus.text.map(clean_text)
    corpus = corpus.loc[corpus.text.notna()].reset_index(drop=True)
    corpus['cid'] = np.arange(len(corpus))
    require(corpus.id.is_unique, 'Duplicate cleaned IDs')
    train_ix, test_ix = grouped_split(corpus, config['split_seed'])
    train, test = (corpus.iloc[ix].reset_index(drop=True) for ix in (train_ix, test_ix))
    require(split['train_ids'] == train.id.tolist() and split['test_ids'] == test.id.tolist(), 'Recomputed split differs')
    manifest = read(folder/'predictions_manifest.json')
    expected = {(None,0,'snorkel','original')} | {
        (s,b,rep,method) for s in config['seeds'] for b in config['budgets']
        for rep, methods in [('snorkel',['repaired']),('tfidf',['Direct','Weak+Gold','Repair+Gold']),('minilm',['Direct','Weak+Gold','Repair+Gold'])]
        for method in methods}
    seen, predictions, indexed = set(), {}, {}
    paid_for_cell = {}
    with np.load(folder/'baseline/train_baseline_labels.npz', allow_pickle=False) as cache:
        require(cache['ids'].tolist() == train.id.tolist(), 'Baseline weak-cache order differs')
        original_weak = cache['weak_labels'].copy()
    for seed in config['seeds']:
        order = train.iloc[random_order(train,seed)[:max(config['budgets'])]].id.tolist()
        require(read(folder/f'seed_{seed}/query_order.json')['ids'] == order, 'Random query order differs')
        for budget in config['budgets']:
            cell = folder/f'seed_{seed}/budget_{budget}'
            ledger = folder/f'seed_{seed}/query_ledger.jsonl'
            if (cell/'historical_source.json').exists():
                ledger = repo_path(read(cell/'historical_source.json')['query_ledger'], root=ROOT)
            paid = read_paid_prefix(ledger, budget, train.id.tolist(), expected_order=order[:budget])
            require(read(cell/'paid_prefix.json')['entries'] == paid, 'Paid receipt differs')
            paid_for_cell[(seed,budget)] = paid
            cv = read(cell/'C_selection.json')
            require(cv['paid_ids'] == order[:budget] and cv['paid_count'] == budget
                    and cv['new_label_queries'] == 0 and cv['selected_C'] in [100,1000,10000], 'C selection budget mismatch')
            repair = read(cell/'repair.json')['repair']
            require(repair['queried_ids'] == order[:budget] and repair['query_count'] == budget, 'Repair budget mismatch')
            with np.load(cell/'train_repaired_labels.npz', allow_pickle=False) as cache:
                require(cache['ids'].tolist() == train.id.tolist(), 'Repaired weak-cache order differs')
                repaired_weak = cache['weak_labels'].copy()
            gold = {r['position']: r['label'] for r in paid}
            for rep in ('tfidf','minilm'):
                for method in ('Direct','Weak+Gold','Repair+Gold'):
                    detail = read(cell/f'{rep}_{method.replace("+","_")}_training.json')
                    _, _, weights, target_info = source_targets(repaired_weak if method=='Repair+Gold' else original_weak, gold, method, balance=True)
                    for name in ('n_gold','n_weak','source_class_counts_and_weights'):
                        require(detail[name] == target_info[name], 'Training target/source weights mismatch')
                    require(detail['C'] == cv['selected_C'] and abs(detail['total_training_weight']-weights.sum())<1e-12, 'Training C/weight sum mismatch')
    for row in manifest:
        key = tuple(row[k] for k in ('seed','budget','representation','method'))
        require(key in expected and key not in seen, 'Unexpected/duplicate model')
        seen.add(key)
        path = repo_path(row['prediction_file'], root=ROOT)
        require(file_hash(path) == row['prediction_sha256'], 'Prediction hash mismatch')
        frame = pd.read_csv(path, dtype={'id': str})
        require(frame.id.tolist() == test.id.tolist(), 'Prediction test IDs mismatch')
        require((row['dataset'],row['split_seed']) == (config['dataset'],config['split_seed']), 'Prediction task differs')
        paid = [] if not row['budget'] else paid_for_cell[(row['seed'],row['budget'])]
        require(row['query_count'] == len(paid) and row['paid_ids_sha256'] == list_hash([r['id'] for r in paid]), 'Prediction paid IDs mismatch')
        if row.get('parity'):
            old = repo_path(row['historical_prediction_file'], root=ROOT)
            require(file_hash(old) == row['historical_prediction_sha256'], 'Historical predictions changed')
            old_frame = pd.read_csv(old, dtype={'id': str})
            require(frame.equals(old_frame), 'Historical prediction parity changed')
        predictions[key] = frame.prediction.to_numpy()
        indexed[key] = row
    require(seen == expected, 'Incomplete prediction grid')
    labels = pd.read_csv(data_path, usecols=['id','label'], dtype={'id':str}).set_index('id').label
    truth = labels.loc[test.id].to_numpy()
    scores = {key: metrics(truth,prediction) for key,prediction in predictions.items()}
    results = read(folder/'results.json')
    require(len(results) == len(expected), 'Wrong result count')
    csv_results = pd.read_csv(folder/'results.csv').to_dict(orient='records')
    require(len(csv_results) == len(results), 'CSV result count differs')
    seen_results = set()
    for row in results:
        key = tuple(row[k] for k in ('seed','budget','representation','method'))
        require(key in expected and key not in seen_results, 'Duplicate/unexpected scored row')
        seen_results.add(key)
        for field in ('macro_f1','recall_class_1','global_accuracy','coverage'):
            require(abs(row[field]-scores[key][field]) < 1e-12, 'Independent metric mismatch')
    for paid in paid_for_cell.values():
        require(all(int(labels.loc[r['id']]) == r['label'] for r in paid), 'Queried label does not match source')
    csv_seen = set()
    for row in csv_results:
        seed = None if pd.isna(row['seed']) else int(row['seed'])
        key = (seed,int(row['budget']),row['representation'],row['method'])
        require(key in scores and key not in csv_seen, 'Unexpected/duplicate CSV model')
        csv_seen.add(key)
        for field in ('macro_f1','recall_class_1','global_accuracy','coverage'):
            require(abs(row[field]-scores[key][field])<1e-12, 'CSV metric mismatch')
    require(csv_seen == expected, 'CSV result grid incomplete')
    paired = pd.read_csv(folder/'paired_changes.csv').to_dict(orient='records')
    require(len(paired)==len(config['seeds'])*len(config['budgets']), 'Paired table incomplete')
    seen_pairs = set()
    for p in paired:
        s,b = int(p['seed']),int(p['budget'])
        require((s,b) in paid_for_cell and (s,b) not in seen_pairs, 'Invalid paired row')
        seen_pairs.add((s,b))
        sn = scores[(s,b,'snorkel','repaired')]['macro_f1']
        base = scores[(None,0,'snorkel','original')]['macro_f1']
        expected_p = {'snorkel_original_macro_f1':base, 'snorkel_repaired_macro_f1':sn, 'snorkel_delta_macro_f1':sn-base}
        for rep in ('tfidf','minilm'):
            for name,method in [('direct','Direct'),('original','Weak+Gold'),('repaired','Repair+Gold')]:
                for metric in ('macro_f1','recall_class_1'):
                    expected_p[f'{rep}_{name}_{metric}'] = scores[(s,b,rep,method)][metric]
            direct,weak,repair = (scores[(s,b,rep,m)]['macro_f1'] for m in ('Direct','Weak+Gold','Repair+Gold'))
            expected_p.update({f'{rep}_delta_macro_f1':repair-weak, f'{rep}_repair_minus_direct_macro_f1':repair-direct,
                f'snorkel_minus_{rep}_direct_macro_f1':sn-direct})
        for key,value in expected_p.items():
            require(abs(p[key]-value)<1e-12, f'Paired difference mismatch {key}')
    summary = pd.read_csv(folder/'summary_by_budget.csv').to_dict(orient='records')
    require(len(summary)==len(config['budgets']), 'Summary incomplete')
    for row in summary:
        group = [p for p in paired if p['budget']==row['budget']]
        require(row['query_seeds']==len(group), 'Summary seed count differs')
        for key in group[0].keys()-{'dataset','split_seed','policy','budget','seed'}:
            values = [p[key] for p in group]
            require(abs(row[key+'_mean']-statistics.mean(values))<1e-12, 'Mean mismatch')
            if len(values)>1:
                require(abs(row[key+'_sd']-statistics.stdev(values))<1e-12, 'Sample SD mismatch')
            if 'delta' in key or 'minus' in key:
                require(row[key+'_positive']==sum(v>1e-12 for v in values)
                    and row[key+'_negative']==sum(v < -1e-12 for v in values), 'Sign count mismatch')
    return {'dataset': config['dataset'], 'split_seed':config['split_seed'], 'cells':len(paired),
            'models':len(results), 'historical_parities':sum(bool(r.get('parity')) for r in manifest),
            'status':'passed', 'path':repo_relative(folder, root=ROOT), 'verified_model_metrics':len(scores),
            'verification_scope':'Source/input/checkpoint hashes, grouped split, paid prefixes, target weights, per-row predictions, metrics, paired differences, means and sample SD; no retraining.'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', nargs='+', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    reports = [verify(repo_path(folder, root=ROOT)) for folder in args.inputs]
    save_json(repo_path(args.output, root=ROOT), {'status':'passed', 'runs':reports,
        'cells':sum(r['cells'] for r in reports), 'models':sum(r['models'] for r in reports),
        'verifier_sha256':file_hash(Path(__file__))})
    print(json.dumps({'status':'passed','runs':len(reports),'cells':sum(r['cells'] for r in reports),'models':sum(r['models'] for r in reports)}))


if __name__ == '__main__':
    main()
