"""Independently verify the complete A1 grid and package compact evidence."""
from project.portable_paths import repo_path, repo_relative, artifact_path, project_paths, source_compatible
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd

from project import run_active_extension as active


def summarize(sources, output):
    output = repo_path(output)
    all_rows, pairs, acquisition, fingerprints, legacy_parities = [], [], [], {}, []
    for dataset, root in sources.items():
        root=repo_path(root)
        status=active.read(root/'status.json')
        active.require(status['status']=='completed' and status['seeds']==[1,2,3,4,5]
            and status['budgets']==[20,50,100,150] and status['policies']==list(active.POLICIES),
            'A1 report requires complete prespecified five-seed grid')
        active.verify(root,active.ROOT/'data'/f'{dataset}.csv')
        rows=active.read(root/'results.json')
        active.verify_seal(root/'baseline')
        truth_map=pd.read_csv(active.ROOT/'data'/f'{dataset}.csv',usecols=['id','label'],dtype={'id':str}).set_index('id').label.to_dict()
        active.require(len(rows)==242,'Expected 240 queried predictions plus two references per task')
        expected={(policy,seed,budget,method) for policy in active.POLICIES for seed in range(1,6)
                  for budget in active.BUDGETS for method in ('repaired',*active.METHODS)}
        actual={(r['policy'],r['seed'],r['budget'],r['method']) for r in rows if r['budget']}
        active.require(actual==expected,'Incomplete prediction grid')
        active.require({(r['method'],r['representation']) for r in rows if not r['budget']}==
            {('original','snorkel'),('Weak','tfidf')},'Zero-query reference grid differs')
        active.require(all(r['representation']==('snorkel' if r['method'] in ('original','repaired') else 'tfidf')
            and r['query_count']==r['budget'] for r in rows),'Representation or budget metadata differs')
        for name in ('config.json','protocol_snapshot.json','split.json','status.json','results.json',
                     'predictions_manifest.json','paired_changes.csv','timings.json','verification.json'):
            fingerprints[repo_relative(root/name)]=active.sha(root/name)
        indexed={(r['policy'],r['seed'],r['budget'],r['method']):r for r in rows if r['budget']}
        legacy=active.ROOT/'outputs'/f'{dataset}_budget_v2_random_s123_20261102'
        if legacy.exists():
            for seed in (1,2,3):
                for budget in active.BUDGETS:
                    for method in active.METHODS:
                        current=artifact_path(indexed[('random',seed,budget,method)]['prediction_file'], root)
                        previous=legacy/f'seed_{seed}'/f'budget_{budget}'/(method.replace('+','_')+'_test_predictions.csv')
                        active.require(pd.read_csv(current).equals(pd.read_csv(previous)),
                            'Random-reference predictions differ from legacy v2')
                        fingerprints[repo_relative(previous)]=active.sha(previous)
                        legacy_parities.append({'dataset':dataset,'seed':seed,'budget':budget,'method':method,
                                                'prediction_parity':True})
        for row in rows:
            path=artifact_path(row['prediction_file'], root)
            fingerprints[repo_relative(path)]=active.sha(path)
            active.require(fingerprints[repo_relative(path)]==row['prediction_sha256'],'Prediction fingerprint changed')
        table=pd.DataFrame(rows)
        columns=['dataset','split_seed','policy','seed','budget','representation','method','query_count','C',
                 'macro_f1','accuracy','recall_class_0','recall_class_1','repair_status','paid_ids_sha256','prediction_sha256']
        all_rows.append(table.reindex(columns=columns))
        pair=[]
        for policy in active.POLICIES:
            for seed in range(1,6):
                seed_dir=root/f'policy_{policy}'/f'seed_{seed}'
                ledger=seed_dir/'query_ledger.jsonl'
                fingerprints[repo_relative(ledger)]=active.sha(ledger)
                entries=[json.loads(line) for line in ledger.read_text(encoding='utf-8').splitlines()]
                active.require(all(entry['label']==truth_map[entry['id']] and entry['cumulative_unique_queries']==i+1
                    for i,entry in enumerate(entries)),'Paid ledger labels/counts differ from dataset truth')
                seen=[]
                for path in sorted((seed_dir/'acquisition').glob('batch_*.json')):
                    record=active.read(path)
                    receipt_path=path.with_name(path.name.replace('batch_','receipt_'))
                    receipt=active.read(receipt_path)
                    active.require(receipt['decision_sha256']==active.sha(path),'Acquisition receipt changed')
                    active.require(record['saved_before_query'] and record['paid_ids_before']==seen,'Acquisition order changed')
                    seen+=record['selected_ids']
                    active.require(receipt['query_count']==len(seen),'Acquisition budget differs')
                    fingerprints[repo_relative(path)]=active.sha(path)
                    fingerprints[repo_relative(receipt_path)]=active.sha(receipt_path)
                    selected=record['selected_diagnostic']
                    acquisition.append({'dataset':dataset,'policy':policy,'seed':seed,
                        'paid_before':len(record['paid_ids_before']),'paid_after':len(seen),
                        'selection_seconds':record['selection_seconds'],
                        **{f'selected_{k}':v for k,v in selected.items()},
                        **{f'pool_{k}':v for k,v in record['pool_diagnostic'].items()},
                        **{k:receipt[k] for k in ('class_0','class_1','original_abstentions','original_wrong_covered')},
                        'controller_status':record['record'].get('status')})
                active.require(len(seen)==len(set(seen))==150,'Final acquisition size wrong')
                for budget in active.BUDGETS:
                    local={method:indexed[(policy,seed,budget,method)] for method in ('repaired',*active.METHODS)}
                    cs={local[method]['C'] for method in active.METHODS}
                    hashes={row['paid_ids_sha256'] for row in local.values()}
                    active.require(len(cs)==len(hashes)==1,'Methods do not share C/paid labels')
                    active.verify_seal(seed_dir/f'budget_{budget}')
                    key={'dataset':dataset,'split_seed':20261012,'policy':policy,'seed':seed,'budget':budget}
                    scores={name:local[method]['macro_f1'] for name,method in [('snorkel_repaired','repaired'),
                        ('direct','Direct'),('weak_gold','Weak+Gold'),('repair_gold','Repair+Gold')]}
                    pair.append({**key,**scores,'repair_snorkel_minus_direct':scores['snorkel_repaired']-scores['direct'],
                        'repair_gold_minus_weak_gold':scores['repair_gold']-scores['weak_gold'],
                        'repair_gold_minus_direct':scores['repair_gold']-scores['direct']})
        independent=pd.DataFrame(pair)
        source_pairs=pd.read_csv(root/'paired_changes.csv').set_index(['policy','seed','budget'])
        source_means=pd.read_csv(root/'summary_by_budget.csv').set_index(['policy','budget'])
        field_map={'snorkel_repaired':'repaired','direct':'Direct','weak_gold':'Weak+Gold','repair_gold':'Repair+Gold',
            **{name:name for name in ('repair_snorkel_minus_direct','repair_gold_minus_weak_gold','repair_gold_minus_direct')}}
        active.require(len(source_pairs)==60 and len(source_means)==12,'Source aggregate grid differs')
        for _,row in independent.iterrows():
            saved=source_pairs.loc[(row.policy,row.seed,row.budget)]
            for target,source in field_map.items():
                active.require(abs(row[target]-saved[source])<1e-12,'Saved paired contrast differs from raw predictions')
        for (policy,budget),block in independent.groupby(['policy','budget']):
            saved=source_means.loc[(policy,budget)]
            for target,source in field_map.items():
                active.require(abs(block[target].mean()-saved[source+'_mean'])<1e-12 and
                    abs(block[target].std(ddof=1)-saved[source+'_std'])<1e-12 and saved[source+'_count']==5,
                    'Saved mean/SD/count differs from raw predictions')
        for seed in range(1,6):
            for method in ('repaired',*active.METHODS):
                same_start=[pd.read_csv(artifact_path(indexed[(policy,seed,20,method)]['prediction_file'], root)).prediction.to_numpy()
                            for policy in active.POLICIES]
                active.require(all(np.array_equal(same_start[0],p) for p in same_start[1:]),
                    'Same cold-start labels produced unequal policy predictions')
        pairs.append(independent)
    output.mkdir(parents=True,exist_ok=True)
    scores=pd.concat(all_rows,ignore_index=True)
    paired=pd.concat(pairs,ignore_index=True)
    scores.to_csv(output/'model_scores.csv',index=False)
    scores.loc[scores.method=='repaired'].groupby(['dataset','policy','repair_status']).size().rename('cells').reset_index().to_csv(
        output/'repair_status_counts.csv',index=False)
    paired.to_csv(output/'paired_changes.csv',index=False)
    pd.DataFrame(acquisition).to_csv(output/'acquisition_diagnostics.csv',index=False)
    active.save_json(output/'legacy_random_parity.json',{'available_legacy_checks':len(legacy_parities),
        'checks':legacy_parities,'note':'Optional historical-output parity, not required when replaying in a fresh clone without legacy raw outputs.'})
    fields=['snorkel_repaired','direct','weak_gold','repair_gold','repair_snorkel_minus_direct',
            'repair_gold_minus_weak_gold','repair_gold_minus_direct']
    summary=paired.groupby(['dataset','split_seed','policy','budget'])[fields].agg(['mean','std','count'])
    summary.columns=['_'.join(col) for col in summary.columns]
    summary=summary.reset_index()
    summary=summary.assign(_dataset=summary.dataset.map({'sms':0,'agnews':1}),
        _policy=summary.policy.map({p:i for i,p in enumerate(active.POLICIES)})).sort_values(
            ['_dataset','_policy','budget']).drop(columns=['_dataset','_policy'])
    summary.to_csv(output/'summary_by_budget.csv',index=False)
    deltas=[]
    for (dataset,seed,budget),block in paired.groupby(['dataset','seed','budget']):
        random=block.loc[block.policy=='random'].iloc[0]
        for _,row in block.loc[block.policy!='random'].iterrows():
            for field in fields:
                deltas.append({'dataset':dataset,'seed':seed,'budget':budget,'policy':row.policy,
                               'quantity':field,'policy_minus_random':row[field]-random[field]})
    pd.DataFrame(deltas).to_csv(output/'policy_differences.csv',index=False)
    active.require(len(deltas)==560,'Expected seven quantities across two alternative policies and 40 seed/budget/task settings')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,2,figsize=(10,10),sharex=True)
    for col,dataset in enumerate(('sms','agnews')):
        for row,(field,title) in enumerate([
            ('repair_snorkel_minus_direct','Repaired Snorkel - Direct TF-IDF'),
            ('repair_gold_minus_weak_gold','Repair+Gold - Weak+Gold'),
            ('repair_gold_minus_direct','Repair+Gold - Direct TF-IDF')]):
            ax=axes[row,col]
            for policy in active.POLICIES:
                block=summary.loc[(summary.dataset==dataset)&(summary.policy==policy)].sort_values('budget')
                ax.plot(block.budget,block[field+'_mean'],marker='o',label=policy)
            ax.axhline(0,color='black',lw=.8,ls='--')
            ax.set(title=f'{dataset.upper()}: {title}',ylabel='Mean macro-F1 difference',xticks=list(active.BUDGETS))
            if row==2: ax.set_xlabel('Queried labels')
            ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output/'selection_effects.png',dpi=160)
    fig.savefig(output/'selection_effects.pdf')
    plt.close(fig)
    fig,axes=plt.subplots(2,4,figsize=(14,6),sharex=True,sharey=True)
    for row,dataset in enumerate(('sms','agnews')):
        for col,(field,title) in enumerate([('snorkel_repaired','Repaired Snorkel'),('direct','Direct TF-IDF'),
                ('weak_gold','Weak+Gold'),('repair_gold','Repair+Gold')]):
            ax=axes[row,col]
            for policy in active.POLICIES:
                block=summary.loc[(summary.dataset==dataset)&(summary.policy==policy)].sort_values('budget')
                ax.plot(block.budget,block[field+'_mean'],marker='o',label=policy)
            ax.set(title=f'{dataset.upper()}: {title}',xticks=list(active.BUDGETS),ylim=(0,1))
            if col==0: ax.set_ylabel('Mean macro-F1')
            if row==1: ax.set_xlabel('Queried labels')
            ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(output/'budget_curves.png',dpi=160)
    fig.savefig(output/'budget_curves.pdf')
    plt.close(fig)
    lines=['# A1: acquisition policy and the value of rule repair','',
        'Five prespecified query seeds, four budgets, SMS and binary AG News; original grouped split 20261012. '
        'The same 20 random labels initialize all policies. Each policy then acquires batches of 10. '
        'All queried methods within that policy share paid IDs; the three LR routes share the paid-only selected C. '
        'Snorkel has no LR regularization parameter.','',
        'Different policies can select different C values through the same paid-only CV rule. Cross-policy '
        'differences therefore measure acquisition together with the fixed subsequent training protocol, '
        'not a pure effect of sample ordering at a globally fixed C.','',
        'The joint policy is the unchanged November 2 implementation: a 20% uncovered quota, '
        'at most 2,000 covered candidates ranked by rule disagreement, followed by greedy cosine diversity. '
        'The final choices are not guaranteed to have positive disagreement. Direct uncertainty uses predictive entropy '
        'from a TF-IDF LR trained only on the current paid prefix, with a recorded random fallback for one-class prefixes.','',
        'This is Direct-controller uncertainty sampling; it does not represent every uncertainty strategy '
        'and need not be optimal for rule repair.','',
        '## Results','',
        'All scores below are macro-F1 means across five query seeds. Standard deviations and every paired seed difference '
        'are retained in the linked CSV files. Original Snorkel and zero-query Weak LR are separate references in model_scores.csv.','',
        '| Dataset | Policy | Budget | Repaired Snorkel | Direct | Weak+Gold | Repair+Gold | R+G minus W+G |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for _,r in summary.iterrows():
        lines.append(f'| {r.dataset} | {r.policy} | {r.budget} | {r.snorkel_repaired_mean:.4f} | {r.direct_mean:.4f} | '
            f'{r.weak_gold_mean:.4f} | {r.repair_gold_mean:.4f} | {r.repair_gold_minus_weak_gold_mean:+.4f} |')
    lines += ['', '![Budget-performance curves](budget_curves.png)','',
        '![Policy comparison](selection_effects.png)','',
        '## Evidence and scope','',
        '- [All model scores](model_scores.csv), [paired contrasts](paired_changes.csv), [means and SD](summary_by_budget.csv).',
        '- [Policy-minus-random contrasts](policy_differences.csv), [paid-sample acquisition diagnostics](acquisition_diagnostics.csv), [verification](verification.json).',
        '- [Repair outcomes](repair_status_counts.csv) count every repaired/partial/fallback cell; no outcome is removed based on performance.',
        '- [Historical random-reference parity](legacy_random_parity.json) checks corresponding old predictions when raw legacy outputs are available.',
        '- All predictions precede scoring within each prespecified three-seed or five-seed stage. Seeds 4 and 5 were planned in advance.',
        '- Test labels are used only in post-prediction scoring. The curator loads and privately holds them earlier; '
        'acquisition, repair, CV and model fitting never receive them. This is logical interface isolation, not a claim of delayed disk access.',
        '- Query seeds share a test set and budgets are nested; cells are not independent replications. Prior test results have been inspected.',
        '- Runtime logs use one-thread wall time on a non-exclusive machine. Shared references are not separate policy fits. '
        'The separate A4 serial cost replay is the preferred source for comparable runtime claims.',
        '- These comparisons do not establish optimality of each classifier or universal necessity of repair. Initial rule-writing cost is unmeasured.',
        '- Partial repairs and solver/worker fallbacks are retained. This extension does not perform B-class mechanism experiments.', '']
    lines += ['## Reproduction','',
        'Use the pinned project environment and author data described in ../../docs/SETUP.md. '
        'On Windows, set TEMP and TMP to a writable project-local directory before launching CBC. '
        'The runner fixes BLAS and PyTorch thread counts to one.','',
        '```powershell',
        'python -m project.run_active_extension --dataset sms --data data/sms.csv --output outputs/active_extension_NEW/sms --seeds 1 2 3',
        'python -m project.run_active_extension --dataset sms --data data/sms.csv --output outputs/active_extension_NEW/sms --seeds 1 2 3 4 5 --resume',
        '```','',
        'Repeat for agnews. Preserve the three-seed CSV/JSON summaries separately before the five-seed stage. '
        'Resume validates source/data/protocol fingerprints and completed checkpoint hashes; it does not charge paid labels twice.','',
        '```powershell',
        'python -m project.summarize_active_extension --sms-input outputs/active_extension_NEW/sms --agnews-input outputs/active_extension_NEW/agnews --output reports/active_extension_NEW',
        '```','',
        'A separate cost replay may use --seeds 1 --budgets 50 150 in a fresh directory. The initial 20 and '
        'all acquisition batches of 10 remain unchanged; only the omitted model-evaluation checkpoints differ.','']
    (output/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    active.save_json(output/'verification.json',{'status':'passed','datasets':2,'queried_cells':len(paired),
        'model_rows':len(scores),'paired_rows':len(paired),'mean_rows':len(summary),
        'policy_contrast_rows':len(deltas),'acquisition_batches':len(acquisition),'new_label_queries_in_summarization':0,
        'legacy_random_prediction_parities':len(legacy_parities),
        'checks':['independent confusion-count F1/accuracy/recalls','complete 120-cell grid','484 prediction files',
                  'shared paid labels and C','checkpoint hashes','acquisition decision/receipt hashes',
                  '150 unique queries per policy/seed','common initial 20 labels'],
        'input_sha256':fingerprints})
    print(f'A1 verified: {len(paired)} cells, {len(scores)} predictions, {len(acquisition)} acquisition batches',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sms-input',required=True,type=Path)
    parser.add_argument('--agnews-input',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    summarize({'sms':args.sms_input,'agnews':args.agnews_input},args.output)


if __name__=='__main__':
    main()
