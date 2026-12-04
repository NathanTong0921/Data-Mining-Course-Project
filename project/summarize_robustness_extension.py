"""Verify and export the complete 120-cell A2 grid, retaining separate splits."""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import pandas as pd
from project.verify_robustness_extension import verify, require
from project.run_experiments import save_json
from project.encode_minilm import file_hash
from project.retry_robustness_infrastructure import verify_controls, reason, portable_retry
from project.run_robustness_extension import summarize
from project.portable_paths import repo_path, repo_relative

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='Parent folder containing dataset_split runs')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--retry-index', type=Path, help='Traceable overlay of prespecified handshake-I/O retries')
    args = parser.parse_args(argv)
    expected = [(d,s) for d in ('sms','agnews','imdb') for s in (20261012,20261104)]
    root, output = repo_path(args.input, root=ROOT), repo_path(args.output, root=ROOT)
    audits, tables, pairs, means, hashes = [], [], [], [], {}
    retries = []
    if args.retry_index:
        retry_path = repo_path(args.retry_index, root=ROOT)
        retry_record = json.loads(retry_path.read_text(encoding='utf-8'))
        require(retry_record['status']=='completed', 'Unresolved infrastructure failures')
        retries = [portable_retry(row) for row in retry_record['cells']]
        hashes[repo_relative(retry_path, root=ROOT)] = file_hash(retry_path)
    overlays = []
    for dataset, split in expected:
        folder = root/f'{dataset}_{split}'
        audit = verify(folder)
        require((audit['dataset'],audit['split_seed'])==(dataset,split), 'Run folder contains a different task/split')
        require(audit['cells']==20 and audit['models']==141, 'Expected the full five-seed/four-budget A2 grid')
        config = json.loads((folder/'config.json').read_text())
        require(config['seeds']==[1,2,3,4,5] and config['budgets']==[20,50,100,150]
                and not config['force_fresh'], 'Unexpected final grid settings')
        audits.append(audit)
        rows = json.loads((folder/'results.json').read_text())
        for retry in [r for r in retries if (r['dataset'],r['split_seed'])==(dataset,split)]:
            require(repo_path(retry['original'], root=ROOT)==folder and retry['accepted_retry'], 'Retry original mismatch')
            attempt = repo_path(retry['accepted_retry'], root=ROOT)
            retry_audit = verify(attempt)
            require(retry_audit['cells']==1 and retry_audit['models']==8, 'Unexpected retry grid')
            require(reason(folder/f'seed_{retry["seed"]}/budget_{retry["budget"]}') is not None
                and reason(attempt/f'seed_{retry["seed"]}/budget_{retry["budget"]}') is None, 'Retry not eligible or not resolved')
            controls = verify_controls(folder,attempt,retry['seed'],retry['budget'])
            replaced = [r for r in rows if (r['seed'],r['budget'])==(retry['seed'],retry['budget'])]
            require(len(replaced)==7, 'Incorrect retry replacement size')
            replacement = [r for r in json.loads((attempt/'results.json').read_text()) if r['budget']]
            require(len(replacement)==7, 'Incomplete retry predictions')
            original_index = {(r['representation'],r['method']):r for r in replaced}
            for r in replacement:
                old = original_index[(r['representation'],r['method'])]
                r.update(result_origin='infrastructure_retry',original_prediction_file=old['prediction_file'],
                    original_prediction_sha256=old['prediction_sha256'],original_repair_status=old['repair_status'])
            rows = [r for r in rows if (r['seed'],r['budget'])!=(retry['seed'],retry['budget'])] + replacement
            overlays.append({**retry,'controls':controls,'retry_independent_verification':retry_audit})
            hashes[repo_relative(attempt/'results.json', root=ROOT)] = file_hash(attempt/'results.json')
        for row in rows:
            for field in ('prediction_file', 'historical_prediction_file', 'original_prediction_file'):
                if row.get(field):
                    row[field] = repo_relative(row[field], root=ROOT)
        effective_pairs,effective_means = summarize(rows)
        tables.append(pd.DataFrame(rows))
        pairs.append(pd.DataFrame(effective_pairs))
        means.append(pd.DataFrame(effective_means))
        for name in ('config.json','split.json','results.csv','paired_changes.csv','summary_by_budget.csv','verification.json','predictions_manifest.json'):
            hashes[repo_relative(folder/name, root=ROOT)] = file_hash(folder/name)
    scores, paired, summary = (pd.concat(group,ignore_index=True) for group in (tables,pairs,means))
    require(len(scores)==846 and len(paired)==120 and len(summary)==24, 'Incorrect aggregate counts')
    output.mkdir(parents=True,exist_ok=True)
    scores.to_csv(output/'model_scores.csv',index=False)
    paired.to_csv(output/'paired_changes.csv',index=False)
    summary.to_csv(output/'summary_by_budget.csv',index=False)
    outcomes=[]
    for row in scores[(scores.representation=='snorkel')&(scores.method=='repaired')].to_dict(orient='records'):
        cell=repo_path(row['prediction_file'], root=ROOT).parent
        diag=json.loads((cell/'repair.json').read_text())['repair']
        outcomes.append({k:row[k] for k in ('dataset','split_seed','seed','budget')} | {
            'status':diag['status'],'fallback_reason':diag.get('fallback_reason'),
            'target_match_rate':diag.get('target_match_rate'),'nodes_before':diag.get('nodes_before_total'),
            'nodes_after':diag.get('nodes_after_total'),'repair_total_seconds':diag.get('total_seconds'),
            'timing_origin':'historical_original_repair' if row.get('timing_origin')=='historical_replay' else row.get('timing_origin'),
            'effective_cell_path':repo_relative(cell, root=ROOT),'source_repair_sha256':file_hash(cell/'repair.json')})
    outcome_frame=pd.DataFrame(outcomes)
    outcome_frame.to_csv(output/'repair_outcomes.csv',index=False)
    status_counts=outcome_frame.groupby(['dataset','split_seed','status'],dropna=False).size().reset_index(name='cells')
    status_counts.to_csv(output/'repair_status_counts.csv',index=False)
    save_json(output/'independent_verification.json', {'status':'passed','runs':audits,'cells':120,'models':846,
        'summary_rows':24,'input_sha256':hashes,'new_repair_cells':60,'historical_repaired_cells_replayed':60,
        'additional_infrastructure_repair_attempts':sum(len(r['attempts']) for r in overlays),
        'infrastructure_overlays':overlays,
        'runner_sha256':file_hash(Path(__file__).with_name('run_robustness_extension.py')),
        'verifier_sha256':file_hash(Path(__file__).with_name('verify_robustness_extension.py'))})
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for suffix,title,name in [
        ('delta_macro_f1','Repair+Gold minus Weak+Gold','repair_gain'),
        ('repair_minus_direct_macro_f1','Repair+Gold minus Direct','repair_vs_direct')]:
        figure,axes = plt.subplots(3,2,figsize=(10,9),sharex=True)
        for i,dataset in enumerate(('sms','agnews','imdb')):
            for j,split in enumerate((20261012,20261104)):
                ax = axes[i,j]
                part = summary[(summary.dataset==dataset)&(summary.split_seed==split)].sort_values('budget')
                for rep,color in [('tfidf','#0969a2'),('minilm','#c45720')]:
                    x=part.budget.to_numpy()
                    y=part[f'{rep}_{suffix}_mean'].to_numpy()
                    sd=part[f'{rep}_{suffix}_sd'].to_numpy()
                    ax.plot(x,y,marker='o',label=rep.upper(),color=color)
                    ax.fill_between(x,y-sd,y+sd,alpha=.13,color=color)
                ax.axhline(0,color='black',lw=.7)
                ax.set_title(f'{dataset.upper()} / split {j+1}')
                ax.set_xticks([20,50,100,150])
                ax.grid(alpha=.15)
                if i==2: ax.set_xlabel('Paid labels')
                if j==0: ax.set_ylabel('Paired macro-F1 difference')
        axes[0,0].legend()
        figure.suptitle(title+'\nMean and sample SD across five query seeds; not confidence intervals')
        figure.tight_layout(rect=[0,0,1,.95])
        figure.savefig(output/f'{name}.png',dpi=170)
        figure.savefig(output/f'{name}.pdf')
        plt.close(figure)
    lines=['# A2 results: five query seeds and two grouped splits','',
        'All 120 paired settings are complete: three tasks, two splits, four budgets and five query seeds. All 846 saved prediction sets passed independent recomputation and identity, query-budget, training-weight, paired-difference and summary checks. Sixty historical repair cells were replayed with exact prediction parity; sixty repair cells are new.','',
        'The splits use the same source corpora and overlapping observations; budgets are nested. Sample SD describes query-seed variation on each split and is not a confidence interval. This remains development evaluation.','',
        '## Budget 150 overview','',
        'Means over all five query seeds. Positive differences favour Repair+Gold.','',
        '| Task | Split | Repaired Snorkel | Direct TF-IDF | Direct MiniLM | TF-IDF R−W | MiniLM R−W | TF-IDF R−Direct | MiniLM R−Direct |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for d,s in expected:
        row=summary[(summary.dataset==d)&(summary.split_seed==s)&(summary.budget==150)].iloc[0]
        values=[row[k] for k in ('snorkel_repaired_macro_f1_mean','tfidf_direct_macro_f1_mean','minilm_direct_macro_f1_mean',
            'tfidf_delta_macro_f1_mean','minilm_delta_macro_f1_mean','tfidf_repair_minus_direct_macro_f1_mean','minilm_repair_minus_direct_macro_f1_mean')]
        lines.append(f'| {d.upper()} | {1 if s==20261012 else 2} | '+' | '.join(f'{v:.4f}' for v in values)+' |')
    lines += ['', '## Paired differences', '',
        '![Repair gain over unrepaired supervision](repair_gain.png)', '',
        '![Repair pipeline versus direct supervision](repair_vs_direct.png)', '',
        'The plots retain the two splits separately. Every seed-level value is available below; signs and magnitudes should both be inspected before extending any dataset-wide conclusion.','',
        '- [All 120 per-seed paired results](paired_changes.csv)',
        '- [All 24 budget summaries, sample SD and sign counts](summary_by_budget.csv)',
        '- [All 846 model scores](model_scores.csv)',
        '- [All repair outcomes, including timeouts and partial repair](repair_outcomes.csv)',
        '- [Repair status counts by split](repair_status_counts.csv)',
        '- [Independent verification](independent_verification.json)',
        '- To see the replay options, run `python -m project.run_report_grid main --help` from the repository root.','']
    failures=outcome_frame[outcome_frame.status=='fallback_original']
    if len(failures):
        lines += ['## Retained repair failures','',
            f'{len(failures)} effective cells fell back to the original rules. They remain in every paired mean and plot; no seed or budget is removed because repair failed. The result is conditional on the fixed 600-second tree-repair limit and recorded execution settings. See repair_outcomes.csv for the exact cause of each fallback.','']
    if overlays:
        lines += ['## Infrastructure retries','',
            f'{len(overlays)} cells encountered explicit worker-handshake file-permission errors. The prespecified policy permits at most two same-input retries and accepts the first attempt without that I/O error, regardless of repair quality or test score. Timeouts and partial repair are not eligible for this retry. Original failed predictions remain intact and are linked in model_scores.csv; the table overlays the operationally valid rerun. All paid IDs, C, splits, original Snorkel and Direct/Weak+Gold predictions were verified unchanged.','',
            'Whole-attempt retry overhead, original error text and all attempt paths are recorded in independent_verification.json. These extra attempts do not introduce new annotation IDs or independent statistical replicates.','']
    (output/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({'status':'passed','cells':120,'models':846,'output':repo_relative(output, root=ROOT)}))


if __name__=='__main__':
    main()
