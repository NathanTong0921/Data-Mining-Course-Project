"""Publication figures for the A1-A3 evidence extension (saved results only)."""
from __future__ import annotations
import argparse
from pathlib import Path
from project.portable_paths import repo_path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

COLORS = {'random':'#466a8c','disagreement_diversity':'#d17b27','direct_uncertainty':'#27846c'}
LABELS = {'random':'Random','disagreement_diversity':'Disagreement + diversity (v1)',
          'direct_uncertainty':'Direct uncertainty'}


def save(fig, root, name):
    fig.savefig(root/(name+'.png'), dpi=180, bbox_inches='tight')
    fig.savefig(root/(name+'.pdf'), bbox_inches='tight')
    plt.close(fig)


def line(ax, frame, x, y, label, color, log=False):
    grouped=frame.groupby(x)[y].agg(['mean','std']).sort_index()
    xs=grouped.index.to_numpy(dtype=float)
    mean=grouped['mean'].to_numpy()
    sd=grouped['std'].fillna(0).to_numpy()
    ax.plot(xs,mean,'o-',color=color,label=label,linewidth=1.6,markersize=4)
    ax.fill_between(xs,mean-sd,mean+sd,color=color,alpha=.12,linewidth=0)
    ax.set_xticks(xs)
    if log:
        ax.set_xscale('log')
        ax.set_xticks(xs, labels=[str(int(v)) for v in xs])
    ax.grid(axis='y',alpha=.18)


def active(roots, output):
    df=pd.concat([pd.read_csv(p/('model_scores.csv' if (p/'model_scores.csv').exists() else 'results.csv'))
                  for p in roots],ignore_index=True)
    fig,axes=plt.subplots(2,4,figsize=(15,7),sharex=True)
    methods=[('snorkel','repaired','Repaired Snorkel'),('tfidf','Direct','Direct TF-IDF'),
             ('tfidf','Weak+Gold','Weak+Gold TF-IDF'),('tfidf','Repair+Gold','Repair+Gold TF-IDF')]
    for i,dataset in enumerate(('sms','agnews')):
        for j,(rep,method,title) in enumerate(methods):
            ax=axes[i,j]
            subset=df[(df.dataset==dataset)&(df.representation==rep)&(df.method==method)&(df.budget>0)]
            for policy,color in COLORS.items():
                line(ax,subset[subset.policy==policy],'budget','macro_f1',LABELS[policy],color)
            ax.set_title(f'{dataset.upper()} | {title}',fontsize=10)
            if j==0: ax.set_ylabel('Macro-F1')
            if i==1: ax.set_xlabel('Paid labels')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=3,frameon=False)
    fig.suptitle('A1: acquisition policies under matched annotation budgets\nMean and sample SD over 5 query seeds; one fixed split',fontsize=12)
    fig.tight_layout(rect=(0,.05,1,.93))
    save(fig,output,'A1_budget_curves')


def robustness(roots, output):
    df=pd.concat([pd.read_csv(p/'paired_changes.csv') for p in roots],ignore_index=True)
    fig,axes=plt.subplots(3,2,figsize=(11,10),sharex=True)
    for i,dataset in enumerate(('sms','agnews','imdb')):
        for j,rep in enumerate(('tfidf','minilm')):
            ax=axes[i,j]
            subset=df[df.dataset==dataset]
            for split,color,label in ((20261012,'#466a8c','Split 1'),(20261104,'#d17b27','Split 2')):
                local=subset[subset.split_seed==split]
                for _,seed_rows in local.groupby('seed'):
                    seed_rows=seed_rows.sort_values('budget')
                    ax.plot(seed_rows.budget,seed_rows[f'{rep}_delta_macro_f1'],color=color,alpha=.16,linewidth=.8)
                line(ax,local,'budget',f'{rep}_delta_macro_f1',label,color)
            ax.axhline(0,color='#333333',linestyle='--',linewidth=.8)
            ax.set_title(f'{dataset.upper()} | {rep.upper()}')
            ax.set_ylabel('Repair+Gold minus Weak+Gold')
            if i==2: ax.set_xlabel('Paid labels')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=2,frameon=False)
    fig.suptitle('A2: downstream repair gains across two grouped splits\nThin lines: individual seeds; bold lines/bands: mean and sample SD',fontsize=12)
    fig.tight_layout(rect=(0,.04,1,.94))
    save(fig,output,'A2_split_robustness')


def parameters(root, output):
    df=pd.read_csv(root/'paired_deltas.csv')
    fig,axes=plt.subplots(2,4,figsize=(15,7))
    tracks=[('sms','minilm'),('agnews','minilm'),('imdb','minilm'),('imdb','tfidf')]
    # Column names are checked against the explicitly generated A3 schema.
    field='repair_minus_weak_macro_f1'
    if field not in df:
        raise ValueError('Unrecognized A3 paired-difference field')
    for i,budget in enumerate((50,150)):
        for j,(dataset,rep) in enumerate(tracks):
            ax=axes[i,j]
            subset=df[(df.dataset==dataset)&(df.representation==rep)&(df.budget==budget)]
            line(ax,subset,'C',field,'Repair gain','#466a8c',log=True)
            ax.axhline(0,color='#333333',linestyle='--',linewidth=.8)
            ax.set_title(f'{dataset.upper()} / {rep.upper()} / B={budget}',fontsize=10)
            if j==0: ax.set_ylabel('Repair+Gold minus Weak+Gold')
            if i==1: ax.set_xlabel('Fixed C (log scale)')
    fig.suptitle('A3: classifier parameter sensitivity with cached supervision\nMean and sample SD over 3 query seeds; training weight sums to 1',fontsize=12)
    fig.tight_layout(rect=(0,0,1,.92))
    save(fig,output,'A3_parameter_sensitivity')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--active',nargs='*',type=Path,default=[])
    parser.add_argument('--robustness',nargs='*',type=Path,default=[])
    parser.add_argument('--parameters',type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args(argv)
    args.output = repo_path(args.output)
    args.active = [repo_path(p) for p in args.active]
    args.robustness = [repo_path(p) for p in args.robustness]
    if args.parameters:
        args.parameters = repo_path(args.parameters)
    args.output.mkdir(parents=True,exist_ok=True)
    if args.active: active(args.active,args.output)
    if args.robustness: robustness(args.robustness,args.output)
    if args.parameters: parameters(args.parameters,args.output)


if __name__=='__main__':
    main()
