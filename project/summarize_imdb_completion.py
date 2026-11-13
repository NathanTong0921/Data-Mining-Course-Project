"""Summarize completed, audited IMDb extensions without fitting or label access.

The aggregate checks full grids and report integrity, then computes five-seed
means and budget-curve areas. Per-run independent prediction audits remain the
source of metric validation. Historical SMS/AG reports are not modified.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
import statistics

from project.portable_paths import repo_path, repo_relative, artifact_path
from project import summarize_label_efficiency as efficiency

SEEDS = (1, 2, 3, 4, 5)
BUDGETS = (20, 50, 100, 150)
MAIN = ('random', 'disagreement_diversity', 'direct_uncertainty', 'predicted_stratified')
ORACLE = ('oracle_true_stratified', 'oracle_paper_feedback')
METHODS = ('repaired', 'Direct', 'Weak+Gold', 'Repair+Gold')
ARMS = ('original', 'old_only', 'new_only', 'full')
WEIGHTS = ('class_balanced', 'uniform_weak')
REPS = ('tfidf', 'minilm')
CS = (100, 1000, 10000)
SPLITS = (20261012, 20261104)
NAMES = {kind: f'imdb_{kind}_completion_20261110'
         for kind in ('sampling', 'mechanism', 'parameter', 'full_gold', 'cost')}
RECOVERY = 'outputs/imdb_completion_20261110/sampling_handshake_recovery'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(repo_path(path).read_bytes()).hexdigest()


def integer(value):
    return efficiency.integral(value)


def boolean(value):
    require(value in (True, False, 'True', 'False', 'true', 'false'), 'Invalid boolean')
    return value in (True, 'True', 'true')


def scored(rows):
    result = []
    for raw in rows:
        row = dict(raw)
        require(row['dataset'] == 'imdb', 'Unexpected dataset')
        for key in ('seed', 'budget', 'split_seed', 'C'):
            if key in row and row[key] not in ('', None):
                row[key] = integer(row[key])
        row['macro_f1'] = float(row['macro_f1'])
        require(math.isfinite(row['macro_f1']) and 0 <= row['macro_f1'] <= 1, 'Invalid macro-F1')
        result.append(row)
    return result


def exact_grid(rows, keys, dimensions):
    expected = set(itertools.product(*dimensions))
    actual = [tuple(row[k] for k in keys) for row in rows]
    require(len(actual) == len(expected) and set(actual) == expected,
            'Incomplete, duplicate or unexpected experiment grid')


def five_seed_means(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    require(bool(groups), 'No completed summary groups')
    result = []
    for key, group in sorted(groups.items()):
        require(sorted(row['seed'] for row in group) == list(SEEDS), 'Exactly five distinct seeds required')
        values = [row['macro_f1'] for row in group]
        result.append({**dict(zip(keys, key)), 'query_seeds': 5,
                       'macro_f1_mean': statistics.mean(values), 'macro_f1_sd': statistics.stdev(values)})
    return result


def sampling_tables(rows):
    rows = scored(rows)
    exact_grid(rows, ('policy', 'seed', 'budget', 'method'), (MAIN + ORACLE, SEEDS, BUDGETS, METHODS))
    for row in rows:
        require(row['split_seed'] == 20261012, 'Unexpected sampling split')
        require(row['representation'] == ('snorkel' if row['method'] == 'repaired' else 'tfidf'),
                'Unexpected sampling representation')
        main = row['policy'] in MAIN
        require(boolean(row['fair_query_budget']) == main, 'Oracle/main budget regimes mixed')
        require(integer(row['selected_feedback_count']) == row['budget'], 'Wrong feedback count')
        count = integer(row['truth_inspected_count'])
        require(count == row['budget'] if main else count > row['budget'], 'Wrong inspected-label count')
    for policy in ORACLE:
        require(len({integer(r['truth_inspected_count']) for r in rows if r['policy'] == policy}) == 1,
                'Oracle must record its full fixed training-pool inspection cost')
    means = five_seed_means(rows, ('policy', 'budget', 'method'))
    main_rows = [{**row, 'study': 'IMDb_sampling_completion'} for row in rows if row['policy'] in MAIN]
    curves = efficiency.curve_areas(main_rows)
    pairs = efficiency.paired_areas(curves)
    require(len(curves) == 80 and len(pairs) == 20, 'Incomplete main-policy AUC grid')
    summary = efficiency.summarize(curves,
        ('study', 'dataset', 'split_seed', 'policy', 'representation', 'method'), ['normalized_auc'])
    paired_summary = efficiency.summarize(pairs,
        ('study', 'dataset', 'split_seed', 'policy', 'representation'),
        ['repair_minus_weak_gold', 'repair_minus_direct', 'weak_gold_minus_direct', 'snorkel_repaired_minus_direct'])
    effects = efficiency.policy_differences(curves, ['normalized_auc'],
        ('study', 'dataset', 'split_seed', 'seed', 'representation', 'method'))
    effect_summary = efficiency.summarize(effects,
        ('study', 'dataset', 'split_seed', 'policy', 'representation', 'method'), ['normalized_auc_minus_random'])
    interactions = efficiency.policy_differences(pairs,
        ['repair_minus_weak_gold', 'repair_minus_direct', 'snorkel_repaired_minus_direct'],
        ('study', 'dataset', 'split_seed', 'seed', 'representation'))
    interaction_summary = efficiency.summarize(interactions,
        ('study', 'dataset', 'split_seed', 'policy', 'representation'),
        ['repair_minus_weak_gold_minus_random', 'repair_minus_direct_minus_random',
         'snorkel_repaired_minus_direct_minus_random'])
    require(all(row['n_seeds'] == 5 for group in (summary, paired_summary, effect_summary, interaction_summary)
                for row in group), 'Incomplete AUC seeds')
    for row in means:
        main = row['policy'] in MAIN
        count = {integer(r['truth_inspected_count']) for r in rows
                 if r['policy'] == row['policy'] and r['budget'] == row['budget']}
        require(len(count) == 1, 'Inspection cost varies within summary group')
        row.update(comparison_regime='budget_matched' if main else 'oracle_diagnostic',
                   fair_query_budget=main, truth_inspected_count=count.pop())
    tables = {'sampling_main_five_seed_means.csv': [r for r in means if r['policy'] in MAIN],
              'sampling_oracle_five_seed_means.csv': [r for r in means if r['policy'] in ORACLE],
              'auc_per_seed.csv': curves,
              'auc_summary.csv': summary, 'paired_auc_per_seed.csv': pairs,
              'paired_auc_summary.csv': paired_summary, 'policy_auc_effects_per_seed.csv': effects,
              'policy_auc_summary.csv': effect_summary, 'policy_interactions_per_seed.csv': interactions,
              'policy_interaction_summary.csv': interaction_summary}
    return rows, tables


def require_completed(audit, status=None):
    require(audit.get('status') == 'passed', 'Input has not passed independent verification')
    if status is not None:
        require(status.get('status') == 'completed', 'Partial/running input cannot be summarized as complete')


def repair_outcomes(model_rows, diagnostics, *, cost=False):
    """Count one selected repair attempt per condition, never per model/stage."""
    dimensions = (MAIN[:3], (1,), (50,150)) if cost else (MAIN+ORACLE, SEEDS, BUDGETS)
    normalized = []
    allowed = ('repaired', 'partial_target_realization', 'fallback_original')
    for raw in diagnostics:
        row = {**raw, 'seed':integer(raw['seed']), 'budget':integer(raw['budget']),
               'status':raw['repair_status'] if cost else raw['status']}
        require(row['status'] in allowed, 'Unknown selected repair status')
        row['fallback_reason'] = (raw.get('repair_fallback_reason') if cost else raw.get('fallback_reason')) or ''
        row['error_type'] = raw.get('repair_error_type') or ''
        if row['status'] == 'fallback_original':
            require(bool(row['fallback_reason'] or row['error_type']), 'Fallback reason must be disclosed')
        normalized.append(row)
    exact_grid(normalized, ('policy','seed','budget'), dimensions)
    selected = model_rows if cost else [r for r in model_rows if r['method']=='repaired']
    if not cost:
        exact_grid(selected, ('policy','seed','budget'), dimensions)
    indexed = {(r['policy'],r['seed'],r['budget']):r for r in normalized}
    for row in selected:
        key = (row['policy'],integer(row['seed']),integer(row['budget']))
        require(key in indexed and row['repair_status']==indexed[key]['status'],
                'Prediction/repair diagnostic status mismatch')
    counts = []
    for policy in dimensions[0]:
        group = [r for r in normalized if r['policy']==policy]
        counts.append({'policy':policy,'conditions':len(group),
                       **{status:sum(r['status']==status for r in group) for status in allowed}})
    return normalized, counts


def fallback_note(rows):
    counts = defaultdict(int)
    for row in rows:
        if row['status']=='fallback_original':
            counts[(row['policy'],row['budget'],row['fallback_reason'] or row['error_type'])] += 1
    return ('；'.join(f'{p}，预算 {b}，{reason}：{n} 个条件' for (p,b,reason),n in sorted(counts.items()))
            if counts else '没有回退原规则的条件')


def recovery_sensitivity(rows, original, recovered_cells):
    """Keep the observed run and an explicitly separate matched recovery view."""
    rows = scored(rows)
    policies = tuple(sorted({r['policy'] for r in rows}))
    require(bool(policies) and set(policies) <= set(MAIN + ORACLE), 'Unknown recovery policy')
    exact_grid(rows, ('view','policy','seed','budget','method'),
               (('as_executed','recovery_sensitivity'),policies,SEEDS,BUDGETS,METHODS))
    expected = {(r['policy'],r['seed'],r['budget'],r['method']):r for r in original}
    for row in rows:
        key = tuple(row[k] for k in ('policy','seed','budget','method'))
        require(key in expected, 'Recovery condition not in main sampling experiment')
        reference = expected[key]
        for field in ('split_seed','representation','selected_feedback_count','truth_inspected_count'):
            require(str(row[field]) == str(reference[field]), 'Recovery changed comparison regime')
        require(boolean(row['fair_query_budget']) == boolean(reference['fair_query_budget']),
                'Recovery changed budget regime')
        allowed = (row['view']=='recovery_sensitivity' and key[:3] in recovered_cells
                   and row['method'] in ('repaired','Repair+Gold'))
        if not allowed:
            require(abs(row['macro_f1']-reference['macro_f1']) < 1e-12,
                    'Recovery changed an unaffected or as-executed score')
    means = five_seed_means(rows, ('view','policy','budget','method'))
    auc_rows = []
    for view in ('as_executed','recovery_sensitivity'):
        main_rows = [{**row,'study':view} for row in rows
                     if row['view']==view and row['policy'] in MAIN]
        if main_rows:
            auc_rows.extend(efficiency.curve_areas(main_rows))
    auc_means = (efficiency.summarize(auc_rows,
        ('study','dataset','split_seed','policy','representation','method'), ['normalized_auc'])
        if auc_rows else [])
    return {'recovery_sensitivity_per_seed.csv':rows,
            'recovery_sensitivity_five_seed_means.csv':means,
            'recovery_sensitivity_auc_per_seed.csv':auc_rows,
            'recovery_sensitivity_auc_summary.csv':auc_means}


class Inputs:
    def __init__(self):
        self.hashes = {}

    def record(self, path, expected=None):
        path = repo_path(path, must_exist=True)
        key, digest = repo_relative(path), sha(path)
        require(expected is None or digest == expected, 'Changed verified input: ' + key)
        require(key not in self.hashes or self.hashes[key] == digest, 'Input changed while reading')
        self.hashes[key] = digest
        return path

    def read(self, path):
        return json.loads(self.record(path).read_text(encoding='utf-8-sig'))

    def rows(self, path):
        with self.record(path).open(encoding='utf-8-sig', newline='') as handle:
            return list(csv.DictReader(handle))

    def recovery(self, sampling):
        folder = repo_path(RECOVERY)
        audit = self.read(folder / 'verification.json')
        require_completed(audit)
        require(audit.get('input_sha256_path_base')=='repository'
                and audit.get('output_sha256_path_base')=='recovery_output'
                and repo_path(audit['output_root'])==folder, 'Unexpected recovery path bases')
        for name, digest in audit['output_sha256'].items():
            self.record(artifact_path(name, folder), digest)
        require({'affected_policies_all_seed_results.csv','recovery_plan.json','recovery_index.json'}
                <= set(audit['output_sha256']), 'Recovery score table, plan or index is not sealed')
        plan = self.read(folder / 'recovery_plan.json')
        index = self.read(folder / 'recovery_index.json')
        require(index['plan_sha256']==sha(folder/'recovery_plan.json'), 'Recovery plan binding changed')
        require(index['status'] in ('completed','unresolved_handshake_io'), 'Recovery is still incomplete')
        for path, digest in plan['input_sha256'].items():
            self.record(path, digest)
        for path, digest in audit.get('input_sha256', {}).items():
            self.record(path, digest)
        require(audit['cells']==len(index['cells'])==len(plan['cells']), 'Recovery cell count mismatch')
        accepted = {(r['policy'],integer(r['seed']),integer(r['budget'])) for r in index['cells']
                    if r['accepted_attempt']}
        rows = self.rows(folder / 'affected_policies_all_seed_results.csv')
        return recovery_sensitivity(rows, sampling, accepted), index

    def sampling_sources(self, audit):
        """Carry the sampling audit's exact input seals into the final report."""
        require_completed(audit)
        fingerprints = audit.get('input_sha256')
        require(isinstance(fingerprints, dict) and bool(fingerprints),
                'Missing sampling source input seals')
        sealed = {repo_relative(self.record(path, digest)) for path, digest in fingerprints.items()}
        sources = audit.get('sources', [])
        kinds = [source.get('kind') for source in sources]
        require(len(kinds) == 3 and set(kinds) == {'A2_random_reused', 'active', 'revision'},
                'Incomplete or duplicate sampling sources')
        for source in sources:
            path = source.get('path')
            if not path and source['kind'] == 'A2_random_reused':
                path = 'outputs/robustness_extension_20261110/imdb_20261012'
            require(bool(path), 'Missing sampling source path')
            status_path = repo_path(path) / 'status.json'
            require(repo_relative(status_path) in sealed, 'Sampling source status is not sealed')
            require_completed(source, self.read(status_path))

    def report(self, kind, filename):
        folder = repo_path('reports/' + NAMES[kind])
        audit = self.read(folder / 'verification.json')
        run = repo_path('outputs/' + NAMES[kind])
        require_completed(audit, None if kind == 'sampling' else self.read(run / 'status.json'))
        if kind == 'sampling':
            self.sampling_sources(audit)
        if kind in ('sampling', 'cost'):
            require(bool(audit.get('output_sha256')), 'Missing report output seals')
            for name, digest in audit['output_sha256'].items():
                self.record(artifact_path(name, folder), digest)
            require(filename in audit['output_sha256'], 'Requested CSV is not verified')
        else:
            raw = self.record(run / filename)
            self.record(folder / filename, sha(raw))
            if kind in ('mechanism', 'parameter'):
                self.record(run / 'verification.json', sha(folder / 'verification.json'))
            else:
                independent = self.read(folder / 'independent_verification.json')
                require_completed(independent)
                key = repo_relative(folder / filename)
                require(key in independent['input_sha256'], 'Missing full-gold report seal')
                self.record(folder / filename, independent['input_sha256'][key])
        return self.rows(folder / filename), audit


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                      '| ' + ' | '.join('---' for _ in headers) + ' |'] +
                     ['| ' + ' | '.join(str(x) for x in row) + ' |' for row in rows])


def build_readme(sampling, tables, mechanism, parameters, gold, cost, recovery):
    scores = {(r['policy'], r['budget'], r['method']): r['macro_f1_mean']
              for name in ('sampling_main_five_seed_means.csv', 'sampling_oracle_five_seed_means.csv')
              for r in tables[name]}
    def sampling_table(policies):
        return table(['选样方式', '修复后 Snorkel', 'Direct', 'Weak+Gold', 'Repair+Gold', 'R−W'],
            [[p] + [f'{scores[p,150,m]:.4f}' for m in METHODS] +
             [f'{scores[p,150,"Repair+Gold"] - scores[p,150,"Weak+Gold"]:+.4f}'] for p in policies])
    mech = {(r['weighting'],r['budget'],r['arm']):r['macro_f1_mean'] for r in mechanism}
    params = {(r['representation'],r['budget'],r['C'],r['method']):r['macro_f1_mean'] for r in parameters}
    auc = {(r['policy'],r['method']):r['normalized_auc_mean'] for r in tables['auc_summary.csv']}
    counts = {p: sorted({integer(r['truth_inspected_count']) for r in sampling if r['policy']==p}) for p in ORACLE}
    affected = {(r['policy'],r['budget']) for r in recovery['cells']}
    recovery_means = tables['recovery_sensitivity_five_seed_means.csv']
    recovery_table = table(['策略','预算','路线','原执行五均值','独立恢复五均值'],
        [[p,b,m]+[f'{next(r["macro_f1_mean"] for r in recovery_means if r["policy"]==p and r["budget"]==b and r["method"]==m and r["view"]==v):.4f}'
                   for v in ('as_executed','recovery_sensitivity')]
         for p,b in sorted(affected) for m in METHODS])
    return f'''# IMDb 补齐实验与总索引

本页由 `project/summarize_imdb_completion.py` 从完整且通过核验的报告生成；只汇总已有成绩，不训练、不查询标签、不修复规则。新增随机比较均保留五个种子的逐项成绩；本页展示五种子均值，标准差保留在 CSV。原划分为 20261012。

## 完成范围

| 实验 | 已完成范围 | 说明 |
|---|---|---|
| 采样 | 6 策略 × 5 种子 × 4 预算 × 4 路线 = 480 条成绩 | 随机路线复用已核验 A2；两类 Oracle 单独报告 |
| 监督输入和权重 | 160 个模型，40 个四组块 | 5 种子 × 4 预算 × 4 输入组 × 2 权重 |
| 固定 C 敏感性 | 360 个预算内模型 + 6 个零查询参考 | TF-IDF/MiniLM，C=100/1000/10000，全四预算、五种子 |
| 全人工标签参考 | 两划分 × 两表示 × 三个 C = 12 个模型 | 确定性参考，没有查询种子；不能伪造五次重复 |
| 标签效率 | 四个主采样策略，80 条逐种子/路线曲线 | 仅积分 20—150，不加造零预算点 |
| 串行成本 | 三策略 × 50/150 两预算，seed 1 | 72 个计时组件；不是五种子性能重复 |

这不是所有历史实验都重跑了一次。既有 SMS/AG News 报告和结果保持不变，其机制实验仍为三个查询种子；既有三数据集双划分核心实验另见[核心表](../MAIN_RESULTS.md)与本目录的 `existing_core_verification.json`。本次采样、机制、参数扩展使用原划分，不能说六策略都有双划分。

## 主采样比较：150 条真实标签

{sampling_table(MAIN)}

Direct 只用这批人工标签训练；Weak+Gold 使用原弱标签与人工标签；Repair+Gold 使用修复后弱标签与同一批人工标签。三个下游路线均为 TF-IDF 逻辑回归。修复后 Snorkel 是规则聚合系统的直接分类。四个主采样策略从每个种子相同的 20 条随机标签开始；预算增加后，各策略得到的标签集合可以不同。

[主策略全预算五均值](sampling_main_five_seed_means.csv)、[完整采样报告](../{NAMES['sampling']}/README.md)、[逐种子成绩](../{NAMES['sampling']}/model_scores.csv)均保留。每种策略内部各路线共用人工标签，不能把不同策略的 Direct F1 当成同一标签集合上的重复结果。

## 修复执行状态：按 120 个条件计数

{table(['策略','条件数','repaired','部分实现','回退原规则'],
       [[r[k] for k in ('policy','conditions','repaired','partial_target_realization','fallback_original')]
        for r in tables['sampling_repair_status_counts.csv']])}

回退说明：{fallback_note(tables['sampling_repair_outcomes.csv'])}。`partial_target_realization` 表示目标仅部分实现，`fallback_original` 表示使用原规则回退；不能把这些条件称为成功完成规则修复。超时等回退按既定协议保留，不为改善成绩重跑。五种子均值包含这些实际结果。

预测、指标和输入核验通过，与规则修复成功是不同概念。每个条件只计一次修复，不把四条分类路线重复计数。[状态计数](sampling_repair_status_counts.csv)、[逐条件状态和原因](sampling_repair_outcomes.csv)。

## Windows 握手故障的独立恢复对照

主采样表和主 AUC 保留原执行结果，其中 {len(recovery['cells'])} 个条件发生明确的 ready/go 文件权限故障。这是基础设施故障，不能当作算法修复失败的证据。固定原查询标签、规则、C 与时间限制后，在独立目录最多尝试两次；取第一个没有再次发生该握手故障的结果，不能按 F1 选择。算法超时和部分修复不因此重跑。恢复状态为 `{recovery['status']}`。

{recovery_table}

此处只在独立敏感性表中替换接受恢复的条件；其余种子、预算与 Direct/Weak+Gold 对照不变，不增加独立种子数。两视图的[逐种子记录](recovery_sensitivity_per_seed.csv)、[五种子均值](recovery_sensitivity_five_seed_means.csv)、[预算面积](recovery_sensitivity_auc_summary.csv)单独保留。原始故障、全部重试、预算和预测一致性核验保留在本地 `{RECOVERY}/`。解释受影响策略时应同时查看两视图，不能把原执行均值直接归为规则修复本身的效果。

## Oracle 诊断：150 条反馈

{sampling_table(ORACLE)}

两类策略预先查看训练真值后分层。真实类别分层查看 {counts['oracle_true_stratified'][0]} 条训练标签，原预测正误分层查看 {counts['oracle_paper_feedback'][0]} 条已覆盖训练标签；150 只是最后交给修复/训练的反馈数，不是真实信息成本。它们不进入同预算排名或标签效率 AUC，也不是数学性能上界。[Oracle 独立五均值](sampling_oracle_five_seed_means.csv)、[全部 Oracle 预算与波动](../{NAMES['sampling']}/oracle_summary.csv)。

## 监督输入/权重：150 条预算

{table(['权重','原弱标签','仅旧范围变化','仅新增监督','完整修复','完整−原弱标签'],
       [[w]+[f'{mech[w,150,a]:.4f}' for a in ARMS]+[f'{mech[w,150,"full"]-mech[w,150,"original"]:+.4f}'] for w in WEIGHTS])}

`class_balanced` 为主权重，来源内按类别平衡；`uniform_weak` 只取消弱标签内部的类别平衡。新增覆盖仍会改变原样本的权重。两种权重下的修复增量应分别解读，不能把符号变化推广为修复普遍有效/无效，也不能把混合输入组当作新规则算法。这里没有用未查询训练真值判定每条弱标签是否正确。[全部预算与解读](../{NAMES['mechanism']}/README.md)、[逐种子与权重](../{NAMES['mechanism']}/results.csv)。

## 固定 C 敏感性：150 条预算

{table(['表示','C','Direct','Weak+Gold','Repair+Gold','R−W'],
       [[rep,c]+[f'{params[rep,150,c,m]:.4f}' for m in METHODS[1:]]+
        [f'{params[rep,150,c,"Repair+Gold"]-params[rep,150,c,"Weak+Gold"]:+.4f}'] for rep in REPS for c in CS])}

三个 C 全部报告，不能按测试成绩挑出一个“最优 C”替换主实验。每个固定 C 内三条路线设置一致，MiniLM 使用已有冻结向量，没有新增编码或微调。[全预算与全部 C](../{NAMES['parameter']}/summary_by_C.csv)、[每个种子](../{NAMES['parameter']}/results.csv)。

## 全人工标签参考

{table(['划分种子','表示','C','训练标签数','macro-F1'],
       [[r['split_seed'],r['representation'],r['C'],r['training_labels_used'],f'{r["macro_f1"]:.4f}']
        for r in sorted(gold,key=lambda r:(r['split_seed'],r['representation'],r['C']))])}

该参考只训练分类器，使用该划分的全部训练标签，与低预算实验不匹配。它不能代替“用全部真值修复规则”的实验，也不是数学上界。确定性参考不计算虚构的五种子平均。[详细参考](../{NAMES['full_gold']}/README.md)。

## 20—150 预算曲线面积

{table(['主采样策略','修复后 Snorkel','Direct','Weak+Gold','Repair+Gold'],
       [[p]+[f'{auc[p,m]:.4f}' for m in METHODS] for p in MAIN])}

表中为五种子的归一化曲线面积：按真实预算间距做梯形积分，再除以 130。数值越高表示已测区间的平均表现越高，不是达到同一分数节省了多少标签。预算前缀嵌套、种子共用测试集，标准差不是独立重复的置信区间。

[逐种子面积](auc_per_seed.csv)、[均值和标准差](auc_summary.csv)、[逐种子路线配对差](paired_auc_per_seed.csv)、[配对差汇总](paired_auc_summary.csv)、[相对随机的策略变化](policy_auc_summary.csv)、[策略对修复增量的影响](policy_interaction_summary.csv)均保留。

## 运行成本与适用范围

串行成本包含 {len(cost)} 个组件：[各阶段耗时](../{NAMES['cost']}/cost_components.csv)、[共享准备成本](../{NAMES['cost']}/shared_setup.csv)、[修复完成/回退状态](../{NAMES['cost']}/repair_outcomes.csv)。选样时间累计到相应预算；当前检查点的修复、聚合和分类器训练分别报告。不能把含嵌套过程的计时重复相加，也不把此表称作端到端总成本。该测量采用同机单数值线程、seed 1，未宣称操作系统独占。MiniLM 历史编码成本另列于原 A4 报告，不重复计入本次复用向量的训练时间。

成本运行的 6 个修复条件另外计数：repaired={sum(r['repaired'] for r in tables['cost_repair_status_counts.csv'])}，部分实现={sum(r['partial_target_realization'] for r in tables['cost_repair_status_counts.csv'])}，回退={sum(r['fallback_original'] for r in tables['cost_repair_status_counts.csv'])}。原因：{fallback_note(tables['cost_repair_outcomes.csv'])}。这些状态与采样性能实验分别保留，不把 72 条组件记录当作 72 次修复。[成本修复状态](cost_repair_status_counts.csv)。

当前评价使用此前已查看过的留出结果，属于探索性课程研究。完整模型/规则/数据流水线和独立核验的范围，见各实验自己的验证记录。本汇总检查输入完整性、报告哈希、五种子网格和统计量；不会代替原报告的逐预测核验。[本次汇总清单与哈希](completion_verification.json)。
'''


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='reports/imdb_completion_20261110')
    args = parser.parse_args(argv)
    inputs = Inputs()
    sampling, sa = inputs.report('sampling', 'model_scores.csv')
    mechanism, ma = inputs.report('mechanism', 'results.csv')
    parameters, pa = inputs.report('parameter', 'results.csv')
    gold, ga = inputs.report('full_gold', 'model_scores.csv')
    costs, ca = inputs.report('cost', 'cost_components.csv')
    diagnoses, _ = inputs.report('sampling', 'selected_attempt_diagnostics.csv')
    cost_diagnoses, _ = inputs.report('cost', 'repair_outcomes.csv')
    require(sa['model_rows']==480 and ma['models']==160 and pa['models']==366
            and ga['models_checked']==12 and ca['conditions']==6 and ca['components']==72,
            'Unexpected verified experiment inventory')
    sampling, tables = sampling_tables(sampling)
    recovery_tables, recovery = inputs.recovery(sampling)
    tables.update(recovery_tables)
    repairs, repair_counts = repair_outcomes(sampling, diagnoses)
    cost_repairs, cost_counts = repair_outcomes(costs, cost_diagnoses, cost=True)
    tables.update({'sampling_repair_outcomes.csv':repairs,'sampling_repair_status_counts.csv':repair_counts,
                   'cost_repair_outcomes.csv':cost_repairs,'cost_repair_status_counts.csv':cost_counts})
    mechanism, parameters, gold = map(scored, (mechanism, parameters, gold))
    exact_grid(mechanism, ('seed','budget','weighting','arm'), (SEEDS,BUDGETS,WEIGHTS,ARMS))
    paid = [row for row in parameters if row['budget']]
    zero = [row for row in parameters if not row['budget']]
    exact_grid(paid, ('seed','budget','representation','C','method'), (SEEDS,BUDGETS,REPS,CS,METHODS[1:]))
    exact_grid(zero, ('representation','C','method'), (REPS,CS,('Weak',)))
    require(all(row.get('seed') in ('',None) for row in zero), 'Zero-query references cannot have query seeds')
    exact_grid(gold, ('split_seed','representation','C'), (SPLITS,REPS,CS))
    require(all(row['method']=='FullGold' and boolean(row['not_label_budget_matched']) for row in gold),
            'Invalid full-gold regime')
    require(len(costs)==72 and all(row['dataset']=='imdb' and integer(row['seed'])==1 for row in costs),
            'Unexpected cost inventory')
    mm = five_seed_means(mechanism, ('weighting','budget','arm'))
    pm = five_seed_means(paid, ('representation','budget','C','method'))
    tables['mechanism_five_seed_means.csv'] = mm
    tables['parameter_five_seed_means.csv'] = pm
    readme = build_readme(sampling, tables, mm, pm, gold, costs, recovery)
    output = repo_path(args.output)
    outputs = list(tables) + ['README.md', 'completion_verification.json']
    require(all(not (output/name).exists() for name in outputs), 'Preserve existing aggregate; use fresh output names')
    for path, digest in inputs.hashes.items():
        require(sha(path)==digest, 'Input changed during summarization')
    output.mkdir(parents=True, exist_ok=True)
    for filename, rows in tables.items():
        efficiency.write_csv(output/filename, rows)
    (output/'README.md').write_text(readme,encoding='utf-8')
    audit = {'status':'passed','created_utc':datetime.now(timezone.utc).isoformat(),
        'sampling_model_rows':480,'mechanism_models':160,'parameter_models':366,'full_gold_models':12,
        'cost_components':72,'main_auc_curves':80,'main_auc_pairs':20,'query_seeds':list(SEEDS),
        'budgets':list(BUDGETS),'auc_normalizer':130,'oracle_excluded_from_label_efficiency':True,
        'sampling_repair_status_counts':repair_counts,'cost_repair_status_counts':cost_counts,
        'sampling_repair_conditions':120,'cost_repair_conditions':6,
        'infrastructure_recovery_cells':len(recovery['cells']),
        'infrastructure_recovery_status':recovery['status'],
        'main_sampling_is_as_executed':True,
        'new_model_fits':0,'new_rule_repairs':0,'new_label_queries':0,'new_encodings':0,
        'scope':'Report integrity, complete grids, means and AUC; existing independent per-run audits establish prediction metrics.',
        'input_sha256':inputs.hashes,
        'source_sha256':{repo_relative(__file__):sha(__file__),
            'project/summarize_label_efficiency.py':sha(efficiency.__file__)},
        'output_sha256':{name:sha(output/name) for name in outputs if name!='completion_verification.json'}}
    (output/'completion_verification.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in audit.items() if k not in ('input_sha256','source_sha256','output_sha256')}))
    return audit


if __name__ == '__main__':
    main()
