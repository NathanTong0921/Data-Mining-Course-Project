"""Audit and combine the frozen six-policy IMDb sampling comparison.

No fitting, rule repair or selection occurs here. Random controls are reused
from A2, while active and revised sampling keep their original sealed outputs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from project.portable_paths import project_paths, verify_source_fingerprints
from project.summarize_sampling_revision import (
    RunAudit, aggregate, paired_table, score, require, read, sha, value_sha,
    normalize_row, METRICS, METHODS, ORACLE,
)
from project.verify_robustness_extension import verify as verify_a2

ROOT = Path(__file__).resolve().parents[1]
MAIN = ('random', 'disagreement_diversity', 'direct_uncertainty', 'predicted_stratified')
SEEDS = (1, 2, 3, 4, 5)
BUDGETS = (20, 50, 100, 150)


def complete_grid(rows):
    expected = {(p, s, b, m) for p in MAIN + ORACLE for s in SEEDS for b in BUDGETS for m in METHODS}
    actual = {(r['policy'], r['seed'], r['budget'], r['method']) for r in rows}
    require(actual == expected and len(rows) == len(expected), 'Incomplete or duplicate six-policy grid')


def report_text(summary, diagnoses, warning_count):
    labels = {'random': '随机', 'disagreement_diversity': '分歧＋多样性',
              'direct_uncertainty': '不确定性', 'predicted_stratified': '原预测类别分层',
              'oracle_true_stratified': 'Oracle 真实类别分层', 'oracle_paper_feedback': 'Oracle 原预测正误各半'}
    lines = ['# IMDb 采样实验补齐', '',
             '完成原分组划分（20261012）上六种策略、5 个查询种子、20／50／100／150 条反馈的比较。'
             '四个正式策略共 80 个条件；两个 Oracle 对照共 40 个条件；每个条件保存四条路线预测，共 480 条模型记录。', '',
             '新增主动选样 40 个条件、新增分层与 Oracle 60 个条件；随机 20 个条件复用已核验 A2 原划分结果，'
             '不算新独立重复。原规则 Snorkel 和零查询 Weak LR 两条参考单独保留。', '',
             '正式策略从同一批随机 20 条标签开始，每批 10 条。每个策略内部 Direct、Weak+Gold、Repair+Gold '
             '及修复后 Snorkel 使用同一批反馈；三条 LR 路线使用同一个仅由已查询标签选出的 C。'
             '所有 LR 均使用词级 1–2 gram TF-IDF。', '',
             'Oracle 先检查全部训练真实标签或全部原规则已覆盖文本的真实标签。横轴是选出的反馈数，'
             '实际检查标签数另列，不能放进等查询预算排名，也不是性能上界。原预测正误各半不是“随机25条后补25条错误”。', '',
             '## 150 条反馈：五个种子均值', '',
             '每种策略内部共享标签，不同策略选择的标签可以不同，因此 Direct 的 F1 可以不同。'
             '以下 F1 均指完整固定测试集的宏平均 F1，Snorkel 弃权也计入漏判。', '']
    for regime, heading in [('budget_matched', '正式等预算比较'), ('oracle_diagnostic', 'Oracle 单独对照')]:
        lines += ['### ' + heading, '',
                  '| 选样 | 实际检查标签数 | 修复后 Snorkel | Direct LR | Weak+Gold | Repair+Gold | R−W |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for _, row in summary.loc[(summary.budget == 150) & (summary.comparison_regime == regime)].iterrows():
            lines.append(f"| {labels[row.policy]} | {int(row.truth_inspected_count)} | {row.snorkel_repaired_mean:.4f} | "
                         f"{row.direct_mean:.4f} | {row.weak_gold_mean:.4f} | {row.repair_gold_mean:.4f} | "
                         f"{row.repair_gold_minus_weak_gold_mean:+.4f} |")
        lines.append('')
    counts = diagnoses.status.value_counts().to_dict()
    lines += ['## 运行与审计', '',
              '所选条件的修复状态：' + '；'.join(f'{key}：{value}' for key, value in sorted(counts.items())) + '。'
              '超时、部分修复及回退原规则都保留，不按测试效果重跑；暂停留下的未封存 attempt 不算额外种子。', '',
              f'360 条已付费 LR 路线中，保存记录含收敛警告的模型数为 {warning_count}。'
              '使用源文件与数据哈希、完成封存、查询顺序和成本、共同冷启动、预测 ID 与四项独立重算指标核验。', '',
              '- [逐种子模型分数](model_scores.csv)、[逐种子配对差](paired_changes.csv)、[零查询参考](zero_query_references.csv)。',
              '- [正式五种子均值](main_summary_means.csv)、[Oracle 五种子均值](oracle_summary_means.csv)。',
              '- [正式均值与样本标准差](main_summary.csv)、[Oracle 均值与样本标准差](oracle_summary.csv)。',
              '- [修复状态计数](repair_status_counts.csv)、[实际采用的 attempt 诊断](selected_attempt_diagnostics.csv)、'
              '[分类器警告](classifier_warning_audit.csv)、[核验记录](verification.json)。', '',
              '这是在已查看过的测试划分上的开发性扩展；五个种子共享测试集，样本标准差不是独立测试集置信区间。'
              '它说明当前规则、表示与分类器下选样是否改变方法差值，不直接证明规则修改的因果机制或普遍优劣。', '']
    return '\n'.join(lines)


def summarize(random, active, revision, output):
    paths = project_paths(ROOT)
    random, active, revision = [paths.resolve(p, must_exist=True) for p in (random, active, revision)]
    output = paths.resolve(output)
    require(not output.exists(), 'Use a fresh report directory')
    fingerprints, records, provenance, cold, baselines = {}, [], [], {}, {}
    repair_diagnostics, fit_warnings = [], []
    truth_file = paths.resolve('data/imdb.csv', must_exist=True)
    truth = pd.read_csv(truth_file, usecols=['id', 'label'], dtype={'id': str}).set_index('id')
    require(truth.index.is_unique, 'Repeated data IDs')

    def record(path, expected=None):
        key, digest = paths.serialize(path), sha(path)
        require(expected is None or expected == digest, 'Artifact hash mismatch: ' + key)
        require(key not in fingerprints or fingerprints[key] == digest, 'Artifact changed: ' + key)
        fingerprints[key] = digest
        return key

    def load(path):
        record(path)
        return read(path)

    record(truth_file)
    canonical_split = load(random / 'split.json')
    test_ids, train_ids = canonical_split['test_ids'], canonical_split['train_ids']
    positions = {sid: p for p, sid in enumerate(train_ids)}
    test_truth = truth.loc[test_ids, 'label'].to_numpy()

    def append(row, predpath, selected, origin):
        row = dict(row)
        if row.get('historical_prediction_file'):
            row['historical_prediction_file'] = paths.serialize(row['historical_prediction_file'])
        predpath = paths.resolve(predpath, must_exist=True)
        key = record(predpath, row['prediction_sha256'])
        prediction = pd.read_csv(predpath, dtype={'id': str})
        require(prediction.id.tolist() == test_ids, 'Test order differs')
        measured = score(test_truth, prediction.prediction.to_numpy())
        for metric in METRICS:
            field = 'global_accuracy' if metric == 'accuracy' and 'accuracy' not in row else metric
            if field in row:
                require(abs(measured[metric] - float(row[field])) < 1e-12, 'Saved metric differs: ' + metric)
        if not row['budget']:
            method = row['method']
            values = prediction.prediction.tolist()
            if method in baselines:
                require(baselines[method]['values'] == values, 'Zero-query baseline predictions differ')
            else:
                baselines[method] = {'values': values, 'row': {**row, **measured, 'prediction_file': key}}
            return
        require(len(selected) == row['budget'] and len(set(selected)) == row['budget'], 'Bad feedback count')
        require(row['paid_ids_sha256'] == value_sha(selected), 'Paid IDs differ')
        if row['method'] == 'repaired':
            repair_path = predpath.parent / 'repair.json'
            diagnosis = load(repair_path)
            diagnosis = diagnosis.get('repair', diagnosis)
            require(diagnosis['status'] == row['repair_status'], 'Repair status differs from selected attempt')
            fields = ('status', 'rule_count', 'nodes_before_total', 'nodes_after_total', 'target_match_rate',
                      'target_mismatch_count', 'requested_flip_realization_rate', 'actual_output_flips',
                      'requested_output_flips', 'repair_seconds', 'tree_seconds', 'total_seconds',
                      'fallback_reason', 'error', 'repair_error_type')
            repair_diagnostics.append({k: row[k] for k in ('dataset', 'split_seed', 'policy', 'seed', 'budget')} |
                                      {k: diagnosis.get(k) for k in fields} |
                                      {'selected_attempt': paths.serialize(predpath.parent),
                                       'repair_record': paths.serialize(repair_path),
                                       'repair_record_sha256': sha(repair_path),
                                       'solver_status': diagnosis.get('solver', {}).get('status')})
        else:
            warnings = row.get('convergence_warnings')
            if origin == random:
                detail = load(predpath.parent / f"tfidf_{row['method'].replace('+', '_')}_training.json")
                warnings = detail['convergence_warnings']
            require(isinstance(warnings, list), 'Missing classifier warning record')
            fit_warnings.append({k: row[k] for k in ('policy', 'seed', 'budget', 'method')} |
                                {'warning_count': len(warnings), 'warnings': json.dumps(warnings, ensure_ascii=False)})
        if row['policy'] in MAIN:
            require(cold.setdefault(row['seed'], selected[:20]) == selected[:20], 'Main cold starts differ')
            normalized = {**row, 'fair_query_budget': True, 'selected_feedback_count': row['budget'],
                          'truth_inspected_count': row['budget'], 'comparison_regime': 'budget_matched'}
            require(row['query_count'] == row['budget'], 'Main budget mismatch')
        else:
            normalized = normalize_row(row, legacy=False)
        records.append({**normalized, **measured, 'source_run': paths.serialize(origin),
                        'prediction_file': key, 'provenance': 'A2_random_reused' if origin == random else 'IMDb_sampling_run'})

    # A2 independently checks all source/input/checkpoint hashes, ordered paid
    # prefixes, source/class weights, per-row predictions and summary metrics.
    a2_check = verify_a2(random)
    provenance.append({'kind': 'A2_random_reused', **a2_check})
    a2_config = load(random / 'config.json')
    for name in ('input_fingerprints.json', 'predictions_manifest.json', 'status.json', 'results.json'):
        record(random / name)
    require(a2_config['dataset'] == 'imdb' and a2_config['split_seed'] == 20261012, 'Wrong A2 dataset/split')
    for row in load(random / 'results.json'):
        if row['representation'] == 'minilm':
            continue
        selected = []
        if row['budget']:
            cell = random / f"seed_{row['seed']}/budget_{row['budget']}"
            paid = load(cell / 'paid_prefix.json')['entries']
            selected = [r['id'] for r in paid]
        append(row, row['prediction_file'], selected, random)

    for kind, run in (('active', active), ('revision', revision)):
        config, split, status = [load(run / n) for n in ('config.json', 'split.json', 'status.json')]
        require(status['status'] == 'completed', 'Incomplete ' + kind + ' source')
        require(all(split[key] == canonical_split[key] for key in ('split_seed', 'train_ids', 'test_ids')),
                'Source split differs')
        require(load(run / 'verification.json')['status'] == 'passed', 'Source audit not passed')
        require(config['identity']['dataset'] == 'imdb' and config['identity']['data_sha256'] == sha(truth_file), 'Wrong data')
        sources = verify_source_fingerprints(config['identity']['source_sha256'], root=ROOT)
        for name in sources:
            record(paths.resolve(name))
        audit = RunAudit(paths, run, kind == 'active', split, truth, 'imdb', fingerprints)
        if kind == 'active':
            for policy in ('disagreement_diversity', 'direct_uncertainty'):
                for seed in SEEDS:
                    ledger = audit.ledger(policy, seed)
                    require(len(ledger) == 150, 'Incomplete active ledger')
                    acquired = []
                    folder = run / f'policy_{policy}/seed_{seed}/acquisition'
                    for decision_path in sorted(folder.glob('batch_*.json')):
                        decision = load(decision_path)
                        receipt = load(decision_path.with_name(decision_path.name.replace('batch_', 'receipt_')))
                        require(decision['saved_before_query'] and decision['paid_ids_before'] == acquired,
                                'Active selection/payment boundary differs')
                        require(receipt['decision_sha256'] == sha(decision_path)
                                and receipt['selected_ids'] == decision['selected_ids']
                                and receipt['diagnostic_after_payment'], 'Active receipt differs')
                        require(decision['selected_positions'] == [positions[sid] for sid in decision['selected_ids']],
                                'Active selection positions differ')
                        acquired += decision['selected_ids']
                    require(acquired == [entry['id'] for entry in ledger], 'Active decisions/ledger order differs')
        original_cache = np.load(random / 'baseline/train_baseline_labels.npz', allow_pickle=False)
        try:
            require(original_cache['ids'].tolist() == train_ids and np.array_equal(original_cache['weak_labels'], audit.original),
                    'Original weak-label arrays differ across routes')
        finally:
            original_cache.close()
        all_rows = load(run / 'results.json')
        for row in all_rows:
            if not row['budget']:
                sealed, files = audit.seal(run / 'baseline')
                baseline_rows = {r['method']: r for r in sealed['rows']}
                require(row['method'] in baseline_rows, 'Baseline not sealed')
                audit.prediction(row, baseline_rows[row['method']], files)
                append(row, audit.pred_path(row), [], run)
                continue
            policy, seed, budget = row['policy'], row['seed'], row['budget']
            if kind == 'revision':
                sealed_rows, files, selected = audit.cell(row)
                audit.prediction(row, sealed_rows[row['method']], files)
            else:
                require(policy in ('disagreement_diversity', 'direct_uncertainty'), 'Unexpected active policy')
                ledger = audit.ledger(policy, seed)
                selected = [entry['id'] for entry in ledger[:budget]]
                folder = run / f'policy_{policy}/seed_{seed}/budget_{budget}'
                sealed, files = audit.seal(folder)
                require(sealed['paid_ids_sha256'] == value_sha(selected), 'Active seal prefix differs')
                sealed_rows = {r['method']: r for r in sealed['rows']}
                require(set(sealed_rows) == set(METHODS), 'Active cell incomplete')
                audit.prediction(row, sealed_rows[row['method']], files)
                attempt = audit.pred_path(row).parent
                require(all(paths.serialize(attempt / name) in files for name in ('paid_prefix.json', 'C_selection.json')),
                        'Active feedback/C selection is not sealed')
                paid, cv = load(attempt / 'paid_prefix.json'), load(attempt / 'C_selection.json')
                require([r['id'] for r in paid] == selected and cv['paid_ids'] == selected and cv['paid_count'] == budget,
                        'Active feedback/C prefix differs')
                require(cv['new_label_queries'] == 0 and cv['candidate_C'] == [100, 1000, 10000], 'Invalid active C selection')
                require(all(r['position'] == positions[r['id']] and r['label'] == truth.loc[r['id'], 'label'] for r in paid),
                        'Active paid labels/positions differ')
                if row['method'] != 'repaired':
                    require(row['C'] == cv['selected_C'], 'Active C differs between routes')
            append(row, audit.pred_path(row), selected, run)
        provenance.append({'kind': kind, 'path': paths.serialize(run), 'status': 'passed',
                           'audited_cells': len(audit.cells) if kind == 'revision' else 40})

    complete_grid(records)
    require(set(baselines) == {'original', 'Weak'}, 'Missing zero-query references')
    pairs = paired_table(records)
    summary = aggregate(pairs)
    require((summary.query_seeds == 5).all(), 'Five seeds required for every displayed mean')
    paths.verify_fingerprints(fingerprints)
    output.mkdir(parents=True)
    pd.DataFrame(records).to_csv(output / 'model_scores.csv', index=False)
    pd.DataFrame([value['row'] for value in baselines.values()]).to_csv(output / 'zero_query_references.csv', index=False)
    pairs.to_csv(output / 'paired_changes.csv', index=False)
    diagnoses = pd.DataFrame(repair_diagnostics)
    require(len(diagnoses) == 120, 'Repair diagnostic grid differs')
    diagnoses.to_csv(output / 'selected_attempt_diagnostics.csv', index=False)
    diagnoses.groupby(['policy', 'status'], dropna=False).size().rename('cells').reset_index().to_csv(
        output / 'repair_status_counts.csv', index=False)
    pd.DataFrame(fit_warnings).to_csv(output / 'classifier_warning_audit.csv', index=False)
    for name, regime in (('main_summary', 'budget_matched'), ('oracle_summary', 'oracle_diagnostic')):
        table = summary.loc[summary.comparison_regime == regime]
        table.to_csv(output / (name + '.csv'), index=False)
        columns = ['policy', 'budget', 'query_seeds', 'truth_inspected_count'] + [c for c in table if c.endswith('_mean')]
        table[columns].to_csv(output / (name + '_means.csv'), index=False)
    warning_count = sum(r['warning_count'] > 0 for r in fit_warnings)
    (output / 'README.md').write_text(report_text(summary, diagnoses, warning_count), encoding='utf-8')
    verification = {'status': 'passed', 'dataset': 'imdb', 'split_seed': 20261012, 'model_rows': len(records),
                    'paired_cells': len(pairs), 'main_cells': int((pairs.comparison_regime == 'budget_matched').sum()),
                    'oracle_cells': int((pairs.comparison_regime == 'oracle_diagnostic').sum()),
                    'zero_query_rows': len(baselines), 'seeds': list(SEEDS), 'budgets': list(BUDGETS),
                    'input_sha256': fingerprints, 'sources': provenance, 'shared_main_cold_start': True,
                    'metrics_recomputed_from_predictions': True, 'oracle_excluded_from_budget_comparison': True,
                    'classifier_models_with_convergence_warnings': warning_count,
                    'repair_diagnostic_cells': len(repair_diagnostics),
                    'limits': 'Previously inspected holdout; five query seeds share one grouped split. Random predictions are reused, not new repeats.',
                    'source_sha256': sha(__file__),
                    'output_sha256': {p.name: sha(p) for p in output.iterdir() if p.is_file()}}
    (output / 'verification.json').write_text(json.dumps(verification, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: verification[k] for k in ('status', 'model_rows', 'paired_cells', 'main_cells', 'oracle_cells')}))
    return verification


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--random', default='outputs/robustness_extension_20261110/imdb_20261012')
    parser.add_argument('--active', default='outputs/imdb_completion_20261110/active')
    parser.add_argument('--revision', default='outputs/imdb_completion_20261110/sampling')
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    return summarize(args.random, args.active, args.revision, args.output)


if __name__ == '__main__':
    main()
