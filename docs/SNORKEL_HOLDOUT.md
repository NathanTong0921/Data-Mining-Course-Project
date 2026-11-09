# 有限标注预算下，直接用修复后的规则分类，效果怎样？

> 当前状态（2026-11-10）：当前 A2 已集成三个数据集、两个划分、五种子的直接 Snorkel 比较，见 [A1–A4 总索引](../reports/evidence_extension_20261110/README.md)。下文是 Nov4 的原实验设计和旧接口，其三种子计数不是当前完整范围。

2026-11-04。本次实验沿用主实验，先固定比较方式，再计算新的 Snorkel 测试分数。主实验的逻辑回归测试结果已经看过。

## 三个比较

1. **把规则系统当最终分类器。** 原规则和修复后的规则分别投票，Snorkel 聚合投票，直接给测试样本分类。同一批人工标签只通过修规则影响这条路线。比较两种规则的直接输出，衡量修复的额外收益。
2. **比较预算的两种用法。** 在同一测试集、同一批已标注训练样本下，比较“修复后的规则＋Snorkel 直接分类”和“只用人工标签训练的文本逻辑回归（Direct）”。分别使用主实验的 TF-IDF 和冻结 MiniLM 版本。这个比较同时涉及输入信息和学习方法，能比较完整方案的表现。
3. **检验修复收益是否传到下游。** 用 Snorkel 修复后的分数减修复前的分数，对照主实验逻辑回归的 Repair+Gold 减 Weak+Gold。两组逻辑回归都保留同一批人工标签。本次按每个数据集、外层划分、预算、查询种子分别配对。分数差方向相同和逐条预测相同是两个问题，各自统计。

## 怎样避免测试信息进入训练

作者 SMS 和二分类 AG News 各有两个分组划分，种子为 20261012 和 20261104。主实验使用的预算为 20、50、100、150，查询种子为 1、2、3。沿用实际生效的规则，包括只实现部分目标的修复。人工标签、规则和下游分类器的预测全部复用。

每份规则只在其所属划分的完整训练投票矩阵上拟合 Snorkel，参数与主实验相同。先核对训练投票及训练弱标签与缓存是否逐项一致，再把规则和训练得到的标签模型应用到同一留出集。测试标签只用于保存预测后的统一评分。每个数据集和划分只拟合一个原规则基线，12 个修复模型各对应一个预算和种子；合计 52 份 Snorkel 预测。

## 如何读分数

主比较使用两类的 macro-F1，沿用主实验定义。某条短信真实属于的类别如果没有被预测出来，就构成该类的漏判，弃权也包括在内。另列全测试集的正确比例（含弃权在分母中）、覆盖率和只在已覆盖样本上的正确比例。覆盖率提高时，已覆盖样本的构成会改变。另记录新覆盖样本打对了多少、原覆盖样本有多少标签变好或变差。在 Snorkel 有输出的同一批测试 ID 上再比较它与逻辑回归逐条预测的一致率。

修复增益为同划分、同种子上“修复后减修复前”。绝对值不超过 1e−12 记为平。按预算报告三个种子的增益均值并分列种子方向；两个划分共享语料，两个文本表示也共享同一份 Snorkel 输出。预算计算给定初始规则及可用文本表示后需要查询的标签数。

## 本次结果与重跑

[中文结果与曲线](../reports/snorkel_holdout_20261104/README.md) 同时给出两种独立可用的预测方案和修复增益同向率。以下从课程仓库根目录运行。输入为四个完整主实验目录（包括生效的规则树）和两套已保存的分类器预测。准备这些输入见 [两次划分的说明](SPLIT_ROBUSTNESS.md)。将 `NEW` 换成未使用过的目录名。

```powershell
$py = 'E:\data mining\RuleCleanerKDD25\.venv\Scripts\python.exe'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$out = 'outputs/snorkel_holdout_NEW'
$report = 'reports/snorkel_holdout_NEW'
foreach ($d in 'sms','agnews') {
    & $py -X utf8 -m project.run_snorkel_holdout --source "outputs/${d}_budget_v2_random_s123_20261102" --data "data/$d.csv" --output "$out/original/$d"
    if ($LASTEXITCODE -ne 0) { throw "Original split prediction failed for $d" }
    & $py -X utf8 -m project.run_snorkel_holdout --source "outputs/${d}_split_20261104" --data "data/$d.csv" --output "$out/new/$d"
    if ($LASTEXITCODE -ne 0) { throw "Second split prediction failed for $d" }
}
& $py -X utf8 -m project.summarize_snorkel_holdout --runs "$out/original/sms" "$out/original/agnews" "$out/new/sms" "$out/new/agnews" --original-lr outputs/representation_20261104 --new-lr outputs/split_representation_20261104 --output $report
if ($LASTEXITCODE -ne 0) { throw 'Scoring failed' }
& $py -X utf8 -m project.plot_snorkel_holdout --input "$report/summary_by_budget.csv" --output "$report/direct_policy.png"
```
