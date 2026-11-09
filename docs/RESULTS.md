# 实验结果索引

更新于 2026-11-10。当前三项核心结果使用三个作者数据集、各两个分组划分、查询种子 1–5、预算 20／50／100／150，共 120 个配对条件。主表从 A2 最终有效汇总生成，保留各划分。

[三项核心结果主表](../reports/MAIN_RESULTS.md) · [A1–A4 当前总索引](../reports/evidence_extension_20261110/README.md) · [重跑入口](NEXT_STEPS.md)

| 当前问题 | 结果与核验 |
|---|---|
| 三策略选样是否改变方案比较 | [A1](../reports/active_extension_20261110/README.md)；原划分、SMS／AG News、五种子、四预算 |
| 两划分和五查询种子的稳健性 | [A2](../reports/robustness_extension_20261110/RESULTS.md)；846 份保存预测、120 个配对条件 |
| MiniLM 和 IMDb 的 C 敏感性 | [A3](../reports/parameter_extension_20261110/README.md)；原划分、三种子、50／150 预算、228 次拟合 |
| 同预算范围内的标签效率 | [曲线面积](../reports/label_efficiency_20261110/auc_summary.csv)、[核验](../reports/label_efficiency_20261110/verification.json) |
| 同机串行分项成本 | [计时](../reports/compute_cost_20261110/cost_components.csv)、[核验与计时范围](../reports/compute_cost_20261110/verification.json) |

A3 中，AG News／MiniLM／150 标签的 Repair+Gold−Weak+Gold 平均 macro-F1 差：C=100 时为 +0.0035, C=1,000 时为 -0.0068, C=10,000 时为 -0.0251；3/3 个种子发生跨 C 正负反转。因此 AG News 的下降结论必须限定于相应 C、预算和训练协议，不能概括为所有参数下修复都有害。

不同表存在共享输入、随机条件重叠、缓存重放和嵌套预算，数量不能加成独立实验次数；样本标准差不是独立测试集置信区间。初始规则和预训练历史成本不计入标签预算。B1–B4 暂未新增执行。MiniLM 最多读取 256 tokens；IMDb 全语料约 36.6% 超过该长度（原测试划分 36.31%；第二划分未单独重测比例）。

## 已完成的历史证据

旧报告的日期、原始范围、数值和后续计划保留；有 manifest 哈希的 Markdown 不修改。当前进展以上方入口为准。

| 历史证据 | 范围 |
|---|---|
| [Nov6 主表快照](../reports/core_results_20261106.md)、[IMDb](../reports/imdb_20261106/README.md) | 原三种子，IMDb 单划分 |
| [Snorkel 对照](../reports/snorkel_holdout_20261104/README.md)、[划分对照](../reports/split_robustness_20261104/README.md) | SMS／AG News 的原三种子范围 |
| [表示对照](../reports/representation_20261104/README.md) | SMS／AG News 原划分、148 份 LR 预测 |
| [TF-IDF C 敏感性](../reports/repair_C_sensitivity_20261102/README.md) | 222 条模型结果、72 个配对差 |
| [覆盖／权重机制消融](../reports/repair_mechanism_20261103/README.md) | SMS／AG News、192 条模型结果、48 个配对块；不是本轮 B 类扩展 |
| [两任务 v2 基线](../reports/budget_v2_cross_dataset_20261102/README.md)、[SMS 修复案例](../reports/budget_v2_sms50_20261031/SUMMARY.md) | 作者数据上的初始随机比较和案例 |
| [两策略选样先导](../reports/selection_v3_sms_pilot_20261102/README.md) | SMS、seed 1、20／50 标签；旧策略局限保留 |
| [作者数据检查](../reports/author_data_check_20261031/README.md) | 数据与论文历史数字的对齐边界 |

## 旧输入与旧设置的历史记录

以下保留 2026-10-23 的开发记录和当时的下一步安排。当前重跑入口见 [NEXT_STEPS](NEXT_STEPS.md)，新旧输入对应的结果各自解释。

<details>
<summary>展开历史基线、稳定性诊断与复现边界</summary>

整理日期：2026-10-23。本页汇总已有实验，不代表本次整理重新运行了实验。

> 2026-10-31 数据切换说明：当前准备脚本已经改用作者 Zenodo 数据文件。本页下述数值和 `reports/` 内既有报告仍来自旧版公开输入，未重新计算、未替换为作者数据结果。后续实验须使用新的输出目录，并记录新的数据哈希与划分，不能将新旧结果拼接。

> 作者数据上的新检查已单独完成：两种数据、20 条反馈、5 个种子、作者原始入口与项目入口共 20 次。AG News 修复前吻合，修复后仍未对齐作者保存的数字；SMS 有提升但缺少同设置精确参考。完整结果见 [2026-10-31 作者数据检查](../reports/author_data_check_20261031/README.md)，以下历史表格保持原样。

**截至 2026-10-23 的历史状态：RuleCleaner 的核心修复流程和第一版四方法比较已跑通；修复执行方式与分类器设置已完成独立诊断，当时尚未统一接入下一版主实验。以下为该阶段的结果记录。**

本项目研究：给定已有标注规则，同样的人工标签查询预算，用来修复规则还是直接训练分类器，哪种方式更有效？

| 方法 | 使用的数据 |
|---|---|
| Weak | 原规则生成的弱标签；零人工标签查询 |
| Direct | 已查询的正确标签 |
| Weak+Gold | 原弱标签，加同一批正确标签 |
| Repair+Gold | 用同一批正确标签修复规则后生成的弱标签，再加正确标签 |

主比较是 **Repair+Gold 与 Weak+Gold 的配对差异**，用于观察规则修复的额外价值；与 Direct 比较则回答预算如何使用。人工标签覆盖同一样本的弱标签，同一标签重复使用不重复计费。

## 1. 已完成的范围

| 内容 | 范围与状态 |
|---|---|
| 数据 | SMS：清洗后 5,501 条，预算实验 4,393 训练／1,108 测试；AG News：Business/Sci-Tech 二分类，预算实验 59,996 训练／3,800 测试 |
| 初始规则 | 作者提供的 SMS 17 条、AG News 9 条规则树 |
| 第一轮实验 | 两数据集，各有作者式反馈实验与课程预算实验；反馈量／预算 20、50、100、150，种子 1、2、3，共 48 次修复尝试 |
| 类别平衡探索 | 复用历史查询标签与弱标签缓存，对两个数据集共 74 个分类条件重新训练；另有 2 项原权重训练行为检查 |
| 稳定性诊断 | 4 个历史超时案例重放、1 对同输入计时实验、24 项训练诊断、24 个预算点的已查询标签交叉验证 |
| 验证记录 | 第一轮历史日志记录 19 项测试通过；稳定性阶段历史日志记录 39 项测试通过。不是本次打包重新运行的测试 |

作者式反馈实验先利用真实标签区分预测正确／错误的样本，再各取一半；其反馈数不能当作真实查询成本。课程预算实验先确定训练样本，再查询标签，三种有查询的方法共享同一批标签及其嵌套前缀。两个协议的结果不可混用。

协议见 [第一轮协议](../project/protocol.json)、[类别平衡探索协议](../project/balanced_diagnostic_protocol.json)、[稳定性诊断协议](../project/stability_protocol_20261020.json)。历史四组完成状态保存在 [基线状态目录](../reports/baseline/run_status/)。

## 2. 第一轮结果说明了什么

原始分类器使用总和为 1 的样本权重和固定 `C=100`。SMS 出现多数类退化：零查询 Weak 的测试 macro-F1 为 **0.463438**，垃圾短信召回率为 **0**；预算 50、100、150 时，三种有查询方法也得到相同的 macro-F1 和零垃圾短信召回率。因此，这轮 SMS 结果不能支持“修复有效／无效”的主要结论。

AG News 在原始设置下，预算 150 时平均 macro-F1 为 Direct **0.6353**、Weak+Gold **0.7542**、Repair+Gold **0.6957**。这是特定设置下的观察，不能推导成通用算法排序。

![第一轮预算实验](../reports/baseline/budget_macro_f1.png)

证据：[预算结果表](../reports/baseline/budget_summary.csv)、[预算区间面积](../reports/baseline/budget_area.csv)、[逐种子面积](../reports/baseline/budget_area_per_seed.csv)。这些是固定划分上 3 个查询种子的结果；表中的标准差不是置信区间。

48 次 MILP 求解均报告最优并通过解合法性检查，但随后只有 29 次树修复完全实现目标、15 次部分实现、4 次因树修复计时保护回退。**求解成功不等于规则完全实现目标，也不等于测试表现改善。** [修复机制表](../reports/baseline/repair_mechanisms.csv)和[诊断摘要](../reports/baseline/diagnostics_summary.json)保留了这些情况。

## 3. 类别平衡探索：可研究的线索，不是最终确认

在看到 SMS 退化后，单独固定探索协议，在每个监督来源内部进行类别平衡。混合方法仍保留人工／弱标签来源各 0.5 的权重，总权重为 1；复用原查询与修复缓存，不重新修复或新增标签查询，其他主要设置不变。

| 探索条件 | Direct macro-F1 | Weak+Gold macro-F1 | Repair+Gold macro-F1 |
|---|---:|---:|---:|
| SMS，预算 100 | 0.5395 ± 0.0207 | 0.5348 ± 0.0223 | 0.8208 ± 0.0776 |
| SMS，预算 150 | 0.6687 ± 0.0078 | 0.6131 ± 0.0465 | 0.6779 ± 0.1566 |
| AG News，预算 150 | 0.7752 ± 0.0360 | 0.8088 ± 0.0171 | 0.8044 ± 0.0159 |

这里只展示几个便于理解的条件，全部预算结果均保留于[完整探索表](../reports/balanced_exploratory/budget_summary.csv)。`±` 为 3 个查询种子的样本标准差。

![探索性类别平衡回放](../reports/balanced_exploratory/exploratory_macro_f1.png)

SMS 预算 150 的 Repair+Gold 包含 2/3 的历史超时回退，不能据此声称“更多标注有害”，也不能只挑唯一成功种子汇报。类别平衡后的零查询 Weak 参考与原始设置不同，两组曲线的基线不能混用。

这项分析是在查看原测试结果后开展的探索，使用了相同测试集，不能称为未查看测试数据的独立确认。其价值在于提出待验证的问题：训练设置是否掩盖了修复收益？原规则已经较强时，修复还有多少额外价值？[训练行为对照](../reports/balanced_exploratory/training_anchor_comparison.csv)与[完成状态](../reports/balanced_exploratory/status.json)也已保留。

## 4. 稳定性诊断：修复执行与分类器设置

这一阶段 **新增标签查询为 0，没有新增测试预测或测试分数**。使用历史反馈、训练行为和运行记录进行诊断，不能把训练召回或交叉验证分数写成最终测试成绩。

### 修复耗时

第一轮适配层的逐行计时 `sys.settrace` 有额外开销。新诊断将原树修复放在独立进程中，用外部 600 秒时限保护；原修复算法保持不变。4 个历史超时案例均完成：

| 案例（反馈量／预算 150） | 无逐行计时的树修复耗时 | 目标矩阵匹配率 |
|---|---:|---:|
| SMS budget，seed 1 | 102.40 秒 | 99.647% |
| SMS budget，seed 3 | 94.16 秒 | 99.294% |
| AG News budget，seed 2 | 163.43 秒 | 100% |
| AG News paper，seed 1 | 75.28 秒 | 100% |

SMS seed 1 的同输入对照中，保留逐行计时约 **296.69 秒**，去掉计时约 **102.40 秒**；树结构、查询输出、训练池规则矩阵和弱标签一致。这只是一次顺序配对实验，约 2.90 倍的耗时比不能外推成普遍加速比。AG News budget 仍超过旧 120 秒限制，也不能将全部历史超时都归因于逐行计时。

历史运行未保存完整目标矩阵，只有目标值和汇总；所以新旧求解目标不能证明逐元素一致。严格的“同输入”只适用于本次新冻结矩阵上的配对计时。两项 SMS 修复仍有 9／18 个反馈 LF 输出没有实现目标，它们不是分类错误条数。

证据：[修复结果](../reports/stability/repairs/results.json)、[修复完成状态](../reports/stability/repairs/status.json)、[配对比较](../reports/stability/repairs/trace_comparison.json)、[修复核查记录](../reports/stability/repair_review.json)。

### 分类器与预算内选参

24 项训练检查表明，样本权重与正则化强度共同影响多数类退化。例如 SMS seed 1／预算 150 的 Direct，在原权重与 C=100 时，已查询的 18 条垃圾短信训练召回为 0；提高 C 或采用来源内类别平衡后可以拟合这 18 条训练样本。这不证明测试泛化更好。

已实现的候选选参流程只使用当前预算前缀内的已查询标签：对 Direct 参考分类器进行最多三折文本分组交叉验证，从 C=100／1000／10000 中选择；三种有查询方法将在下一版共享选择结果。单类或无法有效分折时按预定规则回退，不额外免费查询标签；零查询 Weak 预先固定 C=1000。

24 个预算点中，22 个选择 C=100，1 个选择 C=10000，1 个因单类标签回退 C=1000。大量候选分数并列，不能将选择频数解释成 C=100 已被证明更好。共同使用 Direct 参考选参保持了规则一致，但不等于每个方法分别完成最佳调参。

证据：[24 项训练诊断](../reports/stability/classifier/training_anchors.csv)、[24 个预算点选参](../reports/stability/classifier/selected_C.csv)、[完成状态](../reports/stability/classifier/status.json)、[分类器核查记录](../reports/stability/classifier_review.json)。初次运行的前缀校验错误已修复并补充测试，[失败状态](../reports/stability/first_classifier_attempt_status.json)也保留，未覆盖为成功记录。

## 5. 复现边界与下一步

论文为 [Refining Labeling Functions with Limited Labeled Data（KDD 2025）](https://arxiv.org/abs/2505.23470)，作者代码为 [RuleCleanerKDD25](https://github.com/chenjie-li-cs/RuleCleanerKDD25)，本项目来源 commit 为 `6b4defc362bf1f15938bc704a4aaea4ff4068c82`。

本次是有限范围的核心方法复现，不是论文全部图表与分数的完整复现。使用公开 CSV 替代作者数据库，未获得原 SQL 快照；SMS 论文表格为 5,572 条，本次 UCI 下载实际 5,574 条。AG News 初始已覆盖样本准确率约 0.809961 与作者 notebook 一致，但 seed 1／反馈 20 的修复后全局准确率为本次 0.623917、作者 notebook 0.725517，尚未对齐。作者式反馈汇总见[结果表](../reports/baseline/paper_summary.csv)与[曲线](../reports/baseline/paper_global_accuracy.png)。

后续应依次完成：

1. 将外部进程超时保护、来源内类别平衡、预算内选参统一接入主实验；现有 `project/run_experiments.py` 仍保留旧设置。
2. 先完成 SMS／50 标签／seed 1 的四方法小实验，检查预算流向并输出易读摘要与规则案例；再统一重跑所有预算和种子。不能只替换四个超时点，把新旧结果拼成同一曲线。
3. 实现“规则分歧＋文本多样性”主动选样，和随机、不确定性及单一组成部分对照。先选样后查询，各方法共享同一策略的查询记录。
4. 分析覆盖率、冲突、复杂度、部分目标实现与性能的关系，同时保留不提升和失败案例。

现有 SMS／AG News 测试结果已经被查看。后续迭代应披露为开发与探索，更换种子、划分或服务器不能抹去这段历史。已有初始规则的构建成本和标签使用历史无法完全追溯，当前问题限定为给定规则资产下的增量查询效率。

## 6. 本仓库保留了哪些证据

[reports/manifest.json](../reports/manifest.json)列出每个精选文件在原目录中的相对路径、原始 SHA256、发布副本 SHA256 和变换说明。图表、摘要和状态记录用于审阅，不包含原始短信、逐样本预测、大型矩阵、模型 pickle 或完整查询账本；它不是完整可重放的历史实验归档。

修复结果 JSON 和两份历史测试日志中的本机绝对路径已转换为原实验目录下的相对路径，数值不变；这些发布副本不是原文件的逐字节复制。其内部指向未收录原始工件的路径仅表示历史来源，不能当作当前仓库必然存在的文件。

历史验证见 [19 项测试日志](../reports/baseline/historical_tests_19.log)、[39 项测试日志](../reports/stability/historical_tests_39.log)和[320 个旧文件未变化的校验摘要](../reports/stability/source_preservation_after.json)。本页引用的两份测试日志均为历史记录，不应当作本次整理重新运行的证据。

</details>
