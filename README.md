# 修复标注规则，还是直接训练模型？

**Repair Labeling Rules or Train Classifiers? Text Classification under a Limited Annotation Budget**

本课程项目基于 [KDD 2025 RuleCleaner](https://arxiv.org/abs/2505.23470)，比较同一批人工标签用于修复规则或直接训练文本分类器，并检查规则修复是否改善下游分类。

[三项核心实验结果表](reports/MAIN_RESULTS.md) · [A1–A4 当前证据](reports/evidence_extension_20261110/README.md) · [安装](docs/SETUP.md) · [重跑](docs/NEXT_STEPS.md) · [来源](docs/UPSTREAM.md)

## 已验证的实验范围

| 比较 | 范围 |
|---|---|
| A1 主动选样 | SMS／AG News；随机、分歧＋多样性、Direct 不确定性；原划分、五种子、四预算 |
| A2 三项核心实验 | SMS／AG News／IMDb；各两个分组划分、五种子、20／50／100／150 预算；120 个配对条件 |
| A2 后续机制消融 | AG News／IMDb；100 条人工标签、两划分、五种子、两种文本表示。[本机实验与重跑命令](reports/downstream_repair_ablation_20261116/README.md) |
| 修复标签质量与权重 | AG News／IMDb 的标签纠错与引错、下游权重实验，以及 SMS／AG News 的主动选样日志分析。[结果、图表与复现步骤](reports/repair_followup/README.md) |
| 规则投票与聚合器交叉实验 | AG News／IMDb 在相同 100 条标签下交叉组合原投票、修复投票与两种 Snorkel 拟合，并用多数票作对照。[六组结果与复现步骤](reports/vote_cross/README.md) |
| A3 C 敏感性 | 三任务 MiniLM＋IMDb TF-IDF；原划分、三种子、50／150 预算、三个 C；228 次拟合 |
| A4 效率和成本 | 已测预算范围的归一化曲线面积；另做同机串行、seed 1、50／150 预算的分项成本测量 |

三项核心实验分别比较：修复前后 Snorkel；修复后 Snorkel 与同标签 Direct；下游 Weak+Gold 与 Repair+Gold。各条件内共用查询标签和测试集。主指标为全测试集、固定两类的 macro-F1。数据使用完整清洗后的作者语料：SMS 5,499、AG News 60,000、IMDb 50,000 条。

## 代码入口

| 模块 | 用途 |
|---|---|
| `project.prepare_data`、`project.run_budget_v2` | 作者数据准备和基础预算流程 |
| `project.encode_minilm` | 固定模型快照的冻结文本编码 |
| `project.run_active_extension`、`project.summarize_active_extension` | A1 三策略预算曲线及独立汇总 |
| `project.run_robustness_extension`、`project.summarize_robustness_extension` | A2 两划分、五种子及有效结果汇总 |
| `project.run_parameter_extension`、`project.verify_parameter_extension` | A3 缓存重放、固定 C 比较及独立核验 |
| `project.summarize_label_efficiency` | A4 预算曲线面积和配对差 |
| `project.run_cost_benchmarks`、`project.summarize_compute_cost` | A4 串行计时调度与分项核验 |

适配代码在 `project/`，作者算法在 `rulecleaner_src/`，测试在 `tests/`。`reports/` 保存精选证据，`data/` 提交来源清单；数据本体、模型、向量、完整账本和预测保留在本地。扩展实验需要对应完整缓存，刚克隆仓库请先按 SETUP 准备环境和基础输入。

## 评价边界

初始规则和预训练模型作为给定资产，其历史成本不计入标签预算。两个划分共享语料，预算嵌套，已有测试结果的开发历史；不把这些条件视为独立显著性重复。AG News 的修复收益受 C 和预算影响，具体条件见 A3。MiniLM 最多读取 256 tokens；IMDb 全语料约 36.6% 超过该长度（原测试划分 36.31%；第二划分未单独重测比例）。 11 月 10 日完成 A1–A4，随后在 100 标签预算下开展了下游机制消融、标签正确性审计和弱标签总权重实验。
