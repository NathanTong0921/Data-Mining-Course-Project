# 修复标注规则，还是直接训练模型？

**Repair Labeling Rules or Train Classifiers? Text Classification under a Limited Annotation Budget**

本课程项目比较有限标注预算下的规则修复与文本分类，基于 KDD 2025 RuleCleaner，加入预算隔离、训练/测试划分、下游分类和配对分析。[原论文](https://arxiv.org/abs/2505.23470)

[三项核心实验完整结果表](reports/MAIN_RESULTS.md) · [安装与运行](docs/SETUP.md) · [各轮结果索引](docs/RESULTS.md) · [上游来源](docs/UPSTREAM.md)

## 实验范围

| 作者数据 | 清洗后样本数 | 训练/测试分组划分次数 | 预算与查询种子组合 |
|---|---:|---:|---:|
| SMS 正常/垃圾短信 | 5,499 | 2 | 24 |
| AG News 科技/商业 | 60,000 | 2 | 24 |
| IMDb 负面/正面影评 | 50,000 | 1 | 12 |

每个划分使用预算 20、50、100、150 和查询种子 1、2、3。各预算方法共享同一批人工标签及测试集。主指标为固定两类的全测试集 macro-F1。

1. 原规则与修复后规则的 Snorkel 直接分类，原规则为零查询参考。
2. 修复后 Snorkel 与同预算 Gold-only 逻辑回归，分别使用 TF-IDF 和冻结 MiniLM 表示。
3. 原规则弱标签＋Gold 与修复后弱标签＋Gold 的下游逻辑回归，固定表示、标签、C 和测试集。

结果包含 60 个配对组合、65 份 Snorkel 预测和 370 份逻辑回归预测。另有 C 敏感性、标签变化/覆盖/权重消融和选样先导实验。[全部结果与核验文件](docs/RESULTS.md)

## 主要入口

| 模块 | 功能 |
|---|---|
| project.prepare_data | 获取并校验作者发布数据 |
| project.run_budget_v2 | 标注预算、规则修复及 TF-IDF 分类 |
| project.encode_minilm | 固定模型快照的文本编码 |
| project.run_representation | 共享标签、规则与 C 的两种表示对照 |
| project.run_snorkel_holdout | 修复前后 Snorkel 的留出集预测 |
| project.summarize_extension | 单任务完整对照核验与汇总，当前用于 IMDb |

源代码在 project，作者算法在 rulecleaner_src，测试在 tests。reports 保存精选结果及核验记录，data 提交来源清单。数据本体、模型、向量和完整 outputs 由下载及实验生成，保留本地。

环境安装、固定编码器下载、SMS/AG News 和 IMDb 的完整命令见 [SETUP](docs/SETUP.md)。历史 paper/v1 入口和实验协议保留，当前预算实验使用 run_budget_v2。

## 评价范围

初始规则与预训练模型为给定资产，标签预算不包含其历史构建成本。IMDb 使用项目分组划分并保留作者 fold 信息，MiniLM 在 256 tokens 截断，36.31% 的 IMDb 测试影评超过该长度。划分共享语料，预算相互嵌套。当前报告描述所测条件中的观测，完整论文历史配置与数值尚未全部复现。
