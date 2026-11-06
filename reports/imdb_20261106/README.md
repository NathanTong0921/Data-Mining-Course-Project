# IMDb 第三任务实验

2026-11-06。完整项目框架与三项任务结果见 [实验结果索引](../../docs/RESULTS.md)。

作者发布的 50,000 条影评全部用于项目分组划分，训练池 39,998 条、测试集 10,002 条。每档标注预算运行三个查询种子，各方法共享相同已查询标签和测试集。12 次规则修复均成功完成。

以下为全测试集 macro-F1 的三种子均值。

| 标注预算 | 修复后 Snorkel | Direct · TF-IDF | Direct · MiniLM | TF-IDF 修复增益 | MiniLM 修复增益 |
|---|---:|---:|---:|---:|---:|
| 20 | 0.6125 | 0.4009 | 0.5986 | -0.0758 | -0.0350 |
| 50 | 0.6073 | 0.6168 | 0.6788 | -0.0535 | -0.0390 |
| 100 | 0.6474 | 0.7173 | 0.7069 | -0.0317 | -0.0184 |
| 150 | 0.6721 | 0.7470 | 0.7238 | -0.0192 | -0.0082 |

修复增益为 Repair+Gold 减 Weak+Gold，正负表示修复对下游分类器的作用方向。两种表示各有 12/12 次配对下降，而 Snorkel 直接分类在 12/12 次修复后提高。150 条预算时，原规则＋Gold 的 TF-IDF 分数为 0.7921，修复后为 0.7729，Direct 为 0.7470。

本轮只有一个项目划分。保留了作者 fold 信息，评估使用项目自建的按清洗文本分组划分。MiniLM 最多读取 256 个 token，36.31% 的测试影评超过该长度，结果应结合此限制解释。

| 文件 | 内容 |
|---|---|
| [summary_by_budget.csv](summary_by_budget.csv) | 各预算的均值与三种子样本标准差 |
| [paired_changes.csv](paired_changes.csv) | 12 个配对组合的详细指标 |
| [verification.json](verification.json) | 87 份预测、测试 ID、人工标签集合及文件指纹核验 |
| [token_lengths.json](token_lengths.json) | 固定 tokenizer 下的无标签文本长度审计 |
| [repository_checks.json](repository_checks.json) | 仓库回归测试记录 |

完整预测、规则和向量保留在本地 outputs 目录，数据准备与重跑方法见 [安装说明](../../docs/SETUP.md)。verification.json 中的绝对路径记录原运行来源，恢复完整原始输出后可按其哈希核验。
