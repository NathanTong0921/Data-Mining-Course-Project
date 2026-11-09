# A3：MiniLM 与 IMDb 的分类器参数敏感性

2026-11-10。固定已查询标签、原规则及修复后的弱标签、文本表示、训练权重和测试集，只重训逻辑回归。原划分 seed=20261012，预算 50 / 150，查询种子 1 / 2 / 3。MiniLM 覆盖 SMS、AG News 和 IMDb，另为 IMDb 补 TF-IDF。

## 实验范围与控制

- C 固定为 100、1,000、10,000；每个 C 下 Direct、Weak+Gold、Repair+Gold 使用同一参数和已付标签。另有零查询 Weak 参考。
- 共 216 个有查询分类器和 12 个零查询分类器，合计 228 次拟合；72 个配对行、24 个逐预算/C 汇总、24 个跨 C 稳定性行。
- 不重新查询标签、修复规则、拟合 Snorkel 或编码 MiniLM。训练权重总和保持 1，混合监督中 Gold 与弱标签各占 0.5，来源内部类平衡。
- 所有预测保存后才读取本轮测试标签评分。历史测试结果已经被查看；本实验是敏感性分析，不是全新确认集，也没有按测试成绩选择最佳 C。

## 修复的额外下游收益

下表是 Repair+Gold − Weak+Gold 的 macro-F1 平均差，三个查询种子；正数表示修复有利。完整逐种子差值和标准差见 CSV。

| 数据集 | 表示 | 预算 | C=100 | C=1,000 | C=10,000 |
|---|---|---:|---:|---:|---:|
| sms | minilm | 50 | +0.0588 | +0.1245 | +0.2008 |
| sms | minilm | 150 | +0.0457 | +0.0701 | +0.1154 |
| agnews | minilm | 50 | -0.0193 | -0.0511 | -0.0922 |
| agnews | minilm | 150 | +0.0035 | -0.0068 | -0.0251 |
| imdb | minilm | 50 | -0.0390 | -0.0546 | -0.0864 |
| imdb | minilm | 150 | -0.0082 | -0.0177 | -0.0304 |
| imdb | tfidf | 50 | -0.0535 | -0.0727 | -0.1062 |
| imdb | tfidf | 150 | -0.0192 | -0.0259 | -0.0348 |

在本范围内，SMS MiniLM 的 18 个逐种子/C/预算修复增益均为正；IMDb MiniLM 与 TF-IDF 各 18 个均为负。AG News MiniLM 有 4 个为正、14 个为负，不能概括为所有参数下都下降。

AG News 在 150 标签时，C=100 的三个种子都略有提升（平均 +0.0035）；C=1,000 的均值变为 −0.0068；C=10,000 三个种子均下降（平均 −0.0251）。三个种子都出现了跨 C 正负反转。50 标签下的 AG News 修复增益在全部三个 C、三个种子中均为负。

24 个固定数据集/表示/预算/种子条件中，Repair+Gold−Weak+Gold 有 3 个跨 C 反转，Repair+Gold−Direct 有 7 个，Weak+Gold−Direct 有 4 个。这些是共享数据上的描述性计数，不是独立重复或显著性检验。

## 核验与成本范围

- 228 份保存预测经独立混淆计数重算四个指标；72 个配对、24 个均值/样本标准差和 24 个跨 C 稳定性行全部通过。
- 在每个历史运行当初选定的 C 上，实际逐样本比较的 76 份新预测与历史预测完全一致。650 个输入文件哈希、19 个当前实现依赖哈希和 8 个报告副本核验通过。
- 本轮没有收敛警告。历史源码指纹与当前源码分别保留；通过冻结输入和上述预测一致性证明本次重放，而非假称历史代码从未改变。
- BLAS/OpenMP 限制为 1 个线程。后段可能与 A1/A2 运行重叠，计时是非独占机器的墙钟时间；不能据此比较隔离环境下的端到端成本。fit、训练池预测、测试预测和特征准备分别记录，MiniLM 向量读入不等于编码成本。
- 三个 C 是原协议预定候选值，结论只覆盖该范围；此实验不代表各方法分别充分调参后的最优表现。

## 文件与重跑

- [全部模型指标](results.csv)、[逐种子配对差](paired_deltas.csv)、[逐预算/C 均值与标准差](summary_by_C.csv)、[跨 C 方向稳定性](C_sign_stability.csv)。
- [分类器计时](classifier_timings.csv)、[特征准备计时](feature_timings.csv)、[运行核验](verification.json)、[独立核验](independent_verification.json)、[固定协议与历史输入指纹](protocol_snapshot.json)。
- 完整预测、训练细节和输入指纹保留在本地 outputs/parameter_extension_20261110；重跑需要协议列出的完整历史预算/表示/向量产物，GitHub 精选报告不包含这些大文件。

```powershell
python -X utf8 -m unittest tests.test_parameter_extension -v
python -X utf8 -m project.run_parameter_extension --output outputs/parameter_extension_NEW --report reports/parameter_extension_NEW
python -X utf8 -m project.verify_parameter_extension --input outputs/parameter_extension_NEW --report reports/parameter_extension_NEW
```
