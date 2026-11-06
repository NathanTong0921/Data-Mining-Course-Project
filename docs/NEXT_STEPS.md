# 补充实验重跑入口

更新于 2026-11-06。三个任务的主比较已完成。本页保留补充实验的重跑命令；完整主表见 [核心实验结果表](../reports/MAIN_RESULTS.md)，按研究问题查证据见 [结果索引](RESULTS.md)。

报告按三项核心实验组织。实验一比较修复前后 Snorkel 的直接分类，原规则是零查询参考。实验二比较修复后 Snorkel 与同一批人工标签直接训练。实验三比较 Weak+Gold 与 Repair+Gold，检查修复是否改善下游分类。结果表使用各自匹配的预算、标签、划分和预测。

| 已完成工作 | 范围 |
|---|---|
| 作者数据、预算账本、规则修复与 TF-IDF 主流程 | SMS、二分类 AG News、IMDb |
| 直接 Snorkel 与 Gold-only 分类器对照 | 四档预算、三个查询种子；SMS / AG News 两个划分，IMDb 一个划分 |
| 冻结 MiniLM 与 TF-IDF 对照 | 三个任务，修复前后下游流程共用文本表示与已付费标签 |
| C 敏感性和监督输入 / 权重消融 | SMS / AG News 原划分，222 和 192 条模型结果 |
| 分歧＋多样性选样 | SMS 单种子、20 / 50 标签的辅助试验 |

IMDb 150 条预算时，修复后 Snorkel 为 0.6721，Direct TF-IDF 为 0.7470，Direct MiniLM 为 0.7238。使用原规则弱标签＋人工标签的 TF-IDF 为 0.7921，修复后为 0.7729。该任务说明利用现成规则和进一步修复规则需要分别评价。

## 在新环境重跑

按 [SETUP](SETUP.md) 准备课程环境、数据和可选的编码环境。IMDb 的完整六步入口见 [IMDb 端到端实验](SETUP.md#imdb-端到端实验)。使用新的输出目录，先生成预算主流程结果，再生成表示和 Snorkel 对照，最后独立汇总评分。

**源文件指纹是重放输入的一部分。** 当前源码加入 IMDb 后，与 2026-11-04 之前的运行指纹不同。复查历史运行时需要对应的源码版本及完整本地 outputs。新克隆仓库可从当前源码重跑基线，并在同一源码状态下接续表示、敏感性、机制或第二划分实验。GitHub 上的精选报告提供读数和核验摘要，完整缓存与查询账本由本地运行生成。

以下保留两项已完成实验的命令，示例输入名对应旧运行。复查时使用匹配的源码与输入；新跑时将输入改成当前生成的完整基线目录。

## 复查已完成的机制实验

同样需要本机已有的两份完整 v2 输出。以下两个新入口使用独立输出目录，后续汇总不重新训练：

```powershell
Set-Location -LiteralPath 'E:\data mining\Data-Mining-Course-Project'
New-Item -ItemType Directory -Path '.test_artifacts' -Force | Out-Null
$env:TEMP = (Resolve-Path -LiteralPath '.test_artifacts').Path
$env:TMP = $env:TEMP
& 'E:\data mining\RuleCleanerKDD25\.venv\Scripts\python.exe' -X utf8 -m project.run_repair_mechanism --sms-input outputs/sms_budget_v2_random_s123_20261102 --agnews-input outputs/agnews_budget_v2_random_s123_20261102 --sms-data data/sms.csv --agnews-data data/agnews.csv --output outputs/my_repair_mechanism_NEW
& 'E:\data mining\RuleCleanerKDD25\.venv\Scripts\python.exe' -X utf8 -m project.summarize_repair_mechanism --input outputs/my_repair_mechanism_NEW --output reports/my_repair_mechanism_NEW
```

每个预算/种子沿用原 C，不新增标签或重做修复。主轨原弱标签与完整修复两个端点必须准确复现 v2；第二轨若没有旧覆盖损失，旧标签变化的两组比较保持训练行和逐行权重相同。新增覆盖仍会改变旧弱样本的权重占比，不能称纯覆盖因果效应。六个配对差和交互项全部保留。

## 复查已完成的 C 敏感性实验

敏感性实验需要两个完整 v2 输出目录中的原始缓存、查询账本和预测。精选报告不能替代这些输入；本机已有，新克隆 GitHub 仓库则需先运行下一节的基线。

本机 PowerShell 命令（输出目录必须为新的目录）：

```powershell
Set-Location -LiteralPath 'E:\data mining\Data-Mining-Course-Project'
New-Item -ItemType Directory -Path '.test_artifacts' -Force | Out-Null
$env:TEMP = (Resolve-Path -LiteralPath '.test_artifacts').Path
$env:TMP = $env:TEMP
& 'E:\data mining\RuleCleanerKDD25\.venv\Scripts\python.exe' -X utf8 -m project.run_repair_sensitivity --sms-input outputs/sms_budget_v2_random_s123_20261102 --agnews-input outputs/agnews_budget_v2_random_s123_20261102 --sms-data data/sms.csv --agnews-data data/agnews.csv --output outputs/my_repair_sensitivity_NEW
& 'E:\data mining\RuleCleanerKDD25\.venv\Scripts\python.exe' -X utf8 -m project.summarize_repair_sensitivity --input outputs/my_repair_sensitivity_NEW --output reports/my_repair_sensitivity_NEW
```

上一轮已报告全部 222 条分类结果及 72 个配对差。每个数据集/预算/C 下分别计算三个种子的差值均值与样本标准差；零查询 Weak 每数据集/C 只有一个参考，不重复充当三个种子。所有预测先保存，再统一计算测试指标。

重点看结果报告中 **Repair+Gold − Weak+Gold** 的符号和幅度，及同一组样本跨 C 的变化。它衡量整个修复流程的额外价值，不仅是改变单条弱标签的效果。预算嵌套、C 复用数据、种子共享测试集，不把它们当作独立重复进行显著性宣传。

## 新环境需要先跑基线时

安装和作者数据下载见 [SETUP](SETUP.md)。以下在课程仓库根目录运行，新环境使用自己的 Python 解释器：

```bash
python -m project.run_budget_v2 --dataset sms --budgets 20 50 100 150 --seeds 1 2 3 --data data/sms.csv --output outputs/sms_v2_NEW
python -m project.run_budget_v2 --dataset agnews --budgets 20 50 100 150 --seeds 1 2 3 --data data/agnews.csv --output outputs/agnews_v2_NEW
python -m project.compare_budget_v2 --sms-input outputs/sms_v2_NEW --agnews-input outputs/agnews_v2_NEW --output reports/cross_v2_NEW
```

然后将敏感性命令中的两个输入改成新生成的完整目录。不能拼接不同数据版本或协议的实验。旧 v2 汇总器只汇总 v2 输出，敏感性实验用自己的汇总器。


## 其他已完成的复查入口

- [第二次划分](SPLIT_ROBUSTNESS.md) 说明怎样重新抽样、修复和训练，并核对两个测试集的重叠。
- [Snorkel 留出预测](SNORKEL_HOLDOUT.md) 说明怎样在完整训练矩阵拟合标签模型，再对留出集直接预测。
- [规则收益设计](REPAIR_VALUE_PLAN.md) 与 [机制设计](REPAIR_MECHANISM_PLAN.md) 保留每轮问题与事先固定的设置。
- [辅助选样报告](../reports/selection_v3_sms_pilot_20261102/README.md) 保留单种子结果及局限，完整主动选样网格仍属可选扩展。
