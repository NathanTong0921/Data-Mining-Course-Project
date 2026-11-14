# 当前重跑入口与历史命令

## 恢复 A2 和 A3 的历史输入

在仓库根目录激活项目的 Python 3.12 环境。已准备好三个数据集的组员可以直接执行恢复命令。首次准备数据的方法见 [数据说明](../data/README.md)。

```bash
python -m project.restore_replay_inputs
```

该命令通过 Git 从本仓库下载 [A2/A3 历史输入标签](https://github.com/NathanTong0921/Data-Mining-Course-Project/tree/a2-a3-replay-inputs-v1)，从固定提交逐项校验 SHA-256，将 1,111 个文件恢复到 `outputs/` 下的原相对路径。包内包含历史配置、查询记录、弱标签、规则、参考预测及 MiniLM 向量。现有文件内容一致时复用，遇到同名但内容不同的文件会报告路径并停止。可在新的代码克隆目录重试。运行恢复命令需要 Git、私有仓库读取权限，以及约 1 GiB 的可用磁盘空间。

恢复后，可用以下命令在新的输出目录运行完整 A3，并用独立验证器检查预测和指标。

```bash
python -m project.run_parameter_extension --output outputs/a3_local --report reports/a3_local
python -m project.verify_parameter_extension --input outputs/a3_local --report reports/a3_local --read-only
```

A2 使用同一套输入。先验证一个 SMS 历史用例可运行下列命令，完整范围使用本页 A2 网格命令。A2 和 A3 的新运行均应选择未使用的输出目录。

```bash
python -m project.run_robustness_extension --dataset sms --split-seed 20261012 --seeds 1 --budgets 20 --output outputs/a2_local_sms_s1_b20
```

更新于 2026-11-10。A1–A4 的当前范围和核验见 [总索引](../reports/evidence_extension_20261110/README.md)，三项核心结果见 [主表](../reports/MAIN_RESULTS.md)。B1–B4 暂未新增执行。

## 当前入口

先按 [SETUP](SETUP.md) 安装项目环境并准备作者数据。下列 `python` 指项目环境的解释器；在仓库根目录执行，每条命令成功后再继续。`NEW` 必须替换为未使用的目录后缀。Windows 先将 `TEMP` 和 `TMP` 指向可写的项目 `.test_artifacts`。

A1 三策略从同一批 20 条随机标签开始。先三个种子，保留阶段 CSV／JSON 摘要后扩展到五个种子；两个数据集分别运行：

```powershell
python -X utf8 -m project.run_active_extension --dataset sms --data data/sms.csv --output outputs/active_extension_NEW/sms --seeds 1 2 3
python -X utf8 -m project.run_active_extension --dataset sms --data data/sms.csv --output outputs/active_extension_NEW/sms --seeds 1 2 3 4 5 --resume
python -X utf8 -m project.run_active_extension --dataset agnews --data data/agnews.csv --output outputs/active_extension_NEW/agnews --seeds 1 2 3
python -X utf8 -m project.run_active_extension --dataset agnews --data data/agnews.csv --output outputs/active_extension_NEW/agnews --seeds 1 2 3 4 5 --resume
python -X utf8 -m project.summarize_active_extension --sms-input outputs/active_extension_NEW/sms --agnews-input outputs/active_extension_NEW/agnews --output reports/active_extension_NEW
```

A2 需要固定编码器导出的完整向量，以及用于重放的历史预算、弱标签和预测文件。已知历史源码差异显式列入兼容清单，并以实际预测一致性验证；未知变化拒绝继续。它不是刚克隆后不准备输入就能直接执行的单命令流程。

```powershell
foreach ($dataset in 'sms','agnews','imdb') {
    foreach ($split in 20261012,20261104) {
        python -X utf8 -m project.run_robustness_extension --dataset $dataset --split-seed $split --output "outputs/robustness_extension_NEW/${dataset}_${split}"
        if ($LASTEXITCODE -ne 0) { throw "A2 failed: $dataset / $split" }
    }
}
python -X utf8 -m project.retry_robustness_infrastructure --input outputs/robustness_extension_NEW --output outputs/robustness_retries_NEW
python -X utf8 -m project.summarize_robustness_extension --input outputs/robustness_extension_NEW --output reports/robustness_extension_NEW --retry-index outputs/robustness_retries_NEW/retry_index.json
```

基础设施重试只针对预先指定的 worker 握手权限错误，最多两次、输入和 C 不变；不因超时、部分修复或测试结果不好重试。原失败产物保留，有效结果记录覆盖来源和额外耗时。已有完整断点恢复使用原命令加 `--resume`，源码或输入改变不能静默恢复。

A3 使用 `parameter_extension_protocol.json` 固定的历史输入和哈希，不能随意将另一批输出冒充同一证据。其范围为三个种子、50／150 预算和三个 C，不是 A2 的完整五种子网格。

```powershell
python -X utf8 -m project.run_parameter_extension --output outputs/parameter_extension_NEW --report reports/parameter_extension_NEW
python -X utf8 -m project.verify_parameter_extension --input outputs/parameter_extension_NEW --report reports/parameter_extension_NEW
```

A4 面积必须从 A2 最终有效汇总和 A1 完整汇总读取；零查询参考单独保留，不补造零预算曲线点。计算成本在其他项目实验停止后单独顺序运行，不能用并发的 A1／A2 或 A3 时间代替。

```powershell
python -X utf8 -m project.summarize_label_efficiency --input A1=reports/active_extension_NEW/model_scores.csv --input A2=reports/robustness_extension_NEW/model_scores.csv --output reports/label_efficiency_NEW
python -X utf8 -m project.run_cost_benchmarks --output outputs/cost_benchmarks_NEW
```

成本调度完成后汇总位于 `outputs/cost_benchmarks_NEW/summary/`。串行不代表操作系统独占；每个数据集／策略仅 seed 1，预算 50／150。启动器保留失败目录，无完整收据的输出不能伪装成新鲜运行；若出现基础设施失败，保留异常并用新根目录另行诊断。

## 历史命令与基础流程

以下原文保留 2026-11-06 的工作状态和旧入口参数。其中三个种子、IMDb 单划分及单种子选样先导均属于当时的实验，不能代替上面的当前完整网格。原敏感性 222 次和机制 192 次的数字仍指对应历史研究。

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
