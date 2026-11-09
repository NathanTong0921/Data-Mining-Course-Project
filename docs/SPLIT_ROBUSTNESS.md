# 换一批训练和测试文本后，修复规则的收益还能重复吗？

> 当前状态（2026-11-10）：A2 已覆盖三个数据集、各两个划分、五个查询种子，见 [A1–A4 总索引](../reports/evidence_extension_20261110/README.md)。下文保留 Nov4 的 SMS／AG News 三种子设计及旧命令。新 A2 重放核验历史条件，并补新种子和 IMDb 第二划分，不是把两个划分当作独立语料。

这里的“划分”是将同一数据集分为训练池和测试集。“原划分”对应核心结果表的划分1，“新划分”对应划分2。第二次重新随机分配训练与测试样本并重跑实验，用来检查结论对样本分配是否敏感。两次数据来自相同语料，部分测试样本重合。每个划分内还用三个查询种子改变抽到的人工标签。本文保存 SMS / AG News 的阶段实验设计，三个任务的当前说明见 [实验结果索引](RESULTS.md)。

2026-11-04。在运行新划分前固定以下设置。[原划分的结果](../reports/representation_20261104/README.md) 已经看过。

## 要检验的两条观察

1. SMS 使用冻结 MiniLM、100 或 150 个标签时，原划分上三个种子均得到同一排序：直接训练 > 修复规则＋人工标签 > 原规则＋人工标签。新划分能否重复这个排序？同时检查垃圾短信召回率与正常短信误拦数。
2. 二分类 AG News 在原划分上，修复相对保留原规则的平均 macro-F1 在四个预算、两种表示下均为负。差值较小时，换一批训练和测试新闻会不会改变其方向？

## 运行与判读

- 作者数据、清洗、初始规则、按完整清洗文本分组的 80%/20% 划分程序和所有方法沿用原设置。唯一主动改变的实验条件是外层划分种子，从 20261012 改为 20261104。所有重复文本放在同一侧。
- 两个数据集都使用 20、50、100、150 标签和查询种子 1、2、3。每个种子从新训练池重新随机抽取，随着预算增长只为新 ID 付费。先抽样再揭示标签。每个划分内，各方法共享同一前缀。跨划分同一个种子通常会抽到不同 ID。
- 重新拟合训练文本的 TF-IDF、规则输出聚合模型、基于当前已付费标签的 C 选择和所有分类器。从初始规则为每个预算单独执行作者的修复算法。保留部分实现、超时及回退，记录其数量。原划分的弱标签、规则修复结果、C 和预测均不作为新模型的训练输入。
- 冻结 MiniLM 按单条文本编码，未使用任务标签或语料拟合。在核对 ID、清洗文本与编码文件指纹后，按新划分重排已有句向量。新划分的 C 在已付费前缀上用 Direct 的 TF-IDF 分组交叉验证重新选择，再共享给两种表示的三种有查询方法。每种表示保留一个零查询 Weak 参考。
- 复算保存预测的 macro-F1、各类别召回率与 SMS 误拦/漏拦数。按同一划分、数据集、预算、种子配对，分别报告修复减原规则、修复减直接训练。列出所有预算的均值、种子方向与例外。阈值与模型设置固定。
- 每个实验划分分别报告样本量和两个测试集的 ID 重叠。三个种子描述抽到不同标签时的波动。两个划分共享语料，分数差还包含训练池、测试难度、抽样与重新修复的共同变化。这里能判断观察是否重复，不能据此把差异归因于数据集的某一种属性。

## 在本机重跑

在课程仓库根目录运行。以下命令使用原 v2 和 MiniLM 的本地完整输出。首次准备这些输入见 [环境与数据说明](SETUP.md)。原实验和新实验的输出目录分别保留。将下例的 `NEW` 换成一个未使用的名字。

```powershell
$py = 'E:\data mining\RuleCleanerKDD25\.venv\Scripts\python.exe'
$env:TEMP = '.test_artifacts'
$env:TMP = '.test_artifacts'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
foreach ($d in 'sms','agnews') {
    & $py -X utf8 -m project.run_split_budget --dataset $d --data "data/$d.csv" --reference "outputs/${d}_budget_v2_random_s123_20261102" --output "outputs/${d}_split_NEW"
    if ($LASTEXITCODE -ne 0) { throw "Budget experiment failed for $d" }
}
& $py -X utf8 -m project.run_split_representation --sms-input outputs/sms_split_NEW --agnews-input outputs/agnews_split_NEW --old-sms-input outputs/sms_budget_v2_random_s123_20261102 --old-agnews-input outputs/agnews_budget_v2_random_s123_20261102 --vectors outputs/representation_vectors_20261104 --sms-data data/sms.csv --agnews-data data/agnews.csv --output outputs/split_representation_NEW
if ($LASTEXITCODE -ne 0) { throw 'MiniLM comparison failed' }
& $py -X utf8 -m project.summarize_split_check --original outputs/representation_20261104 --sms-input outputs/sms_split_NEW --agnews-input outputs/agnews_split_NEW --minilm-input outputs/split_representation_NEW --sms-data data/sms.csv --agnews-data data/agnews.csv --output reports/split_robustness_NEW
if ($LASTEXITCODE -ne 0) { throw 'Comparison verification failed' }
& $py -X utf8 -m project.split_repair_diagnostics --sms-input outputs/sms_split_NEW --agnews-input outputs/agnews_split_NEW --output reports/split_robustness_NEW/repair_diagnostics.csv
```

耗时取自每次修复开始至核对并保存生效规则的实测记录。两个数据集在本次运行中并行执行。该数值可用来描述本机修复开销，未包含人工编写初始规则、全训练池重新赋予弱标签或训练最终分类器的成本。
