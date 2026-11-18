# 修复标签的正确性、训练权重与主动选样

本次分析延续 [11 月 16 日的机制消融](../downstream_repair_ablation_20261116/README.md)。该消融固定 100 条人工标签，分开了改写原有弱标签与给新文本贴标签的影响。本目录给出逐类标签核对、改变弱监督总权重的分类结果和对已有主动选样日志的分析。

## 修复后，训练文本的标签发生了什么变化？

先固定规则、标签与模型预测，再用基准数据集中未查询训练文本的真值审计。每个数据集有两个划分，每个划分五个查询种子；下表为十个条件分别计算后取均值。标签条数为每条件平均数。错误权重以人工和弱标签的总训练权重为分母。

| 数据集 | 已覆盖文本中从错改对 | 已覆盖文本中从对改错 | 新增覆盖的正确率 | 错误弱标签的训练权重（修复前 → 后） |
|---|---:|---:|---:|---:|
| AG News | 2,821 | 6,046 | 60.51% | 9.50% → 16.20% |
| IMDb | 1,718 | 4,290 | 58.09% | 8.76% → 18.32% |

20 个条件中，每次改错的旧标签都多于改对的旧标签。IMDb 新覆盖的负面影评中，44.55% 得到正确标签，正面影评为 66.73%。历史缓存能精确核对的 9 个条件也都出现错误权重上升。[按类别的结果、错误权重定义与两个真实案例](error_notes.md)

## 少给弱标签一些权重，能否挽回分类性能？

固定 100 条随机查询、TF-IDF、逻辑回归参数 C、类内权重分配与每个条件的总训练权重。改变弱标签来源的权重，其余全部分给人工标签。0% 为两条路线共用的 Direct。表中为十个条件的平均测试 macro-F1。

| 数据集 | 弱标签来源 | 0% | 10% | 25% | 50% |
|---|---|---:|---:|---:|---:|
| IMDb | 原规则 | 0.7004 | 0.7273 | 0.7557 | 0.7837 |
| IMDb | 修复后 | 0.7004 | 0.7159 | 0.7314 | 0.7509 |
| AG News | 原规则 | 0.7353 | 0.7652 | 0.7915 | 0.8093 |
| AG News | 修复后 | 0.7353 | 0.7557 | 0.7761 | 0.7964 |

降低权重未改善这两个任务的平均绝对表现。在 50% 权重下，IMDb 的修复弱标签比直接训练高 5.05 个百分点，比沿用原弱标签低 3.29 个百分点。两个比较分别衡量使用弱监督的收益和执行规则修复的增量。在这些条件下，修复引入了错误，但修复后的监督仍能提供分类器仅从 100 条人工标签中学不到的信息。仅考察了列出的权重与预算，无法据此确定其他任务或预算的最佳权重。

![两种弱标签来源在四个训练权重下的绝对 macro-F1](weight_curves.png)

[逐种子分数和两类召回率](weight_scores.csv) · [逐条件配对差](weight_paired.csv) · [分划分汇总](weight_summary.csv) · [60 组端点逐样本核验](weight_verification.json)

## 主动选样实际获得了哪些标签？

下表来自已发布的 A1 日志，取五个查询种子的均值。计数只包含共同起始 20 条之后的 130 条新查询，召回率使用累积 150 条标签训练的 Direct TF-IDF 在完整 SMS 测试集上的结果。

| 选样策略 | SMS 中有规则分歧的条数 | SMS 中垃圾短信条数 | SMS 垃圾短信召回率 | AG News 中有规则分歧的条数 |
|---|---:|---:|---:|---:|
| 随机 | 9.4 | 18.0 | 17.64% | 14.4 |
| 分歧＋多样性 | 9.8 | 23.6 | 26.94% | 104.0 |
| Direct 不确定性 | 37.6 | 89.2 | 82.64% | 14.2 |

同一联合策略在 AG News 上优先选到了规则意见不一致的文本，在 SMS 上这类文本的数量和随机策略接近。SMS 上的不确定性选样获得了更多垃圾短信，同时训练出的 Direct 模型召回了更多垃圾短信。被选文本的内容和难度也随策略改变，因此日志支持的是同一策略下的关联。

![五个查询种子的平均分歧样本数、垃圾短信获取数量和测试召回率](selection_diagnostics.png)

[各预算的选样构成和测试召回率](selection_summary.csv) · [逐种子记录](selection_cells.csv)

## 原分支与本次重跑

AG News 和 IMDb 各取两个按相同文本分组的划分、五个查询种子，每个条件查询 100 条训练文本。先用现有 A2 程序独立重做规则修复和分类，再使用冻结的输入做后续分析。人工标签与弱标签都存在时，A2 将两者的训练权重各设为 50%，且各自内部按类别平衡。

20 个重跑条件全部完成修复，与 11 月 16 日的同一条件使用了完全相同的查询 ID 序列。沿用付费标签上的交叉验证后，17/20 个条件所选的逻辑回归参数 C 与历史记录相同。三个变化的条件为 AG News 第一划分种子 5、第二划分种子 4，以及 IMDb 第一划分种子 4。可逐项查看 [80 对同条件端点的绝对分数与差值](endpoint_comparison.csv)。分任务和表示取十个条件均值时，原分支及本次重跑的修复后分类器均低于对应原弱标签分类器。错误分析另对 9 个历史缓存可精确核验的条件单列结果。

## 重跑步骤

在仓库根目录按[安装说明](../../docs/SETUP.md)激活 Python 3.12 环境并准备作者 Snorkel 分支。以下是 Bash 命令。本次环境为 Apple Silicon、Python 3.12.13、scikit-learn 1.6.1，PuLP 使用可在本机运行的 CBC 2.10.13。下列步骤使用的临时目录需要可写。

```bash
mkdir -p .test_artifacts
export TMPDIR="$PWD/.test_artifacts" TMP="$PWD/.test_artifacts" TEMP="$PWD/.test_artifacts"
export NLTK_DATA="$PWD/data/nltk_data" MPLCONFIGDIR="$PWD/.test_artifacts/mpl"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for dataset in sms agnews imdb; do
    python -m project.prepare_data --dataset "$dataset" || exit 1
done
python -m project.restore_replay_inputs || exit 1
for dataset in agnews imdb; do
    for split in 20261012 20261104; do
        python -m project.run_robustness_extension --dataset "$dataset" --split-seed "$split" \
            --seeds 1 2 3 4 5 --budgets 100 --force-fresh \
            --output "outputs/followup_a2/${dataset}_${split}" || exit 1
    done
done
python -m project.compare_followup_endpoints || exit 1
python -m project.repair_weight_followup || exit 1
python -m project.repair_error_followup || exit 1
python -m project.selection_followup
```

首次运行需要新的 A2 输出目录。重启中断作业时向同一份 A2 命令加 `--resume`。重新运行权重实验时，可用 `--output outputs/repair_weight_repeat` 指定新目录。选样分析只读取仓库已发布的 A1 结果，可以单独运行。Git 中保留代码、结果表、案例与图，逐样本预测可由上述命令生成。
