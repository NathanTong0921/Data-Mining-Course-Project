# A4：标注预算曲线面积

本报告只汇总已经通过核验的 A1 和 A2 最终有效结果，不进行训练或新增标签查询。共有 **330 条完整逐种子曲线**、**90 条同条件配对面积**。A2 输入是包含合规基础设施重试覆盖的 `reports/robustness_extension_20261110/model_scores.csv`，不是原始未覆盖结果。

## 公式与含义

预算点为 20、50、100、150；使用实际区间宽度 30、50、50 做梯形积分，再除以 130：

```text
normalized_area = [30*(F20+F50)/2 + 50*(F50+F100)/2 + 50*(F100+F150)/2] / 130
```

分数仍在 macro-F1 的尺度上，越高表示已测预算区间内的平均表现越高；不是 ROC-AUC。没有外推 0 到 20 标签或大于 150 的范围，零查询参考单独保存。先对每个查询种子算面积及配对差，再按研究、数据集、划分、策略、表示和方法汇总均值与样本 SD。

SMS 的 Direct 不确定性策略提供一个具体例子：R+G 与 Direct 的平均归一化面积分别为 0.800708、0.779181；150 标签终点的 macro-F1 则分别为 0.755106、0.922927。面积概括整段预算，终点分数只描述一个预算，两种排序可以不同；这不是显著性或普遍最优的证明，也不据此改变预定预算或策略。

## 文件

- [逐种子曲线与面积](curves_per_seed.csv)、[各方法均值与 SD](auc_summary.csv)。
- [同标签方法的配对面积差](paired_auc.csv)、[配对均值与 SD](paired_auc_summary.csv)。
- [策略相对随机的面积差](policy_auc_effects.csv)、[策略差汇总](policy_auc_summary.csv)。
- [修复收益随策略的变化](policy_interactions.csv)、[交互差汇总](policy_interaction_summary.csv)。
- [零查询参考](zero_query_references.csv)、[输入哈希及核验](verification.json)。

不同策略只共享初始 20 个标签，后续标签和付费标签 CV 所选 C 可以不同。策略比较衡量完整选样和固定后续训练协议，不是让所有策略使用完全相同标签的比较。A1 随机条件与 A2 有重叠；预算、种子和划分共享数据，SD 不是独立测试集的置信区间，不据此宣称统计显著或普遍最优。

## 重跑

```powershell
python -X utf8 -m project.summarize_label_efficiency --input A1=reports/active_extension_20261110/model_scores.csv --input A2=reports/robustness_extension_20261110/model_scores.csv --output reports/label_efficiency_NEW
```

先完成 A1/A2 最终核验，再使用新输出目录。历史／非独占运行的计时不作为本轮串行成本基准；成本入口见 [分项成本](../compute_cost_20261110/README.md)。
