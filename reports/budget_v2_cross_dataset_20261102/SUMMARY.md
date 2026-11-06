# SMS 与 AG News：v2 随机查询预算对比

两组运行均完成预算 [20, 50, 100, 150]、查询种子 [1, 2, 3] 的完整网格，协议快照、运行设置及实验源码哈希一致。每个数据集使用各自的固定训练/测试划分。以下逐数据集报告，没有跨数据集平均 F1 或合并种子。

先看各数据集内部 Repair+Gold 相对 Weak+Gold 的同种子配对差，再比较这种变化是否随数据集而变。两个任务的原始 F1 高低不能直接解释为同一种方法在某个任务上更有效。

- SMS：主要比较的平均 macro-F1 配对差为 预算 20：+0.1449；预算 50：+0.1546；预算 100：+0.3031；预算 150：+0.3761。4 个预算为正、0 个为负、0 个为零；这只是当前网格的描述。
- AG News：主要比较的平均 macro-F1 配对差为 预算 20：-0.1026；预算 50：-0.0546；预算 100：-0.0188；预算 150：-0.0126。0 个预算为正、4 个为负、0 个为零；这只是当前网格的描述。

表中“均值 ± SD”使用 3 个查询种子的样本标准差（ddof=1），不是置信区间。种子只改变训练标签查询顺序，并未生成新的独立测试集；各预算又共享嵌套前缀，不能把不同预算当作独立重复。每个种子累计最多查询 150 个标签，预算不相加。单种子 SD 显示为 —。

Gold 是花费预算得到的正确训练标签，同一预算和种子的三种有查询方法共用它。Direct 只使用 Gold；Weak+Gold 同时使用原规则弱标签；Repair+Gold 使用修复后弱标签。C 是分类器的正则化参数，由当前 Gold 的 Direct-only 交叉验证选择并在这三种方法间共享。

类别1召回率是该类真实测试样本中被正确识别的比例：SMS 的类别1是垃圾短信，AG News 的类别1是 Business。macro-F1 是各自两个类别 F1 的平均。Weak 是每个数据集各一次的零查询参考，SD 不适用。

| 数据集 | 累计预算 | 方法 | macro-F1 均值 ± SD | 类别1召回率均值 ± SD |
|---|---:|---|---:|---:|
| SMS | 0 | Weak | 0.4616 ± — | 0.0069 ± — |
| SMS | 20 | Direct | 0.4667 ± 0.0041 | 0.0023 ± 0.0040 |
| SMS | 20 | Weak+Gold | 0.4630 ± 0.0054 | 0.0046 ± 0.0040 |
| SMS | 20 | Repair+Gold | 0.6079 ± 0.2352 | 0.2731 ± 0.3399 |
| SMS | 50 | Direct | 0.4738 ± 0.0041 | 0.0093 ± 0.0040 |
| SMS | 50 | Weak+Gold | 0.4699 ± 0.0032 | 0.0093 ± 0.0040 |
| SMS | 50 | Repair+Gold | 0.6245 ± 0.0481 | 0.1852 ± 0.0645 |
| SMS | 100 | Direct | 0.5115 ± 0.0362 | 0.0486 ± 0.0387 |
| SMS | 100 | Weak+Gold | 0.4920 ± 0.0222 | 0.0347 ± 0.0250 |
| SMS | 100 | Repair+Gold | 0.7951 ± 0.0919 | 0.4769 ± 0.1746 |
| SMS | 150 | Direct | 0.5715 ± 0.0245 | 0.1157 ± 0.0289 |
| SMS | 150 | Weak+Gold | 0.5097 ± 0.0234 | 0.0579 ± 0.0281 |
| SMS | 150 | Repair+Gold | 0.8858 ± 0.0099 | 0.6690 ± 0.0281 |
| AG News | 0 | Weak | 0.8033 ± — | 0.7266 ± — |
| AG News | 20 | Direct | 0.3552 ± 0.0186 | 0.3400 ± 0.5687 |
| AG News | 20 | Weak+Gold | 0.6366 ± 0.1505 | 0.4913 ± 0.3790 |
| AG News | 20 | Repair+Gold | 0.5340 ± 0.0911 | 0.4694 ± 0.4456 |
| AG News | 50 | Direct | 0.5879 ± 0.1370 | 0.4700 ± 0.4027 |
| AG News | 50 | Weak+Gold | 0.7634 ± 0.0655 | 0.6364 ± 0.1642 |
| AG News | 50 | Repair+Gold | 0.7088 ± 0.0888 | 0.5757 ± 0.2294 |
| AG News | 100 | Direct | 0.7631 ± 0.0128 | 0.7168 ± 0.1100 |
| AG News | 100 | Weak+Gold | 0.8178 ± 0.0023 | 0.7439 ± 0.0103 |
| AG News | 100 | Repair+Gold | 0.7990 ± 0.0031 | 0.7353 ± 0.0267 |
| AG News | 150 | Direct | 0.7882 ± 0.0170 | 0.7975 ± 0.0726 |
| AG News | 150 | Weak+Gold | 0.8277 ± 0.0045 | 0.7751 ± 0.0077 |
| AG News | 150 | Repair+Gold | 0.8150 ± 0.0109 | 0.7835 ± 0.0305 |

配对差先在同一数据集、预算、种子内计算，再取均值与样本 SD。正值表示 Repair+Gold 该指标更高。胜/平/负按未四舍五入的配对差判定，平局容差 1e-12。

| 数据集 | 预算 | 配对比较 | 指标 | 差值均值 ± SD | 胜/平/负 |
|---|---:|---|---|---:|---:|
| SMS | 20 | Repair+Gold - Weak+Gold | macro-F1 | +0.1449 ± 0.2399 | 2/0/1 |
| SMS | 20 | Repair+Gold - Weak+Gold | 类别1召回率 | +0.2685 ± 0.3439 | 3/0/0 |
| SMS | 20 | Repair+Gold - Direct | macro-F1 | +0.1412 ± 0.2371 | 2/0/1 |
| SMS | 20 | Repair+Gold - Direct | 类别1召回率 | +0.2708 ± 0.3425 | 3/0/0 |
| SMS | 50 | Repair+Gold - Weak+Gold | macro-F1 | +0.1546 ± 0.0492 | 3/0/0 |
| SMS | 50 | Repair+Gold - Weak+Gold | 类别1召回率 | +0.1759 ± 0.0656 | 3/0/0 |
| SMS | 50 | Repair+Gold - Direct | macro-F1 | +0.1507 ± 0.0491 | 3/0/0 |
| SMS | 50 | Repair+Gold - Direct | 类别1召回率 | +0.1759 ± 0.0656 | 3/0/0 |
| SMS | 100 | Repair+Gold - Weak+Gold | macro-F1 | +0.3031 ± 0.0752 | 3/0/0 |
| SMS | 100 | Repair+Gold - Weak+Gold | 类别1召回率 | +0.4421 ± 0.1547 | 3/0/0 |
| SMS | 100 | Repair+Gold - Direct | macro-F1 | +0.2836 ± 0.0639 | 3/0/0 |
| SMS | 100 | Repair+Gold - Direct | 类别1召回率 | +0.4282 ± 0.1424 | 3/0/0 |
| SMS | 150 | Repair+Gold - Weak+Gold | macro-F1 | +0.3761 ± 0.0330 | 3/0/0 |
| SMS | 150 | Repair+Gold - Weak+Gold | 类别1召回率 | +0.6111 ± 0.0551 | 3/0/0 |
| SMS | 150 | Repair+Gold - Direct | macro-F1 | +0.3142 ± 0.0342 | 3/0/0 |
| SMS | 150 | Repair+Gold - Direct | 类别1召回率 | +0.5532 ± 0.0566 | 3/0/0 |
| AG News | 20 | Repair+Gold - Weak+Gold | macro-F1 | -0.1026 ± 0.0884 | 0/0/3 |
| AG News | 20 | Repair+Gold - Weak+Gold | 类别1召回率 | -0.0219 ± 0.0895 | 1/0/2 |
| AG News | 20 | Repair+Gold - Direct | macro-F1 | +0.1788 ± 0.0772 | 3/0/0 |
| AG News | 20 | Repair+Gold - Direct | 类别1召回率 | +0.1294 ± 0.1800 | 2/0/1 |
| AG News | 50 | Repair+Gold - Weak+Gold | macro-F1 | -0.0546 ± 0.0233 | 0/0/3 |
| AG News | 50 | Repair+Gold - Weak+Gold | 类别1召回率 | -0.0606 ± 0.0652 | 0/0/3 |
| AG News | 50 | Repair+Gold - Direct | macro-F1 | +0.1209 ± 0.0490 | 3/0/0 |
| AG News | 50 | Repair+Gold - Direct | 类别1召回率 | +0.1058 ± 0.1944 | 2/0/1 |
| AG News | 100 | Repair+Gold - Weak+Gold | macro-F1 | -0.0188 ± 0.0049 | 0/0/3 |
| AG News | 100 | Repair+Gold - Weak+Gold | 类别1召回率 | -0.0085 ± 0.0213 | 1/0/2 |
| AG News | 100 | Repair+Gold - Direct | macro-F1 | +0.0359 ± 0.0098 | 3/0/0 |
| AG News | 100 | Repair+Gold - Direct | 类别1召回率 | +0.0185 ± 0.0841 | 2/0/1 |
| AG News | 150 | Repair+Gold - Weak+Gold | macro-F1 | -0.0126 ± 0.0148 | 1/0/2 |
| AG News | 150 | Repair+Gold - Weak+Gold | 类别1召回率 | +0.0084 ± 0.0285 | 2/0/1 |
| AG News | 150 | Repair+Gold - Direct | macro-F1 | +0.0268 ± 0.0164 | 3/0/0 |
| AG News | 150 | Repair+Gold - Direct | 类别1召回率 | -0.0141 ± 0.0521 | 1/0/2 |

部分修复和回退全部保留，没有因状态或测试效果而排除组合。
- SMS：partial_target_realization=8；repaired=4；整次运行 524.04 秒。
- AG News：repaired=12；整次运行 781.27 秒。

结果依赖数据集、已有规则、所查询样本和固定划分，不能从这些并列观察判定差异的原因。此前已查看测试结果，本次属于开发评价，不是未接触测试集的独立确认，也不是完整论文数值复现。少量查询种子不能支持稳定优劣或统计显著性结论。

[同尺度 macro-F1 曲线](compare_macro_f1.png) · [同尺度配对差曲线](compare_paired_macro_f1.png)；各有同名 PDF。
[完整数据](summary.json) · [方法统计](method_summary.csv) · [配对差](paired_deltas.csv) · [逐种子配对差](paired_deltas_per_seed.csv) · [逐格诊断](cell_diagnostics.csv) · [来源清单](manifest.json)
