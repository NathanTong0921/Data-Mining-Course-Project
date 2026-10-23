# 修复标注规则，还是直接训练模型？

**Repair Labeling Rules or Train Classifiers? Text Classification under a Limited Annotation Budget**

本课程项目研究一个问题：**已经有一套标注规则时，同样数量的人工标签，用于修复规则，还是直接训练分类器，更有价值？**

例如，用关键词规则为几千条短信生成标签，再人工确认其中 50 条。我们比较直接用这 50 条训练、将它们加入弱标签训练，以及先用它们修复规则再训练。项目基于 KDD 2025 论文 [Refining Labeling Functions with Limited Labeled Data](https://arxiv.org/abs/2505.23470) 的 RuleCleaner 实现。

> 当前阶段（2026-10-23）：核心修复流程和第一版随机查询实验已完成，修复执行方式与分类器设置已做独立诊断；统一的新实验入口和主动选样仍待完成。这里提供可运行的第一版代码及精选诊断结果，不宣称已经完整复现论文或证明我们的改进有效。

## English introduction

This course project investigates whether a limited annotation budget is better spent repairing existing labeling rules or directly training a text classifier. Building on RuleCleaner, we compare weak supervision, direct supervised learning, and their combinations under matched label-query budgets. Our current implementation provides random-query baselines and diagnostics on SMS spam classification and a binary AG News subset. Planned work integrates the validated execution and training settings, then evaluates active selection based on rule disagreement and text diversity. The aim is to identify when rule repair adds value and explain its limitations, rather than assume that repair always improves performance.

## 我们比较什么

“弱标签”是规则和聚合模型生成的标签，可能有错误；“人工标签”（Gold）是查询后获得的正确标签。实验使用公开数据集已有的真实标签模拟人工查询，只有被查询的训练标签才能参与修复和训练。

| 方法 | 用什么训练最终分类器 | 要回答的问题 |
|---|---|---|
| **Weak** | 原规则产生的弱标签 | 不增加查询时的起点是什么？ |
| **Direct** | 预算内查询到的人工标签 | 直接监督学习能做到什么程度？ |
| **Weak+Gold** | 原弱标签＋同一批人工标签 | 加入人工标签本身能带来多少收益？ |
| **Repair+Gold** | 修复后的弱标签＋同一批人工标签 | 修复规则还有没有额外价值？ |

主要比较是 **Repair+Gold − Weak+Gold**；与 Direct 的比较用于讨论预算如何使用。已查询样本的人工标签覆盖其弱标签，不把同一条短信重复计作两条训练记录。

## 已完成与待完成

| 工作 | 当前状态 |
|---|---|
| 作者规则、MILP 求解、树修复、重新生成弱标签 | 已跑通；沿用作者算法文件 |
| CSV 数据接口、训练/测试划分、查询账本、四方法对照 | 第一版已实现 |
| SMS 与 AG News 二分类：预算 20/50/100/150，种子 1/2/3 | 第一轮实验已完成 |
| 外部进程超时保护、类别平衡、预算内标签选参 | 独立组件和诊断已完成 |
| 将以上组件接入完整预算实验入口 | **待完成** |
| 规则分歧＋文本多样性的主动选样、对照与消融 | **待完成** |
| 最终课程实验与结论 | **待完成** |

本地历史验证记录有 39 项测试通过。四个历史超时案例在新的执行方式下完成，其中两个仍只实现部分修复目标。诊断改变了我们对第一轮结果的解释，不能将旧、新设置的结果直接拼接为最终曲线。精选证据见 [结果索引](docs/RESULTS.md)。

## 从哪里开始

1. 按 [安装与小实验](docs/SETUP.md) 创建环境、下载数据，并运行 SMS、20 标签、1 个种子的检查。
2. 看 [结果索引](docs/RESULTS.md)，区分第一版基线和后续诊断。
3. 按 [下一步任务](docs/NEXT_STEPS.md) 接通 SMS、50 标签、seed 1 的统一新入口。

**当前 `project.run_experiments` 仍是第一版入口**：使用原来的树修复计时保护、固定 C=100 和原训练权重。重复运行它不会自动采用新诊断组件。我们暂不提供一个尚未实现的“最终实验”命令。

## 目录说明

```text
project/              我们新增的实验适配层、诊断、配置及依赖
tests/                预算、数据隔离、求解与执行等检查
rulecleaner_src/      来自作者仓库的算法代码
data/*_manifest.json  数据来源与构建记录；数据本体由脚本下载
reports/              精选结果、图表和诊断说明
docs/                 安装、来源、下一步任务
requirements.txt      本仓库的依赖安装入口
```

环境、下载数据、第三方依赖目录和全量中间输出不进入 Git。重放历史诊断需要另行恢复完整本地归档，精选报告不能替代全部输入。旧服务器搬运包与其专用脚本保留在原工作目录，不包含在本仓库。当前实验主要使用 CPU；Linux 环境尚未实机验证。

## 实验边界

- **真实查询预算与作者反馈实验分开。** `budget` 先选样再查标签；`paper` 利用真实标签抽取预测正确/错误的反馈，其反馈量不能解释成相同的标签查询成本。
- **不免费使用额外开发标签。** 同一个标签首次查询计费一次；选参只能使用当前预算已查询的标签。测试标签只用于评价。
- **既有规则是给定资产。** 初始规则的编写成本与使用过哪些历史样本无法完整追溯；我们研究增量标签效率，不宣称总人工投入相同。
- **如实披露探索过程。** 现有 SMS/AG News 测试结果已被查看，后续设置调整属于开发与探索。更换种子或服务器不等于获得新的独立测试集。
- **不是完整论文复现。** 数据采用公开下载快照，未逐条对齐作者数据库；未覆盖论文全部数据集、算法配置与实验图表。

作者代码、依赖版本和引用方式见 [来源说明](docs/UPSTREAM.md)。
