# A4：同机串行分项成本

三个项目作业顺序执行：A1 SMS、A1 AG News（各三种选样策略），以及强制全新修复的 A2 IMDb。均为原划分、query seed 1、预算 50／150。数字库限制一个线程。核验确认同一主机及作业时间区间不重叠，但没有宣称操作系统独占。

本报告包含 **168 条分项成本**、**17 条共享准备记录**、**3 条历史编码记录**。每项只有一个查询种子，属于描述性计时，不能估计运行时间方差。修复条件状态：`fallback_original` 1 项；`partial_target_realization` 6 项；`repaired` 7 项。明确的 worker 握手权限错误没有被接受为正常成本；正常部分实现或超时回退保留。

## 失败作业的额外开销

最初的 SMS 作业被现有 guard 因 `ready.json` 权限错误拒绝，完整产物保留。额外的启动至 guard 失败区间为 **283.99 秒**，包含进程启动和校验开销，不等同于纯子进程运行时间。触发单元的修复计时 **12.21 秒**已经包含在此区间内，不能再加一次。

按预先冻结的协议接受第一次无该 I/O 错误的 SMS 全新重跑；AG News 和 IMDb 均为首次运行。失败与成功 SMS 的六个条件使用相同数据、源码、划分、付费 ID 和 C，12 组 Direct／Weak+Gold 加两个零查询参考，共 14 组控制预测逐样本一致。未查看测试成绩挑选运行，未按更快时间挑选，未增加标注 ID；失败开销单列，不混入三个 accepted jobs 的组件表。

[重跑审计与完整时间区间](infrastructure_retry.json) · [冻结协议副本](infrastructure_retry_protocol.json)

## 计时边界

- [cost_components.csv](cost_components.csv) 是墙钟秒数，不是 CPU 时间，也不是每条路线的完整总耗时。
- `recorded_acquisition` 累计到当前预算；其余修复、规则应用、聚合、CV 和 LR 组件只测当前预算点。
- A1 选样已包含不确定性控制器的 LR、CV、池预测和排序等，不把内层计时再加一遍。终点即使用 Snorkel，不确定性选样仍训练了控制器分类器；仅复用现有付费标签，没有增加标签预算。
- A2 IMDb 的 acquisition 只覆盖模拟查询收据；两入口的随机排列构建均未计时，不能把 acquisition 列解释为相同完整工作量。
- A1 LR 区分拟合与测试预测；A2 LR 合并拟合、训练池预测与测试预测。两入口计算范围不同，不构造误导性的跨入口端到端总时。
- 标签聚合边界也按组件名称记录：A1 为 label-model fit/predict；A2 拟合与训练池预测合并、测试预测另记。
- [shared_setup.csv](shared_setup.csv) 中的特征准备和公共基线只发生一次，不向每个方法重复分摊；读取已存 MiniLM 向量不是编码成本。

MILP 求解与规则树修复各有 600 秒时限，正常超时保留为回退；计时和效果都应结合该计算约束理解。

## 冻结编码器的历史成本

| 数据集 | 历史完整导出秒数 | 设备 |
|---|---:|---|
| sms | 25.49 | cuda / NVIDIA GeForce RTX 4060 Laptop GPU |
| agnews | 50.09 | cuda / NVIDIA GeForce RTX 4060 Laptop GPU |
| imdb | 87.47 | cuda / NVIDIA GeForce RTX 4060 Laptop GPU |

[encoder_costs.csv](encoder_costs.csv) 是一次完整导出的墙钟时间，含模型资源核验、文本准备、载入、编码、保存与哈希；不是纯 GPU 内核耗时。历史编码环境、CPU 线程设置与本轮串行 CPU 计时不同，未记录相同主机证明，单列而不混成同机基准。向量跨方法、种子、预算和划分复用，不能每次训练重复收费。

## 重跑与核验

在其他项目实验停止后，从项目根目录执行：

```powershell
python -X utf8 -m project.run_cost_benchmarks --output outputs/cost_benchmarks_NEW
```

调度器依次启动三个作业，并写真实开始／结束收据；输出汇总位于 `outputs/cost_benchmarks_NEW/summary/`。未完成且无验证收据的目录不会被当成全新基准恢复。失败产物保留，先诊断，再使用新的根目录。

[verification.json](verification.json) 保留同机、区间、组件数量、修复状态、输入输出哈希和限制。真实人工标注秒数、规则历史编写成本、预训练成本未测量。
