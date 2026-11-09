# 作者代码、数据与引用

## RuleCleaner

- 论文：**Refining Labeling Functions with Limited Labeled Data**，KDD 2025。
- 论文链接：https://arxiv.org/abs/2505.23470
- 作者仓库：https://github.com/chenjie-li-cs/RuleCleanerKDD25
- 本项目使用的上游提交：`6b4defc362bf1f15938bc704a4aaea4ff4068c82`。

本仓库的 `rulecleaner_src/*.py` 及根目录 `__init__.py` 来自该上游提交。我们保留作者算法实现，新增适配与实验代码放在 `project/`，检查放在 `tests/`。作者的全部 notebook、历史压缩包和其他实验目录未整体复制到这个课程源码仓库。

我们此前制作的服务器搬运包、打包程序及归档重放脚本仍保留在原工作目录，未纳入本仓库。历史诊断代码依赖完整 `outputs/` 中的账本、划分与缓存；此处的精选报告只用于阅读，若要原样重放需另行恢复完整本地归档。

使用作者的 SMS 17 条、AG News 9 条和 IMDb 7 条树规则，调用其二分类 MILP 和 `information_gain` 路径修复分支。该分支使用 Gini 指标。当前实验直接使用已有规则树，论文 Algorithm 3 的通用 Python 标注函数到树转换未实现。

我们检查的上游快照没有根目录 LICENSE 文件。本课程仓库不为第三方代码另行指定新的许可证；保留文件内已有说明，并明确标注来源。本说明不将公开可访问等同于已获得任意再许可授权。

## 作者维护的 Snorkel 分支

- 仓库：https://github.com/JayLi2018/snorkel
- 固定提交：`57399e9249ea7a6d621151cc83b06bb1fef6e914`。
- 本地位置：`vendor/snorkel`，通过安装步骤克隆，不把整个依赖仓库提交到本仓库。

其自定义接口是当前代码的依赖，不能直接用标准 Snorkel 发行版替换。依赖自身的许可证和声明保留在下载的上游副本中。

## 我们新增了什么

目前新增工作包括：

1. CSV 数据准备、清洗与训练/测试划分，避免必须运行作者的 PostgreSQL 入口。
2. 先选择样本、后查询真实标签的预算接口及账本，区分真实查询协议与作者反馈协议。
3. 四种下游分类方法的对照、结果汇总与机制诊断。
4. 求解合法性检查、目标实现情况记录、实际树节点计数与失败回退记录。
5. 独立进程树修复、分类器权重敏感性诊断、只使用已查询标签的选参组件，以及相应检查。

这些工作是实验适配和比较研究，不等于提出新的规则修复算法。当前 [A1–A4](../reports/evidence_extension_20261110/README.md) 补齐三策略选样、两个划分／五种子、MiniLM／IMDb 参数敏感性、标签效率和分项成本。旧两策略先导和覆盖／权重机制消融保留原范围；本轮没有新增 B1–B4 分析。作者规则修复算法仍保留，原入口和历史证据继续可追溯。

v2 默认 `author` 求解配置保留作者的 `lf_1...lf_N` 列名与 CBC 默认种子／线程设置，并继续独立检查整数解和约束合法性。旧 `project` 配置保留其原列名与显式种子／线程参数。已用保存的 SMS／AG News 输入分别检查，新 author 配置的完整目标矩阵与原始作者入口一致；这两次控制检查不等同于整篇论文数值复现。

工程实现、测试和诊断整理使用了 AI 编程助手辅助。课程提交时应按课程要求披露使用范围，并由团队核查代码和结论。

## 数据

| 数据 | 当前任务 | 来源记录 |
|---|---|---|
| SMS Spam Collection | 正常短信 0 / 垃圾短信 1 | [sms_manifest.json](../data/sms_manifest.json) |
| AG News | Sci/Tech 0 / Business 1 | [agnews_manifest.json](../data/agnews_manifest.json) |
| IMDb | Negative 0 / Positive 1 | [imdb_manifest.json](../data/imdb_manifest.json) |

数据本体不随源码上传。自 2026-10-31 起，`project.prepare_data` 默认使用作者 [Zenodo 数据包（记录 15589178）](https://zenodo.org/records/15589178) 中的 `spam.csv`、`agnews.csv` 和后来接入的 `imdb.csv`，校验文件并保留作者原文与行顺序。manifest 记录下载来源、文件校验和、标签映射与构建说明。数据集原始引用仍应随课程报告保留：

- SMS：Almeida & Hidalgo (2011)，[UCI 数据条目](https://doi.org/10.24432/C5CC84)。
- AG News：Zhang, Zhao & LeCun (2015)，*Character-level Convolutional Networks for Text Classification*。

这次切换对齐的是作者发布的 CSV 内容和文件行顺序，不能据此确认历史 PostgreSQL 查询顺序或历史反馈样本相同。两份 CSV 未提供项目测试划分，预算实验使用固定的重复文本分组划分；历史报告的公开替代数据及原划分保持为旧版本证据。初始规则的历史编写成本与所用样本不完全可追溯，所以结论只讨论给定公开规则条件下的增量查询预算。

## 报告引用建议

介绍 RuleCleaner 的方法时引用原论文；说明代码来源时同时给出作者仓库及提交号。自己的结果表应写明数据版本、协议版本、预算、种子及评估范围，并区分原算法、适配层和新增研究。

当前精选结果包含第一版基线及后续探索诊断，不能统一称为“完整论文复现结果”，也不能将后续参数调整后的开发结果描述为未查看过的独立测试结论。
