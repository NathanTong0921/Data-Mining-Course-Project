# 数据来源与准备

此目录提交 SMS、AG News 和 IMDb 的来源清单。文本数据、原始下载包、旧版本备份和 NLTK 资源保留在本地。

**从 2026-10-31 起，默认输入改为作者随论文发布的 [Zenodo 数据包（记录 15589178）](https://zenodo.org/records/15589178)：SMS 对应 `RuleCleanerDatasets/spam.csv`，AG News 对应 `RuleCleanerDatasets/agnews.csv`。** 不再默认从 UCI 或 AG News 镜像重建文本。

完成 [环境安装](../docs/SETUP.md) 后，在仓库根目录运行：

```bash
python -m project.prepare_data --dataset sms
python -m project.prepare_data --dataset agnews --skip-nltk
python -m project.prepare_data --dataset imdb --skip-nltk
```

这里的 `python` 应来自已经安装项目依赖的 Python 3.12 虚拟环境。Windows 也可显式使用 `.venv\Scripts\python.exe`，Linux 使用 `.venv/bin/python`。

准备脚本校验作者文件，保留原文、原始行顺序和 `cid` 对应关系，生成实验接口需要的 `sms.csv`、`agnews.csv`、`imdb.csv`，并写入对应 manifest。运行实验时才应用作者的清洗函数。首次替换现有输入时，原 CSV 和来源清单自动备份到 `data/backups/`，原始作者文件保存在 `data/raw/`。

SMS 标签为 `0=ham, 1=spam`。AG News 使用 Sci/Tech 与 Business 二分类，分别映射为 `0` 和 `1`。IMDb 使用 `0=negative, 1=positive`。

作者这两份 CSV 不提供项目所需的独立训练／测试划分。`budget` 模式在清洗后按完整文本分组，固定种子 `20261012`、测试比例约 20%，让重复文本留在同一分区；这是课程项目的划分，不是论文原始实验划分。AG News 当前输入仅来自作者的 60,000 条语料，不再拼接公开镜像的 3,800 条测试数据。

使用作者发布的数据文件，不代表已恢复作者历史数据库读取顺序、反馈样本或完整实验配置，也不代表已重现论文分数。旧结果使用旧数据和划分，只保留作探索记录；新实验必须使用新的输出目录，不能与旧结果拼接曲线。

截至 2026-11-06，三份作者数据在项目划分1下的规模如下。划分2重新随机分配训练与测试文本，用于 SMS / AG News 的稳健性检查，具体数量见 [划分对照](../reports/split_robustness_20261104/README.md)。

| 数据集 | 作者 CSV 行数 | 作者清洗后 | 当前项目训练／测试行数 |
|---|---:|---:|---:|
| SMS | 5,572 | 5,499 | 4,417 / 1,082 |
| AG News | 60,000 | 60,000 | 47,994 / 12,006 |
| IMDb | 50,000 | 50,000 | 39,998 / 10,002 |

2026-10-31 的 SMS / AG News 接入核验记录如下。两个本地仓库的准备后文件哈希一致，逐行文本、类别、作者编号和文件顺序核对通过，46 项检查通过。两种数据分别完成了 `budget`、20 标签、seed 1 的四方法流程检查，修复状态均为 `repaired`。这些运行使用第一版训练设置。当前完整预算实验见 [核心实验结果表](../reports/MAIN_RESULTS.md)。新数据与旧数据大量重合，重新划分不会消除此前查看过测试结果的开发历史。

本次提交的来源记录：

- [SMS manifest](sms_manifest.json)
- [AG News manifest](agnews_manifest.json)

2026-11-06 新增 IMDb，来源为同一作者数据包的 `RuleCleanerDatasets/imdb.csv`，共 50,000 条，`0=negative`、`1=positive` 各 25,000 条。使用作者的 7 条初始规则。全部文本通过作者清洗，课程项目按清洗后完整文本分组，划分为 39,998 条训练样本与 10,002 条测试样本，划分种子为 20261012。

IMDb 作者文件另有 `fold` 字段，准备文件以 `author_fold` 保留，原分组各有 25,000 条。本轮采用上述课程项目划分。可运行 `python -m project.prepare_data --dataset imdb --skip-nltk` 重新准备数据。[IMDb 来源清单](imdb_manifest.json)
