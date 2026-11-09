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

作者的 SMS、AG News CSV 不提供本项目所需的独立训练／测试划分；IMDb 的原始 fold 作为来源字段保留。项目按完整清洗文本分组，使用划分种子 20261012 和 20261104、测试比例约 20%，让重复文本留在同一侧。两次划分覆盖同一批语料；这是课程评估划分，不是论文原始配置。AG News 只使用作者的 60,000 条，不拼接镜像测试数据。

使用作者发布的数据文件，不代表已恢复作者历史数据库读取顺序、反馈样本或完整实验配置，也不代表已重现论文分数。旧结果使用旧数据和划分，只保留作探索记录；新实验必须使用新的输出目录，不能与旧结果拼接曲线。

当前两个分组划分的实际规模从通过 A2 核验的 split.json 读取。划分 1／2 的种子分别为 20261012／20261104。

| 数据集 | 作者行数 | 清洗后 | 划分 1 训练／测试 | 划分 2 训练／测试 |
| --- | --- | --- | --- | --- |
| SMS | 5572 | 5499 | 4,417 / 1,082 | 4,413 / 1,086 |
| AG News | 60000 | 60000 | 47,994 / 12,006 | 48,002 / 11,998 |
| IMDb | 50000 | 50000 | 39,998 / 10,002 | 40,009 / 9,991 |

2026-10-31 的 SMS / AG News 接入核验记录如下。两个本地仓库的准备后文件哈希一致，逐行文本、类别、作者编号和文件顺序核对通过，46 项检查通过。两种数据分别完成了 `budget`、20 标签、seed 1 的四方法流程检查，修复状态均为 `repaired`。这些运行使用第一版训练设置。当前完整预算实验见 [核心实验结果表](../reports/MAIN_RESULTS.md)。新数据与旧数据大量重合，重新划分不会消除此前查看过测试结果的开发历史。

本次提交的来源记录：

- [SMS manifest](sms_manifest.json)
- [AG News manifest](agnews_manifest.json)

2026-11-06 新增 IMDb，来源为同一作者数据包的 `RuleCleanerDatasets/imdb.csv`，共 50,000 条，`0=negative`、`1=positive` 各 25,000 条。使用作者的 7 条初始规则。全部文本通过作者清洗，课程项目按清洗后完整文本分组，划分为 39,998 条训练样本与 10,002 条测试样本，划分种子为 20261012。

IMDb 作者文件另有 `fold` 字段，准备文件以 `author_fold` 保留，原分组各有 25,000 条。当前实验使用上述两个课程分组划分；前段 39,998／10,002 是 Nov6 原划分的历史规模。可运行 `python -m project.prepare_data --dataset imdb --skip-nltk` 重新准备数据。[IMDb 来源清单](imdb_manifest.json)
