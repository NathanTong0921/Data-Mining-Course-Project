# 安装与第一次小实验

以下命令在本仓库根目录运行，需要 **Git、Python 3.12 和下载依赖的网络连接**。本指南创建新环境，不需要复制其他电脑的 `.venv`。实验适配层直接读取 CSV，不需要配置 PostgreSQL。

当前可直接运行的是第一版预算流程。先用它理解输入、查询和结果；统一新设置的任务见 [NEXT_STEPS.md](NEXT_STEPS.md)。

## Windows / PowerShell

仓库发布后，可先在自己选择的父目录克隆：

```powershell
git clone https://github.com/NathanTong0921/Data-Mining-Course-Project.git
Set-Location -LiteralPath '.\Data-Mining-Course-Project'
```

如果已经在本仓库目录中，不要再次克隆。以下以没有 `.venv` 和 `vendor/snorkel` 的新副本为例：

```powershell
$env:PYTHONUTF8 = '1'
py -3.12 -m venv .venv

git clone https://github.com/JayLi2018/snorkel.git vendor/snorkel
git -C vendor/snorkel checkout 57399e9249ea7a6d621151cc83b06bb1fef6e914

& '.\.venv\Scripts\python.exe' -X utf8 -m pip install --upgrade pip setuptools wheel
& '.\.venv\Scripts\python.exe' -X utf8 -m pip install 'torch==2.5.1' --index-url https://download.pytorch.org/whl/cpu
& '.\.venv\Scripts\python.exe' -X utf8 -m pip install -r requirements.txt
& '.\.venv\Scripts\python.exe' -X utf8 -m pip check
```

根目录 `requirements.txt` 会安装核心依赖及 `vendor/snorkel` 的可编辑版本。**不要用普通 `pip install snorkel` 替代作者分支**，本项目调用了该分支特有接口。先安装 CPU Torch 是为了使用当前 CPU 实验所需的构建；目前不需要 GPU。

准备 SMS 数据及 NLTK 词表，然后运行检查：

```powershell
& '.\.venv\Scripts\python.exe' -X utf8 -m project.prepare_data --dataset sms
& '.\.venv\Scripts\python.exe' -X utf8 -m unittest discover -s tests -p 'test_*.py' -v
```

运行一次端到端小实验，使用一个尚不存在的输出目录：

```powershell
& '.\.venv\Scripts\python.exe' -X utf8 -m project.run_experiments --dataset sms --mode budget --budgets 20 --seeds 1 --data data/sms.csv --output outputs/smoke_sms_budget_v1
```

这条命令使用完整 SMS 数据池，只查询 20 个训练标签。**它是第一版设置下的工程练习，不是采用全部新诊断设置的最终实验。** 输出非空时程序拒绝覆盖；下次换一个目录名，保留旧记录。

## Linux / CPU 服务器

Linux 安装与实验尚未在实际服务器验证，需要先通过依赖检查和小实验。不要将 Windows 环境复制到 Linux。

在新副本的仓库根目录执行：

```bash
export PYTHONUTF8=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3.12 -m venv .venv

git clone https://github.com/JayLi2018/snorkel.git vendor/snorkel
git -C vendor/snorkel checkout 57399e9249ea7a6d621151cc83b06bb1fef6e914

.venv/bin/python -m pip install --upgrade pip setuptools wheel
.venv/bin/python -m pip install 'torch==2.5.1' --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python -c 'import torch; print(torch.__version__); assert torch.version.cuda is None'

.venv/bin/python -X utf8 -m project.prepare_data --dataset sms
.venv/bin/python -X utf8 -m unittest discover -s tests -p 'test_*.py' -v
.venv/bin/python -X utf8 -m project.run_experiments --dataset sms --mode budget --budgets 20 --seeds 1 --data data/sms.csv --output outputs/smoke_sms_budget_v1
```

已有同名目录时，请先确认其内容，不要覆盖或删除已有实验。可换一个新的环境/输出目录，但需要相应修改后续命令中的路径。

## 小实验的结果怎么看

在 `outputs/smoke_sms_budget_v1/` 中先看两项：

1. `status.json`：`status` 是否为 `completed`；这是“流程运行完成”，不是“修复效果更好”。
2. `results.csv`：对照 Weak、Direct、Weak+Gold、Repair+Gold 的 macro-F1 和分类召回。单个种子不能支撑稳定性结论。

需要追查具体过程时，再查看：

| 文件 | 它回答的问题 |
|---|---|
| `config.json` | 实际使用了什么数据、设置、版本？ |
| `seed_1/query_ledger.jsonl` | 首次查询了哪些样本，累计花了多少标签？ |
| `seed_1/budget_20/repair.json` | 求解是否成功、目标实现多少、是否回退？ |
| `split.json` | 哪些样本用于训练与测试，重复文本如何隔离？ |

弱标签缓存和逐样本预测用于审计与分析，不要求第一次运行就逐个阅读。完整输出保留在本地；用于分享的汇总经过检查后另存到 `reports/`。

## 第二个数据集与依赖记录

准备 AG News 时，若 SMS 步骤已下载 NLTK 资源，可以跳过重复下载：

```powershell
& '.\.venv\Scripts\python.exe' -X utf8 -m project.prepare_data --dataset agnews --skip-nltk
```

Linux 将解释器改为 `.venv/bin/python`。AG News 在这里是 Business/Sci-Tech **二分类子集**，不是原始四分类任务。准备脚本会写入数据和来源 manifest；若 manifest 与仓库记录不同，先核对来源和校验和，不要静默替换后混合比较。

`project/requirements.txt` 列出核心固定版本；`project/requirements-lock.txt` 是历史 Windows 环境记录，不代表 Linux 已验证的锁文件。一次新环境安装成功后，可保存自己的依赖记录到不提交的输出目录：

```powershell
& '.\.venv\Scripts\python.exe' -m pip freeze | Out-File -FilePath 'outputs/smoke_sms_budget_v1/requirements-resolved.txt' -Encoding utf8
```

## 哪些脚本需要额外的历史文件

- `project.run_suite` 是历史四组实验的固定调度器，会使用固定的 `outputs/` 子目录并记录源码快照；它不是本指南推荐的默认重跑入口。
- `project.summarize_results` 需要对应布局的完整实验结果；精选 `reports/` 不能代替全部输入。
- `project.replay_class_balanced`、`project.classifier_stability`、`project.stability_repairs` 需要历史查询账本、划分和弱标签缓存。源码仓库没有携带完整历史 `outputs/`，因此刚克隆后不能直接重放这些任务。

旧服务器搬运包、打包程序和专用重放脚本保留在原工作目录，未纳入这个源码仓库。需要复查历史诊断时，应向团队取得相应完整归档；对新克隆仓库，按本文的环境、数据、小实验步骤开始。
