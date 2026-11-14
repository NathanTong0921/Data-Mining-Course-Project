# 安装与统一预算实验

运行 A2 或 A3 前请先[恢复历史输入](NEXT_STEPS.md#恢复-a2-和-a3-的历史输入)。两个入口共用已归档的历史缓存和 MiniLM 向量。

以下命令在本仓库根目录运行，需要 **Git、Python 3.12 和下载依赖的网络连接**。本指南创建新环境，不需要复制其他电脑的 `.venv`。实验适配层直接读取 CSV，不需要配置 PostgreSQL。

第一次运行使用 `project.run_budget_v2` 的 SMS 小实验，检查环境、数据和预算接口。当前 A1–A4 扩展入口、缓存要求及重跑顺序见 [NEXT_STEPS](NEXT_STEPS.md)，结果见 [当前证据](../reports/evidence_extension_20261110/README.md)。原 `project.run_experiments` 保留第一版及论文反馈检查入口。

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

根目录 `requirements.txt` 会安装核心依赖及 `vendor/snorkel` 的可编辑版本。**不要用普通 `pip install snorkel` 替代作者分支**，本项目调用了该分支特有接口。规则修复、Snorkel 和逻辑回归使用 CPU Torch。冻结 MiniLM 的编码环境单独安装，见本文后面的表示对照步骤。

准备作者 Zenodo 数据包中的 SMS 数据及 NLTK 词表，然后运行检查：

```powershell
New-Item -ItemType Directory -Path '.test_artifacts' -Force | Out-Null
$env:TEMP = (Resolve-Path -LiteralPath '.test_artifacts').Path
$env:TMP = $env:TEMP
& '.\.venv\Scripts\python.exe' -X utf8 -m project.prepare_data --dataset sms
& '.\.venv\Scripts\python.exe' -X utf8 -m unittest discover -s tests -p 'test_*.py' -v
```

运行一次端到端小实验，使用一个尚不存在的输出目录：

```powershell
& '.\.venv\Scripts\python.exe' -X utf8 -m project.run_budget_v2 --dataset sms --budgets 50 --seeds 1 --data data/sms.csv --output outputs/my_sms_budget_v2_b50_s1
```

这条命令使用作者 SMS 数据的固定训练／测试划分，只查询 50 个训练标签。三种有查询方法共享这些标签；选参也仅使用它们。**这是单个预算和种子的开发实验，不能支撑稳定优劣结论。** 输出非空时程序拒绝覆盖；下次换一个目录名，保留旧记录。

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
.venv/bin/python -X utf8 -m project.run_budget_v2 --dataset sms --budgets 50 --seeds 1 --data data/sms.csv --output outputs/my_sms_budget_v2_b50_s1
```

已有同名目录时，请先确认其内容，不要覆盖或删除已有实验。可换一个新的环境/输出目录，但需要相应修改后续命令中的路径。

## 小实验的结果怎么看

在 `outputs/my_sms_budget_v2_b50_s1/` 中先看两项：

1. `SUMMARY.md`：四方法结果表及两个规则修改案例；第一遍只看这份即可。
2. `status.json`：`status` 是否为 `completed`，以及 `repair_statuses`。完成流程不等于全部修复目标实现，也不等于分类效果提高。

需要追查具体过程时，再查看：

| 文件 | 它回答的问题 |
|---|---|
| `config.json` | 实际使用了什么数据、设置、版本？ |
| `seed_1/query_ledger.jsonl` | 首次查询了哪些样本，累计花了多少标签？ |
| `seed_1/budget_50/repair.json` | 求解是否成功、目标实现多少、是否回退？ |
| `seed_1/budget_50/C_selection.json` | 预算内交叉验证怎样选择 C，是否因数据不足回退？ |
| `seed_1/budget_50/repair_execution/target.npy` | 在修复前冻结的完整规则输出目标是什么？ |
| `split.json` | 哪些样本用于训练与测试，重复文本如何隔离？ |

弱标签缓存和逐样本预测用于审计与分析，不要求第一次运行就逐个阅读。完整输出保留在本地；用于分享的汇总经过检查后另存到 `reports/`。

## 完整预算曲线

完整三策略选样已由独立 `project.run_active_extension` 入口和汇总器完成，见 [A1](../reports/active_extension_20261110/README.md)。旧 `project.run_selection_v3` 和 SMS 单种子 20／50 报告保留为历史先导。原 TF-IDF 参数敏感性及覆盖／权重机制消融保留其原范围；新增 A3 见 [参数扩展](../reports/parameter_extension_20261110/README.md)。各入口使用自己的汇总器，不能混用 v2 汇总器。

当前 A2 已完成作者 SMS、AG News 和 IMDb 的两个分组划分、20／50／100／150 预算、query seed 1–5。下方 `summarize_budget_v2` 命令仍是基础 v2 的历史三种子网格入口；当前 A2 使用独立扩展和汇总命令，见 [NEXT_STEPS](NEXT_STEPS.md)。

新跑完整网格后，使用 `project.summarize_budget_v2 --input 完整运行目录 --output 全新报告目录` 生成跨种子统计与曲线。默认校验四个预算和三个种子；先导实验等其他网格需要显式指定 `--expected-budgets`、`--expected-seeds`。`project.compare_budget_v2` 对两次完成的网格生成并列比较，并校验源码/协议一致。这些命令不训练模型或查询标签。具体命令见 [补充实验重跑](NEXT_STEPS.md)。

## AG News、IMDb 与依赖记录

准备 AG News 时，若 SMS 步骤已下载 NLTK 资源，可以跳过重复下载：

```powershell
& '.\.venv\Scripts\python.exe' -X utf8 -m project.prepare_data --dataset agnews --skip-nltk
& '.\.venv\Scripts\python.exe' -X utf8 -m project.prepare_data --dataset imdb --skip-nltk
```

Linux 将解释器改为 `.venv/bin/python`。AG News 使用作者 Zenodo 文件中的 Business/Sci-Tech 二分类，共 60,000 条。IMDb 包含 50,000 条影评，正负各半。原文和文件行顺序保留，运行时按清洗后完整文本分组划分约 80%/20% 训练／测试集。IMDb 原始 fold 以 `author_fold` 保留，本项目采用课程分组划分。准备脚本写入来源 manifest，并备份被替换的输入。数据版本及划分随每次运行记录。[数据说明](../data/README.md)

`project/requirements.txt` 列出核心固定版本；`project/requirements-lock.txt` 是历史 Windows 环境记录，不代表 Linux 已验证的锁文件。一次新环境安装成功后，可保存自己的依赖记录到不提交的输出目录：

```powershell
& '.\.venv\Scripts\python.exe' -m pip freeze | Out-File -FilePath 'outputs/my_sms_budget_v2_b50_s1/requirements-resolved.txt' -Encoding utf8
```

## 哪些脚本需要额外的历史文件

- `project.run_suite` 是历史四组实验的固定调度器，会使用固定的 `outputs/` 子目录并记录源码快照；它不是本指南推荐的默认重跑入口。
- `project.summarize_results` 需要对应布局的完整实验结果；精选 `reports/` 不能代替全部输入。
- `project.replay_class_balanced`、`project.classifier_stability`、`project.stability_repairs` 需要历史查询账本、划分和弱标签缓存。源码仓库没有携带完整历史 `outputs/`，因此刚克隆后不能直接重放这些任务。

旧服务器搬运包、打包程序和专用重放脚本保留在原工作目录，未纳入这个源码仓库。需要复查历史诊断时，应向团队取得相应完整归档；对新克隆仓库，按本文的环境、数据、小实验步骤开始。

## 冻结 MiniLM 编码环境

编码器使用固定的 `sentence-transformers/all-MiniLM-L6-v2` 快照，版本为 `c9745ed1d9f207416be6d2e6f8de32d1f16199bf`。编码输入只含文本，使用最多 256 个 token、掩码均值池化、L2 归一化和 384 维 float32 向量。规则与逻辑回归继续使用上面的 Python 3.12 课程环境。

本机已运行的编码环境为 Python 3.13.5、torch 2.6.0+cu124、transformers 4.53.2、numpy 2.3.1。下面在仓库根目录创建独立编码环境，固定该环境实际使用的核心版本。GPU 方案需要兼容 CUDA 12.4 的 NVIDIA 驱动。CPU 方案可将 Torch 的索引改为 `https://download.pytorch.org/whl/cpu`，编码命令使用 `--device cpu`。

```powershell
py -3.13 -m venv .venv-encoder
$encoderPy = (Resolve-Path -LiteralPath '.\.venv-encoder\Scripts\python.exe').Path
$coursePy = (Resolve-Path -LiteralPath '.\.venv\Scripts\python.exe').Path
& $encoderPy -m pip install --upgrade pip
& $encoderPy -m pip install 'torch==2.6.0' --index-url https://download.pytorch.org/whl/cu124
& $encoderPy -m pip install 'numpy==2.3.1' 'transformers==4.53.2' 'tokenizers==0.21.2' 'huggingface-hub==0.33.4' 'safetensors==0.5.3'
& $encoderPy -m pip check

& $encoderPy -c "from huggingface_hub import snapshot_download; from project.encode_minilm import ASSET_SHA256, MODEL_ID, REVISION; print(snapshot_download(repo_id=MODEL_ID, revision=REVISION, allow_patterns=list(ASSET_SHA256), local_dir='outputs/models/all-MiniLM-L6-v2'))"
$modelDir = (Resolve-Path -LiteralPath 'outputs/models/all-MiniLM-L6-v2').Path
& $encoderPy -c "from pathlib import Path; from project.encode_minilm import verify_snapshot; verify_snapshot(Path('outputs/models/all-MiniLM-L6-v2')); print('Pinned encoder assets verified')"
```

下载命令仅获取代码列出的九个必需文件，包含 `model.safetensors`、tokenizer 配置和池化配置。首次下载需要网络，之后编码器使用本地文件并核对全部 SHA256。模型文件位于 Git 忽略的 `outputs/` 中。参数与文件哈希见 [编码器代码](../project/encode_minilm.py) 和 [表示协议](../project/representation_protocol.json)。

下面所有命令都在同一个 PowerShell 会话与仓库根目录执行。更换会话时重新设置 `$coursePy`、`$encoderPy` 和 `$modelDir`。原机已有环境可将变量指向已有解释器和通过相同哈希核验的模型目录。

## 复查冻结 MiniLM 的表示对照

先用当前源码运行两份完整基线，输出可命名为 `outputs/sms_v2_NEW` 和 `outputs/agnews_v2_NEW`。命令见 [完整基线入口](NEXT_STEPS.md#新环境需要先跑基线时)。再生成向量和下游对照。

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
foreach ($d in 'sms','agnews') {
    & $encoderPy -X utf8 -m project.encode_minilm --data "data/$d.csv" --split "outputs/${d}_v2_NEW/split.json" --model $modelDir --output "outputs/vectors_NEW/$d" --device cuda
    if ($LASTEXITCODE -ne 0) { throw "Encoding failed for $d" }
}
& $coursePy -X utf8 -m project.run_representation --sms-input outputs/sms_v2_NEW --agnews-input outputs/agnews_v2_NEW --sms-data data/sms.csv --agnews-data data/agnews.csv --sms-vectors outputs/vectors_NEW/sms --agnews-vectors outputs/vectors_NEW/agnews --output outputs/representation_NEW
if ($LASTEXITCODE -ne 0) { throw 'Classifier run failed' }
& $coursePy -X utf8 -m project.summarize_representation --input outputs/representation_NEW --output reports/representation_NEW
```

此处输出 148 份预测，其中 74 份 TF-IDF 预测须逐条匹配基线。报告目录由汇总器生成。各输出名中的 `NEW` 应替换为本次的新后缀。

## IMDb 端到端实验

本节是基础三种子、单划分流程，便于准备和核验历史接口。当前两划分、五种子 A2 另见 [NEXT_STEPS](NEXT_STEPS.md)，不要直接把下列旧入口改为五种子并沿用旧汇总器。

准备好两个环境、NLTK 语料和固定编码器后，依次执行以下步骤。每条命令失败时先解决报错，再继续后面的步骤。首次准备 NLTK 可运行不带 `--skip-nltk` 的数据准备命令。

```powershell
& $coursePy -X utf8 -m project.prepare_data --dataset imdb --skip-nltk
& $coursePy -X utf8 -m project.run_budget_v2 --dataset imdb --budgets 20 50 100 150 --seeds 1 2 3 --data data/imdb.csv --output outputs/imdb_budget_NEW
if ($LASTEXITCODE -ne 0) { throw 'Budget run failed' }
& $encoderPy -X utf8 -m project.encode_minilm --data data/imdb.csv --split outputs/imdb_budget_NEW/split.json --model $modelDir --output outputs/imdb_vectors_NEW --device cuda
if ($LASTEXITCODE -ne 0) { throw 'Encoding failed' }
& $coursePy -X utf8 -m project.run_representation --dataset imdb --input outputs/imdb_budget_NEW --data data/imdb.csv --vectors outputs/imdb_vectors_NEW --output outputs/imdb_representation_NEW
if ($LASTEXITCODE -ne 0) { throw 'Representation run failed' }
& $coursePy -X utf8 -m project.run_snorkel_holdout --source outputs/imdb_budget_NEW --data data/imdb.csv --output outputs/imdb_snorkel_NEW
if ($LASTEXITCODE -ne 0) { throw 'Snorkel prediction failed' }
& $coursePy -X utf8 -m project.summarize_extension --source outputs/imdb_budget_NEW --representation outputs/imdb_representation_NEW --snorkel outputs/imdb_snorkel_NEW --data data/imdb.csv --output reports/imdb_NEW
```

完成后，`reports/imdb_NEW/summary_by_budget.csv` 给出三个种子的均值和样本标准差，`paired_changes.csv` 给出 12 次配对差，`verification.json` 记录 87 份预测及标签集合的核验。三项核心实验结果表的含义及现有结果见 [实验结果索引](RESULTS.md)。

## 重放时的源码与输入要求

预算输出记录实际源码哈希、数据哈希、训练／测试 ID 和查询账本。旧表示／敏感性／Snorkel 入口仍需要匹配版本。当前 A2 显式允许已知历史扩展，并核验实际弱标签、LF 矩阵与预测一致性；A3 分开记录历史与当前指纹，并验证源 C 的预测一致性。不能据此允许任意源码变化或混用缓存。新运行和断点恢复均保留实际版本与输入指纹。

提交到 GitHub 的 `reports/` 是精选证据，原始数据、完整 `outputs/`、模型和向量缓存由下载或运行生成。`status.json` 为 `completed` 才能作为后续输入，失败或未完成目录应单独诊断。运行过程中保留源码状态，使用新目录保存下一次实验。
