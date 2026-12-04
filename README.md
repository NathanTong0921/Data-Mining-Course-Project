# Repair Labeling Rules or Train Classifiers? Text Classification under a Limited Annotation Budget

This repository trains and compares text classifiers using human labels, original labeling rules and repaired rules on SMS, AG News and IMDb. Start with the SMS example below to check your installation. To reproduce a particular table or figure, use the [experiment commands](docs/REPRODUCE_REPORT.md).

## 1. Install dependencies

Run all commands from the directory containing this README and `requirements.txt` (the `code/` directory in the extracted submission, or the root of a Git clone). Use Git and Python 3.12. **Apple Silicon users** should follow the [native PyTorch and CBC setup](docs/PLATFORM_SETUP.md) and continue at section 2. For Windows and Linux, create and activate a virtual environment as shown below.

**Windows PowerShell**

```powershell
$env:PYTHONUTF8 = '1'
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
New-Item -ItemType Directory -Force .test_artifacts | Out-Null
$env:TEMP = (Resolve-Path .test_artifacts).Path
$env:TMP = $env:TEMP
```

**Linux (Bash)**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Install the authors' Snorkel fork before installing the [pinned requirements](project/requirements.txt). These commands install the CPU environment for rule repair, label aggregation and logistic regression.

```sh
git clone https://github.com/JayLi2018/snorkel.git vendor/snorkel
git -C vendor/snorkel checkout 57399e9249ea7a6d621151cc83b06bb1fef6e914
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
```

Rule repair uses PuLP and a working CBC executable for the host architecture. This solver check should print `Optimal`. For experiments that encode text with frozen MiniLM, use the separate [encoder environment and pinned model](docs/SETUP.md).

```sh
python -c "import pulp as p; s=p.PULP_CBC_CMD(msg=False); s.tmpDir='.'; m=p.LpProblem('check', p.LpMinimize); x=p.LpVariable('x',lowBound=1,cat='Integer'); m += x; print(p.LpStatus[m.solve(s)])"
```

## 2. Download and prepare the full datasets

The following commands retrieve the complete inputs from the [RuleCleaner authors’ Zenodo release](https://zenodo.org/records/15589178), check the source files and write the prepared CSVs and their manifests under `data/`. The SMS command also installs the NLTK `words` and `stopwords` resources used by all three tasks.

```sh
python -m project.prepare_data --dataset sms
python -m project.prepare_data --dataset agnews --skip-nltk
python -m project.prepare_data --dataset imdb --skip-nltk
```

| Task | Source CSV | Prepared file | Source rows | After cleaning |
|---|---|---|---:|---:|
| SMS, ordinary message / spam | `spam.csv` | `data/sms.csv` | 5,572 | 5,499 |
| AG News, science and technology / business | `agnews.csv` | `data/agnews.csv` | 60,000 | 60,000 |
| IMDb, negative / positive review | `imdb.csv` | `data/imdb.csv` | 50,000 | 50,000 |

The [data guide](data/README.md) covers manual download, input verification, labels and grouped train/test splits.

## 3. Run the code

**Train from the public data.** This example uses the complete cleaned SMS corpus, one split, one query seed and 50 human labels. Use a new output directory for each run.

```sh
python -X utf8 -m project.run_budget_v2 --dataset sms --data data/sms.csv --budgets 50 --seeds 1 --output outputs/sms_50_seed1
```

Open `outputs/sms_50_seed1/SUMMARY.md` for the four test scores and `status.json` for the repair outcome. To run another task, change the dataset, CSV and output directory together.

**Regenerate the report’s main table and the poster’s direction counts** from the paired records included in `reports/`. This step needs only Python and takes no new labels.

```sh
python -m project.summarize_report_main --output outputs/report_main
```

The command writes `scores_by_budget.csv` and `repair_direction_counts.csv`.

**Run the full main study.** Prepare the three datasets and [restore the historical inputs from the public repository](docs/REPRODUCE_REPORT.md#restore-inputs-for-historical-runs). Then run the six dataset/split combinations from this directory.

```sh
python -m project.run_report_grid main --output outputs/review/a2
python -m project.retry_robustness_infrastructure --input outputs/review/a2 --output outputs/review/a2_retries
python -m project.summarize_robustness_extension --input outputs/review/a2 --retry-index outputs/review/a2_retries/retry_index.json --output outputs/review/a2_report
python -m project.summarize_report_main --input outputs/review/a2_report/paired_changes.csv --output outputs/review/main_tables
```

This workflow uses all records after cleaning, two splits per task, five query seeds, and four budgets. It reuses verified historical supervision for 60 of the 120 conditions and runs rule repair for the other 60. If training is interrupted, repeat the grid command with `--resume`. The [experiment guide](docs/REPRODUCE_REPORT.md) lists the separate inputs and commands for the poster’s SMS and IMDb panels.

**Optional check of the original test predictions.** If you have a separate copy of `RuleCleaner_test_predictions.zip`, place it in this directory. With the three datasets prepared and the experiment environment active, the following command recomputes the scores from those saved predictions.

```sh
python -m project.verify_report_predictions --bundle RuleCleaner_test_predictions.zip --output outputs/review/prediction_check
```

**Run the tests** from the activated project environment.

```sh
python -X utf8 -m unittest discover -s tests -p "test_*.py" -v
```

The course experiment code is in [project/](project/). The rule-repair implementation in [rulecleaner_src/](rulecleaner_src/) comes from the [RuleCleaner authors' pinned commit](https://github.com/chenjie-li-cs/RuleCleanerKDD25/tree/6b4defc362bf1f15938bc704a4aaea4ff4068c82).
