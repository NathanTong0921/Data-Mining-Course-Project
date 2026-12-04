# Repair Labeling Rules or Train Classifiers?

**Text Classification under a Limited Annotation Budget · AIAA 3111 · Group 22**

Train logistic regression on the same queried labels in three ways. **Direct** uses gold labels alone. **Weak+Gold** adds weak labels generated from the original rules by Snorkel. **Repair+Gold** uses the gold labels to edit the rules with RuleCleaner, fits Snorkel to the new votes, and trains on the resulting weak labels and the same gold labels. A separate pair of scores measures Snorkel’s own predictions on the test set.

## Install

Run the commands from the repository root. Install Git and Python 3.12. On macOS or Linux, create the project environment with

~~~sh
python3.12 -m venv .venv
source .venv/bin/activate
~~~

On **Apple Silicon**, use a native arm64 Python and install the native solver with Homebrew. The experiment automatically picks up this CBC from your PATH.

~~~sh
brew install cbc
cbc -stop
~~~

On **Windows PowerShell**, create and activate the environment with

~~~powershell
$env:PYTHONUTF8 = '1'
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
~~~

Then install the experiment dependencies, including the Snorkel fork used in the RuleCleaner experiments.

~~~sh
python -m pip install -r requirements.txt
~~~

Windows and Linux use the CBC supplied with PuLP by default. Set the environment variable `RULECLEANER_CBC` to the executable path to use another compatible CBC binary.

## Prepare the full data

The commands download the CSV files from the [RuleCleaner Zenodo release](https://zenodo.org/records/15589178). Run the SMS command first to install the NLTK word lists shared by all three tasks. To run just the SMS example, only the first command is needed.

~~~sh
python -m project.prepare_data --dataset sms
python -m project.prepare_data --dataset agnews --skip-nltk
python -m project.prepare_data --dataset imdb --skip-nltk
~~~

For a manual download, extract `RuleCleanerDatasets.zip` from Zenodo, then supply the matching CSV with `--author-file`, for example `python -m project.prepare_data --dataset sms --author-file RuleCleanerDatasets/spam.csv`.

| Task | Author CSV | Source texts | Texts after cleaning |
| --- | --- | ---: | ---: |
| SMS spam detection | `spam.csv` | 5,572 | 5,499 |
| AG News, business vs. science and technology | `agnews.csv` | 60,000 | 60,000 |
| IMDb sentiment | `imdb.csv` | 50,000 | 50,000 |

## First experiment

This command runs two successive annotation budgets on the complete SMS corpus with TF-IDF. It trains and evaluates each method, then draws the budget curves. Choose a new output directory for each study.

~~~sh
python -m project.study --datasets sms --splits 20261012 --seeds 1 --budgets 20 50 --output outputs/sms_example
~~~

Open `outputs/sms_example/summary/scores_by_budget.csv` for the mean scores and `summary/repair_gain_random.png` for the incremental gain from repair. The `runs/sms/20261012/random/` subdirectory contains `scores.csv` by seed and budget, paired predictions, rule-repair status, query IDs and timings. Scores in the CSVs are on a 0–1 scale. The plots express macro-F1 differences in percentage points.

## Main study and follow-up experiments

The default study uses three tasks, two grouped 80/20 splits, five query seeds and four nested budgets (20, 50, 100, 150). Duplicate cleaned texts stay together. The classifier shares the same queries, regularization setting and test texts across training routes. A repair timeout or an infeasible optimization records a fallback to the original rules for that condition.

~~~sh
python -m project.study --output outputs/main_tfidf
~~~

For both representations, install the separate encoder environment and use the full two-representation command in the [experiment guide](docs/EXPERIMENTS.md). The guide also covers acquisition policies, label changes, Snorkel vote swaps, source weighting, fixed-C sensitivity, label efficiency and runtime. Each analysis takes an explicitly named experiment directory as its input.

The [project result plots and summary tables](reports/) retain their original filenames. Each new study writes its own scores and figures under the output directory you specify.

The initial rules and the binary MILP and tree-repair methods are adapted from [Li et al., RuleCleaner (KDD 2025)](https://github.com/chenjie-li-cs/RuleCleanerKDD25/tree/6b4defc362bf1f15938bc704a4aaea4ff4068c82).
