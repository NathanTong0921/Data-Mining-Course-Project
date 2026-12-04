# Running the experiments

Start in the repository root with the three datasets prepared as described in the [README](../README.md). Use a fresh output directory for each command that trains or summarizes a study. Paths in the examples are relative to the repository root.

## Frozen MiniLM and the full study

Create a separate Python 3.13 environment for the encoder. In a second terminal on macOS or Linux, run

~~~sh
python3.13 -m venv .venv-encoder
.venv-encoder/bin/python -m pip install -r requirements-encoder.txt
~~~

In Windows PowerShell use

~~~powershell
py -3.13 -m venv .venv-encoder
.\.venv-encoder\Scripts\python.exe -m pip install -r requirements-encoder.txt
~~~

Return to the **Python 3.12 experiment environment**. The following command downloads the pinned `all-MiniLM-L6-v2` model on first use, encodes each corpus once, trains both representations, and writes the tables and figures. On Windows, replace `.venv-encoder/bin/python` with `.\.venv-encoder\Scripts\python.exe`. CPU is the default. For GPU encoding, install a CUDA-enabled PyTorch 2.6.0 in the encoder environment and add `--device cuda`. An existing copy of the pinned snapshot can be passed with `--model`.

~~~sh
python -m project.study --representations tfidf minilm --encoder-python .venv-encoder/bin/python --output outputs/main
~~~

The two split seeds are 20261012 and 20261104. Each uses query seeds 1–5 and budgets 20, 50, 100 and 150. The feature encoder is frozen, with attention-mask mean pooling, L2 normalization and a 256-token limit. TF-IDF is fitted on the training partition with word unigrams and bigrams. The selected `C` is obtained using only queried labels and TF-IDF, then shared by the three routes and both representations.

For one split use `project.experiment` directly. This example generates weak labels, rule votes, fitted rules and test predictions for one random condition.

~~~sh
python -m project.experiment --dataset imdb --split-seed 20261012 --seeds 1 --budgets 100 --output outputs/imdb_one
~~~

## Coverage, label changes and votes

Each command reads the weak labels, rule votes and queried IDs from the indicated fitting run. The four ablation arms preserve original labels, edit only previously covered labels, add only newly covered texts, or apply the full repair. Post-fit audits on unqueried examples use their reference labels to count corrections and newly introduced errors.

~~~sh
python -m project.mechanism --input outputs/main/runs --datasets sms --splits 20261012 --seeds 1 2 3 --representations tfidf --analyses ablation labels --figures --output outputs/sms_mechanism
python -m project.mechanism --input outputs/main/runs --datasets agnews imdb --budgets 100 --analyses ablation --figures --output outputs/news_review_ablation
~~~

The vote and weight studies use a separate 100-label fit. The vote experiment crosses original and repaired votes with the two fitted Snorkel models and includes majority-vote controls. The weight experiment varies the total weight of the weak-label source.

~~~sh
python -m project.study --datasets imdb agnews --budgets 100 --output outputs/followup
python -m project.mechanism --input outputs/followup/runs --budgets 100 --analyses votes weights labels --figures --output outputs/vote_weight_labels
~~~

## Query policies

The four budgeted acquisition policies share the same first 20 random labels within a seed. Each policy then chooses its own texts. The three training routes share those query IDs within that policy.

~~~sh
python -m project.study --splits 20261012 --policies random direct_uncertainty disagreement_diversity predicted_stratified --output outputs/selection
python -m project.query_composition --input outputs/selection/runs --output outputs/selection_composition
~~~

`predicted_stratified` uses the original rule system’s predictions, including abstentions. `direct_uncertainty` uses the current direct classifier. `disagreement_diversity` combines rule disagreement with distance in TF-IDF space. Two optional oracle controls inspect training ground truth when selecting examples: `oracle_true_stratified` uses the actual classes and `oracle_paper_feedback` samples equal numbers of covered, correctly and incorrectly predicted texts. The output records the additional labels inspected by each oracle.

## Classifier controls, annotation efficiency and runtime

Run the fixed-C experiment on one split directory at a time. It reuses that run’s queried gold and original/repaired supervision while changing the logistic regression penalty. The default sweep covers budgets 50 and 150, seeds 1–3 and `C` values 100, 1,000 and 10,000.

~~~sh
python -m project.parameter_sweep --input outputs/main/runs/agnews/20261012/random --representations minilm --output outputs/agnews_c
~~~

Run the optional fully supervised control or the zero-query original weak-label control independently.

~~~sh
python -m project.full_gold --dataset agnews --reference full-gold --output outputs/agnews_full_gold
python -m project.full_gold --dataset sms --reference weak-only --output outputs/sms_weak_only
~~~

`project.study` writes normalized trapezoidal areas for budget curves with at least two measured budgets. To regenerate the tables and curves from a completed study, or report the measured runtime of a particular split, run

~~~sh
python -m project.summarize --input outputs/main/runs --output outputs/main_tables
python -m project.summarize_cost --input outputs/main/runs/sms/20261012/random --encoder outputs/main/features/sms/vectors --output outputs/sms_cost
~~~

To measure IMDb text length before MiniLM truncation, use the encoder interpreter. The output reports the proportion above 256 tokens for each partition and the whole corpus.

~~~sh
.venv-encoder/bin/python -m project.encode_minilm --data data/imdb.csv --split outputs/main/runs/imdb/20261012/random/split.json --lengths-only --output outputs/imdb_lengths
~~~

## Draw a rule tree

Install [Graphviz](https://graphviz.org/download/), place its `dot` executable on your PATH, and install the optional Python dependency. Feed the renderer a rule from your own fit, or pass `--dataset sms` in place of `--rules` to draw an initial rule.

~~~sh
python -m pip install -r requirements-rule-trees.txt
python -m project.draw_rule --rules outputs/sms_example/runs/sms/20261012/random/seed_1/budget_50/effective_rules.pkl --index 0 --output outputs/sms_rule.png
~~~
