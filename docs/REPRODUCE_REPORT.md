# Run the experiments used in the report and poster

Run these commands from the repository root after following the [installation and data steps](../README.md). Paths beginning with `outputs/review/` are examples for a new run. The paired models within a condition share the same training queries and test texts.

| Report or poster item | Experiment and entry point |
|---|---|
| Fig. 1c, Fig. 2, Tables II and IV, Fig. S1 and poster headline | Three tasks, two grouped splits, five query seeds, four nested budgets. [Paired experiment](../project/run_robustness_extension.py) · [Pooled scores and direction counts](../project/summarize_report_main.py) |
| Figs. 6–7, Appendix B, Fig. S2 and poster SMS panel | Keep the original training messages and change their weak labels, or keep the original labels and add newly covered texts. [Four training conditions and two weightings](../project/run_repair_mechanism.py) · [Post-fit spam and keyword audit](../project/audit_sms_training_labels.py) |
| Fig. 4 and Fig. S6 | Four ways of combining old and new weak labels on AG News and IMDb, with two weighting policies and two text representations. [Ablation](../project/run_downstream_repair_ablation.py) |
| Fig. 5, Table III and Fig. S9 | Audit corrected and newly introduced training-label errors by class and trace the two example texts. [Training-label audit](../project/repair_error_followup.py) |
| Fig. 3, Fig. S8 and poster IMDb panel | Cross the rule votes with original/refitted Snorkel and compare both majority-vote controls. [Six conditions](../project/run_vote_cross.py) · [Independent verifier](../project/verify_vote_cross.py) |
| Fig. S7 | Change the total weight given to weak labels at a fixed budget. [Weight sweep](../project/repair_weight_followup.py) |
| Figs. S3, S4, S5 and Appendix C records | [Query composition](../project/selection_followup.py) · [Fixed-C sensitivity](../project/run_parameter_extension.py) · [Area under the budget curve](../project/summarize_label_efficiency.py) · [IMDb input lengths](../project/audit_token_lengths.py) |

## Restore inputs for historical runs

The main study uses 1,111 archived weak-label, query and MiniLM input files from the [public A2/A3 archive](https://github.com/NathanTong0921/Data-Mining-Course-Project/tree/a2-a3-replay-inputs-v1). Allow about 1 GiB for restoration plus additional disk space for new runs.

In a fresh copy of the submission, run these two commands once from `code/` to connect it to the public repository. An existing Git clone with this `origin` can skip them. No GitHub account is required.

```sh
git init
git remote add origin https://github.com/NathanTong0921/Data-Mining-Course-Project.git
```

Restore the historical inputs:

```sh
python -m project.restore_replay_inputs
```

The follow-up comparisons also use three reference files from the [fixed reference commit](https://github.com/NathanTong0921/Data-Mining-Course-Project/tree/8f4aedc11ab7641b6009211ca2ce728de80665fe). Create `reports/downstream_repair_ablation/` inside `code/`, then download and save each file at the path below.

| Download | Save as, relative to `code/` |
|---|---|
| [model_scores.csv](https://raw.githubusercontent.com/NathanTong0921/Data-Mining-Course-Project/8f4aedc11ab7641b6009211ca2ce728de80665fe/reports/downstream_repair_ablation_20261116/model_scores.csv) | `reports/downstream_repair_ablation/model_scores.csv` |
| [training_transitions.csv](https://raw.githubusercontent.com/NathanTong0921/Data-Mining-Course-Project/8f4aedc11ab7641b6009211ca2ce728de80665fe/reports/downstream_repair_ablation_20261116/training_transitions.csv) | `reports/downstream_repair_ablation/training_transitions.csv` |
| [verification.json](https://raw.githubusercontent.com/NathanTong0921/Data-Mining-Course-Project/8f4aedc11ab7641b6009211ca2ce728de80665fe/reports/downstream_repair_ablation_20261116/verification.json) | `reports/downstream_repair_ablation/verification.json` |

If you separately obtained a complete `RuleCleaner_replay_inputs.zip`, `python -m project.restore_replay_inputs --bundle RuleCleaner_replay_inputs.zip` restores both the historical inputs and these reference files offline.

## Main paired study

The cross-platform launcher runs the six partitions sequentially with query seeds 1–5 and budgets 20, 50, 100 and 150. It stops at the first failed partition. Add `--resume` to continue a matching interrupted run.

```sh
python -m project.run_report_grid main --output outputs/review/a2
python -m project.retry_robustness_infrastructure --input outputs/review/a2 --output outputs/review/a2_retries
python -m project.summarize_robustness_extension --input outputs/review/a2 --retry-index outputs/review/a2_retries/retry_index.json --output outputs/review/a2_report
python -m project.summarize_report_main --input outputs/review/a2_report/paired_changes.csv --output outputs/review/main_tables
```

The A2 summary verifies paired predictions before pooling. The retry step follows the recorded policy for worker-start failures. A timed-out rule repair can remain in the results.

## SMS diagnostics

The historical mechanism study uses one split, three query seeds and the archived SMS and AG News budget runs. The poster’s SMS panel selects the 100-label TF-IDF conditions. The separate training-label audit excludes all queried messages and reports the two spam cohorts by seed. Test-set spam recall comes from the trained classifiers.

```sh
python -m project.run_repair_mechanism --sms-input outputs/sms_budget_v2_random_s123 --agnews-input outputs/agnews_budget_v2_random_s123 --sms-data data/sms.csv --agnews-data data/agnews.csv --output outputs/review/mechanism
python -m project.summarize_repair_mechanism --input outputs/review/mechanism --output outputs/review/mechanism_report
python -m project.audit_sms_training_labels --output outputs/review/sms_training_audit
```

## AG News and IMDb diagnostics

**Four training conditions.** After the full main study above, run the ablation against its matching, independently verified A2 summary. This produces the per-seed scores, four-condition contrasts and weak-label transitions used in Fig. 4 and Fig. S6.

```sh
python -m project.run_downstream_repair_ablation --source outputs/review/a2 --a2-report outputs/review/a2_report --output outputs/review/ablation --report outputs/review/ablation_tables
```

**Fresh 100-label follow-up.** The vote, error and source-weight studies used a separate rerun on two tasks, two splits and five seeds. First generate the four fresh input directories.

```sh
python -m project.run_report_grid followup --output outputs/review/followup_a2
```

Run the analyses on those same four directories. `compare_followup_endpoints` checks the rerun against the archived comparison. The error audit writes the class-level counts and the two examples to `error_cells.csv` and `error_cases.json`. The vote-cross verifier independently reconstructs the six conditions.

```sh
python -m project.compare_followup_endpoints --source outputs/review/followup_a2 --output outputs/review/followup_tables/endpoint_comparison.csv
python -m project.repair_error_followup --source outputs/review/followup_a2 --report outputs/review/followup_tables
python -m project.repair_weight_followup --source outputs/review/followup_a2 --output outputs/review/weights --report outputs/review/followup_tables
python -m project.run_vote_cross --source outputs/review/followup_a2 --output outputs/review/votes --report outputs/review/vote_tables
python -m project.summarize_vote_cross --report outputs/review/vote_tables
python -m project.verify_vote_cross --source outputs/review/followup_a2 --input outputs/review/votes --report outputs/review/vote_tables
```

**Recreate the reported vote-swap means.** Download the [original 120 per-condition scores](https://raw.githubusercontent.com/NathanTong0921/Data-Mining-Course-Project/8f4aedc11ab7641b6009211ca2ce728de80665fe/reports/vote_cross/scores.csv). Create `reports/vote_cross/` inside `code/` and save the download as `reports/vote_cross/scores.csv`. To regenerate the arm means and contrasts in Figs. 3 and S8, run:

```sh
python -m project.summarize_vote_cross --scores reports/vote_cross/scores.csv --report outputs/review/published_votes
```

The vote-cross archive contains per-condition scores. Fresh optimization can yield different results. Use the verifier above to check a new run against its own votes and predictions. For the main paired study, the [prediction check](../README.md#3-run-the-code) uses the original test predictions.

## Acquisition, regularization, label efficiency and text length

**Acquisition and label efficiency.** These commands recompute the appendix summaries from the included score records. Fig. S3 counts the 130 acquisitions after the shared first 20 and evaluates Direct using all 150 labels. Fig. S5 uses the A2 random-query curves.

```sh
python -m project.selection_followup --source reports/active_extension --report outputs/review/selection
python -m project.summarize_label_efficiency --input A1=reports/active_extension/model_scores.csv --input A2=reports/robustness_extension/model_scores.csv --output outputs/review/efficiency
```

To generate fresh A1 runs for the two tasks in its summary, run:

```sh
python -m project.run_active_extension --dataset sms --data data/sms.csv --output outputs/review/active/sms
python -m project.run_active_extension --dataset agnews --data data/agnews.csv --output outputs/review/active/agnews
python -m project.summarize_active_extension --sms-input outputs/review/active/sms --agnews-input outputs/review/active/agnews --output outputs/review/active_tables
```

The defaults above run random, disagreement-plus-diversity and uncertainty sampling at four budgets and five query seeds. Additional stratified and oracle controls have separate entry points. For SMS and AG News see `python -m project.run_sampling_revision --help`. For IMDb see `python -m project.run_imdb_sampling_completion --help` and choose `--stage active` or `--stage sampling`. Oracle controls use privileged labels and are summarized separately from budget-feasible policies.

**Fixed-C study.** Use the restored supervision and frozen vectors to refit the classifiers at three fixed regularization settings. The independent check compares the saved predictions and metrics.

```sh
python -m project.run_parameter_extension --output outputs/review/a3 --report outputs/review/a3_tables
python -m project.verify_parameter_extension --input outputs/review/a3 --report outputs/review/a3_tables --read-only
```

**IMDb length check.** Use the encoder environment and fixed tokenizer snapshot described in [SETUP](SETUP.md). The audit counts tokens before truncation on the cleaned texts and records the share above 256 tokens, separately for each partition and the full corpus. It uses the tokenizer only.

```sh
python -m project.audit_token_lengths --data data/imdb.csv --split outputs/imdb_budget_v2_random_s123/split.json --tokenizer outputs/models/all-MiniLM-L6-v2/tokenizer.json --output outputs/review/imdb_token_lengths.json
```
