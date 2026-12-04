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
| Figs. S3, S4, S5 and §6 | [Query composition](../project/selection_followup.py) · [Fixed-C sensitivity](../project/run_parameter_extension.py) · [Area under the budget curve](../project/summarize_label_efficiency.py) · [IMDb input lengths](../project/audit_token_lengths.py) |

## Restore inputs for historical runs

The original weak labels, query records and MiniLM vectors for the paired study are in the [A2/A3 input archive](https://github.com/NathanTong0921/Data-Mining-Course-Project/tree/a2-a3-replay-inputs-v1). Allow about 1 GiB of free disk space for restoration and additional space for new runs. The AG News and IMDb follow-up also compares its inputs against three frozen reference files from the [team's recorded experiment](https://github.com/NathanTong0921/Data-Mining-Course-Project/tree/8f4aedc11ab7641b6009211ca2ce728de80665fe/reports/downstream_repair_ablation_20261116). Both restore commands verify file hashes and require course repository read access when fetching from GitHub.

For an extracted course ZIP without Git metadata, first run the following two commands in the directory containing the README. A clone of the course repository already has the required remote.

```sh
git init
git remote add origin https://github.com/NathanTong0921/Data-Mining-Course-Project.git
```

```sh
python -m project.restore_replay_inputs
python -m project.restore_followup_reference
```

## Main paired study

The commands below use PowerShell for the nested loops. The equivalent six individual Python commands work in other shells. The archived runs use seeds 1–5 and budgets 20, 50, 100 and 150 by default.

```powershell
foreach ($dataset in 'sms','agnews','imdb') {
    foreach ($split in 20261012,20261104) {
        python -m project.run_robustness_extension --dataset $dataset --split-seed $split --output "outputs/review/a2/${dataset}_${split}"
        if ($LASTEXITCODE -ne 0) { throw "A2 failed for $dataset / $split" }
    }
}
python -m project.retry_robustness_infrastructure --input outputs/review/a2 --output outputs/review/a2_retries
python -m project.summarize_robustness_extension --input outputs/review/a2 --retry-index outputs/review/a2_retries/retry_index.json --output outputs/review/a2_report
python -m project.summarize_report_main --input outputs/review/a2_report/paired_changes.csv --output outputs/review/main_tables
```

The A2 summary verifies paired predictions before pooling. The retry step follows the recorded policy for worker-start failures. A timed-out rule repair can remain in the results. For a short replay, use `--dataset sms --split-seed 20261012 --seeds 1 --budgets 20` and a separate output folder.

## SMS diagnostics

The historical mechanism study uses one split, three query seeds and the archived SMS and AG News budget runs. The poster’s SMS panel selects the 100-label TF-IDF conditions. The separate training-label audit excludes all queried messages and reports the two spam cohorts by seed. Test-set spam recall comes from the trained classifiers.

```sh
python -m project.run_repair_mechanism --sms-input outputs/sms_budget_v2_random_s123_20261102 --agnews-input outputs/agnews_budget_v2_random_s123_20261102 --sms-data data/sms.csv --agnews-data data/agnews.csv --output outputs/review/mechanism
python -m project.summarize_repair_mechanism --input outputs/review/mechanism --output outputs/review/mechanism_report
python -m project.audit_sms_training_labels --output outputs/review/sms_training_audit
```

## AG News and IMDb diagnostics

**Four training conditions.** After the full main study above, run the ablation against its matching, independently verified A2 summary. This produces the per-seed scores, four-condition contrasts and weak-label transitions used in Fig. 4 and Fig. S6.

```sh
python -m project.run_downstream_repair_ablation --source outputs/review/a2 --a2-report outputs/review/a2_report --output outputs/review/ablation --report outputs/review/ablation_tables
```

**Fresh 100-label follow-up.** The vote, error and source-weight studies used a separate rerun on two tasks, two splits and five seeds. First generate the four fresh input directories.

```powershell
foreach ($dataset in 'agnews','imdb') {
    foreach ($split in 20261012,20261104) {
        python -m project.run_robustness_extension --dataset $dataset --split-seed $split --seeds 1 2 3 4 5 --budgets 100 --force-fresh --output "outputs/review/followup_a2/${dataset}_${split}"
        if ($LASTEXITCODE -ne 0) { throw "Follow-up failed for $dataset / $split" }
    }
}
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

## Acquisition, regularization, label efficiency and text length

**Acquisition and label efficiency.** These two commands recompute the appendix summaries from the A1 and A2 score records already in the repository. Fig. S3 counts the 130 acquisitions after the shared first 20 and evaluates Direct using all 150 labels. Fig. S5 uses the A2 random-query curves. Instructions for generating new acquisition runs are in the [A1 experiment guide](../reports/active_extension_20261110/README.md).

```sh
python -m project.selection_followup --source reports/active_extension_20261110 --report outputs/review/selection
python -m project.summarize_label_efficiency --input A1=reports/active_extension_20261110/model_scores.csv --input A2=reports/robustness_extension_20261110/model_scores.csv --output outputs/review/efficiency
```

**Fixed-C study.** Use the restored supervision and frozen vectors to refit the classifiers at three fixed regularization settings. The independent check compares the saved predictions and metrics.

```sh
python -m project.run_parameter_extension --output outputs/review/a3 --report outputs/review/a3_tables
python -m project.verify_parameter_extension --input outputs/review/a3 --report outputs/review/a3_tables --read-only
```

**IMDb length check.** Use the encoder environment and fixed tokenizer snapshot described in [SETUP](SETUP.md). The audit counts tokens before truncation on the cleaned texts and records the share above 256 tokens, separately for each partition and the full corpus. It uses the tokenizer only.

```sh
python -m project.audit_token_lengths --data data/imdb.csv --split outputs/imdb_budget_v2_random_s123_20261106/split.json --tokenizer outputs/models/all-MiniLM-L6-v2/tokenizer.json --output outputs/review/imdb_token_lengths.json
```
