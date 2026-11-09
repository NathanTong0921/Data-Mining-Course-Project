# A2: split and query-seed robustness

The extension evaluates all three tasks on grouped splits 20261012 and 20261104, query seeds 1–5, and budgets 20, 50, 100 and 150. Each split has 20 paired cells; the complete grid has 120. These are dependent evaluations on the same corpora, not 120 independent trials.

`project.run_robustness_extension` preserves all earlier source files. Existing cells retain their recorded paid IDs, C, repaired trees and cached weak labels. Their six LR predictions and direct Snorkel predictions are replayed and required to match the historical predictions exactly. Unknown historical source-code changes fail validation; the four known IMDb/data-support extensions are explicitly fingerprinted, and actual LF matrices, weak labels and predictions are checked for parity. New seeds and the new IMDb split use the same numerical settings as the earlier experiments.

Each cell compares repaired Snorkel with Direct, and Repair+Gold with Weak+Gold and Direct, separately for TF-IDF and frozen MiniLM. The paid-only TF-IDF CV-selected C is shared across both representations, as in the original controlled experiment. A3 separately examines fixed-C sensitivity.

## Running

Run from the repository root after setting up the existing project environment and author datasets. Existing MiniLM exports are required; vectors are verified against model/file/ID/text hashes and reindexed across splits without additional encoder training or label queries.

This extension consumes the completed local runs, not just the small GitHub report tables. Its current input inventory is fixed: `outputs/{sms,agnews}_budget_v2_random_s123_20261102`, `outputs/{sms,agnews}_split_20261104`, `outputs/imdb_budget_v2_random_s123_20261106`, their representation/Snorkel exports, and `outputs/representation_vectors_20261104/{sms,agnews}` plus `outputs/imdb_vectors_20261106`. A fresh checkout must first generate those prerequisites using the [baseline and representation setup](../../docs/SETUP.md), preserving the required output names. The runner checks current source hashes or the explicitly recognized historical extensions and verifies actual replay parity; renaming unrelated results into these directories is not sufficient. `--force-fresh` requests new rule repair but still uses the frozen encoder assets and existing original-rule reference.

```powershell
python -X utf8 -m project.run_robustness_extension --dataset sms --split-seed 20261012 --output outputs/a2_20261110/sms_20261012
```

Repeat for `sms`, `agnews`, `imdb` and both split seeds. The defaults are all five seeds and all four budgets. To resume the identical command after interruption, add `--resume`; completed checkpoints and their hashes are verified. Partially completed repair outputs are preserved. A changed source file or protocol cannot silently resume an old run.

For A4 serial timing on fresh IMDb runs:

```powershell
python -X utf8 -m project.run_robustness_extension --dataset imdb --split-seed 20261012 --seeds 1 --budgets 50 150 --force-fresh --timing-mode serial_benchmark --output outputs/a4_imdb_serial_20261110
```

The timing-mode flag records scheduling conditions; it does not reserve hardware. Only use `serial_benchmark` while other experiment processes are stopped. Numeric libraries use one thread. The author-profile solver settings remain unchanged.

## Outputs and checks

- `results.csv` / `results.json`: independently rescored saved predictions, with dataset/split/seed/budget/representation/method identities.
- `paired_changes.csv`: all per-seed differences; `summary_by_budget.csv`: means, sample SD and sign counts, keeping splits separate.
- `predictions_manifest.json`, `input_fingerprints.json`, `verification.json`: identities, hashes and replay parity counts.
- Per-cell caches, paid prefixes, query receipts, C-selection records, repair status and trained predictions.
- `timings.csv`: wall time by stage. `historical_replay` is replay overhead, not the original complete pipeline cost. Shared preprocessing is recorded separately. Classifier timing includes fitting and train/test prediction; label-model timing distinguishes training-pool work and test prediction. `selection_random_and_query_receipt` measures applying the already generated random prefix and recording its queries; it excludes the initial NumPy permutation, so it is not a complete selection-stage benchmark. The default scheduling label is `nonexclusive`.

All requested models are saved before holdout scores are calculated. Unqueried training truth is not used for diagnostics or fitting. Repair failures and partial target realization are retained. Initial-rule creation and encoder pretraining costs are outside the query budget. No B-class mechanism experiments are performed by this runner.

## Operational I/O failures

An explicit Windows permission error reading the worker handshake can prevent a valid repair attempt from running. A separate [fixed retry policy](../../project/infrastructure_retry_protocol.json) permits at most two identical-input retries only for this infrastructure failure. It does not retry solver timeouts, partial repair, or disappointing scores. Original failed outputs remain immutable; the first attempt without the specified I/O failure supplies a traceable overlay after verifying identical paid labels, C, split, original Snorkel and all Direct/Weak+Gold predictions.

```powershell
python -X utf8 -m project.retry_robustness_infrastructure --input outputs/robustness_extension_20261110 --output outputs/robustness_retries_20261110
python -X utf8 -m project.summarize_robustness_extension --input outputs/robustness_extension_20261110 --output reports/robustness_extension_20261110 --retry-index outputs/robustness_retries_20261110/retry_index.json
```

The report records original failures, every retry, added wall time, and the effective 120-cell grid. Retries use existing paid-label IDs and do not create additional independent experiments. Without infrastructure failures the retry index is empty and the same summary command is valid.
