# A2 results: five query seeds and two grouped splits

All 120 paired settings are complete: three tasks, two splits, four budgets and five query seeds. All 846 saved prediction sets passed independent recomputation and identity, query-budget, training-weight, paired-difference and summary checks. Sixty historical repair cells were replayed with exact prediction parity; sixty repair cells are new.

The splits use the same source corpora and overlapping observations; budgets are nested. Sample SD describes query-seed variation on each split and is not a confidence interval. This remains development evaluation.

## Budget 150 overview

Means over all five query seeds. Positive differences favour Repair+Gold.

| Task | Split | Repaired Snorkel | Direct TF-IDF | Direct MiniLM | TF-IDF R−W | MiniLM R−W | TF-IDF R−Direct | MiniLM R−Direct |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SMS | 1 | 0.7544 | 0.6166 | 0.9123 | 0.3617 | 0.0480 | 0.2827 | -0.0391 |
| SMS | 2 | 0.7415 | 0.6514 | 0.8750 | 0.3078 | 0.0487 | 0.2604 | -0.0763 |
| AGNEWS | 1 | 0.6866 | 0.7866 | 0.8532 | -0.0069 | -0.0031 | 0.0320 | -0.0011 |
| AGNEWS | 2 | 0.6872 | 0.7651 | 0.8455 | -0.0094 | -0.0100 | 0.0397 | -0.0021 |
| IMDB | 1 | 0.6705 | 0.7449 | 0.7264 | -0.0195 | -0.0090 | 0.0269 | 0.0169 |
| IMDB | 2 | 0.6508 | 0.7420 | 0.7173 | -0.0145 | -0.0137 | 0.0491 | 0.0317 |

## Paired differences

![Repair gain over unrepaired supervision](repair_gain.png)

![Repair pipeline versus direct supervision](repair_vs_direct.png)

The plots retain the two splits separately. Every seed-level value is available below; signs and magnitudes should both be inspected before extending any dataset-wide conclusion.

- [All 120 per-seed paired results](paired_changes.csv)
- [All 24 budget summaries, sample SD and sign counts](summary_by_budget.csv)
- [All 846 model scores](model_scores.csv)
- [All repair outcomes, including timeouts and partial repair](repair_outcomes.csv)
- [Repair status counts by split](repair_status_counts.csv)
- [Independent verification](independent_verification.json)
- [Implementation, replay rules and commands](README.md)

## Retained repair failures

1 effective cells fell back to the original rules. They remain in every paired mean and plot; no seed or budget is removed because repair failed. The result is conditional on the fixed 600-second tree-repair limit and recorded execution settings. See repair_outcomes.csv for the exact cause of each fallback.

## Infrastructure retries

1 cells encountered explicit worker-handshake file-permission errors. The prespecified policy permits at most two same-input retries and accepts the first attempt without that I/O error, regardless of repair quality or test score. Timeouts and partial repair are not eligible for this retry. Original failed predictions remain intact and are linked in model_scores.csv; the table overlays the operationally valid rerun. All paid IDs, C, splits, original Snorkel and Direct/Weak+Gold predictions were verified unchanged.

Whole-attempt retry overhead, original error text and all attempt paths are recorded in independent_verification.json. These extra attempts do not introduce new annotation IDs or independent statistical replicates.
