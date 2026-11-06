# Repair-value sensitivity to downstream regularization

This report reuses fixed queries and cached original/repaired weak labels. Only classifier C changes. All three predeclared C values are retained; none is chosen using test performance.

Primary difference: Repair+Gold minus Weak+Gold at the same dataset, budget, seed and C.

| Dataset | Budget | C | Mean difference | Sample SD | Positive / negative / tied seeds |
|---|---:|---:|---:|---:|---:|
| sms | 20 | 100 | +0.0137 | 0.0049 | 3 / 0 / 0 |
| sms | 20 | 1000 | +0.1542 | 0.2330 | 2 / 1 / 0 |
| sms | 20 | 10000 | +0.0967 | 0.2655 | 1 / 2 / 0 |
| sms | 50 | 100 | +0.1546 | 0.0492 | 3 / 0 / 0 |
| sms | 50 | 1000 | +0.3478 | 0.0609 | 3 / 0 / 0 |
| sms | 50 | 10000 | +0.3045 | 0.0745 | 3 / 0 / 0 |
| sms | 100 | 100 | +0.3031 | 0.0752 | 3 / 0 / 0 |
| sms | 100 | 1000 | +0.4143 | 0.0634 | 3 / 0 / 0 |
| sms | 100 | 10000 | +0.3539 | 0.0991 | 3 / 0 / 0 |
| sms | 150 | 100 | +0.3761 | 0.0330 | 3 / 0 / 0 |
| sms | 150 | 1000 | +0.4222 | 0.0223 | 3 / 0 / 0 |
| sms | 150 | 10000 | +0.3668 | 0.0040 | 3 / 0 / 0 |
| agnews | 20 | 100 | -0.1026 | 0.0884 | 0 / 3 / 0 |
| agnews | 20 | 1000 | -0.1437 | 0.0816 | 0 / 3 / 0 |
| agnews | 20 | 10000 | -0.2049 | 0.1212 | 0 / 3 / 0 |
| agnews | 50 | 100 | -0.0546 | 0.0233 | 0 / 3 / 0 |
| agnews | 50 | 1000 | -0.0743 | 0.0218 | 0 / 3 / 0 |
| agnews | 50 | 10000 | -0.1161 | 0.0146 | 0 / 3 / 0 |
| agnews | 100 | 100 | -0.0137 | 0.0044 | 0 / 3 / 0 |
| agnews | 100 | 1000 | -0.0250 | 0.0040 | 0 / 3 / 0 |
| agnews | 100 | 10000 | -0.0542 | 0.0106 | 0 / 3 / 0 |
| agnews | 150 | 100 | -0.0032 | 0.0054 | 1 / 2 / 0 |
| agnews | 150 | 1000 | -0.0120 | 0.0131 | 0 / 3 / 0 |
| agnews | 150 | 10000 | -0.0313 | 0.0201 | 0 / 3 / 0 |

![Fixed-C sensitivity](repair_gain_by_C.png)

## Within-cell sign reversals

- sms: 2 / 12 budget/seed cells include both positive and negative differences across C.
- agnews: 1 / 12 budget/seed cells include both positive and negative differences across C.

A zero-to-positive change alone is not counted as a sign reversal. Numerical sign tolerance is 1e-12. All 24 cells appear in [the sign table](C_sign_changes.csv).

## Boundaries

Three query seeds share one test split. Budgets are nested and C refits reuse the same data. Standard deviations are not confidence intervals; the 72 pairs are not independent replications. Datasets are not pooled. Weak is one zero-query reference per dataset/C without a seed SD.

Consistent signs only support robustness within these three C values and the current classifier, features, weights, rules and split. Reversals qualify the repair-value conclusion. Neither outcome proves universal necessity or absence of value. This does not establish each method's best independently tuned performance or the cause of cross-dataset differences.

Previously observed test results make this a development sensitivity analysis, not untouched confirmation. Historical rule-creation costs remain unknown.

Detailed tables: [method means](method_summary.csv), [all pairs](paired_deltas.csv), [all model scores](results.csv), [protocol](protocol_snapshot.json).
