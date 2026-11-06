# Factorial ablation of repaired weak supervision

All four cached-label arms and both predeclared weighting tracks are reported. Each dataset/seed/budget shares its original paid-CV C across all eight models. This report performs no model fits, queries or selection of a test-score winner.

| Arm | Original support | Originally uncovered support |
|---|---|---|
| F00 / original | Original labels | Abstain |
| F10 / old_only | Repaired labels | Abstain |
| F01 / new_only | Original labels | Repaired labels |
| F11 / full | Repaired labels | Repaired labels |

Gold overrides each arm once. 'Old' denotes the original weak-label support after excluding paid positions. Changes on old support may include flips or abstentions; they are not known corrections. These hybrids intervene on hard weak-label inputs and need not correspond to a realizable rule set.

## All conditional contrasts

F is held-out macro-F1 within one matched block. Formulas:

- total: `F11 - F00`.
- old_without_new: `F10 - F00`.
- new_without_old: `F01 - F00`.
- old_with_new: `F11 - F01`.
- new_with_old: `F11 - F10`.
- interaction: `F11 - F10 - F01 + F00`.

The two isolated effects do not generally sum to total: total = old_without_new + new_without_old + interaction. Classifier fitting, reweighting and nonlinear F1 can produce interaction; no causal percentage attribution is made.

![Old/new supervision and full repair](mechanism_contrasts.png)

## class_balanced

| Dataset | Budget | Contrast | Mean | Sample SD | Positive / negative / tied seeds |
|---|---:|---|---:|---:|---:|
| sms | 20 | total | +0.1449 | 0.2399 | 2 / 1 / 0 |
| sms | 20 | old_without_new | +0.1370 | 0.2425 | 2 / 1 / 0 |
| sms | 20 | new_without_old | +0.0045 | 0.0066 | 2 / 1 / 0 |
| sms | 20 | old_with_new | +0.1405 | 0.2383 | 2 / 1 / 0 |
| sms | 20 | new_with_old | +0.0080 | 0.0094 | 2 / 0 / 1 |
| sms | 20 | interaction | +0.0035 | 0.0159 | 1 / 2 / 0 |
| sms | 50 | total | +0.1546 | 0.0492 | 3 / 0 / 0 |
| sms | 50 | old_without_new | +0.1648 | 0.0544 | 3 / 0 / 0 |
| sms | 50 | new_without_old | +0.0045 | 0.0036 | 3 / 0 / 0 |
| sms | 50 | old_with_new | +0.1502 | 0.0457 | 3 / 0 / 0 |
| sms | 50 | new_with_old | -0.0101 | 0.0080 | 0 / 3 / 0 |
| sms | 50 | interaction | -0.0146 | 0.0108 | 0 / 3 / 0 |
| sms | 100 | total | +0.3031 | 0.0752 | 3 / 0 / 0 |
| sms | 100 | old_without_new | +0.3096 | 0.0680 | 3 / 0 / 0 |
| sms | 100 | new_without_old | +0.0365 | 0.0399 | 3 / 0 / 0 |
| sms | 100 | old_with_new | +0.2666 | 0.0550 | 3 / 0 / 0 |
| sms | 100 | new_with_old | -0.0065 | 0.0075 | 0 / 2 / 1 |
| sms | 100 | interaction | -0.0430 | 0.0367 | 0 / 3 / 0 |
| sms | 150 | total | +0.3761 | 0.0330 | 3 / 0 / 0 |
| sms | 150 | old_without_new | +0.3824 | 0.0343 | 3 / 0 / 0 |
| sms | 150 | new_without_old | +0.0822 | 0.0264 | 3 / 0 / 0 |
| sms | 150 | old_with_new | +0.2939 | 0.0147 | 3 / 0 / 0 |
| sms | 150 | new_with_old | -0.0063 | 0.0013 | 0 / 3 / 0 |
| sms | 150 | interaction | -0.0885 | 0.0275 | 0 / 3 / 0 |
| agnews | 20 | total | -0.1026 | 0.0884 | 0 / 3 / 0 |
| agnews | 20 | old_without_new | -0.0945 | 0.0912 | 0 / 3 / 0 |
| agnews | 20 | new_without_old | -0.0461 | 0.0325 | 0 / 3 / 0 |
| agnews | 20 | old_with_new | -0.0565 | 0.0659 | 1 / 2 / 0 |
| agnews | 20 | new_with_old | -0.0081 | 0.0175 | 1 / 2 / 0 |
| agnews | 20 | interaction | +0.0380 | 0.0268 | 3 / 0 / 0 |
| agnews | 50 | total | -0.0546 | 0.0233 | 0 / 3 / 0 |
| agnews | 50 | old_without_new | -0.0578 | 0.0258 | 0 / 3 / 0 |
| agnews | 50 | new_without_old | -0.0112 | 0.0091 | 0 / 3 / 0 |
| agnews | 50 | old_with_new | -0.0434 | 0.0143 | 0 / 3 / 0 |
| agnews | 50 | new_with_old | +0.0032 | 0.0044 | 2 / 1 / 0 |
| agnews | 50 | interaction | +0.0144 | 0.0115 | 3 / 0 / 0 |
| agnews | 100 | total | -0.0188 | 0.0049 | 0 / 3 / 0 |
| agnews | 100 | old_without_new | -0.0215 | 0.0047 | 0 / 3 / 0 |
| agnews | 100 | new_without_old | +0.0012 | 0.0032 | 1 / 2 / 0 |
| agnews | 100 | old_with_new | -0.0200 | 0.0079 | 0 / 3 / 0 |
| agnews | 100 | new_with_old | +0.0027 | 0.0009 | 3 / 0 / 0 |
| agnews | 100 | interaction | +0.0015 | 0.0032 | 2 / 1 / 0 |
| agnews | 150 | total | -0.0126 | 0.0148 | 1 / 2 / 0 |
| agnews | 150 | old_without_new | -0.0111 | 0.0123 | 1 / 2 / 0 |
| agnews | 150 | new_without_old | +0.0024 | 0.0051 | 2 / 1 / 0 |
| agnews | 150 | old_with_new | -0.0150 | 0.0131 | 1 / 2 / 0 |
| agnews | 150 | new_with_old | -0.0015 | 0.0030 | 1 / 2 / 0 |
| agnews | 150 | interaction | -0.0039 | 0.0060 | 0 / 3 / 0 |

## uniform_weak

| Dataset | Budget | Contrast | Mean | Sample SD | Positive / negative / tied seeds |
|---|---:|---|---:|---:|---:|
| sms | 20 | total | +0.0050 | 0.0043 | 2 / 0 / 1 |
| sms | 20 | old_without_new | -0.0059 | 0.0167 | 1 / 1 / 1 |
| sms | 20 | new_without_old | +0.0000 | 0.0000 | 0 / 0 / 3 |
| sms | 20 | old_with_new | +0.0050 | 0.0043 | 2 / 0 / 1 |
| sms | 20 | new_with_old | +0.0109 | 0.0188 | 1 / 0 / 2 |
| sms | 20 | interaction | +0.0109 | 0.0188 | 1 / 0 / 2 |
| sms | 50 | total | +0.0023 | 0.0041 | 1 / 0 / 2 |
| sms | 50 | old_without_new | +0.0023 | 0.0041 | 1 / 0 / 2 |
| sms | 50 | new_without_old | +0.0000 | 0.0000 | 0 / 0 / 3 |
| sms | 50 | old_with_new | +0.0023 | 0.0041 | 1 / 0 / 2 |
| sms | 50 | new_with_old | +0.0000 | 0.0000 | 0 / 0 / 3 |
| sms | 50 | interaction | +0.0000 | 0.0000 | 0 / 0 / 3 |
| sms | 100 | total | +0.0140 | 0.0140 | 2 / 0 / 1 |
| sms | 100 | old_without_new | +0.0140 | 0.0140 | 2 / 0 / 1 |
| sms | 100 | new_without_old | +0.0000 | 0.0000 | 0 / 0 / 3 |
| sms | 100 | old_with_new | +0.0140 | 0.0140 | 2 / 0 / 1 |
| sms | 100 | new_with_old | +0.0000 | 0.0000 | 0 / 0 / 3 |
| sms | 100 | interaction | +0.0000 | 0.0000 | 0 / 0 / 3 |
| sms | 150 | total | +0.0233 | 0.0040 | 3 / 0 / 0 |
| sms | 150 | old_without_new | +0.0233 | 0.0040 | 3 / 0 / 0 |
| sms | 150 | new_without_old | +0.0024 | 0.0041 | 1 / 0 / 2 |
| sms | 150 | old_with_new | +0.0209 | 0.0070 | 3 / 0 / 0 |
| sms | 150 | new_with_old | +0.0000 | 0.0000 | 0 / 0 / 3 |
| sms | 150 | interaction | -0.0024 | 0.0041 | 0 / 1 / 2 |
| agnews | 20 | total | -0.3130 | 0.1163 | 0 / 3 / 0 |
| agnews | 20 | old_without_new | -0.2844 | 0.0981 | 0 / 3 / 0 |
| agnews | 20 | new_without_old | -0.2952 | 0.1005 | 0 / 3 / 0 |
| agnews | 20 | old_with_new | -0.0177 | 0.0301 | 0 / 3 / 0 |
| agnews | 20 | new_with_old | -0.0286 | 0.0449 | 0 / 2 / 1 |
| agnews | 20 | interaction | +0.2666 | 0.0943 | 3 / 0 / 0 |
| agnews | 50 | total | -0.1792 | 0.1538 | 0 / 3 / 0 |
| agnews | 50 | old_without_new | -0.1928 | 0.1366 | 0 / 3 / 0 |
| agnews | 50 | new_without_old | -0.1608 | 0.1005 | 0 / 3 / 0 |
| agnews | 50 | old_with_new | -0.0184 | 0.0535 | 1 / 2 / 0 |
| agnews | 50 | new_with_old | +0.0136 | 0.1794 | 1 / 2 / 0 |
| agnews | 50 | interaction | +0.1744 | 0.1313 | 3 / 0 / 0 |
| agnews | 100 | total | -0.0492 | 0.0246 | 0 / 3 / 0 |
| agnews | 100 | old_without_new | -0.1218 | 0.1094 | 0 / 3 / 0 |
| agnews | 100 | new_without_old | -0.0877 | 0.0772 | 1 / 2 / 0 |
| agnews | 100 | old_with_new | +0.0385 | 0.0655 | 2 / 1 / 0 |
| agnews | 100 | new_with_old | +0.0725 | 0.1133 | 3 / 0 / 0 |
| agnews | 100 | interaction | +0.1603 | 0.1719 | 3 / 0 / 0 |
| agnews | 150 | total | -0.0403 | 0.0342 | 0 / 3 / 0 |
| agnews | 150 | old_without_new | -0.0197 | 0.0098 | 0 / 3 / 0 |
| agnews | 150 | new_without_old | -0.0551 | 0.0866 | 1 / 2 / 0 |
| agnews | 150 | old_with_new | +0.0148 | 0.0526 | 1 / 2 / 0 |
| agnews | 150 | new_with_old | -0.0206 | 0.0317 | 1 / 2 / 0 |
| agnews | 150 | interaction | +0.0345 | 0.0560 | 2 / 1 / 0 |

## Weighting and interpretation

The class-balanced track preserves the v2 weighting formula, not identical per-row weights across arms. Uniform-weak preserves gold balancing and source masses while dividing weak mass equally over included weak samples. Adding new weak samples still dilutes old weak weights. Neither track isolates a pure causal coverage effect.

0 / 24 source cells lose weak support on originally covered, unpaid positions. When there is no loss, the uniform-weak original/old_only and new_only/full comparisons can hold support and per-position weights fixed while changing old-support labels; exact equality is checked by the runner. This report validates cohort totals but does not independently certify per-position membership or label correctness.

All 48 matched blocks are retained. Three query seeds share a fixed split; budgets, arms and weight tracks reuse data. SD is not a confidence interval and blocks are not independent replications. Datasets are not pooled.

Previous test outcomes informed development. This is not untouched confirmation, a new repair algorithm, or evidence of universal repair necessity. Initial rule-creation costs and the adequacy of stronger supervised baselines remain outside this ablation.

Tables: [all model scores and cohorts](results.csv), [all factorial blocks](factorial_deltas.csv), [all contrast statistics](contrast_summary.csv), [method statistics](method_summary.csv), [cohort statistics](cohort_summary.csv), [protocol](protocol_snapshot.json).
