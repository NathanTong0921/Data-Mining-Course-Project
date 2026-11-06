# Core experiment results

2026-11-06. Results use the full cleaned author corpora. SMS and binary AG News use two grouped train/test splits, IMDb uses one. Split 1 has seed 20261012, split 2 has seed 20261104. Each budget uses query seeds 1, 2, 3. Values are full-test macro-F1 means over query seeds. An abstention counts as a false negative for the true class.

## 1. Original and repaired rules with direct Snorkel classification

Original rules are a zero-query reference. Repaired rules use the indicated paid-label budget. The original model is fitted once per dataset/split.

| Dataset | Split | Repair budget | Original Snorkel | Repaired Snorkel | Change |
|---|---:|---:|---:|---:|---:|
| SMS | 1 | 20 | 0.4070 | 0.5230 | +0.1159 |
| SMS | 1 | 50 | 0.4070 | 0.6990 | +0.2919 |
| SMS | 1 | 100 | 0.4070 | 0.7519 | +0.3449 |
| SMS | 1 | 150 | 0.4070 | 0.7520 | +0.3450 |
| SMS | 2 | 20 | 0.4082 | 0.6800 | +0.2717 |
| SMS | 2 | 50 | 0.4082 | 0.7020 | +0.2938 |
| SMS | 2 | 100 | 0.4082 | 0.7636 | +0.3554 |
| SMS | 2 | 150 | 0.4082 | 0.7498 | +0.3416 |
| AG News | 1 | 20 | 0.6442 | 0.5689 | -0.0753 |
| AG News | 1 | 50 | 0.6442 | 0.6278 | -0.0164 |
| AG News | 1 | 100 | 0.6442 | 0.6671 | +0.0229 |
| AG News | 1 | 150 | 0.6442 | 0.6927 | +0.0484 |
| AG News | 2 | 20 | 0.6524 | 0.5642 | -0.0882 |
| AG News | 2 | 50 | 0.6524 | 0.6047 | -0.0477 |
| AG News | 2 | 100 | 0.6524 | 0.6780 | +0.0256 |
| AG News | 2 | 150 | 0.6524 | 0.6954 | +0.0430 |
| IMDb | 1 | 20 | 0.5409 | 0.6125 | +0.0715 |
| IMDb | 1 | 50 | 0.5409 | 0.6073 | +0.0664 |
| IMDb | 1 | 100 | 0.5409 | 0.6474 | +0.1065 |
| IMDb | 1 | 150 | 0.5409 | 0.6721 | +0.1312 |

## 2. Rule repair versus direct supervised training

All three budgeted methods use the same queried labels. Direct trains logistic regression on gold labels only, using either TF-IDF or frozen MiniLM features.

| Dataset | Split | Budget | Repaired Snorkel | Direct TF-IDF | Direct MiniLM |
|---|---:|---:|---:|---:|---:|
| SMS | 1 | 20 | 0.5230 | 0.4667 | 0.5871 |
| SMS | 1 | 50 | 0.6990 | 0.4738 | 0.8784 |
| SMS | 1 | 100 | 0.7519 | 0.5115 | 0.9102 |
| SMS | 1 | 150 | 0.7520 | 0.5715 | 0.9137 |
| SMS | 2 | 20 | 0.6800 | 0.4782 | 0.6791 |
| SMS | 2 | 50 | 0.7020 | 0.4916 | 0.8246 |
| SMS | 2 | 100 | 0.7636 | 0.5412 | 0.8751 |
| SMS | 2 | 150 | 0.7498 | 0.6255 | 0.8820 |
| AG News | 1 | 20 | 0.5689 | 0.3552 | 0.7182 |
| AG News | 1 | 50 | 0.6278 | 0.5879 | 0.8233 |
| AG News | 1 | 100 | 0.6671 | 0.7631 | 0.8532 |
| AG News | 1 | 150 | 0.6927 | 0.7882 | 0.8501 |
| AG News | 2 | 20 | 0.5642 | 0.5058 | 0.7614 |
| AG News | 2 | 50 | 0.6047 | 0.6770 | 0.8007 |
| AG News | 2 | 100 | 0.6780 | 0.7170 | 0.8399 |
| AG News | 2 | 150 | 0.6954 | 0.7645 | 0.8384 |
| IMDb | 1 | 20 | 0.6125 | 0.4009 | 0.5986 |
| IMDb | 1 | 50 | 0.6073 | 0.6168 | 0.6788 |
| IMDb | 1 | 100 | 0.6474 | 0.7173 | 0.7069 |
| IMDb | 1 | 150 | 0.6721 | 0.7470 | 0.7238 |

## 3. Downstream benefit of repair

W+G uses original-rule weak labels plus queried gold labels. R+G uses repaired-rule weak labels plus the same gold labels. Within each representation, classifier settings and test IDs are shared. Changes are averaged from unrounded paired differences.

| Dataset | Split | Budget | TF-IDF W+G | TF-IDF R+G | Change | MiniLM W+G | MiniLM R+G | Change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SMS | 1 | 20 | 0.4630 | 0.6079 | +0.1449 | 0.5972 | 0.7118 | +0.1145 |
| SMS | 1 | 50 | 0.4699 | 0.6245 | +0.1546 | 0.8130 | 0.8718 | +0.0588 |
| SMS | 1 | 100 | 0.4920 | 0.7951 | +0.3031 | 0.8295 | 0.8776 | +0.0481 |
| SMS | 1 | 150 | 0.5097 | 0.8858 | +0.3761 | 0.8249 | 0.8705 | +0.0457 |
| SMS | 2 | 20 | 0.4807 | 0.5917 | +0.1110 | 0.5739 | 0.7535 | +0.1796 |
| SMS | 2 | 50 | 0.5014 | 0.7116 | +0.2102 | 0.7253 | 0.8084 | +0.0832 |
| SMS | 2 | 100 | 0.5548 | 0.8445 | +0.2898 | 0.7480 | 0.8290 | +0.0810 |
| SMS | 2 | 150 | 0.5887 | 0.9097 | +0.3210 | 0.7524 | 0.8010 | +0.0486 |
| AG News | 1 | 20 | 0.6366 | 0.5340 | -0.1026 | 0.8248 | 0.7857 | -0.0391 |
| AG News | 1 | 50 | 0.7634 | 0.7088 | -0.0546 | 0.8466 | 0.8273 | -0.0193 |
| AG News | 1 | 100 | 0.8178 | 0.7990 | -0.0188 | 0.8550 | 0.8526 | -0.0023 |
| AG News | 1 | 150 | 0.8277 | 0.8150 | -0.0126 | 0.8529 | 0.8474 | -0.0055 |
| AG News | 2 | 20 | 0.7547 | 0.6208 | -0.1339 | 0.8442 | 0.7695 | -0.0747 |
| AG News | 2 | 50 | 0.7831 | 0.7254 | -0.0577 | 0.8395 | 0.7992 | -0.0403 |
| AG News | 2 | 100 | 0.7907 | 0.7743 | -0.0163 | 0.8491 | 0.8421 | -0.0070 |
| AG News | 2 | 150 | 0.8191 | 0.8015 | -0.0176 | 0.8508 | 0.8332 | -0.0176 |
| IMDb | 1 | 20 | 0.6127 | 0.5369 | -0.0758 | 0.7047 | 0.6697 | -0.0350 |
| IMDb | 1 | 50 | 0.7588 | 0.7053 | -0.0535 | 0.7357 | 0.6967 | -0.0390 |
| IMDb | 1 | 100 | 0.7887 | 0.7569 | -0.0317 | 0.7486 | 0.7302 | -0.0184 |
| IMDb | 1 | 150 | 0.7921 | 0.7729 | -0.0192 | 0.7489 | 0.7407 | -0.0082 |

## Evidence and scope

SMS has positive mean downstream repair gains across the tested splits and budgets. AG News and IMDb have negative mean gains in both representations. On IMDb, all 12 repairs improve direct Snorkel macro-F1, while all 12 downstream comparisons per representation decline. These results concern the tested rules, features and training protocol.

Splits overlap in source data and budgets are nested. No claim of independent-run statistical significance is made. Initial rules and pretrained representations are treated as given assets. IMDb uses a project split while retaining the author fold for provenance. MiniLM truncates at 256 tokens, affecting 36.31% of IMDb test reviews.

- [SMS / AG News means and SD](snorkel_holdout_20261104/summary_by_budget.csv)
- [SMS / AG News 48 paired rows](snorkel_holdout_20261104/paired_changes.csv)
- [IMDb means and SD](imdb_20261106/summary_by_budget.csv)
- [IMDb 12 paired rows](imdb_20261106/paired_changes.csv)
- [Protocol and report index](../docs/RESULTS.md)
