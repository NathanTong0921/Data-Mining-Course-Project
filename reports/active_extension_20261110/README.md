# A1: acquisition policy and the value of rule repair

Five prespecified query seeds, four budgets, SMS and binary AG News; original grouped split 20261012. The same 20 random labels initialize all policies. Each policy then acquires batches of 10. All queried methods within that policy share paid IDs; the three LR routes share the paid-only selected C. Snorkel has no LR regularization parameter.

Different policies can select different C values through the same paid-only CV rule. Cross-policy differences therefore measure acquisition together with the fixed subsequent training protocol, not a pure effect of sample ordering at a globally fixed C.

The joint policy is the unchanged November 2 implementation: a 20% uncovered quota, at most 2,000 covered candidates ranked by rule disagreement, followed by greedy cosine diversity. The final choices are not guaranteed to have positive disagreement. Direct uncertainty uses predictive entropy from a TF-IDF LR trained only on the current paid prefix, with a recorded random fallback for one-class prefixes.

This is Direct-controller uncertainty sampling; it does not represent every uncertainty strategy and need not be optimal for rule repair.

## Results

All scores below are macro-F1 means across five query seeds. Standard deviations and every paired seed difference are retained in the linked CSV files. Original Snorkel and zero-query Weak LR are separate references in model_scores.csv.

| Dataset | Policy | Budget | Repaired Snorkel | Direct | Weak+Gold | Repair+Gold | R+G minus W+G |
|---|---|---:|---:|---:|---:|---:|---:|
| sms | random | 20 | 0.5824 | 0.4686 | 0.4655 | 0.6521 | +0.1866 |
| sms | random | 50 | 0.7363 | 0.4756 | 0.4746 | 0.6447 | +0.1702 |
| sms | random | 100 | 0.7660 | 0.5387 | 0.5069 | 0.8341 | +0.3272 |
| sms | random | 150 | 0.7544 | 0.6166 | 0.5376 | 0.8993 | +0.3617 |
| sms | disagreement_diversity | 20 | 0.5824 | 0.4686 | 0.4655 | 0.6521 | +0.1866 |
| sms | disagreement_diversity | 50 | 0.6492 | 0.4686 | 0.4677 | 0.5911 | +0.1234 |
| sms | disagreement_diversity | 100 | 0.7536 | 0.5186 | 0.4843 | 0.9011 | +0.4167 |
| sms | disagreement_diversity | 150 | 0.7575 | 0.6783 | 0.4987 | 0.9088 | +0.4100 |
| sms | direct_uncertainty | 20 | 0.5824 | 0.4686 | 0.4655 | 0.6521 | +0.1866 |
| sms | direct_uncertainty | 50 | 0.7344 | 0.6613 | 0.5616 | 0.8398 | +0.2782 |
| sms | direct_uncertainty | 100 | 0.6895 | 0.8948 | 0.6301 | 0.8368 | +0.2067 |
| sms | direct_uncertainty | 150 | 0.6511 | 0.9229 | 0.6637 | 0.7551 | +0.0914 |
| agnews | random | 20 | 0.5783 | 0.3721 | 0.6869 | 0.5718 | -0.1151 |
| agnews | random | 50 | 0.6201 | 0.6197 | 0.7862 | 0.7121 | -0.0741 |
| agnews | random | 100 | 0.6681 | 0.7445 | 0.8211 | 0.8022 | -0.0189 |
| agnews | random | 150 | 0.6866 | 0.7866 | 0.8254 | 0.8186 | -0.0069 |
| agnews | disagreement_diversity | 20 | 0.5783 | 0.3721 | 0.6869 | 0.5718 | -0.1151 |
| agnews | disagreement_diversity | 50 | 0.6131 | 0.5600 | 0.7738 | 0.7094 | -0.0644 |
| agnews | disagreement_diversity | 100 | 0.6684 | 0.6613 | 0.8085 | 0.7793 | -0.0292 |
| agnews | disagreement_diversity | 150 | 0.6643 | 0.7334 | 0.8227 | 0.7994 | -0.0233 |
| agnews | direct_uncertainty | 20 | 0.5783 | 0.3721 | 0.6869 | 0.5718 | -0.1151 |
| agnews | direct_uncertainty | 50 | 0.6402 | 0.6768 | 0.7910 | 0.7518 | -0.0392 |
| agnews | direct_uncertainty | 100 | 0.6419 | 0.7660 | 0.8159 | 0.7928 | -0.0231 |
| agnews | direct_uncertainty | 150 | 0.6716 | 0.7932 | 0.8242 | 0.8123 | -0.0119 |

![Budget-performance curves](budget_curves.png)

![Policy comparison](selection_effects.png)

## Evidence and scope

- [All model scores](model_scores.csv), [paired contrasts](paired_changes.csv), [means and SD](summary_by_budget.csv).
- [Policy-minus-random contrasts](policy_differences.csv), [paid-sample acquisition diagnostics](acquisition_diagnostics.csv), [verification](verification.json).
- [Repair outcomes](repair_status_counts.csv) count every repaired/partial/fallback cell; no outcome is removed based on performance.
- [Historical random-reference parity](legacy_random_parity.json) checks corresponding old predictions when raw legacy outputs are available.
- All predictions precede scoring within each prespecified three-seed or five-seed stage. Seeds 4 and 5 were planned in advance.
- Test labels are used only in post-prediction scoring. The curator loads and privately holds them earlier; acquisition, repair, CV and model fitting never receive them. This is logical interface isolation, not a claim of delayed disk access.
- Query seeds share a test set and budgets are nested; cells are not independent replications. Prior test results have been inspected.
- Runtime logs use one-thread wall time on a non-exclusive machine. Shared references are not separate policy fits. The separate A4 serial cost replay is the preferred source for comparable runtime claims.
- These comparisons do not establish optimality of each classifier or universal necessity of repair. Initial rule-writing cost is unmeasured.
- Partial repairs and solver/worker fallbacks are retained. This extension does not perform B-class mechanism experiments.

## Reproduction

Use the pinned project environment and author data described in ../../docs/SETUP.md. On Windows, set TEMP and TMP to a writable project-local directory before launching CBC. The runner fixes BLAS and PyTorch thread counts to one.

```powershell
python -m project.run_active_extension --dataset sms --data data/sms.csv --output outputs/active_extension_NEW/sms --seeds 1 2 3
python -m project.run_active_extension --dataset sms --data data/sms.csv --output outputs/active_extension_NEW/sms --seeds 1 2 3 4 5 --resume
```

Repeat for agnews. Preserve the three-seed CSV/JSON summaries separately before the five-seed stage. Resume validates source/data/protocol fingerprints and completed checkpoint hashes; it does not charge paid labels twice.

```powershell
python -m project.summarize_active_extension --sms-input outputs/active_extension_NEW/sms --agnews-input outputs/active_extension_NEW/agnews --output reports/active_extension_NEW
```

A separate cost replay may use --seeds 1 --budgets 50 150 in a fresh directory. The initial 20 and all acquisition batches of 10 remain unchanged; only the omitted model-evaluation checkpoints differ.
