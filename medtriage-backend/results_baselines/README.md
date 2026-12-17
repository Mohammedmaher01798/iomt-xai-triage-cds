# Tier 1 baselines and label-noise ceiling

Standalone evaluation. It reads `results/` (read-only) and writes only to this folder. `results/` and `router.py` are not modified (MD5 checked before and after).

Run from `medtriage-backend/` (about 10 min, mostly the bootstrap):

```
python results_baselines/eval_baselines.py
```

## Data and split
Same as `eval_tier1.py`: cleaned UCI Maternal Health Risk (451 rows), grouped 70/15/15 split with seed 42 (`ml_model.grouped_split`), giving 345/53/53. The script checks the split against `results/tier1_metrics.json` and stops if anything differs: split sizes, test class counts (Normal 21, Warning 13, Critical 19), and the frozen XGBoost confusion matrix [[16,2,3],[5,4,4],[3,4,12]] on the re-derived test split. XGBoost (frozen predictor), LightGBM and RandomForest are re-scored on that split and reproduce every Tier 1 test metric exactly. The test records and a SHA-256 of their indices are saved in `test_split_records.csv` / `baselines_metrics.json`.

## Models
| Model | Definition |
|---|---|
| MajorityClass | Most frequent TRAIN class (Normal); scores = TRAIN class priors, so AUROC = 0.5 by construction. |
| GuidelineRule_Table2 | `config/thresholds.json` (paper Table 2). Each vital → Normal/Warning/Critical via `thresholds.classify()`; patient label = most severe vital tier. Uses SBP, DBP, HR, Temperature, MAP, PP (SpO2 is not in the data). Comparator only, never wired into the app. Hard labels, so AUROC/AUPRC are single-operating-point values. |
| GuidelineRule_measured4 | Same rule with the four measured vitals only (SBP, DBP, HR, Temperature). |
| LogisticRegression | StandardScaler + multinomial L2 logistic regression (alpha = 1, i.e. C = 1), same 6 features, fit on TRAIN, no tuning. |

Metrics and the bootstrap come from `eval_tier1.py` (95% percentile CI, B = 2000, record-level resampling, seed 42). CV uses the Tier 1 protocol (5-fold StratifiedGroupKFold on train + validation). Paired bootstrap differences (baseline minus tree) use identical resamples.

## Label-noise ceiling (definition)
Records with identical model inputs (same SBP, DBP, HR, Temperature; MAP and PP follow from these) must get the same prediction from any deterministic classifier. The best choice within a group is its most frequent label, so on a set of N records:

ceiling accuracy = (1/N) × Σ over groups of max_c n(group, c)

This is an in-sample upper bound (an oracle that sees the labels), not an achievable model. Group ties are broken toward the more severe class; the less severe tie-break is also reported for per-class numbers. A recall ceiling on its own is trivial (predict one class everywhere), so per-class numbers are those of the accuracy-maximising oracle. The same bound is also computed with Age and blood sugar (BS) added to the keys; these are in the raw UCI file but are not model inputs.

## Files
- `baselines_metrics.json`: everything (split verification, CV, test metrics with CIs, confusion matrices, FN_critical, paired differences, list of every metric where a baseline matches or beats a tree, rule trigger breakdown, ceiling).
- `baselines_comparison.csv`: one row per model (+ ceiling oracle row).
- `baselines_per_class.csv`: per-class and macro/weighted P/R/F1/AUROC/AUPRC with CIs.
- `paired_differences.csv`: baseline minus tree, with paired 95% CI.
- `label_noise_ceiling.csv`: ceiling per scope (whole set, dev pool, train, validation, test; with and without Age + BS).
- `test_split_records.csv`: the 53 test records.
