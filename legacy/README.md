# legacy/

Superseded prototype material, kept for provenance only. Nothing in this folder is used by the backend, the frontend, the evaluation scripts or the paper, and none of its numbers are reported anywhere.

## `SHAP_for_ai_based.ipynb`

The original Phase 1 Colab prototype of the XGBoost + TreeSHAP idea (moved here unchanged from the project root on 2026-12-16).

How it differs from the current pipeline:

| | Legacy notebook | Current pipeline (`medtriage-backend/`) |
|---|---|---|
| Data | 10,000 **simulated** rows (`np.random.normal`, seed 42) | UCI Maternal Health Risk (id 863), deduplicated to **451 clean rows** (`data_pipeline.py`) |
| Labels | Rule-derived from fixed vital-sign thresholds (the model re-learns the rules) | Dataset labels |
| Split | Random 80/20 `train_test_split` | Grouped 70/15/15 split by identical input tuple (345/53/53), seed 42 |
| Model | XGBoost, 300 trees | XGBoost, 200 trees, frozen in `results/frozen_predictor.joblib` |
| Metrics | Not valid for reporting (circular labels, no leakage control) | `results/tier1_metrics.json` (Tier 1), `results/faithfulness.json` |

Do not cite or reuse its accuracy, classification report or SHAP plots: they come from synthetic, rule-labelled data and conflict with the deduplicated 451-row dataset used for every reported number. Use `medtriage-backend/eval_tier1.py` and `eval_faithfulness.py` to reproduce the paper's results.
