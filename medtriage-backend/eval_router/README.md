# Router evaluation (labeled query set)

Evaluates the Batch 3 hybrid router (`router.py`, all-MiniLM-L6-v2, configured τ = 0.55) on a labeled
held-out query set. Nothing in `results/` is read or written.

Run from `medtriage-backend/`:

```powershell
python eval_router/eval_router.py
```

## Files
- `labeled_queries.csv`: 130 queries (FI 24, RA 20, TC 24, RP 20, open-ended 42); 40 marked `hard`
  (terse, typos, indirect wording, or open-ended questions that share surface words with an intent);
  4 marked `ambiguous` with the alternative reading in `note`.
- `eval_router.py`: metrics at the configured τ (accuracy, macro F1, per-intent P/R/F1, confusion
  matrix, 95% bootstrap CI over queries, B = 2000, seed 42), routing error types, a τ sweep
  (0.00–1.00, step 0.01) and a 5-fold cross-validated τ choice.
- `outputs/`: `router_eval_results.json`, `per_query_predictions.csv`, `threshold_sweep.csv`, `threshold_sweep.png`.

## Labeling rules (written before the router was run; labels were not changed afterwards)
The gold label is the handler that *should* answer the question, judged from the question alone.

| Label | Scope |
|---|---|
| `feature_importance` | Why the model gave this output; which vitals/features contributed and by how much (TreeSHAP). |
| `range_alignment` | Model-learned (AI-observed, IQR) ranges compared with guideline ranges; the Ω alignment score. |
| `threshold_check` | Whether this patient's readings cross a guideline threshold, or what a guideline normal/critical bound is. |
| `risk_probability` | The model's class probabilities, risk percentage or confidence. |
| `open_ended` | Everything else: management, drugs, diagnosis, prognosis, monitoring plans, handover/letters, general knowledge (including definitions of SHAP or guideline rationale), questions about the dataset or system limits, small talk. |

No query is an exact copy of a router exemplar (the script asserts this). The script also checks that its
offline decisions equal `router.route()` for every query at the configured τ.
