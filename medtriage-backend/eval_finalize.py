"""
Finalize Batch 2: fill the faithfulness criterion of the predictor-selection decision in tier1_metrics.json
and check that Tier 1, Faithfulness, Tier 2 and the live app all use the exact same fitted model.

Run after eval_tier1.py, eval_faithfulness.py and eval_latency.py:  python eval_finalize.py
"""

from __future__ import annotations

import json

import joblib
import numpy as np

import eval_common as ec
import ml_model


def main() -> dict:
    R = ec.RESULTS_DIR
    t1 = json.loads((R / "tier1_metrics.json").read_text(encoding="utf-8"))
    fa = json.loads((R / "faithfulness.json").read_text(encoding="utf-8"))
    t2 = json.loads((R / "tier2_latency.json").read_text(encoding="utf-8"))
    frozen = joblib.load(ec.FROZEN_PATH)
    name = frozen["name"]

    # ---- criterion 4: local faithfulness (TreeSHAP vs random, and vs KernelSHAP / LIME) ----
    crit4 = {}
    for r in fa["results"]:
        m = r["model"].split(" ")[0]
        sc, pr = r["scores"], r["paired_vs_TreeSHAP"]
        crit4[m] = {
            "TreeSHAP_mean_faith": sc["TreeSHAP"]["mean_faith"], "TreeSHAP_ci95": sc["TreeSHAP"]["ci95"],
            "Random_mean_faith": sc["Random"]["mean_faith"],
            "TreeSHAP_minus_Random": pr["TreeSHAP_minus_Random"],
            "TreeSHAP_minus_KernelSHAP": pr["TreeSHAP_minus_KernelSHAP"],
            "TreeSHAP_minus_LIME": pr["TreeSHAP_minus_LIME"],
            "TreeSHAP_significantly_above_random": (pr["TreeSHAP_minus_Random"]["ci95"][0] > 0
                                                    and (pr["TreeSHAP_minus_Random"]["wilcoxon_p"] or 1) < 0.05),
            "explainer_ms_per_record": {e: sc[e]["explainer_runtime_ms_per_record"] for e in ("TreeSHAP", "KernelSHAP", "LIME")},
        }
    sel = t1["selection_decision"]
    sel["criteria"]["4_local_faithfulness"] = {"sigma": fa["setup"]["sigma"], "N": fa["setup"]["N_monte_carlo"],
                                               "split": fa["setup"]["evaluation_split"], "by_model": crit4}

    # ---- consistency: same model everywhere ----
    s = ec.load_splits()
    app = joblib.load(ml_model.MODEL_PATH)
    p_frozen = frozen["model"].predict_proba(s["X_test"])
    p_app = app["model"].predict_proba(s["X_test"])
    t1_test_acc = t1["test"][name]["metrics"]["accuracy"]["value"]
    consistency = {
        "frozen_predictor": name,
        "tier1_selected": t1["selected_model"]["name"],
        "faithfulness_primary": fa["results"][0]["model"],
        "tier2_predictor": t2["predictor"],
        "live_app_model_class": type(app["model"]).__name__,
        "live_app_predictions_identical_to_frozen_on_test": bool(np.allclose(p_frozen, p_app, atol=1e-7)),
        "frozen_test_accuracy_recomputed": round(float((p_frozen.argmax(1) == s["y_test"]).mean()), 4),
        "tier1_reported_test_accuracy": t1_test_acc,
    }
    consistency["all_consistent"] = (
        consistency["tier1_selected"] == name == t2["predictor"]
        and fa["results"][0]["model"].startswith(name)
        and consistency["live_app_predictions_identical_to_frozen_on_test"]
        and abs(consistency["frozen_test_accuracy_recomputed"] - t1_test_acc) < 1e-4
    )
    t1["consistency_check"] = consistency
    ec.write_json("tier1_metrics.json", t1)

    print("\n=== Batch 2 finalize ===")
    print(f"Frozen shared predictor: {name}  (primary-rule winner was {sel['primary_rule_winner']})")
    for m, c in crit4.items():
        d = c["TreeSHAP_minus_Random"]
        print(f"  {m:<13} TreeSHAP Faith {c['TreeSHAP_mean_faith']:.4f} vs Random {c['Random_mean_faith']:.4f} "
              f"(diff {d['mean_diff']:+.4f}, CI [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}], p={d['wilcoxon_p']:.2g}) "
              f"significant={c['TreeSHAP_significantly_above_random']}")
    print("Consistency:", json.dumps(consistency, indent=2))
    return t1


if __name__ == "__main__":
    main()
