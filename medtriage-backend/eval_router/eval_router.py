"""
Router evaluation on a labeled held-out query set (Tier 3 item; does not touch results/).

Usage (from medtriage-backend/):  python eval_router/eval_router.py

Reads   eval_router/labeled_queries.csv  (labels written before the router was run on them)
Writes  eval_router/outputs/router_eval_results.json
        eval_router/outputs/per_query_predictions.csv
        eval_router/outputs/threshold_sweep.csv
        eval_router/outputs/threshold_sweep.png   (if matplotlib is available)

Decision rule is the one in router.py: nearest intent by max cosine similarity over the exemplars;
deterministic if similarity >= tau, otherwise open_ended.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import router  # noqa: E402

SEED = 42
B = 2000
OUT = os.path.join(HERE, "outputs")
CLASSES = ["feature_importance", "range_alignment", "threshold_check", "risk_probability", "open_ended"]
TAUS = np.round(np.arange(0.00, 1.0001, 0.01), 2)


def load_queries():
    with open(os.path.join(HERE, "labeled_queries.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        assert r["label"] in CLASSES, r
        r["ambiguous"] = r["ambiguous"] == "1"
    return rows


def decide(nearest, sims, tau):
    return np.where(sims >= tau, nearest, "open_ended")


def metrics(y, p):
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=CLASSES, zero_division=0)
    return {
        "n": int(len(y)),
        "accuracy": round(float(accuracy_score(y, p)), 4),
        "macro_f1": round(float(f1_score(y, p, labels=CLASSES, average="macro", zero_division=0)), 4),
        "per_intent": {c: {"precision": round(float(pr[i]), 4), "recall": round(float(rc[i]), 4),
                           "f1": round(float(f1[i]), 4), "support": int(sup[i])} for i, c in enumerate(CLASSES)},
    }


def bootstrap_ci(y, p, rng):
    n = len(y)
    acc, mf1 = [], []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        acc.append(accuracy_score(y[idx], p[idx]))
        mf1.append(f1_score(y[idx], p[idx], labels=CLASSES, average="macro", zero_division=0))
    q = lambda a: [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)]
    return {"accuracy_95ci": q(acc), "macro_f1_95ci": q(mf1), "B": B, "seed": SEED, "unit": "query"}


def routing_metrics(y, p):
    """Binary view: deterministic handler vs LLM, plus the costly error types."""
    gold_det = y != "open_ended"
    pred_det = p != "open_ended"
    tp = int(np.sum(gold_det & pred_det))
    return {
        "binary_accuracy": round(float(np.mean(gold_det == pred_det)), 4),
        "deterministic_precision": round(tp / max(int(pred_det.sum()), 1), 4),
        "deterministic_recall": round(tp / max(int(gold_det.sum()), 1), 4),
        "open_ended_sent_to_handler": int(np.sum(~gold_det & pred_det)),
        "supported_sent_to_llm": int(np.sum(gold_det & ~pred_det)),
        "wrong_handler": int(np.sum(gold_det & pred_det & (y != p))),
    }


def sweep(y, nearest, sims):
    rows = []
    for t in TAUS:
        p = decide(nearest, sims, t)
        rows.append({"tau": float(t), "accuracy": float(accuracy_score(y, p)),
                     "macro_f1": float(f1_score(y, p, labels=CLASSES, average="macro", zero_division=0))})
    return rows


def best_tau(rows, key="macro_f1"):
    top = max(r[key] for r in rows)
    taus = [r["tau"] for r in rows if abs(r[key] - top) < 1e-12]
    return top, taus


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = load_queries()

    # Held-out check: no query may be an exact copy of a router exemplar.
    exemplars = {e.strip().lower() for ex in router.INTENTS.values() for e in ex}
    leaks = [r["id"] for r in rows if r["query"].strip().lower() in exemplars]
    assert not leaks, f"queries copied from exemplars: {leaks}"

    router.warmup(background=False)
    assert router.ready(), f"embedding model not loaded: {router.status()}"
    tau_cfg = router.THRESHOLD

    # Raw similarities (same model, matrix and max-over-exemplars rule as router.route).
    model, matrix, labels = router._state["model"], router._state["matrix"], np.array(router._state["labels"])
    queries = [r["query"] for r in rows]
    t0 = time.perf_counter()
    q_emb = model.encode(queries, normalize_embeddings=True, convert_to_numpy=True)
    S = q_emb @ matrix.T
    intents = CLASSES[:4]
    per_intent_max = np.stack([S[:, labels == c].max(axis=1) for c in intents], axis=1)
    nearest = np.array(intents)[per_intent_max.argmax(axis=1)]
    sims = per_intent_max.max(axis=1)
    y = np.array([r["label"] for r in rows])

    # Cross-check against the live router.route() decision at the configured tau.
    live = [router.route(q) for q in queries]
    route_ms = [l["latency_ms"] for l in live]
    assert all(l["method"] == "semantic" for l in live)
    p_cfg = decide(nearest, sims, tau_cfg)
    mism = [rows[i]["id"] for i, l in enumerate(live) if l["intent"] != p_cfg[i]]
    assert not mism, f"offline decision differs from router.route(): {mism}"

    rng = np.random.default_rng(SEED)
    amb = np.array([r["ambiguous"] for r in rows])
    hard = np.array([r["difficulty"] == "hard" for r in rows])

    cfg = metrics(y, p_cfg)
    cfg.update(bootstrap_ci(y, p_cfg, rng))
    cfg["routing"] = routing_metrics(y, p_cfg)
    cfg["confusion_matrix"] = {"labels": CLASSES, "rows_gold_cols_pred":
                               confusion_matrix(y, p_cfg, labels=CLASSES).tolist()}
    subsets = {
        "unambiguous_only": metrics(y[~amb], p_cfg[~amb]),
        "paraphrase_only": metrics(y[~hard], p_cfg[~hard]),
        "hard_only": metrics(y[hard], p_cfg[hard]),
    }
    for k in subsets:
        subsets[k] = {kk: subsets[k][kk] for kk in ("n", "accuracy", "macro_f1")}

    # Nearest-intent accuracy on supported queries (ignores tau): exemplar coverage ceiling.
    det = y != "open_ended"
    nearest_acc = round(float(np.mean(nearest[det] == y[det])), 4)

    sw = sweep(y, nearest, sims)
    top_f1, taus_f1 = best_tau(sw, "macro_f1")
    top_acc, taus_acc = best_tau(sw, "accuracy")
    tau_best = float(np.median(taus_f1))
    tau_best = min(taus_f1, key=lambda t: abs(t - tau_best))
    best = metrics(y, decide(nearest, sims, tau_best))
    best["routing"] = routing_metrics(y, decide(nearest, sims, tau_best))

    # Honest estimate of a tuned tau: pick tau on 4 folds, score on the held-out fold (5-fold, seed 42).
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = np.empty(len(y), dtype=object)
    fold_taus = []
    for tr, te in skf.split(np.zeros(len(y)), y):
        _, ts = best_tau(sweep(y[tr], nearest[tr], sims[tr]), "macro_f1")
        t = min(ts, key=lambda v: abs(v - float(np.median(ts))))
        fold_taus.append(t)
        oof[te] = decide(nearest[te], sims[te], t)
    oof = oof.astype(str)
    cv = {kk: v for kk, v in metrics(y, oof).items() if kk in ("n", "accuracy", "macro_f1")}
    cv["fold_taus"] = fold_taus

    sims_by_gold = {c: {"median": round(float(np.median(sims[y == c])), 4),
                        "min": round(float(sims[y == c].min()), 4),
                        "max": round(float(sims[y == c].max()), 4)} for c in CLASSES}

    result = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "router": {"model": router.MODEL_NAME, "configured_threshold": tau_cfg,
                   "exemplars": {k: len(v) for k, v in router.INTENTS.items()},
                   "decision_rule": "nearest intent by max cosine over exemplars; deterministic if sim >= tau else open_ended"},
        "dataset": {"file": "eval_router/labeled_queries.csv", "n": len(rows),
                    "per_label": {c: int(np.sum(y == c)) for c in CLASSES},
                    "hard": int(hard.sum()), "ambiguous": int(amb.sum()),
                    "exemplar_copies": 0,
                    "labeling": "labels written from the intent scope definitions in eval_router/README.md before the router was run; not changed afterwards"},
        "at_configured_threshold": cfg,
        "subsets_at_configured_threshold": subsets,
        "nearest_intent_accuracy_supported_queries": nearest_acc,
        "threshold_sweep": {
            "grid": "0.00-1.00 step 0.01",
            "best_macro_f1": round(top_f1, 4), "taus_reaching_best_macro_f1": taus_f1,
            "best_accuracy": round(top_acc, 4), "taus_reaching_best_accuracy": taus_acc,
            "selected_tau": tau_best, "metrics_at_selected_tau": best,
            "caveat": "tau selected on the same 130 queries it is scored on (optimistic); see cv_tuned_tau",
        },
        "cv_tuned_tau": cv,
        "similarity_by_gold_label": sims_by_gold,
        "route_latency_ms": {"median": round(float(np.median(route_ms)), 2),
                             "p95": round(float(np.percentile(route_ms, 95)), 2)},
        "batch_encode_s": round(time.perf_counter() - t0, 3),
    }
    with open(os.path.join(OUT, "router_eval_results.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    p_best = decide(nearest, sims, tau_best)
    with open(os.path.join(OUT, "per_query_predictions.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "query", "label", "difficulty", "ambiguous", "nearest_intent", "similarity",
                    f"pred_tau_{tau_cfg:.2f}", f"correct_tau_{tau_cfg:.2f}", f"pred_tau_{tau_best:.2f}"]
                   + [f"sim_{c}" for c in intents])
        for i, r in enumerate(rows):
            w.writerow([r["id"], r["query"], r["label"], r["difficulty"], int(r["ambiguous"]), nearest[i],
                        round(float(sims[i]), 4), p_cfg[i], int(p_cfg[i] == y[i]), p_best[i]]
                       + [round(float(v), 4) for v in per_intent_max[i]])
    with open(os.path.join(OUT, "threshold_sweep.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["tau", "accuracy", "macro_f1"])
        w.writeheader()
        for r in sw:
            w.writerow({k: round(v, 4) for k, v in r.items()})

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5.5, 3.2), dpi=200)
        ax.plot(TAUS, [r["accuracy"] for r in sw], label="Accuracy")
        ax.plot(TAUS, [r["macro_f1"] for r in sw], label="Macro F1")
        ax.axvline(tau_cfg, ls="--", c="gray", lw=1)
        ax.text(tau_cfg + 0.01, 0.05, f"configured τ={tau_cfg:.2f}", fontsize=7, color="gray")
        ax.set_xlabel("Similarity threshold τ"); ax.set_ylabel("Score"); ax.set_ylim(0, 1); ax.set_xlim(0.2, 0.9)
        ax.legend(fontsize=7); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(os.path.join(OUT, "threshold_sweep.png")); plt.close(fig)
    except Exception as e:  # plot is optional
        print("plot skipped:", e)

    print(json.dumps({k: result[k] for k in ("at_configured_threshold", "subsets_at_configured_threshold",
                                              "nearest_intent_accuracy_supported_queries", "threshold_sweep",
                                              "cv_tuned_tau", "similarity_by_gold_label")}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
