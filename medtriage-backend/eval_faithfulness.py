"""
Task 5: explainer perturbation sensitivity and faithfulness (Fudge score), paper Eqs. 5-7.

  f(x)         = P(Critical | x) of the predictor
  m_k          = mask selecting the k features with the largest |phi_j| of an explainer      (Eq. 5)
  Fudge_N      = (1/N) sum_n | f(x) - f(x + eps_n (.) m_k) |,  eps_n ~ N(0, sigma^2 I)       (Eq. 6)
  Faith_N      = sum_{k=1..K} Fudge_N(f, x, m_k),  K = floor(d/2)                            (Eq. 7)

Noise is added in STANDARDIZED feature space (z-scores from the training split), i.e. x' = x + s_j * eps_j,
with sigma = 0.05. The same noise draws are reused for every explainer on a given record (common random
numbers), so explainer differences come only from the rankings. A random ranking is included as a floor.

Explainers on the Critical-class probability:
  TreeSHAP   shap.TreeExplainer (exact, path-dependent)
  KernelSHAP shap.KernelExplainer, k-means(10) background from the training split, nsamples="auto"
  LIME       lime.LimeTabularExplainer, 5000 samples, seed 42

Evaluated on the VALIDATION split (paper: "mean Faith score on a validation sample"); 95% CIs are
percentile bootstrap over records (B = 2000), with paired TreeSHAP-minus-X differences and Wilcoxon tests.

Run: python eval_faithfulness.py   (needs results/frozen_predictor.joblib from eval_tier1.py)
"""

from __future__ import annotations

import csv
import time
import warnings

import joblib
import numpy as np
import pandas as pd

import eval_common as ec
from ml_model import SEED

SIGMA = 0.05
SIGMA_SENSITIVITY = [0.10, 0.25]  # supplementary only; the paper's primary setting is 0.05
N_MC = 200
N_BOOT = 2000
EXPLAINERS = ["TreeSHAP", "KernelSHAP", "LIME", "Random"]


def _crit(sv) -> np.ndarray:
    sv = sv if not isinstance(sv, list) else np.stack(sv, axis=-1)
    sv = np.asarray(sv)
    return sv[..., ec.CRITICAL] if sv.ndim == 3 else sv


def attributions(model, X_train: pd.DataFrame, X_eval: pd.DataFrame) -> dict:
    import shap
    from lime.lime_tabular import LimeTabularExplainer

    feats = list(X_eval.columns)
    f = lambda A: model.predict_proba(pd.DataFrame(np.asarray(A), columns=feats))[:, ec.CRITICAL]
    out, secs = {}, {}

    t = time.perf_counter()
    out["TreeSHAP"] = _crit(shap.TreeExplainer(model).shap_values(X_eval))
    secs["TreeSHAP"] = time.perf_counter() - t

    t = time.perf_counter()
    bg = shap.kmeans(X_train.to_numpy(), 10)
    kx = shap.KernelExplainer(f, bg)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out["KernelSHAP"] = np.asarray(kx.shap_values(X_eval.to_numpy(), nsamples="auto", silent=True))
    secs["KernelSHAP"] = time.perf_counter() - t

    t = time.perf_counter()
    lx = LimeTabularExplainer(X_train.to_numpy(), feature_names=feats, class_names=["Normal", "Warning", "Critical"],
                              mode="classification", discretize_continuous=True, random_state=SEED)
    proba = lambda A: model.predict_proba(pd.DataFrame(A, columns=feats))
    lime_w = np.zeros(X_eval.shape)
    for i, row in enumerate(X_eval.to_numpy()):
        e = lx.explain_instance(row, proba, labels=(ec.CRITICAL,), num_features=len(feats), num_samples=5000)
        for j, w in e.as_map()[ec.CRITICAL]:
            lime_w[i, j] = w
    out["LIME"] = lime_w
    secs["LIME"] = time.perf_counter() - t

    rng = np.random.default_rng(SEED + 1)
    out["Random"] = rng.random(X_eval.shape)  # random ranking floor
    secs["Random"] = 0.0
    return {"phi": out, "seconds": secs}


def faith_scores(model, X_eval: pd.DataFrame, phi: dict, scale: np.ndarray, sigma: float = SIGMA) -> dict:
    feats = list(X_eval.columns)
    d = len(feats)
    K = d // 2
    rng = np.random.default_rng(SEED)
    Xn = X_eval.to_numpy(dtype=float)
    scores = {e: np.zeros(len(Xn)) for e in phi}
    fudge = {e: np.zeros((len(Xn), K)) for e in phi}
    for i, x in enumerate(Xn):
        fx = model.predict_proba(pd.DataFrame([x], columns=feats))[0, ec.CRITICAL]
        eps = rng.normal(0.0, sigma, size=(N_MC, d))  # shared across explainers (common random numbers)
        for e, P in phi.items():
            order = np.argsort(-np.abs(P[i]), kind="stable")
            total = 0.0
            for k in range(1, K + 1):
                m = np.zeros(d)
                m[order[:k]] = 1.0
                Xp = x + (eps * m) * scale  # perturbation in standardized space, mapped back to raw units
                fz = model.predict_proba(pd.DataFrame(Xp, columns=feats))[:, ec.CRITICAL]
                fk = float(np.mean(np.abs(fx - fz)))
                fudge[e][i, k - 1] = fk
                total += fk
            scores[e][i] = total
    return {"faith": scores, "fudge": fudge, "K": K, "d": d}


def boot_ci(v: np.ndarray, rng) -> list:
    n = len(v)
    means = np.array([v[rng.integers(0, n, n)].mean() for _ in range(N_BOOT)])
    return [round(float(np.percentile(means, 2.5)), 6), round(float(np.percentile(means, 97.5)), 6)]


def evaluate_model(label: str, model, s: dict) -> dict:
    from scipy.stats import wilcoxon

    X_eval = s["X_val"]
    scale = s["X_train"].std(ddof=0).to_numpy()
    print(f"[faith] {label}: computing TreeSHAP / KernelSHAP / LIME on {len(X_eval)} validation records ...")
    att = attributions(model, s["X_train"], X_eval)
    print(f"[faith] {label}: Monte Carlo perturbations (N={N_MC}, sigma={SIGMA}) ...")
    fs = faith_scores(model, X_eval, att["phi"], scale)
    rng = np.random.default_rng(SEED)
    res = {}
    for e in EXPLAINERS:
        v = fs["faith"][e]
        res[e] = {"mean_faith": round(float(v.mean()), 6), "ci95": boot_ci(v, rng), "sd": round(float(v.std(ddof=1)), 6),
                  "median_faith": round(float(np.median(v)), 6),
                  "mean_fudge_by_k": [round(float(x), 6) for x in fs["fudge"][e].mean(0)],
                  "explainer_runtime_s_total": round(att["seconds"][e], 3),
                  "explainer_runtime_ms_per_record": round(1000 * att["seconds"][e] / len(X_eval), 3)}
    paired = {}
    for e in ("KernelSHAP", "LIME", "Random"):
        diff = fs["faith"]["TreeSHAP"] - fs["faith"][e]
        try:
            p = float(wilcoxon(fs["faith"]["TreeSHAP"], fs["faith"][e], zero_method="zsplit").pvalue)
        except ValueError:
            p = None
        paired[f"TreeSHAP_minus_{e}"] = {"mean_diff": round(float(diff.mean()), 6), "ci95": boot_ci(diff, rng),
                                         "wilcoxon_p": p}
    # how often the explainers agree on the top-K feature set
    K = fs["K"]
    top = {e: [frozenset(np.argsort(-np.abs(att["phi"][e][i]), kind="stable")[:K]) for i in range(len(X_eval))]
           for e in ("TreeSHAP", "KernelSHAP", "LIME")}
    agree = {f"{a}_vs_{b}": round(float(np.mean([x == y for x, y in zip(top[a], top[b])])), 4)
             for a, b in (("TreeSHAP", "KernelSHAP"), ("TreeSHAP", "LIME"), ("KernelSHAP", "LIME"))}
    best = max(("TreeSHAP", "KernelSHAP", "LIME"), key=lambda e: res[e]["mean_faith"])
    sens = {}
    for sg in SIGMA_SENSITIVITY:
        print(f"[faith] {label}: supplementary sigma={sg} ...")
        fsg = faith_scores(model, X_eval, att["phi"], scale, sigma=sg)
        sens[str(sg)] = {e: {"mean_faith": round(float(fsg["faith"][e].mean()), 6), "ci95": boot_ci(fsg["faith"][e], rng)}
                         for e in EXPLAINERS}
    return {"model": label, "n_records": len(X_eval), "scores": res, "paired_vs_TreeSHAP": paired,
            "topK_set_agreement": agree, "highest_mean_faith": best, "sigma_sensitivity_supplementary": sens,
            "per_record": {e: [round(float(x), 6) for x in fs["faith"][e]] for e in EXPLAINERS}}


def main() -> dict:
    t0 = time.time()
    s = ec.load_splits()
    frozen = joblib.load(ec.FROZEN_PATH)
    models = [(f"{frozen['name']} (frozen predictor)", frozen["model"])]
    if frozen["name"] != "RandomForest":  # comparison: the primary-rule winner of Tier 1
        models.append(("RandomForest (comparison)", ec.make_model("RandomForest").fit(s["X_train"], s["y_train"])))
    runs = [evaluate_model(lbl, m, s) for lbl, m in models]

    out = {
        "task": "Explainer perturbation sensitivity and faithfulness (Task 5, Eqs. 5-7)",
        "setup": {"f": "P(Critical | x)", "sigma": SIGMA, "N_monte_carlo": N_MC, "d": runs[0] and len(ec.FEATURES),
                  "K": len(ec.FEATURES) // 2, "features": ec.FEATURES,
                  "perturbation_space": "standardized (z-score using training-split mean/SD); MAP and PP perturbed as "
                                        "independent model inputs, as in Eq. 6",
                  "fudge_definition": "mean absolute change of P(Critical)",
                  "evaluation_split": "validation", "ci": f"percentile bootstrap over records, B={N_BOOT}",
                  "noise": "common random numbers: identical noise draws for every explainer per record",
                  "kernelshap": "k-means(10) background from training split, nsamples='auto'",
                  "lime": "LimeTabularExplainer, discretize_continuous=True, 5000 samples, seed 42",
                  "seed": SEED},
        "results": runs,
        "runtime_s": round(time.time() - t0, 1),
    }
    ec.write_json("faithfulness.json", out)
    with open(ec.RESULTS_DIR / "faithfulness_summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "explainer", "mean_faith", "ci95_low", "ci95_high", "sd", "fudge_k1", "fudge_k2",
                    "fudge_k3", "ms_per_record", "diff_vs_TreeSHAP", "diff_ci_low", "diff_ci_high", "wilcoxon_p"])
        for r in runs:
            for e in EXPLAINERS:
                sc = r["scores"][e]
                pd_ = r["paired_vs_TreeSHAP"].get(f"TreeSHAP_minus_{e}", {})
                w.writerow([r["model"], e, sc["mean_faith"], *sc["ci95"], sc["sd"], *sc["mean_fudge_by_k"],
                            sc["explainer_runtime_ms_per_record"], pd_.get("mean_diff", ""),
                            *(pd_.get("ci95") or ["", ""]), pd_.get("wilcoxon_p", "")])

    print("\n=== Faithfulness (validation split, sigma=0.05, N=%d, K=%d) ===" % (N_MC, len(ec.FEATURES) // 2))
    for r in runs:
        print(f"-- {r['model']} (n={r['n_records']})")
        for e in EXPLAINERS:
            sc = r["scores"][e]
            print(f"   {e:<11} Faith = {sc['mean_faith']:.5f}  95% CI [{sc['ci95'][0]:.5f}, {sc['ci95'][1]:.5f}]"
                  f"   {sc['explainer_runtime_ms_per_record']:>9.2f} ms/record")
        for k, v in r["paired_vs_TreeSHAP"].items():
            print(f"   {k:<26} diff {v['mean_diff']:+.5f}  CI [{v['ci95'][0]:+.5f}, {v['ci95'][1]:+.5f}]  p={v['wilcoxon_p']}")
        print(f"   top-K agreement: {r['topK_set_agreement']}   highest mean Faith: {r['highest_mean_faith']}")
        for sg, d in r["sigma_sensitivity_supplementary"].items():
            print(f"   [supplementary sigma={sg}] " + "  ".join(f"{e} {v['mean_faith']:.4f}" for e, v in d.items()))
    return out


if __name__ == "__main__":
    main()
