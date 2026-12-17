"""
Tier 1 baselines and the label-noise ceiling (standalone; writes ONLY to results_baselines/).

Same data and split as the frozen Batch 2 evaluation (eval_tier1.py):
  cleaned UCI Maternal Health Risk (451 rows), grouped 70/15/15 split, seed 42 (ml_model.grouped_split).
The split is re-derived with the same code and then checked against results/tier1_metrics.json
(split sizes, test class counts, and the frozen XGBoost confusion matrix on the re-derived test split).

Baselines (all fit on the TRAIN split only, evaluated once on the TEST split; the metric and bootstrap
code is imported from eval_tier1.py so the numbers are directly comparable with results/tier1_metrics.json):
  1. Majority class      constant prediction = most frequent TRAIN class; scores = TRAIN class priors.
  2. Guideline rule      paper Table 2 thresholds (config/thresholds.json, read through thresholds.py).
                         Each vital is classified Normal / Warning / Critical with thresholds.classify();
                         the patient label is the most severe vital tier (Critical > Warning > Normal).
                         Primary variant uses every Table 2 vital present in the data
                         (SBP, DBP, HR, Temperature, MAP, PP; SpO2 is not in the dataset).
                         A second variant uses only the four measured vitals (SBP, DBP, HR, Temperature).
                         The rule is a COMPARATOR ONLY: it is not wired into the app (no safety-net override).
                         It yields hard labels, so its AUROC/AUPRC are single-operating-point values.
  3. Logistic regression StandardScaler + multinomial LogisticRegression (L2, alpha=1 i.e. C=1, lbfgs), same 6 features,
                         no tuning on the test split.
Frozen tree ensembles (XGBoost frozen predictor, LightGBM, RandomForest) are re-scored on the same test split
for paired bootstrap differences; their CV numbers are read from results/tier1_metrics.json (read-only).

Label-noise ceiling: see ceiling() below.

Run (from medtriage-backend/):  python results_baselines/eval_baselines.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BACKEND = HERE.parent
sys.path.insert(0, str(BACKEND))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (brier_score_loss, confusion_matrix,  # noqa: E402
                             precision_recall_fscore_support, recall_score)
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

import data_pipeline  # noqa: E402
import eval_common as ec  # noqa: E402
import eval_tier1 as t1  # noqa: E402  (point_metrics, bootstrap, fn_critical, ece; no side effects on import)
import thresholds  # noqa: E402
from ml_model import SEED  # noqa: E402

OUT_DIR = HERE
TIER1_JSON = ec.RESULTS_DIR / "tier1_metrics.json"
LABELS, NAMES = t1.LABELS, t1.NAMES
N_BOOT = t1.N_BOOT
RULE_VITALS_ALL = ["SBP", "DBP", "HR", "Temperature", "MAP", "PP"]
RULE_VITALS_MEASURED = ["SBP", "DBP", "HR", "Temperature"]
TIER_TO_CLASS = {"normal": 0, "warning": 1, "critical": 2}
TREES = ["XGBoost", "LightGBM", "RandomForest"]


# ---------------------------------------------------------------------------
# Baseline models (sklearn-like: fit / predict_proba)
# ---------------------------------------------------------------------------
class MajorityClass:
    def fit(self, X, y):
        counts = np.bincount(y, minlength=3)
        self.prior_ = counts / counts.sum()
        self.majority_ = int(counts.argmax())
        return self

    def predict_proba(self, X):
        return np.tile(self.prior_, (len(X), 1))


class GuidelineRule:
    """Patient label = most severe Table 2 tier across `vitals`. One-hot output (hard decision)."""

    def __init__(self, vitals):
        self.vitals = list(vitals)

    def fit(self, X, y):  # nothing is learned
        return self

    def tiers(self, X: pd.DataFrame) -> np.ndarray:
        out = np.zeros(len(X), dtype=int)
        for v in self.vitals:
            col = np.array([TIER_TO_CLASS[thresholds.classify(v, float(x))[0]] for x in X[v]])
            out = np.maximum(out, col)
        return out

    def predict_proba(self, X):
        return np.eye(3)[self.tiers(X)]


def rule_trigger_breakdown(X: pd.DataFrame, y: np.ndarray) -> dict:
    """For each vital: how many records of each TRUE class it puts in each Table 2 tier (explains rule errors)."""
    out = {}
    for v in RULE_VITALS_ALL:
        tiers = np.array([TIER_TO_CLASS[thresholds.classify(v, float(x))[0]] for x in X[v]])
        out[v] = {f"true_{NAMES[c]}": {NAMES[t]: int(((y == c) & (tiers == t)).sum()) for t in LABELS} for c in LABELS}
    return out


def logistic_regression():
    return make_pipeline(StandardScaler(), LogisticRegression(alpha=1.0, max_iter=5000, random_state=SEED))


BASELINES = {
    "MajorityClass": MajorityClass,
    "GuidelineRule_Table2": lambda: GuidelineRule(RULE_VITALS_ALL),
    "GuidelineRule_measured4": lambda: GuidelineRule(RULE_VITALS_MEASURED),
    "LogisticRegression": logistic_regression,
}
HARD_LABEL_MODELS = {"GuidelineRule_Table2", "GuidelineRule_measured4"}
CONSTANT_MODELS = {"MajorityClass"}


# ---------------------------------------------------------------------------
# Label-noise ceiling
# ---------------------------------------------------------------------------
def ceiling(y: np.ndarray, groups: np.ndarray) -> dict:
    """Upper bound on what ANY deterministic classifier of the model inputs can score on a fixed set of records.

    Records with identical model inputs (same Group = same SBP, DBP, HR, Temperature; MAP and PP are functions
    of these) must receive the same prediction. Within a group the best possible choice is the group's most
    frequent label, so the maximum achievable accuracy is

        ceiling_acc = (1 / N) * sum_over_groups max_c n_{g,c}

    The 'oracle' below is that classifier, fitted on the evaluated records themselves (in-sample, so it is an
    upper bound, not an achievable model). Ties between labels inside a group are broken toward the MORE severe
    class (accuracy is unaffected by the tie-break; per-class metrics are, so a less-severe tie-break is also
    reported for the Critical class). The ceiling on per-class recall alone is trivial (predict that class for
    everything), so the per-class numbers are those of the accuracy-maximising oracle, not separate bounds.
    """
    df = pd.DataFrame({"y": y, "g": groups})
    pred_sev, pred_low = np.empty(len(df), dtype=int), np.empty(len(df), dtype=int)
    n_conflict_groups = n_conflict_rows = n_tie_groups = 0
    for g, sub in df.groupby("g"):
        counts = np.bincount(sub["y"], minlength=3)
        best = np.flatnonzero(counts == counts.max())
        pred_sev[sub.index] = best.max()
        pred_low[sub.index] = best.min()
        if (counts > 0).sum() > 1:
            n_conflict_groups += 1
            n_conflict_rows += len(sub)
        if len(best) > 1:
            n_tie_groups += 1
    m_sev = t1.point_metrics(y, np.eye(3)[pred_sev])
    m_low = t1.point_metrics(y, np.eye(3)[pred_low])
    keep = [k for k in m_sev if not k.endswith((".auroc", ".auprc"))]
    return {
        "n_records": int(len(y)),
        "n_groups": int(df["g"].nunique()),
        "groups_with_conflicting_labels": n_conflict_groups,
        "records_in_conflicting_groups": n_conflict_rows,
        "groups_with_tied_majority": n_tie_groups,
        "ceiling_accuracy": round(m_sev["accuracy"], 4),
        "irreducible_error_rate": round(1 - m_sev["accuracy"], 4),
        "records_unavoidably_misclassified": int(round((1 - m_sev["accuracy"]) * len(y))),
        "oracle_metrics_tie_to_more_severe": {k: round(m_sev[k], 4) for k in keep},
        "oracle_metrics_tie_to_less_severe": {k: round(m_low[k], 4) for k in keep},
        "oracle_confusion_tie_to_more_severe": confusion_matrix(y, pred_sev, labels=LABELS).tolist(),
        "oracle_FN_critical_tie_to_more_severe": t1.fn_critical(y, pred_sev),
        "oracle_FN_critical_tie_to_less_severe": t1.fn_critical(y, pred_low),
    }


def raw_with_age_bs() -> pd.DataFrame:
    """Re-apply data_pipeline's cleaning while KEEPING Age and BS (not model inputs), row-aligned with the clean set."""
    raw = pd.read_csv(data_pipeline.CSV_PATH)
    raw.columns = [c.strip() for c in raw.columns]
    raw = raw.drop_duplicates().reset_index(drop=True)
    df = raw.rename(columns={"SystolicBP": "SBP", "DiastolicBP": "DBP", "HeartRate": "HR", "BodyTemp": "Temperature"})
    df["Risk"] = df["RiskLevel"].str.strip().str.lower().map(data_pipeline.LABEL_MAP).astype(int)
    is_f = df["Temperature"] > 50
    df.loc[is_f, "Temperature"] = ((df.loc[is_f, "Temperature"] - 32) * 5 / 9).round(2)
    lim = thresholds.PHYSIOLOGICAL_LIMITS
    ok = pd.Series(True, index=df.index)
    for col in ("SBP", "DBP", "HR", "Temperature"):
        ok &= df[col].between(lim[col]["min"], lim[col]["max"])
    ok &= df["SBP"] > df["DBP"]
    return df[ok].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------
def cross_validate(factory, X, y, g) -> dict:
    """Same protocol as eval_tier1.cross_validate (5-fold StratifiedGroupKFold on train+validation, seed 42)."""
    cv = StratifiedGroupKFold(n_splits=t1.N_FOLDS, shuffle=True, random_state=SEED)
    oof = np.zeros((len(y), 3))
    folds = []
    for k, (tr, va) in enumerate(cv.split(X, y, g)):
        m = factory().fit(X.iloc[tr], y[tr])
        pr = m.predict_proba(X.iloc[va])
        oof[va] = pr
        pred = pr.argmax(1)
        folds.append({
            "fold": k + 1, "n": int(len(va)),
            "critical_recall": float(recall_score(y[va] == 2, pred == 2, average="binary", zero_division=0)),
            "macro_f1": float(precision_recall_fscore_support(y[va], pred, labels=LABELS, average="macro",
                                                              zero_division=0)[2]),
            "accuracy": float((pred == y[va]).mean()),
        })
    cr = np.array([f["critical_recall"] for f in folds])
    yb = (y == 2).astype(int)
    return {
        "folds": folds,
        "critical_recall_mean": round(float(cr.mean()), 4),
        "critical_recall_sd": round(float(cr.std(ddof=1)), 4),
        "macro_f1_mean": round(float(np.mean([f["macro_f1"] for f in folds])), 4),
        "accuracy_mean": round(float(np.mean([f["accuracy"] for f in folds])), 4),
        "oof_critical_ece": round(t1.ece(yb, oof[:, 2]), 4),
        "oof_critical_brier": round(float(brier_score_loss(yb, oof[:, 2])), 4),
    }


def evaluate_test(y, proba) -> dict:
    pred = proba.argmax(1)
    return {
        "metrics": t1.bootstrap(y, proba),
        "missed_critical": t1.fn_critical(y, pred),
        "confusion_matrix": {"labels": NAMES, "rows_true_cols_pred": confusion_matrix(y, pred, labels=LABELS).tolist()},
        "test_critical_ece": round(t1.ece((y == 2).astype(int), proba[:, 2]), 4),
    }


DIFF_KEYS = ["accuracy", "macro.f1", "Critical.recall", "Critical.precision", "Critical.f1", "macro.auroc"]


def paired_diff(y, proba_a, proba_b) -> dict:
    """Paired bootstrap of metric(a) - metric(b) on the same resampled test records (same RNG as tier1)."""
    rng = np.random.default_rng(SEED)
    pa, pb = t1.point_metrics(y, proba_a), t1.point_metrics(y, proba_b)
    draws = {k: [] for k in DIFF_KEYS}
    n = len(y)
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 3:
            continue
        ma, mb = t1.point_metrics(y[idx], proba_a[idx]), t1.point_metrics(y[idx], proba_b[idx])
        for k in DIFF_KEYS:
            draws[k].append(ma[k] - mb[k])
    out = {}
    for k in DIFF_KEYS:
        arr = np.array(draws[k])
        out[k] = {"diff": round(pa[k] - pb[k], 4),
                  "ci95": [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)],
                  "share_of_resamples_a_ge_b": round(float((arr >= 0).mean()), 4)}
    return out


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def main() -> dict:
    t0 = time.time()
    tier1 = json.loads(TIER1_JSON.read_text(encoding="utf-8"))  # read-only

    # ---- data + split, verified against the frozen Tier 1 run ----
    data, audit = data_pipeline.load_clean_dataset()
    tr, va, te = ec.grouped_split(data)
    s = ec.load_splits()
    X_tr, y_tr, X_te, y_te = s["X_train"], s["y_train"], s["X_test"], s["y_test"]
    X_dev = pd.concat([s["X_train"], s["X_val"]], ignore_index=True)
    y_dev = np.concatenate([s["y_train"], s["y_val"]])
    g_dev = np.concatenate([s["g_train"], s["g_val"]])

    frozen = joblib.load(ec.FROZEN_PATH)  # read-only
    xgb_frozen = frozen["model"]
    xgb_cm = confusion_matrix(y_te, xgb_frozen.predict_proba(X_te).argmax(1), labels=LABELS).tolist()
    ds = tier1["dataset"]
    checks = {
        "clean_rows": [audit["clean_rows"], ds["clean_rows"]],
        "split_sizes": [{"train": len(tr), "validation": len(va), "test": len(te)}, ds["split_sizes"]],
        "test_class_counts": [{c: int((y_te == i).sum()) for i, c in enumerate(NAMES)}, ds["test_class_counts"]],
        "frozen_xgboost_test_confusion": [xgb_cm, tier1["test"]["XGBoost"]["confusion_matrix"]["rows_true_cols_pred"]],
    }
    split_check = {k: {"recomputed": a, "tier1_metrics_json": b, "match": a == b} for k, (a, b) in checks.items()}
    split_check["no_group_overlap"] = not (set(data["Group"].iloc[tr]) & set(data["Group"].iloc[te])
                                          or set(data["Group"].iloc[va]) & set(data["Group"].iloc[te])
                                          or set(data["Group"].iloc[tr]) & set(data["Group"].iloc[va]))
    split_check["test_indices_sha256"] = hashlib.sha256(",".join(map(str, sorted(te.tolist()))).encode()).hexdigest()
    if not all(v["match"] for v in split_check.values() if isinstance(v, dict)) or not split_check["no_group_overlap"]:
        raise SystemExit("Split does not match results/tier1_metrics.json: " + json.dumps(split_check, indent=2))
    print("[baselines] split verified identical to results/tier1_metrics.json")

    y_all, g_all = data["Risk"].to_numpy(), data["Group"].to_numpy()

    # ---- test-set probabilities for every model ----
    proba, cv_res = {}, {}
    for name, factory in BASELINES.items():
        print(f"[baselines] {name}: CV on dev pool + fit on train, score test ...")
        cv_res[name] = cross_validate(factory, X_dev, y_dev, g_dev)
        proba[name] = factory().fit(X_tr, y_tr).predict_proba(X_te)
    proba["XGBoost"] = xgb_frozen.predict_proba(X_te)
    for name in ("LightGBM", "RandomForest"):
        proba[name] = ec.make_model(name).fit(X_tr, y_tr).predict_proba(X_te)

    test_res = {n: evaluate_test(y_te, p) for n, p in proba.items()}
    for n in TREES:  # re-scored trees must reproduce the frozen Tier 1 numbers exactly
        ref = tier1["test"][n]
        same_cm = test_res[n]["confusion_matrix"]["rows_true_cols_pred"] == ref["confusion_matrix"]["rows_true_cols_pred"]
        same_m = all(test_res[n]["metrics"][k] == ref["metrics"][k] for k in ref["metrics"])
        split_check[f"{n}_reproduces_tier1"] = bool(same_cm and same_m)
        if not (same_cm and same_m):
            raise SystemExit(f"{n} re-score differs from results/tier1_metrics.json")
    for n in TREES:
        cv_res[n] = {k: v for k, v in tier1["cross_validation"][n].items() if k != "oof_multiclass_logloss"}
        cv_res[n]["source"] = "results/tier1_metrics.json (read-only)"

    # ---- paired differences: each baseline minus each tree ensemble ----
    diffs = {b: {t: paired_diff(y_te, proba[b], proba[t]) for t in TREES} for b in BASELINES}

    # ---- where does a simple baseline match or beat a tree ensemble? ----
    flags = []
    for b in BASELINES:
        for t in TREES:
            for k in DIFF_KEYS + ["macro.auprc", "Critical.auroc", "Critical.auprc"]:
                vb, vt = test_res[b]["metrics"][k]["value"], test_res[t]["metrics"][k]["value"]
                if vb >= vt:
                    flags.append({"baseline": b, "tree": t, "metric": k, "baseline_value": vb, "tree_value": vt,
                                  "relation": "equal" if vb == vt else "baseline_higher",
                                  "note": "single operating point (hard labels)" if b in HARD_LABEL_MODELS and
                                  ("auroc" in k or "auprc" in k) else ""})
            fb = test_res[b]["missed_critical"]["FN_critical"]
            ft = test_res[t]["missed_critical"]["FN_critical"]
            if fb <= ft:
                flags.append({"baseline": b, "tree": t, "metric": "FN_critical (lower is better)",
                              "baseline_value": fb, "tree_value": ft,
                              "relation": "equal" if fb == ft else "baseline_better", "note": ""})
        for t in TREES:
            cb, ct = cv_res[b], cv_res[t]
            for k in ("critical_recall_mean", "macro_f1_mean", "accuracy_mean"):
                if cb[k] >= ct[k]:
                    flags.append({"baseline": b, "tree": t, "metric": f"CV {k}", "baseline_value": cb[k],
                                  "tree_value": ct[k], "relation": "equal" if cb[k] == ct[k] else "baseline_higher",
                                  "note": "5-fold grouped CV on train+validation"})

    # ---- label-noise ceiling ----
    raw = raw_with_age_bs()
    aligned = (len(raw) == len(data) and
               np.allclose(raw[["SBP", "DBP", "HR", "Temperature"]].to_numpy(float),
                           data[["SBP", "DBP", "HR", "Temperature"]].to_numpy(float)) and
               (raw["Risk"].to_numpy() == y_all).all())
    if not aligned:
        raise SystemExit("Age/BS re-derivation is not row-aligned with data_pipeline output")
    g6 = raw.groupby(["Age", "SBP", "DBP", "BS", "Temperature", "HR"]).ngroup().to_numpy()
    ceil = {
        "definition": ceiling.__doc__.strip(),
        "grouping_keys_model_inputs": ["SBP", "DBP", "HR", "Temperature"],
        "whole_dataset": ceiling(y_all, g_all),
        "test_split": ceiling(y_te, s["g_test"]),
        "train_split": ceiling(y_tr, s["g_train"]),
        "validation_split": ceiling(s["y_val"], s["g_val"]),
        "dev_pool_train_plus_validation": ceiling(y_dev, g_dev),
        "context_with_age_and_bs": {
            "note": ("Same ceiling if Age and blood sugar (BS), which are in the raw UCI file but are NOT model inputs, "
                     "were added to the grouping keys. Shows how much of the conflict is missing information rather "
                     "than inconsistent labelling. Not achievable by the current 6-feature model."),
            "whole_dataset": ceiling(y_all, g6),
            "test_split": ceiling(y_te, g6[te]),
        },
    }
    if ceil["whole_dataset"]["records_in_conflicting_groups"] != audit["rows_with_conflicting_labels"]:
        raise SystemExit("conflicting-row count differs from data/audit_report.json")

    out = {
        "task": "Tier 1 baselines and label-noise ceiling (standalone, results/ untouched)",
        "dataset": {**tier1["dataset"], "test_indices_sha256": split_check["test_indices_sha256"]},
        "split_verification": split_check,
        "protocol": {
            "fit": "baselines fit on TRAIN split only; evaluated once on TEST split",
            "test_metrics": f"eval_tier1.point_metrics / bootstrap: 95% percentile CI, B={N_BOOT}, record-level, seed {SEED}",
            "cv": "same as eval_tier1: 5-fold StratifiedGroupKFold on train+validation, seed 42",
            "paired_differences": "baseline minus tree ensemble, paired bootstrap on identical resamples (B=2000)",
            "trees": "XGBoost = frozen predictor (results/frozen_predictor.joblib, read-only); LightGBM/RandomForest "
                     "refit with ml_model.make_model on train; all three reproduce results/tier1_metrics.json exactly",
            "guideline_rule": {"source": str(thresholds.CONFIG_PATH.name) + " (" + thresholds.CONFIG["version"] + ")",
                               "per_vital": thresholds.CONFIG["classification_rule"],
                               "patient_label": "most severe tier across the vitals used",
                               "vitals_primary": RULE_VITALS_ALL, "vitals_measured_only": RULE_VITALS_MEASURED,
                               "spo2": "not in the dataset; not used",
                               "deployment": "comparator only; not wired into the app (no safety-net override)",
                               "auroc_auprc": "hard labels -> single operating point; not comparable to ranked scores"},
            "majority_class": "most frequent TRAIN class, scores = TRAIN priors (AUROC 0.5 by construction)",
            "logistic_regression": "StandardScaler + LogisticRegression(alpha=1 (= C=1 in sklearn < 1.10), lbfgs, multinomial, max_iter=5000), "
                                   "6 features, no tuning",
        },
        "majority_class_train": NAMES[MajorityClass().fit(None, y_tr).majority_],
        "cross_validation": cv_res,
        "test": test_res,
        "paired_differences_vs_trees": diffs,
        "baseline_matches_or_beats_tree": flags,
        "guideline_rule_trigger_breakdown": {
            "note": "records per (true class, per-vital Table 2 tier); patient label = most severe vital tier",
            "test_split": rule_trigger_breakdown(X_te, y_te),
            "whole_dataset": rule_trigger_breakdown(data[ec.FEATURES], y_all),
        },
        "label_noise_ceiling": ceil,
        "runtime_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "baselines_metrics.json").write_text(json.dumps(out, indent=2, default=ec._json_default), encoding="utf-8")

    order = list(BASELINES) + TREES
    with open(OUT_DIR / "baselines_comparison.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "kind", "test_accuracy", "acc_ci_low", "acc_ci_high", "test_macro_f1", "macro_f1_ci_low",
                    "macro_f1_ci_high", "critical_precision", "critical_recall", "critical_recall_ci_low",
                    "critical_recall_ci_high", "critical_f1", "macro_auroc", "macro_auprc", "auc_note",
                    "FN_critical", "n_critical_test", "cv_accuracy", "cv_macro_f1", "cv_critical_recall_mean",
                    "cv_critical_recall_sd"])
        for n in order:
            m, fn, c = test_res[n]["metrics"], test_res[n]["missed_critical"], cv_res[n]
            kind = "tree_ensemble" if n in TREES else "baseline"
            note = ("single operating point" if n in HARD_LABEL_MODELS else
                    "constant scores" if n in CONSTANT_MODELS else "")
            w.writerow([n, kind, m["accuracy"]["value"], *m["accuracy"]["ci95"], m["macro.f1"]["value"],
                        *m["macro.f1"]["ci95"], m["Critical.precision"]["value"], m["Critical.recall"]["value"],
                        *m["Critical.recall"]["ci95"], m["Critical.f1"]["value"], m["macro.auroc"]["value"],
                        m["macro.auprc"]["value"], note, fn["FN_critical"], fn["n_critical_in_test"],
                        c["accuracy_mean"], c["macro_f1_mean"], c["critical_recall_mean"], c["critical_recall_sd"]])
        ct = ceil["test_split"]
        w.writerow(["LabelNoiseCeiling_oracle", "upper_bound", ct["ceiling_accuracy"], "", "",
                    ct["oracle_metrics_tie_to_more_severe"]["macro.f1"], "", "",
                    ct["oracle_metrics_tie_to_more_severe"]["Critical.precision"],
                    ct["oracle_metrics_tie_to_more_severe"]["Critical.recall"], "", "",
                    ct["oracle_metrics_tie_to_more_severe"]["Critical.f1"], "", "", "in-sample oracle, not a model",
                    ct["oracle_FN_critical_tie_to_more_severe"]["FN_critical"], ct["n_records"],
                    ceil["dev_pool_train_plus_validation"]["ceiling_accuracy"], "", "", ""])
    with open(OUT_DIR / "baselines_per_class.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "class_or_average", "metric", "value", "ci95_low", "ci95_high"])
        for n in order:
            for k, v in test_res[n]["metrics"].items():
                if k.startswith("_"):
                    continue
                grp, _, met = k.partition(".") if "." in k else ("overall", "", k)
                ci = v["ci95"] or [None, None]
                w.writerow([n, grp, met, v["value"], ci[0], ci[1]])
    with open(OUT_DIR / "paired_differences.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["baseline", "tree", "metric", "baseline_minus_tree", "ci95_low", "ci95_high", "share_baseline_ge_tree"])
        for b in BASELINES:
            for t in TREES:
                for k, v in diffs[b][t].items():
                    w.writerow([b, t, k, v["diff"], *v["ci95"], v["share_of_resamples_a_ge_b"]])
    with open(OUT_DIR / "label_noise_ceiling.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["scope", "grouping", "n_records", "n_groups", "conflicting_groups", "records_in_conflicting_groups",
                    "ceiling_accuracy", "irreducible_error_rate", "records_unavoidably_misclassified",
                    "oracle_macro_f1", "oracle_critical_recall_tie_severe", "oracle_critical_recall_tie_less_severe"])
        rows = [(k, "model inputs", ceil[k]) for k in ("whole_dataset", "dev_pool_train_plus_validation", "train_split",
                                                        "validation_split", "test_split")]
        rows += [(k, "model inputs + Age + BS", ceil["context_with_age_and_bs"][k]) for k in ("whole_dataset", "test_split")]
        for scope, grp, c in rows:
            w.writerow([scope, grp, c["n_records"], c["n_groups"], c["groups_with_conflicting_labels"],
                        c["records_in_conflicting_groups"], c["ceiling_accuracy"], c["irreducible_error_rate"],
                        c["records_unavoidably_misclassified"], c["oracle_metrics_tie_to_more_severe"]["macro.f1"],
                        c["oracle_metrics_tie_to_more_severe"]["Critical.recall"],
                        c["oracle_metrics_tie_to_less_severe"]["Critical.recall"]])
    pd.DataFrame({"position_in_clean_dataset": te, "Group": data["Group"].iloc[te].to_numpy(), "Risk": y_te,
                  **{f: X_te[f].to_numpy() for f in ec.FEATURES}}).to_csv(OUT_DIR / "test_split_records.csv", index=False)

    # ---- console summary ----
    print(f"\n{'model':<26}{'acc':>7}{'macroF1':>9}{'CritR':>7}{'CritP':>7}{'mAUROC':>8}{'FNcrit':>8}{'CV acc':>8}{'CV CritR':>9}")
    for n in order:
        m, fn, c = test_res[n]["metrics"], test_res[n]["missed_critical"], cv_res[n]
        print(f"{n:<26}{m['accuracy']['value']:>7.3f}{m['macro.f1']['value']:>9.3f}{m['Critical.recall']['value']:>7.3f}"
              f"{m['Critical.precision']['value']:>7.3f}{m['macro.auroc']['value']:>8.3f}"
              f"{fn['FN_critical']:>5}/{fn['n_critical_in_test']:<2}{c['accuracy_mean']:>8.3f}{c['critical_recall_mean']:>9.3f}")
    print(f"\nCeiling accuracy: whole {ceil['whole_dataset']['ceiling_accuracy']}, test {ceil['test_split']['ceiling_accuracy']}")
    print(f"Baseline >= tree on {len(flags)} (baseline, tree, metric) pairs; see baselines_metrics.json")
    return out


if __name__ == "__main__":
    main()
