"""
XGBoost + TreeSHAP risk model for MedTriage AI.

Training data: the REAL UCI Maternal Health Risk dataset (see data_pipeline.py):
  low risk -> Normal, mid risk -> Warning, high risk -> Critical.
Cleaning (duplicates, physiological outliers) happens BEFORE the grouped
train / validation / test split (~70 / 15 / 15, seed 42; identical inputs never straddle splits).

Model features (6): SBP, DBP, HR, Temperature, MAP, PP.
SpO2 is NOT a model feature; it stays in the UI only as a simulated auxiliary channel.
Scripted crisis cases (SBP >= 180 / DBP >= 120) are synthetic scenarios and never enter any split.

The trained bundle also stores the dynamic AI-observed IQR and the guideline alignment
coefficient Omega (alignment.py), computed from the TRAINING-set predictions.

Run `python ml_model.py` to (re)train and print the evaluation report.
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

import alignment
import data_pipeline
from data_pipeline import FEATURES

SEED = 42
logger = logging.getLogger(__name__)
# Max allowed |phi_0 + sum(phi) - raw margin| per class. XGBoost works in float32 (observed error ~2e-6).
ADDITIVITY_TOL = 1e-4
MODEL_PATH = Path(os.getenv("MODEL_PATH", Path(__file__).with_name("patient_risk_model.joblib")))

CLASS_NAMES: Dict[int, str] = {0: "Normal", 1: "Warning", 2: "Critical"}
# Map model classes to the status keys used by the React frontend
CLASS_TO_STATUS: Dict[int, str] = {0: "stable", 1: "moderate", 2: "critical"}

FEATURE_INFO = {
    "SBP": {"label": "Systolic BP", "unit": "mmHg"},
    "DBP": {"label": "Diastolic BP", "unit": "mmHg"},
    "HR": {"label": "Heart Rate", "unit": "bpm"},
    "Temperature": {"label": "Body Temp", "unit": "°C"},
    "MAP": {"label": "Mean Arterial Pressure", "unit": "mmHg"},
    "PP": {"label": "Pulse Pressure", "unit": "mmHg"},
}


# ---------------------------------------------------------------------------
# 1) Training on the real dataset
# ---------------------------------------------------------------------------
def make_model(name: str = "XGBoost"):
    """Model specs shared by the live app and the Batch 2 evaluation suite. Fixed hyper-parameters, seed 42,
    single-threaded (n_jobs=1) so results and latency are reproducible."""
    if name == "XGBoost":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.05, subsample=0.9,
                             colsample_bytree=0.9, objective="multi:softprob", num_class=3,
                             eval_metric="mlogloss", random_state=SEED, n_jobs=1)
    if name == "LightGBM":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=200, max_depth=5, num_leaves=15, learning_rate=0.05,
                              subsample=0.9, subsample_freq=1, colsample_bytree=0.9, min_child_samples=5,
                              objective="multiclass", random_state=SEED, n_jobs=1, verbose=-1)
    if name == "RandomForest":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=SEED, n_jobs=1)
    raise ValueError(name)


def grouped_split(data: pd.DataFrame):
    """Grouped ~70/15/15 train/validation/test split (seed 42) shared by training and the evaluation suite.
    Rows with identical model inputs always land in the same split (no leakage). Returns positional index arrays."""
    from sklearn.model_selection import GroupShuffleSplit

    X, y, groups = data[FEATURES], data["Risk"], data["Group"]
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
    tr_idx, tmp_idx = next(gss1.split(X, y, groups))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
    v_rel, t_rel = next(gss2.split(X.iloc[tmp_idx], y.iloc[tmp_idx], groups.iloc[tmp_idx]))
    return tr_idx, tmp_idx[v_rel], tmp_idx[t_rel]


def train_and_save(path: Path = MODEL_PATH, verbose: bool = True, model=None) -> dict:
    """Build the app bundle. model=None trains the shared XGBoost spec; pass a fitted model (e.g. the frozen
    predictor from results/frozen_predictor.joblib) to serve exactly that model in the live app."""
    from sklearn.metrics import accuracy_score, classification_report
    data, audit = data_pipeline.load_clean_dataset()  # cleaned BEFORE splitting
    X, y, groups = data[FEATURES], data["Risk"], data["Group"]
    tr_idx, val_idx, test_idx = grouped_split(data)
    X_train, y_train = X.iloc[tr_idx], y.iloc[tr_idx]
    X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]
    X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]
    assert not (set(groups.iloc[tr_idx]) & set(groups.iloc[val_idx]) | set(groups.iloc[tr_idx]) & set(groups.iloc[test_idx])
                | set(groups.iloc[val_idx]) & set(groups.iloc[test_idx])), "leakage between splits"

    if model is None:
        # Same spec and data as the frozen Batch 2 predictor (eval_tier1.py): fixed 200 trees, fit on TRAIN only
        model = make_model("XGBoost").fit(X_train, y_train)

    def evaluate(Xs, ys):
        pred = model.predict(Xs)
        return {
            "accuracy": float(accuracy_score(ys, pred)),
            "report": classification_report(ys, pred, labels=[0, 1, 2], target_names=list(CLASS_NAMES.values()),
                                            zero_division=0, output_dict=True),
            "n": int(len(ys)),
        }

    val_m, test_m = evaluate(X_val, y_val), evaluate(X_test, y_test)

    # Dynamic AI IQR + Omega from the TRAINING-set predictions
    ai_ranges = alignment.compute_ai_ranges(X_train, model.predict(X_train), FEATURES)

    bundle = {
        "model": model,
        "features": FEATURES,
        "class_names": CLASS_NAMES,
        "metrics": {
            "accuracy": test_m["accuracy"], "report": test_m["report"], "test_size": test_m["n"],
            "validation": val_m, "n_estimators": int(getattr(model, "n_estimators", 0)), "model_class": type(model).__name__,
            "split": {"train": int(len(X_train)), "validation": int(len(X_val)), "test": int(len(X_test)), "seed": SEED},
        },
        "data_audit": audit,
        "ai_ranges": ai_ranges,
        "global_importance": _global_importance(model, X_test),
    }
    joblib.dump(bundle, path)
    if verbose:
        print(f"Model saved to {path}")
        print("Data audit:", audit)
        print(f"Split train/val/test: {len(X_train)}/{len(X_val)}/{len(X_test)}")
        print(f"Validation accuracy: {val_m['accuracy']:.4f} | Test accuracy: {test_m['accuracy']:.4f}")
        print(classification_report(y_test, model.predict(X_test), labels=[0, 1, 2],
                                    target_names=list(CLASS_NAMES.values()), zero_division=0))
    return bundle


def _global_importance(model, X_test: pd.DataFrame) -> List[dict]:
    """Mean |SHAP| for the Critical class on up to 500 held-out patients."""
    import shap

    X_explain = X_test.sample(n=min(500, len(X_test)), random_state=SEED).reset_index(drop=True)
    sv = _class_shap(shap.TreeExplainer(model).shap_values(X_explain), 2)
    mean_abs = np.abs(sv).mean(axis=0)
    items = [
        {"feature": f, "label": FEATURE_INFO[f]["label"], "meanAbsShap": round(float(v), 4)}
        for f, v in zip(FEATURES, mean_abs)
    ]
    return sorted(items, key=lambda d: d["meanAbsShap"], reverse=True)


def _class_shap(shap_values, cls: int):
    """Handle both SHAP output formats (list per class, or [n, features, classes])."""
    if isinstance(shap_values, list):
        return np.asarray(shap_values[cls])
    return np.asarray(shap_values)[:, :, cls]


# ---------------------------------------------------------------------------
# 2) Loading + prediction/explanation (notebook cell 6 as an API)
# ---------------------------------------------------------------------------
class RiskModel:
    def __init__(self, path: Path = MODEL_PATH):
        import shap

        bundle = joblib.load(path) if path.exists() else None
        if bundle is None or "ai_ranges" not in bundle or "SpO2" in bundle.get("features", []):
            # missing, or an old bundle trained on the simulated 10k dataset: retrain on the real data
            print(f"[ml_model] {path.name} missing/outdated — training on the UCI Maternal Health dataset...")
            train_and_save(path, verbose=False)
            bundle = joblib.load(path)
        self.model = bundle["model"]
        self.features: List[str] = list(bundle.get("features", FEATURES))
        self.class_names: Dict[int, str] = {int(k): v for k, v in bundle.get("class_names", CLASS_NAMES).items()}
        self.metrics: Optional[dict] = bundle.get("metrics")
        self.explainer = shap.TreeExplainer(self.model)
        self.global_importance = bundle["global_importance"]
        self.ai_ranges: dict = bundle["ai_ranges"]
        self.data_audit: dict = bundle.get("data_audit", {})
        # No cached base value: with XGBoost 3.x the explainer's expected_value at construction is only the
        # booster's base_score intercept, not phi_0. The base values are read per call from the Explanation.

    @staticmethod
    def build_features(sbp: float, dbp: float, hr: float, temperature: float) -> pd.DataFrame:
        return pd.DataFrame(
            [{
                "SBP": sbp, "DBP": dbp, "HR": hr, "Temperature": temperature,
                "MAP": dbp + (sbp - dbp) / 3,
                "PP": sbp - dbp,
            }],
            columns=FEATURES,
        )

    def predict_and_explain(self, sbp: float, dbp: float, hr: float, spo2: float, temperature: float) -> dict:
        # spo2 is accepted (simulated auxiliary channel) but is NOT a model feature
        patient = self.build_features(sbp, dbp, hr, temperature)[self.features]
        probs = self.model.predict_proba(patient)[0]
        prediction = int(np.argmax(probs))
        exp = self.explainer(patient)
        phi = np.asarray(exp.values[0], dtype=float)  # (n_features, n_classes), raw-margin units
        base = np.asarray(exp.base_values[0], dtype=float).reshape(-1)  # phi_0 per class
        # Independent reference: the booster's raw margin (pre-softmax score) for every class
        margin = np.asarray(self.model.predict(patient, output_margin=True), dtype=float).reshape(-1)
        additivity_error = float(np.max(np.abs(base + phi.sum(axis=0) - margin)))
        additivity_ok = additivity_error <= ADDITIVITY_TOL
        if not additivity_ok:
            logger.warning("TreeSHAP additivity check failed: max |phi_0 + sum(phi) - margin| = %.3e (tol %.0e)",
                           additivity_error, ADDITIVITY_TOL)

        def explain(cls: int) -> List[dict]:
            vals = phi[:, cls]
            out = []
            for f, s in zip(self.features, vals):
                out.append({
                    "feature": f,
                    "label": FEATURE_INFO.get(f, {}).get("label", f),
                    "unit": FEATURE_INFO.get(f, {}).get("unit", ""),
                    "value": round(float(patient.iloc[0][f]), 2),
                    "shap": round(float(s), 4),
                })
            return sorted(out, key=lambda d: abs(d["shap"]), reverse=True)

        p = {self.class_names[i]: round(float(probs[i]), 4) for i in range(len(probs))}
        # Expected severity on a 0–100 scale (Normal=0, Warning=50, Critical=100).
        risk_score = round(100 * (0.5 * float(probs[1]) + float(probs[2])))

        return {
            "source": "xgboost-treeshap",
            "prediction": prediction,
            "label": self.class_names[prediction],
            "status": CLASS_TO_STATUS[prediction],
            "confidence": round(float(probs[prediction]), 4),
            "probabilities": p,
            "riskScore": risk_score,
            "explainedClass": self.class_names[prediction],
            "baseValue": round(float(base[prediction]), 4),
            # model output f(x): the booster's raw margin for the predicted class (read from the model, not
            # rebuilt from the SHAP values); additivity phi_0 + sum(phi) = f(x) is checked against it above
            "fx": round(float(margin[prediction]), 4),
            "additivityError": additivity_error,
            "additivityOk": additivity_ok,
            # SHAP values (raw margin) for the predicted class — exactly what the notebook waterfall shows
            "shap": explain(prediction),
            # SHAP values toward the Critical class (what the notebook summary plot uses)
            "shapCritical": explain(2),
            "baseValueCritical": round(float(base[2]), 4),
        }

    def info(self) -> dict:
        return {
            "model": "XGBClassifier (200 trees, max_depth=5, lr=0.05; frozen Batch 2 predictor) trained on UCI Maternal Health Risk",
            "dataAudit": self.data_audit,
            "aiRanges": self.ai_ranges,
            "spo2Note": "SpO2 is a simulated auxiliary channel, not a model feature.",
            "explainer": "shap.TreeExplainer",
            "features": self.features,
            "classes": self.class_names,
            "metrics": self.metrics,
            "globalImportance": self.global_importance,
            "modelFile": MODEL_PATH.name,
        }


_model: Optional[RiskModel] = None
_lock = threading.Lock()


def get_model() -> RiskModel:
    global _model
    if _model is None:
        with _lock:
            if _model is None:
                _model = RiskModel()
    return _model


if __name__ == "__main__":
    train_and_save()
    m = get_model()
    # Same test patient as notebook cell 7
    r = m.predict_and_explain(sbp=185, dbp=120, hr=115, spo2=91, temperature=38.5)
    print("Patient Risk:", r["label"], r["probabilities"])
    for s in r["shap"]:
        print(f"  {s['feature']:<12} = {s['value']:>7}  SHAP {s['shap']:+.3f}")
