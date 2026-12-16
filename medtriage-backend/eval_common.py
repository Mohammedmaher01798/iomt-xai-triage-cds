"""
Shared helpers for the Batch 2 evaluation suite (Tier 1, Faithfulness, Tier 2).

Every script uses the SAME cleaned UCI data (data_pipeline.py, 451 rows) and the SAME grouped
70/15/15 split (ml_model.grouped_split, seed 42) as the deployed model, so the numbers are comparable.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

import data_pipeline
from data_pipeline import FEATURES
from ml_model import CLASS_NAMES, SEED, grouped_split, make_model  # noqa: F401 (re-exported)

RESULTS_DIR = Path(__file__).with_name("results")
FROZEN_PATH = RESULTS_DIR / "frozen_predictor.joblib"
CRITICAL = 2


def load_splits() -> Dict[str, object]:
    data, audit = data_pipeline.load_clean_dataset()
    tr, va, te = grouped_split(data)
    X, y, g = data[FEATURES], data["Risk"].to_numpy(), data["Group"].to_numpy()
    return {
        "data": data, "audit": audit,
        "X_train": X.iloc[tr].reset_index(drop=True), "y_train": y[tr], "g_train": g[tr],
        "X_val": X.iloc[va].reset_index(drop=True), "y_val": y[va], "g_val": g[va],
        "X_test": X.iloc[te].reset_index(drop=True), "y_test": y[te], "g_test": g[te],
    }


MODEL_NAMES = ["XGBoost", "LightGBM", "RandomForest"]


def p_critical(model, X: pd.DataFrame) -> np.ndarray:
    """f(x) = P(Critical | x), the quantity the paper perturbs (Eq. 6)."""
    return model.predict_proba(X)[:, CRITICAL]


def write_json(name: str, obj) -> Path:
    RESULTS_DIR.mkdir(exist_ok=True)
    p = RESULTS_DIR / name
    p.write_text(json.dumps(obj, indent=2, default=_json_default), encoding="utf-8")
    return p


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _run(cmd) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return ""


def hardware_software_specs() -> dict:
    import psutil

    cpu = platform.processor()
    gpu = ""
    if sys.platform == "win32":
        try:
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            cpu = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except OSError:
            pass
        gpu = _run(["powershell", "-NoProfile", "-Command",
                    "(Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name) -join '; '"])
    libs = {}
    for mod in ("numpy", "pandas", "sklearn", "xgboost", "lightgbm", "shap", "lime", "psutil", "joblib"):
        try:
            libs[mod] = __import__(mod).__version__
        except Exception:
            libs[mod] = "not installed"
    freq = psutil.cpu_freq()
    return {
        "cpu_model": cpu,
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "cpu_max_mhz": round(freq.max, 0) if freq else None,
        "ram_total_gb": round(psutil.virtual_memory().total / 1024 ** 3, 2),
        "gpu": gpu or "none detected",
        "gpu_used": False,
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "machine": platform.machine(),
        "python": platform.python_version(),
        "libraries": libs,
        "threads": "all models run with n_jobs=1 (single-threaded inference)",
        "pid": os.getpid(),
    }
