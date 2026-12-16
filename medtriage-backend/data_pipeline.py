"""
Real-data pipeline for MedTriage AI: UCI Maternal Health Risk dataset (N = 1,014).

Order of operations (all BEFORE any train/validation/test split, so no leakage):
  1. read the raw CSV
  2. map labels  low risk -> Normal (0), mid risk -> Warning (1), high risk -> Critical (2)
  3. convert BodyTemp to Celsius when it is stored in Fahrenheit
  4. drop exact duplicate rows
  5. drop physiologically impossible rows (limits in config/thresholds.json)
  6. engineer PP = SBP - DBP and MAP = DBP + (1/3)(SBP - DBP)
SpO2 is NOT in this dataset and is never a training feature.

Records that share identical model inputs are kept together in one split (grouped split, see ml_model.py).
Every step is counted and written to data/audit_report.json.

Download (one time):  python data_pipeline.py --download
Audit only:           python data_pipeline.py
"""

from __future__ import annotations

import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Tuple

import pandas as pd

import thresholds

DATA_DIR = Path(__file__).with_name("data")
CSV_PATH = DATA_DIR / "maternal_health_risk.csv"
AUDIT_PATH = DATA_DIR / "audit_report.json"
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/863/maternal+health+risk.zip"

LABEL_MAP = {"low risk": 0, "mid risk": 1, "high risk": 2}
# Features the model is trained on. SpO2 is deliberately absent (simulated auxiliary channel only).
FEATURES = ["SBP", "DBP", "HR", "Temperature", "MAP", "PP"]


def download_dataset() -> Path:
    DATA_DIR.mkdir(exist_ok=True)
    with urllib.request.urlopen(UCI_ZIP_URL, timeout=60) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
    CSV_PATH.write_bytes(z.read(name))
    return CSV_PATH


def load_clean_dataset(csv_path: Path = CSV_PATH) -> Tuple[pd.DataFrame, dict]:
    """Return (clean dataframe with FEATURES + Risk, audit dict)."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"{csv_path} not found. Put the UCI 'Maternal Health Risk Data Set.csv' there "
            f"or run `python data_pipeline.py --download`."
        )
    raw = pd.read_csv(csv_path)
    raw.columns = [c.strip() for c in raw.columns]
    audit: dict = {"raw_rows": int(len(raw))}

    # Exact duplicate rows are judged on the FULL raw record (incl. Age and BS), before anything is dropped
    n0 = len(raw)
    raw = raw.drop_duplicates().reset_index(drop=True)
    audit["exact_duplicates_removed"] = int(n0 - len(raw))

    df = raw.rename(columns={"SystolicBP": "SBP", "DiastolicBP": "DBP", "HeartRate": "HR", "BodyTemp": "Temperature"})
    df["Risk"] = df["RiskLevel"].str.strip().str.lower().map(LABEL_MAP)
    if df["Risk"].isna().any():
        raise ValueError("Unknown RiskLevel labels found in the CSV")
    audit["class_counts_raw"] = {k: int((df["Risk"] == v).sum()) for k, v in LABEL_MAP.items()}

    # Fahrenheit -> Celsius (the UCI file stores BodyTemp in F: 98-103)
    is_f = df["Temperature"] > 50
    audit["temperature_converted_from_F"] = int(is_f.sum())
    df.loc[is_f, "Temperature"] = ((df.loc[is_f, "Temperature"] - 32) * 5 / 9).round(2)

    df = df[["SBP", "DBP", "HR", "Temperature", "Risk"]].astype({"Risk": int})

    # Physiological outliers / impossible values
    lim = thresholds.PHYSIOLOGICAL_LIMITS
    ok = pd.Series(True, index=df.index)
    removed = {}
    for col in ("SBP", "DBP", "HR", "Temperature"):
        bad = ~df[col].between(lim[col]["min"], lim[col]["max"])
        removed[col] = int(bad.sum())
        ok &= ~bad
    bad_pp = df["SBP"] <= df["DBP"]
    removed["SBP<=DBP"] = int(bad_pp.sum())
    ok &= ~bad_pp
    audit["outliers_removed_by_rule"] = removed
    audit["outlier_rows_removed"] = int((~ok).sum())
    df = df[ok].reset_index(drop=True)

    # Derived hemodynamic features
    df["PP"] = df["SBP"] - df["DBP"]
    df["MAP"] = df["DBP"] + (1.0 / 3.0) * (df["SBP"] - df["DBP"])

    # Records with identical model inputs (Age / BS are not model inputs) must never straddle the
    # train / validation / test splits: give each distinct input tuple a Group id for a grouped split.
    keys = ["SBP", "DBP", "HR", "Temperature"]
    df["Group"] = df.groupby(keys).ngroup()
    audit["distinct_input_tuples"] = int(df["Group"].nunique())
    audit["rows_sharing_input_tuple"] = int(df.duplicated(subset=keys, keep=False).sum())
    audit["rows_with_conflicting_labels"] = int(
        (df.groupby("Group")["Risk"].transform("nunique") > 1).sum()
    )

    audit["clean_rows"] = int(len(df))
    audit["class_counts_clean"] = {k: int((df["Risk"] == v).sum()) for k, v in LABEL_MAP.items()}
    audit["feature_ranges"] = {c: [float(df[c].min()), float(df[c].max())] for c in FEATURES}
    audit["note"] = (
        "Real UCI records cap at SBP 160 / DBP 100, so hypertensive-crisis cases (>=180/120) are NOT in the "
        "training data. They exist only as labeled synthetic scenarios (synthetic_scenarios.py) for UI playback."
    )
    return df[FEATURES + ["Risk", "Group"]], audit


if __name__ == "__main__":
    if "--download" in sys.argv:
        print("Downloaded to", download_dataset())
    d, a = load_clean_dataset()
    AUDIT_PATH.write_text(json.dumps(a, indent=2), encoding="utf-8")
    print(json.dumps(a, indent=2))
