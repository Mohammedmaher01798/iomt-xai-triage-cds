"""
Dynamic AI-observed interquartile ranges and guideline alignment coefficient (Omega).

For every predicted class c in {Normal, Warning, Critical} and model vital j:
    R^AI_{j,c}  = [Q0.25, Q0.75] of vital j over the TRAINING samples the model predicts as class c
    R^Sci_{j,c} = guideline interval(s) of class c from config/thresholds.json
                  (open-ended bounds are truncated at the observed dataset min/max so lengths stay finite)
    Omega_{j,c} = |R^AI intersect R^Sci| / |R^AI|          in [0, 1]

If R^AI is a single point (Q25 == Q75) its length is 0; Omega is then 1 if the point lies inside
R^Sci and 0 otherwise.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

import thresholds

CLASS_NAMES = ["Normal", "Warning", "Critical"]


def _union_length_and_overlap(ai: Tuple[float, float], sci: List[Tuple[float, float]]) -> float:
    lo, hi = ai
    if hi - lo <= 1e-12:
        return 1.0 if any(a <= lo <= b for a, b in sci) else 0.0
    overlap = 0.0
    # guideline intervals of one class never overlap each other, so lengths add up
    for a, b in sci:
        overlap += max(0.0, min(hi, b) - max(lo, a))
    return overlap / (hi - lo)


def compute_ai_ranges(X_train: pd.DataFrame, predicted_class: np.ndarray, vitals: List[str]) -> Dict[str, Dict[str, dict]]:
    """Return {class_name: {vital: {q25, q75, n, extremum, sci, omega}}} from training-set predictions."""
    out: Dict[str, Dict[str, dict]] = {c: {} for c in CLASS_NAMES}
    for ci, cname in enumerate(CLASS_NAMES):
        mask = predicted_class == ci
        for v in vitals:
            col = X_train[v].to_numpy(dtype=float)
            vmin, vmax = float(col.min()), float(col.max())
            sci_raw = thresholds.guideline_intervals(v, cname)
            sci = [(max(a, vmin), min(b, vmax)) for a, b in sci_raw]
            sci = [(a, b) for a, b in sci if b >= a]  # drop intervals outside the observed data
            if mask.sum() == 0:
                out[cname][v] = {"q25": None, "q75": None, "n": 0, "extremum": [vmin, vmax], "sci": sci, "omega": None}
                continue
            q25, q75 = (float(x) for x in np.quantile(col[mask], [0.25, 0.75]))
            out[cname][v] = {
                "q25": round(q25, 2),
                "q75": round(q75, 2),
                "n": int(mask.sum()),
                "extremum": [round(vmin, 2), round(vmax, 2)],
                "sci": [[round(a, 2), round(b, 2)] for a, b in sci],
                "omega": round(_union_length_and_overlap((q25, q75), sci), 4) if sci else 0.0,
            }
    return out
