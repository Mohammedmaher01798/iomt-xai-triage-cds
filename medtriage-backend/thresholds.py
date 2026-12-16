"""
Single loader for the clinical thresholds (paper Table 2).

The numbers live ONLY in ../config/thresholds.json (also imported by the React app).
Everything in the backend (training-label audit, report_engine, Omega computation)
reads them through this module.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

CONFIG_PATH = Path(os.getenv("THRESHOLDS_PATH", Path(__file__).resolve().parent.parent / "config" / "thresholds.json"))

with open(CONFIG_PATH, encoding="utf-8") as _f:
    CONFIG: dict = json.load(_f)

VITALS: Dict[str, dict] = CONFIG["vitals"]
PHYSIOLOGICAL_LIMITS: Dict[str, dict] = {k: v for k, v in CONFIG["physiological_limits"].items() if not k.startswith("_")}

INF = math.inf
Interval = Tuple[float, float]


def _nmin(v: str) -> float:
    m = VITALS[v]["normal"]["min"]
    return -INF if m is None else float(m)


def _nmax(v: str) -> float:
    m = VITALS[v]["normal"]["max"]
    return INF if m is None else float(m)


def _clow(v: str) -> Optional[float]:
    c = VITALS[v].get("critical_low")
    return None if c is None else float(c["value"])


def _chigh(v: str) -> Optional[float]:
    c = VITALS[v].get("critical_high")
    return None if c is None else float(c["value"])


def classify(vital: str, x: float) -> Tuple[str, str]:
    """Return (tier, direction): tier in normal|warning|critical, direction in low|high|none."""
    cfg = VITALS[vital]
    cl, ch = cfg.get("critical_low"), cfg.get("critical_high")
    if cl is not None and (x <= cl["value"] if cl["inclusive"] else x < cl["value"]):
        return "critical", "low"
    if ch is not None and (x >= ch["value"] if ch["inclusive"] else x > ch["value"]):
        return "critical", "high"
    if _nmin(vital) <= x <= _nmax(vital):
        return "normal", "none"
    return "warning", ("low" if x < _nmin(vital) else "high")


def tier_name(tier: str) -> str:
    return {"normal": "Normal", "warning": "Warning", "critical": "Critical"}[tier]


def guideline_intervals(vital: str, cls: str) -> List[Interval]:
    """R^Sci_{j,c}: the guideline interval(s) of class `cls` (Normal|Warning|Critical).
    Open-ended bounds are returned as +/-inf; callers truncate them at the data extremum."""
    lo, hi = _nmin(vital), _nmax(vital)
    cl, ch = _clow(vital), _chigh(vital)
    if cls == "Normal":
        return [(lo, hi)]
    if cls == "Critical":
        out: List[Interval] = []
        if cl is not None:
            out.append((-INF, cl))
        if ch is not None:
            out.append((ch, INF))
        return out
    out = []  # Warning: between the normal range and each critical bound
    if cl is not None and cl < lo:
        out.append((cl, lo))
    if ch is not None and hi < ch:
        out.append((hi, ch))
    return out


def fmt_num(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else f"{x:g}"


def bound_text(vital: str, cls: str) -> str:
    """Human-readable guideline bound, generated from the config (never hardcoded)."""
    unit = VITALS[vital]["unit"]
    cl, ch = VITALS[vital].get("critical_low"), VITALS[vital].get("critical_high")
    n = VITALS[vital]["normal"]
    if cls == "Normal":
        if n["max"] is None:
            return f"≥ {fmt_num(n['min'])} {unit}"
        return f"{fmt_num(n['min'])}–{fmt_num(n['max'])} {unit}"
    if cls == "Critical":
        parts = []
        if ch:
            parts.append(f"{'≥' if ch['inclusive'] else '>'} {fmt_num(ch['value'])}")
        if cl:
            parts.append(f"{'≤' if cl['inclusive'] else '<'} {fmt_num(cl['value'])}")
        return " or ".join(parts) + f" {unit}"
    parts = []
    if ch:
        parts.append(f"> {fmt_num(n['max'])} (to {fmt_num(ch['value'])})")
    if cl:
        parts.append(f"< {fmt_num(n['min'])} (to {fmt_num(cl['value'])})")
    return " or ".join(parts) + f" {unit}"


def as_dict() -> dict:
    return CONFIG
