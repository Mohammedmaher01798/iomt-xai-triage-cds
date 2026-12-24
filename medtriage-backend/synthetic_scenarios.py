"""
Scripted SYNTHETIC scenarios for UI demo / triage playback.

These are NOT real patients and are NEVER used for model training, validation or testing
(the real UCI records cap at SBP 160 mmHg, so hypertensive-crisis cases only exist here).
Their guideline label comes from the shared thresholds (config/thresholds.json).
"""

from __future__ import annotations

from typing import List

import thresholds

SCENARIOS: List[dict] = [
    {"id": "SYN-CRISIS", "title": "Hypertensive crisis", "vitals": {"sbp": 188, "dbp": 124, "hr": 112, "spo2": 96, "temp": 37.1}},
    {"id": "SYN-SHOCK", "title": "Hypotensive shock", "vitals": {"sbp": 84, "dbp": 50, "hr": 128, "spo2": 89, "temp": 36.4}},
    {"id": "SYN-STAGE2", "title": "Stage 2 hypertension", "vitals": {"sbp": 154, "dbp": 92, "hr": 96, "spo2": 97, "temp": 37.0}},
    {"id": "SYN-STABLE", "title": "Stable", "vitals": {"sbp": 118, "dbp": 76, "hr": 74, "spo2": 99, "temp": 36.8}},
]

# Four more SYNTHETIC beds for the v2 screens (UI demo only). Kept apart from SCENARIOS, which are the four beds
# described in the paper. Same rule for both lists: never used for training, validation, testing or any metric.
DEMO_BED_SCENARIOS: List[dict] = [
    {"id": "SYN-FEVER", "title": "Fever with raised heart rate", "vitals": {"sbp": 120, "dbp": 78, "hr": 104, "spo2": 95, "temp": 38.4}},
    {"id": "SYN-NOSIGNAL", "title": "Lost sensor signal", "vitals": {"sbp": 122, "dbp": 78, "hr": 76, "spo2": 97, "temp": 36.7}},
    {"id": "SYN-STABLE-2", "title": "Stable", "vitals": {"sbp": 128, "dbp": 80, "hr": 78, "spo2": 96, "temp": 36.6}},
    {"id": "SYN-STABLE-3", "title": "Stable", "vitals": {"sbp": 122, "dbp": 80, "hr": 70, "spo2": 98, "temp": 36.7}},
]

# Behaviour of the simulated sensor feed (sensor_feed.py) for scenarios that are not simply "live"
FEED = {"SYN-NOSIGNAL": {"no_signal_for_min": 48}}


def guideline_label(vitals: dict) -> str:
    """Worst guideline tier across SBP / DBP / MAP / HR / Temperature / SpO2 (simulated)."""
    sbp, dbp = vitals["sbp"], vitals["dbp"]
    vals = {
        "SBP": sbp, "DBP": dbp, "MAP": dbp + (sbp - dbp) / 3, "PP": sbp - dbp,
        "HR": vitals["hr"], "SpO2": vitals["spo2"], "Temperature": vitals["temp"],
    }
    order = {"normal": 0, "warning": 1, "critical": 2}
    worst = max((thresholds.classify(k, v)[0] for k, v in vals.items()), key=order.get)
    return thresholds.tier_name(worst)


def list_scenarios(items: List[dict] = SCENARIOS) -> List[dict]:
    return [{**s, "synthetic": True, "guidelineLabel": guideline_label(s["vitals"])} for s in items]
