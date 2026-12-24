"""
Backend report engine for MedTriage AI.

Everything the React UI shows for a patient is computed HERE, in Python:
  * triage status + risk score  -> XGBoost model (ml_model.py, from SHAP_for_ai_based.ipynb)
  * TreeSHAP attributions       -> shap.TreeExplainer (ml_model.py)
  * MAP / PP, vital read-outs, guideline wording, citations, quick prompts and chat answers -> this file.
  * VC4 stabilization targets -> this file: RULE-SELECTED TEMPLATES (determine_condition picks a plan from the
    guideline thresholds, build_targets fills that plan's fixed template). The model does not choose or write the
    targets; it only re-scores the hypothetical vitals of each step, giving the estimated risk before and after.

TreeSHAP values, the base value and f(x) are in raw-margin units: the XGBoost multi:softprob score of a class
before the softmax (a softmax logit), shown as "logit". They are not log-odds log(p / (1 - p)).

The guideline thresholds below (AHA 2017 / ESH 2023 / NEWS2) are used only to pick the
clinical wording and citations of the report. They do NOT decide the triage status:
the model does.

The report wording was originally ported from an early frontend prototype, which has been removed.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import secrets
import threading
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional

import evidence
import llm_client
import router
import sensor_feed
import thresholds
from demographics import strip_demographics
from ml_model import get_model

# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def js_round(x: float) -> int:
    """Math.round semantics (half up), not Python's banker's rounding."""
    return int(math.floor(x + 0.5))


def clamp(v: float, lo: float, hi: float) -> float:
    return min(hi, max(lo, v))


def num(x) -> str:
    """Show 190.0 as '190' and 37.1 as '37.1'."""
    x = float(x)
    return str(int(x)) if x.is_integer() else f"{x:g}"


def compute_map(sbp: float, dbp: float) -> int:
    return js_round(dbp + (sbp - dbp) / 3)


def compute_pp(sbp: float, dbp: float) -> float:
    return sbp - dbp


def fmt_shap(x: float) -> str:
    return f"{'+' if x >= 0 else ''}{x:.2f}"


def pct(p: float) -> str:
    return f"{p * 100:.0f}%" if (p >= 0.995 or p < 0.005) else f"{p * 100:.1f}%"


def run_model(v: dict) -> dict:
    return get_model().predict_and_explain(
        sbp=float(v["sbp"]), dbp=float(v["dbp"]), hr=float(v["hr"]),
        spo2=float(v["spo2"]), temperature=float(v["temp"]),
    )


def model_risk(v: dict) -> int:
    return int(run_model(v)["riskScore"])


# --------------------------------------------------------------------------
# 1) Guideline tier of each vital (wording/citations only) -- thresholds come
#    exclusively from config/thresholds.json via thresholds.py
# --------------------------------------------------------------------------

CARD_VITALS = {"bp": ["SBP", "DBP"], "map": ["MAP"], "hr": ["HR"], "spo2": ["SpO2"], "temp": ["Temperature"]}
_TIER_ORDER = {"normal": 0, "warning": 1, "critical": 2}


def _worst(vitals_values: Dict[str, float]):
    """Worst (tier, direction) among several vitals."""
    best = ("normal", "none")
    for name, x in vitals_values.items():
        t = thresholds.classify(name, x)
        if _TIER_ORDER[t[0]] > _TIER_ORDER[best[0]]:
            best = t
    return best


def evaluate_features(v: dict):
    sbp, dbp, hr, spo2, temp = (float(v[k]) for k in ("sbp", "dbp", "hr", "spo2", "temp"))
    mp = compute_map(sbp, dbp)
    pp = compute_pp(sbp, dbp)
    mp_exact = dbp + (sbp - dbp) / 3
    f = []

    tier, direction = _worst({"SBP": sbp, "DBP": dbp})
    kind = "normal" if tier == "normal" else (("crisis" if tier == "critical" else "stage2") if direction == "high" else "hypo")
    f.append(("bp", kind, tier))

    tier, direction = thresholds.classify("MAP", mp_exact)
    f.append(("map", "normal" if tier == "normal" else direction, tier))
    tier, direction = thresholds.classify("HR", hr)
    f.append(("hr", "normal" if tier == "normal" else ("tachy" if direction == "high" else "brady"), tier))
    tier, _ = thresholds.classify("SpO2", spo2)
    f.append(("spo2", "normal" if tier == "normal" else "low", tier))
    tier, direction = thresholds.classify("Temperature", temp)
    f.append(("temp", "normal" if tier == "normal" else direction, tier))

    feats = [{"key": k, "kind": kind, "tier": tier} for k, kind, tier in f]
    return mp, pp, feats


# --------------------------------------------------------------------------
# 2) Text per feature/tier. Numbers in the text are GENERATED from the config;
#    the AI-observed IQR and Omega are GENERATED from the trained model (alignment.py).
# --------------------------------------------------------------------------
META: Dict[str, dict] = {
    "bp:crisis:critical": dict(name="Severe BP Spike", expl="Exceeds the AHA/ESC hypertensive crisis threshold."),
    "bp:hypo:critical": dict(name="Systolic Hypotension", expl="Low arterial pressure with narrow pulse pressure suggests low stroke volume."),
    "bp:hypo:warning": dict(name="Borderline Low BP", expl="Blood pressure just below the normal range; monitor for hypoperfusion."),
    "bp:stage2:warning": dict(name="Stage 2 Hypertension", expl="Meets Stage 2 hypertension criteria without acute crisis."),
    "bp:normal:normal": dict(name="Normal Blood Pressure", expl="Optimal arterial pressure lowers critical probability."),
    "map:high:critical": dict(name="Critical MAP", expl="MAP = DBP + ⅓·PP indicates extreme vascular resistance."),
    "map:low:critical": dict(name="Low MAP Perfusion", expl="MAP below the critical bound compromises renal and cerebral perfusion."),
    "map:high:warning": dict(name="Elevated MAP", expl="Above the normal MAP interval."),
    "map:low:warning": dict(name="Borderline Low MAP", expl="Approaching the hypoperfusion threshold."),
    "map:normal:normal": dict(name="Optimal Perfusion MAP", expl="Healthy organ perfusion pressure."),
    "hr:tachy:critical": dict(name="Critical Tachycardia", expl="Marked tachycardia — compensatory or arrhythmic."),
    "hr:brady:critical": dict(name="Critical Bradycardia", expl="Severe bradycardia may reduce cardiac output."),
    "hr:tachy:warning": dict(name="Elevated Heart Rate", expl="Sinus tachycardia compounds hemodynamic load."),
    "hr:brady:warning": dict(name="Low Heart Rate", expl="Bradycardia warrants rhythm review."),
    "hr:normal:normal": dict(name="Normal Heart Rate", expl="No tachycardia — pushes prediction away from Critical."),
    "spo2:low:critical": dict(name="Critical Hypoxemia", expl="Severe desaturation — verify probe and airway."),
    "spo2:low:warning": dict(name="Low Oxygen Saturation", expl="Mild desaturation; monitor trend."),
    "spo2:normal:normal": dict(name="Normal Oxygenation", expl="Adequate oxygenation."),
    "temp:high:critical": dict(name="Hyperpyrexia", expl="High fever increases metabolic and cardiac demand."),
    "temp:low:critical": dict(name="Hypothermia", expl="Hypothermia depresses cardiovascular function."),
    "temp:high:warning": dict(name="Fever", expl="Fever may drive tachycardia."),
    "temp:low:warning": dict(name="Low Body Temperature", expl="Mild hypothermia; rewarm and monitor."),
    "temp:normal:normal": dict(name="Normal Body Temperature", expl="Normothermic."),
}

CARD_LABEL = {"bp": "BP", "map": "MAP", "hr": "HR", "spo2": "SpO2", "temp": "Temp"}
CARD_CLASS = {"critical": "Critical", "warning": "Warning", "normal": "Normal"}


def _unit_suffix(vital: str) -> str:
    u = thresholds.VITALS[vital]["unit"]
    return u if u in ("%", "°C") else f" {u}"


def _metric_text(f: dict, v: dict, mp: int) -> str:
    """Reading + the guideline bound it was judged against (bound generated from the config)."""
    key, tier = f["key"], f["tier"]
    if key == "bp":
        S, D = thresholds.VITALS["SBP"], thresholds.VITALS["DBP"]
        base = f"BP: {num(v['sbp'])}/{num(v['dbp'])}"
        if tier == "normal":
            return f"{base} mmHg (Normal)"
        if f["kind"] == "crisis":
            return f"{base} ≥ {num(S['critical_high']['value'])}/{num(D['critical_high']['value'])} mmHg (Crisis)"
        if f["kind"] == "hypo" and tier == "critical":
            return f"{base} ≤ {num(S['critical_low']['value'])}/{num(D['critical_low']['value'])} mmHg (Critical)"
        if f["kind"] == "hypo":
            return f"{base} < {num(S['normal']['min'])}/{num(D['normal']['min'])} mmHg (Warning)"
        return f"{base} > {num(S['normal']['max'])}/{num(D['normal']['max'])} mmHg (Warning)"

    vital = CARD_VITALS[key][0]
    cfg = thresholds.VITALS[vital]
    raw = {"map": mp, "hr": v["hr"], "spo2": v["spo2"], "temp": v["temp"]}[key]
    suf = _unit_suffix(vital)
    head = f"{CARD_LABEL[key]}: {num(raw)}"
    if tier == "normal":
        return f"{head}{suf} (Normal {thresholds.bound_text(vital, 'Normal')})"
    high = f["kind"] in ("high", "tachy")
    if tier == "critical":
        c = cfg["critical_high" if high else "critical_low"]
        op = ("≥" if c["inclusive"] else ">") if high else ("≤" if c["inclusive"] else "<")
        return f"{head} {op} {num(c['value'])}{suf} (Critical)"
    bound = cfg["normal"]["max"] if high else cfg["normal"]["min"]
    return f"{head} {'>' if high else '<'} {num(bound)}{suf} (Warning)"


def _guideline_text(f: dict) -> str:
    cls = CARD_CLASS[f["tier"]]
    parts = [f"{n} {thresholds.bound_text(n, cls)}" for n in CARD_VITALS[f["key"]]]
    return f"Guideline {cls} bound (Table 2): " + "; ".join(parts)


def _ai_ranges_for(f: dict) -> List[dict]:
    """AI-observed IQR + Omega for this card's vital(s) and tier-class, from the trained model."""
    cls = CARD_CLASS[f["tier"]]
    out = []
    ranges = get_model().ai_ranges.get(cls, {})
    for name in CARD_VITALS[f["key"]]:
        r = ranges.get(name)
        if r is None:  # SpO2: simulated channel, not a model feature
            continue
        out.append({
            "vital": name, "label": thresholds.VITALS[name]["label"], "unit": thresholds.VITALS[name]["unit"],
            "class": cls, "q25": r["q25"], "q75": r["q75"], "n": r["n"],
            "guidelineIntervals": r["sci"], "datasetExtremum": r["extremum"], "omega": r["omega"],
        })
    return out


def _ai_text(f: dict, rngs: List[dict]) -> str:
    cls = CARD_CLASS[f["tier"]]
    if not rngs:
        return "AI IQR: n/a — SpO2 is a simulated auxiliary channel (not a model feature)"
    items = [(f"{r['vital']} not observed" if r["q25"] is None else f"{r['vital']} {num(r['q25'])}–{num(r['q75'])}") for r in rngs]
    return f"AI {cls} IQR [Q25–Q75]: " + ", ".join(items) + f" {rngs[0]['unit']}"


def _omega_of(rngs: List[dict]) -> Optional[float]:
    vals = [r["omega"] for r in rngs if r["omega"] is not None]
    return sum(vals) / len(vals) if vals else None


def _omega_text(om: Optional[float]) -> str:
    if om is None:
        return "Range Alignment: Ω n/a (simulated channel)"
    label = "High Trust" if om >= 0.9 else ("Aligned" if om >= 0.5 else "Low Alignment")
    return f"Range Alignment: Ω = {om:.2f} ({label})"


def _and(items: List[str]) -> str:
    """'BP, HR and SpO2'"""
    items = list(items)
    return items[0] if len(items) == 1 else (", ".join(items[:-1]) + " and " + items[-1] if items else "")


SYMBOL = {"critical": "▲", "warning": "■", "normal": "●"}

# Model features -> report card keys (SBP+DBP+PP are shown together as "Blood Pressure")
MODEL_FEATURE_TO_KEY = {"SBP": "bp", "DBP": "bp", "PP": "bp", "MAP": "map", "HR": "hr", "SpO2": "spo2", "Temperature": "temp"}

STATUS_STYLE = {
    "critical": dict(label="Critical", riskColor="#DC2626", rowBg="#FFF5F5", rowBorder="#FCA5A5"),
    "moderate": dict(label="Moderate", riskColor="#D97706", rowBg="#FFFFFF", rowBorder="#FCD34D"),
    "stable": dict(label="Low Risk", riskColor="#059669", rowBg="#FFFFFF", rowBorder="#E2E8F0"),
}


def _cv(vital: str, side: str) -> str:
    """Critical bound value from the shared config (side: 'low'|'high')."""
    return num(thresholds.VITALS[vital][f"critical_{side}"]["value"])


def _nm(vital: str, which: str) -> str:
    return num(thresholds.VITALS[vital]["normal"][which])


def _card_value(key: str, vital: str, v: dict, mp) -> float:
    if key == "map":
        return v["dbp"] + (v["sbp"] - v["dbp"]) / 3
    return {"SBP": v["sbp"], "DBP": v["dbp"], "HR": v["hr"], "SpO2": v["spo2"], "Temperature": v["temp"]}[vital]


def _card_evidence(f: dict, v: dict, mp) -> List[dict]:
    """Evidence-store entries that justify how this card's vital(s) were classified."""
    out = []
    for vital in CARD_VITALS[f["key"]]:
        out.extend(evidence.for_classification(vital, _card_value(f["key"], vital, v, mp)))
    return out


def meta_of(f: dict) -> dict:
    return META[f"{f['key']}:{f['kind']}:{f['tier']}"]


# --------------------------------------------------------------------------
# 3) Primary condition wording
# --------------------------------------------------------------------------


def _cites(pairs) -> List[str]:
    """Citation badges for (vital, [bounds]) pairs, looked up in the verified evidence store."""
    items = [e for vital, bounds in pairs for e in evidence.entries(vital, bounds)]
    return [f"📘 {evidence.tag(i)}" for i in evidence.source_ids(items)] or ["📘 [Study-defined, Table 2]"]


def _cond_evidence(pairs) -> List[dict]:
    return [e for vital, bounds in pairs for e in evidence.entries(vital, bounds)]


def determine_condition(feats: List[dict]) -> dict:
    """Rule-based: picks the report condition, alert text, citations and the VC4 target PLAN
    ("crisis" / "hypo" / "stage2" / "generic" / "stable") from the guideline tiers of the vitals
    (config/thresholds.json), in fixed priority order. The model prediction is not used here."""
    def has(key, kind=None, tier=None):
        return any(f["key"] == key and (kind is None or f["kind"] == kind) and (tier is None or f["tier"] == tier) for f in feats)

    def c(condition, alertTag, plan, pairs):
        return dict(condition=condition, alertTag=alertTag, plan=plan, cites=_cites(pairs), evidence=_cond_evidence(pairs))

    if has("bp", "crisis"):
        return c("Hypertensive Crisis (Acute BP Spike)", f"ALERT: BP >= {_cv('SBP','high')}/{_cv('DBP','high')} Crisis Threshold", "crisis",
                 [("SBP", ["critical_high"]), ("DBP", ["critical_high"])])
    if has("map", "low", "critical") or has("bp", "hypo"):
        return c("Hypotensive Shock / Hypoperfusion", f"ALERT: MAP < {_cv('MAP','low')} mmHg Hypoperfusion Threshold", "hypo",
                 [("MAP", ["critical_low"]), ("SBP", ["critical_low"])])
    if has("map", "high", "critical"):
        return c("Severe Hypertension (Critical MAP)", f"ALERT: MAP >= {_cv('MAP','high')} mmHg Critical Threshold", "crisis",
                 [("MAP", ["critical_high"]), ("SBP", ["critical_high"])])
    if has("spo2", None, "critical"):
        return c("Acute Hypoxemia", f"ALERT: SpO2 < {_cv('SpO2','low')}% Critical Threshold", "generic", [("SpO2", ["critical_low"])])
    if has("hr", None, "critical"):
        return c("Critical Heart Rate Instability", f"ALERT: HR Critical Threshold (>{_cv('HR','high')} / <{_cv('HR','low')} bpm)", "generic",
                 [("HR", ["critical_low", "critical_high"])])
    if has("temp", None, "critical"):
        return c("Critical Temperature Deviation", "ALERT: Temperature Critical Threshold", "generic",
                 [("Temperature", ["critical_low", "critical_high"])])
    if has("bp", "stage2") or has("map", "high", "warning"):
        return c("Stage 2 Hypertension", f"WARNING: SBP > {_nm('SBP','max')} / MAP > {_nm('MAP','max')} mmHg", "stage2",
                 [("SBP", ["normal.max"]), ("DBP", ["normal.max"])])
    if any(f["tier"] == "warning" for f in feats):
        pairs = [(CARD_VITALS[f["key"]][0], ["normal", "normal.min", "normal.max"]) for f in feats if f["tier"] == "warning"]
        return c("Borderline Hemodynamic Instability", "WARNING: Vital Sign Outside Normal Range", "generic", pairs)
    return c("Normal Hemodynamics", "STABLE: All Vitals Within Guideline Normal Bounds", "stable",
             [("SBP", ["normal.max", "critical_low"]), ("HR", ["normal"])])


# --------------------------------------------------------------------------
# 4) VC4 stabilization targets: rule-selected templates, with model-estimated risk before/after
# --------------------------------------------------------------------------
# Selection: determine_condition() chooses the plan from guideline thresholds; build_targets() fills that
# plan's fixed text template with the patient's numbers. The hypothetical vitals of each step come from fixed
# rules (e.g. crisis: SBP/DBP x 0.8, then capped at 138/88). The XGBoost model is only used to SCORE those
# hypothetical vitals (model_risk), which gives the "Est. Model Risk before -> after" badge of each step.
# Nothing here is generated by the model or the LLM.


def risk_badge(frm: int, to: int) -> str:
    """Model risk of the current vitals vs. the step's hypothetical vitals, shown exactly as returned
    (never clamped): an increase is displayed as an increase. Not a predicted clinical outcome."""
    if to == frm:
        return f"Hypothetical model risk unchanged: {to}%"
    return f"Hypothetical model risk: {frm}% → {to}% {'↓' if to < frm else '↑'}"


def risk_badge_type(frm: int, to: int) -> str:
    """Badge colour: green = model risk falls, amber = model risk rises, blue = unchanged."""
    return "green" if to < frm else ("amber" if to > frm else "blue")


def normalize_vitals(v: dict) -> dict:
    return dict(sbp=clamp(v["sbp"], 110, 135), dbp=clamp(v["dbp"], 68, 85), hr=clamp(v["hr"], 62, 96), spo2=max(v["spo2"], 95), temp=clamp(v["temp"], 36.5, 37.5))


def build_targets(plan: str, v: dict, mp: int, risk: int, feats: List[dict], checked: set) -> List[dict]:
    """Fill the fixed VC4 template of `plan` (chosen by determine_condition, not by the model).
    Each scored step stores the model-estimated risk of the current vitals (estRiskBefore) and of the
    step's rule-defined hypothetical vitals (estRiskAfter); verification-only steps have no scores."""
    def t(id_, text, badge, btype, default_checked=False, before=None, after=None, short=("", "")):
        if before is not None and after is not None:
            btype = risk_badge_type(before, after)  # an increase is shown in amber, not hidden
        return dict(id=id_, text=text, riskBadge=badge, badgeType=btype, checked=(id_ in checked) or default_checked,
                    selection="rule-template", riskIsHypothetical=before is not None,
                    estRiskBefore=before, estRiskAfter=after,
                    shortTitle=short[0], shortText=short[1])  # display only: never sent to the LLM

    if plan == "crisis":
        s1 = {**v, "sbp": js_round(v["sbp"] * 0.8), "dbp": js_round(v["dbp"] * 0.8)}
        r1 = model_risk(s1)
        s2 = {**s1, "sbp": min(s1["sbp"], 138), "dbp": min(s1["dbp"], 88), "hr": min(v["hr"], 96)}
        r2 = model_risk(s2)
        return [
            t("s1", f"Immediate (Hour-1 Target): Verify bilateral cuff placement & target a staged 15–20% MAP reduction ({mp} → ~{compute_map(s1['sbp'], s1['dbp'])} mmHg) to prevent organ hypoperfusion {evidence.tag('ESH2023')}.", risk_badge(risk, r1), "green", before=risk, after=r1,
              short=("Hour 1", f"Check the cuff on both arms, then lower MAP in steps by 15 to 20%, from {mp} to about {compute_map(s1['sbp'], s1['dbp'])}")),
            t("s2", f"Hours 2–6 Stabilization Target: Gradual SBP/DBP reduction below 160/100 mmHg, trending toward ~{num(s2['sbp'])}/{num(s2['dbp'])} mmHg under continuous telemetry monitoring {evidence.tag('AHA2017')}.", risk_badge(r1, r2), "green", before=r1, after=r2,
              short=("Hours 2 to 6", f"BP below 160/100, moving toward about {num(s2['sbp'])}/{num(s2['dbp'])}, on continuous monitoring")),
            t("s3", "Bedside Clinical Verification: Screen patient for acute target-organ symptoms (headache, visual change, chest pain) before initiating intervention.", "✓ Clinician Safety Check", "blue",
              short=("Bedside check", "Ask about headache, vision change and chest pain before any treatment")),
        ]
    if plan == "hypo":
        s1 = {**v, "sbp": max(v["sbp"], 96), "dbp": max(v["dbp"], 62)}
        r1 = model_risk(s1)
        s2 = normalize_vitals(s1)
        r2 = model_risk(s2)
        spo2_txt = f", and restore SpO2 ≥ {_nm('SpO2', 'min')}%" if v["spo2"] < thresholds.VITALS["SpO2"]["normal"]["min"] else ""
        return [
            t("s1", f"Immediate (Hour-1 Target): Restore MAP from {mp} → ≥ {compute_map(s1['sbp'], s1['dbp'])} mmHg (BP ~{num(s1['sbp'])}/{num(s1['dbp'])}) via clinician-verified fluid responsiveness assessment.", risk_badge(risk, r1), "green", before=risk, after=r1,
              short=("Hour 1", f"MAP from {mp} to {compute_map(s1['sbp'], s1['dbp'])} or more, after a fluid response assessment")),
            t("s2", f"Hours 2–4 Stabilization Target: Stabilize SBP > {_cv('SBP', 'low')} mmHg and HR ≤ {_nm('HR', 'max')} bpm{spo2_txt}.", risk_badge(r1, r2), "green", before=r1, after=r2,
              short=("Hours 2 to 4", f"SBP above {_cv('SBP', 'low')}, HR {_nm('HR', 'max')} or lower" + (f", SpO2 {_nm('SpO2', 'min')}% or more" if spo2_txt else ""))),
            t("s3", "Bedside Verification: Confirm cuff and pulse-oximeter placement and assess perfusion signs (capillary refill, urine output, mental status).", "✓ Clinician Safety Check", "blue",
              short=("Bedside check", "Cuff and oximeter placement, capillary refill, urine output, mental status")),
        ]
    if plan == "stage2":
        s1 = {**v, "sbp": min(v["sbp"], 138), "dbp": min(v["dbp"], 86)}
        r1 = model_risk(s1)
        s2 = {**s1, "sbp": min(s1["sbp"], 130), "dbp": min(s1["dbp"], 82)}
        r2 = model_risk(s2)
        return [
            t("s1", f"Moderate Priority (Next 2–4 Hours): Re-verify resting BP after 15 min rest and target MAP {mp} → ~{compute_map(s1['sbp'], s1['dbp'])} mmHg (BP ~{num(s1['sbp'])}/{num(s1['dbp'])}).", risk_badge(risk, r1), "green", before=risk, after=r1,
              short=("Next 2 to 4 hours", f"Repeat BP after 15 min of rest. MAP from {mp} to about {compute_map(s1['sbp'], s1['dbp'])}, BP about {num(s1['sbp'])}/{num(s1['dbp'])}")),
            t("s2", f"Routine Maintenance Target: Gradual SBP/DBP control toward < 135/85 mmHg per inpatient antihypertensive schedule {evidence.tag('AHA2017')}.", risk_badge(r1, r2), "green", before=r1, after=r2,
              short=("Routine", "BP below 135/85 over time, on the ward blood pressure plan")),
            t("s3", "Telemetry Watch: Continue simulated IoMT telemetry monitoring to detect any upward trend toward 180/120 mmHg.", "✓ Clinician Safety Check", "blue",
              short=("Monitoring", "Keep the simulated sensor feed on and watch for a rise toward 180/120")),
        ]
    if plan == "generic":
        s1 = normalize_vitals(v)
        r1 = model_risk(s1)
        out_of_range = ", ".join(meta_of(f)["name"] for f in feats if f["tier"] != "normal")
        return [
            t("s1", f"Immediate Target: Correct out-of-range parameters ({out_of_range}) toward guideline normal bounds.", risk_badge(risk, r1), "green", before=risk, after=r1,
              short=("First", f"Bring {_and([CARD_LABEL[f['key']] for f in feats if f['tier'] != 'normal'])} back to the normal range")),
            t("s2", "Re-assess in 30–60 min under continuous IoMT telemetry; escalate if any critical threshold persists.", risk_badge(r1, r1), "green", before=r1, after=r1,
              short=("In 30 to 60 min", "Check the readings again. Escalate if one is past a critical limit")),
            t("s3", "Bedside Verification: Confirm sensor placement and clinically assess the patient before acting on the alert.", "✓ Clinician Safety Check", "blue",
              short=("Bedside check", "Sensor placement, then examine the patient before acting on the alert")),
        ]
    return [
        t("s1", "Routine Maintenance: Continue standard periodic IoMT observation; no hemodynamic stabilization intervention required.", risk_badge(risk, risk), "blue", default_checked=True, before=risk, after=risk,
              short=("Routine", "Keep the usual observation. No action is needed for these readings")),
        t("s2", "Discharge Readiness Evaluation: Patient meets hemodynamic stability criteria for ward step-down or discharge sign-off.", "✓ Cleared for Evaluation", "blue",
              short=("Step-down review", "Readings are steady enough to review for step-down or discharge")),
    ]


# --------------------------------------------------------------------------
# 5) Full patient object for the UI
# --------------------------------------------------------------------------


def build_patient(raw: dict, signoff: Optional[dict] = None, saved_chat: Optional[list] = None, llm_summary: str = "cache",
                  brief: str = "off") -> dict:
    """brief: "cache" = also start / read the 3-line LLM summary of the v2 screens (section 8), "off" = template lines.
    llm_summary: "sync" = call the LLM now if not cached, "cache" = use cached LLM text
    (and fill the cache in the background), "off" = template only."""
    v = {k: float(raw["vitals"][k]) for k in ("sbp", "dbp", "hr", "spo2", "temp")}
    ml = run_model(v)
    mp, pp, feats = evaluate_features(v)

    status = ml["status"]
    risk = int(ml["riskScore"])
    style = STATUS_STYLE[status]

    # group TreeSHAP values (raw margin / softmax logit, predicted class) per card key
    grouped: Dict[str, float] = {}
    for s in ml["shap"]:
        key = MODEL_FEATURE_TO_KEY.get(s["feature"])
        if key:
            grouped[key] = grouped.get(key, 0.0) + s["shap"]
    max_abs = max([0.01] + [abs(x) for x in grouped.values()])

    described = []
    for f in feats:
        m = meta_of(f)
        metric = _metric_text(f, v, mp)
        guide = _guideline_text(f)
        rngs = _ai_ranges_for(f)
        ai_text = _ai_text(f, rngs)
        om = _omega_of(rngs)
        sv = grouped.get(f["key"], 0.0)
        members = ", ".join(
            f"{s['feature']} {fmt_shap(s['shap'])}" for s in ml["shap"] if MODEL_FEATURE_TO_KEY.get(s["feature"]) == f["key"]
        )
        ev_items = _card_evidence(f, v, mp)
        ev_lines = "".join(f"\n• Evidence {e['tag']}: {e['statement']}" for e in ev_items)
        described.append({
            **f,
            "modelShap": round(sv, 4),
            # bar colour in UI: positive = orange (risk driver), negative = green (protective)
            "impact": round(-sv if status == "stable" else sv, 4),
            "name": m["name"],
            "metric": metric,
            "aiRange": ai_text,
            "guidelineRange": guide,
            "aiRanges": rngs,  # VC3: interval endpoints (Q25/Q75), guideline intervals and Omega per vital
            "omegaValue": None if om is None else round(om, 4),
            "omega": _omega_text(om),
            "explanation": m["expl"],
            "shapLabel": (f"TreeSHAP: {fmt_shap(sv)} logit → {ml['label']}" if sv >= 0 else f"TreeSHAP: {fmt_shap(sv)} logit (against {ml['label']})"),
            "shapPct": max(4, js_round(abs(sv) / max_abs * 100)),
            "evidenceQuestion": f"What do the guidelines say about {metric}?",
            "evidence": ev_items,  # verified citations (config/evidence_store.json) behind this card's bound
            "evidenceAnswer": (
                f"• {guide} — current reading {metric}.\n"
                f"• XGBoost TreeSHAP for this patient (class {ml['label']}): {members} = {fmt_shap(sv)} logit (raw margin).\n"
                f"• {ai_text} — {_omega_text(om)}."
                + ev_lines
            ),
        })

    ordered = sorted(described, key=lambda d: d["modelShap"], reverse=True)
    top3 = []
    for i, t in enumerate(ordered[:3]):
        title = f"● Protective: {t['name']}" if t["tier"] == "normal" else f"{SYMBOL[t['tier']]} Trigger {i + 1}: {t['name']}"
        top3.append({**t, "id": f"t{i + 1}", "title": title})

    cond = determine_condition(feats)
    omegas = [t["omegaValue"] for t in top3 if t["omegaValue"] is not None]
    mean_omega = sum(omegas) / len(omegas) if omegas else None
    checked = set((signoff or {}).get("checkedTargets") or [])
    targets = build_targets(cond["plan"], v, mp, risk, feats, checked)

    bp = next(f for f in feats if f["key"] == "bp")
    bp_arrow = " ▲" if bp["kind"] in ("crisis", "stage2") else (" ▼" if bp["kind"] == "hypo" else "")

    def _arrow(vital: str, x: float) -> str:
        tier, direction = thresholds.classify(vital, x)
        return "" if tier == "normal" else (" ▲" if direction == "high" else " ▼")

    map_arrow = _arrow("MAP", v["dbp"] + (v["sbp"] - v["dbp"]) / 3)
    hr_arrow = _arrow("HR", v["hr"])
    spo2_arrow = _arrow("SpO2", v["spo2"])
    temp_arrow = _arrow("Temperature", v["temp"])

    hr_val = f"{num(v['hr'])} bpm{hr_arrow}"
    spo2_val = f"{num(v['spo2'])}%{spo2_arrow}"
    bp_val = f"{num(v['sbp'])}/{num(v['dbp'])} mmHg{bp_arrow}"
    map_val = f"{mp} mmHg{map_arrow}"
    temp_val = f"{num(v['temp'])}°C{temp_arrow}"

    g = raw["gender"][0]
    status_word = {"critical": "Critical", "moderate": "Moderate / Warning", "stable": "Low"}[status]
    probs = ml["probabilities"]
    exec_summary = (
        f"Patient {raw['name']} ({raw['age']}{g}, {raw['bed']}) is classified at {risk}% {status_word} Risk — {cond['condition']}. "
        f"Simulated IoMT telemetry (SpO2 is a simulated auxiliary channel, not a model input): BP {num(v['sbp'])}/{num(v['dbp'])} mmHg, derived MAP {mp} mmHg (DBP + ⅓·PP), Pulse Pressure {num(pp)} mmHg, "
        f"Heart Rate {num(v['hr'])} bpm, SpO2 {num(v['spo2'])}%, Temp {num(v['temp'])}°C. "
        f"XGBoost model prediction: {ml['label']} (Normal {pct(probs['Normal'])}, Warning {pct(probs['Warning'])}, Critical {pct(probs['Critical'])}). "
        f"Top TreeSHAP drivers: {top3[0]['name']} ({fmt_shap(top3[0]['modelShap'])} logit) and {top3[1]['name']} ({fmt_shap(top3[1]['modelShap'])} logit). "
        + ("All parameters lie within AHA/ESC and NEWS2 normal ranges." if cond["plan"] == "stable" else "Thresholds evaluated against paper Table 2 (AHA 2017 / ESH 2023 / NEWS2 bounds).")
    )

    template_summary = exec_summary
    summary_source = "template"

    quick_prompts = [
        dict(label=f"Why {top3[0]['name']}?", question=f"Why is {top3[0]['name']} contributing {fmt_shap(top3[0]['modelShap'])} logit to the {ml['label']} score?", answer=top3[0]["evidenceAnswer"]),
        dict(label="AHA vs AI Range", question="How well do the AI-observed ranges align with AHA/ESC guidelines?",
             answer="\n".join(f"• {t['name']}: {t['aiRange']} vs. {t['guidelineRange']} ({_omega_text(t['omegaValue'])})" for t in top3)),
        dict(label="Target Plan", question="What are the rule-based stabilization targets and their hypothetical model risk?",
             answer="\n".join(f"• {t['text']} → {t['riskBadge']}" for t in targets)
             + "\n• These targets come from fixed rule-based templates. Each risk value is the model's estimate for the "
               "step's hypothetical vitals, shown as returned (an increase stays visible); it is not a predicted clinical outcome."),
    ]
    cite_text = " & ".join(c.replace("📘 ", "") for c in cond["cites"])

    patient = {
        "id": raw["id"],
        "vitals": v,
        "defaultVitals": raw.get("default_vitals", raw["vitals"]),
        "initials": raw["initials"],
        "name": raw["name"],
        "age": raw["age"],
        "gender": raw["gender"],
        "bed": raw["bed"],
        "synthetic": bool(raw.get("scenario_id")),  # seeded demo scenario, not a real patient
        "scenarioId": raw.get("scenario_id"),
        "meta": f"{raw['age']} yrs • {raw['gender']} • {raw['bed']} • ID #{raw['id']}",
        "bannerSubMeta": f"{raw['age']} yrs • {raw['gender']} • {raw['bed']} • Simulated IoMT Snapshot (PP: {num(pp)} mmHg) • Guideline condition (rule-based): {cond['condition']} • Model Risk Score: {risk}%",
        "condition": cond["condition"],
        "status": status,
        "alertTag": cond["alertTag"],
        "riskScoreLabel": f"{risk}% {'Low' if status == 'stable' else style['label']} Risk",
        "riskPct": risk,
        "riskColor": style["riskColor"],
        "rowBg": style["rowBg"],
        "rowBorder": style["rowBorder"],
        "map": mp,
        "pp": pp,
        "dashboardVitals": [
            dict(label="Heart Rate", val=hr_val),
            dict(label="SpO2 Oxygen", val=spo2_val),
            dict(label="Blood Pressure", val=bp_val),
            dict(label="MAP (Mean Pressure)", val=map_val),
        ],
        "bannerVitals": [
            dict(label="Heart Rate", val=hr_val),
            dict(label="SpO2 Oxygen", val=spo2_val),
            dict(label="Blood Pressure", val=bp_val),
            dict(label="MAP Mean Pressure", val=map_val),
            dict(label="Body Temp", val=temp_val),
        ],
        "ml": ml,
        "modelSource": "XGBoost + TreeSHAP (backend)",
        "llmPreview": f"Guideline condition (rule-based): {cond['condition']} • Top TreeSHAP drivers: {top3[0]['metric']} ({fmt_shap(top3[0]['modelShap'])} logit) and {top3[1]['metric']} ({fmt_shap(top3[1]['modelShap'])} logit).",
        "llmReport": {
            "predictedRiskBadge": f"XGBoost: {ml['label']} ({pct(ml['confidence'])}) • Risk {risk}%",
            "executiveSummary": exec_summary,
            "evidence": cond["evidence"],
            "references": evidence.references(evidence.source_ids(cond["evidence"])),
            "citationBadges": cond["cites"] + [(f"Mean Range Alignment Ω = {mean_omega:.2f}" if mean_omega is not None else "Range Alignment Ω n/a")],
            "shapTriggers": top3,
            "stabilizationTargets": targets,
            "quickPrompts": quick_prompts,
            # Pre-computed example exchange shown when the case opens. It is NOT a stored message and nobody
            # asked it, so it is labelled as auto-generated instead of being attributed to a clinician.
            "initialChat": [
                dict(sender="doctor", author="Suggested question (auto-generated, not asked by a clinician)",
                     text=quick_prompts[0]["question"], generated=True),
                dict(sender="ai", author=f"✨ Grounded Assistant (deterministic, pre-computed) • Cited from {cite_text}",
                     text=quick_prompts[0]["answer"], generated=True),
            ],
        },
        "signoff": signoff or {"patient_id": raw["id"], "approved": False, "doctorNote": "", "checkedTargets": []},
        "savedChat": saved_chat or [],
    }
    patient["llmReport"]["summarySource"] = summary_source
    patient["llmEnabled"] = llm_client.is_configured()
    if llm_summary != "off" and llm_client.is_configured():
        text = llm_executive_summary(patient, template_summary, wait=(llm_summary == "sync"))
        if text:
            patient["llmReport"]["executiveSummary"] = text
            patient["llmReport"]["summarySource"] = f"llm:{llm_client.model_name()}"
        else:
            patient["llmReport"]["llmNote"] = llm_status_note() or "LLM summary pending (background); template shown"
    patient["v2"] = screens_view(patient, raw, described, signoff, brief)
    return patient


# --------------------------------------------------------------------------
# 6) LLM (OpenAI-compatible) grounded on the model output — PII-free prompts
# --------------------------------------------------------------------------
# NOTE: SYSTEM_PROMPT is kept byte-identical to Batch 2 because eval_latency.summary_messages()
# (Config C benchmark) imports it. Live calls add GROUNDING_RULES as a second system message.
# Its "log-odds" wording is therefore left as measured; GROUNDING_RULES states the correct unit
# (raw margin / softmax logit) for every live call.
SYSTEM_PROMPT = (
    "You are a clinical decision-support assistant inside MedTriage AI, an ICU triage prototype. "
    "You receive one patient's vitals, the XGBoost triage prediction with class probabilities, "
    "TreeSHAP attributions (log-odds; positive = pushes toward the predicted class), the matched "
    "guideline thresholds (AHA 2017 / ESH 2023 / NEWS2) and the stepwise stabilization targets. "
    "Use ONLY that data. Do not invent lab values, history or drugs. Cite guideline tags in brackets "
    "like [AHA 2017]. Write short bullet points starting with '• '. Always end by reminding that a "
    "clinician must verify. Answer in the same language as the question."
)

GROUNDING_RULES = (
    "Citation rule: cite ONLY the bracketed tags listed in the 'evidence' field of the patient data "
    "(they come from a pre-verified evidence store); never invent or reformat a reference. "
    "The patient is identified only by an anonymized id; do not ask for or guess personal details. "
    "Units: 'shap_logit', 'base_value' and the trigger 'shap' values are raw margins (softmax logits) of the "
    "predicted class, not log-odds; call them 'logit'. 'fx_raw_margin' is the model output f(x) for the "
    "predicted class in the same units (base_value + sum of shap_logit). The stabilization targets are "
    "rule-selected templates with the model-estimated risk before and after each step, not model or LLM "
    "recommendations. "
    "Number rule: quote ONLY numerical values that appear explicitly in the patient data; never compute, "
    "estimate or invent a number. If a value is not in the data, say it is not available. "
    "Condition rule: 'guideline_condition', 'alert' and the triggers come from fixed guideline thresholds; "
    "call them a 'rule-based guideline condition', never a clinical diagnosis, and do not state that the "
    "patient has or is presenting with that condition. Use square brackets only for evidence tags."
)

_summary_cache: dict = {}
_inflight: set = set()
_cache_lock = threading.Lock()
_last_failure = [0.0, ""]  # time + reason of the last LLM failure (summaries are skipped for 60 s after it)
SUMMARY_WAIT_S = float(os.getenv("LLM_SUMMARY_WAIT_S", "6"))
_PII_SALT_PLACEHOLDERS = {"", "change-me", "changeme", "your-salt-here"}


def _load_pii_salt() -> str:
    """PII_SALT comes from the environment / medtriage-backend/.env (loaded by llm_client on import).
    There is no salt in the source code: when it is missing or still a placeholder, a random salt is made
    for this process only, so pseudonyms stay unlinkable but change after a restart."""
    salt = (os.getenv("PII_SALT") or "").strip()
    if salt.lower() in _PII_SALT_PLACEHOLDERS:
        print("[pii] PII_SALT is not set in .env: using a random per-process salt "
              "(pseudonyms change on restart). Set PII_SALT to keep them stable.")
        return secrets.token_hex(32)
    return salt


_PII_SALT = _load_pii_salt()


def anon_id(patient_id: str) -> str:
    """Stable pseudonym sent to the LLM instead of the hospital patient id (salted SHA-256, salt from .env)."""
    return "anon-" + hashlib.sha256(f"{_PII_SALT}:{patient_id}".encode("utf-8")).hexdigest()[:10]


def _pii_terms(patient: dict) -> List[str]:
    """Identifiers matched case-insensitively: full name, name words (>= 3 letters), id and bed."""
    terms = [str(patient.get("name") or ""), str(patient.get("id") or ""), str(patient.get("bed") or "")]
    terms += [w for w in str(patient.get("name") or "").replace(".", " ").split() if len(w) >= 3]
    return sorted({t for t in terms if t and len(t) >= 2}, key=len, reverse=True)


def _initials_term(patient: dict) -> str:
    """Initials (e.g. "ME") are matched case-SENSITIVELY as an upper-case token, so ordinary words such as
    "me", "Me" or "fh" in a clinician's question are not redacted."""
    ini = str(patient.get("initials") or "").strip()
    return ini if len(ini) >= 2 and ini.isupper() else ""


def _term_re(term: str) -> str:
    return r"(?<![A-Za-z0-9])" + re.escape(term) + r"(?![A-Za-z0-9])"


def deidentify(text: str, patient: dict) -> str:
    """Remove the patient's name / id / bed / initials from free text (chat history, questions)."""
    out = text or ""
    for t in _pii_terms(patient):
        repl = anon_id(patient["id"]) if t in (patient.get("id"), patient.get("name")) else "[redacted]"
        out = re.sub(_term_re(t), repl, out, flags=re.I)
    ini = _initials_term(patient)
    if ini:
        out = re.sub(_term_re(ini), "[redacted]", out)  # case-sensitive on purpose
    return out


def deidentify_free_text(text: str, patient: dict) -> str:
    """Questions and chat history: also remove the age and gender a user may have typed (demographics.py)."""
    return strip_demographics(deidentify(text, patient))


def _llm_context(patient: dict) -> str:
    """Outbound LLM payload: anonymized id, vitals, model output + TreeSHAP, guideline/evidence context.
    No name, bed, age, gender or hospital id."""
    ml = patient["ml"]
    rep = patient["llmReport"]
    ev = list(rep.get("evidence") or [])
    for t in rep["shapTriggers"]:
        ev.extend(t.get("evidence") or [])
    seen, ev_out = set(), []
    for e in ev:
        k = (e["tag"], e["statement"])
        if k not in seen:
            seen.add(k)
            ev_out.append({"tag": e["tag"], "vital": e["vital"], "statement": e["statement"]})
    ctx = {
        "patient_id": anon_id(patient["id"]),
        "vitals": patient["vitals"],
        "derived": {"MAP": patient["map"], "PP": patient["pp"]},
        "model": {
            "prediction": ml["label"],
            "probabilities": ml["probabilities"],
            "riskScore": patient["riskPct"],
            "shap_logit": {s["feature"]: s["shap"] for s in ml["shap"]},  # raw margin (softmax logit) units
            "base_value": ml["baseValue"],
            "fx_raw_margin": ml["fx"],  # model output f(x) = base_value + sum(shap_logit), raw margin
        },
        "guideline_condition": patient["condition"],
        "alert": patient["alertTag"],
        "triggers": [
            {"name": t["name"], "reading": t["metric"], "guideline": t["guidelineRange"], "shap": t["modelShap"]}
            for t in rep["shapTriggers"]
        ],
        "stabilization_targets": [f"{t['text']} ({t['riskBadge']})" for t in rep["stabilizationTargets"]],
        "evidence": ev_out,
    }
    return json.dumps(ctx, ensure_ascii=False)


def build_llm_messages(patient: dict, question: Optional[str] = None, history: Optional[List[dict]] = None) -> List[dict]:
    """Every outbound LLM prompt is built here, so PII stripping is applied in one place."""
    sys_msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "system", "content": GROUNDING_RULES}]
    data = "PATIENT DATA (JSON):\n" + _llm_context(patient)
    if question is None:
        msgs = sys_msgs + [{"role": "user", "content": data
                + "\n\nWrite the EXECUTIVE CLINICAL SUMMARY of the triage report as ONE paragraph of 3-5 sentences "
                  "(no bullets here): triage class and probability, the main TreeSHAP drivers with their "
                  "values, the guideline threshold that applies, and the immediate priority."}]
    else:
        msgs = sys_msgs + [{"role": "user", "content": data},
                           {"role": "assistant", "content": "Understood. I will answer using only this data."}]
        for m in (history or [])[-6:]:
            msgs.append({"role": "assistant" if m.get("sender") == "ai" else "user", "content": deidentify_free_text(m.get("text", ""), patient)})
        msgs.append({"role": "user", "content": deidentify_free_text(question, patient)})
    # final PII guard over every message
    return [{"role": m["role"], "content": deidentify(m["content"], patient)} for m in msgs]


def contains_pii(messages: List[dict], patient: dict) -> List[str]:
    """Used by the smoke test: identifiers, age or gender still present in an outbound prompt (should be empty).
    Age and gender are checked in the free-text messages; system prompts and the case JSON never contain them."""
    blob = "\n".join(m["content"] for m in messages)
    found = [t for t in _pii_terms(patient) if re.search(_term_re(t), blob, flags=re.I)]
    ini = _initials_term(patient)
    if ini and re.search(_term_re(ini), blob):
        found.append(ini)
    free_text = [m["content"] for m in messages if m["role"] != "system" and not m["content"].startswith("PATIENT DATA")]
    found += [f"age/gender: {t}" for t in free_text if strip_demographics(t) != t]
    return found


def _summary_key(patient: dict):
    v = patient["vitals"]
    return (patient["id"], llm_client.model_name(), tuple(round(float(v[k]), 1) for k in ("sbp", "dbp", "hr", "spo2", "temp")))


def _generate_summary(patient: dict) -> Optional[str]:
    try:
        text = llm_client.chat(build_llm_messages(patient), max_tokens=350, timeout=25)
        return evidence.verify_citations(text)[0]
    except llm_client.LLMError as e:
        print(f"[llm] summary failed: {e}")
        _last_failure[0], _last_failure[1] = time.time(), str(e)[:120]
        return None


def llm_executive_summary(patient: dict, fallback: str, wait: bool) -> Optional[str]:
    """Never blocks the XGBoost/TreeSHAP response for long: generation runs in a background thread;
    wait=True waits at most SUMMARY_WAIT_S and otherwise returns None (template text is shown)."""
    key = _summary_key(patient)
    with _cache_lock:
        if key in _summary_cache:
            return _summary_cache[key]
    if time.time() - _last_failure[0] < 60:
        return None

    done = threading.Event()

    def worker():
        text = _generate_summary(patient)
        with _cache_lock:
            if text:
                _summary_cache[key] = text
            _inflight.discard(key)
        done.set()

    with _cache_lock:
        started = key not in _inflight
        if started:
            _inflight.add(key)
    if started:
        threading.Thread(target=worker, daemon=True).start()
    if wait and started:
        done.wait(SUMMARY_WAIT_S)
    with _cache_lock:
        return _summary_cache.get(key)


def llm_status_note() -> Optional[str]:
    if time.time() - _last_failure[0] < 60:
        return f"LLM unavailable ({_last_failure[1]}); template summary shown"
    return None


# Live chat cap. 450 cut long handover answers mid-list (grounding audit F4). The Config C latency
# benchmark (eval_latency*.py -> llm_client.chat_timed, max_tokens=350) does not use this constant.
CHAT_MAX_TOKENS = 700


def llm_answer(patient: dict, question: str, history: List[dict]) -> Optional[dict]:
    """Grounded LLM answer for an open-ended question. Returns {text, removedCitations, latency_ms}
    or None on any LLM failure (caller falls back to the deterministic handler)."""
    msgs = build_llm_messages(patient, question, history)
    t0 = time.perf_counter()
    try:
        out = llm_client.chat_with_meta(msgs, max_tokens=CHAT_MAX_TOKENS, timeout=20)
    except llm_client.LLMError as e:
        print(f"[llm] chat failed: {e}")
        _last_failure[0], _last_failure[1] = time.time(), str(e)[:120]
        return None
    clean, removed = evidence.verify_citations(out["text"])
    return {"text": clean, "removedCitations": removed, "truncated": out["truncated"],
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}


# --------------------------------------------------------------------------
# 7) Deterministic handlers for the supported analytical intents (hybrid router)
# --------------------------------------------------------------------------
def _cited_from(tags: List[str]) -> str:
    return " & ".join(dict.fromkeys(tags)) or "[Study-defined, Table 2]"


ASSISTANT_AUTHOR = "✨ Grounded Assistant (deterministic handler)"


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def handle_feature_importance(patient: dict, question: str) -> str:
    ml = patient["ml"]
    lines = [f"• {s['feature']} = {num(s['value'])} {s['unit']}: {fmt_shap(s['shap'])} logit" for s in ml["shap"]]
    top = ml["shap"][0]
    return (
        f"• TreeSHAP explanation of the {ml['label']} prediction (base value {ml['baseValue']:.2f}, f(x) = {ml['fx']:.2f}; "
        f"raw margin = softmax logit of {ml['label']}, not log-odds):\n"
        + "\n".join(lines)
        + f"\n• Largest contributor: {top['feature']} ({fmt_shap(top['shap'])} logit)."
        + "\n• Positive values push toward the predicted class, negative values push away from it."
        + "\n• Source: XGBoost (frozen predictor) + shap.TreeExplainer, computed for this request."
    )


def handle_range_alignment(patient: dict, question: str) -> str:
    rep = patient["llmReport"]
    asked = set(router.mentioned_vitals(question))
    trig = [t for t in rep["shapTriggers"] if not asked or asked & set(CARD_VITALS[t["key"]])] or rep["shapTriggers"]
    lines = [f"• {t['name']}: {t['aiRange']} vs. {t['guidelineRange']} ({_omega_text(t['omegaValue'])})" for t in trig]
    return "\n".join(lines) + "\n• Ω = overlap of the AI-observed IQR with the guideline interval (Batch 1 alignment.py)."


def handle_threshold_check(patient: dict, question: str) -> str:
    v = patient["vitals"]
    values = {"SBP": v["sbp"], "DBP": v["dbp"], "MAP": v["dbp"] + (v["sbp"] - v["dbp"]) / 3, "PP": v["sbp"] - v["dbp"],
              "HR": v["hr"], "SpO2": v["spo2"], "Temperature": v["temp"]}
    asked = router.mentioned_vitals(question) or list(values)
    lines, tags = [], []
    for name in asked:
        x = values[name]
        tier, direction = thresholds.classify(name, x)
        unit = thresholds.VITALS[name]["unit"]
        cls = thresholds.tier_name(tier)
        line = (f"• {thresholds.VITALS[name]['label']} {num(round(x, 1))} {unit}: {cls}"
                f"{'' if tier == 'normal' else f' ({direction})'} — Normal {thresholds.bound_text(name, 'Normal')}, "
                f"Critical {thresholds.bound_text(name, 'Critical')}")
        ev = evidence.for_classification(name, x)
        if tier != "normal" and ev:
            line += "\n   Evidence " + "; ".join(f"{e['tag']} {e['statement']}" for e in ev[:2])
        tags += [e["tag"] for e in ev]
        lines.append(line)
    return "\n".join(lines) + f"\n• Thresholds: config/thresholds.json (paper Table 2). Cited from {_cited_from(tags)}."


def handle_risk_probability(patient: dict, question: str) -> str:
    ml = patient["ml"]
    probs = ml["probabilities"]
    return (
        f"• XGBoost prediction: {ml['label']} (confidence {pct(ml['confidence'])}).\n"
        f"• Class probabilities: Normal {pct(probs['Normal'])}, Warning {pct(probs['Warning'])}, Critical {pct(probs['Critical'])}.\n"
        f"• Displayed risk score {patient['riskPct']}% = 100 × (0.5 × P(Warning) + P(Critical))."
    )


HANDLERS = {
    "feature_importance": handle_feature_importance,
    "range_alignment": handle_range_alignment,
    "threshold_check": handle_threshold_check,
    "risk_probability": handle_risk_probability,
}


def answer_question(patient: dict, question: str) -> str:
    """Deterministic answer used (a) for exact quick prompts and (b) as the fallback when the LLM fails."""
    rep = patient["llmReport"]
    q = _norm(question)
    for p in rep["quickPrompts"]:
        if _norm(p["question"]) == q:
            return p["answer"]
    for t in rep["shapTriggers"]:
        if _norm(t["evidenceQuestion"]) == q:
            return t["evidenceAnswer"]
    r = router.route(question)
    intent = r.get("nearestIntent") or r["intent"]
    if intent in HANDLERS:
        return HANDLERS[intent](patient, question)
    top = rep["shapTriggers"][0]
    return (
        f"• Model prediction {patient['ml']['label']} ({pct(patient['ml']['confidence'])}).\n"
        f"• Primary TreeSHAP attribution is {top['title']} ({top['shapLabel']}) with {top['omega']}.\n"
        f"• The LLM is unavailable for open-ended questions right now; recommendations remain subject to clinician verification."
    )


def route_and_answer(patient: dict, question: str) -> dict:
    """Hybrid routing (Samimi et al., 2025): exact quick prompt -> semantic router ->
    deterministic handler (sim >= threshold) or grounded LLM (open-ended), with deterministic fallback."""
    rep = patient["llmReport"]
    q = _norm(question)
    for p in rep["quickPrompts"]:
        if _norm(p["question"]) == q:
            return {"text": p["answer"], "author": f"{ASSISTANT_AUTHOR} • quick prompt • Cited from {_cited_from([c.replace('📘 ', '') for c in patient['llmReport']['citationBadges'] if c.startswith('📘')])}",
                    "route": {"intent": "quick_prompt", "method": "exact", "deterministic": True}}
    for t in rep["shapTriggers"]:
        if _norm(t["evidenceQuestion"]) == q:
            return {"text": t["evidenceAnswer"], "author": f"{ASSISTANT_AUTHOR} • evidence card • Cited from {_cited_from([e['tag'] for e in t.get('evidence') or []])}",
                    "route": {"intent": "evidence_card", "method": "exact", "deterministic": True}}

    r = router.route(question)
    sim = f"sim {r['similarity']:.2f}" if r.get("similarity") is not None else r["method"]
    if r["deterministic"]:
        text = HANDLERS[r["intent"]](patient, question)
        return {"text": text, "author": f"{ASSISTANT_AUTHOR} • {r['intent']} ({sim})", "route": r}

    if llm_client.is_configured():
        ans = llm_answer(patient, question, patient.get("savedChat") or [])
        if ans:
            r = {**r, "llm_ms": ans["latency_ms"], "removedCitations": ans["removedCitations"],
                 "truncated": ans["truncated"]}
            return {"text": ans["text"], "route": r,
                    "author": f"✨ LLM ({llm_client.model_name()}) • open-ended ({sim}) • Grounded on XGBoost + TreeSHAP & verified evidence store"}
        r = {**r, "llmFallback": _last_failure[1] or "LLM error"}
    else:
        r = {**r, "llmFallback": "LLM not configured"}
    return {"text": answer_question(patient, question), "route": r,
            "author": f"{ASSISTANT_AUTHOR} • LLM unavailable → deterministic fallback ({sim})"}


def signoff_note_messages(patient: dict, note: str, signed_by: str, event_id: Optional[str] = None,
                          at: Optional[str] = None) -> List[dict]:
    """Chat copy of a sign-off note. The authoritative record is the append-only audit_log entry
    (main.py); the second message is a system confirmation, not an AI answer."""
    ref = f" (audit entry {event_id})" if event_id else ""
    return [
        dict(sender="doctor", author=f"{signed_by} (Physician Override / Note) • {at or 'Just now'}", text=f"📝 Clinical Override / Note: {note}"),
        dict(sender="ai", author="System • Audit log entry (not an AI answer)",
             text=f"• Physician note recorded for {patient['name']} (#{patient['id']}): \"{note}\"{ref}.\n"
                  f"• Signed by: {signed_by} (identity not verified by the API: no session tokens).\n"
                  f"• Each sign-off is appended to the patient's audit trail; earlier entries are never overwritten."),
    ]


# --------------------------------------------------------------------------
# 8) v2 screens (Batch 1): guideline check beside the AI model, SHAP table, 3-line summary, target answers
# --------------------------------------------------------------------------
# Nothing here changes a prediction, a SHAP value or Omega. The guideline check orders the patient list and is
# shown BESIDE the model output; it never replaces or corrects it.
DISPLAY_VITALS = ("BP", "HR", "SpO2", "Temp", "MAP", "PP")
_TIER_LABEL = {"normal": "Normal", "warning": "Warning", "critical": "Critical"}


def vitals_key(v: dict) -> str:
    """Identifies one reading: target answers and a signature are only valid for the reading they were given on."""
    return "|".join(num(float(v[k])) for k in ("sbp", "dbp", "hr", "spo2", "temp"))


def guideline_check(v: dict) -> dict:
    """Worst guideline tier over every vital of Table 2 (same rule as synthetic_scenarios.guideline_label)."""
    sbp, dbp = float(v["sbp"]), float(v["dbp"])
    tiers = {
        "BP": _worst({"SBP": sbp, "DBP": dbp}),
        "HR": thresholds.classify("HR", float(v["hr"])),
        "SpO2": thresholds.classify("SpO2", float(v["spo2"])),
        "Temp": thresholds.classify("Temperature", float(v["temp"])),
        "MAP": thresholds.classify("MAP", dbp + (sbp - dbp) / 3),
        "PP": thresholds.classify("PP", sbp - dbp),
    }
    worst = max((t[0] for t in tiers.values()), key=_TIER_ORDER.get)
    out = [k for k in DISPLAY_VITALS if tiers[k][0] == worst] if worst != "normal" else []
    # MAP and pulse pressure are derived from BP: name them only when BP itself is not already named
    if "BP" in out:
        out = [k for k in out if k not in ("MAP", "PP")]
    names = _and(["pulse pressure" if k == "PP" else k for k in out])
    if worst == "critical":
        reason = f"{names} {'is past a critical limit' if len(out) == 1 else 'are past critical limits'}"
    elif worst == "warning":
        reason = f"{names} {'is' if len(out) == 1 else 'are'} outside the normal range"
    else:
        reason = "All readings are in the normal range"
    return {
        "label": _TIER_LABEL[worst],
        "reason": reason[0].upper() + reason[1:],
        "vitals": {k: {"tier": t, "direction": d} for k, (t, d) in tiers.items()},
        "nCritical": sum(t[0] == "critical" for t in tiers.values()),
        "nWarning": sum(t[0] == "warning" for t in tiers.values()),
    }


def model_limits(v: dict) -> dict:
    """Readings outside the range of the model's training data (data audit), plus the unused SpO2 channel."""
    ranges = get_model().data_audit.get("feature_ranges") or {}
    vals = {"SBP": float(v["sbp"]), "DBP": float(v["dbp"]), "HR": float(v["hr"]), "Temperature": float(v["temp"])}
    out = []
    for name, x in vals.items():
        if name not in ranges:
            continue
        lo, hi = ranges[name]
        if x > hi or x < lo:
            out.append({"vital": "Temp" if name == "Temperature" else name, "value": x, "min": lo, "max": hi,
                        "side": "above" if x > hi else "below"})
    seen = [f"{o['vital']} {o['side']} {num(o['max'] if o['side'] == 'above' else o['min'])}" for o in out]
    short = (f"Never saw {' or '.join([', '.join(seen[:-1])] * (len(seen) > 1) + seen[-1:])}. " if seen else "Readings are inside its training data. ") + "Does not use SpO2."
    if out:
        long_ = "; ".join(f"{o['vital']} {num(o['value'])} is {o['side']} its training data ({num(o['min'])} to {num(o['max'])})" for o in out)
        long_ += ", and it does not use SpO2."
    else:
        long_ = "It does not use SpO2. All other readings are inside its training data."
    return {"outside": out, "short": short, "long": long_}


def shap_rows(described: List[dict], patient: dict) -> dict:
    """SHAP table. Ranges and Omega are the VC3 values of each reading's card, unchanged: they belong to the
    guideline level of the CURRENT reading (row["level"]), and both ranges in a row are for that same level."""
    v, g = patient["vitals"], guideline_check(patient["vitals"])
    value = {"bp": f"{num(v['sbp'])}/{num(v['dbp'])}", "hr": num(v["hr"]), "map": num(patient["map"]), "temp": num(v["temp"])}
    rows = []
    for key in ("bp", "hr", "map", "temp"):
        d = next(x for x in described if x["key"] == key)
        level = CARD_CLASS[d["tier"]]
        rows.append({
            "key": key, "name": CARD_LABEL[key], "value": value[key],
            "tier": d["tier"], "direction": g["vitals"][CARD_LABEL[key]]["direction"],
            "shap": d["modelShap"], "level": level, "omega": d["omegaValue"],
            "ranges": [{"vital": r["vital"], "q25": r["q25"], "q75": r["q75"], "omega": r["omega"],
                        "guideline": thresholds.bound_text(r["vital"], level)} for r in d["aiRanges"]],
        })
    # the same mean as the report badge: the (up to 3) cards with the highest SHAP values that have an Omega
    used = [t for t in patient["llmReport"]["shapTriggers"] if t["omegaValue"] is not None]
    mean = sum(t["omegaValue"] for t in used) / len(used) if used else None
    return {"rows": rows, "meanOmega": None if mean is None else round(mean, 4),
            "meanOmegaOf": [CARD_LABEL[t["key"]] for t in used]}


def signoff_view(signoff: Optional[dict], v: dict, target_ids: List[str]) -> dict:
    """Answers and signature that are valid for THIS reading. A signature saved before target answers existed,
    or given on another reading, is not carried over (the audit trail still has it)."""
    s = signoff or {}
    current = s.get("readingKey") == vitals_key(v)
    answers = {k: a for k, a in (s.get("targetAnswers") or {}).items() if k in target_ids} if current else {}
    decision = s.get("decision") if current else None
    return {
        "answers": answers, "answered": len(answers), "total": len(target_ids), "decision": decision,
        "reason": s.get("doctorNote", "") if decision == "overridden" else "",
        "signedBy": s.get("signedBy") if decision else None, "signedAt": s.get("updated_at") if decision else None,
        "earlierSignature": bool(s.get("approved") or s.get("decision")) and decision is None,
    }


def screens_view(patient: dict, raw: dict, described: List[dict], signoff: Optional[dict], brief: str) -> dict:
    v = patient["vitals"]
    g = guideline_check(v)
    sensor = sensor_feed.state(raw)
    live = sensor["status"] == "live"
    ward, _, bed = raw["bed"].rpartition("Bed ")
    # Steady patients without a signal still need a look; a last known critical reading stays on top.
    group = "act_now" if g["label"] == "Critical" else ("check_soon" if g["label"] == "Warning" or not live else "steady")
    targets = [{"id": t["id"], "title": t["shortTitle"], "text": t["shortText"],
                "riskBefore": t["estRiskBefore"], "riskAfter": t["estRiskAfter"]}
               for t in patient["llmReport"]["stabilizationTargets"]]
    targets.sort(key=lambda t: t["title"] != "Bedside check")  # stable sort: the bedside check comes first
    view = {
        "readingKey": vitals_key(v),
        "ward": ward.strip() or raw["bed"], "bed": bed,
        "sensor": sensor,
        "guideline": g,
        "model": {"label": patient["ml"]["label"], "confidence": patient["ml"]["confidence"], "limits": model_limits(v)},
        "differs": g["label"] != patient["ml"]["label"],
        "group": group,
        "shap": shap_rows(described, patient),
        "targets": targets,
        "signoff": signoff_view(signoff, v, [t["id"] for t in targets]),
    }
    view["brief"] = brief_view(patient, view, start=(brief == "cache" and live))
    return view


def screens_order(p: dict):
    """List order: guideline group, patients with a signal first, then the number of critical / warning readings."""
    x = p["v2"]
    g = x["guideline"]
    return (["act_now", "check_soon", "steady"].index(x["group"]), x["sensor"]["status"] != "live",
            -g["nCritical"], -g["nWarning"], x["bed"])


# ---- 3-line summary. SYSTEM_PROMPT, GROUNDING_RULES and the executive-summary prompt above are not changed:
# ---- they were used for the results in the paper. This is a second, separate request.
BRIEF_PROMPT = (
    "Write exactly 3 lines and nothing else, each at most 20 words, in plain words:\n"
    "Now: the readings that are past a guideline limit, with their values and evidence tags. "
    "If none, say all readings are in range.\n"
    "AI model: the predicted class, and whether it fits the guideline check. Do not give the probability.\n"
    "First step: the first bedside action and first target, taken only from stabilization_targets. "
    "Do not add drugs or doses."
)
BRIEF_LABELS = ("Now", "AI model", "First step")
BRIEF_MAX_WORDS = 30  # the prompt asks for 20; a little longer still fits the screen, more is rejected
BRIEF_MAX_TRIES = 2  # per reading: after that the fixed template lines stay
_brief_cache: dict = {}
_brief_tries: Dict[tuple, int] = {}
_brief_inflight: set = set()
# The prompt fixes the order of the lines; the LLM usually leaves the labels out, so a label is optional here
_BRIEF_LINE = re.compile(r"^[\s•*\-]*(?:(Now|AI model|First step)\**\s*:\s*\**)?\s*(.+)$", re.I)
_BRIEF_NUM = re.compile(r"\d+(?:\.\d+)?")


def _brief_check_data(patient: dict) -> dict:
    """The guideline check, so the LLM can say whether the model fits it (no identifiers)."""
    g = guideline_check(patient["vitals"])
    return {"guideline_check": g["label"], "reason": g["reason"],
            "readings": {k: f"{t['tier']}{'' if t['direction'] == 'none' else ' ' + t['direction']}" for k, t in g["vitals"].items()}}


def build_brief_messages(patient: dict) -> List[dict]:
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "system", "content": GROUNDING_RULES},
            {"role": "user", "content": "PATIENT DATA (JSON):\n" + _llm_context(patient)
             + "\n\nGUIDELINE CHECK (JSON):\n" + json.dumps(_brief_check_data(patient), ensure_ascii=False)
             + "\n\n" + BRIEF_PROMPT}]
    return [{"role": m["role"], "content": deidentify(m["content"], patient)} for m in msgs]


def parse_brief(text: str, patient: dict) -> tuple:
    """(lines, None) when the reply has the asked shape and only uses numbers it was given, else (None, reason)."""
    rows = [r for r in (text or "").splitlines() if r.strip()]
    if len(rows) != 3:
        return None, f"{len(rows)} lines instead of 3"
    lines = []
    for want, row in zip(BRIEF_LABELS, rows):
        m = _BRIEF_LINE.match(row)
        if not m or (m.group(1) or want).lower() != want.lower():
            return None, f"line '{want}' missing"
        body, _ = evidence.verify_citations(m.group(2).strip())
        tags = []
        for b in re.findall(r"\[([^\[\]]+)\]", body):
            tags += [x for x in evidence.ALLOWED_TAGS if x[1:-1] in b and x not in tags]
        plain = re.sub(r"\s*\[[^\[\]]*\]", "", body).replace("**", "")
        # display only: 84.0 -> 84, >= -> ≥, no "(Hypothetical model risk ...)" note (the report shows that value),
        # and no commas left behind by the removed tags
        plain = re.sub(r"(?<![\d.])(\d+)\.0(?!\d)", r"\1", plain).replace(">=", "≥").replace("<=", "≤")
        plain = re.sub(r"\s*\((?:Hypothetical model risk[^)]*|[\s,;]*)\)", "", plain)
        plain = re.sub(r"(?:\s*[,;])+\s*(?=[.]|$)", "", re.sub(r"\s*([,;])(?:\s*[,;])+", r"\1", re.sub(r"\s+([.,;])", r"\1", plain))).strip()
        if not plain or len(plain.split()) > BRIEF_MAX_WORDS:
            return None, f"line '{want}' is empty or too long"
        lines.append({"label": want, "text": plain, "tags": [t[1:-1] for t in sorted(tags)]})
    given = {float(x) for x in _BRIEF_NUM.findall(_llm_context(patient))}
    bad = [x for ln in lines for x in _BRIEF_NUM.findall(ln["text"]) if float(x) not in given and x != "2"]  # "SpO2"
    if bad:
        return None, f"numbers not in the patient data: {', '.join(bad)}"
    if patient["ml"]["label"].lower() not in lines[1]["text"].lower() or "%" in lines[1]["text"]:
        return None, "AI model line does not state the predicted class only"
    label = guideline_check(patient["vitals"])["label"]
    if label != "Normal" and re.search(r"\ball\b.*\bin range\b", lines[0]["text"], re.I):
        return None, "Now line says all readings are in range"
    says_no = bool(re.search(r"\bnot\b|n't\b|\bdiffer|\bdisagree|\bmismatch", lines[1]["text"], re.I))
    if says_no != (label != patient["ml"]["label"]):
        return None, "AI model line is wrong about the guideline check"
    return lines, None


def brief_template(patient: dict, view: dict) -> List[dict]:
    """Fixed wording, no LLM. Shown while the LLM text is pending or when it was rejected."""
    v, g, ml = patient["vitals"], view["guideline"], patient["ml"]
    val = {"BP": f"BP {num(v['sbp'])}/{num(v['dbp'])}", "HR": f"HR {num(v['hr'])}", "SpO2": f"SpO2 {num(v['spo2'])}%",
           "Temp": f"Temp {num(v['temp'])}", "MAP": f"MAP {patient['map']}", "PP": f"pulse pressure {num(patient['pp'])}"}
    tier = {"Critical": "critical", "Warning": "warning"}.get(g["label"])
    named = [val[k] for k in DISPLAY_VITALS if tier and g["vitals"][k]["tier"] == tier]
    now = (f"{_and(named)} {'is' if len(named) == 1 else 'are'} "
           + ("past critical limits." if tier == "critical" else "outside the normal range.")) if named else "All readings are in range."
    fits = (f"It does not fit the guideline check, which says {g['label']}." if view["differs"] else "It fits the guideline check.")
    first = view["targets"][:2]
    return [{"label": "Now", "text": now[0].upper() + now[1:], "tags": []},
            {"label": "AI model", "text": f"It says {ml['label']}. {fits}", "tags": []},
            {"label": "First step", "text": ". ".join(t["text"] for t in first) + ".", "tags": []}]


def _start_brief(patient: dict, key: tuple) -> None:
    def worker():
        try:
            text = llm_client.chat(build_brief_messages(patient), max_tokens=350, timeout=25)
            lines, why = parse_brief(text, patient)
            if lines:
                _brief_cache[key] = {"lines": lines, "at": datetime.now(timezone.utc).isoformat(), "raw": text}
            else:
                print(f"[llm] brief rejected ({why})")
        except llm_client.LLMError as e:
            print(f"[llm] brief failed: {e}")
            _last_failure[0], _last_failure[1] = time.time(), str(e)[:120]
            with _cache_lock:
                _brief_tries[key] -= 1  # no reply at all (e.g. rate limit): try again after the 60 s pause
        finally:
            with _cache_lock:
                _brief_inflight.discard(key)

    with _cache_lock:
        if key in _brief_inflight or key in _brief_cache:
            return
        _brief_inflight.add(key)
        _brief_tries[key] = _brief_tries.get(key, 0) + 1
    threading.Thread(target=worker, daemon=True).start()


def brief_view(patient: dict, view: dict, start: bool) -> dict:
    """Never waits for the LLM. "source" is "llm:<model>" or "template"; "pending" = worth polling again."""
    key = _summary_key(patient)
    hit = _brief_cache.get(key)
    if hit:
        return {"lines": hit["lines"], "source": f"llm:{llm_client.model_name()}", "writtenAt": hit["at"], "pending": False}
    usable = start and llm_client.is_configured()
    if usable and _brief_tries.get(key, 0) < BRIEF_MAX_TRIES and time.time() - _last_failure[0] >= 60:
        _start_brief(patient, key)
    pending = usable and (key in _brief_inflight or _brief_tries.get(key, 0) < BRIEF_MAX_TRIES)
    return {"lines": brief_template(patient, view), "source": "template", "writtenAt": None, "pending": pending}
