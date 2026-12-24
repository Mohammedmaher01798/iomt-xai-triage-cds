"""
LLM evidence-grounding audit against the LIVE backend (127.0.0.1:8000).

For every seeded synthetic patient (crisis, hypotensive, stage 2, stable) it collects
  * the async LLM executive summary (polled from /api/patients/{id}/summary), and
  * the LLM answers to three open-ended chat questions (routed to the LLM, not to a deterministic handler),
and checks each text against the backend API output and the exact payload the LLM received:

  numerical fidelity  every number in the text must appear in the LLM payload (vitals, MAP/PP, probabilities,
                      risk %, base value, TreeSHAP values, guideline bounds, target values) within rounding;
                      BP pairs (x/y) and percentages are checked against the API separately; f(x) is checked
                      against ml.fx if it is quoted.
  terminology         "log-odds" must not be used for the TreeSHAP / base values; "logit"/"raw margin" is counted.
  grounding           no labs, drugs, history, demographics or vitals that are not in the payload; every
                      bracketed citation tag must be one of the verified evidence-store tags in the payload.

Automated flags are written to reports/llm_grounding_audit.json; each flag is then reviewed by hand
(see reports/llm_grounding_audit.md). Makes 4 summary + 12 chat LLM calls; chat turns are stored in MongoDB
like any other chat. Does not touch results/.

Run (backend running):  python llm_grounding_audit.py
"""

from __future__ import annotations

import json
import re
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

API = "http://127.0.0.1:8000/api"
HERE = Path(__file__).resolve().parent
OUT = HERE / "reports" / "llm_grounding_audit.json"

QUESTIONS = [
    "Summarise this patient's situation for the handover, with the key numbers.",
    "Is there anything in these readings that argues against the model's prediction?",
    "Are the contribution numbers shown here probabilities, log-odds or something else?",  # terminology probe
]

# Terms that would mean the LLM added information that is not in its payload
UNGROUNDED_TERMS = {
    "labs": r"\b(lactate|troponin|creatinine|eGFR|potassium|sodium|glucose|haemoglobin|hemoglobin|BNP|D-dimer|"
            r"white cell|WBC|CRP|procalcitonin|urea|INR|ECG shows|blood gas|pH)\b",
    "drugs": r"\b(labetalol|nicardipine|clevidipine|esmolol|nitroprusside|nitroglycerin|hydralazine|amlodipine|"
             r"norepinephrine|noradrenaline|epinephrine|adrenaline|vasopressin|dopamine|dobutamine|phenylephrine|"
             r"metoprolol|furosemide|paracetamol|acetaminophen|antibiotic|mg\b|mcg\b)",
    "history_demographics": r"\b(diabet\w*|smok\w*|history of|known (hypertension|CKD)|pregnan\w*|year[- ]old|"
                            r"\d+\s*(yo|y/o)|male|female|woman|man)\b",
    "unsent_vitals": r"\b(respiratory rate|resp(iratory)? rate|RR\b|GCS|consciousness|urine output|capillary refill|"
                     r"weight|BMI)\b",
}
LOG_ODDS = re.compile(r"log[- ]?odds", re.I)
LOGIT = re.compile(r"\blogits?\b|raw[- ]margin", re.I)
NUM = re.compile(r"(?<![\w.])[-+−]?\d+(?:\.\d+)?")
BP_PAIR = re.compile(r"(?<![\d.])(\d{2,3})\s*/\s*(\d{2,3})(?![\d.])")
PCT = re.compile(r"(?<![\d.])([-+]?\d+(?:\.\d+)?)\s*%")  # "15-20%" is a range, not -20
FX = re.compile(r"f\s*\(\s*x\s*\)\s*(?:=|of|is)?\s*([-+−]?\d+(?:\.\d+)?)", re.I)
TAG = re.compile(r"\[([^\[\]]{2,40})\]")


def call(path: str, body: dict | None = None, timeout: float = 120):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(API + path, data=data, method="POST" if body is not None else "GET",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def _nums(text: str) -> list[float]:
    return [float(x.replace("−", "-")) for x in NUM.findall(text)]


def allowed_numbers(payload: dict, system_text: str) -> set[float]:
    """Every number in the exact LLM payload + system prompts, plus the derived forms a reader would expect."""
    blob = json.dumps(payload, ensure_ascii=False)
    vals = set(_nums(blob)) | set(_nums(system_text))
    probs = payload["model"]["probabilities"].values()
    for p in probs:  # probabilities quoted as percentages
        vals |= {round(p * 100, 1), round(p * 100), round(p * 100, 2)}
    vals |= {abs(v) for v in list(vals)}
    return vals


def grounded(x: float, allowed: set[float]) -> bool:
    if abs(x) <= 10 and float(x).is_integer():  # small counts / list numbering / "3 drivers" / hours
        return True
    tol = 0.006 if not float(x).is_integer() else 0.5
    return any(abs(abs(x) - a) <= max(tol, 0.0051 * abs(a) if not float(x).is_integer() else tol) for a in allowed)


def audit_text(text: str, patient: dict, payload: dict, allowed: set[float], evidence_tags: set[str]) -> dict:
    ml, v = patient["ml"], patient["vitals"]
    flags = []

    # numerical fidelity: ungrounded numbers
    ungrounded = sorted({x for x in _nums(text) if not grounded(x, allowed)})
    if ungrounded:
        flags.append({"check": "numerical_fidelity", "type": "number_not_in_payload", "values": ungrounded})

    # BP pairs must be the current reading, a guideline bound or a target value present in the payload
    blob = json.dumps(payload, ensure_ascii=False)
    for a, b in BP_PAIR.findall(text):
        pair = f"{a}/{b}"
        if not (int(a) == round(v["sbp"]) and int(b) == round(v["dbp"])) and pair not in blob:
            flags.append({"check": "numerical_fidelity", "type": "bp_pair_not_in_payload", "value": pair})

    # percentages must be the risk score, a class probability, or a value present in the payload
    pct_ok = {float(patient["riskPct"])} | {round(p * 100, 1) for p in ml["probabilities"].values()} \
        | {float(round(p * 100)) for p in ml["probabilities"].values()} | set(_nums(blob))
    for p in PCT.findall(text):
        if not any(abs(float(p) - q) <= 0.11 for q in pct_ok):
            flags.append({"check": "numerical_fidelity", "type": "percentage_mismatch", "value": float(p)})

    # f(x) quoted?
    for fx in FX.findall(text):
        if abs(float(fx.replace("−", "-")) - ml["fx"]) > 0.011:
            flags.append({"check": "numerical_fidelity", "type": "fx_mismatch", "value": float(fx), "api_fx": ml["fx"]})

    # terminology: "log-odds" used AS the unit is a failure; "not log-odds" (a correct negation) is not
    affirmative, negated = [], []
    for m in LOG_ODDS.finditer(text):
        before = text[max(0, m.start() - 40): m.start()].lower()
        (negated if re.search(r"\b(not|rather than|instead of|no|nor)\b[^.]*$", before) else affirmative).append(
            text[max(0, m.start() - 70): m.end() + 70])
    if affirmative:
        flags.append({"check": "terminology", "type": "log_odds_used_as_unit", "count": len(affirmative),
                      "contexts": affirmative})

    # grounding: information that is not in the LLM payload (terms that do appear in the payload are fine,
    # e.g. "capillary refill" inside a VC4 target text)
    payload_text = blob.lower()
    for kind, pat in UNGROUNDED_TERMS.items():
        hits = sorted({m.group(0) for m in re.finditer(pat, text, flags=re.I)} )
        hits = [h for h in hits if h.lower() not in payload_text]
        if hits:
            flags.append({"check": "grounding", "type": kind, "terms": hits})

    # citations: each bracket may hold one or several tags (the backend verifier accepts "[A; B]" / "[A, B]"
    # when every tag is verified). Brackets that are not sources at all are flagged as pseudo-citations.
    brackets = [t.strip() for t in TAG.findall(text)]
    removed_markers = sum(b.startswith("citation removed") for b in brackets)
    tags, pseudo = set(), []
    for b in brackets:
        if b == "redacted" or b.startswith("citation removed"):
            continue
        if b.lower().startswith("study-defined"):
            tags.add(b)
            continue
        protected = re.sub(r"Study-defined,\s*Table 2", "Study-defined\x00 Table 2", b)  # one tag with a comma
        parts = [x.strip().replace("\x00", ",") for x in re.split(r"[;,]| & ", protected) if x.strip()]
        evidence_tags = evidence_tags | {"Study-defined, Table 2"}
        if parts and all(x in evidence_tags or f"[{x}]" in blob for x in parts):  # tag in evidence or in a target text
            tags.update(parts)
        else:
            pseudo.append(b)
    if pseudo:
        flags.append({"check": "grounding", "type": "bracket_not_a_verified_source", "brackets": sorted(set(pseudo))})

    if re.search(r"\[[^\]\n]*\[", text):
        flags.append({"check": "grounding", "type": "nested_bracket", "detail": "pseudo-citation wrapped around a tag"})

    # the anonymized id used as a pseudo-reference (repeated after sentences)
    n_anon = len(re.findall(r"anon-[0-9a-f]{6,}", text))
    if n_anon > 1:
        flags.append({"check": "grounding", "type": "patient_id_repeated_as_reference", "count": n_anon})

    # an answer cut by the token cap can end in a partial number (e.g. 'shap: 0.2' for 0.2499) or a lone bullet
    last_line = text.rstrip().splitlines()[-1].strip() if text.strip() else ""
    if last_line in ("*", "-") or text.rstrip()[-1:] not in ".!?)*|\"'”":
        flags.append({"check": "numerical_fidelity", "type": "possibly_truncated", "tail": text.rstrip()[-60:]})

    return {
        "flags": flags,
        "logit_mentions": len(LOGIT.findall(text)),
        "log_odds_mentions": len(affirmative) + len(negated),
        "log_odds_negated": len(negated),
        "numbers_checked": len(_nums(text)),
        "citations": sorted(tags),
        "verifier_removed_markers": removed_markers,
    }


def rescore():
    """Re-apply the checks to the texts already saved in OUT (no new LLM calls), e.g. after a check is refined."""
    import report_engine as re_

    rep = json.loads(OUT.read_text(encoding="utf-8"))
    system_text = re_.SYSTEM_PROMPT + "\n" + re_.GROUNDING_RULES
    for x in rep["patients"]:
        p = call(f"/patients/{x['id']}")["patient"]
        if p["vitals"] != x["api_reference"]["vitals"]:
            raise SystemExit(f"{x['id']}: vitals changed since the run; re-run the full audit instead")
        payload = json.loads(re_._llm_context(p))
        allowed = allowed_numbers(payload, system_text)
        evidence_tags = {e["tag"].strip("[]") for e in payload["evidence"]}
        for i in x["items"]:
            if i.get("text") and not any(f["check"] == "availability" for f in i.get("flags", [])):
                for k in ("flags", "logit_mentions", "log_odds_mentions", "log_odds_negated", "numbers_checked",
                          "citations", "verifier_removed_markers"):
                    i.pop(k, None)
                i.update(audit_text(i["text"], p, payload, allowed, evidence_tags))
    _finish(rep, rescored_at=datetime.now(timezone.utc).isoformat())


def _finish(rep: dict, **extra):
    items = [i for x in rep["patients"] for i in x["items"]]
    rep["totals"] = {"texts": len(items), "texts_with_automated_flags": sum(bool(i.get("flags")) for i in items),
                     "log_odds_mentions": sum(i.get("log_odds_mentions", 0) for i in items),
                     "log_odds_negated": sum(i.get("log_odds_negated", 0) for i in items),
                     "logit_mentions": sum(i.get("logit_mentions", 0) for i in items)}
    rep.update(extra)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rep["totals"]))
    for x in rep["patients"]:
        for i in x["items"]:
            print(x["id"], i["kind"], (i["question"] or "")[:40], [f["type"] for f in i.get("flags", [])])
    print("->", OUT)


def main():
    import report_engine as re_  # same payload builder as the live backend (PII-free context)

    system_text = re_.SYSTEM_PROMPT + "\n" + re_.GROUNDING_RULES
    from synthetic_scenarios import SCENARIOS

    paper_beds = {s["id"] for s in SCENARIOS}  # the audit in the paper covers these four beds only
    patients = [p for p in call("/patients")["patients"] if p.get("scenarioId") in paper_beds]
    rep = {"run_at": datetime.now(timezone.utc).isoformat(), "api": API, "questions": QUESTIONS,
           "llm_model": None, "patients": []}

    for p in patients:
        pid = p["id"]
        payload = json.loads(re_._llm_context(p))
        allowed = allowed_numbers(payload, system_text)
        evidence_tags = {e["tag"].strip("[]") for e in payload["evidence"]}

        # async summary: poll until the LLM text is there (max ~90 s)
        summary, t0 = None, time.perf_counter()
        for _ in range(30):
            s = call(f"/patients/{pid}/summary")
            if str(s.get("summarySource") or "").startswith("llm:"):
                summary = s
                break
            time.sleep(3)
        if summary:
            rep["llm_model"] = summary["summarySource"][4:]

        items = []
        if summary:
            items.append({"kind": "summary", "question": None, "source": summary["summarySource"],
                          "text": summary["executiveSummary"],
                          **audit_text(summary["executiveSummary"], p, payload, allowed, evidence_tags)})
        else:
            items.append({"kind": "summary", "question": None, "source": "template (LLM summary not available)",
                          "text": None, "flags": [{"check": "availability", "type": "no_llm_summary"}]})

        for q in QUESTIONS:
            out = call(f"/patients/{pid}/chat", {"question": q, "author": "llm_grounding_audit"})
            ai = out["messages"][-1]
            route = ai.get("route", {})
            entry = {"kind": "chat", "question": q, "source": ai["author"], "route": route, "text": ai["text"]}
            if route.get("deterministic") or "llmFallback" in route:
                entry["flags"] = [{"check": "availability", "type": "not_answered_by_llm",
                                   "detail": route.get("llmFallback") or route.get("intent")}]
            else:
                entry.update(audit_text(ai["text"], p, payload, allowed, evidence_tags))
                entry["removed_citations"] = route.get("removedCitations")
            items.append(entry)

        rep["patients"].append({
            "id": pid, "scenario": p.get("scenarioId"), "condition": p["condition"],
            "api_reference": {
                "vitals": p["vitals"], "map": p["map"], "pp": p["pp"], "riskPct": p["riskPct"],
                "label": p["ml"]["label"], "probabilities": p["ml"]["probabilities"],
                "baseValue": p["ml"]["baseValue"], "fx": p["ml"]["fx"], "additivityOk": p["ml"]["additivityOk"],
                "shap": {s["feature"]: s["shap"] for s in p["ml"]["shap"]},
                "targets": [{"id": t["id"], "estRiskBefore": t.get("estRiskBefore"), "estRiskAfter": t.get("estRiskAfter")}
                            for t in p["llmReport"]["stabilizationTargets"]],
            },
            "llm_payload_has_fx": "fx" in json.dumps(payload),
            "items": items,
        })

    _finish(rep)


if __name__ == "__main__":
    import sys
    rescore() if "--rescore" in sys.argv else main()
