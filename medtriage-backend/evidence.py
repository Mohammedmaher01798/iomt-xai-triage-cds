"""
Verified evidence store (Batch 3).

Loads ../config/evidence_store.json and checks that every numeric range in it equals the
single source of truth ../config/thresholds.json (paper Table 2). A mismatch stops the
backend at import time, so the UI can never show a citation for a bound that differs from
the bound the system actually uses.

Every citation the report, the deterministic router handlers and the LLM prompt use comes
from here (no hardcoded reference strings elsewhere).
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import thresholds

STORE_PATH = Path(os.getenv("EVIDENCE_STORE_PATH", Path(__file__).resolve().parent.parent / "config" / "evidence_store.json"))

with open(STORE_PATH, encoding="utf-8") as _f:
    STORE: dict = json.load(_f)

SOURCES: Dict[str, dict] = STORE["sources"]
VITALS: Dict[str, dict] = STORE["vitals"]


def _check_consistency() -> List[str]:
    problems = []
    for name, cfg in thresholds.VITALS.items():
        ev = VITALS.get(name)
        if ev is None:
            problems.append(f"{name}: missing in evidence store")
            continue
        for key in ("normal", "critical_low", "critical_high"):
            if cfg.get(key) != ev["ranges"].get(key):
                problems.append(f"{name}.{key}: thresholds.json={cfg.get(key)} evidence_store={ev['ranges'].get(key)}")
        for e in ev["evidence"]:
            if e["source"] is not None and e["source"] not in SOURCES:
                problems.append(f"{name}: unknown source id {e['source']}")
    return problems


CONSISTENCY_PROBLEMS = _check_consistency()
if CONSISTENCY_PROBLEMS:
    raise RuntimeError("evidence_store.json does not match thresholds.json: " + "; ".join(CONSISTENCY_PROBLEMS))


def tag(source_id: str) -> str:
    """Bracketed citation tag, e.g. '[ESH 2023]'."""
    return f"[{SOURCES[source_id]['short']}]"


ALLOWED_TAGS = {tag(s) for s in SOURCES}


def bound_key(tier: str, direction: str) -> List[str]:
    """Evidence 'bound' keys that justify a (tier, direction) classification of a vital."""
    if tier == "critical":
        return [f"critical_{direction}"]
    if tier == "warning":
        return ["normal", "normal.max" if direction == "high" else "normal.min"]
    return ["normal", "normal.min", "normal.max"]


def entries(vital: str, bounds: Optional[Iterable[str]] = None) -> List[dict]:
    """Evidence entries of a vital (optionally only for some bounds), with their source attached."""
    want = set(bounds) if bounds is not None else None
    out = []
    for e in VITALS[vital]["evidence"]:
        if want is not None and e["bound"] not in want:
            continue
        src = SOURCES.get(e["source"]) if e["source"] else None
        out.append({
            "vital": vital, "bound": e["bound"], "match": e["match"], "statement": e["statement"],
            "sourceId": e["source"], "tag": tag(e["source"]) if e["source"] else "[Study-defined, Table 2]",
            "citation": src["citation"] if src else "Study-defined bound (paper Table 2); no external guideline states this exact value.",
            "url": src["url"] if src else None, "doi": src["doi"] if src else None,
        })
    return out


def for_classification(vital: str, x: float) -> List[dict]:
    t, d = thresholds.classify(vital, x)
    return entries(vital, bound_key(t, d))


def source_ids(items: Iterable[dict]) -> List[str]:
    seen: List[str] = []
    for e in items:
        if e["sourceId"] and e["sourceId"] not in seen:
            seen.append(e["sourceId"])
    return seen


def references(ids: Iterable[str]) -> List[dict]:
    return [{"id": i, "tag": tag(i), **SOURCES[i]} for i in ids]


# Common short forms the LLM may use for a source that IS in the store -> canonical tag
ALIASES = {"aha 2017": "AHA2017", "acc/aha 2017": "AHA2017", "aha/acc 2017": "AHA2017", "news2": "NEWS2",
           "rcp 2017": "NEWS2", "news2 / rcp 2017": "NEWS2", "esh 2023": "ESH2023", "who 2021": "WHO2021HTN",
           "ssc 2021": "SSC2021", "bts 2017": "BTS2017", "aha 2020": "AHA2020ACLS"}

_TAG_RE = re.compile(r"\[([^\[\]\n]{2,60})\]")
_ANON_REF_RE = re.compile(r"\s*\[anon-[0-9a-f]{6,}\]")
STUDY_TAG = "[Study-defined, Table 2]"  # study-defined bounds (paper Table 2), not an external source
_NESTED_RE = re.compile(r"\[([^\[\]\n]{1,60}?)[\s,;]*(\[[^\[\]\n]{2,60}\])\s*\]")


def verify_citations(text: str) -> Tuple[str, List[str]]:
    """Only verified evidence-store tags may appear in square brackets.
    * verified tag(s), or an alias of one         -> kept (aliases rewritten to the canonical tag)
    * an unverified REFERENCE (year / guideline)  -> '[citation removed: not in verified store]'
    * any other bracketed text, e.g. a label such as '[Trigger: Systolic Hypotension]'
                                                  -> brackets stripped, shown as plain text, so it cannot
                                                     look like a citation
    Markdown links '[text](url)' are left alone. Returns (clean text, removed references)."""
    removed: List[str] = []

    def sub(m: re.Match) -> str:
        whole = m.group(0)
        inner = m.group(1)
        # 'Study-defined, Table 2' is one tag that itself contains a comma: protect it before splitting
        protected = re.sub(r"Study-defined,\s*Table 2", "Study-defined\x00 Table 2", inner)
        parts = [f"[{x.strip()}]".replace("\x00", ",")
                 for x in re.split(r"[;,]| & ", protected) if x.strip()]
        canon = [tag(ALIASES[p[1:-1].lower()]) if p[1:-1].lower() in ALIASES else p for p in parts]
        ok = ALLOWED_TAGS | {STUDY_TAG}
        if parts and canon != parts and all(x in ok for x in canon):
            return "[" + "; ".join(c[1:-1] for c in canon) + "]"  # alias of a verified source -> canonical tag
        if whole == STUDY_TAG or (parts and all(x in ok for x in parts)):
            return whole  # one verified tag, or several verified tags in one bracket
        if m.string[m.end():m.end() + 1] == "(":
            return whole  # markdown link
        # something that looks like a reference but is not in the store: remove it
        if re.search(r"(19|20)\d\d|AHA|ACC|ESH|ESC|NEWS|WHO|BTS|SSC|RCP|guideline", inner, re.I):
            removed.append(whole)
            return "[citation removed: not in verified store]"
        return inner.strip()  # not a source at all: plain text, no brackets

    # the LLM sometimes "cites" the anonymized patient id: that is not a source, drop it entirely
    text = _ANON_REF_RE.sub("", text)
    # flatten nested brackets first, e.g. '[Trigger: Low MAP, [SSC 2021]]' -> '[Trigger: Low MAP] [SSC 2021]'
    for _ in range(5):
        flat = _NESTED_RE.sub(lambda m: f"[{m.group(1).strip()}] {m.group(2)}", text)
        if flat == text:
            break
        text = flat
    return _TAG_RE.sub(sub, text), removed


def summary() -> dict:
    return {
        "version": STORE["version"],
        "thresholdsVersion": STORE["thresholds_version"],
        "consistentWithThresholds": not CONSISTENCY_PROBLEMS,
        "sources": references(SOURCES.keys()),
        "vitals": {k: {"label": v["label"], "unit": v["unit"], "definition": v["definition"],
                       "ranges": v["ranges"], "evidence": entries(k)} for k, v in VITALS.items()},
    }
