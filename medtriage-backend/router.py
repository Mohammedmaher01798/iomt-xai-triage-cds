"""
Hybrid semantic query router (Batch 3), following the hybrid routing idea of Samimi et al. (2025).

A clinician question is embedded with the sentence-transformers model all-MiniLM-L6-v2 and
compared (cosine similarity) with exemplar utterances of the SUPPORTED analytical intents.

  * max similarity >= ROUTER_THRESHOLD  -> deterministic backend handler (report_engine),
    answered from the XGBoost output, TreeSHAP values, Table 2 thresholds and the evidence store.
  * otherwise                           -> open-ended clinical follow-up, sent to the grounded LLM.

If sentence-transformers or the model weights are not available, the router degrades to a
keyword matcher and reports method="keyword-fallback" so the switch is visible.
"""

from __future__ import annotations

import os
import re
import threading
import time
from typing import Dict, List, Optional

MODEL_NAME = os.getenv("ROUTER_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
THRESHOLD = float(os.getenv("ROUTER_THRESHOLD", "0.55"))

# Supported analytical intents -> exemplar utterances (the deterministic handlers' scope).
INTENTS: Dict[str, List[str]] = {
    "feature_importance": [
        "Which features drive this prediction?",
        "Why did the model predict this class?",
        "Explain the TreeSHAP values for this patient",
        "What are the top SHAP contributors?",
        "Which vital sign contributes most to the risk score?",
        "Show me the feature importance",
        "What is pushing the model toward critical?",
        "How much does heart rate contribute to the prediction?",
        "Break down the SHAP attribution per feature",
        "Why is the risk high?",
        "Explain the SHAP plot",
        "What caused this risk score?",
    ],
    "range_alignment": [
        "How well do the AI-observed ranges align with the guidelines?",
        "Compare the AI IQR with the guideline range",
        "What is the range alignment omega?",
        "Does the model's learned range agree with AHA thresholds?",
        "Show the interquartile range the model observed versus the clinical range",
        "Is the AI range consistent with the guideline interval?",
        "What is the Omega score for blood pressure?",
        "Do the learned ranges overlap the clinical ranges?",
    ],
    "threshold_check": [
        "Is the blood pressure above the critical threshold?",
        "Which vitals are outside the normal range?",
        "Check the vitals against the guideline thresholds",
        "Is the heart rate critical?",
        "What is the normal range for SpO2?",
        "Is the temperature within normal limits?",
        "What are the critical bounds for MAP?",
        "Does this reading cross a NEWS2 threshold?",
        "Which thresholds are violated?",
        "Which vitals are abnormal?",
        "What is the normal range for heart rate?",
        "Are any readings out of range?",
    ],
    "risk_probability": [
        "What is the probability of critical?",
        "How confident is the model?",
        "What are the class probabilities?",
        "How is the risk score calculated?",
        "What is the predicted risk percentage?",
    ],
}

# Keyword fallback (only used when the embedding model cannot be loaded).
_KEYWORDS = {
    "feature_importance": ("shap", "driver", "feature", "contribut", "why", "explain", "importance"),
    "range_alignment": ("omega", "Ω", "iqr", "alignment", "align", "ai range"),
    "threshold_check": ("threshold", "normal range", "critical bound", "outside", "within", "above", "below", "limit"),
    "risk_probability": ("probab", "confiden", "risk score", "how sure", "chance"),
}

_state = {"model": None, "matrix": None, "labels": None, "error": None, "load_s": None, "loading": False}
_lock = threading.Lock()


def _load() -> None:
    t0 = time.perf_counter()
    try:
        from sentence_transformers import SentenceTransformer

        try:  # cached weights first (no Hub round-trip on every restart), then download once
            model = SentenceTransformer(MODEL_NAME, device="cpu", local_files_only=True)
        except Exception:
            model = SentenceTransformer(MODEL_NAME, device="cpu")
        labels, texts = [], []
        for intent, examples in INTENTS.items():
            for ex in examples:
                labels.append(intent)
                texts.append(ex)
        matrix = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        with _lock:
            _state.update(model=model, matrix=matrix, labels=labels, error=None)
    except Exception as e:  # missing package, no network for the first download, ...
        with _lock:
            _state["error"] = f"{type(e).__name__}: {e}"
        print(f"[router] embedding model unavailable, keyword fallback active ({_state['error']})")
    finally:
        with _lock:
            _state["load_s"] = round(time.perf_counter() - t0, 2)
            _state["loading"] = False


def warmup(background: bool = True) -> None:
    with _lock:
        if _state["model"] is not None or _state["loading"]:
            return
        _state["loading"] = True
    if background:
        threading.Thread(target=_load, daemon=True).start()
    else:
        _load()


def ready() -> bool:
    return _state["model"] is not None


def _keyword(q: str) -> dict:
    ql = q.lower()
    for intent, kws in _KEYWORDS.items():
        if any(k in ql for k in kws):
            return {"intent": intent, "similarity": None, "method": "keyword-fallback", "deterministic": True}
    return {"intent": "open_ended", "similarity": None, "method": "keyword-fallback", "deterministic": False}


def route(question: str) -> dict:
    """Return {intent, similarity, method, deterministic, scores, latency_ms}."""
    t0 = time.perf_counter()
    if _state["model"] is None and not _state["loading"] and _state["error"] is None:
        warmup(background=False)
    if _state["model"] is None:
        out = _keyword(question)
        out["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        out["error"] = _state["error"] or ("embedding model still loading" if _state["loading"] else None)
        return out

    vec = _state["model"].encode([question], normalize_embeddings=True, convert_to_numpy=True)[0]
    sims = _state["matrix"] @ vec
    best: Dict[str, float] = {}
    for label, s in zip(_state["labels"], sims):
        best[label] = max(best.get(label, -1.0), float(s))
    intent, sim = max(best.items(), key=lambda kv: kv[1])
    deterministic = sim >= THRESHOLD
    return {
        "intent": intent if deterministic else "open_ended",
        "nearestIntent": intent,
        "similarity": round(sim, 4),
        "threshold": THRESHOLD,
        "method": "semantic",
        "deterministic": deterministic,
        "scores": {k: round(v, 4) for k, v in sorted(best.items(), key=lambda kv: -kv[1])},
        "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
    }


def status() -> dict:
    return {
        "model": MODEL_NAME, "threshold": THRESHOLD, "ready": ready(), "loading": _state["loading"],
        "error": _state["error"], "load_s": _state["load_s"],
        "intents": {k: len(v) for k, v in INTENTS.items()},
    }


VITAL_ALIASES = {
    "SBP": ("systolic", "sbp"), "DBP": ("diastolic", "dbp"),
    "BP": ("blood pressure", "bp"),
    "MAP": ("map", "mean arterial"), "PP": ("pulse pressure", "pp"),
    "HR": ("heart rate", "hr", "pulse rate", "tachycardi", "bradycardi"),
    "SpO2": ("spo2", "oxygen", "saturation", "desaturat", "hypox"),
    "Temperature": ("temp", "fever", "pyrexi", "hypotherm", "hypertherm"),
}


def mentioned_vitals(question: str) -> List[str]:
    q = question.lower()
    out: List[str] = []
    for v, aliases in VITAL_ALIASES.items():
        if any(re.search(r"(?<![a-z0-9])" + re.escape(a), q) for a in aliases):
            out.extend(["SBP", "DBP"] if v == "BP" else [v])
    return list(dict.fromkeys(out))
