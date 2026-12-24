import secrets
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import List, Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator
from pymongo.errors import PyMongoError

from database import (
    DB_NAME,
    audit_col,
    chat_col,
    client,
    doctors_col,
    patients_col,
    seed_database,
    signoffs_col,
)
from ml_model import get_model
import passwords
import thresholds
from synthetic_scenarios import DEMO_BED_SCENARIOS, list_scenarios
import llm_client
from report_engine import build_patient, route_and_answer, screens_order, signoff_note_messages, vitals_key
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import evidence
import router
import sensor_feed

RESULTS_DIR = Path(__file__).with_name("results")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load (or train on first run) the XGBoost + TreeSHAP model from SHAP_for_ai_based.ipynb
    get_model()
    # Hybrid router: load all-MiniLM-L6-v2 in the background (keyword fallback until ready)
    router.warmup(background=True)
    # MongoDB is optional for the ML endpoints: don't crash the API if it is not running
    try:
        seed_database()
    except Exception as exc:  # pragma: no cover
        print(f"[startup] MongoDB not available ({exc}). ML endpoints still work.")
    yield


app = FastAPI(
    title="MedTriage AI — MongoDB Backend",
    description="FastAPI + MongoDB persistence layer for MedTriage AI HCI Prototype",
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# -------------------- Pydantic Schemas --------------------
class LoginRequest(BaseModel):
    identifier: str  # email or staff_id
    password: str


class VitalsPayload(BaseModel):
    sbp: float = Field(..., ge=40, le=300)
    dbp: float = Field(..., ge=20, le=200)
    hr: float = Field(..., ge=20, le=250)
    spo2: float = Field(..., ge=50, le=100)
    temp: float = Field(..., ge=30, le=45)

    @model_validator(mode="after")
    def dbp_below_sbp(self):
        # Same physiological rule as the data pipeline (rows with SBP <= DBP are dropped).
        if self.dbp >= self.sbp:
            raise ValueError(f"DBP ({self.dbp:g}) must be lower than SBP ({self.sbp:g})")
        return self


VITAL_KEYS = ("sbp", "dbp", "hr", "spo2", "temp")
UNVERIFIED_ACTOR = "unidentified user"


class VitalsUpdatePayload(VitalsPayload):
    # Who changed the vitals (as claimed by the signed-in UI; not verified: the API has no session tokens)
    updatedBy: Optional[str] = None


class SignoffPayload(BaseModel):
    approved: bool = False
    doctorNote: str = ""
    checkedTargets: List[str] = []
    signedBy: str = UNVERIFIED_ACTOR  # sent by the UI from the signed-in account; not verified server-side
    logNote: bool = False  # true when the doctor submits a note: backend writes the audit chat entry


class TargetAnswerPayload(BaseModel):
    answer: Literal["agree", "not_suitable"]
    readingKey: str  # the reading the user was looking at
    by: str = UNVERIFIED_ACTOR


class DecisionPayload(BaseModel):
    decision: Literal["approved", "overridden"]
    reason: str = Field("", max_length=2000)  # required for an override
    readingKey: str
    by: str = UNVERIFIED_ACTOR


class ChatMessageItem(BaseModel):
    sender: str
    author: str
    text: str


class ChatBatchPayload(BaseModel):
    # Either ask a question (backend generates the answer) or store ready clinician messages
    question: Optional[str] = None
    author: str = UNVERIFIED_ACTOR
    messages: List[ChatMessageItem] = []


def ml_for_vitals(v: dict) -> dict:
    """Run the XGBoost model + TreeSHAP on a vitals dict {sbp, dbp, hr, spo2, temp}."""
    return get_model().predict_and_explain(
        sbp=float(v["sbp"]),
        dbp=float(v["dbp"]),
        hr=float(v["hr"]),
        spo2=float(v["spo2"]),
        temperature=float(v["temp"]),
    )


def _saved_chat(patient_id: str) -> list:
    return list(chat_col.find({"patient_id": patient_id}, {"_id": 0, "patient_id": 0}).sort("seq", 1))


def _signoff(patient_id: str) -> dict:
    return signoffs_col.find_one({"patient_id": patient_id}, {"_id": 0}) or {
        "patient_id": patient_id, "approved": False, "doctorNote": "", "checkedTargets": [],
    }


AUDIT_SHOWN = 20  # newest audit entries attached to each patient object


def _audit_trail(patient_id: str, limit: int = AUDIT_SHOWN) -> list:
    """Newest-first audit entries for one patient (the collection itself is append-only)."""
    return list(audit_col.find({"patient_id": patient_id}, {"_id": 0}).sort("at", -1).limit(limit))


def _audit(patient_id: str, action: str, actor: Optional[str], details: dict) -> dict:
    """Append one audit entry. Entries are only inserted, never updated or deleted by the API."""
    now = datetime.now(timezone.utc)
    entry = {
        "event_id": f"AUD-{now.strftime('%Y%m%d%H%M%S%f')}-{secrets.token_hex(2)}",
        "patient_id": patient_id,
        "at": now.isoformat(),
        "action": action,
        "actor": (actor or "").strip() or UNVERIFIED_ACTOR,
        "actorVerified": False,  # sign-in checks the password, but the API has no session tokens
        "details": details,
    }
    audit_col.insert_one(dict(entry))
    return entry


def _with_audit(patient: dict) -> dict:
    patient["auditTrail"] = _audit_trail(patient["id"])
    return patient


def load_built_patient(patient_id: str, llm_summary: str = "cache", brief: str = "off") -> dict:
    """Read the patient from MongoDB and build the full UI object (model + SHAP + report + audit trail)."""
    raw = patients_col.find_one({"id": patient_id}, {"_id": 0})
    if not raw:
        raise HTTPException(status_code=404, detail="Patient not found")
    return _with_audit(build_patient(raw, _signoff(patient_id), _saved_chat(patient_id), llm_summary=llm_summary, brief=brief))


def _store_chat(patient_id: str, messages: List[dict]) -> List[dict]:
    current = chat_col.count_documents({"patient_id": patient_id})
    now = datetime.now(timezone.utc).isoformat()
    docs = [
        {"patient_id": patient_id, "seq": current + i + 1, "sender": m["sender"], "author": m["author"], "text": m["text"], "created_at": now,
         **({"route": m["route"]} if m.get("route") else {})}
        for i, m in enumerate(messages)
    ]
    if docs:
        chat_col.insert_many(docs)
    return [{k: d[k] for k in ("seq", "sender", "author", "text", "created_at", "route") if k in d} for d in docs]


# -------------------- Endpoints --------------------
@app.get("/api/health")
def health_check():
    client.admin.command("ping")
    return {
        "status": "ok",
        "database": DB_NAME,
        "counts": {
            "doctors": doctors_col.count_documents({}),
            "patients": patients_col.count_documents({}),
            "signoffs": signoffs_col.count_documents({}),
            "chat_messages": chat_col.count_documents({}),
            "audit_entries": audit_col.count_documents({}),
        },
    }


# ---------- ML: XGBoost + TreeSHAP (from SHAP_for_ai_based.ipynb) ----------
@app.post("/api/predict")
def predict_vitals(vitals: VitalsPayload):
    """Predict Normal / Warning / Critical and explain it with TreeSHAP."""
    return ml_for_vitals(vitals.model_dump())


@app.get("/api/model/info")
def model_info():
    """Model metrics + global SHAP importance (mean |SHAP| for the Critical class)."""
    return get_model().info()


@app.get("/api/thresholds")
def get_thresholds():
    """The single source of truth for clinical thresholds (paper Table 2)."""
    return thresholds.as_dict()


@app.get("/api/scenarios")
def synthetic_scenarios():
    """Scripted SYNTHETIC scenarios for UI demo playback (never used for training/evaluation)."""
    return {"scenarios": list_scenarios(), "demoBeds": list_scenarios(DEMO_BED_SCENARIOS)}


@app.post("/api/auth/login")
def login_doctor(payload: LoginRequest):
    ident = payload.identifier.strip().lower()
    if not ident or not payload.password.strip():
        raise HTTPException(status_code=400, detail="Email/Staff ID and password are required.")

    try:
        doc = doctors_col.find_one({"$or": [{"email": ident}, {"staff_id": payload.identifier.strip().upper()}]}, {"_id": 0})
    except PyMongoError:
        raise HTTPException(status_code=503, detail="Sign-in is unavailable: the database cannot be reached.")

    stored = doc.pop("password_hash", None) if doc else passwords.DUMMY_HASH
    if doc and not stored:
        raise HTTPException(status_code=503, detail="Sign-in is not set up: run 'python passwords.py' in "
                                                    "medtriage-backend, then restart the backend.")
    # Same answer for an unknown account and a wrong password, so the reply does not reveal which IDs exist.
    if not passwords.verify_password(payload.password, stored) or not doc:
        raise HTTPException(status_code=401, detail="Invalid staff ID, email or password.")

    if passwords.is_legacy_hash(stored):  # older databases: replace the unsalted SHA-256 hash
        doctors_col.update_one({"staff_id": doc["staff_id"]}, {"$set": {"password_hash": passwords.hash_password(payload.password)}})
    return {"authenticated": True, "doctor": doc}


@app.get("/api/patients")
def list_patients(brief: bool = False):
    """Every patient fully computed in Python: XGBoost status/risk, TreeSHAP, report, targets.
    ?brief=true (v2 screens): starts the 3-line LLM summaries instead of the executive summaries, and orders
    the list by the guideline check. Without it the endpoint works as before (ordered by model risk)."""
    raws = list(patients_col.find({}, {"_id": 0}))
    signoffs = {s["patient_id"]: s for s in signoffs_col.find({}, {"_id": 0})}
    # LLM summaries are generated in the background (cached afterwards): the dashboard never waits on the LLM
    with ThreadPoolExecutor(max_workers=8) as pool:
        patients = list(pool.map(
            lambda r: _with_audit(build_patient(r, signoffs.get(r["id"]), _saved_chat(r["id"]),
                                                llm_summary="off" if brief else "cache",
                                                brief="cache" if brief else "off")), raws
        ))
    patients.sort(key=screens_order if brief else (lambda p: -p["riskPct"]))
    return {"patients": patients}


@app.get("/api/patients/{patient_id}")
def get_patient(patient_id: str, wait: bool = False):
    """Full patient object. By default it does not wait for the LLM (the summary is filled in the background
    and picked up by /summary polling); ?wait=true waits up to LLM_SUMMARY_WAIT_S for it."""
    return {"patient": load_built_patient(patient_id, llm_summary="sync" if wait else "cache")}


@app.get("/api/patients/{patient_id}/summary")
def get_patient_summary(patient_id: str):
    """Lightweight endpoint the UI polls while an LLM executive summary is still being generated.
    Never waits for the LLM. The vitals are returned so the UI only applies a summary that matches them."""
    p = load_built_patient(patient_id, llm_summary="cache")
    rep = p["llmReport"]
    return {
        "patient_id": patient_id,
        "vitals": p["vitals"],
        "llmEnabled": p.get("llmEnabled", False),
        "executiveSummary": rep["executiveSummary"],
        "summarySource": rep.get("summarySource"),
        "llmNote": rep.get("llmNote"),
        "pending": bool(p.get("llmEnabled")) and not str(rep.get("summarySource") or "").startswith("llm:"),
    }


@app.get("/api/patients/{patient_id}/brief")
def get_patient_brief(patient_id: str):
    """3-line summary of the v2 screens (polled while pending). Never waits for the LLM."""
    view = load_built_patient(patient_id, llm_summary="off", brief="cache")["v2"]
    return {"patient_id": patient_id, "readingKey": view["readingKey"], "brief": view["brief"]}


@app.get("/api/feed")
def feed_status():
    """Simulated sensor feed: status and time of the last reading of every bed (no real device)."""
    beds = patients_col.find({}, {"_id": 0, "id": 1, "scenario_id": 1, "vitals": 1})
    return {"source": sensor_feed.SOURCE,
            "beds": {b["id"]: {"sensor": sensor_feed.state(b), "readingKey": vitals_key(b["vitals"])} for b in beds}}


@app.get("/api/patients/{patient_id}/audit")
def get_patient_audit(patient_id: str, limit: int = 100):
    """Append-only audit trail of one patient (newest first)."""
    if not patients_col.find_one({"id": patient_id}, {"_id": 1}):
        raise HTTPException(status_code=404, detail="Patient not found")
    return {"patient_id": patient_id, "entries": _audit_trail(patient_id, max(1, min(limit, 1000))),
            "note": "Entries are appended only. Actors are as reported by the UI and are not verified by the API (no session tokens)."}


@app.get("/api/evidence")
def evidence_store():
    """The pre-verified evidence store (definitions, Table 2 ranges, citations), checked against thresholds.json."""
    return evidence.summary()


@app.get("/api/router/status")
def router_status():
    return router.status()


class RouteQuery(BaseModel):
    question: str


@app.post("/api/router/route")
def router_route(q: RouteQuery):
    """Debug: which path a question would take (no LLM call, nothing stored)."""
    return router.route(q.question)


def _read_result(name: str):
    path = RESULTS_DIR / name
    if not path.exists():
        return None, None
    return json.loads(path.read_text(encoding="utf-8")), datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()


@app.get("/api/evaluation")
def evaluation_results():
    """Read-only view of the frozen Batch 2 results (results/*.json). Nothing is recomputed here;
    bulky per-record arrays are dropped from the response."""
    t1, t1_m = _read_result("tier1_metrics.json")
    fa, fa_m = _read_result("faithfulness.json")
    t2, t2_m = _read_result("tier2_latency.json")
    if fa:
        for r in fa.get("results", []):
            r.pop("per_record", None)
    if t1:
        for m in (t1.get("cross_validation") or {}).values():
            m.pop("folds", None)
    if t2 and t2.get("llm"):
        t2["llm"].pop("calls", None)
    return {
        "source": "medtriage-backend/results/ (frozen Batch 2 outputs, read-only)",
        "files": {"tier1_metrics.json": t1_m, "faithfulness.json": fa_m, "tier2_latency.json": t2_m},
        "tier1": t1, "faithfulness": fa, "tier2": t2,
    }


@app.get("/api/llm/status")
def llm_status():
    """Checks the LLM connection configured in .env (makes one tiny request)."""
    return llm_client.status()


def _vitals_of(doc: dict) -> dict:
    return {k: doc[k] for k in VITAL_KEYS if k in doc}


@app.put("/api/patients/{patient_id}/vitals")
def update_patient_vitals(patient_id: str, vitals: VitalsUpdatePayload):
    p = patients_col.find_one({"id": patient_id}, {"_id": 0, "vitals": 1})
    if not p:
        raise HTTPException(status_code=404, detail="Patient not found")
    new_v = vitals.model_dump(include=set(VITAL_KEYS))  # updatedBy is audit metadata, not a vital
    patients_col.update_one({"id": patient_id}, {"$set": {"vitals": new_v, "updated_at": datetime.now(timezone.utc).isoformat()}})
    built = load_built_patient(patient_id)
    _audit(patient_id, "vitals_updated", vitals.updatedBy,
           {"from": _vitals_of(p.get("vitals") or {}), "to": new_v,
            "modelLabel": built["ml"]["label"], "modelRiskPct": built["riskPct"]})
    return {"updated": True, "patient_id": patient_id, "patient": _with_audit(built)}


@app.post("/api/patients/{patient_id}/reset")
def reset_patient_vitals(patient_id: str, resetBy: Optional[str] = None):
    p = patients_col.find_one({"id": patient_id}, {"_id": 0})
    if not p:
        raise HTTPException(status_code=404, detail="Patient not found")
    default_v = p.get("default_vitals", p["vitals"])
    patients_col.update_one(
        {"id": patient_id},
        {"$set": {"vitals": default_v, "updated_at": datetime.now(timezone.utc).isoformat()}},
    )
    built = load_built_patient(patient_id)
    _audit(patient_id, "vitals_reset", resetBy,
           {"from": _vitals_of(p.get("vitals") or {}), "to": _vitals_of(default_v),
            "modelLabel": built["ml"]["label"], "modelRiskPct": built["riskPct"]})
    return {"reset": True, "patient_id": patient_id, "patient": _with_audit(built)}


@app.put("/api/patients/{patient_id}/signoff")
def save_signoff(patient_id: str, payload: SignoffPayload):
    """Saves the CURRENT sign-off state (one document per patient, used to render the report) and APPENDS an
    audit entry with what was signed, by whom (as reported by the UI) and the model output at that moment."""
    p = patients_col.find_one({"id": patient_id}, {"_id": 1})
    if not p:
        raise HTTPException(status_code=404, detail="Patient not found")
    signed_by = payload.signedBy.strip() or UNVERIFIED_ACTOR
    previous = signoffs_col.find_one({"patient_id": patient_id}, {"_id": 0}) or {}
    if payload.approved and not previous.get("approved"):
        # same lock as the v2 report: no new approval before every target has an answer
        _require_all_answered(load_built_patient(patient_id, llm_summary="off")["v2"])
    now = datetime.now(timezone.utc).isoformat()
    doc = {
        "patient_id": patient_id,
        "approved": payload.approved,
        "doctorNote": payload.doctorNote,
        "checkedTargets": payload.checkedTargets,
        "signedBy": signed_by,
        "updated_at": now,
    }
    if payload.approved and not previous.get("approved"):
        doc["decision"] = "approved"
    signoffs_col.update_one({"patient_id": patient_id}, {"$set": doc}, upsert=True)

    built = load_built_patient(patient_id)
    targets = {t["id"]: t for t in built["llmReport"]["stabilizationTargets"]}
    note = payload.doctorNote.strip()
    if payload.approved and not previous.get("approved"):
        action = "report_approved"
    elif payload.logNote and note:
        action = "note_added"
    elif sorted(payload.checkedTargets) != sorted(previous.get("checkedTargets") or []):
        action = "targets_checked"
    else:
        action = "signoff_saved"
    entry = _audit(patient_id, action, signed_by, {
        "approved": payload.approved,
        "previouslyApproved": bool(previous.get("approved")),
        "note": note,
        "checkedTargets": [
            {"id": tid, "text": targets[tid]["text"], "selection": targets[tid].get("selection"),
             "estRiskBefore": targets[tid].get("estRiskBefore"), "estRiskAfter": targets[tid].get("estRiskAfter")}
            if tid in targets else {"id": tid}
            for tid in payload.checkedTargets
        ],
        "vitals": built["vitals"],
        "modelLabel": built["ml"]["label"],
        "modelRiskPct": built["riskPct"],
    })

    messages = []
    if payload.logNote and note:
        messages = _store_chat(patient_id, signoff_note_messages(built, note, signed_by, entry["event_id"], "Just now"))
    return {"saved": True, "signoff": doc, "messages": messages, "auditEntry": entry}


# ---------- v2 report: one answer per target, then a signature ----------
def _require_all_answered(view: dict) -> None:
    s = view["signoff"]
    if s["answered"] < s["total"]:
        raise HTTPException(status_code=409, detail=f"Answer every target first ({s['answered']} of {s['total']} answered).")


def _open_report(patient_id: str, reading_key: str) -> dict:
    """The patient, if the report can be answered now: live signal and the same reading the user was looking at."""
    built = load_built_patient(patient_id, llm_summary="off")
    if built["v2"]["sensor"]["status"] != "live":
        raise HTTPException(status_code=409, detail="No sensor signal: the report is not current. Check the sensor first.")
    if built["v2"]["readingKey"] != reading_key:
        raise HTTPException(status_code=409, detail="The readings changed. Reload the report before you answer.")
    return built


def _audit_snapshot(built: dict) -> dict:
    return {"vitals": built["vitals"], "guidelineLabel": built["v2"]["guideline"]["label"],
            "modelLabel": built["ml"]["label"], "modelRiskPct": built["riskPct"]}


@app.put("/api/patients/{patient_id}/targets/{target_id}")
def answer_target(patient_id: str, target_id: str, payload: TargetAnswerPayload):
    """Save Agree / Not suitable for one target. Changing an answer after a signature reopens the report."""
    built = _open_report(patient_id, payload.readingKey)
    target = next((t for t in built["v2"]["targets"] if t["id"] == target_id), None)
    if not target:
        raise HTTPException(status_code=404, detail="Target not found")
    by = payload.by.strip() or UNVERIFIED_ACTOR
    before = built["v2"]["signoff"]
    if before["answers"].get(target_id) == payload.answer:
        return {"saved": True, "patient": built}
    fresh = {"targetAnswers": {}, "checkedTargets": [], "approved": False, "decision": None, "doctorNote": "",
             "readingKey": payload.readingKey}
    signoffs_col.update_one({"patient_id": patient_id}, {"$setOnInsert": fresh}, upsert=True)
    # answers given on another reading do not count for this one
    signoffs_col.update_one({"patient_id": patient_id, "readingKey": {"$ne": payload.readingKey}}, {"$set": fresh})
    # atomic per target, so two quick answers cannot overwrite each other
    signoffs_col.update_one({"patient_id": patient_id}, {
        "$set": {f"targetAnswers.{target_id}": payload.answer, "approved": False, "decision": None, "doctorNote": "",
                 "signedBy": by, "updated_at": datetime.now(timezone.utc).isoformat()},
        ("$addToSet" if payload.answer == "agree" else "$pull"): {"checkedTargets": target_id},
    })
    _audit(patient_id, "target_answered", by, {
        "target": {"id": target_id, "title": target["title"], "text": target["text"]}, "answer": payload.answer,
        "previousAnswer": before["answers"].get(target_id), "reopenedReport": bool(before["decision"]), **_audit_snapshot(built)})
    return {"saved": True, "patient": load_built_patient(patient_id, llm_summary="off", brief="cache")}


@app.put("/api/patients/{patient_id}/decision")
def sign_report(patient_id: str, payload: DecisionPayload):
    """Approve (only after every target is answered) or override with a written reason."""
    built = _open_report(patient_id, payload.readingKey)
    reason = payload.reason.strip()
    if payload.decision == "approved":
        _require_all_answered(built["v2"])
    elif not reason:
        raise HTTPException(status_code=422, detail="Write a reason for the override.")
    by = payload.by.strip() or UNVERIFIED_ACTOR
    signoffs_col.update_one({"patient_id": patient_id}, {"$set": {
        "approved": payload.decision == "approved", "decision": payload.decision,
        "doctorNote": reason if payload.decision == "overridden" else "", "signedBy": by,
        "readingKey": payload.readingKey, "targetAnswers": built["v2"]["signoff"]["answers"],
        "checkedTargets": [k for k, a in built["v2"]["signoff"]["answers"].items() if a == "agree"],
        "updated_at": datetime.now(timezone.utc).isoformat()}}, upsert=True)
    _audit(patient_id, "report_approved" if payload.decision == "approved" else "report_overridden", by, {
        "answers": built["v2"]["signoff"]["answers"], "note": reason, **_audit_snapshot(built)})
    return {"saved": True, "patient": load_built_patient(patient_id, llm_summary="off", brief="cache")}


@app.post("/api/patients/{patient_id}/chat")
def chat(patient_id: str, payload: ChatBatchPayload):
    """
    {"question": "..."}  -> the backend router answers from the model output + guidelines,
                            stores the question and the answer, and returns both.
    {"messages": [...]}  -> stores ready-made CLINICIAN messages (kept for compatibility). Only
                            sender "doctor" is accepted, so a client cannot store text labelled as an AI answer.
    """
    if payload.question and payload.question.strip():
        patient = load_built_patient(patient_id, llm_summary="off")
        ans = route_and_answer(patient, payload.question.strip())  # hybrid router (deterministic / LLM / fallback)
        stored = _store_chat(patient_id, [
            {"sender": "doctor", "author": f"{payload.author.strip() or UNVERIFIED_ACTOR} • Just now", "text": payload.question.strip()},
            {"sender": "ai", "author": ans["author"], "text": ans["text"], "route": ans["route"]},
        ])
        return {"savedCount": len(stored), "messages": stored}

    if not patients_col.find_one({"id": patient_id}, {"_id": 1}):
        raise HTTPException(status_code=404, detail="Patient not found")
    bad = [m.sender for m in payload.messages if m.sender != "doctor"]
    if bad:
        raise HTTPException(status_code=422, detail="Only clinician messages (sender 'doctor') can be stored directly; "
                                                    "AI answers are generated by the backend via {'question': ...}.")
    stored = _store_chat(patient_id, [m.model_dump() for m in payload.messages])
    return {"savedCount": len(stored), "messages": stored}
