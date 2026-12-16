from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator

from database import (
    DB_NAME,
    chat_col,
    client,
    doctors_col,
    patients_col,
    seed_database,
    signoffs_col,
)
from ml_model import get_model
import thresholds
from synthetic_scenarios import list_scenarios
import llm_client
from report_engine import build_patient, route_and_answer, signoff_note_messages
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import evidence
import router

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


class SignoffPayload(BaseModel):
    approved: bool = False
    doctorNote: str = ""
    checkedTargets: List[str] = []
    signedBy: str = "Dr. Ahmed Mansour"
    logNote: bool = False  # true when the doctor submits a note: backend writes the audit chat entry


class ChatMessageItem(BaseModel):
    sender: str
    author: str
    text: str


class ChatBatchPayload(BaseModel):
    # Either ask a question (backend generates the answer) or store ready messages
    question: Optional[str] = None
    author: str = "Dr. Ahmed Mansour"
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


def load_built_patient(patient_id: str, llm_summary: str = "cache") -> dict:
    """Read the patient from MongoDB and build the full UI object (model + SHAP + report)."""
    raw = patients_col.find_one({"id": patient_id}, {"_id": 0})
    if not raw:
        raise HTTPException(status_code=404, detail="Patient not found")
    return build_patient(raw, _signoff(patient_id), _saved_chat(patient_id), llm_summary=llm_summary)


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
    return {"scenarios": list_scenarios()}


@app.post("/api/auth/login")
def login_doctor(payload: LoginRequest):
    ident = payload.identifier.strip().lower()
    if not ident or not payload.password.strip():
        raise HTTPException(status_code=400, detail="Email/Staff ID and password are required.")

    doc = doctors_col.find_one(
        {"$or": [{"email": ident}, {"staff_id": payload.identifier.strip().upper()}]},
        {"_id": 0, "password_hash": 0},
    )
    if not doc:
        raise HTTPException(status_code=401, detail="Invalid Medical Staff ID or email.")

    return {"authenticated": True, "doctor": doc}


@app.get("/api/patients")
def list_patients():
    """Every patient fully computed in Python: XGBoost status/risk, TreeSHAP, report, targets."""
    raws = list(patients_col.find({}, {"_id": 0}))
    signoffs = {s["patient_id"]: s for s in signoffs_col.find({}, {"_id": 0})}
    # LLM summaries are generated in the background (cached afterwards): the dashboard never waits on the LLM
    with ThreadPoolExecutor(max_workers=8) as pool:
        patients = list(pool.map(
            lambda r: build_patient(r, signoffs.get(r["id"]), _saved_chat(r["id"]), llm_summary="cache"), raws
        ))
    patients.sort(key=lambda p: p["riskPct"], reverse=True)
    return {"patients": patients}


@app.get("/api/patients/{patient_id}")
def get_patient(patient_id: str):
    return {"patient": load_built_patient(patient_id, llm_summary="sync")}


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


@app.put("/api/patients/{patient_id}/vitals")
def update_patient_vitals(patient_id: str, vitals: VitalsPayload):
    res = patients_col.update_one(
        {"id": patient_id},
        {"$set": {"vitals": vitals.model_dump(), "updated_at": datetime.now(timezone.utc).isoformat()}},
    )
    if res.matched_count == 0:
        raise HTTPException(status_code=404, detail="Patient not found")
    return {"updated": True, "patient_id": patient_id, "patient": load_built_patient(patient_id)}


@app.post("/api/patients/{patient_id}/reset")
def reset_patient_vitals(patient_id: str):
    p = patients_col.find_one({"id": patient_id}, {"_id": 0})
    if not p:
        raise HTTPException(status_code=404, detail="Patient not found")
    default_v = p.get("default_vitals", p["vitals"])
    patients_col.update_one(
        {"id": patient_id},
        {"$set": {"vitals": default_v, "updated_at": datetime.now(timezone.utc).isoformat()}},
    )
    return {"reset": True, "patient_id": patient_id, "patient": load_built_patient(patient_id)}


@app.put("/api/patients/{patient_id}/signoff")
def save_signoff(patient_id: str, payload: SignoffPayload):
    p = patients_col.find_one({"id": patient_id}, {"_id": 1})
    if not p:
        raise HTTPException(status_code=404, detail="Patient not found")
    doc = {
        "patient_id": patient_id,
        "approved": payload.approved,
        "doctorNote": payload.doctorNote,
        "checkedTargets": payload.checkedTargets,
        "signedBy": payload.signedBy,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    signoffs_col.update_one({"patient_id": patient_id}, {"$set": doc}, upsert=True)
    messages = []
    note = payload.doctorNote.strip()
    if payload.logNote and note:
        built = load_built_patient(patient_id)
        messages = _store_chat(patient_id, signoff_note_messages(built, note, payload.signedBy))
    doc.pop("_id", None)
    return {"saved": True, "signoff": doc, "messages": messages}


@app.post("/api/patients/{patient_id}/chat")
def chat(patient_id: str, payload: ChatBatchPayload):
    """
    {"question": "..."}  -> the backend router answers from the model output + guidelines,
                            stores the question and the answer, and returns both.
    {"messages": [...]}  -> stores ready-made messages (kept for compatibility).
    """
    if payload.question and payload.question.strip():
        patient = load_built_patient(patient_id, llm_summary="off")
        ans = route_and_answer(patient, payload.question.strip())  # hybrid router (deterministic / LLM / fallback)
        stored = _store_chat(patient_id, [
            {"sender": "doctor", "author": f"{payload.author} • Just now", "text": payload.question.strip()},
            {"sender": "ai", "author": ans["author"], "text": ans["text"], "route": ans["route"]},
        ])
        return {"savedCount": len(stored), "messages": stored}

    if not patients_col.find_one({"id": patient_id}, {"_id": 1}):
        raise HTTPException(status_code=404, detail="Patient not found")
    stored = _store_chat(patient_id, [m.model_dump() for m in payload.messages])
    return {"savedCount": len(stored), "messages": stored}
