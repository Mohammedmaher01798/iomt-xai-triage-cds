# MedTriage AI

A research prototype of a visual-conversational, explainable AI interface (AI + XAI + LLM) for early critical-case detection of hemodynamic instability and hypertensive crisis in **simulated** IoMT patient monitoring.

> **Research artifact, not a medical device.** It does not diagnose or recommend treatment. All patients shown in the app are scripted synthetic scenarios.

## Architecture

```
React 18 + Vite 5 + Tailwind (display only, no triage logic)
        │  REST / JSON
FastAPI backend ──► XGBoost classifier (frozen) ──► TreeSHAP attributions
        │           alignment module (AI IQR vs guideline range, Ω_j)
        │           verified evidence store (8 sources, config/evidence_store.json)
        │           hybrid router: all-MiniLM-L6-v2 (τ = 0.55) → deterministic handlers
        │                                                  └──► grounded, de-identified LLM
        └──► MongoDB (patients, clinician sign-offs, chat audit trail)
```

- **Thresholds:** `config/thresholds.json` is the single source of truth (paper Table 2). It is read by the backend, the frontend and the alignment module.
- **No rule-based override:** the triage status is the pure model output. Guideline disagreement is shown in the UI (VC1 thresholds, VC3 Ω_j) instead of being overridden.
- **LLM privacy:** every outbound prompt is built in `report_engine.build_llm_messages()`. The patient id becomes a salted-hash pseudonym, and name, bed, age and gender are removed, also from typed questions (`demographics.py`). Citations not in the evidence store are stripped.
- **Graceful degradation:** HTTP 408/429/5xx get one retry, then a deterministic answer or template summary is used.

## Repository layout

| Path | Contents |
|---|---|
| `medtriage-backend/` | FastAPI app (`main.py`), model (`ml_model.py`), data pipeline, alignment, evidence store, router, LLM client, evaluation scripts |
| `medtriage-backend/results/` | Frozen evaluation outputs used in the paper (Tier 1, faithfulness, Tier 2) and `frozen_predictor.joblib` |
| `medtriage-backend/data/` | UCI Maternal Health Risk CSV and the data audit report |
| `medtriage-figma-app/` | React frontend (login, dashboard, case-analysis workspace, evaluation view) |
| `config/` | `thresholds.json`, `evidence_store.json` |

## Setup

Requirements: Python 3.13, Node.js 20+, MongoDB running locally on port 27017, and an API key for an OpenAI-compatible LLM endpoint (optional: without it the app uses the deterministic fallback).

```powershell
# 1. Backend
cd medtriage-backend
python -m pip install -r requirements.txt
copy ..\.env.example .env        # then put your own LLM key in .env
python passwords.py              # choose the demo sign-in password (only its hash is saved in .env)
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

The router model downloads and loads in the background (about 30 s on first start). Check `GET /api/router/status` and `GET /api/llm/status`.

The live app loads `medtriage-backend/patient_risk_model.joblib`. It is not tracked in Git. To build it from the tracked frozen predictor (so the app serves exactly the evaluated model):

```powershell
python -c "import joblib, ml_model; ml_model.train_and_save(model=joblib.load('results/frozen_predictor.joblib')['model'])"
```

```powershell
# 2. Frontend
cd medtriage-figma-app
npm install
npm run dev                      # http://127.0.0.1:5175
```

Demo sign-in: staff ID `MED-402` (or `dr.ahmed.mansour@hospital.med.eg`). The password is the one you set with `python passwords.py` (see step 1). A wrong password is rejected.

## Data

- **UCI Maternal Health Risk** (id 863, CC BY 4.0): 1,014 raw rows → 562 exact duplicates and 1 implausible row (HR = 7 bpm) removed → **451 clean rows**, 159 distinct model-input tuples.
- **Grouped split**, seed 42: rows with identical model inputs stay in the same partition (70/15/15 by group = 345 / 53 / 53 rows).
- **Synthetic scenarios** (`synthetic_scenarios.py`: `SYN-CRISIS`, `SYN-SHOCK`, `SYN-STAGE2`, `SYN-STABLE`) are used only for UI demos and trust-calibration tasks. They are never used for training or reported metrics. The four seeded beds are these scenarios and carry a "Synthetic" badge in the UI.

## Verified results (frozen, from `medtriage-backend/results/`)

| Measure | Value |
|---|---|
| Predictor | XGBoost (200 trees, depth 5, lr 0.05, subsample/colsample 0.9) |
| Test accuracy | 0.604 [0.472, 0.736] |
| Test macro F1 | 0.564 [0.420, 0.689] |
| Critical recall | 0.632 [0.400, 0.846], missed 7 of 19 |
| Macro AUROC | 0.770 |
| Faithfulness (validation) | TreeSHAP 0.116 ≈ KernelSHAP 0.116 ≈ LIME 0.112 > Random 0.052 (p < 0.001) |
| Latency (median) | prediction 2.5 ms · TreeSHAP 4.7 ms · prediction + TreeSHAP 7.7 ms · with LLM summary 3.1 s (P95 10.9 s) |

95% percentile bootstrap CIs, B = 2000. Model selection: RandomForest had the highest CV Critical recall. XGBoost was chosen by a documented tie-break (`results/tier1_metrics.json` → `selection_decision`).

Reference scenarios on the live API (`POST /api/predict`):

| Scenario | Vitals (SBP/DBP, HR, SpO2, T) | Guideline tier | Model |
|---|---|---|---|
| Crisis | 188/124, 112, 96, 37.1 | Critical | Critical (0.98) |
| Shock | 84/50, 128, 89, 36.4 | Critical | Normal (0.85) |
| Stage 2 HTN | 154/92, 96, 97, 37.0 | Warning | Critical (0.98) |
| Stable | 118/76, 74, 99, 36.8 | Normal | Normal (0.68) |

## Reproducing the evaluation

> Running these scripts **overwrites** `medtriage-backend/results/`. Copy the folder first if you want to compare.

```powershell
cd medtriage-backend
.\run_batch2.ps1                 # Tier 1 model comparison, faithfulness, Tier 2 latency (A/B), finalize
python eval_latency_llm.py       # Config C (needs an LLM key; makes about 30 API calls)
python smoke_test_batch3.py      # end-to-end checks against the running backend → reports/batch3_smoke_test.json
```

Hardware used for the paper: Intel Core i7-6700HQ, 16 GB RAM, Windows 11, CPU only. Latency numbers depend on the machine and on the LLM provider's load.

## Main API endpoints

| Endpoint | Purpose |
|---|---|
| `POST /api/predict` | Prediction + TreeSHAP for raw vitals (validated: SBP 40–300, DBP 20–200 and below SBP, HR 20–250, SpO2 50–100, Temp 30–45) |
| `GET /api/patients[/{id}]` | Fully computed case objects |
| `PUT /api/patients/{id}/vitals` | Update vitals and recompute the case |
| `POST /api/patients/{id}/chat` | Routed, grounded answer stored in the audit log |
| `PUT /api/patients/{id}/signoff` | Clinician approval, targets and note |
| `GET /api/scenarios` | Synthetic scenarios |
| `GET /api/evaluation` | Tier 1, faithfulness and Tier 2 results (read-only) |
| `GET /api/model/info`, `/api/evidence`, `/api/router/status`, `/api/llm/status` | Model, evidence store and service status |

## Known limitations

- Labels are maternal-risk levels, a proxy for hemodynamic deterioration. The real data contain no crisis-range vitals, so crisis predictions are extrapolations.
- The test split is small (53 rows, 19 Critical), so confidence intervals are wide.
- The semantic router has not yet been evaluated on a labeled query set.
- Sign-in checks the password, but the API has no session tokens or authorisation, so any local client can call it. Do not deploy.
- No MQTT/FHIR transport or timed stream replay. Vitals are entered or edited per case.
