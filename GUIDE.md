# MedTriage AI — Project Guide

Living log of completed work, decisions, verified numbers and modified files. New entries are appended at the end; earlier entries are never overwritten.

## Current state (2026-12-16)

### Frozen model and verified numbers
Source: `medtriage-backend/results/*.json` (frozen Batch 2 outputs; do not re-run or overwrite).

- **Predictor:** XGBoost (200 trees, max_depth 5, lr 0.05, subsample/colsample 0.9), `results/frozen_predictor.joblib`. The live app serves the same fitted model (`patient_risk_model.joblib`). Consistency check: `all_consistent: true`.
- **Data:** UCI Maternal Health Risk (id 863), 451 clean rows (159 distinct input tuples), grouped split 345/53/53, seed 42. Test classes: Normal 21, Warning 13, Critical 19.
- **Tier 1 (test, 95% bootstrap CI, B = 2000):** accuracy 0.604 [0.472, 0.736], macro F1 0.564 [0.420, 0.689], Critical recall 0.632 [0.400, 0.846], Critical precision 0.632, macro AUROC 0.770, missed Critical 7/19.
- **Faithfulness (validation, σ = 0.05, N = 200, K = 3):** TreeSHAP 0.116 [0.075, 0.161] vs Random 0.052 (Wilcoxon p < 0.001); equal to KernelSHAP (0.116) and LIME (0.112).
- **Tier 2 latency (medians):** T_pred 2.50 ms, TreeSHAP 4.67 ms, KernelSHAP 15.35 ms; Config A 3.00 ms, Config B 7.69 ms, Config C 3.11 s (P95 10.90 s; gemini-3.5-flash-lite, 29 calls + 1 HTTP 503, TTFT median 2.14 s, prompt about 436 tokens).

### Key decisions
- XGBoost is the single shared predictor. RandomForest narrowly won CV Critical recall (0.567 vs 0.507), so XGBoost was chosen by a multi-criteria tie-break: test parity, calibration and local faithfulness. This is recorded in `tier1_metrics.json` → `selection_decision`.
- No rule-based safety-net override: pure ML output, so SHAP, Fudge and trust-calibration tests stay valid.
- Synthetic `SYN-*` scenarios are only used for UI demos and trust testing, never for training or metrics.
- Thresholds have a single source of truth: `config/thresholds.json` (paper Table 2).

### Running setup
- **Backend:** `cd medtriage-backend; python -m uvicorn main:app --host 127.0.0.1 --port 8000`. The router model loads in the background in about 30 s.
- **Frontend:** `cd medtriage-figma-app; npm run dev` → http://127.0.0.1:5175
- **Services and keys:** MongoDB runs as a Windows service. The LLM is gemini-3.5-flash-lite through an OpenAI-compatible endpoint, configured in `medtriage-backend/.env` (never commit this file).
- **Main API endpoints:** `/api/predict`, `/api/patients`, `/api/patients/{id}/chat`, `/api/evaluation`, `/api/evidence`, `/api/router/status`, `/api/llm/status`.

### Remaining next steps (updated 2026-12-16)
Done and removed from this list: paper v3 with the Batch 2/3 numbers (`paper/ai_based_v3.tex`); repo cleanup (unused JS files and smoke-test chats deleted; `_backup_before_batch*/` and `_backend*.log` stay local and are gitignored); confusion-matrix script; legacy notebook moved to `legacy/`; clean acmart Overleaf zip.

- **Router evaluation: done, router unchanged.** 130 labeled queries, accuracy 0.654 / macro F1 0.660 at τ = 0.55 (paper §6.6). Open follow-up only: feature_importance recall (0.42) and margin-based routing; `router.py` stays at τ = 0.55 until the user decides otherwise.
- **User study (Tier 3, H1–H5): deferred** to the next phase, after ethics approval. Paper states this in Limitations and Conclusion; no human-evaluation numbers exist.
- [ ] Expert review of `config/thresholds.json` and `config/evidence_store.json` (Phase 3 timeline item).
- [ ] Known issue: login accepts any password for an existing staff ID/email (`main.py` `/api/auth/login` does not check `password_hash`). Demo only.
- [x] **GitHub:** initial commit pushed to `https://github.com/Mohammedmaher01798/iomt-xai-triage-cds` (branch `main`, 2026-12-17). Future pushes still need explicit user approval and no AI attribution.

---

## Log

### 2026-12-16 — Batch 1: thresholds, real data, alignment
- `config/thresholds.json` + `thresholds.py`: one source for Table 2 thresholds, also used by the backend and React.
- `data_pipeline.py`: UCI cleaning (451 rows, `data/audit_report.json`), grouped split, seed 42.
- `alignment.py`: AI IQR and Ω per vital/class, stored in the model bundle. `synthetic_scenarios.py` holds the demo-only scenarios.
- Modified: `main.py`, `ml_model.py`, `report_engine.py`, `Screen2Dashboard.jsx`, `Screen3LlmReport.jsx`, `vite.config.js` (backups in `_backup_before_batch1/`).

### 2026-12-16 — Batch 2: evaluation suite
- Added `eval_common.py`, `eval_tier1.py`, `eval_faithfulness.py`, `eval_latency.py`, `eval_latency_llm.py`, `eval_finalize.py` and `run_batch2.ps1`. The outputs are in `results/`.
- `llm_client.chat_timed()` (streaming TTFT) and `ml_model.grouped_split()`.
- XGBoost frozen; Config C measured on gemini-3.5-flash-lite.
- Modified: `llm_client.py`, `ml_model.py`, `report_engine.py`, `requirements.txt` (backups in `_backup_before_batch2/`).

### 2026-12-16 — Batch 3: PII, evidence store, hybrid router, evaluation view
- **PII:** all LLM prompts are built in `report_engine.build_llm_messages()`. The patient gets a pseudonym (`anon-<sha256[:10]>`); name, bed, age and gender are removed; history and question are de-identified. `SYSTEM_PROMPT` is unchanged from Batch 2, and live calls add `GROUNDING_RULES` plus an `evidence` field.
- **LLM fallback:** one retry on HTTP 408/429/5xx, then a deterministic answer. Dashboard summaries run in the background, and the single-patient view waits at most 6 s.
- **Evidence store:** `config/evidence_store.json` has 8 sources (AHA/ACC 2017, ESH 2023, WHO 2021, NEWS2/RCP 2017, SSC 2021, AHA 2020 ACLS, BTS 2017, WHO 2011). Each bound is marked exact, adapted or study_defined. `evidence.py` refuses to start if its ranges differ from `thresholds.json`, and it removes LLM citations that are not in the store.
- **Router:** `router.py` uses all-MiniLM-L6-v2 with a cosine threshold of 0.55. Four deterministic intents (feature_importance, range_alignment, threshold_check, risk_probability) go to backend handlers; open-ended questions go to the grounded LLM. If the model cannot load, it falls back to keywords.
- **Frontend:** `Screen4Evaluation.jsx` ("📊 Evaluation Results" button) reads `/api/evaluation`, which serves `results/` read-only. The report view lists the full references.
- **Smoke test:** `smoke_test_batch3.py` → `reports/batch3_smoke_test.json`, 10/10 pass. The live model matches the frozen predictor (max probability difference 0.0), TreeSHAP additivity holds, and no PII leaked across 4 patients. With a simulated 503 the chat answered from the deterministic path in 41 ms.
- Added `sentence-transformers>=3.0.0` (6.3.0 installed).
- New files: `evidence.py`, `router.py`, `smoke_test_batch3.py`, `config/evidence_store.json`, `Screen4Evaluation.jsx`.
- Modified: `main.py`, `report_engine.py`, `llm_client.py`, `requirements.txt`, `App.jsx`, `Screen2Dashboard.jsx`, `Screen3LlmReport.jsx` (backups in `_backup_before_batch3/`).

### 2026-12-16 — Project docs
- Added the project-log rule and this `GUIDE.md`.

### 2026-12-16 — Batch 4: demo stability and reproducibility (no `results/` changes, no Git)
- **Vitals editor:** inputs are local text and are sent only on "Recalculate" (or Enter), never per keystroke. Client checks mirror the API limits (SBP 40–300, DBP 20–200, HR 20–250, SpO2 50–100, Temp 30–45, DBP < SBP) and errors show inline. A 422 from the backend is shown inline too.
- **Offline state:** `App.jsx` `api()` raises `ApiError` with the HTTP status. Only network failures and 5xx mark the backend offline; 4xx stay on the screen.
- **Backend:** `VitalsPayload` rejects DBP ≥ SBP with 422 (same rule as the data pipeline). Seeded beds carry `scenario_id` (SYN-CRISIS/SHOCK/STAGE2/STABLE, filled in idempotently on startup); patient objects expose `synthetic` and `scenarioId`.
- **UI:** "Synthetic · SYN-…" badge on dashboard cards; ICU button renamed "Trigger ICU Alert (Simulated)" and its popup says nothing is sent.
- **Repo:** deleted `src/utils/triageEngine.js`, `src/data/mockPatientsData.js`, `SHAP_INTEGRATION.md`. New `README.md`, `.env.example`; `requirements.txt` pinned to the exact versions used. `.gitignore` excludes backups, backend logs, third-party/course PDFs and the old draft PDF, and tracks `results/frozen_predictor.joblib`.
- **MongoDB:** backed up all chats and sign-offs to `_backup_before_batch4/mongo_chat_and_signoffs_backup.json`, then deleted the 10 smoke-test chat messages (PT-8841, 17:38–17:40 UTC). 10 messages from a manual UI session and 3 sign-offs remain.
- **Verified:** backend restarted; the 4 scenarios are unchanged (Crisis→Critical 0.978, Shock→Normal 0.850, Stage 2→Critical 0.983, Stable→Normal 0.677). API returns 422 for DBP ≥ SBP and out-of-range values. In the browser: inline client errors, an inline (stubbed) 422 message, a successful recalculation and reset, and no "offline" state. `vite build` passes.
- **Modified:** `App.jsx`, `Screen2Dashboard.jsx`, `Screen3LlmReport.jsx`, `main.py`, `database.py`, `report_engine.py`, `requirements.txt`, `.gitignore` (backups in `_backup_before_batch4/`).

### 2026-12-16 — Batch 4b: clean report screen and paper screenshots (no `results/` changes, no Git)
- **UI text:** dashboard pill → "Simulated IoMT • TreeSHAP + LLM (On-demand)" (nothing polls or streams); chat subtitle no longer mentions T5; TreeSHAP panel title drops the notebook reference; evaluation view label "Eqs. 6–7" (matches the paper).
- **Risk badge (`report_engine.risk_badge`):** it was not a rounding issue. For the crisis case the model predicts a higher risk after target 1 (99% → 100%, out-of-distribution extrapolation), which used to read "Maintain 100%". It now shows "↑ Est. Model Risk: 99% → 100%"; "Maintain" only when the risk is unchanged.
- **LLM text display (`Screen3LlmReport.jsx` `cleanLlmText`):** `$\ge$`/`\geq`/`\le` shown as ≥/≤, and the "[citation removed: not in verified store]" marker is hidden. The backend filter in `evidence.py` is unchanged and still removes unverified citations.
- **Chat panel:** the message list fills the card height (flex, min 240 px, scrolls) instead of a fixed 340 px box.
- **MongoDB:** backed up to `_backup_before_batch4/mongo_state_before_clean_demo.json`, then deleted all 10 remaining chat messages and the PT-8841 sign-off (note "df", target 1). PT-8790 and PT-8755 sign-offs are kept. The backend restart regenerated the PT-8841 LLM summary.
- **Screenshots (`paper/`, 1440 px wide at 2x, headless Chrome):** `ui_dashboard.png` 2880×2352, `ui_clinical_report.png` 2880×3556, `ui_evaluation.png` 2880×3000. `ui_workspace.png` deleted. `vite build` passes.
- **Modified:** `Screen2Dashboard.jsx`, `Screen3LlmReport.jsx`, `ModelShapPanel.jsx`, `Screen4Evaluation.jsx`, `report_engine.py` (backups in `_backup_before_batch4/`).

### 2026-12-16 — Batch 4c: sticky chat, final report screenshot, confusion-matrix figure (no `results/` changes, no Git)
- **Chat column (`Screen3LlmReport.jsx`):** sticky on large screens (`lg:sticky lg:top-4 lg:self-start`, max height `100vh − 2rem`); the message list scrolls inside the card and auto-scrolls to the newest message. The page root uses `overflow-clip` instead of `overflow-hidden`, because `overflow-hidden` stopped sticky from working. Headless check: the column stays in view while scrolling, and after 3 questions the list is scrolled to the bottom.
- **Text:** SHAP footnote now says "similar to a SHAP waterfall decomposition"; the patient banner says "Simulated IoMT Snapshot" (`report_engine.py`). The displayed LLM text replaces the pseudonym (`anon-<hash>`) with "the patient" (display only; the LLM still only sees the pseudonym).
- **MongoDB:** backed up to `_backup_before_batch4/mongo_state_before_clean_demo_2.json`, then deleted the 6 user test messages and the 6 created by the sticky test (0 chat messages left; PT-8841 has no sign-off).
- **Figures (`paper/`):** `ui_clinical_report.png` retaken (2880×3556). `confusion_matrix.pdf` (vector) and `confusion_matrix.png` (300 DPI), plotted read-only from `results/tier1_metrics.json` (XGBoost test split): [[16, 2, 3], [5, 4, 4], [3, 4, 12]]. This gives accuracy 0.6038, Critical recall 0.6316 and 7/19 missed, which matches the JSON.

### 2026-12-16 — Paper v3 (LaTeX, no code or `results/` changes)
- **New files in `paper/`:** `ai_based_v3.tex` (self-contained: bib embedded via filecontents), `references.bib` (same 55 entries, standalone copy), `ai_based_v3.pdf` (14 pages, compiles with no errors or undefined refs), `ai_based_v3_overleaf.zip` (tex + the 3 figures, for Overleaf).
- **Content:** model-selection deviation stated in §4.3, §5.2, §6.2 and Limitations (RF and LightGBM beat XGBoost on CV Critical recall; RF also best on ECE, CV macro F1, CV accuracy; faithfulness run on XGBoost and RF only). Config C latency labelled as the core summary prompt measured before GROUNDING_RULES/evidence; grounded chat ~7.0 s (smoke test). Seeded SYN beds, pseudonym masking, 99%→100% extrapolation note, split 70/15/15 groups = 345/53/53 records (76.5/11.8/11.8%), Ω footnotes, confusion-matrix and two-panel UI figures, 5 new guideline bib entries, LIME 0.2.0.1, max_tokens 350 summary / 450 chat, uncited 80–90% claim removed, new Limitations (record-level bootstrap, independent MAP/PP perturbation, off-the-shelf MiniLM), Project Timeline appendix. Table 1 "Ours" temporal vitals = Partial/Snapshot.

### 2026-12-16 — Router evaluation on a labeled query set (no `results/`, paper or router changes, no Git)
- **New folder `medtriage-backend/eval_router/`:** `labeled_queries.csv` (130 queries: FI 24, RA 20, TC 24, RP 20, open-ended 42; 40 hard, 4 ambiguous; labels written from the scope rules in `eval_router/README.md` before running, none copied from router exemplars), `eval_router.py`, `outputs/` (`router_eval_results.json`, `per_query_predictions.csv`, `threshold_sweep.csv`, `threshold_sweep.png`). Offline decisions verified identical to `router.route()` for all 130 queries.
- **At the configured τ = 0.55:** accuracy 0.654 [0.569, 0.738], macro F1 0.660 [0.570, 0.739] (bootstrap over queries, B = 2000, seed 42). Per-intent F1: feature_importance 0.541 (recall 0.42), range_alignment 0.727, threshold_check 0.591, risk_probability 0.788 (precision 1.0), open_ended 0.655 (recall 0.88). Paraphrase subset 0.711 accuracy, hard subset 0.525, unambiguous-only 0.659.
- **Routing errors at 0.55:** deterministic-route precision 0.915, recall 0.614; 34/88 supported questions go to the LLM, 5/42 open-ended go to a handler, 6 go to the wrong handler. Main failure: τ too strict, not wrong intents (nearest-intent accuracy on supported queries 0.818).
- **τ sweep:** best macro F1 0.747 at τ = 0.37 (accuracy 0.738; accuracy also 0.738 at 0.45–0.46). This is tuned on the same queries, so it is optimistic; 5-fold CV-tuned τ (fold τ 0.36–0.46) gives accuracy 0.700, macro F1 0.712. Lowering τ trades errors: at 0.37, 15/42 open-ended go to a handler.
- **Not changed:** `router.py` still uses 0.55; the paper Limitations text ("not evaluated formally") is unchanged and can now cite these numbers.

## 2026-12-16 — Paper v3: router evaluation, limitations, author contributions
- `paper/ai_based_v3.tex` (+ PDF, Overleaf zip) updated with three additions only; existing evaluation numbers unchanged. Compiles: 14 pages, no errors, no undefined refs.
- New §6.6 "Semantic Router Evaluation" (`sec:res-router`, Table `tab:router`) before Reference Scenarios: numbers copied from `eval_router/outputs/router_eval_results.json` (τ=0.55: acc 0.654, macro-F1 0.660, det. precision 0.915, 5/42 open-ended to handler; τ=0.37 in-sample: 0.738/0.747, 15/42; CV-tuned τ 0.36–0.46: 0.700/0.712) plus the safety trade-off for keeping τ=0.55.
- §7 Limitations: router sentence now cites the evaluation; new "Human evaluation" paragraph (deferred to next phase). §8: next steps include feature_importance recall and margin-based routing. Timeline: router evaluation moved to Phase 2 (Done).
- New unnumbered "Author Contributions" section before the references (generic wording; adjust roles if needed).
- `router.py` (τ=0.55) and `results/` not modified (md5 verified); router evaluation not re-run.

### 2026-12-16 — Repo reproducibility cleanup (no Git, no `router.py` or `results/` changes)
- **New `paper/plot_confusion_matrix.py`:** rebuilds `paper/confusion_matrix.pdf` (vector) and `.png` (300 DPI) from `medtriage-backend/results/tier1_metrics.json` → `test.XGBoost.confusion_matrix`, opened read-only. It checks the row sums against `test_class_counts` and the trace accuracy against the reported 0.6038 before plotting. Output: [[16, 2, 3], [5, 4, 4], [3, 4, 12]], accuracy 0.6038, Critical recall 0.6316, 7/19 missed. Same names, folder and style as before (Blues, counts + row %); the two figure files were regenerated by the script. Run: `python paper/plot_confusion_matrix.py` (`--outdir` to write elsewhere).
- **Legacy notebook:** `SHAP_for_ai_based.ipynb` moved unchanged (same md5) to `legacy/`, with `legacy/README.md` explaining that it uses 10,000 simulated, rule-labelled rows and must not be cited next to the 451-row UCI results. Code comments in `main.py`/`report_engine.py` still name the notebook; left as is.
- **Overleaf zip rebuilt:** `paper/ai_based_v3_overleaf.zip` now holds only `ai_based_v3.tex` (byte-identical to `paper/ai_based_v3.tex`, acmart, bib embedded via filecontents) + `confusion_matrix.pdf`, `ui_dashboard.png`, `ui_clinical_report.png`. Removed the stale elsarticle files (`elsarticle.dtx/.ins`, `*.bst`, templates, `doc/`, README, manifest, changelog) and the `elsarticle-template-num.tex` main name. No paper text or numbers changed. Not test-compiled here (no LaTeX on this PC); `paper/ai_based_v3.pdf` was not rebuilt.
- **GUIDE.md:** "Remaining next steps" rewritten (router evaluation done, user study deferred, GitHub step waiting for approval with the target repo URL).
- **Backups:** old figures, old zip, previous GUIDE.md in `_backup_before_batch5/` (gitignored).
- **Verified:** md5 of all 8 files in `medtriage-backend/results/` and of `router.py` identical before and after.

### 2026-12-17 — First Git commit and push (user-approved)
- `git init -b main`, one initial commit with the user's own Git identity (no AI attribution), pushed to `https://github.com/Mohammedmaher01798/iomt-xai-triage-cds` (branch `main`). 75 files.
- `.gitignore` extended before staging: `.env.*` (except `.env.example`), local assistant config (`CLAUDE.md`, `.claude/`), editor/venv folders, `*.log`, `*.pyc`, `.ipynb_checkpoints/`, `.vite/`, OS files. Still excluded: `.env`, `_backup_before_batch*/` (incl. batch 5), backend logs, `node_modules/`, `dist/`, `__pycache__/`, third-party/course PDFs, `*.joblib` except `results/frozen_predictor.joblib`.
- GUIDE.md header line and the "Project docs" entry reworded to drop the assistant config file name (content unchanged otherwise).
- Staged content scanned for API keys/tokens/private keys: none. `database.py` seeds a demo doctor account with password "123456" (demo only; login does not check passwords, see next steps).
- `results/` and `router.py` md5 unchanged.
