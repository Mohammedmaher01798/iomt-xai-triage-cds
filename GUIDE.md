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

### 2026-12-17 — Tier 1 baselines and label-noise ceiling (no `results/`, `router.py` or paper changes, no Git)
- **New folder `medtriage-backend/results_baselines/`:** `eval_baselines.py` (standalone; run from `medtriage-backend/`, ~10 min), `README.md` (definitions), `baselines_metrics.json`, `baselines_comparison.csv`, `baselines_per_class.csv`, `paired_differences.csv`, `label_noise_ceiling.csv`, `test_split_records.csv`. Metrics and bootstrap imported from `eval_tier1.py` (B = 2000, seed 42), CV = same 5-fold grouped protocol.
- **Split verified identical** to `results/tier1_metrics.json` (345/53/53, test 21/13/19, frozen XGBoost confusion [[16,2,3],[5,4,4],[3,4,12]]); XGBoost/LightGBM/RandomForest re-scored and reproduce every Tier 1 test metric exactly. Test-index SHA-256 `b4b940ac…d79a2`. Two full runs gave identical outputs.
- **Test results (acc / macro F1 / Critical recall / Critical precision / macro AUROC / FN_crit):** Majority (Normal) 0.396 / 0.189 / 0 / 0 / 0.500 / 19/19. Guideline rule Table 2 0.283 / 0.285 / 0.316 / 0.231 / 0.472 (single operating point) / 13/19; measured-4-vitals variant identical on test. Logistic regression 0.547 / 0.486 / 0.789 / 0.556 / 0.671 / 4/19. XGBoost 0.604 / 0.564 / 0.632 / 0.632 / 0.770 / 7/19.
- **Where a baseline matches or beats a tree:** logistic regression has higher test Critical recall (0.789 vs 0.632 for all three trees), Critical F1 (0.652 vs 0.632) and fewer missed Critical (4 vs 7), at lower Critical precision (0.556 vs 0.632). Paired CI of the recall difference vs XGBoost +0.158 [−0.154, +0.471] includes 0. LR CV accuracy 0.618 is above XGBoost (0.595) and LightGBM (0.590), below RandomForest (0.635); LR CV Critical recall 0.505 ≈ XGBoost 0.507. Trees are higher on test accuracy, macro F1 and macro AUROC (AUROC diff LR−XGBoost −0.099 [−0.235, +0.047]). The guideline rule and majority class beat no tree on any metric.
- **Why the rule fails:** UCI caps at SBP 160 / DBP 100, so critical-high never fires and 13/19 Critical become Warning; low-normal BP in low-risk pregnancies (SBP ≤ 90: 9/21, DBP ≤ 60: 11/21 test Normal records) triggers critical-low, so 15/21 Normal become Critical.
- **Label-noise ceiling** (max accuracy of any deterministic classifier of the model inputs; in-sample majority label per identical-input group): whole set 0.765 (54/159 groups conflict, 275 records, 106 unavoidable errors), test split 0.792 (6/24 groups, 26 records, 11 unavoidable errors; oracle macro F1 0.781, Critical recall 0.895). XGBoost test accuracy 0.604 is 0.19 below the test ceiling. With Age + BS added to the keys (not model inputs) the ceiling rises to 0.920 whole / 0.962 test (71 conflicting records left), so most conflicts come from the dropped features, not inconsistent labelling.
- **Verified:** md5 of all 8 files in `results/` and of `router.py` identical before and after.

### 2026-12-17 — Paper v3 revision: proposed diff only (not applied; no PDF/zip rebuild, no Git)
- **New files in `paper/review/`:** `ai_based_v3_proposed.tex` (full revised copy) and `ai_based_v3.diff` (unified diff vs `paper/ai_based_v3.tex`). Built by a script with 38 exact-match edits; `paper/ai_based_v3.tex` md5 unchanged (`9a3999bb…`). Waiting for user approval before applying, recompiling the PDF and rebuilding the Overleaf zip.
- **Content of the proposal:** RQs re-scoped to answered technical questions (RQ1 model + baselines/ceiling, RQ2 faithfulness, RQ3 Ω_j alignment, RQ4 latency, RQ5 router); former RQ2 and the trust half of RQ3 moved to a new future-tense "Planned User Evaluation" subsection (label `sec:hyp`) that replaces the Tier 3 protocol and the H1–H5 discussion subsection. O4, contributions (user-study design → methodological/planned), scope statement, abstract, lines 545/552/1062/1110/1186/1194 fixed as requested. Limitations "Scope of evaluation" and Future Work "planned human evaluation" paragraphs inserted from the venue-thread analysis. Baselines + label-noise ceiling added (methods, new Eq. `eq:ceiling`, results paragraph + Table `tab:baselines`, discussion, limitations, conclusion). Project Timeline appendix and "phase"/"planning" wording removed; no GitHub URL, no `ui_evaluation.png`.
- **Authors:** order Mohamed Maher, Rana Ahmed, Hussein jad (Hussein's affiliation assumed Zewail City, to confirm); `anonymous` option documented in a comment, Author Contributions wrapped in `anonsuppress`.
- **References:** 5 verified 2025 entries added to the embedded bib (He et al. IUI'25; Kim et al. CHI'25; Wu et al. ACL 2025 MedGraphRAG; Gaber et al. npj Digit Med 8:263; Amugongo et al. PLOS Digit Health 4(6):e0000877), 55 → 60. Gaber and Wu added to Table 1; "Ours" row now ✓ = technically evaluated, ∘ = implemented not evaluated. `paper/references.bib` not yet synced.
- **Checks (no LaTeX on this PC, so not compiled):** all cites resolve, all refs/labels defined, environments and braces balanced, table column counts consistent. Body grows about 11% in raw tokens.

### 2026-12-17 — Paper v3 revision applied (user-approved; no `results/`, `router.py` or `results_baselines/` changes)
- **Backup first:** `paper/ai_based_v3_before_v4edits.tex` (md5 `9a3999bb…`, the pre-revision tex). Old Overleaf zip, old `references.bib` and the current (now stale) PDF also copied to `_backup_before_batch6/` (gitignored).
- **Applied** the reviewed proposal to `paper/ai_based_v3.tex` (md5 `f95460f7…`), with the approved author change: "Hussein Jad" (capital J), order Mohamed Maher, Rana Ahmed, Hussein Jad, Zewail City affiliation. Author Contributions (inside `anonsuppress`): Maher and Ahmed conceived, designed, implemented, technically evaluated, wrote; Jad supervised (academic guidance, manuscript review); all approved. Age/BS ceiling wording stays "indicates"; Gaber/Wu Table 1 marks follow their abstracts only. `paper/review/ai_based_v3.diff` regenerated against the backup.
- **`paper/references.bib`** regenerated from the embedded bib: 60 entries, identical to the filecontents block.
- **`paper/ai_based_v3_overleaf.zip`** rebuilt (same 4-file layout: tex + `confusion_matrix.pdf`, `ui_dashboard.png`, `ui_clinical_report.png`); each file byte-identical to `paper/`; no GitHub URL, no `ui_evaluation.png`, no timeline.
- **Not compiled** (no TeX installed, by user choice). `paper/ai_based_v3.pdf` is still the pre-revision build until compiled on Overleaf.
- **Verified:** md5 of `results/` (8 files), `router.py`, and all 8 `results_baselines/` files unchanged. One accidental read-only `git status` ran outside the repo folder and failed; nothing was changed.

### 2026-12-17 — Overleaf compile check of the revised paper (inspection only; no file changes besides this log)
- **Input:** user's Overleaf build (pdfTeX, TeX Live 2026, acmart v2.18), 15 pages, US Letter, all fonts embedded (no Type 3). Inspected page by page from rendered images and extracted text.
- **Clean:** no `??` or `[?]` anywhere; Eq. 1–12 numbered in order (new Eq. 12 ceiling renders); Tables 1–13 render, including Table 1 with the Gaber/Wu rows and the ✓/∘ "Ours" row, and Table 7 (baselines + ceiling, † and ‡ marks OK); 58 references printed (60 bib entries, 2 uncited as before), all 5 new 2025 references present ([3], [14], [16], [21], [57]); authors and running head read Mohamed Maher, Rana Ahmed, and Hussein Jad; Author Contributions shows the supervision wording; Planned User Evaluation is §5.6 (spans pp. 9–10) and every cross-reference to it resolves to "Section 5.6"; no timeline, GitHub URL or `ui_evaluation.png`.
- **Length:** body text (before References) about 8.7k words vs about 7.8k in the previous 14-page build (+12–13%, counting table/caption text); references about 1.6 pages. Within the 6–10k word range noted for a CUI full paper; far too long for 4-page/WiP tracks without a separate short version.
- **Minor layout notes (not fixed):** flush-bottom stretching leaves visible vertical gaps (p. 4 left column after the router list, p. 1 right column, p. 13); `\raggedbottom` in the preamble would remove them. Figure 3 screenshots are too small to read in print (pre-existing). The `anonymous` build was not compiled, so `anonsuppress` hiding the Author Contributions is untested.
- `paper/ai_based_v3.pdf` in the folder is still the pre-revision build; the Overleaf PDF was not copied in.

### 2026-12-17 — Overleaf PDF in place + `\raggedbottom` (no compile, no Git)
- `paper/ai_based_v3.pdf` (pre-revision build, md5 `60b53bf8…`) moved to new folder `paper/old/ai_based_v3.pdf`; the user's Overleaf build of the revised paper (15 pages, md5 `ea6b0d54…`) is now `paper/ai_based_v3.pdf`.
- `paper/ai_based_v3.tex`: one line added after `\pagestyle{plain}`: `\raggedbottom` (removes the flush-bottom gaps seen on pp. 1, 4, 13). Nothing else changed. `paper/ai_based_v3_overleaf.zip` rebuilt with this tex (same 4 files). The current PDF predates this line until recompiled on Overleaf.
- md5 of `results/`, `router.py`, `results_baselines/` and the backup tex unchanged.

### 2026-12-17 — MiKTeX installed; local compile of the revised paper (no Git)
- **MiKTeX 25.12** installed per-user from the official package (`winget install MiKTeX.MiKTeX --scope user`, installer hash verified). Binaries in `%LOCALAPPDATA%\Programs\MiKTeX\miktex\bin\x64` (added to the user PATH by the installer; new terminals pick it up). Automatic package installation on (`[MPM]AutoInstall=1`).
- **Compile:** pdflatex → bibtex → pdflatex ×2 in a temporary folder (copies of the tex and 3 figures), so no aux files in `paper/`. All four steps exit 0, no LaTeX errors, no undefined references or citations, no Type 3 fonts. **15 pages.** `\raggedbottom` removed the stretched gaps (checked on p. 4).
- **Warnings:** 19 small overfull hboxes (most 1–8 pt; worst 13.8 pt at line 685 "visual-conversational", pre-existing, and 13.4 pt at line 1018 "conversational-experience" in §5.6); 2 underfull boxes; 1 overfull vbox of 1.3 pt; 4 hyperref bookmark warnings from `$\Omega_j$` in the §6.4 heading (bookmark text only). BibTeX: 43 warnings, all missing optional fields (18 empty address, 15 empty publisher, 6 missing pages, 4 missing volume/number).
- `paper/ai_based_v3.pdf` replaced by this local build (md5 `b45f50e2…`); the earlier Overleaf build is not kept in `paper/` (it is the user's own download). `paper/old/`, the backup tex, `results/` (8 files), `router.py` and `results_baselines/` (8 files) unchanged.

### 2026-12-17 — Two warning fixes, local recompile, anonymous-mode check (no Git)
- `paper/ai_based_v3.tex`, 2 edits: §5.6 H3 wording "positive explanation and conversational-experience ratings" → "positive ratings of the explanations and of the conversational experience" (removes the 13.4 pt overfull line); §6.4 heading now uses `\texorpdfstring{$\Omega_j$}{Omega\_j}` (bookmark reads "… (RQ3, Omega_j)").
- Local MiKTeX compile in a temp folder: all steps exit 0, **15 pages**, 0 hyperref warnings (was 4), overfull hboxes 15 → 14 (the line-1018 one is gone; the largest left is 13.8 pt at line 685, pre-existing), no undefined refs. `paper/ai_based_v3.pdf` updated (md5 `36b6da9b…`), `paper/ai_based_v3_overleaf.zip` rebuilt.
- Anonymous test: a temp copy compiled with `\documentclass[sigconf,nonacm,anonymous]{acmart}` (15 pages) shows "Anonymous Author(s)", no author names or Zewail affiliation anywhere (running head included), and no Author Contributions section, so `anonsuppress` works. Only the temp copy was switched; `paper/ai_based_v3.tex` keeps `[sigconf,nonacm]` and the PDF in `paper/` is the non-anonymous build.
- `results/`, `router.py`, `results_baselines/`, backup tex and `paper/old/` unchanged (md5 verified).

### 2026-12-17 — Paper revision pushed to a branch (Git, with the user's approval)
- New branch `paper/ai-based-v3-polish` from `main`; one commit `f65b355` with only `paper/ai_based_v3.tex`, `paper/ai_based_v3.pdf`, `GUIDE.md` (+180/−72), pushed to origin. No AI attribution in the commit.
- Left out on purpose: `paper/ai_based_v3_overleaf.zip` and `paper/references.bib` (tracked, modified, not staged); untracked `paper/old/`, `paper/review/`, backup tex, `results_baselines/`. `results/` and `router.py` untouched. No PR opened.
- This entry is written after the commit, so it is not in the pushed branch yet.

### 2026-12-17 — Follow-up commit on `paper/ai-based-v3-polish` (Git, with the user's approval)
- Committed the previous GUIDE.md entry and `paper/references.bib`. The bib change only adds the 5 new 2025 entries (amugongo2025retrieval, gaber2025evaluating, he2025conversational, kim2025fostering, wu2025medgraphrag; 55 → 60, none removed) and is identical to the bib embedded in `paper/ai_based_v3.tex`.
- Still not staged: `paper/ai_based_v3_overleaf.zip`, `paper/old/`, `paper/review/`, backup tex, `results_baselines/`; `results/` and `router.py` untouched.
