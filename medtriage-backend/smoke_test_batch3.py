"""
Batch 3 end-to-end smoke test (live backend on 127.0.0.1:8000 + in-process checks).

Checks: live model == frozen predictor, prediction + TreeSHAP additivity, evidence store
consistency, /api/evaluation == results/*.json, hybrid router paths, chat (deterministic + LLM),
PII-free outbound prompts for every patient, PII_SALT from .env + case-sensitive initials,
append-only audit trail, no client-stored AI messages, summary polling endpoint,
graceful LLM degradation (simulated HTTP 503).

Writes reports/batch3_smoke_test.json. Does NOT touch results/ and makes at most 2 LLM calls.
Run:  python smoke_test_batch3.py
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np

API = "http://127.0.0.1:8000/api"
HERE = Path(__file__).resolve().parent
OUT = HERE / "reports" / "batch3_smoke_test.json"


def call(path: str, body: dict | None = None, method: str | None = None, timeout: float = 90):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(API + path, data=data, method=method or ("POST" if body is not None else "GET"),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read().decode())
    return out, round((time.perf_counter() - t0) * 1000, 1)


def main():
    rep: dict = {"run_at": datetime.now(timezone.utc).isoformat(), "checks": {}}
    C = rep["checks"]

    def check(name, ok, **info):
        C[name] = {"pass": bool(ok), **info}
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {json.dumps(info, ensure_ascii=False)[:220]}")

    # 1) live model == frozen predictor
    info, _ = call("/model/info")
    frozen = joblib.load(HERE / "results" / "frozen_predictor.joblib")
    from ml_model import RiskModel
    rng = np.random.default_rng(42)
    vit = []
    while len(vit) < 20:  # the API rejects DBP >= SBP (422), so only physiologically valid pairs are kept
        v = dict(sbp=float(rng.integers(80, 200)), dbp=float(rng.integers(45, 125)), hr=float(rng.integers(45, 140)),
                 spo2=95.0, temp=float(np.round(rng.uniform(35.5, 39.5), 1)))
        if v["dbp"] < v["sbp"]:
            vit.append(v)
    diffs = []
    for v in vit:
        live, _ = call("/predict", v)
        X = RiskModel.build_features(v["sbp"], v["dbp"], v["hr"], v["temp"])[frozen["features"]]
        fp = frozen["model"].predict_proba(X)[0]
        cn = frozen["class_names"]
        name = (lambda i: cn[i] if not isinstance(cn, dict) else cn.get(i, cn.get(str(i))))
        diffs.append(max(abs(live["probabilities"][name(i)] - round(float(fp[i]), 4)) for i in range(3)))
    check("live_model_equals_frozen_predictor", max(diffs) < 1e-3, max_prob_diff=max(diffs), n_inputs=len(vit),
          model=info["model"], n_estimators=frozen["model"].get_params()["n_estimators"])

    # 2) prediction + TreeSHAP additivity against an INDEPENDENT reference: the frozen predictor's raw margin
    #    (computed here, not by the API). Tolerance 1e-3 covers rounding of the base value and 6 SHAP values
    #    to 4 decimals (worst case 3.5e-4); a stale or wrong base value is off by ~1e-1.
    crisis = dict(sbp=190, dbp=125, hr=118, spo2=93, temp=38.2)
    pr, t_pred = call("/predict", crisis)
    cls_index = {name(i): i for i in range(3)}
    add_errs, fx_errs, flags, api_errs = [], [], [], []
    for v in vit + [crisis]:
        r = pr if v is crisis else call("/predict", v)[0]
        X = RiskModel.build_features(v["sbp"], v["dbp"], v["hr"], v["temp"])[frozen["features"]]
        margin = np.asarray(frozen["model"].predict(X, output_margin=True), dtype=float).reshape(-1)
        k = cls_index[r["label"]]
        add_errs.append(abs(r["baseValue"] + sum(s["shap"] for s in r["shap"]) - margin[k]))
        kc = cls_index["Critical"]
        add_errs.append(abs(r["baseValueCritical"] + sum(s["shap"] for s in r["shapCritical"]) - margin[kc]))
        fx_errs.append(abs(r["fx"] - margin[k]))
        flags.append(bool(r.get("additivityOk")))
        api_errs.append(float(r.get("additivityError", float("nan"))))
    check("predict_treeshap", max(add_errs) < 1e-3 and max(fx_errs) < 1e-3 and all(flags),
          label=pr["label"], probs=pr["probabilities"], fx=pr["fx"], base_value=pr["baseValue"],
          n_inputs=len(fx_errs), max_additivity_error_vs_margin=round(max(add_errs), 6),
          max_fx_error_vs_margin=round(max(fx_errs), 6), api_additivity_ok_all=all(flags),
          api_max_additivity_error=max(api_errs),
          top_feature=pr["shap"][0]["feature"], http_ms=t_pred)

    # 3) evidence store
    ev, _ = call("/evidence")
    check("evidence_store_consistent", ev["consistentWithThresholds"], sources=len(ev["sources"]), vitals=list(ev["vitals"]))

    # 4) evaluation endpoint serves results/*.json unchanged
    evals, _ = call("/evaluation")
    t1 = json.loads((HERE / "results" / "tier1_metrics.json").read_text(encoding="utf-8"))
    t2 = json.loads((HERE / "results" / "tier2_latency.json").read_text(encoding="utf-8"))
    fa = json.loads((HERE / "results" / "faithfulness.json").read_text(encoding="utf-8"))
    same = (evals["tier1"]["test"]["XGBoost"]["metrics"]["accuracy"] == t1["test"]["XGBoost"]["metrics"]["accuracy"]
            and evals["tier2"]["configs"] == t2["configs"]
            and evals["faithfulness"]["results"][0]["scores"] == fa["results"][0]["scores"])
    check("evaluation_endpoint_matches_results", same and all(evals["files"].values()),
          test_accuracy=t1["test"]["XGBoost"]["metrics"]["accuracy"]["value"],
          configC_median_ms=t2["configs"]["C_AI_XAI_LLM"]["median_ms"], files=evals["files"])

    # 5) router paths
    rs, _ = call("/router/status")
    qs = {"Which features drive this prediction?": True, "Is the heart rate critical?": True,
          "How well do the AI-observed ranges align with the guidelines?": True,
          "Should I start IV fluids before the lactate comes back?": False}
    routes = {q: call("/router/route", {"question": q})[0] for q in qs}
    check("router_paths", rs["ready"] and all(routes[q]["deterministic"] == d for q, d in qs.items()),
          model=rs["model"], threshold=rs["threshold"],
          routes={q: (r["intent"], r["similarity"], r["latency_ms"]) for q, r in routes.items()})

    # 6) dashboard + chat
    pts, t_list = call("/patients", timeout=120)
    pts = pts["patients"]
    check("dashboard_not_blocked_by_llm", t_list < 15000, patients=len(pts), http_ms=t_list)
    pid = pts[0]["id"]
    det, t_det = call(f"/patients/{pid}/chat", {"question": "Which features drive this prediction?"})
    ai = det["messages"][-1]
    check("chat_deterministic", ai.get("route", {}).get("deterministic") is True, author=ai["author"], http_ms=t_det)
    opn, t_opn = call(f"/patients/{pid}/chat", {"question": "What should I prioritise at the bedside in the next hour?"}, timeout=120)
    ai2 = opn["messages"][-1]
    r2 = ai2.get("route", {})
    check("chat_open_ended_llm_or_graceful_fallback", ai2["text"] and not r2.get("deterministic"),
          path=("llm" if "llmFallback" not in r2 else f"fallback: {r2['llmFallback']}"), author=ai2["author"],
          removed_citations=r2.get("removedCitations"), http_ms=t_opn, answer_preview=ai2["text"][:160])

    # 7) PII-free outbound prompts (every patient; summary + chat prompt with a history that names the patient
    #    and free text that states the age and gender)
    import report_engine as re_
    leaks = {}
    for p in pts:
        hist = [{"sender": "doctor", "text": f"Check {p['name']} in {p['bed']} (#{p['id']})"},
                {"sender": "ai", "text": f"• Physician note recorded for {p['name']} (#{p['id']})"}]
        hist += [{"sender": "doctor", "text": f"Age {p['age']}, sex {p['gender'][0]}. She is {p['age']} and her BP changed."}]
        q_demo = f"Is this expected for a {p['age']}-year-old {p['gender'].lower()} ({p['age']}{p['gender'][0]})?"
        for msgs in (re_.build_llm_messages(p), re_.build_llm_messages(p, f"How is {p['name'].split()[0]} doing?", hist),
                     re_.build_llm_messages(p, q_demo, hist)):
            found = re_.contains_pii(msgs, p)
            free = " ".join(m["content"] for m in msgs[3:])  # independent check: no filter code involved
            found += [t for t in (str(p["age"]), "male", " she ", " her ") if t in f" {free.lower()} "]
            if found:
                leaks[p["id"]] = found
    check("llm_prompts_pii_free", not leaks, patients=len(pts), leaks=leaks,
          example_patient_field=json.loads(re_._llm_context(pts[0]))["patient_id"])

    # 7b) salt from .env (not the old hard-coded default) + initials matched case-sensitively ("me" is kept)
    import os
    salt_ok = bool((os.getenv("PII_SALT") or "").strip()) and re_._PII_SALT == os.getenv("PII_SALT").strip() \
        and re_._PII_SALT != "medtriage-batch3"
    with_ini = next((p for p in pts if (p.get("initials") or "").isupper()), pts[0])
    q = f"Can you tell me whether {with_ini['initials']} needs a recheck? Remind me in 10 min."
    out = re_.deidentify(q, with_ini)
    initials_ok = (" me " in out and "Remind me" in out and with_ini["initials"] not in out
                   and not re_.contains_pii([{"role": "user", "content": out}], with_ini))
    check("pii_salt_env_and_initials", salt_ok and initials_ok, salt_from_env=salt_ok,
          initials=with_ini["initials"], question=q, deidentified=out)

    # 7c) append-only audit trail: two sign-off saves -> two new entries; state restored afterwards
    target = pts[-1]
    tid = target["id"]
    before = call(f"/patients/{tid}/audit")[0]["entries"]
    so = target.get("signoff") or {}
    base = {"approved": bool(so.get("approved")), "doctorNote": so.get("doctorNote", ""),
            "checkedTargets": so.get("checkedTargets", []), "logNote": False}
    r1, _ = call(f"/patients/{tid}/signoff", {**base, "signedBy": "smoke_test_batch3"}, method="PUT")
    r2, _ = call(f"/patients/{tid}/signoff", {**base, "signedBy": so.get("signedBy") or "smoke_test_batch3 (restore)"}, method="PUT")
    after = call(f"/patients/{tid}/audit")[0]["entries"]
    new_ids = {e["event_id"] for e in after} - {e["event_id"] for e in before}
    kept_old = {e["event_id"] for e in before} <= {e["event_id"] for e in after} or len(before) >= 100
    check("audit_trail_append_only",
          len(after) - len(before) == 2 or (len(before) >= 100 and len(new_ids) == 2),
          patient=tid, entries_before=len(before), entries_after=len(after), new_entries=len(new_ids),
          old_entries_kept=kept_old, first_new=r1["auditEntry"]["action"], actor=r1["auditEntry"]["actor"],
          actor_verified=r1["auditEntry"]["actorVerified"], has_model_snapshot="modelRiskPct" in r1["auditEntry"]["details"])

    # 7d) a client cannot store a message labelled as an AI answer
    try:
        call(f"/patients/{tid}/chat", {"messages": [{"sender": "ai", "author": "forged", "text": "forged"}]})
        forged_status = 200
    except urllib.error.HTTPError as e:
        forged_status = e.code
    check("chat_rejects_client_ai_messages", forged_status == 422, http_status=forged_status)

    # 7e) summary polling endpoint never waits for the LLM
    sm, t_sm = call(f"/patients/{pid}/summary")
    check("summary_poll_endpoint", t_sm < 3000 and {"executiveSummary", "summarySource", "pending", "vitals"} <= set(sm),
          http_ms=t_sm, summary_source=sm.get("summarySource"), pending=sm.get("pending"))

    # 8) graceful degradation: simulated HTTP 503 on every LLM call (in-process, no network)
    import llm_client
    real_chat, real_chat_meta = llm_client.chat, llm_client.chat_with_meta  # summary uses chat, Q&A chat_with_meta

    def fail(*a, **k):
        e = llm_client.LLMError("HTTP 503: simulated overload")
        e.http_status = 503
        raise e

    import router
    router.warmup(background=False)  # load the embedding model first so the timing below is the fallback path only
    llm_client.chat = llm_client.chat_with_meta = fail
    try:
        t0 = time.perf_counter()
        ans = re_.route_and_answer(pts[0], "What should I prioritise at the bedside in the next hour?")
        t_fb = round((time.perf_counter() - t0) * 1000, 1)
        re_._summary_cache.clear()
        re_._last_failure[0] = 0
        raw = {k: pts[0][k] for k in ("id", "name", "age", "gender", "bed", "initials")}
        raw.update(vitals=pts[0]["vitals"], default_vitals=pts[0]["defaultVitals"])
        t0 = time.perf_counter()
        built = re_.build_patient(raw, llm_summary="sync")
        t_build = round((time.perf_counter() - t0) * 1000, 1)
    finally:
        llm_client.chat, llm_client.chat_with_meta = real_chat, real_chat_meta
    check("llm_503_graceful_fallback", ("llmFallback" in ans["route"]) and built["ml"]["label"] and built["llmReport"]["summarySource"] == "template",
          chat_path=ans["author"], chat_ms=t_fb, build_patient_ms=t_build, prediction=built["ml"]["label"],
          summary_source=built["llmReport"]["summarySource"], note=built["llmReport"].get("llmNote"))

    rep["passed"] = sum(c["pass"] for c in C.values())
    rep["total"] = len(C)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n{rep['passed']}/{rep['total']} checks passed -> {OUT}")


if __name__ == "__main__":
    main()
