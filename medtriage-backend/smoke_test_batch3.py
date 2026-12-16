"""
Batch 3 end-to-end smoke test (live backend on 127.0.0.1:8000 + in-process checks).

Checks: live model == frozen predictor, prediction + TreeSHAP additivity, evidence store
consistency, /api/evaluation == results/*.json, hybrid router paths, chat (deterministic + LLM),
PII-free outbound prompts for every patient, graceful LLM degradation (simulated HTTP 503).

Writes reports/batch3_smoke_test.json. Does NOT touch results/ and makes at most 2 LLM calls.
Run:  python smoke_test_batch3.py
"""

from __future__ import annotations

import json
import time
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
    vit = [dict(sbp=float(rng.integers(80, 200)), dbp=float(rng.integers(45, 125)), hr=float(rng.integers(45, 140)),
                spo2=95.0, temp=float(np.round(rng.uniform(35.5, 39.5), 1))) for _ in range(20)]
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

    # 2) prediction + TreeSHAP additivity on a crisis reading
    crisis = dict(sbp=190, dbp=125, hr=118, spo2=93, temp=38.2)
    pr, t_pred = call("/predict", crisis)
    add = abs(pr["baseValue"] + sum(s["shap"] for s in pr["shap"]) - pr["fx"])
    check("predict_treeshap", add < 1e-3, label=pr["label"], probs=pr["probabilities"], fx=pr["fx"],
          additivity_error=round(add, 6), top_feature=pr["shap"][0]["feature"], http_ms=t_pred)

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

    # 7) PII-free outbound prompts (every patient; summary + chat prompt with a history that names the patient)
    import report_engine as re_
    leaks = {}
    for p in pts:
        hist = [{"sender": "doctor", "text": f"Check {p['name']} in {p['bed']} (#{p['id']})"},
                {"sender": "ai", "text": f"• Physician note recorded for {p['name']} (#{p['id']})"}]
        for msgs in (re_.build_llm_messages(p), re_.build_llm_messages(p, f"How is {p['name'].split()[0]} doing?", hist)):
            found = re_.contains_pii(msgs, p)
            if found:
                leaks[p["id"]] = found
    check("llm_prompts_pii_free", not leaks, patients=len(pts), leaks=leaks,
          example_patient_field=json.loads(re_._llm_context(pts[0]))["patient_id"])

    # 8) graceful degradation: simulated HTTP 503 on every LLM call (in-process, no network)
    import llm_client
    real_chat = llm_client.chat

    def fail(*a, **k):
        e = llm_client.LLMError("HTTP 503: simulated overload")
        e.http_status = 503
        raise e

    import router
    router.warmup(background=False)  # load the embedding model first so the timing below is the fallback path only
    llm_client.chat = fail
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
        llm_client.chat = real_chat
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
