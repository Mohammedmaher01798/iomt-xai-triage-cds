"""
Config C (T_LLM) latency benchmark only. Merges into the existing results/tier2_latency.json, so the
finalized Config A / Config B / KernelSHAP numbers (5,300 samples on XGBoost) are left untouched.

Per call (timed with time.perf_counter()):
  Config C end-to-end = feature build + predict_proba + TreeSHAP + prompt build + streaming LLM summary
  TTFT                = request sent -> first content token
  total generation    = request sent -> end of stream
  HTTP header time    = request sent -> response headers
  network RTT         = TCP connect to the provider host (separate, 20 samples)
  prompt / completion tokens as reported by the provider

Protocol: 1 warm-up call (not counted), then RECORDS x ITERS real calls on held-out TEST records
(the executive-summary prompt the app uses, built from the frozen XGBoost output), DELAY seconds between
calls; HTTP 429 is retried with backoff and counted, never included in the statistics.

Run: python eval_latency_llm.py [--records 10] [--iters 3] [--delay 2]
"""

from __future__ import annotations

import argparse
import csv
import json
import time
import tracemalloc

import joblib
import numpy as np
import shap

import eval_common as ec
import llm_client
from eval_latency import build_row, crit_shap, stats_ms, summary_messages, tcp_rtt


def pick_records(X, y, n: int) -> list:
    """Deterministic, class-balanced pick from the TEST split: Critical first, then Warning, then Normal."""
    order = []
    per = {2: (n + 2) // 3, 1: n // 3, 0: n - (n + 2) // 3 - n // 3}
    for cls in (2, 1, 0):
        order += [int(i) for i in np.where(y == cls)[0][:per[cls]]]
    return order


def one_call(model, tree, v: dict, name: str, max_retries: int = 4):
    """Returns (config_c_seconds, result, n_429). Retries 429 with exponential backoff."""
    n429 = 0
    for attempt in range(max_retries + 1):
        t = time.perf_counter()
        rr = build_row(v)
        pr = model.predict_proba(rr)[0]
        sv = crit_shap(tree.shap_values(rr), int(np.argmax(pr)))
        msgs = summary_messages(v, pr, sv, name)
        try:
            res = llm_client.chat_timed(msgs, max_tokens=350, timeout=90)
            res["prompt_chars"] = sum(len(m["content"]) for m in msgs)
            return time.perf_counter() - t, res, n429
        except llm_client.LLMError as e:
            if getattr(e, "http_status", None) == 429 and attempt < max_retries:
                n429 += 1
                time.sleep(5 * 2 ** attempt)
                continue
            raise
    raise llm_client.LLMError("unreachable")


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", type=int, default=10)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--delay", type=float, default=2.0)
    args = ap.parse_args(argv)

    path = ec.RESULTS_DIR / "tier2_latency.json"
    out = json.loads(path.read_text(encoding="utf-8"))
    frozen = joblib.load(ec.FROZEN_PATH)
    model, name = frozen["model"], frozen["name"]
    if out["predictor"] != name:
        raise SystemExit(f"tier2_latency.json was measured on {out['predictor']}, frozen predictor is {name}: re-run eval_latency.py")
    if not llm_client.is_configured():
        raise SystemExit("LLM_API_KEY is not set")
    _, base, llm_model = llm_client._cfg()

    s = ec.load_splits()
    tree = shap.TreeExplainer(model)
    idx = pick_records(s["X_test"], s["y_test"], args.records)
    recs = [{f: float(s["X_test"].iloc[i][f]) for f in ("SBP", "DBP", "HR", "Temperature")} for i in idx]
    print(f"[configC] model={llm_model} predictor={name} records={len(recs)} x iters={args.iters} delay={args.delay}s")

    rtt = tcp_rtt(base)
    print("[configC] warm-up call ...")
    one_call(model, tree, recs[0], name)
    time.sleep(args.delay)

    cfgC, ttft, total, headers, ptok, ctok, pchars, calls, errors = [], [], [], [], [], [], [], [], []
    n429_total = 0
    for k in range(args.iters):
        for j, v in enumerate(recs):
            try:
                c, res, n429 = one_call(model, tree, v, name)
                n429_total += n429
                cfgC.append(c); total.append(res["total_s"]); headers.append(res["headers_s"])
                if res["ttft_s"] is not None:
                    ttft.append(res["ttft_s"])
                u = res.get("usage") or {}
                if u.get("prompt_tokens") is not None:
                    ptok.append(u["prompt_tokens"])
                if u.get("completion_tokens") is not None:
                    ctok.append(u["completion_tokens"])
                pchars.append(res["prompt_chars"])
                calls.append({"record_test_index": idx[j], "true_class": int(s["y_test"][idx[j]]), "iter": k + 1,
                              "config_c_ms": round(c * 1000, 1),
                              "ttft_ms": round(res["ttft_s"] * 1000, 1) if res["ttft_s"] is not None else None,
                              "total_ms": round(res["total_s"] * 1000, 1), "prompt_tokens": u.get("prompt_tokens"),
                              "completion_tokens": u.get("completion_tokens"), "chars_out": len(res["text"])})
                print(f"[configC]   call {len(calls):>2}: TTFT {calls[-1]['ttft_ms']} ms, total {calls[-1]['total_ms']} ms, "
                      f"tokens {u.get('prompt_tokens')}/{u.get('completion_tokens')}")
            except llm_client.LLMError as e:
                errors.append({"record_test_index": idx[j], "iter": k + 1, "error": " ".join(str(e).split())[:200],
                               "http_status": getattr(e, "http_status", None)})
                print(f"[configC]   call failed: {errors[-1]['error'][:120]}")
            time.sleep(args.delay)

    # peak memory of the LLM stage (one extra call under tracemalloc, not in the timing stats)
    tracemalloc.start()
    try:
        one_call(model, tree, recs[0], name)
        _, peak = tracemalloc.get_traced_memory()
        mem = {"tracemalloc_peak_kb": round(peak / 1024, 1), "note": "one extra call, full Config C path"}
    except llm_client.LLMError as e:
        mem = {"error": str(e)[:200]}
    finally:
        tracemalloc.stop()

    tok = lambda a: ({"median": float(np.median(a)), "min": int(min(a)), "max": int(max(a)), "n": len(a)} if a else None)
    sample = one_example = calls[0] if calls else None
    llm = {
        "provider_base_url": base, "model": llm_model, "configured": True, "measured": bool(total),
        "status": "measured" if total else "failed", "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "protocol": {"warmup_calls": 1, "records": len(recs), "iterations_per_record": args.iters,
                     "successful_calls": len(total), "delay_between_calls_s": args.delay,
                     "record_selection": "class-balanced deterministic pick from the TEST split (Critical, Warning, Normal)",
                     "prompt": "report_engine.SYSTEM_PROMPT + executive-summary instruction, frozen XGBoost output + TreeSHAP",
                     "max_tokens": 350, "streaming": True,
                     "deviation_from_protocol": f"{len(total)} calls instead of 100 per record (provider cost / rate limits)"},
        "network_rtt": rtt,
        "TTFT": stats_ms(ttft), "total_generation": stats_ms(total), "http_header_time": stats_ms(headers),
        "prompt_tokens_reported": tok(ptok), "completion_tokens_reported": tok(ctok),
        "prompt_chars": tok(pchars),
        "http_429_retries": n429_total, "errors": errors, "n_errors": len(errors),
        "peak_memory": mem, "calls": calls,
    }
    out["llm"] = llm
    out["configs"]["C_AI_XAI_LLM"] = ({"components": "feature build + predict_proba + TreeSHAP + prompt build + streaming LLM summary",
                                       "measured": True, "model": llm_model, **stats_ms(cfgC)}
                                      if cfgC else {"components": "Config B + LLM", "measured": False, "status": "failed",
                                                    "reason": errors[0]["error"] if errors else "no successful calls"})
    out["overhead_vs_ConfigA_median_ms"]["C_minus_B"] = (round(out["configs"]["C_AI_XAI_LLM"]["median_ms"]
                                                               - out["configs"]["B_AI_XAI"]["median_ms"], 4) if cfgC else None)
    out["peak_memory"]["ConfigC_LLM"] = mem
    out["protocol"]["config_c"] = "measured separately by eval_latency_llm.py; Config A/B/stages untouched"
    ec.write_json("tier2_latency.json", out)

    # rewrite the summary CSV from the merged JSON
    with open(ec.RESULTS_DIR / "tier2_latency_summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["row", "n", "median_ms", "q1_ms", "q3_ms", "iqr_ms", "p95_ms", "mean_ms", "tracemalloc_peak_kb", "note"])
        row = lambda lbl, st, m, note: w.writerow([lbl, st.get("n"), st.get("median_ms"), st.get("q1_ms"), st.get("q3_ms"),
                                                   st.get("iqr_ms"), st.get("p95_ms"), st.get("mean_ms"), m, note])
        for k, st in out["stages"].items():
            row(k, st, out["peak_memory"].get(k, {}).get("tracemalloc_peak_kb"), out["predictor"])
        memk = {"A_AI_only": "ConfigA", "B_AI_XAI": "ConfigB", "C_AI_XAI_LLM": "ConfigC_LLM"}
        for k, st in out["configs"].items():
            row(f"Config_{k}", st, out["peak_memory"].get(memk[k], {}).get("tracemalloc_peak_kb"), st.get("components", ""))
        for k in ("TTFT", "total_generation", "http_header_time"):
            if llm[k].get("n"):
                row(f"LLM_{k}", llm[k], "", llm_model)
        if rtt.get("n"):
            row("LLM_network_RTT_tcp", rtt, "", rtt["method"])
        for k in ("prompt_tokens_reported", "completion_tokens_reported"):
            if llm[k]:
                w.writerow([f"LLM_{k}", llm[k]["n"], llm[k]["median"], "", "", "", "", "", "", f"min {llm[k]['min']} max {llm[k]['max']}"])

    c = out["configs"]
    print(f"\n=== Config C (T_LLM) — {llm_model}, predictor {name}, {len(total)} calls, {len(errors)} errors, "
          f"{n429_total} x 429 retries ===")
    for lbl, st in (("Config A", c["A_AI_only"]), ("Config B", c["B_AI_XAI"]), ("Config C", c["C_AI_XAI_LLM"]),
                    ("TTFT", llm["TTFT"]), ("LLM total", llm["total_generation"]), ("HTTP headers", llm["http_header_time"]),
                    ("Network RTT", rtt)):
        if st.get("n"):
            print(f"{lbl:<13} n={st['n']:<5} median {st['median_ms']:>10.1f} ms  IQR {st['iqr_ms']:>8.1f}  P95 {st['p95_ms']:>10.1f}")
    print(f"Prompt tokens {llm['prompt_tokens_reported']} | completion tokens {llm['completion_tokens_reported']}")
    print(f"Peak memory (Config C path): {mem}")
    print(f"Consistency: predictor in tier2_latency.json = {out['predictor']}, frozen = {name}, "
          f"Config A/B n = {c['A_AI_only']['n']}/{c['B_AI_XAI']['n']} (unchanged)")
    return out


if __name__ == "__main__":
    main()
