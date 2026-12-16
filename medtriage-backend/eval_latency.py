"""
Task 4: Tier 2 system-level latency and overhead benchmark (paper Section 4.3.2).

Stages, timed with time.perf_counter() on the frozen predictor (results/frozen_predictor.joblib):
  T_pred        model inference (predict_proba on one record)
  T_TreeSHAP    shap.TreeExplainer.shap_values on one record
  T_KernelSHAP  shap.KernelExplainer (k-means(10) background, nsamples="auto") on one record
  T_LLM         streaming chat completion of the executive-summary prompt: time-to-first-token (TTFT),
                total generation time, HTTP header time, plus prompt token count
  Network RTT   TCP connect time to the LLM host (reported separately for the hosted API)

Configurations (stage-cumulative, all on the same predictor and records, timed end-to-end per iteration):
  Config A  AI only          = feature build + T_pred
  Config B  AI + XAI         = Config A + TreeSHAP attribution
  Config C  AI + XAI + LLM   = Config B + prompt build + LLM summary (only if the provider answers)

Protocol: WARMUP runs, then ITERS repeated runs per held-out TEST record. Reported: median, Q1, Q3, IQR,
P95, mean (ms). Peak memory per module: tracemalloc (Python heap) and process RSS growth (psutil), measured
in separate passes so the tracer does not distort the timings. Hardware / software specs are logged.

Run: python eval_latency.py [--iters 100] [--kernel-iters 100] [--llm-records 5] [--llm-iters 3]
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import socket
import time
import tracemalloc
from urllib.parse import urlparse

import joblib
import numpy as np
import pandas as pd
import psutil

import eval_common as ec
import llm_client
from ml_model import CLASS_NAMES, FEATURE_INFO

WARMUP = 10


def stats_ms(samples_s) -> dict:
    a = np.asarray(samples_s, dtype=float) * 1000.0
    if a.size == 0:
        return {"n": 0}
    q1, med, q3, p95 = np.percentile(a, [25, 50, 75, 95])
    return {"n": int(a.size), "median_ms": round(med, 4), "q1_ms": round(q1, 4), "q3_ms": round(q3, 4),
            "iqr_ms": round(q3 - q1, 4), "p95_ms": round(p95, 4), "mean_ms": round(float(a.mean()), 4),
            "min_ms": round(float(a.min()), 4), "max_ms": round(float(a.max()), 4)}


def build_row(v: dict) -> pd.DataFrame:
    sbp, dbp = v["SBP"], v["DBP"]
    return pd.DataFrame([{"SBP": sbp, "DBP": dbp, "HR": v["HR"], "Temperature": v["Temperature"],
                          "MAP": dbp + (sbp - dbp) / 3, "PP": sbp - dbp}], columns=ec.FEATURES)


def crit_shap(sv, cls: int) -> np.ndarray:
    sv = np.stack(sv, axis=-1) if isinstance(sv, list) else np.asarray(sv)
    return sv[0, :, cls] if sv.ndim == 3 else sv[0]


def summary_messages(v: dict, probs: np.ndarray, shap_vec: np.ndarray, model_name: str) -> list:
    """Same system prompt and instruction as report_engine._generate_summary, with the frozen model's output."""
    import report_engine

    pred = int(np.argmax(probs))
    ctx = {
        "vitals": {k: v[k] for k in ("SBP", "DBP", "HR", "Temperature")},
        "derived": {"MAP": round(v["DBP"] + (v["SBP"] - v["DBP"]) / 3, 1), "PP": v["SBP"] - v["DBP"]},
        "model": {"name": model_name, "prediction": CLASS_NAMES[pred],
                  "probabilities": {CLASS_NAMES[i]: round(float(p), 4) for i, p in enumerate(probs)},
                  "shap": {f: round(float(s), 4) for f, s in zip(ec.FEATURES, shap_vec)}},
        "feature_units": {f: FEATURE_INFO[f]["unit"] for f in ec.FEATURES},
    }
    return [
        {"role": "system", "content": report_engine.SYSTEM_PROMPT},
        {"role": "user", "content": "PATIENT DATA (JSON):\n" + json.dumps(ctx)
         + "\n\nWrite the EXECUTIVE CLINICAL SUMMARY of the triage report as ONE paragraph of 3-5 sentences "
           "(no bullets here): triage class and probability, the main TreeSHAP drivers with their "
           "values, the guideline threshold that applies, and the immediate priority."},
    ]


def tcp_rtt(base_url: str, n: int = 20) -> dict:
    u = urlparse(base_url)
    host, port = u.hostname, u.port or (443 if u.scheme == "https" else 80)
    out, err = [], None
    for _ in range(n):
        t = time.perf_counter()
        try:
            with socket.create_connection((host, port), timeout=5):
                out.append(time.perf_counter() - t)
        except OSError as e:
            err = str(e)
    r = {"method": f"TCP connect to {host}:{port}", **stats_ms(out)}
    if err:
        r["error"] = err
    return r


def peak_memory(fn, n: int = 20) -> dict:
    """Python-heap peak (tracemalloc) and RSS growth while running fn n times."""
    gc.collect()
    proc = psutil.Process()
    rss0 = proc.memory_info().rss
    tracemalloc.start()
    tracemalloc.reset_peak()
    rss_peak = rss0
    for _ in range(n):
        fn()
        rss_peak = max(rss_peak, proc.memory_info().rss)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {"tracemalloc_peak_kb": round(peak / 1024, 1), "rss_growth_kb": round((rss_peak - rss0) / 1024, 1),
            "rss_mb": round(rss_peak / 1024 ** 2, 1)}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--kernel-iters", type=int, default=100)
    ap.add_argument("--llm-records", type=int, default=5)
    ap.add_argument("--llm-iters", type=int, default=3)
    ap.add_argument("--skip-llm", action="store_true", help="mark Config C as pending; make no LLM calls")
    args = ap.parse_args(argv)

    import shap

    t_start = time.time()
    proc = psutil.Process()
    specs = ec.hardware_software_specs()
    specs["system_cpu_percent_at_start"] = psutil.cpu_percent(interval=1.0)

    rss_before = proc.memory_info().rss
    frozen = joblib.load(ec.FROZEN_PATH)
    model, name = frozen["model"], frozen["name"]
    rss_model = proc.memory_info().rss
    s = ec.load_splits()
    tree = shap.TreeExplainer(model)
    rss_tree = proc.memory_info().rss
    kern = shap.KernelExplainer(lambda A: model.predict_proba(pd.DataFrame(A, columns=ec.FEATURES))[:, ec.CRITICAL],
                                shap.kmeans(s["X_train"].to_numpy(), 10))
    rss_kern = proc.memory_info().rss
    load_mem = {"predictor_load_rss_kb": round((rss_model - rss_before) / 1024, 1),
                "treeshap_init_rss_kb": round((rss_tree - rss_model) / 1024, 1),
                "kernelshap_init_rss_kb": round((rss_kern - rss_tree) / 1024, 1)}

    records = [{f: float(x) for f, x in r.items()} for r in s["X_test"][["SBP", "DBP", "HR", "Temperature"]].to_dict("records")]
    rows = [build_row(v) for v in records]
    print(f"[tier2] predictor={name}, {len(records)} test records, warm-up={WARMUP}, iters={args.iters}, "
          f"KernelSHAP iters={args.kernel_iters}")

    # warm-up
    for _ in range(WARMUP):
        for r in rows[:3]:
            model.predict_proba(r)
            tree.shap_values(r)
            kern.shap_values(r.to_numpy(), nsamples="auto", silent=True)

    T = {k: [] for k in ("T_pred", "T_TreeSHAP", "T_KernelSHAP", "ConfigA", "ConfigB")}
    per_record_median = {k: [] for k in T}
    gc.disable()
    try:
        for i, (v, r) in enumerate(zip(records, rows)):
            loc = {k: [] for k in T}
            for _ in range(args.iters):
                t = time.perf_counter(); model.predict_proba(r); loc["T_pred"].append(time.perf_counter() - t)
                t = time.perf_counter(); tree.shap_values(r); loc["T_TreeSHAP"].append(time.perf_counter() - t)
                t = time.perf_counter(); model.predict_proba(build_row(v)); loc["ConfigA"].append(time.perf_counter() - t)
                t = time.perf_counter()
                rr = build_row(v); model.predict_proba(rr); tree.shap_values(rr)
                loc["ConfigB"].append(time.perf_counter() - t)
            arr = r.to_numpy()
            for _ in range(args.kernel_iters):
                t = time.perf_counter(); kern.shap_values(arr, nsamples="auto", silent=True)
                loc["T_KernelSHAP"].append(time.perf_counter() - t)
            for k in T:
                T[k].extend(loc[k])
                if loc[k]:
                    per_record_median[k].append(float(np.median(loc[k])))
            if (i + 1) % 10 == 0:
                print(f"[tier2]   {i + 1}/{len(records)} records")
    finally:
        gc.enable()

    # ---- peak memory per module (separate pass) ----
    r0 = rows[0]
    memory = {
        "load": load_mem,
        "T_pred": peak_memory(lambda: model.predict_proba(r0)),
        "T_TreeSHAP": peak_memory(lambda: tree.shap_values(r0)),
        "T_KernelSHAP": peak_memory(lambda: kern.shap_values(r0.to_numpy(), nsamples="auto", silent=True), n=5),
        "ConfigA": peak_memory(lambda: model.predict_proba(build_row(records[0]))),
        "ConfigB": peak_memory(lambda: (lambda rr: (model.predict_proba(rr), tree.shap_values(rr)))(build_row(records[0]))),
    }

    # ---- LLM (Config C) ----
    key_set = llm_client.is_configured()
    _, base, llm_model = llm_client._cfg()
    llm = {"provider_base_url": base, "model": llm_model, "configured": key_set,
           "network_rtt": tcp_rtt(base) if key_set else None}
    ttft, total, headers, cfgC, prompt_tokens, prompt_est, completion_tokens, errors = [], [], [], [], [], [], [], []
    if args.skip_llm:
        llm.update({"measured": False, "status": "pending",
                    "errors": [{"error": "PENDING: LLM provider not available yet (HTTP 403 billing); run "
                                         "eval_latency.py without --skip-llm once the key/provider is fixed"}]})
    elif key_set:
        llm_recs = list(range(min(args.llm_records, len(records))))
        for i in llm_recs:
            v, r = records[i], rows[i]
            probs = model.predict_proba(r)[0]
            msgs = summary_messages(v, probs, crit_shap(tree.shap_values(r), int(np.argmax(probs))), name)
            prompt_est.append(sum(len(m["content"]) for m in msgs) / 4.0)
            for _ in range(args.llm_iters):
                t = time.perf_counter()
                try:
                    rr = build_row(v); pr = model.predict_proba(rr)[0]
                    sv = crit_shap(tree.shap_values(rr), int(np.argmax(pr)))
                    res = llm_client.chat_timed(summary_messages(v, pr, sv, name), max_tokens=350, timeout=60)
                    cfgC.append(time.perf_counter() - t)
                    total.append(res["total_s"]); headers.append(res["headers_s"])
                    if res["ttft_s"] is not None:
                        ttft.append(res["ttft_s"])
                    u = res.get("usage") or {}
                    if u.get("prompt_tokens"):
                        prompt_tokens.append(u["prompt_tokens"])
                    if u.get("completion_tokens"):
                        completion_tokens.append(u["completion_tokens"])
                except llm_client.LLMError as e:
                    errors.append({"record": i, "error": " ".join(str(e).split())[:200], "elapsed_ms": round(1000 * getattr(e, "elapsed_s", 0), 1),
                                   "http_status": getattr(e, "http_status", None)})
                    if len(errors) >= 3 and not total:
                        break  # provider is refusing every call: stop, do not hammer it
            if len(errors) >= 3 and not total:
                break
        llm.update({
            "measured": bool(total),
            "records": len(llm_recs), "iterations_per_record": args.llm_iters,
            "deviation_from_protocol": "LLM calls limited to a subset (cost / provider rate limits); "
                                       "the paper protocol asks for 100 runs per record.",
            "TTFT": stats_ms(ttft), "total_generation": stats_ms(total), "http_header_time": stats_ms(headers),
            "prompt_tokens_reported": {"median": float(np.median(prompt_tokens)), "n": len(prompt_tokens)} if prompt_tokens else None,
            "prompt_tokens_estimated_chars_div_4": {"median": round(float(np.median(prompt_est)), 1),
                                                    "min": round(min(prompt_est), 1), "max": round(max(prompt_est), 1)}
            if prompt_est else None,
            "completion_tokens_reported": {"median": float(np.median(completion_tokens))} if completion_tokens else None,
            "errors": errors[:5], "n_errors": len(errors),
        })
        if errors and not total:
            llm["error_round_trip"] = stats_ms([e["elapsed_ms"] / 1000 for e in errors])
    else:
        llm.update({"measured": False, "errors": [{"error": "LLM_API_KEY not set"}]})

    configs = {
        "A_AI_only": {"components": "feature build + predict_proba", **stats_ms(T["ConfigA"])},
        "B_AI_XAI": {"components": "Config A + TreeSHAP", **stats_ms(T["ConfigB"])},
        "C_AI_XAI_LLM": ({"components": "Config B + prompt build + LLM (streaming, end-to-end)", **stats_ms(cfgC)}
                         if cfgC else {"components": "Config B + LLM", "measured": False, "status": "pending",
                                       "reason": (llm.get("errors") or [{}])[0].get("error", "LLM unavailable")}),
    }
    stages = {k: stats_ms(T[k]) for k in ("T_pred", "T_TreeSHAP", "T_KernelSHAP")}
    out = {
        "task": "Tier 2 system-level latency and overhead (Task 4)",
        "predictor": name,
        "protocol": {"records": f"held-out test split, n={len(records)}", "warmup_runs": WARMUP,
                     "iterations_per_record": args.iters, "kernelshap_iterations_per_record": args.kernel_iters,
                     "timer": "time.perf_counter()", "gc": "disabled inside timed loops",
                     "stats": "pooled over all record x iteration samples; per-record medians also given",
                     "memory": "tracemalloc = Python heap peak (native XGBoost/LightGBM/sklearn buffers are not traced); "
                               "RSS = whole-process resident set (psutil)"},
        "hardware_software": specs,
        "stages": stages,
        "configs": configs,
        "overhead_vs_ConfigA_median_ms": {
            "B_minus_A": round(configs["B_AI_XAI"]["median_ms"] - configs["A_AI_only"]["median_ms"], 4),
            "C_minus_B": round(configs["C_AI_XAI_LLM"]["median_ms"] - configs["B_AI_XAI"]["median_ms"], 4)
            if cfgC else None},
        "per_record_median_distribution": {k: stats_ms(per_record_median[k]) for k in T},
        "peak_memory": memory,
        "llm": llm,
        "runtime_s": round(time.time() - t_start, 1),
    }
    ec.write_json("tier2_latency.json", out)

    with open(ec.RESULTS_DIR / "tier2_latency_summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["row", "n", "median_ms", "q1_ms", "q3_ms", "iqr_ms", "p95_ms", "mean_ms",
                    "tracemalloc_peak_kb", "rss_growth_kb", "note"])
        for k, st in stages.items():
            m = memory.get(k, {})
            w.writerow([k, st["n"], st["median_ms"], st["q1_ms"], st["q3_ms"], st["iqr_ms"], st["p95_ms"], st["mean_ms"],
                        m.get("tracemalloc_peak_kb"), m.get("rss_growth_kb"), ""])
        for k, st in configs.items():
            mk = {"A_AI_only": "ConfigA", "B_AI_XAI": "ConfigB"}.get(k)
            m = memory.get(mk, {}) if mk else {}
            if st.get("n"):
                w.writerow([f"Config_{k}", st["n"], st["median_ms"], st["q1_ms"], st["q3_ms"], st["iqr_ms"], st["p95_ms"],
                            st["mean_ms"], m.get("tracemalloc_peak_kb"), m.get("rss_growth_kb"), st["components"]])
            else:
                w.writerow([f"Config_{k}", 0, "", "", "", "", "", "", "", "", "NOT MEASURED: " + st.get("reason", "")[:150]])
        for k in ("TTFT", "total_generation", "http_header_time"):
            st = llm.get(k) or {}
            if st.get("n"):
                w.writerow([f"LLM_{k}", st["n"], st["median_ms"], st["q1_ms"], st["q3_ms"], st["iqr_ms"], st["p95_ms"],
                            st["mean_ms"], "", "", llm_model])
        rtt = llm.get("network_rtt") or {}
        if rtt.get("n"):
            w.writerow(["LLM_network_RTT_tcp", rtt["n"], rtt["median_ms"], rtt["q1_ms"], rtt["q3_ms"], rtt["iqr_ms"],
                        rtt["p95_ms"], rtt["mean_ms"], "", "", rtt["method"]])

    print("\n=== Tier 2 latency (ms) — predictor:", name, "===")
    print(f"{'stage/config':<16}{'n':>7}{'median':>10}{'IQR':>10}{'P95':>10}   peak heap KB")
    for k, st in {**stages, **{f'Config {k[0]}': v for k, v in configs.items()}}.items():
        mk = {"Config A": "ConfigA", "Config B": "ConfigB"}.get(k, k)
        mem = memory.get(mk, {}).get("tracemalloc_peak_kb", "")
        if st.get("n"):
            print(f"{k:<16}{st['n']:>7}{st['median_ms']:>10.3f}{st['iqr_ms']:>10.3f}{st['p95_ms']:>10.3f}   {mem}")
        else:
            print(f"{k:<16}   NOT MEASURED — {st.get('reason', '')[:110]}")
    if llm.get("measured"):
        print(f"LLM {llm_model}: TTFT median {llm['TTFT'].get('median_ms')} ms, total median "
              f"{llm['total_generation'].get('median_ms')} ms")
    else:
        print(f"LLM {llm_model}: not measured ({llm.get('n_errors', 0)} failed calls). First error: "
              f"{(llm.get('errors') or [{}])[0].get('error', '')[:160]}")
    if llm.get("network_rtt", {}) and llm["network_rtt"].get("n"):
        print(f"Network RTT (TCP connect) median {llm['network_rtt']['median_ms']} ms")
    print(f"CPU: {specs['cpu_model']} | {specs['physical_cores']}C/{specs['logical_cores']}T | RAM {specs['ram_total_gb']} GB | "
          f"{specs['os']} | Python {specs['python']}")
    return out


if __name__ == "__main__":
    main()
