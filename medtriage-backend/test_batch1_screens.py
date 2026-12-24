"""
Checks for the v2 screens, Batch 1 (live backend on 127.0.0.1:8000 + in-process checks). No LLM call is made here
except the background 3-line summaries that the running backend starts by itself.

It writes target answers and signatures, so it only runs against a separate test database:
    $env:MONGO_DB_NAME = "medtriage_v2_check"; python -m uvicorn main:app --host 127.0.0.1 --port 8000
    python test_batch1_screens.py
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request

API = "http://127.0.0.1:8000/api"
results = []


def call(path, body=None, method=None):
    req = urllib.request.Request(API + path, data=None if body is None else json.dumps(body).encode(),
                                 method=method or ("PUT" if body is not None else "GET"),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode() or "{}")


def check(name, ok, info=""):
    results.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {info}")


def main():
    health = call("/health")[1]
    if "check" not in health["database"]:
        sys.exit(f"Refused: the backend uses '{health['database']}'. Start it with MONGO_DB_NAME=medtriage_v2_check.")

    import report_engine as re_
    import thresholds
    from ml_model import get_model
    from synthetic_scenarios import DEMO_BED_SCENARIOS, SCENARIOS, guideline_label

    pts = call("/patients?brief=true")[1]["patients"]
    by = {p["scenarioId"]: p for p in pts}

    # 1) data: eight synthetic beds, the paper's four unchanged
    check("eight_synthetic_beds", len(pts) == 8 and all((p["scenarioId"] or "").startswith("SYN-") for p in pts))
    check("paper_scenarios_unchanged", [s["id"] for s in SCENARIOS] == ["SYN-CRISIS", "SYN-SHOCK", "SYN-STAGE2", "SYN-STABLE"]
          and len(call("/scenarios")[1]["scenarios"]) == 4 and len(DEMO_BED_SCENARIOS) == 4)

    # 2) list order and groups come from the guideline check, never from the model
    groups = [p["v2"]["group"] for p in pts]
    order = ["act_now", "check_soon", "steady"]
    check("grouped_and_ordered", groups == sorted(groups, key=order.index), [f"{p['v2']['bed']}:{p['v2']['group']}" for p in pts])
    check("guideline_matches_shared_rule", all(p["v2"]["guideline"]["label"] == guideline_label(p["vitals"]) for p in pts))
    want = {"critical": "act_now", "warning": "check_soon", "normal": "steady"}
    check("group_follows_guideline", all(p["v2"]["group"] == want[p["v2"]["guideline"]["label"].lower()]
                                         for p in pts if p["v2"]["sensor"]["status"] == "live"))

    # 3) the model output is untouched and shown as a separate signal
    same = True
    for p in pts:
        ml = get_model().predict_and_explain(p["vitals"]["sbp"], p["vitals"]["dbp"], p["vitals"]["hr"], p["vitals"]["spo2"], p["vitals"]["temp"])
        same &= ml["label"] == p["v2"]["model"]["label"] == p["ml"]["label"] and ml["shap"] == p["ml"]["shap"]
    check("model_and_shap_untouched", same)
    check("differs_flag", all(p["v2"]["differs"] == (p["v2"]["guideline"]["label"] != p["ml"]["label"]) for p in pts)
          and by["SYN-SHOCK"]["v2"]["differs"] and by["SYN-STAGE2"]["v2"]["differs"] and not by["SYN-CRISIS"]["v2"]["differs"])

    # 4) SHAP table: Omega and both ranges of a row belong to the level of the current reading
    ok_rows = ok_mean = True
    for p in pts:
        for r in p["v2"]["shap"]["rows"]:
            src = [get_model().ai_ranges[r["level"]][x["vital"]] for x in r["ranges"]]
            ok_rows &= r["level"].lower() == r["tier"]
            ok_rows &= all(x["q25"] == s["q25"] and x["q75"] == s["q75"] and x["omega"] == s["omega"]
                           and x["guideline"] == thresholds.bound_text(x["vital"], r["level"]) for x, s in zip(r["ranges"], src))
            ok_rows &= abs(r["omega"] - sum(s["omega"] for s in src) / len(src)) < 1e-4
        badge = next(b for b in p["llmReport"]["citationBadges"] if "Ω" in b)
        ok_mean &= badge.endswith(f"= {p['v2']['shap']['meanOmega']:.2f}")
    check("omega_rows_same_class_as_ranges", ok_rows)
    check("mean_omega_equals_report_badge", ok_mean)
    f = by["SYN-SHOCK"]["v2"]["shap"]
    check("shock_mean_omega_033", f"{f['meanOmega']:.2f}" == "0.33", f"mean of {f['meanOmegaOf']}")

    # 5) sensor feed
    feed = call("/feed")[1]
    off = [k for k, b in feed["beds"].items() if b["sensor"]["status"] != "live"]
    check("one_bed_without_signal", off == [by["SYN-NOSIGNAL"]["id"]] and "simulated" in feed["source"])
    nos = by["SYN-NOSIGNAL"]
    check("no_signal_goes_to_check_soon", nos["v2"]["group"] == "check_soon" and nos["v2"]["brief"]["source"] == "template")
    st, _ = call(f"/patients/{nos['id']}/targets/s1", {"answer": "agree", "readingKey": nos["v2"]["readingKey"]})
    check("no_signal_report_is_locked", st == 409)

    # 6) targets, approve lock, override, reopening
    p = by["SYN-SHOCK"]
    pid, key = p["id"], p["v2"]["readingKey"]
    ids = [t["id"] for t in p["v2"]["targets"]]
    # start clean even when this test already ran on the database: an answer on another reading drops the old ones
    other = call(f"/patients/{pid}/vitals", dict(p["vitals"], hr=p["vitals"]["hr"] - 2))[1]["patient"]["v2"]["readingKey"]
    call(f"/patients/{pid}/targets/{ids[0]}", {"answer": "agree", "readingKey": other, "by": "test"})
    call(f"/patients/{pid}/reset", {}, "POST")
    check("bedside_check_first", p["v2"]["targets"][0]["title"] == "Bedside check" and all(t["title"] and t["text"] for q in pts for t in q["v2"]["targets"]))
    call(f"/patients/{pid}/targets/{ids[0]}", {"answer": "agree", "readingKey": key, "by": "test"})
    st, _ = call(f"/patients/{pid}/decision", {"decision": "approved", "readingKey": key, "by": "test"})
    check("approve_locked_until_all_answered", st == 409)
    st, _ = call(f"/patients/{pid}/signoff", {"approved": True, "signedBy": "test"})
    check("old_signoff_endpoint_has_the_same_lock", st == 409)
    for t in ids[1:]:
        call(f"/patients/{pid}/targets/{t}", {"answer": "not_suitable", "readingKey": key, "by": "test"})
    s = call(f"/patients/{pid}")[1]["patient"]["v2"]["signoff"]
    check("answers_saved", s["answers"] == {ids[0]: "agree", **{t: "not_suitable" for t in ids[1:]}} and s["answered"] == s["total"])
    st, r = call(f"/patients/{pid}/decision", {"decision": "approved", "readingKey": key, "by": "test"})
    check("approve_opens_after_all_answers", st == 200 and r["patient"]["v2"]["signoff"]["decision"] == "approved")
    r = call(f"/patients/{pid}/targets/{ids[0]}", {"answer": "not_suitable", "readingKey": key, "by": "test"})[1]
    check("changed_answer_reopens", r["patient"]["v2"]["signoff"]["decision"] is None)
    check("override_needs_a_reason", call(f"/patients/{pid}/decision", {"decision": "overridden", "readingKey": key})[0] == 422)
    r = call(f"/patients/{pid}/decision", {"decision": "overridden", "reason": "test reason", "readingKey": key, "by": "test"})[1]
    check("override_saved", r["patient"]["v2"]["signoff"]["reason"] == "test reason" and not r["patient"]["signoff"]["approved"])
    acts = [e["action"] for e in call(f"/patients/{pid}/audit")[1]["entries"]]
    check("audit_has_every_step", acts[0] == "report_overridden" and "report_approved" in acts and acts.count("target_answered") >= 4)

    # 7) another reading: the earlier signature and answers do not carry over
    v = dict(p["vitals"], hr=p["vitals"]["hr"] - 1)
    new = call(f"/patients/{pid}/vitals", v)[1]["patient"]["v2"]["signoff"]
    check("new_reading_needs_new_answers", new["answered"] == 0 and new["decision"] is None and new["earlierSignature"])
    check("old_reading_is_rejected", call(f"/patients/{pid}/targets/s1", {"answer": "agree", "readingKey": key})[0] == 409)
    call(f"/patients/{pid}/reset", {}, "POST")

    # 8) 3-line summary: the prompts of the paper are untouched, the reply is checked before it is shown
    import hashlib
    h = hashlib.sha256((re_.SYSTEM_PROMPT + re_.GROUNDING_RULES + re_.build_llm_messages(p)[2]["content"].split("\n\n")[-1]).encode()).hexdigest()
    check("paper_prompts_unchanged", h == PAPER_PROMPT_SHA256, h[:12])
    check("brief_prompt_has_no_identifiers", not any(re_.contains_pii(re_.build_brief_messages(q), q) for q in pts))
    good = "Now: BP 84/50 is past a critical limit [NEWS2 (RCP 2017)].\nAI model: It says Normal, which does not fit.\nFirst step: Check the cuff, then aim for MAP 73."
    check("brief_parser", re_.parse_brief(good, p)[0] is not None
          and re_.parse_brief(good + "\nA clinician must verify.", p)[0] is None
          and re_.parse_brief(good.replace("84/50", "81/50"), p)[0] is None
          and re_.parse_brief(good.replace("Normal", "Critical"), p)[0] is None
          and re_.parse_brief(good.replace("does not fit", "fits"), p)[0] is None
          and re_.parse_brief("One paragraph.", p)[0] is None)
    bare = "SBP is 84.0 and HR is 128.0 [SSC 2021], [NEWS2 (RCP 2017)].\nThe predicted class is Normal, which does not fit.\nCheck the cuff (Hypothetical model risk: 13% → 38% ↑)."
    lines = re_.parse_brief(bare, p)[0]
    check("brief_without_labels", lines and lines[0]["text"] == "SBP is 84 and HR is 128." and lines[2]["text"] == "Check the cuff."
          and lines[0]["tags"] == ["NEWS2 (RCP 2017)", "SSC 2021"], lines)

    print(f"\n{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


# SYSTEM_PROMPT + GROUNDING_RULES + executive-summary instruction, as used for the results in the paper
PAPER_PROMPT_SHA256 = "36a997849c4d07b9ffedb10fbe6d572737e7917673fcdf026e58e82ee0833da3"

if __name__ == "__main__":
    main()
