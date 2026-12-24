"""
Grounding audit of the 3-line summaries on the v2 screens, against the LIVE backend (127.0.0.1:8000).

Same automated checks as llm_grounding_audit.py (numbers, terms, citations), applied to the text shown on the
screen after the shape check. Separate from the audit in the paper: it writes reports/llm_brief_audit.json only.
It reads the summaries the backend has already written, so it makes no LLM call of its own.

Run (backend running, list opened once):  python llm_brief_audit.py
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

from llm_grounding_audit import allowed_numbers, audit_text, call

OUT = Path(__file__).resolve().parent / "reports" / "llm_brief_audit.json"


def main():
    import report_engine as re_

    items = []
    beds = [p for p in call("/patients?brief=true")["patients"] if p["v2"]["sensor"]["status"] == "live"]
    end = time.time() + 150  # rate limits: the backend pauses 60 s after a refused call
    while beds and time.time() < end:
        for p in list(beds):
            b = call(f"/patients/{p['id']}/brief")["brief"]
            if b["pending"]:
                continue
            beds.remove(p)
            item = {"id": p["id"], "scenario": p["scenarioId"], "source": b["source"], "lines": b["lines"]}
            if b["source"].startswith("llm:"):
                payload = json.loads(re_._llm_context(p))
                payload["check"] = re_._brief_check_data(p)
                system = "\n".join(m["content"] for m in re_.build_brief_messages(p)[:2])
                tags = {e["tag"].strip("[]") for e in payload["evidence"]}
                text = "\n".join(x["text"] + "".join(f" [{t}]" for t in x["tags"]) + ("." if x["text"][-1:] not in ".!?" else "")
                                 for x in b["lines"])
                item.update(audit_text(text, p, payload, allowed_numbers(payload, system), tags))
            items.append(item)
        time.sleep(4)
    items += [{"id": p["id"], "scenario": p["scenarioId"], "source": "pending"} for p in beds]
    llm = [i for i in items if i["source"].startswith("llm:")]
    rep = {"run_at": datetime.now(timezone.utc).isoformat(), "beds_with_signal": len(items), "llm_texts": len(llm),
           "llm_texts_without_flags": sum(not i["flags"] for i in llm), "items": items}
    OUT.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print({k: rep[k] for k in ("beds_with_signal", "llm_texts", "llm_texts_without_flags")})
    for i in items:
        print(i["scenario"], i["source"], [f["type"] for f in i.get("flags", [])])
        for x in i.get("lines", []):
            print("    ", x["label"], "|", x["text"], x["tags"])


if __name__ == "__main__":
    main()
