"""
Minimal LLM client for any OpenAI-compatible API (AgentRouter, OpenAI, Groq, DeepSeek, ...).

Configuration comes from medtriage-backend/.env (never commit that file):
    LLM_API_KEY=sk-...                       (or AGENTROUTER_API_KEY)
    LLM_BASE_URL=https://agentrouter.org/v1
    LLM_MODEL=deepseek-v4-flash

Uses only the Python standard library (no extra pip package).
If the key is missing or the call fails, callers fall back to the deterministic handlers / template text.
"""

from __future__ import annotations

import json
import re
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import List, Optional

ENV_PATH = Path(__file__).with_name(".env")


def _load_env_file(path: Path = ENV_PATH) -> None:
    """Load KEY=VALUE lines from .env into os.environ (existing env vars win)."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_env_file()


def _cfg():
    key = os.getenv("LLM_API_KEY") or os.getenv("AGENTROUTER_API_KEY") or ""
    base = (os.getenv("LLM_BASE_URL") or "https://agentrouter.org/v1").rstrip("/")
    model = os.getenv("LLM_MODEL") or "deepseek-v4-flash"
    return key, base, model


def is_configured() -> bool:
    return bool(_cfg()[0])


def model_name() -> str:
    return _cfg()[2]


class LLMError(RuntimeError):
    pass


TRANSIENT_HTTP = {408, 429, 500, 502, 503, 504}


TRUNCATION_NOTE = "_(Answer shortened at the length limit; ask a narrower question for the rest.)_"
_SENTENCE_END = re.compile(r"[.!?](?=\s|$)")  # '0.2499' has no sentence end: its '.' is followed by a digit
_BULLET = re.compile(r"\s*([*\-+]|\d+[.)])\s")
_DANGLING = re.compile(r"\s*([*\-+]|\d+[.)])?\s*(\*\*)?[^.!?]*:(\*\*)?\s*|\s*[*\-+]?\s*")


def trim_to_complete(text: str) -> str:
    """For a reply cut at the token cap (finish_reason == 'length'): keep only complete lines/sentences,
    so a number, bullet or sentence is never shown half-written, and add a visible note.
    * a cut prose paragraph is shortened to its last complete sentence
    * a cut bullet is dropped whole
    * headers/labels left with nothing under them ('* **Targets:**'), lone bullets and blank lines are dropped"""
    lines = text.rstrip().split("\n")
    last = lines.pop() if lines else ""
    ends = list(_SENTENCE_END.finditer(last))
    if ends and not _BULLET.match(last):
        lines.append(last[: ends[-1].end()].rstrip())
    while lines and _DANGLING.fullmatch(lines[-1]):
        lines.pop()
    kept = "\n".join(lines).rstrip()
    return (kept + "\n\n" + TRUNCATION_NOTE) if kept else TRUNCATION_NOTE


def chat(messages: List[dict], max_tokens: int = 500, temperature: float = 0.2, timeout: float = 30,
         retries: int = 1, backoff_s: float = 1.5) -> str:
    """One chat completion (text only); see chat_with_meta."""
    return chat_with_meta(messages, max_tokens, temperature, timeout, retries, backoff_s)["text"]


def chat_with_meta(messages: List[dict], max_tokens: int = 500, temperature: float = 0.2, timeout: float = 30,
                   retries: int = 1, backoff_s: float = 1.5) -> dict:
    """One chat completion -> {text, finish_reason, truncated}. Transient provider errors (HTTP 408/429/5xx,
    e.g. Gemini 503 'model overloaded') are retried `retries` times with a short backoff; then LLMError is
    raised so the caller can fall back to the deterministic path. The XGBoost/TreeSHAP response never waits
    on this. A reply cut at the token cap (finish_reason 'length') is trimmed to complete lines/sentences."""
    import time

    for attempt in range(retries + 1):
        try:
            text, finish = _chat_once(messages, max_tokens, temperature, timeout)
            truncated = finish == "length"
            return {"text": trim_to_complete(text) if truncated else text, "finish_reason": finish,
                    "truncated": truncated}
        except LLMError as e:
            if attempt < retries and getattr(e, "http_status", None) in TRANSIENT_HTTP:
                time.sleep(backoff_s * (attempt + 1))
                continue
            raise
    raise LLMError("unreachable")


def _chat_once(messages: List[dict], max_tokens: int, temperature: float, timeout: float) -> tuple:
    key, base, model = _cfg()
    if not key:
        raise LLMError("LLM_API_KEY is not set in medtriage-backend/.env")
    body = json.dumps({
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base}/chat/completions",
        data=body,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "User-Agent": "medtriage-backend/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:300]
        err = LLMError(f"HTTP {e.code}: {detail}")
        err.http_status = e.code  # type: ignore[attr-defined]
        raise err from e
    except Exception as e:  # network, timeout, bad JSON
        raise LLMError(str(e)) from e
    try:
        text = data["choices"][0]["message"]["content"]
        finish = data["choices"][0].get("finish_reason")
    except (KeyError, IndexError, TypeError) as e:
        raise LLMError(f"Unexpected response: {str(data)[:300]}") from e
    return (text or "").strip(), (finish or "").lower()


def chat_timed(messages: List[dict], max_tokens: int = 350, temperature: float = 0.2, timeout: float = 60) -> dict:
    """Streaming call for latency benchmarking (Tier 2). Returns text plus timings measured with
    time.perf_counter(): ttft_s (request sent -> first content token), total_s (-> stream end),
    headers_s (request sent -> HTTP response headers, ~ network RTT + queueing), and the provider-reported
    token usage when the API returns it. Raises LLMError on failure (the HTTP error time is attached)."""
    import time

    key, base, model = _cfg()
    if not key:
        raise LLMError("LLM_API_KEY is not set in medtriage-backend/.env")
    body = json.dumps({
        "model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
        "stream": True, "stream_options": {"include_usage": True},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base}/chat/completions", data=body, method="POST",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                 "Accept": "text/event-stream", "User-Agent": "medtriage-backend/1.0"},
    )
    t0 = time.perf_counter()
    ttft = None
    parts: List[str] = []
    usage = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            t_headers = time.perf_counter() - t0
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if chunk.get("usage"):
                    usage = chunk["usage"]
                for ch in chunk.get("choices") or []:
                    piece = (ch.get("delta") or {}).get("content") or ""
                    if piece:
                        if ttft is None:
                            ttft = time.perf_counter() - t0
                        parts.append(piece)
    except urllib.error.HTTPError as e:
        err = LLMError(f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}")
        err.elapsed_s = time.perf_counter() - t0  # type: ignore[attr-defined]
        err.http_status = e.code  # type: ignore[attr-defined]
        raise err from e
    except Exception as e:
        err = LLMError(str(e))
        err.elapsed_s = time.perf_counter() - t0  # type: ignore[attr-defined]
        raise err from e
    return {
        "text": "".join(parts).strip(), "ttft_s": ttft, "total_s": time.perf_counter() - t0,
        "headers_s": t_headers, "usage": usage, "model": model, "base_url": base,
    }


def status() -> dict:
    """Small connectivity test, used by GET /api/llm/status."""
    _, base, model = _cfg()
    if not is_configured():
        return {"configured": False, "ok": False, "baseUrl": base, "model": model, "error": "No LLM_API_KEY in .env"}
    try:
        reply = chat([{"role": "user", "content": "Reply with the single word OK."}], max_tokens=5, timeout=30)
        return {"configured": True, "ok": True, "baseUrl": base, "model": model, "reply": reply}
    except LLMError as e:
        return {"configured": True, "ok": False, "baseUrl": base, "model": model, "error": str(e)}
