"""`predict`: run any OpenAI-compatible chat endpoint over a split file and write an ft-escape prediction file.

Use it to snapshot your OpenAI fine-tune's outputs before it shuts down (the parity baseline), to score a LoRA served by
vLLM, or to collect frontier-model fallback predictions. Standard library only (urllib). Resumable: ids already in the
output file are skipped.
"""

from __future__ import annotations

import json
import math
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .records import read_jsonl


def chat_once(base_url: str, api_key: str, model: str, messages: list[dict[str, Any]], max_tokens: int,
              timeout: float = 60.0, retries: int = 3) -> dict[str, Any]:
    """POST /chat/completions with temperature 0 and logprobs; retry 429/5xx with exponential backoff."""
    body = json.dumps({"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens,
                       "logprobs": True}).encode()
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=body, method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"})
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == retries:
                raise RuntimeError(f"HTTP {e.code}: {e.read()[:300]!r}") from e
        except urllib.error.URLError:
            if attempt == retries:
                raise
        time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


def to_prediction(rid: str, response: dict[str, Any], latency_ms: float) -> dict[str, Any]:
    """Turn a chat completion into a prediction row; confidence = exp(sum of output-token logprobs) when available."""
    choice = response["choices"][0]
    text = (choice.get("message") or {}).get("content") or ""
    tokens = ((choice.get("logprobs") or {}).get("content")) or []
    confidence = math.exp(sum(t["logprob"] for t in tokens)) if tokens else None
    return {"id": rid, "prediction": text.strip(), "confidence": confidence, "latency_ms": round(latency_ms, 1)}


def run_predict(split_path: str | Path, out_path: str | Path, model: str, base_url: str = "https://api.openai.com/v1",
                api_key_env: str = "OPENAI_API_KEY", max_tokens: int = 64, concurrency: int = 4, limit: int = 0) -> dict[str, Any]:
    """Predict every split record not already in `out_path`. Returns counts."""
    api_key = os.environ.get(api_key_env, "")
    if not api_key:
        raise SystemExit(f"set {api_key_env} in the environment (see .env.example)")
    rows = read_jsonl(split_path)
    if limit:
        rows = rows[:limit]
    out = Path(out_path)
    done = {r["id"] for r in read_jsonl(out)} if out.exists() else set()
    todo = [r for r in rows if r["id"] not in done]

    def one(row: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            resp = chat_once(base_url, api_key, model, row["messages"], max_tokens)
        except (RuntimeError, urllib.error.URLError, TimeoutError) as e:
            return {"id": row["id"], "error": str(e)[:200]}
        return to_prediction(row["id"], resp, (time.perf_counter() - t0) * 1000)

    out.parent.mkdir(parents=True, exist_ok=True)
    errors = 0
    with ThreadPoolExecutor(max_workers=concurrency) as pool, open(out, "a", encoding="utf-8") as f:
        for result in pool.map(one, todo):
            if "error" in result:
                errors += 1
                continue
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
    return {"rows": len(rows), "cached": len(done), "written": len(todo) - errors, "errors": errors}
