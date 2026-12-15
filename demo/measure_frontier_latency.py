"""Measure single-request frontier latency through `claude -p` (one message per call, sequential).

Reports `duration_api_ms` from the CLI (API time, excluding CLI start-up). The CLI adds its own context to each request,
so treat the numbers as an upper bound for a lean, direct API call with the same few-shot prompt.

Usage: python measure_frontier_latency.py work/converted out/latency_haiku.json --model haiku --n 8
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from frontier_predict import build_prefix, call, load, parse, user_text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("converted")
    ap.add_argument("out")
    ap.add_argument("--model", default="haiku")
    ap.add_argument("--n", type=int, default=8)
    a = ap.parse_args()
    splits = Path(a.converted) / "splits"
    prefix, _ = build_prefix(load(splits / "train.jsonl"), 2)
    rows = sorted(load(splits / "test.jsonl"), key=lambda r: r["id"])[-a.n:]
    samples = []
    for r in rows:
        prompt = f"{prefix}\n\nMessages:\n1. {json.dumps(user_text(r))}\n\nReturn only a JSON object like {{\"1\": \"card_arrival\"}}."
        res = call(prompt, a.model)
        samples.append({"api_ms": res.get("duration_api_ms"), "ttft_ms": res.get("ttft_ms"), "wall_s": round(res["_wall_s"], 2),
                        "cost_usd": res.get("total_cost_usd"), "ok": bool(parse(res.get("result", "")))})
        print(samples[-1])
    api = sorted(s["api_ms"] for s in samples if s["api_ms"])
    out = {"model": a.model, "n": len(samples), "api_ms_median": statistics.median(api), "api_ms_max": api[-1],
           "note": "duration_api_ms reported by claude -p for one message per call; includes Claude Code's own request context",
           "samples": samples}
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "samples"}, indent=2))


if __name__ == "__main__":
    main()
