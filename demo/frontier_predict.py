"""Get frontier-model predictions for a split with the headless Claude Code CLI (`claude -p`), batched to save credits.

The frontier model sees the same thing a post-migration fallback prompt would: the label list plus a few labeled
examples per label taken from the train split (few-shot), then a numbered batch of messages to label. Results are
cached in the output file, so re-running only fills in missing ids (no repeat spend).

Usage: python frontier_predict.py work/converted out/frontier_haiku_test.jsonl --model haiku [--limit 1000]
Writes the predictions plus <out>.calls.jsonl (one line per CLI call: cost, duration, model) and <out>.meta.json.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SYSTEM = "You classify online-banking customer messages into intent labels. Output only JSON."


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def user_text(row: dict) -> str:
    return next(m["content"] for m in reversed(row["messages"]) if m["role"] == "user")


def build_prefix(train: list[dict], shots: int) -> tuple[str, list[str]]:
    """Label list + `shots` examples per label (first by id, deterministic). This is the cacheable prompt prefix."""
    labels = sorted({r["target"] for r in train})
    by_label: dict[str, list[dict]] = {}
    for r in sorted(train, key=lambda r: r["id"]):
        by_label.setdefault(r["target"], []).append(r)
    examples = "\n".join(f"{json.dumps(user_text(r))} -> {lab}" for lab in labels for r in by_label[lab][:shots])
    prefix = (f"Labels ({len(labels)}): " + ", ".join(labels) + f"\n\nLabeled examples:\n{examples}\n\n"
              "Classify each numbered message below into exactly one label from the list.")
    return prefix, labels


def call(prompt: str, model: str) -> dict:
    """One `claude -p` call; returns the parsed CLI JSON plus wall time."""
    t0 = time.time()
    proc = subprocess.run(
        ["claude", "-p", prompt, "--model", model, "--output-format", "json", "--max-turns", "1", "--tools", "",
         "--system-prompt", SYSTEM, "--no-session-persistence"],
        capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr[:400] or proc.stdout[:400])
    out = json.loads(proc.stdout)
    out["_wall_s"] = time.time() - t0
    return out


def parse(text: str) -> dict:
    start, end = text.find("{"), text.rfind("}")
    return json.loads(text[start:end + 1]) if start >= 0 and end > start else {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("converted")
    ap.add_argument("out")
    ap.add_argument("--split", default="test")
    ap.add_argument("--model", default="haiku")
    ap.add_argument("--batch-size", type=int, default=40)
    ap.add_argument("--shots", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="only the first N rows by id (0 = all)")
    ap.add_argument("--parallel", type=int, default=3)
    a = ap.parse_args()

    splits = Path(a.converted) / "splits"
    train, rows = load(splits / "train.jsonl"), sorted(load(splits / f"{a.split}.jsonl"), key=lambda r: r["id"])
    if a.limit:
        rows = rows[: a.limit]
    out = Path(a.out)
    done = {r["id"] for r in load(out)} if out.exists() else set()
    todo = [r for r in rows if r["id"] not in done]
    prefix, labels = build_prefix(train, a.shots)
    print(f"{len(rows)} rows, {len(done)} cached, {len(todo)} to label with {a.model} in batches of {a.batch_size}")

    def run(batch: list[dict]) -> tuple[list[dict], dict]:
        msgs = "\n".join(f"{i + 1}. {json.dumps(user_text(r))}" for i, r in enumerate(batch))
        prompt = (f"{prefix}\n\nMessages:\n{msgs}\n\nReturn only a JSON object mapping each message number (as a string) "
                  'to its label, e.g. {"1": "card_arrival"}.')
        res = call(prompt, a.model)
        answer = parse(res.get("result", ""))
        preds = [{"id": r["id"], "prediction": str(answer.get(str(i + 1), "")), "model": a.model} for i, r in enumerate(batch)]
        log = {"n": len(batch), "cost_usd": res.get("total_cost_usd"), "duration_api_ms": res.get("duration_api_ms"),
               "wall_s": round(res["_wall_s"], 1), "models": list((res.get("modelUsage") or {}).keys()),
               "missing": sum(1 for p in preds if not p["prediction"])}
        return [p for p in preds if p["prediction"]], log

    batches = [todo[i:i + a.batch_size] for i in range(0, len(todo), a.batch_size)]
    out.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=a.parallel) as pool, open(out, "a", encoding="utf-8") as f, \
            open(out.with_suffix(".calls.jsonl"), "a", encoding="utf-8") as calls:
        for preds, log in pool.map(run, batches):
            f.writelines(json.dumps(p) + "\n" for p in preds)
            calls.write(json.dumps(log) + "\n")
            f.flush()
            print(f"  batch done: {log}")

    all_calls = load(out.with_suffix(".calls.jsonl"))
    preds = load(out)
    meta = {
        "model_alias": a.model, "models_reported": sorted({m for c in all_calls for m in c["models"]}),
        "split": a.split, "shots_per_label": a.shots, "n_labels": len(labels), "batch_size": a.batch_size,
        "n_predictions": len(preds), "invalid_labels": sum(p["prediction"] not in labels for p in preds),
        "calls": len(all_calls), "total_cost_usd": round(sum(c["cost_usd"] or 0 for c in all_calls), 4),
        "prefix_chars": len(prefix), "mean_message_chars": round(sum(len(user_text(r)) for r in rows) / len(rows), 1),
        "system_prompt": SYSTEM,
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
