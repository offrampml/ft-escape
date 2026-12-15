"""Optional LLM judge for free-text outputs, run through the headless Claude Code CLI (`claude -p`)."""

from __future__ import annotations

import json
import subprocess
from typing import Any, Callable

Runner = Callable[[str, str], str]

SYSTEM = "You are a strict evaluation judge. Output only JSON."

PROMPT = """For each numbered item decide whether CANDIDATE is an acceptable replacement for REFERENCE as an answer to INPUT:
same facts, same decision and any required format. Wording, capitalization, punctuation and whitespace may differ.
Answer true or false.

{items}

Return only a JSON object mapping each item number (as a string) to true or false, e.g. {{"1": true, "2": false}}."""


def run_claude(prompt: str, model: str) -> str:
    """Call `claude -p` once with no tools and return the text result."""
    cmd = ["claude", "-p", prompt, "--model", model, "--output-format", "json", "--max-turns", "1",
           "--tools", "", "--system-prompt", SYSTEM, "--no-session-persistence"]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL)
    if proc.returncode != 0:
        raise RuntimeError(f"claude -p failed: {proc.stderr[:300]}")
    return json.loads(proc.stdout)["result"]


def parse_json_object(text: str) -> dict[str, Any]:
    """Extract the first {...} JSON object from model text (tolerates code fences)."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"no JSON object in model output: {text[:120]!r}")
    return json.loads(text[start : end + 1])


def judge(
    items: list[dict[str, str]],
    model: str = "haiku",
    batch_size: int = 20,
    max_chars: int = 1500,
    runner: Runner = run_claude,
) -> dict[str, bool | None]:
    """Judge items {id, input, reference, candidate}; returns id -> True/False (None if unparsed)."""
    verdicts: dict[str, bool | None] = {}
    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        blocks = "\n\n".join(
            f"### Item {i + 1}\nINPUT:\n{it['input'][:max_chars]}\nREFERENCE:\n{it['reference'][:max_chars]}\n"
            f"CANDIDATE:\n{it['candidate'][:max_chars]}" for i, it in enumerate(batch))
        try:
            answer = parse_json_object(runner(PROMPT.format(items=blocks), model))
        except (ValueError, RuntimeError, json.JSONDecodeError):
            answer = {}
        for i, it in enumerate(batch):
            value = answer.get(str(i + 1))
            verdicts[it["id"]] = value if isinstance(value, bool) else None
    return verdicts
