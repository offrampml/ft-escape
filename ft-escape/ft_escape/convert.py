"""`convert`: validate an OpenAI fine-tuning JSONL, split it, and export it for open-model trainers.

Input is OpenAI's chat fine-tuning format: one JSON object per line with a `messages` list whose
last message is the assistant reply to learn. Output folder layout::

    splits/{train,val,test}.jsonl     canonical records (id, split, prompt messages, target)
    hf/{train,val}.jsonl              TRL conversational prompt/completion (Unsloth/TRL SFTTrainer)
    together/{train,val}.jsonl        Together AI conversational format ({"messages": [...]})
    fireworks/{train,val}.jsonl       Fireworks chat format ({"messages": [...], "tools"?})
    quality.json, quality.html        data-quality report
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from . import report
from .records import write_json, write_jsonl

ROLES = {"system", "developer", "user", "assistant", "tool", "function"}
SPLITS = ("train", "val", "test")
CHARS_PER_TOKEN = 4  # heuristic used for all token estimates; real tokenizers differ by roughly +-25%


def estimate_tokens(text: str) -> int:
    """Rough token count: ceil(chars / 4). Labeled as an estimate everywhere it is shown."""
    return math.ceil(len(text) / CHARS_PER_TOKEN) if text else 0


def normalize(text: str) -> str:
    """Lowercase and collapse whitespace, for duplicate and contradiction detection."""
    return re.sub(r"\s+", " ", text.strip().lower())


def _content_text(content: Any) -> str | None:
    """Return message text for a string or a list of text parts; None if not text-only."""
    if isinstance(content, str):
        return content
    if isinstance(content, list) and all(isinstance(p, dict) and p.get("type") == "text" for p in content):
        return "".join(str(p.get("text", "")) for p in content)
    return None


def validate_line(line: str) -> tuple[dict[str, Any] | None, list[tuple[str, str]]]:
    """Parse and validate one JSONL line.

    Returns (example, issues). `example` is None when the line has a fatal schema error.
    Each issue is (code, message). The example has normalized `messages` (text content only),
    plus `tools` and `has_tool_calls` when present.
    """
    try:
        obj = json.loads(line)
    except json.JSONDecodeError as e:
        return None, [("invalid_json", f"not valid JSON ({e.msg})")]
    if not isinstance(obj, dict) or not isinstance(obj.get("messages"), list) or not obj["messages"]:
        return None, [("missing_messages", "no non-empty 'messages' list")]

    messages, issues, has_tool_calls = [], [], False
    for i, msg in enumerate(obj["messages"]):
        if not isinstance(msg, dict) or msg.get("role") not in ROLES:
            role = msg.get("role") if isinstance(msg, dict) else None
            return None, [("bad_role", f"message {i} has unknown role {role!r}")]
        content = _content_text(msg.get("content"))
        if msg["role"] == "assistant" and msg.get("tool_calls"):
            has_tool_calls = True
            content = content or json.dumps(msg["tool_calls"], ensure_ascii=False)
        if content is None:
            return None, [("bad_content", f"message {i} ({msg['role']}) has no text content (images are not supported)")]
        clean = {"role": "system" if msg["role"] == "developer" else msg["role"], "content": content}
        if msg.get("weight") in (0, 1):
            clean["weight"] = msg["weight"]
        messages.append(clean)

    if messages[-1]["role"] != "assistant":
        return None, [("no_final_assistant", "last message is not an assistant reply")]
    if not messages[-1]["content"].strip():
        return None, [("empty_target", "final assistant reply is empty")]
    if messages[-1].get("weight") == 0:
        issues.append(("target_weight_zero", "final assistant message has weight 0 (OpenAI did not train on it)"))
    example: dict[str, Any] = {"messages": messages, "has_tool_calls": has_tool_calls}
    if isinstance(obj.get("tools"), list):
        example["tools"] = obj["tools"]
    return example, issues


def _prompt_key(messages: list[dict[str, Any]]) -> str:
    return json.dumps([(m["role"], normalize(m["content"])) for m in messages[:-1]], ensure_ascii=False)


def split_of(prompt_key: str, fractions: tuple[float, float, float], seed: str) -> str:
    """Deterministic, content-addressed split: same prompt -> same split (no train/test leakage)."""
    bucket = int(hashlib.sha256((seed + "\x00" + prompt_key).encode()).hexdigest()[:8], 16) / 2**32
    if bucket < fractions[0]:
        return "train"
    return "val" if bucket < fractions[0] + fractions[1] else "test"


def detect_task(targets: list[str]) -> str:
    """'classification' when targets are few distinct short strings, else 'generation'."""
    if not targets:
        return "generation"
    distinct = len(set(targets))
    lengths = sorted(len(t) for t in targets)
    p95 = lengths[min(len(lengths) - 1, int(0.95 * len(lengths)))]
    if distinct <= 200 and distinct <= max(2, 0.2 * len(targets)) and p95 <= 64:
        return "classification"
    return "generation"


def _percentile(values: list[int], q: float) -> float:
    s = sorted(values)
    return float(s[min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))]) if s else 0.0


def together_ok(messages: list[dict[str, Any]]) -> bool:
    """Together conversational rule: start with system or user, then strictly alternate user/assistant."""
    roles = [m["role"] for m in messages]
    if roles and roles[0] == "system":
        roles = roles[1:]
    if not roles or any(r not in ("user", "assistant") for r in roles):
        return False
    return all(r == ("user" if i % 2 == 0 else "assistant") for i, r in enumerate(roles))


def convert(
    input_path: str | Path,
    out_dir: str | Path,
    fractions: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: str = "ft-escape",
    task: str = "auto",
    max_tokens: int = 4096,
    rare_label_min: int = 10,
) -> dict[str, Any]:
    """Validate, deduplicate, split and export an OpenAI fine-tuning JSONL. Returns the quality summary."""
    if abs(sum(fractions) - 1.0) > 1e-6:
        raise ValueError("split fractions must sum to 1")
    out = Path(out_dir)
    issues: dict[str, list[dict[str, Any]]] = defaultdict(list)
    examples: list[dict[str, Any]] = []
    lines_total = 0

    with open(input_path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            lines_total += 1
            ex, line_issues = validate_line(line)
            for code, msg in line_issues:
                issues[code].append({"line": line_no, "detail": msg, "fatal": ex is None})
            if ex is None:
                continue
            ex["line"] = line_no
            ex["target"] = ex["messages"][-1]["content"]
            ex["prompt_key"] = _prompt_key(ex["messages"])
            ex["tokens"] = sum(estimate_tokens(m["content"]) + 4 for m in ex["messages"])
            examples.append(ex)
    schema_valid = len(examples)

    # Group by prompt. One distinct target -> keep the first, the rest are duplicates.
    # Several targets -> contradiction: keep the first example of a strict-majority target, else drop all.
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ex in examples:
        groups[ex["prompt_key"]].append(ex)
    kept: list[dict[str, Any]] = []
    contradiction_groups = []
    for group in groups.values():
        votes = Counter(normalize(ex["target"]) for ex in group).most_common()
        if len(votes) == 1:
            winner: str | None = votes[0][0]
        else:
            winner = votes[0][0] if votes[0][1] > votes[1][1] else None
            contradiction_groups.append({
                "lines": [ex["line"] for ex in group],
                "targets": [ex["target"] for ex in group],
                "prompt": group[0]["messages"][-2]["content"][:160] if len(group[0]["messages"]) > 1 else "",
                "resolution": "kept majority target" if winner else "tie: dropped all",
            })
        first_kept: dict[str, Any] | None = None
        for ex in group:
            if normalize(ex["target"]) != winner:
                issues["contradiction"].append({"line": ex["line"], "detail": "same prompt, different target", "fatal": True})
            elif first_kept is None:
                first_kept = ex
                kept.append(ex)
            else:
                issues["duplicate"].append({"line": ex["line"], "detail": f"duplicate of line {first_kept['line']}", "fatal": True})

    # Token-length checks: drop over the hard cap, flag statistical outliers (kept).
    tokens = [ex["tokens"] for ex in kept]
    q1, q3 = _percentile(tokens, 0.25), _percentile(tokens, 0.75)
    outlier_cut = max(q3 + 3 * (q3 - q1), 3 * _percentile(tokens, 0.5))
    final: list[dict[str, Any]] = []
    for ex in kept:
        if ex["tokens"] > max_tokens:
            issues["too_long"].append({"line": ex["line"], "detail": f"~{ex['tokens']} tokens > --max-tokens {max_tokens}", "fatal": True})
            continue
        if ex["tokens"] > outlier_cut:
            issues["length_outlier"].append({"line": ex["line"], "detail": f"~{ex['tokens']} tokens (outlier cut ~{outlier_cut:.0f})", "fatal": False})
        final.append(ex)
    final.sort(key=lambda e: e["line"])

    task_type = detect_task([ex["target"] for ex in final]) if task == "auto" else task
    by_split: dict[str, list[dict[str, Any]]] = {s: [] for s in SPLITS}
    for ex in final:
        ex["split"] = split_of(ex["prompt_key"], fractions, seed)
        ex["id"] = hashlib.sha256((ex["prompt_key"] + "\x00" + normalize(ex["target"])).encode()).hexdigest()[:16]
        by_split[ex["split"]].append(ex)

    exports = _write_exports(out, by_split)
    labels = _label_stats(by_split, rare_label_min) if task_type == "classification" else None
    if labels:
        for name in labels["rare"]:
            issues["rare_label"].append({"line": None, "detail": f"label {name!r} has < {rare_label_min} train examples", "fatal": False})
        for name in labels["unseen_in_train"]:
            issues["label_not_in_train"].append({"line": None, "detail": f"label {name!r} appears in val/test but not train", "fatal": False})

    system_prompts = Counter(ex["messages"][0]["content"] for ex in final if ex["messages"][0]["role"] == "system")
    if len(system_prompts) > 1:
        issues["multiple_system_prompts"].append({"line": None, "detail": f"{len(system_prompts)} distinct system prompts", "fatal": False})

    tok_final = [ex["tokens"] for ex in final]
    summary = {
        "input": str(input_path),
        "lines": lines_total,
        "schema_valid": schema_valid,
        "kept": len(final),
        "task": task_type,
        "seed": seed,
        "fractions": list(fractions),
        "split_sizes": {s: len(v) for s, v in by_split.items()},
        "tokens_estimate": {
            "method": f"chars/{CHARS_PER_TOKEN} + 4 per message (heuristic)",
            "min": min(tok_final, default=0), "p50": _percentile(tok_final, 0.5),
            "p95": _percentile(tok_final, 0.95), "max": max(tok_final, default=0),
            "outlier_cut": outlier_cut, "max_tokens": max_tokens,
            "train_total": sum(ex["tokens"] for ex in by_split["train"]),
            "train_target_total": sum(estimate_tokens(ex["target"]) for ex in by_split["train"]),
        },
        "issue_counts": {code: len(v) for code, v in sorted(issues.items())},
        "issues": {code: v[:25] for code, v in sorted(issues.items())},
        "contradictions": contradiction_groups[:25],
        "system_prompts": len(system_prompts),
        "tool_call_examples": sum(ex["has_tool_calls"] for ex in final),
        "labels": labels,
        "exports": exports,
    }
    write_json(out / "quality.json", summary)
    (out / "quality.html").write_text(render_quality_html(summary), encoding="utf-8")
    return summary


def _write_exports(out: Path, by_split: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Write canonical splits plus HF, Together and Fireworks training files."""
    exports: dict[str, Any] = {}
    for split, rows in by_split.items():
        write_jsonl(out / "splits" / f"{split}.jsonl", (
            {"id": ex["id"], "split": split, "messages": [{"role": m["role"], "content": m["content"]} for m in ex["messages"][:-1]],
             "target": ex["target"]} for ex in rows))
    for split in ("train", "val"):
        rows = by_split[split]
        exports[f"hf/{split}.jsonl"] = write_jsonl(out / "hf" / f"{split}.jsonl", (
            {"prompt": [{"role": m["role"], "content": m["content"]} for m in ex["messages"][:-1]],
             "completion": [{"role": "assistant", "content": ex["target"]}]} for ex in rows))
        together = [ex for ex in rows if together_ok(ex["messages"])]
        exports[f"together/{split}.jsonl"] = write_jsonl(out / "together" / f"{split}.jsonl", (
            {"messages": ex["messages"]} for ex in together))
        exports[f"together/{split}.skipped"] = len(rows) - len(together)
        exports[f"fireworks/{split}.jsonl"] = write_jsonl(out / "fireworks" / f"{split}.jsonl", (
            {"messages": ex["messages"], **({"tools": ex["tools"]} if "tools" in ex else {})} for ex in rows))
    return exports


def _label_stats(by_split: dict[str, list[dict[str, Any]]], rare_min: int) -> dict[str, Any]:
    """Label distribution per split, imbalance ratio and rare/unseen labels."""
    counts = {s: Counter(ex["target"] for ex in rows) for s, rows in by_split.items()}
    total = counts["train"] + counts["val"] + counts["test"]
    train = counts["train"]
    nonzero = [c for c in total.values() if c]
    return {
        "n_labels": len(total),
        "counts": {label: {s: counts[s].get(label, 0) for s in SPLITS} for label, _ in total.most_common()},
        "imbalance_ratio": (max(nonzero) / min(nonzero)) if nonzero else None,
        "rare": sorted(label for label in total if train.get(label, 0) < rare_min),
        "unseen_in_train": sorted(label for label in total if train.get(label, 0) == 0),
    }


ISSUE_HELP = {
    "invalid_json": "Line is not valid JSON. Dropped.",
    "missing_messages": "No non-empty `messages` list. Dropped.",
    "bad_role": "A message has a role OpenAI's chat format does not define. Dropped.",
    "bad_content": "A message has no text content (for example image parts). Dropped.",
    "no_final_assistant": "The last message is not the assistant reply to learn. Dropped.",
    "empty_target": "The assistant reply is empty. Dropped.",
    "target_weight_zero": "The final reply has weight 0, so OpenAI never trained on it. Kept; check intent.",
    "duplicate": "Exact duplicate of an earlier example (prompt and reply). Dropped.",
    "contradiction": "Same prompt as another example but a different reply. Majority kept; ties dropped.",
    "too_long": "Longer than --max-tokens. Dropped (would be truncated in training).",
    "length_outlier": "Much longer than typical (above Q3 + 3 IQR and 3x the median). Kept; worth a look.",
    "rare_label": "Very few training examples for this label. Expect weak recall.",
    "label_not_in_train": "Label only appears in val/test; no model can learn it from train.",
    "multiple_system_prompts": "More than one system prompt; serve each with the same prompt it was trained with.",
}


def render_quality_html(s: dict[str, Any]) -> str:
    """Self-contained HTML data-quality report."""
    dropped = s["lines"] - s["kept"]
    tiles = report.tiles([
        ("Lines read", f"{s['lines']:,}"),
        ("Kept", f"{s['kept']:,}"),
        ("Dropped", f"{dropped:,}"),
        ("Task", s["task"]),
        ("Train / val / test", " / ".join(f"{s['split_sizes'][k]:,}" for k in SPLITS)),
    ])
    issue_rows = []
    for code, count in s["issue_counts"].items():
        examples = s["issues"][code][:3]
        where = ", ".join(f"line {e['line']}" if e["line"] else e["detail"] for e in examples)
        issue_rows.append([code, f"{count:,}", ISSUE_HELP.get(code, ""), where])
    issues_html = report.table(["Check", "Count", "Meaning / action", "Examples"], issue_rows) if issue_rows else "<p>No issues found.</p>"

    t = s["tokens_estimate"]
    tok_html = report.table(["Stat", "Value"], [
        ["Method", t["method"]], ["min / p50 / p95 / max", f"{t['min']} / {t['p50']:.0f} / {t['p95']:.0f} / {t['max']}"],
        ["Outlier cut (max of Q3 + 3 IQR, 3x median)", f"{t['outlier_cut']:.0f}"], ["Hard cap (--max-tokens)", str(t["max_tokens"])],
        ["Train tokens per epoch (est.)", f"{t['train_total']:,}"],
    ])
    contra_html = ""
    if s["contradictions"]:
        contra_html = "<h2>Contradictory examples</h2>" + report.table(
            ["Lines", "Prompt (truncated)", "Targets", "Resolution"],
            [[", ".join(map(str, c["lines"])), c["prompt"], " | ".join(c["targets"]), c["resolution"]] for c in s["contradictions"]])
    label_html = ""
    if s["labels"]:
        lab = s["labels"]
        max_count = max(sum(v.values()) for v in lab["counts"].values())
        rows = [[name, f"{v['train']}", f"{v['val']}", f"{v['test']}", report.bar(sum(v.values()) / max_count)]
                for name, v in lab["counts"].items()]
        label_html = (f"<h2>Label distribution ({lab['n_labels']} labels, imbalance ratio {lab['imbalance_ratio']:.1f}x)</h2>"
                      + report.table(["Label", "Train", "Val", "Test", "Share"], rows, scroll=True))
    exp_rows = [[k, f"{v:,}"] for k, v in s["exports"].items()]
    body = f"""
<p class="lede">Input <code>{report.esc(s['input'])}</code>. Splits are content-addressed (seed <code>{report.esc(s['seed'])}</code>):
the same prompt always lands in the same split, so duplicates cannot leak from train into test.</p>
{tiles}
<h2>Checks</h2>{issues_html}
<h2>Token lengths (estimate)</h2>{tok_html}
{contra_html}
{label_html}
<h2>Exported files</h2>{report.table(["File", "Rows"], exp_rows)}
<p class="note">Together rows are skipped when roles do not start with system/user and alternate user/assistant.
Token counts are a chars/4 heuristic, not a tokenizer count.</p>"""
    return report.page("Data-quality report", body, subtitle=f"ft-escape convert · {s['task']} task")
