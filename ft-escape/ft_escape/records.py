"""JSONL helpers and the record formats shared by every command.

Split record (written by `convert`, read as gold by `parity` and `cascade`)::

    {"id": "3f2a...", "split": "test", "messages": [<prompt messages>], "target": "<last assistant reply>"}

Prediction record (written by your model runner, read by `parity` and `cascade`)::

    {"id": "3f2a...", "prediction": "card_arrival",
     "confidence": 0.93,                 # optional: P(prediction is right) from the model
     "probs": {"card_arrival": 0.93, ...},  # optional: full label distribution (enables multiclass temperature scaling)
     "latency_ms": 41.0}                 # optional
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a JSONL file strictly: every non-blank line must be a JSON object."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{n}: expected a JSON object")
            rows.append(row)
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> int:
    """Write rows as JSONL (UTF-8, one object per line). Returns the row count."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def _finite(obj: Any) -> Any:
    """Replace NaN/inf floats with None (strict JSON has no Infinity), recursively."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(v) for v in obj]
    return obj


def write_json(path: str | Path, obj: Any) -> None:
    """Write pretty, strict JSON (non-finite floats become null), creating parent folders."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_finite(obj), indent=2, ensure_ascii=False, allow_nan=False)
    Path(path).write_text(text + "\n", encoding="utf-8")


def index_by_id(rows: list[dict[str, Any]], path: str | Path = "") -> dict[str, dict[str, Any]]:
    """Map id -> row; ids must be present and unique."""
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        rid = row.get("id")
        if rid is None:
            raise ValueError(f"{path}: record without 'id': {str(row)[:80]}")
        rid = str(rid)
        if rid in out:
            raise ValueError(f"{path}: duplicate id {rid!r}")
        out[rid] = row
    return out


def load_predictions(path: str | Path) -> dict[str, dict[str, Any]]:
    """Load a prediction file keyed by id; each row needs 'id' and 'prediction'."""
    rows = index_by_id(read_jsonl(path), path)
    for rid, row in rows.items():
        if "prediction" not in row:
            raise ValueError(f"{path}: id {rid!r} has no 'prediction'")
        row["prediction"] = "" if row["prediction"] is None else str(row["prediction"])
    return rows


def load_gold(path: str | Path) -> dict[str, dict[str, Any]]:
    """Load gold records keyed by id. Accepts split records ('target') or {'id','label'} rows."""
    rows = index_by_id(read_jsonl(path), path)
    for rid, row in rows.items():
        if "target" not in row:
            if "label" not in row:
                raise ValueError(f"{path}: id {rid!r} has neither 'target' nor 'label'")
            row["target"] = row["label"]
        row["target"] = str(row["target"])
    return rows


def prompt_text(record: dict[str, Any]) -> str:
    """The text of the last user message of a split record (used for slicing and display)."""
    for msg in reversed(record.get("messages") or []):
        if msg.get("role") == "user" and isinstance(msg.get("content"), str):
            return msg["content"]
    return str(record.get("input", ""))
