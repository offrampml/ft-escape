"""Shared fixtures: tiny synthetic OpenAI fine-tuning files and prediction files."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

LABELS = ["billing", "shipping", "refund", "login"]


def chat(text: str, label: str, system: str = "Route the ticket.") -> dict:
    return {"messages": [{"role": "system", "content": system}, {"role": "user", "content": text},
                         {"role": "assistant", "content": label}]}


@pytest.fixture
def openai_file(tmp_path: Path) -> Path:
    """200 clean examples plus known defects."""
    rng = random.Random(1)
    lines = [json.dumps(chat(f"ticket {i} about {LABELS[i % 4]} issue {rng.random():.6f}", LABELS[i % 4])) for i in range(200)]
    lines.append(lines[0])                                    # duplicate
    lines.append(json.dumps(chat("ticket 1 about shipping issue X", "shipping")))
    lines.append(json.dumps(chat("ticket 1 about shipping issue X", "refund")))   # tie contradiction (both dropped)
    lines.append("{not json")                                 # invalid JSON
    lines.append(json.dumps({"messages": [{"role": "user", "content": "hi"}]}))   # no assistant
    lines.append(json.dumps({"messages": [{"role": "robot", "content": "hi"}, {"role": "assistant", "content": "x"}]}))
    lines.append(json.dumps(chat("x" * 40000, "billing")))    # too long
    path = tmp_path / "train.jsonl"
    path.write_text("\n".join(lines) + "\n")
    return path


def write_rows(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


@pytest.fixture
def cascade_files(tmp_path: Path) -> dict[str, Path]:
    """Synthetic eval set: small model right when confident, frontier right ~85% of the time."""
    rng = random.Random(3)
    gold, small, frontier, cal_small, cal_gold = [], [], [], [], []
    for split, n in (("test", 600), ("val", 400)):
        for i in range(n):
            rid = f"{split}-{i}"
            y = LABELS[i % 4]
            conf = rng.uniform(0.3, 1.0)
            right = rng.random() < conf ** 2           # overconfident small model
            pred = y if right else LABELS[(i + 1) % 4]
            row = {"id": rid, "prediction": pred, "confidence": conf, "latency_ms": 2.0}
            g = {"id": rid, "split": split, "messages": [{"role": "user", "content": f"msg {i}"}], "target": y}
            if split == "test":
                small.append(row)
                gold.append(g)
                frontier.append({"id": rid, "prediction": y if rng.random() < 0.85 else LABELS[(i + 2) % 4]})
            else:
                cal_small.append(row)
                cal_gold.append(g)
    return {"small": write_rows(tmp_path / "small.jsonl", small), "frontier": write_rows(tmp_path / "frontier.jsonl", frontier),
            "gold": write_rows(tmp_path / "gold.jsonl", gold), "cal_small": write_rows(tmp_path / "cal_small.jsonl", cal_small),
            "cal_gold": write_rows(tmp_path / "cal_gold.jsonl", cal_gold)}
