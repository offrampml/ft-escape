"""Tests for `convert` and `train-plan`."""

from __future__ import annotations

import json
import py_compile
import shutil
import subprocess

import pytest

from ft_escape.cli import main
from ft_escape.convert import convert, detect_task, split_of, together_ok, validate_line
from ft_escape.records import read_jsonl
from ft_escape.trainplan import write_plan


def test_validate_line_flags_schema_errors():
    assert validate_line("{oops")[1][0][0] == "invalid_json"
    assert validate_line('{"messages": []}')[1][0][0] == "missing_messages"
    assert validate_line('{"messages": [{"role": "bot", "content": "x"}]}')[1][0][0] == "bad_role"
    assert validate_line('{"messages": [{"role": "user", "content": "x"}]}')[1][0][0] == "no_final_assistant"
    ex, issues = validate_line(json.dumps({"messages": [{"role": "developer", "content": "s"}, {"role": "user", "content": [{"type": "text", "text": "hi"}]},
                                                        {"role": "assistant", "content": "ok"}]}))
    assert issues == [] and ex["messages"][0]["role"] == "system" and ex["messages"][1]["content"] == "hi"


def test_convert_counts_and_exports(openai_file, tmp_path):
    out = tmp_path / "conv"
    s = convert(openai_file, out)
    c = s["issue_counts"]
    assert c["duplicate"] == 1 and c["contradiction"] == 2 and c["invalid_json"] == 1
    assert c["no_final_assistant"] == 1 and c["bad_role"] == 1 and c["too_long"] == 1
    assert s["kept"] == 200 and s["task"] == "classification" and s["labels"]["n_labels"] == 4
    assert sum(s["split_sizes"].values()) == 200
    hf = read_jsonl(out / "hf" / "train.jsonl")[0]
    assert set(hf) == {"prompt", "completion"} and hf["completion"][0]["role"] == "assistant"
    assert set(read_jsonl(out / "together" / "train.jsonl")[0]) == {"messages"}
    test_ids = {r["id"] for r in read_jsonl(out / "splits" / "test.jsonl")}
    train_ids = {r["id"] for r in read_jsonl(out / "splits" / "train.jsonl")}
    assert not test_ids & train_ids
    assert (out / "quality.html").read_text().startswith("<!doctype html>")


def test_convert_is_deterministic(openai_file, tmp_path):
    a = convert(openai_file, tmp_path / "a")
    b = convert(openai_file, tmp_path / "b")
    assert a["split_sizes"] == b["split_sizes"]
    assert (tmp_path / "a" / "splits" / "test.jsonl").read_text() == (tmp_path / "b" / "splits" / "test.jsonl").read_text()


def test_split_is_content_addressed():
    assert split_of("same prompt", (0.8, 0.1, 0.1), "s") == split_of("same prompt", (0.8, 0.1, 0.1), "s")
    counts = {"train": 0, "val": 0, "test": 0}
    for i in range(3000):
        counts[split_of(f"p{i}", (0.8, 0.1, 0.1), "s")] += 1
    assert 2250 < counts["train"] < 2550 and 220 < counts["test"] < 380


def test_detect_task_and_together_rule():
    assert detect_task(["a", "b"] * 50) == "classification"
    assert detect_task([f"a long free-text answer number {i}" for i in range(100)]) == "generation"
    assert together_ok([{"role": "system"}, {"role": "user"}, {"role": "assistant"}])
    assert not together_ok([{"role": "user"}, {"role": "user"}, {"role": "assistant"}])


def test_train_plan_writes_runnable_recipes(openai_file, tmp_path):
    convert(openai_file, tmp_path / "conv")
    est = write_plan(tmp_path / "conv", tmp_path / "plan")
    assert est["training_tokens"] > 0 and est["gpu_hours"][0] < est["gpu_hours"][1]
    py_compile.compile(str(tmp_path / "plan" / "train_lora.py"), doraise=True)
    plan = (tmp_path / "plan" / "PLAN.md").read_text()
    assert "estimate" in plan.lower() and "ASSUMPTION" in plan and "{{" not in plan
    for script in ("together.sh", "fireworks.sh"):
        text = (tmp_path / "plan" / script).read_text()
        assert "{{" not in text
        if shutil.which("bash"):
            subprocess.run(["bash", "-n", str(tmp_path / "plan" / script)], check=True)


def test_cli_convert_smoke(openai_file, tmp_path):
    assert main(["convert", str(openai_file), "--out", str(tmp_path / "c"), "--split", "0.7,0.15,0.15"]) == 0
    with pytest.raises(SystemExit):
        main(["convert", str(openai_file), "--out", str(tmp_path / "c"), "--split", "0.5,0.5"])
