"""Tests for metrics, calibration, parity and cascade."""

from __future__ import annotations

import math

import numpy as np

from conftest import write_rows
from ft_escape import calibration as C
from ft_escape import metrics as M
from ft_escape.cascade import curve, fit_threshold, run_cascade, write_cascade, write_routing
from ft_escape.parity import run_parity, write_parity
from ft_escape.records import read_jsonl


def test_text_metrics():
    assert M.exact_match("Card Arrival.", "card arrival")
    assert M.token_f1("the card arrived", "card arrived today") == 2 * (2 / 3 * 2 / 3) / (4 / 3)
    assert M.fuzzy_match("refund requested", "refund requestd") and not M.fuzzy_match("yes", "no")


def test_macro_f1_by_hand():
    gold = np.array([0, 0, 1, 1])
    pred = np.array([0, 1, 1, 1])
    # class 0: P=1, R=.5 -> F1=2/3; class 1: P=2/3, R=1 -> F1=.8
    assert math.isclose(M.macro_f1(gold, pred, 2), (2 / 3 + 0.8) / 2)


def test_bootstrap_is_deterministic_and_brackets_point():
    x = np.array([1.0] * 80 + [0.0] * 20)
    a, b = M.mean_ci(x, seed=1), M.mean_ci(x, seed=1)
    assert a == b and a[1] <= a[0] <= a[2] and a[0] == 0.8 and 0.7 < a[1] < 0.8


def test_temperature_scaling_recovers_temperature():
    rng = np.random.default_rng(0)
    logits = rng.normal(0, 3, size=(4000, 5))
    true_probs = C.apply_temperature(logits, 2.0)
    y = np.array([rng.choice(5, p=p) for p in true_probs])
    t = C.fit_temperature(logits, y)
    assert 1.7 < t < 2.3
    conf_raw = C.apply_temperature(logits, 1.0).max(1)
    conf_cal = C.apply_temperature(logits, t).max(1)
    correct = (C.apply_temperature(logits, 1.0).argmax(1) == y).astype(float)
    assert C.ece(conf_cal, correct) < C.ece(conf_raw, correct)


def test_curve_and_threshold_on_toy_case():
    conf = np.array([0.9, 0.8, 0.7, 0.6])
    small = np.array([1, 1, 0, 0], float)
    frontier = np.array([1, 0, 1, 1], float)
    cv = curve(conf, small, frontier)
    assert list(cv["coverage"]) == [0, 0.25, 0.5, 0.75, 1.0]
    assert list(cv["accuracy"]) == [0.75, 0.75, 1.0, 0.75, 0.5]
    assert fit_threshold(conf, small, frontier, 1.0) == 0.8      # route conf < 0.8 to the frontier
    assert fit_threshold(conf, small, frontier, 0.75) == 0.7     # most small traffic that still hits 75%
    assert fit_threshold(conf, small, frontier, 1.01) == math.inf


def test_cascade_end_to_end(cascade_files, tmp_path):
    f = cascade_files
    costs = {"small_cost_per_call": 1e-6, "frontier_cost_per_call": 1e-3, "frontier_latency_ms": 800,
             "small_basis": "test", "frontier_basis": "test", "latency_basis": "test"}
    res = run_cascade(f["small"], f["frontier"], f["gold"], f["cal_small"], f["cal_gold"], costs=costs, n_boot=200)
    o = res["out_of_fold"]
    assert 0.0 < o["coverage"][0] < 1.0
    assert o["cascade_accuracy"][0] > o["small_accuracy"][0]
    assert res["calibration"]["ece_after"] < res["calibration"]["ece_before"]
    assert res["economics"]["cost_ratio"] > 1.0 and res["costs"]["small_latency_ms"] == 2.0
    write_cascade(res, tmp_path / "c.html")
    html = (tmp_path / "c.html").read_text()
    assert "<svg" in html and "http://" not in html.replace("http://www.w3.org", "") and "<script" not in html
    n = write_routing(res, f["small"], f["frontier"], tmp_path / "routed.jsonl")
    assert n == 600 and {r["route"] for r in read_jsonl(tmp_path / "routed.jsonl")} == {"small", "frontier"}


def test_parity_classification_non_inferiority(cascade_files, tmp_path):
    f = cascade_files
    gold = read_jsonl(f["gold"])
    perfect = write_rows(tmp_path / "perfect.jsonl", [{"id": g["id"], "prediction": g["target"]} for g in gold])
    res = run_parity(f["frontier"], perfect, f["gold"], n_boot=200)
    assert res["task"] == "classification" and res["verdict"]["pass"]
    assert res["summary"]["candidate_accuracy"][0] == 1.0
    worse = run_parity(perfect, f["frontier"], f["gold"], n_boot=200)
    assert not worse["verdict"]["pass"] and worse["verdict"]["diff"][0] < 0
    assert {s["key"] for s in res["slices"]} == {"label", "length"}
    write_parity(res, tmp_path / "p.html")
    assert "PASS" in (tmp_path / "p.html").read_text()


def test_parity_generation_with_fake_judge(tmp_path):
    ref = write_rows(tmp_path / "ref.jsonl", [{"id": str(i), "prediction": f"The order {i} ships on Monday via ground."} for i in range(30)])
    cand = write_rows(tmp_path / "cand.jsonl", [{"id": str(i), "prediction": f"Order {i} ships Monday via ground" if i % 3 else "No idea."} for i in range(30)])
    calls = []

    def fake_runner(prompt: str, model: str) -> str:
        calls.append(model)
        n = prompt.count("### Item")
        return "{" + ", ".join(f'"{k + 1}": {"false" if "No idea." in prompt.split("### Item")[k + 1] else "true"}' for k in range(n)) + "}"

    res = run_parity(ref, cand, judge_model="haiku", judge_runner=fake_runner, n_boot=200)
    assert res["task"] == "generation" and calls and set(calls) == {"haiku"}
    assert math.isclose(res["summary"]["judge_pass"][0], 20 / 30)
    assert res["summary"]["agreement_exact"][0] == 0.0 and 0.5 < res["summary"]["agreement_token_f1"][0] < 2 / 3
