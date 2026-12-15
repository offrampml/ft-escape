"""Calibration: expected calibration error, reliability bins and temperature scaling."""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

EPS = 1e-12


def reliability(conf: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> list[dict[str, float]]:
    """Equal-width confidence bins: mean confidence, accuracy and count per non-empty bin."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    bins = []
    for b in range(n_bins):
        mask = idx == b
        if mask.any():
            bins.append({"lo": float(edges[b]), "hi": float(edges[b + 1]), "conf": float(conf[mask].mean()),
                         "acc": float(correct[mask].mean()), "n": int(mask.sum())})
    return bins


def ece(conf: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error: count-weighted mean |accuracy - confidence| over equal-width bins."""
    n = len(conf)
    return float(sum(b["n"] / n * abs(b["acc"] - b["conf"]) for b in reliability(conf, correct, n_bins))) if n else float("nan")


def _golden_min(f: Callable[[float], float], lo: float, hi: float, iters: int = 60) -> float:
    """Minimize a unimodal 1-D function on [lo, hi] by golden-section search."""
    g = (math.sqrt(5) - 1) / 2
    a, b = lo, hi
    c, d = b - g * (b - a), a + g * (b - a)
    for _ in range(iters):
        if f(c) < f(d):
            b, d = d, c
            c = b - g * (b - a)
        else:
            a, c = c, d
            d = a + g * (b - a)
    return (a + b) / 2


def _log_softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Multiclass temperature scaling (Guo et al. 2017): T minimizing NLL of softmax(logits / T)."""
    rows = np.arange(len(y))

    def nll(log_t: float) -> float:
        return float(-_log_softmax(logits / math.exp(log_t))[rows, y].mean())

    return math.exp(_golden_min(nll, math.log(0.05), math.log(20.0)))


def apply_temperature(logits: np.ndarray, t: float) -> np.ndarray:
    """Probabilities softmax(logits / T)."""
    return np.exp(_log_softmax(logits / t))


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p) - np.log1p(-p)


def fit_binary_temperature(conf: np.ndarray, correct: np.ndarray) -> float:
    """Temperature on the confidence logit, for models that only report P(prediction is right)."""
    z, yk = _logit(np.asarray(conf, float)), np.asarray(correct, float)

    def nll(log_t: float) -> float:
        p = np.clip(1 / (1 + np.exp(-z / math.exp(log_t))), EPS, 1 - EPS)
        return float(-(yk * np.log(p) + (1 - yk) * np.log(1 - p)).mean())

    return math.exp(_golden_min(nll, math.log(0.05), math.log(20.0)))


def apply_binary_temperature(conf: np.ndarray, t: float) -> np.ndarray:
    """sigmoid(logit(conf) / T)."""
    return 1 / (1 + np.exp(-_logit(np.asarray(conf, float)) / t))
