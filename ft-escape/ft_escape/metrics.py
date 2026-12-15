"""Metrics and paired bootstrap confidence intervals."""

from __future__ import annotations

import re
import string
from collections import Counter
from difflib import SequenceMatcher
from typing import Callable, Sequence

import numpy as np

_PUNCT = re.compile(f"[{re.escape(string.punctuation)}]")


def norm_text(text: str) -> str:
    """Lowercase, drop punctuation, collapse whitespace (SQuAD-style normalization)."""
    return " ".join(_PUNCT.sub(" ", text.lower()).split())


def exact_match(a: str, b: str) -> bool:
    """Equal after normalization."""
    return norm_text(a) == norm_text(b)


def token_f1(pred: str, ref: str) -> float:
    """Bag-of-tokens F1 between two strings after normalization."""
    p, r = norm_text(pred).split(), norm_text(ref).split()
    if not p and not r:
        return 1.0
    common = sum((Counter(p) & Counter(r)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(r)
    return 2 * precision * recall / (precision + recall)


def fuzzy_match(a: str, b: str, threshold: float = 0.9) -> bool:
    """Character-level similarity (difflib ratio) at or above `threshold` after normalization."""
    return SequenceMatcher(None, norm_text(a), norm_text(b)).ratio() >= threshold


def encode_labels(*columns: Sequence[str]) -> tuple[list[np.ndarray], list[str]]:
    """Map string labels from several aligned columns to shared integer ids."""
    vocab = sorted({x for col in columns for x in col})
    index = {x: i for i, x in enumerate(vocab)}
    return [np.array([index[x] for x in col], dtype=np.int64) for col in columns], vocab


def macro_f1(gold: np.ndarray, pred: np.ndarray, n_classes: int) -> float:
    """Macro-averaged F1 over the classes that appear in gold (integer-encoded labels)."""
    tp = np.bincount(gold[gold == pred], minlength=n_classes).astype(float)
    gold_n = np.bincount(gold, minlength=n_classes).astype(float)
    pred_n = np.bincount(pred, minlength=n_classes).astype(float)
    present = gold_n > 0
    denom = gold_n + pred_n
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return float(f1[present].mean()) if present.any() else 0.0


def bootstrap(
    stat: Callable[[np.ndarray], float],
    n: int,
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Percentile bootstrap over example indices: returns (point, lo, hi).

    `stat` takes an index array and returns a number. Calling it with the same resampled indices
    for two models gives a *paired* interval for their difference.
    """
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    point = stat(np.arange(n))
    draws = np.array([stat(rng.integers(0, n, n)) for _ in range(n_boot)])
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return float(point), float(lo), float(hi)


def mean_ci(values: np.ndarray, n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """Bootstrap CI of the mean of a per-example value array."""
    values = np.asarray(values, dtype=float)
    return bootstrap(lambda idx: float(values[idx].mean()), len(values), n_boot, seed)
