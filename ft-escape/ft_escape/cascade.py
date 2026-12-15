"""`cascade`: route each request to the small model when it is confident, else to the frontier model.

Given per-example small-model predictions with confidence, frontier-model predictions and gold labels:
1. calibrate the small model's confidence (temperature scaling; ECE and reliability diagrams before/after),
2. trace the coverage / accuracy / cost / latency frontier over all thresholds,
3. pick the threshold with the most small-model traffic whose accuracy meets the target, using
   2-fold cross-fitting (fit on one half, measure on the other) so the headline is out-of-sample.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from . import calibration as C
from . import metrics as M
from . import report
from .records import load_gold, load_predictions, write_json, write_jsonl

DEFAULT_COSTS = {
    "small_cost_per_call": 0.0,
    "frontier_cost_per_call": 0.0,
    "small_latency_ms": None,
    "frontier_latency_ms": None,
    "small_basis": "not provided",
    "frontier_basis": "not provided",
    "latency_basis": "not provided",
}


def _same(a: str, b: str) -> bool:
    return a.strip().lower() == b.strip().lower()


def _raw_conf(row: dict[str, Any]) -> float:
    if row.get("confidence") is not None:
        return float(row["confidence"])
    if row.get("probs"):
        return float(max(row["probs"].values()))
    raise ValueError(f"id {row['id']!r}: small-model prediction needs 'confidence' or 'probs'")


def _logit_matrix(rows: list[dict[str, Any]], vocab: list[str]) -> np.ndarray:
    return np.log(np.array([[max(float(r["probs"].get(v, 0.0)), C.EPS) for v in vocab] for r in rows]))


def calibrate(eval_rows, eval_gold, calib_rows=None, calib_gold=None) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Return (raw confidence, calibrated confidence, info) for the eval rows.

    Uses multiclass temperature scaling when every row has `probs`, else temperature on the confidence logit.
    Fits on the calibration set when given, otherwise in-sample on the eval set (flagged in `info`).
    """
    fit_rows, fit_gold = (calib_rows, calib_gold) if calib_rows else (eval_rows, eval_gold)
    raw = np.array([_raw_conf(r) for r in eval_rows])
    multiclass = all(r.get("probs") for r in eval_rows + fit_rows)
    info: dict[str, Any] = {"fit_on": "calibration set" if calib_rows else "eval set (in-sample)", "n_fit": len(fit_rows)}
    if multiclass:
        vocab = sorted({k for r in eval_rows + fit_rows for k in r["probs"]})
        index = {v.strip().lower(): i for i, v in enumerate(vocab)}
        y = np.array([index.get(t.strip().lower(), -1) for t in fit_gold])
        keep = y >= 0
        t = C.fit_temperature(_logit_matrix([r for r, k in zip(fit_rows, keep) if k], vocab), y[keep])
        probs = C.apply_temperature(_logit_matrix(eval_rows, vocab), t)
        cal = np.array([probs[i, index[r["prediction"].strip().lower()]] if r["prediction"].strip().lower() in index
                        else probs[i].max() for i, r in enumerate(eval_rows)])
        info.update(method="multiclass temperature scaling", temperature=t, fit_skipped_unknown_gold=int((~keep).sum()))
    else:
        fit_conf = np.array([_raw_conf(r) for r in fit_rows])
        fit_ok = np.array([_same(r["prediction"], g) for r, g in zip(fit_rows, fit_gold)], float)
        t = C.fit_binary_temperature(fit_conf, fit_ok)
        cal = C.apply_binary_temperature(raw, t)
        info.update(method="binary temperature on confidence logit", temperature=t)
    return raw, cal, info


def curve(conf: np.ndarray, small_ok: np.ndarray, frontier_ok: np.ndarray) -> dict[str, np.ndarray]:
    """Cascade outcomes for every valid cut: the k most confident examples go to the small model.

    Cuts are only placed between distinct confidence values, so a threshold reproduces them exactly.
    """
    order = np.argsort(-conf, kind="stable")
    c, s, f = conf[order], small_ok[order], frontier_ok[order]
    n = len(c)
    cum_s = np.concatenate([[0.0], np.cumsum(s)])
    cum_f = np.concatenate([[0.0], np.cumsum(f)])
    ks = np.array([k for k in range(n + 1) if k in (0, n) or c[k - 1] > c[k]])
    acc = (cum_s[ks] + (cum_f[n] - cum_f[ks])) / n
    thresholds = np.array([np.inf if k == 0 else c[k - 1] for k in ks])
    return {"k": ks, "coverage": ks / n, "accuracy": acc, "threshold": thresholds}


def fit_threshold(conf, small_ok, frontier_ok, target: float) -> float:
    """Lowest threshold (most small-model traffic) whose cascade accuracy is >= target; inf if none."""
    cv = curve(conf, small_ok, frontier_ok)
    ok = np.where(cv["accuracy"] >= target - 1e-12)[0]
    return float(cv["threshold"][ok.max()]) if len(ok) else float("inf")


def resolve_target(target: str | float, conf, small_ok, frontier_ok) -> float:
    """Turn 'frontier' (frontier-only accuracy), 'max' (best accuracy any threshold reaches) or a number into a float."""
    if target == "frontier":
        return float(frontier_ok.mean())
    if target == "max":
        return float(curve(conf, small_ok, frontier_ok)["accuracy"].max())
    return float(target)


def _fold(rid: str, folds: int) -> int:
    return int(hashlib.sha256(rid.encode()).hexdigest()[:8], 16) % folds


def run_cascade(
    small_path: str | Path,
    frontier_path: str | Path,
    gold_path: str | Path,
    calib_small_path: str | Path | None = None,
    calib_gold_path: str | Path | None = None,
    target: str | float = "frontier",
    costs: dict[str, Any] | None = None,
    folds: int = 2,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Fit and evaluate a confidence-threshold cascade. Returns a JSON-serializable result dict."""
    costs = {**DEFAULT_COSTS, **(costs or {})}
    small, frontier, gold = load_predictions(small_path), load_predictions(frontier_path), load_gold(gold_path)
    ids = sorted(set(small) & set(frontier) & set(gold))
    if len(ids) < 20:
        raise ValueError(f"only {len(ids)} ids in common between small, frontier and gold; need at least 20")
    rows = [small[i] for i in ids]
    g = [gold[i]["target"] for i in ids]
    s_ok = np.array([_same(small[i]["prediction"], t) for i, t in zip(ids, g)], float)
    f_ok = np.array([_same(frontier[i]["prediction"], t) for i, t in zip(ids, g)], float)

    calib_rows = calib_gold = None
    if calib_small_path and calib_gold_path:
        cs, cg = load_predictions(calib_small_path), load_gold(calib_gold_path)
        cids = sorted(set(cs) & set(cg))
        calib_rows, calib_gold = [cs[i] for i in cids], [cg[i]["target"] for i in cids]
    raw, conf, cal_info = calibrate(rows, g, calib_rows, calib_gold)
    cal_info.update(ece_before=C.ece(raw, s_ok), ece_after=C.ece(conf, s_ok),
                    reliability_before=C.reliability(raw, s_ok), reliability_after=C.reliability(conf, s_ok))

    # Out-of-fold operating point: fit the threshold on the other folds, apply to this fold.
    fold = np.array([_fold(i, folds) for i in ids])
    to_small = np.zeros(len(ids), bool)
    fold_info = []
    for k in range(folds):
        fit, held = fold != k, fold == k
        tgt = resolve_target(target, conf[fit], s_ok[fit], f_ok[fit])
        t = fit_threshold(conf[fit], s_ok[fit], f_ok[fit], tgt)
        to_small[held] = conf[held] >= t
        fold_info.append({"fold": k, "n_fit": int(fit.sum()), "n_eval": int(held.sum()), "target": tgt, "threshold": t,
                          "coverage": float(to_small[held].mean())})
    casc_ok = np.where(to_small, s_ok, f_ok)
    oof = {
        "coverage": M.mean_ci(to_small.astype(float), n_boot, seed),
        "cascade_accuracy": M.mean_ci(casc_ok, n_boot, seed),
        "frontier_accuracy": M.mean_ci(f_ok, n_boot, seed),
        "small_accuracy": M.mean_ci(s_ok, n_boot, seed),
        "cascade_minus_frontier": M.mean_ci(casc_ok - f_ok, n_boot, seed),
        "folds": fold_info,
    }

    # Deployment threshold: fit on all examples (in-sample; the out-of-fold numbers above are the honest estimate).
    full_target = resolve_target(target, conf, s_ok, f_ok)
    deploy_t = fit_threshold(conf, s_ok, f_ok, full_target)

    small_lat = costs["small_latency_ms"]
    latencies = [float(small[i]["latency_ms"]) for i in ids if small[i].get("latency_ms") is not None]
    if small_lat is None and latencies:
        small_lat = float(np.median(latencies))
        costs["small_latency_basis"] = f"median of {len(latencies)} measured latency_ms values in the small-model file"
    costs["small_latency_ms"] = small_lat

    cv = curve(conf, s_ok, f_ok)
    grid = _grid(cv, conf, s_ok, f_ok, costs)
    op_cov = oof["coverage"][0]
    economics = _economics(op_cov, costs)
    return {
        "n": len(ids), "target": target, "target_value": full_target, "calibration": cal_info, "out_of_fold": oof,
        "deploy_threshold": deploy_t, "grid": grid, "economics": economics, "costs": costs,
        "curve": {"coverage": cv["coverage"].tolist(), "accuracy": cv["accuracy"].tolist()},
        "n_boot": n_boot, "seed": seed, "folds": folds,
        "inputs": {"small": str(small_path), "frontier": str(frontier_path), "gold": str(gold_path),
                   "calib_small": str(calib_small_path) if calib_small_path else None},
        "_routing": {"ids": ids, "to_small": to_small.tolist(), "conf": conf.tolist()},
    }


def cost_per_call(coverage: float, costs: dict[str, Any]) -> float:
    """Small model runs on every request; the frontier only on the routed share."""
    return costs["small_cost_per_call"] + (1 - coverage) * costs["frontier_cost_per_call"]


def _economics(coverage: float, costs: dict[str, Any]) -> dict[str, Any]:
    f = costs["frontier_cost_per_call"]
    c = cost_per_call(coverage, costs)
    out: dict[str, Any] = {"coverage": coverage, "frontier_per_1m": f * 1e6, "cascade_per_1m": c * 1e6,
                           "cost_ratio": (f / c) if c > 0 else None,
                           "cost_ratio_ceiling": (1 / (1 - coverage)) if coverage < 1 else None}
    sens = []
    for small_per_1m in (0.0, 1.0, 10.0, 50.0, 100.0):
        cc = small_per_1m / 1e6 + (1 - coverage) * f
        sens.append({"small_per_1m": small_per_1m, "cascade_per_1m": cc * 1e6, "ratio": (f / cc) if cc > 0 else None})
    out["sensitivity"] = sens
    ls, lf = costs["small_latency_ms"], costs["frontier_latency_ms"]
    if ls is not None and lf is not None:
        out["mean_latency_ms"] = ls + (1 - coverage) * lf
        out["frontier_only_latency_ms"] = lf
    return out


def _grid(cv, conf, s_ok, f_ok, costs, points=(0.0, 0.25, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0)) -> list[dict[str, Any]]:
    """Operating points at (or just below) a grid of coverages."""
    rows = []
    order = np.argsort(-conf, kind="stable")
    for p in points:
        j = int(np.where(cv["coverage"] <= p + 1e-12)[0].max())
        k = int(cv["k"][j])
        kept, routed = order[:k], order[k:]
        rows.append({
            "coverage": float(cv["coverage"][j]), "threshold": float(cv["threshold"][j]),
            "small_acc_on_kept": float(s_ok[kept].mean()) if k else None,
            "frontier_acc_on_routed": float(f_ok[routed].mean()) if len(routed) else None,
            "cascade_accuracy": float(cv["accuracy"][j]),
            "cost_per_1m": cost_per_call(float(cv["coverage"][j]), costs) * 1e6,
        })
    return rows


def write_routing(res: dict[str, Any], small_path, frontier_path, out_path) -> int:
    """Write the cascade's out-of-fold predictions (one row per id, with the route taken)."""
    small, frontier = load_predictions(small_path), load_predictions(frontier_path)
    r = res["_routing"]
    return write_jsonl(out_path, (
        {"id": i, "prediction": (small if s else frontier)[i]["prediction"], "route": "small" if s else "frontier",
         "confidence": round(c, 6)} for i, s, c in zip(r["ids"], r["to_small"], r["conf"])))


def _money(x: float) -> str:
    return f"${x:,.2f}" if x < 100 else f"${x:,.0f}"


def render_cascade_html(res: dict[str, Any], title: str = "Cascade report") -> str:
    """Self-contained HTML cascade report."""
    o, e, cal, costs = res["out_of_fold"], res["economics"], res["calibration"], res["costs"]
    cov, casc, fr, sm = o["coverage"], o["cascade_accuracy"], o["frontier_accuracy"], o["small_accuracy"]
    names = {"frontier": "frontier-only accuracy", "max": "the best accuracy any threshold reaches"}
    target_txt = names.get(str(res["target"])) or f"{float(res['target']):.1%} accuracy"
    ratio = f"~{e['cost_ratio']:.1f}× lower" if e.get("cost_ratio") else "n/a (no prices given)"
    meets = casc[0] >= (fr[0] if res["target"] in ("frontier", "max") else float(res["target"]))
    headline = (f"The small model handles <b>{cov[0]:.1%}</b> of traffic (out-of-fold; 95% CI {cov[1]:.1%}–{cov[2]:.1%}) "
                f"when the threshold is fit to reach {target_txt}. Cascade accuracy <b>{casc[0]:.1%}</b> (CI {casc[1]:.1%}–{casc[2]:.1%}) vs "
                f"frontier-only {fr[0]:.1%} and small-only {sm[0]:.1%}"
                f"{'' if meets else ' — target missed out-of-fold'}. "
                f"Cost per 1M calls {_money(e['frontier_per_1m'])} → {_money(e['cascade_per_1m'])} ({ratio}) under the price assumptions below.")
    d = o["cascade_minus_frontier"]
    tiles = report.tiles([
        ("Small-model share", f"{cov[0]:.1%}", f"CI {cov[1]:.1%}–{cov[2]:.1%}"),
        ("Cascade accuracy", f"{casc[0]:.1%}", f"CI {casc[1]:.1%}–{casc[2]:.1%}"),
        ("Frontier-only", f"{fr[0]:.1%}", f"CI {fr[1]:.1%}–{fr[2]:.1%}"),
        ("Small-only", f"{sm[0]:.1%}", f"CI {sm[1]:.1%}–{sm[2]:.1%}"),
        ("Cascade − frontier", f"{d[0]:+.1%}", f"CI {d[1]:+.1%} to {d[2]:+.1%}"),
        ("Cost ratio", ratio, f"ceiling {e['cost_ratio_ceiling']:.1f}× if small model were free" if e.get("cost_ratio_ceiling") else ""),
        ("ECE", f"{cal['ece_before']:.3f} → {cal['ece_after']:.3f}", f"T = {cal['temperature']:.2f}"),
    ])

    cvx, cvy = res["curve"]["coverage"], res["curve"]["accuracy"]
    lo_y = max(0.0, min(min(cvy), fr[0]) - 0.05)
    lo_y = float(np.floor(lo_y * 20) / 20)
    frontier_curve = report.line_chart(
        [{"name": "Cascade accuracy (all thresholds)", "points": list(zip(cvx, cvy)), "color": "var(--s1)"},
         {"name": "Frontier-only accuracy", "points": [(0, fr[0]), (1, fr[0])], "color": "var(--s2)", "dashed": True}],
        (0, 1), (lo_y, 1.0), "Share of traffic answered by the small model", "Accuracy",
        markers=[{"x": cov[0], "y": casc[0], "label": f"Operating point: {cov[0]:.1%} small, {casc[0]:.1%}", "color": "var(--s3)"}])

    def rel_points(bins):
        return [(b["conf"], b["acc"]) for b in bins]

    reliability = report.line_chart(
        [{"name": "Perfect calibration", "points": [(0, 0), (1, 1)], "color": "var(--text-2)", "dashed": True},
         {"name": "Before temperature scaling", "points": rel_points(cal["reliability_before"]), "color": "var(--s2)", "dots": True},
         {"name": "After temperature scaling", "points": rel_points(cal["reliability_after"]), "color": "var(--s1)", "dots": True}],
        (0, 1), (0, 1), "Mean confidence in bin", "Accuracy in bin", width=560, height=360)

    grid_rows = [[f"{r['coverage']:.0%}", "—" if r["threshold"] == float("inf") else f"{r['threshold']:.3f}",
                  "—" if r["small_acc_on_kept"] is None else f"{r['small_acc_on_kept']:.1%}",
                  "—" if r["frontier_acc_on_routed"] is None else f"{r['frontier_acc_on_routed']:.1%}",
                  f"{r['cascade_accuracy']:.1%}", _money(r["cost_per_1m"])] for r in res["grid"]]
    grid_html = report.table(["Small-model share", "Confidence ≥", "Small acc. (kept)", "Frontier acc. (routed)",
                              "Cascade acc.", "Cost / 1M calls"], grid_rows)
    sens_rows = [[_money(s["small_per_1m"]), _money(s["cascade_per_1m"]), f"{s['ratio']:.1f}×" if s["ratio"] else "—"] for s in e["sensitivity"]]
    sens_html = report.table(["Small model cost / 1M calls (assumed)", "Cascade cost / 1M calls", "Cost drop vs frontier-only"], sens_rows)

    lat_html = ""
    if "mean_latency_ms" in e:
        lat_html = (f"<p>Mean latency: small model {costs['small_latency_ms']:.2f} ms on every call plus the frontier "
                    f"({costs['frontier_latency_ms']:.0f} ms; basis below) on the {1 - cov[0]:.0%} routed share ≈ "
                    f"<b>{e['mean_latency_ms']:.0f} ms</b> vs {e['frontier_only_latency_ms']:.0f} ms frontier-only. "
                    f"{1 - cov[0]:.0%} of requests still wait on the frontier, so p99 latency only improves when that share is below 1%.</p>")
    folds = report.table(["Fold", "Fit n", "Eval n", "Target (fit half)", "Threshold", "Small share on eval half"],
                         [[f["fold"], f["n_fit"], f["n_eval"], f"{f['target']:.1%}", f"{f['threshold']:.3f}", f"{f['coverage']:.0%}"] for f in o["folds"]])
    body = f"""
<div class="headline">{report.Raw(headline)}</div>
{tiles}
<h2>Coverage vs accuracy</h2>
<p class="note">Each point is one confidence threshold: requests at or above it are answered by the small model, the rest go to the frontier model.
The dot is the out-of-fold operating point.</p>
{frontier_curve}
{report.legend([("Cascade (all thresholds)", "var(--s1)"), ("Frontier-only", "var(--s2)"), ("Operating point", "var(--s3)")])}
<h2>Operating points</h2>{grid_html}
<h2>Cost and latency</h2>
<p>Frontier: {_money(costs['frontier_cost_per_call'] * 1e6)} per 1M calls — {report.esc(costs['frontier_basis'])}.<br>
Small model: {_money(costs['small_cost_per_call'] * 1e6)} per 1M calls — {report.esc(costs['small_basis'])}.<br>
The small model runs on every request; the frontier runs only on the routed share. Because the ratio depends on the small
model's serving cost, here is the same operating point under other assumptions:</p>
{sens_html}
{lat_html}
<h2>Calibration</h2>
<p>{report.esc(cal['method'])}, fit on the {report.esc(cal['fit_on'])} (n = {cal['n_fit']:,}); T = {cal['temperature']:.2f}.
Expected calibration error on the evaluation set: {cal['ece_before']:.3f} before, {cal['ece_after']:.3f} after (15 bins).</p>
{reliability}
{report.legend([("Before", "var(--s2)"), ("After", "var(--s1)"), ("Perfect calibration", "var(--text-2)")])}
<h2>Method</h2>
<ul class="note">
<li>{res['n']:,} examples with small-model, frontier and gold labels. Threshold fitting uses {res['folds']}-fold cross-fitting
 (folds by id hash): each fold's threshold is fit on the other folds to reach {report.esc(target_txt)} there, then applied to the held-out fold.
 The headline numbers pool those held-out decisions.</li>
<li>Deployment threshold fit on all examples: confidence ≥ {res['deploy_threshold']:.4f} (target {res['target_value']:.1%}; in-sample).</li>
{''.join(f'<li>Fold {f["fold"]}: threshold {f["threshold"]:.4f}, small share {f["coverage"]:.0%}.</li>' for f in o['folds'])}
<li>Intervals: percentile bootstrap over examples ({res['n_boot']} resamples, seed {res['seed']}).</li>
<li>Latency basis: {report.esc(costs.get('small_latency_basis', costs['latency_basis']))}; frontier latency: {report.esc(costs['latency_basis'])}.</li>
</ul>
{folds}"""
    return report.page(title, body, subtitle="ft-escape cascade · small model with frontier fallback")


def write_cascade(res: dict[str, Any], out_html: str | Path, title: str = "Cascade report") -> None:
    """Write the HTML report and a JSON twin (without per-example routing) next to it."""
    Path(out_html).parent.mkdir(parents=True, exist_ok=True)
    Path(out_html).write_text(render_cascade_html(res, title), encoding="utf-8")
    write_json(Path(out_html).with_suffix(".json"), {k: v for k, v in res.items() if not k.startswith("_")})
