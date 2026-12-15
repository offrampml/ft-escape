"""`parity`: is the candidate model at least as good as the model it replaces, on the same examples?

Compares two prediction files (reference = the model being replaced, candidate = the new model),
optionally against gold targets, with paired bootstrap 95% CIs and per-slice breakdowns.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Callable

import numpy as np

from . import judge as judge_mod
from . import metrics as M
from . import report
from .convert import detect_task
from .records import load_gold, load_predictions, prompt_text, write_json


def _label(text: str) -> str:
    return text.strip().lower()


def run_parity(
    reference_path: str | Path,
    candidate_path: str | Path,
    gold_path: str | Path | None = None,
    task: str = "auto",
    margin: float = 0.01,
    min_agreement: float = 0.95,
    slice_by: tuple[str, ...] = ("label", "length"),
    judge_model: str | None = None,
    names: tuple[str, str] = ("reference", "candidate"),
    n_boot: int = 1000,
    seed: int = 0,
    judge_runner: Callable[[str, str], str] | None = None,
) -> dict[str, Any]:
    """Compute parity metrics. Returns a JSON-serializable result dict (rendered by `render_parity_html`)."""
    ref, cand = load_predictions(reference_path), load_predictions(candidate_path)
    gold = load_gold(gold_path) if gold_path else None
    ids = sorted(set(ref) & set(cand) & (set(gold) if gold else set(ref)))
    if not ids:
        raise ValueError("no ids in common between the prediction files (and gold)")
    coverage = {"reference": len(ref), "candidate": len(cand), "gold": len(gold) if gold else None, "compared": len(ids)}
    r = [ref[i]["prediction"] for i in ids]
    c = [cand[i]["prediction"] for i in ids]
    g = [gold[i]["target"] for i in ids] if gold else None
    if task == "auto":
        task = detect_task(g if g else r)

    per: dict[str, np.ndarray] = {}  # per-example 0/1 or float arrays
    if task == "classification":
        per["agreement"] = np.array([_label(a) == _label(b) for a, b in zip(r, c)], float)
        if g:
            per[f"{names[0]}_accuracy"] = np.array([_label(a) == _label(b) for a, b in zip(r, g)], float)
            per[f"{names[1]}_accuracy"] = np.array([_label(a) == _label(b) for a, b in zip(c, g)], float)
    else:
        per["agreement_exact"] = np.array([M.exact_match(a, b) for a, b in zip(r, c)], float)
        per["agreement_token_f1"] = np.array([M.token_f1(b, a) for a, b in zip(r, c)])
        if g:
            for name, preds in zip(names, (r, c)):
                per[f"{name}_exact"] = np.array([M.exact_match(p, t) for p, t in zip(preds, g)], float)
                per[f"{name}_fuzzy"] = np.array([M.fuzzy_match(p, t) for p, t in zip(preds, g)], float)
                per[f"{name}_token_f1"] = np.array([M.token_f1(p, t) for p, t in zip(preds, g)])

    judged = None
    if judge_model and task != "classification":
        judged = _run_judge(ids, r, c, g, gold, names, judge_model, judge_runner)
        per.update(judged["arrays"])

    summary = {k: _ci(v, n_boot, seed) for k, v in per.items()}
    if task == "classification" and g:
        (ri, ci_, gi), vocab = M.encode_labels([_label(x) for x in r], [_label(x) for x in c], [_label(x) for x in g])
        k = len(vocab)
        for name, pred in zip(names, (ri, ci_)):
            summary[f"{name}_macro_f1"] = list(M.bootstrap(lambda idx, p=pred: M.macro_f1(gi[idx], p[idx], k), len(ids), n_boot, seed))
        summary["diff_macro_f1"] = list(M.bootstrap(
            lambda idx: M.macro_f1(gi[idx], ci_[idx], k) - M.macro_f1(gi[idx], ri[idx], k), len(ids), n_boot, seed))

    primary = _primary_metric(task, bool(g), judged is not None)
    verdict = _verdict(per, primary, names, bool(g), margin, min_agreement, n_boot, seed)
    slices = _slices(ids, r, c, g, gold, per, primary, names, slice_by, task, n_boot, seed)
    disagreements = _disagreements(ids, r, c, g, gold, task)
    return {
        "task": task, "names": list(names), "coverage": coverage, "summary": summary, "primary": primary,
        "verdict": verdict, "slices": slices, "disagreements": disagreements, "margin": margin,
        "min_agreement": min_agreement, "n_boot": n_boot, "seed": seed, "judge_model": judge_model,
        "judge_unparsed": judged["unparsed"] if judged else None,
        "inputs": {"reference": str(reference_path), "candidate": str(candidate_path), "gold": str(gold_path) if gold_path else None},
    }


def _ci(values: np.ndarray, n_boot: int, seed: int) -> list[float]:
    return list(M.mean_ci(values, n_boot, seed))


def _primary_metric(task: str, has_gold: bool, has_judge: bool) -> str:
    if task == "classification":
        return "accuracy" if has_gold else "agreement"
    if has_judge:
        return "judge_pass"
    return "token_f1" if has_gold else "agreement_token_f1"


def _verdict(per, primary, names, has_gold, margin, min_agreement, n_boot, seed) -> dict[str, Any]:
    """Non-inferiority (with gold) or minimum agreement (without gold) on the primary metric."""
    if has_gold:
        a, b = per[f"{names[0]}_{primary}"], per[f"{names[1]}_{primary}"]
        valid = ~(np.isnan(a) | np.isnan(b))
        diff = b[valid] - a[valid]
        point, lo, hi = M.mean_ci(diff, n_boot, seed)
        passed = lo > -margin
        text = (f"{names[1]} is non-inferior to {names[0]} on {primary}: the 95% CI of the difference "
                f"({lo:+.1%} to {hi:+.1%}) stays above -{margin:.1%}." if passed else
                f"Not shown non-inferior on {primary}: the 95% CI of the difference ({lo:+.1%} to {hi:+.1%}) "
                f"crosses the -{margin:.1%} margin.")
        return {"test": "non-inferiority", "metric": primary, "diff": [point, lo, hi], "pass": bool(passed), "text": text}
    v = per[primary]
    point, lo, hi = M.mean_ci(v[~np.isnan(v)], n_boot, seed)
    passed = lo >= min_agreement
    text = (f"{names[1]} matches {names[0]} on {point:.1%} of examples (95% CI {lo:.1%} to {hi:.1%}); "
            f"target is at least {min_agreement:.0%}.")
    return {"test": "agreement", "metric": primary, "value": [point, lo, hi], "pass": bool(passed), "text": text}


def _slice_values(key: str, ids, r, g, gold) -> list[str] | None:
    if key == "label":
        return [x.strip() for x in (g if g else r)]
    if key == "length":
        if not gold:
            return None
        lengths = np.array([len(prompt_text(gold[i])) for i in ids])
        t1, t2 = np.quantile(lengths, [1 / 3, 2 / 3])
        return [f"short (<= {t1:.0f} chars)" if n <= t1 else f"medium (<= {t2:.0f} chars)" if n <= t2 else f"long (> {t2:.0f} chars)"
                for n in lengths]
    if gold and any(key in gold[i] or key in (gold[i].get("meta") or {}) for i in ids):
        return [str(gold[i].get(key, (gold[i].get("meta") or {}).get(key, "(missing)"))) for i in ids]
    return None


def _slices(ids, r, c, g, gold, per, primary, names, slice_by, task, n_boot, seed) -> list[dict[str, Any]]:
    """Per-slice metrics for the primary metric and agreement, worst candidate-minus-reference first."""
    out = []
    agree_key = "agreement" if task == "classification" else "agreement_token_f1"
    for key in slice_by:
        values = _slice_values(key, ids, r, g, gold)
        if values is None:
            continue
        arr = np.array(values)
        rows = []
        for value, n in Counter(values).most_common():
            mask = arr == value
            row: dict[str, Any] = {"value": value, "n": int(n), "agreement": float(per[agree_key][mask].mean())}
            if g:
                a, b = per[f"{names[0]}_{primary}"][mask], per[f"{names[1]}_{primary}"][mask]
                row[names[0]] = float(np.nanmean(a))
                row[names[1]] = float(np.nanmean(b))
                row["diff"] = M.mean_ci(b - a, min(n_boot, 500), seed)
            rows.append(row)
        if g:
            rows.sort(key=lambda x: (x["diff"][0], -x["n"]))
        out.append({"key": key, "rows": rows})
    return out


def _disagreements(ids, r, c, g, gold, task, limit: int = 30) -> dict[str, Any]:
    """Most frequent (reference -> candidate) disagreement pairs and example rows."""
    pairs = Counter()
    examples = []
    for k, i in enumerate(ids):
        same = _label(r[k]) == _label(c[k]) if task == "classification" else M.exact_match(r[k], c[k])
        if same:
            continue
        pairs[(r[k].strip()[:60], c[k].strip()[:60])] += 1
        if len(examples) < limit:
            right = None
            if g:
                ok_r, ok_c = _label(r[k]) == _label(g[k]), _label(c[k]) == _label(g[k])
                right = "both wrong" if not (ok_r or ok_c) else "reference" if ok_r else "candidate"
            examples.append({"id": i, "input": prompt_text(gold[i])[:240] if gold else "", "gold": g[k][:240] if g else None,
                             "reference": r[k][:240], "candidate": c[k][:240], "right": right})
    return {"pairs": [{"reference": a, "candidate": b, "count": n} for (a, b), n in pairs.most_common(15)], "examples": examples}


def _run_judge(ids, r, c, g, gold, names, model, runner) -> dict[str, Any]:
    """LLM-judge pass rates: both models vs gold when gold exists, else candidate vs reference."""
    run = runner or judge_mod.run_claude
    arrays, unparsed = {}, 0
    targets = [(names[0], r), (names[1], c)] if g else [(names[1], c)]
    for name, preds in targets:
        items = [{"id": i, "input": prompt_text(gold[i]) if gold else "", "reference": (g[k] if g else r[k]), "candidate": preds[k]}
                 for k, i in enumerate(ids)]
        verdicts = judge_mod.judge(items, model=model, runner=run)
        unparsed += sum(v is None for v in verdicts.values())
        key = f"{name}_judge_pass" if g else "judge_pass"
        arrays[key] = np.array([np.nan if verdicts[i] is None else float(verdicts[i]) for i in ids])
    return {"arrays": arrays, "unparsed": unparsed}


METRIC_LABELS = {"accuracy": "Accuracy", "macro_f1": "Macro-F1", "exact": "Exact match", "fuzzy": "Fuzzy match (ratio >= 0.9)",
                 "token_f1": "Token F1", "judge_pass": "LLM-judge pass rate"}


def render_parity_html(res: dict[str, Any], title: str = "Parity report") -> str:
    """Self-contained HTML parity report."""
    names, s, v = res["names"], res["summary"], res["verdict"]
    cls = "pass" if v["pass"] else "fail"
    headline = f'<div class="headline"><span class="{cls}">{"PASS" if v["pass"] else "NOT YET"}</span> · {report.esc(v["text"])}</div>'

    rows, colors = [], {names[0]: "var(--s2)", names[1]: "var(--s1)"}
    for metric in ("accuracy", "macro_f1", "exact", "fuzzy", "token_f1", "judge_pass"):
        for name in names:
            key = f"{name}_{metric}"
            if key in s:
                p, lo, hi = s[key]
                rows.append({"label": f"{name} · {METRIC_LABELS[metric]}", "value": p, "lo": lo, "hi": hi, "color": colors[name]})
    for key in ("agreement", "agreement_exact", "agreement_token_f1", "judge_pass"):
        if key in s:
            p, lo, hi = s[key]
            rows.append({"label": key.replace("_", " "), "value": p, "lo": lo, "hi": hi, "color": "var(--s3)"})
    lo_x = max(0.0, min(r["lo"] for r in rows) - 0.05)
    chart = report.interval_chart(rows, (float(np.floor(lo_x * 10) / 10), 1.0))

    tiles = [("Examples compared", f"{res['coverage']['compared']:,}")]
    if "diff" in v:
        tiles.append((f"{names[1]} − {names[0]}", f"{v['diff'][0]:+.1%}", f"95% CI {v['diff'][1]:+.1%} to {v['diff'][2]:+.1%}"))
    agree_key = "agreement" if "agreement" in s else "agreement_exact"
    tiles.append(("Agreement", f"{s[agree_key][0]:.1%}", f"95% CI {s[agree_key][1]:.1%} to {s[agree_key][2]:.1%}"))
    if "diff_macro_f1" in s:
        d = s["diff_macro_f1"]
        tiles.append(("Macro-F1 difference", f"{d[0]:+.1%}", f"95% CI {d[1]:+.1%} to {d[2]:+.1%}"))

    slice_html = ""
    for sl in res["slices"]:
        has_gold = sl["rows"] and "diff" in sl["rows"][0]
        if has_gold:
            table_rows = [[x["value"], x["n"], f"{x[names[0]]:.1%}", f"{x[names[1]]:.1%}",
                           report.Raw(f'<span class="{"fail" if x["diff"][2] < 0 else ""}">{x["diff"][0]:+.1%}</span>'),
                           f"{x['diff'][1]:+.1%} to {x['diff'][2]:+.1%}", f"{x['agreement']:.1%}"] for x in sl["rows"]]
            headers = ["Slice", "n", names[0], names[1], "Diff", "95% CI", "Agreement"]
        else:
            table_rows = [[x["value"], x["n"], f"{x['agreement']:.1%}"] for x in sl["rows"]]
            headers = ["Slice", "n", "Agreement"]
        slice_html += (f"<h3>By {report.esc(sl['key'])}</h3>" + report.table(headers, table_rows, scroll=len(table_rows) > 12))
    note_slices = ("<p class='note'>Sorted worst first by the candidate-minus-reference difference on the primary metric. "
                   "Red marks a slice whose whole 95% interval is below zero. Small slices have wide intervals; "
                   "treat them as places to look, not verdicts.</p>")

    d = res["disagreements"]
    pair_html = report.table([f"{names[0]} said", f"{names[1]} said", "Count"], [[p["reference"], p["candidate"], p["count"]] for p in d["pairs"]])
    ex_rows = [[e["input"], e["gold"] or "", e["reference"], e["candidate"], e["right"] or ""] for e in d["examples"]]
    ex_html = report.table(["Input", "Gold", names[0], names[1], "Who is right"], ex_rows, scroll=True)

    inputs = res["inputs"]
    judge_note = ""
    if res["judge_model"]:
        judge_note = f"<li>LLM judge: <code>claude -p --model {report.esc(res['judge_model'])}</code>; {res['judge_unparsed']} verdicts unparsed and excluded.</li>"
    body = f"""
{headline}
{report.tiles(tiles)}
<h2>Metrics with 95% bootstrap intervals</h2>
{chart}
{report.legend([(names[0], "var(--s2)"), (names[1], "var(--s1)"), ("agreement between them", "var(--s3)")])}
<h2>Slices</h2>{note_slices}{slice_html}
<h2>Where they disagree</h2>{pair_html}
<h3>Examples</h3>{ex_html}
<h2>Method</h2>
<ul class="note">
<li>Task: {report.esc(res['task'])}. Primary metric: {report.esc(res['primary'])}. Compared on ids present in every file
 (reference {res['coverage']['reference']:,}, candidate {res['coverage']['candidate']:,}, gold {res['coverage']['gold'] or 'none'}).</li>
<li>Intervals: percentile bootstrap over examples, {res['n_boot']} resamples, seed {res['seed']}; differences are paired
 (both models scored on the same resampled examples).</li>
<li>Non-inferiority margin: {res['margin']:.1%}. Agreement target without gold: {res['min_agreement']:.0%}.</li>
{judge_note}
<li>Inputs: <code>{report.esc(inputs['reference'])}</code>, <code>{report.esc(inputs['candidate'])}</code>, <code>{report.esc(inputs['gold'] or '-')}</code>.</li>
</ul>"""
    return report.page(title, body, subtitle=f"ft-escape parity · {names[0]} vs {names[1]}")


def write_parity(res: dict[str, Any], out_html: str | Path, title: str = "Parity report") -> None:
    """Write the HTML report and a JSON twin next to it."""
    Path(out_html).parent.mkdir(parents=True, exist_ok=True)
    Path(out_html).write_text(render_parity_html(res, title), encoding="utf-8")
    write_json(Path(out_html).with_suffix(".json"), res)
