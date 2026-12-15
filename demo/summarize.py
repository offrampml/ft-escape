"""Print the demo's headline numbers as Markdown, computed from the JSON twins of the reports.

Usage: python summarize.py examples/banking77 > examples/banking77/SUMMARY.md
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path


def pct(x: float) -> str:
    return f"{x:.1%}"


def ci(v: list[float]) -> str:
    return f"{v[0]:.1%} (95% CI {v[1]:.1%}–{v[2]:.1%})"


def main(folder: str) -> None:
    d = Path(folder)
    q = json.loads((d / "quality.json").read_text())
    small = json.loads((d.parent.parent / "demo" / "work" / "preds" / "small_model_summary.json").read_text())
    out = [f"# Demo results: Banking77 (generated {date.today().isoformat()})", "",
           "Real public data (Banking77, CC BY 4.0), real frontier calls (`claude -p`), CPU-only small model. "
           "Every number below is computed by the scripts in `demo/`; nothing is hand-entered.", "",
           "## Data (`convert`)",
           f"- {q['lines']:,} lines in the stand-in OpenAI fine-tuning file → {q['kept']:,} kept; "
           f"issues found: {', '.join(f'{k} {v}' for k, v in q['issue_counts'].items())}",
           f"- Splits train/val/test: {q['split_sizes']['train']:,} / {q['split_sizes']['val']:,} / {q['split_sizes']['test']:,}; "
           f"{q['labels']['n_labels']} labels", "",
           "## Small model (CPU)",
           f"- {small['model']}: trained in {small['train_seconds']} s on {small['n_train']:,} examples; "
           f"test accuracy {pct(small['test']['accuracy'])}; median latency {small['test']['latency_ms_p50']} ms per request", ""]
    for model in ("sonnet", "haiku"):
        meta = json.loads((d / f"frontier_{model}_test.meta.json").read_text())
        par = json.loads((d / f"parity_small_vs_{model}.json").read_text())
        n0, n1 = par["names"]
        s = par["summary"]
        out += [f"## Parity: small model vs {model} ({', '.join(meta['models_reported'])}, few-shot, {meta['shots_per_label']} examples per label)",
                f"- Frontier labeling cost: ${meta['total_cost_usd']:.2f} for {meta['n_predictions']:,} test messages in {meta['calls']} batched calls",
                f"- Accuracy: {n1} {ci(s[n1 + '_accuracy'])} vs {n0} {ci(s[n0 + '_accuracy'])}",
                f"- Macro-F1: {n1} {ci(s[n1 + '_macro_f1'])} vs {n0} {ci(s[n0 + '_macro_f1'])}",
                f"- Verdict: {'PASS' if par['verdict']['pass'] else 'NOT YET'} — {par['verdict']['text']}", ""]
    for name in ("cascade_sonnet", "cascade_sonnet_max"):
        c = json.loads((d / f"{name}.json").read_text())
        o, e = c["out_of_fold"], c["economics"]
        out += [f"## Cascade ({name}.html, target = {c['target']})",
                f"- Small model handles {ci(o['coverage'])} of traffic (out-of-fold)",
                f"- Cascade accuracy {ci(o['cascade_accuracy'])} vs frontier-only {ci(o['frontier_accuracy'])} "
                f"and small-only {ci(o['small_accuracy'])}",
                f"- Cost per 1M calls: frontier-only ${e['frontier_per_1m']:,.0f} → cascade ${e['cascade_per_1m']:,.2f} "
                f"(~{e['cost_ratio']:,.0f}× lower with the demo CPU model)"]
        for srow in e["sensitivity"][1:]:
            out.append(f"  - if the small model cost ${srow['small_per_1m']:,.0f} per 1M calls: ~{srow['ratio']:,.1f}× lower")
        if "mean_latency_ms" in e:
            out.append(f"- Mean latency ~{e['mean_latency_ms']:.0f} ms vs {e['frontier_only_latency_ms']:.0f} ms frontier-only")
        out.append(f"- Calibration: {c['calibration']['method']}, T = {c['calibration']['temperature']:.2f}, "
                   f"ECE {c['calibration']['ece_before']:.3f} → {c['calibration']['ece_after']:.3f}")
        out.append("")
    print("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1])
