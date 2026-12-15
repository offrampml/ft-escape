"""Command line: `python -m ft_escape <command>` (or `ft-escape <command>` when installed)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from . import __version__

log = logging.getLogger("ft_escape")


def _fractions(text: str) -> tuple[float, float, float]:
    parts = tuple(float(x) for x in text.split(","))
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("expected three comma-separated fractions, e.g. 0.8,0.1,0.1")
    return parts  # type: ignore[return-value]


def cmd_convert(a: argparse.Namespace) -> None:
    from .convert import convert

    s = convert(a.input, a.out, fractions=a.split, seed=a.seed, task=a.task, max_tokens=a.max_tokens)
    log.info("kept %d of %d lines (task=%s); splits %s", s["kept"], s["lines"], s["task"], s["split_sizes"])
    log.info("issues: %s", json.dumps(s["issue_counts"]))
    log.info("report: %s", Path(a.out) / "quality.html")


def cmd_train_plan(a: argparse.Namespace) -> None:
    from .trainplan import write_plan

    est = write_plan(a.converted, a.out, base_model=a.base_model, together_model=a.together_model, epochs=a.epochs,
                     lora_r=a.lora_r, learning_rate=a.lr, prices_path=a.prices)
    log.info("training tokens (estimate): %s; GPU hours (estimate): %.1f-%.1f", f"{est['training_tokens']:,}", *est["gpu_hours"])
    log.info("plan: %s", Path(a.out) / "PLAN.md")


def cmd_parity(a: argparse.Namespace) -> None:
    from .parity import run_parity, write_parity

    res = run_parity(a.reference, a.candidate, a.gold, task=a.task, margin=a.margin, min_agreement=a.min_agreement,
                     slice_by=tuple(x for x in a.slice_by.split(",") if x), judge_model=a.judge,
                     names=(a.reference_name, a.candidate_name), n_boot=a.n_boot, seed=a.seed)
    write_parity(res, a.out, title=a.title)
    log.info("%s %s", "PASS" if res["verdict"]["pass"] else "NOT YET", res["verdict"]["text"])
    log.info("report: %s", a.out)


def cmd_cascade(a: argparse.Namespace) -> None:
    from .cascade import run_cascade, write_cascade, write_routing

    costs = json.loads(Path(a.costs).read_text()) if a.costs else {}
    for key in ("small_cost_per_call", "frontier_cost_per_call", "frontier_latency_ms", "small_latency_ms"):
        if getattr(a, key) is not None:
            costs[key] = getattr(a, key)
    target = a.target if a.target in ("frontier", "max") else float(a.target)
    res = run_cascade(a.small, a.frontier, a.gold, a.calib_small, a.calib_gold, target=target, costs=costs,
                      folds=a.folds, n_boot=a.n_boot, seed=a.seed)
    write_cascade(res, a.out, title=a.title)
    if a.write_predictions:
        write_routing(res, a.small, a.frontier, a.write_predictions)
    o, e = res["out_of_fold"], res["economics"]
    log.info("small model handles %.1f%% of traffic; cascade acc %.1f%% vs frontier %.1f%%; cost ratio %s",
             100 * o["coverage"][0], 100 * o["cascade_accuracy"][0], 100 * o["frontier_accuracy"][0],
             f"{e['cost_ratio']:.1f}x" if e.get("cost_ratio") else "n/a")
    log.info("report: %s", a.out)


def cmd_predict(a: argparse.Namespace) -> None:
    from .predict import run_predict

    counts = run_predict(a.split_file, a.out, model=a.model, base_url=a.base_url, api_key_env=a.api_key_env,
                         max_tokens=a.max_tokens, concurrency=a.concurrency, limit=a.limit)
    log.info("predictions: %s -> %s", json.dumps(counts), a.out)


def build_parser() -> argparse.ArgumentParser:
    """Argument parser with the five subcommands."""
    p = argparse.ArgumentParser(prog="ft-escape", description="Move an OpenAI fine-tune to a small open model, with evidence.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("convert", help="validate, split and export an OpenAI fine-tuning JSONL")
    c.add_argument("input", help="OpenAI chat fine-tuning JSONL")
    c.add_argument("--out", required=True, help="output folder")
    c.add_argument("--split", type=_fractions, default=(0.8, 0.1, 0.1), help="train,val,test fractions (default 0.8,0.1,0.1)")
    c.add_argument("--seed", default="ft-escape", help="salt for the content-addressed split")
    c.add_argument("--task", choices=["auto", "classification", "generation"], default="auto")
    c.add_argument("--max-tokens", type=int, default=4096, help="drop examples longer than this (estimated tokens)")
    c.set_defaults(func=cmd_convert)

    t = sub.add_parser("train-plan", help="write training recipes and cost/time estimates (does not train)")
    t.add_argument("converted", help="output folder of `convert`")
    t.add_argument("--out", required=True)
    t.add_argument("--base-model", default="Qwen/Qwen3-4B-Instruct-2507")
    t.add_argument("--together-model", default="Qwen/Qwen3.5-9B")
    t.add_argument("--epochs", type=int, default=2)
    t.add_argument("--lora-r", type=int, default=16)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--prices", help="JSON file overriding price/throughput assumptions")
    t.set_defaults(func=cmd_train_plan)

    r = sub.add_parser("parity", help="compare reference vs candidate predictions (HTML report)")
    r.add_argument("--reference", required=True, help="predictions of the model being replaced")
    r.add_argument("--candidate", required=True, help="predictions of the new model")
    r.add_argument("--gold", help="gold split file (e.g. splits/test.jsonl)")
    r.add_argument("--out", required=True, help="HTML report path (a .json twin is written next to it)")
    r.add_argument("--task", choices=["auto", "classification", "generation"], default="auto")
    r.add_argument("--margin", type=float, default=0.01, help="non-inferiority margin on the primary metric")
    r.add_argument("--min-agreement", type=float, default=0.95, help="agreement target when there is no gold")
    r.add_argument("--slice-by", default="label,length", help="comma list: label, length, or a field of the gold rows")
    r.add_argument("--judge", help="Claude model alias for an LLM judge on free text, e.g. haiku (uses `claude -p`)")
    r.add_argument("--reference-name", default="reference")
    r.add_argument("--candidate-name", default="candidate")
    r.add_argument("--title", default="Parity report")
    r.add_argument("--n-boot", type=int, default=1000)
    r.add_argument("--seed", type=int, default=0)
    r.set_defaults(func=cmd_parity)

    k = sub.add_parser("cascade", help="fit a confidence threshold for small-model-first routing (HTML report)")
    k.add_argument("--small", required=True, help="small-model predictions with confidence or probs")
    k.add_argument("--frontier", required=True, help="frontier-model predictions")
    k.add_argument("--gold", required=True, help="gold split file")
    k.add_argument("--calib-small", help="small-model predictions on a calibration split (e.g. val)")
    k.add_argument("--calib-gold", help="gold for the calibration split")
    k.add_argument("--target", default="frontier", help="'frontier' (match frontier-only accuracy), 'max' (best reachable accuracy) or a number like 0.9")
    k.add_argument("--costs", help="JSON with *_cost_per_call (USD), *_latency_ms and *_basis strings")
    k.add_argument("--small-cost-per-call", type=float)
    k.add_argument("--frontier-cost-per-call", type=float)
    k.add_argument("--small-latency-ms", type=float)
    k.add_argument("--frontier-latency-ms", type=float)
    k.add_argument("--folds", type=int, default=2)
    k.add_argument("--write-predictions", help="also write the cascade's routed predictions (JSONL)")
    k.add_argument("--out", required=True, help="HTML report path (a .json twin is written next to it)")
    k.add_argument("--title", default="Cascade report")
    k.add_argument("--n-boot", type=int, default=1000)
    k.add_argument("--seed", type=int, default=0)
    k.set_defaults(func=cmd_cascade)

    d = sub.add_parser("predict", help="run an OpenAI-compatible chat endpoint over a split file (e.g. snapshot your fine-tune)")
    d.add_argument("split_file", help="split file from `convert`, e.g. splits/test.jsonl")
    d.add_argument("--model", required=True, help="model id, e.g. ft:gpt-4.1-mini-2025-04-14:org::abc123")
    d.add_argument("--out", required=True, help="prediction JSONL (appended; existing ids are skipped)")
    d.add_argument("--base-url", default="https://api.openai.com/v1", help="any OpenAI-compatible base URL (vLLM, Together, ...)")
    d.add_argument("--api-key-env", default="OPENAI_API_KEY", help="environment variable that holds the API key")
    d.add_argument("--max-tokens", type=int, default=64)
    d.add_argument("--concurrency", type=int, default=4)
    d.add_argument("--limit", type=int, default=0, help="only the first N rows (0 = all)")
    d.set_defaults(func=cmd_predict)
    return p


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    args = build_parser().parse_args(argv)
    log.info("ft-escape %s %s", __version__, " ".join(sys.argv[1:] if argv is None else argv))
    args.func(args)
    return 0
