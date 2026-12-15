"""Write the cost/latency JSON that `ft-escape cascade --costs` reads, with the basis of every number.

Frontier cost per call = tokens of one production request (the few-shot prefix served from the prompt cache, plus the
message and instructions, plus a short label) x Anthropic list prices. Small-model cost per call = its measured median
CPU latency x an assumed vCPU-hour price. Frontier latency = median `duration_api_ms` of single-message `claude -p` calls.

Usage: python frontier_costs.py <frontier.meta.json> <latency.json> <small_model_summary.json> <model> > costs.json
"""

from __future__ import annotations

import json
import sys

# PRIMARY: https://platform.claude.com/docs/en/about-claude/pricing (fetched 2026-12-15), USD per million tokens.
PRICES = {
    "haiku": {"name": "Claude Haiku 5.5", "input": 0.10, "output": 0.50, "cache_hit": 0.01},
    "sonnet": {"name": "Claude Sonnet 5.5", "input": 2.00, "output": 10.00, "cache_hit": 0.10},
}
CPU_HOUR_USD = 0.05        # ASSUMPTION: on-demand price of one cloud vCPU-hour; not verified
INSTRUCTION_CHARS = 150    # per-request instruction text around the message
OUTPUT_TOKENS = 8          # a label is a few tokens


def main(meta_path: str, latency_path: str, small_path: str, model: str) -> None:
    meta, lat, small = (json.load(open(p)) for p in (meta_path, latency_path, small_path))
    p = PRICES[model]
    cached = (meta["prefix_chars"] + len(meta["system_prompt"])) / 4
    fresh = (meta["mean_message_chars"] + INSTRUCTION_CHARS) / 4
    per_call = (cached * p["cache_hit"] + fresh * p["input"] + OUTPUT_TOKENS * p["output"]) / 1e6
    uncached = ((cached + fresh) * p["input"] + OUTPUT_TOKENS * p["output"]) / 1e6
    small_ms = small["test"]["latency_ms_p50"]
    costs = {
        "frontier_cost_per_call": per_call,
        "frontier_basis": (f"{p['name']} list prices (platform.claude.com pricing page, fetched 2026-12-15): ~{cached:,.0f}-token few-shot "
                           f"prefix as a prompt-cache hit at ${p['cache_hit']}/MTok + ~{fresh:.0f} fresh input tokens at ${p['input']}/MTok + "
                           f"{OUTPUT_TOKENS} output tokens at ${p['output']}/MTok (token counts = chars/4 estimate). "
                           f"Without prompt caching: ${uncached * 1e6:,.0f} per 1M calls"),
        "small_cost_per_call": small_ms / 3.6e6 * CPU_HOUR_USD,
        "small_basis": (f"demo model (TF-IDF + logistic regression): measured median {small_ms:.2f} ms CPU per request x ASSUMED "
                        f"${CPU_HOUR_USD}/vCPU-hour. A GPU-served 1-9B model costs more; see the sensitivity table"),
        "frontier_latency_ms": lat["api_ms_median"],
        "latency_basis": (f"frontier: median duration_api_ms of {lat['n']} single-message `claude -p --model {model}` calls "
                          "(upper bound: the CLI adds its own context)"),
    }
    print(json.dumps(costs, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:5])
