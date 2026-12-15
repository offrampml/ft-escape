"""Build a stand-in "customer OpenAI fine-tuning file" from the public Banking77 dataset.

Banking77 (PolyAI, CC BY 4.0; Casanueva et al. 2020, https://arxiv.org/abs/2003.04807) has 10,003 real-world-style
online-banking customer messages labeled with 77 intents. We wrap each one in OpenAI's chat fine-tuning format, then
deliberately inject a few defects that real training files contain, so `ft-escape convert` has something to find:
invalid JSON, missing assistant replies, an unknown role, exact duplicates, contradictory labels and over-long rows.
Every injected defect is listed in the printed summary.

Usage: python make_openai_jsonl.py data/banking77_train.csv work/banking77_openai_ft.jsonl
"""

from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path

SYSTEM = "You route online-banking support messages. Reply with the intent label only."


def example(text: str, label: str) -> dict:
    """One OpenAI chat fine-tuning example."""
    return {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text},
                         {"role": "assistant", "content": label}]}


def main(src: str, dst: str, seed: int = 7) -> None:
    rng = random.Random(seed)
    rows = list(csv.DictReader(open(src, encoding="utf-8")))
    labels = sorted({r["category"] for r in rows})
    lines = [json.dumps(example(r["text"], r["category"])) for r in rows]
    injected: list[str] = []

    for _ in range(15):  # exact duplicates
        lines.append(lines[rng.randrange(len(rows))])
    injected.append("15 exact duplicates")
    for _ in range(3):  # contradictions, tie (1 vs 1) -> both dropped
        r = rows[rng.randrange(len(rows))]
        lines.append(json.dumps(example(r["text"], rng.choice([x for x in labels if x != r["category"]]))))
    injected.append("3 contradictory relabels (ties)")
    for _ in range(2):  # contradictions, majority (2 vs 1) -> majority kept
        r = rows[rng.randrange(len(rows))]
        lines.append(json.dumps(example(r["text"], r["category"])))
        lines.append(json.dumps(example(r["text"], rng.choice([x for x in labels if x != r["category"]]))))
    injected.append("2 contradictory relabels with a duplicate of the original (majority)")
    lines.append(json.dumps(example(rows[0]["text"], rows[0]["category"]))[:-7])  # truncated line
    lines.append('{"messages": [{"role": "user", "content": "card is broken"')
    injected.append("2 invalid JSON lines")
    lines.append(json.dumps({"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Where is my card?"}]}))
    injected.append("1 example without an assistant reply")
    lines.append(json.dumps({"messages": [{"role": "system", "content": SYSTEM}, {"role": "bot", "content": "hi"},
                                          {"role": "assistant", "content": "card_arrival"}]}))
    injected.append("1 example with an unknown role")
    thread = "Forwarded message: I still have not received my new card and nobody answers. " * 30
    lines.append(json.dumps(example(thread + "Where is my card?", "card_arrival")))
    injected.append("1 long pasted email thread (~2.4k chars, length outlier)")
    lines.append(json.dumps(example(thread * 9 + "Where is my card?", "card_arrival")))
    injected.append("1 very long row (~21k chars, over the 4,096-token cap)")

    rng.shuffle(lines)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    Path(dst).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(lines)} lines ({len(rows)} Banking77 rows + injected defects) to {dst}")
    print("injected: " + "; ".join(injected))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
