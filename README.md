# ft-escape

> **OpenAI fine-tuned gpt-4o / gpt-4o-mini / gpt-4.1 / gpt-4.1-mini models shut down on January 14, 2027.**
> `ft-escape` helps you move that task to a small open model you control, with a calibrated fallback to a frontier
> model, and proves parity on your own data first. Migration guide: [docs/openai-finetune-migration-guide.md](docs/openai-finetune-migration-guide.md).
> Need hands-on help before the deadline? [offrampml.github.io](https://offrampml.github.io) · Not affiliated with OpenAI.

> **Read the demo numbers correctly:** the frontier baseline in the demo is few-shot prompting (2 examples per label), not an OpenAI fine-tune. The claim it supports is "with your training data, a small model you own can beat prompting a frontier model" — measure your own fine-tune with `predict` before Jan 14 to compare against it directly.

Move a fine-tuned OpenAI model's task to a small open model, with evidence. Five commands:

| Command | What it does |
|---|---|
| `convert` | Validates an OpenAI fine-tuning JSONL (schema, duplicates, contradictions, length outliers, label balance), splits it deterministically, exports HF/TRL, Together and Fireworks files, writes `quality.html` |
| `train-plan` | Writes a notebook-style Unsloth/TRL LoRA script, Together and Fireworks runbooks, and `PLAN.md` with cost/time **estimates** and their basis. Runs nothing |
| `parity` | Old model vs candidate (plus gold if present): accuracy/macro-F1 or exact/fuzzy/token-F1 + optional LLM judge, paired bootstrap 95% CIs, non-inferiority verdict, per-slice breakdown, `parity.html` |
| `predict` | Runs any OpenAI-compatible chat endpoint over a split (temperature 0, logprobs) and writes a prediction file: snapshot your fine-tune before Jan 14, score a vLLM-served LoRA, or collect frontier fallback outputs |
| `cascade` | Small model first, frontier fallback: temperature scaling, ECE and reliability diagrams, the coverage/accuracy/cost/latency curve, a cross-fitted threshold, `cascade.html` |

Reports are single self-contained HTML files (no scripts, fonts or network requests) with a JSON twin. MIT licensed.

## Setup (1 minute)

```bash

pip install -r requirements.txt     # numpy (core), scikit-learn (demo only), pytest
```

Python 3.10+. Run commands from `ft-escape/` as `python -m ft_escape …`, or `pip install -e ft-escape`
and use `ft-escape …`.

## Run the demo (30 seconds, CPU only, no credits)

```bash
bash demo/run_demo.sh
```

It builds a stand-in customer file from the public **Banking77** dataset (10,003 banking-support messages, 77 intents,
CC BY 4.0) in OpenAI chat format with a few injected defects, then runs `convert` → `train-plan` → a CPU "small model"
(TF-IDF + logistic regression) → `parity` → `cascade`. Frontier predictions from Claude Sonnet 5.5 and Haiku 5.5
(`claude -p`, few-shot, all 1,011 test messages) are cached in `examples/banking77/`; `REFRESH_FRONTIER=1` re-queries
them (~$1.25 at list price).

Outputs in [`examples/banking77/`](examples/banking77/):
- [`SUMMARY.md`](examples/banking77/SUMMARY.md): headline numbers, generated from the report JSON
- [`quality.html`](examples/banking77/quality.html), [`train_plan/`](examples/banking77/train_plan/),
  [`parity_small_vs_sonnet.html`](examples/banking77/parity_small_vs_sonnet.html),
  [`cascade_sonnet_max.html`](examples/banking77/cascade_sonnet_max.html) (and Haiku / target-frontier variants)

Headline from the committed run: the trained small model scored 89.7% vs 81.4% for few-shot Sonnet and Haiku; with a
calibrated threshold the small model handles 94.7% of traffic (out-of-fold) at 90.6% accuracy, about 19× cheaper per
call than Sonnet-only with the CPU model (about 14× if the small model costs $10 per 1M calls to serve).

## Use it on your own file

```bash
cd ft-escape
python -m ft_escape convert your_openai_train.jsonl --out ../work/converted
python -m ft_escape predict ../work/converted/splits/test.jsonl --model "ft:gpt-4.1-mini-2025-04-14:org::id" \
  --out old_model_test.jsonl                                            # needs OPENAI_API_KEY; do it before Jan 14
python -m ft_escape train-plan ../work/converted --out ../work/plan        # then run plan/train_lora.py on a GPU
python -m ft_escape parity --reference old_model_test.jsonl --candidate ../work/plan/runs/lora/preds_test.jsonl \
  --gold ../work/converted/splits/test.jsonl --out ../work/parity.html
python -m ft_escape cascade --small preds_test.jsonl --frontier frontier_test.jsonl --gold ../work/converted/splits/test.jsonl \
  --calib-small preds_val.jsonl --calib-gold ../work/converted/splits/val.jsonl --target frontier \
  --frontier-cost-per-call 0.00055 --small-cost-per-call 0.00001 --out ../work/cascade.html
```

Prediction files are JSONL: `{"id", "prediction", "confidence"?, "probs"?, "latency_ms"?}` with ids from
`splits/*.jsonl`. `parity --judge haiku` adds an LLM judge for free-text outputs via the `claude` CLI.
`cascade --target` takes `frontier` (match frontier-only accuracy), `max` (best reachable accuracy) or a number.
`python -m ft_escape <command> --help` lists every flag.

## Test

```bash
cd ft-escape && python -m pytest -q      # 17 tests, ~1 s
```

### Run the real LoRA on a GPU (Hugging Face Jobs)

`demo/gpu/lora_job.py` runs the generated `train_lora.py` end to end on one GPU: it rebuilds the demo splits, trains the
adapter with plain transformers + PEFT, writes ft-escape prediction files and scores test accuracy.

```bash
hf jobs uv run --flavor l4x1 --timeout 2h --secrets HF_TOKEN -e OUT_REPO=<you>/banking77-lora \
    https://raw.githubusercontent.com/offrampml/ft-escape/main/demo/gpu/lora_job.py
```
Set `DRY_RUN=1` to test the data steps on a CPU machine.

## Layout

```
ft-escape (repo root)/
  ft-escape/        the toolkit (package ft_escape/, tests/, pyproject.toml, LICENSE)
  demo/             Banking77 demo: data/, run_demo.sh and the scripts it calls
  examples/         committed demo outputs (reports, cached frontier predictions)
```

No secrets are needed for the demo. Frontier calls use the locally logged-in `claude` CLI; the generated vendor runbooks
read `TOGETHER_API_KEY` / `FIREWORKS_API_KEY` from the environment (see `.env.example`).
