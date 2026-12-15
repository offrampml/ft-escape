"""`train-plan`: write ready-to-run training recipes and labeled cost/time estimates (nothing is executed).

Outputs (in --out):
    train_lora.py   notebook-style Unsloth/TRL LoRA script for one rented GPU or Colab; also writes
                    ft-escape prediction files for val/test so `parity` and `cascade` can run next
    together.sh     Together AI fine-tuning runbook (tg CLI)
    fireworks.sh    Fireworks Training API runbook (cookbook sft_loop)
    PLAN.md         estimates with their basis, steps, and what was not verified
"""

from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path
from typing import Any

from .records import write_json

# Every number here is an assumption or a dated third-party figure; override with --prices FILE.json.
PRICES: dict[str, Any] = {
    "gpu_hourly_usd": {"value": 0.80, "basis": "ASSUMPTION: typical on-demand rate for a 24 GB-class GPU (L4/A10G) on a GPU cloud; not verified on 2026-12-15"},
    "tokens_per_sec_low": {"value": 1500, "basis": "ASSUMPTION: conservative LoRA training throughput for a ~4B model on a 24 GB GPU; measure on your first run"},
    "tokens_per_sec_high": {"value": 6000, "basis": "ASSUMPTION: optimistic throughput (Unsloth, packed short sequences); measure on your first run"},
    "fixed_overhead_min": {"value": 15, "basis": "ASSUMPTION: model download, loading and evaluation time"},
    "together_lora_per_mtok": {"value": 0.34, "basis": "COVERAGE (docs/research.md): Together LoRA from $0.34/M training tokens for Llama 3.1 8B; Qwen3.5-9B rate not verified"},
    "together_min_job_usd": {"value": 4.0, "basis": "COVERAGE (docs/research.md): $4 minimum per job"},
    "fireworks_lora_per_mtok": {"value": 0.50, "basis": "COVERAGE (docs/research.md): ~$0.50/M tokens for LoRA SFT up to 16B under managed SFT; Training API rates not verified"},
    "tinker_4b_per_mtok": {"value": 0.737, "basis": "PRIMARY (Tinker pricing page per docs/research.md, as of 2026-10-19): Qwen3.5-4B training"},
    "tinker_9b_per_mtok": {"value": 1.463, "basis": "PRIMARY (Tinker pricing page per docs/research.md, as of 2026-10-19): Qwen3.5-9B training"},
}


def estimate(quality: dict[str, Any], prices: dict[str, Any], epochs: int) -> dict[str, Any]:
    """Training-token, time and cost estimates from the convert summary. All outputs are estimates."""
    p = {k: v["value"] for k, v in prices.items()}
    n_train = quality["split_sizes"]["train"]
    # chat-template overhead: ~10 tokens per example on top of the chars/4 estimate
    tokens_epoch = quality["tokens_estimate"]["train_total"] + 10 * n_train
    total = tokens_epoch * epochs
    hours_hi = total / p["tokens_per_sec_low"] / 3600 + p["fixed_overhead_min"] / 60
    hours_lo = total / p["tokens_per_sec_high"] / 3600 + p["fixed_overhead_min"] / 60
    mtok = total / 1e6
    return {
        "n_train": n_train, "epochs": epochs, "tokens_per_epoch": tokens_epoch, "training_tokens": total,
        "gpu_hours": [hours_lo, hours_hi],
        "gpu_cost_usd": [hours_lo * p["gpu_hourly_usd"], hours_hi * p["gpu_hourly_usd"]],
        "together_usd": max(p["together_min_job_usd"], mtok * p["together_lora_per_mtok"]),
        "fireworks_usd": mtok * p["fireworks_lora_per_mtok"],
        "tinker_4b_usd": mtok * p["tinker_4b_per_mtok"],
        "tinker_9b_usd": mtok * p["tinker_9b_per_mtok"],
    }


def _seq_len(quality: dict[str, Any]) -> int:
    """Max sequence length: 1.5x the p95 example (estimate), rounded up to 256, within [512, 4096]."""
    p95 = quality["tokens_estimate"]["p95"] * 1.5 + 32
    return int(min(4096, max(512, math.ceil(p95 / 256) * 256)))


def write_plan(
    converted_dir: str | Path,
    out_dir: str | Path,
    base_model: str = "Qwen/Qwen3-4B-Instruct-2507",
    together_model: str = "Qwen/Qwen3.5-9B",
    epochs: int = 2,
    lora_r: int = 16,
    learning_rate: float = 1e-4,
    prices_path: str | Path | None = None,
) -> dict[str, Any]:
    """Write train_lora.py, together.sh, fireworks.sh and PLAN.md. Returns the estimate dict."""
    converted, out = Path(converted_dir), Path(out_dir)
    quality = json.loads((converted / "quality.json").read_text(encoding="utf-8"))
    prices = {**PRICES, **(json.loads(Path(prices_path).read_text()) if prices_path else {})}
    est = estimate(quality, prices, epochs)
    max_new = 16 if quality["task"] == "classification" else 512
    data_dir = converted  # kept as given (relative paths stay relative to where you run the scripts)
    subs = {
        "DATE": date.today().isoformat(), "BASE_MODEL": base_model, "DATA_DIR": str(data_dir), "EPOCHS": str(epochs),
        "LORA_R": str(lora_r), "LR": f"{learning_rate:g}", "MAX_SEQ_LEN": str(_seq_len(quality)), "MAX_NEW_TOKENS": str(max_new),
        "TASK": quality["task"], "N_TRAIN": f"{est['n_train']:,}", "TOGETHER_MODEL": together_model,
    }
    out.mkdir(parents=True, exist_ok=True)
    for name, template in (("train_lora.py", TRAIN_SCRIPT), ("together.sh", TOGETHER_SH), ("fireworks.sh", FIREWORKS_SH)):
        text = template
        for key, value in subs.items():
            text = text.replace("{{" + key + "}}", value)
        (out / name).write_text(text, encoding="utf-8")
    (out / "PLAN.md").write_text(_plan_md(quality, est, prices, subs), encoding="utf-8")
    write_json(out / "estimate.json", {"estimate": est, "prices": prices, "settings": subs})
    return est


def _plan_md(q: dict[str, Any], est: dict[str, Any], prices: dict[str, Any], s: dict[str, str]) -> str:
    lo, hi = est["gpu_hours"]
    clo, chi = est["gpu_cost_usd"]
    rows = [
        ("Unsloth/TRL on one rented GPU", f"{lo:.1f}–{hi:.1f} h", f"${clo:.2f}–${chi:.2f}", "gpu_hourly_usd x hours; throughput range below"),
        ("Colab (T4, 4-bit)", f"slower than above (est. 2–4x)", "$0 (free tier, session limits) or Colab Pro", "ASSUMPTION; T4 has no bf16, script falls back to fp16"),
        (f"Together AI ({s['TOGETHER_MODEL']}, LoRA)", "queue + training; not estimated", f"${est['together_usd']:.2f}", prices["together_lora_per_mtok"]["basis"]),
        ("Fireworks Training API (LoRA)", "not estimated", f"${est['fireworks_usd']:.2f}", prices["fireworks_lora_per_mtok"]["basis"]),
        ("Tinker (Qwen3.5-4B / 9B), for comparison", "not estimated", f"${est['tinker_4b_usd']:.2f} / ${est['tinker_9b_usd']:.2f}", prices["tinker_4b_per_mtok"]["basis"]),
    ]
    table = "\n".join(f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rows)
    basis = "\n".join(f"- `{k}` = {v['value']}: {v['basis']}" for k, v in prices.items())
    labels = ""
    if q.get("labels"):
        labels = f"- Labels: {q['labels']['n_labels']} (imbalance ratio {q['labels']['imbalance_ratio']:.1f}x); rare labels: {len(q['labels']['rare'])}\n"
    return f"""# Training plan (generated {s['DATE']} by ft-escape train-plan)

Nothing in this folder has been run. These are recipes plus **estimates**; every estimate names its basis.

## Data
- Source: `{q['input']}` → {q['kept']:,} clean examples ({q['lines']:,} lines read), task: **{q['task']}**
- Splits: train {q['split_sizes']['train']:,} / val {q['split_sizes']['val']:,} / test {q['split_sizes']['test']:,}
- Training tokens per epoch (estimate, chars/4 heuristic + 10 tokens/example template overhead): {est['tokens_per_epoch']:,}
- Epochs: {est['epochs']} → {est['training_tokens']:,} training tokens (estimate)
{labels}
## Options and estimates

| Option | Wall-clock (estimate) | Cost (estimate) | Basis |
|---|---|---|---|
{table}

Assumptions and dated figures used above (override with `--prices my_prices.json`):
{basis}

## Recommended path
1. **Run `train_lora.py`** on one 24 GB GPU (or Colab) with `{s['BASE_MODEL']}` + LoRA r={s['LORA_R']}. It trains, saves the adapter,
   and writes `preds_val.jsonl` / `preds_test.jsonl` with a confidence per example.
2. **Parity** against the model you are replacing (snapshot its outputs on `splits/test.jsonl` with `ft-escape predict` *before* it is shut down):
   `python -m ft_escape parity --reference old_model_test.jsonl --candidate runs/lora/preds_test.jsonl --gold {s['DATA_DIR']}/splits/test.jsonl --out parity.html`
3. **Cascade** with a frontier fallback for low-confidence cases:
   `python -m ft_escape cascade --small runs/lora/preds_test.jsonl --frontier frontier_test.jsonl --gold {s['DATA_DIR']}/splits/test.jsonl --calib-small runs/lora/preds_val.jsonl --calib-gold {s['DATA_DIR']}/splits/val.jsonl --out cascade.html`
4. Serve the adapter behind an OpenAI-compatible endpoint (for example vLLM with LoRA enabled, or Together/Fireworks
   deployments), shadow production traffic, then A/B behind a feature flag.

## Not verified (check before you rely on it)
- Prices and throughput above (see each basis line). Measure tokens/sec on the first run and re-run `train-plan` with `--prices`.
- `together.sh`: commands follow the Together fine-tuning quickstart as fetched on 2026-12-15; the validation-file flag name is not shown there.
- `fireworks.sh`: Fireworks managed SFT no longer accepts new jobs; the script follows their migration guide to the Training API
  cookbook (`sft_loop`). The exact import path and the serverless model list were not verified.
- `train_lora.py` was syntax-checked but not executed (no GPU in the build environment). It targets current Unsloth/TRL APIs
  (`SFTConfig(max_length=...)`, `processing_class=`); older TRL versions name these differently.
"""


TRAIN_SCRIPT = '''# %% [markdown]
# # LoRA fine-tune: {{TASK}} task, {{N_TRAIN}} training examples
# Generated {{DATE}} by `ft-escape train-plan`. Not executed by ft-escape (no GPU in the build environment).
#
# Runs on one GPU with >= 16 GB (Colab T4 with 4-bit; L4/A10G/A100 are faster). Install first:
#   pip install unsloth trl peft datasets transformers accelerate bitsandbytes
# Set USE_UNSLOTH = False to use plain transformers + PEFT instead.

# %%
import json
import time
from pathlib import Path

import torch
from datasets import load_dataset

BASE_MODEL = "{{BASE_MODEL}}"
DATA = Path("{{DATA_DIR}}")          # output folder of `ft-escape convert` (relative to where train-plan ran)
OUT = Path("runs/lora")
USE_UNSLOTH = True
LOAD_IN_4BIT = True                  # QLoRA; set False on >= 40 GB GPUs for bf16 LoRA
MAX_SEQ_LEN = {{MAX_SEQ_LEN}}        # ~1.5x the p95 example length (estimate)
EPOCHS = {{EPOCHS}}
LORA_R = {{LORA_R}}
LORA_ALPHA = 2 * LORA_R
LR = {{LR}}
BATCH, GRAD_ACC = 8, 2               # effective batch 16
MAX_NEW_TOKENS = {{MAX_NEW_TOKENS}}
PRED_BATCH = 32
SEED = 3407

# %% Load the base model with LoRA adapters
if USE_UNSLOTH:
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL, max_seq_length=MAX_SEQ_LEN, load_in_4bit=LOAD_IN_4BIT)
    model = FastLanguageModel.get_peft_model(
        model, r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth", random_state=SEED)
    peft_config = None
else:
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.bfloat16, device_map="auto")
    peft_config = LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.05,
                             target_modules="all-linear", task_type="CAUSAL_LM")
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# %% Data: TRL conversational prompt/completion rows -> loss on the completion only
train_ds = load_dataset("json", data_files=str(DATA / "hf" / "train.jsonl"), split="train")
val_ds = load_dataset("json", data_files=str(DATA / "hf" / "val.jsonl"), split="train")
print(train_ds[0])

# %% Train
from trl import SFTConfig, SFTTrainer

bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
args = SFTConfig(
    output_dir=str(OUT), num_train_epochs=EPOCHS, per_device_train_batch_size=BATCH,
    gradient_accumulation_steps=GRAD_ACC, learning_rate=LR, lr_scheduler_type="cosine", warmup_ratio=0.03,
    logging_steps=10, eval_strategy="epoch", save_strategy="epoch", bf16=bf16, fp16=not bf16,
    max_length=MAX_SEQ_LEN, seed=SEED, report_to="none")
trainer = SFTTrainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                     processing_class=tokenizer, peft_config=peft_config)
t0 = time.time()
stats = trainer.train()
print(f"trained in {(time.time() - t0) / 60:.1f} min; tokens/sec ~ check trainer logs to refine the estimates")
trainer.save_model(str(OUT / "adapter"))
tokenizer.save_pretrained(str(OUT / "adapter"))

# %% Predict val/test -> ft-escape prediction files (confidence = probability of the generated answer)
if USE_UNSLOTH:
    FastLanguageModel.for_inference(model)
model.eval()
tokenizer.padding_side = "left"


def predict(split: str) -> None:
    rows = [json.loads(line) for line in open(DATA / "splits" / f"{split}.jsonl", encoding="utf-8")]
    out = []
    for i in range(0, len(rows), PRED_BATCH):
        batch = rows[i:i + PRED_BATCH]
        texts = [tokenizer.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True) for r in batch]
        enc = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, output_scores=True,
                                 return_dict_in_generate=True, pad_token_id=tokenizer.pad_token_id)
        ms = (time.perf_counter() - t0) * 1000 / len(batch)
        new_tokens = gen.sequences[:, enc["input_ids"].shape[1]:]
        logprobs = model.compute_transition_scores(gen.sequences, gen.scores, normalize_logits=True)
        for r, seq, lp in zip(batch, new_tokens, logprobs):
            keep = (seq != tokenizer.pad_token_id) & (seq != tokenizer.eos_token_id)
            text = tokenizer.decode(seq[keep], skip_special_tokens=True).strip()
            out.append({"id": r["id"], "prediction": text, "confidence": float(torch.exp(lp[keep].sum())),
                        "latency_ms": round(ms, 2)})
    path = OUT / f"preds_{split}.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(o, ensure_ascii=False) + "\\n" for o in out)
    print(f"wrote {len(out)} predictions to {path}")


predict("val")
predict("test")
'''

TOGETHER_SH = '''#!/usr/bin/env bash
# Together AI LoRA fine-tune runbook. Generated {{DATE}} by ft-escape train-plan. Not executed by ft-escape.
# Commands follow Together's fine-tuning quickstart as fetched on 2026-12-15 (tg CLI). Run step by step.
# Needs: the Together CLI installed and TOGETHER_API_KEY in the environment (never commit it).
set -euo pipefail
DATA="{{DATA_DIR}}"

# 1. Validate the exported files (Together conversational format: {"messages": [...]})
tg files check "$DATA/together/train.jsonl" --json
tg files check "$DATA/together/val.jsonl" --json

# 2. Upload; copy the returned file id(s)
tg files upload "$DATA/together/train.jsonl"
TRAIN_FILE_ID="${TRAIN_FILE_ID:?set TRAIN_FILE_ID to the id printed by the upload}"

# 3. Create the LoRA job (loss on assistant turns only by default).
#    Validation: the quickstart lists n_evals/validation_file parameters but not their CLI flag names; check `tg fine-tuning create --help`.
tg fine-tuning create --training-file "$TRAIN_FILE_ID" --model "{{TOGETHER_MODEL}}" --train-on-inputs auto --lora \\
  --n-epochs {{EPOCHS}} --n-checkpoints 1 --learning-rate {{LR}} --suffix "ft-escape"

# 4. Monitor, then deploy the resulting model to a dedicated endpoint (billed per minute per replica)
JOB_ID="${JOB_ID:?set JOB_ID}"
tg fine-tuning retrieve "$JOB_ID"
tg fine-tuning list-events "$JOB_ID"
# tg endpoints deploy "<MODEL_OBJECT_NAME>" --endpoint ft-escape
'''

FIREWORKS_SH = '''#!/usr/bin/env bash
# Fireworks LoRA fine-tune runbook. Generated {{DATE}} by ft-escape train-plan. Not executed by ft-escape.
# Fireworks managed SFT no longer accepts new jobs (docs, fetched 2026-12-15). Their migration guide points to the
# Training API cookbook recipe training/recipes/sft_loop.py, which reads a local JSONL directly (no upload step).
set -euo pipefail
DATA="{{DATA_DIR}}"

read -s FIREWORKS_API_KEY && export FIREWORKS_API_KEY
git clone https://github.com/fw-ai-external/cookbook.git
cd cookbook/training
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e .

# Edit BASE_MODEL to a model on Fireworks' serverless training list (or use a dedicated trainer).
# The import path below is a best guess from the guide's `sft_loop.main(sft_loop.Config(...))` example; check the cookbook README.
python - <<EOF
from recipes import sft_loop
sft_loop.main(sft_loop.Config(
    serverless=True,
    base_model="accounts/fireworks/models/BASE_MODEL",
    dataset="$DATA/fireworks/train.jsonl",
    output_model_id="ft-escape-lora",
    epochs={{EPOCHS}},
    learning_rate={{LR}},
    lora_rank={{LORA_R}},   # always set: 0 means full-parameter training
))
EOF
'''
