# Training plan (generated 2026-12-15 by ft-escape train-plan)

Nothing in this folder has been run. These are recipes plus **estimates**; every estimate names its basis.

## Data
- Source: `demo/work/banking77_openai_ft.jsonl` → 9,997 clean examples (10,031 lines read), task: **classification**
- Splits: train 7,995 / val 991 / test 1,011
- Training tokens per epoch (estimate, chars/4 heuristic + 10 tokens/example template overhead): 495,925
- Epochs: 2 → 991,850 training tokens (estimate)
- Labels: 77 (imbalance ratio 5.3x); rare labels: 0

## Options and estimates

| Option | Wall-clock (estimate) | Cost (estimate) | Basis |
|---|---|---|---|
| Unsloth/TRL on one rented GPU | 0.3–0.4 h | $0.24–$0.35 | gpu_hourly_usd x hours; throughput range below |
| Colab (T4, 4-bit) | slower than above (est. 2–4x) | $0 (free tier, session limits) or Colab Pro | ASSUMPTION; T4 has no bf16, script falls back to fp16 |
| Together AI (Qwen/Qwen3.5-9B, LoRA) | queue + training; not estimated | $4.00 | COVERAGE (docs/research.md): Together LoRA from $0.34/M training tokens for Llama 3.1 8B; Qwen3.5-9B rate not verified |
| Fireworks Training API (LoRA) | not estimated | $0.50 | COVERAGE (docs/research.md): ~$0.50/M tokens for LoRA SFT up to 16B under managed SFT; Training API rates not verified |
| Tinker (Qwen3.5-4B / 9B), for comparison | not estimated | $0.73 / $1.45 | PRIMARY (Tinker pricing page per docs/research.md, as of 2026-10-19): Qwen3.5-4B training |

Assumptions and dated figures used above (override with `--prices my_prices.json`):
- `gpu_hourly_usd` = 0.8: ASSUMPTION: typical on-demand rate for a 24 GB-class GPU (L4/A10G) on a GPU cloud; not verified on 2026-12-15
- `tokens_per_sec_low` = 1500: ASSUMPTION: conservative LoRA training throughput for a ~4B model on a 24 GB GPU; measure on your first run
- `tokens_per_sec_high` = 6000: ASSUMPTION: optimistic throughput (Unsloth, packed short sequences); measure on your first run
- `fixed_overhead_min` = 15: ASSUMPTION: model download, loading and evaluation time
- `together_lora_per_mtok` = 0.34: COVERAGE (docs/research.md): Together LoRA from $0.34/M training tokens for Llama 3.1 8B; Qwen3.5-9B rate not verified
- `together_min_job_usd` = 4.0: COVERAGE (docs/research.md): $4 minimum per job
- `fireworks_lora_per_mtok` = 0.5: COVERAGE (docs/research.md): ~$0.50/M tokens for LoRA SFT up to 16B under managed SFT; Training API rates not verified
- `tinker_4b_per_mtok` = 0.737: PRIMARY (Tinker pricing page per docs/research.md, as of 2026-10-19): Qwen3.5-4B training
- `tinker_9b_per_mtok` = 1.463: PRIMARY (Tinker pricing page per docs/research.md, as of 2026-10-19): Qwen3.5-9B training

## Recommended path
1. **Run `train_lora.py`** on one 24 GB GPU (or Colab) with `Qwen/Qwen3-4B-Instruct-2507` + LoRA r=16. It trains, saves the adapter,
   and writes `preds_val.jsonl` / `preds_test.jsonl` with a confidence per example.
2. **Parity** against the model you are replacing (snapshot its outputs on `splits/test.jsonl` with `ft-escape predict` *before* it is shut down):
   `python -m ft_escape parity --reference old_model_test.jsonl --candidate runs/lora/preds_test.jsonl --gold demo/work/converted/splits/test.jsonl --out parity.html`
3. **Cascade** with a frontier fallback for low-confidence cases:
   `python -m ft_escape cascade --small runs/lora/preds_test.jsonl --frontier frontier_test.jsonl --gold demo/work/converted/splits/test.jsonl --calib-small runs/lora/preds_val.jsonl --calib-gold demo/work/converted/splits/val.jsonl --out cascade.html`
4. Serve the adapter behind an OpenAI-compatible endpoint (for example vLLM with LoRA enabled, or Together/Fireworks
   deployments), shadow production traffic, then A/B behind a feature flag.

## Not verified (check before you rely on it)
- Prices and throughput above (see each basis line). Measure tokens/sec on the first run and re-run `train-plan` with `--prices`.
- `together.sh`: commands follow the Together fine-tuning quickstart as fetched on 2026-12-15; the validation-file flag name is not shown there.
- `fireworks.sh`: Fireworks managed SFT no longer accepts new jobs; the script follows their migration guide to the Training API
  cookbook (`sft_loop`). The exact import path and the serverless model list were not verified.
- `train_lora.py` was syntax-checked but not executed (no GPU in the build environment). It targets current Unsloth/TRL APIs
  (`SFTConfig(max_length=...)`, `processing_class=`); older TRL versions name these differently.
