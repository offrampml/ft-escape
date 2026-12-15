#!/usr/bin/env bash
# Together AI LoRA fine-tune runbook. Generated 2026-12-15 by ft-escape train-plan. Not executed by ft-escape.
# Commands follow Together's fine-tuning quickstart as fetched on 2026-12-15 (tg CLI). Run step by step.
# Needs: the Together CLI installed and TOGETHER_API_KEY in the environment (never commit it).
set -euo pipefail
DATA="demo/work/converted"

# 1. Validate the exported files (Together conversational format: {"messages": [...]})
tg files check "$DATA/together/train.jsonl" --json
tg files check "$DATA/together/val.jsonl" --json

# 2. Upload; copy the returned file id(s)
tg files upload "$DATA/together/train.jsonl"
TRAIN_FILE_ID="${TRAIN_FILE_ID:?set TRAIN_FILE_ID to the id printed by the upload}"

# 3. Create the LoRA job (loss on assistant turns only by default).
#    Validation: the quickstart lists n_evals/validation_file parameters but not their CLI flag names; check `tg fine-tuning create --help`.
tg fine-tuning create --training-file "$TRAIN_FILE_ID" --model "Qwen/Qwen3.5-9B" --train-on-inputs auto --lora \
  --n-epochs 2 --n-checkpoints 1 --learning-rate 0.0001 --suffix "ft-escape"

# 4. Monitor, then deploy the resulting model to a dedicated endpoint (billed per minute per replica)
JOB_ID="${JOB_ID:?set JOB_ID}"
tg fine-tuning retrieve "$JOB_ID"
tg fine-tuning list-events "$JOB_ID"
# tg endpoints deploy "<MODEL_OBJECT_NAME>" --endpoint ft-escape
