#!/usr/bin/env bash
# Fireworks LoRA fine-tune runbook. Generated 2026-12-15 by ft-escape train-plan. Not executed by ft-escape.
# Fireworks managed SFT no longer accepts new jobs (docs, fetched 2026-12-15). Their migration guide points to the
# Training API cookbook recipe training/recipes/sft_loop.py, which reads a local JSONL directly (no upload step).
set -euo pipefail
DATA="demo/work/converted"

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
    epochs=2,
    learning_rate=0.0001,
    lora_rank=16,   # always set: 0 means full-parameter training
))
EOF
