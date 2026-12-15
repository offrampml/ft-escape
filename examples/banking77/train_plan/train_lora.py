# %% [markdown]
# # LoRA fine-tune: classification task, 7,995 training examples
# Generated 2026-12-15 by `ft-escape train-plan`. Not executed by ft-escape (no GPU in the build environment).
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

BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
DATA = Path("demo/work/converted")          # output folder of `ft-escape convert` (relative to where train-plan ran)
OUT = Path("runs/lora")
USE_UNSLOTH = True
LOAD_IN_4BIT = True                  # QLoRA; set False on >= 40 GB GPUs for bf16 LoRA
MAX_SEQ_LEN = 512        # ~1.5x the p95 example length (estimate)
EPOCHS = 2
LORA_R = 16
LORA_ALPHA = 2 * LORA_R
LR = 0.0001
BATCH, GRAD_ACC = 8, 2               # effective batch 16
MAX_NEW_TOKENS = 16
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
        f.writelines(json.dumps(o, ensure_ascii=False) + "\n" for o in out)
    print(f"wrote {len(out)} predictions to {path}")


predict("val")
predict("test")
