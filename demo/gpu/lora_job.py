# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch",
#   "transformers>=4.51",
#   "peft>=0.15",
#   "trl>=0.19",
#   "datasets>=3.0",
#   "accelerate>=1.0",
#   "huggingface_hub>=0.30",
#   "numpy",
# ]
# ///
"""Run the Banking77 LoRA recipe that `ft-escape train-plan` generated, on one GPU, end to end.

Designed for Hugging Face Jobs (or any GPU box with `uv`):

    hf jobs uv run --flavor l4x1 --timeout 2h --secrets HF_TOKEN \
        https://raw.githubusercontent.com/offrampml/ft-escape/main/demo/gpu/lora_job.py

Steps:
1. Download this repo (no git needed) and rebuild the demo's splits exactly as `demo/run_demo.sh` does.
2. Run `examples/banking77/train_plan/train_lora.py` with plain transformers + PEFT (no Unsloth), which trains the
   adapter and writes `runs/lora/preds_val.jsonl` and `runs/lora/preds_test.jsonl`.
3. Score test accuracy against the gold labels and print it.
4. If `HF_TOKEN` and `OUT_REPO` are set, upload predictions, metrics and the adapter to a private repo there.

Environment variables (all optional):
    REPO_TARBALL  repo archive to download (default: this repo's main branch)
    OUT_REPO      Hub repo id for results, e.g. "you/banking77-lora" (created private if missing)
    DRY_RUN=1     stop after data prep (for testing on a CPU machine)
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

REPO_TARBALL = os.environ.get(
    "REPO_TARBALL", "https://codeload.github.com/offrampml/ft-escape/tar.gz/refs/heads/main")
WORK = Path(os.environ.get("WORK_DIR", "/tmp/ft-escape-job"))


def log(msg: str) -> None:
    """Print a timestamped progress line (shows up in the job logs)."""
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fetch_repo() -> Path:
    """Download and unpack the repo archive; return its root folder."""
    WORK.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(REPO_TARBALL, timeout=120) as resp:
        data = resp.read()
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        tar.extractall(WORK, filter="data")
    roots = [p for p in WORK.iterdir() if p.is_dir()]
    if len(roots) != 1:
        raise RuntimeError(f"expected one folder in the archive, found {roots}")
    return roots[0]


def prepare_splits(root: Path) -> None:
    """Rebuild demo/work/converted exactly as demo/run_demo.sh steps 1-2 do."""
    env = {**os.environ, "PYTHONPATH": str(root / "ft-escape")}
    work = root / "demo" / "work"
    subprocess.run([sys.executable, "demo/make_openai_jsonl.py", "demo/data/banking77_train.csv",
                    str(work / "banking77_openai_ft.jsonl")], cwd=root, env=env, check=True)
    subprocess.run([sys.executable, "-m", "ft_escape", "convert", str(work / "banking77_openai_ft.jsonl"),
                    "--out", str(work / "converted")], cwd=root, env=env, check=True)


def run_recipe(root: Path) -> None:
    """Execute the generated train_lora.py with Unsloth switched off (plain transformers + PEFT)."""
    script = root / "examples" / "banking77" / "train_plan" / "train_lora.py"
    code = script.read_text(encoding="utf-8")
    if "USE_UNSLOTH = True" not in code:
        raise RuntimeError("train_lora.py no longer has the USE_UNSLOTH switch; update this job")
    code = code.replace("USE_UNSLOTH = True", "USE_UNSLOTH = False", 1)
    os.chdir(root)  # the recipe uses paths relative to the repo root
    exec(compile(code, str(script), "exec"), {"__name__": "__main__"})


def score(root: Path) -> dict:
    """Test accuracy of the LoRA predictions against gold labels."""
    gold = {}
    for line in open(root / "demo/work/converted/splits/test.jsonl", encoding="utf-8"):
        row = json.loads(line)
        gold[row["id"]] = str(row["target"]).strip()
    preds = [json.loads(line) for line in open(root / "runs/lora/preds_test.jsonl", encoding="utf-8")]
    correct = sum(1 for p in preds if p["prediction"].strip() == gold.get(p["id"]))
    return {"n": len(preds), "correct": correct, "accuracy": correct / max(1, len(preds))}


def upload(root: Path, metrics: dict) -> None:
    """Upload predictions, metrics and the adapter to a private Hub repo, if configured."""
    repo, token = os.environ.get("OUT_REPO"), os.environ.get("HF_TOKEN")
    if not (repo and token):
        log("OUT_REPO or HF_TOKEN not set; skipping upload")
        return
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
    out = root / "runs" / "lora"
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    api.upload_folder(repo_id=repo, repo_type="model", folder_path=str(out),
                      allow_patterns=["preds_*.jsonl", "metrics.json", "adapter/*"],
                      commit_message="Banking77 LoRA run (ft-escape demo)")
    log(f"uploaded results to https://huggingface.co/{repo}")


def main() -> None:
    t0 = time.time()
    log(f"downloading {REPO_TARBALL}")
    root = fetch_repo()
    log("rebuilding splits")
    prepare_splits(root)
    if os.environ.get("DRY_RUN") == "1":
        log("DRY_RUN=1: data ready, stopping before training")
        return
    import torch

    log(f"torch {torch.__version__}, cuda={torch.cuda.is_available()}, "
        f"gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}")
    run_recipe(root)
    metrics = score(root)
    metrics["wall_clock_min"] = round((time.time() - t0) / 60, 1)
    log(f"TEST ACCURACY {metrics['accuracy']:.4f} ({metrics['correct']}/{metrics['n']}) "
        f"in {metrics['wall_clock_min']} min")
    upload(root, metrics)


if __name__ == "__main__":
    main()
