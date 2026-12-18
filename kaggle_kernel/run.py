"""Kaggle T4 runner for Qwen3.5-0.8B low-rank logit draft experiment."""

import subprocess
import sys


def sh(cmd: str):
    print(f"\n>>> {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True)


def ensure_transformers():
    sh(f"{sys.executable} -m pip install -q --upgrade transformers accelerate datasets")
    check = subprocess.run(
        [sys.executable, "-c", "import transformers; from transformers.models.auto.configuration_auto import CONFIG_MAPPING; print(transformers.__version__, 'qwen3_5' in CONFIG_MAPPING)"],
        capture_output=True,
        text=True,
    )
    print("Transformers check:", check.stdout.strip(), check.stderr.strip(), flush=True)
    if check.returncode != 0 or "True" not in check.stdout:
        print("Installing transformers from GitHub main for qwen3_5 support...", flush=True)
        sh(f"{sys.executable} -m pip install -q --upgrade git+https://github.com/huggingface/transformers.git")


if __name__ == "__main__":
    sh("nvidia-smi")
    ensure_transformers()
    sh("rm -rf /tmp/lowrank-logit-draft && git clone https://github.com/LucaM185/lowrank-logit-draft.git /tmp/lowrank-logit-draft")
    sh(
        f"{sys.executable} -u /tmp/lowrank-logit-draft/train_draft_head.py "
        "--model_id Qwen/Qwen3.5-0.8B "
        "--rank 64 "
        "--seq_len 256 "
        "--steps 600 "
        "--micro_batch_size 1 "
        "--grad_accum 8 "
        "--lr_draft 3e-3 "
        "--lr_backbone 1e-4 "
        "--anchor_weight 1.0 "
        "--train_chunks 8000 "
        "--val_chunks 96 "
        "--output_dir /kaggle/working/results"
    )
