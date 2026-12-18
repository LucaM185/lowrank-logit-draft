"""
Low-Rank Logit Draft Head Experiment on Qwen3.5-0.8B.

Compares 5 approaches at rank r=64 for pre-computing approximate next-token logits
to select top-K candidates before exact scoring with the full LM head:
  0. svd_untrained        : Zero-shot truncated SVD of lm_head (baseline)
  1. frozen_linear        : Frozen backbone + trained P (1024->64) + W_draft (V x 64)
  2. frozen_mlp           : Frozen backbone + trained MLP (1024->512->64) + W_draft (V x 64)
  3. unfreeze2_slice64    : Last 2 layers unfrozen + h[:64] -> W_draft (V x 64) [user's idea]
  4. unfreeze2_mlp        : Last 2 layers unfrozen + MLP(h) -> W_draft (V x 64)
"""

import argparse
import copy
import gc
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

try:
    from transformers import AutoModelForImageTextToText
except ImportError:
    AutoModelForImageTextToText = None


def load_qwen_model(model_id: str, dtype: torch.dtype, device: torch.device):
    """Load Qwen3.5-0.8B robustly whether it maps to CausalLM or ImageTextToText."""
    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    archs = getattr(cfg, "architectures", []) or []
    print(f"Model config architectures: {archs}, model_type: {getattr(cfg, 'model_type', None)}")

    model = None
    last_err = None
    loaders = []
    if any("ConditionalGeneration" in a for a in archs) and AutoModelForImageTextToText is not None:
        loaders = [AutoModelForImageTextToText, AutoModelForCausalLM]
    else:
        loaders = [AutoModelForCausalLM]
        if AutoModelForImageTextToText is not None:
            loaders.append(AutoModelForImageTextToText)

    for loader in loaders:
        try:
            model = loader.from_pretrained(
                model_id,
                torch_dtype=dtype,
                trust_remote_code=True,
                low_cpu_mem_usage=True,
            )
            print(f"Loaded {model_id} with {loader.__name__} ({type(model).__name__})")
            break
        except Exception as e:
            last_err = e
            print(f"Loader {loader.__name__} failed: {e}")

    if model is None:
        raise RuntimeError(f"Failed to load {model_id}: {last_err}")

    # Drop vision encoder if present to save VRAM (text-only experiment)
    for attr in ["visual", "vision_tower", "vision_model"]:
        if hasattr(model, attr) and getattr(model, attr) is not None:
            setattr(model, attr, None)
            print(f"Dropped unused vision module: model.{attr}")
        if hasattr(model, "model") and hasattr(model.model, attr) and getattr(model.model, attr) is not None:
            setattr(model.model, attr, None)
            print(f"Dropped unused vision module: model.model.{attr}")

    model.to(device)
    model.eval()
    return model


def find_lm_head_and_layers(model: nn.Module):
    """Locate lm_head, decoder layers ModuleList, and final norm dynamically."""
    lm_head = model.get_output_embeddings()
    if lm_head is None:
        lm_head = getattr(model, "lm_head", None)
    assert lm_head is not None, "Could not locate lm_head"

    # Search for the text decoder layers ModuleList
    layers = None
    norm = None
    candidates = [
        ("model.language_model", lambda m: getattr(getattr(m, "model", None), "language_model", None)),
        ("language_model.model", lambda m: getattr(getattr(m, "language_model", None), "model", None)),
        ("language_model", lambda m: getattr(m, "language_model", None)),
        ("model", lambda m: getattr(m, "model", None)),
    ]
    for name, getter in candidates:
        sub = getter(model)
        if sub is not None and hasattr(sub, "layers") and isinstance(sub.layers, nn.ModuleList):
            layers = sub.layers
            norm = getattr(sub, "norm", None) or getattr(sub, "final_layernorm", None)
            print(f"Found {len(layers)} decoder layers at `{name}.layers` (norm={type(norm).__name__ if norm else None})")
            break

    assert layers is not None, "Could not locate decoder layers ModuleList"
    return lm_head, layers, norm


class HiddenCapture:
    """Captures the exact input tensor entering lm_head via a forward pre-hook."""

    def __init__(self, lm_head: nn.Module):
        self.tensor = None
        self.handle = lm_head.register_forward_pre_hook(self._hook)

    def _hook(self, module, inputs):
        self.tensor = inputs[0]

    def remove(self):
        self.handle.remove()


class DraftHead(nn.Module):
    """Low-rank draft logit head: maps hidden state h (D) -> z (r) -> logits (V)."""

    def __init__(self, hidden_size: int, vocab_size: int, rank: int, mode: str, mlp_hidden: int = 512):
        super().__init__()
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.rank = rank
        self.mode = mode  # "linear", "mlp", "slice"

        if mode == "linear":
            self.proj = nn.Linear(hidden_size, rank, bias=False)
        elif mode == "mlp":
            self.proj = nn.Sequential(
                nn.Linear(hidden_size, mlp_hidden),
                nn.GELU(),
                nn.Linear(mlp_hidden, rank, bias=False),
            )
        elif mode == "slice":
            self.proj = None
        else:
            raise ValueError(f"Unknown mode: {mode}")

        self.w_draft = nn.Linear(rank, vocab_size, bias=True)
        nn.init.normal_(self.w_draft.weight, std=0.02)
        nn.init.zeros_(self.w_draft.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        h_f = h.float()
        if self.mode == "slice":
            z = h_f[..., : self.rank]
        else:
            z = self.proj(h_f)
        return self.w_draft(z)


def compute_svd_init(lm_weight: torch.Tensor, rank: int):
    """Compute truncated SVD of W_lm (V x D) via right singular vectors of W^T W (D x D)."""
    print(f"Computing exact rank-{rank} SVD of lm_head {tuple(lm_weight.shape)}...")
    t0 = time.time()
    W = lm_weight.detach().float()  # [V, D]
    # Since D=1024 << V=248320, eigendecomposition of W^T W is exact and takes <0.5s on GPU!
    gram = W.T @ W  # [D, D]
    eigvals, eigvecs = torch.linalg.eigh(gram)  # ascending
    idx = torch.argsort(eigvals, descending=True)[:rank]
    V_r = eigvecs[:, idx]  # [D, r]
    # W ≈ (W @ V_r) @ V_r^T  ->  w_draft = W @ V_r [V, r], proj = V_r^T [r, D]
    U_S = W @ V_r  # [V, r]
    explained = eigvals[idx].sum().item() / eigvals.clamp_min(0).sum().item()
    print(f"SVD done in {time.time() - t0:.2f}s | rank-{rank} Frobenius energy explained: {explained * 100:.2f}%")
    return U_S, V_r.T, explained


def prepare_token_chunks(tokenizer, split: str, seq_len: int, max_chunks: int):
    """Load WikiText-103 and pack into contiguous fixed-length token sequences."""
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split=split)
    token_buf = []
    chunks = []
    target_tokens = max_chunks * seq_len
    for row in ds:
        text = row["text"].strip()
        if not text:
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        token_buf.extend(ids)
        while len(token_buf) >= seq_len:
            chunks.append(token_buf[:seq_len])
            token_buf = token_buf[seq_len:]
            if len(chunks) >= max_chunks:
                break
        if len(chunks) >= max_chunks:
            break
    data = torch.tensor(chunks, dtype=torch.long)
    print(f"Prepared {split}: {data.shape[0]} chunks x {data.shape[1]} tokens = {data.numel():,} tokens")
    return data


@torch.no_grad()
def evaluate(
    teacher_model: nn.Module,
    student_model: nn.Module,
    draft_head: DraftHead,
    val_data: torch.Tensor,
    device: torch.device,
    ks=(16, 32, 64, 128, 256, 512, 1024),
    batch_size: int = 2,
):
    """Evaluate Recall@K (top-1, top-5), teacher probability mass@K, draft KL, and full-head PPL/KL."""
    teacher_model.eval()
    student_model.eval()
    draft_head.eval()

    lm_head_s = student_model.get_output_embeddings()
    cap_s = HiddenCapture(lm_head_s)

    max_k = max(ks)
    total_tokens = 0
    sum_draft_kl = 0.0
    sum_full_kl = 0.0
    sum_nll_teacher = 0.0
    sum_nll_student = 0.0
    top1_hits = {k: 0 for k in ks}
    top5_hits = {k: 0.0 for k in ks}
    mass_captured = {k: 0.0 for k in ks}

    try:
        for i in range(0, len(val_data), batch_size):
            x = val_data[i : i + batch_size].to(device)  # [B, T]
            # Teacher logits
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                t_logits = teacher_model(input_ids=x, use_cache=False).logits[:, :-1, :].float()  # [B, T-1, V]
            targets = x[:, 1:]  # [B, T-1]

            # Student logits & hidden state
            if student_model is teacher_model:
                s_logits = t_logits
                h_s = cap_s.tensor[:, :-1, :]
            else:
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                    s_logits = student_model(input_ids=x, use_cache=False).logits[:, :-1, :].float()
                h_s = cap_s.tensor[:, :-1, :]

            d_logits = draft_head(h_s)  # [B, T-1, V]

            B, Tm1, V = t_logits.shape
            N = B * Tm1
            t_flat = t_logits.reshape(N, V)
            s_flat = s_logits.reshape(N, V)
            d_flat = d_logits.reshape(N, V)
            y_flat = targets.reshape(N)

            # Teacher probabilities & entropy
            log_p_t = F.log_softmax(t_flat, dim=-1)
            p_t = log_p_t.exp()
            H_t = -(p_t * log_p_t).sum(dim=-1)  # [N]

            # Draft forward KL(p_teacher || p_draft)
            log_p_d = F.log_softmax(d_flat, dim=-1)
            kl_d = -(p_t * log_p_d).sum(dim=-1) - H_t
            sum_draft_kl += kl_d.sum().item()

            # Student full-head forward KL & NLL
            sum_nll_teacher += F.nll_loss(log_p_t, y_flat, reduction="sum").item()
            if student_model is teacher_model:
                sum_nll_student += F.nll_loss(log_p_t, y_flat, reduction="sum").item()
            else:
                log_p_s = F.log_softmax(s_flat, dim=-1)
                kl_s = -(p_t * log_p_s).sum(dim=-1) - H_t
                sum_full_kl += kl_s.sum().item()
                sum_nll_student += F.nll_loss(log_p_s, y_flat, reduction="sum").item()

            # Top-K recall & probability mass captured
            _, draft_topk_idx = torch.topk(d_flat, k=max_k, dim=-1)  # [N, max_k]
            _, teacher_top5_idx = torch.topk(t_flat, k=5, dim=-1)  # [N, 5]
            teacher_top1_idx = teacher_top5_idx[:, :1]  # [N, 1]

            # Gather teacher probability of each draft top-K candidate
            gathered_p = torch.gather(p_t, dim=-1, index=draft_topk_idx)  # [N, max_k]
            cum_p = torch.cumsum(gathered_p, dim=-1)  # [N, max_k]

            for k in ks:
                dk = draft_topk_idx[:, :k]
                top1_hits[k] += (dk == teacher_top1_idx).any(dim=-1).sum().item()
                # fraction of teacher top-5 present in draft top-k
                matches = (dk.unsqueeze(1) == teacher_top5_idx.unsqueeze(2)).any(dim=-1).float().mean(dim=-1)
                top5_hits[k] += matches.sum().item()
                mass_captured[k] += cum_p[:, k - 1].sum().item()

            total_tokens += N
    finally:
        cap_s.remove()

    metrics = {
        "tokens": total_tokens,
        "draft_kl": sum_draft_kl / total_tokens,
        "full_kl": sum_full_kl / total_tokens,
        "teacher_ppl": math.exp(min(sum_nll_teacher / total_tokens, 20.0)),
        "student_ppl": math.exp(min(sum_nll_student / total_tokens, 20.0)),
        "top1_recall": {str(k): top1_hits[k] / total_tokens for k in ks},
        "top5_recall": {str(k): top5_hits[k] / total_tokens for k in ks},
        "mass_captured": {str(k): mass_captured[k] / total_tokens for k in ks},
    }
    return metrics


def format_metrics_line(name: str, m: dict) -> str:
    r1 = m["top1_recall"]
    ms = m["mass_captured"]
    return (
        f"[{name}] "
        f"KL_draft={m['draft_kl']:.4f} | KL_full={m['full_kl']:.5f} | "
        f"PPL={m['student_ppl']:.2f} (T={m['teacher_ppl']:.2f}) | "
        f"R1@64={r1['64']*100:.1f}% R1@128={r1['128']*100:.1f}% R1@256={r1['256']*100:.1f}% R1@512={r1['512']*100:.1f}% | "
        f"Mass@256={ms['256']*100:.2f}% Mass@512={ms['512']*100:.2f}%"
    )


def run_experiment(
    name: str,
    mode: str,
    unfreeze_layers: int,
    teacher_model: nn.Module,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    rank: int,
    steps: int,
    micro_batch_size: int,
    grad_accum: int,
    lr_draft: float,
    lr_backbone: float,
    anchor_weight: float,
    svd_cache: tuple,
    device: torch.device,
    eval_every: int = 300,
):
    print(f"\n{'='*80}\nStarting Experiment: {name} (mode={mode}, unfreeze_layers={unfreeze_layers}, rank={rank})\n{'='*80}")
    t_start = time.time()

    lm_head_t = teacher_model.get_output_embeddings()
    vocab_size, hidden_size = lm_head_t.weight.shape

    draft_head = DraftHead(hidden_size, vocab_size, rank=rank, mode=mode).to(device)

    # Warm-start from SVD for linear mode
    if mode == "linear" and svd_cache is not None:
        U_S, V_rT, _ = svd_cache
        with torch.no_grad():
            draft_head.w_draft.weight.copy_(U_S.to(device))
            draft_head.w_draft.bias.zero_()
            draft_head.proj.weight.copy_(V_rT.to(device))
        print("Initialized linear DraftHead from truncated SVD of lm_head.")

    # Prepare student model
    if unfreeze_layers > 0:
        student_model = copy.deepcopy(teacher_model)
        lm_head_s, layers_s, norm_s = find_lm_head_and_layers(student_model)
        # Freeze everything first
        for p in student_model.parameters():
            p.requires_grad = False
        # Unfreeze last `unfreeze_layers` blocks + final norm in fp32 for stable T4 training
        backbone_params = []
        for layer in layers_s[-unfreeze_layers:]:
            layer.float()
            for p in layer.parameters():
                p.requires_grad = True
                backbone_params.append(p)
        if norm_s is not None:
            norm_s.float()
            for p in norm_s.parameters():
                p.requires_grad = True
                backbone_params.append(p)
        n_bb = sum(p.numel() for p in backbone_params)
        print(f"Unfroze last {unfreeze_layers} layers + final norm ({n_bb:,} trainable params in fp32).")
    else:
        student_model = teacher_model
        lm_head_s = lm_head_t
        backbone_params = []

    # Step 0 eval (useful especially for svd_untrained or warm-start)
    if steps == 0:
        metrics = evaluate(teacher_model, student_model, draft_head, val_data, device)
        print(format_metrics_line(name, metrics))
        return {"name": name, "final": metrics, "history": [], "elapsed_sec": time.time() - t_start}

    param_groups = [{"params": list(draft_head.parameters()), "lr": lr_draft, "weight_decay": 0.0}]
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": lr_backbone, "weight_decay": 0.01})

    optimizer = torch.optim.AdamW(param_groups)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(s, steps) / max(steps, 1))),
    )

    cap_s = HiddenCapture(lm_head_s)
    history = []
    num_chunks = len(train_data)
    cursor = 0
    perm = torch.randperm(num_chunks)

    try:
        for step in range(1, steps + 1):
            draft_head.train()
            if unfreeze_layers > 0:
                student_model.train()
            optimizer.zero_grad(set_to_none=True)

            acc_draft_kl = 0.0
            acc_full_kl = 0.0

            for _ in range(grad_accum):
                if cursor + micro_batch_size > num_chunks:
                    perm = torch.randperm(num_chunks)
                    cursor = 0
                idx = perm[cursor : cursor + micro_batch_size]
                cursor += micro_batch_size
                x = train_data[idx].to(device)

                with torch.no_grad():
                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                        t_logits = teacher_model(input_ids=x, use_cache=False).logits[:, :-1, :].float()
                    log_p_t = F.log_softmax(t_logits, dim=-1)
                    p_t = log_p_t.exp()
                    H_t = -(p_t * log_p_t).sum(dim=-1)  # [B, T-1]

                if unfreeze_layers > 0:
                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                        s_out = student_model(input_ids=x, use_cache=False)
                    s_logits = s_out.logits[:, :-1, :].float()
                    h_s = cap_s.tensor[:, :-1, :]
                else:
                    # Reuse teacher forward's captured hidden state!
                    h_s = cap_s.tensor[:, :-1, :].detach()
                    s_logits = None

                d_logits = draft_head(h_s)  # fp32
                log_p_d = F.log_softmax(d_logits, dim=-1)
                draft_kl = (-(p_t * log_p_d).sum(dim=-1) - H_t).mean()

                if unfreeze_layers > 0 and anchor_weight > 0.0:
                    log_p_s = F.log_softmax(s_logits, dim=-1)
                    full_kl = (-(p_t * log_p_s).sum(dim=-1) - H_t).mean()
                    loss = (draft_kl + anchor_weight * full_kl) / grad_accum
                    acc_full_kl += full_kl.item() / grad_accum
                else:
                    loss = draft_kl / grad_accum

                loss.backward()
                acc_draft_kl += draft_kl.item() / grad_accum

            torch.nn.utils.clip_grad_norm_(
                [p for g in param_groups for p in g["params"]], max_norm=1.0
            )
            optimizer.step()
            scheduler.step()

            if step % 100 == 0 or step == 1:
                elapsed = time.time() - t_start
                print(
                    f"  step {step:4d}/{steps} | draft_kl={acc_draft_kl:.4f} | "
                    f"full_kl={acc_full_kl:.5f} | lr={scheduler.get_last_lr()[0]:.2e} | {elapsed:.0f}s"
                )

            if (eval_every > 0 and step % eval_every == 0) and step < steps:
                m = evaluate(teacher_model, student_model, draft_head, val_data, device)
                print("  " + format_metrics_line(f"{name}@step{step}", m))
                history.append({"step": step, "metrics": m})

        final_metrics = evaluate(teacher_model, student_model, draft_head, val_data, device)
        print("FINAL " + format_metrics_line(name, final_metrics))
    finally:
        cap_s.remove()
        if unfreeze_layers > 0:
            del student_model
        del draft_head, optimizer, scheduler
        gc.collect()
        torch.cuda.empty_cache()

    return {
        "name": name,
        "mode": mode,
        "unfreeze_layers": unfreeze_layers,
        "rank": rank,
        "steps": steps,
        "final": final_metrics,
        "history": history,
        "elapsed_sec": time.time() - t_start,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--seq_len", type=int, default=256)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--micro_batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--lr_draft", type=float, default=3e-3)
    parser.add_argument("--lr_backbone", type=float, default=1e-4)
    parser.add_argument("--anchor_weight", type=float, default=1.0)
    parser.add_argument("--train_chunks", type=int, default=8000)
    parser.add_argument("--val_chunks", type=int, default=96)
    parser.add_argument("--output_dir", type=str, default="results")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    teacher_model = load_qwen_model(args.model_id, dtype=torch.float16, device=device)
    for p in teacher_model.parameters():
        p.requires_grad = False

    lm_head, layers, _ = find_lm_head_and_layers(teacher_model)
    vocab_size, hidden_size = lm_head.weight.shape
    print(f"lm_head shape: {vocab_size} x {hidden_size} ({vocab_size * hidden_size / 1e6:.2f}M params)")

    train_data = prepare_token_chunks(tokenizer, "train", args.seq_len, args.train_chunks)
    val_data = prepare_token_chunks(tokenizer, "validation", args.seq_len, args.val_chunks)

    # Precompute exact truncated SVD once
    svd_cache = compute_svd_init(lm_head.weight, args.rank)

    experiments = [
        ("0_svd_untrained", "linear", 0, 0),
        ("1_frozen_linear", "linear", 0, args.steps),
        ("2_frozen_mlp", "mlp", 0, args.steps),
        ("3_unfreeze2_slice64", "slice", 2, args.steps),
        ("4_unfreeze2_mlp", "mlp", 2, args.steps),
    ]

    all_results = {
        "config": vars(args),
        "model_info": {
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "num_layers": len(layers),
            "svd_frobenius_energy": svd_cache[2],
        },
        "experiments": [],
    }

    for name, mode, unfreeze_k, n_steps in experiments:
        res = run_experiment(
            name=name,
            mode=mode,
            unfreeze_layers=unfreeze_k,
            teacher_model=teacher_model,
            train_data=train_data,
            val_data=val_data,
            rank=args.rank,
            steps=n_steps,
            micro_batch_size=args.micro_batch_size,
            grad_accum=args.grad_accum,
            lr_draft=args.lr_draft,
            lr_backbone=args.lr_backbone,
            anchor_weight=args.anchor_weight,
            svd_cache=svd_cache,
            device=device,
            eval_every=max(args.steps // 2, 1),
        )
        all_results["experiments"].append(res)
        # Save incrementally after each experiment
        out_path = Path(args.output_dir) / "results.json"
        out_path.write_text(json.dumps(all_results, indent=2))
        print(f"Saved incremental results to {out_path}")

    print("\n" + "=" * 100)
    print("SUMMARY TABLE (rank =", args.rank, ")")
    print("=" * 100)
    for exp in all_results["experiments"]:
        print(format_metrics_line(exp["name"], exp["final"]))


if __name__ == "__main__":
    main()
