"""
High-Throughput Low-Rank Logit Draft Head Training on Qwen3.5-0.8B (RTX 5090 BF16).

Key memory & speed optimizations:
  1. Shared frozen prefix (layers 0..N-3 run ONCE per microbatch).
  2. Never materializes student full-vocab logits during training! Instead, uses the exact
     Gram matrix G = (W_lm^T W_lm) / V (1024x1024 = 4 MB) to compute exact 248k-vocab
     logit MSE between student and teacher in microseconds:
         (1/V) ||W_lm (h_s - h_t)||_2^2 == (h_s - h_t)^T G (h_s - h_t)
  3. Teacher forward computes bf16 logits under no_grad, extracts top-128 soft targets
     (>99% of probability mass), and immediately frees full logits.
  4. Draft forward KL uses exact full-vocab logsumexp(z_draft) - sum_{top128} p_t * z_draft
     in token chunks so peak VRAM stays < 12 GB even at large batch sizes!
"""

import argparse
import copy
import gc
import json
import math
import os
import queue
import threading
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
    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    archs = getattr(cfg, "architectures", []) or []
    print(f"Model config: {model_id} | architectures={archs} | model_type={getattr(cfg, 'model_type', None)}", flush=True)

    loaders = []
    if any("ConditionalGeneration" in a for a in archs) and AutoModelForImageTextToText is not None:
        loaders = [AutoModelForImageTextToText, AutoModelForCausalLM]
    else:
        loaders = [AutoModelForCausalLM]
        if AutoModelForImageTextToText is not None:
            loaders.append(AutoModelForImageTextToText)

    model = None
    last_err = None
    for loader in loaders:
        try:
            model = loader.from_pretrained(
                model_id,
                dtype=dtype,
                trust_remote_code=True,
                low_cpu_mem_usage=True,
            )
            print(f"Loaded with {loader.__name__} ({type(model).__name__})", flush=True)
            break
        except Exception as e:
            last_err = e
            print(f"Loader {loader.__name__} failed: {e}", flush=True)

    if model is None:
        raise RuntimeError(f"Failed to load {model_id}: {last_err}")

    # Drop vision encoder if present (text-only training)
    for attr in ["visual", "vision_tower", "vision_model"]:
        if hasattr(model, attr) and getattr(model, attr) is not None:
            setattr(model, attr, None)
            print(f"Dropped unused vision module: model.{attr}", flush=True)
        if hasattr(model, "model") and hasattr(model.model, attr) and getattr(model.model, attr) is not None:
            setattr(model.model, attr, None)
            print(f"Dropped unused vision module: model.model.{attr}", flush=True)

    model.to(device)
    return model


def find_backbone_and_lm_head(model: nn.Module):
    lm_head = model.get_output_embeddings() or getattr(model, "lm_head", None)
    assert lm_head is not None, "Could not locate lm_head"

    candidates = [
        ("model.language_model", lambda m: getattr(getattr(m, "model", None), "language_model", None)),
        ("language_model.model", lambda m: getattr(getattr(m, "language_model", None), "model", None)),
        ("language_model", lambda m: getattr(m, "language_model", None)),
        ("model", lambda m: getattr(m, "model", None)),
    ]
    for name, getter in candidates:
        sub = getter(model)
        if sub is not None and hasattr(sub, "layers") and isinstance(sub.layers, nn.ModuleList):
            norm = getattr(sub, "norm", None) or getattr(sub, "final_layernorm", None)
            print(f"Found text backbone `{name}` with {len(sub.layers)} layers (norm={type(norm).__name__ if norm else None})", flush=True)
            return sub, lm_head, sub.layers, norm
    raise RuntimeError("Could not locate text backbone / decoder layers")


class PreHookCapture:
    """Captures (args, kwargs) entering a module via forward_pre_hook(with_kwargs=True)."""

    def __init__(self, module: nn.Module):
        self.args = None
        self.kwargs = None
        self.handle = module.register_forward_pre_hook(self._hook, with_kwargs=True)

    def _hook(self, module, args, kwargs):
        self.args = args
        self.kwargs = kwargs

    def remove(self):
        self.handle.remove()


class SliceDraftHead(nn.Module):
    """Uses the first `rank` channels of the final hidden state h[:rank] -> W_draft (V x rank)."""

    def __init__(self, vocab_size: int, rank: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.rank = rank
        self.w_draft = nn.Linear(rank, vocab_size, bias=True)
        nn.init.normal_(self.w_draft.weight, std=0.02)
        nn.init.zeros_(self.w_draft.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        z = h[..., : self.rank]
        return self.w_draft(z.to(self.w_draft.weight.dtype))

    @torch.no_grad()
    def forward_int4(self, h: torch.Tensor) -> torch.Tensor:
        """Simulated symmetric per-row INT4 quantization of W_draft (7.9 MB total for 248k x 64)."""
        w = self.w_draft.weight.float()  # [V, r]
        scale = w.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 7.0
        w_q = torch.clamp(torch.round(w / scale), -8, 7) * scale
        z = h[..., : self.rank].float()
        return F.linear(z, w_q, self.w_draft.bias.float())


class TeacherTail(nn.Module):
    """Frozen copy of the last `unfreeze_layers` decoder layers + final norm."""

    def __init__(self, layers_tail: list[nn.Module], norm: nn.Module):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(l) for l in layers_tail])
        self.norm = copy.deepcopy(norm)
        for p in self.parameters():
            p.requires_grad = False
        self.eval()

    @torch.no_grad()
    def forward_hidden(self, hidden_states: torch.Tensor, layer_kwargs_list: list[dict]) -> torch.Tensor:
        h = hidden_states.detach()
        for layer, kw in zip(self.layers, layer_kwargs_list):
            out = layer(h, **kw)
            h = out[0] if isinstance(out, tuple) else out
        return self.norm(h)


class MixedTokenStream:
    """Streams packed fixed-length token chunks from a multi-domain dataset mix."""

    def __init__(self, tokenizer, seq_len: int, seed: int = 42):
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.rng = torch.Generator().manual_seed(seed)
        self.sources = []
        self.weights = []

        # 1. FineWeb-Edu (general web + STEM)
        try:
            ds_fw = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
            self.sources.append(("fineweb", iter(ds_fw), lambda r: r["text"]))
            self.weights.append(0.70)
            print("Stream source: HuggingFaceFW/fineweb-edu (sample-10BT) [0.70]", flush=True)
        except Exception as e:
            print(f"Warning: fineweb-edu failed ({e})", flush=True)

        # 2. Code (ungated Python code instructions)
        try:
            ds_code = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train", streaming=True)
            self.sources.append(("code", iter(ds_code), lambda r: f"{r.get('instruction', '')}\n{r.get('output', '')}"))
            self.weights.append(0.15)
            print("Stream source: iamtarun/python_code_instructions_18k_alpaca [0.15]", flush=True)
        except Exception as e:
            print(f"Warning: python_code_instructions failed ({e})", flush=True)

        # 3. Math (MetaMathQA)
        try:
            ds_math = load_dataset("meta-math/MetaMathQA", split="train", streaming=True)
            self.sources.append(("math", iter(ds_math), lambda r: f"Question: {r.get('query', '')}\nAnswer: {r.get('response', '')}"))
            self.weights.append(0.15)
            print("Stream source: meta-math/MetaMathQA [0.15]", flush=True)
        except Exception as e:
            print(f"Warning: MetaMathQA failed ({e})", flush=True)

        if not self.sources:
            ds_wt = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
            self.sources.append(("wikitext", iter(ds_wt), lambda r: r["text"]))
            self.weights.append(1.0)
            print("Fallback stream source: Salesforce/wikitext", flush=True)

        total_w = sum(self.weights)
        self.probs = torch.tensor([w / total_w for w in self.weights])
        self.bufs = [[] for _ in self.sources]
        self.eos_id = tokenizer.eos_token_id

    def _restart(self, name: str):
        if name == "fineweb":
            return iter(load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True))
        if name == "code":
            return iter(load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train", streaming=True))
        if name == "math":
            return iter(load_dataset("meta-math/MetaMathQA", split="train", streaming=True))
        return iter(load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train"))

    def _refill(self, src_idx: int):
        name, it, fmt = self.sources[src_idx]
        buf = self.bufs[src_idx]
        while len(buf) < self.seq_len:
            try:
                row = next(it)
            except StopIteration:
                it = self._restart(name)
                self.sources[src_idx] = (name, it, fmt)
                row = next(it)
            text = fmt(row).strip()
            if not text:
                continue
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            if self.eos_id is not None:
                ids.append(self.eos_id)
            buf.extend(ids)

    def next_batch(self, batch_size: int) -> torch.Tensor:
        chunks = []
        picks = torch.multinomial(self.probs, batch_size, replacement=True, generator=self.rng).tolist()
        for idx in picks:
            self._refill(idx)
            chunks.append(self.bufs[idx][: self.seq_len])
            self.bufs[idx] = self.bufs[idx][self.seq_len :]
        return torch.tensor(chunks, dtype=torch.long)


class PrefetchStream:
    """Runs MixedTokenStream tokenization & HTTP streaming in a background thread."""

    def __init__(self, stream: MixedTokenStream, batch_size: int, maxsize: int = 8):
        self.stream = stream
        self.batch_size = batch_size
        self.q = queue.Queue(maxsize=maxsize)
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def _worker(self):
        while not self.stop_event.is_set():
            batch = self.stream.next_batch(self.batch_size)
            self.q.put(batch)

    def next_batch(self) -> torch.Tensor:
        return self.q.get()

    def close(self):
        self.stop_event.set()


def build_val_sets(tokenizer, seq_len: int = 256, chunks_per_set: int = 48):
    val_sets = {}

    def pack_from_iter(it, fmt):
        buf, chunks = [], []
        while len(chunks) < chunks_per_set:
            row = next(it, None)
            if row is None:
                break
            text = fmt(row).strip()
            if not text:
                continue
            buf.extend(tokenizer.encode(text, add_special_tokens=False))
            while len(buf) >= seq_len and len(chunks) < chunks_per_set:
                chunks.append(buf[:seq_len])
                buf = buf[seq_len:]
        return torch.tensor(chunks, dtype=torch.long)

    ds_wt = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
    val_sets["wikitext"] = pack_from_iter(iter(ds_wt), lambda r: r["text"])
    print(f"Val [wikitext]: {val_sets['wikitext'].shape}", flush=True)

    try:
        ds_fw = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        val_sets["fineweb"] = pack_from_iter(iter(ds_fw), lambda r: r["text"])
        print(f"Val [fineweb]: {val_sets['fineweb'].shape}", flush=True)
    except Exception as e:
        print(f"Val [fineweb] skipped: {e}", flush=True)

    try:
        ds_code = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train", streaming=True)
        val_sets["code"] = pack_from_iter(iter(ds_code), lambda r: f"{r.get('instruction', '')}\n{r.get('output', '')}")
        print(f"Val [code]: {val_sets['code'].shape}", flush=True)
    except Exception as e:
        print(f"Val [code] skipped: {e}", flush=True)

    return val_sets


@torch.no_grad()
def evaluate_split(
    backbone: nn.Module,
    teacher_tail: TeacherTail,
    draft_head: SliceDraftHead,
    lm_head: nn.Module,
    pre_hooks: list[PreHookCapture],
    val_data: torch.Tensor,
    device: torch.device,
    batch_size: int = 2,
    eval_int4: bool = False,
    ks=(16, 64, 256, 512, 1024, 2048),
):
    backbone.eval()
    draft_head.eval()
    torch.cuda.empty_cache()
    max_k = max(ks)

    def init_acc():
        return {
            "tokens": 0,
            "draft_kl": 0.0,
            "full_kl": 0.0,
            "nll_teacher": 0.0,
            "nll_student": 0.0,
            "top1": {k: 0 for k in ks},
            "top5": {k: 0.0 for k in ks},
            "mass": {k: 0.0 for k in ks},
            "max_p_draft": [],
            "hit_256": [],
            "hit_1024": [],
            "hit_2048": [],
        }

    acc_bf16 = init_acc()
    acc_int4 = init_acc() if eval_int4 else None

    for i in range(0, len(val_data), batch_size):
        x = val_data[i : i + batch_size].to(device)
        targets = x[:, 1:]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_s_all = backbone(input_ids=x, use_cache=False).last_hidden_state
            h_t_all = teacher_tail.forward_hidden(pre_hooks[0].args[0], [h.kwargs for h in pre_hooks])
            t_logits = lm_head(h_t_all[:, :-1, :]).float()
            s_logits = lm_head(h_s_all[:, :-1, :]).float()

        h_s = h_s_all[:, :-1, :]
        B, Tm1, V = t_logits.shape
        N = B * Tm1
        t_flat = t_logits.reshape(N, V)
        s_flat = s_logits.reshape(N, V)
        y_flat = targets.reshape(N)

        log_p_t = F.log_softmax(t_flat, dim=-1)
        p_t = log_p_t.exp()
        H_t = -(p_t * log_p_t).sum(dim=-1)
        log_p_s = F.log_softmax(s_flat, dim=-1)
        full_kl = (-(p_t * log_p_s).sum(dim=-1) - H_t).sum().item()
        nll_t = F.nll_loss(log_p_t, y_flat, reduction="sum").item()
        nll_s = F.nll_loss(log_p_s, y_flat, reduction="sum").item()
        del t_logits, s_logits, s_flat, log_p_s

        _, teacher_top5 = torch.topk(t_flat, k=5, dim=-1)
        teacher_top1 = teacher_top5[:, :1]
        del t_flat, log_p_t

        modes = [("bf16", acc_bf16, draft_head(h_s).float().reshape(N, V))]
        if eval_int4:
            modes.append(("int4", acc_int4, draft_head.forward_int4(h_s).reshape(N, V)))

        for _, acc, d_flat in modes:
            log_p_d = F.log_softmax(d_flat, dim=-1)
            acc["draft_kl"] += (-(p_t * log_p_d).sum(dim=-1) - H_t).sum().item()
            acc["full_kl"] += full_kl
            acc["nll_teacher"] += nll_t
            acc["nll_student"] += nll_s
            acc["tokens"] += N

            d_top_vals, d_topk = torch.topk(d_flat, k=max_k, dim=-1)
            # Draft confidence = max probability (top-1 draft prob)
            d_max_p = (d_top_vals[:, 0] - torch.logsumexp(d_flat, dim=-1)).exp()
            acc["max_p_draft"].append(d_max_p.cpu())

            cum_p = torch.cumsum(torch.gather(p_t, dim=-1, index=d_topk), dim=-1)
            for k in ks:
                dk = d_topk[:, :k]
                h1 = (dk == teacher_top1).any(dim=-1)
                acc["top1"][k] += h1.sum().item()
                if k == 256:
                    acc["hit_256"].append(h1.cpu())
                elif k == 1024:
                    acc["hit_1024"].append(h1.cpu())
                elif k == 2048:
                    acc["hit_2048"].append(h1.cpu())
                acc["top5"][k] += (dk.unsqueeze(1) == teacher_top5.unsqueeze(2)).any(dim=-1).float().mean(dim=-1).sum().item()
                acc["mass"][k] += cum_p[:, k - 1].sum().item()
            del d_flat, log_p_d

        del p_t, H_t, h_s_all, h_t_all

    def finalize(acc):
        n = acc["tokens"]
        conf = torch.cat(acc["max_p_draft"])
        # Confidence-gated fallback: route lowest-confidence 5% of tokens to full head
        gated = {}
        for fb_pct in (0.02, 0.05):
            thresh = torch.quantile(conf, fb_pct).item()
            fb_mask = conf <= thresh
            for k_name, key in (("256", "hit_256"), ("1024", "hit_1024"), ("2048", "hit_2048")):
                if acc[key]:
                    hits = torch.cat(acc[key]) | fb_mask
                    gated[f"r1@{k_name}_fb{int(fb_pct*100)}pct"] = hits.float().mean().item()
        return {
            "tokens": n,
            "draft_kl": acc["draft_kl"] / n,
            "full_kl": acc["full_kl"] / n,
            "teacher_ppl": math.exp(min(acc["nll_teacher"] / n, 20.0)),
            "student_ppl": math.exp(min(acc["nll_student"] / n, 20.0)),
            "top1_recall": {str(k): acc["top1"][k] / n for k in ks},
            "top5_recall": {str(k): acc["top5"][k] / n for k in ks},
            "mass_captured": {str(k): acc["mass"][k] / n for k in ks},
            "gated_recall": gated,
        }

    out = {"bf16": finalize(acc_bf16)}
    if eval_int4:
        out["int4"] = finalize(acc_int4)
    torch.cuda.empty_cache()
    return out


def fmt_metrics(label: str, m: dict) -> str:
    r1 = m["top1_recall"]
    ms = m["mass_captured"]
    gt = m.get("gated_recall", {})
    fb5 = gt.get("r1@1024_fb5pct", 0.0) * 100
    return (
        f"[{label}] KL_d={m['draft_kl']:.4f} KL_f={m['full_kl']:.5f} "
        f"PPL={m['student_ppl']:.2f}/{m['teacher_ppl']:.2f} | "
        f"R1@256={r1['256']*100:.2f}% R1@1024={r1['1024']*100:.2f}% R1@2048={r1['2048']*100:.2f}% "
        f"(fb5%@1024={fb5:.2f}%) | Mass@1024={ms['1024']*100:.2f}%"
    )


def save_checkpoint(out_dir: Path, draft_head: SliceDraftHead, layers_tail: list[nn.Module], norm: nn.Module, meta: dict):
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "w_draft_weight": draft_head.w_draft.weight.detach().to(torch.bfloat16).cpu(),
            "w_draft_bias": draft_head.w_draft.bias.detach().to(torch.bfloat16).cpu(),
            "rank": draft_head.rank,
            "vocab_size": draft_head.vocab_size,
        },
        out_dir / "draft_head_bf16.pt",
    )
    torch.save(
        {
            "layers_tail": [
                {k: v.detach().to(torch.bfloat16).cpu() for k, v in l.state_dict().items()}
                for l in layers_tail
            ],
            "norm": {k: v.detach().to(torch.bfloat16).cpu() for k, v in norm.state_dict().items()},
        },
        out_dir / "tuned_tail_bf16.pt",
    )
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved checkpoint to {out_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="RikiyaT/Qwen3.5-0.8B-weight-space-programming")
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--unfreeze_layers", type=int, default=2)
    parser.add_argument("--seq_len", type=int, default=512)
    parser.add_argument("--micro_batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--chunk_size", type=int, default=1024)
    parser.add_argument("--teacher_topk", type=int, default=128)
    parser.add_argument("--total_tokens", type=int, default=100_000_000)
    parser.add_argument("--lr_draft", type=float, default=3e-3)
    parser.add_argument("--lr_backbone", type=float, default=1.5e-4)
    parser.add_argument("--anchor_weight", type=float, default=6.0)
    parser.add_argument("--top1_weight", type=float, default=0.5)
    parser.add_argument("--eval_every_tokens", type=int, default=10_000_000)
    parser.add_argument("--save_every_tokens", type=int, default=25_000_000)
    parser.add_argument("--output_dir", type=str, default="runs/wsp_r64")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    model = load_qwen_model(args.model_id, dtype=torch.bfloat16, device=device)
    backbone, lm_head, layers, norm = find_backbone_and_lm_head(model)
    vocab_size, hidden_size = lm_head.weight.shape
    print(f"lm_head: {vocab_size} x {hidden_size} ({vocab_size*hidden_size/1e6:.2f}M params)", flush=True)

    # Precompute exact Gram matrix G = (W_lm^T W_lm) / V (1024 x 1024 = 4 MB)
    # Exact identity: (h_s - h_t)^T G (h_s - h_t) == mean_v (z_s[v] - z_t[v])^2
    with torch.no_grad():
        W_f = lm_head.weight.detach().float()
        gram = (W_f.T @ W_f) / float(vocab_size)  # [1024, 1024]
        del W_f
    print(f"Computed exact lm_head Gram matrix {tuple(gram.shape)} (trace={gram.trace().item():.4f})", flush=True)

    # Frozen copy of last K layers + norm
    teacher_tail = TeacherTail(list(layers[-args.unfreeze_layers :]), norm).to(device=device, dtype=torch.bfloat16)

    # Freeze entire model, unfreeze last K layers + norm
    for p in model.parameters():
        p.requires_grad = False

    backbone_params = []
    for layer in layers[-args.unfreeze_layers :]:
        layer.float()
        for p in layer.parameters():
            p.requires_grad = True
            backbone_params.append(p)
    norm.float()
    for p in norm.parameters():
        p.requires_grad = True
        backbone_params.append(p)

    draft_head = SliceDraftHead(vocab_size, args.rank).to(device)
    print(
        f"Trainable: draft_head={sum(p.numel() for p in draft_head.parameters())/1e6:.2f}M | "
        f"last {args.unfreeze_layers} layers+norm={sum(p.numel() for p in backbone_params)/1e6:.2f}M",
        flush=True,
    )

    pre_hooks = [PreHookCapture(l) for l in layers[-args.unfreeze_layers :]]

    # Step-0 exactness check
    with torch.no_grad():
        dummy = torch.randint(10, 1000, (2, 64), device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_s0 = backbone(input_ids=dummy, use_cache=False).last_hidden_state
            h_t0 = teacher_tail.forward_hidden(pre_hooks[0].args[0], [h.kwargs for h in pre_hooks])
        h_diff = (h_s0.float() - h_t0.float()).abs()
        print(f"Step-0 TeacherTail hidden check: max={h_diff.max().item():.5f}, mean={h_diff.mean().item():.6f}", flush=True)
        assert h_diff.mean().item() < 5e-2

    val_sets = build_val_sets(tokenizer, seq_len=256, chunks_per_set=48)
    stream = MixedTokenStream(tokenizer, seq_len=args.seq_len, seed=42)
    for name, it, _ in stream.sources:
        if name in ("fineweb", "code"):
            for _ in range(500):
                next(it, None)
    print("Advanced streaming train iterators past validation slices.", flush=True)
    prefetch = PrefetchStream(stream, batch_size=args.micro_batch_size, maxsize=8)

    tokens_per_step = args.micro_batch_size * args.grad_accum * (args.seq_len - 1)
    total_steps = max(1, math.ceil(args.total_tokens / tokens_per_step))
    warmup_steps = min(200, max(10, total_steps // 20))
    print(f"Training plan: {total_steps:,} steps x {tokens_per_step:,} tok/step = {total_steps*tokens_per_step/1e6:.2f}M tokens", flush=True)

    param_groups = [
        {"params": list(draft_head.parameters()), "lr": args.lr_draft, "weight_decay": 0.0},
        {"params": backbone_params, "lr": args.lr_backbone, "weight_decay": 0.01},
    ]
    optimizer = torch.optim.AdamW(param_groups, fused=True)

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    history = []
    tokens_seen = 0
    next_eval_tok = args.eval_every_tokens
    next_save_tok = args.save_every_tokens
    t_start = time.time()
    t_log = t_start
    log_tokens = 0
    K_t = args.teacher_topk

    for step in range(1, total_steps + 1):
        backbone.train()
        draft_head.train()
        optimizer.zero_grad(set_to_none=True)

        acc_draft_kl = 0.0
        acc_anchor = 0.0

        for _ in range(args.grad_accum):
            x = prefetch.next_batch().to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h_s_all = backbone(input_ids=x, use_cache=False).last_hidden_state
                with torch.no_grad():
                    h_t_all = teacher_tail.forward_hidden(pre_hooks[0].args[0], [h.kwargs for h in pre_hooks])

            h_s = h_s_all[:, :-1, :].reshape(-1, hidden_size)  # [N, 1024]
            h_t = h_t_all[:, :-1, :].reshape(-1, hidden_size).detach()  # [N, 1024]
            N = h_s.shape[0]

            # 1. Exact full-vocab logit MSE anchor via 4 MB Gram matrix (0 MB logit memory!)
            dh = h_s.float() - h_t.float()  # [N, 1024]
            anchor_loss = ((dh @ gram) * dh).sum(dim=-1).mean()

            # 2. Chunked Top-K teacher soft CE + exact full-vocab logsumexp on W_draft
            # Backward per chunk so only 1 chunk of [chunk_size, V] ever exists in VRAM!
            h_s_leaf = h_s.detach().requires_grad_(True)
            draft_kl_val = 0.0
            for c0 in range(0, N, args.chunk_size):
                c1 = min(c0 + args.chunk_size, N)
                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        t_chunk = lm_head(h_t[c0:c1])  # [n_c, V] bf16
                    top_vals, top_idx = torch.topk(t_chunk.float(), k=K_t, dim=-1)
                    del t_chunk
                    log_p_top = F.log_softmax(top_vals, dim=-1)
                    p_top = log_p_top.exp()
                    H_top = -(p_top * log_p_top).sum(dim=-1)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    d_chunk = draft_head(h_s_leaf[c0:c1])  # [n_c, V] bf16
                d_f = d_chunk.float()
                lse = torch.logsumexp(d_f, dim=-1)
                pos = (p_top * d_f.gather(-1, top_idx)).sum(dim=-1)
                kl_vec = lse - pos - H_top
                # Extra Top-1 CE loss: directly penalizes missing teacher's argmax token!
                if args.top1_weight > 0.0:
                    top1_ce = lse - d_f.gather(-1, top_idx[:, :1]).squeeze(-1)
                    obj_vec = kl_vec + args.top1_weight * top1_ce
                else:
                    obj_vec = kl_vec
                kl_c = obj_vec.sum() / float(N * args.grad_accum)
                kl_c.backward()
                draft_kl_val += kl_vec.sum().item() / float(N)
                del d_chunk, d_f, lse, pos, kl_vec, obj_vec, kl_c

            # Propagate accumulated draft gradient + anchor gradient back through last 2 layers
            (args.anchor_weight * anchor_loss / args.grad_accum).backward(retain_graph=True)
            h_s.backward(h_s_leaf.grad)

            acc_draft_kl += draft_kl_val / args.grad_accum
            acc_anchor += anchor_loss.item() / args.grad_accum

        torch.nn.utils.clip_grad_norm_(
            [p for g in param_groups for p in g["params"]], max_norm=1.0
        )
        optimizer.step()
        scheduler.step()

        tokens_seen += tokens_per_step
        log_tokens += tokens_per_step

        if step % 25 == 0 or step == 1 or step == total_steps:
            now = time.time()
            tps = log_tokens / max(now - t_log, 1e-6)
            eta_min = (total_steps - step) * tokens_per_step / max(tps, 1.0) / 60.0
            vram_gb = torch.cuda.max_memory_allocated() / 1e9
            print(
                f"step {step:5d}/{total_steps} ({tokens_seen/1e6:6.2f}M tok) | "
                f"draft_kl={acc_draft_kl:.4f} | anchor_mse={acc_anchor:.5f} | "
                f"lr={scheduler.get_last_lr()[0]:.2e} | {tps:,.0f} tok/s | VRAM={vram_gb:.1f}GB | ETA {eta_min:.1f}m",
                flush=True,
            )
            t_log = now
            log_tokens = 0

        if tokens_seen >= next_eval_tok or step == total_steps:
            is_final = step == total_steps
            eval_res = {"step": step, "tokens": tokens_seen, "elapsed_sec": time.time() - t_start, "splits": {}}
            for sname, sdata in val_sets.items():
                res = evaluate_split(
                    backbone, teacher_tail, draft_head, lm_head, pre_hooks, sdata, device, batch_size=2, eval_int4=is_final
                )
                eval_res["splits"][sname] = res
                print("  " + fmt_metrics(f"{sname}@bf16", res["bf16"]), flush=True)
                if is_final and "int4" in res:
                    print("  " + fmt_metrics(f"{sname}@int4", res["int4"]), flush=True)
            history.append(eval_res)
            (out_dir / "metrics.json").write_text(json.dumps({"config": vars(args), "history": history}, indent=2))
            next_eval_tok += args.eval_every_tokens

        if tokens_seen >= next_save_tok or step == total_steps:
            save_checkpoint(
                out_dir / "checkpoint",
                draft_head,
                list(layers[-args.unfreeze_layers :]),
                norm,
                {"config": vars(args), "step": step, "tokens_seen": tokens_seen},
            )
            next_save_tok += args.save_every_tokens

    prefetch.close()
    for h in pre_hooks:
        h.remove()
    print(f"\nDONE! Total elapsed: {(time.time() - t_start)/60:.2f} min", flush=True)


if __name__ == "__main__":
    main()
