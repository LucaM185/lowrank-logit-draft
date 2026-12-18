"""
Evaluate a trained low-rank draft checkpoint across K up to 20,000
for Top-1 Recall (R1@K), Top-3 Recall (R3@K), Top-5 Recall (R5@K),
Teacher Mass@K, and confidence-gated fallback, in both BF16 and INT4.
"""

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from train_scale import (
    PreHookCapture,
    SliceDraftHead,
    TeacherTail,
    build_val_sets,
    find_backbone_and_lm_head,
    load_qwen_model,
)


@torch.no_grad()
def evaluate_extended(
    backbone,
    teacher_tail,
    draft_head,
    lm_head,
    pre_hooks,
    val_data: torch.Tensor,
    device: torch.device,
    ks=(256, 512, 1024, 2048, 4096, 8192, 16384, 20000),
    batch_size: int = 2,
):
    backbone.eval()
    draft_head.eval()
    max_k = max(ks)

    def init_acc():
        return {
            "tokens": 0,
            "draft_kl": 0.0,
            "full_kl": 0.0,
            "nll_teacher": 0.0,
            "nll_student": 0.0,
            "r1": {k: 0 for k in ks},
            "r3": {k: 0.0 for k in ks},
            "r5": {k: 0.0 for k in ks},
            "mass": {k: 0.0 for k in ks},
        }

    accs = {"bf16": init_acc(), "int4": init_acc()}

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

        _, teacher_top5 = torch.topk(t_flat, k=5, dim=-1)  # [N, 5]
        del t_flat, log_p_t

        for mode_name, d_flat in [
            ("bf16", draft_head(h_s).float().reshape(N, V)),
            ("int4", draft_head.forward_int4(h_s).reshape(N, V)),
        ]:
            acc = accs[mode_name]
            log_p_d = F.log_softmax(d_flat, dim=-1)
            acc["draft_kl"] += (-(p_t * log_p_d).sum(dim=-1) - H_t).sum().item()
            acc["full_kl"] += full_kl
            acc["nll_teacher"] += nll_t
            acc["nll_student"] += nll_s
            acc["tokens"] += N
            del log_p_d

            # Rank of teacher's top-5 tokens inside draft logits (exact and O(N*V), avoids huge 20k broadcasts!)
            # rank_i = number of vocab tokens with draft_logit > draft_logit[teacher_top5_i]
            t5_draft_scores = torch.gather(d_flat, dim=-1, index=teacher_top5)  # [N, 5]
            ranks = torch.empty((N, 5), dtype=torch.int32, device=device)
            for j in range(5):
                # strictly greater count -> 0-indexed rank (in top-k iff rank < k)
                ranks[:, j] = (d_flat > t5_draft_scores[:, j : j + 1]).sum(dim=-1)

            # Mass@K via single topk(max_k)
            _, d_topk = torch.topk(d_flat, k=max_k, dim=-1)
            cum_p = torch.cumsum(torch.gather(p_t, dim=-1, index=d_topk), dim=-1)

            for k in ks:
                in_k = ranks < k  # [N, 5]
                acc["r1"][k] += in_k[:, 0].sum().item()
                acc["r3"][k] += in_k[:, :3].float().mean(dim=-1).sum().item()
                acc["r5"][k] += in_k[:, :5].float().mean(dim=-1).sum().item()
                acc["mass"][k] += cum_p[:, k - 1].sum().item()

            del d_flat, d_topk, cum_p

        del p_t, H_t, h_s_all, h_t_all

    out = {}
    for mode_name, acc in accs.items():
        n = acc["tokens"]
        out[mode_name] = {
            "tokens": n,
            "draft_kl": acc["draft_kl"] / n,
            "full_kl": acc["full_kl"] / n,
            "teacher_ppl": math.exp(min(acc["nll_teacher"] / n, 20.0)),
            "student_ppl": math.exp(min(acc["nll_student"] / n, 20.0)),
            "r1": {str(k): acc["r1"][k] / n for k in ks},
            "r3": {str(k): acc["r3"][k] / n for k in ks},
            "r5": {str(k): acc["r5"][k] / n for k in ks},
            "mass": {str(k): acc["mass"][k] / n for k in ks},
        }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_dir", type=str, required=True)
    parser.add_argument("--model_id", type=str, default="RikiyaT/Qwen3.5-0.8B-weight-space-programming")
    parser.add_argument("--unfreeze_layers", type=int, default=2)
    parser.add_argument("--chunks_per_set", type=int, default=48)
    parser.add_argument("--output_json", type=str, default=None)
    args = parser.parse_args()

    ckpt_dir = Path(args.checkpoint_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    model = load_qwen_model(args.model_id, dtype=torch.bfloat16, device=device)
    backbone, lm_head, layers, norm = find_backbone_and_lm_head(model)

    # Save pristine frozen teacher tail BEFORE loading tuned tail weights
    teacher_tail = TeacherTail(list(layers[-args.unfreeze_layers :]), norm).to(device=device, dtype=torch.bfloat16)

    # Load tuned last K layers + norm
    tail_sd = torch.load(ckpt_dir / "tuned_tail_bf16.pt", map_location=device, weights_only=True)
    for layer, sd in zip(layers[-args.unfreeze_layers :], tail_sd["layers_tail"]):
        layer.load_state_dict(sd)
    norm.load_state_dict(tail_sd["norm"])

    # Load draft head
    dh_sd = torch.load(ckpt_dir / "draft_head_bf16.pt", map_location=device, weights_only=True)
    draft_head = SliceDraftHead(dh_sd["vocab_size"], dh_sd["rank"]).to(device)
    draft_head.w_draft.weight.data.copy_(dh_sd["w_draft_weight"].float())
    draft_head.w_draft.bias.data.copy_(dh_sd["w_draft_bias"].float())
    print(f"Loaded checkpoint from {ckpt_dir} (rank={dh_sd['rank']}, vocab={dh_sd['vocab_size']})", flush=True)

    pre_hooks = [PreHookCapture(l) for l in layers[-args.unfreeze_layers :]]
    val_sets = build_val_sets(tokenizer, seq_len=256, chunks_per_set=args.chunks_per_set)

    ks = (256, 512, 1024, 2048, 4096, 8192, 16384, 20000)
    results = {"checkpoint": str(ckpt_dir), "rank": dh_sd["rank"], "ks": list(ks), "splits": {}}

    for sname, sdata in val_sets.items():
        res = evaluate_extended(backbone, teacher_tail, draft_head, lm_head, pre_hooks, sdata, device, ks=ks)
        results["splits"][sname] = res
        for mode in ("bf16", "int4"):
            m = res[mode]
            print(f"\n=== {sname} ({mode}) | KL_d={m['draft_kl']:.4f} KL_f={m['full_kl']:.5f} PPL={m['student_ppl']:.2f}/{m['teacher_ppl']:.2f} ===", flush=True)
            print("  K      | R1@K     | R3@K     | R5@K     | Mass@K", flush=True)
            for k in ks:
                ks_str = str(k)
                print(
                    f"  {k:<6d} | {m['r1'][ks_str]*100:7.3f}% | {m['r3'][ks_str]*100:7.3f}% | "
                    f"{m['r5'][ks_str]*100:7.3f}% | {m['mass'][ks_str]*100:6.2f}%",
                    flush=True,
                )

    for h in pre_hooks:
        h.remove()

    out_path = Path(args.output_json) if args.output_json else (ckpt_dir.parent / "eval_20k.json")
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved extended 20k eval to {out_path}", flush=True)


if __name__ == "__main__":
    main()
