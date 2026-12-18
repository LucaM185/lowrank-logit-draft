# Low-Rank Logit Draft Head for Qwen3.5-0.8B

Experiment testing low-rank (`r = 64`) logit drafting to reduce LM-head DRAM bandwidth on `Qwen/Qwen3.5-0.8B` (`hidden_size = 1024`, `vocab_size = 248,320`, `tie_word_embeddings = true`).

## Hypothesis
The full LM head (`248,320 × 1024` = 254.3M params) is ~30% of the model and dominates single-batch decode DRAM bandwidth. Pre-computing approximate logits with a `248,320 × 64` draft matrix (15.9M params, 16× smaller) and scoring only the top-$K$ candidates with the full LM head reduces LM-head DRAM traffic by ~15×.

## Ablation Suite (`r = 64`)
1. `0_svd_untrained`: Zero-shot truncated SVD of `lm_head` (baseline)
2. `1_frozen_linear`: Frozen backbone + SVD-initialized linear bottleneck `P (1024 → 64)` + `W_draft (V × 64)`, trained with forward KL
3. `2_frozen_mlp`: Frozen backbone + tiny MLP `(1024 → 512 → 64)` + `W_draft`, trained with forward KL
4. `3_unfreeze2_slice64`: Last 2 decoder layers unfrozen + `h[:64] → W_draft`, trained with `KL(teacher || draft) + KL(teacher || full)`
5. `4_unfreeze2_mlp`: Last 2 decoder layers unfrozen + `MLP(h) → W_draft`, trained with `KL(teacher || draft) + KL(teacher || full)`
