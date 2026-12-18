# Low-Rank Logit Draft Head for Qwen3.5-0.8B

Experiment testing low-rank (`r = 64`) logit drafting to reduce LM-head DRAM bandwidth on `Qwen/Qwen3.5-0.8B` (`hidden_size = 1024`, `vocab_size = 248,320`, `tie_word_embeddings = true`).

## Hypothesis
The full LM head (`248,320 × 1024` = 254.3M params) is ~30% of the model and dominates single-batch decode DRAM bandwidth. Pre-computing approximate logits with a `248,320 × 64` draft matrix (15.9M params, 16× smaller) and scoring only the top-$K$ candidates with the full LM head reduces LM-head DRAM traffic by ~15×.

## Results (`Qwen/Qwen3.5-0.8B`, `rank = 64`, 600 steps × 2,048 tokens on WikiText-103)

Held-out validation set: 24,480 tokens (Teacher PPL = `20.79`).

| Method | Unfrozen Layers | Draft KL ↓ | Full KL ↓ | Student PPL | Top-1 R@16 | Top-1 R@64 | Top-1 R@256 | Top-1 R@512 | Top-1 R@1024 | Mass@256 | Mass@1024 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0_svd_untrained` | 0 | 5.213 | 0.000 | 20.79 | 26.1% | 38.0% | 54.7% | 65.5% | 75.8% | 47.4% | 68.5% |
| `1_frozen_linear` (SVD-init) | 0 | 0.790 | 0.000 | 20.79 | 91.6% | 95.6% | 98.2% | 99.0% | 99.5% | 89.5% | 94.8% |
| `2_frozen_mlp` | 0 | 0.855 | 0.000 | 20.79 | 90.0% | 94.8% | 97.6% | 98.6% | 99.3% | 88.9% | 94.4% |
| **`3_unfreeze2_slice64`** | **2** | **0.680** | 0.053 | 21.75 | **92.8%** | **96.3%** | **98.4%** | **99.0%** | **99.6%** | **89.8%** | **94.9%** |
| `4_unfreeze2_mlp` | 2 | 0.704 | 0.041 | 21.55 | 92.3% | 96.2% | 98.3% | 99.0% | 99.5% | 89.6% | 94.7% |

