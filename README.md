# Cored Stored Topology (CST)

**Decoupling Atomic Transformer Primitives from Mutable Cross-Depth Execution Graphs**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24813478.svg)](https://doi.org/10.5281/zenodo.24813478)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.10+-ee4c2c.svg)](https://pytorch.org/)

Official implementation, preprint ([`paper/arxiv/main.tex`](paper/arxiv/main.tex), [`paper/cst_preprint.md`](paper/cst_preprint.md)), unit tests, and complete 3-seed experimental logs for **Cored Stored Topology (CST)** — an architectural framework that decouples a compact, depth-agnostic **Core** of reusable attention heads and feed-forward slices from lightweight, mutable **Stored Topologies** with algebraically fused **calling-convention pipes** ($P_{\text{in}} = I + U V^\top$, optionally paired with $P_{\text{out}}$).

Every existing pretrained Pre-LN Transformer—including modern GQA + RoPE + RMSNorm + SwiGLU LLMs (`Qwen2.5-1.5B`)—converts **bit-for-bit losslessly** into a CST at zero initialization cost, unlocking:
1. **Zero-forgetting continual learning** across multi-hop attention (`Suite E`) and vision (`Split-CIFAR-100 ViT`),
2. **Post-hoc 50%–75% Cross-Depth Core Folding** on frozen pretrained LLMs (`GPT-2`, `Qwen2.5-1.5B`), and
3. **Zero-Core-Weight Latent Depth Extension** ($6\text{L} \to 18\text{L}$) that shatters a pretrained model's own Full-FT serial depth ceiling with zero new Core weights and exact base-model preservation.

---

## Core Mechanism

1. **Depth-Agnostic Atomic Core ($\mathcal{C}_A, \mathcal{C}_F$):** Flat pools of reusable single attention heads (or GQA KV-groups) and FFN slices shared across all virtual depths and tasks. Consolidated Core units are frozen bit-exactly (`0.00%` forgetting, zero replay).
2. **Exact Algebraic Post-LN Pipe Fusion:** Per-edge input/output pipes fuse algebraically with frozen Core projections without materializing `[B, k, T, d]` activation copies (verified to `<1e-11` relative error in `float64`):
   $$\bigl(h + (h V_{l,u}) U_{l,u}^\top\bigr) W^{(u)} = h W^{(u)} + (h V_{l,u})\bigl(U_{l,u}^\top W^{(u)}\bigr)$$
3. **Bit-Exact Lossless Pretrained Conversion (`src/cst_attention/pretrained_cst.py`):** Verified `<1e-4` (`fp32`) logit parity on HuggingFace `GPT-2` (124M) and `max_abs_diff = 0.0` (`bf16`) on `Qwen/Qwen2.5-1.5B` (1.54B, 28L, 12Q/2KV GQA, RoPE, RMSNorm, SwiGLU).

---

## Summary of Audited 3-Seed Results (NVIDIA RTX 4090)

### 1. Continual Compositional Attention (`Suite E`, 16 Tasks, Zero Replay)
![Suite E 16-Task Scaling](results/fig1_suite_e_scaling.png)

| Method | 16-Task Acc (3 seeds) | Forgetting | Active Params | Core (Heads / Slices) | Med `ep90` (% solved) | Latency ($T_1 \to T_{15}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `LoRA-Frozen-r16` | 82.43% ± 2.26% | 0.00% | 2,005k | fixed 4L | 52.0 (73%) | — |
| `Independent-16x` | 92.75% ± 1.20% | 0.00% | 8,483k | 16 × 4L | 34.0 (90%) | — |
| `CST-SharedDepth-Top6` | 55.53% ± 24.63% | 0.00% | 1,076k | 28.7 / 19.3 | 26.0 (46%) | 1.50 → 1.51 ms |
| **`CST-FusedEdge-Top6`** | **98.64% ± 0.98%** | **0.00%** | **867k** *(9.8× smaller)* | **15.7 / 12.0** *(459k Core)* | **22.0 (98%)** | **1.77 → 1.73 ms** |

### 2. Real-World Continual Vision (`Split-CIFAR-100 ViT`, 10 Tasks × 10 Classes, From Scratch, Zero Replay)
![Split-CIFAR-100 ViT](results/fig2_vit_cifar100.png)

| Method | TIL Avg Acc (10w) | Forgetting | Task-Agnostic CIL (100w) | Active Params | Core (H / S) | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Standard-ViT-Seq` | 25.56% ± 0.54% | 53.89% | 8.50% ± 0.30% | 1.82M | 6L (36/36) | 64.5s |
| `EWC-ViT` | 29.85% ± 0.64% | 49.26% | 8.80% ± 0.19% | 1.82M | 6L (36/36) | 105.6s |
| `LoRA-Frozen-ViT-r2` | 68.71% ± 0.60% | 0.00% | 23.32% ± 0.12% | 2.07M | 6L (36/36) | 64.0s |
| `LoRA-Frozen-ViT-r4` | 69.41% ± 0.63% | 0.00% | 23.32% ± 0.09% | 2.32M | 6L (36/36) | 63.8s |
| `LoRA-Frozen-ViT-r8` | 69.66% ± 0.58% | 0.00% | 23.33% ± 0.14% | 2.82M | 6L (36/36) | 73.2s |
| `Independent-10x-ViT` | 72.12% ± 0.34% | 0.00% | 25.35% ± 0.33% | 18.24M | 10 × 6L | 67.1s |
| **`CST-ViT-Fused-r4-WarmupSparse`** | **69.92% ± 0.88%** | **0.00%** | **24.25% ± 0.15%** | **1.98M** *(9.2× smaller)* | **18.0 / 18.0** | 226.9s |
| **`CST-ViT-Shared-r8-WarmupSparse`** | **69.38% ± 0.12%** | **0.00%** | **23.39% ± 0.42%** | **1.31M** *(28% < 1 ViT!)* | **18.0 / 18.0** | 176.7s |

### 3. Post-Hoc Core Folding on Pretrained `GPT-2` (124M) & `Qwen2.5-1.5B` (WikiText-2)
![GPT-2 Post-Hoc Core Folding](results/fig3_gpt2_core_folding.png)

| Model & Regime | Method | Body Params | Trainable | WikiText-2 Test PPL (↓) |
| :--- | :--- | :---: | :---: | :---: |
| `GPT-2` (Ref) | *Uncompressed 12L Zero-Shot* | 85.06M | 0 | 43.69 |
| `GPT-2` 50% Joint | `WidthPrune-50%-12L` / `LayerDrop-ShortGPT-6L` | 42.56M / 42.53M | 42.5M | 58.01 / 54.00 |
| `GPT-2` 50% Joint | `LayerDrop-Matched6L` *(exact same 6L)* | 42.53M | 42.53M | 42.55 ± 0.04 |
| `GPT-2` 50% Joint | **`CoreFold-ProtEnds-Paired-Match`** | **42.56M** | 42.56M | **39.34 ± 0.02** |
| `GPT-2` 50% Frozen | `Frozen-CoreFold-NoPin` *(0 Core updates)* | 42.56M | 0.06M | 54.42 ± 0.06 |
| `GPT-2` 50% Frozen | **`Frozen-CoreFold-Paired-r16`** *(0 Core updates!)* | 43.74M | **1.24M** | **40.80 ± 0.09** *(beats Full FT of 6L!)* |
| `GPT-2` 75% Joint | `WidthPrune-75%` / `LayerDrop-3L` / `CoreFold-NoPin` | 21.31M | 21.3M | 149.03 / 97.54 / 91.51 |
| `GPT-2` 75% Joint | **`CoreFold-3to12-Paired-Match`** *(3 Core layers)* | **21.31M** | 21.31M | **82.85 ± 1.57** |
| `Qwen2.5-1.5B` (Ref) | *Uncompressed 28L Zero-Shot* | 1,310.4M | 0 | 15.12 |
| `Qwen2.5-1.5B` 50% Frozen | `Frozen-CoreFold-14to28-NoPin` | 655.3M | 0.09M | 93.14 ± 0.19 |
| `Qwen2.5-1.5B` 50% Frozen | `Frozen-LayerDrop-Matched14L-LoRA` *(7 matrices, r=19)* | 666.2M | 11.01M | 32.07 ± 0.03 |
| `Qwen2.5-1.5B` 50% Frozen | `Frozen-CoreFold-14to28-DecoupledQKV-r21` | 666.1M | 10.93M | 31.78 ± 0.05 |
| `Qwen2.5-1.5B` 50% Frozen | **`Frozen-CoreFold-14to28-Paired-r32`** *(residual pipes only)* | 666.3M | 11.10M | **31.27 ± 0.20** |
| `Qwen2.5-1.5B` 64% Frozen | `Frozen-CoreFold-10to28-NoPin` / `Matched10L-LoRA` / `DecoupledQKV` | 468–479M | 0.09–11.16M | 182.30 / 41.90 / 41.95 |
| `Qwen2.5-1.5B` 64% Frozen | **`Frozen-CoreFold-10to28-Paired-r32`** *(10 Core layers)* | 479.1M | **11.10M** | **41.03 ± 0.17** |

### 4. Zero-Core-Weight Depth Extension on Frozen `DistilGPT-2` ($6\text{L} \to 12\text{L} / 18\text{L}$)
![DistilGPT-2 Zero-Core-Weight Depth Extension](results/fig4_distilgpt2_depth_ext.png)
![Qwen2.5-1.5B Core Folding & NL Multi-Hop QA](results/fig5_qwen15b_and_nl_multihop.png)

| Method (`DistilGPT-2` 6L Frozen Core) | Depth $L'$ | Trainable | $S_5$ Overall | $S_5$ Steps 9–16 | $S_5$ Steps 17–24 | NL QA $K=4$ | NL QA $K=8$ | NL QA $K=12$ | Base WT2 PPL ($\mathcal{T}_0$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CST-DepthExt-12L-RandomCore` *(Control)* | 12 | 2.40M | 35.5% ± 1.7% | 24.1% | 20.3% | 25.6% | 20.3% | 20.8% | n/a |
| `CST-DepthExt-12L-NoPin` | 12 | 0.04M | 42.1% ± 0.4% | 34.8% | 20.5% | — | — | — | 66.56 |
| `DistilGPT2-LoRA-r32-6L` | 6 | 2.38M | 52.7% ± 0.4% | 65.1% | 24.9% | 72.1% | 27.5% | 20.9% | 66.55 |
| `DistilGPT2-FullFT-6L` | 6 | 42.53M | 55.2% ± 0.2% | 71.4% | 28.2% | 76.1% | 30.3% | 22.3% | 46.9k–33.8M *(collapsed)* |
| `CST-DepthExt-12L-Paired-r32` *(fair lr=5e-4)* | 12 | 2.40M | 61.9% ± 1.1% | 86.0% | 39.5% | — | — | — | 66.56 |
| `CST-DepthExt-12L-LoRA-r16` | 12 | 2.40M | 63.6% ± 1.9% | 88.4% | 43.5% | 97.9% | 59.9% | 31.8% | 66.56 |
| **`CST-DepthExt-12L-DecoupledPipes-r21`** *(0 LoRA!)* | **12** | **2.36M** | **66.4% ± 0.8%** | **90.2%** | **50.1%** | 89.7% | 53.4% | 33.4% | **66.56** *(exact)* |
| `CST-DepthExt-18L-LoRA-r10` | 18 | 2.27M | 70.5% ± 2.1% | 95.2% | 59.1% | **98.9%** | 63.5% | 32.6% | 66.56 |
| **`CST-DepthExt-18L-DecoupledPipes-r14`** *(0 LoRA!)* | **18** | 2.38M | **70.6% ± 4.5%** | **93.6%** | **59.9%** | 98.4% | **66.0%** | **37.0%** | **66.56** *(exact)* |

### 5. Mechanistic Anatomy of Calling-Convention Pipes & Loop Topology
![Mechanistic Anatomy of Calling-Convention Pipes](results/fig6_mechanism_anatomy.png)
* **2×2 $Q$-$K$-$V$ Congruence Crossover:** Coupled `Paired` pipes win in-distribution Core Folding (`Qwen2.5`: `31.27` vs `31.78` Decoupled / `32.07` LoRA) by allocating budget into $1.5\times$ higher rank; **Decoupled $(P_Q, P_K, P_V)$ calling pipes** win out-of-distribution Depth Extension (`DistilGPT-2` 12L: `66.4%` vs `61.9%` Paired / `63.6%` LoRA; 3k-step ablation: `57.7%` vs `54.8%` Paired / `51.7%` LoRA across all 3 seeds).
* **Falsifying naive $\ell_2$ rotation:** Adjacent frozen layers already share `0.95–0.97` cosine (`0.94–0.995` CKA) on `GPT-2`, closed-form $\ell_2$ pipes fail zero-backprop (`249–428` PPL vs `40.80` trained), and **6/6 trained folded GPT-2 layers steer *away* from $H_{c(l)}$ in cosine** while flipping `2.9%–4.3%` of frozen GELU neuron gates (`r_eff = 13.9–14.9/16`, skew fraction `0.71 ≈ 1/√2`).
* **Documented Negative Results & Trade-Offs:** Closed-form $\ell_2$ zero-backprop alignment, depth-wise Attention Residuals (`AttnRes`: `+0.9%` noisy gain at `2.2×` runtime), non-alternating single-sublayer extra loops (`AttnOnly` / `FFNOnly`), step-0 unaligned routing, mid-training hard rank/edge pruning, proximal-$\ell_1$ rank shrinkage, step-1 Straight-Through Top-$k$ (`ST_Top4`), and naive endpoint-unprotected looping all underperformed.

---

## Repository Structure

```text
.
├── src/cst_attention/
│   ├── scalable_cst.py        # Atomic CST backbone, algebraic post-LN P_in fusion, Top-k locking
│   ├── pretrained_cst.py      # Exact lossless GPT-2 -> CST converter & LoRA wrapper
│   ├── benchmarks.py          # Suites A–E dynamic content-addressed attention benchmarks
│   ├── baselines.py           # Standard, Looped, SoftMoE, Adapter, OnlineEWC baselines
│   ├── core_blocks.py         # CoreAttentionBlock, CoreFFNBlock, InhibitoryBandwidthEdge
│   ├── continuous_cst.py      # Continuous-bandwidth / proximal-L1 probe module
│   ├── cst_model.py           # Initial block-level DA-CST model
│   └── dream.py               # Offline structural probe operators
├── experiments/
│   ├── prepare_data.py        # One-command CIFAR-100 & WikiText-2 (GPT-2 / Qwen2.5) dataset setup
│   ├── run_suite_e_scaling.py # 16-task dynamic-attention scaling (Table 1 / Fig 1)
│   ├── run_vit_cifar100.py    # Split-CIFAR-100 continual ViT (Table 2 / Fig 2)
│   ├── run_vit_closure_controls.py  # LoRA-r2/r4 + 2-stage warmup-prune sparse training
│   ├── run_gpt2_folding_rigorous.py # GPT-2 50% & 75% Core Folding on WikiText-2 (Table 3 / Fig 3)
│   ├── run_qwen15b_core_folding.py  # Qwen2.5-1.5B GQA/SwiGLU Core Folding (Table 4 / Fig 5)
│   ├── run_distilgpt2_depth_ext.py  # DistilGPT-2 6L->12L/18L S5 depth extension (Table 5 / Fig 4)
│   ├── run_nl_multihop_depth_ext.py # Natural-language zero-CoT multi-hop QA (Table 6 / Fig 5)
│   ├── run_pipe_mechanism_audit.py    # Subspace geometry & trained GELU-steering audit (Fig 6A-B)
│   ├── run_depth_mechanism_ablation.py # 3-seed Q-K-V coupling & topology ablations (Table 7 / Fig 6C)
│   ├── probe_mechanisms.py    # Isolated first-principles mechanism probes (Suite D)
│   └── make_*_figure*.py      # Publication figure generators (fig1–fig6)
├── tests/                     # 13 unit tests (exact conversion, float64 paired & decoupled-QKV fusion, zero forgetting)
├── results/                   # Audited 3-seed JSON logs and Figures 1–6
├── paper/
│   ├── arxiv/                 # Self-contained arXiv LaTeX source (main.tex, references.bib, figures/)
│   └── cst_preprint.md        # Markdown preprint edition
├── CITATION.cff               # GitHub / Zenodo citation metadata
├── .zenodo.json               # Zenodo archival metadata
└── LICENSE                    # Apache-2.0
```

---

## Quick Start & Reproduction

```bash
# 1. Install dependencies (using uv)
uv sync --reinstall-package cst-attention

# 2. Run all 12 unit tests (exact conversion, algebraic fusion, bit-exact zero forgetting)
uv run pytest -v tests/

# 3. Prepare local dataset caches (CIFAR-100 & WikiText-2 for GPT-2 / Qwen2.5)
uv run python experiments/prepare_data.py --all

# 4. Reproduce all 3-seed benchmarks
PYTHONPATH=. uv run python experiments/run_suite_e_scaling.py --seeds 0 1 2 --epochs 85 --out results/suite_e_16tasks_3seeds.json
PYTHONPATH=. uv run python experiments/run_vit_cifar100.py --seeds 0 1 2 --epochs 40 --out results/vit_cifar100_3seeds.json
PYTHONPATH=experiments uv run python experiments/run_vit_closure_controls.py --seeds 0 1 2 --out results/vit_closure_controls_3seeds.json
PYTHONPATH=experiments uv run python experiments/run_gpt2_folding_rigorous.py --seeds 0 1 2 --steps 600 --out results/gpt2_folding_rigorous_3seeds.json
uv run python experiments/run_qwen15b_core_folding.py --seeds 0 1 2 --steps 400 --out results/qwen15b_core_folding_3seeds.json
PYTHONPATH=experiments uv run python experiments/run_distilgpt2_depth_ext.py --seeds 0 1 2 --steps 6000 --out results/distilgpt2_depth_ext_6k_3seeds.json
PYTHONPATH=experiments uv run python experiments/run_nl_multihop_depth_ext.py --seeds 0 1 2 --steps 4500 --k-max 20 --out results/nl_multihop_qa_3seeds.json

# 5. Regenerate all 5 publication figures
uv run python experiments/make_final_figures.py
uv run python experiments/make_pretrained_figures.py
uv run python experiments/make_scaleup_figure.py
```

---

## Citation

```bibtex
@misc{tian2026cst,
  title  = {Cored Stored Topology: Decoupling Atomic Transformer Primitives from Mutable Cross-Depth Execution Graphs},
  author = {Tian, Mingzhi},
  year   = {2026},
  url    = {https://github.com/NewbieAI/cored-stored-topology}
}
```

## License

Released under the [Apache License 2.0](LICENSE) as open public prior art.
