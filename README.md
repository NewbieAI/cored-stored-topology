# Cored Stored Topology (CST)

**Decoupling Atomic Transformer Primitives from Mutable Cross-Depth Execution Graphs**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24813478.svg)](https://doi.org/10.5281/zenodo.24813478)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.10+-ee4c2c.svg)](https://pytorch.org/)

Official implementation, preprint ([`paper/arxiv/main.tex`](paper/arxiv/main.tex), [`paper/cst_preprint.md`](paper/cst_preprint.md)), unit tests, and complete 3-seed experimental logs for **Cored Stored Topology (CST)** — an architectural framework that decouples a compact, depth-agnostic **Core** of reusable attention and feed-forward primitives from lightweight, mutable **Stored Topologies** equipped with algebraically fused **calling-convention pipes** ($P_{\text{in}} = I + U V^\top$, optionally paired with $P_{\text{out}}$ or decoupled across $Q,K,V$).

Every existing pretrained Pre-LN Transformer—including modern GQA + RoPE + RMSNorm + SwiGLU LLMs (`Qwen2.5-1.5B`)—admits an exact algebraic identity CST representation ($\mathcal{T}_0$) with zero retraining, enabling measurable storage–compute–accuracy trade-offs across:
1. **Zero-forgetting continual learning** (atomic heads/FFN slices) on multi-hop attention (`Suite E`) and continual vision (`Split-CIFAR-100 ViT`),
2. **Post-hoc Cross-Depth Core Folding** (whole-block Core) on pretrained LLMs (`GPT-2` 50% frozen / 50%–75% joint; `Qwen2.5-1.5B` 50%–64% frozen, cutting total VRAM by 41.5%), and
3. **Zero-Core-Weight Latent Depth Extension** (whole-block Core, $6\text{L} \to 12\text{L}/18\text{L}$) on frozen `DistilGPT-2` with consistent equal-step gains on multi-hop state tracking and bit-exact preservation of the frozen base execution path $\mathcal{T}_0$.

---

## Core Mechanism

1. **Depth-Agnostic Core ($\mathcal{C}_A, \mathcal{C}_F$):** Flat pools of reusable attention heads and FFN slices (atomic granularity in from-scratch continual learning) or whole decoder blocks (pretrained LLMs) shared across depths and tasks. Consolidated Core units are frozen bit-exactly (`0.00%` task-known forgetting, zero replay).
2. **Exact Real-Arithmetic Post-LN Pipe Fusion:** Per-edge input/output and decoupled $(P_Q, P_K, P_V)$ pipes fuse algebraically with frozen Core projections without materializing `[B, k, T, d]` activation copies (verified to `<1e-11` relative error in `float64`):
   $$\bigl(h + (h V_{l,u}) U_{l,u}^\top\bigr) W^{(u)} = h W^{(u)} + (h V_{l,u})\bigl(U_{l,u}^\top W^{(u)}\bigr)$$
3. **Lossless Pretrained Conversion (`src/cst_attention/pretrained_cst.py`):** Exact identity over $\mathbb{R}$, verified numerically to `max_abs_diff < 1e-4` (`fp32`) on HuggingFace `GPT-2` (124M) and `max_abs_diff = 0.0` on tested inputs (`bf16`) on `Qwen/Qwen2.5-1.5B` (1.54B, 28L, 12Q/2KV GQA, RoPE, RMSNorm, SwiGLU).

---

## Summary of Audited 3-Seed Results (NVIDIA RTX 4090; `±` = SD across 3 seeds)

### 1. Continual Compositional Attention (`Suite E`, 16 Tasks, Atomic Core, Zero Replay)
![Suite E 16-Task Scaling](results/fig1_suite_e_scaling.png)

| Method | 16-Task Acc (3 seeds) | Task-Known Forget | Total Params | Core (H / S) | Med / Cens85 `ep90` (% solved) | Active Lat ($T_1 \to T_{15}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `LoRA-Frozen-r16` | 82.43% ± 2.26% | 0.00% | 2,005k | fixed 4L | 52.0 / 58.8 (73%) | — |
| `Independent-16x` | 92.75% ± 1.20% | 0.00% | 8,483k | 16 × 4L | 34.0 / 35.0 (90%) | — |
| `CST-SharedDepth-Top6` | 55.53% ± 24.6% | 0.00% | 1,076k | 28.7 / 19.3 | 26.0 / 61.6 (46%) | 1.50 → 1.51 ms |
| **`CST-FusedEdge-Top6`** | **98.64% ± 0.98%** | **0.00%** | **867k** *(9.8× smaller)* | **15.7 / 12.0** *(459k Core)* | **22.0 / 31.9 (98%)** | **1.77 → 1.73 ms** |

### 2. Continual Vision (`Split-CIFAR-100 ViT`, 10 Tasks × 10 Classes, Atomic Core, From Scratch, Zero Replay)
![Split-CIFAR-100 ViT](results/fig2_vit_cifar100.png)

Task-agnostic 100-way CIL evaluates all $M=10$ task topologies via `max-logit` routing ($\mathcal{O}(M)$ selection cost):

| Method | TIL Avg Acc (10w) | Task-Known Forget | Task-Agnostic CIL (100w, `max-logit`) | Total Params | Core (H / S) | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Standard-ViT-Seq` | 25.56% ± 0.54% | 53.89% | 8.50% ± 0.30% | 1.82M | 6L (36/36) | 64.5s |
| `EWC-ViT` | 29.85% ± 0.64% | 49.26% | 8.80% ± 0.19% | 1.82M | 6L (36/36) | 105.6s |
| `LoRA-Frozen-ViT-r2` | 68.71% ± 0.60% | 0.00% | 23.32% ± 0.12% | 2.07M | 6L (36/36) | 64.0s |
| `LoRA-Frozen-ViT-r4` | 69.41% ± 0.63% | 0.00% | 23.32% ± 0.09% | 2.32M | 6L (36/36) | 63.8s |
| `LoRA-Frozen-ViT-r8` | 69.66% ± 0.58% | 0.00% | 23.33% ± 0.14% | 2.82M | 6L (36/36) | 73.2s |
| `Independent-10x-ViT` | 72.12% ± 0.34% | 0.00% | 25.35% ± 0.33% | 18.24M | 10 × 6L | 67.1s |
| **`CST-ViT-Fused-r4-WarmupSparse`** | **69.92% ± 0.88%** | **0.00%** | **24.25% ± 0.15%** *(+0.92±0.05 pp vs LoRA-r8)* | **1.98M** | **18.0 / 18.0** | 226.9s |
| **`CST-ViT-Shared-r8-WarmupSparse`** | **69.38% ± 0.12%** | **0.00%** | **23.39% ± 0.42%** | **1.31M** *(28% < 1 ViT)* | **18.0 / 18.0** | 176.7s |

### 3. Post-Hoc Core Folding on Pretrained `GPT-2` (124M) & `Qwen2.5-1.5B` (Whole-Block Core, WikiText-2)
![GPT-2 Post-Hoc Core Folding](results/fig3_gpt2_core_folding.png)

| Model & Regime | Method | Body Params | Trainable | Test PPL (↓) | Prefill / Train |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `GPT-2` (Ref, unadapted) | *Uncompressed 12L Zero-Shot* | 85.06M | 0 | 43.69 | 15.3 ms |
| `GPT-2` 50% Joint | `LayerDrop-Matched6L` / **`CoreFold-ProtEnds-Paired`** | 42.53M / 42.56M | 42.5M | 42.55 / **39.34 ± 0.02** | 10.7 / 18.3 ms |
| `GPT-2` 50% Frozen | `Frozen-CoreFold-NoPin` / **`Paired-r16`** *(0 Core updates)* | 42.56M / 43.74M | 0.06M / **1.24M** | 54.42 / **40.80 ± 0.09** | 18.1 / 20.0 ms |
| `GPT-2` 75% Joint | `WidthPrune` / `LayerDrop-3L` / **`CoreFold-3to12-Paired`** | 21.31M | 21.3M | 149.03 / 97.54 / **82.85 ± 1.57** | 8.7 / 7.1 / 19.4 ms |
| `Qwen2.5-1.5B` (Ref) | *Zero-Shot 28L* / *Adapted `Uncompressed-28L-LoRA-r9`* | 1,310M / 1,321M | 0 / 10.47M | 15.12 / **10.65 ± 0.01** | — / 73.1 ms (151s) |
| `Qwen2.5-1.5B` 50% Cross-Topo | `NoPin` / `Matched14L-LoRA` / `Decoupled` / `Paired-r32` | 655–666M | 0.09–11.10M | 93.14 / 32.07 / 31.78 / **31.27** | 58.7 / 41.7 / 64.7 / 60.9 ms |
| `Qwen2.5-1.5B` 64% Cross-Topo | `NoPin` / `Matched10L-LoRA` / `Decoupled` / `Paired-r32` | 468–479M | 0.09–11.16M | 182.30 / 41.90 / 41.95 / **41.03** | 58.5 / 32.0 / 65.1 / 63.2 ms |
| `Qwen2.5-1.5B` 50% Same-Topo (28D) | **`SameTopo-PerDepthLoRA-r9`** *(val-tuned lr=2e-3)* | 665.6M | 10.47M | **30.59 ± 0.04** | 74.2 ms (153.2s) |
| `Qwen2.5-1.5B` 50% Same-Topo (28D) | `SameTopo-Paired-r32` *(val-tuned lr=2e-3)* | 666.3M | 11.10M | 30.82 ± 0.06 | **63.9 ms (128.7s)** |
| `Qwen2.5-1.5B` 50% Same-Topo (28D) | `SameTopo-DecoupledQKV-r21` / `r32` *(equal-rank)* | 666.1M / 671.8M | 10.93M / 16.60M | 31.76 / 31.89 | 63.6 / 63.3 ms |

* **Cached batch-1 decode (`Qwen2.5-1.5B`, `bf16`, prompt=128, gen=128, incl. 233.4M tied embeddings):** `CoreFold-14to28-Paired-r32` cuts peak VRAM by **41.5%** (`2,964 → 1,736 MB`), retains a full 28-depth KV cache (`7.00 MB` vs. `3.50 MB` for 14L), and runs at `104.1 tok/s` in eager PyTorch (vs. `137.3 tok/s` uncompressed / `241.0 tok/s` 14L LayerDrop).

### 4. Zero-Core-Weight Depth Extension on Frozen `DistilGPT-2` (Whole-Block Core, $6\text{L} \to 12\text{L} / 18\text{L}$)
![DistilGPT-2 Zero-Core-Weight Depth Extension](results/fig4_distilgpt2_depth_ext.png)
![Qwen2.5-1.5B Core Folding & NL Multi-Hop QA](results/fig5_qwen15b_and_nl_multihop.png)

* **32-step $S_5$ Shell Game (`dropout=0.0` controls):** At equal steps (`6k`), expanding depth `6L → 12L → 18L` improves accuracy from `57.7%–59.8%` (`6L LoRA/FullFT/CST`) to `66.4%` (`12L-DecoupledPipes`) and `70.6%` (`18L-DecoupledPipes`, tied with `18L-LoRA` at `70.5%`), outperforming corrected random-Core controls (`RandomCore-ProperLN-12L`: `56.7%`; `ScaleMatched`: `52.1%`). At `3×` longer training (`18k` steps), 6L baselines reach `72.2%` (`LoRA`, `196s`) and `77.6%` (`FullFT`, `270s`), establishing depth extension as an **equal-step / sample-efficiency gain** rather than proof of an absolute 6-layer ceiling.
* **Template-Structured English Entity-State Tracking (`dropout=0.0` controls, 4.5k steps):** 18L depth extension improves matched-dropout 6L `LoRA` at $K=8$ (`62.6%–65.9%` vs. `51.7%`; unrestricted 50k-vocab `24.2%–27.6%` vs. `13.4%`) and transfers zero-shot to unseen names (`62.3%` for `18L-LoRA` vs. `40.2%` for `6L` at $K=4$), paraphrases (`63.4%` for `18L-Pipes` vs. `48.2%` at $K=8$), and distractors (`59.9%` vs. `48.5%`), while all models sit near `20%` chance for $K \ge 16$ and out-of-range $K=24$, and corrected random Cores collapse on $K=8$, unseen names, and unrestricted 50k-vocab (`≤0.2%`). Base-path WT2 stays bit-exact (`66.56` via $\mathcal{T}_0$); adapted-path WT2 degrades to `299–470` (vs. `1,863` for 6L `LoRA`).

### 5. Mechanistic Anatomy of Calling-Convention Pipes & Loop Topology
![Mechanistic Anatomy of Calling-Convention Pipes](results/fig6_mechanism_anatomy.png)

* **Refuting naive $\ell_2$ rotation with controls:** Adjacent frozen layers already share `0.95–0.97` cosine (`0.94–0.995` CKA) on `GPT-2`, closed-form $\ell_2$ pipes fail zero-backprop (`249–428` PPL vs. `40.80` trained), and **6/6 trained folded GPT-2 layers move *away* from $H_{c(l)}$ in cosine** with `2.9%–4.3%` GELU pre-activation sign-crossing. Direct principal-angle analysis shows trained read/write angles (`0.120–0.124`, skew `~0.71`) match generic random rank-16 subspaces in $\mathbb{R}^{768}$ (`0.1218 ± 0.0059`, skew `0.7066`). Replacing trained pipes with singular-value-matched random perturbations yields similar sign-crossing (`3.00%`) yet collapses perplexity to **`184.6 ± 29.9` PPL**, whereas the top-4 SVD directions of trained pipes capture **85%** of total PPL recovery (`93.9 → 49.7 → 42.1`).
* **3-seed 12L $S_5$ ablations (3k steps):** `Decoupled-QKV-Pipes` (`57.7%`) > `Paired-Residual` (`54.8%`) > `PerDepth-LoRA` (`51.7%`); interleaved Attn+FFN outperforms single-sublayer extra loops (`AttnOnly`: `50.6%`; `FFNOnly`: `48.0%`); cyclic (`51.7%`) ≈ stutter (`51.2%`); and the tested `AttnRes` variant adds `+0.9 pp` at `2.2×` runtime.

---

## Repository Structure

```text
.
├── src/cst_attention/
│   ├── scalable_cst.py        # Atomic CST backbone, algebraic post-LN P_in fusion, Top-k locking
│   ├── pretrained_cst.py      # Lossless GPT-2 -> CST converter, coupled & decoupled QKV pipes, LoRA wrapper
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
│   ├── run_vit_closure_controls.py         # LoRA-r2/r4 + 2-stage warmup-prune sparse training
│   ├── run_gpt2_folding_rigorous.py        # GPT-2 50% & 75% Core Folding on WikiText-2 (Table 3 / Fig 3)
│   ├── run_qwen15b_core_folding.py         # Qwen2.5-1.5B GQA/SwiGLU cross-topology Core Folding (Table 4)
│   ├── run_qwen15b_same_topology_control.py # Qwen2.5 same-topology 14->28 isolation & cached decode (Tables 4–5)
│   ├── run_distilgpt2_depth_ext.py         # DistilGPT-2 6L->12L/18L S5 depth extension (Table 6 / Fig 4)
│   ├── run_nl_multihop_depth_ext.py        # English entity-state tracking sweep (Table 7 / Fig 5)
│   ├── run_depth_ext_reviewer_controls.py  # Matched-dropout, 18k equal-compute, OOD NL & random-Core controls (Tables 6, 8)
│   ├── run_pipe_mechanism_audit.py         # Subspace geometry & closed-form L2 audit (Fig 6A–B)
│   ├── run_pipe_steering_controls.py       # Principal angles, SV-matched random control & SVD truncation (Fig 6B)
│   ├── run_depth_mechanism_ablation.py     # 3-seed Q-K-V coupling & topology ablations (Table 9 / Fig 6C)
│   ├── probe_mechanisms.py    # Isolated first-principles mechanism probes (Suite D)
│   └── make_*_figure*.py      # Publication figure generators (fig1–fig6)
├── tests/                     # 13 unit tests (conversion parity, float64 paired & decoupled-QKV fusion, zero forgetting)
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

# 2. Run all 13 unit tests (conversion parity, algebraic fusion, bit-exact zero forgetting)
uv run pytest -v tests/

# 3. Prepare local dataset caches (CIFAR-100 & WikiText-2 for GPT-2 / Qwen2.5)
uv run python experiments/prepare_data.py --all

# 4. Reproduce all 3-seed benchmarks and reviewer controls
PYTHONPATH=. uv run python experiments/run_suite_e_scaling.py --seeds 0 1 2 --epochs 85 --out results/suite_e_16tasks_3seeds.json
PYTHONPATH=. uv run python experiments/run_vit_cifar100.py --seeds 0 1 2 --epochs 40 --out results/vit_cifar100_3seeds.json
PYTHONPATH=experiments uv run python experiments/run_vit_closure_controls.py --seeds 0 1 2 --out results/vit_closure_controls_3seeds.json
PYTHONPATH=experiments uv run python experiments/run_gpt2_folding_rigorous.py --seeds 0 1 2 --steps 600 --out results/gpt2_folding_rigorous_3seeds.json
uv run python experiments/run_qwen15b_core_folding.py --seeds 0 1 2 --steps 400 --out results/qwen15b_core_folding_3seeds.json
uv run python experiments/run_qwen15b_same_topology_control.py --seeds 0 1 2 --steps 400 --out results/qwen15b_same_topology_control_3seeds.json
PYTHONPATH=experiments uv run python experiments/run_distilgpt2_depth_ext.py --seeds 0 1 2 --steps 6000 --out results/distilgpt2_depth_ext_6k_3seeds.json
PYTHONPATH=experiments uv run python experiments/run_nl_multihop_depth_ext.py --seeds 0 1 2 --steps 4500 --k-max 20 --out results/nl_multihop_qa_3seeds.json
PYTHONPATH=experiments uv run python experiments/run_depth_ext_reviewer_controls.py --seeds 0 1 2 --out results/depth_ext_reviewer_controls_3seeds.json
PYTHONPATH=experiments uv run python experiments/run_pipe_mechanism_audit.py --out results/pipe_mechanism_audit.json
PYTHONPATH=experiments uv run python experiments/run_pipe_steering_controls.py --out results/pipe_steering_controls.json
PYTHONPATH=experiments uv run python experiments/run_depth_mechanism_ablation.py --seeds 0 1 2 --steps 3000 --out results/depth_mechanism_ablation_3seeds.json

# 5. Regenerate all 6 publication figures
uv run python experiments/make_final_figures.py
uv run python experiments/make_pretrained_figures.py
uv run python experiments/make_scaleup_figure.py
uv run python experiments/make_mechanism_figure.py
```

---

## Citation

```bibtex
@misc{tian2026cst,
  title  = {Cored Stored Topology: Decoupling Atomic Transformer Primitives from Mutable Cross-Depth Execution Graphs},
  author = {Tian, Mingzhi},
  year   = {2026},
  doi    = {10.5281/zenodo.24813478},
  url    = {https://github.com/NewbieAI/cored-stored-topology}
}
```

## License

Released under the [Apache License 2.0](LICENSE) as open public prior art.
