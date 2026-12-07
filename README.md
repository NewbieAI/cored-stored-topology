# Cored Stored Topology (CST)

**Decoupling Atomic Transformer Primitives from Mutable Cross-Depth Execution Graphs**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24813478.svg)](https://doi.org/10.5281/zenodo.24813478)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.10+-ee4c2c.svg)](https://pytorch.org/)

Official implementation, preprint ([`paper/arxiv/main.tex`](paper/arxiv/main.tex), [`paper/cst_preprint.md`](paper/cst_preprint.md)), unit tests, and complete 3-seed experimental logs for **Cored Stored Topology (CST)** by **Mingzhi Tian** and **Ying Wang**.

Standard fine-tuning and parameter-efficient adapter recipes (e.g., LoRA) inherit the pretrained execution schedule: weight freezing determines which parameters may change, whereas the execution schedule determines where stored weights run. **CST** makes the cross-depth execution schedule independently specifiable and attaches a lightweight learned interface—such as algebraically fused **calling-convention pipes** ($P_{\text{in}} = I + U V^\top$, optionally paired with $P_{\text{out}}$ or decoupled across $Q,K,V$) or per-depth LoRA—to each invocation of a stored Core body.

Every existing pretrained Pre-LN Transformer—including GQA + RoPE + RMSNorm + SwiGLU LLMs (`Qwen2.5-1.5B`)—admits an exact algebraic identity CST representation ($\mathcal{T}_0$) with zero retraining, enabling explicit storage–compute–accuracy trade-offs across:
1. **Learned atomic continual reuse** (`Suite E` 16-task dynamic attention; `Split-CIFAR-100` ViT scope test),
2. **Post-hoc whole-block Core Folding** on pretrained LLMs (`GPT-2`, `Qwen2.5-1.5B` with same-schedule LoRA isolation and `-41.5%` peak VRAM),
3. **Zero-Core-Weight latent depth extension** (`DistilGPT-2` $6\text{L} \to 12\text{L}/18\text{L}$, equal-update vs. matched nominal layer-step controls), and
4. **Operational "cached read vs. live call" tests** (`GPT-2` FFN detector reuse vs. Python AST FFN promotion and `DAQUAR` late visual queries).

---

## Core Mechanism

1. **Depth-Agnostic Core ($\mathcal{C}_A, \mathcal{C}_F$) & Independent Stored Topologies ($\mathcal{T}_m$):** Decouples stored primitives (atomic heads/FFN slices in from-scratch continual learning; whole decoder blocks in pretrained LLMs) from the execution schedule $L'$ and per-invocation interface. Consolidated Core units are frozen bit-exactly (`0.00%` task-known forgetting, zero replay).
2. **Exact Real-Arithmetic Post-LN Pipe Fusion:** Per-edge input/output and decoupled $(P_Q, P_K, P_V)$ pipes fuse algebraically with frozen Core projections without materializing `[B, k, T, d]` tensors (verified to `<1e-11` relative error in `float64`):
   $$\bigl(h + (h V_{l,u}) U_{l,u}^\top\bigr) W^{(u)} = h W^{(u)} + (h V_{l,u})\bigl(U_{l,u}^\top W^{(u)}\bigr)$$
3. **Pretrained Conversion (`src/cst_attention/pretrained_cst.py`):** Exact identity over $\mathbb{R}$, verified numerically to `max_abs_diff < 1e-4` (`fp32`) on HuggingFace `GPT-2` (124M) and `max_abs_diff = 0.0` on tested prompts (`bf16`) on `Qwen/Qwen2.5-1.5B` (1.54B, 28L, 12Q/2KV GQA, RoPE, RMSNorm, SwiGLU).

---

## Summary of Audited Results (NVIDIA RTX 4090; `±` = SD across 3 seeds)

### 1. Anchor 1 — Learned Atomic Continual Reuse (`Suite E`, 16 Tasks, Fixed Order, Zero Replay)
![Suite E 16-Task Scaling](results/fig1_suite_e_scaling.png)

| Method | 16-Task Acc (3 seeds) | Task-Known Forget | Total Params (vs. Indep.) | Core (H / S) | Cens85 Med / Mean `ep90` (Solved) | Active Lat ($T_1 \to T_{15}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `LoRA-Frozen-r16` | 82.43% ± 2.26% | 0.00% | 2,005k (4.2×) | fixed 4L | 64.0 / 58.8 (35/48 = 73%) | — |
| `Independent-16x` | 92.75% ± 1.20% | 0.00% | 8,483k (1.0×) | 16 × 4L | 34.0 / 35.0 (43/48 = 90%) | — |
| `CST-SharedDepth-Top6` | 55.53% ± 24.6% | 0.00% | 1,076k (7.9×) | 28.7 / 19.3 | 85.0 / 61.6 (22/48 = 46%) | 1.50 → 1.51 ms |
| **`CST-FusedEdge-Top6`** | **98.64% ± 0.98%** | **0.00%** | **867k (9.8×)** | **15.7 / 12.0** | **23.0 / 31.9 (47/48 = 98%)** | **1.77 → 1.73 ms** |

* On `42/48` common-solved task-seed pairs, median `ep90` is `22.0` vs. `34.0` epochs while means are `29.9` vs. `29.6` (exploration/provisioning compute unpriced).

### 2. Scope Test — Continual Vision (`Split-CIFAR-100 ViT`, 10 Tasks × 10 Classes, Atomic Core, Zero Replay)
![Split-CIFAR-100 ViT](results/fig2_vit_cifar100.png)

Task-agnostic 100-way CIL scores all $M=10$ task topologies via `max-logit` routing ($\mathcal{O}(M)$ test-time cost). Task-known TIL (`69.92%` vs. `69.66%` for `LoRA-r8`; paired `+0.25 ± 0.50 pp`) is effectively a tie at this scale; CST's realized gain is compact storage (`1.98M` vs. `2.82M`; `1.31M` = `28%` smaller than one 6L ViT) plus `+0.92 ± 0.05 pp` `max-logit` CIL, paid in `2.5×–3×` longer training time.

| Method | TIL Avg Acc (10w) | Task-Known Forget | Task-Agnostic CIL (100w, `max-logit`) | Total Params | Core (H / S) | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Standard-ViT-Seq` / `EWC-ViT` | 25.56% / 29.85% | 53.9% / 49.3% | 8.50% / 8.80% | 1.82M | 6L (36/36) | 64.5s / 105.6s |
| `LoRA-Frozen-ViT-r2 / r4 / r8` | 68.71% / 69.41% / 69.66% | 0.00% | 23.32% / 23.32% / 23.33% | 2.07 / 2.32 / 2.82M | 6L (36/36) | 64–73s |
| `Independent-10x-ViT` | 72.12% ± 0.34% | 0.00% | 25.35% ± 0.33% | 18.24M | 10 × 6L | 67.1s |
| **`CST-ViT-Fused-r4-WarmupSparse`** | **69.92% ± 0.88%** | **0.00%** | **24.25% ± 0.15%** | **1.98M** | **18.0 / 18.0** | 226.9s |
| **`CST-ViT-Shared-r8-WarmupSparse`** | **69.38% ± 0.12%** | **0.00%** | **23.39% ± 0.42%** | **1.31M** *(28% < 1 ViT)* | **18.0 / 18.0** | 176.7s |

### 3. Anchor 2 — Whole-Block Core Folding (`GPT-2` & `Qwen2.5-1.5B`, WikiText-2)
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
| `Qwen2.5-1.5B` 50% Same-Sched (28D) | **`SameTopo-PerDepthLoRA-r9`** *(val-tuned lr=2e-3)* | 665.6M | 10.47M | **30.59 ± 0.04** | 74.2 ms (153.2s) |
| `Qwen2.5-1.5B` 50% Same-Sched (28D) | `SameTopo-Paired-r32` *(val-tuned lr=2e-3)* | 666.3M | 11.10M | 30.82 ± 0.06 | **63.9 ms (128.7s)** |
| `Qwen2.5-1.5B` 50% Same-Sched (28D) | `SameTopo-DecoupledQKV-r21` / `r32` *(equal-rank)* | 666.1M / 671.8M | 10.93M / 16.60M | 31.76 / 31.89 | 63.6 / 63.3 ms |

* **Batch-1 cached decode (`Qwen2.5-1.5B`, `bf16`, prompt=128, gen=128, incl. 233.4M tied embeddings):** `CoreFold-14to28-Paired-r32` cuts peak VRAM by **41.5%** vs. uncompressed 28L (`2,964.2 → 1,735.5 MB`), keeps a full `7.00 MB` 28-depth KV cache (vs. `3.50 MB` for 14L), and runs at `104.1 tok/s` eager PyTorch (vs. `137.3 tok/s` uncompressed / `241.0 tok/s` 14L LayerDrop).

### 4. Scope Test — Zero-Core-Weight Depth Extension (`DistilGPT-2`) & Mechanistic Controls
![DistilGPT-2 Zero-Core-Weight Depth Extension](results/fig4_distilgpt2_depth_ext.png)
![Qwen2.5-1.5B Core Folding & NL Multi-Hop QA](results/fig5_qwen15b_and_nl_multihop.png)
![Mechanistic Anatomy of Calling-Convention Pipes](results/fig6_mechanism_anatomy.png)

* **$S_5$ (`dropout=0.0` controls):** At matched `6k` updates, 12L/18L looping (`66.4%` / `70.6%`) outperforms 6L baselines (`57.7%–59.8%`) and corrected random Cores (`52.1%–56.7%`). At matched `108k` nominal layer-steps (`18k` updates for 6L vs. `6k` for 18L), 6L `LoRA` (`72.2%`, `196s`) and `FullFT` (`77.6%`, `270s`) overtake 18L (`70.6%`, `161s`).
* **English entity-state tracking (`dropout=0.0`, 4.5k updates):** 18L improves $K=8$ (`62.6%–65.9%` vs. `51.7%`; 50k-vocab `24.2%–27.6%` vs. `13.4%`) and transfers zero-shot to unseen names, paraphrases, and distractors, while all models sit near `20%` chance for $K \ge 16$ / $K=24$ and adapted-path WT2 degrades to `299–470` (`66.56` preserved on $\mathcal{T}_0$).
* **Mechanistic controls:** Trained read/write subspace angles (`0.120–0.124`, skew `~0.71`) match random rank-16 subspaces in $\mathbb{R}^{768}$ (`0.1218 ± 0.0059`, skew `0.7066`). SV-matched random perturbations degrade to `184.6 ± 29.9` PPL, while top-4 SVD directions of trained pipes capture `85%` of total recovery (`93.9 → 49.7 → 42.1`).

### 5. Operational Meaning of a Call: Cached Read vs. Live Re-Evaluation
![Operational Meaning of a Call](results/fig7_operational_call.png)

* **Positive live-call instance (`GPT-2` detectors, teacher KL fidelity ↓):** Live re-evaluation $f(y)$ beats the best earlier cached activation (**36.64 vs. 45.01 mnat/tok** on replication, `-18.6%`), though mean-fold pruning beats detector sharing at equal `~1.35 MiB` (`3.15` vs. `7.20` KL) and omitting position 0 hid severe gain blowups (`98.92` KL).
* **Two counterexamples where caching matches or wins:** Python AST whole-FFN promotion (`93.38%` live vs. `93.45%` cache / `93.53%` random at 6,144 labels; synthetic `call_teacher` verifies sensitivity at `87.5% vs. 79.2%`) and photo-disjoint `DAQUAR` late visual queries (pooled spatial cache **19.66%** beats live re-evaluation **19.27%**, CI `+0.07` to `+0.72 pp`, faster `0.024` vs. `0.028 ms/query`).

---

## Repository Structure & Quick Start

```bash
# 1. Install dependencies (using uv)
uv sync --reinstall-package cst-attention

# 2. Run all 13 unit tests (conversion parity, float64 paired & decoupled-QKV fusion, bit-exact zero forgetting)
uv run pytest -v tests/

# 3. Prepare local dataset caches (CIFAR-100 & WikiText-2 for GPT-2 / Qwen2.5)
uv run python experiments/prepare_data.py --all

# 4. Reproduce 3-seed benchmarks and reviewer controls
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

# 5. Regenerate all 7 publication figures
uv run python experiments/make_final_figures.py
uv run python experiments/make_pretrained_figures.py
uv run python experiments/make_scaleup_figure.py
uv run python experiments/make_mechanism_figure.py
uv run python experiments/make_operational_call_figure.py
```

---

## Citation

```bibtex
@misc{tian2026cst,
  title  = {Cored Stored Topology: Decoupling Atomic Transformer Primitives from Mutable Cross-Depth Execution Graphs},
  author = {Tian, Mingzhi and Wang, Ying},
  year   = {2026},
  doi    = {10.5281/zenodo.24813478},
  url    = {https://github.com/NewbieAI/cored-stored-topology}
}
```

## License

Released under the [Apache License 2.0](LICENSE) as open public prior art.
