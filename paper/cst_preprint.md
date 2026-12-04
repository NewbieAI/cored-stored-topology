# Cored Stored Topology: Decoupling Atomic Transformer Primitives from Mutable Cross-Depth Execution Graphs

**Author:** Mingzhi Tian (`mingztian@gmail.com`)  
**Date:** December 2026  
**Code & Reproducibility:** [https://github.com/NewbieAI/cored-stored-topology](https://github.com/NewbieAI/cored-stored-topology) (all 3-seed JSON logs, unit tests, and figure scripts included)

---

## Abstract

Standard Transformer adaptation and compression methods treat layer depth as an immutable property of weights: fine-tuning shared weights induces catastrophic forgetting, whereas freezing a backbone and attaching parameter-efficient adapters (e.g., LoRA) permanently pins every attention head and feed-forward unit to its original layer index, preventing cross-depth reuse, parameter folding, or latent depth extension. We introduce **Cored Stored Topology (CST)**, an architectural framework that decouples a compact, depth-agnostic **Core** of reusable attention and feed-forward primitives from lightweight, mutable **Stored Topologies** specifying which Core units execute at each virtual depth $l \in \{1, \dots, L'\}$ and how residual activations are transformed via low-rank **calling-convention pipes** ($P_{\text{in}} = I + U V^\top$, optionally paired with $P_{\text{out}}$ or decoupled across $Q,K,V$). Over exact real arithmetic, post-LayerNorm per-edge pipes fuse algebraically as $\bigl(h + (h V) U^\top\bigr) W = h W + (h V)(U^\top W)$ without materializing $[B, k, T, d]$ activation tensors, and any pretrained Pre-LN Transformer—including modern GQA + RoPE + RMSNorm + SwiGLU architectures—admits an exact identity CST representation ($\mathcal{T}_0$) with zero retraining (verified to `<1e-4` max absolute error in `fp32` on `GPT-2` and `0.0` on tested inputs in `bf16` on `Qwen2.5-1.5B`).

Across five multi-seed (3-seed; `±` denotes SD across seeds) benchmarks spanning from-scratch *atomic* continual learning and *whole-block* pretrained LLM reuse, small learned calling-convention interfaces yield measurable storage–compute–accuracy trade-offs across four regimes:
1. **Long-Horizon Continual Compositional Attention (`Suite E`, 16 tasks, atomic Core, zero replay):** CST achieves **98.64% ± 0.98%** accuracy (**0.00%** task-known forgetting), outperforming fixed-depth `LoRA-r16` (**82.43%**, `+16.2 pp`) and 16 independent Transformers (**92.75%**, `+5.9 pp`) at **9.8× fewer total parameters** (`867k`), with `1.55×` fewer median epochs to 90% accuracy on common solved tasks and constant $\mathcal{O}(L \cdot k)$ active inference compute per selected topology.
2. **Continual Vision (`Split-CIFAR-100 ViT`, 10 tasks, from scratch, atomic Core, zero replay):** With 2-stage warmup-prune sparse training, CST matches `LoRA-r8` in task-incremental accuracy (**69.92%** vs. **69.66%**; paired $\Delta\text{TIL} = +0.25 \pm 0.50\text{ pp}$) and improves task-agnostic 100-way `max-logit` CIL (**24.25%** vs. **23.33%**; paired $\Delta\text{CIL} = +0.92 \pm 0.05\text{ pp}$) at 30% fewer parameters (`1.98M` vs. `2.82M`), and compresses all 10 tasks into **`1.31M` total parameters** (28% smaller than a single 6-layer ViT) at **69.38% TIL**, trading `2.5×–3×` longer from-scratch training time for compact storage.
3. **Post-Hoc Cross-Depth Core Folding on Pretrained LLMs (`GPT-2 124M` & `Qwen2.5-1.5B`, whole-block Core, WikiText-2):** Folding 50% of a frozen model's layers across full depth with calling-convention pipes reduces perplexity by **-13.6 PPL** on frozen `GPT-2` (`54.42 → 40.80`, lower than full fine-tuning of the same 6 layers at `42.55` while spending `1.9×` more forward latency) and by **-61.9 PPL** on frozen `Qwen2.5-1.5B` (`93.14 → 31.27`, vs. `32.07` for 14-depth `LayerDrop-LoRA`, while remaining well above an adapted uncompressed 28L model at `10.65` PPL and cutting total VRAM by **41.5%** with full 28-depth KV cache). A controlled *same-topology* `14→28` isolation on `Qwen2.5-1.5B` reveals that per-depth LoRA slightly edges out coupled pipes in PPL (`30.59` vs. `30.82`), whereas coupled pipes train `16%` faster, run `14%` faster in prefill, and beat equal-rank decoupled pipes (`31.89`). In the separate *joint-training* regime at 75% `GPT-2` body compression (3 Core layers), Core Folding beats matched LayerDrop by `-14.7` PPL and WidthPrune by `-66.2` PPL.
4. **Zero-Core-Weight Depth Extension on Frozen Pretrained LLMs (`DistilGPT-2`, whole-block Core, $6\text{L} \to 12\text{L}/18\text{L}$):** Looping frozen middle Core layers with pure decoupled pipes ($P_Q, P_K, P_V$) or per-depth LoRA preserves the base path $\mathcal{T}_0$ bit-exact (`66.56` WT2 PPL; adapted-path WT2 degrades to `299–470`) and delivers consistent equal-step gains over matched-dropout 6-layer baselines on 32-step $S_5$ state tracking (`70.6%` vs. `58.8%–59.8%` at 6k steps, though 6L models trained `3×` longer reach `72.2%–77.6%`) and template-structured English entity-state tracking (improving $K=8$ accuracy from `51.7%` to `62.6%–65.9%` and transferring zero-shot to unseen names, paraphrases, and distractors, while all models approach 20% chance for $K \ge 16$).

Finally, our mechanistic audit refutes naive $\ell_2$ cross-depth rotation: trained pipes move *away* from $H_{c(l)}$ in cosine while concentrating `85%` of recovery in their top-4 singular directions (compared to `184.6 ± 29.9` PPL for singular-value-matched random perturbations) and exhibiting read/write subspace angles matching generic high-dimensional geometry.

**Keywords:** Transformers, Cored Stored Topology, Continual Learning, Parameter-Efficient Fine-Tuning, Post-Hoc Model Compression, Core Folding, Calling-Convention Pipes, Looped Transformers, Latent Depth Extension.

---

## 1. Introduction

A standard Transformer conflates two conceptually distinct objects inside every parameter tensor: **computational primitives** (attention heads that perform content-addressed lookup, copy, induction, or local aggregation; feed-forward slices that compute nonlinear feature maps) and **execution topology** (which layer depth invokes which primitive, in what order, and through what residual-stream interface).

This coupling creates three practical constraints across continual learning, post-hoc compression, and pretrained adaptation:

1. **Fixed-Depth Continual Adaptation:** Updating shared weights causes catastrophic forgetting. Freezing a backbone and adding adapters such as LoRA (Hu et al., 2022) guarantees zero task-known forgetting, but permanently locks every frozen attention head and FFN block to its original layer index.
2. **Post-Hoc Compression Trade-Offs:** Structured pruning removes entire layers (ShortGPT; Men et al., 2024) or shrinks width at every layer, sacrificing either sequential depth or per-layer capacity. Naive post-hoc cross-layer weight tying degrades pretrained Transformers severely; a natural initial hypothesis is that adjacent layers inhabit rotated residual-stream coordinate bases, which we test and revise directly in §8.
3. **Fixed Execution Depth in Pretrained PEFT:** Fixed-depth causal Transformers face formal asymptotic circuit-depth limits on $\text{NC}^1$-complete state tracking and serial multi-hop computation without chain-of-thought tokens (Merrill & Sabharwal, 2024; Liu et al., 2023; Sanford et al., 2024). Standard PEFT leaves the frozen backbone's execution depth $L$ fixed unless new layers are added or base weights are modified.

**Core Idea — Cored Stored Topology (CST).** We separate a compact, depth-agnostic **Core** ($\mathcal{C}_A, \mathcal{C}_F$) of reusable attention and FFN primitives from lightweight, task- or execution-mode-specific **Stored Topologies** ($\mathcal{T}_m$). Throughout, we distinguish **atomic granularity** (single attention heads and FFN slices, evaluated in from-scratch continual learning in §4–§5) from **whole-block granularity** (complete frozen decoder blocks, evaluated in pretrained LLM folding and depth extension in §6–§8).

---

## 2. Related Work

* **Parameter-Efficient & Continual Adaptation:** Adapters (Houlsby et al., 2019), LoRA (Hu et al., 2022), DoRA (Liu et al., 2024), VeRA (Kopiczko et al., 2024), O-LoRA (Wang et al., 2023), InfLoRA (Liang & Li, 2024), L2P (Wang et al., 2022), and CODA-Prompt (Smith et al., 2023) keep layer topology fixed. Modular continual networks (PNN, PathNet, MNTDP) compose whole layers rather than depth-agnostic atomic primitives with calling-convention interfaces.
* **Cross-Layer Weight Sharing & Looped Transformers:** ALBERT, Universal Transformers, SwitchHead, MoEUT, Looped Transformers, and recurrent-depth models share weights during pretraining. Closest to our post-hoc folding experiments, Relaxed Recursive Transformers (Bae et al., 2024) convert pretrained LLMs into block-tied recursive models via SVD-initialized layer-wise LoRA followed by continual pretraining. CST benchmarks external residual pipes directly against same-topology per-depth LoRA (§6.2), supports from-scratch atomic continual learning (§5), and adds zero-Core-weight latent depth extension (§7).
* **Generalized Residual Connections, Dynamic Depth Routing & Recurrence:** Hyper-Connections (Zhu et al., 2025), mHC (Xie et al., 2025), DeepCrossAttention (Heddes et al., 2025), AttnRes (Chen et al., 2026), MoD (Raposo et al., 2024), MoR (Bae et al., 2025), and Recirculation (Mozer et al., 2026) route *activations or tokens* across fixed or co-trained stacks, whereas CST decouples the *weight primitives themselves* into a depth-agnostic Core with explicit calling-convention pipes.
* **Structured LLM Compression & Serial Depth Limits:** ShortGPT, SLEB, LaCo, LLM-Pruner, and SliceGPT trade depth or width for parameter savings; CST Core Folding preserves full execution depth $L$ (and full-depth KV cache) while cutting Core weights 50%–75%. Asymptotic circuit-depth limits (Liu et al., 2023; Merrill & Sabharwal, 2024; Sanford et al., 2024) motivate our state-tracking benchmarks, though they do not establish a hard upper bound on a specific finite-length benchmark for a specific trained 6-layer model—which we verify explicitly via equal-compute 18k controls (§7.1).

---

## 3. Cored Stored Topology (CST)

### 3.1 Atomic Core, Stored Topology & Exact Algebraic Fusion
A Stored Topology $\mathcal{T}_m$ specifies virtual depth $L'$, per-depth normalizations, active Core unit sets $\mathcal{I}_l^A, \mathcal{I}_l^F$, scalar gates $g_{l,u}$, and low-rank calling-convention pipes $P(h) = h + (h V) U^\top$:
$$x_{l+1/2} = x_l + \sum_{u \in \mathcal{I}_l^A} g_{l, u}\, P_{\text{out}}^{(l,u)}\!\Bigl(A_u\!\bigl(P_{\text{in}}^{(l,u)}(\text{Norm}_l^{(1)}(x_l))\bigr)\Bigr)$$
Over exact real arithmetic, per-edge post-LN pipes fuse algebraically without materializing $[B, k, T, d]$ tensors:
$$\bigl(h + (h V_{l, u}) U_{l, u}^\top\bigr) W^{(u)} = h W^{(u)} + (h V_{l, u})\bigl(U_{l, u}^\top W^{(u)}\bigr)$$
verified to `<1e-11` relative error in `float64` (`tests/test_pretrained_cst.py`).

### 3.2 Structured Low-Rank Equivalence, Parameter Accounting & Pre-RoPE $Q$-$K$ Congruence
We separate proved algebraic/parameter-counting identities from empirical hypotheses:
1. **Relationship to LoRA & FFN Accounting:** An input pipe induces $\Delta W = V(U^\top W)$. For square full-rank $W \in \mathbb{R}^{d \times d}$, $\{V(U^\top W)\}$ spans the entire rank-$\le r$ update class just like LoRA $\{A B\}$, so empirical differences arise from parameterization, optimization, or cross-projection coupling. For a wide FFN projection ($d \to \rho d$), every update lies in $\mathrm{row}(W)$ and $P_{\text{in}}$ costs $2dr$ vs. $(1+\rho)dr$ for LoRA ($\frac{1+\rho}{2}\times$ nominal factor rank per parameter; in SwiGLU where one $P_{\text{in}}$ feeds both `gate` and `up`, one $2dr$ pipe replaces two $(1+\rho)dr$ LoRA adapters).
2. **Pre-RoPE, Bias-Free Attention Congruence:** For $M = W_Q W_K^\top$ (before RoPE's relative rotation $R_{i-j}$ and ignoring bias terms), a coupled pipe transforms $Q' K'^\top = h (P_{\text{in}} M P_{\text{in}}^\top) h^\top$, whereas **Decoupled Calling-Convention Pipes** $(P_Q, P_K, P_V)$ lift this to asymmetric bilinear maps $h (P_Q M P_K^\top) h^\top$ while retaining exact post-LN algebraic fusion.

### 3.3 Exact Representation vs. Numerical Parity vs. Frozen Base-Path Preservation
We distinguish three separate claims: (i) **exact algebraic representation** over $\mathbb{R}$ (any Pre-LN MHA/GQA + RoPE + GELU/SwiGLU Transformer is a CST with block-diagonal $\mathcal{T}_0$); (ii) **measured numerical conversion parity** (`max_abs_diff < 1e-4` in `fp32` on GPT-2; `0.0` on tested prompts in `bf16` on `Qwen2.5-1.5B`, not a claim of bit equality across all kernels/precisions); and (iii) **bit-exact preservation of the frozen base path $\mathcal{T}_0$** via `forward_base` (analogous to removable adapters; adapted-path WT2 retention is measured separately in §7).

---

## 4. Isolated First-Principles Mechanism Audit (`Suite D`, Atomic Granularity)

Throughout, `±` denotes standard deviation (SD) across 3 seeds (`0, 1, 2`), and absolute accuracy gaps are reported in percentage points (`pp`). On the hardened 6-task all-dynamic content-addressed attention suite (`Suite D`, uniform chance = `6.25%`), a randomly initialized frozen Core achieves low accuracy (`14.2%`). Across 3 seeds:
* Input-only pipes (`P_in`, `r=2`) outperform `ScalarOnly`, `OutputOnly`, and `Paired I/O` in from-scratch multi-hop atomic reuse.
* Unstructured IID control (`Suite C`, 3 seeds): `CST` achieves **99.84% ± 0.11%** vs. standard 4L Transformer **99.75% ± 0.09%**.
* **Documented Negative Results:** Step-0 unaligned counterfactual routing, mid-training hard rank/edge pruning, proximal-$\ell_1$ rank shrinkage, explicit Procrustes deduplication, and step-1 straight-through Top-$k$ (`ST_Top4`, collapsing to `28%–44%`) all underperformed fixed low-rank $P_{\text{in}}$ + 2-stage warmup-prune + post-convergence Top-$k$ locking.

---

## 5. From-Scratch Continual Learning: Atomic Attention & Vision

### 5.1 Long-Horizon Dynamic-Attention Scaling (`Suite E`, 16 Tasks, Atomic Core, Zero Replay, 3 Seeds)

Figure 1: `results/fig1_suite_e_scaling.png`. `ep90` reports median epochs (and right-censored@85 mean epochs across all 48 task-seed runs) to reach 90% validation accuracy:

| Method | 16-Task Acc (3 seeds) | Task-Known Forget | Total Params | Core (H / S) | Med / Cens85 `ep90` (% solved) | Active Lat ($T_1 \to T_{15}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `LoRA-Frozen-r16` | `82.43% ± 2.26%` | `0.00%` | `2,005k` | fixed 4L | `52.0 / 58.8` (`73%`) | — |
| `Independent-16x` | `92.75% ± 1.20%` | `0.00%` | `8,483k` | 16 × 4L | `34.0 / 35.0` (`90%`) | — |
| `CST-SharedDepth-Top6` | `55.53% ± 24.6%` | `0.00%` | `1,076k` | `28.7 / 19.3` | `26.0 / 61.6` (`46%`) | `1.50 → 1.51 ms` |
| **`CST-FusedEdge-Top6`** | **`98.64% ± 0.98%`** | **`0.00%`** | **`867k`** *(9.8× smaller)* | **`15.7 / 12.0`** *(459k Core)* | **`22.0 / 31.9` (`98%`)** | **`1.77 → 1.73 ms`** |

* On the `42/48` common solved task-seed pairs, CST reaches 90% accuracy in `1.55×` fewer median epochs (`22.0` vs. `34.0`; censored@85 median `23.0` vs. `34.0`, common-solved mean `29.9` vs. `29.6`; note this measures epochs rather than wall-clock time).
* Active inference compute per selected topology stays flat at $\mathcal{O}(L \cdot k)$, while per-task topology storage accumulates linearly (`459k` Core + `408k` topologies = `867k`).

### 5.2 Continual Vision (`Split-CIFAR-100 ViT`, 10 Tasks, Atomic Core, From Scratch, Zero Replay, 3 Seeds)

Task-agnostic 100-way CIL (`eval_cil_task_agnostic` in `experiments/run_vit_cifar100.py`) runs all $M=10$ candidate task topologies and routes via **maximum raw logit (`max-logit`)** ($\mathcal{O}(M)$ selection cost; Figure 2: `results/fig2_vit_cifar100.png`):

| Method | 10-Task TIL (3 seeds) | Task-Known Forget | 100-Way CIL (`max-logit`) | Total Params | Core (H / S) | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Standard-ViT-Seq` | `25.56% ± 0.54%` | `53.89%` | `8.50% ± 0.30%` | `1.82M` | 6L (`36/36`) | `64.5s` |
| `EWC-ViT` | `29.85% ± 0.64%` | `49.26%` | `8.80% ± 0.19%` | `1.82M` | 6L (`36/36`) | `105.6s` |
| `LoRA-Frozen-ViT-r2` | `68.71% ± 0.60%` | `0.00%` | `23.32% ± 0.12%` | `2.07M` | 6L (`36/36`) | `64.0s` |
| `LoRA-Frozen-ViT-r4` | `69.41% ± 0.63%` | `0.00%` | `23.32% ± 0.09%` | `2.32M` | 6L (`36/36`) | `63.8s` |
| `LoRA-Frozen-ViT-r8` | `69.66% ± 0.58%` | `0.00%` | `23.33% ± 0.14%` | `2.82M` | 6L (`36/36`) | `73.2s` |
| `Independent-10x-ViT` | `72.12% ± 0.34%` | `0.00%` | `25.35% ± 0.33%` | `18.24M` | 10 × 6L | `67.1s` |
| **`CST-ViT-Fused-r4-WarmupSparse`** | **`69.92% ± 0.88%`** | **`0.00%`** | **`24.25% ± 0.15%`** | **`1.98M`** | **`18.0 / 18.0`** | `226.9s` |
| **`CST-ViT-Shared-r8-WarmupSparse`** | **`69.38% ± 0.12%`** | **`0.00%`** | **`23.39% ± 0.42%`** | **`1.31M`** | **`18.0 / 18.0`** | `176.7s` |

* Paired seed differences for `CST-ViT-Fused-r4-WarmupSparse`: vs. `LoRA-r2`: $\Delta\text{TIL}=+1.20 \pm 0.39\text{ pp}$, $\Delta\text{CIL}=+0.93 \pm 0.24\text{ pp}$; vs. `LoRA-r8`: $\Delta\text{TIL}=+0.25 \pm 0.50\text{ pp}$ (within seed variance), $\Delta\text{CIL}=+0.92 \pm 0.05\text{ pp}$ at 30% fewer parameters.
* `CST-ViT-Shared-r8-WarmupSparse` holds all 10 tasks in **`1.31M`** total parameters (28% smaller than a single 6L ViT), trading `2.5×–3×` slower from-scratch training time (`177s–227s` vs. `64s–73s`) for compact storage.

---

## 6. Post-Hoc Cross-Depth Core Folding on Pretrained LLMs (Whole-Block Core)

### 6.1 Pretrained `GPT-2` (124M, 12L) on WikiText-2 (3 Seeds)

Figure 3: `results/fig3_gpt2_core_folding.png`. Note that `GPT2-12L-ZeroShot` (`43.69`) is *unadapted*; trained compressed models should be compared against matched compressed baselines rather than interpreted as beating an adapted uncompressed 12L model. Frozen-Core and joint-training regimes are strictly separated:

| Regime & Method | Body Params | Trainable | WikiText-2 Test PPL (↓) | Prefill Latency |
| :--- | :---: | :---: | :---: | :---: |
| *Ref (unadapted): `GPT2-12L-ZeroShot`* | `85.06M` | `0` | `43.69` | `15.3 ms` |
| **50% Joint:** `WidthPrune-50%-12L` / `ShortGPT-6L` | `42.56M / 42.53M` | `42.5M` | `58.01 / 54.00` | `11.1 / 10.5 ms` |
| **50% Joint:** `LayerDrop-Matched6L` *(same 6L)* | `42.53M` | `42.53M` | `42.55 ± 0.04` | `10.7 ms` |
| **50% Joint:** `CoreFold-ProtEnds-NoPin` | `42.56M` | `42.56M` | `39.47 ± 0.02` | `17.8 ms` |
| **50% Joint:** **`CoreFold-ProtEnds-Paired-Match`** | **`42.56M`** | `42.56M` | **`39.34 ± 0.02`** | `18.3 ms` |
| **50% Frozen Core:** `Frozen-LayerDrop-Matched6L` / `NoPin` | `42.53M / 42.56M` | `0.03M / 0.06M` | `62.93 / 54.42` | `10.7 / 18.1 ms` |
| **50% Frozen Core:** `Frozen-CoreFold-Pin-r32` / `Pout-r32` | `43.74M` | `1.24M` | `41.33 / 41.23` | `19.1 / 19.0 ms` |
| **50% Frozen Core:** **`Frozen-CoreFold-Paired-r16`** | `43.74M` | **`1.24M`** | **`40.80 ± 0.09`** | `20.0 ms` |
| **75% Joint (3L Core):** `WidthPrune-75%` / `LayerDrop-3L` / `NoPin` | `21.31M` | `21.3M` | `149.03 / 97.54 / 91.51` | `8.7 / 7.1 / 18.8 ms` |
| **75% Joint (3L Core):** **`CoreFold-3to12-Paired-Match`** | **`21.31M`** | `21.31M` | **`82.85 ± 1.57`** | `19.4 ms` |

### 6.2 Scaling to `Qwen2.5-1.5B`: Cross-Topology Trade-Off, Same-Topology Isolation & Cached Decode

We compare both cross-topology compression (`results/qwen15b_core_folding_3seeds.json`) and a strict **same-topology 14→28 isolation** with equal validation-split LR sweep (`{5e-4, 1e-3, 2e-3}` → `lr=2e-3` selected for all three adapters) plus an adapted uncompressed 28L reference (`results/qwen15b_same_topology_control_3seeds.json`):

| Regime & Method (0 Core Updates) | Body Params | Trainable | WikiText-2 Test PPL (↓) | Prefill (ms) | Train (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *Ref (unadapted): `Qwen2.5-1.5B-ZeroShot-28L`* | `1,310.4M` | `0` | `15.12` | — | — |
| *Ref (adapted): `Uncompressed-28L-LoRA-r9`* | `1,320.8M` | `10.47M` | `10.65 ± 0.01` | `73.1` | `150.7` |
| **50% Cross-Topo:** `CoreFold-14to28-NoPin` | `655.3M` | `0.09M` | `93.14 ± 0.20` | `58.7` | — |
| **50% Cross-Topo:** `LayerDrop-Matched14L-LoRA` *(r=19)* | `666.2M` | `11.01M` | `32.07 ± 0.03` | `41.7` | — |
| **50% Cross-Topo:** `CoreFold-14to28-DecoupledQKV-r21` | `666.1M` | `10.93M` | `31.78 ± 0.05` | `64.7` | — |
| **50% Cross-Topo:** `CoreFold-14to28-Paired-r32` *(lr=1.5e-3)* | `666.3M` | `11.10M` | `31.27 ± 0.20` | `60.9` | — |
| **64% Cross-Topo:** `NoPin` / `Matched10L-LoRA` / `Decoupled` / **`Paired-r32`** | `468–479M` | `0.09–11.16M` | `182.30 / 41.90 / 41.95 / 41.03` | `58.5 / 32.0 / 65.1 / 63.2` | — |
| **50% Same-Topo (28D):** **`SameTopo-28D-PerDepthLoRA-r9`** *(lr=2e-3)* | `665.6M` | `10.47M` | **`30.59 ± 0.04`** | `74.2` | `153.2` |
| **50% Same-Topo (28D):** `SameTopo-28D-Paired-r32` *(lr=2e-3)* | `666.3M` | `11.10M` | `30.82 ± 0.06` | **`63.9`** | **`128.7`** |
| **50% Same-Topo (28D):** `SameTopo-28D-DecoupledQKV-r21` *(lr=2e-3)* | `666.1M` | `10.93M` | `31.76 ± 0.06` | `63.6` | `133.3` |
| **50% Same-Topo (28D):** `SameTopo-28D-DecoupledQKV-r32` *(equal-rank)* | `671.8M` | `16.60M` | `31.89 ± 0.92` | `63.3` | `130.8` |

* **Key isolation finding:** On the exact same 28-depth folded schedule, `PerDepthLoRA-r9` slightly edges out `Paired-r32` (`30.59` vs. `30.82`; paired `+0.23 ± 0.07` PPL), while `Paired-r32` is **14% faster in prefill** and **16% faster to train**. Even at equal rank `r=32` (`16.60M`), `DecoupledQKV-r32` still trails coupled `Paired-r32` across all 3 seeds (`31.89` vs. `30.82`).
* **Real cached batch-1 decode & VRAM (`bf16`, prompt=128, gen=128, incl. 233.4M tied embeddings):**
  * `Uncompressed-28L`: `1,543.8M` total, `2,944.6 MB` weights, `2,964.2 MB` peak VRAM, `7.00 MB` KV@256, `137.3 tok/s`.
  * `LayerDrop-14L`: `888.6M` total, `1,694.8 MB` weights, `1,712.7 MB` peak VRAM, `3.50 MB` KV@256, `241.0 tok/s`.
  * `CoreFold-14to28-Paired-r32`: `899.6M` total, `1,715.9 MB` weights, **`1,735.5 MB` peak VRAM (-41.5%)**, `7.00 MB` KV@256 (unshared 28-depth KV), **`104.1 tok/s`** eager PyTorch (no decode speedup claimed without kernel fusion).

---

## 7. Zero-Core-Weight Depth Extension on Frozen Pretrained LLMs (Whole-Block Core)

### 7.1 32-Step $S_5$ Shell Game: Equal-Step vs. Equal-Compute Controls (`DistilGPT-2`, 3 Seeds)

We report both the initial 6k-step depth sweep (`results/distilgpt2_depth_ext_6k_3seeds.json`, where HF 6L baselines used default `dropout=0.1`) and our matched-`dropout=0.0`, equal-compute 18k-step, and corrected `ProperLN`/`ScaleMatched` random-Core control suite (`results/depth_ext_reviewer_controls_3seeds.json`):

| Method (Steps, Dropout) | $L'$ | Train | Overall | Steps 9–16 | Steps 17–24 | Steps 25–32 | Time | WT2 ($\mathcal{T}_0$ / Adap.) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CST-12L-RandomCore` *(zeroed-LN, 6k)* | 12 | `2.40M` | `35.5 ± 1.7%` | `24.1%` | `20.3%` | `21.3%` | `110s` | n/a |
| `DistilGPT2-LoRA-r32-6L` *(6k, d=0.1)* | 6 | `2.38M` | `52.7 ± 0.4%` | `65.1%` | `24.9%` | `21.3%` | `67s` | `66.55 / —` |
| `DistilGPT2-FullFT-6L` *(6k, d=0.1)* | 6 | `42.53M` | `55.2 ± 0.2%` | `71.4%` | `28.2%` | `21.5%` | `92s` | `— / 33.8M` |
| `CST-DepthExt-12L-Paired-r32` *(6k)* | 12 | `2.40M` | `61.9 ± 1.1%` | `86.0%` | `39.5%` | `22.3%` | `100s` | `66.56 / —` |
| `CST-DepthExt-12L-LoRA-r16` *(6k)* | 12 | `2.40M` | `63.6 ± 1.9%` | `88.4%` | `43.5%` | `22.7%` | `109s` | `66.56 / —` |
| `CST-DepthExt-12L-DecoupledPipes-r21` *(6k)* | 12 | `2.36M` | `66.4 ± 0.8%` | `90.2%` | `50.1%` | `25.3%` | `116s` | `66.56 / —` |
| `CST-DepthExt-18L-LoRA-r10` *(6k)* | 18 | `2.27M` | `70.5 ± 2.1%` | `95.2%` | `59.1%` | `27.7%` | `154s` | `66.56 / —` |
| `CST-DepthExt-18L-DecoupledPipes-r14` *(6k)* | 18 | `2.38M` | `70.6 ± 4.5%` | `93.6%` | `59.9%` | `28.9%` | `161s` | `66.56 / —` |
| *Control (`d=0`):* `RandomCore-ScaleMatched-12L` *(6k)* | 12 | `2.40M` | `52.1 ± 0.5%` | `64.0%` | `23.6%` | `21.3%` | `110s` | `n/a / 4.8e16` |
| *Control (`d=0`):* `RandomCore-ProperLN-12L` *(6k)* | 12 | `2.40M` | `56.7 ± 2.1%` | `75.2%` | `30.5%` | `21.6%` | `111s` | `n/a / 1.3e17` |
| *Control (`d=0`):* `CST-6L-Paired` / `Decoupled` *(6k)* | 6 | `2.38M` | `57.7 / 58.8%` | `77.9 / 79.2%` | `31.7 / 34.1%` | `21.4 / 21.9%` | `61 / 69s` | `66.56 / 5.2k–4.7k` |
| *Control (`d=0`):* `LoRA-r32-6L` *(@6k / @12k / @18k)* | 6 | `2.38M` | `58.8 / 68.6 / 72.2%` | `79.2 / 93.4 / 96.2%` | `34.2 / 53.9 / 62.3%` | `22.2 / 27.2 / 30.2%` | `65 / 131 / 196s` | `66.55 / 5,283` |
| *Control (`d=0`):* `FullFT-6L` *(@6k / @12k / @18k)* | 6 | `42.53M` | `59.8 / 72.9 / 77.6%` | `82.4 / 96.7 / 98.4%` | `34.8 / 64.9 / 75.1%` | `22.1 / 30.2 / 37.0%` | `90 / 180 / 270s` | `— / 1.5e17` |

* **Honest interpretation:** At equal steps (`6k`, `dropout=0.0`), expanding depth `6L → 12L → 18L` adds `+7.6` to `+11.8 pp` overall (`+15.9` to `+25.7 pp` on steps 17–24). At `3×` longer training (`18k` steps), 6L models overtake 6k-step 18L (`72.2%` LoRA / `77.6%` FullFT), proving that 6L is *not* at a hard representational ceiling on finite 32-step $S_5$; rather, depth extension provides an **equal-step / sample-efficiency gain** while keeping the Core frozen. At 18L, `DecoupledPipes-r14` (`70.6 ± 4.5%`) and `18L-LoRA-r10` (`70.5 ± 2.1%`) tie.

### 7.2 Template-Structured English Entity-State Tracking (Zero CoT, 3 Seeds)

We report all evaluated lengths $K \in \{4, 8, 12, 16, 20\}$ (honestly exposing chance-level saturation at $K \ge 16$) plus our matched-`dropout=0.0` generalization controls (held-out unseen names, paraphrases, distractors, out-of-range $K=24$, unrestricted 50,257-vocab exact match, adapted-path WT2, and corrected random Cores):

| Method (`dropout=0.0`, 4.5k steps, 3 seeds) | Std $K=4$ (50k) | Std $K=8$ (50k) | Std $K=12$ / $K=24$ | Unseen Names $K=4$ / $8$ | Paraphrase $K=4$ / $8$ | Distractors $K=4$ / $8$ | Adap. WT2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `RandomCore-ProperLN-12L` | `36.8% (0.2%)` | `20.0% (0.0%)` | `21.6% / 19.3%` | `20.6% / 20.2%` | `37.3% / 22.1%` | `38.5% / 21.8%` | `1.8e7` |
| `RandomCore-ScaleMatched-12L` | `47.8% (0.0%)` | `24.2% (0.0%)` | `21.1% / 20.0%` | `18.6% / 21.0%` | `43.6% / 21.7%` | `45.7% / 23.1%` | `3.9e7` |
| `DistilGPT2-LoRA-r32-6L` | `96.0% (73.9%)` | `51.7% (13.4%)` | `28.3% / 19.4%` | `40.2% / 22.7%` | `91.1% / 48.2%` | `94.7% / 48.5%` | `1,863` |
| `CST-18L-LoRA-r10` | `97.9% (64.2%)` | `62.6% (24.2%)` | `35.2% / 19.5%` | **`62.3% / 33.2%`** | `89.4% / 56.8%` | **`97.6%`** / `55.6%` | **`299`** |
| `CST-18L-DecoupledPipes-r14` | **`99.1%`** `(62.2%)` | **`65.9% (27.6%)`** | `33.7% / 20.5%` | `50.4% / 26.3%` | **`97.0% / 63.4%`** | **`97.6% / 59.9%`** | `470` |

(Original 4.5k sweep all-$K$ means: `18L-DecoupledPipes-r14`: `48.8%` [`K4=98.4, K8=66.0, K12=37.0, K16=23.3, K20=19.2`]; `18L-LoRA-r10`: `47.1%` [`98.9, 63.5, 32.6, 21.7, 19.0`]; `12L-LoRA-r16`: `46.2%` vs. `12L-DecoupledPipes-r21`: `43.9%`.)

---

## 8. Mechanistic Anatomy of Calling-Convention Pipes & Loop Topology

Auditing `GPT-2`, `Qwen2.5-1.5B`, and `DistilGPT-2` (`results/pipe_mechanism_audit.json`, `results/pipe_steering_controls.json`, `results/depth_mechanism_ablation_3seeds.json`; Figure 6: `results/fig6_mechanism_anatomy.png`) reveals:
1. **Refuting naive $\ell_2$ cross-depth rotation with explicit controls:** Adjacent frozen layers already share `0.946–0.971` raw cosine (`0.938–0.995` CKA) on `GPT-2` and `0.860–0.901` (`0.935–0.982` CKA) on `Qwen2.5-1.5B`. Closed-form $\ell_2$ alignment fails zero-backprop (`249–428` PPL on GPT-2; `3,192–26,044` on Qwen2.5 vs. `40.80` / `31.27` trained). Across **6/6 trained folded GPT-2 layers**, $P_{\text{in}}$ moves *away* from $H_{c(l)}$ in cosine while inducing a `2.9%–4.3%` GELU pre-activation sign-crossing rate (mean `3.61%`). Crucially:
   * **Principal subspace angles vs. random:** Trained read ($V$) and write ($U$) subspaces have mean principal cosines `0.120–0.124` vs. `0.1218 ± 0.0059` for 100 Monte Carlo random rank-16 subspaces in $\mathbb{R}^{768}$ (random skew fraction `0.7066` ≈ trained `0.71`), proving near-orthogonality is generic high-dimensional geometry rather than special learned orthogonality.
   * **SV-matched random perturbation & SVD truncation:** Replacing trained pipes with singular-value-matched random rank-16 perturbations (5 draws) gives a similar GELU sign-crossing rate (`3.00%`) yet degrades perplexity to **`184.60 ± 29.91` PPL** (vs. `42.12` trained and `93.91` at `k=0`). Truncating trained pipes to their top-$k$ singular directions yields `k=0: 93.91 → k=2: 61.89 → k=4: 49.73` (**85%** of total PPL recovery in 4 directions) `→ k=8: 44.46 (95%) → k=12: 42.80 → k=16: 42.12`.
2. **3-seed calling-convention & topology ablations in the evaluated 12L $S_5$ setting (3,000 steps, `~2.36M`, `lr=5e-4`):**
   * `Decoupled-QKV-Pipes-r21` (`57.7% ± 1.5%`, `s9–16: 77.7%`) > `Paired-Residual-r32` (`54.8% ± 0.3%`, `69.2%`) > `PerDepth-LoRA-r16` (`51.7% ± 0.8%`, `62.6%`) across all 3 seeds.
   * Interleaved Attn+FFN beats single-sublayer extra loops (`AttnOnly`: `50.6%`; `FFNOnly`: `48.0%`).
   * The two tested schedules perform similarly (`Cyclic: 51.7%` vs. `Stutter: 51.2%`), and the tested `AttnRes` variant adds `+0.9 pp` (`52.6% ± 1.6%`, within seed noise) at `2.2×` wall-clock cost.

---

## 9. Limitations & Trade-Offs

1. **Compute, Memory, KV-Cache & Quality Trade-Offs:** Core Folding cuts total VRAM by `41.5%` on `Qwen2.5-1.5B` (50%–75% body weights on GPT-2) while keeping full depth $L$ and full-depth KV cache (`7.00 MB`). In eager PyTorch, per-depth pipe dispatches lower batch-1 decode throughput (`104.1` vs. `137.3 tok/s`), and folded WikiText-2 PPL (`30.59–31.27`) remains well above an adapted uncompressed 28L model (`10.65`).
2. **Granularity & Regime Boundaries:** From-scratch experiments validate *atomic* Cores; pretrained LLM experiments validate *whole-block* Cores. 75% GPT-2 compression is in the *joint-training* regime, and folding vs. depth extension are evaluated on different model families (`Qwen2.5-1.5B` vs. `DistilGPT-2`).
3. **Equal-Compute Depth Extension & Adapted-Path Retention:** 6L models trained `3×` longer overtake 6k-step 18L on $S_5$, and all models approach 20% chance on English swap stories at $K \ge 16$ and $K=24$. Bit-exact WikiText-2 retention (`66.56`) applies to the preserved base path $\mathcal{T}_0$; adapted-path WT2 degrades to `299–470` PPL.
4. **From-Scratch Training Speed, Storage Growth & Task-Agnostic Routing:** From-scratch continual ViT training is `2.5×–3×` slower than LoRA, per-task topology storage accumulates linearly with $M$, and zero-replay CIFAR-100 CIL uses `max-logit` selection across all $M$ topologies (`O(M)` cost).
5. **Boundary Protection:** Protecting high-Block-Influence early/late endpoint layers is required for both Core Folding and Depth Extension.

---

## 10. Conclusion

Decoupling Transformer weights into a depth-agnostic **Core** and mutable **Stored Topologies** equipped with algebraically fused calling-convention interfaces provides a unified framework spanning continual learning, post-hoc LLM compression, and zero-Core-weight latent depth extension—demonstrating measurable storage–compute–accuracy trade-offs across atomic continual benchmarks and whole-block pretrained LLMs up to `Qwen2.5-1.5B`.
