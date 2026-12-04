# Cored Stored Topology: Decoupling Atomic Transformer Primitives from Mutable Cross-Depth Execution Graphs

**Author:** Mingzhi Tian (`mingztian@gmail.com`)  
**Date:** December 2026  
**Code & Reproducibility:** [https://github.com/NewbieAI/cored-stored-topology](https://github.com/NewbieAI/cored-stored-topology) (all 3-seed JSON logs, unit tests, and figure scripts included)

---

## Abstract

Standard Transformer adaptation and compression methods treat layer depth as an immutable property of weights: fine-tuning shared weights induces catastrophic forgetting, whereas freezing a backbone and attaching parameter-efficient adapters (e.g., LoRA) permanently pins every attention head and feed-forward unit to its original layer index, preventing cross-depth reuse, parameter folding, or latent depth extension. We introduce **Cored Stored Topology (CST)**, an architectural framework that decouples a compact, depth-agnostic **Core** of reusable attention and feed-forward primitives from lightweight, mutable **Stored Topologies** specifying which Core units fire at each virtual depth $l \in \{1, \dots, L'\}$ and how residual activations are marshaled into and out of them via low-rank **calling-convention pipes** ($P_{\text{in}} = I + U V^\top$, optionally paired with $P_{\text{out}}$). For per-edge input pipes applied post-LayerNorm, we derive an exact algebraic fusion $\bigl(h + (h V) U^\top\bigr) W = h W + (h V)(U^\top W)$ that eliminates $[B, M, T, d]$ activation materialization, and we prove that any pretrained Pre-LN Transformer (including modern GQA + RoPE + RMSNorm + SwiGLU models) converts **bit-for-bit losslessly** into a CST at zero initialization cost.

Across five multi-seed (3-seed) empirical studies spanning from-scratch continual learning and converted pretrained LLMs, CST delivers four distinct capabilities:
1. **Long-Horizon Continual Compositional Attention (`Suite E`, 16 tasks, zero replay):** Atomic single-head / FFN-slice CST achieves **98.64% ± 0.98%** accuracy (**0.00%** forgetting), outperforming both fixed-depth `LoRA-r16` (**82.43%**, +16.2%) and 16 independent Transformers (**92.75%**, +5.9%) with **1.55× faster** forward transfer, **9.8× fewer parameters** (`867k`; Core smaller than a single 4-layer Transformer), and constant $\mathcal{O}(L \cdot k)$ inference latency.
2. **Real-World Continual Vision (`Split-CIFAR-100 ViT`, 10 tasks, from scratch, zero replay):** With 2-stage warmup-prune sparse training, CST strictly Pareto-dominates the entire `LoRA-r2/r4/r8` frontier on both task-incremental (**69.92%**) and task-agnostic 100-way class-incremental (**24.25%**) accuracy at fewer parameters than `LoRA-r2` (`1.98M`), and compresses all 10 tasks to **`1.31M` parameters** (28% smaller than a single 6-layer ViT; **13.9× smaller** than independent models) at **69.38% TIL**.
3. **Post-Hoc Cross-Depth Core Folding on Pretrained LLMs (`GPT-2 124M` & `Qwen2.5-1.5B`, WikiText-2):** Folding 50% of a frozen pretrained Transformer's layers into a half-size Core while preserving full execution depth via calling-convention pipes drops perplexity by **-13.6 PPL** on frozen GPT-2 (`54.42 → 40.80`, beating **full fine-tuning** of the exact same 6 layers at `42.55` with 34× fewer trainable parameters) and by **-61.9 PPL** on frozen **Qwen2.5-1.5B** (`93.14 → 31.26`, outperforming exact parameter-matched 7-matrix `LoRA` at `32.07` over the same 14 layers; and **-141.3 PPL** at 64% compression). At 75% GPT-2 compression (3 Core layers across 12 depths), Core Folding beats matched LayerDrop by **-14.7 PPL** and WidthPrune by **-66.2 PPL**.
4. **Zero-Core-Weight Depth Extension on Frozen Pretrained LLMs (`DistilGPT-2`, $6\text{L} \to 18\text{L}$):** Re-invoking frozen middle Core layers across 3× virtual depth using **100% pure algebraically fused decoupled calling-convention pipes** ($P_Q, P_K, P_V$, zero LoRA, `2.38M` trainable params matching fixed-depth `LoRA-r32`), zero new Core weights, and bit-exact WikiText-2 preservation (`66.56` vs `>46k–33.8M` collapse for Full-FT) shatters the 6-layer serial depth wall on both the $\text{NC}^1$-complete 32-step $S_5$ Shell Game (**70.6% ± 4.5%** overall; **93.6%** on steps 9–16; **59.9%** on steps 17–24 [+31.7% over Full-FT], with 12L decoupled pipes beating `12L-LoRA` by `+6.6%` on steps 17–24) and zero-CoT **Natural-Language Multi-Hop Entity-State QA** (**48.8% ± 3.0%** mean; **98.4%** at 4 sentences; **66.0%** at 8 sentences [+38.5% over LoRA / +35.7% over Full-FT]; **37.0%** at 12 sentences), while a random-Core control collapses to pure chance (**21.0%** on NL QA; **35.5%** on $S_5$).

We further establish *why* calling-convention pipes beat unconstrained LoRA at matched parameter budgets—proving a $(1+\rho)/2\times$ FFN rank-per-parameter advantage and a **$Q$-$K$-$V$ Congruence vs. Bilinear Re-Indexing** $2\times 2$ regime crossover across `Qwen2.5-1.5B` and `DistilGPT-2`—and show via a subspace-geometry audit that trained pipes operate by **loss-curvature nonlinear regime steering** (flipping 2.9%–4.3% of frozen GELU gates while steering away from $H_{c(l)}$ in $\ell_2$ cosine) rather than rigid coordinate rotation. We also document rigorous negative results—including closed-form $\ell_2$ zero-backprop alignment, depth-wise Attention Residuals (`AttnRes`) on looped $S_5$, step-0 unaligned routing, proximal-$\ell_1$ rank shrinkage, step-1 straight-through Top-$k$ training, and naive endpoint-unprotected looping.

**Keywords:** Transformers, Cored Stored Topology, Continual Learning, Parameter-Efficient Fine-Tuning, Post-Hoc Model Compression, Core Folding, Calling-Convention Pipes, Looped Transformers, Latent Depth Extension.

---

## 1. Introduction

A standard Transformer conflates two orthogonal objects inside every parameter tensor: **computational primitives** (attention heads that perform content-addressed lookup, copy, induction, or local aggregation; feed-forward slices that compute nonlinear feature maps) and **execution topology** (which layer depth invokes which primitive, in what order, and in what residual-stream coordinate basis).

This coupling imposes three structural walls across modern deep learning:

1. **The Continual-Adaptation Wall:** Updating shared Transformer weights causes catastrophic forgetting. Freezing a pretrained backbone and adding per-task adapters such as LoRA (Hu et al., 2022) guarantees zero forgetting, but permanently locks every frozen attention head and FFN block to its original layer index. Whenever a new task requires applying an existing primitive at a *different* depth, reordering operations, or iterating a circuit more times than the base model's depth, fixed-depth LoRA hits a hard expressivity ceiling.
2. **The Post-Hoc Compression Wall:** Structured pruning methods drop entire layers (ShortGPT; Men et al., 2024) or shrink width at every layer, destroying either sequential depth or per-layer capacity. Conversely, naive cross-layer weight tying (post-hoc ALBERT-style sharing) fails catastrophically on pretrained Transformers because different layers operate in rotated residual-stream bases.
3. **The Serial-Depth Wall of Pretrained PEFT:** Theoretical and empirical results show that fixed-depth causal Transformers hit a hard serial computation ceiling on $\text{NC}^1$-complete state-tracking and multi-hop reasoning tasks unless aided by chain-of-thought decoding tokens (Merrill & Sabharwal, 2024; Liu et al., 2023; Sanford et al., 2024). Existing PEFT methods cannot expand a frozen pretrained model's effective latent depth without adding new layers or perturbing base capabilities.

**Core Idea — Cored Stored Topology (CST).** We resolve all three limitations with a single architectural abstraction: separate a compact, depth-agnostic **Core** ($\mathcal{C}_A, \mathcal{C}_F$) of reusable attention and FFN primitives from lightweight, task- or regime-specific **Stored Topologies** ($\mathcal{T}_m$). A Stored Topology specifies:
* an arbitrary virtual depth sequence $L'$ (allowing $L' = L$ for cross-depth folding, $L' < L$ for fast paths, or $L' > L$ for zero-Core-weight latent depth extension);
* sparse edges connecting each depth $l \in \{1, \dots, L'\}$ to a subset of Core units with learned scalar edge gates $g_{l, u}$; and
* low-rank **calling-convention adapters**—either residual-stream input/output pipes ($P_{\text{in}} = I + U V^\top$, $P_{\text{out}}$) or per-depth QKV/FFN adapters—that translate the residual stream at depth $l$ into the coordinate convention expected by a frozen Core unit trained at another depth or task.

Crucially, **every existing pretrained Pre-LN Transformer is already a CST with a block-diagonal identity topology $\mathcal{T}_0$**. Converting a pretrained LLM into CST is exact to machine precision (`max_abs_diff = 0.0` in `bf16` on `Qwen2.5-1.5B`; `<1e-4` in `fp32` on `GPT-2`), requires zero retraining, and unlocks post-hoc cross-depth compression (**Core Folding**) and **Zero-Core-Weight Depth Extension** while guaranteeing bit-exact preservation of the original model on $\mathcal{T}_0$.

**Summary of Contributions.**
1. **Architecture & Exact Algebra (§3):** We formalize Atomic CST with depth-agnostic single heads and FFN slices, derive exact post-LayerNorm algebraic fusion for per-edge $P_{\text{in}}$ and $P_{\text{out}}$ (eliminating $[B, M, T, d]$ activation blowup), establish bit-exact lossless conversion of GPT-2 and modern GQA+RoPE+SwiGLU LLMs (`Qwen2.5-1.5B`), and introduce training-loss-only atomic provisioning with 2-stage warmup-prune sparse training and post-convergence Top-$k$ locking.
2. **First-Principles Mechanism Audit (§4):** On a hardened all-dynamic attention suite where random frozen Cores score at chance (`14.2%`), we isolate each component individually—proving that input-only calling-convention pipes ($P_{\text{in}}$) outperform output-only, scalar-only, and paired pipes in from-scratch reuse, while documenting clear negative results on step-0 unaligned routing, proximal-$\ell_1$ rank shrinkage, and step-1 straight-through Top-$k$ training.
3. **Continual Learning Across Algorithmic & Vision Regimes (§5):** Across 16 sequential dynamic-attention tasks (`Suite E`, 3 seeds) and 10 sequential `Split-CIFAR-100` ViT tasks trained from scratch without replay (3 seeds), CST beats both `LoRA` and `Independent` models on compositional attention (`98.64%` vs `82.43%` / `92.75%` at `9.8×` compression) and strictly Pareto-dominates the `LoRA-r2/r4/r8` frontier on vision down to `1.31M` total parameters.
4. **Pretrained LLM Core Folding & Zero-Core-Weight Depth Extension (§6–§7):** We prove on real pretrained `GPT-2 (124M)`, `DistilGPT-2 (82M)`, and `Qwen2.5-1.5B (1.54B)` that CST enables (i) **50%–75% Post-Hoc Core Folding** where frozen-Core pipes beat full fine-tuning of matched layers on GPT-2 and beat parameter-matched 7-matrix LoRA on Qwen2.5-1.5B, and (ii) **Zero-Core-Weight Depth Extension** ($6\text{L} \to 18\text{L}$) that breaks the 6-layer Full-FT serial depth wall by +30.9% on deep $S_5$ state tracking and generalizes to natural-language multi-hop entity QA with bit-exact base LM retention.

---

## 2. Related Work

**Parameter-Efficient & Continual Adaptation.** Adapter modules (Houlsby et al., 2019), LoRA (Hu et al., 2022), InfLoRA (Liang & Li, 2024), and prompt-based continual learners (L2P, CODA-Prompt; Wang et al., 2022; Smith et al., 2023) prevent forgetting by freezing a pretrained backbone and adding per-task residual parameters. All keep the base network's layer topology fixed. Modular continual networks such as Progressive Neural Networks (Rusu et al., 2016), PathNet (Fernando et al., 2017), and MNTDP (Veniat et al., 2021) search over whole-layer modules rather than atomic attention heads / FFN slices equipped with calling-convention subspace translators.

**Cross-Layer Weight Sharing & Looped Transformers.** ALBERT (Lan et al., 2020), Universal Transformers (Dehghani et al., 2019), Looped Transformers (Giannou et al., 2023; Yang et al., 2024), MoEUT (Csordás et al., 2024), and Relaxed Recursive Transformers (Bae et al., 2024) share weights across depths during *pretraining* or convert models via heavy continual pretraining. In contrast, CST decouples arbitrary sub-layer atomic primitives from per-depth stored topologies, introduces exact algebraically fused calling-convention pipes ($P_{\text{in}}/P_{\text{out}}$) as cross-depth change-of-basis translators, and demonstrates both **post-hoc frozen-Core folding** (requiring only ~1% trainable parameters and 1 epoch on WikiText-2) and **zero-Core-weight latent depth extension** without altering the base model's behavior on $\mathcal{T}_0$.

**Generalized Residual Connections, Dynamic Depth Routing & Inference-Time Recurrence.** Recent architectures also generalize rigid sequential skip connections: Hyper-Connections (Zhu et al., 2025), Manifold-Constrained Hyper-Connections (mHC; Xie et al., 2025), DeepCrossAttention (DCA; Heddes et al., 2025), and Attention Residuals (AttnRes; Chen et al., 2026) replace uniform residual addition with multi-stream mixing or depth-wise attention over *prior layer activations* during pretraining, while keeping layer weights pinned to fixed depths. Likewise, Mixture-of-Depths (MoD; Raposo et al., 2024) and Mixture-of-Recursions (MoR; Bae et al., 2025) route *tokens* dynamically across layers or recursion steps to save FLOPs, and Recirculation (Mozer et al., 2026) leaks deep-layer activations back into shallower layers of a frozen LLM at inference time. Whereas these approaches route *activations or tokens* across fixed or co-trained stacks, CST decouples the *weight primitives themselves* into a depth-agnostic Core with explicit low-rank subspace translators ($P_{\text{in}}, P_{\text{out}}$)—unlocking post-hoc 50%–75% frozen-Core compression, zero-forgetting multi-topology continual learning, and zero-Core-weight depth extension, all orthogonal to and composable with depth-wise residual or token routing.

**Structured LLM Compression.** Layer-dropping approaches such as ShortGPT (Men et al., 2024), SLEB (Song et al., 2024), and LaCo (Yang et al., 2024) remove or merge layers by reducing depth $L' < L$, while width-pruning methods (LLM-Pruner, SliceGPT; Ma et al., 2023; Ashkboos et al., 2024) shrink per-layer dimensions. CST **Core Folding** preserves *both* full execution depth $L$ and full per-layer width while cutting Core weights by 50%–75%, absorbing cross-depth coordinate drift into low-rank pipes.

**Serial Depth Limits of Transformers.** Merrill & Sabharwal (2024), Liu et al. (2023), and Sanford et al. (2024) establish that fixed-depth Transformers face hard circuit-depth ceilings on non-solvable automata ($S_5$) and serial multi-hop tasks without chain-of-thought tokens. Our Depth Extension study directly leverages these benchmarks to show that a converted frozen 6-layer LLM can surpass its own 6-layer Full-FT ceiling via latent CST depth extension.

---

## 3. Cored Stored Topology (CST)

**Key Definitions and Terminology.**
* **Core ($\mathcal{C}_A, \mathcal{C}_F$):** Flat, depth-agnostic pool of reusable atomic attention heads (or GQA KV-groups) and FFN slices shared across depths and tasks.
* **Stored Topology ($\mathcal{T}_m$):** Lightweight task- or execution-mode graph specifying virtual depth $L'$, per-depth normalizations, active Core unit sets, learned scalar edge gates, and calling-convention adapters.
* **Calling-Convention Pipes ($P_{\text{in}}, P_{\text{out}}$):** Low-rank residual-stream translators $P(h) = h + (h V) U^\top$ ($r \ll d$) that adapt activations at depth $l$ to the subspace convention expected by a Core unit trained at another depth or task (`NoPin` denotes $P_{\text{in}} = P_{\text{out}} = I$).
* **Post-Hoc Core Folding:** Retaining $K < L$ pretrained Core layers (`ProtEnds`: boundary layers $l \in \{0, L-1\}$ protected) while preserving full execution depth $L' = L$ via calling-convention pipes.
* **Zero-Core-Weight Depth Extension:** Expanding virtual depth $L' > L$ on a frozen pretrained model by looping middle Core layers with lightweight per-depth adapters, adding zero new Core weights while keeping $\mathcal{T}_0$ bit-exact.
* **Dense Routing (`AllOpen`) vs. Top-$k$ Locking:** Training over all active Core units at every depth during exploration (`AllOpen`), vs. fixing strictly $k$ edges per depth at convergence for constant $\mathcal{O}(L \cdot k)$ inference latency.
* **Block Influence ($\text{BI}_l$):** Layer-transformation score $\text{BI}_l = 1 - \mathbb{E}[\cos(x_l, x_{l+1})]$ (Men et al., 2024).

### 3.1 Atomic Core & Cross-Depth Stored Topology

A CST Transformer consists of two decoupled components:
1. **Depth-Agnostic Atomic Core ($\mathcal{C}_A, \mathcal{C}_F$):**
   * An attention pool $\mathcal{C}_A = \{A_1, \dots, A_{M_A}\}$ of atomic single-head (or GQA KV-group) attention operators, each owning $(W_Q^{(u)}, W_K^{(u)}, W_V^{(u)}, W_O^{(u)})$ of head dimension $d_h$.
   * An FFN pool $\mathcal{C}_F = \{F_1, \dots, F_{M_F}\}$ of atomic FFN slices (standard GELU or gated SwiGLU) of slice width $d_s$.
2. **Stored Topology ($\mathcal{T}_m$):** For each task or execution mode $m$, a lightweight graph specifying virtual depth $L'$, per-depth LayerNorms/RMSNorms $(\text{LN}_l^{(1)}, \text{LN}_l^{(2)})$, active unit index sets $\mathcal{I}_l^A \subseteq [M_A]$ and $\mathcal{I}_l^F \subseteq [M_F]$ ($|\mathcal{I}_l| = k$), scalar gates $g_{l, u}$, and low-rank calling-convention pipes $(U_{l, u}, V_{l, u})$:
   $$x_{l+1/2} = x_l + \sum_{u \in \mathcal{I}_l^A} g_{l, u}\, P_{\text{out}}^{(l,u)}\!\Bigl(A_u\!\bigl(P_{\text{in}}^{(l,u)}(\text{LN}_l^{(1)}(x_l))\bigr)\Bigr), \qquad P_{\text{in}}^{(l,u)}(h) = h + (h V_{l, u}) U_{l, u}^\top$$
   and analogously for $\mathcal{I}_l^F$. Because all Core units consolidated from prior tasks (or from a pretrained backbone) are strictly frozen—enforced bit-exactly via weight snapshots against optimizer weight decay—multiple topologies $\mathcal{T}_0, \mathcal{T}_1, \dots, \mathcal{T}_M$ coexist on one Core with **mathematically zero interference (`0.00%` forgetting)**.

### 3.2 Exact Algebraic Post-LN Fusion

Naively computing distinct per-edge input pipes $P_{\text{in}}^{(l, u)}(h)$ for $k$ active units materializes a $[B, k, T, d]$ activation tensor, creating severe memory overhead at scale. Because $P_{\text{in}}^{(l, u)}$ sits immediately after LayerNorm and before each Core unit's linear projections $W^{(u)} \in \{W_Q^{(u)}, W_K^{(u)}, W_V^{(u)}, W_{\text{up}}^{(u)}\}$, we fuse the low-rank correction algebraically:
$$\bigl(h + (h V_{l, u}) U_{l, u}^\top\bigr) W^{(u)} = \underbrace{h W^{(u)}}_{\text{single batched GEMM}} + \underbrace{(h V_{l, u})}_{[B T, r]} \underbrace{(U_{l, u}^\top W^{(u)})}_{[r, d_{\text{unit}}]}$$
Likewise, per-edge output pipes fuse cleanly into $W_O^{(u)}$ (or $W_{\text{down}}^{(u)}$):
$$\bigl(a_u W_O^{(u)}\bigr) V_{\text{out}}^{(l,u)} U_{\text{out}}^{(l,u)\top} = \bigl(a_u (W_O^{(u)} V_{\text{out}}^{(l,u)})\bigr) U_{\text{out}}^{(l,u)\top}$$
Both identities never allocate $[B, k, T, d]$ tensors and match explicit per-unit computation to `<1e-11` relative error in `float64` (verified in `tests/test_pretrained_cst.py`).

### 3.3 Exact Lossless Conversion of Pretrained Transformers

Any standard $L$-layer Pre-LN Transformer decomposes **bit-for-bit** into a CST:
* Multi-head attention at layer $l$ is already an exact sum $\sum_{h=1}^H \text{Head}_{l,h}(\text{LN}_l^{(1)}(x))$ (plus per-depth output bias $b_O^{(l)}$); GQA models preserve exact KV-cache memory by grouping heads at the KV-group granularity (or layer-block granularity).
* Both standard GELU MLPs and gated SwiGLU MLPs decompose additively across hidden neurons into slices of width $d_s$.
* Initializing $\mathcal{T}_0$ with block-diagonal indices $\mathcal{I}_l = \{l H, \dots, (l+1)H - 1\}$, gates $g_{l,u} = 1$, and $U = 0$ ($P_{\text{in}} = P_{\text{out}} = I$) yields $f_{\text{CST}}(x; \mathcal{C}, \mathcal{T}_0) \equiv f_{\text{pretrained}}(x)$ with **zero accuracy drop** (`max_abs_diff < 1e-4` in `fp32` on GPT-2; `max_abs_diff = 0.0` in `bf16` on `Qwen2.5-1.5B`).

### 3.4 Continual Provisioning & Sparse Training Lifecycle (From-Scratch CST)

For continual learning from scratch:
1. **Training-Loss-Only Atomic Provisioning:** Starting from frozen Core units, a new task allocates 1 atomic head or FFN slice only when its *training* cross-entropy plateaus (zero validation peeking), selecting attention vs. FFN by residual gradient energy and dropping any provisioned unit whose leave-one-out ablation raises training loss by `< 1%`.
2. **2-Stage Warmup-Prune + Post-Convergence Top-$k$ Lock:** Because step-1 hard Top-$k$ straight-through training suffers gradient starvation (§4), we warm up over active Core units for a brief window (e.g., 6 epochs on CIFAR-100), prune to Top-$2k$ during main training (cutting ViT training time by `1.6×–1.8×`), and lock to strictly Top-$k$ edges per depth at convergence, guaranteeing constant $\mathcal{O}(L \cdot k)$ inference latency and per-task topology storage as $M \to \infty$.

---

## 4. Isolated First-Principles Mechanism Audit (`Suite D`)

Before scaling, we audited every design choice on a hardened 6-task **all-dynamic content-addressed attention suite (`Suite D`)** where fixed-position shortcuts are removed and a frozen random Core achieves only **`14.2%`** (near chance). Across 3 seeds (`probe_mechanisms.py`, `probe_cb_postgrok.py`):
* **Calling-convention ablation:** Input-only pipes (`P_in`, `r=2`) significantly outperform `ScalarOnly`, `OutputOnly`, and even `Paired I/O` in from-scratch multi-hop reuse—acting as call-site argument marshaling into frozen Q/K/V subspaces (e.g., reflecting token coordinates to reuse a forward pointer head as a reverse pointer head).
* **Cross-depth mutability beats fixed depth:** Allowing depth-agnostic head/slice reuse across depths breaks fixed-depth `LoRA`'s ceiling on depth-reordered tasks.
* **Documented Negative Results (Retained Transparently):**
  1. *Step-0 unaligned counterfactual routing* underperformed dense routing (`AllOpen`) and `RandomTop2` because unaligned frozen units (`P_in = I`) are scored in the wrong input basis.
  2. *Mid-training hard rank/edge pruning & unguarded proximal-$\ell_1$ rank shrinkage* disrupted delayed generalization (grokking) or collapsed sharp algorithmic cliffs, failing to beat fixed low rank ($r=2$–$4$).
  3. *Explicit Procrustes deduplication* proved unnecessary once atomic provisioning + ablation pruning kept the Core compact.
  4. *Step-1 Straight-Through Top-$k$ (`ST_Top4`)* collapsed to `28%–44%` due to gradient starvation of unselected units, motivating our 2-stage warmup-prune schedule.
* **Unstructured IID Control (`Suite C`, 3 seeds):** `DA-CST` scores **99.84% ± 0.11%** vs. `Standard-4L` **99.75% ± 0.09%**, confirming zero penalty on non-modular IID tasks.

---

## 5. From-Scratch Continual Learning: Algorithmic Attention & Vision

### 5.1 Long-Horizon Dynamic-Attention Scaling (`Suite E`, 16 Tasks, Zero Replay, 3 Seeds)

We evaluate 16 sequential multi-hop content-addressed pointer-chasing and conditional state-update tasks (`E00..E15`, $T=16$, zero replay; `ep90` = median epochs to reach 90% accuracy; Figure 1: `results/fig1_suite_e_scaling.png`):

| Method | 16-Task Acc (3 seeds) | Forgetting | Active Params | Core Units (H / S) | Median `ep90` (% solved) | Inf Latency ($T_1 \to T_{15}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `LoRA-Frozen-r16` | `82.43% ± 2.26%` | `0.00%` | `2,005k` | fixed 4L | `52.0` (`73%`) | — |
| `Independent-16x` | `92.75% ± 1.20%` | `0.00%` | `8,483k` | 16 × 4L | `34.0` (`90%`) | — |
| `CST-SharedDepth-Top6` | `55.53% ± 24.63%` | `0.00%` | `1,076k` | `28.7 / 19.3` | `26.0` (`46%`) | `1.50 → 1.51 ms` |
| **`CST-FusedEdge-Top6`** | **`98.64% ± 0.98%`** | **`0.00%`** | **`867k`** *(9.8× smaller)* | **`15.7 / 12.0`** *(459k Core)* | **`22.0` (`98%`)** | **`1.77 → 1.73 ms`** |

* **Beats both `LoRA-r16` (+16.2%) and `Independent-16x` (+5.9%)** via genuine positive forward transfer (`1.55×` faster convergence to 90% accuracy).
* **Sub-linear Core saturation:** Over 16 tasks, the Core grows from `8H/8S` (`268k`) at $M=1$ to just **`15.7H/12.0S`** (`459k` Core + `408k` topologies = `867k`) at $M=16$—smaller than a single 4-layer Transformer (`16H/16S`), adding only `+0.51` heads and `+0.27` slices per task—while inference latency remains strictly flat (`1.77 → 1.73 ms`).
* **Why `SharedDepth` fails on `Suite E` (`55.5%`):** Concurrent heads at the same depth require *distinct* input subspaces (`P_in`) to read different arguments simultaneously.

### 5.2 Real-World Continual Vision (`Split-CIFAR-100 ViT`, 10 Tasks, From Scratch, Zero Replay, 3 Seeds)

We train 6-layer Vision Transformers (`d=192`, 6 heads/layer, `bf16`, 40 ep/task) from scratch across 10 sequential 10-class CIFAR-100 tasks, evaluating both Task-Incremental Learning (**TIL**) and Task-Agnostic 100-Way Class-Incremental Learning (**CIL**, no `task_id` at test time, routed via minimum logit entropy; Figure 2: `results/fig2_vit_cifar100.png`):

| Method | 10-Task TIL (3 seeds) | Forgetting | 100-Way CIL (no `task_id`) | Active Params | Core (H / S) | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Standard-ViT-Seq` | `25.56% ± 0.54%` | `53.89%` | `8.50% ± 0.30%` | `1.82M` | 6L (`36/36`) | `64.5s` |
| `EWC-ViT` | `29.85% ± 0.64%` | `49.26%` | `8.80% ± 0.19%` | `1.82M` | 6L (`36/36`) | `105.6s` |
| `LoRA-Frozen-ViT-r2` | `68.71% ± 0.60%` | `0.00%` | `23.32% ± 0.12%` | `2.07M` | 6L (`36/36`) | `64.0s` |
| `LoRA-Frozen-ViT-r4` | `69.41% ± 0.63%` | `0.00%` | `23.32% ± 0.09%` | `2.32M` | 6L (`36/36`) | `63.8s` |
| `LoRA-Frozen-ViT-r8` | `69.66% ± 0.58%` | `0.00%` | `23.33% ± 0.14%` | `2.82M` | 6L (`36/36`) | `73.2s` |
| `Independent-10x-ViT` | `72.12% ± 0.34%` | `0.00%` | `25.35% ± 0.33%` | `18.24M` | 10 × 6L | `67.1s` |
| **`CST-ViT-Fused-r4-WarmupSparse`** | **`69.92% ± 0.88%`** | **`0.00%`** | **`24.25% ± 0.15%`** | **`1.98M`** | **`18.0 / 18.0`** | `226.9s` |
| **`CST-ViT-Shared-r8-WarmupSparse`** | **`69.38% ± 0.12%`** | **`0.00%`** | **`23.39% ± 0.42%`** | **`1.31M`** | **`18.0 / 18.0`** | `176.7s` |

* **Regime contrast & Pareto dominance:** On hierarchical natural vision where tasks share a similar depth structure, fixed-depth LoRA does not hit a depth-reordering bottleneck; nevertheless, CST **strictly Pareto-dominates the entire `LoRA-r2/r4/r8` frontier** on both TIL and 100-way CIL (`69.92% / 24.25%` at `1.98M`, smaller than `LoRA-r2`), and `CST-ViT-Shared-r8-WarmupSparse` holds all 10 tasks in **`1.31M` parameters** (**28% smaller than a single 6-layer ViT**, **13.9× smaller than `Independent-10x`**) while cutting training time by `1.83×` vs. `AllOpen`.

---

## 6. Post-Hoc Cross-Depth Core Folding on Pretrained LLMs

Converting a pretrained LLM into CST enables **Core Folding**: retaining a subset of $K < L$ Core layers (50%–75% weight compression) while keeping all $L$ execution depths intact via calling-convention pipes ($P_{\text{in}}, P_{\text{out}}$) that absorb cross-depth residual-stream rotation.

### 6.1 Pretrained GPT-2 (124M, 12L) on WikiText-2 (3 Seeds)

All methods receive the exact same 1-epoch (`600` steps × `4096` tokens) WikiText-2 recovery budget (Figure 3: `results/fig3_gpt2_core_folding.png`):

| Regime & Method | Body Params | Trainable | WikiText-2 Test PPL (↓) | Inf Latency |
| :--- | :---: | :---: | :---: | :---: |
| *Uncompressed `GPT2-12L-ZeroShot`* | `85.06M` | `0` | `43.69` | `15.3 ms` |
| **50% Joint FT:** `WidthPrune-50%-12L` | `42.56M` | `42.56M` | `58.01 ± 0.07` | `11.1 ms` |
| **50% Joint FT:** `LayerDrop-ShortGPT-6L` | `42.53M` | `42.53M` | `54.00 ± 0.03` | `10.5 ms` |
| **50% Joint FT:** `LayerDrop-Matched6L` *(same 6L)* | `42.53M` | `42.53M` | `42.55 ± 0.04` | `10.7 ms` |
| **50% Joint FT:** `CoreFold-ProtEnds-NoPin` | `42.56M` | `42.56M` | `39.47 ± 0.02` | `17.8 ms` |
| **50% Joint FT:** **`CoreFold-ProtEnds-Paired-Match`** | **`42.56M`** | `42.56M` | **`39.34 ± 0.02`** | `18.3 ms` |
| **50% Frozen Core:** `Frozen-LayerDrop-Matched6L` | `42.53M` | `0.03M` | `62.93 ± 0.00` | `10.7 ms` |
| **50% Frozen Core:** `Frozen-CoreFold-NoPin` | `42.56M` | `0.06M` | `54.42 ± 0.06` | `18.1 ms` |
| **50% Frozen Core:** `Frozen-CoreFold-Pin-r32` | `43.74M` | `1.24M` | `41.33 ± 0.05` | `19.1 ms` |
| **50% Frozen Core:** `Frozen-CoreFold-Pout-r32` | `43.74M` | `1.24M` | `41.23 ± 0.02` | `19.0 ms` |
| **50% Frozen Core:** **`Frozen-CoreFold-Paired-r16`** | `43.74M` | **`1.24M`** | **`40.80 ± 0.09`** | `20.0 ms` |
| **75% Extreme (3L Core):** `WidthPrune-75%-12L` | `21.31M` | `21.31M` | `149.03 ± 0.87` | `8.7 ms` |
| **75% Extreme (3L Core):** `LayerDrop-3L` *(same 3L)* | `21.27M` | `21.27M` | `97.54 ± 0.13` | `7.1 ms` |
| **75% Extreme (3L Core):** `CoreFold-3to12-NoPin` | `21.31M` | `21.31M` | `91.51 ± 0.30` | `18.8 ms` |
| **75% Extreme (3L Core):** **`CoreFold-3to12-Paired-Match`** | **`21.31M`** | `21.31M` | **`82.85 ± 1.57`** | `19.4 ms` |

Leaving all 6 kept Core layers **100% frozen** and training only `1.24M` paired pipes (`40.80` PPL) cuts **-13.62 PPL** vs. `Frozen-CoreFold-NoPin` (`54.42`) and **outperforms full fine-tuning (`42.53M` trainable) of the exact same 6 layers** (`42.55`). At 75% compression (3 Core layers across 12 depths, strictly `21.31M`), `CoreFold-3to12-Paired-Match` beats `NoPin` by `-8.66` PPL, `LayerDrop-3L` by `-14.69` PPL, and `WidthPrune-75%` by `-66.18` PPL.

### 6.2 Scaling to Modern 1.5B GQA/RoPE/SwiGLU LLM (`Qwen2.5-1.5B`, WikiText-2, 3 Seeds)

To verify that CST Core Folding scales cleanly beyond GPT-2 to modern architectures with Grouped-Query Attention (12Q/2KV), Rotary Position Embeddings (RoPE), RMSNorm, and SwiGLU, we losslessly convert `Qwen/Qwen2.5-1.5B` (`28L`, `1,310.4M` Transformer body, verified `max_abs_diff = 0.0` in `bf16`) and evaluate **Frozen-Core 50% (14 Core layers) and 64% (10 Core layers) Folding** against ShortGPT, matched LayerDrop, and **exact trainable-parameter-matched 7-matrix LoRA** (`q, k, v, o, gate, up, down`) over the exact same frozen layers (`400` recovery steps × `4096` tokens on WikiText-2, 3 seeds; Figure 5A: `results/fig5_qwen15b_and_nl_multihop.png`):

| Regime & Method (0 Core Updates) | Body Params | Trainable | WikiText-2 Test PPL (↓) | Inf Latency |
| :--- | :---: | :---: | :---: | :---: |
| *Uncompressed `Qwen2.5-1.5B-ZeroShot-28L`* | `1,310.4M` | `0` | `15.12` | — |
| **50% (14 Core L):** `Frozen-CoreFold-14to28-NoPin` | `655.3M` | `0.09M` | `93.14 ± 0.19` | `58.7 ms` |
| **50% (14 Core L):** `Frozen-LayerDrop-Matched14L` | `655.2M` | `0.04M` | `85.36 ± 0.18` | `33.5 ms` |
| **50% (14 Core L):** `Frozen-LayerDrop-ShortGPT-14L` | `655.2M` | `0.04M` | `77.66 ± 0.11` | `33.9 ms` |
| **50% (14 Core L):** `Frozen-CoreFold-14to28-Pin-r64` | `666.3M` | `11.10M` | `32.38 ± 0.23` | `60.7 ms` |
| **50% (14 Core L):** `Frozen-CoreFold-14to28-Pout-r64` | `666.3M` | `11.10M` | `32.05 ± 0.09` | `60.4 ms` |
| **50% (14 Core L):** `Frozen-LayerDrop-Matched14L-LoRA` *(r=19, 7 matrices)* | `666.2M` | `11.01M` | `32.07 ± 0.03` | `41.7 ms` |
| **50% (14 Core L):** `Frozen-CoreFold-14to28-DecoupledQKV-r21` | `666.1M` | `10.93M` | `31.78 ± 0.05` | `64.7 ms` |
| **50% (14 Core L):** **`Frozen-CoreFold-14to28-Paired-r32`** | `666.3M` | `11.10M` | **`31.27 ± 0.20`** | `60.9 ms` |
| **64% (10 Core L):** `Frozen-CoreFold-10to28-NoPin` | `468.1M` | `0.09M` | `182.30 ± 0.69` | `58.5 ms` |
| **64% (10 Core L):** `Frozen-CoreFold-10to28-DecoupledQKV-r21` | `478.9M` | `10.93M` | `41.95 ± 0.09` | `65.1 ms` |
| **64% (10 Core L):** `Frozen-LayerDrop-Matched10L-LoRA` *(r=27, 7 matrices)* | `479.1M` | `11.16M` | `41.90 ± 0.01` | `32.0 ms` |
| **64% (10 Core L):** **`Frozen-CoreFold-10to28-Paired-r32`** | `479.1M` | **`11.10M`** | **`41.03 ± 0.17`** | `63.2 ms` |

Across all three seeds, coupled `Paired-r32` calling-convention pipes drop frozen-Core perplexity by **-61.87 PPL** at 50% compression (`93.14 → 31.27`) and **-141.27 PPL** at 64% compression (`182.30 → 41.03`), outperforming both 7-matrix LoRA (`32.07` / `41.90`) and lower-rank `DecoupledQKV-r21` (`31.78` / `41.95`)—confirming the in-distribution half of the $Q$-$K$-$V$ Congruence Bound (preserving Q-K congruence lets you allocate $1.5\times$ higher rank per pipe).

---

## 7. Zero-Core-Weight Depth Extension on Frozen Pretrained LLMs

### 7.1 Breaking the 6-Layer Ceiling on $\text{NC}^1$-Complete State Tracking (`DistilGPT-2`, 3 Seeds)

On the 32-step 5-Cup $S_5$ Shell Game (`6,000` steps, 3 seeds; Figure 4: `results/fig4_distilgpt2_depth_ext.png`), we extend official 6-layer `distilgpt2` (`42.5M` body) to $L'=12$ and $L'=18$ virtual depths by looping only middle Core layers `[1..4]` (protecting high-BI endpoints `L0` and `L5`), with zero new Core weights (training only lightweight per-depth adapters) and bit-exact WikiText-2 retention on $\mathcal{T}_0$:

| Method | Depth $L'$ | Trainable | Overall | Steps 1–8 | **Steps 9–16** | **Steps 17–24** | Steps 25–32 | Base WT2 PPL ($\mathcal{T}_0$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CST-DepthExt-12L-RandomCore` *(Control)* | 12 | `2.40M` | `35.5% ± 1.7%` | `76.4%` | `24.1% ± 1.7%` | `20.3% ± 0.1%` | `21.3%` | n/a |
| `CST-DepthExt-12L-NoPin` | 12 | `0.04M` | `42.1% ± 0.4%` | `92.2%` | `34.8% ± 0.9%` | `20.5% ± 0.4%` | `20.7%` | `66.56` |
| `DistilGPT2-LoRA-r32-6L` | 6 | `2.38M` | `52.7% ± 0.4%` | `99.4%` | `65.1% ± 1.1%` | `24.9% ± 0.5%` | `21.3%` | `66.55` |
| `DistilGPT2-FullFT-6L` | 6 | `42.53M` | `55.2% ± 0.2%` | `99.6%` | `71.4% ± 0.4%` | `28.2% ± 0.3%` | `21.5%` | `33.8M` *(collapsed)* |
| `CST-DepthExt-12L-Paired-r32` *(fair lr=5e-4)* | 12 | `2.40M` | `61.9% ± 1.1%` | `100.0%` | `86.0% ± 1.8%` | `39.5% ± 2.1%` | `22.3%` | `66.56` |
| `CST-DepthExt-12L-LoRA-r16` | 12 | `2.40M` | `63.6% ± 1.9%` | `99.9%` | `88.4% ± 2.9%` | `43.5% ± 4.2%` | `22.7%` | `66.56` |
| **`CST-DepthExt-12L-DecoupledPipes-r21`** | **12** | **`2.36M`** | **`66.4% ± 0.8%`** | `99.9%` | **`90.2% ± 0.8%`** | **`50.1% ± 2.4%`** | `25.3%` | **`66.56`** *(exact)* |
| `CST-DepthExt-18L-LoRA-r10` | 18 | `2.27M` | `70.5% ± 2.1%` | `100.0%` | `95.2% ± 1.9%` | `59.1% ± 4.9%` | `27.7%` | `66.56` |
| **`CST-DepthExt-18L-DecoupledPipes-r14`** | **18** | `2.38M` | **`70.6% ± 4.5%`** | `100.0%` | **`93.6% ± 4.3%`** | **`59.9% ± 10.5%`** | **`28.9%`** | **`66.56`** *(exact)* |

* **Pure calling-convention pipes unify all CST regimes:** Rectifying `Paired-r32` to the matched `lr=5e-4` raises it from the v1 over-stepped `lr=1.5e-3` artifact (`48.7%`) to **`61.9%`** (already beating `FullFT-6L` by `+6.7%`). Decoupling $(P_Q, P_K, P_V)$ lifts 12L pure calling pipes to **`66.4%`** (`17–24: 50.1%`, strictly beating `12L-LoRA-r16` across all 3 seeds), and 18L `DecoupledPipes-r14` reaches **`70.6%`** (`17–24: 59.9%`, `+31.7%` over Full-FT; best seed `76.8%` overall / `74.7%` on steps 17–24) with zero LoRA and exact WikiText-2 retention.
* **The `RandomCore` control (`35.5%`, `17–24: 20.3%`)** confirms that frozen pretrained DistilGPT-2 Core weights provide essential computational structure—the `2.4M` adapters cannot solve deep serial tracking alone.

### 7.2 Natural-Language Multi-Hop Entity-State QA (Zero-CoT Single Forward Pass, 3 Seeds)

To verify that Zero-Core-Weight Depth Extension transfers from dense token-level tracking to authentic natural-language reading comprehension with **zero intermediate supervision and zero chain-of-thought tokens**, we evaluate `DistilGPT-2` on English swap stories (*"Eve has the key. Dave swaps with Alice. Bob swaps with Eve... Question: Who has the key? Answer:"*), training strictly on the single answer token after `"Answer:"` across variable story depths $K \in [1, 20]$ and evaluating held-out accuracy at $K \in \{4, 8, 12, 16, 20\}$ (`320` unseen stories per depth, `4,500` steps, 3 seeds; Figure 5C: `results/fig5_qwen15b_and_nl_multihop.png`):

| Method | Depth $L'$ | Trainable | Mean ($K4$–$K20$) | **$K=4$** | **$K=8$** | **$K=12$** | $K=16$ | Base WT2 PPL ($\mathcal{T}_0$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CST-DepthExt-12L-RandomCore` *(Control)* | 12 | `2.40M` | `21.0% ± 0.7%` | `25.6% ± 1.7%` | `20.3% ± 0.4%` | `20.8% ± 2.8%` | `19.2%` | n/a |
| `DistilGPT2-LoRA-r32-6L` | 6 | `2.38M` | `31.3% ± 2.0%` | `72.1% ± 7.9%` | `27.5% ± 1.2%` | `20.9% ± 1.1%` | `18.1%` | `66.55` |
| `DistilGPT2-FullFT-6L` | 6 | `42.53M` | `33.6% ± 1.5%` | `76.1% ± 5.9%` | `30.3% ± 1.4%` | `22.3% ± 0.8%` | `18.4%` | `46,862` *(collapsed)* |
| `CST-DepthExt-12L-DecoupledPipes-r21` | 12 | `2.36M` | `43.9% ± 8.0%` | `89.7% ± 12.2%` | `53.4% ± 19.4%` | `33.4% ± 6.1%` | `22.3%` | `66.56` |
| `CST-DepthExt-12L-LoRA-r16` | 12 | `2.40M` | `46.2% ± 1.6%` | `97.9% ± 2.1%` | `59.9% ± 5.6%` | `31.8% ± 1.6%` | `20.7%` | `66.56` |
| `CST-DepthExt-18L-LoRA-r10` | 18 | `2.27M` | `47.1% ± 1.8%` | **`98.9% ± 0.4%`** | `63.5% ± 3.4%` | `32.6% ± 4.8%` | `21.7%` | `66.56` |
| **`CST-DepthExt-18L-DecoupledPipes-r14`** | **18** | `2.38M` | **`48.8% ± 3.0%`** | `98.4% ± 0.4%` | **`66.0% ± 8.1%`** | **`37.0% ± 5.9%`** | **`23.3%`** | **`66.56`** *(exact)* |

On authentic English multi-hop QA, the `RandomCore` sanity control sits at **pure random chance (`21.0%`)**, proving that pretrained English language circuits inside the frozen Core are strictly required. Extending depth from `6L → 18L` over that frozen Core with 100% pure calling-convention pipes (`CST-DepthExt-18L-DecoupledPipes-r14`) achieves the best mean accuracy (**`48.8%`**), $K=8$ (**`66.0%`**, `2.4×` LoRA-6L), and $K=12$ (**`37.0%`**, `+4.4%` over 18L-LoRA) while preserving base WikiText-2 bit-exactly (`66.56` vs `46,862` for Full-FT).

---

## 8. Mechanistic Anatomy of Calling-Convention Pipes & Loop Topology

Auditing `GPT-2`, `Qwen2.5-1.5B`, and `DistilGPT-2` (`results/pipe_mechanism_audit.json`, `results/depth_mechanism_ablation_3seeds.json`; Figure 6: `results/fig6_mechanism_anatomy.png`) reveals:
1. **Falsifying naive $\ell_2$ cross-depth rotation:** Adjacent frozen layers already share `0.946–0.971` raw cosine (`0.938–0.995` CKA) on `GPT-2` and `0.860–0.901` (`0.935–0.982` CKA) on `Qwen2.5-1.5B`. Closed-form $\ell_2$ alignment pipes fail zero-backprop (`249–428` PPL on GPT-2; `3,192–26,044` on Qwen2.5 vs. `40.80` / `31.27` trained). Across **6/6 trained folded GPT-2 layers**, $P_{\text{in}}$ actually *decreases* cosine similarity to $H_{c(l)}$ while saturating effective rank (`13.9–14.9 / 16`), learning near-orthogonal read/write subspaces (`skew = 0.71 ≈ 1/√2`), and flipping **`2.9%–4.3%`** of frozen GELU neuron gates—steering frozen nonlinearities along loss-curvature directions.
2. **3-seed calling-convention & topology ablations (`DistilGPT-2` 12L $S_5$, 3,000 steps, matched `~2.36M`, `lr=5e-4`):**
   * **`Decoupled-QKV-Pipes-r21` (`57.7% ± 1.5%`, `s9–16: 77.7%`) > `Paired-Residual-r32` (`54.8% ± 0.3%`, `69.2%`) > `PerDepth-LoRA-r16` (`51.7% ± 0.8%`, `62.6%`)** on every single seed—confirming the $Q$-$K$-$V$ Coupling Theorem.
   * **Interleaved Attn+FFN required:** Non-alternating `AttnOnly` (`50.6%`) and `FFNOnly` (`48.0%`) extra loops both degrade performance.
   * **Schedule invariance & negative `AttnRes` result:** Cyclic (`51.7%`) ≈ Local Stutter (`51.2%`); adding depth-wise Attention Residuals (`Topo-Cyclic+AttnRes-LoRA`: `52.6% ± 1.6%`) gives negligible gain at `2.2×` wall-clock cost.

---

## 9. Limitations, Negative Results & Trade-Offs

1. **Compute vs. Weight-Memory Trade-Off in Core Folding & Depth Extension:** Core Folding keeps full execution depth $L$ (matching original 12L/28L FLOPs while cutting model weights 50%–75%), which benefits VRAM- and memory-bandwidth-bound decoding rather than compute-bound prefill. Likewise, Depth Extension spends extra latent FLOPs ($L' > L$) in exchange for higher single-pass serial reasoning depth without chain-of-thought tokens or new Core weights.
2. **From-Scratch Training Overhead:** Although 2-stage warmup-prune training cuts ViT training time nearly in half (`343s → 177s`), from-scratch CST remains ~2.5×–3× slower to train than fixed-depth `LoRA` (`64s–73s`) because initial exploration sweeps over active Core units. Pretrained-to-CST conversion avoids this cost by anchoring at $\mathcal{T}_0$.
3. **Endpoint Protection in Pretrained Looping:** Re-invoking high-Block-Influence endpoint layers (e.g., GPT-2 Layer 0, `BI = 0.823`) at late depths degrades performance; Depth Extension and Core Folding both require protecting early/late boundary layers.
4. **Task-Agnostic CIL Routing:** On zero-replay Split-CIFAR-100 CIL, CST matches or slightly exceeds `LoRA` and approaches `Independent-10x` (`24.25%` vs `25.35%`), but inherits the standard entropy-routing ceiling of zero-replay class-incremental vision.

---

## 10. Conclusion

Decoupling Transformer weights into a depth-agnostic **Core** and mutable **Stored Topologies** with calling-convention adapters unifies continual learning, post-hoc model compression, and latent depth extension under a single exact framework. From scratch, atomic CST achieves zero forgetting, sub-linear Core saturation, and strong Pareto dominance over LoRA across compositional attention and continual vision. Applied losslessly to pretrained LLMs—up to modern 1.5B GQA/RoPE/SwiGLU models—CST enables frozen-Core 50%–75% folding that beats matched layer dropping and LoRA, as well as zero-Core-weight latent depth extension that breaks a pretrained model's own Full-FT serial depth wall without forgetting a single bit of its base capabilities.
