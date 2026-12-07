# Cored Stored Topology: Decoupling Atomic Transformer Primitives from Mutable Cross-Depth Execution Graphs

**Authors:** Mingzhi Tian (`mingztian@gmail.com`), Ying Wang  
**Date:** December 2026  
**Code & Reproducibility:** [https://github.com/NewbieAI/cored-stored-topology](https://github.com/NewbieAI/cored-stored-topology) (all 3-seed JSON logs, unit tests, figure scripts, and traceable operational-call archive included)

---

## Abstract

Standard Transformer fine-tuning and parameter-efficient adapter recipes (e.g., LoRA) inherit the pretrained execution schedule: weight freezing determines which parameters may change, whereas the schedule determines where stored weights run. We introduce **Cored Stored Topology (CST)**, an explicit representation that decouples a depth-agnostic **Core** of stored attention and feed-forward primitives from an independently specifiable **Stored Topology** defining which Core units execute at each virtual depth $l \in \{1, \dots, L'\}$ and attaching a learned interface—low-rank **calling-convention pipes** ($P_{\text{in}} = I + U V^\top$, optionally paired with $P_{\text{out}}$ or decoupled across $Q,K,V$) or per-depth LoRA—to each invocation. Over $\mathbb{R}$, post-LayerNorm per-edge pipes fuse algebraically without materializing $[B, k, T, d]$ tensors, and any Pre-LN Transformer admits an exact identity CST representation ($\mathcal{T}_0$) with zero retraining.

We anchor our study on two regimes and probe their boundaries across continual vision, depth extension, and operational call tests (3 seeds; `±` denotes SD):
1. **Learned atomic continual reuse (`Suite E`, 16 tasks, fresh independent test split, matched 97-epoch ceiling, zero replay):** Under curriculum `Order-A`, atomic CST reaches **98.64% ± 1.02%** test accuracy (`47/48` runs `≥90%`) vs. **90.47%** independent models (`41/48`), **85.73%** fixed-depth LoRA (`39/48`), and **87.81%** fixed-depth atomic CST (`32/48`), packing from `24.46 MB` allocated to **3.66 MB on disk** (`9.45×` smaller than independent models' `34.58 MB`; `867k` active params) at `4.2×` longer training time (`143.2` vs. `33.8 s`); on permuted `Order-B`, accuracy drops to `92.82% ± 5.61%` (`4.00 MB` packed, `8.65×` smaller), revealing task-order sensitivity.
2. **Whole-block Core Folding (`Qwen2.5-1.5B`, 14→28 frozen schedule):** Same-schedule `PerDepthLoRA-r9` edges out coupled `Paired-r32` pipes in perplexity (**30.59** vs. **30.82** PPL, vs. `10.65` adapted uncompressed 28L), while pipes train `16%` faster (`128.7` vs. `153.2 s`) and run `14%` faster in prefill (`63.9` vs. `74.2 ms`); batch-1 cached decoding cuts peak VRAM **41.5%** (`1,735.5` vs. `2,964.2 MB`) at `104.1` vs. `137.3 tok/s` eager throughput.
3. **Scope and operational call boundaries:** On `Split-CIFAR-100`, the `1.98M` `Fused-r4` operating point ties `LoRA-r8` (`2.82M`) in TIL (`69.92%` vs. `69.66%`, `+0.92 pp` `max-logit` CIL), while the separate `1.31M` `Shared-r8` operating point compresses storage `28%` below one 6L ViT at `69.38%` TIL (`23.39%` CIL). On `DistilGPT-2`, looping improves equal-update $S_5$ accuracy but 18k-update 6L models overtake it. Contrasting *cached reads* $f(x)$ against *live calls* $f(y)$ (from tracked `results/operational_call/`) shows a conditional live-call win over tested caches on validation-selected `GPT-2` FFN detectors (`36.64` vs. `45.01` mnat/tok KL; no trained private $g(y)$ arm; freely selected compression gives `3.15` pruning vs. `7.08` cache vs. `7.20` repaired sharing), whereas caching matches or beats live re-evaluation on Python AST FFN promotion and `DAQUAR` late visual queries (`19.66%` vs. `19.27%`).

**Keywords:** Transformers, Cored Stored Topology, Continual Learning, Parameter-Efficient Fine-Tuning, Post-Hoc Model Compression, Core Folding, Calling-Convention Pipes, Looped Transformers, Latent Depth Extension.

---

## 1. Compact Experimental Scope Map

| Study (Sec.) | Granularity | Topology Source | Trainable | Comparator | Primary Benefit | Primary Cost / Caveat |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Suite E`** (§5.1) *[Anchor 1]* | Atomic heads & slices | Learned per-task prov. + Top-6 lock | Per-edge $P_{\text{in}}$ ($r=2$), gates, norms, new units | `Indep-16x`; `LoRA-r16`; Fixed-depth CST | `Order-A`: **98.64%** test (47/48); **3.66 MB** packed (`9.45× <` Indep.) | `4.2×` slower train (143 vs 34 s); `Order-B` drops to 92.82% (order-sensitive) |
| **`CIFAR-100`** (§5.2) *[Scope]* | Atomic ViT heads & slices | Learned per-task warmup-prune + lock | Fused/shared $P_{\text{in}}$, gates, norms, heads | `LoRA-r8` (69.66% TIL / 23.33% CIL, 2.82M) | `1.98M` `Fused`: `+0.92 pp` CIL; `1.31M` `Shared`: 28% < 1 ViT (69.38% TIL) | TIL ties `LoRA-r8`; `2.5–3×` slower train; CIL scores 10 topologies |
| **`GPT-2` Fold** (§6.1) | Whole blocks (12L) | Author 6→12 (frozen/joint) & 3→12 (joint) | Paired pipes (1.24M frozen) or Core+pipes | `LayerDrop-Matched6L` (42.55 PPL, 10.7 ms) | 50% frozen: **40.80** vs 54.42 `NoPin` & 42.55 FullFT-6L | `1.9×` prefill (20.0 vs 10.7 ms); 75% (82.85) is *joint*, not frozen |
| **`Qwen2.5-1.5B`** (§6.2) *[Anchor 2]* | Whole GQA/SwiGLU (28L) | Author 14→28 & 10→28 frozen schedules | Same-sched pipes vs LoRA, norms, gates | Same-sched `LoRA-r9` (30.59); `28L-LoRA` (10.65) | **-41.5% VRAM** vs 28L; pipes 14% faster prefill & 16% faster train | Same-sched LoRA wins PPL (30.59 vs 30.82); eager decode 104 vs 137 tok/s |
| **`DistilGPT-2`** (§7) *[Scope]* | Whole blocks (6L) | Author middle loops 6→12/18L | Decoupled pipes or LoRA, norms, gates | Matched-`d=0` 6L at 6k & 18k upd. | 6k upd.: $S_5$ **70.6%** vs 59.8%; English $K=8$ **65.9%** vs 51.7% | 18k-upd 6L overtakes $S_5$ (72–78%); $K \ge 16$ chance; adap. WT2 299–470 |
| **`GPT-2` Det.** (§9.1) | Single FFN detectors | Val-ranked earlier donor on live $y$ | Recipient gain, offset (native write) | Best earlier cache $f(x)$; mean-fold prune | Selected live $f(y)$ beats cache: **36.64** vs 45.01 mnat KL | No private $g(y)$ arm; free-select: prune 3.15, cache 7.08, share 7.20 KL |
| **AST FFN** (§9.2) | Whole native FFN (3L) | Dev-selected FFN on final state $y$ | Rank-4 adapter + task head | Cached $f(x)$; frozen rand; fresh FFN | Controls separate call vs cache teachers (87.5 vs 79.2%) | **Counterexample:** ties cache & random on real syntax (93.4 vs 93.5%) |
| **`DAQUAR`** (§9.2) | Two 96-wide visual bodies | Per-photo body + 25% query gate | Adapter, gate, readout (+ rank-8 conv) | Question-aware pooled spatial cache | Same-photo question swap confirms query specificity (19.1→2.5%) | **Counterexample:** cache beats live call (**19.66%** vs 19.27%) & faster |

---

## 2–3. Method, Related Work Boundary & Physical Packing

* **Novelty boundary vs. Relaxed Recursive Transformers (Bae et al., 2024):** Recursive sharing of pretrained blocks with depth-specific LoRA already appears in Bae et al. (SVD-initialized, continual-pretraining recovery). CST contributes a common schedule-and-interface representation spanning atomic continual provisioning and whole-block reuse, controlled same-schedule comparisons (calling-convention pipes vs. per-depth LoRA), zero-Core-weight depth extension, and operational live-call vs. cache boundary tests.
* **Exact Post-LN Fusion over $\mathbb{R}$ & Packing:** Per-edge paired and decoupled $(P_Q, P_K, P_V)$ pipes fuse algebraically without materializing `[B, k, T, d]` tensors (`<1e-11` float64 unit tests). Uncompacted `Suite E` PyTorch modules allocate `6.11M` params (`24.46 MB` state dict); physically packing active Core slots and `int16`-indexed open edges compresses on-disk `float32` checkpoints to **`3.66–4.00 MB`** (bit-exact `0.0` CPU reload parity in `tests/test_scalable_cst.py`).

---

## 4–5. Anchor 1 (`Suite E` Clean Test) & Continual Vision (`Split-CIFAR-100`)

### 5.1 `Suite E` Clean Confirmatory Benchmark (`results/suite_e_clean_test_3seeds.json`, `results/suite_e_packed_parity_3seeds.json`)
Fresh 1,024-example/task test split, matched 97-epoch ceiling (`85` search + `12` post-lock polish for non-initial CST tasks), common 85-epoch validation `ep90` observation cap, full optimizer update counts, wall-clock runtimes, bit-exact physically packed disk checkpoints (`0 / 1,572,864` token disagreements, `0.0` max logit diff on GPU and CPU across all 6 trained exports), fixed-depth atomic CST control, and two task orders (`Order-A` vs. `Order-B`; paired Cross-Depth minus Fixed-Depth seed contrasts `+18.91, +2.27, +11.30 pp` on `Order-A` and `-11.37, +3.08, +1.32 pp` on `Order-B`):

| Order | Method | Val Acc | **Fresh Test Acc** | Test $\ge 90\%$ | Active Params | Disk (Tensors) MB | Updates | Time | Val `ep90` (cap 85) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Order-A`** | `LoRA-Frozen-r16` | `85.75 ± 2.99%` | `85.73 ± 2.97%` | `39/48` | `2,005k` | — | `17,968` | `68.9s` | `63.0 / 59.5` |
| **`Order-A`** | `Independent-16x` | `90.42 ± 1.20%` | `90.47 ± 1.19%` | `41/48` | `8,483k` | `34.58 (34.32)` | `11,360` | **`33.8s`** | `31.0 / 36.2` |
| **`Order-A`** | `CST-FixedDepth-Atomic-Top6` | `87.83 ± 6.92%` | `87.81 ± 7.04%` | `32/48` | `1,008k` | — | `21,376` | `193.7s` | `73.0 / 61.4` |
| **`Order-A`** | **`CST-FusedEdge-Top6`** | `98.64 ± 0.98%` | **`98.64 ± 1.02%`** | **`47/48`** | **`867k`** | **`3.66 (3.50)`** | `13,493` | `143.2s` | **`23.0 / 31.9`** |
| **`Order-B`** | `LoRA-Frozen-r16` | `86.55 ± 4.58%` | `86.58 ± 4.47%` | `39/48` | `2,005k` | — | `18,704` | `73.0s` | `58.0 / 59.1` |
| **`Order-B`** | `Independent-16x` | `93.26 ± 0.93%` | `93.26 ± 0.93%` | **`43/48`** | `8,483k` | `34.58 (34.32)` | `11,707` | **`36.6s`** | `34.0 / 35.0` |
| **`Order-B`** | `CST-FixedDepth-Atomic-Top6` | `95.15 ± 2.05%` | **`95.15 ± 2.04%`** | `41/48` | **`862k`** | — | `20,651` | `182.6s` | `49.0 / 50.8` |
| **`Order-B`** | `CST-FusedEdge-Top6` | `92.83 ± 5.59%` | `92.82 ± 5.61%` | `42/48` | `953k` | **`4.00 (3.84)`** | `14,283` | `156.8s` | **`28.0 / 37.6`** |

### 5.2 `Split-CIFAR-100` ViT (Two Distinct Operating Points)
* **`CST-ViT-Fused-r4-WarmupSparse` (`1.98M` active, `226.9s`):** `69.92 ± 0.88%` TIL (effectively tying `LoRA-r8` `69.66 ± 0.58%` at `2.82M`; paired `+0.25 ± 0.50 pp`) and `24.25 ± 0.15%` `max-logit` CIL (`+0.92 ± 0.05 pp` vs. `LoRA-r8` `23.33%`, scoring all 10 topologies).
* **`CST-ViT-Shared-r8-WarmupSparse` (`1.31M` active, `176.7s`, `28%` smaller than one 6L ViT):** `69.38 ± 0.12%` TIL and `23.39 ± 0.42%` CIL.

---

## 6. Anchor 2 — Whole-Block Core Folding (`GPT-2` & `Qwen2.5-1.5B`)

* **`GPT-2` (WikiText-2, 3 seeds; unadapted zero-shot ref = `43.69`):** 50% Frozen: `Paired-r16` (`1.24M`) = **`40.80 ± 0.09`** PPL vs. `54.42` `NoPin` and `42.55` `LayerDrop-Matched6L` FullFT (`20.0` vs. `10.7 ms` prefill). 50% Joint: `39.34 ± 0.02`. 75% Joint: **`82.85 ± 1.57`** vs. `97.54` `LayerDrop-3L` and `149.03` `WidthPrune-75%`.
* **`Qwen2.5-1.5B` Same-Schedule 14→28 Isolation (Independent Validation LR Sweeps, all selected `lr=2e-3`):**
  * `Uncompressed-28L-LoRA-r9`: **`10.65 ± 0.01` PPL** (zero-shot `15.12`).
  * **`SameTopo-28D-PerDepthLoRA-r9`** (`10.47M`): **`30.59 ± 0.04` PPL**, `74.2 ms` prefill, `153.2 s` train.
  * **`SameTopo-28D-Paired-r32`** (`11.10M`): **`30.82 ± 0.06` PPL**, **`63.9 ms` prefill (-14%)**, **`128.7 s` train (-16%)**.
  * `SameTopo-28D-DecoupledQKV-r21` (`10.93M`): `31.76 ± 0.06` PPL (`63.6 ms`, `133.3 s`).
  * `SameTopo-28D-DecoupledQKV-r32` (`16.60M`, independently swept `{5e-4, 1e-3, 2e-3}` → `lr=2e-3`): **`31.31 ± 0.35` PPL** (`61.8 ms`, `129.6 s`; paired `+0.49 ± 0.40` PPL vs. `Paired-r32`, per-seed `[+0.64, +0.88, -0.06]`; note that the earlier `31.89 ± 0.92` panel used the same nominal `lr=2e-3`/seeds under default non-deterministic CUDA `bf16` kernels, so the shift reflects repeat-to-repeat run variation).
* **Batch-1 cached decode (`bf16`, prompt=128, gen=128, incl. `233.4M` tied embeddings):** `CoreFold-14to28-Paired-r32` cuts peak VRAM **41.5%** vs. uncompressed 28L (`1,735.5` vs. `2,964.2 MB`), keeps a `7.00 MB` 28-depth KV cache (`3.50 MB` for 14L), and runs at `104.1 tok/s` eager PyTorch (`137.3` uncompressed, `241.0` 14L LayerDrop).

---

## 7–8. Scope Test (`DistilGPT-2` Depth Extension) & Mechanistic Controls

* **32-step $S_5$ (`dropout=0.0`):** At matched `6k` updates, 12L/18L (`66.4%` / `70.6%`) beats 6L (`57.7%–59.8%`) and corrected random Cores (`52.1%–56.7%`). At matched `108k` nominal layer-steps (`18k` updates for 6L vs. `6k` for 18L), 6L `LoRA` (`72.2%`, `196s`) and `FullFT` (`77.6%`, `270s`) overtake 18L (`70.6%`, `161s`).
* **English entity-state tracking (`dropout=0.0`, 4.5k updates):** 18L improves $K=8$ (`62.6%–65.9%` vs. `51.7%`; 50k-vocab `24.2%–27.6%` vs. `13.4%`) and transfers zero-shot to unseen names, paraphrases, and distractors, while all models sit near `20%` chance for $K \ge 16$ / $K=24$ and adapted-path WT2 degrades to `299–470` (`66.56` preserved on $\mathcal{T}_0$).
* **Mechanistic controls:** Trained read/write subspace principal cosines (`0.120–0.124`, skew `~0.71`) match random rank-16 subspaces in $\mathbb{R}^{768}$ (`0.1218 ± 0.0059`, skew `0.7066`); SV-matched random perturbations degrade to `184.6 ± 29.9` PPL, while top-4 SVD directions carry `85%` of total recovery (`93.9 → 49.7 → 42.1`).

---

## 9. Operational Meaning of a Call (`results/operational_call/`, Figure 7)

Rebuilt directly from tracked files via `uv run python experiments/make_operational_call_figure.py --print-table`:

| Study | Metric | Live Call $f(y)$ | Cached Read $f(x)$ | Private Fit $g(y)$ | Other Controls | Key Budget / Scope Note |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`GPT-2` Detectors** (Selected, Pri./Rep.) | Teacher KL (mnat, ↓) | **34.52 / 36.64** | 42.28 / 45.01 | — *(not trained)* | 47.40/49.76 (pre-GELU); 58.76/61.37 (scram.) | Val-ranked targets; same checkpoint, disjoint text blocks |
| **`GPT-2` Detectors** (Free Comp., Rep.) | Teacher KL (mnat, ↓) | 7.20 *(98.92 raw)* | 7.08 *(7.10 local)* | — | **3.15** (mean-fold pruning) | Equal `~1.35 MiB` packed; pos. 0 refit repaired `98.92→7.20` |
| **Python AST `close`** (1,536 / 6,144 lab.) | Syntax Acc (%, ↑) | 90.15 / 93.38 | 89.90 / 93.45 | **92.10 / 94.04** (fresh) | 90.50 / 93.53 (frozen rand) | Real arg shift (RMS 0.88–1.44); `call_teacher`: 87.5 vs 79.2% |
| **Python AST `parent`** (1,536 / 6,144 lab.) | Syntax Acc (%, ↑) | 92.25 / 94.96 | 92.56 / 95.27 | **93.20 / 95.32** (fresh) | 92.47 / 94.97 (frozen rand) | Shared donor saves 133 kB vs 2 copies ($\le 0.34$ pp shift) |
| **`DAQUAR` Late Queries** (25% calls) | VQA Exact (%, ↑) | 19.27 | **19.66** | 18.93 (fixed MLP) | 18.92 (text); 19.16 (direct) | Official train-split folds; cache `+0.39 pp` (CI `[+0.07,+0.72]`) |
