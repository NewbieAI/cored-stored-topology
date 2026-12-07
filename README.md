# Cored Stored Topology (CST)

**Decoupling Atomic Transformer Primitives from Mutable Cross-Depth Execution Graphs**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24813478.svg)](https://doi.org/10.5281/zenodo.24813478)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.10+-ee4c2c.svg)](https://pytorch.org/)

Official implementation, preprint ([`paper/arxiv/main.tex`](paper/arxiv/main.tex), [`paper/cst_preprint.md`](paper/cst_preprint.md)), unit tests (14/14 passing), 3-seed JSON logs, and traceable operational-call archive (`results/operational_call/`) for **Cored Stored Topology (CST)** by **Mingzhi Tian** and **Ying Wang**.

Standard fine-tuning and parameter-efficient adapter recipes (e.g., LoRA) inherit the pretrained execution schedule: weight freezing determines which parameters may change, whereas the execution schedule determines where stored weights run. **CST** makes the cross-depth execution schedule independently specifiable and attaches a lightweight learned interface—such as algebraically fused **calling-convention pipes** ($P_{\text{in}} = I + U V^\top$, optionally paired with $P_{\text{out}}$ or decoupled across $Q,K,V$) or per-depth LoRA—to each invocation of a stored Core body.

---

## Summary of Audited Results (NVIDIA RTX 4090; `±` = SD across 3 seeds)

### 1. Anchor 1 — Learned Atomic Continual Reuse (`Suite E`, Fresh Independent Test Split, Matched 97-Epoch Ceiling)
![Suite E 16-Task Scaling](results/fig1_suite_e_scaling.png)

| Order | Method | Val Acc | **Fresh Test Acc** | Test $\ge 90\%$ | Active Params | Packed Disk (Tensors) MB | Updates | Time | Val `ep90` (cap 85) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Order-A`** | `LoRA-Frozen-r16` | 85.75% ± 2.99% | 85.73% ± 2.97% | 39/48 | 2,005k | — | 17,968 | 68.9s | 63.0 / 59.5 |
| **`Order-A`** | `Independent-16x` | 90.42% ± 1.20% | 90.47% ± 1.19% | 41/48 | 8,483k | 34.58 (34.32) | 11,360 | **33.8s** | 31.0 / 36.2 |
| **`Order-A`** | `CST-FixedDepth-Atomic-Top6` | 87.83% ± 6.92% | 87.81% ± 7.04% | 32/48 | 1,008k | — | 21,376 | 193.7s | 73.0 / 61.4 |
| **`Order-A`** | **`CST-FusedEdge-Top6`** | 98.64% ± 0.98% | **98.64% ± 1.02%** | **47/48** | **867k** | **3.66 (3.50)** *(9.45×)* | 13,493 | 143.2s | **23.0 / 31.9** |
| **`Order-B`** | `LoRA-Frozen-r16` | 86.55% ± 4.58% | 86.58% ± 4.47% | 39/48 | 2,005k | — | 18,704 | 73.0s | 58.0 / 59.1 |
| **`Order-B`** | `Independent-16x` | 93.26% ± 0.93% | 93.26% ± 0.93% | **43/48** | 8,483k | 34.58 (34.32) | 11,707 | **36.6s** | 34.0 / 35.0 |
| **`Order-B`** | `CST-FixedDepth-Atomic-Top6` | 95.15% ± 2.05% | **95.15% ± 2.04%** | 41/48 | **862k** | — | 20,651 | 182.6s | 49.0 / 50.8 |
| **`Order-B`** | `CST-FusedEdge-Top6` | 92.83% ± 5.59% | 92.82% ± 5.61% | 42/48 | 953k | **4.00 (3.84)** *(8.65×)* | 14,283 | 156.8s | **28.0 / 37.6** |

* Uncompacted PyTorch state dict allocates `6.11M` params (`24.46 MB`); physically packing active Core slots and `int16`-indexed edges shrinks on-disk storage to `3.66–4.00 MB` (`8.65×–9.45×` smaller than `Independent-16x`'s `34.58 MB`). Replaying all 6 trained checkpoints (`results/suite_e_packed_parity_3seeds.json`) confirms **bit-exact reload parity on both GPU and CPU** (`0.0` max logit diff, `0 / 1,572,864` token disagreements, `0.0000` max per-task accuracy delta; unit-tested with nonzero output biases in `tests/test_scalable_cst.py`). Paired Cross-Depth minus Fixed-Depth test differences are `+18.91, +2.27, +11.30 pp` on `Order-A` and `-11.37, +3.08, +1.32 pp` on `Order-B`.

### 2. Scope Test — Continual Vision (`Split-CIFAR-100 ViT`, 10 Tasks, Two Operating Points)
![Split-CIFAR-100 ViT](results/fig2_vit_cifar100.png)

* **`CST-ViT-Fused-r4-WarmupSparse` (`1.98M` active, `226.9s`):** `69.92% ± 0.88%` TIL (tying `LoRA-r8` `69.66% ± 0.58%` at `2.82M`, paired `+0.25 ± 0.50 pp`) and `24.25% ± 0.15%` `max-logit` CIL (`+0.92 ± 0.05 pp` vs. `LoRA-r8` `23.33%`, scoring all 10 topologies).
* **`CST-ViT-Shared-r8-WarmupSparse` (`1.31M` active, `176.7s`, `28% <` one 6L ViT):** `69.38% ± 0.12%` TIL and `23.39% ± 0.42%` CIL.

### 3. Anchor 2 — Whole-Block Core Folding (`GPT-2` & `Qwen2.5-1.5B`, WikiText-2)
![GPT-2 Post-Hoc Core Folding](results/fig3_gpt2_core_folding.png)

| Model & Regime | Method | Body Params | Trainable | Test PPL (↓) | Prefill / Train |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `GPT-2` 50% Frozen | `Frozen-CoreFold-NoPin` / **`Paired-r16`** *(0 Core updates)* | 42.56M / 43.74M | 0.06M / **1.24M** | 54.42 / **40.80 ± 0.09** | 18.1 / 20.0 ms |
| `GPT-2` 50% / 75% Joint | `LayerDrop-Matched6L` / `CoreFold-50%` / `CoreFold-75%` | 42.5 / 42.6 / 21.3M | 42.5 / 42.6 / 21.3M | 42.55 / 39.34 / **82.85** | 10.7 / 18.3 / 19.4 ms |
| `Qwen2.5-1.5B` (Ref) | *Zero-Shot 28L* / *Adapted `Uncompressed-28L-LoRA-r9`* | 1,310M / 1,321M | 0 / 10.47M | 15.12 / **10.65 ± 0.01** | — / 73.1 ms (151s) |
| `Qwen2.5-1.5B` 50% Same-Sched | **`SameTopo-PerDepthLoRA-r9`** *(indep. sweep lr=2e-3)* | 665.6M | 10.47M | **30.59 ± 0.04** | 74.2 ms (153.2s) |
| `Qwen2.5-1.5B` 50% Same-Sched | `SameTopo-Paired-r32` *(indep. sweep lr=2e-3)* | 666.3M | 11.10M | 30.82 ± 0.06 | **63.9 ms (128.7s)** |
| `Qwen2.5-1.5B` 50% Same-Sched | `SameTopo-DecoupledQKV-r21` / `r32` *(indep. sweep lr=2e-3)* | 666.1M / 671.8M | 10.93M / 16.60M | 31.76 / 31.31 ± 0.35 | 63.6 / 61.8 ms |

* **Batch-1 cached decode (`bf16`, prompt=128, gen=128, incl. `233.4M` tied embeddings):** `CoreFold-14to28-Paired-r32` cuts peak VRAM **41.5%** vs. uncompressed 28L (`2,964.2 → 1,735.5 MB`), keeps a `7.00 MB` 28-depth KV cache (`3.50 MB` for 14L), and runs at `104.1 tok/s` eager PyTorch (`137.3` uncompressed, `241.0` 14L LayerDrop).

### 4. Scope Tests (`DistilGPT-2` Depth Extension, Mechanism Audit) & Operational Meaning of a Call
![DistilGPT-2 Zero-Core-Weight Depth Extension](results/fig4_distilgpt2_depth_ext.png)
![Mechanistic Anatomy of Calling-Convention Pipes](results/fig6_mechanism_anatomy.png)
![Operational Meaning of a Call](results/fig7_operational_call.png)

* **Depth extension (`DistilGPT-2`, `dropout=0.0`):** Looping improves equal-update $S_5$ accuracy (`70.6%` vs. `58.8%–59.8%` at `6k` updates) and English $K=8$ (`62.6%–65.9%` vs. `51.7%`), while `18k`-update 6L models (matched `108k` nominal layer-steps, `196–270 s` vs. `161 s`) overtake 18L (`72.2%–77.6%`), $K \ge 16$ sits near `20%` chance, and adapted-path WT2 degrades to `299–470` (`66.56` preserved on $\mathcal{T}_0$).
* **Operational Meaning of a Call (`results/operational_call/`):** Live re-evaluation beats tested caches on validation-selected `GPT-2` FFN detectors (`36.64` vs. `45.01` mnat/tok KL; no trained private $g(y)$ arm; freely selected equal-byte compression gives `3.15` pruning vs. `7.08` cache vs. `7.20` repaired sharing), whereas caching matches or beats live re-evaluation on Python AST whole-FFN promotion (`93.38%` vs. `93.45%` cache / `93.53%` random) and photo-disjoint `DAQUAR` training-split folds (`19.66%` vs. `19.27%`, CI `+0.07` to `+0.72 pp`).

---

## Quick Start & Reproduction

```bash
# 1. Install dependencies & run all 14 unit tests (incl. packed export/reload parity)
uv sync --reinstall-package cst-attention
uv run pytest -v tests/

# 2. Prepare local dataset caches (CIFAR-100 & WikiText-2 for GPT-2 / Qwen2.5)
uv run python experiments/prepare_data.py --all

# 3. Reproduce key confirmatory benchmarks
uv run python experiments/run_suite_e_clean_test.py --seeds 0 1 2 --out results/suite_e_clean_test_3seeds.json
uv run python experiments/run_suite_e_clean_test.py --packed-only --seeds 0 1 2 --out results/suite_e_packed_parity_3seeds.json
uv run python experiments/run_qwen15b_same_topology_control.py --seeds 0 1 2 --steps 400 --out results/qwen15b_same_topology_control_3seeds.json
PYTHONPATH=. uv run python experiments/run_qwen15b_r32_sweep.py --seeds 0 1 2 --steps 400 --out results/qwen15b_decoupled_r32_sweep_3seeds.json
PYTHONPATH=experiments uv run python experiments/run_depth_ext_reviewer_controls.py --seeds 0 1 2 --out results/depth_ext_reviewer_controls_3seeds.json
PYTHONPATH=experiments uv run python experiments/run_pipe_steering_controls.py --out results/pipe_steering_controls.json

# 4. Rebuild Figure 7 and print Table 11 directly from results/operational_call/
uv run python experiments/make_operational_call_figure.py --print-table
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
