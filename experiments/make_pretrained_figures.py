"""Generate publication-grade multi-seed figures for Pretrained-to-CST Experiments 1 & 2.

Produces:
  - results/fig3_gpt2_core_folding.png    (3-panel: 50% Joint, 50% Frozen-Core Pipes, 75% Extreme)
  - results/fig4_distilgpt2_depth_ext.png (3-panel: Step 1..32 curve, Deep-Step bars, Capability vs Retention)
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_core_folding(json_path: Path, out_png: Path) -> None:
    data = json.load(open(json_path))
    by = defaultdict(list)
    for r in data:
        by[r["name"]].append(r)

    zs_ppl = by["GPT2-12L-ZeroShot"][0]["test_ppl"]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=160)

    def _bar(ax, specs, title, ylim=None, ref_lines=None):
        labels = [s[1] for s in specs]
        means = [np.mean([r["test_ppl"] for r in by[s[0]]]) for s in specs]
        stds = [np.std([r["test_ppl"] for r in by[s[0]]]) for s in specs]
        cols = [s[2] for s in specs]
        x = np.arange(len(specs))
        bars = ax.bar(x, means, yerr=stds, capsize=3.5, color=cols, edgecolor="black", linewidth=0.7, width=0.62)
        for b, m in zip(bars, means):
            ax.text(b.get_x() + b.get_width() / 2, m + max(stds) * 0.4 + (ylim[1] - ylim[0]) * 0.015 if ylim else m + 1.0,
                    f"{m:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        if ref_lines:
            for val, lbl, col, ls in ref_lines:
                ax.axhline(val, color=col, linestyle=ls, linewidth=1.4, label=lbl)
            ax.legend(fontsize=8, loc="upper right")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
        ax.set_ylabel("WikiText-2 Test Perplexity (↓ better)")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        if ylim:
            ax.set_ylim(*ylim)
        ax.grid(True, axis="y", alpha=0.3)

    # Panel 1: 50% Joint Compression (<=42.56M)
    _bar(
        axes[0],
        [
            ("WidthPrune-50%-12L", "WidthPrune\n50% (12L)", "#8c8c8c"),
            ("LayerDrop-ShortGPT-6L", "ShortGPT\nLayerDrop (6L)", "#d62728"),
            ("LayerDrop-Matched6L", "Matched\nLayerDrop (6L)", "#ff7f0e"),
            ("CoreFold-ProtEnds-NoPin", "CoreFold\nNoPin (12L)", "#17becf"),
            ("CoreFold-ProtEnds-Paired-Match", "CoreFold CST\nPaired (12L)", "#2ca02c"),
        ],
        "50% Body Compression (≤42.56M, Joint FT)",
        ylim=(30, 66),
        ref_lines=[(zs_ppl, f"Uncompressed 12L Zero-Shot ({zs_ppl:.1f})", "#1f77b4", "--")],
    )

    # Panel 2: Frozen-Core 50% Folding (0 Core weight updates!)
    ld6_ft = float(np.mean([r["test_ppl"] for r in by["LayerDrop-Matched6L"]]))
    _bar(
        axes[1],
        [
            ("Frozen-LayerDrop-Matched6L", "Frozen 6L\nLN only (0.03M)", "#ff7f0e"),
            ("Frozen-CoreFold-NoPin", "Frozen Fold\nNoPin (0.06M)", "#8c8c8c"),
            ("Frozen-CoreFold-Pin-r32", "Frozen Fold\n+P_in (1.24M)", "#1f77b4"),
            ("Frozen-CoreFold-Pout-r32", "Frozen Fold\n+P_out (1.24M)", "#17becf"),
            ("Frozen-CoreFold-Paired-r16", "Frozen Fold\n+Paired (1.24M)", "#2ca02c"),
        ],
        "Frozen-Core 50% Folding (0 Core Updates!)",
        ylim=(30, 72),
        ref_lines=[
            (ld6_ft, f"Full FT of Same 6L ({ld6_ft:.1f}, 42.5M train)", "#d62728", "--"),
            (zs_ppl, f"Uncompressed 12L Zero-Shot ({zs_ppl:.1f})", "#1f77b4", ":"),
        ],
    )

    # Panel 3: 75% Extreme Compression (<=21.31M = 3 Core Layers)
    _bar(
        axes[2],
        [
            ("WidthPrune-75%-12L", "WidthPrune\n75% (12L)", "#8c8c8c"),
            ("LayerDrop-3L", "LayerDrop\n3L (same 3L)", "#ff7f0e"),
            ("CoreFold-3to12-NoPin", "CoreFold 3→12\nNoPin (21.3M)", "#17becf"),
            ("CoreFold-3to12-Paired-Match", "CoreFold 3→12\nPaired (21.3M)", "#2ca02c"),
        ],
        "75% Extreme Compression (≤21.31M, 3 Core Layers)",
        ylim=(60, 170),
    )

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png)
    print(f"Saved {out_png}")


def plot_depth_ext(json_path: Path, out_png: Path) -> None:
    data = json.load(open(json_path))
    by = defaultdict(list)
    for r in data:
        by[r["name"]].append(r)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=160)

    # Panel 1: Step-by-Step Accuracy Curve (Steps 1..32, 3-seed mean ± std)
    ax = axes[0]
    steps = np.arange(1, 33)
    curve_specs = [
        ("CST-DepthExt-18L-DecoupledPipes-r14", "CST-18L DecoupledPipes (2.38M)", "#1b7837", "-", 2.5),
        ("CST-DepthExt-18L-LoRA-r10", "CST-18L LoRA-r10 (2.27M)", "#2ca02c", "-.", 2.0),
        ("CST-DepthExt-12L-DecoupledPipes-r21", "CST-12L DecoupledPipes (2.36M)", "#17becf", "-", 2.2),
        ("CST-DepthExt-12L-Paired-r32", "CST-12L Paired Pipes (2.40M)", "#9467bd", ":", 1.8),
        ("DistilGPT2-FullFT-6L", "FullFT 6L (42.53M, forgets!)", "#d62728", "--", 1.9),
        ("DistilGPT2-LoRA-r32-6L", "LoRA-r32 6L (2.38M)", "#ff7f0e", "--", 1.9),
        ("CST-DepthExt-12L-RandomCore", "RandomCore 12L (Control)", "#7f7f7f", ":", 1.6),
    ]
    for key, lbl, col, ls, lw in curve_specs:
        arr = np.array([r["eval"]["per_step"] for r in by[key]]) * 100.0
        m = arr.mean(axis=0)
        s = arr.std(axis=0)
        ax.plot(steps, m, color=col, linestyle=ls, linewidth=lw, label=lbl)
        ax.fill_between(steps, m - s, m + s, color=col, alpha=0.14)
    ax.axhline(20.0, color="black", linestyle=":", linewidth=0.9, alpha=0.5, label="Random Chance (20%)")
    ax.set_xlabel("Serial State-Tracking Step t (5-Cup S5)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Breaking the 6-Layer Depth Ceiling (Zero New Core Weights)", fontsize=10, fontweight="bold")
    ax.set_xlim(1, 32)
    ax.set_ylim(14, 104)
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(True, alpha=0.3)

    # Panel 2: Deep Reasoning Bins (Steps 9-16 & Steps 17-24)
    ax = axes[1]
    bar_specs = [
        ("CST-DepthExt-12L-RandomCore", "RandomCore\n12L"),
        ("CST-DepthExt-12L-NoPin", "CST-12L\nNoPin"),
        ("DistilGPT2-LoRA-r32-6L", "LoRA-r32\n6L (2.38M)"),
        ("DistilGPT2-FullFT-6L", "FullFT\n6L (42.5M)"),
        ("CST-DepthExt-12L-Paired-r32", "CST-12L\nPaired"),
        ("CST-DepthExt-12L-LoRA-r16", "CST-12L\nLoRA-r16"),
        ("CST-DepthExt-12L-DecoupledPipes-r21", "CST-12L\nDecoupled"),
        ("CST-DepthExt-18L-DecoupledPipes-r14", "CST-18L\nDecoupled"),
    ]
    x = np.arange(len(bar_specs))
    w = 0.36
    m9 = [100.0 * np.mean([r["eval"]["s9_16"] for r in by[k]]) for k, _ in bar_specs]
    s9 = [100.0 * np.std([r["eval"]["s9_16"] for r in by[k]]) for k, _ in bar_specs]
    m17 = [100.0 * np.mean([r["eval"]["s17_24"] for r in by[k]]) for k, _ in bar_specs]
    s17 = [100.0 * np.std([r["eval"]["s17_24"] for r in by[k]]) for k, _ in bar_specs]

    ax.bar(x - w / 2, m9, yerr=s9, capsize=2.5, width=w, color="#1f77b4", edgecolor="black", linewidth=0.6, label="Steps 9–16")
    ax.bar(x + w / 2, m17, yerr=s17, capsize=2.5, width=w, color="#2ca02c", edgecolor="black", linewidth=0.6, label="Steps 17–24")
    ax.axhline(20.0, color="gray", linestyle=":", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in bar_specs], rotation=22, ha="right", fontsize=8)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Deep-Step Accuracy Beyond 6-Layer Wall (3 Seeds)", fontsize=10, fontweight="bold")
    ax.set_ylim(0, 108)
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)

    # Panel 3: Overall S5 Accuracy vs. Base WikiText-2 Retention (Log PPL)
    ax = axes[2]
    scatter_specs = [
        ("DistilGPT2-FullFT-6L", "FullFT-6L\n(42.5M train)", "#d62728", "o", 110, (1.5e5, 60.5)),
        ("DistilGPT2-LoRA-r32-6L", "LoRA-r32-6L (2.38M)", "#ff7f0e", "o", 110, (180, 51.5)),
        ("CST-DepthExt-12L-NoPin", "CST-12L-NoPin", "#7f7f7f", "o", 90, (180, 41.5)),
        ("CST-DepthExt-12L-Paired-r32", "CST-12L-Paired (2.40M)", "#9467bd", "o", 100, (180, 59.5)),
        ("CST-DepthExt-12L-DecoupledPipes-r21", "CST-12L-Decoupled (2.36M)", "#17becf", "*", 230, (180, 65.5)),
        ("CST-DepthExt-18L-DecoupledPipes-r14", "CST-18L-Decoupled (2.38M)", "#2ca02c", "*", 270, (180, 71.0)),
    ]
    for key, lbl, col, mk, sz, (tx, ty) in scatter_specs:
        wt = np.mean([r["wt2_ppl_after"] for r in by[key]])
        acc = 100.0 * np.mean([r["eval"]["mean"] for r in by[key]])
        err = 100.0 * np.std([r["eval"]["mean"] for r in by[key]])
        ax.errorbar(wt, acc, yerr=err, fmt="none", ecolor=col, capsize=3)
        ax.scatter(wt, acc, s=sz, color=col, marker=mk, edgecolor="black", linewidth=0.8, zorder=5)
        ax.annotate(
            f"{lbl} ({acc:.1f}%)",
            (wt, acc),
            xytext=(tx, ty),
            fontsize=8,
            fontweight="bold" if "18L" in key or "12L-LoRA" in key else "normal",
            arrowprops={"arrowstyle": "-", "color": "gray", "lw": 0.7, "alpha": 0.7},
        )
    ax.set_xscale("log")
    ax.set_xlim(35, 2e8)
    ax.set_ylim(36, 76)
    ax.set_xlabel("Base WikiText-2 Test PPL After Task (log scale, ↓ better)")
    ax.set_ylabel("32-Step S5 Mean Accuracy (%)")
    ax.set_title("Serial Depth Gain vs. Zero-Forgetting Retention", fontsize=10, fontweight="bold")
    ax.grid(True, which="both", alpha=0.25)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png)
    print(f"Saved {out_png}")


def main() -> None:
    cf = Path("results/gpt2_folding_rigorous_3seeds.json")
    if cf.exists():
        plot_core_folding(cf, Path("results/fig3_gpt2_core_folding.png"))
    de = Path("results/distilgpt2_depth_ext_6k_3seeds.json")
    if de.exists():
        plot_depth_ext(de, Path("results/fig4_distilgpt2_depth_ext.png"))


if __name__ == "__main__":
    main()
