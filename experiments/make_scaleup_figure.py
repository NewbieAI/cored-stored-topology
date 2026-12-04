"""Generate Figure 5: Scale-Up Experiments (Qwen2.5-1.5B Core Folding + Natural-Language Multi-Hop QA)."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=160)

    # ---- Panel 1: Qwen2.5-1.5B 50% Frozen-Core Folding (14 Core Layers, 11.0M matched) ----
    q_data = json.load(open("results/qwen15b_core_folding_3seeds.json"))
    qby = defaultdict(list)
    for r in q_data:
        qby[r["name"]].append(r)

    ax = axes[0]
    specs50 = [
        ("Frozen-CoreFold-14to28-NoPin", "CoreFold\nNoPin (0.09M)", "#8c8c8c"),
        ("Frozen-LayerDrop-Matched14L", "Matched 14L\nLN only", "#ff7f0e"),
        ("Frozen-LayerDrop-ShortGPT-14L", "ShortGPT 14L\nLN only", "#d62728"),
        ("Frozen-CoreFold-14to28-Pin-r64", "CoreFold\n+P_in (11.1M)", "#1f77b4"),
        ("Frozen-LayerDrop-Matched14L-LoRA", "Matched 14L\n+LoRA (11.0M)", "#9467bd"),
        ("Frozen-CoreFold-14to28-DecoupledQKV-r21", "CoreFold\nDecoupled (10.9M)", "#17becf"),
        ("Frozen-CoreFold-14to28-Paired-r32", "CoreFold CST\n+Paired (11.1M)", "#2ca02c"),
    ]
    x = np.arange(len(specs50))
    ms = [np.mean([r["test_ppl"] for r in qby[k]]) for k, _, _ in specs50]
    ss = [np.std([r["test_ppl"] for r in qby[k]]) for k, _, _ in specs50]
    bars = ax.bar(x, ms, yerr=ss, capsize=3, color=[c for _, _, c in specs50], edgecolor="black", linewidth=0.7, width=0.62)
    for b, m in zip(bars, ms):
        ax.text(b.get_x() + b.get_width() / 2, m + 1.5, f"{m:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    zs = qby["Qwen2.5-1.5B-ZeroShot-28L"][0]["test_ppl"]
    ax.axhline(zs, color="#1f77b4", linestyle="--", linewidth=1.3, label=f"Uncompressed 28L ({zs:.1f})")
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l, _ in specs50], rotation=22, ha="right", fontsize=8)
    ax.set_ylabel("WikiText-2 Test PPL (↓ better)")
    ax.set_title("Qwen2.5-1.5B: 50% Frozen-Core Folding (14L)", fontsize=10, fontweight="bold")
    ax.set_ylim(0, 108)
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)

    # ---- Panel 2: Qwen2.5-1.5B 64% Extreme Frozen-Core Folding (10 Core Layers) ----
    ax = axes[1]
    specs64 = [
        ("Frozen-CoreFold-10to28-NoPin", "CoreFold 10→28\nNoPin (0.09M)", "#8c8c8c"),
        ("Frozen-LayerDrop-Matched10L-LoRA", "Matched 10L\n+LoRA (11.16M)", "#9467bd"),
        ("Frozen-CoreFold-10to28-DecoupledQKV-r21", "CoreFold 10→28\nDecoupled (10.9M)", "#17becf"),
        ("Frozen-CoreFold-10to28-Paired-r32", "CoreFold 10→28\n+Paired (11.10M)", "#2ca02c"),
    ]
    x = np.arange(len(specs64))
    ms = [np.mean([r["test_ppl"] for r in qby[k]]) for k, _, _ in specs64]
    ss = [np.std([r["test_ppl"] for r in qby[k]]) for k, _, _ in specs64]
    bars = ax.bar(x, ms, yerr=ss, capsize=3.5, color=[c for _, _, c in specs64], edgecolor="black", linewidth=0.7, width=0.52)
    for b, m in zip(bars, ms):
        ax.text(b.get_x() + b.get_width() / 2, m + 3.0, f"{m:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.axhline(zs, color="#1f77b4", linestyle="--", linewidth=1.3, label=f"Uncompressed 28L ({zs:.1f})")
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l, _ in specs64], rotation=14, ha="right", fontsize=8.5)
    ax.set_ylabel("WikiText-2 Test PPL (↓ better)")
    ax.set_title("Qwen2.5-1.5B: 64% Frozen-Core Folding (10L)", fontsize=10, fontweight="bold")
    ax.set_ylim(0, 205)
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)

    # ---- Panel 3: Natural-Language Multi-Hop Entity-State QA (Zero-CoT, 3 Seeds) ----
    nl_path = Path("results/nl_multihop_qa_3seeds.json")
    ax = axes[2]
    if nl_path.exists():
        nl_data = json.load(open(nl_path))
        nby = defaultdict(list)
        for r in nl_data:
            nby[r["name"]].append(r)
        ks = [4, 8, 12, 16, 20]
        curve_specs = [
            ("CST-DepthExt-18L-DecoupledPipes-r14", "CST-18L DecoupledPipes (2.38M)", "#1b7837", "-", 2.5),
            ("CST-DepthExt-18L-LoRA-r10", "CST-18L LoRA-r10 (2.27M)", "#2ca02c", "-.", 2.0),
            ("CST-DepthExt-12L-LoRA-r16", "CST-12L LoRA-r16 (2.40M)", "#17becf", "-", 1.9),
            ("DistilGPT2-FullFT-6L", "FullFT 6L (42.5M, forgets!)", "#d62728", "--", 1.8),
            ("DistilGPT2-LoRA-r32-6L", "LoRA-r32 6L (2.38M)", "#ff7f0e", "--", 1.8),
            ("CST-DepthExt-12L-RandomCore", "RandomCore 12L (Control)", "#7f7f7f", ":", 1.6),
        ]
        for key, lbl, col, ls, lw in curve_specs:
            if key not in nby:
                continue
            arr = np.array([[r["eval"]["per_k"][str(k)] for k in ks] for r in nby[key]]) * 100.0
            m = arr.mean(axis=0)
            s = arr.std(axis=0)
            ax.plot(ks, m, marker="o", color=col, linestyle=ls, linewidth=lw, label=lbl)
            ax.fill_between(ks, m - s, m + s, color=col, alpha=0.14)
        ax.axhline(20.0, color="black", linestyle=":", linewidth=0.9, alpha=0.5, label="Chance (20%)")
        ax.set_xticks(ks)
        ax.set_xlabel("Number of English Swap Sentences (K)")
        ax.set_ylabel("Zero-CoT Single-Pass QA Accuracy (%)")
        ax.set_title("Natural-Language Multi-Hop Entity QA (3 Seeds)", fontsize=10, fontweight="bold")
        ax.set_ylim(14, 105)
        ax.legend(fontsize=7.5, loc="upper right")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out = Path("results/fig5_qwen15b_and_nl_multihop.png")
    plt.savefig(out)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
