"""Generate Figure 6: Mechanistic Anatomy of Calling-Convention Pipes & Topology Ablations.

3-panel publication figure from audited JSON logs:
  - Panel A: Zero-Backprop L2 Alignment Failure vs. End-to-End Trained Pipes (GPT-2 & Qwen2.5-1.5B)
  - Panel B: Trained Pipe Anatomy on GPT-2 (6/6 layers decrease cosine to H_core while flipping 2.9-4.3% GELU gates)
  - Panel C: 3-Seed Mechanistic Decomposition on DistilGPT-2 12L S5 (matched ~2.36M params, lr=5e-4)
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    mech = json.loads(Path("results/pipe_mechanism_audit.json").read_text())
    abl = json.loads(Path("results/depth_mechanism_ablation_3seeds.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.0), dpi=160)

    # ---- Panel A: Zero-Backprop L2 Alignment vs. End-to-End Trained Pipes (Log PPL) ----
    ax = axes[0]
    g = mech["gpt2"]["zero_backprop"]
    q = mech["qwen25_15b"]["zero_backprop"]

    cats = ["Uncomp.\nZero-Shot", "Folded\nNoPin (0-st)", "Closed-Form\nL2 P_in", "Closed-Form\nL2 Paired", "Trained\nPipes (1 ep)"]
    gpt_vals = [
        g["uncompressed_ppl"],
        g["folded_nopin_0step_ppl"],
        g["analytical"]["r32"]["pin_ppl"],
        g["analytical"]["r32"]["paired_ppl"],
        40.80,  # Table 3 3-seed Frozen-CoreFold-Paired-r16
    ]
    qwen_vals = [
        q["uncompressed_ppl"],
        q["folded_nopin_0step_ppl"],
        q["analytical"]["r64"]["pin_ppl"],
        q["analytical"]["r64"]["paired_ppl"],
        31.26,  # Table 4 3-seed Frozen-CoreFold-14to28-Paired-r32
    ]
    x = np.arange(len(cats))
    w = 0.36
    b1 = ax.bar(x - w / 2, gpt_vals, width=w, color="#1f77b4", edgecolor="black", linewidth=0.6, label="GPT-2 (124M, 50% Fold)")
    b2 = ax.bar(x + w / 2, qwen_vals, width=w, color="#2ca02c", edgecolor="black", linewidth=0.6, label="Qwen2.5-1.5B (50% Fold)")
    ax.set_yscale("log")
    for b, v in zip(b1, gpt_vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:.0f}" if v >= 100 else f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1f77b4")
    for b, v in zip(b2, qwen_vals):
        txt = f"{v/1000:.1f}k" if v >= 1000 else f"{v:.1f}"
        ax.text(b.get_x() + b.get_width() / 2, v * 1.15, txt, ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#2ca02c")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8)
    ax.set_ylabel("WikiText-2 Test PPL (log scale, ↓ better)")
    ax.set_title("A. Closed-Form L2 Alignment Fails vs. Trained Pipes", fontsize=10, fontweight="bold")
    ax.set_ylim(10, 1.8e5)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, axis="y", which="both", alpha=0.25)

    # ---- Panel B: Trained Pipe Anatomy on GPT-2 (Delta-Cos to H_core vs. GELU Sign-Flip Steering) ----
    ax = axes[1]
    anat = mech["gpt2"]["trained_pipe_anatomy"]
    pairs = [r["pair"] for r in anat]
    dcos_a = [(r["attn_cos_to_core_after"] - r["attn_cos_to_core_before"]) * 100.0 for r in anat]
    dcos_f = [(r["ffn_cos_to_core_after"] - r["ffn_cos_to_core_before"]) * 100.0 for r in anat]
    flips = [r["gelu_sign_flip_rate"] * 100.0 for r in anat]

    x = np.arange(len(pairs))
    w = 0.27
    ax.bar(x - w, dcos_a, width=w, color="#d62728", edgecolor="black", linewidth=0.6, label="ΔCos(P_in(H), H_core) Attn (%)")
    ax.bar(x, dcos_f, width=w, color="#ff7f0e", edgecolor="black", linewidth=0.6, label="ΔCos(P_in(H), H_core) FFN (%)")
    ax.bar(x + w, flips, width=w, color="#2ca02c", edgecolor="black", linewidth=0.6, label="GELU Sign-Crossing Rate (%)")
    ax.axhline(0.0, color="black", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(pairs, fontsize=8.5)
    ax.set_xlabel("Folded Layer Pair (l → c(l))")
    ax.set_ylabel("Percentage Points (%)")
    ax.set_title("B. Trained Pipes Steer Away from H_core (All 6/6 Layers)", fontsize=10, fontweight="bold")
    ax.set_ylim(-3.4, 5.5)
    ax.legend(fontsize=7.5, loc="upper left")
    ax.text(0.02, 0.04, "SV-matched rand: 185 PPL (3.0% cross)\nTop-4 SVD dirs: 85% gain (93.9→49.7)", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=7.5, bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f5f5f5", "alpha": 0.92})
    ax.grid(True, axis="y", alpha=0.3)

    # ---- Panel C: 3-Seed Mechanistic Decomposition (DistilGPT-2 12L S5, 3k steps, matched ~2.36M) ----
    ax = axes[2]
    by = defaultdict(list)
    for r in abl:
        by[r["name"]].append(r)

    specs = [
        ("Topo-FFNOnly-ExtraLoops", "FFN-Only\nExtra Loops", "#8c8c8c"),
        ("Topo-AttnOnly-ExtraLoops", "Attn-Only\nExtra Loops", "#bcbd22"),
        ("Topo-Stutter-12L-LoRA-r16", "Stutter\nLoRA-r16", "#ff7f0e"),
        ("PerDepth-LoRA-Full-r16", "Cyclic\nLoRA-r16", "#d62728"),
        ("Topo-Cyclic+AttnRes-LoRA", "Cyclic+AttnRes\nLoRA-r16", "#9467bd"),
        ("Paired-Residual-r32", "Paired Pipes\n(Coupled P_in)", "#17becf"),
        ("Decoupled-QKV-Pipes-r21", "Decoupled QKV\nPipes (P_Q,P_K,P_V)", "#2ca02c"),
    ]
    x = np.arange(len(specs))
    w = 0.36
    m_all = [100.0 * np.mean([r["eval"]["mean"] for r in by[k]]) for k, _, _ in specs]
    s_all = [100.0 * np.std([r["eval"]["mean"] for r in by[k]]) for k, _, _ in specs]
    m_9 = [100.0 * np.mean([r["eval"]["s9_16"] for r in by[k]]) for k, _, _ in specs]
    s_9 = [100.0 * np.std([r["eval"]["s9_16"] for r in by[k]]) for k, _, _ in specs]

    b_all = ax.bar(x - w / 2, m_all, yerr=s_all, capsize=2.5, width=w, color=[c for _, _, c in specs], edgecolor="black", linewidth=0.6, label="Overall (Steps 1–32)")
    b_9 = ax.bar(x + w / 2, m_9, yerr=s_9, capsize=2.5, width=w, color=[c for _, _, c in specs], alpha=0.45, hatch="//", edgecolor="black", linewidth=0.6, label="Mid-Deep (Steps 9–16)")
    for b, v, s in zip(b_9, m_9, s_9):
        ax.text(b.get_x() + b.get_width() / 2, v + s + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l, _ in specs], rotation=22, ha="right", fontsize=7.8)
    ax.set_ylabel("32-Step S5 Accuracy (%)")
    ax.set_title("C. Q-K-V Decoupling & Topology Ablations (3 Seeds)", fontsize=10, fontweight="bold")
    ax.set_ylim(30, 92)
    ax.legend(fontsize=7.8, loc="upper left")
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    out = Path("results/fig6_mechanism_anatomy.png")
    plt.savefig(out)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
