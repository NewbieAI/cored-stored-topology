"""Generate Figure 7: Operational Meaning of a Call (Cached Read vs Live Re-Evaluation vs Private Fit).

Visualizes:
  Panel A: Schematic comparing donor f(x), cached read f(x), live re-evaluation f(y), and private fit g(y).
  Panel B: Positive live-call instance — GPT-2 FFN detector reuse (Teacher-Distribution KL Fidelity, mnat/tok).
  Panel C1: Counterexample 1 — Python AST whole-FFN promotion (Syntax Accuracy %, 1,536 & 6,144 labels).
  Panel C2: Counterexample 2 — DAQUAR late visual queries (Exact VQA Accuracy %, 25% call budget).
"""

import shutil
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np


def make_figure():
    plt.rcParams.update({
        "font.size": 9.2,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.8,
        "font.family": "DejaVu Sans",
    })

    fig = plt.figure(figsize=(16.4, 5.0), dpi=300)
    gs = fig.add_gridspec(1, 4, width_ratios=[1.35, 1.15, 0.95, 0.98], wspace=0.44)

    # Colors
    C_LIVE = "#1f6feb"     # Deep blue: live call f(y)
    C_CACHE = "#e67e22"    # Warm amber: cached read f(x)
    C_PRIV = "#5c6bc0"     # Indigo/slate: private fit g(y)
    C_CTRL = "#95a5a6"     # Neutral gray: controls
    C_DONOR = "#1b4332"    # Forest green: frozen donor body

    # =====================================================================
    # Panel A: Schematic — Operational Meaning of a Call
    # =====================================================================
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 10.2)
    ax.axis("off")
    ax.set_title("A. Operational Meaning of a Call", pad=8)

    def box(x, y, w, h, text, fc, ec="#222222", tc="#111111", lw=1.2, fs=7.7, bold=False):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.14,rounding_size=0.22",
            facecolor=fc, edgecolor=ec, linewidth=lw
        )
        ax.add_patch(rect)
        ax.text(
            x + w / 2, y + h / 2, text,
            ha="center", va="center", fontsize=fs,
            color=tc, fontweight="bold" if bold else "normal",
            linespacing=1.25
        )

    # Donor row (top)
    box(0.2, 8.2, 1.9, 1.35, "Original\narg $x$", "#eef2f7", ec="#4a5568", fs=7.8)
    box(3.1, 8.2, 2.8, 1.35, "Frozen Donor\nBody $f$", "#d8f3dc", ec=C_DONOR, tc=C_DONOR, lw=1.6, fs=8.0, bold=True)
    box(7.0, 8.2, 3.3, 1.35, "Cached Output\n$f(x)$", "#fff3e0", ec=C_CACHE, tc="#9c4a00", lw=1.4, fs=8.0, bold=True)

    ax.annotate("", xy=(2.95, 8.88), xytext=(2.25, 8.88),
                arrowprops=dict(arrowstyle="->", lw=1.3, color="#333333"))
    ax.annotate("", xy=(6.85, 8.88), xytext=(6.05, 8.88),
                arrowprops=dict(arrowstyle="->", lw=1.3, color="#333333"))

    # Recipient argument y (left middle)
    box(0.2, 3.6, 1.9, 1.6, "Recipient\nnew arg $y$", "#eef2f7", ec="#4a5568", fs=7.8, bold=True)

    # Three recipient choices (right) — cleanly spaced, wide enough for text
    box(3.6, 5.75, 6.7, 1.3, "1. Cached Read: read $f(x)$\n(reuses stored activation; no re-eval)",
        "#fff3e0", ec=C_CACHE, tc="#8a4100", lw=1.35, fs=7.1)
    box(3.6, 3.65, 6.7, 1.45, "2. Live Call: $P_{\\text{out}}(f(P_{\\text{in}}(y)))$\n(re-evaluates donor $f$ on new arg $y$)",
        "#e8f1ff", ec=C_LIVE, tc="#0c3c8c", lw=1.6, fs=6.9, bold=True)
    box(3.6, 1.55, 6.7, 1.35, "3. Private Fit: train $g(y)$\n(new private weights; no sharing)",
        "#ede7f6", ec=C_PRIV, tc="#2e3570", lw=1.35, fs=7.1)

    # Cached f(x) -> Option 1 (straight vertical down on right side)
    ax.annotate("", xy=(8.65, 7.22), xytext=(8.65, 8.05),
                arrowprops=dict(arrowstyle="->", lw=1.5, color=C_CACHE, ls="--"))
    # Donor f -> Option 2 routed cleanly around the LEFT of Box 1!
    ax.annotate(
        "", xy=(3.45, 4.65), xytext=(3.6, 8.05),
        arrowprops=dict(arrowstyle="->", lw=1.6, color=C_DONOR, ls=":",
                        connectionstyle="arc3,rad=0.22")
    )
    ax.text(2.18, 6.95, "invoke\ndonor $f$", fontsize=7.2, color=C_DONOR,
            fontweight="bold", ha="center", va="center")

    # Recipient y -> Options 1, 2, 3
    ax.annotate("", xy=(3.45, 6.25), xytext=(2.25, 4.75),
                arrowprops=dict(arrowstyle="->", lw=1.1, color=C_CACHE, ls="--"))
    ax.annotate("", xy=(3.45, 4.35), xytext=(2.25, 4.35),
                arrowprops=dict(arrowstyle="->", lw=1.6, color=C_LIVE))
    ax.annotate("", xy=(3.45, 2.25), xytext=(2.25, 3.85),
                arrowprops=dict(arrowstyle="->", lw=1.3, color=C_PRIV))

    ax.text(
        5.3, 0.25,
        "Falsifiable test: Live Call must beat Cached Read & Private Fit\nat stated fidelity / accuracy, storage, and latency budgets.",
        ha="center", va="bottom", fontsize=7.2, style="italic", color="#333333"
    )

    # =====================================================================
    # Panel B: Positive Live-Call Instance — GPT-2 Detector Reuse (KL Fidelity)
    # =====================================================================
    ax = fig.add_subplot(gs[0, 1])
    labels_b = [
        "Live Call $f(y)$\n(source det.)",
        "Best Earlier\nCache $f(x)$",
        "Pre-GELU\nLinear Dir.",
        "Same-Layer\nCache",
        "Scrambled\nNonlinear",
    ]
    vals_b_rep = [36.64, 45.01, 49.76, 59.54, 61.37]
    vals_b_pri = [34.52, 42.28, 47.40, 56.56, 58.76]
    colors_b = [C_LIVE, C_CACHE, C_CTRL, "#b0bec5", "#cfd8dc"]

    y_pos = np.arange(len(labels_b))
    ax.barh(y_pos, vals_b_rep, height=0.56, color=colors_b, edgecolor="#222222", linewidth=0.8)
    ax.scatter(vals_b_pri, y_pos, color="#111111", s=22, zorder=5, label="Primary panel (384 blks)")
    ax.invert_yaxis()
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_b, fontsize=7.8)
    ax.set_xlabel("Teacher-Dist. Fidelity: KL (mnat/tok, $\\downarrow$)")
    ax.set_title("B. Positive Live Call: GPT-2 Detectors", pad=8)
    ax.set_xlim(0, 102)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for i, rep in enumerate(vals_b_rep):
        ax.text(rep + 1.2, i, f"{rep:.1f}", va="center", ha="left",
                fontsize=8.0, fontweight="bold" if i == 0 else "normal",
                color=C_LIVE if i == 0 else "#222222")

    # Place callout cleanly in open top-right area (above Pre-GELU / right of Live & Cache)
    ax.text(
        0.99, 0.97,
        "Live vs. cache:\n-8.37 mnat (-18.6%)\n\nEqual-byte (~1.35 MiB):\n• Pruning: 3.15 KL\n• Sharing: 7.20 KL\n• No pos-0: 98.9 KL",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fffdf5", edgecolor="#d4a373", lw=0.8)
    )
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.2)

    # =====================================================================
    # Panel C1: Counterexample 1 — Python AST FFN Promotion (Syntax Acc %)
    # =====================================================================
    ax = fig.add_subplot(gs[0, 2])
    methods_c1 = ["Live\n$f(y)$", "Cached\n$f(x)$", "Frozen\nRand", "Private\n$g(y)$"]
    close_1536 = [90.15, 89.90, 90.50, 92.10]
    close_6144 = [93.38, 93.45, 93.53, 94.04]
    colors_c1 = [C_LIVE, C_CACHE, C_CTRL, C_PRIV]

    x = np.arange(len(methods_c1))
    w = 0.36
    b1 = ax.bar(x - w/2, close_1536, width=w, color=colors_c1, edgecolor="#222222", lw=0.8, alpha=0.72, label="1,536 labels")
    b2 = ax.bar(x + w/2, close_6144, width=w, color=colors_c1, edgecolor="#222222", lw=0.8, hatch="//", label="6,144 labels")

    ax.set_xticks(x)
    ax.set_xticklabels(methods_c1, fontsize=7.8)
    ax.set_ylabel("Syntax Accuracy (%, $\\uparrow$)")
    ax.set_title("C1. Counterexample: AST FFN", pad=8)
    ax.set_ylim(88.0, 97.6)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for rect in b1:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width()/2 - 0.03, h + 0.14, f"{h:.1f}", ha="center", va="bottom", fontsize=6.7)
    for rect in b2:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width()/2 + 0.03, h + 0.14, f"{h:.1f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold")

    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.3)
    ax.text(
        0.98, 0.97,
        "No live edge vs.\ncache or random\n(parent: 95.0\n vs 95.3% cache)",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.8,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#f8f9fa", edgecolor="#adb5bd", lw=0.7)
    )

    # =====================================================================
    # Panel C2: Counterexample 2 — DAQUAR Late Visual Queries (Exact VQA %)
    # =====================================================================
    ax = fig.add_subplot(gs[0, 3])
    methods_c2 = ["Cache\nSpatial", "Live\n$f(y)$", "Direct\nRoute", "Private\nFixed", "Text\nOnly"]
    vals_c2 = [19.66, 19.27, 19.16, 18.93, 18.92]
    colors_c2 = [C_CACHE, C_LIVE, "#6c9bd2", C_PRIV, C_CTRL]

    x2 = np.arange(len(methods_c2))
    bars2 = ax.bar(x2, vals_c2, width=0.56, color=colors_c2, edgecolor="#222222", lw=0.8)
    ax.set_xticks(x2)
    ax.set_xticklabels(methods_c2, fontsize=7.6)
    ax.set_ylabel("Visual QA Exact Accuracy (%, $\\uparrow$)")
    ax.set_title("C2. Counterexample: DAQUAR", pad=8)
    ax.set_ylim(18.0, 20.65)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for i, rect in enumerate(bars2):
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width()/2, h + 0.05, f"{h:.2f}",
                ha="center", va="bottom", fontsize=7.3,
                fontweight="bold" if i == 0 else "normal",
                color="#9c4a00" if i == 0 else "#222222")

    ax.text(
        0.98, 0.97,
        "Cache beats live call\n+0.39 pp [+0.07, +0.72]\nFaster amortized:\n0.024 vs 0.028 ms/q",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#fffdf5", edgecolor="#d4a373", lw=0.7)
    )

    out_main = Path("results/fig7_operational_call.png")
    out_arxiv = Path("paper/arxiv/figures/fig7_operational_call.png")
    out_main.parent.mkdir(parents=True, exist_ok=True)
    out_arxiv.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(out_main, dpi=300, bbox_inches="tight")
    shutil.copy2(out_main, out_arxiv)
    print(f"Saved {out_main} and {out_arxiv}")


if __name__ == "__main__":
    make_figure()
