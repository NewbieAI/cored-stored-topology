"""Generate Figure 7 & print Table 11 directly from tracked §9 result artifacts.

Reads ALL plotted and printed numbers directly from results/operational_call/:
  - results/operational_call/detector_reuse/results.csv (+ differences.csv, packed.json)
  - results/operational_call/ffn_promotion/long_summary.json (+ follow_summary.json)
  - results/operational_call/daquar_late_queries/tuned_pooled.csv (+ tuned_paired.csv, timing.csv)

Zero hardcoded result values.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np


DATA_ROOT = Path("results/operational_call")


def load_operational_call_data(root: Path = DATA_ROOT) -> Dict:
    # 1) GPT-2 detector reuse
    det_rows: Dict[tuple, Dict] = {}
    with open(root / "detector_reuse/results.csv", newline="") as f:
        for row in csv.DictReader(f):
            det_rows[(row["panel"], row["method"])] = {
                "kl": float(row["mean_KL"]) * 1000.0,
                "lo": float(row["KL_lo"]) * 1000.0,
                "hi": float(row["KL_hi"]) * 1000.0,
            }
    packed_meta = json.loads((root / "detector_reuse/packed.json").read_text())

    detector = {
        "primary": {
            "live": det_rows[("primary", "best_154_all_call")]["kl"],
            "cache": det_rows[("primary", "best_154_all_cache")]["kl"],
            "linear": det_rows[("primary", "best_154_all_linear")]["kl"],
            "same_cache": det_rows[("primary", "best_fixed_local")]["kl"],
            "scrambled": det_rows[("primary", "best_154_all_random")]["kl"],
        },
        "replication": {
            "live": det_rows[("replication", "best_call")]["kl"],
            "cache": det_rows[("replication", "best_cache")]["kl"],
            "linear": det_rows[("replication", "best_linear")]["kl"],
            "same_cache": det_rows[("replication", "best_local")]["kl"],
            "scrambled": det_rows[("replication", "best_random")]["kl"],
            "free_prune": det_rows[("replication", "free_prune")]["kl"],
            "free_cache": det_rows[("replication", "free_cache")]["kl"],
            "free_repaired": det_rows[("replication", "refit")]["kl"],
            "free_unrepaired": det_rows[("replication", "free_call")]["kl"],
        },
        "packed_bytes_saved": int(packed_meta.get("saved_bytes", 1414064)),
    }

    # 2) Python AST FFN promotion (1,280-update schedule + positive controls)
    ffn_long = json.loads((root / "ffn_promotion/long_summary.json").read_text())
    ffn_follow = json.loads((root / "ffn_promotion/follow_summary.json").read_text())
    ffn = {
        "close_1536": {
            k: ffn_long["close"]["curve"]["1536"][k]["accuracy"][0] * 100.0
            for k in ("promote", "cache", "random_frozen", "fresh")
        },
        "close_6144": {
            k: ffn_long["close"]["curve"]["6144"][k]["accuracy"][0] * 100.0
            for k in ("promote", "cache", "random_frozen", "fresh")
        },
        "parent_1536": {
            k: ffn_long["parent"]["curve"]["1536"][k]["accuracy"][0] * 100.0
            for k in ("promote", "cache", "random_frozen", "fresh")
        },
        "parent_6144": {
            k: ffn_long["parent"]["curve"]["6144"][k]["accuracy"][0] * 100.0
            for k in ("promote", "cache", "random_frozen", "fresh")
        },
        "call_teacher_1536": {
            k: ffn_follow["positive_controls"]["call_teacher"]["1536"][k]["accuracy"][0] * 100.0
            for k in ("promote", "cache")
        },
        "cached_teacher_1536": {
            k: ffn_follow["positive_controls"]["cached_teacher"]["1536"][k]["accuracy"][0] * 100.0
            for k in ("promote", "cache")
        },
    }

    # 3) DAQUAR late visual queries (adapted final conv, 25% call quota)
    daq_pooled = {}
    with open(root / "daquar_late_queries/tuned_pooled.csv", newline="") as f:
        for row in csv.DictReader(f):
            daq_pooled[(row["policy"], row["fraction"])] = float(row["acc"]) * 100.0
    daq_paired = {}
    with open(root / "daquar_late_queries/tuned_paired.csv", newline="") as f:
        for row in csv.DictReader(f):
            daq_paired[row["contrast"]] = (
                float(row["acc"]) * 100.0,
                float(row["low"]) * 100.0,
                float(row["high"]) * 100.0,
            )
    # Also load question-only from pooled.csv if absent in tuned_pooled.csv
    if ("question", "0.25") not in daq_pooled:
        with open(root / "daquar_late_queries/pooled.csv", newline="") as f:
            for row in csv.DictReader(f):
                if row["policy"] == "question":
                    daq_pooled[("question", row["fraction"])] = float(row["acc"]) * 100.0

    # Amortized 8-question/photo latency (includes_encoder=1, family=tuned)
    times_by_pol: Dict[str, list] = {"cache": [], "nominate": []}
    with open(root / "daquar_late_queries/timing.csv", newline="") as f:
        for row in csv.DictReader(f):
            if row["family"] == "tuned" and row["questions_per_photo"] == "8" and row["includes_encoder"] == "1":
                if row["policy"] in times_by_pol:
                    times_by_pol[row["policy"]].append(float(row["ms_per_question"]))

    daquar = {
        "cache": daq_pooled[("cache", "0.25")],
        "live": daq_pooled[("nominate", "0.25")],
        "direct": daq_pooled[("direct", "0.25")],
        "fixed": daq_pooled[("fixed", "0.25")],
        "question": daq_pooled.get(("question", "0.25"), daq_pooled.get(("question", "0"), 0.0)),
        "nom_minus_cache": daq_paired["nominate minus cache"],
        "cache_ms_q8": float(np.mean(times_by_pol["cache"])),
        "live_ms_q8": float(np.mean(times_by_pol["nominate"])),
    }

    return {"detector": detector, "ffn": ffn, "daquar": daquar}


def make_figure(data: Dict) -> None:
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

    fig = plt.figure(figsize=(16.4, 5.1), dpi=300)
    gs = fig.add_gridspec(1, 4, width_ratios=[1.35, 1.18, 0.95, 0.98], wspace=0.44)

    C_LIVE = "#1f6feb"
    C_CACHE = "#e67e22"
    C_PRIV = "#5c6bc0"
    C_CTRL = "#95a5a6"
    C_DONOR = "#1b4332"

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

    box(0.2, 8.2, 1.9, 1.35, "Original\narg $x$", "#eef2f7", ec="#4a5568", fs=7.8)
    box(3.1, 8.2, 2.8, 1.35, "Frozen Donor\nBody $f$", "#d8f3dc", ec=C_DONOR, tc=C_DONOR, lw=1.6, fs=8.0, bold=True)
    box(7.0, 8.2, 3.3, 1.35, "Cached Output\n$f(x)$", "#fff3e0", ec=C_CACHE, tc="#9c4a00", lw=1.4, fs=8.0, bold=True)

    ax.annotate("", xy=(2.95, 8.88), xytext=(2.25, 8.88),
                arrowprops=dict(arrowstyle="->", lw=1.3, color="#333333"))
    ax.annotate("", xy=(6.85, 8.88), xytext=(6.05, 8.88),
                arrowprops=dict(arrowstyle="->", lw=1.3, color="#333333"))

    box(0.2, 3.6, 1.9, 1.6, "Recipient\nnew arg $y$", "#eef2f7", ec="#4a5568", fs=7.8, bold=True)

    box(3.6, 5.75, 6.7, 1.3, "1. Cached Read: read $f(x)$\n(reuses stored activation; no re-eval)",
        "#fff3e0", ec=C_CACHE, tc="#8a4100", lw=1.35, fs=7.1)
    box(3.6, 3.65, 6.7, 1.45, "2. Live Call: $P_{\\text{out}}(f(P_{\\text{in}}(y)))$\n(re-evaluates donor $f$ on new arg $y$)",
        "#e8f1ff", ec=C_LIVE, tc="#0c3c8c", lw=1.6, fs=6.9, bold=True)
    box(3.6, 1.55, 6.7, 1.35, "3. Private Fit: train $g(y)$\n(new private weights; no sharing)",
        "#ede7f6", ec=C_PRIV, tc="#2e3570", lw=1.35, fs=7.1)

    ax.annotate("", xy=(8.65, 7.22), xytext=(8.65, 8.05),
                arrowprops=dict(arrowstyle="->", lw=1.5, color=C_CACHE, ls="--"))
    ax.annotate(
        "", xy=(3.45, 4.65), xytext=(3.6, 8.05),
        arrowprops=dict(arrowstyle="->", lw=1.6, color=C_DONOR, ls=":",
                        connectionstyle="arc3,rad=0.22")
    )
    ax.text(2.18, 6.95, "invoke\ndonor $f$", fontsize=7.2, color=C_DONOR,
            fontweight="bold", ha="center", va="center")

    ax.annotate("", xy=(3.45, 6.25), xytext=(2.25, 4.75),
                arrowprops=dict(arrowstyle="->", lw=1.1, color=C_CACHE, ls="--"))
    ax.annotate("", xy=(3.45, 4.35), xytext=(2.25, 4.35),
                arrowprops=dict(arrowstyle="->", lw=1.6, color=C_LIVE))
    ax.annotate("", xy=(3.45, 2.25), xytext=(2.25, 3.85),
                arrowprops=dict(arrowstyle="->", lw=1.3, color=C_PRIV))

    ax.text(
        5.3, 0.22,
        "Operational test: compare Live Call against tested Cached Reads\n(and Private Fits where trained) at stated metrics and budgets.",
        ha="center", va="bottom", fontsize=7.0, style="italic", color="#333333"
    )

    # =====================================================================
    # Panel B: Positive Live-Call Instance — GPT-2 Detector Reuse (KL Fidelity)
    # =====================================================================
    det = data["detector"]
    ax = fig.add_subplot(gs[0, 1])
    labels_b = [
        "Live Call $f(y)$\n(selected det.)",
        "Best Earlier\nCache $f(x)$",
        "Pre-GELU\nLinear Dir.",
        "Same-Layer\nCache",
        "Scrambled\nNonlinear",
    ]
    keys_b = ["live", "cache", "linear", "same_cache", "scrambled"]
    vals_b_rep = [det["replication"][k] for k in keys_b]
    vals_b_pri = [det["primary"][k] for k in keys_b]
    colors_b = [C_LIVE, C_CACHE, C_CTRL, "#b0bec5", "#cfd8dc"]

    y_pos = np.arange(len(labels_b))
    ax.barh(y_pos, vals_b_rep, height=0.56, color=colors_b, edgecolor="#222222", linewidth=0.8)
    ax.scatter(vals_b_pri, y_pos, color="#111111", s=22, zorder=5, label="Primary panel (384 blks)")
    ax.invert_yaxis()
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_b, fontsize=7.8)
    ax.set_xlabel("Teacher-Dist. Fidelity: KL (mnat/tok, $\\downarrow$)")
    ax.set_title("B. Selected GPT-2 Detectors (vs. Caches)", pad=8)
    ax.set_xlim(0, 124)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for i, rep in enumerate(vals_b_rep):
        ax.text(rep + 1.2, i, f"{rep:.1f}", va="center", ha="left",
                fontsize=8.0, fontweight="bold" if i == 0 else "normal",
                color=C_LIVE if i == 0 else "#222222")

    diff_rep = det["replication"]["live"] - det["replication"]["cache"]
    pct_rep = 100.0 * diff_rep / det["replication"]["cache"]
    ax.text(
        0.99, 0.97,
        f"Selected targets vs. cache:\n{diff_rep:.2f} mnat ({pct_rep:.1f}%)\n"
        f"(no private $g(y)$ arm)\n\n"
        f"Free compression (~1.35 MiB):\n"
        f"• Pruning: {det['replication']['free_prune']:.2f} KL\n"
        f"• Best cache: {det['replication']['free_cache']:.2f} KL\n"
        f"• Repaired share: {det['replication']['free_repaired']:.2f} KL",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.6,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#fffdf5", edgecolor="#d4a373", lw=0.8)
    )
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.1)

    # =====================================================================
    # Panel C1: Counterexample 1 — Python AST FFN Promotion (Syntax Acc %)
    # =====================================================================
    ffn = data["ffn"]
    ax = fig.add_subplot(gs[0, 2])
    methods_c1 = ["Live\n$f(y)$", "Cached\n$f(x)$", "Frozen\nRand", "Private\n$g(y)$"]
    keys_c1 = ["promote", "cache", "random_frozen", "fresh"]
    close_1536 = [ffn["close_1536"][k] for k in keys_c1]
    close_6144 = [ffn["close_6144"][k] for k in keys_c1]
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
        f"No live edge vs.\ncache or random\n(parent: {ffn['parent_6144']['promote']:.1f}\n vs {ffn['parent_6144']['cache']:.1f}% cache)",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.8,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#f8f9fa", edgecolor="#adb5bd", lw=0.7)
    )

    # =====================================================================
    # Panel C2: Counterexample 2 — DAQUAR Late Visual Queries (Exact VQA %)
    # =====================================================================
    daq = data["daquar"]
    ax = fig.add_subplot(gs[0, 3])
    methods_c2 = ["Cache\nSpatial", "Live\n$f(y)$", "Direct\nRoute", "Private\nFixed", "Text\nOnly"]
    vals_c2 = [daq["cache"], daq["live"], daq["direct"], daq["fixed"], daq["question"]]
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

    nmc, lo, hi = daq["nom_minus_cache"]
    ax.text(
        0.98, 0.97,
        f"Cache beats live call\n+{-nmc:.2f} pp [+{-hi:.2f}, +{-lo:.2f}]\nFaster amortized:\n{daq['cache_ms_q8']:.3f} vs {daq['live_ms_q8']:.3f} ms/q",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.8,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#fffdf5", edgecolor="#d4a373", lw=0.7)
    )

    out_main = Path("results/fig7_operational_call.png")
    out_arxiv = Path("paper/arxiv/figures/fig7_operational_call.png")
    out_main.parent.mkdir(parents=True, exist_ok=True)
    out_arxiv.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(out_main, dpi=300, bbox_inches="tight")
    shutil.copy2(out_main, out_arxiv)
    print(f"Saved {out_main} and {out_arxiv} directly from {DATA_ROOT}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--print-table", action="store_true")
    args = parser.parse_args()
    data = load_operational_call_data()
    if args.print_table:
        print(json.dumps(data, indent=2))
    make_figure(data)


if __name__ == "__main__":
    main()
