"""Generate publication-quality summary figures for Suite E (16-Task Scaling) and Split-CIFAR-100 ViT."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np


def plot_suite_e(clean_path: Path, hist_path: Path, out_png: Path) -> None:
    clean = json.loads(clean_path.read_text())
    by_om: Dict[tuple, List[Dict]] = defaultdict(list)
    for r in clean["runs"]:
        by_om[(r["order"], r["name"])].append(r)
    for k in by_om:
        by_om[k].sort(key=lambda x: x["seed"])

    hist_data = json.loads(hist_path.read_text())
    hist_by_name: Dict[str, List[Dict]] = defaultdict(list)
    for r in hist_data:
        hist_by_name[r["name"]].append(r)

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 4.9), dpi=180)

    # ── Panel A: Clean Fresh-Test Accuracy by Curriculum Order (Paired by Seed) ──
    ax = axes[0]
    methods = [
        ("LoRA-Frozen-r16", "LoRA-r16", "#d62728"),
        ("Independent-16x", "Indep-16x", "#1f77b4"),
        ("CST-FixedDepth-Atomic-Top6", "FixedDepth\nAtomic CST", "#ff7f0e"),
        ("CST-FusedEdge-Top6", "CrossDepth\nCST (Fused)", "#2ca02c"),
    ]
    orders = ["Order-A", "Order-B"]
    group_centers = np.array([0.0, 4.6])
    offsets = np.array([-1.35, -0.45, 0.45, 1.35])
    seed_markers = ["o", "s", "^"]
    bar_w = 0.78

    for oi, order in enumerate(orders):
        fd_x = group_centers[oi] + offsets[2]
        cd_x = group_centers[oi] + offsets[3]
        fd_vals = [100.0 * r["test_acc"] for r in by_om[(order, "CST-FixedDepth-Atomic-Top6")]]
        cd_vals = [100.0 * r["test_acc"] for r in by_om[(order, "CST-FusedEdge-Top6")]]

        for mi, (mkey, mlabel, col) in enumerate(methods):
            x = group_centers[oi] + offsets[mi]
            vals = [100.0 * r["test_acc"] for r in by_om[(order, mkey)]]
            mean_v = float(np.mean(vals))
            ax.bar(
                x, mean_v, width=bar_w, color=col, alpha=0.35,
                edgecolor=col, linewidth=1.4,
                label=mlabel.replace("\n", " ") if oi == 0 else None,
            )
            for si, v in enumerate(vals):
                jx = x + (si - 1) * 0.14
                ax.scatter(
                    jx, v, color=col, edgecolor="black", linewidth=0.7,
                    marker=seed_markers[si], s=42, zorder=6,
                )
            ax.text(x, max(max(vals), mean_v) + 0.9, f"{mean_v:.1f}%", ha="center", va="bottom",
                    fontsize=7.6, fontweight="bold" if mi == 3 else "normal", color="#111111")

        # Paired seed connector lines: Fixed-Depth vs Cross-Depth
        for si in range(3):
            ax.plot(
                [fd_x + (si - 1) * 0.14, cd_x + (si - 1) * 0.14],
                [fd_vals[si], cd_vals[si]],
                color="#333333", linewidth=0.9, linestyle="--", alpha=0.65, zorder=5,
            )

        deltas = [c - f for c, f in zip(cd_vals, fd_vals)]
        dstr = ", ".join(f"{d:+.1f}" for d in deltas)
        ax.text(
            group_centers[oi] + 0.45, 74.8,
            f"Paired CD−FD (s0,s1,s2):\n{dstr} pp",
            ha="center", va="top", fontsize=7.2,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#f7f7f7", edgecolor="#bbbbbb", lw=0.7),
        )

    ax.set_xticks(group_centers)
    ax.set_xticklabels(["Order-A (Curriculum E00..E15)", "Order-B (Permuted Order)"], fontsize=8.8, fontweight="bold")
    ax.set_ylabel("Fresh Independent Test Accuracy (%)")
    ax.set_ylim(68, 108.5)
    ax.set_title("A. Suite E Clean Test Accuracy (3 Seeds, Paired CD vs. FD)", fontsize=9.8, fontweight="bold")
    ax.legend(fontsize=7.3, loc="upper center", ncol=2, framealpha=0.92)
    ax.grid(True, axis="y", alpha=0.3)

    # ── Panel B: Active Params & Verified Packed Disk MB vs. Fresh Test Accuracy ──
    ax = axes[1]
    ann_cfg = {
        ("Order-A", "CST-FusedEdge-Top6"): ("CST Order-A\n98.6% | 0.87M active\n3.66 MB packed (9.45×<)", (1.15, 97.6), "#2ca02c", "*", 230, True),
        ("Order-B", "CST-FusedEdge-Top6"): ("CST Order-B\n92.8% | 0.95M active\n4.00 MB packed (8.65×<)", (1.35, 90.4), "#2ca02c", "*", 175, False),
        ("Order-A", "CST-FixedDepth-Atomic-Top6"): ("FixedDepth A\n(87.8%, 1.01M)", (2.75, 87.2), "#ff7f0e", "D", 75, True),
        ("Order-B", "CST-FixedDepth-Atomic-Top6"): ("FixedDepth B\n(95.2%, 0.86M)", (4.65, 95.8), "#ff7f0e", "D", 75, False),
        ("Order-A", "LoRA-Frozen-r16"): ("LoRA-r16 A/B\n(85.7% / 86.6%, 2.01M)", (2.75, 81.2), "#d62728", "o", 75, True),
        ("Order-B", "LoRA-Frozen-r16"): (None, None, "#d62728", "o", 70, False),
        ("Order-A", "Independent-16x"): ("Indep-16x A\n(90.5%, 34.58 MB)", (5.45, 88.2), "#1f77b4", "s", 80, True),
        ("Order-B", "Independent-16x"): ("Indep-16x B\n(93.3%, 34.58 MB)", (5.45, 93.1), "#1f77b4", "s", 75, False),
    }
    for (order, mkey), (lbl, xy_t, col, mk, sz, solid) in ann_cfg.items():
        runs = by_om[(order, mkey)]
        x = float(np.mean([r["active_params"] for r in runs])) / 1e6
        y = 100.0 * float(np.mean([r["test_acc"] for r in runs]))
        yerr = 100.0 * float(np.std([r["test_acc"] for r in runs]))
        fc = col if solid else "white"
        ax.errorbar(x, y, yerr=yerr, fmt="none", ecolor=col, capsize=3, alpha=0.6, lw=1.1)
        ax.scatter(x, y, s=sz, facecolor=fc, edgecolor=col if not solid else "black",
                   marker=mk, linewidth=1.3 if not solid else 0.8, zorder=6)
        if lbl is not None:
            ax.annotate(
                lbl, (x, y), xytext=xy_t, fontsize=7.3,
                fontweight="bold" if (order == "Order-A" and mkey == "CST-FusedEdge-Top6") else "normal",
                arrowprops=dict(arrowstyle="-", color="#666666", lw=0.7, alpha=0.75),
            )
    # Legend for solid=Order-A vs hollow=Order-B
    ax.scatter([], [], s=60, facecolor="#444444", edgecolor="black", marker="o", label="Filled = Order-A")
    ax.scatter([], [], s=60, facecolor="white", edgecolor="#444444", marker="o", linewidth=1.3, label="Hollow = Order-B")
    ax.set_xlabel("Total Active Parameters (Millions; Packed Disk MB in Labels)")
    ax.set_ylabel("Fresh Independent Test Accuracy (%)")
    ax.set_title("B. Storage vs. Clean Test Accuracy (Order-A & Order-B)", fontsize=9.8, fontweight="bold")
    ax.set_xlim(0.0, 9.6)
    ax.set_ylim(78.5, 102.5)
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(True, alpha=0.3)

    # ── Panel C: Historical Atomic Core Saturation + Clean Final Endpoints ──
    ax = axes[2]
    ms = np.arange(1, 17)
    heads_m = np.mean([[pt["heads"] for pt in r["curve"]] for r in hist_by_name["CST-FusedEdge-Top6"]], axis=0)
    heads_s = np.std([[pt["heads"] for pt in r["curve"]] for r in hist_by_name["CST-FusedEdge-Top6"]], axis=0)
    slices_m = np.mean([[pt["slices"] for pt in r["curve"]] for r in hist_by_name["CST-FusedEdge-Top6"]], axis=0)
    slices_s = np.std([[pt["slices"] for pt in r["curve"]] for r in hist_by_name["CST-FusedEdge-Top6"]], axis=0)

    ax.plot(ms, heads_m, "-o", color="#2ca02c", linewidth=2.0, markersize=4,
            label="Attn Heads — Hist. 85-ep Order-A (end: 15.7)")
    ax.fill_between(ms, heads_m - heads_s, heads_m + heads_s, color="#2ca02c", alpha=0.16)
    ax.plot(ms, slices_m, "-s", color="#ff7f0e", linewidth=2.0, markersize=4,
            label="FFN Slices — Hist. 85-ep Order-A (end: 12.0)")
    ax.fill_between(ms, slices_m - slices_s, slices_m + slices_s, color="#ff7f0e", alpha=0.16)

    # Clean confirmatory final M=16 Core counts
    clean_cd_a_h = float(np.mean([r["core_counts"]["attn_heads"] for r in by_om[("Order-A", "CST-FusedEdge-Top6")]]))
    clean_cd_b_h = float(np.mean([r["core_counts"]["attn_heads"] for r in by_om[("Order-B", "CST-FusedEdge-Top6")]]))
    clean_fd_a_h = float(np.mean([r["core_counts"]["attn_heads"] for r in by_om[("Order-A", "CST-FixedDepth-Atomic-Top6")]]))
    ax.scatter([16], [clean_cd_a_h], marker="*", s=140, color="#2ca02c", edgecolor="black", lw=0.7, zorder=7,
               label=f"Clean Order-A CrossDepth Heads ({clean_cd_a_h:.1f})")
    ax.scatter([16], [clean_cd_b_h], marker="*", s=140, facecolor="white", edgecolor="#2ca02c", lw=1.3, zorder=7,
               label=f"Clean Order-B CrossDepth Heads ({clean_cd_b_h:.1f})")
    ax.scatter([16], [clean_fd_a_h], marker="D", s=65, color="#d62728", edgecolor="black", lw=0.7, zorder=7,
               label=f"Clean Order-A FixedDepth Heads ({clean_fd_a_h:.1f})")

    ax.axhline(16, color="gray", linestyle="--", linewidth=1.1, label="Single 4L Transformer (16H / 16S)")
    ax.set_xlabel("Sequential Tasks Learned (M)")
    ax.set_ylabel("Consolidated Atomic Core Units")
    ax.set_title("C. Core Growth (Hist. 85-ep Curve + Clean M=16 Endpoints)", fontsize=9.5, fontweight="bold")
    ax.set_ylim(7, 32.5)
    ax.legend(fontsize=6.8, loc="upper left", framealpha=0.92)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png)
    print(f"Saved {out_png}")


def plot_vit_cifar100(path: Path, out_png: Path) -> None:
    data = json.loads(path.read_text())
    by_name: Dict[str, List[Dict]] = defaultdict(list)
    for r in data:
        by_name[r["name"]].append(r)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=160)
    colors = {
        "Standard-ViT-Seq": "#8c8c8c",
        "EWC-ViT": "#d62728",
        "LoRA-Frozen-ViT-r8": "#ff7f0e",
        "Independent-10x-ViT": "#1f77b4",
        "CST-ViT-Fused-r4": "#2ca02c",
        "CST-ViT-Shared-r8": "#17becf",
    }

    # Panel 1: TIL Accuracy vs Active Parameters
    ax = axes[0]
    label_pos = {
        "Standard-ViT-Seq": (3.2, 24.5),
        "EWC-ViT": (3.2, 31.0),
        "CST-ViT-Shared-r8": (3.8, 74.0),
        "CST-ViT-Fused-r4": (4.2, 66.5),
        "LoRA-Frozen-ViT-r8": (4.6, 59.5),
        "Independent-10x-ViT": (10.8, 52.0),
    }
    for name, runs in by_name.items():
        x = np.mean([r["params"] for r in runs]) / 1e6
        y = 100.0 * np.mean([r["til_avg_acc"] for r in runs])
        yerr = 100.0 * np.std([r["til_avg_acc"] for r in runs])
        col = colors.get(name, "black")
        mk = "*" if "CST-ViT-Fused" in name else "o"
        sz = 240 if "CST-ViT-Fused" in name else 95
        ax.errorbar(x, y, yerr=yerr, fmt="none", ecolor=col, capsize=3)
        ax.scatter(x, y, s=sz, color=col, marker=mk, edgecolor="black", linewidth=0.8, zorder=5)
        tx, ty = label_pos.get(name, (x + 0.5, y + 1.5))
        ax.annotate(
            f"{name} ({y:.1f}%, {x:.2f}M)",
            (x, y),
            xytext=(tx, ty),
            fontsize=8,
            fontweight="bold" if "CST" in name else "normal",
            arrowprops={"arrowstyle": "-", "color": "gray", "lw": 0.7, "alpha": 0.7},
        )
    ax.set_ylim(20, 78)
    ax.set_xlim(0.5, 19.5)
    ax.set_xlabel("Total Active Parameters (Millions)")
    ax.set_ylabel("Task-Incremental Accuracy — TIL (%)")
    ax.set_title("Split-CIFAR-100 ViT: TIL vs. Parameters")
    ax.grid(True, alpha=0.3)

    # Panel 2: Task-Agnostic 100-Way CIL & Task Routing Accuracy
    ax = axes[1]
    names = list(by_name.keys())
    x_pos = np.arange(len(names))
    cil_m = [100.0 * np.mean([r["cil_100way_acc"] for r in by_name[n]]) for n in names]
    rt_m = [100.0 * np.mean([r["task_route_acc"] for r in by_name[n]]) for n in names]
    w = 0.36
    ax.bar(x_pos - w / 2, cil_m, width=w, label="100-Way CIL Acc (no task_id)", color="#2ca02c", edgecolor="black", linewidth=0.6)
    ax.bar(x_pos + w / 2, rt_m, width=w, label="Task Routing Acc (no task_id)", color="#1f77b4", edgecolor="black", linewidth=0.6)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([n.replace("-ViT", "").replace("Frozen-", "") for n in names], rotation=22, ha="right", fontsize=8)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Task-Agnostic (No task_id) 100-Way CIL")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)

    # Panel 3: Per-Task TIL Trajectory T0 -> T9
    ax = axes[2]
    ts = np.arange(10)
    for name in ("EWC-ViT", "LoRA-Frozen-ViT-r8", "Independent-10x-ViT", "CST-ViT-Fused-r4", "CST-ViT-Shared-r8"):
        if name not in by_name:
            continue
        vals = 100.0 * np.mean([r["til_per_task"] for r in by_name[name]], axis=0)
        ax.plot(ts, vals, marker="o", linewidth=2.4 if "CST-ViT-Fused" in name else 1.7,
                color=colors.get(name, "black"), label=name)
    ax.set_xticks(ts)
    ax.set_xticklabels([f"T{i}" for i in ts])
    ax.set_ylabel("Final 10-Way Test Accuracy (%)")
    ax.set_title("Per-Task Retention & Forward Transfer (T0 → T9)")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png)
    print(f"Saved {out_png}")


def main() -> None:
    clean = Path("results/suite_e_clean_test_3seeds.json")
    hist = Path("results/suite_e_16tasks_3seeds.json")
    if clean.exists() and hist.exists():
        plot_suite_e(clean, hist, Path("results/fig1_suite_e_scaling.png"))
        plot_suite_e(clean, hist, Path("paper/arxiv/figures/fig1_suite_e_scaling.png"))
    vc = Path("results/vit_cifar100_3seeds.json")
    if vc.exists():
        plot_vit_cifar100(vc, Path("results/fig2_vit_cifar100.png"))


if __name__ == "__main__":
    main()
