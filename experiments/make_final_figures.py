"""Generate publication-quality summary figures for Suite E (16-Task Scaling) and Split-CIFAR-100 ViT."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np


def plot_suite_e(path: Path, out_png: Path) -> None:
    data = json.loads(path.read_text())
    by_name: Dict[str, List[Dict]] = defaultdict(list)
    for r in data:
        by_name[r["name"]].append(r)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=160)

    # Panel 1: Sub-linear Parameter Scaling M=1..16
    ax = axes[0]
    ms = np.arange(1, 17)
    indep_p = ms * 530176 / 1e6
    lora_p = np.mean([[pt["params"] / 1e6 for pt in r["param_curve"]] for r in by_name["LoRA-Frozen-r16"]], axis=0)
    cst_f_p = np.mean([[pt["params"] / 1e6 for pt in r["curve"]] for r in by_name["CST-FusedEdge-Top6"]], axis=0)
    cst_f_core = np.mean([[pt["core_params"] / 1e6 for pt in r["curve"]] for r in by_name["CST-FusedEdge-Top6"]], axis=0)

    ax.plot(ms, indep_p, "--", color="#1f77b4", linewidth=2.0, label="Independent-16x (8.48M)")
    ax.plot(ms, lora_p, "-s", color="#d62728", markersize=4, linewidth=2.0, label="LoRA-Frozen-r16 (2.00M)")
    ax.plot(ms, cst_f_p, "-o", color="#2ca02c", markersize=5, linewidth=2.5, label="CST-FusedEdge-Top6 Total (0.87M)")
    ax.plot(ms, cst_f_core, ":", color="#17becf", linewidth=2.2, label="CST-FusedEdge Core Only (0.46M)")
    ax.set_xlabel("Sequential Tasks Learned (M)")
    ax.set_ylabel("Total Active Parameters (Millions)")
    ax.set_title("Sub-Linear Scaling Across 16 Dynamic-Attention Tasks")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, alpha=0.3)

    # Panel 2: Atomic Core Growth H/S vs M
    ax = axes[1]
    heads_m = np.mean([[pt["heads"] for pt in r["curve"]] for r in by_name["CST-FusedEdge-Top6"]], axis=0)
    heads_s = np.std([[pt["heads"] for pt in r["curve"]] for r in by_name["CST-FusedEdge-Top6"]], axis=0)
    slices_m = np.mean([[pt["slices"] for pt in r["curve"]] for r in by_name["CST-FusedEdge-Top6"]], axis=0)
    slices_s = np.std([[pt["slices"] for pt in r["curve"]] for r in by_name["CST-FusedEdge-Top6"]], axis=0)
    ax.plot(ms, heads_m, "-o", color="#2ca02c", linewidth=2.2, label="Atomic Attention Heads (end: 15.7)")
    ax.fill_between(ms, heads_m - heads_s, heads_m + heads_s, color="#2ca02c", alpha=0.18)
    ax.plot(ms, slices_m, "-s", color="#ff7f0e", linewidth=2.2, label="Atomic FFN Slices (end: 12.0)")
    ax.fill_between(ms, slices_m - slices_s, slices_m + slices_s, color="#ff7f0e", alpha=0.18)
    ax.axhline(16, color="gray", linestyle="--", linewidth=1.2, label="Single 4L Transformer (16H / 16S)")
    ax.set_xlabel("Sequential Tasks Learned (M)")
    ax.set_ylabel("Consolidated Atomic Core Units")
    ax.set_title("Atomic Core Saturation (3 Seeds, Mean ± Std)")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, alpha=0.3)

    # Panel 3: Accuracy vs. Parameters Pareto Frontier (16 Tasks)
    ax = axes[2]
    styles = {
        "LoRA-Frozen-r16": ("#d62728", "o", 100, (0.25, -4.0)),
        "Independent-16x": ("#1f77b4", "s", 100, (-2.6, -5.0)),
        "CST-SharedDepth-Top6": ("#9467bd", "^", 100, (0.25, 1.5)),
        "CST-FusedEdge-Top6": ("#2ca02c", "*", 260, (0.35, -3.0)),
    }
    for name, (col, mk, sz, (dx, dy)) in styles.items():
        if name not in by_name:
            continue
        runs = by_name[name]
        x = np.mean([r["params"] for r in runs]) / 1e6
        y = 100.0 * np.mean([r["avg_acc"] for r in runs])
        yerr = 100.0 * np.std([r["avg_acc"] for r in runs])
        ax.errorbar(x, y, yerr=yerr, fmt="none", ecolor=col, capsize=3, alpha=0.7)
        ax.scatter(x, y, s=sz, color=col, marker=mk, edgecolor="black", linewidth=0.8, zorder=5)
        ax.annotate(f"{name}\n({y:.1f}%, {x:.2f}M)", (x, y), xytext=(x + dx, y + dy), fontsize=8,
                    fontweight="bold" if name == "CST-FusedEdge-Top6" else "normal")
    ax.set_xlabel("Total Active Parameters (Millions)")
    ax.set_ylabel("16-Task Average Accuracy (%)")
    ax.set_title("Suite E Pareto Frontier (9.8× Compression + Transfer)")
    ax.set_ylim(30, 106)
    ax.set_xlim(0, 9.5)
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
    se = Path("results/suite_e_16tasks_3seeds.json")
    if se.exists():
        plot_suite_e(se, Path("results/fig1_suite_e_scaling.png"))
    vc = Path("results/vit_cifar100_3seeds.json")
    if vc.exists():
        plot_vit_cifar100(vc, Path("results/fig2_vit_cifar100.png"))


if __name__ == "__main__":
    main()
