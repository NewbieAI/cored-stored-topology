"""Aggregate multi-seed results and generate publication-quality plots for DA-CST."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np


def summarize_suite_a(path: Path) -> Dict[str, Dict]:
    data = json.loads(path.read_text())
    by_name: Dict[str, List[Dict]] = defaultdict(list)
    for r in data:
        by_name[r["name"]].append(r)

    summary: Dict[str, Dict] = {}
    print("\n" + "=" * 112)
    print("SUITE A — ZERO-REPLAY CONTINUAL COMPOSITIONAL LEARNING (8 TASKS T0 -> T7, 3 SEEDS)")
    print("=" * 112)
    header = (
        f"{'Method':20s} | {'Avg Acc':14s} | {'Forgetting':12s} | {'Active Params':14s} | "
        f"{'Core (A/F)':10s} | {'Med ep90 (T1-7)':15s} | {'Runtime':8s}"
    )
    print(header)
    print("-" * 112)

    for name, runs in by_name.items():
        accs = [r["final_avg_acc"] for r in runs]
        forgs = [r["avg_forgetting"] for r in runs]
        params = [r["active_params"] for r in runs]
        times = [r["runtime_sec"] for r in runs]

        # Collect epochs-to-90 on T1..T7 (if solved) and fraction of tasks solved >= 90%
        ep90_vals = []
        solved_frac = []
        for r in runs:
            e90 = r["epochs_to_90"]
            task_vals = [e90[str(t)] if str(t) in e90 else e90.get(t) for t in range(1, 8)]
            solved = [v for v in task_vals if v is not None]
            solved_frac.append(len(solved) / 7.0)
            ep90_vals.extend(solved)

        ep_str = (
            f"{np.median(ep90_vals):4.1f} ({100*np.mean(solved_frac):3.0f}%)"
            if ep90_vals
            else "None (  0%)"
        )

        if "core_counts" in runs[0]:
            ca = np.mean([r["core_counts"]["attn_consolidated"] for r in runs])
            cf = np.mean([r["core_counts"]["ffn_consolidated"] for r in runs])
            core_str = f"{ca:4.1f}/{cf:4.1f}"
        else:
            core_str = "   n/a    "

        print(
            f"{name:20s} | {100*np.mean(accs):5.2f}% ± {100*np.std(accs):4.2f}% | "
            f"{100*np.mean(forgs):5.2f}% ± {100*np.std(forgs):3.2f}% | "
            f"{int(np.mean(params)):9,d} ± {int(np.std(params)):6,d} | "
            f"{core_str:10s} | {ep_str:15s} | {np.mean(times):6.1f}s"
        )

        # Per-task mean accuracy & mean ep90
        per_task_acc = np.mean([r["final_per_task"] for r in runs], axis=0)
        per_task_ep90 = []
        for t in range(8):
            vals = []
            for r in runs:
                e90 = r["epochs_to_90"]
                v = e90[str(t)] if str(t) in e90 else e90.get(t)
                if v is not None:
                    vals.append(v)
            per_task_ep90.append(round(float(np.mean(vals)), 1) if vals else None)

        summary[name] = {
            "acc_mean": float(np.mean(accs)),
            "acc_std": float(np.std(accs)),
            "forg_mean": float(np.mean(forgs)),
            "params_mean": float(np.mean(params)),
            "params_std": float(np.std(params)),
            "time_mean": float(np.mean(times)),
            "per_task_acc": [round(float(x), 4) for x in per_task_acc],
            "per_task_ep90": per_task_ep90,
        }

    print("\nPer-Task Final Accuracy (mean over seeds):")
    for name, s in summary.items():
        print(f"  {name:20s}: {s['per_task_acc']}")
    print("\nPer-Task Epochs-to-90% (mean over solved seeds):")
    for name, s in summary.items():
        print(f"  {name:20s}: {s['per_task_ep90']}")
    return summary


def summarize_suite_c(path: Path) -> Dict[str, Dict]:
    data = json.loads(path.read_text())
    by_name: Dict[str, List[Dict]] = defaultdict(list)
    for r in data:
        by_name[r["name"]].append(r)

    print("\n" + "=" * 86)
    print("SUITE C — UNSTRUCTURED IID CONTROL (LIMITED COST TO EVERYTHING ELSE, 3 SEEDS)")
    print("=" * 86)
    summary: Dict[str, Dict] = {}
    for name, runs in by_name.items():
        accs = [r["best_val_acc"] for r in runs]
        params = [r["active_params"] for r in runs]
        times = [r["runtime_sec"] for r in runs]
        print(
            f"{name:20s} | acc={100*np.mean(accs):5.2f}% ± {100*np.std(accs):4.2f}% "
            f"| params={int(np.mean(params)):9,d} | runtime={np.mean(times):5.2f}s"
        )
        summary[name] = {
            "acc_mean": float(np.mean(accs)),
            "acc_std": float(np.std(accs)),
            "params_mean": float(np.mean(params)),
            "time_mean": float(np.mean(times)),
        }
    return summary


def plot_suite_a(summary: Dict[str, Dict], out_png: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=150)

    # Panel 1: Accuracy vs Active Parameters (Pareto Frontier)
    ax = axes[0]
    colors = {
        "Standard-Seq": "#8c8c8c",
        "EWC-Transformer": "#d62728",
        "SoftMoE-Seq": "#ff7f0e",
        "Adapter-Frozen": "#9467bd",
        "Adapter-Frozen-r32": "#8c564b",
        "Independent-8x": "#1f77b4",
        "DA-CST-NoDream": "#17becf",
        "DA-CST-NoDedup": "#bcbd22",
        "DA-CST-Full": "#2ca02c",
    }
    offsets = {
        "Standard-Seq": (0.12, -5.0),
        "EWC-Transformer": (0.12, 2.5),
        "SoftMoE-Seq": (0.12, -4.5),
        "Adapter-Frozen": (-0.10, 4.5),
        "Adapter-Frozen-r32": (0.10, 2.5),
        "Independent-8x": (-1.05, -6.0),
        "DA-CST-NoDream": (0.10, -5.0),
        "DA-CST-NoDedup": (0.10, 2.5),
        "DA-CST-Full": (-0.28, -9.5),
    }
    for name, s in summary.items():
        x = s["params_mean"] / 1e6
        y = 100.0 * s["acc_mean"]
        marker = "*" if name == "DA-CST-Full" else "o"
        ms = 220 if name == "DA-CST-Full" else 90
        ax.scatter(x, y, s=ms, color=colors.get(name, "black"), marker=marker, zorder=5, edgecolor="black", linewidth=0.8)
        dx, dy = offsets.get(name, (0.08, 2.0))
        ax.annotate(name, (x, y), xytext=(x + dx, y + dy), fontsize=8, fontweight="bold" if "DA-CST-Full" in name else "normal")
    ax.set_xlabel("Total Active Parameters (Millions)")
    ax.set_ylabel("Final Average Accuracy across 8 Tasks (%)")
    ax.set_title("Pareto Frontier: Accuracy vs. Parameters")
    ax.set_ylim(0, 108)
    ax.grid(True, alpha=0.3)

    # Panel 2: Per-Task Accuracy across T0..T7
    ax = axes[1]
    tasks = np.arange(8)
    for name in ("EWC-Transformer", "Adapter-Frozen-r32", "DA-CST-NoDream", "DA-CST-Full"):
        if name in summary:
            ax.plot(
                tasks,
                [100 * v for v in summary[name]["per_task_acc"]],
                marker="o",
                linewidth=2.5 if name == "DA-CST-Full" else 1.8,
                color=colors.get(name, "black"),
                label=name,
            )
    ax.set_xticks(tasks)
    ax.set_xticklabels([f"T{i}" for i in tasks])
    ax.set_ylabel("Final Val Accuracy (%)")
    ax.set_title("Final Accuracy After Training T0 → T7")
    ax.set_ylim(0, 106)
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(True, alpha=0.3)

    # Panel 3: Forward Transfer (Epochs to 90% Accuracy on T1..T7)
    ax = axes[2]
    compare = ["Independent-8x", "DA-CST-NoDream", "DA-CST-Full"]
    width = 0.26
    t_idx = np.arange(1, 8)
    for idx, name in enumerate(compare):
        if name not in summary:
            continue
        vals = [summary[name]["per_task_ep90"][t] or 100.0 for t in t_idx]
        ax.bar(
            t_idx + (idx - 1) * width,
            vals,
            width=width,
            color=colors.get(name, "gray"),
            label=name,
            edgecolor="black",
            linewidth=0.5,
        )
    ax.set_xticks(t_idx)
    ax.set_xticklabels([f"T{i}" for i in t_idx])
    ax.set_ylabel("Epochs to 90% Accuracy (Lower = Faster)")
    ax.set_title("Forward Transfer Speed (T1–T7)")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png)
    print(f"\nSaved plot to {out_png}")


def main() -> None:
    sa_path = Path("results/suite_a_3seeds.json")
    sc_path = Path("results/suite_c_3seeds.json")
    if sa_path.exists():
        sa_sum = summarize_suite_a(sa_path)
        plot_suite_a(sa_sum, Path("results/suite_a_summary.png"))
    if sc_path.exists():
        summarize_suite_c(sc_path)


if __name__ == "__main__":
    main()
