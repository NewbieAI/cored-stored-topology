"""Independent Validation LR Sweep + 3-Seed Confirmation for Qwen2.5-1.5B SameTopo-28D-DecoupledQKV-r32.

Removes the v2.1/v2.2 tuning asymmetry where DecoupledQKV-r32 inherited lr=2e-3 from r21.
Sweeps the exact same LR grid {5e-4, 1e-3, 2e-3} on WikiText-2 validation (Seed 0) used for
PerDepthLoRA-r9, Paired-r32, and DecoupledQKV-r21, then runs Seeds 0, 1, 2 at its own
validation-selected LR.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from experiments.run_qwen15b_core_folding import (
    DEVICE,
    Qwen25CST,
    compute_qwen_block_influence,
    load_qwen_wt2,
    make_protected_fold_groups,
)
from experiments.run_qwen15b_same_topology_control import train_and_eval


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--out", type=str, default="results/qwen15b_decoupled_r32_sweep_3seeds.json")
    args = parser.parse_args()

    blocks = load_qwen_wt2()
    hf = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B", dtype=torch.bfloat16).eval().to(DEVICE)
    bis = compute_qwen_block_influence(hf, blocks["validation"])
    hf = hf.cpu()
    torch.cuda.empty_cache()

    kept_14, map_14to28 = make_protected_fold_groups(28, 14, bis)
    mfn = lambda: Qwen25CST(hf, kept_14, map_14to28, list(range(28)), pipe_mode="decoupled_qkv", pipe_rank=32)

    lr_grid = [5e-4, 1e-3, 2e-3]
    val_sweep: Dict[str, Dict] = {}
    best_lr = lr_grid[0]
    best_val = 1e9

    print("=== Independent Validation LR Sweep: SameTopo-28D-DecoupledQKV-r32 (Seed 0) ===", flush=True)
    for lr in lr_grid:
        r = train_and_eval(mfn, blocks["train"], blocks["validation"], blocks["test"], steps=args.steps, lr=lr, seed=0)
        val_sweep[str(lr)] = r
        print(
            f"  lr={lr:.1e} | tr={r['trainable_params']/1e6:5.2f}M | val={r['val_ppl']:6.2f} "
            f"test={r['test_ppl']:6.2f} | prefill={r['prefill_ms']:.1f}ms | t={r['runtime_s']}s",
            flush=True,
        )
        if r["val_ppl"] < best_val:
            best_val = r["val_ppl"]
            best_lr = lr

    print(f"-> Selected best val LR for DecoupledQKV-r32: {best_lr:.1e} (val={best_val:.2f})", flush=True)

    runs: List[Dict] = []
    for seed in args.seeds:
        if seed == 0 and str(best_lr) in val_sweep:
            r = dict(val_sweep[str(best_lr)])
        else:
            r = train_and_eval(mfn, blocks["train"], blocks["validation"], blocks["test"], steps=args.steps, lr=best_lr, seed=seed)
        r["name"] = "SameTopo-28D-DecoupledQKV-r32"
        r["seed"] = seed
        runs.append(r)
        print(
            f"  [s={seed}] DecoupledQKV-r32 (lr={best_lr:.1e}) | val={r['val_ppl']:6.2f} "
            f"test={r['test_ppl']:6.2f} | prefill={r['prefill_ms']:.1f}ms | t={r['runtime_s']}s",
            flush=True,
        )

    vp = [r["val_ppl"] for r in runs]
    tp = [r["test_ppl"] for r in runs]
    print(
        f"\n3-Seed Summary (lr={best_lr:.1e}): val={np.mean(vp):.2f}±{np.std(vp):.2f} | "
        f"test={np.mean(tp):.2f}±{np.std(tp):.2f}",
        flush=True,
    )

    out_obj = {
        "kept_14": kept_14,
        "map_14to28": map_14to28,
        "lr_grid": lr_grid,
        "val_lr_sweep_seed0": val_sweep,
        "selected_best_lr": best_lr,
        "runs_3seeds": runs,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_obj, indent=2))
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
