"""Experiment 3: Closure Controls for Split-CIFAR-100 ViT.

Closes both remaining reviewer questions from the Split-CIFAR-100 ViT benchmark:
  1. Parameter-matched LoRA controls: LoRA-Frozen-ViT-r2 (~2.07M) and LoRA-Frozen-ViT-r4 (~2.32M)
     vs CST-ViT-Fused-r4 (1.99M) and CST-ViT-Shared-r8 (1.63M).
  2. 2-Stage Warmup-Prune Sparse Training on CST-ViT:
     Run AllOpen for warmup_epochs=6, then lock to Top-2k (12/depth) for the remaining 34 epochs,
     then final lock to Top-k (6/depth) — measuring speedup vs TIL/CIL accuracy.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from run_vit_cifar100 import (
    LoRAFrozenViT,
    ScalableCSTViT,
    _set_seed,
    eval_cil_task_agnostic,
    eval_til,
    load_split_cifar100,
)


def run_lora_rank(splits: Dict, device: torch.device, seed: int, rank: int, epochs_per_task: int = 40, batch_size: int = 256) -> Dict:
    _set_seed(seed)
    t0 = time.time()
    n_tasks = len(splits)
    test_splits = {t: splits[t][1] for t in range(n_tasks)}
    model = LoRAFrozenViT(d_model=192, n_heads=6, d_ff=384, n_depths=6, lora_r=rank, n_tasks=n_tasks).to(device)

    acc_mat = np.zeros((n_tasks, n_tasks))
    peak = np.zeros(n_tasks)
    for tid in range(n_tasks):
        tr_sp, _ = splits[tid]
        if tid > 0:
            model.add_task_lora(tid)
        params = model.parameters_for_task(tid)
        lr = 1.5e-3 if tid == 0 else 3e-3
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_per_task)
        for _ in range(epochs_per_task):
            model.train()
            for xb, yb in tr_sp.iter_batches(batch_size=batch_size, shuffle=True):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    loss = F.cross_entropy(model(xb, task_id=tid), yb, label_smoothing=0.05)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
            sched.step()
        if tid == 0:
            model.freeze_backbone()
        for j in range(tid + 1):
            acc_mat[tid, j] = eval_til(model, test_splits[j], device, j)
        peak[tid] = float(acc_mat[tid, tid])

    final = acc_mat[-1]
    forg = float(np.mean([max(0.0, peak[j] - final[j]) for j in range(n_tasks - 1)]))
    cil_acc, route_acc = eval_cil_task_agnostic(model, test_splits, device, n_tasks=n_tasks, is_independent=False)
    return {
        "name": f"LoRA-Frozen-ViT-r{rank}",
        "seed": seed,
        "til_avg_acc": round(float(final.mean()), 4),
        "til_per_task": [round(float(x), 4) for x in final],
        "forgetting": round(forg, 4),
        "cil_100way_acc": round(cil_acc, 4),
        "task_route_acc": round(route_acc, 4),
        "params": int(model.total_active_params()),
        "runtime": round(time.time() - t0, 1),
    }


def run_cst_warmup_sparse(
    name: str,
    splits: Dict,
    device: torch.device,
    seed: int,
    pipe_mode: str = "fused_edge",
    pipe_rank: int = 4,
    warmup_epochs: int = 6,
    mid_topk: int = 10,
    top_k: int = 6,
    epochs_per_task: int = 40,
    polish_epochs: int = 6,
    batch_size: int = 256,
) -> Dict:
    _set_seed(seed)
    t0 = time.time()
    n_tasks = len(splits)
    test_splits = {t: splits[t][1] for t in range(n_tasks)}

    model = ScalableCSTViT(
        d_model=192, d_head=32, d_slice=64, n_depths=6, k_attn=96, k_ffn=96,
        pipe_mode=pipe_mode, pipe_rank=pipe_rank, top_k=top_k, n_tasks=n_tasks,
    ).to(device)
    bb = model.backbone
    peak_til = []

    for tid in range(n_tasks):
        tr_sp, _ = splits[tid]
        bb.init_task_topology(tid, n_init_heads=18, n_init_slices=18)
        topo = bb.get_topology(tid)

        def _make_opt(lr_scale: float = 1.0):
            tp, cp = bb.parameters_for_task(tid)
            head_p = list(model.heads[tid].parameters())
            stem_p = [p for p in model.stem.parameters() if p.requires_grad]
            groups = [{"params": tp + head_p, "lr": (3e-3 if tid > 0 else 1.5e-3) * lr_scale, "weight_decay": 2e-2}]
            if cp or stem_p:
                groups.append({"params": cp + stem_p, "lr": 1.5e-3 * lr_scale, "weight_decay": 5e-2})
            return torch.optim.AdamW(groups)

        opt = _make_opt()
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_per_task)

        for ep in range(1, epochs_per_task + 1):
            # 2-Stage Warmup-Prune: after brief AllOpen warmup, prune to mid_topk active edges!
            if tid > 0 and ep == warmup_epochs + 1:
                topo.lock_topk(k_keep=mid_topk)
            model.train()
            for xb, yb in tr_sp.iter_batches(batch_size=batch_size, shuffle=True):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    loss = F.cross_entropy(model(xb, task_id=tid), yb, label_smoothing=0.05)
                loss.backward()
                bb.zero_frozen_core_grads()
                all_p = [p for g in opt.param_groups for p in g["params"]]
                torch.nn.utils.clip_grad_norm_(all_p, 1.0)
                opt.step()
                bb.enforce_frozen_core()
            sched.step()

        if tid > 0:
            topo.lock_topk(k_keep=top_k)
            opt_p = _make_opt(lr_scale=0.35)
            for _ in range(polish_epochs):
                model.train()
                for xb, yb in tr_sp.iter_batches(batch_size=batch_size, shuffle=True):
                    opt_p.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        loss_p = F.cross_entropy(model(xb, task_id=tid), yb, label_smoothing=0.05)
                    loss_p.backward()
                    bb.zero_frozen_core_grads()
                    all_p = [p for g in opt_p.param_groups for p in g["params"]]
                    torch.nn.utils.clip_grad_norm_(all_p, 1.0)
                    opt_p.step()
                    bb.enforce_frozen_core()

        if tid == 0:
            model.freeze_stem()
        cc = bb.consolidate_task(tid)
        peak_til.append(round(eval_til(model, test_splits[tid], device, tid), 4))

    final_til = [round(eval_til(model, test_splits[j], device, j), 4) for j in range(n_tasks)]
    forg = float(np.mean([max(0.0, peak_til[j] - final_til[j]) for j in range(n_tasks - 1)]))
    cil_acc, route_acc = eval_cil_task_agnostic(model, test_splits, device, n_tasks=n_tasks, is_independent=False)
    return {
        "name": name,
        "seed": seed,
        "til_avg_acc": round(float(np.mean(final_til)), 4),
        "til_per_task": final_til,
        "forgetting": round(forg, 4),
        "cil_100way_acc": round(cil_acc, 4),
        "task_route_acc": round(route_acc, 4),
        "params": int(model.total_active_params()),
        "core_counts": cc,
        "runtime": round(time.time() - t0, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out", type=str, default="results/vit_closure_controls_3seeds.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = load_split_cifar100("data", n_tasks=10, device=device)

    all_res: List[Dict] = []
    for seed in args.seeds:
        print(f"\n=== SEED {seed} ===")
        for r in (2, 4):
            res = run_lora_rank(splits, device, seed, rank=r)
            all_res.append(res)
            print(f"{res['name']:28s} | TIL={100*res['til_avg_acc']:.2f}% | CIL={100*res['cil_100way_acc']:.2f}% | params={res['params']:,} | t={res['runtime']}s")

        res = run_cst_warmup_sparse("CST-ViT-Fused-r4-WarmupSparse", splits, device, seed, pipe_mode="fused_edge", pipe_rank=4, warmup_epochs=6, mid_topk=10, top_k=6)
        all_res.append(res)
        print(f"{res['name']:28s} | TIL={100*res['til_avg_acc']:.2f}% | CIL={100*res['cil_100way_acc']:.2f}% | params={res['params']:,} | t={res['runtime']}s")

        res = run_cst_warmup_sparse("CST-ViT-Shared-r8-WarmupSparse", splits, device, seed, pipe_mode="shared_depth", pipe_rank=8, warmup_epochs=6, mid_topk=10, top_k=6)
        all_res.append(res)
        print(f"{res['name']:28s} | TIL={100*res['til_avg_acc']:.2f}% | CIL={100*res['cil_100way_acc']:.2f}% | params={res['params']:,} | t={res['runtime']}s")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(all_res, f, indent=2)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
