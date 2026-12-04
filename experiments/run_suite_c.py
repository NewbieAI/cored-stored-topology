"""Suite C: Unstructured IID Control Benchmark ("Limited Cost to Everything Else").

Verifies that when a task has NO clean cross-layer reusable primitives (position-specific
irregular pairwise nonlinear sequence mapping), DA-CST's Conflict Mitosis + Bandwidth Growth
gracefully adapts and matches StandardTransformer accuracy at minimal compute/parameter overhead.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from cst_attention.baselines import LoopedTransformer, StandardTransformer
from cst_attention.benchmarks import SEQ_LEN, VOCAB_SIZE, make_suite_c_control_dataset
from cst_attention.cst_model import DACSTTransformer
from cst_attention.dream import DreamConfig, run_dream_cycle


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model: nn.Module, dataset, device: torch.device) -> float:
    model.eval()
    x = dataset.tensors[0].to(device)
    y = dataset.tensors[1].to(device)
    return float((model(x, task_id=0).argmax(dim=-1) == y).float().mean().item())


def _capture_dream_batch(
    model: DACSTTransformer, dl: DataLoader, device: torch.device, max_batches: int = 2
) -> None:
    model.train()
    model.dream_buffer.clear()
    model.set_capture_dream(True)
    n = 0
    for xb, yb in dl:
        xb, yb = xb.to(device), yb.to(device)
        model.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(xb, task_id=0).reshape(-1, VOCAB_SIZE), yb.reshape(-1))
        loss.backward()
        n += 1
        if n >= max_batches:
            break
    model.set_capture_dream(False)
    model.zero_grad(set_to_none=True)


def run_control(
    name: str,
    seed: int,
    device: torch.device,
    epochs: int = 120,
    n_train: int = 4096,
    batch_size: int = 256,
    d_model: int = 128,
    n_heads: int = 4,
    d_ff: int = 256,
    n_depths: int = 4,
) -> Dict:
    _set_seed(seed)
    tr, va = make_suite_c_control_dataset(n_train=n_train, n_val=512, seed=9000 + seed * 100)
    dl = DataLoader(tr, batch_size=batch_size, shuffle=True)

    t0 = time.time()
    use_dream = False
    dream_cfg = DreamConfig(
        enable_scout=True,
        enable_bandwidth_adapt=True,
        enable_mitosis=True,
        enable_dedup=True,
        conflict_cosine_threshold=-0.10,
        dedup_proc_threshold=0.20,
        dedup_verify_threshold=0.18,
    )

    if name == "Standard-4L":
        model: nn.Module = StandardTransformer(
            VOCAB_SIZE, SEQ_LEN, d_model=d_model, n_heads=n_heads, d_ff=d_ff, n_depths=n_depths, fixed_io=True
        ).to(device)
    elif name == "Looped-1x4":
        model = LoopedTransformer(
            VOCAB_SIZE, SEQ_LEN, d_model=d_model, n_heads=n_heads, d_ff=d_ff, n_depths=n_depths, fixed_io=True
        ).to(device)
    elif name in ("DA-CST-SharedStart", "DA-CST-DiagStart"):
        use_dream = True
        model = DACSTTransformer(
            VOCAB_SIZE, SEQ_LEN, d_model=d_model, n_heads=n_heads, d_ff=d_ff, n_depths=n_depths,
            k_attn=6, k_ffn=6, r_max=12, fixed_io=True,
        ).to(device)
        if name == "DA-CST-SharedStart":
            model.init_topology_fresh(0, mode="shared_start", n_init_core=2)
        else:
            model.init_topology_fresh(0, mode="diagonal", n_init_core=n_depths)
    else:
        raise ValueError(name)

    def _make_opt() -> torch.optim.Optimizer:
        params = model.parameters_for_task(0) if isinstance(model, DACSTTransformer) else [
            p for p in model.parameters() if p.requires_grad
        ]
        return torch.optim.AdamW(params, lr=3e-3, weight_decay=1e-2)

    opt = _make_opt()
    best_acc = 0.0
    n_splits = 0
    n_merges = 0
    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb, task_id=0).reshape(-1, VOCAB_SIZE), yb.reshape(-1))
            loss.backward()
            params = model.parameters_for_task(0) if isinstance(model, DACSTTransformer) else model.parameters()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

        if ep % 4 == 0 or ep == epochs:
            acc = evaluate(model, va, device)
            best_acc = max(best_acc, acc)

        if use_dream and isinstance(model, DACSTTransformer) and ep in (20, 40, 65, 90):
            _capture_dream_batch(model, dl, device, max_batches=2)
            rep = run_dream_cycle(model, 0, dream_cfg, allow_consolidated_only_scout=False)
            n_splits += len(rep.mitosis_splits)
            n_merges += len(rep.merges)
            if rep.mitosis_splits:
                opt = _make_opt()

    out = {
        "name": name,
        "seed": seed,
        "best_val_acc": round(best_acc, 4),
        "final_val_acc": round(evaluate(model, va, device), 4),
        "active_params": int(model.total_active_params()),
        "runtime_sec": round(time.time() - t0, 2),
        "mitosis_splits": n_splits,
        "merges": n_merges,
    }
    if isinstance(model, DACSTTransformer):
        out["core_counts"] = model.active_core_counts()
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--out", type=str, default="results/suite_c_results.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Suite C (Unstructured Control) on {device} | seeds={args.seeds}")

    results: List[Dict] = []
    for name in ("Standard-4L", "Looped-1x4", "DA-CST-SharedStart", "DA-CST-DiagStart"):
        accs, times, params = [], [], []
        for seed in args.seeds:
            r = run_control(name, seed, device, epochs=args.epochs)
            results.append(r)
            accs.append(r["best_val_acc"])
            times.append(r["runtime_sec"])
            params.append(r["active_params"])
        print(
            f"{name:20s} | mean_acc={np.mean(accs):.4f} ± {np.std(accs):.4f} "
            f"| params≈{int(np.mean(params))} | mean_t={np.mean(times):.2f}s"
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
