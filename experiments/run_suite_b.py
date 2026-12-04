"""Suite B: Low-Data Deep Repeated Composition (Sample Efficiency & Anti-Overfitting).

Tests models on the 6-step compositional program:
  shift_right -> bit_xor_rot -> neighbor_sum -> bit_xor_rot -> shift_right -> bit_xor_rot
across tight sample budgets N in {384, 512, 640, 768, 1024}.

Compares:
  1. Standard-6L      (6 disjoint Attn + 6 disjoint FFN layers)
  2. Looped-1x6       (1 shared Attn + 1 shared FFN looped 6 times)
  3. SoftMoE-2x6      (2 Attn + 2 FFN experts with differentiable softmax routing)
  4. DA-CST-NoDream   (shared start K=2 without Dream mitosis/scout/dedup)
  5. DA-CST-Full      (shared start K=2 + Dream Conflict Mitosis + Scout Wires + Procrustes Dedup)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from cst_attention.baselines import (
    LoopedTransformer,
    SoftMoETransformer,
    StandardTransformer,
)
from cst_attention.benchmarks import (
    SEQ_LEN,
    SUITE_B_TASK,
    VOCAB_SIZE,
    make_program_dataset,
)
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


def run_single(
    name: str,
    n_train: int,
    seed: int,
    device: torch.device,
    epochs: int = 160,
    batch_size: int = 128,
    d_model: int = 128,
    n_heads: int = 4,
    d_ff: int = 256,
    n_depths: int = 6,
) -> Dict:
    _set_seed(seed)
    tr = make_program_dataset(SUITE_B_TASK.pipeline, n_train, seed=5000 + seed * 100 + 1)
    va = make_program_dataset(SUITE_B_TASK.pipeline, 512, seed=5000 + seed * 100 + 2)
    dl = DataLoader(tr, batch_size=min(batch_size, n_train), shuffle=True)

    t0 = time.time()
    use_dream = False
    dream_cfg = DreamConfig(
        enable_scout=True,
        enable_bandwidth_adapt=True,
        enable_mitosis=True,
        enable_dedup=True,
        scout_threshold=0.10,
        scout_rank_init=2,
        scout_s_init=0.06,
        scout_gamma_init=0.15,
        max_scouts_per_dream=2,
        max_open_per_depth=3,
        conflict_cosine_threshold=-0.12,
        dedup_proc_threshold=0.22,
        dedup_verify_threshold=0.20,
    )

    if name == "Standard-6L":
        model: nn.Module = StandardTransformer(
            VOCAB_SIZE, SEQ_LEN, d_model=d_model, n_heads=n_heads, d_ff=d_ff, n_depths=n_depths, fixed_io=True
        ).to(device)
    elif name == "Looped-1x6":
        model = LoopedTransformer(
            VOCAB_SIZE, SEQ_LEN, d_model=d_model, n_heads=n_heads, d_ff=d_ff, n_depths=n_depths, fixed_io=True
        ).to(device)
    elif name == "SoftMoE-2x6":
        model = SoftMoETransformer(
            VOCAB_SIZE, SEQ_LEN, d_model=d_model, n_heads=n_heads, d_ff=d_ff, n_depths=n_depths,
            k_attn=2, k_ffn=2, fixed_io=True,
        ).to(device)
    elif name in ("DA-CST-NoDream", "DA-CST-Full"):
        use_dream = name == "DA-CST-Full"
        model = DACSTTransformer(
            VOCAB_SIZE, SEQ_LEN, d_model=d_model, n_heads=n_heads, d_ff=d_ff, n_depths=n_depths,
            k_attn=6, k_ffn=6, r_max=12, fixed_io=True,
        ).to(device)
        # Start compact with 2 shared Core modules across 6 depths (high early data density per param)
        model.init_topology_fresh(0, mode="shared_start", n_init_core=2, init_gamma=1.0)
    else:
        raise ValueError(name)

    def _make_opt() -> torch.optim.Optimizer:
        if isinstance(model, DACSTTransformer):
            return torch.optim.AdamW(model.parameters_for_task(0), lr=3e-3, weight_decay=2e-2)
        return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-3, weight_decay=2e-2)

    opt = _make_opt()
    best_acc = 0.0
    ep_90: Optional[int] = None
    dream_events: List[Dict] = []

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
            if acc > best_acc:
                best_acc = acc
            if ep_90 is None and acc >= 0.90:
                ep_90 = ep
            if acc >= 0.995:
                break

        if use_dream and isinstance(model, DACSTTransformer) and ep in (20, 40, 65, 95, 125):
            _capture_dream_batch(model, dl, device, max_batches=2)
            rep = run_dream_cycle(model, 0, dream_cfg, allow_consolidated_only_scout=False)
            if rep.mitosis_splits or rep.merges or rep.scouts_opened or rep.ranks_grown:
                dream_events.append(
                    {
                        "ep": ep,
                        "scouts": len(rep.scouts_opened),
                        "mitosis": rep.mitosis_splits,
                        "merges": rep.merges,
                        "grown": rep.ranks_grown,
                        "pinched": rep.ranks_pinched,
                    }
                )
                if rep.mitosis_splits:
                    opt = _make_opt()

    final_acc = evaluate(model, va, device)
    out = {
        "name": name,
        "n_train": n_train,
        "seed": seed,
        "best_val_acc": round(best_acc, 4),
        "final_val_acc": round(final_acc, 4),
        "epochs_to_90": ep_90,
        "active_params": int(model.total_active_params()),
        "runtime_sec": round(time.time() - t0, 2),
    }
    if isinstance(model, DACSTTransformer):
        out["core_counts"] = model.active_core_counts()
        out["dream_events"] = dream_events
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--n_list", type=int, nargs="+", default=[384, 512, 640, 768, 1024])
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--out", type=str, default="results/suite_b_results.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Suite B on {device} | n_list={args.n_list} | seeds={args.seeds}")

    results: List[Dict] = []
    for n_tr in args.n_list:
        print(f"\n=== N_train = {n_tr} ===")
        for name in ("Standard-6L", "Looped-1x6", "SoftMoE-2x6", "DA-CST-NoDream", "DA-CST-Full"):
            accs = []
            ep90s = []
            params_list = []
            for seed in args.seeds:
                r = run_single(name, n_tr, seed, device, epochs=args.epochs)
                results.append(r)
                accs.append(r["best_val_acc"])
                ep90s.append(r["epochs_to_90"])
                params_list.append(r["active_params"])
            print(
                f"{name:16s} | mean_best_acc={np.mean(accs):.4f} ± {np.std(accs):.4f} "
                f"| ep90={ep90s} | params≈{int(np.mean(params_list))}"
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
