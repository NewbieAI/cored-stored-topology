"""Step 2 Probe: Zero-Materialization P_in (Shared-Depth vs. Fused-Edge) & Strict O(L*k) Sparse Top-k.

3-seed benchmark on hardened all-dynamic Suite D (D0..D5) comparing:
  1. SharedDepth_AllOpen    (shared P_in[l] r=8, all consolidated open — reference)
  2. SharedDepth_WarmupTop4 (shared P_in[l] r=8, 12-ep warmup -> lock strict Top-4/depth)
  3. SharedDepth_ST_Top4    (shared P_in[l] r=8, strict O(L*k) Top-4 from epoch 1!)
  4. FusedEdge_WarmupTop4   (fused post-LN per-edge P_in r=2, 12-ep warmup -> lock strict Top-4/depth)
  5. FusedEdge_ST_Top4      (fused post-LN per-edge P_in r=2, strict O(L*k) Top-4 from epoch 1!)
  6. NoPipe_WarmupTop4      (zero pipes — scalar gates only, lock strict Top-4/depth)
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from cst_attention.benchmarks import SEQ_LEN, SUITE_D_TASKS, VOCAB_SIZE, make_suite_d_datasets
from cst_attention.scalable_cst import ScalableCSTSequenceModel


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model: ScalableCSTSequenceModel, dataset, device: torch.device, task_id: int) -> float:
    model.eval()
    x = dataset.tensors[0].to(device)
    y = dataset.tensors[1].to(device)
    return float((model(x, task_id=task_id).argmax(-1) == y).float().mean().item())


def train_scalable_sequence(
    name: str,
    datasets: Dict,
    device: torch.device,
    seed: int,
    pipe_mode: str,
    pipe_rank: int,
    sparse_mode: str,
    top_k: int = 4,
    n_init_heads: int = 8,
    n_init_slices: int = 8,
    warmup_epochs: int = 12,
    epochs: int = 90,
    max_prov_per_task: int = 4,
) -> Dict:
    _set_seed(seed)
    t0 = time.time()
    n_tasks = len(datasets)

    model = ScalableCSTSequenceModel(
        VOCAB_SIZE, SEQ_LEN, d_model=128, d_head=32, d_slice=64, n_depths=4,
        k_attn=64, k_ffn=64, pipe_mode=pipe_mode, pipe_rank=pipe_rank,
        sparse_mode=sparse_mode, top_k=top_k,
    ).to(device)
    bb = model.backbone

    per_task_peak: List[float] = []
    ep90: Dict[int, Optional[int]] = {}
    total_provs = 0
    core_growth: List[Dict] = []

    for tid in range(n_tasks):
        tr, va, spec = datasets[tid]
        dl = DataLoader(tr, batch_size=256, shuffle=True)
        bb.init_task_topology(tid, n_init_heads=n_init_heads, n_init_slices=n_init_slices)
        topo = bb.get_topology(tid)

        def _make_opt() -> torch.optim.Optimizer:
            tp, cp = bb.parameters_for_task(tid)
            groups = [{"params": tp, "lr": 6e-3, "weight_decay": 1e-3}]
            if cp:
                groups.append({"params": cp, "lr": 3e-3, "weight_decay": 1e-2})
            return torch.optim.AdamW(groups)

        opt = _make_opt()
        e90: Optional[int] = None
        consec_hi = 0
        tr_loss_hist: List[float] = []
        provs_this = 0
        provs_a = 0
        provs_f = 0
        next_prov_ep = 20 if tid > 0 else 999

        for ep in range(1, epochs + 1):
            model.train()
            # Decaying exploration noise for st_topk during first 15 epochs
            if sparse_mode == "st_topk" and tid > 0 and not topo.sparse_locked:
                bb._st_noise_std = max(0.0, 0.5 * (1.0 - ep / 18.0))
            else:
                bb._st_noise_std = 0.0

            ep_loss = 0.0
            n_b = 0
            for xb, yb in dl:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(xb, task_id=tid).reshape(-1, VOCAB_SIZE), yb.reshape(-1))
                loss.backward()
                bb.zero_frozen_core_grads()
                tp, cp = bb.parameters_for_task(tid)
                torch.nn.utils.clip_grad_norm_(tp + cp, 1.0)
                opt.step()
                bb.enforce_frozen_core()
                ep_loss += float(loss.detach().item())
                n_b += 1

            mean_tr_loss = ep_loss / max(1, n_b)
            tr_loss_hist.append(mean_tr_loss)

            # Lock strict Top-k sparse topology after warmup_epochs
            if tid > 0 and sparse_mode == "warmup_topk" and ep == warmup_epochs and not topo.sparse_locked:
                topo.lock_topk(k_keep=top_k)

            if ep % 2 == 0 or ep == epochs:
                acc = evaluate(model, va, device, tid)
                if e90 is None and acc >= 0.90:
                    e90 = ep
                # Only early stop after sparse lock if in warmup_topk mode
                can_stop = (tid == 0) or (sparse_mode != "warmup_topk") or topo.sparse_locked
                if can_stop and mean_tr_loss < 0.05 and acc >= 0.995:
                    consec_hi += 1
                    if consec_hi >= 2:
                        break
                else:
                    consec_hi = 0

            # Training-loss-only atomic provisioning (+16.6k/unit, zero validation peeking)
            if tid > 0 and ep == next_prov_ep and provs_this < max_prov_per_task:
                prev_loss = tr_loss_hist[max(0, len(tr_loss_hist) - 11)]
                rel_improv = (prev_loss - mean_tr_loss) / (prev_loss + 1e-8)
                if mean_tr_loss > 0.18 and (rel_improv < 0.15 or mean_tr_loss > 1.8):
                    xb0, yb0 = next(iter(dl))
                    model.capture_residual_energies(xb0.to(device), yb0.to(device), task_id=tid)
                    ea = sum(bb.residual_energy["attn"])
                    ef = sum(bb.residual_energy["ffn"])
                    kind = "attn" if (ea >= ef and provs_a <= provs_f) else "ffn"
                    if bb.provision_one_atomic_unit(tid, kind) is not None:
                        provs_this += 1
                        total_provs += 1
                        if kind == "attn":
                            provs_a += 1
                        else:
                            provs_f += 1
                        opt = _make_opt()
                        next_prov_ep = ep + 12
                else:
                    next_prov_ep = ep + 10

        cc = bb.consolidate_task(tid)
        core_growth.append(
            {
                "task": tid,
                "name": spec.name,
                "provs": provs_this,
                "heads": cc["attn_heads"],
                "slices": cc["ffn_slices"],
                "total_params": bb.total_active_params(),
            }
        )
        ep90[tid] = e90
        per_task_peak.append(round(evaluate(model, va, device, tid), 4))

    final_all = [round(evaluate(model, datasets[j][1], device, j), 4) for j in range(n_tasks)]
    forgetting = float(np.mean([max(0.0, per_task_peak[j] - final_all[j]) for j in range(n_tasks - 1)]))
    return {
        "name": name,
        "seed": seed,
        "avg_acc": round(float(np.mean(final_all)), 4),
        "forgetting": round(forgetting, 4),
        "per_task": final_all,
        "ep90": ep90,
        "params": int(bb.total_active_params()),
        "core_params": int(bb.core_param_count()),
        "topo_params": int(bb.topo_param_count()),
        "core_counts": bb.core_counts(),
        "provisions": total_provs,
        "core_growth": core_growth,
        "runtime": round(time.time() - t0, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=90)
    parser.add_argument("--out", type=str, default="results/probe_scalable_suite_d.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Step 2 Scalable CST Probe on Suite D ({device}) | seeds={args.seeds}")

    configs = [
        ("SharedDepth_AllOpen", "shared_depth", 8, "all_open"),
        ("SharedDepth_WarmupTop4", "shared_depth", 8, "warmup_topk"),
        ("SharedDepth_ST_Top4", "shared_depth", 8, "st_topk"),
        ("FusedEdge_WarmupTop4", "fused_edge", 2, "warmup_topk"),
        ("FusedEdge_ST_Top4", "fused_edge", 2, "st_topk"),
        ("NoPipe_WarmupTop4", "none", 0, "warmup_topk"),
    ]

    all_res: List[Dict] = []
    by_name: Dict[str, List[Dict]] = defaultdict(list)

    for seed in args.seeds:
        print(f"\n>>> Seed {seed} <<<", flush=True)
        ds = make_suite_d_datasets(n_train=4096, n_val=512, base_seed=4000 + seed * 1000)
        for vname, pmode, prank, smode in configs:
            r = train_scalable_sequence(
                vname, ds, device, seed=seed, pipe_mode=pmode, pipe_rank=prank,
                sparse_mode=smode, top_k=4, epochs=args.epochs,
            )
            all_res.append(r)
            by_name[vname].append(r)
            cc = r["core_counts"]
            print(
                f"  [s{seed}] {vname:24s} | acc={r['avg_acc']:.4f} | params={r['params']:7,d} "
                f"(core={r['core_params']:,}, topo={r['topo_params']:,}) | H/S={cc['attn_heads']}/{cc['ffn_slices']} | t={r['runtime']}s",
                flush=True,
            )

    print("\n" + "=" * 120)
    print("STEP 2 SUMMARY (3 SEEDS, SUITE D): SHARED-DEPTH vs. FUSED-EDGE P_in & STRICT O(L*k) SPARSE TOP-4 ROUTING")
    print("=" * 120)
    print(
        f"{'Variant':24s} | {'Avg Acc':14s} | {'Forgetting':10s} | {'Total Params':12s} | "
        f"{'Core / Topo':15s} | {'H / S':9s} | {'Med ep90':11s} | {'Time':6s}"
    )
    print("-" * 120)
    for name, runs in by_name.items():
        accs = [r["avg_acc"] for r in runs]
        tot_p = [r["params"] for r in runs]
        c_p = [r["core_params"] for r in runs]
        t_p = [r["topo_params"] for r in runs]
        h_c = np.mean([r["core_counts"]["attn_heads"] for r in runs])
        s_c = np.mean([r["core_counts"]["ffn_slices"] for r in runs])
        e90s = [r["ep90"][t] for r in runs for t in range(1, 6) if r["ep90"][t] is not None]
        sf = np.mean([sum(r["ep90"][t] is not None for t in range(1, 6)) / 5.0 for r in runs])
        ep_s = f"{np.median(e90s):4.1f} ({100*sf:3.0f}%)" if e90s else "None (  0%)"
        print(
            f"{name:24s} | {100*np.mean(accs):5.2f}% ± {100*np.std(accs):4.2f}% | "
            f"{100*np.mean([r['forgetting'] for r in runs]):5.2f}%     | {int(np.mean(tot_p)):12,d} | "
            f"{int(np.mean(c_p))//1000:4d}k / {int(np.mean(t_p))//1000:4d}k  | "
            f"{h_c:4.1f}/{s_c:4.1f} | {ep_s:11s} | {np.mean([r['runtime'] for r in runs]):5.1f}s"
        )
        pt = np.mean([r["per_task"] for r in runs], axis=0)
        print(f"    per_task={np.round(pt, 3).tolist()} | prov={np.mean([r['provisions'] for r in runs]):.1f}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_res, indent=2))
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
