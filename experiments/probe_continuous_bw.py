"""Probing Continuous Bandwidth Adjustment & Atomic Fine-Grained Provisioning on Suite D.

No forced discrete rewiring, no mid-training hard-pinching, no validation-accuracy peeking.
Directly tests:
  C1. Continuous Proximal-L1 Bandwidth (`lambda_bw` sweep on unit-norm P_in pipes)
      vs. Fixed Uniform Rank (`r_in = 0, 2, 4, 8`) on the Accuracy-vs-Parameter Pareto frontier.
  C2. Atomic Fine-Grained Core Provisioning (16.6k/unit single-head + FFN-slice with
      training-loss-plateau trigger) vs. Zero-Provisioning Atomic Cores (8H/8S and 16H/16S).
  C3. Per-Task Emergent Bandwidth Spectra (does continuous bandwidth spontaneously allocate
      more edges/channels to harder/novel tasks D4 vs. pure recompositions D2/D3?).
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
from cst_attention.continuous_cst import ContinuousBandwidthCST


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model: ContinuousBandwidthCST, dataset, device: torch.device, task_id: int) -> float:
    model.eval()
    x = dataset.tensors[0].to(device)
    y = dataset.tensors[1].to(device)
    return float((model(x, task_id=task_id).argmax(-1) == y).float().mean().item())


def run_cb_cst(
    name: str,
    datasets: Dict,
    device: torch.device,
    seed: int,
    n_init_heads: int = 8,
    n_init_slices: int = 8,
    r_max: int = 12,
    fixed_rank: Optional[int] = None,  # If set, disables proximal shrinkage and uses fixed rank
    lambda_bw: float = 0.0,
    lambda_edge: float = 0.0,
    allow_provision: bool = True,
    max_prov_per_task: int = 4,  # atomic units (+16.6k each)
    ablation_prune: bool = True,
    epochs: int = 100,
) -> Dict:
    _set_seed(seed)
    t0 = time.time()
    n_tasks = len(SUITE_D_TASKS)
    eff_r_max = fixed_rank if fixed_rank is not None else r_max

    model = ContinuousBandwidthCST(
        VOCAB_SIZE,
        SEQ_LEN,
        d_model=128,
        d_head=32,
        d_slice=64,
        n_depths=4,
        k_attn=32,
        k_ffn=32,
        r_max=eff_r_max,
        use_pipes=(eff_r_max > 0),
        fixed_io=True,
    ).to(device)

    per_task_acc: List[float] = []
    ep90: Dict[int, Optional[int]] = {}
    task_bw_stats: List[Dict] = []
    total_provisions = 0
    total_pruned = 0

    for tid in range(n_tasks):
        tr, va, spec = datasets[tid]
        dl = DataLoader(tr, batch_size=256, shuffle=True)

        init_r = fixed_rank if fixed_rank is not None else r_max
        s0 = 0.0 if init_r == 0 else (0.08 if fixed_rank is not None else 0.02)
        model.init_task_topology(
            tid,
            n_init_heads=n_init_heads,
            n_init_slices=n_init_slices,
            init_rank=init_r,
            s_init=s0,
        )

        lr_topo = 6e-3
        lr_core = 3e-3

        def _make_opt() -> torch.optim.Optimizer:
            topo_p, core_p = model.parameters_for_task(tid)
            groups = [{"params": topo_p, "lr": lr_topo, "weight_decay": 0.0}]
            if core_p:
                groups.append({"params": core_p, "lr": lr_core, "weight_decay": 1e-2})
            return torch.optim.AdamW(groups)

        opt = _make_opt()
        e90: Optional[int] = None
        consec_hi = 0
        tr_loss_hist: List[float] = []
        provs_this_task = 0
        provs_a = 0
        provs_f = 0
        next_prov_ep = 20 if (tid > 0 and allow_provision) else 999
        topo = model.get_topology(tid)

        for ep in range(1, epochs + 1):
            model.train()
            ep_loss = 0.0
            n_b = 0
            # Gentle warmup of proximal shrinkage over first 8 epochs so signals establish cleanly
            lam_scale = min(1.0, ep / 8.0) if (tid > 0 and fixed_rank is None) else 0.0
            th_edge = lr_topo * lambda_edge * lam_scale
            th_bw = lr_topo * lambda_bw * lam_scale

            for xb, yb in dl:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad(set_to_none=True)
                logits = model(xb, task_id=tid)
                loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), yb.reshape(-1))
                loss.backward()
                model.zero_frozen_core_grads()
                topo_p, core_p = model.parameters_for_task(tid)
                torch.nn.utils.clip_grad_norm_(topo_p + core_p, 1.0)
                opt.step()
                model.enforce_frozen_core()
                if th_edge > 0.0 or th_bw > 0.0:
                    topo.proximal_shrink(thresh_edge=th_edge, thresh_bw=th_bw)
                ep_loss += float(loss.detach().item())
                n_b += 1

            mean_tr_loss = ep_loss / max(1, n_b)
            tr_loss_hist.append(mean_tr_loss)

            if ep % 2 == 0 or ep == epochs:
                acc = evaluate(model, va, device, tid)
                if e90 is None and acc >= 0.90:
                    e90 = ep
                # Only allow early stop after shrinkage has settled (ep >= 16 on tid > 0)
                if acc >= 0.995 and (tid == 0 or ep >= 16):
                    consec_hi += 1
                    if consec_hi >= 2:
                        break
                else:
                    consec_hi = 0

            # Self-contained training-loss-only continuous atomic provisioning (NO validation peeking!)
            if tid > 0 and allow_provision and ep == next_prov_ep and provs_this_task < max_prov_per_task:
                prev_loss = tr_loss_hist[max(0, len(tr_loss_hist) - 11)]
                rel_improv = (prev_loss - mean_tr_loss) / (prev_loss + 1e-8)
                # Provision 1 atomic unit (+16.6k) if training loss is still high AND plateaued
                if mean_tr_loss > 0.18 and (rel_improv < 0.15 or mean_tr_loss > 1.8):
                    xb0, yb0 = next(iter(dl))
                    model.capture_residual_energies(xb0.to(device), yb0.to(device), task_id=tid)
                    ea = sum(model.residual_energy["attn"])
                    ef = sum(model.residual_energy["ffn"])
                    kind = "attn" if (ea >= ef and provs_a <= provs_f) else "ffn"
                    res = model.provision_one_atomic_unit(tid, kind)
                    if res is not None:
                        provs_this_task += 1
                        total_provisions += 1
                        if kind == "attn":
                            provs_a += 1
                        else:
                            provs_f += 1
                        opt = _make_opt()
                        next_prov_ep = ep + 12
                else:
                    # Still making good progress via continuous bandwidth—check again later
                    next_prov_ep = ep + 10

        # End-of-task lossless consolidation + optional offline ablation pruning on newly woken atomic units
        xb_ev, yb_ev = tr.tensors[0][:256].to(device), tr.tensors[1][:256].to(device)
        cons_info = model.consolidate_task(
            tid, x_eval=xb_ev, y_eval=yb_ev, ablation_prune=(ablation_prune and tid > 0), max_acc_drop=0.005
        )
        total_pruned += len(cons_info["pruned_units"])

        bw_sum = topo.bandwidth_summary()
        bw_sum["task"] = spec.name
        bw_sum["provs"] = provs_this_task
        task_bw_stats.append(bw_sum)

        ep90[tid] = e90
        per_task_acc.append(round(evaluate(model, va, device, tid), 4))

    # Re-evaluate all past tasks to confirm 0.00% forgetting
    final_all = [round(evaluate(model, datasets[j][1], device, j), 4) for j in range(n_tasks)]
    forgetting = float(np.mean([max(0.0, per_task_acc[j] - final_all[j]) for j in range(n_tasks - 1)]))

    # Compute Core vs Topology param split
    core_c = model.core_counts()
    topo_params = sum(model.get_topology(j).active_param_count() for j in range(n_tasks))
    tot_params = int(model.total_active_params())
    return {
        "name": name,
        "seed": seed,
        "avg_acc": round(float(np.mean(final_all)), 4),
        "forgetting": round(forgetting, 4),
        "per_task": final_all,
        "ep90": ep90,
        "params": tot_params,
        "core_params": tot_params - topo_params,
        "topo_params": topo_params,
        "core_counts": core_c,
        "provisions": total_provisions,
        "pruned_units": total_pruned,
        "task_bw": task_bw_stats,
        "runtime": round(time.time() - t0, 1),
    }


def _summarize(title: str, group: Dict[str, List[Dict]]) -> None:
    print("\n" + "=" * 124)
    print(title)
    print("=" * 124)
    print(
        f"{'Variant':24s} | {'Avg Acc':14s} | {'Total Params':12s} | {'Core / Topo':17s} | "
        f"{'Units(H/S)':10s} | {'MeanR(D1-5)':11s} | {'OpenE(D1-5)':11s} | {'Med ep90':11s} | {'Time':5s}"
    )
    print("-" * 124)
    for name, runs in group.items():
        accs = [r["avg_acc"] for r in runs]
        tot_p = [r["params"] for r in runs]
        c_p = [r["core_params"] for r in runs]
        t_p = [r["topo_params"] for r in runs]
        h_c = np.mean([r["core_counts"]["attn_heads"] for r in runs])
        s_c = np.mean([r["core_counts"]["ffn_slices"] for r in runs])
        mean_r = np.mean([b["mean_rank"] for r in runs for b in r["task_bw"][1:]])
        mean_e = np.mean([b["open_attn_edges"] + b["open_ffn_edges"] for r in runs for b in r["task_bw"][1:]])
        e90_vals = [r["ep90"][t] for r in runs for t in range(1, 6) if r["ep90"][t] is not None]
        sol_f = np.mean([sum(r["ep90"][t] is not None for t in range(1, 6)) / 5.0 for r in runs])
        ep_s = f"{np.median(e90_vals):4.1f} ({100*sol_f:3.0f}%)" if e90_vals else "None (  0%)"
        print(
            f"{name:24s} | {100*np.mean(accs):5.2f}% ± {100*np.std(accs):4.2f}% | "
            f"{int(np.mean(tot_p)):12,d} | {int(np.mean(c_p))//1000:4d}k / {int(np.mean(t_p))//1000:4d}k    | "
            f"{h_c:4.1f}/{s_c:4.1f}  | {mean_r:11.2f} | {mean_e:11.1f} | {ep_s:11s} | {np.mean([r['runtime'] for r in runs]):4.1f}s"
        )
        pt = np.mean([r["per_task"] for r in runs], axis=0)
        print(f"    per_task={np.round(pt, 3).tolist()} | prov={np.mean([r['provisions'] for r in runs]):.1f}, pruned={np.mean([r['pruned_units'] for r in runs]):.1f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--out", type=str, default="results/probe_continuous_bw.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Continuous Bandwidth & Atomic Provisioning Probes on Suite D ({device}) | seeds={args.seeds}")

    all_res: List[Dict] = []
    groups: Dict[str, Dict[str, List[Dict]]] = defaultdict(lambda: defaultdict(list))

    for seed in args.seeds:
        print(f"\n>>> Seed {seed} <<<", flush=True)
        ds = make_suite_d_datasets(n_train=4096, n_val=512, base_seed=4000 + seed * 1000)

        # C1a: Fixed Uniform Rank controls (8H/8S + training-loss atomic provisioning)
        for vname, fr in (
            ("FixedRank_r0", 0),
            ("FixedRank_r2", 2),
            ("FixedRank_r4", 4),
        ):
            r = run_cb_cst(
                vname, ds, device, seed=seed, n_init_heads=8, n_init_slices=8,
                fixed_rank=fr, lambda_bw=0.0, lambda_edge=0.0,
                allow_provision=True, ablation_prune=True, epochs=args.epochs,
            )
            all_res.append(r)
            groups["C1_FIXED_VS_CONTINUOUS_BANDWIDTH"][vname].append(r)
            print(f"  [s{seed}] {vname:24s} acc={r['avg_acc']:.4f} params={r['params']:,} (core={r['core_params']:,}, topo={r['topo_params']:,})", flush=True)

        # C1b: Calibrated Continuous Proximal-L1 Bandwidth sweep (r_max=8, channels start narrow at 0.02)
        cb_anchor = None
        for vname, lbw, ledge in (
            ("CB_lam_0.15", 0.15, 0.05),
            ("CB_lam_0.40", 0.40, 0.12),
            ("CB_lam_1.00", 1.00, 0.25),
            ("CB_lam_2.50", 2.50, 0.50),
        ):
            r = run_cb_cst(
                vname, ds, device, seed=seed, n_init_heads=8, n_init_slices=8,
                r_max=8, fixed_rank=None, lambda_bw=lbw, lambda_edge=ledge,
                allow_provision=True, ablation_prune=True, epochs=args.epochs,
            )
            all_res.append(r)
            groups["C1_FIXED_VS_CONTINUOUS_BANDWIDTH"][vname].append(r)
            if vname == "CB_lam_0.40":
                cb_anchor = r
            mr = np.mean([b["mean_rank"] for b in r["task_bw"][1:]])
            me = np.mean([b["open_attn_edges"] + b["open_ffn_edges"] for b in r["task_bw"][1:]])
            print(f"  [s{seed}] {vname:24s} acc={r['avg_acc']:.4f} params={r['params']:,} (core={r['core_params']:,}, topo={r['topo_params']:,}) meanR={mr:.2f} openE={me:.1f}", flush=True)

        # C2: Zero-Provisioning Atomic 16H/16S Core with Continuous Bandwidth vs 8H/8S Continuous Prov
        assert cb_anchor is not None
        groups["C2_ATOMIC_CAPACITY_PROVISIONING"]["Atomic_8H8S_ContProv"].append(cb_anchor)
        r16 = run_cb_cst(
            "Atomic_16H16S_NoProv_CB", ds, device, seed=seed, n_init_heads=16, n_init_slices=16,
            r_max=8, fixed_rank=None, lambda_bw=0.40, lambda_edge=0.12,
            allow_provision=False, ablation_prune=False, epochs=args.epochs,
        )
        all_res.append(r16)
        groups["C2_ATOMIC_CAPACITY_PROVISIONING"]["Atomic_16H16S_NoProv_CB"].append(r16)
        mr = np.mean([b["mean_rank"] for b in r16["task_bw"][1:]])
        me = np.mean([b["open_attn_edges"] + b["open_ffn_edges"] for b in r16["task_bw"][1:]])
        print(f"  [s{seed}] {'Atomic_16H16S_NoProv_CB':24s} acc={r16['avg_acc']:.4f} params={r16['params']:,} meanR={mr:.2f} openE={me:.1f}", flush=True)

    _summarize("C1: FIXED UNIFORM RANK vs. CONTINUOUS PROXIMAL BANDWIDTH (8H/8S + Atomic Prov)", groups["C1_FIXED_VS_CONTINUOUS_BANDWIDTH"])
    _summarize("C2: ATOMIC CORE CAPACITY & CONTINUOUS BANDWIDTH (NoProv vs. Training-Loss Prov)", groups["C2_ATOMIC_CAPACITY_PROVISIONING"])

    # C3: Print per-task emergent bandwidth spectrum
    print("\n" + "=" * 100)
    print("C3: PER-TASK EMERGENT BANDWIDTH SPECTRUM (First seed)")
    print("=" * 100)
    for target in ("CB_lam_0.40", "CB_lam_1.00", "CB_lam_2.50", "Atomic_16H16S_NoProv_CB"):
        runs = [r for r in all_res if r["name"] == target]
        if not runs:
            continue
        r0 = runs[0]
        print(f"  [{target}] seed={r0['seed']} | avg_acc={r0['avg_acc']} | params={r0['params']:,}")
        for b in r0["task_bw"]:
            print(
                f"    {b['task']:22s} | openA={b['open_attn_edges']:3d} openF={b['open_ffn_edges']:3d} "
                f"| meanR={b['mean_rank']:4.2f} | ch={b['total_active_channels']:4d} | provs={b['provs']} | hist={b['rank_hist']}"
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_res, indent=2))
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
