"""Focused 3-Seed Probe: Early vs. Post-Grokking Continuous Bandwidth Compression vs. Fixed Rank.

Tests 4 clean variants on hardened all-dynamic Suite D (D0..D5), all sharing identical
Atomic Core (8H/8S initial, +16.6k training-loss-only atomic provisioning):
  1. FixedRank_r0          (zero pipes — pure scalar gates over atomic single heads/slices)
  2. FixedRank_r2          (fixed uniform rank-2 P_in pipes)
  3. CB_EarlyShrink        (proximal L1 active from epoch 1 — tests pre-grokking interference)
  4. CB_PostGrokCompress   (zero L1 until tr_loss < 0.15, then 20 epochs of smooth proximal L1
                            compression on P_in singular values & edge gates -> lossless strip)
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


def run_variant(
    name: str,
    datasets: Dict,
    device: torch.device,
    seed: int,
    mode: str,  # "fixed_r0", "fixed_r2", "early_shrink", "postgrok_compress"
    epochs: int = 90,
    compress_epochs: int = 20,
) -> Dict:
    _set_seed(seed)
    t0 = time.time()
    n_tasks = len(SUITE_D_TASKS)

    if mode == "fixed_r0":
        r_max, use_pipes = 0, False
    elif mode == "fixed_r2":
        r_max, use_pipes = 2, True
    else:
        r_max, use_pipes = 8, True

    model = ContinuousBandwidthCST(
        VOCAB_SIZE, SEQ_LEN, d_model=128, d_head=32, d_slice=64,
        n_depths=4, k_attn=32, k_ffn=32, r_max=r_max, use_pipes=use_pipes, fixed_io=True,
    ).to(device)

    per_task_peak: List[float] = []
    ep90: Dict[int, Optional[int]] = {}
    task_bw_stats: List[Dict] = []
    total_provisions = 0
    total_pruned = 0

    for tid in range(n_tasks):
        tr, va, spec = datasets[tid]
        dl = DataLoader(tr, batch_size=256, shuffle=True)

        s0 = 0.0 if r_max == 0 else (0.08 if mode != "early_shrink" else 0.02)
        model.init_task_topology(tid, n_init_heads=8, n_init_slices=8, init_rank=r_max, s_init=s0)

        lr_topo = 6e-3
        lr_core = 3e-3

        def _make_opt(lr_scale: float = 1.0) -> torch.optim.Optimizer:
            topo_p, core_p = model.parameters_for_task(tid)
            groups = [{"params": topo_p, "lr": lr_topo * lr_scale, "weight_decay": 0.0}]
            if core_p:
                groups.append({"params": core_p, "lr": lr_core * lr_scale, "weight_decay": 1e-2})
            return torch.optim.AdamW(groups)

        opt = _make_opt()
        e90: Optional[int] = None
        consec_hi = 0
        tr_loss_hist: List[float] = []
        provs_this_task = 0
        provs_a = 0
        provs_f = 0
        next_prov_ep = 20 if tid > 0 else 999
        topo = model.get_topology(tid)

        # Phase 1: Wake / Grokking
        for ep in range(1, epochs + 1):
            model.train()
            ep_loss = 0.0
            n_b = 0
            if mode == "early_shrink" and tid > 0:
                lam_s = min(1.0, ep / 8.0)
                th_edge = lr_topo * 0.12 * lam_s
                th_bw = lr_topo * 0.40 * lam_s
            else:
                th_edge = 0.0
                th_bw = 0.0

            for xb, yb in dl:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(xb, task_id=tid).reshape(-1, VOCAB_SIZE), yb.reshape(-1))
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
                if mean_tr_loss < 0.05 and acc >= 0.995:
                    consec_hi += 1
                    if consec_hi >= 2:
                        break
                else:
                    consec_hi = 0

            # Training-loss-only atomic provisioning (+16.6k per unit)
            if tid > 0 and ep == next_prov_ep and provs_this_task < 4:
                prev_loss = tr_loss_hist[max(0, len(tr_loss_hist) - 11)]
                rel_improv = (prev_loss - mean_tr_loss) / (prev_loss + 1e-8)
                if mean_tr_loss > 0.18 and (rel_improv < 0.15 or mean_tr_loss > 1.8):
                    xb0, yb0 = next(iter(dl))
                    model.capture_residual_energies(xb0.to(device), yb0.to(device), task_id=tid)
                    ea = sum(model.residual_energy["attn"])
                    ef = sum(model.residual_energy["ffn"])
                    kind = "attn" if (ea >= ef and provs_a <= provs_f) else "ffn"
                    if model.provision_one_atomic_unit(tid, kind) is not None:
                        provs_this_task += 1
                        total_provisions += 1
                        if kind == "attn":
                            provs_a += 1
                        else:
                            provs_f += 1
                        opt = _make_opt()
                        next_prov_ep = ep + 12
                else:
                    next_prov_ep = ep + 10

        # Phase 2: Post-Grokking Continuous Bandwidth Compression (only for postgrok_compress, tid > 0)
        if mode == "postgrok_compress" and tid > 0 and tr_loss_hist[-1] < 0.25:
            opt_c = _make_opt(lr_scale=0.5)
            th_bw = (lr_topo * 0.5) * 2.0
            th_edge = (lr_topo * 0.5) * 0.30
            for _ in range(compress_epochs):
                model.train()
                for xb, yb in dl:
                    xb, yb = xb.to(device), yb.to(device)
                    opt_c.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(model(xb, task_id=tid).reshape(-1, VOCAB_SIZE), yb.reshape(-1))
                    loss.backward()
                    model.zero_frozen_core_grads()
                    topo_p, core_p = model.parameters_for_task(tid)
                    torch.nn.utils.clip_grad_norm_(topo_p + core_p, 1.0)
                    opt_c.step()
                    model.enforce_frozen_core()
                    topo.proximal_shrink(thresh_edge=th_edge, thresh_bw=th_bw)

        xb_ev, yb_ev = tr.tensors[0][:256].to(device), tr.tensors[1][:256].to(device)
        cons_info = model.consolidate_task(
            tid, x_eval=xb_ev, y_eval=yb_ev, ablation_prune=(tid > 0), max_acc_drop=0.005
        )
        total_pruned += len(cons_info["pruned_units"])

        bw_sum = topo.bandwidth_summary()
        bw_sum["task"] = spec.name
        bw_sum["provs"] = provs_this_task
        task_bw_stats.append(bw_sum)

        ep90[tid] = e90
        per_task_peak.append(round(evaluate(model, va, device, tid), 4))

    final_all = [round(evaluate(model, datasets[j][1], device, j), 4) for j in range(n_tasks)]
    forgetting = float(np.mean([max(0.0, per_task_peak[j] - final_all[j]) for j in range(n_tasks - 1)]))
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
        "core_counts": model.core_counts(),
        "provisions": total_provisions,
        "pruned_units": total_pruned,
        "task_bw": task_bw_stats,
        "runtime": round(time.time() - t0, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=90)
    parser.add_argument("--out", type=str, default="results/probe_cb_postgrok_3seeds.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running 3-Seed Post-Grokking Continuous Bandwidth Probe on Suite D ({device}) | seeds={args.seeds}")

    all_res: List[Dict] = []
    by_name: Dict[str, List[Dict]] = defaultdict(list)

    for seed in args.seeds:
        print(f"\n>>> Seed {seed} <<<", flush=True)
        ds = make_suite_d_datasets(n_train=4096, n_val=512, base_seed=4000 + seed * 1000)
        for vname, mode in (
            ("FixedRank_r0", "fixed_r0"),
            ("FixedRank_r2", "fixed_r2"),
            ("CB_EarlyShrink", "early_shrink"),
            ("CB_PostGrokCompress", "postgrok_compress"),
        ):
            r = run_variant(vname, ds, device, seed=seed, mode=mode, epochs=args.epochs)
            all_res.append(r)
            by_name[vname].append(r)
            mr = np.mean([b["mean_rank"] for b in r["task_bw"][1:]])
            me = np.mean([b["open_attn_edges"] + b["open_ffn_edges"] for b in r["task_bw"][1:]])
            print(
                f"  [s{seed}] {vname:22s} | acc={r['avg_acc']:.4f} | params={r['params']:7,d} "
                f"(core={r['core_params']:,}, topo={r['topo_params']:,}) | meanR={mr:.2f} | openE={me:.1f} | t={r['runtime']}s",
                flush=True,
            )

    print("\n" + "=" * 124)
    print("3-SEED SUMMARY: FIXED RANK vs. EARLY SHRINKAGE vs. POST-GROKKING CONTINUOUS BANDWIDTH COMPRESSION (Suite D)")
    print("=" * 124)
    print(
        f"{'Variant':22s} | {'Avg Acc':14s} | {'Forgetting':10s} | {'Total Params':13s} | "
        f"{'Core / Topo':15s} | {'Units(H/S)':10s} | {'MeanR':6s} | {'OpenE':6s} | {'Med ep90':11s}"
    )
    print("-" * 124)
    for name, runs in by_name.items():
        accs = [r["avg_acc"] for r in runs]
        forgs = [r["forgetting"] for r in runs]
        tot_p = [r["params"] for r in runs]
        c_p = [r["core_params"] for r in runs]
        t_p = [r["topo_params"] for r in runs]
        h_c = np.mean([r["core_counts"]["attn_heads"] for r in runs])
        s_c = np.mean([r["core_counts"]["ffn_slices"] for r in runs])
        mr = np.mean([b["mean_rank"] for r in runs for b in r["task_bw"][1:]])
        me = np.mean([b["open_attn_edges"] + b["open_ffn_edges"] for r in runs for b in r["task_bw"][1:]])
        e90s = [r["ep90"][t] for r in runs for t in range(1, 6) if r["ep90"][t] is not None]
        sf = np.mean([sum(r["ep90"][t] is not None for t in range(1, 6)) / 5.0 for r in runs])
        ep_s = f"{np.median(e90s):4.1f} ({100*sf:3.0f}%)" if e90s else "None (  0%)"
        print(
            f"{name:22s} | {100*np.mean(accs):5.2f}% ± {100*np.std(accs):4.2f}% | "
            f"{100*np.mean(forgs):5.2f}%     | {int(np.mean(tot_p)):13,d} | "
            f"{int(np.mean(c_p))//1000:4d}k / {int(np.mean(t_p))//1000:4d}k  | "
            f"{h_c:4.1f}/{s_c:4.1f}  | {mr:6.2f} | {me:6.1f} | {ep_s:11s}"
        )
        pt = np.mean([r["per_task"] for r in runs], axis=0)
        print(f"    per_task={np.round(pt, 3).tolist()} | prov={np.mean([r['provisions'] for r in runs]):.1f}, pruned={np.mean([r['pruned_units'] for r in runs]):.1f}")

    print("\n--- Per-Task Emergent Bandwidth Spectrum: CB_PostGrokCompress (Seed 1) ---")
    r_pg = [r for r in all_res if r["name"] == "CB_PostGrokCompress" and r["seed"] == 1][0]
    for b in r_pg["task_bw"]:
        print(
            f"  {b['task']:22s} | openA={b['open_attn_edges']:2d} openF={b['open_ffn_edges']:2d} "
            f"| meanR={b['mean_rank']:4.2f} | ch={b['total_active_channels']:3d} | provs={b['provs']} | hist={b['rank_hist']}"
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_res, indent=2))
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
