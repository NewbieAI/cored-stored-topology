"""First-Principles Isolated Mechanism Probes (M1–M5) on Hardened All-Dynamic Suite D.

No explicit Procrustes deduplication, no bundled claims. Each probe varies ONE mechanism
at a time across multiple seeds on Suite D (6 all-dynamic-attention tasks where
RandomFrozenCore gets ~13% and StandardTransformer gets ~99.5% individually):

  Baselines:
    B0: RandomFrozenCore-4x4-r8
    B1: TaskCond-EWC
    B2: LoRA-Frozen-r16
    B3: Independent-6x (from-scratch upper bound)

  M1 (Shared-Core Canonicalization — K=1 shared vs K=4 disjoint, zero provisioning):
    M1_K1_Shared_NoProv
    M1_K4_Disjoint_NoProv

  M2 (Calling-Convention Pipes — Input vs Output vs Paired vs Scalar-only):
    M2_r0_0, M2_r0_8 (out only), M2_r8_0 (in only), M2_r4_4, M2_r8_8

  M3 (Topology Selection — Dream Counterfactual Bootstrap vs Random vs Fixed 1-to-1 vs AllOpen):
    M3_Topo_DreamTop2, M3_Topo_RandomTop2, M3_Topo_Fixed1to1, M3_Topo_AllOpen

  M4 (Mid-Training Offline Dream Rewiring — starting from sparse top-1 bootstrap):
    M4_SparseTop1_MidDreamOFF, M4_SparseTop1_MidDreamON

  M5 (Core Growth & Contraction — Selective Provisioning & Offline Ablation Pruning):
    M5_NoProv_NoPrune, M5_Prov_NoPrune, M5_Prov_WithPrune
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from cst_attention.baselines import OnlineEWC, StandardTransformer
from cst_attention.benchmarks import (
    SEQ_LEN,
    SUITE_D_TASKS,
    VOCAB_SIZE,
    make_suite_d_datasets,
)
from cst_attention.cst_model import DACSTTransformer
from cst_attention.dream import (
    DreamConfig,
    DreamReport,
    bootstrap_topology_from_consolidated,
    dream_ablation_prune,
    dream_residual_provision,
    run_dream_cycle,
)
from experiments.xray_audit import LoRAFrozenTransformer, TaskCondTransformer


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model: nn.Module, dataset, device: torch.device, task_id: int) -> float:
    model.eval()
    x = dataset.tensors[0].to(device)
    y = dataset.tensors[1].to(device)
    return float((model(x, task_id=task_id).argmax(-1) == y).float().mean().item())


def _open_edge_with_ranks(
    edge, r_in: int, r_out: int, d_model: int, device: torch.device,
    u_vecs: Optional[torch.Tensor] = None, v_vecs: Optional[torch.Tensor] = None,
    gamma_val: float = 0.35, s_init: float = 0.12,
) -> None:
    if r_out == 0:
        edge.open_direct(gamma_val=gamma_val, beta_val=1.5, inhib_val=0.0, in_rank=r_in)
    else:
        if u_vecs is None or v_vecs is None:
            u_vecs = torch.randn(d_model, r_out, device=device) / math.sqrt(d_model)
            v_vecs = torch.randn(d_model, r_out, device=device) / math.sqrt(d_model)
        edge.open_scout(
            u_vecs=u_vecs[:, :r_out],
            v_vecs=v_vecs[:, :r_out],
            s_init=s_init,
            gamma_init=gamma_val,
            in_rank=r_in,
            beta_val=1.5,
            inhib_val=0.0,
        )


def run_baseline_suite_d(
    name: str, datasets: Dict, device: torch.device, seed: int, epochs: int = 110
) -> Dict:
    _set_seed(seed)
    t0 = time.time()
    n_tasks = len(SUITE_D_TASKS)
    ewc = None
    indep_models: Dict[int, nn.Module] = {}

    if name == "B1_TaskCond_EWC":
        model: Optional[nn.Module] = TaskCondTransformer(VOCAB_SIZE, SEQ_LEN, n_tasks=n_tasks).to(device)
        ewc = OnlineEWC(model, ewc_lambda=800.0, gamma=0.9)
    elif name == "B2_LoRA_r16":
        model = LoRAFrozenTransformer(VOCAB_SIZE, SEQ_LEN, lora_r=16).to(device)
    elif name == "B3_Independent_6x":
        model = None
    elif name == "B0_RandomCore_r8":
        rc = DACSTTransformer(
            VOCAB_SIZE, SEQ_LEN, d_model=128, n_heads=4, d_ff=256, n_depths=4,
            k_attn=4, k_ffn=4, r_max=8, fixed_io=True,
        ).to(device)
        for kind in ("attn", "ffn"):
            for k in range(4):
                rc.get_status(kind)[k] = "consolidated"
        rc.final_norm.weight.requires_grad_(False)
        rc.final_norm.bias.requires_grad_(False)
        rc.freeze_consolidated_core()
        per_task = []
        ep90 = {}
        for tid in range(n_tasks):
            tr, va, _ = datasets[tid]
            dl = DataLoader(tr, batch_size=256, shuffle=True)
            rc.init_topology_fresh(tid, mode="empty_scout")
            topo = rc.get_topology(tid)
            for kind in ("attn", "ffn"):
                for l in range(4):
                    for k in (l % 4, (l + 1) % 4):
                        _open_edge_with_ranks(topo.get_edges(kind)[l][k], 8, 8, 128, device)
            opt = torch.optim.AdamW(topo.parameters(), lr=6e-3, weight_decay=1e-3)
            e90 = None
            for ep in range(1, epochs + 1):
                rc.train()
                for xb, yb in dl:
                    xb, yb = xb.to(device), yb.to(device)
                    opt.zero_grad(set_to_none=True)
                    F.cross_entropy(rc(xb, task_id=tid).reshape(-1, VOCAB_SIZE), yb.reshape(-1)).backward()
                    opt.step()
                if ep % 2 == 0 or ep == epochs:
                    acc = evaluate(rc, va, device, tid)
                    if e90 is None and acc >= 0.90:
                        e90 = ep
                    if acc >= 0.995:
                        break
            ep90[tid] = e90
            per_task.append(round(evaluate(rc, va, device, tid), 4))
        return {
            "name": name, "seed": seed, "avg_acc": round(float(np.mean(per_task)), 4),
            "forgetting": 0.0, "per_task": per_task, "ep90": ep90,
            "params": int(rc.total_active_params()), "runtime": round(time.time() - t0, 1),
        }
    else:
        raise ValueError(name)

    acc_mat = np.zeros((n_tasks, n_tasks))
    peak = {}
    ep90 = {}
    for tid in range(n_tasks):
        tr, va, _ = datasets[tid]
        dl = DataLoader(tr, batch_size=256, shuffle=True)
        if name == "B3_Independent_6x":
            model = StandardTransformer(VOCAB_SIZE, SEQ_LEN, d_model=128, n_heads=4, d_ff=256, n_depths=4, fixed_io=True).to(device)
            indep_models[tid] = model
        assert model is not None
        if isinstance(model, LoRAFrozenTransformer) and tid > 0:
            model.add_task_lora(tid)
        params = model.parameters_for_task(tid) if isinstance(model, LoRAFrozenTransformer) else [
            p for p in model.parameters() if p.requires_grad
        ]
        lr = 5e-3 if (isinstance(model, LoRAFrozenTransformer) and tid > 0) else 3e-3
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
        e90 = None
        consec = 0
        for ep in range(1, epochs + 1):
            model.train()
            for xb, yb in dl:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(xb, task_id=tid).reshape(-1, VOCAB_SIZE), yb.reshape(-1))
                if ewc is not None and tid > 0:
                    loss = loss + ewc.penalty()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
            if ep % 2 == 0 or ep == epochs:
                acc = evaluate(model, va, device, tid)
                if e90 is None and acc >= 0.90:
                    e90 = ep
                if acc >= 0.995:
                    consec += 1
                    if consec >= 2:
                        break
                else:
                    consec = 0
        ep90[tid] = e90
        if isinstance(model, LoRAFrozenTransformer) and tid == 0:
            model.freeze_backbone()
        if ewc is not None:
            ewc.consolidate(dl, device, task_id=tid, max_batches=16)
        for j in range(tid + 1):
            ev_m = indep_models[j] if name == "B3_Independent_6x" else model
            acc_mat[tid, j] = evaluate(ev_m, datasets[j][1], device, j)
        peak[tid] = float(acc_mat[tid, tid])

    final = acc_mat[-1]
    forg = float(np.mean([max(0.0, peak[j] - final[j]) for j in range(n_tasks - 1)]))
    tot_p = sum(m.total_active_params() for m in indep_models.values()) if name == "B3_Independent_6x" else model.total_active_params()
    return {
        "name": name, "seed": seed, "avg_acc": round(float(final.mean()), 4),
        "forgetting": round(forg, 4), "per_task": [round(float(x), 4) for x in final],
        "ep90": ep90, "params": int(tot_p), "runtime": round(time.time() - t0, 1),
    }


def run_cst_probe(
    name: str,
    datasets: Dict,
    device: torch.device,
    seed: int,
    t0_k: int = 1,                 # M1: 1 (shared) vs 4 (disjoint)
    r_in: int = 4,                 # M2: input pipe rank
    r_out: int = 4,                # M2: output pipe rank
    topo_select: str = "dream",    # M3: "dream", "random", "fixed_1to1", "all_open"
    bootstrap_topk: int = 2,       # M3/M4: top-k edges opened at bootstrap
    mid_dream: bool = False,       # M4: mid-training scout/grow/pinch/mitosis ON vs OFF
    allow_provision: bool = True,  # M5: selective provisioning ON vs OFF
    use_ablation_prune: bool = True,  # M5: offline end-of-task ablation pruning ON vs OFF
    epochs: int = 110,
) -> Dict:
    _set_seed(seed)
    t0 = time.time()
    n_tasks = len(SUITE_D_TASKS)
    r_max = max(r_in, r_out, 8)
    model = DACSTTransformer(
        VOCAB_SIZE, SEQ_LEN, d_model=128, n_heads=4, d_ff=256, n_depths=4,
        k_attn=12, k_ffn=12, r_max=r_max, fixed_io=True,
    ).to(device)

    dream_cfg = DreamConfig(
        enable_scout=mid_dream,
        enable_bandwidth_adapt=(mid_dream and r_out > 0),
        enable_mitosis=mid_dream,
        enable_dedup=False,  # Explicitly OFF per first-principles design!
        bootstrap_in_rank=r_in,
        bootstrap_out_rank=r_out,
        scout_threshold=0.06,
        scout_rank_init=min(max(r_out, 2), r_max) if r_out > 0 else 0,
        scout_in_rank_init=min(r_in, r_max),
        max_scouts_per_dream=2,
        max_open_per_depth=3,
    )

    per_task = []
    ep90 = {}
    events = Counter()

    for tid in range(n_tasks):
        tr, va, _ = datasets[tid]
        dl = DataLoader(tr, batch_size=256, shuffle=True)

        if tid == 0:
            t0_mode = "shared_start" if t0_k < 4 else "diagonal"
            model.init_topology_fresh(tid, mode=t0_mode, n_init_core=t0_k)
        else:
            model.init_topology_fresh(tid, mode="empty_scout")
            topo = model.get_topology(tid)
            if topo_select == "dream":
                xb0, yb0 = next(iter(dl))
                rep_b = bootstrap_topology_from_consolidated(
                    model, tid, xb0.to(device), yb0.to(device), dream_cfg, top_k_per_depth=bootstrap_topk
                )
                events["boot_scouts"] += len(rep_b.scouts_opened)
            else:
                for kind in ("attn", "ffn"):
                    cons = [k for k, s in enumerate(model.get_status(kind)) if s == "consolidated"]
                    edges = topo.get_edges(kind)
                    for l in range(4):
                        if topo_select == "fixed_1to1":
                            chosen = [cons[l % len(cons)]]
                        elif topo_select == "random":
                            chosen = [int(c) for c in np.random.choice(cons, size=min(bootstrap_topk, len(cons)), replace=False)]
                        elif topo_select == "all_open":
                            chosen = list(cons)
                        else:
                            raise ValueError(topo_select)
                        for k in chosen:
                            _open_edge_with_ranks(edges[l][k], r_in, r_out, 128, device)

        def _make_opt():
            topo_p = list(model.get_topology(tid).parameters())
            core_p = [
                p
                for kind in ("attn", "ffn")
                for idx, s in enumerate(model.get_status(kind))
                if s == "active"
                for p in model.get_core(kind)[idx].parameters()
                if p.requires_grad
            ]
            if model.final_norm.weight.requires_grad:
                core_p.extend(model.final_norm.parameters())
            groups = [{"params": topo_p, "lr": 6e-3, "weight_decay": 1e-3}]
            if core_p:
                groups.append({"params": core_p, "lr": 3e-3, "weight_decay": 1e-2})
            return torch.optim.AdamW(groups)

        def _capture_buf():
            model.train()
            model.dream_buffer.clear()
            model.set_capture_dream(True)
            for b_i, (xb, yb) in enumerate(dl):
                xb, yb = xb.to(device), yb.to(device)
                model.zero_grad(set_to_none=True)
                F.cross_entropy(model(xb, task_id=tid).reshape(-1, VOCAB_SIZE), yb.reshape(-1)).backward()
                if b_i >= 1:
                    break
            model.set_capture_dream(False)
            model.zero_grad(set_to_none=True)

        opt = _make_opt()
        e90 = None
        consec = 0
        prov_a = prov_f = 0
        next_prov = 16 if (tid > 0 and allow_provision) else 999

        for ep in range(1, epochs + 1):
            model.train()
            for xb, yb in dl:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(xb, task_id=tid).reshape(-1, VOCAB_SIZE), yb.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters_for_task(tid), 1.0)
                opt.step()

            if ep % 2 == 0 or ep == epochs:
                acc = evaluate(model, va, device, tid)
                if e90 is None and acc >= 0.90:
                    e90 = ep
                if acc >= 0.995:
                    consec += 1
                    if consec >= 2:
                        break
                else:
                    consec = 0

            # Mid-training offline Dream Cycles (M4 probe)
            if mid_dream and ep in (12, 24, 38, 56, 76):
                _capture_buf()
                rep = run_dream_cycle(model, tid, dream_cfg, allow_consolidated_only_scout=False)
                events["mid_scouts"] += len(rep.scouts_opened)
                events["grown"] += rep.ranks_grown
                events["pinched"] += rep.ranks_pinched
                events["closed"] += rep.edges_closed
                events["mitosis"] += len(rep.mitosis_splits)
                if rep.mitosis_splits:
                    opt = _make_opt()

            # Selective Residual-Triggered Provisioning (M5 probe)
            if tid > 0 and ep == next_prov:
                cur_acc = evaluate(model, va, device, tid)
                thresh = 0.25 if ep < 28 else 0.94
                if cur_acc >= thresh and ep < 28:
                    next_prov = 30
                elif cur_acc < thresh and (prov_a < 2 or prov_f < 2):
                    _capture_buf()
                    prov_rep = DreamReport()
                    e_a = sum(float(v.norm().item()) for v in model.dream_buffer.attn_d.values())
                    e_f = sum(float(v.norm().item()) for v in model.dream_buffer.ffn_d.values())
                    order = ("attn", "ffn") if (e_a >= e_f and prov_a <= prov_f) else ("ffn", "attn")
                    for kind in order:
                        if kind == "attn" and prov_a < 2:
                            if dream_residual_provision(model, tid, prov_rep, kind="attn", prefer_early_depth=True):
                                prov_a += 1
                                events["provisions"] += 1
                                opt = _make_opt()
                                next_prov = ep + 14
                                break
                        if kind == "ffn" and prov_f < 2:
                            if dream_residual_provision(model, tid, prov_rep, kind="ffn", prefer_early_depth=False):
                                prov_f += 1
                                events["provisions"] += 1
                                opt = _make_opt()
                                next_prov = ep + 14
                                break

        if use_ablation_prune:
            end_rep = DreamReport()
            xb_ev, yb_ev = tr.tensors[0][:256].to(device), tr.tensors[1][:256].to(device)
            dream_ablation_prune(model, tid, xb_ev, yb_ev, end_rep, max_acc_drop=0.005)
            events["ablation_pruned"] += len(end_rep.ablation_pruned)

        model.consolidate_active_core()
        ep90[tid] = e90
        per_task.append(round(evaluate(model, va, device, tid), 4))

    return {
        "name": name,
        "seed": seed,
        "avg_acc": round(float(np.mean(per_task)), 4),
        "forgetting": 0.0,
        "per_task": per_task,
        "ep90": ep90,
        "params": int(model.total_active_params()),
        "core": model.active_core_counts(),
        "events": dict(events),
        "runtime": round(time.time() - t0, 1),
    }


def _print_group(title: str, group_runs: Dict[str, List[Dict]]) -> None:
    print("\n" + "=" * 116)
    print(title)
    print("=" * 116)
    print(
        f"{'Variant':28s} | {'Avg Acc (D0-D5)':15s} | {'D2/D3/D5 Recomp':18s} | {'Params':10s} | "
        f"{'Core(A/F)':9s} | {'Med ep90(D1-5)':14s} | {'Time':6s}"
    )
    print("-" * 116)
    for name, runs in group_runs.items():
        accs = [r["avg_acc"] for r in runs]
        params = [r["params"] for r in runs]
        times = [r["runtime"] for r in runs]
        recomp = [np.mean([r["per_task"][2], r["per_task"][3], r["per_task"][5]]) for r in runs]
        e90_vals = []
        solved_f = []
        for r in runs:
            vals = [r["ep90"][t] for t in range(1, 6)]
            sol = [v for v in vals if v is not None]
            solved_f.append(len(sol) / 5.0)
            e90_vals.extend(sol)
        ep_s = f"{np.median(e90_vals):4.1f} ({100*np.mean(solved_f):3.0f}%)" if e90_vals else "None (  0%)"
        if "core" in runs[0]:
            ca = np.mean([r["core"]["attn_consolidated"] for r in runs])
            cf = np.mean([r["core"]["ffn_consolidated"] for r in runs])
            c_s = f"{ca:4.1f}/{cf:4.1f}"
        else:
            c_s = "   n/a   "
        print(
            f"{name:28s} | {100*np.mean(accs):5.2f}% ± {100*np.std(accs):4.2f}% | "
            f"{100*np.mean(recomp):5.2f}% ± {100*np.std(recomp):4.2f}%   | "
            f"{int(np.mean(params)):10,d} | {c_s:9s} | {ep_s:14s} | {np.mean(times):5.1f}s"
        )
        per_t = np.mean([r["per_task"] for r in runs], axis=0)
        print(f"    per_task={np.round(per_t, 3).tolist()}", end="")
        if "events" in runs[0]:
            ev_keys = sorted({k for r in runs for k in r["events"]})
            ev_avg = {k: round(float(np.mean([r["events"].get(k, 0) for r in runs])), 1) for k in ev_keys}
            print(f" | events={ev_avg}")
        else:
            print()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=110)
    parser.add_argument("--out", type=str, default="results/probe_mechanisms_suite_d.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running First-Principles Mechanism Probes on Suite D ({device}) | seeds={args.seeds} | epochs={args.epochs}")

    all_results: List[Dict] = []
    groups: Dict[str, Dict[str, List[Dict]]] = defaultdict(lambda: defaultdict(list))

    for seed in args.seeds:
        print(f"\n>>> Starting Seed {seed} <<<", flush=True)
        ds = make_suite_d_datasets(n_train=4096, n_val=512, base_seed=4000 + seed * 1000)

        # Baselines
        for bname in ("B0_RandomCore_r8", "B1_TaskCond_EWC", "B2_LoRA_r16", "B3_Independent_6x"):
            r = run_baseline_suite_d(bname, ds, device, seed=seed, epochs=args.epochs)
            all_results.append(r)
            groups["0_BASELINES"][bname].append(r)
            print(f"  [s{seed}] {bname:28s} acc={r['avg_acc']:.4f} params={r['params']:,}", flush=True)

        # M1: Shared-Core Canonicalization (no provisioning, fixed all_open, r=8)
        for vname, k0 in (("M1_K1_Shared_NoProv", 1), ("M1_K4_Disjoint_NoProv", 4)):
            r = run_cst_probe(
                vname, ds, device, seed=seed, t0_k=k0, r_in=8, r_out=8,
                topo_select="all_open", mid_dream=False, allow_provision=False, use_ablation_prune=False,
                epochs=args.epochs,
            )
            all_results.append(r)
            groups["M1_SHARED_CORE_CANONICALIZATION"][vname].append(r)
            print(f"  [s{seed}] {vname:28s} acc={r['avg_acc']:.4f} params={r['params']:,}", flush=True)

        # M2: Calling-Convention Pipes (r_in vs r_out)
        anchor_r4 = None
        for vname, ri, ro in (
            ("M2_r0_0_ScalarOnly", 0, 0),
            ("M2_r0_8_OutOnly", 0, 8),
            ("M2_r8_0_InOnly", 8, 0),
            ("M2_r4_4_Paired", 4, 4),
            ("M2_r8_8_Paired", 8, 8),
        ):
            r = run_cst_probe(
                vname, ds, device, seed=seed, t0_k=1, r_in=ri, r_out=ro,
                topo_select="dream", bootstrap_topk=2, mid_dream=False,
                allow_provision=True, use_ablation_prune=True, epochs=args.epochs,
            )
            all_results.append(r)
            groups["M2_CALLING_CONVENTION_PIPES"][vname].append(r)
            if vname == "M2_r4_4_Paired":
                anchor_r4 = r
            print(f"  [s{seed}] {vname:28s} acc={r['avg_acc']:.4f} params={r['params']:,}", flush=True)

        # M3: Topology Selection (Dream vs Random vs Fixed1to1 vs AllOpen, holding r=4 fixed)
        assert anchor_r4 is not None
        groups["M3_TOPOLOGY_SELECTION"]["M3_Topo_DreamTop2"].append(anchor_r4)
        for vname, tsel in (
            ("M3_Topo_RandomTop2", "random"),
            ("M3_Topo_Fixed1to1", "fixed_1to1"),
            ("M3_Topo_AllOpen", "all_open"),
        ):
            r = run_cst_probe(
                vname, ds, device, seed=seed, t0_k=1, r_in=4, r_out=4,
                topo_select=tsel, bootstrap_topk=2, mid_dream=False,
                allow_provision=True, use_ablation_prune=True, epochs=args.epochs,
            )
            all_results.append(r)
            groups["M3_TOPOLOGY_SELECTION"][vname].append(r)
            print(f"  [s{seed}] {vname:28s} acc={r['avg_acc']:.4f} params={r['params']:,}", flush=True)

        # M4: Mid-Training Offline Dreaming (starting from SPARSE top-1 bootstrap!)
        for vname, md in (
            ("M4_SparseTop1_MidDreamOFF", False),
            ("M4_SparseTop1_MidDreamON", True),
        ):
            r = run_cst_probe(
                vname, ds, device, seed=seed, t0_k=1, r_in=4, r_out=4,
                topo_select="dream", bootstrap_topk=1, mid_dream=md,
                allow_provision=True, use_ablation_prune=True, epochs=args.epochs,
            )
            all_results.append(r)
            groups["M4_MID_TRAINING_DREAM_REWIRING"][vname].append(r)
            print(f"  [s{seed}] {vname:28s} acc={r['avg_acc']:.4f} params={r['params']:,} ev={r['events']}", flush=True)

        # M5: Selective Provisioning & Offline Ablation Pruning
        for vname, prov, prn in (
            ("M5_NoProv_NoPrune", False, False),
            ("M5_Prov_NoPrune", True, False),
        ):
            r = run_cst_probe(
                vname, ds, device, seed=seed, t0_k=1, r_in=4, r_out=4,
                topo_select="dream", bootstrap_topk=2, mid_dream=False,
                allow_provision=prov, use_ablation_prune=prn, epochs=args.epochs,
            )
            all_results.append(r)
            groups["M5_PROVISIONING_AND_PRUNING"][vname].append(r)
            print(f"  [s{seed}] {vname:28s} acc={r['avg_acc']:.4f} params={r['params']:,}", flush=True)
        groups["M5_PROVISIONING_AND_PRUNING"]["M5_Prov_WithPrune"].append(anchor_r4)

    for gtitle in (
        "0_BASELINES",
        "M1_SHARED_CORE_CANONICALIZATION",
        "M2_CALLING_CONVENTION_PIPES",
        "M3_TOPOLOGY_SELECTION",
        "M4_MID_TRAINING_DREAM_REWIRING",
        "M5_PROVISIONING_AND_PRUNING",
    ):
        _print_group(gtitle, groups[gtitle])

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_results, indent=2))
    print(f"\nSaved all probe results to {out_path}")


if __name__ == "__main__":
    main()
