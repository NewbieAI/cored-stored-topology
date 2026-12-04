"""Suite A: Zero-Replay Continual Compositional Sequence Learning (8 Tasks T0 -> T7).

Compares:
  1. Standard-Seq      (naive sequential Transformer)
  2. EWC-Transformer   (Standard Transformer + Online EWC)
  3. SoftMoE-Seq       (Differentiable softmax expert routing)
  4. Adapter-Frozen    (Frozen T0 backbone + per-task rank-16 bottleneck adapters)
  5. DA-CST (No-Dream) (Same Core/Topology + provisioning, random init topology, no dream ops)
  6. DA-CST (Full)     (Excitatory Core + Inhibitory Bandwidth Topology + 3 Offline Dream Ops)

Metrics logged per seed:
  - Accuracy matrix R[t, j] (accuracy on task j after finishing task t)
  - Final Average Accuracy across T0..T7
  - Average Backward Forgetting
  - Forward Transfer: epochs-to-90% on recomposition tasks (T4, T5) & novel-reuse task (T7)
  - Active parameters & consolidated Core slot count
  - Wall-clock runtime
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from cst_attention.baselines import (
    AdapterTransformer,
    OnlineEWC,
    SoftMoETransformer,
    StandardTransformer,
)
from cst_attention.benchmarks import (
    SEQ_LEN,
    SUITE_A_TASKS,
    VOCAB_SIZE,
    make_suite_a_datasets,
)
from cst_attention.cst_model import DACSTTransformer
from cst_attention.dream import (
    DreamConfig,
    DreamReport,
    bootstrap_topology_from_consolidated,
    dream_ablation_prune,
    dream_procrustes_dedup,
    dream_residual_provision,
    run_dream_cycle,
)


@torch.no_grad()
def evaluate(model: nn.Module, dataset, device: torch.device, task_id: int) -> float:
    model.eval()
    x = dataset.tensors[0].to(device)
    y = dataset.tensors[1].to(device)
    logits = model(x, task_id=task_id)
    return float((logits.argmax(dim=-1) == y).float().mean().item())


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_baseline_continual(
    name: str,
    datasets: Dict,
    device: torch.device,
    seed: int,
    epochs_per_task: int = 90,
    batch_size: int = 256,
    d_model: int = 128,
    n_heads: int = 4,
    d_ff: int = 256,
    n_depths: int = 4,
) -> Dict:
    _set_seed(seed)
    t_start = time.time()

    if name == "Standard-Seq":
        model: nn.Module = StandardTransformer(
            VOCAB_SIZE, SEQ_LEN, d_model=d_model, n_heads=n_heads, d_ff=d_ff, n_depths=n_depths, fixed_io=True
        ).to(device)
        ewc: Optional[OnlineEWC] = None
    elif name == "EWC-Transformer":
        model = StandardTransformer(
            VOCAB_SIZE, SEQ_LEN, d_model=d_model, n_heads=n_heads, d_ff=d_ff, n_depths=n_depths, fixed_io=True
        ).to(device)
        ewc = OnlineEWC(model, ewc_lambda=800.0, gamma=0.9)
    elif name == "SoftMoE-Seq":
        model = SoftMoETransformer(
            VOCAB_SIZE, SEQ_LEN, d_model=d_model, n_heads=n_heads, d_ff=d_ff, n_depths=n_depths,
            k_attn=6, k_ffn=6, fixed_io=True,
        ).to(device)
        ewc = None
    elif name == "Adapter-Frozen":
        model = AdapterTransformer(
            VOCAB_SIZE, SEQ_LEN, d_model=d_model, n_heads=n_heads, d_ff=d_ff, n_depths=n_depths,
            bottleneck=16, fixed_io=True,
        ).to(device)
        ewc = None
    elif name == "Adapter-Frozen-r32":
        model = AdapterTransformer(
            VOCAB_SIZE, SEQ_LEN, d_model=d_model, n_heads=n_heads, d_ff=d_ff, n_depths=n_depths,
            bottleneck=32, fixed_io=True,
        ).to(device)
        ewc = None
    elif name == "Independent-8x":
        # Upper-bound reference: 8 separate Transformers trained from scratch (no transfer, 8x params)
        model = None  # created fresh per task below
        ewc = None
    else:
        raise ValueError(name)

    n_tasks = len(SUITE_A_TASKS)
    acc_matrix = np.zeros((n_tasks, n_tasks), dtype=np.float64)
    epochs_to_90: Dict[int, Optional[int]] = {}
    peak_acc: Dict[int, float] = {}
    indep_models: Dict[int, nn.Module] = {}

    for tid in range(n_tasks):
        tr, va, spec = datasets[tid]
        dl = DataLoader(tr, batch_size=batch_size, shuffle=True)

        if name == "Independent-8x":
            model = StandardTransformer(
                VOCAB_SIZE, SEQ_LEN, d_model=d_model, n_heads=n_heads, d_ff=d_ff, n_depths=n_depths, fixed_io=True
            ).to(device)
            indep_models[tid] = model
        assert model is not None

        if isinstance(model, SoftMoETransformer):
            model.ensure_task(tid)
        if isinstance(model, AdapterTransformer) and tid > 0:
            model.add_task_adapters(tid)

        if isinstance(model, AdapterTransformer):
            params = model.parameters_for_task(tid)
        else:
            params = [p for p in model.parameters() if p.requires_grad]

        lr = 3e-3 if not (isinstance(model, AdapterTransformer) and tid > 0) else 5e-3
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)

        ep_90: Optional[int] = None
        consec_hi = 0
        for ep in range(1, epochs_per_task + 1):
            model.train()
            for xb, yb in dl:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad(set_to_none=True)
                logits = model(xb, task_id=tid)
                loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), yb.reshape(-1))
                if ewc is not None and tid > 0:
                    loss = loss + ewc.penalty()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()

            if ep % 2 == 0 or ep == epochs_per_task:
                va_acc = evaluate(model, va, device, tid)
                if ep_90 is None and va_acc >= 0.90:
                    ep_90 = ep
                if va_acc >= 0.995:
                    consec_hi += 1
                    if consec_hi >= 2:
                        break
                else:
                    consec_hi = 0

        epochs_to_90[tid] = ep_90

        if isinstance(model, AdapterTransformer) and tid == 0:
            model.freeze_backbone()
        if ewc is not None:
            ewc.consolidate(dl, device, task_id=tid, max_batches=16)

        for j in range(tid + 1):
            eval_m = indep_models[j] if name == "Independent-8x" else model
            acc_matrix[tid, j] = evaluate(eval_m, datasets[j][1], device, j)
        peak_acc[tid] = float(acc_matrix[tid, tid])

    final_accs = acc_matrix[-1]
    forgetting = [max(0.0, peak_acc[j] - final_accs[j]) for j in range(n_tasks - 1)]
    total_params = (
        sum(m.total_active_params() for m in indep_models.values())
        if name == "Independent-8x"
        else int(model.total_active_params())
    )
    return {
        "name": name,
        "seed": seed,
        "final_avg_acc": float(final_accs.mean()),
        "final_per_task": [round(float(x), 4) for x in final_accs],
        "peak_per_task": [round(float(peak_acc[j]), 4) for j in range(n_tasks)],
        "avg_forgetting": float(np.mean(forgetting)),
        "epochs_to_90": epochs_to_90,
        "active_params": int(total_params),
        "runtime_sec": round(time.time() - t_start, 2),
    }


def _capture_dream_batch(
    model: DACSTTransformer, dl: DataLoader, device: torch.device, task_id: int, max_batches: int = 2
) -> None:
    model.train()
    model.dream_buffer.clear()
    model.set_capture_dream(True)
    n = 0
    for xb, yb in dl:
        xb, yb = xb.to(device), yb.to(device)
        model.zero_grad(set_to_none=True)
        logits = model(xb, task_id=task_id)
        loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), yb.reshape(-1))
        loss.backward()
        n += 1
        if n >= max_batches:
            break
    model.set_capture_dream(False)
    model.zero_grad(set_to_none=True)


def run_dacst_continual(
    name: str,
    datasets: Dict,
    device: torch.device,
    seed: int,
    use_dream: bool = True,
    use_dedup: bool = True,
    use_scout: bool = True,
    epochs_per_task: int = 90,
    batch_size: int = 256,
    d_model: int = 128,
    n_heads: int = 4,
    d_ff: int = 256,
    n_depths: int = 4,
    k_attn: int = 12,
    k_ffn: int = 12,
    r_max: int = 16,
) -> Dict:
    _set_seed(seed)
    t_start = time.time()

    model = DACSTTransformer(
        VOCAB_SIZE,
        SEQ_LEN,
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff,
        n_depths=n_depths,
        k_attn=k_attn,
        k_ffn=k_ffn,
        r_max=r_max,
        fixed_io=True,
    ).to(device)

    dream_cfg = DreamConfig(
        enable_scout=use_dream and use_scout,
        enable_bandwidth_adapt=use_dream,
        enable_mitosis=use_dream,
        enable_dedup=use_dream and use_dedup,
        scout_threshold=0.08,
        scout_rank_init=4,
        scout_in_rank_init=4,
        scout_s_init=0.15,
        scout_gamma_init=0.25,
        max_scouts_per_dream=2,
        max_open_per_depth=3,
        grow_threshold=0.12,
        pinch_rel_threshold=0.02,
        bootstrap_in_rank=8,
        bootstrap_out_rank=8,
        dedup_proc_threshold=0.25,
        dedup_verify_threshold=0.22,
    )

    n_tasks = len(SUITE_A_TASKS)
    acc_matrix = np.zeros((n_tasks, n_tasks), dtype=np.float64)
    epochs_to_90: Dict[int, Optional[int]] = {}
    peak_acc: Dict[int, float] = {}
    dream_log: List[Dict] = []

    for tid in range(n_tasks):
        tr, va, spec = datasets[tid]
        dl = DataLoader(tr, batch_size=batch_size, shuffle=True)

        if tid == 0:
            # Foundation task 0: start with 3 core slots of each type across 4 depths
            model.init_topology_fresh(tid, mode="diagonal", n_init_core=min(n_depths, 3))
        else:
            model.init_topology_fresh(tid, mode="empty_scout")
            xb0, yb0 = next(iter(dl))
            xb0, yb0 = xb0.to(device), yb0.to(device)
            if use_dream and use_scout:
                boot_rep = bootstrap_topology_from_consolidated(
                    model, tid, xb0, yb0, dream_cfg, top_k_per_depth=2
                )
                dream_log.append({"task": tid, "event": "bootstrap", "scouts": len(boot_rep.scouts_opened)})
            else:
                # Ablation: open random consolidated slots with identical paired I/O pipe capacity
                topo = model.get_topology(tid)
                for kind in ("attn", "ffn"):
                    cons = [k for k, s in enumerate(model.get_status(kind)) if s == "consolidated"]
                    edges = topo.get_edges(kind)
                    for l in range(n_depths):
                        chosen = np.random.choice(cons, size=min(2, len(cons)), replace=False)
                        for k in chosen:
                            u_r = torch.randn(d_model, dream_cfg.bootstrap_out_rank, device=device) / math.sqrt(d_model)
                            v_r = torch.randn(d_model, dream_cfg.bootstrap_out_rank, device=device) / math.sqrt(d_model)
                            edges[l][int(k)].open_scout(
                                u_vecs=u_r,
                                v_vecs=v_r,
                                s_init=0.10,
                                gamma_init=0.35,
                                in_rank=dream_cfg.bootstrap_in_rank,
                                beta_val=1.5,
                                inhib_val=0.0,
                            )

        def _make_opt() -> torch.optim.Optimizer:
            topo_params = list(model.get_topology(tid).parameters())
            core_params = [
                p
                for kind in ("attn", "ffn")
                for idx, s in enumerate(model.get_status(kind))
                if s == "active"
                for p in model.get_core(kind)[idx].parameters()
                if p.requires_grad
            ]
            if model.final_norm.weight.requires_grad:
                core_params.extend(model.final_norm.parameters())
            groups = [{"params": topo_params, "lr": 6e-3, "weight_decay": 1e-3}]
            if core_params:
                groups.append({"params": core_params, "lr": 3e-3, "weight_decay": 1e-2})
            return torch.optim.AdamW(groups)

        opt = _make_opt()
        ep_90: Optional[int] = None
        consec_hi = 0
        provisions_attn = 0
        provisions_ffn = 0
        max_prov_per_kind = 2
        # Adaptive provisioning schedule:
        #   - Check at ep=14: if still stuck near chance (< 0.25), provision immediately!
        #   - Otherwise give pure paired-pipe topological rewiring until ep=28 (< 0.94).
        next_prov_epoch = 14 if tid > 0 else 999

        for ep in range(1, epochs_per_task + 1):
            model.train()
            for xb, yb in dl:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad(set_to_none=True)
                logits = model(xb, task_id=tid)
                loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), yb.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters_for_task(tid), 1.0)
                opt.step()

            va_acc = evaluate(model, va, device, tid) if (ep % 2 == 0 or ep == epochs_per_task) else -1.0
            if va_acc >= 0.0:
                if ep_90 is None and va_acc >= 0.90:
                    ep_90 = ep
                if va_acc >= 0.995:
                    consec_hi += 1
                    if consec_hi >= 2:
                        break
                else:
                    consec_hi = 0

            # Periodic offline Dream Cycle
            if use_dream and ep in (12, 24, 42, 62, 78):
                _capture_dream_batch(model, dl, device, tid, max_batches=2)
                rep = run_dream_cycle(model, tid, dream_cfg, allow_consolidated_only_scout=False)
                if rep.mitosis_splits or rep.merges or rep.scouts_opened or rep.ranks_grown:
                    dream_log.append(
                        {
                            "task": tid,
                            "ep": ep,
                            "scouts": len(rep.scouts_opened),
                            "grown": rep.ranks_grown,
                            "pinched": rep.ranks_pinched,
                            "closed": rep.edges_closed,
                            "mitosis": rep.mitosis_splits,
                            "merges": rep.merges,
                        }
                    )
                    if rep.mitosis_splits:
                        opt = _make_opt()

            # Selective Residual-Triggered Provisioning (only if pure rewiring cannot solve task!)
            if tid > 0 and ep == next_prov_epoch:
                cur_acc = evaluate(model, va, device, tid)
                thresh = 0.25 if ep < 26 else 0.94
                if cur_acc >= thresh and ep < 26:
                    # Making strong progress via pure rewiring—defer provisioning check to ep=28
                    next_prov_epoch = 28
                elif cur_acc < thresh and (provisions_attn < max_prov_per_kind or provisions_ffn < max_prov_per_kind):
                    _capture_dream_batch(model, dl, device, tid, max_batches=2)
                    prov_rep = DreamReport()
                    e_a = sum(float(v.norm().item()) for v in model.dream_buffer.attn_d.values())
                    e_f = sum(float(v.norm().item()) for v in model.dream_buffer.ffn_d.values())
                    order = ("attn", "ffn") if (e_a >= e_f and provisions_attn <= provisions_ffn) else ("ffn", "attn")
                    provisioned = False
                    for kind in order:
                        if kind == "attn" and provisions_attn < max_prov_per_kind:
                            res = dream_residual_provision(
                                model, tid, prov_rep, kind="attn", prefer_early_depth=True
                            )
                            if res is not None:
                                provisions_attn += 1
                                provisioned = True
                                break
                        if kind == "ffn" and provisions_ffn < max_prov_per_kind:
                            res = dream_residual_provision(
                                model, tid, prov_rep, kind="ffn", prefer_early_depth=False
                            )
                            if res is not None:
                                provisions_ffn += 1
                                provisioned = True
                                break
                    if provisioned:
                        dream_log.append({"task": tid, "ep": ep, "provisions": prov_rep.provisions, "cur_acc": round(cur_acc, 4)})
                        opt = _make_opt()
                        next_prov_epoch = ep + 12

        epochs_to_90[tid] = ep_90

        # End-of-task Dream Ablation Pruning + Procrustes Deduplication before consolidating
        if use_dream and use_dedup:
            _capture_dream_batch(model, dl, device, tid, max_batches=2)
            end_rep = DreamReport()
            xb_ev, yb_ev = tr.tensors[0][:256].to(device), tr.tensors[1][:256].to(device)
            dream_ablation_prune(model, tid, xb_ev, yb_ev, end_rep, max_acc_drop=0.005)
            dream_procrustes_dedup(model, tid, dream_cfg, end_rep, ignore_age=True)
            if end_rep.merges or end_rep.ablation_pruned:
                dream_log.append(
                    {"task": tid, "event": "end_consolidate", "merges": end_rep.merges, "pruned": end_rep.ablation_pruned}
                )
            model.dream_buffer.clear()

        model.consolidate_active_core()

        for j in range(tid + 1):
            acc_matrix[tid, j] = evaluate(model, datasets[j][1], device, j)
        peak_acc[tid] = float(acc_matrix[tid, tid])

    final_accs = acc_matrix[-1]
    forgetting = [max(0.0, peak_acc[j] - final_accs[j]) for j in range(n_tasks - 1)]
    return {
        "name": name,
        "seed": seed,
        "final_avg_acc": float(final_accs.mean()),
        "final_per_task": [round(float(x), 4) for x in final_accs],
        "peak_per_task": [round(float(peak_acc[j]), 4) for j in range(n_tasks)],
        "avg_forgetting": float(np.mean(forgetting)),
        "epochs_to_90": epochs_to_90,
        "active_params": int(model.total_active_params()),
        "core_counts": model.active_core_counts(),
        "dream_log": dream_log,
        "runtime_sec": round(time.time() - t_start, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=90)
    parser.add_argument("--out", type=str, default="results/suite_a_results.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Suite A on {device} | seeds={args.seeds} | epochs/task={args.epochs}")

    all_results: List[Dict] = []
    for seed in args.seeds:
        datasets = make_suite_a_datasets(n_train=4096, n_val=512, base_seed=1000 + seed * 1000)
        print(f"\n=== SEED {seed} ===")
        for bname in ("Standard-Seq", "EWC-Transformer", "SoftMoE-Seq", "Adapter-Frozen", "Adapter-Frozen-r32", "Independent-8x"):
            r = run_baseline_continual(bname, datasets, device, seed=seed, epochs_per_task=args.epochs)
            all_results.append(r)
            print(
                f"{bname:18s} | avg_acc={r['final_avg_acc']:.4f} | forget={r['avg_forgetting']:.4f} "
                f"| params={r['active_params']:7d} | ep90(T4,T5,T7)=({r['epochs_to_90'][4]},{r['epochs_to_90'][5]},{r['epochs_to_90'][7]}) "
                f"| t={r['runtime_sec']}s"
            )

        for cname, ud, uded, uscout in (
            ("DA-CST-NoDream", False, False, False),
            ("DA-CST-NoDedup", True, False, True),
            ("DA-CST-Full", True, True, True),
        ):
            r = run_dacst_continual(
                cname, datasets, device, seed=seed, use_dream=ud, use_dedup=uded, use_scout=uscout,
                epochs_per_task=args.epochs,
            )
            all_results.append(r)
            cc = r["core_counts"]
            print(
                f"{cname:18s} | avg_acc={r['final_avg_acc']:.4f} | forget={r['avg_forgetting']:.4f} "
                f"| params={r['active_params']:7d} | core(A/F)={cc['attn_consolidated']}/{cc['ffn_consolidated']} "
                f"| ep90(T4,T5,T7)=({r['epochs_to_90'][4]},{r['epochs_to_90'][5]},{r['epochs_to_90'][7]}) "
                f"| t={r['runtime_sec']}s"
            )
            print(f"   per_task: {r['final_per_task']}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_results, indent=2))
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
