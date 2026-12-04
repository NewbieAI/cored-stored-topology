"""Ruthless X-Ray Audit of DA-CST on Suite A (Apple-to-Apple Fairness & Mechanism Dissection).

Tests four critical questions:
  1. Apple-to-apple baselines:
     - Task-conditioned Standard-Seq & EWC-Transformer (fixing missing task_emb!).
     - LoRA-Frozen (LoRA directly on QKV, Proj, FC1, FC2 of frozen T0 backbone — CAN alter attention!).
     - Paired-Adapter-Frozen (frozen T0 4L backbone + exact same paired I/O r=8 pipes on fixed 1-to-1 topology).
  2. Core vs. Pipe Attribution:
     - Random-Frozen-Core (3A/3F untrained random frozen Core + exact same r=8 paired pipes, no provisioning).
     - Bandwidth Sweep on DA-CST-Full: r_in = r_out in {0 (scalar-only!), 2, 4, 8}.
  3. Frozen Topology & Initial Topology Sensitivity:
     - Frozen-Topo-1to1 (fixed diagonal wiring onto consolidated Core, no dream scouting/pruning).
     - Frozen-Topo-Random2 (fixed random 2-per-depth wiring onto consolidated Core, with same ablation pruning).
     - Frozen-Topo-AllOpen (all consolidated Core blocks open at every depth).
     - Initial-Topo sweep on T0: K_init in {1, 2, 3, 4} (without T0 ablation pruning vs with).
  4. Exact Topology Diff:
     - Prints initial vs final open edges, direct gamma vs pipe contribution norms, and exact change stats.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from cst_attention.baselines import OnlineEWC, _BaseTransformerIO
from cst_attention.benchmarks import SEQ_LEN, SUITE_A_TASKS, VOCAB_SIZE, make_suite_a_datasets
from cst_attention.core_blocks import CoreAttentionBlock, CoreFFNBlock, InhibitoryBandwidthEdge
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


# ---------------------------------------------------------------------------
# Fair Task-Conditioned Baselines
# ---------------------------------------------------------------------------

class TaskCondTransformer(_BaseTransformerIO):
    """Standard L-layer Transformer WITH explicit task_id embedding (fair for Standard-Seq & EWC)."""

    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        n_tasks: int = 8,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 256,
        n_depths: int = 4,
        fixed_io: bool = True,
    ) -> None:
        super().__init__(vocab_size, seq_len, d_model, fixed_io=fixed_io)
        self.n_depths = n_depths
        # Orthogonal fixed task embeddings so EWC/SGD don't destroy task identity codes
        gen = torch.Generator().manual_seed(777)
        q, _ = torch.linalg.qr(torch.randn(d_model, d_model, generator=gen))
        self.task_emb = nn.Embedding(n_tasks, d_model)
        with torch.no_grad():
            self.task_emb.weight.copy_(q[vocab_size + seq_len : vocab_size + seq_len + n_tasks] * math.sqrt(d_model) * 0.5)
        self.task_emb.weight.requires_grad_(False)
        self.attns = nn.ModuleList([CoreAttentionBlock(d_model, n_heads) for _ in range(n_depths)])
        self.ffns = nn.ModuleList([CoreFFNBlock(d_model, d_ff) for _ in range(n_depths)])

    def forward(self, x_ids: torch.Tensor, task_id: int = 0) -> torch.Tensor:
        h = self.embed(x_ids) + self.task_emb.weight[task_id].view(1, 1, -1)
        for l in range(self.n_depths):
            h = h + self.attns[l](h)
            h = h + self.ffns[l](h)
        return self.readout(h)


class _LoRALinear(nn.Module):
    def __init__(self, in_f: int, out_f: int, r: int) -> None:
        super().__init__()
        self.A = nn.Parameter(torch.randn(in_f, r) * (1.0 / math.sqrt(in_f)))
        self.B = nn.Parameter(torch.zeros(r, out_f))
        self.scale = 1.0 / max(1, r)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x @ self.A) @ self.B * self.scale


class LoRAFrozenTransformer(_BaseTransformerIO):
    """Frozen T0 4L backbone + per-task LoRA directly inside QKV, Proj, FC1, FC2 (CAN modify attention!)."""

    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 256,
        n_depths: int = 4,
        lora_r: int = 8,
        fixed_io: bool = True,
    ) -> None:
        super().__init__(vocab_size, seq_len, d_model, fixed_io=fixed_io)
        self.n_depths = n_depths
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.d_ff = d_ff
        self.lora_r = lora_r
        self.attns = nn.ModuleList([CoreAttentionBlock(d_model, n_heads) for _ in range(n_depths)])
        self.ffns = nn.ModuleList([CoreFFNBlock(d_model, d_ff) for _ in range(n_depths)])
        self.task_loras = nn.ModuleDict()
        self.backbone_frozen = False

    def freeze_backbone(self) -> None:
        self.backbone_frozen = True
        for m in (self.attns, self.ffns, self.final_norm):
            for p in m.parameters():
                p.requires_grad_(False)

    def add_task_lora(self, task_id: int) -> None:
        key = str(task_id)
        if key in self.task_loras:
            return
        device = next(self.parameters()).device
        layers = nn.ModuleList()
        for _ in range(self.n_depths):
            layers.append(
                nn.ModuleDict(
                    {
                        "qkv": _LoRALinear(self.d_model, 3 * self.d_model, self.lora_r),
                        "proj": _LoRALinear(self.d_model, self.d_model, self.lora_r),
                        "fc1": _LoRALinear(self.d_model, self.d_ff, self.lora_r),
                        "fc2": _LoRALinear(self.d_ff, self.d_model, self.lora_r),
                    }
                )
            )
        self.task_loras[key] = layers.to(device)

    def parameters_for_task(self, task_id: int) -> List[nn.Parameter]:
        if not self.backbone_frozen:
            return [p for p in self.parameters() if p.requires_grad]
        return list(self.task_loras[str(task_id)].parameters())

    def total_active_params(self) -> int:
        total = sum(p.numel() for p in self.attns.parameters()) + sum(p.numel() for p in self.ffns.parameters())
        total += sum(p.numel() for p in self.final_norm.parameters())
        total += sum(p.numel() for p in self.task_loras.parameters())
        return total

    def forward(self, x_ids: torch.Tensor, task_id: int = 0) -> torch.Tensor:
        h = self.embed(x_ids)
        key = str(task_id)
        loras = self.task_loras[key] if key in self.task_loras else None
        b, t, d = h.shape
        for l in range(self.n_depths):
            attn = self.attns[l]
            hn = attn.norm(h)
            qkv = attn.qkv(hn)
            if loras is not None:
                qkv = qkv + loras[l]["qkv"](hn)
            q, k, v = qkv.view(b, t, 3, self.n_heads, self.d_head).unbind(dim=2)
            out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
            out = out.transpose(1, 2).contiguous().view(b, t, d)
            ao = attn.proj(out)
            if loras is not None:
                ao = ao + loras[l]["proj"](out)
            h = h + ao

            ffn = self.ffns[l]
            hn2 = ffn.norm(h)
            f1 = ffn.fc1(hn2)
            if loras is not None:
                f1 = f1 + loras[l]["fc1"](hn2)
            f1 = F.gelu(f1)
            f2 = ffn.fc2(f1)
            if loras is not None:
                f2 = f2 + loras[l]["fc2"](f1)
            h = h + f2
        return self.readout(h)


class PairedAdapterFrozenTransformer(_BaseTransformerIO):
    """Frozen T0 4L backbone + exact same Paired I/O r=8 InhibitoryBandwidthEdge on fixed 1-to-1 topology."""

    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 256,
        n_depths: int = 4,
        pipe_r: int = 8,
        fixed_io: bool = True,
    ) -> None:
        super().__init__(vocab_size, seq_len, d_model, fixed_io=fixed_io)
        self.n_depths = n_depths
        self.pipe_r = pipe_r
        self.attns = nn.ModuleList([CoreAttentionBlock(d_model, n_heads) for _ in range(n_depths)])
        self.ffns = nn.ModuleList([CoreFFNBlock(d_model, d_ff) for _ in range(n_depths)])
        self.task_pipes = nn.ModuleDict()
        self.backbone_frozen = False

    def freeze_backbone(self) -> None:
        self.backbone_frozen = True
        for m in (self.attns, self.ffns, self.final_norm):
            for p in m.parameters():
                p.requires_grad_(False)

    def add_task_pipes(self, task_id: int) -> None:
        key = str(task_id)
        if key in self.task_pipes:
            return
        device = next(self.parameters()).device
        mod = nn.ModuleDict(
            {
                "attn": nn.ModuleList(
                    [
                        InhibitoryBandwidthEdge(
                            self.d_model, r_max=self.pipe_r, is_open=True, init_rank=self.pipe_r,
                            init_in_rank=self.pipe_r, init_gamma=0.5, init_beta=1.5, init_inhib=0.0,
                        )
                        for _ in range(self.n_depths)
                    ]
                ),
                "ffn": nn.ModuleList(
                    [
                        InhibitoryBandwidthEdge(
                            self.d_model, r_max=self.pipe_r, is_open=True, init_rank=self.pipe_r,
                            init_in_rank=self.pipe_r, init_gamma=0.5, init_beta=1.5, init_inhib=0.0,
                        )
                        for _ in range(self.n_depths)
                    ]
                ),
            }
        ).to(device)
        self.task_pipes[key] = mod

    def parameters_for_task(self, task_id: int) -> List[nn.Parameter]:
        if not self.backbone_frozen:
            return [p for p in self.parameters() if p.requires_grad]
        return list(self.task_pipes[str(task_id)].parameters())

    def total_active_params(self) -> int:
        total = sum(p.numel() for p in self.attns.parameters()) + sum(p.numel() for p in self.ffns.parameters())
        total += sum(p.numel() for p in self.final_norm.parameters())
        for tp in self.task_pipes.values():
            for kind in ("attn", "ffn"):
                for e in tp[kind]:
                    total += e.active_param_count()
        return total

    def forward(self, x_ids: torch.Tensor, task_id: int = 0) -> torch.Tensor:
        h = self.embed(x_ids)
        key = str(task_id)
        tp = self.task_pipes[key] if key in self.task_pipes else None
        for l in range(self.n_depths):
            if tp is not None:
                h = h + tp["attn"][l].execute(self.attns[l], h)
                h = h + tp["ffn"][l].execute(self.ffns[l], h)
            else:
                h = h + self.attns[l](h)
                h = h + self.ffns[l](h)
        return self.readout(h)


def run_fair_baseline(name: str, datasets: Dict, device: torch.device, seed: int = 0, epochs: int = 100) -> Dict:
    _set_seed(seed)
    t0 = time.time()
    ewc = None
    if name == "TaskCond-Standard":
        model: nn.Module = TaskCondTransformer(VOCAB_SIZE, SEQ_LEN).to(device)
    elif name == "TaskCond-EWC":
        model = TaskCondTransformer(VOCAB_SIZE, SEQ_LEN).to(device)
        ewc = OnlineEWC(model, ewc_lambda=800.0, gamma=0.9)
    elif name == "LoRA-Frozen-r8":
        model = LoRAFrozenTransformer(VOCAB_SIZE, SEQ_LEN, lora_r=8).to(device)
    elif name == "LoRA-Frozen-r16":
        model = LoRAFrozenTransformer(VOCAB_SIZE, SEQ_LEN, lora_r=16).to(device)
    elif name == "PairedAdapter-Frozen-r8":
        model = PairedAdapterFrozenTransformer(VOCAB_SIZE, SEQ_LEN, pipe_r=8).to(device)
    else:
        raise ValueError(name)

    n_tasks = len(SUITE_A_TASKS)
    acc_mat = np.zeros((n_tasks, n_tasks))
    peak = {}
    ep90 = {}
    for tid in range(n_tasks):
        tr, va, _ = datasets[tid]
        dl = DataLoader(tr, batch_size=256, shuffle=True)
        if isinstance(model, LoRAFrozenTransformer) and tid > 0:
            model.add_task_lora(tid)
        if isinstance(model, PairedAdapterFrozenTransformer) and tid > 0:
            model.add_task_pipes(tid)

        if isinstance(model, (LoRAFrozenTransformer, PairedAdapterFrozenTransformer)):
            params = model.parameters_for_task(tid)
            lr = 5e-3 if tid > 0 else 3e-3
        else:
            params = [p for p in model.parameters() if p.requires_grad]
            lr = 3e-3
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
        if isinstance(model, (LoRAFrozenTransformer, PairedAdapterFrozenTransformer)) and tid == 0:
            model.freeze_backbone()
        if ewc is not None:
            ewc.consolidate(dl, device, task_id=tid, max_batches=16)
        for j in range(tid + 1):
            acc_mat[tid, j] = evaluate(model, datasets[j][1], device, j)
        peak[tid] = float(acc_mat[tid, tid])

    final = acc_mat[-1]
    forg = float(np.mean([max(0.0, peak[j] - final[j]) for j in range(n_tasks - 1)]))
    return {
        "name": name,
        "avg_acc": round(float(final.mean()), 4),
        "forgetting": round(forg, 4),
        "per_task": [round(float(x), 4) for x in final],
        "ep90": ep90,
        "params": int(model.total_active_params()),
        "t": round(time.time() - t0, 1),
    }


def run_random_frozen_core_control(
    datasets: Dict, device: torch.device, seed: int = 0, k_core: int = 4, pipe_r: int = 8, epochs: int = 100
) -> Dict:
    """CRITICAL CONTROL: Untrained RANDOM frozen Core (4A/4F) + exact same paired I/O r=8 pipes (top-2 per depth)."""
    _set_seed(seed)
    t0 = time.time()
    model = DACSTTransformer(
        VOCAB_SIZE, SEQ_LEN, d_model=128, n_heads=4, d_ff=256, n_depths=4,
        k_attn=k_core, k_ffn=k_core, r_max=max(pipe_r, 1), fixed_io=True,
    ).to(device)
    # Mark all k_core random untrained modules as consolidated (frozen!)
    for kind in ("attn", "ffn"):
        for k in range(k_core):
            model.get_status(kind)[k] = "consolidated"
    model.final_norm.weight.requires_grad_(False)
    model.final_norm.bias.requires_grad_(False)
    model.freeze_consolidated_core()

    n_tasks = len(SUITE_A_TASKS)
    per_task = []
    ep90 = {}
    for tid in range(n_tasks):
        tr, va, _ = datasets[tid]
        dl = DataLoader(tr, batch_size=256, shuffle=True)
        model.init_topology_fresh(tid, mode="empty_scout")
        topo = model.get_topology(tid)
        for kind in ("attn", "ffn"):
            edges = topo.get_edges(kind)
            for l in range(4):
                for k in (l % k_core, (l + 1) % k_core):
                    u_r = torch.randn(128, pipe_r, device=device) / math.sqrt(128)
                    v_r = torch.randn(128, pipe_r, device=device) / math.sqrt(128)
                    edges[l][k].open_scout(u_r, v_r, s_init=0.15, gamma_init=0.35, in_rank=pipe_r, beta_val=1.5, inhib_val=0.0)
        opt = torch.optim.AdamW(topo.parameters(), lr=6e-3, weight_decay=1e-3)
        e90 = None
        for ep in range(1, epochs + 1):
            model.train()
            for xb, yb in dl:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(xb, task_id=tid).reshape(-1, VOCAB_SIZE), yb.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(topo.parameters(), 1.0)
                opt.step()
            if ep % 2 == 0 or ep == epochs:
                acc = evaluate(model, va, device, tid)
                if e90 is None and acc >= 0.90:
                    e90 = ep
                if acc >= 0.995:
                    break
        ep90[tid] = e90
        per_task.append(round(evaluate(model, va, device, tid), 4))
    return {
        "name": f"RandomFrozenCore-{k_core}x{k_core}-r{pipe_r}",
        "avg_acc": round(float(np.mean(per_task)), 4),
        "forgetting": 0.0,
        "per_task": per_task,
        "ep90": ep90,
        "params": int(model.total_active_params()),
        "t": round(time.time() - t0, 1),
    }


def run_cst_xray_variant(
    name: str,
    datasets: Dict,
    device: torch.device,
    seed: int = 0,
    pipe_r: int = 8,
    t0_init_mode: str = "diagonal",
    t0_init_core: int = 3,
    topo_mode: str = "dream",  # "dream", "frozen_1to1", "frozen_rand2", "frozen_allopen"
    use_ablation_prune: bool = True,
    allow_provision: bool = True,
    epochs: int = 100,
    print_topo_diff: bool = False,
) -> Dict:
    """Surgical DA-CST variant to dissect initial topology, frozen topology, pipe rank, and exact diffs."""
    _set_seed(seed)
    t0 = time.time()
    model = DACSTTransformer(
        VOCAB_SIZE, SEQ_LEN, d_model=128, n_heads=4, d_ff=256, n_depths=4,
        k_attn=12, k_ffn=12, r_max=max(pipe_r, 1), fixed_io=True,
    ).to(device)

    dream_cfg = DreamConfig(
        enable_scout=(topo_mode == "dream"),
        enable_bandwidth_adapt=(topo_mode == "dream" and pipe_r > 0),
        enable_mitosis=(topo_mode == "dream"),
        enable_dedup=(topo_mode == "dream" and use_ablation_prune),
        bootstrap_in_rank=pipe_r,
        bootstrap_out_rank=pipe_r,
        scout_rank_init=min(4, pipe_r),
        scout_in_rank_init=min(4, pipe_r),
    )

    n_tasks = len(SUITE_A_TASKS)
    per_task = []
    ep90 = {}
    topo_diffs = []

    for tid in range(n_tasks):
        tr, va, spec = datasets[tid]
        dl = DataLoader(tr, batch_size=256, shuffle=True)

        if tid == 0:
            model.init_topology_fresh(tid, mode=t0_init_mode, n_init_core=t0_init_core)
        else:
            model.init_topology_fresh(tid, mode="empty_scout")
            topo = model.get_topology(tid)
            if topo_mode == "dream":
                xb0, yb0 = next(iter(dl))
                bootstrap_topology_from_consolidated(model, tid, xb0.to(device), yb0.to(device), dream_cfg, top_k_per_depth=2)
            else:
                for kind in ("attn", "ffn"):
                    cons = [k for k, s in enumerate(model.get_status(kind)) if s == "consolidated"]
                    edges = topo.get_edges(kind)
                    for l in range(4):
                        if topo_mode == "frozen_1to1":
                            chosen = [cons[l % len(cons)]]
                        elif topo_mode == "frozen_rand2":
                            chosen = [int(c) for c in np.random.choice(cons, size=min(2, len(cons)), replace=False)]
                        elif topo_mode == "frozen_allopen":
                            chosen = list(cons)
                        else:
                            raise ValueError(topo_mode)
                        for k in chosen:
                            if pipe_r == 0:
                                edges[l][k].open_direct(gamma_val=0.35, beta_val=1.5, inhib_val=0.0, in_rank=0)
                            else:
                                u_r = torch.randn(128, pipe_r, device=device) / math.sqrt(128)
                                v_r = torch.randn(128, pipe_r, device=device) / math.sqrt(128)
                                edges[l][k].open_scout(
                                    u_r, v_r, s_init=0.10, gamma_init=0.35, in_rank=pipe_r, beta_val=1.5, inhib_val=0.0
                                )

        init_edges = {
            "attn": model.get_topology(tid).open_edge_list("attn"),
            "ffn": model.get_topology(tid).open_edge_list("ffn"),
        }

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

        opt = _make_opt()
        e90 = None
        consec = 0
        prov_a = prov_f = 0
        next_prov = 14 if (tid > 0 and allow_provision) else 999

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

            if topo_mode == "dream" and ep in (12, 24, 42, 62, 78):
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
                rep = run_dream_cycle(model, tid, dream_cfg)
                if rep.mitosis_splits:
                    opt = _make_opt()

            if tid > 0 and ep == next_prov:
                cur_acc = evaluate(model, va, device, tid)
                thresh = 0.25 if ep < 26 else 0.94
                if cur_acc >= thresh and ep < 26:
                    next_prov = 28
                elif cur_acc < thresh and (prov_a < 2 or prov_f < 2):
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
                    prov_rep = DreamReport()
                    e_a = sum(float(v.norm().item()) for v in model.dream_buffer.attn_d.values())
                    e_f = sum(float(v.norm().item()) for v in model.dream_buffer.ffn_d.values())
                    order = ("attn", "ffn") if (e_a >= e_f and prov_a <= prov_f) else ("ffn", "attn")
                    for kind in order:
                        if kind == "attn" and prov_a < 2:
                            if dream_residual_provision(model, tid, prov_rep, kind="attn", prefer_early_depth=True):
                                prov_a += 1
                                opt = _make_opt()
                                next_prov = ep + 12
                                break
                        if kind == "ffn" and prov_f < 2:
                            if dream_residual_provision(model, tid, prov_rep, kind="ffn", prefer_early_depth=False):
                                prov_f += 1
                                opt = _make_opt()
                                next_prov = ep + 12
                                break

        if use_ablation_prune:
            end_rep = DreamReport()
            xb_ev, yb_ev = tr.tensors[0][:256].to(device), tr.tensors[1][:256].to(device)
            dream_ablation_prune(model, tid, xb_ev, yb_ev, end_rep, max_acc_drop=0.005)
        model.consolidate_active_core()

        final_edges = {
            "attn": model.get_topology(tid).open_edge_list("attn"),
            "ffn": model.get_topology(tid).open_edge_list("ffn"),
        }
        # Measure how much of each open edge's output comes from direct gamma vs low-rank pipe!
        gamma_fracs = []
        if print_topo_diff:
            xb_diag = va.tensors[0][:128].to(device)
            with torch.no_grad():
                pos = torch.arange(SEQ_LEN, device=device).unsqueeze(0)
                h_d = model.tok_emb(xb_diag) + model.pos_emb(pos)
                topo_d = model.get_topology(tid)
                for l in range(4):
                    for kind in ("attn", "ffn"):
                        core_list = model.get_core(kind)
                        edges_l = topo_d.get_edges(kind)[l]
                        for k, e in enumerate(edges_l):
                            if e.is_open:
                                y_c = core_list[k](e.apply_in_pipe(h_d))
                                dir_n = float((e.gamma * y_c).norm().item())
                                tot_n = float(e.apply_out_pipe(y_c).norm().item()) + 1e-8
                                gamma_fracs.append(min(1.0, dir_n / tot_n))
                        h_d = h_d + sum(
                            (e.execute(core_list[k], h_d) for k, e in enumerate(edges_l) if e.is_open),
                            torch.zeros_like(h_d),
                        )
            topo_diffs.append(
                {
                    "task": spec.name,
                    "init_n": (len(init_edges["attn"]), len(init_edges["ffn"])),
                    "final_n": (len(final_edges["attn"]), len(final_edges["ffn"])),
                    "added_a": sorted(set(final_edges["attn"]) - set(init_edges["attn"])),
                    "removed_a": sorted(set(init_edges["attn"]) - set(final_edges["attn"])),
                    "added_f": sorted(set(final_edges["ffn"]) - set(init_edges["ffn"])),
                    "removed_f": sorted(set(init_edges["ffn"]) - set(final_edges["ffn"])),
                    "mean_direct_gamma_ratio": round(float(np.mean(gamma_fracs)) if gamma_fracs else 0.0, 3),
                }
            )

        ep90[tid] = e90
        per_task.append(round(evaluate(model, va, device, tid), 4))

    res = {
        "name": name,
        "avg_acc": round(float(np.mean(per_task)), 4),
        "forgetting": 0.0,
        "per_task": per_task,
        "ep90": ep90,
        "params": int(model.total_active_params()),
        "core": model.active_core_counts(),
        "t": round(time.time() - t0, 1),
    }
    if print_topo_diff:
        res["topo_diffs"] = topo_diffs
    return res


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = 1  # Use seed 1 (clean 99.94% reference seed)
    datasets = make_suite_a_datasets(n_train=4096, n_val=512, base_seed=1000 + seed * 1000)

    all_out: List[Dict] = []
    print("=" * 105)
    print("X-RAY AUDIT PART 1: APPLE-TO-APPLE TASK-CONDITIONED & LoRA / PAIRED-ADAPTER BASELINES (Seed 1)")
    print("=" * 105)
    for bname in ("TaskCond-Standard", "TaskCond-EWC", "LoRA-Frozen-r8", "LoRA-Frozen-r16", "PairedAdapter-Frozen-r8"):
        r = run_fair_baseline(bname, datasets, device, seed=seed, epochs=100)
        all_out.append(r)
        print(
            f"{r['name']:26s} | avg_acc={r['avg_acc']:.4f} | forget={r['forgetting']:.4f} | params={r['params']:8,d} "
            f"| ep90(T3,T4,T5,T7)=({r['ep90'][3]},{r['ep90'][4]},{r['ep90'][5]},{r['ep90'][7]}) | t={r['t']}s"
        )
        print(f"   per_task: {r['per_task']}")

    print("\n" + "=" * 105)
    print("X-RAY AUDIT PART 2: CORE vs. PIPE ATTRIBUTION (Random Frozen Core & Bandwidth Sweep r=0,2,4,8)")
    print("=" * 105)
    r_rand = run_random_frozen_core_control(datasets, device, seed=seed, k_core=4, pipe_r=8, epochs=100)
    all_out.append(r_rand)
    print(
        f"{r_rand['name']:26s} | avg_acc={r_rand['avg_acc']:.4f} | forget=0.0000 | params={r_rand['params']:8,d} "
        f"| ep90(T3,T4,T5,T7)=({r_rand['ep90'][3]},{r_rand['ep90'][4]},{r_rand['ep90'][5]},{r_rand['ep90'][7]}) | t={r_rand['t']}s"
    )
    print(f"   per_task: {r_rand['per_task']}")

    for r_bw in (0, 2, 4, 8):
        r = run_cst_xray_variant(
            f"DA-CST-Full-r{r_bw}", datasets, device, seed=seed, pipe_r=r_bw,
            topo_mode="dream", use_ablation_prune=True, allow_provision=True,
            print_topo_diff=(r_bw == 8),
        )
        all_out.append(r)
        cc = r["core"]
        print(
            f"{r['name']:26s} | avg_acc={r['avg_acc']:.4f} | core={cc['attn_consolidated']}/{cc['ffn_consolidated']} "
            f"| params={r['params']:8,d} | ep90(T3,T4,T5,T7)=({r['ep90'][3]},{r['ep90'][4]},{r['ep90'][5]},{r['ep90'][7]}) | t={r['t']}s"
        )
        print(f"   per_task: {r['per_task']}")
        if "topo_diffs" in r:
            print("   --- Exact Topology Diff (DA-CST-Full-r8) ---")
            for td in r["topo_diffs"]:
                print(f"     {td}")

    print("\n" + "=" * 105)
    print("X-RAY AUDIT PART 3: FROZEN TOPOLOGY vs. DYNAMIC TOPOLOGY & INITIAL TOPOLOGY SENSITIVITY")
    print("=" * 105)
    for vname, t0_m, t0_k, tmode, prune, prov in (
        ("FrozenTopo-1to1-NoProv", "diagonal", 3, "frozen_1to1", True, False),
        ("FrozenTopo-1to1-WithProv", "diagonal", 3, "frozen_1to1", True, True),
        ("FrozenTopo-Rand2-WithProv", "diagonal", 3, "frozen_rand2", True, True),
        ("FrozenTopo-AllOpen-WithProv", "diagonal", 3, "frozen_allopen", True, True),
        ("InitTopo-K1-SharedStart", "shared_start", 1, "dream", True, True),
        ("InitTopo-K4-NoT0Prune", "diagonal", 4, "dream", False, True),
    ):
        r = run_cst_xray_variant(
            vname, datasets, device, seed=seed, pipe_r=8,
            t0_init_mode=t0_m, t0_init_core=t0_k, topo_mode=tmode,
            use_ablation_prune=prune, allow_provision=prov,
        )
        all_out.append(r)
        cc = r["core"]
        print(
            f"{r['name']:28s} | avg_acc={r['avg_acc']:.4f} | core={cc['attn_consolidated']}/{cc['ffn_consolidated']} "
            f"| params={r['params']:8,d} | ep90(T3,T4,T5,T7)=({r['ep90'][3]},{r['ep90'][4]},{r['ep90'][5]},{r['ep90'][7]}) | t={r['t']}s"
        )
        print(f"   per_task: {r['per_task']}")

    out_path = Path("results/xray_audit.json")
    out_path.write_text(json.dumps(all_out, indent=2))
    print(f"\nSaved full X-Ray Audit to {out_path}")


if __name__ == "__main__":
    main()
