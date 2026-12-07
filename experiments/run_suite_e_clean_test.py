"""Suite E Clean Confirmatory Audit (v2.3 Reviewer Controls).

Addresses every methodological request from the v2.2 reviews:
  1. Strictly fresh independent test split (1,024 examples/task, disjoint seed, never touched
     during early stopping, provisioning, locking, or polishing).
  2. Matched maximum epoch ceiling (max_epochs = 97 for ALL methods: baselines get up to 97
     epochs; CST gets up to 85 search epochs + 12 post-lock polish epochs on tasks > 0 = 97).
  3. Complete optimizer update counts AND wall-clock training times for every method.
  4. Fixed-depth atomic CST control (CST-FixedDepth-Atomic-Top6): identical atomic Core bank,
     per-edge P_in (r=2), provisioning, Top-k locking, 12-ep polish, and optimizer — ONLY
     disallowing cross-depth reuse (depth l may only connect to units whose home depth == l).
  5. Two distinct task orders (Order-A: standard E00..E15; Order-B: deterministic permutation).
  6. Physically packed indexed checkpoint export for CST vs. Independent-16x: measures actual
     serialized on-disk bytes and raw float32 tensor payload bytes on the same basis, reloads
     the packed artifact from disk, and verifies exact prediction parity (max_abs_diff) across
     all 16 tasks on the fresh test split.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from cst_attention.baselines import StandardTransformer
from cst_attention.benchmarks import (
    SEQ_LEN,
    SUITE_E_TASKS,
    VOCAB_SIZE,
    make_program_dataset,
    make_suite_e_datasets,
)
from cst_attention.scalable_cst import ScalableCSTSequenceModel
from experiments.xray_audit import LoRAFrozenTransformer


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


def make_suite_e_with_test(
    order: List[int], seed: int, n_train: int = 4096, n_val: int = 512, n_test: int = 1024
) -> List[Tuple]:
    """Return ordered list of (tr, va, te, spec) where te is a strictly independent test set."""
    base_ds = make_suite_e_datasets(n_train=n_train, n_val=n_val, base_seed=7000 + seed * 1000)
    ordered = []
    for orig_tid in order:
        tr, va, spec = base_ds[orig_tid]
        te = make_program_dataset(
            spec.pipeline,
            n_test,
            seed=900000 + seed * 10000 + orig_tid * 100 + 3,
            seq_len=SEQ_LEN,
            vocab_size=VOCAB_SIZE,
        )
        ordered.append((tr, va, te, spec))
    return ordered


def _tensor_bytes(obj) -> int:
    """Recursively count raw tensor storage bytes in a nested dict/list/tensor."""
    if isinstance(obj, torch.Tensor):
        return int(obj.numel() * obj.element_size())
    if isinstance(obj, dict):
        return sum(_tensor_bytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_tensor_bytes(v) for v in obj)
    return 0


def pack_cst_checkpoint(model: ScalableCSTSequenceModel) -> Dict:
    """Physically pack active Core slots and open edges into compact indexed tensors (float32)."""
    bb = model.backbone
    used_a = [k for k, s in enumerate(bb.attn_status) if s != "dormant"]
    used_f = [k for k, s in enumerate(bb.ffn_status) if s != "dormant"]
    remap_a = {old: new for new, old in enumerate(used_a)}
    remap_f = {old: new for new, old in enumerate(used_f)}

    idx_a = torch.tensor(used_a, dtype=torch.long)
    idx_f = torch.tensor(used_f, dtype=torch.long)

    packed = {
        "meta": {
            "vocab_size": model.vocab_size,
            "seq_len": model.seq_len,
            "d_model": bb.d_model,
            "d_head": bb.d_head,
            "d_slice": bb.d_slice,
            "n_depths": bb.n_depths,
            "n_heads": len(used_a),
            "n_slices": len(used_f),
            "pipe_mode": bb.pipe_mode,
            "pipe_rank": bb.pipe_rank,
        },
        "io": {
            "tok_emb": model.tok_emb.weight.detach().cpu().float(),
            "pos_emb": model.pos_emb.weight.detach().cpu().float(),
            "lm_head": model.lm_head.weight.detach().cpu().float(),
            "final_norm_w": bb.final_norm.weight.detach().cpu().float(),
            "final_norm_b": bb.final_norm.bias.detach().cpu().float(),
        },
        "core_attn": {
            "qkv_w": bb.attn_pool.qkv_w.detach().cpu()[idx_a].float(),
            "qkv_b": bb.attn_pool.qkv_b.detach().cpu()[idx_a].float(),
            "proj_w": bb.attn_pool.proj_w.detach().cpu()[idx_a].float(),
            "proj_b": bb.attn_pool.proj_b.detach().cpu()[idx_a].float(),
        },
        "core_ffn": {
            "fc1_w": bb.ffn_pool.fc1_w.detach().cpu()[idx_f].float(),
            "fc1_b": bb.ffn_pool.fc1_b.detach().cpu()[idx_f].float(),
            "fc2_w": bb.ffn_pool.fc2_w.detach().cpu()[idx_f].float(),
            "fc2_b": bb.ffn_pool.fc2_b.detach().cpu()[idx_f].float(),
        },
        "topologies": {},
    }

    for tid_str, topo in bb.topologies.items():
        t_pack = {
            "pipe_mode": topo.pipe_mode,
            "pipe_rank": topo.pipe_rank,
            "attn_ln_w": torch.stack([ln.weight.detach().cpu().float() for ln in topo.attn_lns]),
            "attn_ln_b": torch.stack([ln.bias.detach().cpu().float() for ln in topo.attn_lns]),
            "ffn_ln_w": torch.stack([ln.weight.detach().cpu().float() for ln in topo.ffn_lns]),
            "ffn_ln_b": torch.stack([ln.bias.detach().cpu().float() for ln in topo.ffn_lns]),
            "depths": [],
        }
        for l in range(bb.n_depths):
            d_entry = {}
            for kind, remap in (("attn", remap_a), ("ffn", remap_f)):
                gamma, _, mask, _, v_par, u_par = topo._get(kind)
                open_old = torch.nonzero(mask[l], as_tuple=False).flatten().cpu().tolist()
                open_new = [remap[i] for i in open_old]
                d_entry[f"{kind}_idx"] = torch.tensor(open_new, dtype=torch.int16)
                d_entry[f"{kind}_gamma"] = gamma[l, open_old].detach().cpu().float()
                if topo.pipe_mode == "fused_edge" and v_par is not None and len(open_old) > 0:
                    d_entry[f"{kind}_V"] = v_par[l, open_old].detach().cpu().float()
                    d_entry[f"{kind}_U"] = u_par[l, open_old].detach().cpu().float()
                elif topo.pipe_mode == "shared_depth" and v_par is not None:
                    d_entry[f"{kind}_V"] = v_par[l].detach().cpu().float()
                    d_entry[f"{kind}_U"] = u_par[l].detach().cpu().float()
            t_pack["depths"].append(d_entry)
        packed["topologies"][tid_str] = t_pack
    return packed


@torch.no_grad()
def forward_packed_cst(packed: Dict, x_ids: torch.Tensor, task_id: int) -> torch.Tensor:
    """Execute a reloaded physically packed CST checkpoint directly without unpacking dense pools."""
    dev = x_ids.device
    meta = packed["meta"]
    d = meta["d_model"]
    dh = meta["d_head"]
    ds = meta["d_slice"]
    io = packed["io"]
    ca = packed["core_attn"]
    cf = packed["core_ffn"]
    t_pack = packed["topologies"][str(task_id)]

    pos = torch.arange(x_ids.shape[1], device=dev)
    h = F.embedding(x_ids, io["tok_emb"].to(dev)) + F.embedding(pos, io["pos_emb"].to(dev)).unsqueeze(0)

    for l, de in enumerate(t_pack["depths"]):
        # Attention
        idx_a = de["attn_idx"].to(dev, dtype=torch.long)
        if idx_a.numel() > 0:
            hn = F.layer_norm(h, (d,), t_pack["attn_ln_w"][l].to(dev), t_pack["attn_ln_b"][l].to(dev))
            b, t, _ = hn.shape
            m = idx_a.numel()
            w_qkv = ca["qkv_w"].to(dev)[idx_a]
            b_qkv = ca["qkv_b"].to(dev)[idx_a]
            h_flat = hn.reshape(b * t, d)
            qkv = (h_flat @ w_qkv.permute(1, 0, 2).reshape(d, m * 3 * dh)).view(b, t, m, 3 * dh).permute(0, 2, 1, 3)
            qkv = qkv + b_qkv.view(1, m, 1, 3 * dh)
            if t_pack["pipe_mode"] == "fused_edge" and "attn_V" in de:
                ev = de["attn_V"].to(dev)
                eu = de["attn_U"].to(dev)
                r = ev.shape[2]
                proj = (h_flat @ ev.permute(1, 0, 2).reshape(d, m * r)).view(b * t, m, r).permute(1, 0, 2)
                fused_uw = torch.bmm(eu.transpose(1, 2), w_qkv)
                qkv = qkv + torch.bmm(proj, fused_uw).view(m, b, t, 3 * dh).permute(1, 0, 2, 3)
            q, k, v = qkv.chunk(3, dim=-1)
            ao = F.scaled_dot_product_attention(q, k, v)
            ga = de["attn_gamma"].to(dev)
            wp = ca["proj_w"].to(dev)[idx_a] * ga.view(m, 1, 1)
            bp = (ca["proj_b"].to(dev)[idx_a] * ga.view(m, 1)).sum(dim=0)
            h_a = h + ((ao.permute(0, 2, 1, 3).reshape(b * t, m * dh) @ wp.reshape(m * dh, d)).view(b, t, d) + bp)
        else:
            h_a = h

        # FFN
        idx_f = de["ffn_idx"].to(dev, dtype=torch.long)
        if idx_f.numel() > 0:
            hn = F.layer_norm(h_a, (d,), t_pack["ffn_ln_w"][l].to(dev), t_pack["ffn_ln_b"][l].to(dev))
            b, t, _ = hn.shape
            m = idx_f.numel()
            w1 = cf["fc1_w"].to(dev)[idx_f]
            b1 = cf["fc1_b"].to(dev)[idx_f]
            h_flat = hn.reshape(b * t, d)
            mid = (h_flat @ w1.permute(1, 0, 2).reshape(d, m * ds)).view(b * t, m, ds) + b1.unsqueeze(0)
            if t_pack["pipe_mode"] == "fused_edge" and "ffn_V" in de:
                ev = de["ffn_V"].to(dev)
                eu = de["ffn_U"].to(dev)
                r = ev.shape[2]
                proj = (h_flat @ ev.permute(1, 0, 2).reshape(d, m * r)).view(b * t, m, r).permute(1, 0, 2)
                fused_uw = torch.bmm(eu.transpose(1, 2), w1)
                mid = mid + torch.bmm(proj, fused_uw).permute(1, 0, 2)
            mid = F.gelu(mid)
            gf = de["ffn_gamma"].to(dev)
            w2 = cf["fc2_w"].to(dev)[idx_f] * gf.view(m, 1, 1)
            b2 = (cf["fc2_b"].to(dev)[idx_f] * gf.view(m, 1)).sum(dim=0)
            h = h_a + ((mid.reshape(b * t, m * ds) @ w2.reshape(m * ds, d)).view(b, t, d) + b2)
        else:
            h = h_a

    h = F.layer_norm(h, (d,), io["final_norm_w"].to(dev), io["final_norm_b"].to(dev))
    return F.linear(h, io["lm_head"].to(dev))


def run_baseline(name: str, ordered_ds: List[Tuple], device: torch.device, seed: int, max_epochs: int = 97) -> Tuple[Dict, Optional[Dict]]:
    _set_seed(seed)
    t0 = time.time()
    n_tasks = len(ordered_ds)
    indep: Dict[int, nn.Module] = {}
    lora_model = LoRAFrozenTransformer(VOCAB_SIZE, SEQ_LEN, lora_r=16).to(device) if name == "LoRA-Frozen-r16" else None

    val_accs, test_accs = [], []
    ep90 = {}
    total_updates = 0

    for tid in range(n_tasks):
        tr, va, te, _ = ordered_ds[tid]
        dl = DataLoader(tr, batch_size=256, shuffle=True)
        if name == "Independent-16x":
            m: nn.Module = StandardTransformer(VOCAB_SIZE, SEQ_LEN, d_model=128, n_heads=4, d_ff=256, n_depths=4, fixed_io=True).to(device)
            indep[tid] = m
            params = [p for p in m.parameters() if p.requires_grad]
            lr = 3e-3
        else:
            assert lora_model is not None
            m = lora_model
            if tid > 0:
                lora_model.add_task_lora(tid)
            params = lora_model.parameters_for_task(tid)
            lr = 5e-3 if tid > 0 else 3e-3

        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
        e90 = None
        consec = 0
        for ep in range(1, max_epochs + 1):
            m.train()
            for xb, yb in dl:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad(set_to_none=True)
                F.cross_entropy(m(xb, task_id=tid).reshape(-1, VOCAB_SIZE), yb.reshape(-1)).backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                total_updates += 1
            if ep % 2 == 0 or ep == max_epochs:
                acc = evaluate(m, va, device, tid)
                if e90 is None and acc >= 0.90:
                    e90 = ep
                if acc >= 0.995:
                    consec += 1
                    if consec >= 2:
                        break
                else:
                    consec = 0

        if lora_model is not None and tid == 0:
            lora_model.freeze_backbone()
        ep90[tid] = e90
        val_accs.append(round(evaluate(m, va, device, tid), 4))
        test_accs.append(round(evaluate(m, te, device, tid), 4))

    runtime_s = round(time.time() - t0, 1)
    active_params = (
        sum(x.total_active_params() for x in indep.values())
        if name == "Independent-16x"
        else int(lora_model.total_active_params())
    )

    packed_info = None
    if name == "Independent-16x":
        sd = {str(k): {pn: pv.detach().cpu().float() for pn, pv in v.state_dict().items()} for k, v in indep.items()}
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tf:
            tmp_path = tf.name
        try:
            torch.save(sd, tmp_path)
            packed_info = {
                "disk_bytes": int(os.path.getsize(tmp_path)),
                "tensor_bytes": _tensor_bytes(sd),
            }
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    res = {
        "name": name,
        "seed": seed,
        "val_acc": round(float(np.mean(val_accs)), 4),
        "test_acc": round(float(np.mean(test_accs)), 4),
        "per_task_val": val_accs,
        "per_task_test": test_accs,
        "test_solved_90": int(sum(a >= 0.90 for a in test_accs)),
        "ep90": ep90,
        "active_params": int(active_params),
        "total_updates": int(total_updates),
        "runtime_s": runtime_s,
    }
    if packed_info is not None:
        res["storage"] = packed_info
    return res, packed_info


def run_cst(
    name: str,
    ordered_ds: List[Tuple],
    device: torch.device,
    seed: int,
    allow_cross_depth: bool = True,
    search_epochs: int = 85,
    polish_epochs: int = 12,
    top_k: int = 6,
    export_packed: bool = False,
) -> Dict:
    _set_seed(seed)
    t0 = time.time()
    n_tasks = len(ordered_ds)

    model = ScalableCSTSequenceModel(
        VOCAB_SIZE, SEQ_LEN, d_model=128, d_head=32, d_slice=64, n_depths=4,
        k_attn=64, k_ffn=64, pipe_mode="fused_edge", pipe_rank=2,
        sparse_mode="all_open", top_k=top_k,
    ).to(device)
    bb = model.backbone

    # Track home depth of every allocated Core unit (used when allow_cross_depth=False)
    home_depth: Dict[str, Dict[int, int]] = {"attn": {}, "ffn": {}}

    val_peak, test_peak = [], []
    ep90: Dict[int, Optional[int]] = {}
    total_updates = 0
    total_provs = 0

    for tid in range(n_tasks):
        tr, va, te, spec = ordered_ds[tid]
        dl = DataLoader(tr, batch_size=256, shuffle=True)
        topo = bb.init_task_topology(tid, n_init_heads=8, n_init_slices=8)

        if tid == 0:
            # Record home depths for initial 8H / 8S
            for l in range(bb.n_depths):
                for idx in torch.nonzero(topo.attn_mask[l], as_tuple=False).flatten().tolist():
                    home_depth["attn"][idx] = l
                for idx in torch.nonzero(topo.ffn_mask[l], as_tuple=False).flatten().tolist():
                    home_depth["ffn"][idx] = l
        elif not allow_cross_depth:
            # Fixed-depth atomic control: close cross-depth edges (depth l only sees home_depth == l)
            with torch.no_grad():
                for kind in ("attn", "ffn"):
                    gamma, _, mask, _, _, _ = topo._get(kind)
                    for l in range(bb.n_depths):
                        open_idx = torch.nonzero(mask[l], as_tuple=False).flatten().tolist()
                        for k in open_idx:
                            if home_depth[kind].get(k, -1) != l:
                                mask[l, k] = False
                                gamma[l, k] = 0.0

        def _make_opt(lr_scale: float = 1.0) -> torch.optim.Optimizer:
            tp, cp = bb.parameters_for_task(tid)
            groups = [{"params": tp, "lr": 6e-3 * lr_scale, "weight_decay": 1e-3}]
            if cp:
                groups.append({"params": cp, "lr": 3e-3 * lr_scale, "weight_decay": 1e-2})
            return torch.optim.AdamW(groups)

        opt = _make_opt()
        e90 = None
        consec_hi = 0
        tr_loss_hist: List[float] = []
        provs_this = 0
        provs_a = 0
        provs_f = 0
        next_prov_ep = 18 if tid > 0 else 999

        for ep in range(1, search_epochs + 1):
            model.train()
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
                total_updates += 1

            mean_tr_loss = ep_loss / max(1, n_b)
            tr_loss_hist.append(mean_tr_loss)

            if ep % 2 == 0 or ep == search_epochs:
                acc = evaluate(model, va, device, tid)
                if e90 is None and acc >= 0.90:
                    e90 = ep
                if mean_tr_loss < 0.06 and acc >= 0.994:
                    consec_hi += 1
                    if consec_hi >= 2:
                        break
                else:
                    consec_hi = 0

            if tid > 0 and ep == next_prov_ep and provs_this < 3:
                prev_loss = tr_loss_hist[max(0, len(tr_loss_hist) - 11)]
                rel_improv = (prev_loss - mean_tr_loss) / (prev_loss + 1e-8)
                if mean_tr_loss > 0.20 and (rel_improv < 0.15 or mean_tr_loss > 1.8):
                    xb0, yb0 = next(iter(dl))
                    model.capture_residual_energies(xb0.to(device), yb0.to(device), task_id=tid)
                    ea = sum(bb.residual_energy["attn"])
                    ef = sum(bb.residual_energy["ffn"])
                    kind = "attn" if (ea >= ef and provs_a <= provs_f) else "ffn"
                    res_p = bb.provision_one_atomic_unit(tid, kind)
                    if res_p is not None:
                        best_d, slot = res_p
                        home_depth[kind][slot] = best_d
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

        if tid > 0:
            topo.lock_topk(k_keep=top_k)
            opt_p = _make_opt(lr_scale=0.5)
            for _ in range(polish_epochs):
                model.train()
                for xb, yb in dl:
                    xb, yb = xb.to(device), yb.to(device)
                    opt_p.zero_grad(set_to_none=True)
                    F.cross_entropy(model(xb, task_id=tid).reshape(-1, VOCAB_SIZE), yb.reshape(-1)).backward()
                    bb.zero_frozen_core_grads()
                    tp, cp = bb.parameters_for_task(tid)
                    torch.nn.utils.clip_grad_norm_(tp + cp, 1.0)
                    opt_p.step()
                    bb.enforce_frozen_core()
                    total_updates += 1

        bb.consolidate_task(tid)
        ep90[tid] = e90
        val_peak.append(round(evaluate(model, va, device, tid), 4))
        test_peak.append(round(evaluate(model, te, device, tid), 4))

    runtime_s = round(time.time() - t0, 1)
    final_val = [round(evaluate(model, ordered_ds[j][1], device, j), 4) for j in range(n_tasks)]
    final_test = [round(evaluate(model, ordered_ds[j][2], device, j), 4) for j in range(n_tasks)]
    forgetting_test = float(np.mean([max(0.0, test_peak[j] - final_test[j]) for j in range(n_tasks - 1)]))

    storage = None
    if export_packed:
        unpacked_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        packed = pack_cst_checkpoint(model)
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tf:
            tmp_path = tf.name
        try:
            torch.save(packed, tmp_path)
            disk_bytes = int(os.path.getsize(tmp_path))
            reloaded = torch.load(tmp_path, map_location="cpu", weights_only=False)
            max_abs_diff = 0.0
            packed_per_task_test = []
            tok_disagree = 0
            tok_total = 0
            model.eval()
            with torch.no_grad():
                for j in range(n_tasks):
                    x_te = ordered_ds[j][2].tensors[0].to(device)
                    y_te = ordered_ds[j][2].tensors[1].to(device)
                    out_orig = model(x_te, task_id=j)
                    out_pack = forward_packed_cst(reloaded, x_te, task_id=j)
                    diff = float((out_orig - out_pack).abs().max().item())
                    max_abs_diff = max(max_abs_diff, diff)
                    pred_orig = out_orig.argmax(dim=-1)
                    pred_pack = out_pack.argmax(dim=-1)
                    tok_disagree += int((pred_orig != pred_pack).sum().item())
                    tok_total += int(pred_orig.numel())
                    packed_per_task_test.append(round(float((pred_pack == y_te).float().mean().item()), 4))

            # Also verify exact CPU parity (eliminating cuBLAS/SDPA non-associativity)
            model_cpu = model.to("cpu").eval()
            cpu_max_abs_diff = 0.0
            cpu_tok_disagree = 0
            with torch.no_grad():
                for j in range(n_tasks):
                    x_cpu = ordered_ds[j][2].tensors[0].cpu()
                    o_c = model_cpu(x_cpu, task_id=j)
                    p_c = forward_packed_cst(reloaded, x_cpu, task_id=j)
                    cpu_max_abs_diff = max(cpu_max_abs_diff, float((o_c - p_c).abs().max().item()))
                    cpu_tok_disagree += int((o_c.argmax(dim=-1) != p_c.argmax(dim=-1)).sum().item())
            model.to(device)

            packed_test_acc = round(float(np.mean(packed_per_task_test)), 4)
            max_task_delta = round(
                float(max(abs(a - b) for a, b in zip(final_test, packed_per_task_test))), 6
            )
            storage = {
                "allocated_param_elements": int(sum(p.numel() for p in model.parameters())),
                "allocated_state_dict_bytes": _tensor_bytes(unpacked_sd),
                "packed_tensor_bytes": _tensor_bytes(packed),
                "packed_disk_bytes": disk_bytes,
                "reload_max_abs_diff": max_abs_diff,
                "reload_cpu_max_abs_diff": cpu_max_abs_diff,
                "packed_test_acc": packed_test_acc,
                "packed_per_task_test": packed_per_task_test,
                "packed_max_per_task_acc_delta": max_task_delta,
                "packed_token_disagreements": tok_disagree,
                "packed_cpu_token_disagreements": cpu_tok_disagree,
                "packed_total_tokens": tok_total,
            }
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    res = {
        "name": name,
        "seed": seed,
        "val_acc": round(float(np.mean(final_val)), 4),
        "test_acc": round(float(np.mean(final_test)), 4),
        "forgetting_test": round(forgetting_test, 4),
        "per_task_val": final_val,
        "per_task_test": final_test,
        "test_solved_90": int(sum(a >= 0.90 for a in final_test)),
        "ep90": ep90,
        "active_params": int(bb.total_active_params()),
        "core_params": int(bb.core_param_count()),
        "topo_params": int(bb.topo_param_count()),
        "core_counts": bb.core_counts(),
        "provisions": int(total_provs),
        "total_updates": int(total_updates),
        "runtime_s": runtime_s,
    }
    if storage is not None:
        res["storage"] = storage
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out", type=str, default="results/suite_e_clean_test_3seeds.json")
    parser.add_argument("--packed-only", action="store_true", help="Replay only CST-FusedEdge-Top6 for packed reload parity audit.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    orders = {
        "Order-A": list(range(16)),
        "Order-B": [0, 9, 4, 13, 2, 11, 7, 15, 1, 10, 5, 14, 3, 12, 6, 8],
    }

    output = {"orders": orders, "runs": []}

    for order_name, order in orders.items():
        print(f"\n================ {order_name}: {order} ================", flush=True)
        by_m = defaultdict(list)
        for seed in args.seeds:
            ds = make_suite_e_with_test(order, seed=seed)
            if not args.packed_only:
                for bname in ("LoRA-Frozen-r16", "Independent-16x"):
                    r, _ = run_baseline(bname, ds, device, seed=seed, max_epochs=97)
                    r["order"] = order_name
                    output["runs"].append(r)
                    by_m[bname].append(r)
                    print(
                        f"  [{order_name} s{seed}] {bname:28s} | val={100*r['val_acc']:5.2f}% test={100*r['test_acc']:5.2f}% "
                        f"| solved90={r['test_solved_90']:2d}/16 | upd={r['total_updates']:5d} | t={r['runtime_s']:5.1f}s",
                        flush=True,
                    )

            cst_arms = (
                (("CST-FusedEdge-Top6", True, True),)
                if args.packed_only
                else (("CST-FixedDepth-Atomic-Top6", False, False), ("CST-FusedEdge-Top6", True, True))
            )
            for cname, cross_d, do_pack in cst_arms:
                r = run_cst(
                    cname, ds, device, seed=seed, allow_cross_depth=cross_d,
                    search_epochs=85, polish_epochs=12, top_k=6, export_packed=do_pack,
                )
                r["order"] = order_name
                output["runs"].append(r)
                by_m[cname].append(r)
                pinfo = ""
                if "storage" in r:
                    st = r["storage"]
                    pinfo = (
                        f" | packed={st['packed_disk_bytes']/1e6:.2f}MB "
                        f"pack_test={100*st['packed_test_acc']:5.2f}% "
                        f"dis={st['packed_token_disagreements']}/{st['packed_total_tokens']} "
                        f"gpu_d={st['reload_max_abs_diff']:.1e} cpu_d={st['reload_cpu_max_abs_diff']:.1e}"
                    )
                print(
                    f"  [{order_name} s{seed}] {cname:28s} | val={100*r['val_acc']:5.2f}% test={100*r['test_acc']:5.2f}% "
                    f"| solved90={r['test_solved_90']:2d}/16 | active={r['active_params']:,} | upd={r['total_updates']:5d} | t={r['runtime_s']:5.1f}s{pinfo}",
                    flush=True,
                )

        print(f"\n--- {order_name} 3-Seed Summary ---", flush=True)
        for mname, rs in by_m.items():
            va = [100 * r["val_acc"] for r in rs]
            ta = [100 * r["test_acc"] for r in rs]
            sol = sum(r["test_solved_90"] for r in rs)
            upd = int(np.mean([r["total_updates"] for r in rs]))
            rt = np.mean([r["runtime_s"] for r in rs])
            ap = int(np.mean([r["active_params"] for r in rs]))
            extra = ""
            if "storage" in rs[0]:
                if "packed_disk_bytes" in rs[0]["storage"]:
                    pd = np.mean([r["storage"]["packed_disk_bytes"] for r in rs]) / 1e6
                    pt = np.mean([r["storage"]["packed_tensor_bytes"] for r in rs]) / 1e6
                    md = max(r["storage"]["reload_max_abs_diff"] for r in rs)
                    extra = f" | packed_disk={pd:.2f}MB (tensors={pt:.2f}MB, max_diff={md:.1e})"
                elif "disk_bytes" in rs[0]["storage"]:
                    pd = np.mean([r["storage"]["disk_bytes"] for r in rs]) / 1e6
                    pt = np.mean([r["storage"]["tensor_bytes"] for r in rs]) / 1e6
                    extra = f" | disk={pd:.2f}MB (tensors={pt:.2f}MB)"
            print(
                f"  {mname:28s} | val={np.mean(va):5.2f}±{np.std(va):4.2f}% | test={np.mean(ta):5.2f}±{np.std(ta):4.2f}% "
                f"| solved={sol:2d}/48 | active={ap:9,d} | upd={upd:5d} | t={rt:5.1f}s{extra}",
                flush=True,
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2))
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
