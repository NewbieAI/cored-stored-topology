"""Real-World Continuous-Superposition Benchmark: Continual Split-CIFAR-100 ViT (10 Tasks x 10 Classes).

Trains Vision Transformers FROM SCRATCH (no pretrained backbone, ZERO raw image replay)
across 10 sequential 10-class CIFAR-100 tasks (100 classes total).

Evaluates BOTH:
  - Task-Incremental Learning (TIL: 10-way accuracy per task with task_id)
  - Task-Agnostic / Class-Incremental Learning (CIL: 100-way accuracy with NO task_id at test time,
    using a zero-replay Inhibitory Context / Max-Logit + Feature-Energy Router).

Compares head-to-head:
  1. Standard-ViT-Seq       (naive sequential 6L ViT, 1.82M params)
  2. EWC-ViT                (6L ViT + Online EWC, 1.82M params)
  3. LoRA-Frozen-ViT-r8     (frozen T0 6L ViT + per-task QKV/Proj/FC1/FC2 LoRA r=8, ~3.8M params)
  4. Independent-10x-ViT    (10 separate 6L ViTs trained from scratch, ~18.2M params)
  5. ScalableCST-ViT        (Atomic single-head/FFN-slice Core + Cross-Depth FusedEdge P_in r=4
                             + Training-Loss Atomic Provisioning + Post-Convergence Top-6/depth Lock)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
import torchvision
import torchvision.transforms as T

from cst_attention.baselines import OnlineEWC
from cst_attention.core_blocks import CoreAttentionBlock, CoreFFNBlock
from cst_attention.scalable_cst import ScalableCSTBackbone


CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class FastGPUTaskSplit:
    """Keeps a 5,000-image CIFAR-100 task split directly in VRAM with vectorized GPU augmentation."""

    def __init__(self, x: torch.Tensor, y: torch.Tensor, device: torch.device, train: bool = False) -> None:
        mean = torch.tensor(CIFAR100_MEAN, device=device).view(1, 3, 1, 1)
        std = torch.tensor(CIFAR100_STD, device=device).view(1, 3, 1, 1)
        self.x = (x.to(device).float() / 255.0 - mean) / std
        self.y = y.to(device)
        self.train = train
        self.n = int(self.y.numel())

    def iter_batches(self, batch_size: int = 256, shuffle: bool = True):
        idx = torch.randperm(self.n, device=self.x.device) if shuffle else torch.arange(self.n, device=self.x.device)
        for start in range(0, self.n, batch_size):
            bi = idx[start : start + batch_size]
            xb = self.x[bi]
            yb = self.y[bi]
            if self.train:
                # Vectorized GPU RandomCrop(32, padding=4) + RandomHorizontalFlip
                padded = F.pad(xb, (4, 4, 4, 4), mode="reflect")
                b = xb.shape[0]
                dy = torch.randint(0, 9, (b,), device=xb.device)
                dx = torch.randint(0, 9, (b,), device=xb.device)
                # Fast vectorized crop via grid indexing
                row_idx = dy[:, None] + torch.arange(32, device=xb.device)[None, :]  # [B, 32]
                col_idx = dx[:, None] + torch.arange(32, device=xb.device)[None, :]  # [B, 32]
                b_idx = torch.arange(b, device=xb.device)[:, None, None, None]
                c_idx = torch.arange(3, device=xb.device)[None, :, None, None]
                xb = padded[b_idx, c_idx, row_idx[:, None, :, None], col_idx[:, None, None, :]]
                flip_mask = torch.rand(b, device=xb.device) < 0.5
                if bool(flip_mask.any().item()):
                    xb[flip_mask] = torch.flip(xb[flip_mask], dims=[3])
            yield xb, yb


def load_split_cifar100(
    data_dir: str = "data", n_tasks: int = 10, device: torch.device = torch.device("cuda")
) -> Dict[int, Tuple[FastGPUTaskSplit, FastGPUTaskSplit]]:
    cache_path = Path(data_dir) / "cifar100_tensors.pt"
    blob = torch.load(cache_path, weights_only=True)
    tr_x, tr_y = blob["tr_x"], blob["tr_y"]
    te_x, te_y = blob["te_x"], blob["te_y"]
    per_task = 100 // n_tasks

    splits: Dict[int, Tuple[FastGPUTaskSplit, FastGPUTaskSplit]] = {}
    for tid in range(n_tasks):
        lo, hi = tid * per_task, (tid + 1) * per_task
        tr_mask = (tr_y >= lo) & (tr_y < hi)
        te_mask = (te_y >= lo) & (te_y < hi)
        splits[tid] = (
            FastGPUTaskSplit(tr_x[tr_mask], tr_y[tr_mask] - lo, device=device, train=True),
            FastGPUTaskSplit(te_x[te_mask], te_y[te_mask] - lo, device=device, train=False),
        )
    return splits


class PatchStem(nn.Module):
    """Standard 4x4 ViT patch embedding for 32x32 RGB images -> [B, 65, d_model]."""

    def __init__(self, d_model: int = 192, patch_size: int = 4) -> None:
        super().__init__()
        self.n_patches = (32 // patch_size) ** 2  # 64
        self.proj = nn.Conv2d(3, d_model, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_emb = nn.Parameter(torch.randn(1, self.n_patches + 1, d_model) * 0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        x = self.proj(img).flatten(2).transpose(1, 2)  # [B, 64, d]
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        return torch.cat([cls, x], dim=1) + self.pos_emb


class StandardViT(nn.Module):
    """6-layer Vision Transformer (d=192, 6 heads, d_ff=384) with per-task 10-way heads."""

    def __init__(
        self, d_model: int = 192, n_heads: int = 6, d_ff: int = 384, n_depths: int = 6, n_tasks: int = 10, n_classes: int = 10
    ) -> None:
        super().__init__()
        self.stem = PatchStem(d_model)
        self.attns = nn.ModuleList([CoreAttentionBlock(d_model, n_heads, dropout=0.1) for _ in range(n_depths)])
        self.ffns = nn.ModuleList([CoreFFNBlock(d_model, d_ff, dropout=0.1) for _ in range(n_depths)])
        self.final_norm = nn.LayerNorm(d_model)
        self.heads = nn.ModuleList([nn.Linear(d_model, n_classes) for _ in range(n_tasks)])

    def forward_features(self, img: torch.Tensor) -> torch.Tensor:
        h = self.stem(img)
        for a, f in zip(self.attns, self.ffns):
            h = h + a(h)
            h = h + f(h)
        return self.final_norm(h)[:, 0]  # CLS token

    def forward(self, img: torch.Tensor, task_id: int = 0) -> torch.Tensor:
        return self.heads[task_id](self.forward_features(img))

    def total_active_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class _LoRALin(nn.Module):
    def __init__(self, in_f: int, out_f: int, r: int) -> None:
        super().__init__()
        self.A = nn.Parameter(torch.randn(in_f, r) / math.sqrt(in_f))
        self.B = nn.Parameter(torch.zeros(r, out_f))
        self.scale = 1.0 / max(1, r)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x @ self.A) @ self.B * self.scale


class LoRAFrozenViT(nn.Module):
    """Frozen Task-0 6L ViT + per-task LoRA inside QKV, Proj, FC1, FC2 across all 6 layers."""

    def __init__(
        self, d_model: int = 192, n_heads: int = 6, d_ff: int = 384, n_depths: int = 6, lora_r: int = 8, n_tasks: int = 10, n_classes: int = 10
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.d_ff = d_ff
        self.n_depths = n_depths
        self.lora_r = lora_r
        self.stem = PatchStem(d_model)
        self.attns = nn.ModuleList([CoreAttentionBlock(d_model, n_heads, dropout=0.1) for _ in range(n_depths)])
        self.ffns = nn.ModuleList([CoreFFNBlock(d_model, d_ff, dropout=0.1) for _ in range(n_depths)])
        self.final_norm = nn.LayerNorm(d_model)
        self.heads = nn.ModuleList([nn.Linear(d_model, n_classes) for _ in range(n_tasks)])
        self.task_loras = nn.ModuleDict()
        self.backbone_frozen = False

    def freeze_backbone(self) -> None:
        self.backbone_frozen = True
        for m in (self.stem, self.attns, self.ffns, self.final_norm):
            for p in m.parameters():
                p.requires_grad_(False)

    def add_task_lora(self, task_id: int) -> None:
        key = str(task_id)
        if key in self.task_loras:
            return
        dev = next(self.parameters()).device
        layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "qkv": _LoRALin(self.d_model, 3 * self.d_model, self.lora_r),
                        "proj": _LoRALin(self.d_model, self.d_model, self.lora_r),
                        "fc1": _LoRALin(self.d_model, self.d_ff, self.lora_r),
                        "fc2": _LoRALin(self.d_ff, self.d_model, self.lora_r),
                    }
                )
                for _ in range(self.n_depths)
            ]
        ).to(dev)
        self.task_loras[key] = layers

    def parameters_for_task(self, task_id: int) -> List[nn.Parameter]:
        if not self.backbone_frozen:
            return [p for p in self.parameters() if p.requires_grad]
        return list(self.task_loras[str(task_id)].parameters()) + list(self.heads[task_id].parameters())

    def total_active_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, img: torch.Tensor, task_id: int = 0) -> torch.Tensor:
        h = self.stem(img)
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
            ao = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
            ao = ao.transpose(1, 2).contiguous().view(b, t, d)
            out = attn.proj(ao)
            if loras is not None:
                out = out + loras[l]["proj"](ao)
            h = h + out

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
        return self.heads[task_id](self.final_norm(h)[:, 0])


class ScalableCSTViT(nn.Module):
    """Atomic Cross-Depth ScalableCST Vision Transformer for Split-CIFAR-100."""

    def __init__(
        self,
        d_model: int = 192,
        d_head: int = 32,
        d_slice: int = 64,
        n_depths: int = 6,
        k_attn: int = 96,
        k_ffn: int = 96,
        pipe_mode: str = "fused_edge",
        pipe_rank: int = 4,
        top_k: int = 6,
        n_tasks: int = 10,
        n_classes: int = 10,
    ) -> None:
        super().__init__()
        self.stem = PatchStem(d_model)
        self.backbone = ScalableCSTBackbone(
            d_model=d_model, d_head=d_head, d_slice=d_slice, n_depths=n_depths,
            k_attn=k_attn, k_ffn=k_ffn, pipe_mode=pipe_mode, pipe_rank=pipe_rank,
            sparse_mode="all_open", top_k=top_k,
        )
        self.heads = nn.ModuleList([nn.Linear(d_model, n_classes) for _ in range(n_tasks)])
        self.n_tasks = n_tasks
        self.n_classes = n_classes

    def freeze_stem(self) -> None:
        for p in self.stem.parameters():
            p.requires_grad_(False)

    def forward(self, img: torch.Tensor, task_id: int = 0) -> torch.Tensor:
        h = self.stem(img)
        feats = self.backbone(h, task_id=task_id)[:, 0]
        return self.heads[task_id](feats)

    def capture_residual_energies(self, img: torch.Tensor, y: torch.Tensor, task_id: int) -> None:
        bb = self.backbone
        bb.residual_energy = {"attn": [0.0] * bb.n_depths, "ffn": [0.0] * bb.n_depths}
        bb._capture_residuals = True
        self.train()
        self.zero_grad(set_to_none=True)
        F.cross_entropy(self(img, task_id=task_id), y).backward()
        bb._capture_residuals = False
        self.zero_grad(set_to_none=True)

    def total_active_params(self) -> int:
        stem_p = sum(p.numel() for p in self.stem.parameters())
        heads_p = sum(p.numel() for p in self.heads.parameters())
        return stem_p + heads_p + self.backbone.total_active_params()


@torch.no_grad()
def eval_til(model: nn.Module, split: FastGPUTaskSplit, device: torch.device, task_id: int) -> float:
    model.eval()
    correct = total = 0
    for xb, yb in split.iter_batches(batch_size=256, shuffle=False):
        pred = model(xb, task_id=task_id).argmax(dim=-1)
        correct += int((pred == yb).sum().item())
        total += yb.numel()
    return correct / max(1, total)


@torch.no_grad()
def eval_cil_task_agnostic(
    models_or_model,
    test_splits: Dict[int, FastGPUTaskSplit],
    device: torch.device,
    n_tasks: int = 10,
    is_independent: bool = False,
) -> Tuple[float, float]:
    """Task-agnostic (NO task_id at test time!) 100-way CIL evaluation via Max-Logit VIP Routing."""
    if is_independent:
        for m in models_or_model.values():
            m.eval()
    else:
        models_or_model.eval()

    correct_cls = 0
    correct_route = 0
    total = 0

    for true_tid in range(n_tasks):
        for xb, yb_local in test_splits[true_tid].iter_batches(batch_size=256, shuffle=False):
            b = xb.shape[0]
            all_logits = []
            for t in range(n_tasks):
                m = models_or_model[t] if is_independent else models_or_model
                all_logits.append(m(xb, task_id=t))  # [B, 10]
            stacked = torch.stack(all_logits, dim=1)  # [B, T, 10]
            max_per_t, pred_local_per_t = stacked.max(dim=-1)  # [B, T]
            pred_t = max_per_t.argmax(dim=-1)  # [B]
            pred_local = pred_local_per_t[torch.arange(b, device=device), pred_t]
            correct_route += int((pred_t == true_tid).sum().item())
            correct_cls += int(((pred_t == true_tid) & (pred_local == yb_local)).sum().item())
            total += b

    return correct_cls / max(1, total), correct_route / max(1, total)


def run_vit_baseline(
    name: str,
    splits: Dict,
    device: torch.device,
    seed: int,
    epochs_per_task: int = 45,
    batch_size: int = 256,
) -> Dict:
    _set_seed(seed)
    t0 = time.time()
    n_tasks = len(splits)
    test_splits = {t: splits[t][1] for t in range(n_tasks)}

    ewc = None
    indep_models: Dict[int, nn.Module] = {}
    if name == "Standard-ViT-Seq":
        model: Optional[nn.Module] = StandardViT(n_tasks=n_tasks).to(device)
    elif name == "EWC-ViT":
        model = StandardViT(n_tasks=n_tasks).to(device)
        ewc = OnlineEWC(model, ewc_lambda=500.0, gamma=0.9)
    elif name == "LoRA-Frozen-ViT-r8":
        model = LoRAFrozenViT(lora_r=8, n_tasks=n_tasks).to(device)
    elif name == "Independent-10x-ViT":
        model = None
    else:
        raise ValueError(name)

    acc_mat = np.zeros((n_tasks, n_tasks))
    peak = {}

    for tid in range(n_tasks):
        tr_sp, _ = splits[tid]

        if name == "Independent-10x-ViT":
            model = StandardViT(n_tasks=n_tasks).to(device)
            indep_models[tid] = model
        assert model is not None

        if isinstance(model, LoRAFrozenViT) and tid > 0:
            model.add_task_lora(tid)

        if isinstance(model, LoRAFrozenViT):
            params = model.parameters_for_task(tid)
            lr = 3e-3 if tid > 0 else 1.5e-3
        else:
            params = [p for p in model.parameters() if p.requires_grad]
            lr = 1.5e-3

        opt = torch.optim.AdamW(params, lr=lr, weight_decay=5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_per_task)

        for ep in range(epochs_per_task):
            model.train()
            for xb, yb in tr_sp.iter_batches(batch_size=batch_size, shuffle=True):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    loss = F.cross_entropy(model(xb, task_id=tid), yb, label_smoothing=0.05)
                    if ewc is not None and tid > 0:
                        loss = loss + ewc.penalty()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
            sched.step()

        if isinstance(model, LoRAFrozenViT) and tid == 0:
            model.freeze_backbone()
        if ewc is not None:
            ewc.consolidate(tr_sp.iter_batches(batch_size=batch_size, shuffle=True), device, task_id=tid, max_batches=16)

        for j in range(tid + 1):
            ev_m = indep_models[j] if name == "Independent-10x-ViT" else model
            acc_mat[tid, j] = eval_til(ev_m, test_splits[j], device, j)
        peak[tid] = float(acc_mat[tid, tid])

    final = acc_mat[-1]
    forg = float(np.mean([max(0.0, peak[j] - final[j]) for j in range(n_tasks - 1)]))
    cil_acc, route_acc = eval_cil_task_agnostic(
        indep_models if name == "Independent-10x-ViT" else model,
        test_splits, device, n_tasks=n_tasks, is_independent=(name == "Independent-10x-ViT"),
    )
    tot_p = sum(m.total_active_params() for m in indep_models.values()) if name == "Independent-10x-ViT" else model.total_active_params()
    return {
        "name": name,
        "seed": seed,
        "til_avg_acc": round(float(final.mean()), 4),
        "til_per_task": [round(float(x), 4) for x in final],
        "forgetting": round(forg, 4),
        "cil_100way_acc": round(cil_acc, 4),
        "task_route_acc": round(route_acc, 4),
        "params": int(tot_p),
        "runtime": round(time.time() - t0, 1),
    }


def run_cst_vit(
    name: str,
    splits: Dict,
    device: torch.device,
    seed: int,
    n_init_heads: int = 24,
    n_init_slices: int = 24,
    pipe_mode: str = "fused_edge",
    pipe_rank: int = 4,
    top_k: int = 6,
    max_prov_per_task: int = 4,
    epochs_per_task: int = 45,
    polish_epochs: int = 8,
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
    total_provs = 0
    curve = []

    for tid in range(n_tasks):
        tr_sp, _ = splits[tid]
        bb.init_task_topology(tid, n_init_heads=n_init_heads, n_init_slices=n_init_slices)
        topo = bb.get_topology(tid)

        def _make_opt(lr_scale: float = 1.0):
            tp, cp = bb.parameters_for_task(tid)
            head_p = list(model.heads[tid].parameters())
            stem_p = [p for p in model.stem.parameters() if p.requires_grad]
            groups = [
                {"params": tp + head_p, "lr": (3e-3 if tid > 0 else 1.5e-3) * lr_scale, "weight_decay": 2e-2},
            ]
            if cp or stem_p:
                groups.append({"params": cp + stem_p, "lr": 1.5e-3 * lr_scale, "weight_decay": 5e-2})
            return torch.optim.AdamW(groups)

        opt = _make_opt()
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_per_task)
        tr_loss_hist: List[float] = []
        provs_this = 0
        provs_a = 0
        provs_f = 0
        next_prov_ep = 14 if tid > 0 else 999

        for ep in range(1, epochs_per_task + 1):
            model.train()
            ep_loss = 0.0
            n_b = 0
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
                ep_loss += float(loss.detach().item())
                n_b += 1
            sched.step()
            mean_loss = ep_loss / max(1, n_b)
            tr_loss_hist.append(mean_loss)

            if tid > 0 and ep == next_prov_ep and provs_this < max_prov_per_task:
                prev_loss = tr_loss_hist[max(0, len(tr_loss_hist) - 8)]
                rel_improv = (prev_loss - mean_loss) / (prev_loss + 1e-8)
                if mean_loss > 0.75 and rel_improv < 0.12:
                    xb0, yb0 = next(tr_sp.iter_batches(batch_size=batch_size, shuffle=True))
                    model.capture_residual_energies(xb0, yb0, task_id=tid)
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
                        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(5, epochs_per_task - ep))
                        next_prov_ep = ep + 8
                else:
                    next_prov_ep = ep + 8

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
        acc_now = round(eval_til(model, test_splits[tid], device, tid), 4)
        peak_til.append(acc_now)
        curve.append(
            {
                "m": tid + 1,
                "til_acc": acc_now,
                "provs": provs_this,
                "heads": cc["attn_heads"],
                "slices": cc["ffn_slices"],
                "params": int(model.total_active_params()),
            }
        )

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
        "core_params": int(bb.core_param_count()),
        "topo_params": int(bb.topo_param_count()),
        "core_counts": bb.core_counts(),
        "provisions": total_provs,
        "curve": curve,
        "runtime": round(time.time() - t0, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--out", type=str, default="results/vit_cifar100_3seeds.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = load_split_cifar100("data", n_tasks=10, device=device)
    print(f"Running Real-World Split-CIFAR-100 Continual ViT on {device} | seeds={args.seeds} | epochs/task={args.epochs}")

    all_res: List[Dict] = []
    by_name: Dict[str, List[Dict]] = defaultdict(list)

    for seed in args.seeds:
        print(f"\n>>> Seed {seed} <<<", flush=True)
        for bname in ("Standard-ViT-Seq", "EWC-ViT", "LoRA-Frozen-ViT-r8", "Independent-10x-ViT"):
            r = run_vit_baseline(bname, splits, device, seed=seed, epochs_per_task=args.epochs)
            all_res.append(r)
            by_name[bname].append(r)
            print(
                f"  [s{seed}] {bname:22s} | TIL={100*r['til_avg_acc']:5.2f}% | forget={100*r['forgetting']:5.2f}% "
                f"| CIL(100w)={100*r['cil_100way_acc']:5.2f}% (route={100*r['task_route_acc']:5.2f}%) "
                f"| params={r['params']:10,d} | t={r['runtime']}s",
                flush=True,
            )

        for cname, pmode, prank, maxp in (
            ("CST-ViT-Fused-r4", "fused_edge", 4, 2),
            ("CST-ViT-Shared-r8", "shared_depth", 8, 2),
        ):
            r = run_cst_vit(
                cname, splits, device, seed=seed, n_init_heads=18, n_init_slices=18,
                pipe_mode=pmode, pipe_rank=prank, top_k=6, max_prov_per_task=maxp,
                epochs_per_task=args.epochs,
            )
            all_res.append(r)
            by_name[cname].append(r)
            cc = r["core_counts"]
            print(
                f"  [s{seed}] {cname:22s} | TIL={100*r['til_avg_acc']:5.2f}% | forget={100*r['forgetting']:5.2f}% "
                f"| CIL(100w)={100*r['cil_100way_acc']:5.2f}% (route={100*r['task_route_acc']:5.2f}%) "
                f"| params={r['params']:10,d} (H/S={cc['attn_heads']}/{cc['ffn_slices']}) | t={r['runtime']}s",
                flush=True,
            )

    print("\n" + "=" * 124)
    print("REAL-WORLD SPLIT-CIFAR-100 CONTINUAL ViT SUMMARY (10 TASKS x 10 CLASSES, FROM SCRATCH, ZERO REPLAY, 3 SEEDS)")
    print("=" * 124)
    for name, runs in by_name.items():
        til = [r["til_avg_acc"] for r in runs]
        forg = [r["forgetting"] for r in runs]
        cil = [r["cil_100way_acc"] for r in runs]
        rt = [r["task_route_acc"] for r in runs]
        ps = [r["params"] for r in runs]
        extra = ""
        if "core_counts" in runs[0]:
            h = np.mean([r["core_counts"]["attn_heads"] for r in runs])
            s = np.mean([r["core_counts"]["ffn_slices"] for r in runs])
            extra = f" | H/S={h:.1f}/{s:.1f}"
        print(
            f"{name:22s} | TIL={100*np.mean(til):5.2f}% ± {100*np.std(til):4.2f}% | "
            f"Forget={100*np.mean(forg):5.2f}% | CIL={100*np.mean(cil):5.2f}% ± {100*np.std(cil):4.2f}% "
            f"(Route={100*np.mean(rt):5.2f}%) | Params={int(np.mean(ps)):10,d}{extra}"
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_res, indent=2))
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
