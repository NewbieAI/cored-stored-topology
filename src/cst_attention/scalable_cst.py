"""Scalable O(L * k) Constant-Compute Atomic Cored Stored Topology (ScalableCST).

Eliminates the three primary scaling walls of dense AllOpen CST:
  1. Compute Wall O(L * K) -> O(L * k):
       Every depth executes only k active atomic Attention heads and k atomic FFN slices
       (e.g., k=4 matching standard Transformer width), regardless of total Core pool size K.
       Supports:
         - "st_topk": strict O(L * k) compute from step 1 via noisy Top-k selection.
         - "warmup_topk": fast shared-bus warmup (few epochs) -> lock strict Top-k edges.
         - "all_open": dense reference upper bound.
  2. Memory/VRAM Wall ([B, M, T, d] materialization):
       Eliminates per-head activation copies completely via two zero-materialization P_in modes:
         - "shared_depth": one shared low-rank calling-convention map P_in[l] per depth
                           (O(L * d * r) params/task — ~0.2% of backbone at GPT-2 scale!).
         - "fused_edge":   exact algebraic post-LN per-edge input calling-convention fusion:
                           (h + (h V_m) U_m^T) W_m = h W_m + (h V_m) (U_m^T W_m),
                           never materializing [B, M, T, d].
  3. Domain-Agnostic Backbone:
       Operates on any [B, T, d] token stream — shared identically by algorithmic sequence
       benchmarks (Suites D/E) and Vision Transformers (Split-CIFAR-100 ViT).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .core_blocks import make_orthonormal_io


class ScalableAtomicAttnPool(nn.Module):
    """Pool of K single-head attention primitives with zero-materialization batched execution."""

    def __init__(self, k_max: int, d_model: int, d_head: int = 32) -> None:
        super().__init__()
        self.k_max = k_max
        self.d_model = d_model
        self.d_head = d_head

        # Weights stored as [K, d, 3*Dh] and [K, Dh, d]
        self.qkv_w = nn.Parameter(torch.empty(k_max, d_model, 3 * d_head))
        self.qkv_b = nn.Parameter(torch.zeros(k_max, 3 * d_head))
        self.proj_w = nn.Parameter(torch.empty(k_max, d_head, d_model))
        self.proj_b = nn.Parameter(torch.zeros(k_max, d_model))

        for k in range(k_max):
            nn.init.kaiming_uniform_(self.qkv_w[k].T, a=math.sqrt(5))
            nn.init.normal_(self.proj_w[k], std=0.02)

        self.register_buffer("trainable_mask", torch.zeros(k_max, dtype=torch.bool))
        self._frozen_snap: Dict[str, torch.Tensor] = {}

    def params_per_unit(self) -> int:
        return self.d_model * 3 * self.d_head + 3 * self.d_head + self.d_head * self.d_model + self.d_model

    def snapshot_frozen(self) -> None:
        self._frozen_snap = {n: p.detach().clone() for n, p in self.named_parameters()}

    @torch.no_grad()
    def restore_frozen(self) -> None:
        if not self._frozen_snap:
            return
        frozen = ~self.trainable_mask
        if not bool(frozen.any().item()):
            return
        for n, p in self.named_parameters():
            p[frozen] = self._frozen_snap[n][frozen]

    def zero_frozen_grads(self) -> None:
        m = self.trainable_mask
        if self.qkv_w.grad is not None:
            self.qkv_w.grad.mul_(m[:, None, None])
            self.qkv_b.grad.mul_(m[:, None])
        if self.proj_w.grad is not None:
            self.proj_w.grad.mul_(m[:, None, None])
            self.proj_b.grad.mul_(m[:, None])

    def forward_fused(
        self,
        h_norm: torch.Tensor,  # [B, T, d] (already LayerNormed!)
        idx: torch.Tensor,     # [M] active core indices
        gammas: torch.Tensor,  # [M] scalar edge conductances
        edge_v: Optional[torch.Tensor] = None,  # [M, d, r] optional fused post-LN P_in
        edge_u: Optional[torch.Tensor] = None,  # [M, d, r]
    ) -> torch.Tensor:
        """Compute sum_m gamma_m * Attn_m(P_in_m(h_norm)) WITHOUT materializing [B, M, T, d]."""
        b, t, d = h_norm.shape
        m = idx.numel()
        w_qkv = self.qkv_w[idx]  # [M, d, 3*Dh]
        b_qkv = self.qkv_b[idx]  # [M, 3*Dh]

        # 1. Base projection via ONE flat matmul: [B*T, d] @ [d, M*3*Dh] -> [B, T, M, 3*Dh]
        h_flat = h_norm.reshape(b * t, d)
        w_flat = w_qkv.permute(1, 0, 2).reshape(d, m * 3 * self.d_head)
        qkv = (h_flat @ w_flat).view(b, t, m, 3 * self.d_head).permute(0, 2, 1, 3)  # [B, M, T, 3*Dh]
        qkv = qkv + b_qkv.view(1, m, 1, 3 * self.d_head)

        # 2. Optional fused per-edge P_in: (h @ V_m) @ (U_m^T @ W_qkv_m)
        if edge_v is not None and edge_u is not None:
            r = edge_v.shape[2]
            v_flat = edge_v.permute(1, 0, 2).reshape(d, m * r)
            # proj: [M, B*T, r]
            proj = (h_flat @ v_flat).view(b * t, m, r).permute(1, 0, 2)
            # fused_uw: [M, r, 3*Dh] (weight-only matmul, independent of B*T!)
            fused_uw = torch.bmm(edge_u.transpose(1, 2), w_qkv)
            delta_qkv = torch.bmm(proj, fused_uw).view(m, b, t, 3 * self.d_head).permute(1, 0, 2, 3)
            qkv = qkv + delta_qkv

        # 3. Single fused FlashAttention across all M active heads simultaneously!
        q, k, v = qkv.chunk(3, dim=-1)  # each [B, M, T, Dh]
        attn_out = F.scaled_dot_product_attention(q, k, v)  # [B, M, T, Dh]

        # 4. Weighted output projection combined in ONE flat matmul: [B*T, M*Dh] @ [M*Dh, d]
        w_proj = self.proj_w[idx] * gammas.view(m, 1, 1)  # [M, Dh, d]
        b_proj = (self.proj_b[idx] * gammas.view(m, 1)).sum(dim=0)  # [d]
        out_flat = attn_out.permute(0, 2, 1, 3).reshape(b * t, m * self.d_head)
        out = (out_flat @ w_proj.reshape(m * self.d_head, d)).view(b, t, d) + b_proj
        return out


class ScalableAtomicFFNPool(nn.Module):
    """Pool of K small FFN slices with zero-materialization fused P_in execution."""

    def __init__(self, k_max: int, d_model: int, d_slice: int = 64) -> None:
        super().__init__()
        self.k_max = k_max
        self.d_model = d_model
        self.d_slice = d_slice

        self.fc1_w = nn.Parameter(torch.empty(k_max, d_model, d_slice))
        self.fc1_b = nn.Parameter(torch.zeros(k_max, d_slice))
        self.fc2_w = nn.Parameter(torch.empty(k_max, d_slice, d_model))
        self.fc2_b = nn.Parameter(torch.zeros(k_max, d_model))

        for k in range(k_max):
            nn.init.kaiming_uniform_(self.fc1_w[k].T, a=math.sqrt(5))
            nn.init.normal_(self.fc2_w[k], std=0.02)

        self.register_buffer("trainable_mask", torch.zeros(k_max, dtype=torch.bool))
        self._frozen_snap: Dict[str, torch.Tensor] = {}

    def params_per_unit(self) -> int:
        return self.d_model * self.d_slice + self.d_slice + self.d_slice * self.d_model + self.d_model

    def snapshot_frozen(self) -> None:
        self._frozen_snap = {n: p.detach().clone() for n, p in self.named_parameters()}

    @torch.no_grad()
    def restore_frozen(self) -> None:
        if not self._frozen_snap:
            return
        frozen = ~self.trainable_mask
        if not bool(frozen.any().item()):
            return
        for n, p in self.named_parameters():
            p[frozen] = self._frozen_snap[n][frozen]

    def zero_frozen_grads(self) -> None:
        m = self.trainable_mask
        if self.fc1_w.grad is not None:
            self.fc1_w.grad.mul_(m[:, None, None])
            self.fc1_b.grad.mul_(m[:, None])
        if self.fc2_w.grad is not None:
            self.fc2_w.grad.mul_(m[:, None, None])
            self.fc2_b.grad.mul_(m[:, None])

    def forward_fused(
        self,
        h_norm: torch.Tensor,
        idx: torch.Tensor,
        gammas: torch.Tensor,
        edge_v: Optional[torch.Tensor] = None,
        edge_u: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute sum_m gamma_m * FFN_m(P_in_m(h_norm)) WITHOUT materializing [B, M, T, d]."""
        b, t, d = h_norm.shape
        m = idx.numel()
        w1 = self.fc1_w[idx]  # [M, d, Ds]
        b1 = self.fc1_b[idx]  # [M, Ds]

        h_flat = h_norm.reshape(b * t, d)
        mid = (h_flat @ w1.permute(1, 0, 2).reshape(d, m * self.d_slice)).view(b * t, m, self.d_slice)
        mid = mid + b1.unsqueeze(0)

        if edge_v is not None and edge_u is not None:
            r = edge_v.shape[2]
            v_flat = edge_v.permute(1, 0, 2).reshape(d, m * r)
            proj = (h_flat @ v_flat).view(b * t, m, r).permute(1, 0, 2)  # [M, B*T, r]
            fused_uw = torch.bmm(edge_u.transpose(1, 2), w1)             # [M, r, Ds]
            delta_mid = torch.bmm(proj, fused_uw).permute(1, 0, 2)       # [B*T, M, Ds]
            mid = mid + delta_mid

        mid = F.gelu(mid)
        w2 = self.fc2_w[idx] * gammas.view(m, 1, 1)  # [M, Ds, d]
        b2 = (self.fc2_b[idx] * gammas.view(m, 1)).sum(dim=0)
        out = (mid.reshape(b * t, m * self.d_slice) @ w2.reshape(m * self.d_slice, d)).view(b, t, d) + b2
        return out


class ScalableTaskTopology(nn.Module):
    """Lightweight stored topology for one task with O(L * k) sparse Top-k execution."""

    def __init__(
        self,
        n_depths: int,
        k_attn: int,
        k_ffn: int,
        d_model: int,
        pipe_mode: str = "shared_depth",  # "none", "shared_depth", "fused_edge"
        pipe_rank: int = 8,
        top_k: int = 4,
    ) -> None:
        super().__init__()
        self.n_depths = n_depths
        self.k_attn = k_attn
        self.k_ffn = k_ffn
        self.d_model = d_model
        self.pipe_mode = pipe_mode
        self.pipe_rank = pipe_rank if pipe_mode != "none" else 0
        self.top_k = top_k
        self.sparse_locked: bool = False  # True once Top-k sparse edges are locked in

        # Per-depth shared Pre-LN (tiny: 2*d per depth)
        self.attn_lns = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_depths)])
        self.ffn_lns = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_depths)])

        # Continuous edge conductance gammas & routing scores
        self.attn_gamma = nn.Parameter(torch.zeros(n_depths, k_attn))
        self.ffn_gamma = nn.Parameter(torch.zeros(n_depths, k_ffn))
        # Router logits for O(L*k) step-1 sparse Top-k mode ("st_topk")
        self.attn_logits = nn.Parameter(torch.zeros(n_depths, k_attn))
        self.ffn_logits = nn.Parameter(torch.zeros(n_depths, k_ffn))

        self.register_buffer("attn_mask", torch.zeros(n_depths, k_attn, dtype=torch.bool))
        self.register_buffer("ffn_mask", torch.zeros(n_depths, k_ffn, dtype=torch.bool))
        # Newly provisioned units for this task (always included alongside Top-k consolidated units!)
        self.register_buffer("attn_pinned", torch.zeros(n_depths, k_attn, dtype=torch.bool))
        self.register_buffer("ffn_pinned", torch.zeros(n_depths, k_ffn, dtype=torch.bool))

        # Input calling-convention pipes
        if pipe_mode == "shared_depth" and self.pipe_rank > 0:
            self.attn_V = nn.Parameter(torch.randn(n_depths, d_model, self.pipe_rank) / math.sqrt(d_model))
            self.attn_U = nn.Parameter(torch.zeros(n_depths, d_model, self.pipe_rank))
            self.ffn_V = nn.Parameter(torch.randn(n_depths, d_model, self.pipe_rank) / math.sqrt(d_model))
            self.ffn_U = nn.Parameter(torch.zeros(n_depths, d_model, self.pipe_rank))
        elif pipe_mode == "fused_edge" and self.pipe_rank > 0:
            self.attn_V = nn.Parameter(torch.randn(n_depths, k_attn, d_model, self.pipe_rank) / math.sqrt(d_model))
            self.attn_U = nn.Parameter(torch.zeros(n_depths, k_attn, d_model, self.pipe_rank))
            self.ffn_V = nn.Parameter(torch.randn(n_depths, k_ffn, d_model, self.pipe_rank) / math.sqrt(d_model))
            self.ffn_U = nn.Parameter(torch.zeros(n_depths, k_ffn, d_model, self.pipe_rank))
        else:
            self.register_parameter("attn_V", None)
            self.register_parameter("attn_U", None)
            self.register_parameter("ffn_V", None)
            self.register_parameter("ffn_U", None)

    def _get(self, kind: str):
        if kind == "attn":
            return self.attn_gamma, self.attn_logits, self.attn_mask, self.attn_pinned, self.attn_V, self.attn_U
        return self.ffn_gamma, self.ffn_logits, self.ffn_mask, self.ffn_pinned, self.ffn_V, self.ffn_U

    @torch.no_grad()
    def enable_edge(self, kind: str, depth: int, core_idx: int, gamma_init: float = 0.5, pinned: bool = False) -> None:
        gamma, logits, mask, pin, _, _ = self._get(kind)
        mask[depth, core_idx] = True
        gamma[depth, core_idx] = float(gamma_init)
        logits[depth, core_idx] = 0.0
        if pinned:
            pin[depth, core_idx] = True

    @torch.no_grad()
    def lock_topk(self, k_keep: Optional[int] = None) -> Dict[str, int]:
        """Prune each depth strictly to the Top-k highest-|gamma| consolidated edges (+ any pinned units)."""
        k_lim = self.top_k if k_keep is None else k_keep
        kept = {"attn": 0, "ffn": 0}
        for kind in ("attn", "ffn"):
            gamma, _, mask, pin, _, _ = self._get(kind)
            for l in range(self.n_depths):
                cand = mask[l] & (~pin[l])
                cand_idx = torch.nonzero(cand, as_tuple=False).flatten()
                if cand_idx.numel() > k_lim:
                    scores = gamma[l, cand_idx].abs()
                    top_local = torch.topk(scores, k=k_lim).indices
                    keep_idx = cand_idx[top_local]
                    new_row = pin[l].clone()
                    new_row[keep_idx] = True
                    mask[l] = new_row
                    gamma[l, ~new_row] = 0.0
                kept[kind] += int(mask[l].sum().item())
        self.sparse_locked = True
        return kept

    def select_indices_and_gammas(
        self, kind: str, depth: int, sparse_mode: str, noise_std: float = 0.0
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        gamma, logits, mask, pin, _, _ = self._get(kind)
        open_idx = torch.nonzero(mask[depth], as_tuple=False).flatten()
        if open_idx.numel() == 0:
            return open_idx, gamma[depth, open_idx]

        # Strict O(L*k) selection in st_topk mode (or whenever sparse_locked is already True)
        if sparse_mode == "st_topk" and not self.sparse_locked:
            pin_idx = torch.nonzero(mask[depth] & pin[depth], as_tuple=False).flatten()
            cand_idx = torch.nonzero(mask[depth] & (~pin[depth]), as_tuple=False).flatten()
            if cand_idx.numel() > self.top_k:
                sc = logits[depth, cand_idx]
                if self.training and noise_std > 0.0:
                    sc = sc + noise_std * torch.randn_like(sc)
                top_vals, top_local = torch.topk(sc, k=self.top_k)
                sel_cand = cand_idx[top_local]
                # Straight-through soft weight so routing logits receive direct gradient!
                w_soft = torch.sigmoid(logits[depth, sel_cand])
                w_st = w_soft + (1.0 - w_soft).detach()
                g_cand = gamma[depth, sel_cand] * w_st
                if pin_idx.numel() > 0:
                    return torch.cat([sel_cand, pin_idx]), torch.cat([g_cand, gamma[depth, pin_idx]])
                return sel_cand, g_cand
        return open_idx, gamma[depth, open_idx]

    @torch.no_grad()
    def lock_from_logits(self, k_keep: Optional[int] = None) -> Dict[str, int]:
        """For st_topk mode: permanently lock the Top-k edges by combined |gamma| * sigmoid(logit)."""
        k_lim = self.top_k if k_keep is None else k_keep
        kept = {"attn": 0, "ffn": 0}
        for kind in ("attn", "ffn"):
            gamma, logits, mask, pin, _, _ = self._get(kind)
            for l in range(self.n_depths):
                cand = mask[l] & (~pin[l])
                cand_idx = torch.nonzero(cand, as_tuple=False).flatten()
                if cand_idx.numel() > k_lim:
                    scores = gamma[l, cand_idx].abs() * torch.sigmoid(logits[l, cand_idx])
                    top_local = torch.topk(scores, k=k_lim).indices
                    keep_idx = cand_idx[top_local]
                    new_row = pin[l].clone()
                    new_row[keep_idx] = True
                    mask[l] = new_row
                    gamma[l, ~new_row] = 0.0
                kept[kind] += int(mask[l].sum().item())
        self.sparse_locked = True
        return kept

    def active_param_count(self) -> int:
        # Per-depth LayerNorms
        total = sum(p.numel() for p in self.attn_lns.parameters()) + sum(p.numel() for p in self.ffn_lns.parameters())
        n_open_a = int(self.attn_mask.sum().item())
        n_open_f = int(self.ffn_mask.sum().item())
        total += n_open_a + n_open_f  # scalar gammas
        if self.pipe_mode == "shared_depth" and self.pipe_rank > 0:
            total += 2 * self.n_depths * 2 * self.d_model * self.pipe_rank
        elif self.pipe_mode == "fused_edge" and self.pipe_rank > 0:
            total += (n_open_a + n_open_f) * 2 * self.d_model * self.pipe_rank
        return total


class ScalableCSTBackbone(nn.Module):
    """Domain-agnostic O(L * k) Atomic Cored Stored Topology Transformer backbone."""

    def __init__(
        self,
        d_model: int = 128,
        d_head: int = 32,
        d_slice: int = 64,
        n_depths: int = 4,
        k_attn: int = 64,
        k_ffn: int = 64,
        pipe_mode: str = "shared_depth",  # "none", "shared_depth", "fused_edge"
        pipe_rank: int = 8,
        sparse_mode: str = "warmup_topk",  # "all_open", "warmup_topk", "st_topk"
        top_k: int = 4,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_head = d_head
        self.d_slice = d_slice
        self.n_depths = n_depths
        self.k_attn = k_attn
        self.k_ffn = k_ffn
        self.pipe_mode = pipe_mode
        self.pipe_rank = pipe_rank
        self.sparse_mode = sparse_mode
        self.top_k = top_k

        self.attn_pool = ScalableAtomicAttnPool(k_attn, d_model, d_head)
        self.ffn_pool = ScalableAtomicFFNPool(k_ffn, d_model, d_slice)
        self.attn_status: List[str] = ["dormant"] * k_attn
        self.ffn_status: List[str] = ["dormant"] * k_ffn

        self.topologies = nn.ModuleDict()
        self.final_norm = nn.LayerNorm(d_model)
        self._capture_residuals: bool = False
        self.residual_energy: Dict[str, List[float]] = {"attn": [0.0] * n_depths, "ffn": [0.0] * n_depths}
        self._st_noise_std: float = 0.0

    def get_status(self, kind: str) -> List[str]:
        return self.attn_status if kind == "attn" else self.ffn_status

    def get_topology(self, task_id: int) -> ScalableTaskTopology:
        return self.topologies[str(task_id)]

    def _sync_masks(self) -> None:
        dev = self.attn_pool.qkv_w.device
        self.attn_pool.trainable_mask.copy_(
            torch.tensor([s == "active" for s in self.attn_status], dtype=torch.bool, device=dev)
        )
        self.ffn_pool.trainable_mask.copy_(
            torch.tensor([s == "active" for s in self.ffn_status], dtype=torch.bool, device=dev)
        )

    def zero_frozen_core_grads(self) -> None:
        self.attn_pool.zero_frozen_grads()
        self.ffn_pool.zero_frozen_grads()

    def enforce_frozen_core(self) -> None:
        self.attn_pool.restore_frozen()
        self.ffn_pool.restore_frozen()

    def allocate_unit(self, kind: str) -> Optional[int]:
        st = self.get_status(kind)
        for idx, s in enumerate(st):
            if s == "dormant":
                st[idx] = "active"
                self._sync_masks()
                return idx
        return None

    def release_unit(self, kind: str, idx: int) -> None:
        st = self.get_status(kind)
        if st[idx] != "consolidated":
            st[idx] = "dormant"
            self._sync_masks()

    def init_task_topology(
        self, task_id: int, n_init_heads: int = 8, n_init_slices: int = 8
    ) -> ScalableTaskTopology:
        dev = self.attn_pool.qkv_w.device
        cons_a = [k for k, s in enumerate(self.attn_status) if s == "consolidated"]
        cons_f = [k for k, s in enumerate(self.ffn_status) if s == "consolidated"]

        # Task 0 uses native direct wiring (no pipes needed); Tasks > 0 use configured pipe_mode
        is_first = (not cons_a) and (not cons_f)
        topo = ScalableTaskTopology(
            self.n_depths,
            self.k_attn,
            self.k_ffn,
            self.d_model,
            pipe_mode=("none" if is_first else self.pipe_mode),
            pipe_rank=self.pipe_rank,
            top_k=self.top_k,
        ).to(dev)
        self.topologies[str(task_id)] = topo

        if is_first:
            a_slots = [x for x in (self.allocate_unit("attn") for _ in range(n_init_heads)) if x is not None]
            f_slots = [x for x in (self.allocate_unit("ffn") for _ in range(n_init_slices)) if x is not None]
            per_a = max(1, len(a_slots) // self.n_depths)
            per_f = max(1, len(f_slots) // self.n_depths)
            for l in range(self.n_depths):
                for j in range(per_a):
                    topo.enable_edge("attn", l, a_slots[(l * per_a + j) % len(a_slots)], gamma_init=1.0, pinned=True)
                for j in range(per_f):
                    topo.enable_edge("ffn", l, f_slots[(l * per_f + j) % len(f_slots)], gamma_init=1.0, pinned=True)
            topo.sparse_locked = True
        else:
            ga = 1.0 / max(1.0, math.sqrt(min(len(cons_a), self.top_k if self.sparse_mode == "st_topk" else len(cons_a))))
            gf = 1.0 / max(1.0, math.sqrt(min(len(cons_f), self.top_k if self.sparse_mode == "st_topk" else len(cons_f))))
            for l in range(self.n_depths):
                for k in cons_a:
                    topo.enable_edge("attn", l, k, gamma_init=ga, pinned=False)
                for k in cons_f:
                    topo.enable_edge("ffn", l, k, gamma_init=gf, pinned=False)
        return topo

    def provision_one_atomic_unit(self, task_id: int, kind: str) -> Optional[Tuple[int, int]]:
        energies = self.residual_energy[kind]
        best_depth = int(max(range(self.n_depths), key=lambda l: energies[l]))
        slot = self.allocate_unit(kind)
        if slot is None:
            return None
        topo = self.get_topology(task_id)
        topo.enable_edge(kind, best_depth, slot, gamma_init=0.8, pinned=True)
        return best_depth, slot

    @torch.no_grad()
    def consolidate_task(self, task_id: int) -> Dict[str, int]:
        topo = self.get_topology(task_id)
        if not topo.sparse_locked:
            if self.sparse_mode == "warmup_topk":
                topo.lock_topk()
            elif self.sparse_mode == "st_topk":
                topo.lock_from_logits()

        used = {"attn": set(), "ffn": set()}
        for t_mod in self.topologies.values():
            for kind in ("attn", "ffn"):
                m = t_mod.attn_mask if kind == "attn" else t_mod.ffn_mask
                for k in range(m.shape[1]):
                    if bool(m[:, k].any().item()):
                        used[kind].add(k)

        for kind in ("attn", "ffn"):
            st = self.get_status(kind)
            for idx in range(len(st)):
                if idx in used[kind]:
                    st[idx] = "consolidated"
                elif st[idx] == "active":
                    st[idx] = "dormant"

        if self.final_norm.weight.requires_grad:
            self.final_norm.weight.requires_grad_(False)
            self.final_norm.bias.requires_grad_(False)
        self._sync_masks()
        self.attn_pool.snapshot_frozen()
        self.ffn_pool.snapshot_frozen()
        return self.core_counts()

    def core_counts(self) -> Dict[str, int]:
        return {
            "attn_heads": sum(s != "dormant" for s in self.attn_status),
            "ffn_slices": sum(s != "dormant" for s in self.ffn_status),
        }

    def core_param_count(self) -> int:
        cc = self.core_counts()
        return (
            sum(p.numel() for p in self.final_norm.parameters())
            + cc["attn_heads"] * self.attn_pool.params_per_unit()
            + cc["ffn_slices"] * self.ffn_pool.params_per_unit()
        )

    def topo_param_count(self) -> int:
        return sum(t.active_param_count() for t in self.topologies.values())

    def total_active_params(self) -> int:
        return self.core_param_count() + self.topo_param_count()

    def parameters_for_task(self, task_id: int) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
        topo_p = list(self.get_topology(task_id).parameters())
        core_p: List[nn.Parameter] = []
        if self.final_norm.weight.requires_grad:
            core_p.extend(self.final_norm.parameters())
        if any(s == "active" for s in self.attn_status):
            core_p.extend(self.attn_pool.parameters())
        if any(s == "active" for s in self.ffn_status):
            core_p.extend(self.ffn_pool.parameters())
        return topo_p, core_p

    def forward(self, h: torch.Tensor, task_id: int = 0) -> torch.Tensor:
        if self._capture_residuals and not h.requires_grad:
            h = h.detach().requires_grad_(True)
        topo = self.get_topology(task_id)

        for l in range(self.n_depths):
            # --- Attention sub-step ---
            idx_a, g_a = topo.select_indices_and_gammas("attn", l, self.sparse_mode, self._st_noise_std)
            if idx_a.numel() > 0:
                hn_a = topo.attn_lns[l](h)
                if topo.pipe_mode == "shared_depth" and topo.attn_V is not None and topo.attn_U is not None:
                    hn_a = hn_a + (hn_a @ topo.attn_V[l]) @ topo.attn_U[l].T
                    ev_a = eu_a = None
                elif topo.pipe_mode == "fused_edge" and topo.attn_V is not None and topo.attn_U is not None:
                    ev_a = topo.attn_V[l, idx_a]
                    eu_a = topo.attn_U[l, idx_a]
                else:
                    ev_a = eu_a = None
                h_a = h + self.attn_pool.forward_fused(hn_a, idx_a, g_a, ev_a, eu_a)
            else:
                h_a = h

            if self._capture_residuals and h_a.requires_grad:
                def _hka(d_: int):
                    def _f(grad: torch.Tensor) -> None:
                        self.residual_energy["attn"][d_] += float(grad.detach().float().norm().item())
                    return _f
                h_a.register_hook(_hka(l))

            # --- FFN sub-step ---
            idx_f, g_f = topo.select_indices_and_gammas("ffn", l, self.sparse_mode, self._st_noise_std)
            if idx_f.numel() > 0:
                hn_f = topo.ffn_lns[l](h_a)
                if topo.pipe_mode == "shared_depth" and topo.ffn_V is not None and topo.ffn_U is not None:
                    hn_f = hn_f + (hn_f @ topo.ffn_V[l]) @ topo.ffn_U[l].T
                    ev_f = eu_f = None
                elif topo.pipe_mode == "fused_edge" and topo.ffn_V is not None and topo.ffn_U is not None:
                    ev_f = topo.ffn_V[l, idx_f]
                    eu_f = topo.ffn_U[l, idx_f]
                else:
                    ev_f = eu_f = None
                h = h_a + self.ffn_pool.forward_fused(hn_f, idx_f, g_f, ev_f, eu_f)
            else:
                h = h_a

            if self._capture_residuals and h.requires_grad:
                def _hkf(d_: int):
                    def _f(grad: torch.Tensor) -> None:
                        self.residual_energy["ffn"][d_] += float(grad.detach().float().norm().item())
                    return _f
                h.register_hook(_hkf(l))

        return self.final_norm(h)


class ScalableCSTSequenceModel(nn.Module):
    """Sequence-to-sequence wrapper around ScalableCSTBackbone (for Suites D & E)."""

    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        d_model: int = 128,
        d_head: int = 32,
        d_slice: int = 64,
        n_depths: int = 4,
        k_attn: int = 64,
        k_ffn: int = 64,
        pipe_mode: str = "shared_depth",
        pipe_rank: int = 8,
        sparse_mode: str = "warmup_topk",
        top_k: int = 4,
        io_seed: int = 42,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        tok_w, pos_w, head_w = make_orthonormal_io(vocab_size, seq_len, d_model, seed=io_seed)
        with torch.no_grad():
            self.tok_emb.weight.copy_(tok_w)
            self.pos_emb.weight.copy_(pos_w)
            self.lm_head.weight.copy_(head_w)
        self.tok_emb.weight.requires_grad_(False)
        self.pos_emb.weight.requires_grad_(False)
        self.lm_head.weight.requires_grad_(False)

        self.backbone = ScalableCSTBackbone(
            d_model=d_model, d_head=d_head, d_slice=d_slice, n_depths=n_depths,
            k_attn=k_attn, k_ffn=k_ffn, pipe_mode=pipe_mode, pipe_rank=pipe_rank,
            sparse_mode=sparse_mode, top_k=top_k,
        )

    def forward(self, x_ids: torch.Tensor, task_id: int = 0) -> torch.Tensor:
        pos = torch.arange(x_ids.shape[1], device=x_ids.device).unsqueeze(0)
        h = self.tok_emb(x_ids) + self.pos_emb(pos)
        return self.lm_head(self.backbone(h, task_id=task_id))

    def capture_residual_energies(self, x_batch: torch.Tensor, y_batch: torch.Tensor, task_id: int) -> None:
        bb = self.backbone
        bb.residual_energy = {"attn": [0.0] * bb.n_depths, "ffn": [0.0] * bb.n_depths}
        bb._capture_residuals = True
        self.train()
        self.zero_grad(set_to_none=True)
        logits = self(x_batch, task_id=task_id)
        F.cross_entropy(logits.reshape(-1, self.vocab_size), y_batch.reshape(-1)).backward()
        bb._capture_residuals = False
        self.zero_grad(set_to_none=True)
