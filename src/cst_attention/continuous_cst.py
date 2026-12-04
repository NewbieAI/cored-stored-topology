"""Vectorized Atomic-Core Continuous-Bandwidth Mutable Topology (CB-CST).

Batched GPU implementation (all active atomic heads and FFN slices at depth l run in
single batched tensor ops rather than Python loops over individual units):
  1. Atomic Excitatory Core:
       - Batched pool of K_A Single-Head Self-Attention units (d_head=32, ~16.6k params each).
       - Batched pool of K_F Small FFN Slices (d_slice=64, ~16.6k params each).
  2. Continuous-Bandwidth Stored Topology:
       - Per-edge conductance `gamma[l, k]` and input-only calling-convention pipe:
             x_in[k] = x + (x @ V_hat[l,k]) * s[l,k] @ U_hat[l,k].T
             out     = sum_k gamma[l,k] * core_k(x_in[k])
         with unit-norm columns ||u_j|| = ||v_j|| = 1 so `|s[l,k,j]|` is exact per-channel bandwidth.
       - Proximal L1 soft-thresholding after AdamW smoothly shrinks unneeded channels/edges to
         exact 0 while allowing zeroed channels/edges to re-open smoothly when gradients exceed lambda.
  3. Zero-forgetting consolidation via exact mask freezing (gradients masked per unit status).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .core_blocks import make_orthonormal_io


class BatchedAtomicAttnCore(nn.Module):
    """Pool of K independent Pre-LN single-head self-attention units executed in one batched GPU op."""

    def __init__(self, k_max: int, d_model: int, d_head: int = 32) -> None:
        super().__init__()
        self.k_max = k_max
        self.d_model = d_model
        self.d_head = d_head
        self.scale = 1.0 / math.sqrt(d_head)

        # Per-unit LayerNorm affine params [K, d]
        self.ln_w = nn.Parameter(torch.ones(k_max, d_model))
        self.ln_b = nn.Parameter(torch.zeros(k_max, d_model))
        # Per-unit QKV & output projections
        self.qkv_w = nn.Parameter(torch.empty(k_max, d_model, 3 * d_head))
        self.qkv_b = nn.Parameter(torch.zeros(k_max, 3 * d_head))
        self.proj_w = nn.Parameter(torch.empty(k_max, d_head, d_model))
        self.proj_b = nn.Parameter(torch.zeros(k_max, d_model))

        for k in range(k_max):
            nn.init.kaiming_uniform_(self.qkv_w[k].T, a=math.sqrt(5))
            nn.init.normal_(self.proj_w[k], std=0.02)

        self.register_buffer("trainable_mask", torch.zeros(k_max, dtype=torch.bool))
        self._frozen_snap: Dict[str, torch.Tensor] = {}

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

    def params_per_unit(self) -> int:
        return 2 * self.d_model + self.d_model * 3 * self.d_head + 3 * self.d_head + self.d_head * self.d_model + self.d_model

    def zero_frozen_grads(self) -> None:
        """Mask gradients for consolidated/dormant units so only `active` units update."""
        m = self.trainable_mask
        if self.ln_w.grad is not None:
            self.ln_w.grad.mul_(m[:, None])
            self.ln_b.grad.mul_(m[:, None])
        if self.qkv_w.grad is not None:
            self.qkv_w.grad.mul_(m[:, None, None])
            self.qkv_b.grad.mul_(m[:, None])
        if self.proj_w.grad is not None:
            self.proj_w.grad.mul_(m[:, None, None])
            self.proj_b.grad.mul_(m[:, None])

    def forward_subset(self, x_k: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        """Execute subset `idx` ([M]) on inputs `x_k` ([B, M, T, d]) -> [B, M, T, d] using fast bmm."""
        b, m, t, d = x_k.shape
        mean = x_k.mean(dim=-1, keepdim=True)
        var = x_k.var(dim=-1, unbiased=False, keepdim=True)
        h = (x_k - mean) * torch.rsqrt(var + 1e-5)
        h = h * self.ln_w[idx].view(1, m, 1, d) + self.ln_b[idx].view(1, m, 1, d)

        # Permute to [M, B*T, d] for fast cuBLAS bmm
        h_m = h.permute(1, 0, 2, 3).reshape(m, b * t, d)
        qkv = torch.bmm(h_m, self.qkv_w[idx]) + self.qkv_b[idx].unsqueeze(1)  # [M, B*T, 3*Dh]
        qkv = qkv.view(m, b, t, 3 * self.d_head).permute(1, 0, 2, 3)          # [B, M, T, 3*Dh]
        q, k, v = qkv.chunk(3, dim=-1)
        out = F.scaled_dot_product_attention(q, k, v)                         # [B, M, T, Dh]
        out_m = out.permute(1, 0, 2, 3).reshape(m, b * t, self.d_head)
        proj = torch.bmm(out_m, self.proj_w[idx]) + self.proj_b[idx].unsqueeze(1)  # [M, B*T, d]
        return proj.view(m, b, t, d).permute(1, 0, 2, 3)


class BatchedAtomicFFNCore(nn.Module):
    """Pool of K independent Pre-LN FFN slices executed in one batched GPU op."""

    def __init__(self, k_max: int, d_model: int, d_slice: int = 64) -> None:
        super().__init__()
        self.k_max = k_max
        self.d_model = d_model
        self.d_slice = d_slice

        self.ln_w = nn.Parameter(torch.ones(k_max, d_model))
        self.ln_b = nn.Parameter(torch.zeros(k_max, d_model))
        self.fc1_w = nn.Parameter(torch.empty(k_max, d_model, d_slice))
        self.fc1_b = nn.Parameter(torch.zeros(k_max, d_slice))
        self.fc2_w = nn.Parameter(torch.empty(k_max, d_slice, d_model))
        self.fc2_b = nn.Parameter(torch.zeros(k_max, d_model))

        for k in range(k_max):
            nn.init.kaiming_uniform_(self.fc1_w[k].T, a=math.sqrt(5))
            nn.init.normal_(self.fc2_w[k], std=0.02)

        self.register_buffer("trainable_mask", torch.zeros(k_max, dtype=torch.bool))
        self._frozen_snap: Dict[str, torch.Tensor] = {}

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

    def params_per_unit(self) -> int:
        return 2 * self.d_model + self.d_model * self.d_slice + self.d_slice + self.d_slice * self.d_model + self.d_model

    def zero_frozen_grads(self) -> None:
        m = self.trainable_mask
        if self.ln_w.grad is not None:
            self.ln_w.grad.mul_(m[:, None])
            self.ln_b.grad.mul_(m[:, None])
        if self.fc1_w.grad is not None:
            self.fc1_w.grad.mul_(m[:, None, None])
            self.fc1_b.grad.mul_(m[:, None])
        if self.fc2_w.grad is not None:
            self.fc2_w.grad.mul_(m[:, None, None])
            self.fc2_b.grad.mul_(m[:, None])

    def forward_subset(self, x_k: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        b, m, t, d = x_k.shape
        mean = x_k.mean(dim=-1, keepdim=True)
        var = x_k.var(dim=-1, unbiased=False, keepdim=True)
        h = (x_k - mean) * torch.rsqrt(var + 1e-5)
        h = h * self.ln_w[idx].view(1, m, 1, d) + self.ln_b[idx].view(1, m, 1, d)
        h_m = h.permute(1, 0, 2, 3).reshape(m, b * t, d)
        mid = F.gelu(torch.bmm(h_m, self.fc1_w[idx]) + self.fc1_b[idx].unsqueeze(1))
        out = torch.bmm(mid, self.fc2_w[idx]) + self.fc2_b[idx].unsqueeze(1)
        return out.view(m, b, t, d).permute(1, 0, 2, 3)


class ContinuousTopologyMatrix(nn.Module):
    """Vectorized continuous-bandwidth topology for one task over K atomic Core units."""

    def __init__(
        self,
        n_depths: int,
        k_attn: int,
        k_ffn: int,
        d_model: int,
        r_max: int = 12,
        use_pipes: bool = True,
    ) -> None:
        super().__init__()
        self.n_depths = n_depths
        self.k_attn = k_attn
        self.k_ffn = k_ffn
        self.d_model = d_model
        self.r_max = r_max if use_pipes else 0
        self.use_pipes = use_pipes and (r_max > 0)

        self.attn_gamma = nn.Parameter(torch.zeros(n_depths, k_attn))
        self.ffn_gamma = nn.Parameter(torch.zeros(n_depths, k_ffn))

        if self.use_pipes:
            self.attn_U = nn.Parameter(torch.randn(n_depths, k_attn, d_model, r_max) / math.sqrt(d_model))
            self.attn_V = nn.Parameter(torch.randn(n_depths, k_attn, d_model, r_max) / math.sqrt(d_model))
            self.attn_s = nn.Parameter(torch.zeros(n_depths, k_attn, r_max))
            self.ffn_U = nn.Parameter(torch.randn(n_depths, k_ffn, d_model, r_max) / math.sqrt(d_model))
            self.ffn_V = nn.Parameter(torch.randn(n_depths, k_ffn, d_model, r_max) / math.sqrt(d_model))
            self.ffn_s = nn.Parameter(torch.zeros(n_depths, k_ffn, r_max))
        else:
            self.register_parameter("attn_U", None)
            self.register_parameter("attn_V", None)
            self.register_parameter("attn_s", None)
            self.register_parameter("ffn_U", None)
            self.register_parameter("ffn_V", None)
            self.register_parameter("ffn_s", None)

        self.register_buffer("attn_mask", torch.zeros(n_depths, k_attn, dtype=torch.bool))
        self.register_buffer("ffn_mask", torch.zeros(n_depths, k_ffn, dtype=torch.bool))
        # Per-edge pipe mask (disabled for newly provisioned / Task-0 native edges when init_rank=0)
        self.register_buffer("attn_pipe_mask", torch.zeros(n_depths, k_attn, dtype=torch.bool))
        self.register_buffer("ffn_pipe_mask", torch.zeros(n_depths, k_ffn, dtype=torch.bool))

    def _get(self, kind: str):
        if kind == "attn":
            return self.attn_gamma, self.attn_U, self.attn_V, self.attn_s, self.attn_mask, self.attn_pipe_mask
        return self.ffn_gamma, self.ffn_U, self.ffn_V, self.ffn_s, self.ffn_mask, self.ffn_pipe_mask

    @torch.no_grad()
    def enable_edge(
        self,
        kind: str,
        depth: int,
        core_idx: int,
        gamma_init: float = 0.5,
        s_init: float = 0.08,
        init_rank: Optional[int] = None,
    ) -> None:
        gamma, _, _, s, mask, pmask = self._get(kind)
        mask[depth, core_idx] = True
        gamma[depth, core_idx] = float(gamma_init)
        if self.use_pipes and s is not None:
            s[depth, core_idx].zero_()
            r = self.r_max if init_rank is None else min(init_rank, self.r_max)
            if r > 0:
                pmask[depth, core_idx] = True
                if s_init > 0.0:
                    s[depth, core_idx, :r].fill_(float(s_init))
            else:
                pmask[depth, core_idx] = False

    @torch.no_grad()
    def disable_core(self, kind: str, core_idx: int) -> None:
        gamma, _, _, s, mask, pmask = self._get(kind)
        mask[:, core_idx] = False
        pmask[:, core_idx] = False
        gamma[:, core_idx].zero_()
        if self.use_pipes and s is not None:
            s[:, core_idx].zero_()

    @torch.no_grad()
    def proximal_shrink(self, thresh_edge: float, thresh_bw: float) -> None:
        """Exact proximal L1 soft-thresholding on `gamma` and `s`."""
        for kind in ("attn", "ffn"):
            gamma, _, _, s, mask, pmask = self._get(kind)
            if thresh_edge > 0.0:
                g_shrunk = torch.sign(gamma) * torch.clamp(gamma.abs() - thresh_edge, min=0.0)
                gamma.copy_(torch.where(mask, g_shrunk, torch.zeros_like(gamma)))
            if self.use_pipes and s is not None and thresh_bw > 0.0:
                active_p = mask & pmask
                s_shrunk = torch.sign(s) * torch.clamp(s.abs() - thresh_bw, min=0.0)
                s.copy_(torch.where(active_p.unsqueeze(-1), s_shrunk, torch.zeros_like(s)))

    @torch.no_grad()
    def finalize_exact_mask(self, eps_edge: float = 1e-4, eps_bw: float = 1e-4) -> Dict[str, int]:
        stats = {"open_edges": 0, "closed_edges": 0, "active_channels": 0, "zero_channels": 0}
        for kind in ("attn", "ffn"):
            gamma, _, _, s, mask, pmask = self._get(kind)
            dead_edges = mask & (gamma.abs() <= eps_edge)
            mask[dead_edges] = False
            pmask[~mask] = False
            gamma[~mask] = 0.0
            n_open = int(mask.sum().item())
            stats["open_edges"] += n_open
            stats["closed_edges"] += int(dead_edges.sum().item())
            if self.use_pipes and s is not None:
                s[~(mask & pmask)] = 0.0
                dead_ch = (mask & pmask).unsqueeze(-1) & (s.abs() <= eps_bw)
                s[dead_ch] = 0.0
                n_ch = int(((mask & pmask).unsqueeze(-1) & (s.abs() > eps_bw)).sum().item())
                stats["active_channels"] += n_ch
                stats["zero_channels"] += int((mask & pmask).sum().item()) * self.r_max - n_ch
        return stats

    def build_batched_inputs(
        self, kind: str, depth: int, x: torch.Tensor, idx: torch.Tensor
    ) -> torch.Tensor:
        """Apply batched input calling-convention pipes for subset `idx` ([M]) via fast bmm (no GPU sync)."""
        b, t, d = x.shape
        m = idx.numel()
        x_exp = x.unsqueeze(1).expand(-1, m, -1, -1)  # [B, M, T, d]
        if not self.use_pipes:
            return x_exp
        _, U, V, s, _, pmask = self._get(kind)
        pm = pmask[depth, idx]  # [M]
        sv = s[depth, idx] * pm.unsqueeze(-1).to(x.dtype)  # [M, r_max]
        u_hat = F.normalize(U[depth, idx], dim=1, eps=1e-8)  # [M, d, r]
        v_hat = F.normalize(V[depth, idx], dim=1, eps=1e-8)  # [M, d, r]
        # Fast matmul + bmm: [B*T, d] @ [d, M*r] -> [M, B*T, r]
        v_flat = v_hat.permute(1, 0, 2).reshape(d, m * self.r_max)
        proj = (x.reshape(b * t, d) @ v_flat).view(b * t, m, self.r_max).permute(1, 0, 2)
        proj = proj * sv.unsqueeze(1)
        delta = torch.bmm(proj, u_hat.transpose(1, 2)).view(m, b, t, d).permute(1, 0, 2, 3)
        return x_exp + delta

    def bandwidth_summary(self, eps_edge: float = 1e-4, eps_bw: float = 1e-4) -> Dict:
        ranks_per_edge: List[int] = []
        open_attn = 0
        open_ffn = 0
        for kind in ("attn", "ffn"):
            gamma, _, _, s, mask, pmask = self._get(kind)
            active_e = mask & (gamma.abs() > eps_edge)
            if kind == "attn":
                open_attn = int(active_e.sum().item())
            else:
                open_ffn = int(active_e.sum().item())
            for l in range(self.n_depths):
                for k in range(active_e.shape[1]):
                    if bool(active_e[l, k].item()):
                        if self.use_pipes and s is not None and bool(pmask[l, k].item()):
                            r_eff = int((s[l, k].abs() > eps_bw).sum().item())
                        else:
                            r_eff = 0
                        ranks_per_edge.append(r_eff)
        return {
            "open_attn_edges": open_attn,
            "open_ffn_edges": open_ffn,
            "mean_rank": round(float(sum(ranks_per_edge) / max(1, len(ranks_per_edge))), 2),
            "rank_hist": {r: ranks_per_edge.count(r) for r in sorted(set(ranks_per_edge))},
            "total_active_channels": int(sum(ranks_per_edge)),
        }

    def active_param_count(self, eps_edge: float = 1e-4, eps_bw: float = 1e-4) -> int:
        total = 0
        for kind in ("attn", "ffn"):
            gamma, _, _, s, mask, pmask = self._get(kind)
            active_e = mask & (gamma.abs() > eps_edge)
            total += int(active_e.sum().item())  # 1 gamma scalar per open edge
            if self.use_pipes and s is not None:
                n_ch = int(((active_e & pmask).unsqueeze(-1) & (s.abs() > eps_bw)).sum().item())
                total += n_ch * (2 * self.d_model + 1)
        return total


class ContinuousBandwidthCST(nn.Module):
    """Vectorized Atomic-Core Continuous-Bandwidth Stored Topology Transformer."""

    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        d_model: int = 128,
        d_head: int = 32,
        d_slice: int = 64,
        n_depths: int = 4,
        k_attn: int = 32,
        k_ffn: int = 32,
        r_max: int = 12,
        use_pipes: bool = True,
        fixed_io: bool = True,
        io_seed: int = 42,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.d_model = d_model
        self.d_head = d_head
        self.d_slice = d_slice
        self.n_depths = n_depths
        self.k_attn = k_attn
        self.k_ffn = k_ffn
        self.r_max = r_max if use_pipes else 0
        self.use_pipes = use_pipes and (r_max > 0)
        self.fixed_io = fixed_io

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.final_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        if fixed_io:
            tok_w, pos_w, head_w = make_orthonormal_io(vocab_size, seq_len, d_model, seed=io_seed)
            with torch.no_grad():
                self.tok_emb.weight.copy_(tok_w)
                self.pos_emb.weight.copy_(pos_w)
                self.lm_head.weight.copy_(head_w)
            self.tok_emb.weight.requires_grad_(False)
            self.pos_emb.weight.requires_grad_(False)
            self.lm_head.weight.requires_grad_(False)

        self.attn_core = BatchedAtomicAttnCore(k_attn, d_model, d_head)
        self.ffn_core = BatchedAtomicFFNCore(k_ffn, d_model, d_slice)
        self.attn_status: List[str] = ["dormant"] * k_attn
        self.ffn_status: List[str] = ["dormant"] * k_ffn

        self.topologies = nn.ModuleDict()
        self._capture_residuals: bool = False
        self.residual_energy: Dict[str, List[float]] = {"attn": [0.0] * n_depths, "ffn": [0.0] * n_depths}

    def get_status(self, kind: str) -> List[str]:
        return self.attn_status if kind == "attn" else self.ffn_status

    def get_topology(self, task_id: int) -> ContinuousTopologyMatrix:
        return self.topologies[str(task_id)]

    def _sync_trainable_masks(self) -> None:
        device = self.attn_core.ln_w.device
        self.attn_core.trainable_mask.copy_(
            torch.tensor([s == "active" for s in self.attn_status], dtype=torch.bool, device=device)
        )
        self.ffn_core.trainable_mask.copy_(
            torch.tensor([s == "active" for s in self.ffn_status], dtype=torch.bool, device=device)
        )

    def zero_frozen_core_grads(self) -> None:
        """Mask gradients for consolidated/dormant units before opt.step()."""
        self.attn_core.zero_frozen_grads()
        self.ffn_core.zero_frozen_grads()

    def enforce_frozen_core(self) -> None:
        """Bit-exact protection against AdamW weight-decay / momentum drift on consolidated units."""
        self.attn_core.restore_frozen()
        self.ffn_core.restore_frozen()

    def allocate_unit(self, kind: str) -> Optional[int]:
        status = self.get_status(kind)
        for idx, s in enumerate(status):
            if s == "dormant":
                status[idx] = "active"
                self._sync_trainable_masks()
                return idx
        return None

    def release_unit(self, kind: str, idx: int) -> None:
        status = self.get_status(kind)
        if status[idx] != "consolidated":
            status[idx] = "dormant"
            self._sync_trainable_masks()

    def init_task_topology(
        self,
        task_id: int,
        n_init_heads: int = 8,
        n_init_slices: int = 8,
        init_rank: Optional[int] = None,
        s_init: float = 0.08,
    ) -> ContinuousTopologyMatrix:
        device = self.attn_core.ln_w.device
        topo = ContinuousTopologyMatrix(
            self.n_depths,
            self.k_attn,
            self.k_ffn,
            self.d_model,
            r_max=self.r_max,
            use_pipes=self.use_pipes,
        ).to(device)
        self.topologies[str(task_id)] = topo

        cons_a = [k for k, s in enumerate(self.attn_status) if s == "consolidated"]
        cons_f = [k for k, s in enumerate(self.ffn_status) if s == "consolidated"]

        if not cons_a and not cons_f:
            a_slots = [x for x in (self.allocate_unit("attn") for _ in range(n_init_heads)) if x is not None]
            f_slots = [x for x in (self.allocate_unit("ffn") for _ in range(n_init_slices)) if x is not None]
            per_d_a = max(1, len(a_slots) // self.n_depths)
            per_d_f = max(1, len(f_slots) // self.n_depths)
            for l in range(self.n_depths):
                for j in range(per_d_a):
                    k = a_slots[(l * per_d_a + j) % len(a_slots)]
                    topo.enable_edge("attn", l, k, gamma_init=1.0, s_init=0.0, init_rank=0)
                for j in range(per_d_f):
                    k = f_slots[(l * per_d_f + j) % len(f_slots)]
                    topo.enable_edge("ffn", l, k, gamma_init=1.0, s_init=0.0, init_rank=0)
        else:
            g0_a = 1.0 / max(1.0, math.sqrt(len(cons_a)))
            g0_f = 1.0 / max(1.0, math.sqrt(len(cons_f)))
            for l in range(self.n_depths):
                for k in cons_a:
                    topo.enable_edge("attn", l, k, gamma_init=g0_a, s_init=s_init, init_rank=init_rank)
                for k in cons_f:
                    topo.enable_edge("ffn", l, k, gamma_init=g0_f, s_init=s_init, init_rank=init_rank)
        return topo

    def provision_one_atomic_unit(self, task_id: int, kind: str) -> Optional[Tuple[int, int]]:
        energies = self.residual_energy[kind]
        best_depth = int(max(range(self.n_depths), key=lambda l: energies[l]))
        slot = self.allocate_unit(kind)
        if slot is None:
            return None
        topo = self.get_topology(task_id)
        topo.enable_edge(kind, best_depth, slot, gamma_init=0.8, s_init=0.0, init_rank=0)
        return best_depth, slot

    @torch.no_grad()
    def consolidate_task(
        self,
        task_id: int,
        x_eval: Optional[torch.Tensor] = None,
        y_eval: Optional[torch.Tensor] = None,
        ablation_prune: bool = True,
        max_acc_drop: float = 0.005,
    ) -> Dict:
        topo = self.get_topology(task_id)
        strip_stats = topo.finalize_exact_mask()

        pruned_units: List[Tuple[str, int]] = []
        if ablation_prune and x_eval is not None and y_eval is not None:
            self.eval()
            base_acc = float((self(x_eval, task_id=task_id).argmax(-1) == y_eval).float().mean().item())
            for kind in ("attn", "ffn"):
                status = self.get_status(kind)
                _, _, _, _, mask, _ = topo._get(kind)
                for k in [idx for idx, s in enumerate(status) if s == "active"]:
                    open_d = torch.nonzero(mask[:, k], as_tuple=False).flatten().tolist()
                    if not open_d:
                        self.release_unit(kind, k)
                        continue
                    mask[:, k] = False
                    acc_abl = float((self(x_eval, task_id=task_id).argmax(-1) == y_eval).float().mean().item())
                    if base_acc - acc_abl <= max_acc_drop:
                        topo.disable_core(kind, k)
                        self.release_unit(kind, k)
                        pruned_units.append((kind, k))
                        base_acc = acc_abl
                    else:
                        for d in open_d:
                            mask[d, k] = True

        used = {"attn": set(), "ffn": set()}
        for t_mod in self.topologies.values():
            for kind in ("attn", "ffn"):
                g, _, _, _, m, _ = t_mod._get(kind)
                active_e = m & (g.abs() > 1e-4)
                for k in range(active_e.shape[1]):
                    if bool(active_e[:, k].any().item()):
                        used[kind].add(k)

        for kind in ("attn", "ffn"):
            status = self.get_status(kind)
            for idx in range(len(status)):
                if idx in used[kind]:
                    status[idx] = "consolidated"
                elif status[idx] == "active":
                    status[idx] = "dormant"

        if self.final_norm.weight.requires_grad:
            self.final_norm.weight.requires_grad_(False)
            self.final_norm.bias.requires_grad_(False)
        self._sync_trainable_masks()
        self.attn_core.snapshot_frozen()
        self.ffn_core.snapshot_frozen()
        return {"strip": strip_stats, "pruned_units": pruned_units}

    def core_counts(self) -> Dict[str, int]:
        return {
            "attn_heads": sum(s != "dormant" for s in self.attn_status),
            "ffn_slices": sum(s != "dormant" for s in self.ffn_status),
        }

    def total_active_params(self) -> int:
        cc = self.core_counts()
        total = sum(p.numel() for p in self.final_norm.parameters())
        total += cc["attn_heads"] * self.attn_core.params_per_unit()
        total += cc["ffn_slices"] * self.ffn_core.params_per_unit()
        for topo in self.topologies.values():
            total += topo.active_param_count()
        return total

    def parameters_for_task(self, task_id: int) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
        topo_p = list(self.get_topology(task_id).parameters())
        core_p: List[nn.Parameter] = []
        if self.final_norm.weight.requires_grad:
            core_p.extend(self.final_norm.parameters())
        if any(s == "active" for s in self.attn_status):
            core_p.extend(self.attn_core.parameters())
        if any(s == "active" for s in self.ffn_status):
            core_p.extend(self.ffn_core.parameters())
        return topo_p, core_p

    def capture_residual_energies(self, x_batch: torch.Tensor, y_batch: torch.Tensor, task_id: int) -> None:
        self.residual_energy = {"attn": [0.0] * self.n_depths, "ffn": [0.0] * self.n_depths}
        self._capture_residuals = True
        self.train()
        self.zero_grad(set_to_none=True)
        logits = self(x_batch, task_id=task_id)
        F.cross_entropy(logits.reshape(-1, self.vocab_size), y_batch.reshape(-1)).backward()
        self._capture_residuals = False
        self.zero_grad(set_to_none=True)

    def forward(self, x_ids: torch.Tensor, task_id: int = 0) -> torch.Tensor:
        b, t = x_ids.shape
        pos = torch.arange(t, device=x_ids.device).unsqueeze(0)
        h = self.tok_emb(x_ids) + self.pos_emb(pos)
        if self._capture_residuals and not h.requires_grad:
            h = h.detach().requires_grad_(True)

        topo = self.get_topology(task_id)
        for l in range(self.n_depths):
            # Batched Attention sub-step
            idx_a = torch.nonzero(topo.attn_mask[l], as_tuple=False).flatten()
            if idx_a.numel() > 0:
                x_in_a = topo.build_batched_inputs("attn", l, h, idx_a)  # [B, M, T, d]
                y_a = self.attn_core.forward_subset(x_in_a, idx_a)       # [B, M, T, d]
                g_a = topo.attn_gamma[l, idx_a].view(1, -1, 1, 1)
                h_a = h + (g_a * y_a).sum(dim=1)
            else:
                h_a = h
            if self._capture_residuals and h_a.requires_grad:
                def _hk_a(depth_: int):
                    def _f(grad: torch.Tensor) -> None:
                        self.residual_energy["attn"][depth_] += float(grad.detach().float().norm().item())
                    return _f
                h_a.register_hook(_hk_a(l))

            # Batched FFN sub-step
            idx_f = torch.nonzero(topo.ffn_mask[l], as_tuple=False).flatten()
            if idx_f.numel() > 0:
                x_in_f = topo.build_batched_inputs("ffn", l, h_a, idx_f)  # [B, M, T, d]
                y_f = self.ffn_core.forward_subset(x_in_f, idx_f)         # [B, M, T, d]
                g_f = topo.ffn_gamma[l, idx_f].view(1, -1, 1, 1)
                h = h_a + (g_f * y_f).sum(dim=1)
            else:
                h = h_a
            if self._capture_residuals and h.requires_grad:
                def _hk_f(depth_: int):
                    def _f(grad: torch.Tensor) -> None:
                        self.residual_energy["ffn"][depth_] += float(grad.detach().float().norm().item())
                    return _f
                h.register_hook(_hk_f(l))

        return self.lm_head(self.final_norm(h))
