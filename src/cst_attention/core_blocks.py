"""Excitatory Core building blocks and Inhibitory Paired Variable-Bandwidth Pipes (v2)."""

from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


class CoreAttentionBlock(nn.Module):
    """Reusable Pre-LN Multi-Head Self-Attention primitive acting on the residual bus."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.dropout = dropout
        nn.init.normal_(self.proj.weight, std=0.02)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h = self.norm(x)
        qkv = self.qkv(h).view(b, t, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0
        )
        out = out.transpose(1, 2).contiguous().view(b, t, d)
        return self.proj(out)


class CoreFFNBlock(nn.Module):
    """Reusable Pre-LN nonlinear token-wise FFN primitive acting on the residual bus."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        nn.init.normal_(self.fc2.weight, std=0.02)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = F.gelu(self.fc1(h))
        h = self.dropout(h)
        return self.fc2(h)


class InhibitoryBandwidthEdge(nn.Module):
    """Topology edge with inhibitory disinhibition gate and paired I/O variable-bandwidth pipes.

    When open (`is_open == True`):
        x_aligned = x + (x @ V_in[:, :r_in]) * s_in[:r_in] @ U_in[:, :r_in].T
        y = core_module(x_aligned)
        y_aligned = gamma * y + (y @ V[:, :r]) * s[:r] @ U[:, :r].T
        out = sigmoid(beta - inhib) * y_aligned

    When `r_in == 0` and `r == 0`, this reduces to a zero-overhead canonical bus gate
    `sigmoid(beta - inhib) * gamma * core_module(x)` (3 scalars).
    When reusing a consolidated Core module at a different depth/task, `r_in > 0` and `r > 0`
    provide a low-rank Calling-Convention translator into and out of the module's native subspace.
    """

    def __init__(
        self,
        d_model: int,
        r_max: int = 16,
        is_open: bool = False,
        init_rank: int = 0,
        init_in_rank: int = 0,
        init_gamma: float = 1.0,
        init_beta: float = 0.0,
        init_inhib: float = 4.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.r_max = r_max
        self.is_open: bool = is_open
        self.active_rank: int = min(init_rank, r_max)
        self.active_in_rank: int = min(init_in_rank, r_max)
        self.age: int = 0  # dream cycles survived (grace period against premature pinching)

        # Disinhibitory gate: g = sigmoid(beta - inhib)
        self.beta = nn.Parameter(torch.tensor(float(init_beta)))
        self.inhib = nn.Parameter(torch.tensor(float(init_inhib)))

        # Direct canonical bus pass-through gain
        self.gamma = nn.Parameter(torch.tensor(float(init_gamma)))

        # Output variable-bandwidth pipe: U @ diag(s) @ V^T
        self.U = nn.Parameter(torch.zeros(d_model, r_max))
        self.V = nn.Parameter(torch.zeros(d_model, r_max))
        self.s = nn.Parameter(torch.zeros(r_max))

        # Input calling-convention pipe: x + (x @ V_in) * s_in @ U_in^T
        self.U_in = nn.Parameter(torch.zeros(d_model, r_max))
        self.V_in = nn.Parameter(torch.zeros(d_model, r_max))
        self.s_in = nn.Parameter(torch.zeros(r_max))

        if self.active_rank > 0:
            nn.init.normal_(self.U[:, : self.active_rank], std=1.0 / math.sqrt(d_model))
            nn.init.normal_(self.V[:, : self.active_rank], std=1.0 / math.sqrt(d_model))
            with torch.no_grad():
                self.s[: self.active_rank].fill_(0.05)

        if self.active_in_rank > 0:
            nn.init.normal_(self.U_in[:, : self.active_in_rank], std=1.0 / math.sqrt(d_model))
            nn.init.normal_(self.V_in[:, : self.active_in_rank], std=1.0 / math.sqrt(d_model))
            with torch.no_grad():
                self.s_in[: self.active_in_rank].fill_(0.02)

    @property
    def gate_value(self) -> torch.Tensor:
        return torch.sigmoid(self.beta - self.inhib)

    def active_param_count(self) -> int:
        if not self.is_open:
            return 0
        return (
            3
            + self.active_rank * (2 * self.d_model + 1)
            + self.active_in_rank * (2 * self.d_model + 1)
        )

    def apply_in_pipe(self, x: torch.Tensor) -> torch.Tensor:
        r = self.active_in_rank
        if r <= 0:
            return x
        v_r = self.V_in[:, :r]
        u_r = self.U_in[:, :r]
        s_r = self.s_in[:r]
        return x + torch.matmul(torch.matmul(x, v_r) * s_r, u_r.transpose(0, 1))

    def apply_out_pipe(self, y: torch.Tensor) -> torch.Tensor:
        out = self.gamma * y
        r = self.active_rank
        if r > 0:
            v_r = self.V[:, :r]
            u_r = self.U[:, :r]
            s_r = self.s[:r]
            out = out + torch.matmul(torch.matmul(y, v_r) * s_r, u_r.transpose(0, 1))
        return out

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        """Apply output pipe + disinhibitory gate to a precomputed module output y."""
        if not self.is_open:
            return torch.zeros_like(y)
        return self.gate_value * self.apply_out_pipe(y)

    def execute(self, core_fn: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor) -> torch.Tensor:
        """Full paired execution: P_in -> core_fn -> P_out -> disinhibitory gate."""
        if not self.is_open:
            return torch.zeros_like(x)
        x_in = self.apply_in_pipe(x)
        y = core_fn(x_in)
        return self.gate_value * self.apply_out_pipe(y)

    @torch.no_grad()
    def open_direct(
        self,
        gamma_val: float = 1.0,
        beta_val: float = 2.0,
        inhib_val: float = 0.0,
        in_rank: int = 0,
    ) -> None:
        self.is_open = True
        self.active_rank = 0
        self.active_in_rank = min(in_rank, self.r_max)
        self.age = 0
        self.gamma.fill_(float(gamma_val))
        self.beta.fill_(float(beta_val))
        self.inhib.fill_(float(inhib_val))
        self.U.zero_()
        self.V.zero_()
        self.s.zero_()
        self.U_in.zero_()
        self.V_in.zero_()
        self.s_in.zero_()
        if self.active_in_rank > 0:
            nn.init.normal_(self.U_in[:, : self.active_in_rank], std=1.0 / math.sqrt(self.d_model))
            nn.init.normal_(self.V_in[:, : self.active_in_rank], std=1.0 / math.sqrt(self.d_model))
            self.s_in[: self.active_in_rank].fill_(0.05)

    @torch.no_grad()
    def open_scout(
        self,
        u_vecs: torch.Tensor,
        v_vecs: torch.Tensor,
        s_init: float = 0.2,
        gamma_init: float = 0.25,
        in_rank: int = 0,
        beta_val: float = 1.5,
        inhib_val: float = 0.0,
    ) -> None:
        """Disinhibit edge as a paired calling-convention scout wire aligned to SVD directions."""
        r = min(u_vecs.shape[1], self.r_max)
        r_in = min(in_rank, self.r_max)
        self.is_open = True
        self.active_rank = r
        self.active_in_rank = r_in
        self.age = 0
        self.gamma.fill_(float(gamma_init))
        self.beta.fill_(float(beta_val))
        self.inhib.fill_(float(inhib_val))
        self.U.zero_()
        self.V.zero_()
        self.s.zero_()
        if r > 0:
            self.U[:, :r].copy_(u_vecs[:, :r])
            self.V[:, :r].copy_(v_vecs[:, :r])
            self.s[:r].fill_(float(s_init))
        self.U_in.zero_()
        self.V_in.zero_()
        self.s_in.zero_()
        if r_in > 0:
            nn.init.normal_(self.U_in[:, :r_in], std=1.0 / math.sqrt(self.d_model))
            nn.init.normal_(self.V_in[:, :r_in], std=1.0 / math.sqrt(self.d_model))
            self.s_in[:r_in].fill_(0.05)

    @torch.no_grad()
    def grow_rank(self, u_vec: torch.Tensor, v_vec: torch.Tensor, s_init: float = 0.1) -> bool:
        if not self.is_open or self.active_rank >= self.r_max:
            return False
        idx = self.active_rank
        self.U[:, idx].copy_(u_vec)
        self.V[:, idx].copy_(v_vec)
        self.s[idx].fill_(float(s_init))
        self.active_rank += 1
        return True

    @torch.no_grad()
    def pinch_ranks(self, keep_mask: torch.Tensor) -> int:
        r = self.active_rank
        if r == 0:
            return 0
        keep_idx = torch.nonzero(keep_mask[:r], as_tuple=False).flatten()
        removed = r - keep_idx.numel()
        if removed == 0:
            return 0
        new_r = keep_idx.numel()
        if new_r > 0:
            u_keep = self.U[:, keep_idx].clone()
            v_keep = self.V[:, keep_idx].clone()
            s_keep = self.s[keep_idx].clone()
            self.U.zero_()
            self.V.zero_()
            self.s.zero_()
            self.U[:, :new_r].copy_(u_keep)
            self.V[:, :new_r].copy_(v_keep)
            self.s[:new_r].copy_(s_keep)
        else:
            self.U.zero_()
            self.V.zero_()
            self.s.zero_()
        self.active_rank = new_r
        return removed

    @torch.no_grad()
    def close(self) -> None:
        self.is_open = False
        self.active_rank = 0
        self.active_in_rank = 0
        self.age = 0
        self.gamma.zero_()
        self.s.zero_()
        self.U.zero_()
        self.V.zero_()
        self.s_in.zero_()
        self.U_in.zero_()
        self.V_in.zero_()
        self.beta.fill_(0.0)
        self.inhib.fill_(4.0)

    @torch.no_grad()
    def copy_from(self, other: "InhibitoryBandwidthEdge") -> None:
        self.is_open = other.is_open
        self.active_rank = other.active_rank
        self.active_in_rank = other.active_in_rank
        self.age = other.age
        self.beta.copy_(other.beta)
        self.inhib.copy_(other.inhib)
        self.gamma.copy_(other.gamma)
        self.U.copy_(other.U)
        self.V.copy_(other.V)
        self.s.copy_(other.s)
        self.U_in.copy_(other.U_in)
        self.V_in.copy_(other.V_in)
        self.s_in.copy_(other.s_in)


def make_orthonormal_io(
    vocab_size: int, seq_len: int, d_model: int, seed: int = 42
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create canonical orthonormal token embedding, pos embedding, and unembedding readout."""
    assert vocab_size + seq_len <= d_model
    gen = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(d_model, d_model, generator=gen))
    scale = math.sqrt(d_model) * 0.5
    tok_w = q[:vocab_size] * scale
    pos_w = q[vocab_size : vocab_size + seq_len] * scale
    head_w = q[:vocab_size].clone() * math.sqrt(d_model)
    return tok_w, pos_w, head_w
