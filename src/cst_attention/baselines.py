"""Strong, fair attention-based baselines for benchmarking DA-CST.

All baselines share the exact same CoreAttentionBlock / CoreFFNBlock primitives
and canonical I/O bus protocol as DACSTTransformer:
  1. StandardTransformer: disjoint L-layer Pre-LN Transformer.
  2. LoopedTransformer: Universal-Transformer style weight-tied block looped L times.
  3. SoftMoETransformer: Differentiable continuous softmax routing over K experts per depth.
  4. EWCWrapper: Online Elastic Weight Consolidation (diagonal Fisher penalty) for continual learning.
  5. AdapterTransformer: Frozen backbone (trained on T0) + per-task low-rank bottleneck adapters.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .core_blocks import CoreAttentionBlock, CoreFFNBlock, make_orthonormal_io


class _BaseTransformerIO(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        d_model: int,
        fixed_io: bool = True,
        io_seed: int = 42,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.d_model = d_model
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

    def embed(self, x_ids: torch.Tensor) -> torch.Tensor:
        t = x_ids.shape[1]
        pos = torch.arange(t, device=x_ids.device).unsqueeze(0)
        return self.tok_emb(x_ids) + self.pos_emb(pos)

    def readout(self, h: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.final_norm(h))

    def total_active_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class StandardTransformer(_BaseTransformerIO):
    """Standard L-layer Pre-LN Transformer with disjoint layer weights."""

    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 256,
        n_depths: int = 6,
        fixed_io: bool = True,
        io_seed: int = 42,
        dropout: float = 0.0,
    ) -> None:
        super().__init__(vocab_size, seq_len, d_model, fixed_io=fixed_io, io_seed=io_seed)
        self.n_depths = n_depths
        self.attns = nn.ModuleList(
            [CoreAttentionBlock(d_model, n_heads, dropout=dropout) for _ in range(n_depths)]
        )
        self.ffns = nn.ModuleList(
            [CoreFFNBlock(d_model, d_ff, dropout=dropout) for _ in range(n_depths)]
        )

    def forward(self, x_ids: torch.Tensor, task_id: int = 0) -> torch.Tensor:
        h = self.embed(x_ids)
        for l in range(self.n_depths):
            h = h + self.attns[l](h)
            h = h + self.ffns[l](h)
        return self.readout(h)


class LoopedTransformer(_BaseTransformerIO):
    """Universal-Transformer baseline: 1 shared Attn + 1 shared FFN looped L times."""

    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 256,
        n_depths: int = 6,
        fixed_io: bool = True,
        io_seed: int = 42,
        dropout: float = 0.0,
    ) -> None:
        super().__init__(vocab_size, seq_len, d_model, fixed_io=fixed_io, io_seed=io_seed)
        self.n_depths = n_depths
        self.shared_attn = CoreAttentionBlock(d_model, n_heads, dropout=dropout)
        self.shared_ffn = CoreFFNBlock(d_model, d_ff, dropout=dropout)
        self.step_emb = nn.Embedding(n_depths, d_model)
        nn.init.normal_(self.step_emb.weight, std=0.02)

    def forward(self, x_ids: torch.Tensor, task_id: int = 0) -> torch.Tensor:
        h = self.embed(x_ids)
        for l in range(self.n_depths):
            s = self.step_emb.weight[l].view(1, 1, -1)
            h = h + self.shared_attn(h + s)
            h = h + self.shared_ffn(h + s)
        return self.readout(h)


class SoftMoETransformer(_BaseTransformerIO):
    """Naive differentiable continuous routing baseline (per-depth softmax over K experts)."""

    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 256,
        n_depths: int = 6,
        k_attn: int = 4,
        k_ffn: int = 4,
        fixed_io: bool = True,
        io_seed: int = 42,
        dropout: float = 0.0,
    ) -> None:
        super().__init__(vocab_size, seq_len, d_model, fixed_io=fixed_io, io_seed=io_seed)
        self.n_depths = n_depths
        self.k_attn = k_attn
        self.k_ffn = k_ffn
        self.attn_experts = nn.ModuleList(
            [CoreAttentionBlock(d_model, n_heads, dropout=dropout) for _ in range(k_attn)]
        )
        self.ffn_experts = nn.ModuleList(
            [CoreFFNBlock(d_model, d_ff, dropout=dropout) for _ in range(k_ffn)]
        )
        # Per-task differentiable routing logits
        self.task_attn_logits = nn.ParameterDict()
        self.task_ffn_logits = nn.ParameterDict()
        self.ensure_task(0)

    def ensure_task(self, task_id: int) -> None:
        key = str(task_id)
        device = next(self.parameters()).device
        if key not in self.task_attn_logits:
            self.task_attn_logits[key] = nn.Parameter(torch.zeros(self.n_depths, self.k_attn, device=device))
            self.task_ffn_logits[key] = nn.Parameter(torch.zeros(self.n_depths, self.k_ffn, device=device))

    def forward(self, x_ids: torch.Tensor, task_id: int = 0) -> torch.Tensor:
        key = str(task_id)
        a_weights = F.softmax(self.task_attn_logits[key], dim=-1)  # [L, Ka]
        f_weights = F.softmax(self.task_ffn_logits[key], dim=-1)   # [L, Kf]
        h = self.embed(x_ids)
        for l in range(self.n_depths):
            da = sum(a_weights[l, k] * self.attn_experts[k](h) for k in range(self.k_attn))
            h = h + da
            df = sum(f_weights[l, m] * self.ffn_experts[m](h) for m in range(self.k_ffn))
            h = h + df
        return self.readout(h)


class _BottleneckAdapter(nn.Module):
    def __init__(self, d_model: int, bottleneck: int = 16) -> None:
        super().__init__()
        self.down = nn.Linear(d_model, bottleneck, bias=False)
        self.up = nn.Linear(bottleneck, d_model, bias=False)
        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(F.gelu(self.down(x)))


class AdapterTransformer(_BaseTransformerIO):
    """Frozen-backbone + per-task Bottleneck Adapters baseline for continual learning.

    Trains backbone on Task 0, then freezes backbone and adds lightweight per-task adapters
    after each Attention and FFN sublayer for Tasks 1..M.
    """

    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 256,
        n_depths: int = 6,
        bottleneck: int = 16,
        fixed_io: bool = True,
        io_seed: int = 42,
        dropout: float = 0.0,
    ) -> None:
        super().__init__(vocab_size, seq_len, d_model, fixed_io=fixed_io, io_seed=io_seed)
        self.n_depths = n_depths
        self.bottleneck = bottleneck
        self.attns = nn.ModuleList(
            [CoreAttentionBlock(d_model, n_heads, dropout=dropout) for _ in range(n_depths)]
        )
        self.ffns = nn.ModuleList(
            [CoreFFNBlock(d_model, d_ff, dropout=dropout) for _ in range(n_depths)]
        )
        self.task_adapters = nn.ModuleDict()
        self.backbone_frozen = False

    def freeze_backbone(self) -> None:
        self.backbone_frozen = True
        for m in (self.attns, self.ffns, self.final_norm):
            for p in m.parameters():
                p.requires_grad_(False)

    def add_task_adapters(self, task_id: int) -> None:
        key = str(task_id)
        if key in self.task_adapters:
            return
        device = next(self.parameters()).device
        mod = nn.ModuleDict(
            {
                "attn": nn.ModuleList([_BottleneckAdapter(self.d_model, self.bottleneck) for _ in range(self.n_depths)]),
                "ffn": nn.ModuleList([_BottleneckAdapter(self.d_model, self.bottleneck) for _ in range(self.n_depths)]),
            }
        ).to(device)
        self.task_adapters[key] = mod

    def parameters_for_task(self, task_id: int) -> List[nn.Parameter]:
        if not self.backbone_frozen:
            return [p for p in self.parameters() if p.requires_grad]
        return list(self.task_adapters[str(task_id)].parameters())

    def total_active_params(self) -> int:
        total = sum(p.numel() for p in self.attns.parameters()) + sum(p.numel() for p in self.ffns.parameters())
        total += sum(p.numel() for p in self.final_norm.parameters())
        total += sum(p.numel() for p in self.task_adapters.parameters())
        return total

    def forward(self, x_ids: torch.Tensor, task_id: int = 0) -> torch.Tensor:
        h = self.embed(x_ids)
        key = str(task_id)
        ad = self.task_adapters[key] if key in self.task_adapters else None
        for l in range(self.n_depths):
            ha = self.attns[l](h)
            if ad is not None:
                ha = ha + ad["attn"][l](ha)
            h = h + ha
            hf = self.ffns[l](h)
            if ad is not None:
                hf = hf + ad["ffn"][l](hf)
            h = h + hf
        return self.readout(h)


class OnlineEWC:
    """Online Elastic Weight Consolidation helper for StandardTransformer continual learning."""

    def __init__(self, model: nn.Module, ewc_lambda: float = 400.0, gamma: float = 0.9) -> None:
        self.model = model
        self.ewc_lambda = ewc_lambda
        self.gamma = gamma
        self.fisher: Dict[str, torch.Tensor] = {}
        self.star_params: Dict[str, torch.Tensor] = {}

    def consolidate(self, loader, device: torch.device, task_id: int = 0, max_batches: int = 16) -> None:
        self.model.eval()
        cur_fisher: Dict[str, torch.Tensor] = {
            n: torch.zeros_like(p) for n, p in self.model.named_parameters() if p.requires_grad
        }
        n_batches = 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            self.model.zero_grad(set_to_none=True)
            logits = self.model(xb, task_id=task_id)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1))
            loss.backward()
            for n, p in self.model.named_parameters():
                if p.requires_grad and p.grad is not None:
                    cur_fisher[n] += p.grad.detach().pow(2)
            n_batches += 1
            if n_batches >= max_batches:
                break

        for n, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            f_new = cur_fisher[n] / max(1, n_batches)
            if n in self.fisher:
                self.fisher[n] = self.gamma * self.fisher[n] + f_new
            else:
                self.fisher[n] = f_new
            self.star_params[n] = p.detach().clone()

    def penalty(self) -> torch.Tensor:
        if not self.fisher:
            return torch.tensor(0.0, device=next(self.model.parameters()).device)
        loss = torch.tensor(0.0, device=next(self.model.parameters()).device)
        for n, p in self.model.named_parameters():
            if n in self.fisher and p.requires_grad:
                loss = loss + (self.fisher[n] * (p - self.star_params[n]).pow(2)).sum()
        return 0.5 * self.ewc_lambda * loss
