"""Dream-Aligned Cored Stored Topology (DA-CST) Transformer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .core_blocks import (
    CoreAttentionBlock,
    CoreFFNBlock,
    InhibitoryBandwidthEdge,
    make_orthonormal_io,
)


@dataclass
class DreamBuffer:
    """Tiny ring buffer of high-surprise internal states (X_l, Delta_l) captured during waking."""

    max_samples: int = 128
    attn_x: Dict[int, torch.Tensor] = field(default_factory=dict)
    attn_d: Dict[int, torch.Tensor] = field(default_factory=dict)
    ffn_x: Dict[int, torch.Tensor] = field(default_factory=dict)
    ffn_d: Dict[int, torch.Tensor] = field(default_factory=dict)

    def clear(self) -> None:
        self.attn_x.clear()
        self.attn_d.clear()
        self.ffn_x.clear()
        self.ffn_d.clear()

    def push(self, kind: str, depth: int, x: torch.Tensor, delta: torch.Tensor) -> None:
        x_store = self.attn_x if kind == "attn" else self.ffn_x
        d_store = self.attn_d if kind == "attn" else self.ffn_d
        x_det = x.detach()
        d_det = delta.detach()
        if depth not in x_store:
            x_store[depth] = x_det[-self.max_samples :]
            d_store[depth] = d_det[-self.max_samples :]
        else:
            x_cat = torch.cat([x_store[depth], x_det], dim=0)
            d_cat = torch.cat([d_store[depth], d_det], dim=0)
            x_store[depth] = x_cat[-self.max_samples :]
            d_store[depth] = d_cat[-self.max_samples :]


class StoredTopology(nn.Module):
    """A persistent, addressable stored topology over the shared Excitatory Core.

    Holds L depths x K_A attention edges and L depths x K_F FFN edges, all tonically
    inhibited by default until opened directly or disinhibited via Dream Scouting.
    """

    def __init__(
        self,
        n_depths: int,
        k_attn: int,
        k_ffn: int,
        d_model: int,
        r_max: int = 16,
    ) -> None:
        super().__init__()
        self.n_depths = n_depths
        self.k_attn = k_attn
        self.k_ffn = k_ffn
        self.d_model = d_model
        self.r_max = r_max

        self.attn_edges = nn.ModuleList(
            [
                nn.ModuleList(
                    [InhibitoryBandwidthEdge(d_model, r_max=r_max, is_open=False) for _ in range(k_attn)]
                )
                for _ in range(n_depths)
            ]
        )
        self.ffn_edges = nn.ModuleList(
            [
                nn.ModuleList(
                    [InhibitoryBandwidthEdge(d_model, r_max=r_max, is_open=False) for _ in range(k_ffn)]
                )
                for _ in range(n_depths)
            ]
        )

    def get_edges(self, kind: str) -> nn.ModuleList:
        return self.attn_edges if kind == "attn" else self.ffn_edges

    def open_edge_list(self, kind: str) -> List[Tuple[int, int]]:
        edges = self.get_edges(kind)
        out: List[Tuple[int, int]] = []
        for l in range(self.n_depths):
            for k in range(len(edges[l])):
                if edges[l][k].is_open:
                    out.append((l, k))
        return out

    def active_param_count(self) -> int:
        total = 0
        for kind in ("attn", "ffn"):
            edges = self.get_edges(kind)
            for l in range(self.n_depths):
                for e in edges[l]:
                    total += e.active_param_count()
        return total

    def describe(self) -> Dict[str, List[Tuple[int, int, int, float]]]:
        """Return compact summary: (depth, core_idx, active_rank, eff_gamma)."""
        summary: Dict[str, List[Tuple[int, int, int, float]]] = {"attn": [], "ffn": []}
        for kind in ("attn", "ffn"):
            edges = self.get_edges(kind)
            for l in range(self.n_depths):
                for k, e in enumerate(edges[l]):
                    if e.is_open:
                        g = float(e.gate_value.detach().item())
                        summary[kind].append((l, k, e.active_rank, round(g * float(e.gamma.detach().item()), 3)))
        return summary


class DACSTTransformer(nn.Module):
    """Dream-Aligned Cored Stored Topology Transformer.

    Separates:
      1. Excitatory Core: pools of reusable Attention and FFN functional primitives.
      2. Inhibitory Stored Topologies: sparse, variable-bandwidth call graphs indexed by topology_id.
      3. Canonical Residual Bus: shared token/position embeddings and readout head.
    """

    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 256,
        n_depths: int = 6,
        k_attn: int = 12,
        k_ffn: int = 12,
        r_max: int = 16,
        fixed_io: bool = True,
        io_seed: int = 42,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.n_depths = n_depths
        self.k_attn = k_attn
        self.k_ffn = k_ffn
        self.r_max = r_max
        self.fixed_io = fixed_io

        # Canonical bus I/O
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

        # Excitatory Core pools
        self.attn_core = nn.ModuleList(
            [CoreAttentionBlock(d_model, n_heads, dropout=dropout) for _ in range(k_attn)]
        )
        self.ffn_core = nn.ModuleList(
            [CoreFFNBlock(d_model, d_ff, dropout=dropout) for _ in range(k_ffn)]
        )

        # Core slot status: "dormant", "active", "consolidated"
        self.attn_status: List[str] = ["dormant"] * k_attn
        self.ffn_status: List[str] = ["dormant"] * k_ffn
        # Dream-cycle age per core slot (prevents merging newborn mitosis clones immediately)
        self.attn_age: List[int] = [0] * k_attn
        self.ffn_age: List[int] = [0] * k_ffn

        # Stored topologies indexed by string task_id
        self.topologies = nn.ModuleDict()
        self.dream_buffer = DreamBuffer(max_samples=128)
        self._capture_dream: bool = False

    def get_core(self, kind: str) -> nn.ModuleList:
        return self.attn_core if kind == "attn" else self.ffn_core

    def get_status(self, kind: str) -> List[str]:
        return self.attn_status if kind == "attn" else self.ffn_status

    def get_ages(self, kind: str) -> List[int]:
        return self.attn_age if kind == "attn" else self.ffn_age

    def tick_ages(self, task_id: int) -> None:
        """Increment dream-cycle age of active core modules and open topology edges."""
        for kind in ("attn", "ffn"):
            status = self.get_status(kind)
            ages = self.get_ages(kind)
            for idx, s in enumerate(status):
                if s != "dormant":
                    ages[idx] += 1
        topo = self.get_topology(task_id)
        for kind in ("attn", "ffn"):
            for l in range(self.n_depths):
                for e in topo.get_edges(kind)[l]:
                    if e.is_open:
                        e.age += 1

    def get_topology(self, task_id: int) -> StoredTopology:
        return self.topologies[str(task_id)]

    def set_capture_dream(self, enabled: bool) -> None:
        self._capture_dream = enabled

    def allocate_dormant_slot(self, kind: str) -> Optional[int]:
        status = self.get_status(kind)
        ages = self.get_ages(kind)
        for idx, s in enumerate(status):
            if s == "dormant":
                status[idx] = "active"
                ages[idx] = 0
                for p in self.get_core(kind)[idx].parameters():
                    p.requires_grad_(True)
                return idx
        return None

    def release_slot(self, kind: str, idx: int) -> None:
        status = self.get_status(kind)
        ages = self.get_ages(kind)
        if status[idx] != "consolidated":
            status[idx] = "dormant"
            ages[idx] = 0

    def freeze_consolidated_core(self) -> None:
        """Protect all consolidated Core modules from destructive updates."""
        for kind in ("attn", "ffn"):
            core = self.get_core(kind)
            status = self.get_status(kind)
            for idx, s in enumerate(status):
                req = s == "active"
                for p in core[idx].parameters():
                    p.requires_grad_(req)

    def consolidate_active_core(self) -> Dict[str, int]:
        """Promote all currently active (non-dormant) Core slots used by any topology to consolidated."""
        used: Dict[str, set[int]] = {"attn": set(), "ffn": set()}
        for topo in self.topologies.values():
            for kind in ("attn", "ffn"):
                for _, k in topo.open_edge_list(kind):
                    used[kind].add(k)

        counts = {"attn_consolidated": 0, "ffn_consolidated": 0}
        for kind in ("attn", "ffn"):
            status = self.get_status(kind)
            for idx in range(len(status)):
                if idx in used[kind]:
                    status[idx] = "consolidated"
                    counts[f"{kind}_consolidated"] += 1
                elif status[idx] == "active":
                    status[idx] = "dormant"
        if self.final_norm.weight.requires_grad:
            self.final_norm.weight.requires_grad_(False)
            self.final_norm.bias.requires_grad_(False)
        self.freeze_consolidated_core()
        return counts

    def init_topology_fresh(
        self,
        task_id: int,
        mode: str = "diagonal",
        n_init_core: Optional[int] = None,
        init_gamma: float = 1.0,
    ) -> StoredTopology:
        """Create a stored topology for task_id.

        Modes:
          - "diagonal": allocate up to n_init_core (default n_depths) fresh Core slots and wire 1-to-1.
          - "shared_start": allocate n_init_core (e.g. 2) slots and wire all depths cyclicly (triggers mitosis!).
          - "empty_scout": create all-closed topology (to be populated by Dream Scouting over consolidated Core).
        """
        topo = StoredTopology(
            n_depths=self.n_depths,
            k_attn=self.k_attn,
            k_ffn=self.k_ffn,
            d_model=self.d_model,
            r_max=self.r_max,
        )
        device = next(self.parameters()).device
        topo.to(device)
        self.topologies[str(task_id)] = topo

        if mode == "empty_scout":
            return topo

        n_alloc = n_init_core if n_init_core is not None else self.n_depths
        for kind in ("attn", "ffn"):
            slots: List[int] = []
            for _ in range(n_alloc):
                slot = self.allocate_dormant_slot(kind)
                if slot is not None:
                    slots.append(slot)
            if not slots:
                # Fallback to existing non-dormant slots if pool is full
                slots = [i for i, s in enumerate(self.get_status(kind)) if s != "dormant"]
            edges = topo.get_edges(kind)
            for l in range(self.n_depths):
                k = slots[l % len(slots)]
                edges[l][k].open_direct(gamma_val=init_gamma, beta_val=2.0, inhib_val=0.0)
        return topo

    def active_core_counts(self) -> Dict[str, int]:
        return {
            "attn_used": sum(s != "dormant" for s in self.attn_status),
            "ffn_used": sum(s != "dormant" for s in self.ffn_status),
            "attn_consolidated": sum(s == "consolidated" for s in self.attn_status),
            "ffn_consolidated": sum(s == "consolidated" for s in self.ffn_status),
        }

    def total_active_params(self) -> int:
        total = 0
        if not self.fixed_io:
            total += sum(p.numel() for p in self.tok_emb.parameters())
            total += sum(p.numel() for p in self.pos_emb.parameters())
            total += sum(p.numel() for p in self.lm_head.parameters())
        total += sum(p.numel() for p in self.final_norm.parameters())
        for kind in ("attn", "ffn"):
            core = self.get_core(kind)
            status = self.get_status(kind)
            for idx, s in enumerate(status):
                if s != "dormant":
                    total += sum(p.numel() for p in core[idx].parameters())
        for topo in self.topologies.values():
            total += topo.active_param_count()
        return total

    def parameters_for_task(self, task_id: int) -> List[nn.Parameter]:
        """Return trainable parameters for waking training on task_id."""
        params: List[nn.Parameter] = []
        if not self.fixed_io:
            params.extend(p for p in self.tok_emb.parameters() if p.requires_grad)
            params.extend(p for p in self.pos_emb.parameters() if p.requires_grad)
            params.extend(p for p in self.lm_head.parameters() if p.requires_grad)
        if self.final_norm.weight.requires_grad:
            params.extend(self.final_norm.parameters())
        for kind in ("attn", "ffn"):
            core = self.get_core(kind)
            status = self.get_status(kind)
            for idx, s in enumerate(status):
                if s == "active":
                    params.extend(p for p in core[idx].parameters() if p.requires_grad)
        params.extend(self.get_topology(task_id).parameters())
        return params

    def forward(self, x_ids: torch.Tensor, task_id: int = 0) -> torch.Tensor:
        b, t = x_ids.shape
        pos = torch.arange(t, device=x_ids.device).unsqueeze(0)
        h = self.tok_emb(x_ids) + self.pos_emb(pos)
        if self._capture_dream and not h.requires_grad:
            h = h.detach().requires_grad_(True)
        topo = self.get_topology(task_id)

        for l in range(self.n_depths):
            # --- Attention sub-step ---
            h_in_a = h
            delta_a = torch.zeros_like(h)
            for k, edge in enumerate(topo.attn_edges[l]):
                if edge.is_open:
                    delta_a = delta_a + edge.execute(self.attn_core[k], h_in_a)
            h_after_a = h_in_a + delta_a
            if self._capture_dream and h_after_a.requires_grad:
                def _make_hook(kind_: str, depth_: int, x_ref: torch.Tensor):
                    def _hook(grad: torch.Tensor) -> None:
                        self.dream_buffer.push(kind_, depth_, x_ref, -grad)
                    return _hook

                h_after_a.register_hook(_make_hook("attn", l, h_in_a))

            # --- FFN sub-step ---
            h_in_f = h_after_a
            delta_f = torch.zeros_like(h)
            for m, edge in enumerate(topo.ffn_edges[l]):
                if edge.is_open:
                    delta_f = delta_f + edge.execute(self.ffn_core[m], h_in_f)
            h = h_in_f + delta_f
            if self._capture_dream and h.requires_grad:
                def _make_hook_f(kind_: str, depth_: int, x_ref: torch.Tensor):
                    def _hook(grad: torch.Tensor) -> None:
                        self.dream_buffer.push(kind_, depth_, x_ref, -grad)
                    return _hook

                h.register_hook(_make_hook_f("ffn", l, h_in_f))

        return self.lm_head(self.final_norm(h))
