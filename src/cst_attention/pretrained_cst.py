"""Exact lossless conversion of pretrained HuggingFace GPT-2 into Cored Stored Topology (CST).

Supports:
  - Bit-exact conversion of GPT-2 (124M, 12L, 12H, d=768, d_ff=3072) into a flat
    depth-agnostic atomic Core of heads (d_head=64) and FFN slices (d_slice=256).
  - Arbitrary virtual execution depth L' (L' < L for pruning, L' = L for folding,
    L' > L for zero-weight depth extension / recurrent circuit reuse).
  - Exact algebraic post-LN fusion for both per-edge P_in and per-edge P_out pipes
    (never materializing [B, K, T, d] activations), plus shared-depth pipe variants.
  - Multiple coexisting stored topologies on one Core with bit-exact frozen protection.
"""

from __future__ import annotations

import copy
import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM


def _gelu_new(x: torch.Tensor) -> torch.Tensor:
    return F.gelu(x, approximate="tanh")


class PretrainedAtomicAttnPool(nn.Module):
    """Depth-agnostic pool of M_a single causal attention heads from pretrained GPT-2."""

    def __init__(self, n_units: int, d_model: int, d_head: int):
        super().__init__()
        self.n_units = n_units
        self.d_model = d_model
        self.d_head = d_head
        self.W_q = nn.Parameter(torch.empty(n_units, d_model, d_head))
        self.b_q = nn.Parameter(torch.empty(n_units, d_head))
        self.W_k = nn.Parameter(torch.empty(n_units, d_model, d_head))
        self.b_k = nn.Parameter(torch.empty(n_units, d_head))
        self.W_v = nn.Parameter(torch.empty(n_units, d_model, d_head))
        self.b_v = nn.Parameter(torch.empty(n_units, d_head))
        self.W_o = nn.Parameter(torch.empty(n_units, d_head, d_model))

    def forward_depth(
        self,
        h: torch.Tensor,  # [B, T, d] (post-LN)
        unit_ids: torch.Tensor,  # [K]
        gates: torch.Tensor,  # [K]
        pipe_mode: str = "none",
        U_in: Optional[torch.Tensor] = None,
        V_in: Optional[torch.Tensor] = None,
        U_out: Optional[torch.Tensor] = None,
        V_out: Optional[torch.Tensor] = None,
        out_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, d = h.shape
        K = unit_ids.numel()
        if K == 0:
            y = torch.zeros_like(h)
            return y + out_bias if out_bias is not None else y

        # Shared-depth input pipe: h_eff = h + (h V) U^T
        if pipe_mode in ("shared_pin", "shared_paired") and U_in is not None and V_in is not None:
            h_in = h + (h @ V_in) @ U_in.transpose(0, 1)
        else:
            h_in = h

        W_q = self.W_q[unit_ids]  # [K, d, dh]
        b_q = self.b_q[unit_ids]  # [K, dh]
        W_k = self.W_k[unit_ids]
        b_k = self.b_k[unit_ids]
        W_v = self.W_v[unit_ids]
        b_v = self.b_v[unit_ids]
        W_o = self.W_o[unit_ids]  # [K, dh, d]

        # Base projections via single GEMM: [B*T, d] @ [d, 3*K*dh]
        BT = B * T
        h_flat = h_in.reshape(BT, d)
        # Concatenate W_q, W_k, W_v along out dim for a single cuBLAS matmul
        W_qkv = torch.cat(
            [
                W_q.permute(1, 0, 2).reshape(d, K * self.d_head),
                W_k.permute(1, 0, 2).reshape(d, K * self.d_head),
                W_v.permute(1, 0, 2).reshape(d, K * self.d_head),
            ],
            dim=1,
        )  # [d, 3*K*dh]
        qkv = h_flat @ W_qkv  # [BT, 3*K*dh]
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, T, K, self.d_head) + b_q.view(1, 1, K, self.d_head)
        k = k.view(B, T, K, self.d_head) + b_k.view(1, 1, K, self.d_head)
        v = v.view(B, T, K, self.d_head) + b_v.view(1, 1, K, self.d_head)

        # Exact algebraic per-edge P_in fusion: (h V_i)(U_i^T W_{q,k,v}^{(i)})
        if pipe_mode in ("fused_edge_pin", "fused_edge_paired") and U_in is not None and V_in is not None:
            # U_in, V_in: [K, d, r]
            r = V_in.shape[-1]
            # hv: [BT, K*r] -> [K, BT, r]
            hv = (h_flat @ V_in.permute(1, 0, 2).reshape(d, K * r)).view(BT, K, r).permute(1, 0, 2)
            # U^T W: [K, r, dh]
            UW_q = torch.bmm(U_in.transpose(1, 2), W_q)
            UW_k = torch.bmm(U_in.transpose(1, 2), W_k)
            UW_v = torch.bmm(U_in.transpose(1, 2), W_v)
            dq = torch.bmm(hv, UW_q).permute(1, 0, 2).view(B, T, K, self.d_head)
            dk = torch.bmm(hv, UW_k).permute(1, 0, 2).view(B, T, K, self.d_head)
            dv = torch.bmm(hv, UW_v).permute(1, 0, 2).view(B, T, K, self.d_head)
            q = q + dq
            k = k + dk
            v = v + dv

        # Causal Flash/SDPA: expects [B, K, T, dh]
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # [B, K, T, dh]

        # Scale by per-edge scalar gates
        g = gates.view(1, K, 1, 1)
        attn_out = attn_out * g

        # Output projection: sum_k attn_out_k @ W_o_k -> single GEMM [BT, K*dh] @ [K*dh, d]
        ao_flat = attn_out.permute(0, 2, 1, 3).reshape(BT, K * self.d_head)
        y = (ao_flat @ W_o.reshape(K * self.d_head, d)).view(B, T, d)

        # Optional per-edge fused P_out: sum_k (ao_k (W_o_k V_out_k)) U_out_k^T
        if pipe_mode == "fused_edge_paired" and U_out is not None and V_out is not None:
            # U_out, V_out: [K, d, r]
            r = V_out.shape[-1]
            # WV: [K, dh, r]
            WV = torch.bmm(W_o, V_out)
            # ao_k: [K, BT, dh]
            ao_k = attn_out.permute(1, 0, 2, 3).reshape(K, BT, self.d_head)
            z = torch.bmm(ao_k, WV)  # [K, BT, r]
            # sum_k z_k @ U_out_k^T = [BT, K*r] @ [K*r, d]
            z_flat = z.permute(1, 0, 2).reshape(BT, K * r)
            U_flat = U_out.transpose(1, 2).reshape(K * r, d)
            y = y + (z_flat @ U_flat).view(B, T, d)
        elif pipe_mode in ("shared_pout", "shared_paired") and U_out is not None and V_out is not None:
            y = y + (y @ V_out) @ U_out.transpose(0, 1)

        if out_bias is not None:
            y = y + out_bias
        return y


class PretrainedAtomicFFNPool(nn.Module):
    """Depth-agnostic pool of M_f FFN slices from pretrained GPT-2."""

    def __init__(self, n_units: int, d_model: int, d_slice: int):
        super().__init__()
        self.n_units = n_units
        self.d_model = d_model
        self.d_slice = d_slice
        self.W_up = nn.Parameter(torch.empty(n_units, d_model, d_slice))
        self.b_up = nn.Parameter(torch.empty(n_units, d_slice))
        self.W_down = nn.Parameter(torch.empty(n_units, d_slice, d_model))

    def forward_depth(
        self,
        h: torch.Tensor,  # [B, T, d] (post-LN)
        unit_ids: torch.Tensor,  # [K]
        gates: torch.Tensor,  # [K]
        pipe_mode: str = "none",
        U_in: Optional[torch.Tensor] = None,
        V_in: Optional[torch.Tensor] = None,
        U_out: Optional[torch.Tensor] = None,
        V_out: Optional[torch.Tensor] = None,
        out_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, d = h.shape
        K = unit_ids.numel()
        if K == 0:
            y = torch.zeros_like(h)
            return y + out_bias if out_bias is not None else y

        if pipe_mode in ("shared_pin", "shared_paired") and U_in is not None and V_in is not None:
            h_in = h + (h @ V_in) @ U_in.transpose(0, 1)
        else:
            h_in = h

        W_up = self.W_up[unit_ids]  # [K, d, ds]
        b_up = self.b_up[unit_ids]  # [K, ds]
        W_down = self.W_down[unit_ids]  # [K, ds, d]

        BT = B * T
        h_flat = h_in.reshape(BT, d)
        pre = (h_flat @ W_up.permute(1, 0, 2).reshape(d, K * self.d_slice)).view(B, T, K, self.d_slice)
        pre = pre + b_up.view(1, 1, K, self.d_slice)

        if pipe_mode in ("fused_edge_pin", "fused_edge_paired") and U_in is not None and V_in is not None:
            r = V_in.shape[-1]
            hv = (h_flat @ V_in.permute(1, 0, 2).reshape(d, K * r)).view(BT, K, r).permute(1, 0, 2)
            UW = torch.bmm(U_in.transpose(1, 2), W_up)  # [K, r, ds]
            dpre = torch.bmm(hv, UW).permute(1, 0, 2).view(B, T, K, self.d_slice)
            pre = pre + dpre

        act = _gelu_new(pre) * gates.view(1, 1, K, 1)  # [B, T, K, ds]
        act_flat = act.reshape(BT, K * self.d_slice)
        y = (act_flat @ W_down.reshape(K * self.d_slice, d)).view(B, T, d)

        if pipe_mode == "fused_edge_paired" and U_out is not None and V_out is not None:
            r = V_out.shape[-1]
            WV = torch.bmm(W_down, V_out)  # [K, ds, r]
            act_k = act.reshape(BT, K, self.d_slice).permute(1, 0, 2)  # [K, BT, ds]
            z = torch.bmm(act_k, WV)  # [K, BT, r]
            z_flat = z.permute(1, 0, 2).reshape(BT, K * r)
            U_flat = U_out.transpose(1, 2).reshape(K * r, d)
            y = y + (z_flat @ U_flat).view(B, T, d)
        elif pipe_mode in ("shared_pout", "shared_paired") and U_out is not None and V_out is not None:
            y = y + (y @ V_out) @ U_out.transpose(0, 1)

        if out_bias is not None:
            y = y + out_bias
        return y


class DepthSlotTopology(nn.Module):
    """Stored topology parameters for a single virtual execution depth."""

    def __init__(
        self,
        d_model: int,
        attn_unit_ids: Sequence[int],
        ffn_unit_ids: Sequence[int],
        pipe_mode: str = "none",
        pipe_rank: int = 0,
        init_gate: float = 1.0,
        ln_eps: float = 1e-5,
    ):
        super().__init__()
        self.d_model = d_model
        self.pipe_mode = pipe_mode
        self.pipe_rank = pipe_rank

        self.ln_1 = nn.LayerNorm(d_model, eps=ln_eps)
        self.ln_2 = nn.LayerNorm(d_model, eps=ln_eps)
        self.attn_out_bias = nn.Parameter(torch.zeros(d_model))
        self.ffn_out_bias = nn.Parameter(torch.zeros(d_model))

        self.register_buffer("attn_unit_ids", torch.tensor(list(attn_unit_ids), dtype=torch.long))
        self.register_buffer("ffn_unit_ids", torch.tensor(list(ffn_unit_ids), dtype=torch.long))

        ka = len(attn_unit_ids)
        kf = len(ffn_unit_ids)
        self.attn_gates = nn.Parameter(torch.full((ka,), float(init_gate)))
        self.ffn_gates = nn.Parameter(torch.full((kf,), float(init_gate)))

        # Low-rank calling-convention pipes initialized at exact identity (U = 0)
        self.attn_U_in: Optional[nn.Parameter] = None
        self.attn_V_in: Optional[nn.Parameter] = None
        self.attn_U_out: Optional[nn.Parameter] = None
        self.attn_V_out: Optional[nn.Parameter] = None
        self.ffn_U_in: Optional[nn.Parameter] = None
        self.ffn_V_in: Optional[nn.Parameter] = None
        self.ffn_U_out: Optional[nn.Parameter] = None
        self.ffn_V_out: Optional[nn.Parameter] = None

        if pipe_rank > 0 and pipe_mode != "none":
            std = 1.0 / math.sqrt(d_model)
            if pipe_mode in ("shared_pin", "shared_paired"):
                self.attn_U_in = nn.Parameter(torch.zeros(d_model, pipe_rank))
                self.attn_V_in = nn.Parameter(torch.randn(d_model, pipe_rank) * std)
                self.ffn_U_in = nn.Parameter(torch.zeros(d_model, pipe_rank))
                self.ffn_V_in = nn.Parameter(torch.randn(d_model, pipe_rank) * std)
            if pipe_mode in ("shared_pout", "shared_paired"):
                self.attn_U_out = nn.Parameter(torch.zeros(d_model, pipe_rank))
                self.attn_V_out = nn.Parameter(torch.randn(d_model, pipe_rank) * std)
                self.ffn_U_out = nn.Parameter(torch.zeros(d_model, pipe_rank))
                self.ffn_V_out = nn.Parameter(torch.randn(d_model, pipe_rank) * std)
            if pipe_mode in ("fused_edge_pin", "fused_edge_paired"):
                self.attn_U_in = nn.Parameter(torch.zeros(ka, d_model, pipe_rank))
                self.attn_V_in = nn.Parameter(torch.randn(ka, d_model, pipe_rank) * std)
                self.ffn_U_in = nn.Parameter(torch.zeros(kf, d_model, pipe_rank))
                self.ffn_V_in = nn.Parameter(torch.randn(kf, d_model, pipe_rank) * std)
            if pipe_mode == "fused_edge_paired":
                self.attn_U_out = nn.Parameter(torch.zeros(ka, d_model, pipe_rank))
                self.attn_V_out = nn.Parameter(torch.randn(ka, d_model, pipe_rank) * std)
                self.ffn_U_out = nn.Parameter(torch.zeros(kf, d_model, pipe_rank))
                self.ffn_V_out = nn.Parameter(torch.randn(kf, d_model, pipe_rank) * std)


class GPT2StoredTopology(nn.Module):
    """Complete execution graph over a shared GPT-2 Atomic Core."""

    def __init__(self, slots: List[DepthSlotTopology], ln_f: nn.LayerNorm):
        super().__init__()
        self.slots = nn.ModuleList(slots)
        self.ln_f = ln_f

    @property
    def n_depths(self) -> int:
        return len(self.slots)


class PretrainedCSTGPT2(nn.Module):
    """Pretrained GPT-2 decomposed into a flat Atomic Core + named Stored Topologies."""

    def __init__(
        self,
        vocab_size: int,
        n_positions: int,
        d_model: int,
        d_head: int,
        d_slice: int,
        attn_pool: PretrainedAtomicAttnPool,
        ffn_pool: PretrainedAtomicFFNPool,
        base_topology: GPT2StoredTopology,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_positions = n_positions
        self.d_model = d_model
        self.d_head = d_head
        self.d_slice = d_slice

        self.wte = nn.Embedding(vocab_size, d_model)
        self.wpe = nn.Embedding(n_positions, d_model)
        self.attn_pool = attn_pool
        self.ffn_pool = ffn_pool
        self.topologies = nn.ModuleDict({"base": base_topology})

        self._frozen_snapshot: Optional[Dict[str, torch.Tensor]] = None

    @classmethod
    def from_hf_gpt2(
        cls,
        hf_model: Optional[nn.Module] = None,
        model_name: str = "gpt2",
        n_slices_per_layer: int = 12,
        pipe_mode: str = "none",
        pipe_rank: int = 0,
    ) -> "PretrainedCSTGPT2":
        if hf_model is None:
            hf_model = AutoModelForCausalLM.from_pretrained(model_name)

        cfg = hf_model.config
        d = cfg.n_embd
        L = cfg.n_layer
        H = cfg.n_head
        d_head = d // H
        d_ff = cfg.n_inner if cfg.n_inner is not None else 4 * d
        assert d_ff % n_slices_per_layer == 0
        d_slice = d_ff // n_slices_per_layer

        attn_pool = PretrainedAtomicAttnPool(L * H, d, d_head)
        ffn_pool = PretrainedAtomicFFNPool(L * n_slices_per_layer, d, d_slice)

        slots: List[DepthSlotTopology] = []
        with torch.no_grad():
            for l in range(L):
                blk = hf_model.transformer.h[l]
                # Attention weights (HF Conv1D stores [in, out])
                W_qkv = blk.attn.c_attn.weight.data  # [d, 3d]
                b_qkv = blk.attn.c_attn.bias.data  # [3d]
                W_q, W_k, W_v = W_qkv.split(d, dim=1)
                b_q, b_k, b_v = b_qkv.split(d, dim=0)
                W_o = blk.attn.c_proj.weight.data  # [d, d]
                b_o = blk.attn.c_proj.bias.data  # [d]

                a_start = l * H
                a_end = (l + 1) * H
                attn_pool.W_q.data[a_start:a_end].copy_(W_q.view(d, H, d_head).permute(1, 0, 2))
                attn_pool.b_q.data[a_start:a_end].copy_(b_q.view(H, d_head))
                attn_pool.W_k.data[a_start:a_end].copy_(W_k.view(d, H, d_head).permute(1, 0, 2))
                attn_pool.b_k.data[a_start:a_end].copy_(b_k.view(H, d_head))
                attn_pool.W_v.data[a_start:a_end].copy_(W_v.view(d, H, d_head).permute(1, 0, 2))
                attn_pool.b_v.data[a_start:a_end].copy_(b_v.view(H, d_head))
                attn_pool.W_o.data[a_start:a_end].copy_(W_o.view(H, d_head, d))

                # FFN weights
                W_up = blk.mlp.c_fc.weight.data  # [d, d_ff]
                b_up = blk.mlp.c_fc.bias.data  # [d_ff]
                W_dn = blk.mlp.c_proj.weight.data  # [d_ff, d]
                b_dn = blk.mlp.c_proj.bias.data  # [d]

                f_start = l * n_slices_per_layer
                f_end = (l + 1) * n_slices_per_layer
                ffn_pool.W_up.data[f_start:f_end].copy_(
                    W_up.view(d, n_slices_per_layer, d_slice).permute(1, 0, 2)
                )
                ffn_pool.b_up.data[f_start:f_end].copy_(b_up.view(n_slices_per_layer, d_slice))
                ffn_pool.W_down.data[f_start:f_end].copy_(W_dn.view(n_slices_per_layer, d_slice, d))

                slot = DepthSlotTopology(
                    d_model=d,
                    attn_unit_ids=list(range(a_start, a_end)),
                    ffn_unit_ids=list(range(f_start, f_end)),
                    pipe_mode=pipe_mode,
                    pipe_rank=pipe_rank,
                    init_gate=1.0,
                    ln_eps=cfg.layer_norm_epsilon,
                )
                slot.ln_1.weight.data.copy_(blk.ln_1.weight.data)
                slot.ln_1.bias.data.copy_(blk.ln_1.bias.data)
                slot.ln_2.weight.data.copy_(blk.ln_2.weight.data)
                slot.ln_2.bias.data.copy_(blk.ln_2.bias.data)
                slot.attn_out_bias.data.copy_(b_o)
                slot.ffn_out_bias.data.copy_(b_dn)
                slots.append(slot)

            ln_f = nn.LayerNorm(d, eps=cfg.layer_norm_epsilon)
            ln_f.weight.data.copy_(hf_model.transformer.ln_f.weight.data)
            ln_f.bias.data.copy_(hf_model.transformer.ln_f.bias.data)

            base_topo = GPT2StoredTopology(slots, ln_f)
            cst = cls(
                vocab_size=cfg.vocab_size,
                n_positions=cfg.n_positions,
                d_model=d,
                d_head=d_head,
                d_slice=d_slice,
                attn_pool=attn_pool,
                ffn_pool=ffn_pool,
                base_topology=base_topo,
            )
            cst.wte.weight.data.copy_(hf_model.transformer.wte.weight.data)
            cst.wpe.weight.data.copy_(hf_model.transformer.wpe.weight.data)

        return cst

    def freeze_core_and_base(self) -> None:
        """Freeze embeddings, Core pools, and base topology, and snapshot for bit-exact safety."""
        for p in self.wte.parameters():
            p.requires_grad = False
        for p in self.wpe.parameters():
            p.requires_grad = False
        for p in self.attn_pool.parameters():
            p.requires_grad = False
        for p in self.ffn_pool.parameters():
            p.requires_grad = False
        for p in self.topologies["base"].parameters():
            p.requires_grad = False

        snap: Dict[str, torch.Tensor] = {}
        for name, p in self.named_parameters():
            if not p.requires_grad:
                snap[name] = p.detach().clone()
        self._frozen_snapshot = snap

    @torch.no_grad()
    def restore_frozen(self) -> None:
        """Guard against AdamW weight decay drifting any frozen weights."""
        if self._frozen_snapshot is None:
            return
        params = dict(self.named_parameters())
        for name, val in self._frozen_snapshot.items():
            if name in params:
                params[name].data.copy_(val)

    def add_depth_extended_topology(
        self,
        name: str,
        extra_layer_schedule: Sequence[int],
        pipe_mode: str = "shared_pin",
        pipe_rank: int = 16,
        insert_after_layer: Optional[int] = None,
        init_extra_gate: float = 0.0,
        adapt_base_slots: bool = True,
    ) -> GPT2StoredTopology:
        """Create a new stored topology that reuses frozen Core units at L' = L + len(extra) depths.

        extra_layer_schedule: list of base layer indices (0..L-1) whose Core units are re-invoked
                              at the extra virtual depth slots (e.g., [4,5,6,7,8,9,10,11] to loop).
        insert_after_layer: if None, extra slots are appended before ln_f (or interleaved if specified).
                            If int k, extra slots are inserted immediately after base depth k.
        """
        base: GPT2StoredTopology = self.topologies["base"]
        L = base.n_depths
        new_slots: List[DepthSlotTopology] = []

        def _clone_slot(src_idx: int, is_extra: bool) -> DepthSlotTopology:
            src: DepthSlotTopology = base.slots[src_idx]
            pm = pipe_mode if (is_extra or adapt_base_slots) else "none"
            pr = pipe_rank if (is_extra or adapt_base_slots) else 0
            slot = DepthSlotTopology(
                d_model=self.d_model,
                attn_unit_ids=src.attn_unit_ids.tolist(),
                ffn_unit_ids=src.ffn_unit_ids.tolist(),
                pipe_mode=pm,
                pipe_rank=pr,
                init_gate=init_extra_gate if is_extra else 1.0,
                ln_eps=src.ln_1.eps,
            )
            with torch.no_grad():
                slot.ln_1.weight.data.copy_(src.ln_1.weight.data)
                slot.ln_1.bias.data.copy_(src.ln_1.bias.data)
                slot.ln_2.weight.data.copy_(src.ln_2.weight.data)
                slot.ln_2.bias.data.copy_(src.ln_2.bias.data)
                if not is_extra:
                    slot.attn_out_bias.data.copy_(src.attn_out_bias.data)
                    slot.ffn_out_bias.data.copy_(src.ffn_out_bias.data)
                else:
                    # Zero-init bias on extra virtual depths so step-0 is exact identity
                    slot.attn_out_bias.data.zero_()
                    slot.ffn_out_bias.data.zero_()
            return slot

        if insert_after_layer is None:
            insert_after_layer = L - 1

        for l in range(L):
            new_slots.append(_clone_slot(l, is_extra=False))
            if l == insert_after_layer:
                for src_idx in extra_layer_schedule:
                    new_slots.append(_clone_slot(src_idx, is_extra=True))

        ln_f = copy.deepcopy(base.ln_f)
        topo = GPT2StoredTopology(new_slots, ln_f)
        self.topologies[name] = topo
        return topo

    def forward_hidden(self, input_ids: torch.Tensor, topology: str = "base") -> torch.Tensor:
        B, T = input_ids.shape
        pos = torch.arange(T, device=input_ids.device).unsqueeze(0)
        x = self.wte(input_ids) + self.wpe(pos)
        topo: GPT2StoredTopology = self.topologies[topology]
        for slot in topo.slots:
            h1 = slot.ln_1(x)
            x = x + self.attn_pool.forward_depth(
                h1,
                slot.attn_unit_ids,
                slot.attn_gates,
                pipe_mode=slot.pipe_mode,
                U_in=slot.attn_U_in,
                V_in=slot.attn_V_in,
                U_out=slot.attn_U_out,
                V_out=slot.attn_V_out,
                out_bias=slot.attn_out_bias,
            )
            h2 = slot.ln_2(x)
            x = x + self.ffn_pool.forward_depth(
                h2,
                slot.ffn_unit_ids,
                slot.ffn_gates,
                pipe_mode=slot.pipe_mode,
                U_in=slot.ffn_U_in,
                V_in=slot.ffn_V_in,
                U_out=slot.ffn_U_out,
                V_out=slot.ffn_V_out,
                out_bias=slot.ffn_out_bias,
            )
        return topo.ln_f(x)

    def forward(self, input_ids: torch.Tensor, topology: str = "base") -> torch.Tensor:
        h = self.forward_hidden(input_ids, topology=topology)
        return F.linear(h, self.wte.weight)

    def count_body_params(self, topology: str = "base") -> Dict[str, int]:
        """Count Transformer body params (excluding tied wte/wpe embeddings)."""
        core_attn = sum(p.numel() for p in self.attn_pool.parameters())
        core_ffn = sum(p.numel() for p in self.ffn_pool.parameters())
        topo_p = sum(p.numel() for p in self.topologies[topology].parameters())
        return {
            "core_attn": core_attn,
            "core_ffn": core_ffn,
            "core_total": core_attn + core_ffn,
            "topo_total": topo_p,
            "body_total": core_attn + core_ffn + topo_p,
        }


class LoRALinearConv1D(nn.Module):
    """Wraps HF GPT-2 Conv1D ([in, out]) with standard LoRA (A: [in, r], B: [r, out])."""

    def __init__(self, base_conv1d: nn.Module, rank: int, alpha: float = 16.0):
        super().__init__()
        self.base = base_conv1d
        for p in self.base.parameters():
            p.requires_grad = False
        in_f, out_f = base_conv1d.weight.shape
        self.rank = rank
        self.scale = alpha / float(rank)
        self.A = nn.Parameter(torch.randn(in_f, rank) * (1.0 / math.sqrt(in_f)))
        self.B = nn.Parameter(torch.zeros(rank, out_f))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + ((x @ self.A) @ self.B) * self.scale


def inject_gpt2_lora(
    hf_model: nn.Module,
    rank: int = 16,
    alpha: float = 32.0,
    include_mlp: bool = True,
    train_ln: bool = True,
) -> nn.Module:
    """Return a deep copy of HF GPT-2 with frozen base weights and LoRA adapters."""
    m = copy.deepcopy(hf_model)
    for p in m.parameters():
        p.requires_grad = False
    for blk in m.transformer.h:
        blk.attn.c_attn = LoRALinearConv1D(blk.attn.c_attn, rank=rank, alpha=alpha)
        blk.attn.c_proj = LoRALinearConv1D(blk.attn.c_proj, rank=rank, alpha=alpha)
        if include_mlp:
            blk.mlp.c_fc = LoRALinearConv1D(blk.mlp.c_fc, rank=rank, alpha=alpha)
            blk.mlp.c_proj = LoRALinearConv1D(blk.mlp.c_proj, rank=rank, alpha=alpha)
        if train_ln:
            for p in blk.ln_1.parameters():
                p.requires_grad = True
            for p in blk.ln_2.parameters():
                p.requires_grad = True
    if train_ln:
        for p in m.transformer.ln_f.parameters():
            p.requires_grad = True
    return m
