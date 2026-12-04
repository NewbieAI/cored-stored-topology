"""Unit tests for exact GPT-2 -> CST conversion, algebraic fusion, and zero forgetting."""

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from cst_attention.pretrained_cst import PretrainedCSTGPT2


def test_exact_gpt2_conversion():
    torch.manual_seed(0)
    hf = AutoModelForCausalLM.from_pretrained("gpt2").eval()
    cst = PretrainedCSTGPT2.from_hf_gpt2(hf, n_slices_per_layer=12).eval()

    x = torch.randint(0, 50257, (2, 32))
    with torch.no_grad():
        logits_hf = hf(x).logits
        logits_cst = cst(x, topology="base")

    diff = (logits_hf - logits_cst).abs().max().item()
    assert diff < 1e-4, f"GPT-2 -> CST mismatch: max_abs_diff={diff}"

    # Verify body param count matches HF GPT-2 transformer blocks
    hf_body = sum(p.numel() for p in hf.transformer.h.parameters()) + sum(
        p.numel() for p in hf.transformer.ln_f.parameters()
    )
    cst_counts = cst.count_body_params("base")
    # CST has 12*12*2 = 288 extra scalar gates vs HF
    assert cst_counts["body_total"] == hf_body + 288


def test_fused_edge_algebraic_equivalence():
    torch.manual_seed(1)
    hf = AutoModelForCausalLM.from_pretrained("gpt2").eval().double()
    cst = PretrainedCSTGPT2.from_hf_gpt2(
        hf, n_slices_per_layer=6, pipe_mode="fused_edge_paired", pipe_rank=4
    ).eval().double()

    # Fill non-zero random U_in, V_in, U_out, V_out on slot 0
    slot = cst.topologies["base"].slots[0]
    with torch.no_grad():
        slot.attn_U_in.normal_(0, 0.05)
        slot.attn_V_in.normal_(0, 0.05)
        slot.attn_U_out.normal_(0, 0.05)
        slot.attn_V_out.normal_(0, 0.05)
        slot.ffn_U_in.normal_(0, 0.05)
        slot.ffn_V_in.normal_(0, 0.05)
        slot.ffn_U_out.normal_(0, 0.05)
        slot.ffn_V_out.normal_(0, 0.05)

        h = torch.randn(2, 16, 768, dtype=torch.float64)

        # Fused attention
        y_fused = cst.attn_pool.forward_depth(
            h,
            slot.attn_unit_ids,
            slot.attn_gates,
            pipe_mode="fused_edge_paired",
            U_in=slot.attn_U_in,
            V_in=slot.attn_V_in,
            U_out=slot.attn_U_out,
            V_out=slot.attn_V_out,
            out_bias=slot.attn_out_bias,
        )

        # Explicit naive per-head materialization
        y_naive = torch.zeros_like(h)
        for idx, u in enumerate(slot.attn_unit_ids.tolist()):
            h_i = h + (h @ slot.attn_V_in[idx]) @ slot.attn_U_in[idx].T
            q = (h_i @ cst.attn_pool.W_q[u] + cst.attn_pool.b_q[u]).unsqueeze(1)
            k = (h_i @ cst.attn_pool.W_k[u] + cst.attn_pool.b_k[u]).unsqueeze(1)
            v = (h_i @ cst.attn_pool.W_v[u] + cst.attn_pool.b_v[u]).unsqueeze(1)
            ao = F.scaled_dot_product_attention(q, k, v, is_causal=True).squeeze(1) * slot.attn_gates[idx]
            yi = ao @ cst.attn_pool.W_o[u]
            yi = yi + (yi @ slot.attn_V_out[idx]) @ slot.attn_U_out[idx].T
            y_naive = y_naive + yi
        y_naive = y_naive + slot.attn_out_bias

        rel_a = (y_fused - y_naive).abs().max().item() / (y_naive.abs().max().item() + 1e-8)
        assert rel_a < 1e-11, f"Fused attention rel mismatch: {rel_a}"

        # Fused FFN
        f_fused = cst.ffn_pool.forward_depth(
            h,
            slot.ffn_unit_ids,
            slot.ffn_gates,
            pipe_mode="fused_edge_paired",
            U_in=slot.ffn_U_in,
            V_in=slot.ffn_V_in,
            U_out=slot.ffn_U_out,
            V_out=slot.ffn_V_out,
            out_bias=slot.ffn_out_bias,
        )
        f_naive = torch.zeros_like(h)
        for idx, u in enumerate(slot.ffn_unit_ids.tolist()):
            h_i = h + (h @ slot.ffn_V_in[idx]) @ slot.ffn_U_in[idx].T
            pre = h_i @ cst.ffn_pool.W_up[u] + cst.ffn_pool.b_up[u]
            act = F.gelu(pre, approximate="tanh") * slot.ffn_gates[idx]
            yi = act @ cst.ffn_pool.W_down[u]
            yi = yi + (yi @ slot.ffn_V_out[idx]) @ slot.ffn_U_out[idx].T
            f_naive = f_naive + yi
        f_naive = f_naive + slot.ffn_out_bias

        rel_f = (f_fused - f_naive).abs().max().item() / (f_naive.abs().max().item() + 1e-8)
        assert rel_f < 1e-11, f"Fused FFN rel mismatch: {rel_f}"


def test_depth_extension_zero_init_and_zero_forgetting():
    torch.manual_seed(2)
    hf = AutoModelForCausalLM.from_pretrained("gpt2").eval()
    cst = PretrainedCSTGPT2.from_hf_gpt2(hf, n_slices_per_layer=6).eval()
    cst.freeze_core_and_base()

    cst.add_depth_extended_topology(
        "ext24",
        extra_layer_schedule=list(range(12)),
        pipe_mode="shared_pin",
        pipe_rank=8,
        insert_after_layer=11,
        init_extra_gate=0.0,
    )
    assert cst.topologies["ext24"].n_depths == 24

    x = torch.randint(0, 50257, (2, 16))
    with torch.no_grad():
        base_before = cst(x, topology="base")
        ext_step0 = cst(x, topology="ext24")
    assert (base_before - ext_step0).abs().max().item() < 1e-4

    # Train ext24 with aggressive AdamW weight decay
    opt = torch.optim.AdamW(
        [p for p in cst.topologies["ext24"].parameters() if p.requires_grad],
        lr=1e-2,
        weight_decay=0.1,
    )
    for _ in range(3):
        opt.zero_grad()
        logits = cst(x, topology="ext24")
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1))
        loss.backward()
        opt.step()
        cst.restore_frozen()

    with torch.no_grad():
        base_after = cst(x, topology="base")
    assert (base_before - base_after).abs().max().item() == 0.0


def test_decoupled_qkv_pipe_algebraic_fusion():
    """Verify exact post-LN algebraic fusion for Decoupled Calling-Convention Pipes (P_Q, P_K, P_V)."""
    torch.manual_seed(3)
    B, T, d, r = 2, 16, 64, 8
    h = torch.randn(B, T, d, dtype=torch.float64)
    W_qkv = torch.randn(d, 3 * d, dtype=torch.float64)
    b_qkv = torch.randn(3 * d, dtype=torch.float64)
    W_q, W_k, W_v = W_qkv.split(d, dim=1)
    b_q, b_k, b_v = b_qkv.split(d, dim=0)

    U_q, V_q = torch.randn(d, r, dtype=torch.float64) * 0.1, torch.randn(d, r, dtype=torch.float64) * 0.1
    U_k, V_k = torch.randn(d, r, dtype=torch.float64) * 0.1, torch.randn(d, r, dtype=torch.float64) * 0.1
    U_v, V_v = torch.randn(d, r, dtype=torch.float64) * 0.1, torch.randn(d, r, dtype=torch.float64) * 0.1

    # Explicit residual-space input pipes: (h + (h V_*) U_*^T) W_* + b_*
    q_exp = (h + (h @ V_q) @ U_q.T) @ W_q + b_q
    k_exp = (h + (h @ V_k) @ U_k.T) @ W_k + b_k
    v_exp = (h + (h @ V_v) @ U_v.T) @ W_v + b_v
    qkv_exp = torch.cat([q_exp, k_exp, v_exp], dim=-1)

    # Algebraically fused: h W_qkv + b_qkv + cat[(h V_*) (U_*^T W_*)]
    qkv_fused = h @ W_qkv + b_qkv + torch.cat(
        [
            (h @ V_q) @ (U_q.T @ W_q),
            (h @ V_k) @ (U_k.T @ W_k),
            (h @ V_v) @ (U_v.T @ W_v),
        ],
        dim=-1,
    )

    rel = (qkv_fused - qkv_exp).abs().max().item() / (qkv_exp.abs().max().item() + 1e-8)
    assert rel < 1e-11, f"Decoupled QKV pipe algebraic fusion mismatch: rel={rel}"
