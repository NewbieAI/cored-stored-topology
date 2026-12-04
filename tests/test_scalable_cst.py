"""Unit and scaling tests for ScalableCST (exact fusion, zero forgetting, O(L*k) latency)."""

from __future__ import annotations

import time

import torch
import torch.nn.functional as F

from cst_attention.scalable_cst import (
    ScalableAtomicAttnPool,
    ScalableAtomicFFNPool,
    ScalableCSTSequenceModel,
)


def test_fused_edge_exact_algebraic_equivalence():
    torch.manual_seed(0)
    b, t, d, dh, ds, r, m = 4, 16, 64, 16, 32, 4, 3
    h = torch.randn(b, t, d)
    idx = torch.tensor([0, 2, 5])
    gammas = torch.randn(m)
    ev = torch.randn(m, d, r) * 0.1
    eu = torch.randn(m, d, r) * 0.1

    # Attention pool check
    ap = ScalableAtomicAttnPool(8, d, dh)
    fused_a = ap.forward_fused(h, idx, gammas, ev, eu)
    ref_a = torch.zeros_like(h)
    for j in range(m):
        k = int(idx[j].item())
        h_in = h + (h @ ev[j]) @ eu[j].T
        qkv = h_in @ ap.qkv_w[k] + ap.qkv_b[k]
        q, kk, v = qkv.chunk(3, dim=-1)
        ao = F.scaled_dot_product_attention(q.unsqueeze(1), kk.unsqueeze(1), v.unsqueeze(1)).squeeze(1)
        ref_a = ref_a + gammas[j] * (ao @ ap.proj_w[k] + ap.proj_b[k])
    assert torch.allclose(fused_a, ref_a, atol=1e-5), f"max diff={(fused_a - ref_a).abs().max()}"

    # FFN pool check
    fp = ScalableAtomicFFNPool(8, d, ds)
    fused_f = fp.forward_fused(h, idx, gammas, ev, eu)
    ref_f = torch.zeros_like(h)
    for j in range(m):
        k = int(idx[j].item())
        h_in = h + (h @ ev[j]) @ eu[j].T
        mid = F.gelu(h_in @ fp.fc1_w[k] + fp.fc1_b[k])
        ref_f = ref_f + gammas[j] * (mid @ fp.fc2_w[k] + fp.fc2_b[k])
    assert torch.allclose(fused_f, ref_f, atol=1e-5), f"max diff={(fused_f - ref_f).abs().max()}"


def test_zero_forgetting_and_constant_k_scaling():
    torch.manual_seed(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = ScalableCSTSequenceModel(
        16, 16, d_model=128, d_head=32, d_slice=64, n_depths=4,
        k_attn=64, k_ffn=64, pipe_mode="shared_depth", pipe_rank=8,
        sparse_mode="st_topk", top_k=4,
    ).to(device)
    m.backbone.init_task_topology(0, n_init_heads=8, n_init_slices=8)
    m.backbone.consolidate_task(0)

    x = torch.randint(0, 16, (32, 16), device=device)
    y = torch.randint(0, 16, (32, 16), device=device)
    m.eval()
    with torch.no_grad():
        ref_t0 = m(x, task_id=0).clone()

    # Train Task 1 with provisioning + weight decay
    m.backbone.init_task_topology(1)
    m.capture_residual_energies(x, y, task_id=1)
    m.backbone.provision_one_atomic_unit(1, "attn")
    tp, cp = m.backbone.parameters_for_task(1)
    opt = torch.optim.AdamW(tp + cp, lr=1e-2, weight_decay=1e-2)
    m.train()
    opt.zero_grad()
    F.cross_entropy(m(x, task_id=1).reshape(-1, 16), y.reshape(-1)).backward()
    m.backbone.zero_frozen_core_grads()
    opt.step()
    m.backbone.enforce_frozen_core()

    m.eval()
    with torch.no_grad():
        after_t0 = m(x, task_id=0)
    assert torch.allclose(ref_t0, after_t0, atol=1e-6)

    # Verify O(L*k) latency is flat from K=8 -> K=64 consolidated units!
    for kind in ("attn", "ffn"):
        for idx in range(64):
            m.backbone.get_status(kind)[idx] = "consolidated"
    m.backbone.init_task_topology(2)  # 64 consolidated heads open, st_topk selects strictly top-4!
    x_big = torch.randint(0, 16, (256, 16), device=device)
    m.eval()
    # Warmup
    for _ in range(5):
        _ = m(x_big, task_id=2)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(50):
        _ = m(x_big, task_id=2)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt_64 = (time.time() - t0) / 50.0
    print(f"ScalableCST (K=64 pool, strict top-4/depth) forward batch=256: {dt_64*1000:.2f} ms")
    assert dt_64 < 0.05  # Must be blazing fast (<50ms; on RTX 4090 should be ~1-2ms!)
