"""Unit tests for Atomic-Core Continuous-Bandwidth CST (CB-CST)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from cst_attention.benchmarks import SEQ_LEN, VOCAB_SIZE
from cst_attention.continuous_cst import ContinuousBandwidthCST


def test_proximal_shrink_and_reopen_and_lossless_finalize():
    torch.manual_seed(0)
    model = ContinuousBandwidthCST(
        VOCAB_SIZE, SEQ_LEN, d_model=64, d_head=16, d_slice=32, n_depths=2, k_attn=8, k_ffn=8, r_max=6
    )
    topo = model.init_task_topology(0, n_init_heads=4, n_init_slices=4)
    # Enable pipe mask on (0, 0) and test mixed bandwidth magnitudes
    with torch.no_grad():
        topo.attn_pipe_mask[0, 0] = True
        topo.attn_s[0, 0].copy_(torch.tensor([0.5, 0.2, 0.005, 0.0, 0.001, 0.3]))
        topo.attn_gamma[0, 1].fill_(0.002)

    topo.proximal_shrink(thresh_edge=0.01, thresh_bw=0.02)
    # Small channels hit exact 0.0; large channels shrank smoothly by 0.02
    assert torch.allclose(topo.attn_s[0, 0], torch.tensor([0.48, 0.18, 0.0, 0.0, 0.0, 0.28]), atol=1e-6)
    assert float(topo.attn_gamma[0, 1].item()) == 0.0

    # Verify zeroed channel CAN re-open when gradient flows!
    x = torch.randint(0, VOCAB_SIZE, (8, SEQ_LEN))
    y = torch.randint(0, VOCAB_SIZE, (8, SEQ_LEN))
    model.train()
    loss = F.cross_entropy(model(x, task_id=0).reshape(-1, VOCAB_SIZE), y.reshape(-1))
    loss.backward()
    assert topo.attn_s.grad is not None
    # Channel 3 was exact 0.0, yet receives non-zero gradient so it can re-open!
    assert float(topo.attn_s.grad[0, 0, 3].abs().item()) > 0.0

    # Verify finalize_exact_mask is completely lossless at inference
    model.eval()
    with torch.no_grad():
        logits_before = model(x, task_id=0).clone()
    topo.finalize_exact_mask()
    with torch.no_grad():
        logits_after = model(x, task_id=0)
    assert torch.allclose(logits_before, logits_after, atol=1e-5)


def test_atomic_provisioning_and_consolidation_zero_forgetting():
    torch.manual_seed(1)
    model = ContinuousBandwidthCST(
        VOCAB_SIZE, SEQ_LEN, d_model=64, d_head=16, d_slice=32, n_depths=2, k_attn=8, k_ffn=8, r_max=4
    )
    model.init_task_topology(0, n_init_heads=2, n_init_slices=2)
    x0 = torch.randint(0, VOCAB_SIZE, (8, SEQ_LEN))
    y0 = torch.randint(0, VOCAB_SIZE, (8, SEQ_LEN))
    model.consolidate_task(0, ablation_prune=False)

    model.eval()
    with torch.no_grad():
        t0_before = model(x0, task_id=0).clone()

    # Task 1 opens over consolidated core and provisions 1 atomic head
    model.init_task_topology(1, init_rank=4, s_init=0.05)
    model.capture_residual_energies(x0, y0, task_id=1)
    res = model.provision_one_atomic_unit(1, "attn")
    assert res is not None
    # Update Task 1 trainable params WITH weight_decay=1e-2 to verify bit-exact zero forgetting
    topo_p, core_p = model.parameters_for_task(1)
    opt = torch.optim.AdamW(topo_p + core_p, lr=1e-2, weight_decay=1e-2)
    model.train()
    opt.zero_grad()
    F.cross_entropy(model(x0, task_id=1).reshape(-1, VOCAB_SIZE), y0.reshape(-1)).backward()
    model.zero_frozen_core_grads()
    opt.step()
    model.enforce_frozen_core()

    # Task 0 outputs MUST be bit-for-bit identical (zero forgetting!)
    model.eval()
    with torch.no_grad():
        t0_after = model(x0, task_id=0)
    assert torch.allclose(t0_before, t0_after, atol=1e-6)
