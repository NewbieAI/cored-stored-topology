"""Unit and mechanical verification tests for DA-CST."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from cst_attention.baselines import (
    AdapterTransformer,
    LoopedTransformer,
    OnlineEWC,
    SoftMoETransformer,
    StandardTransformer,
)
from cst_attention.benchmarks import (
    SEQ_LEN,
    VOCAB_SIZE,
    make_suite_a_datasets,
    make_suite_c_control_dataset,
)
from cst_attention.cst_model import DACSTTransformer
from cst_attention.dream import (
    DreamConfig,
    DreamReport,
    bootstrap_topology_from_consolidated,
    dream_conflict_mitosis,
    dream_procrustes_dedup,
    dream_scout_and_bandwidth,
)


def test_benchmarks_shapes_and_nontriviality():
    suite_a = make_suite_a_datasets(n_train=64, n_val=32)
    assert len(suite_a) == 8
    outputs = []
    for tid, (tr, va, spec) in suite_a.items():
        x, y = tr.tensors
        assert x.shape == (64, SEQ_LEN)
        assert y.shape == (64, SEQ_LEN)
        assert (x != y).float().mean().item() > 0.5
        outputs.append(y)
    # Control task
    tr_c, va_c = make_suite_c_control_dataset(n_train=64, n_val=32)
    assert tr_c.tensors[0].shape == (64, SEQ_LEN)
    assert va_c.tensors[1].shape == (32, SEQ_LEN)


def test_dream_scout_discovers_matching_core_module():
    torch.manual_seed(0)
    model = DACSTTransformer(VOCAB_SIZE, SEQ_LEN, d_model=64, n_heads=4, d_ff=128, n_depths=2, k_attn=4, k_ffn=4)
    model.init_topology_fresh(0, mode="empty_scout")
    # Mark FFN slot 2 as consolidated
    model.ffn_status[2] = "consolidated"

    # Populate dream buffer at depth 0 where desired residual exactly equals ffn_core[2](x)
    x = torch.randn(16, SEQ_LEN, 64)
    with torch.no_grad():
        target_delta = model.ffn_core[2](x)
    model.dream_buffer.push("ffn", 0, x, target_delta)

    cfg = DreamConfig(enable_scout=True, scout_threshold=0.2, enable_bandwidth_adapt=False)
    rep = DreamReport()
    dream_scout_and_bandwidth(model, 0, cfg, rep, allow_consolidated_only=True)

    assert len(rep.scouts_opened) == 1
    kind, depth, core_idx, score = rep.scouts_opened[0]
    assert kind == "ffn" and depth == 0 and core_idx == 2 and score > 0.95
    assert model.get_topology(0).ffn_edges[0][2].is_open


def test_dream_conflict_mitosis_splits_opposing_call_sites():
    torch.manual_seed(1)
    model = DACSTTransformer(VOCAB_SIZE, SEQ_LEN, d_model=64, n_heads=4, d_ff=128, n_depths=2, k_attn=4, k_ffn=4)
    model.init_topology_fresh(0, mode="shared_start", n_init_core=1)

    # Inject identical input x with exact opposing residuals at depth 0 vs depth 1 -> cos = -1.0
    x = torch.randn(16, SEQ_LEN, 64)
    delta = torch.randn(16, SEQ_LEN, 64)
    model.dream_buffer.push("ffn", 0, x, delta)
    model.dream_buffer.push("ffn", 1, x, -delta)

    cfg = DreamConfig(enable_mitosis=True, conflict_cosine_threshold=-0.1)
    rep = DreamReport()
    dream_conflict_mitosis(model, 0, cfg, rep)

    assert len(rep.mitosis_splits) == 1
    kind, old_k, new_k, cos_val = rep.mitosis_splits[0]
    assert kind == "ffn" and old_k == 0 and new_k == 1 and cos_val < -0.9
    topo = model.get_topology(0)
    # Depth 0 and Depth 1 should now point to different core modules
    open_d0 = [k for k, e in enumerate(topo.ffn_edges[0]) if e.is_open]
    open_d1 = [k for k, e in enumerate(topo.ffn_edges[1]) if e.is_open]
    assert open_d0 != open_d1


def test_dream_procrustes_dedup_merges_duplicate_module():
    torch.manual_seed(2)
    model = DACSTTransformer(VOCAB_SIZE, SEQ_LEN, d_model=64, n_heads=4, d_ff=128, n_depths=2, k_attn=4, k_ffn=4)
    model.init_topology_fresh(0, mode="diagonal", n_init_core=2)

    # Make ffn_core[1] an exact copy of ffn_core[0]
    model.ffn_core[1].load_state_dict(model.ffn_core[0].state_dict())
    x = torch.randn(32, SEQ_LEN, 64)
    d = torch.randn(32, SEQ_LEN, 64)
    model.dream_buffer.push("ffn", 0, x, d)
    model.dream_buffer.push("ffn", 1, x, d)

    cfg = DreamConfig(enable_dedup=True, dedup_proc_threshold=0.15, dedup_verify_threshold=0.15)
    rep = DreamReport()
    dream_procrustes_dedup(model, 0, cfg, rep, ignore_age=True)

    assert len(rep.merges) == 1
    kind, src, dst, err = rep.merges[0]
    assert kind == "ffn" and err < 1e-4
    assert model.ffn_status[src] == "dormant"
    # Both depths now reuse dst
    topo = model.get_topology(0)
    assert topo.ffn_edges[0][dst].is_open and topo.ffn_edges[1][dst].is_open


def test_empty_scout_bootstrap_and_baselines_forward():
    torch.manual_seed(3)
    x = torch.randint(0, VOCAB_SIZE, (8, SEQ_LEN))
    y = torch.randint(0, VOCAB_SIZE, (8, SEQ_LEN))

    cst = DACSTTransformer(VOCAB_SIZE, SEQ_LEN, d_model=64, n_heads=4, d_ff=128, n_depths=3, k_attn=4, k_ffn=4)
    cst.init_topology_fresh(0, mode="diagonal", n_init_core=2)
    cst.consolidate_active_core()
    cst.init_topology_fresh(1, mode="empty_scout")
    rep = bootstrap_topology_from_consolidated(cst, 1, x, y, DreamConfig(), top_k_per_depth=1)
    assert len(rep.scouts_opened) > 0
    out = cst(x, task_id=1)
    assert out.shape == (8, SEQ_LEN, VOCAB_SIZE)

    for cls in (StandardTransformer, LoopedTransformer, SoftMoETransformer, AdapterTransformer):
        m = cls(VOCAB_SIZE, SEQ_LEN, d_model=64, n_heads=4, d_ff=128, n_depths=3)
        o = m(x, task_id=0)
        assert o.shape == (8, SEQ_LEN, VOCAB_SIZE)
