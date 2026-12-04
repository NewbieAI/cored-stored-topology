"""Experiment 1: Post-Hoc Core Folding of Pretrained GPT-2 (124M) on WikiText-2.

Compresses GPT-2's 12-layer Transformer body (85.05M params) by 50% (~42.5M params)
and compares apples-to-apples at matched parameter & recovery-compute budgets:
  1. GPT2-12L-ZeroShot / GPT2-12L-FT (uncompressed 85.05M reference)
  2. LayerDrop-ShortGPT-6L (drop 6 lowest-influence layers, 42.53M)
  3. WidthPrune-50% (12 layers, top 50% heads + FFN slices per layer, 42.56M)
  4. CoreFold-Layer-NoPin (12 depths over 6 folded Core layers, P_in=I, 42.56M)
  5. CoreFold-Layer-Pin-r32 (12 depths over 6 folded Core layers + shared P_in r=32, 43.74M)
  6. CoreFold-Layer-Pin-Matched (70H/70S folded Core + shared P_in r=32, strictly <=42.56M)
  7. Pipe Mechanism Ablations at matched pipe budget (1.18M):
       - CoreFold-Layer-Pout-r32
       - CoreFold-Layer-Paired-r16
       - CoreFold-Layer-FusedEdge-r4
  8. CoreFold-AtomicCluster-Pin (data-driven cross-depth head/slice clustering, <=42.56M)
  9. CoreFold-FrozenCore-Pin-r32 (0 Core weight updates; train ONLY P_in + LN + gates)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from cst_attention.pretrained_cst import (
    DepthSlotTopology,
    GPT2StoredTopology,
    PretrainedAtomicAttnPool,
    PretrainedAtomicFFNPool,
    PretrainedCSTGPT2,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_wikitext2_blocks(path: str = "data/wikitext2_gpt2.pt", seq_len: int = 256) -> Dict[str, torch.Tensor]:
    raw = torch.load(path, weights_only=True)
    out = {}
    for split, ids in raw.items():
        n = (ids.numel() // seq_len) * seq_len
        out[split] = ids[:n].view(-1, seq_len)
    return out


@torch.no_grad()
def eval_ppl(model: PretrainedCSTGPT2, blocks: torch.Tensor, topology: str = "base", batch_size: int = 32) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for i in range(0, blocks.size(0), batch_size):
        x = blocks[i : i + batch_size].to(DEVICE)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x, topology=topology)
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.size(-1)),
                x[:, 1:].reshape(-1),
                reduction="sum",
            )
        total_loss += float(loss.item())
        total_tokens += x[:, 1:].numel()
    return math.exp(total_loss / total_tokens)


@torch.no_grad()
def profile_pretrained_gpt2(
    cst: PretrainedCSTGPT2, calib_blocks: torch.Tensor
) -> Dict[str, torch.Tensor]:
    """Compute ShortGPT Block Influence per layer and per-head / per-slice output profiles."""
    cst.eval()
    x_ids = calib_blocks[:16].to(DEVICE)  # 16 x 256 = 4096 tokens
    B, T = x_ids.shape
    pos = torch.arange(T, device=DEVICE).unsqueeze(0)
    x = cst.wte(x_ids) + cst.wpe(pos)

    topo = cst.topologies["base"]
    L = topo.n_depths
    layer_bi = torch.zeros(L)
    head_norms = torch.zeros(cst.attn_pool.n_units)
    slice_norms = torch.zeros(cst.ffn_pool.n_units)
    # Compact activation fingerprints (mean-abs + pooled channel signature) for cross-depth clustering
    head_sigs = torch.zeros(cst.attn_pool.n_units, cst.d_model)
    slice_sigs = torch.zeros(cst.ffn_pool.n_units, cst.d_model)

    # Subsample 256 token positions for unit output cosine fingerprints
    sub_idx = torch.linspace(0, B * T - 1, 256, dtype=torch.long, device=DEVICE)

    for l, slot in enumerate(topo.slots):
        x_in = x
        h1 = slot.ln_1(x)
        # Per-head output norm & signature
        a_ids = slot.attn_unit_ids
        W_q = cst.attn_pool.W_q[a_ids]
        b_q = cst.attn_pool.b_q[a_ids]
        W_k = cst.attn_pool.W_k[a_ids]
        b_k = cst.attn_pool.b_k[a_ids]
        W_v = cst.attn_pool.W_v[a_ids]
        b_v = cst.attn_pool.b_v[a_ids]
        W_o = cst.attn_pool.W_o[a_ids]
        K = a_ids.numel()
        BT = B * T
        hf = h1.reshape(BT, cst.d_model)
        q = (hf @ W_q.permute(1, 0, 2).reshape(cst.d_model, K * cst.d_head)).view(B, T, K, cst.d_head) + b_q
        k = (hf @ W_k.permute(1, 0, 2).reshape(cst.d_model, K * cst.d_head)).view(B, T, K, cst.d_head) + b_k
        v = (hf @ W_v.permute(1, 0, 2).reshape(cst.d_model, K * cst.d_head)).view(B, T, K, cst.d_head) + b_v
        ao = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        # ao: [B, K, T, dh]
        for idx in range(K):
            u = int(a_ids[idx].item())
            yi = ao[:, idx].reshape(BT, cst.d_head) @ W_o[idx]  # [BT, d]
            head_norms[u] = yi.norm(dim=-1).mean().cpu()
            # Unit-direction signature across sampled tokens
            head_sigs[u] = yi[sub_idx].abs().mean(dim=0).cpu()

        y_attn = (ao.permute(0, 2, 1, 3).reshape(BT, K * cst.d_head) @ W_o.reshape(K * cst.d_head, cst.d_model)).view(B, T, cst.d_model) + slot.attn_out_bias
        x = x + y_attn

        h2 = slot.ln_2(x)
        f_ids = slot.ffn_unit_ids
        W_up = cst.ffn_pool.W_up[f_ids]
        b_up = cst.ffn_pool.b_up[f_ids]
        W_dn = cst.ffn_pool.W_down[f_ids]
        Kf = f_ids.numel()
        pre = (h2.reshape(BT, cst.d_model) @ W_up.permute(1, 0, 2).reshape(cst.d_model, Kf * cst.d_slice)).view(B, T, Kf, cst.d_slice) + b_up
        act = F.gelu(pre, approximate="tanh")
        for idx in range(Kf):
            u = int(f_ids[idx].item())
            yi = act[:, :, idx].reshape(BT, cst.d_slice) @ W_dn[idx]
            slice_norms[u] = yi.norm(dim=-1).mean().cpu()
            slice_sigs[u] = yi[sub_idx].abs().mean(dim=0).cpu()

        y_ffn = (act.reshape(BT, Kf * cst.d_slice) @ W_dn.reshape(Kf * cst.d_slice, cst.d_model)).view(B, T, cst.d_model) + slot.ffn_out_bias
        x = x + y_ffn

        # ShortGPT Block Influence: 1 - mean cosine(x_in, x_out)
        cos = F.cosine_similarity(x_in.reshape(BT, -1), x.reshape(BT, -1), dim=-1).mean().item()
        layer_bi[l] = 1.0 - cos

    return {
        "layer_bi": layer_bi,
        "head_norms": head_norms,
        "slice_norms": slice_norms,
        "head_sigs": head_sigs,
        "slice_sigs": slice_sigs,
    }


def build_compressed_cst(
    base_cst: PretrainedCSTGPT2,
    kept_attn_ids: List[int],
    kept_ffn_ids: List[int],
    slot_attn_maps: List[List[int]],  # indices into kept_attn_ids
    slot_ffn_maps: List[List[int]],  # indices into kept_ffn_ids
    source_slot_indices: List[int],
    pipe_mode: str = "none",
    pipe_rank: int = 0,
    reused_slots_only_pipes: bool = False,
    reused_depth_mask: Optional[List[bool]] = None,
) -> PretrainedCSTGPT2:
    """Build a compact CST containing ONLY kept Core units and the specified depth topology."""
    d = base_cst.d_model
    a_pool = PretrainedAtomicAttnPool(len(kept_attn_ids), d, base_cst.d_head)
    f_pool = PretrainedAtomicFFNPool(len(kept_ffn_ids), d, base_cst.d_slice)
    with torch.no_grad():
        ka = torch.tensor(kept_attn_ids, dtype=torch.long)
        kf = torch.tensor(kept_ffn_ids, dtype=torch.long)
        a_pool.W_q.data.copy_(base_cst.attn_pool.W_q.data[ka])
        a_pool.b_q.data.copy_(base_cst.attn_pool.b_q.data[ka])
        a_pool.W_k.data.copy_(base_cst.attn_pool.W_k.data[ka])
        a_pool.b_k.data.copy_(base_cst.attn_pool.b_k.data[ka])
        a_pool.W_v.data.copy_(base_cst.attn_pool.W_v.data[ka])
        a_pool.b_v.data.copy_(base_cst.attn_pool.b_v.data[ka])
        a_pool.W_o.data.copy_(base_cst.attn_pool.W_o.data[ka])

        f_pool.W_up.data.copy_(base_cst.ffn_pool.W_up.data[kf])
        f_pool.b_up.data.copy_(base_cst.ffn_pool.b_up.data[kf])
        f_pool.W_down.data.copy_(base_cst.ffn_pool.W_down.data[kf])

        base_topo = base_cst.topologies["base"]
        slots: List[DepthSlotTopology] = []
        for idx, src_l in enumerate(source_slot_indices):
            src_slot = base_topo.slots[src_l]
            use_pipe = True
            if reused_slots_only_pipes and reused_depth_mask is not None:
                use_pipe = reused_depth_mask[idx]
            slot = DepthSlotTopology(
                d_model=d,
                attn_unit_ids=slot_attn_maps[idx],
                ffn_unit_ids=slot_ffn_maps[idx],
                pipe_mode=pipe_mode if use_pipe else "none",
                pipe_rank=pipe_rank if use_pipe else 0,
                init_gate=1.0,
                ln_eps=src_slot.ln_1.eps,
            )
            slot.ln_1.weight.data.copy_(src_slot.ln_1.weight.data)
            slot.ln_1.bias.data.copy_(src_slot.ln_1.bias.data)
            slot.ln_2.weight.data.copy_(src_slot.ln_2.weight.data)
            slot.ln_2.bias.data.copy_(src_slot.ln_2.bias.data)
            slot.attn_out_bias.data.copy_(src_slot.attn_out_bias.data)
            slot.ffn_out_bias.data.copy_(src_slot.ffn_out_bias.data)
            slots.append(slot)

        ln_f = nn.LayerNorm(d, eps=base_topo.ln_f.eps)
        ln_f.weight.data.copy_(base_topo.ln_f.weight.data)
        ln_f.bias.data.copy_(base_topo.ln_f.bias.data)

        new_cst = PretrainedCSTGPT2(
            vocab_size=base_cst.vocab_size,
            n_positions=base_cst.n_positions,
            d_model=d,
            d_head=base_cst.d_head,
            d_slice=base_cst.d_slice,
            attn_pool=a_pool,
            ffn_pool=f_pool,
            base_topology=GPT2StoredTopology(slots, ln_f),
        )
        new_cst.wte.weight.data.copy_(base_cst.wte.weight.data)
        new_cst.wpe.weight.data.copy_(base_cst.wpe.weight.data)
    return new_cst


def greedy_cross_depth_fold(
    norms: torch.Tensor,
    sigs: torch.Tensor,
    target_n: int,
    n_layers: int = 12,
    units_per_layer: int = 12,
) -> Tuple[List[int], List[List[int]]]:
    """Fold M=144 units across ALL depths down to target_n by functional similarity.

    Never merges two units that belong to the SAME layer (so every depth keeps K distinct units).
    Each merged pair keeps the higher-norm representative in the Core.
    """
    M = norms.numel()
    # Normalized cosine similarity of functional signatures
    s_norm = F.normalize(sigs, dim=-1)
    sim = s_norm @ s_norm.T  # [M, M]

    # Track cluster membership (set of layers represented in each active cluster)
    # Representative id -> list of original unit ids mapped to it
    active = list(range(M))
    members: Dict[int, List[int]] = {u: [u] for u in range(M)}
    layers_in: Dict[int, set] = {u: {u // units_per_layer} for u in range(M)}

    # Greedy merging until len(active) == target_n
    while len(active) > target_n:
        best_score = -1e9
        best_pair = None
        # Evaluate cosine similarity among current representatives that don't collide in layer
        act_t = torch.tensor(active, dtype=torch.long)
        sub_sim = sim[act_t][:, act_t].clone()
        sub_sim.fill_diagonal_(-1e9)

        # Mask out pairs that share any layer or would create huge clusters (>3)
        n_a = len(active)
        for i in range(n_a):
            ui = active[i]
            if len(members[ui]) >= 3:
                sub_sim[i, :] = -1e9
                sub_sim[:, i] = -1e9
                continue
            li = layers_in[ui]
            for j in range(i + 1, n_a):
                uj = active[j]
                if len(members[uj]) >= 3 or (li & layers_in[uj]):
                    sub_sim[i, j] = -1e9
                    sub_sim[j, i] = -1e9

        flat_idx = int(torch.argmax(sub_sim).item())
        bi, bj = divmod(flat_idx, n_a)
        best_score = float(sub_sim[bi, bj].item())
        if best_score < -1e8:
            break
        ui, uj = active[bi], active[bj]
        # Keep higher-norm unit as representative
        if norms[ui] >= norms[uj]:
            keep, drop = ui, uj
        else:
            keep, drop = uj, ui
        members[keep].extend(members[drop])
        layers_in[keep] |= layers_in[drop]
        del members[drop]
        del layers_in[drop]
        active.remove(drop)

    kept_ids = sorted(active)
    id_to_new = {u: idx for idx, u in enumerate(kept_ids)}
    orig_to_new = {}
    for rep, mlist in members.items():
        for orig in mlist:
            orig_to_new[orig] = id_to_new[rep]

    slot_maps = []
    for l in range(n_layers):
        slot_maps.append([orig_to_new[l * units_per_layer + k] for k in range(units_per_layer)])
    return kept_ids, slot_maps


def make_layer_fold_spec(
    layer_bi: torch.Tensor,
    head_norms: torch.Tensor,
    slice_norms: torch.Tensor,
    n_kept_heads: int = 72,
    n_kept_slices: int = 72,
    pairing: str = "adjacent",
) -> Tuple[List[int], List[int], List[List[int]], List[List[int]]]:
    """Fold 12 layers -> 6 Core layers, optionally trimming lowest-norm units to hit exact param budget."""
    if pairing == "adjacent":
        pairs = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11)]
    elif pairing == "protect_ends":
        # Keep layer 0 and 11 unfolded (often most sensitive in GPT-2!), fold middle 10 -> 4
        pairs = [(0,), (1, 2, 3), (4, 5), (6, 7), (8, 9, 10), (11,)]
    else:
        raise ValueError(pairing)

    # Pick higher-BI layer as representative for each group
    rep_layers = []
    layer_to_rep_idx = {}
    for g_idx, grp in enumerate(pairs):
        best_l = max(grp, key=lambda l: float(layer_bi[l].item()))
        rep_layers.append(best_l)
        for l in grp:
            layer_to_rep_idx[l] = g_idx

    # Build 72 kept heads and 72 kept slices
    kept_a = [l * 12 + h for l in rep_layers for h in range(12)]
    kept_f = [l * 12 + s for l in rep_layers for s in range(12)]

    # Optional trim (e.g. 72 -> 70) to strictly match <= 50.0% body params including P_in pipes
    dropped_a = set()
    if n_kept_heads < len(kept_a):
        order_a = sorted(kept_a, key=lambda u: float(head_norms[u].item()))
        dropped_a = set(order_a[: len(kept_a) - n_kept_heads])
        kept_a = [u for u in kept_a if u not in dropped_a]

    dropped_f = set()
    if n_kept_slices < len(kept_f):
        order_f = sorted(kept_f, key=lambda u: float(slice_norms[u].item()))
        dropped_f = set(order_f[: len(kept_f) - n_kept_slices])
        kept_f = [u for u in kept_f if u not in dropped_f]

    a_to_new = {u: i for i, u in enumerate(kept_a)}
    f_to_new = {u: i for i, u in enumerate(kept_f)}

    slot_a = []
    slot_f = []
    for l in range(12):
        rep_l = rep_layers[layer_to_rep_idx[l]]
        slot_a.append([a_to_new[rep_l * 12 + h] for h in range(12) if (rep_l * 12 + h) in a_to_new])
        slot_f.append([f_to_new[rep_l * 12 + s] for s in range(12) if (rep_l * 12 + s) in f_to_new])

    return kept_a, kept_f, slot_a, slot_f


def recover_model(
    model: PretrainedCSTGPT2,
    train_blocks: torch.Tensor,
    val_blocks: torch.Tensor,
    test_blocks: torch.Tensor,
    steps: int = 600,
    batch_size: int = 16,
    lr_core: float = 1e-4,
    lr_pipe: float = 1e-3,
    freeze_core: bool = False,
    seed: int = 0,
) -> Dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model.to(DEVICE)

    # Always freeze wte/wpe embeddings so recovery measures Transformer body capacity cleanly
    model.wte.weight.requires_grad = False
    model.wpe.weight.requires_grad = False
    if freeze_core:
        for p in model.attn_pool.parameters():
            p.requires_grad = False
        for p in model.ffn_pool.parameters():
            p.requires_grad = False

    ppl_before = eval_ppl(model, test_blocks)

    core_params = []
    pipe_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "attn_pool" in name or "ffn_pool" in name:
            core_params.append(p)
        else:
            pipe_params.append(p)

    param_groups = []
    if core_params:
        param_groups.append({"params": core_params, "lr": lr_core, "weight_decay": 0.01})
    if pipe_params:
        param_groups.append({"params": pipe_params, "lr": lr_pipe, "weight_decay": 0.01})

    opt = torch.optim.AdamW(param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-6)

    n_train = train_blocks.size(0)
    perm = torch.randperm(n_train)
    ptr = 0
    t0 = time.time()
    model.train()

    for step in range(steps):
        if ptr + batch_size > n_train:
            perm = torch.randperm(n_train)
            ptr = 0
        idx = perm[ptr : ptr + batch_size]
        ptr += batch_size
        x = train_blocks[idx].to(DEVICE)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x, topology="base")
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.size(-1)),
                x[:, 1:].reshape(-1),
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    runtime = time.time() - t0
    val_ppl = eval_ppl(model, val_blocks)
    test_ppl = eval_ppl(model, test_blocks)
    counts = model.count_body_params("base")

    # Measure inference latency (ms per batch of 16 x 256)
    x_bench = test_blocks[:16].to(DEVICE)
    torch.cuda.synchronize()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(5):
            _ = model(x_bench, topology="base")
    torch.cuda.synchronize()
    t_inf0 = time.time()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(25):
            _ = model(x_bench, topology="base")
    torch.cuda.synchronize()
    inf_ms = (time.time() - t_inf0) * 1000.0 / 25.0

    return {
        "ppl_before": round(ppl_before, 3),
        "val_ppl": round(val_ppl, 3),
        "test_ppl": round(test_ppl, 3),
        "body_params": counts["body_total"],
        "core_params": counts["core_total"],
        "topo_params": counts["topo_total"],
        "n_heads": model.attn_pool.n_units,
        "n_slices": model.ffn_pool.n_units,
        "n_depths": model.topologies["base"].n_depths,
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "runtime_s": round(runtime, 1),
        "inf_ms": round(inf_ms, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--out", type=str, default="results/gpt2_core_folding.json")
    args = parser.parse_args()

    blocks = load_wikitext2_blocks()
    print(f"WikiText-2 blocks (T=256): train={blocks['train'].shape}, val={blocks['validation'].shape}, test={blocks['test'].shape}")

    hf = AutoModelForCausalLM.from_pretrained("gpt2").eval()
    base_cst = PretrainedCSTGPT2.from_hf_gpt2(hf, n_slices_per_layer=12).to(DEVICE)
    zs_ppl = eval_ppl(base_cst, blocks["test"])
    zs_val = eval_ppl(base_cst, blocks["validation"])
    print(f"GPT2-12L Zero-Shot: val_ppl={zs_val:.3f} test_ppl={zs_ppl:.3f} body_params={base_cst.count_body_params()['body_total']:,}")

    prof = profile_pretrained_gpt2(base_cst, blocks["validation"])
    print("ShortGPT Layer BI:", [round(float(x), 3) for x in prof["layer_bi"]])
    base_cst = base_cst.cpu()
    torch.cuda.empty_cache()

    # Precompute selection specs once (deterministic on val calibration batch)
    # 1) ShortGPT Top-6 layers
    top6_layers = sorted(torch.topk(prof["layer_bi"], k=6).indices.tolist())
    print("ShortGPT kept 6 layers:", top6_layers)

    # 2) WidthPrune-50% (top 6 heads & 6 slices per layer)
    wp_a_ids, wp_f_ids = [], []
    wp_slot_a, wp_slot_f = [], []
    for l in range(12):
        ha = torch.topk(prof["head_norms"][l * 12 : (l + 1) * 12], k=6).indices.tolist()
        hf_s = torch.topk(prof["slice_norms"][l * 12 : (l + 1) * 12], k=6).indices.tolist()
        start_a = len(wp_a_ids)
        start_f = len(wp_f_ids)
        wp_a_ids.extend([l * 12 + h for h in sorted(ha)])
        wp_f_ids.extend([l * 12 + s for s in sorted(hf_s)])
        wp_slot_a.append(list(range(start_a, start_a + 6)))
        wp_slot_f.append(list(range(start_f, start_f + 6)))

    # 3) Layer-fold specs (adjacent 72H/72S and param-matched 70H/70S, plus protect_ends 70H/70S)
    lf72 = make_layer_fold_spec(prof["layer_bi"], prof["head_norms"], prof["slice_norms"], 72, 72, "adjacent")
    lf70 = make_layer_fold_spec(prof["layer_bi"], prof["head_norms"], prof["slice_norms"], 70, 70, "adjacent")
    lf70_pe = make_layer_fold_spec(prof["layer_bi"], prof["head_norms"], prof["slice_norms"], 70, 70, "protect_ends")

    # 4) Atomic cross-depth clustering (70H / 70S across all 12 layers!)
    ac_a_ids, ac_slot_a = greedy_cross_depth_fold(prof["head_norms"], prof["head_sigs"], target_n=70)
    ac_f_ids, ac_slot_f = greedy_cross_depth_fold(prof["slice_norms"], prof["slice_sigs"], target_n=70)
    print(f"Atomic Cross-Depth Cluster: kept {len(ac_a_ids)} heads, {len(ac_f_ids)} slices")

    all_results: List[Dict] = []
    all_results.append({
        "name": "GPT2-12L-ZeroShot",
        "seed": -1,
        "val_ppl": round(zs_val, 3),
        "test_ppl": round(zs_ppl, 3),
        "body_params": base_cst.count_body_params()["body_total"],
    })

    for seed in args.seeds:
        print(f"\n================ SEED {seed} ================")

        def run_cfg(name: str, model_obj: PretrainedCSTGPT2, freeze_core: bool = False, lr_core: float = 1e-4, lr_pipe: float = 1e-3):
            res = recover_model(
                model_obj,
                blocks["train"],
                blocks["validation"],
                blocks["test"],
                steps=args.steps,
                batch_size=16,
                lr_core=lr_core,
                lr_pipe=lr_pipe,
                freeze_core=freeze_core,
                seed=seed,
            )
            res["name"] = name
            res["seed"] = seed
            all_results.append(res)
            print(
                f"{name:30s} | body={res['body_params']/1e6:5.2f}M ({res['n_heads']}H/{res['n_slices']}S, L={res['n_depths']:2d}) "
                f"| pre={res['ppl_before']:7.2f} -> test={res['test_ppl']:6.2f} (val={res['val_ppl']:6.2f}) "
                f"| inf={res['inf_ms']:5.2f}ms | t={res['runtime_s']:4.1f}s"
            )
            del model_obj
            torch.cuda.empty_cache()

        # 0) Uncompressed 12L FT upper bound (only need seed 0? Run every seed for exact std!)
        m_full = PretrainedCSTGPT2.from_hf_gpt2(hf, n_slices_per_layer=12)
        run_cfg("GPT2-12L-FT-Upper", m_full, lr_core=5e-5, lr_pipe=5e-5)

        # 1) LayerDrop-ShortGPT-6L (42.53M)
        ld_a = [l * 12 + h for l in top6_layers for h in range(12)]
        ld_f = [l * 12 + s for l in top6_layers for s in range(12)]
        ld_sa = [list(range(i * 12, (i + 1) * 12)) for i in range(6)]
        ld_sf = [list(range(i * 12, (i + 1) * 12)) for i in range(6)]
        m_ld = build_compressed_cst(base_cst, ld_a, ld_f, ld_sa, ld_sf, top6_layers, pipe_mode="none", pipe_rank=0)
        run_cfg("LayerDrop-ShortGPT-6L", m_ld, lr_core=1e-4, lr_pipe=1e-4)

        # 2) WidthPrune-50% (42.56M)
        m_wp = build_compressed_cst(base_cst, wp_a_ids, wp_f_ids, wp_slot_a, wp_slot_f, list(range(12)), pipe_mode="none", pipe_rank=0)
        run_cfg("WidthPrune-50%-12L", m_wp, lr_core=1e-4, lr_pipe=1e-4)

        # 3) CoreFold-Layer-NoPin (42.56M, naive tying ablation)
        m_nopin = build_compressed_cst(base_cst, lf72[0], lf72[1], lf72[2], lf72[3], list(range(12)), pipe_mode="none", pipe_rank=0)
        run_cfg("CoreFold-Layer-NoPin", m_nopin, lr_core=1e-4, lr_pipe=1e-3)

        # 4) CoreFold-Layer-Pin-Matched (<=42.56M, adjacent 70H/70S + shared P_in r=32)
        m_pin_m = build_compressed_cst(base_cst, lf70[0], lf70[1], lf70[2], lf70[3], list(range(12)), pipe_mode="shared_pin", pipe_rank=32)
        run_cfg("CoreFold-Layer-Pin-Matched", m_pin_m, lr_core=1e-4, lr_pipe=1e-3)

        # 5) CoreFold-ProtectEnds-Pin-Matched (<=42.56M, keep L0 & L11 unfolded + fold middle)
        m_pe = build_compressed_cst(base_cst, lf70_pe[0], lf70_pe[1], lf70_pe[2], lf70_pe[3], list(range(12)), pipe_mode="shared_pin", pipe_rank=32)
        run_cfg("CoreFold-ProtEnds-Pin-Match", m_pe, lr_core=1e-4, lr_pipe=1e-3)

        # 6) CoreFold-AtomicCluster-Pin (<=42.56M, data-driven cross-depth head/slice clustering!)
        m_ac = build_compressed_cst(base_cst, ac_a_ids, ac_f_ids, ac_slot_a, ac_slot_f, list(range(12)), pipe_mode="shared_pin", pipe_rank=32)
        run_cfg("CoreFold-AtomicCluster-Pin", m_ac, lr_core=1e-4, lr_pipe=1e-3)

        # 7) Mechanism ablations on seed 0 (or all seeds—fast enough for all seeds!)
        m_pout = build_compressed_cst(base_cst, lf70[0], lf70[1], lf70[2], lf70[3], list(range(12)), pipe_mode="shared_pout", pipe_rank=32)
        run_cfg("CoreFold-Layer-Pout-Matched", m_pout, lr_core=1e-4, lr_pipe=1e-3)

        m_pair = build_compressed_cst(base_cst, lf70[0], lf70[1], lf70[2], lf70[3], list(range(12)), pipe_mode="shared_paired", pipe_rank=16)
        run_cfg("CoreFold-Layer-Paired-Match", m_pair, lr_core=1e-4, lr_pipe=1e-3)

        m_fused = build_compressed_cst(base_cst, lf70[0], lf70[1], lf70[2], lf70[3], list(range(12)), pipe_mode="fused_edge_pin", pipe_rank=4)
        run_cfg("CoreFold-FusedEdge-r4", m_fused, lr_core=1e-4, lr_pipe=1e-3)

        # 8) Frozen-Core Folding (0 updates to Core weights!)
        m_frz = build_compressed_cst(base_cst, lf72[0], lf72[1], lf72[2], lf72[3], list(range(12)), pipe_mode="shared_pin", pipe_rank=32)
        run_cfg("CoreFold-FrozenCore-Pin-r32", m_frz, freeze_core=True, lr_core=0.0, lr_pipe=2e-3)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
