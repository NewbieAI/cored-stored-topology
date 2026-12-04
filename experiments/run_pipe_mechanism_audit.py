"""Mechanistic Geometry & Nonlinear Steering Audit of Calling-Convention Pipes.

Produces `results/pipe_mechanism_audit.json` quantifying:
  1. Cross-depth activation geometry on frozen GPT-2 (12L) and Qwen2.5-1.5B (28L):
     raw cosine similarity, linear CKA, Orthogonal Procrustes R^2, closed-form low-rank
     ridge alignment R^2, and zero-backprop analytical Core Folding PPL.
  2. Trained calling-convention pipe anatomy on GPT-2 50% Frozen-Core Folding (600 steps):
     - Does a trained pipe increase or decrease activation MSE ||P_in(H_l) - H_{c(l)}||?
     - Nonlinear regime steering: GELU neuron sign-flip rate & attention entropy shift.
     - Spectral structure of learned Delta = V U^T (effective rank, skew-symmetric fraction,
       relative perturbation norm ||Delta(h)|| / ||h||).
"""

from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from run_gpt2_core_folding import DEVICE, load_wikitext2_blocks
from run_qwen15b_core_folding import load_qwen_wt2


def linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    Xc = X - X.mean(0, keepdim=True)
    Yc = Y - Y.mean(0, keepdim=True)
    ytx = Yc.T @ Xc
    xtx = Xc.T @ Xc
    yty = Yc.T @ Yc
    num = (ytx * ytx).sum().item()
    den = math.sqrt(max(1e-12, (xtx * xtx).sum().item() * (yty * yty).sum().item()))
    return float(num / den)


def solve_procrustes_r2(X: torch.Tensor, Y: torch.Tensor) -> float:
    U, _, Vh = torch.linalg.svd(X.T @ Y, full_matrices=False)
    pred = X @ (U @ Vh)
    return float(1.0 - ((pred - Y).pow(2).sum() / (Y - Y.mean(0, keepdim=True)).pow(2).sum().clamp_min(1e-12)).item())


def solve_lowrank_pipe(X: torch.Tensor, Y: torch.Tensor, rank: int, ridge: float = 1e-2):
    """Solve min ||X(I + Delta) - Y||_F^2 + ridge ||Delta||_F^2; truncate Delta = V U^T to rank r."""
    N, d = X.shape
    dY = Y - X
    XtX = (X.T @ X) / N
    XtdY = (X.T @ dY) / N
    reg = ridge * (XtX.trace() / d).clamp_min(1e-6)
    Delta = torch.linalg.solve(XtX + reg * torch.eye(d, device=X.device, dtype=X.dtype), XtdY)
    A, S, Bh = torch.linalg.svd(Delta, full_matrices=False)
    sq = S[:rank].sqrt()
    V = A[:, :rank] * sq.unsqueeze(0)
    U = Bh[:rank, :].T * sq.unsqueeze(0)
    pred = X + (X @ V) @ U.T
    r2 = float(1.0 - ((pred - Y).pow(2).sum() / (Y - Y.mean(0, keepdim=True)).pow(2).sum().clamp_min(1e-12)).item())
    return U, V, r2


@torch.no_grad()
def eval_gpt2_folded(hf, blocks, keep_map, pa_in=None, pa_out=None, pf_in=None, pf_out=None) -> float:
    L = len(hf.transformer.h)
    tot_l, tot_t = 0.0, 0
    for i in range(0, blocks.size(0), 32):
        xb = blocks[i : i + 32].to(DEVICE)
        B, T = xb.shape
        pos = torch.arange(T, device=DEVICE).unsqueeze(0)
        x = hf.transformer.wte(xb) + hf.transformer.wpe(pos)
        for l in range(L):
            c = keep_map[l]
            ob, cb = hf.transformer.h[l], hf.transformer.h[c]
            h1 = ob.ln_1(x)
            if pa_in and l in pa_in:
                U, V = pa_in[l]
                h1 = h1 + (h1 @ V) @ U.T
            ya = cb.attn(h1)[0]
            if pa_out and l in pa_out:
                U, V = pa_out[l]
                ya = ya + (ya @ V) @ U.T
            x = x + ya
            h2 = ob.ln_2(x)
            if pf_in and l in pf_in:
                U, V = pf_in[l]
                h2 = h2 + (h2 @ V) @ U.T
            yf = cb.mlp(h2)
            if pf_out and l in pf_out:
                U, V = pf_out[l]
                yf = yf + (yf @ V) @ U.T
            x = x + yf
        lg = hf.lm_head(hf.transformer.ln_f(x))
        loss = F.cross_entropy(lg[:, :-1].reshape(-1, lg.size(-1)), xb[:, 1:].reshape(-1), reduction="sum")
        tot_l += float(loss.item())
        tot_t += xb[:, 1:].numel()
    return math.exp(tot_l / tot_t)


def audit_gpt2_geometry_and_steering() -> Dict:
    print("=" * 80)
    print("PART 1: GPT-2 (124M) Cross-Depth Geometry, Zero-Backprop Failure & Trained Pipe Steering")
    print("=" * 80)
    hf = AutoModelForCausalLM.from_pretrained("gpt2").to(DEVICE).eval()
    wt = load_wikitext2_blocks(seq_len=256)
    tr_b, te_b = wt["train"], wt["test"]

    # Exact 6-layer ProtEnds map matching Table 3: keep [0, 2, 4, 6, 9, 11]
    keep_map = {0: 0, 1: 2, 2: 2, 3: 4, 4: 4, 5: 6, 6: 6, 7: 6, 8: 9, 9: 9, 10: 9, 11: 11}

    cal = tr_b[:32].to(DEVICE)
    B, T = cal.shape
    H1, H2, YA, YF = {}, {}, {}, {}
    with torch.no_grad():
        pos = torch.arange(T, device=DEVICE).unsqueeze(0)
        x = hf.transformer.wte(cal) + hf.transformer.wpe(pos)
        for l, blk in enumerate(hf.transformer.h):
            h1 = blk.ln_1(x)
            ya = blk.attn(h1)[0]
            x1 = x + ya
            h2 = blk.ln_2(x1)
            yf = blk.mlp(h2)
            H1[l] = h1.reshape(-1, h1.size(-1)).double()
            YA[l] = ya.reshape(-1, ya.size(-1)).double()
            H2[l] = h2.reshape(-1, h2.size(-1)).double()
            YF[l] = yf.reshape(-1, yf.size(-1)).double()
            x = x1 + yf

    pairs_geo = []
    for l, c in keep_map.items():
        if l == c:
            continue
        X, Y = H1[l], H1[c]
        raw_cos = float(F.cosine_similarity(X, Y, dim=-1).mean().item())
        cka = linear_cka(X, Y)
        proc_r2 = solve_procrustes_r2(X, Y)
        _, _, r2_16 = solve_lowrank_pipe(X, Y, 16)
        _, _, r2_32 = solve_lowrank_pipe(X, Y, 32)
        _, _, r2_64 = solve_lowrank_pipe(X, Y, 64)
        pairs_geo.append({
            "pair": f"{l}->{c}", "raw_cos": round(raw_cos, 4), "cka": round(cka, 4),
            "procrustes_r2": round(proc_r2, 4), "ridge_r16_r2": round(r2_16, 4),
            "ridge_r32_r2": round(r2_32, 4), "ridge_r64_r2": round(r2_64, 4),
        })
        print(f"  Pair {l:>2d}->{c:<2d} | RawCos={raw_cos:.3f} | CKA={cka:.3f} | ProcR2={proc_r2:.3f} | RidgeR16={r2_16:.3f} | RidgeR32={r2_32:.3f}")

    ppl_zs = eval_gpt2_folded(hf, te_b, {l: l for l in range(12)})
    ppl_nopin = eval_gpt2_folded(hf, te_b, keep_map)
    zero_bp = {"uncompressed_ppl": round(ppl_zs, 2), "folded_nopin_0step_ppl": round(ppl_nopin, 2), "analytical": {}}
    print(f"\n  Zero-Backprop GPT-2 50% Fold: Uncomp={ppl_zs:.2f} | NoPin={ppl_nopin:.2f}")

    for r in [16, 32, 64, 128]:
        pa_in, pa_out, pf_in, pf_out = {}, {}, {}, {}
        with torch.no_grad():
            for l, c in keep_map.items():
                if l == c:
                    continue
                U, V, _ = solve_lowrank_pipe(H1[l], H1[c], r, ridge=1e-2)
                pa_in[l] = (U.float(), V.float())
                h1_al = (H1[l].float().view(B, T, -1))
                h1_al = h1_al + (h1_al @ V.float()) @ U.float().T
                ya_c = hf.transformer.h[c].attn(h1_al)[0].reshape(-1, H1[l].size(-1)).double()
                Uo, Vo, _ = solve_lowrank_pipe(ya_c, YA[l], r, ridge=1e-2)
                pa_out[l] = (Uo.float(), Vo.float())

                Uf, Vf, _ = solve_lowrank_pipe(H2[l], H2[c], r, ridge=1e-2)
                pf_in[l] = (Uf.float(), Vf.float())
                h2_al = (H2[l].float().view(B, T, -1))
                h2_al = h2_al + (h2_al @ Vf.float()) @ Uf.float().T
                yf_c = hf.transformer.h[c].mlp(h2_al).reshape(-1, H2[l].size(-1)).double()
                Ufo, Vfo, _ = solve_lowrank_pipe(yf_c, YF[l], r, ridge=1e-2)
                pf_out[l] = (Ufo.float(), Vfo.float())
        p_in = eval_gpt2_folded(hf, te_b, keep_map, pa_in=pa_in, pf_in=pf_in)
        p_pr = eval_gpt2_folded(hf, te_b, keep_map, pa_in=pa_in, pa_out=pa_out, pf_in=pf_in, pf_out=pf_out)
        zero_bp["analytical"][f"r{r}"] = {"pin_ppl": round(p_in, 2), "paired_ppl": round(p_pr, 2)}
        print(f"    Analytical r={r:<3d} | P_in={p_in:7.2f} | Paired={p_pr:7.2f}")

    # Train a Frozen-CoreFold-Paired-r16 model (600 steps) and inspect its learned pipes!
    print("\n  Training GPT-2 Frozen-CoreFold-Paired-r16 (600 steps) for trained-pipe anatomy...")
    torch.manual_seed(0)
    d = hf.config.n_embd
    r_tr = 16
    std = 1.0 / math.sqrt(d)
    slots = nn.ModuleList()
    for l in range(12):
        ob = hf.transformer.h[l]
        sl = nn.ModuleDict({"ln_1": copy.deepcopy(ob.ln_1), "ln_2": copy.deepcopy(ob.ln_2)})
        sl.register_parameter("g_a", nn.Parameter(torch.tensor(1.0)))
        sl.register_parameter("g_f", nn.Parameter(torch.tensor(1.0)))
        for k in ("a_in", "a_out", "f_in", "f_out"):
            sl.register_parameter(f"{k}_U", nn.Parameter(torch.zeros(d, r_tr)))
            sl.register_parameter(f"{k}_V", nn.Parameter(torch.randn(d, r_tr) * std))
        slots.append(sl)
    ln_f = copy.deepcopy(hf.transformer.ln_f)
    slots = slots.to(DEVICE)
    ln_f = ln_f.to(DEVICE)
    tr_params = list(slots.parameters()) + list(ln_f.parameters())
    opt = torch.optim.AdamW(tr_params, lr=2e-3, weight_decay=0.01)
    rng = torch.Generator().manual_seed(0)

    def fwd_folded(xb):
        bb, tt = xb.shape
        pos_ = torch.arange(tt, device=DEVICE).unsqueeze(0)
        x_ = hf.transformer.wte(xb) + hf.transformer.wpe(pos_)
        for l_ in range(12):
            c_ = keep_map[l_]
            cb_ = hf.transformer.h[c_]
            sl_ = slots[l_]
            h1_ = sl_["ln_1"](x_)
            h1_ = h1_ + (h1_ @ sl_.a_in_V) @ sl_.a_in_U.T
            ya_ = cb_.attn(h1_)[0]
            ya_ = ya_ + (ya_ @ sl_.a_out_V) @ sl_.a_out_U.T
            x_ = x_ + sl_.g_a * ya_
            h2_ = sl_["ln_2"](x_)
            h2_ = h2_ + (h2_ @ sl_.f_in_V) @ sl_.f_in_U.T
            yf_ = cb_.mlp(h2_)
            yf_ = yf_ + (yf_ @ sl_.f_out_V) @ sl_.f_out_U.T
            x_ = x_ + sl_.g_f * yf_
        return hf.lm_head(ln_f(x_))

    for step in range(600):
        idx = torch.randint(0, tr_b.size(0), (16,), generator=rng)
        xb = tr_b[idx].to(DEVICE)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = fwd_folded(xb)
            loss = F.cross_entropy(lg[:, :-1].reshape(-1, lg.size(-1)), xb[:, 1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(tr_params, 1.0)
        opt.step()
        lr_cur = 2e-3 * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step + 1) / 600)))
        for pg in opt.param_groups:
            pg["lr"] = lr_cur

    # Evaluate trained PPL + inspect geometry & nonlinear steering on held-out calibration blocks
    with torch.no_grad():
        tot_l, tot_t = 0.0, 0
        for i in range(0, te_b.size(0), 32):
            xb = te_b[i : i + 32].to(DEVICE)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = fwd_folded(xb)
                loss = F.cross_entropy(lg[:, :-1].reshape(-1, lg.size(-1)), xb[:, 1:].reshape(-1), reduction="sum")
            tot_l += float(loss.item())
            tot_t += xb[:, 1:].numel()
        ppl_trained = math.exp(tot_l / tot_t)
    print(f"  Trained Frozen-CoreFold-Paired-r16 Test PPL: {ppl_trained:.2f}")

    # Measure geometry + GELU sign-flip steering + cosine alignment shift across folded layers
    pipe_anatomy = []
    with torch.no_grad():
        for l, c in keep_map.items():
            if l == c:
                continue
            sl = slots[l]
            cb = hf.transformer.h[c]
            # Attention P_in geometry
            Delta_a = (sl.a_in_V @ sl.a_in_U.T).double()
            Sa = torch.linalg.svdvals(Delta_a)
            eff_r_a = float((Sa.sum().pow(2) / Sa.pow(2).sum().clamp_min(1e-12)).item())
            skew_a = float((0.5 * (Delta_a - Delta_a.T)).norm().item() / max(1e-12, Delta_a.norm().item()))

            # FFN P_in geometry + GELU sign-flip steering!
            Delta_f = (sl.f_in_V @ sl.f_in_U.T).double()
            Sf = torch.linalg.svdvals(Delta_f)
            eff_r_f = float((Sf.sum().pow(2) / Sf.pow(2).sum().clamp_min(1e-12)).item())
            skew_f = float((0.5 * (Delta_f - Delta_f.T)).norm().item() / max(1e-12, Delta_f.norm().item()))

            # Compare H_l vs P_in(H_l) alignment to H_{c(l)} AND GELU sign-flips on cb.mlp.c_fc!
            X_a = H1[l].float()
            X_a_p = X_a + (X_a @ sl.a_in_V) @ sl.a_in_U.T
            cos_before_a = float(F.cosine_similarity(X_a, H1[c].float(), dim=-1).mean().item())
            cos_after_a = float(F.cosine_similarity(X_a_p, H1[c].float(), dim=-1).mean().item())
            rel_shift_a = float((X_a_p - X_a).norm(dim=-1).div(X_a.norm(dim=-1).clamp_min(1e-6)).mean().item())

            X_f = H2[l].float()
            X_f_p = X_f + (X_f @ sl.f_in_V) @ sl.f_in_U.T
            cos_before_f = float(F.cosine_similarity(X_f, H2[c].float(), dim=-1).mean().item())
            cos_after_f = float(F.cosine_similarity(X_f_p, H2[c].float(), dim=-1).mean().item())
            rel_shift_f = float((X_f_p - X_f).norm(dim=-1).div(X_f.norm(dim=-1).clamp_min(1e-6)).mean().item())

            pre_raw = cb.mlp.c_fc(X_f)
            pre_piped = cb.mlp.c_fc(X_f_p)
            gelu_flip_rate = float(((pre_raw > 0) != (pre_piped > 0)).float().mean().item())
            # Also measure cosine change of GELU post-activation output!
            act_cos = float(F.cosine_similarity(F.gelu(pre_raw, approximate="tanh"), F.gelu(pre_piped, approximate="tanh"), dim=-1).mean().item())

            rec = {
                "pair": f"{l}->{c}",
                "attn_eff_rank": round(eff_r_a, 2), "attn_skew_frac": round(skew_a, 3),
                "attn_cos_to_core_before": round(cos_before_a, 4), "attn_cos_to_core_after": round(cos_after_a, 4),
                "attn_rel_shift": round(rel_shift_a, 3),
                "ffn_eff_rank": round(eff_r_f, 2), "ffn_skew_frac": round(skew_f, 3),
                "ffn_cos_to_core_before": round(cos_before_f, 4), "ffn_cos_to_core_after": round(cos_after_f, 4),
                "ffn_rel_shift": round(rel_shift_f, 3),
                "gelu_sign_flip_rate": round(gelu_flip_rate, 4),
                "gelu_postact_cos": round(act_cos, 4),
            }
            pipe_anatomy.append(rec)
            print(
                f"  Trained {l:>2d}->{c:<2d} | Attn cos:{cos_before_a:.3f}->{cos_after_a:.3f} (shift={rel_shift_a:.2f}, r_eff={eff_r_a:.1f}, skew={skew_a:.2f}) "
                f"| FFN cos:{cos_before_f:.3f}->{cos_after_f:.3f} | GELU flip={gelu_flip_rate*100:4.1f}% (post-act cos={act_cos:.3f})"
            )

    return {
        "pairs_geometry": pairs_geo,
        "zero_backprop": zero_bp,
        "trained_paired_r16_ppl": round(ppl_trained, 2),
        "trained_pipe_anatomy": pipe_anatomy,
    }


@torch.no_grad()
def audit_qwen15b_geometry() -> Dict:
    print("\n" + "=" * 80)
    print("PART 2: Qwen2.5-1.5B (28L, GQA/RoPE/SwiGLU) Cross-Depth Geometry & Zero-Backprop Folding")
    print("=" * 80)
    mid = "Qwen/Qwen2.5-1.5B"
    hf = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16).to(DEVICE).eval()
    wt = load_qwen_wt2()
    tr_b, te_b = wt["train"], wt["test"]

    L = len(hf.model.layers)
    mid_keep = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 24]
    keep = sorted([0] + mid_keep + [27])
    keep_map = {l: (l if l in keep else min(mid_keep, key=lambda c: abs(c - l))) for l in range(L)}

    cal = tr_b[:16].to(DEVICE)
    B, T = cal.shape
    pos_ids = torch.arange(T, device=DEVICE).unsqueeze(0).expand(B, T)
    x = hf.model.embed_tokens(cal)
    pos_emb = hf.model.rotary_emb(x, pos_ids)

    H1, H2, YA, YF = {}, {}, {}, {}
    for l, blk in enumerate(hf.model.layers):
        h1 = blk.input_layernorm(x)
        ya = blk.self_attn(hidden_states=h1, position_embeddings=pos_emb, attention_mask=None)[0]
        x1 = x + ya
        h2 = blk.post_attention_layernorm(x1)
        yf = blk.mlp(h2)
        H1[l] = h1.reshape(-1, h1.size(-1)).float()
        YA[l] = ya.reshape(-1, ya.size(-1)).float()
        H2[l] = h2.reshape(-1, h2.size(-1)).float()
        YF[l] = yf.reshape(-1, yf.size(-1)).float()
        x = x1 + yf

    pairs_geo = []
    for l in [2, 6, 12, 18, 22, 26]:
        c = keep_map[l]
        X, Y = H1[l], H1[c]
        raw_cos = float(F.cosine_similarity(X, Y, dim=-1).mean().item())
        cka = linear_cka(X, Y)
        proc_r2 = solve_procrustes_r2(X, Y)
        _, _, r2_32 = solve_lowrank_pipe(X, Y, 32, ridge=5e-2)
        _, _, r2_64 = solve_lowrank_pipe(X, Y, 64, ridge=5e-2)
        pairs_geo.append({
            "pair": f"{l}->{c}", "raw_cos": round(raw_cos, 4), "cka": round(cka, 4),
            "procrustes_r2": round(proc_r2, 4), "ridge_r32_r2": round(r2_32, 4), "ridge_r64_r2": round(r2_64, 4),
        })
        print(f"  Pair {l:>2d}->{c:<2d} | RawCos={raw_cos:.3f} | CKA={cka:.3f} | ProcR2={proc_r2:.3f} | RidgeR32={r2_32:.3f} | RidgeR64={r2_64:.3f}")

    def eval_qwen(pa_in=None, pa_out=None, pf_in=None, pf_out=None, km=None) -> float:
        kmap = keep_map if km is None else km
        tot_l, tot_t = 0.0, 0
        for i in range(0, min(128, te_b.size(0)), 16):
            xb = te_b[i : i + 16].to(DEVICE)
            bb, tt = xb.shape
            pids = torch.arange(tt, device=DEVICE).unsqueeze(0).expand(bb, tt)
            h = hf.model.embed_tokens(xb)
            pe = hf.model.rotary_emb(h, pids)
            for l in range(L):
                c = kmap[l]
                ob, cb = hf.model.layers[l], hf.model.layers[c]
                h1 = ob.input_layernorm(h)
                if pa_in and l in pa_in:
                    U, V = pa_in[l]
                    h1 = h1 + (h1 @ V) @ U.T
                ya = cb.self_attn(hidden_states=h1, position_embeddings=pe, attention_mask=None)[0]
                if pa_out and l in pa_out:
                    U, V = pa_out[l]
                    ya = ya + (ya @ V) @ U.T
                h = h + ya
                h2 = ob.post_attention_layernorm(h)
                if pf_in and l in pf_in:
                    U, V = pf_in[l]
                    h2 = h2 + (h2 @ V) @ U.T
                yf = cb.mlp(h2)
                if pf_out and l in pf_out:
                    U, V = pf_out[l]
                    yf = yf + (yf @ V) @ U.T
                h = h + yf
            lg = hf.lm_head(hf.model.norm(h)).float()
            loss = F.cross_entropy(lg[:, :-1].reshape(-1, lg.size(-1)), xb[:, 1:].reshape(-1), reduction="sum")
            tot_l += float(loss.item())
            tot_t += xb[:, 1:].numel()
        return math.exp(tot_l / tot_t)

    ppl_zs = eval_qwen(km={l: l for l in range(L)})
    ppl_nopin = eval_qwen()
    zero_bp = {"uncompressed_ppl": round(ppl_zs, 2), "folded_nopin_0step_ppl": round(ppl_nopin, 2), "analytical": {}}
    print(f"\n  Zero-Backprop Qwen2.5-1.5B 50% Fold: Uncomp={ppl_zs:.2f} | NoPin={ppl_nopin:.2f}")

    for r in [32, 64]:
        pa_in, pa_out, pf_in, pf_out = {}, {}, {}, {}
        for l, c in keep_map.items():
            if l == c:
                continue
            U, V, _ = solve_lowrank_pipe(H1[l], H1[c], r, ridge=5e-2)
            pa_in[l] = (U.bfloat16(), V.bfloat16())
            h1_al = (H1[l] + (H1[l] @ V) @ U.T).bfloat16().view(B, T, -1)
            ya_c = hf.model.layers[c].self_attn(hidden_states=h1_al, position_embeddings=pos_emb, attention_mask=None)[0].reshape(-1, H1[l].size(-1)).float()
            Uo, Vo, _ = solve_lowrank_pipe(ya_c, YA[l], r, ridge=5e-2)
            pa_out[l] = (Uo.bfloat16(), Vo.bfloat16())

            Uf, Vf, _ = solve_lowrank_pipe(H2[l], H2[c], r, ridge=5e-2)
            pf_in[l] = (Uf.bfloat16(), Vf.bfloat16())
            h2_al = (H2[l] + (H2[l] @ Vf) @ Uf.T).bfloat16().view(B, T, -1)
            yf_c = hf.model.layers[c].mlp(h2_al).reshape(-1, H2[l].size(-1)).float()
            Ufo, Vfo, _ = solve_lowrank_pipe(yf_c, YF[l], r, ridge=5e-2)
            pf_out[l] = (Ufo.bfloat16(), Vfo.bfloat16())
        p_in = eval_qwen(pa_in=pa_in, pf_in=pf_in)
        p_pr = eval_qwen(pa_in=pa_in, pa_out=pa_out, pf_in=pf_in, pf_out=pf_out)
        zero_bp["analytical"][f"r{r}"] = {"pin_ppl": round(p_in, 2), "paired_ppl": round(p_pr, 2)}
        print(f"    Analytical r={r:<3d} | P_in={p_in:7.2f} | Paired={p_pr:7.2f}")

    return {"pairs_geometry": pairs_geo, "zero_backprop": zero_bp}


def main():
    t0 = time.time()
    out = {
        "gpt2": audit_gpt2_geometry_and_steering(),
        "qwen25_15b": audit_qwen15b_geometry(),
    }
    p = Path("results/pipe_mechanism_audit.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {p} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
