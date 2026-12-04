"""Reviewer Control Sec 5.4: Random Rank-/Norm-Matched Pipe Controls, Principal Angles & SVD Intervention.

Saves `results/pipe_steering_controls.json` evaluating on GPT-2 (124M, 50% Frozen-Core Folding):
  1. Direct principal angles (mean/max cos(theta)) between trained read subspace span(V) and write
     subspace span(U), compared directly against 100 Monte Carlo draws of random r=16 subspaces in R^768.
  2. Exact rank- and singular-value-matched random pipe controls (replacing trained Delta = A S B^T
     with random orthogonal Q_1 S Q_2^T) -> WikiText-2 PPL & GELU pre-activation sign-crossing rate.
  3. SVD truncation intervention (keeping top k in {0, 2, 4, 8, 12, 16} singular directions of trained pipes).
"""

from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from run_gpt2_core_folding import DEVICE, load_wikitext2_blocks


def principal_angle_cosines(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Cosines of principal angles between column spaces of A [d, r] and B [d, r]."""
    Qa, _ = torch.linalg.qr(A)
    Qb, _ = torch.linalg.qr(B)
    return torch.linalg.svdvals(Qa.T @ Qb).clamp(0.0, 1.0)


def main() -> None:
    t0 = time.time()
    torch.manual_seed(0)
    np.random.seed(0)

    hf = AutoModelForCausalLM.from_pretrained("gpt2").to(DEVICE).eval()
    wt = load_wikitext2_blocks(seq_len=256)
    tr_b, te_b = wt["train"], wt["test"]
    keep_map = {0: 0, 1: 2, 2: 2, 3: 4, 4: 4, 5: 6, 6: 6, 7: 6, 8: 9, 9: 9, 10: 9, 11: 11}

    # Train Frozen-CoreFold-Paired-r16 (600 steps)
    d, r_tr = hf.config.n_embd, 16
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
    ln_f = copy.deepcopy(hf.transformer.ln_f).to(DEVICE)
    slots = slots.to(DEVICE)
    tr_params = list(slots.parameters()) + list(ln_f.parameters())
    opt = torch.optim.AdamW(tr_params, lr=2e-3, weight_decay=0.01)
    rng = torch.Generator().manual_seed(0)

    def fwd_with_deltas(xb, deltas_override=None):
        bb, tt = xb.shape
        pos_ = torch.arange(tt, device=DEVICE).unsqueeze(0)
        x_ = hf.transformer.wte(xb) + hf.transformer.wpe(pos_)
        for l_ in range(12):
            c_ = keep_map[l_]
            cb_ = hf.transformer.h[c_]
            sl_ = slots[l_]
            h1_ = sl_["ln_1"](x_)
            if deltas_override is None:
                h1_ = h1_ + (h1_ @ sl_.a_in_V) @ sl_.a_in_U.T
            else:
                h1_ = h1_ + h1_ @ deltas_override[l_]["a_in"]
            ya_ = cb_.attn(h1_)[0]
            if deltas_override is None:
                ya_ = ya_ + (ya_ @ sl_.a_out_V) @ sl_.a_out_U.T
            else:
                ya_ = ya_ + ya_ @ deltas_override[l_]["a_out"]
            x_ = x_ + sl_.g_a * ya_

            h2_ = sl_["ln_2"](x_)
            if deltas_override is None:
                h2_ = h2_ + (h2_ @ sl_.f_in_V) @ sl_.f_in_U.T
            else:
                h2_ = h2_ + h2_ @ deltas_override[l_]["f_in"]
            yf_ = cb_.mlp(h2_)
            if deltas_override is None:
                yf_ = yf_ + (yf_ @ sl_.f_out_V) @ sl_.f_out_U.T
            else:
                yf_ = yf_ + yf_ @ deltas_override[l_]["f_out"]
            x_ = x_ + sl_.g_f * yf_
        return hf.lm_head(ln_f(x_))

    for step in range(600):
        idx = torch.randint(0, tr_b.size(0), (16,), generator=rng)
        xb = tr_b[idx].to(DEVICE)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = fwd_with_deltas(xb)
            loss = F.cross_entropy(lg[:, :-1].reshape(-1, lg.size(-1)), xb[:, 1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(tr_params, 1.0)
        opt.step()
        lr_cur = 2e-3 * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step + 1) / 600)))
        for pg in opt.param_groups:
            pg["lr"] = lr_cur

    @torch.no_grad()
    def eval_ppl(deltas_override=None) -> float:
        tot_l, tot_t = 0.0, 0
        for i in range(0, te_b.size(0), 32):
            xb = te_b[i : i + 32].to(DEVICE)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = fwd_with_deltas(xb, deltas_override=deltas_override)
                loss = F.cross_entropy(lg[:, :-1].reshape(-1, lg.size(-1)), xb[:, 1:].reshape(-1), reduction="sum")
            tot_l += float(loss.item())
            tot_t += xb[:, 1:].numel()
        return math.exp(tot_l / tot_t)

    ppl_trained = eval_ppl()
    print(f"Trained Frozen-CoreFold-Paired-r16 PPL: {ppl_trained:.2f}")

    # 1) Monte Carlo baseline for random r=16 subspaces in R^768
    mc_mean_cos, mc_max_cos, mc_skew = [], [], []
    with torch.no_grad():
        for _ in range(100):
            A = torch.randn(d, r_tr, dtype=torch.float64)
            B = torch.randn(d, r_tr, dtype=torch.float64)
            cs = principal_angle_cosines(A, B)
            mc_mean_cos.append(cs.mean().item())
            mc_max_cos.append(cs.max().item())
            D = A @ B.T
            mc_skew.append((0.5 * (D - D.T)).norm().item() / D.norm().item())

        trained_angles = []
        for l, c in keep_map.items():
            if l == c:
                continue
            sl = slots[l]
            cs_a = principal_angle_cosines(sl.a_in_V.double().cpu(), sl.a_in_U.double().cpu())
            cs_f = principal_angle_cosines(sl.f_in_V.double().cpu(), sl.f_in_U.double().cpu())
            trained_angles.append({
                "pair": f"{l}->{c}",
                "attn_mean_cos": round(cs_a.mean().item(), 4),
                "attn_max_cos": round(cs_a.max().item(), 4),
                "ffn_mean_cos": round(cs_f.mean().item(), 4),
                "ffn_max_cos": round(cs_f.max().item(), 4),
            })

    print(f"Random r=16 in R^768 MC baseline: mean_cos={np.mean(mc_mean_cos):.4f}±{np.std(mc_mean_cos):.4f}, max_cos={np.mean(mc_max_cos):.4f}, skew={np.mean(mc_skew):.4f}")
    print(f"Trained pipes (6 folded layers) : attn_mean_cos={np.mean([x['attn_mean_cos'] for x in trained_angles]):.4f}, ffn_mean_cos={np.mean([x['ffn_mean_cos'] for x in trained_angles]):.4f}")

    # 2) SVD truncation intervention (k in {0, 2, 4, 8, 12, 16})
    svd_curve = {}
    with torch.no_grad():
        for k in [0, 2, 4, 8, 12, 16]:
            ov = []
            for l in range(12):
                sl = slots[l]
                d_l = {}
                for key in ("a_in", "a_out", "f_in", "f_out"):
                    D = (getattr(sl, f"{key}_V") @ getattr(sl, f"{key}_U").T).float()
                    if k == 0:
                        d_l[key] = torch.zeros_like(D)
                    else:
                        A, S, Bh = torch.linalg.svd(D, full_matrices=False)
                        d_l[key] = (A[:, :k] * S[:k].unsqueeze(0)) @ Bh[:k, :]
                ov.append(d_l)
            p_k = eval_ppl(ov)
            svd_curve[f"k{k}"] = round(p_k, 2)
            print(f"  SVD truncation k={k:2d} -> Test PPL = {p_k:.2f}")

    # 3) Exact rank- and singular-value-matched RANDOM pipe controls (5 draws) + GELU sign-crossing rate!
    cal = tr_b[:16].to(DEVICE)
    H2 = {}
    with torch.no_grad():
        pos = torch.arange(cal.size(1), device=DEVICE).unsqueeze(0)
        x = hf.transformer.wte(cal) + hf.transformer.wpe(pos)
        for l, blk in enumerate(hf.transformer.h):
            x1 = x + blk.attn(blk.ln_1(x))[0]
            H2[l] = blk.ln_2(x1).reshape(-1, d).float()
            x = x1 + blk.mlp(blk.ln_2(x1))

        # Trained GELU sign-crossing rate
        tr_cross = []
        for l, c in keep_map.items():
            if l == c:
                continue
            sl = slots[l]
            cb = hf.transformer.h[c]
            Xf = H2[l]
            pre_raw = cb.mlp.c_fc(Xf)
            pre_tr = cb.mlp.c_fc(Xf + (Xf @ sl.f_in_V) @ sl.f_in_U.T)
            tr_cross.append(((pre_raw > 0) != (pre_tr > 0)).float().mean().item())

        rand_ppls, rand_cross = [], []
        for draw in range(5):
            torch.manual_seed(100 + draw)
            ov = []
            dcross = []
            for l in range(12):
                sl = slots[l]
                d_l = {}
                for key in ("a_in", "a_out", "f_in", "f_out"):
                    D = (getattr(sl, f"{key}_V") @ getattr(sl, f"{key}_U").T).float()
                    S = torch.linalg.svdvals(D)[:r_tr]
                    Q1, _ = torch.linalg.qr(torch.randn(d, r_tr, device=DEVICE))
                    Q2, _ = torch.linalg.qr(torch.randn(d, r_tr, device=DEVICE))
                    d_l[key] = (Q1 * S.unsqueeze(0)) @ Q2.T
                ov.append(d_l)
                if l != keep_map[l]:
                    cb = hf.transformer.h[keep_map[l]]
                    Xf = H2[l]
                    pre_raw = cb.mlp.c_fc(Xf)
                    pre_rd = cb.mlp.c_fc(Xf + Xf @ d_l["f_in"])
                    dcross.append(((pre_raw > 0) != (pre_rd > 0)).float().mean().item())
            rand_ppls.append(eval_ppl(ov))
            rand_cross.append(float(np.mean(dcross)))

    print(f"  Trained pipes: PPL={ppl_trained:.2f} | mean GELU sign-crossing={100*np.mean(tr_cross):.2f}%")
    print(f"  Rank/SV-matched RANDOM pipes (5 draws): PPL={np.mean(rand_ppls):.2f}±{np.std(rand_ppls):.2f} | mean GELU sign-crossing={100*np.mean(rand_cross):.2f}%")

    out = {
        "trained_ppl": round(ppl_trained, 2),
        "mc_random_r16_in_R768": {
            "mean_principal_cos": round(float(np.mean(mc_mean_cos)), 4),
            "std_principal_cos": round(float(np.std(mc_mean_cos)), 4),
            "max_principal_cos": round(float(np.mean(mc_max_cos)), 4),
            "skew_frac": round(float(np.mean(mc_skew)), 4),
        },
        "trained_principal_angles": trained_angles,
        "svd_truncation_curve_ppl": svd_curve,
        "trained_gelu_sign_crossing_mean": round(float(np.mean(tr_cross)), 4),
        "random_sv_matched_control": {
            "ppl_mean": round(float(np.mean(rand_ppls)), 2),
            "ppl_std": round(float(np.std(rand_ppls)), 2),
            "gelu_sign_crossing_mean": round(float(np.mean(rand_cross)), 4),
        },
    }
    p = Path("results/pipe_steering_controls.json")
    p.write_text(json.dumps(out, indent=2))
    print(f"Saved {p} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
