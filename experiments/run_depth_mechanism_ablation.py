"""3-Seed Mechanistic Decomposition of Calling-Convention Pipes & Loop Topology on Frozen DistilGPT-2 (S5).

Saves `results/depth_mechanism_ablation_3seeds.json` testing 6 tightly controlled,
parameter-matched (~2.35-2.41M) mechanistic ablations across 3 seeds (3,000 steps, identical lr=5e-4):
  1. Paired-Residual-r32        : Coupled P_in (Q/K/V share 1 pipe) + P_out
  2. Decoupled-QKV-Pipes-r21    : Separate pure input calling pipes P_Q, P_K, P_V + P_out + FFN pipes
  3. PerDepth-LoRA-Full-r16     : Standard per-depth QKV+O+FFN LoRA baseline
  4. Topo-AttnOnly-ExtraLoops   : Non-alternating extra depths (Attention only, skipping FFN)
  5. Topo-FFNOnly-ExtraLoops    : Non-alternating extra depths (FFN only, skipping Attention)
  6. Topo-Stutter-12L-LoRA-r16  : Local repeat schedule [0, 1,1, 2,2, 3,3, 4,4,4,4, 5] vs cyclic
  7. Topo-Cyclic+AttnRes-LoRA   : Cyclic 12L + depth-wise softmax Attention Residuals
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from run_distilgpt2_depth_ext import DEVICE, OUT_TOKS, eval_shell, sample_shell_game


class MechanisticDepthExtCST(nn.Module):
    def __init__(
        self,
        hf_model: nn.Module,
        schedule: Sequence[int],
        extra_mask: Sequence[bool],
        adapter_mode: str = "per_depth_lora",
        extra_sublayer: str = "both",
        use_attnres: bool = False,
        rank: int = 16,
        alpha: float = 32.0,
        init_extra_gate: float = 0.1,
    ):
        super().__init__()
        self.base = copy.deepcopy(hf_model)
        for p in self.base.parameters():
            p.requires_grad = False
        self.schedule = list(schedule)
        self.extra_mask = list(extra_mask)
        self.adapter_mode = adapter_mode
        self.extra_sublayer = extra_sublayer
        self.use_attnres = use_attnres
        self.rank = rank
        self.scale = alpha / float(max(1, rank))

        d = self.base.config.n_embd
        d_ff = 4 * d
        std = 1.0 / math.sqrt(d)

        self.slots = nn.ModuleList()
        for depth_idx, (src_l, is_extra) in enumerate(zip(schedule, extra_mask)):
            src = self.base.transformer.h[src_l]
            run_a = (not is_extra) or (extra_sublayer in ("both", "attn_only"))
            run_f = (not is_extra) or (extra_sublayer in ("both", "ffn_only"))
            slot = nn.ModuleDict()
            if run_a:
                slot["ln_1"] = copy.deepcopy(src.ln_1)
            if run_f:
                slot["ln_2"] = copy.deepcopy(src.ln_2)
            for p in slot.parameters():
                p.requires_grad = True

            g0 = float(init_extra_gate) if is_extra else 1.0
            slot.register_parameter("g_a", nn.Parameter(torch.tensor(g0)))
            slot.register_parameter("g_f", nn.Parameter(torch.tensor(g0)))

            if use_attnres and depth_idx > 0:
                slot.register_parameter("ar_q", nn.Parameter(torch.zeros(d)))
                b_init = torch.zeros(depth_idx + 1)
                b_init[-1] = 4.0
                slot.register_parameter("ar_bias", nn.Parameter(b_init))

            if rank > 0:
                if adapter_mode == "per_depth_lora":
                    specs = {}
                    if run_a:
                        specs.update({"qkv": (d, 3 * d), "o": (d, d)})
                    if run_f:
                        specs.update({"fc1": (d, d_ff), "fc2": (d_ff, d)})
                    for k, (fi, fo) in specs.items():
                        slot[f"{k}_A"] = nn.Linear(fi, rank, bias=False)
                        slot[f"{k}_B"] = nn.Linear(rank, fo, bias=False)
                        nn.init.zeros_(slot[f"{k}_B"].weight)
                elif adapter_mode == "shared_paired":
                    keys = ([] if not run_a else ["a_in", "a_out"]) + ([] if not run_f else ["f_in", "f_out"])
                    for k in keys:
                        slot.register_parameter(f"{k}_U", nn.Parameter(torch.zeros(d, rank)))
                        slot.register_parameter(f"{k}_V", nn.Parameter(torch.randn(d, rank) * std))
                elif adapter_mode == "decoupled_qkv_pipes":
                    keys = ([] if not run_a else ["q_in", "k_in", "v_in", "a_out"]) + ([] if not run_f else ["f_in", "f_out"])
                    for k in keys:
                        slot.register_parameter(f"{k}_U", nn.Parameter(torch.zeros(d, rank)))
                        slot.register_parameter(f"{k}_V", nn.Parameter(torch.randn(d, rank) * std))

            self.slots.append(slot)

        self.ln_f = copy.deepcopy(self.base.transformer.ln_f)
        for p in self.ln_f.parameters():
            p.requires_grad = True

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, T = input_ids.shape
        pos = torch.arange(T, device=input_ids.device).unsqueeze(0)
        x = self.base.transformer.wte(input_ids) + self.base.transformer.wpe(pos)
        H = self.base.config.n_head
        d = self.base.config.n_embd
        dh = d // H

        hist = [x]
        for depth_idx, (src_l, is_extra, slot) in enumerate(zip(self.schedule, self.extra_mask, self.slots)):
            if self.use_attnres and depth_idx > 0:
                H_st = torch.stack(hist, dim=0)
                H_kn = H_st / (H_st.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt())
                logits = torch.einsum("lbtd,d->lbt", H_kn, slot.ar_q) + slot.ar_bias.view(-1, 1, 1)
                w = F.softmax(logits, dim=0)
                x = torch.einsum("lbt,lbtd->btd", w, H_st)

            blk = self.base.transformer.h[src_l]
            run_a = (not is_extra) or (self.extra_sublayer in ("both", "attn_only"))
            run_f = (not is_extra) or (self.extra_sublayer in ("both", "ffn_only"))

            if run_a:
                h1 = slot["ln_1"](x)
                if self.adapter_mode == "shared_paired" and self.rank > 0:
                    h1 = h1 + (h1 @ slot.a_in_V) @ slot.a_in_U.T
                qkv = blk.attn.c_attn(h1)
                if self.adapter_mode == "decoupled_qkv_pipes" and self.rank > 0:
                    W_q, W_k, W_v = blk.attn.c_attn.weight.split(d, dim=1)
                    dq = (h1 @ slot.q_in_V) @ (slot.q_in_U.T @ W_q)
                    dk = (h1 @ slot.k_in_V) @ (slot.k_in_U.T @ W_k)
                    dv = (h1 @ slot.v_in_V) @ (slot.v_in_U.T @ W_v)
                    qkv = qkv + torch.cat([dq, dk, dv], dim=-1)
                elif self.adapter_mode == "per_depth_lora" and self.rank > 0:
                    qkv = qkv + slot["qkv_B"](slot["qkv_A"](h1)) * self.scale

                q, k, v = qkv.split(d, dim=-1)
                q = q.view(B, T, H, dh).transpose(1, 2)
                k = k.view(B, T, H, dh).transpose(1, 2)
                v = v.view(B, T, H, dh).transpose(1, 2)
                ao = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                ao = ao.transpose(1, 2).contiguous().view(B, T, d)
                y_a = blk.attn.c_proj(ao)
                if self.adapter_mode == "per_depth_lora" and self.rank > 0:
                    y_a = y_a + slot["o_B"](slot["o_A"](ao)) * self.scale
                elif self.adapter_mode in ("shared_paired", "decoupled_qkv_pipes") and self.rank > 0:
                    y_a = y_a + (y_a @ slot.a_out_V) @ slot.a_out_U.T
                x = x + slot.g_a * y_a

            if run_f:
                h2 = slot["ln_2"](x)
                if self.adapter_mode in ("shared_paired", "decoupled_qkv_pipes") and self.rank > 0:
                    h2 = h2 + (h2 @ slot.f_in_V) @ slot.f_in_U.T
                f1 = blk.mlp.c_fc(h2)
                if self.adapter_mode == "per_depth_lora" and self.rank > 0:
                    f1 = f1 + slot["fc1_B"](slot["fc1_A"](h2)) * self.scale
                f1 = F.gelu(f1, approximate="tanh")
                y_f = blk.mlp.c_proj(f1)
                if self.adapter_mode == "per_depth_lora" and self.rank > 0:
                    y_f = y_f + slot["fc2_B"](slot["fc2_A"](f1)) * self.scale
                elif self.adapter_mode in ("shared_paired", "decoupled_qkv_pipes") and self.rank > 0:
                    y_f = y_f + (y_f @ slot.f_out_V) @ slot.f_out_U.T
                x = x + slot.g_f * y_f

            hist.append(x)

        h = self.ln_f(x)
        return F.linear(h, self.base.transformer.wte.weight)


def train_probe(name: str, model: nn.Module, vx: torch.Tensor, vy: torch.Tensor, steps: int = 3000, seed: int = 0) -> Dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = torch.Generator().manual_seed(2000 + seed)
    model = model.to(DEVICE)
    ot = OUT_TOKS.to(DEVICE)
    tr = [p for p in model.parameters() if p.requires_grad]
    n_tr = sum(p.numel() for p in tr)
    opt = torch.optim.AdamW(tr, lr=5e-4, weight_decay=0.01)
    warmup = max(100, steps // 15)

    def lr_fn(s: int) -> float:
        if s < warmup:
            return float(s + 1) / float(warmup)
        prog = float(s - warmup) / float(max(1, steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    t0 = time.time()
    model.train()
    for _ in range(steps):
        x, y = sample_shell_game(64, 32, rng)
        x, y = x.to(DEVICE), y.to(DEVICE)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = model(x)
            loss = F.cross_entropy(lg[:, :, ot].reshape(-1, 5), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(tr, 1.0)
        opt.step()
        sched.step()

    ev = eval_shell(model, False, vx, vy)
    dt = time.time() - t0
    print(
        f"  [s={seed}] {name:<28s} | tr={n_tr/1e6:5.2f}M | mean={ev['mean']*100:5.1f}% "
        f"| s9-16={ev['s9_16']*100:5.1f}% | s17-24={ev['s17_24']*100:5.1f}% | {dt:4.1f}s",
        flush=True,
    )
    return {"name": name, "seed": seed, "trainable_params": n_tr, "eval": ev, "runtime_s": round(dt, 1)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--out", type=str, default="results/depth_mechanism_ablation_3seeds.json")
    args = parser.parse_args()

    hf = AutoModelForCausalLM.from_pretrained("distilgpt2")
    vrng = torch.Generator().manual_seed(9999)
    vx, vy = sample_shell_game(1024, 32, vrng)

    cyc_sched = [0, 1, 2, 3, 4, 1, 2, 3, 4, 3, 4, 5]
    cyc_extra = [False, False, False, False, False, True, True, True, True, True, True, False]
    stut_sched = [0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 4, 5]
    stut_extra = [False, False, True, False, True, False, True, False, True, True, True, False]

    results: List[Dict] = []
    for seed in args.seeds:
        print(f"\n=== MECHANISM ABLATION SEED {seed} ===")
        specs = [
            ("Paired-Residual-r32",       lambda: MechanisticDepthExtCST(hf, cyc_sched, cyc_extra, adapter_mode="shared_paired",       rank=32)),
            ("Decoupled-QKV-Pipes-r21",   lambda: MechanisticDepthExtCST(hf, cyc_sched, cyc_extra, adapter_mode="decoupled_qkv_pipes", rank=21)),
            ("PerDepth-LoRA-Full-r16",    lambda: MechanisticDepthExtCST(hf, cyc_sched, cyc_extra, adapter_mode="per_depth_lora",      rank=16)),
            ("Topo-AttnOnly-ExtraLoops",  lambda: MechanisticDepthExtCST(hf, cyc_sched, cyc_extra, adapter_mode="per_depth_lora",      extra_sublayer="attn_only", rank=23)),
            ("Topo-FFNOnly-ExtraLoops",   lambda: MechanisticDepthExtCST(hf, cyc_sched, cyc_extra, adapter_mode="per_depth_lora",      extra_sublayer="ffn_only",  rank=19)),
            ("Topo-Stutter-12L-LoRA-r16", lambda: MechanisticDepthExtCST(hf, stut_sched, stut_extra, adapter_mode="per_depth_lora",    rank=16)),
            ("Topo-Cyclic+AttnRes-LoRA",  lambda: MechanisticDepthExtCST(hf, cyc_sched, cyc_extra, adapter_mode="per_depth_lora",      use_attnres=True, rank=16)),
        ]
        for name, fn in specs:
            m = fn()
            results.append(train_probe(name, m, vx, vy, steps=args.steps, seed=seed))
            del m
            torch.cuda.empty_cache()
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
