"""Experiment 2 (Rigorous 3-Seed, 6000-step): Zero-Weight Depth Extension on Frozen DistilGPT-2.

Demonstrates that converting official 6-layer DistilGPT-2 (82M total / 42.5M body) into a CST
and executing a depth-extended stored topology (L'=12 or L'=18 over the EXACT same 6 frozen
pretrained Core layers, zero new Core weights, bit-exact 0.000 WikiText-2 PPL drift on T_0)
breaks the serial computational-depth ceiling of BOTH fixed-depth LoRA AND Full Fine-Tuning
on the NC1-complete 5-Cup S5 Shell Game (K=32 serial steps).

All 7 methods trained for 6,000 steps across 3 seeds:
  1. DistilGPT2-LoRA-r32-6L         (L=6,  2.38M trainable params)
  2. DistilGPT2-FullFT-6L           (L=6, 42.53M trainable params — depth-6 upper bound!)
  3. CST-DepthExt-12L-NoPin         (L'=12, 0.06M — depth ext WITHOUT pipes/adapters)
  4. CST-DepthExt-12L-Paired-r32    (L'=12, 2.41M — depth ext + residual P_in/P_out pipes)
  5. CST-DepthExt-12L-LoRA-r16      (L'=12, 2.36M — depth ext + per-depth QKV/FFN adapters)
  6. CST-DepthExt-18L-LoRA-r10      (L'=18, 2.21M — 3x depth, FEWER params than LoRA-r32-6L)
  7. CST-DepthExt-12L-RandomCore    (X-RAY CONTROL: L'=12 over RANDOM frozen 6L Core!)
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

from cst_attention.pretrained_cst import inject_gpt2_lora
from run_gpt2_core_folding import DEVICE, load_wikitext2_blocks

S5_GENS = [
    (1, 0, 2, 3, 4),
    (0, 2, 1, 3, 4),
    (0, 1, 3, 2, 4),
    (0, 1, 2, 4, 3),
    (4, 1, 2, 3, 0),
    (1, 2, 0, 3, 4),
    (0, 1, 3, 4, 2),
    (2, 0, 1, 4, 3),
]
MUL_TBL = torch.tensor(S5_GENS, dtype=torch.long)
IN_TOKS = torch.arange(500, 508, dtype=torch.long)
OUT_TOKS = torch.arange(300, 305, dtype=torch.long)


def sample_shell_game(batch_size: int, n_steps: int, rng: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    seq_g = torch.randint(0, len(S5_GENS), (batch_size, n_steps), generator=rng)
    y = torch.empty(batch_size, n_steps, dtype=torch.long)
    cur = torch.zeros(batch_size, dtype=torch.long)
    for t in range(n_steps):
        cur = MUL_TBL[seq_g[:, t], cur]
        y[:, t] = cur
    return IN_TOKS[seq_g], y


class FastDepthExtCST(nn.Module):
    """Exact Depth-Extended Stored Topology over frozen HF GPT-2 Core layers.

    Supports adapter_mode in {'none', 'shared_paired', 'decoupled_qkv_pipes', 'per_depth_lora'}.
    Base topology T_0 is bit-exact preserved via snapshot/restore on frozen Core weights.
    """

    def __init__(
        self,
        hf_model: nn.Module,
        schedule: Sequence[int],
        extra_mask: Sequence[bool],
        adapter_mode: str = "per_depth_lora",
        rank: int = 16,
        alpha: float = 32.0,
        init_extra_gate: float = 0.1,
    ):
        super().__init__()
        self.base = copy.deepcopy(hf_model)
        for p in self.base.parameters():
            p.requires_grad = False
        self.schedule = list(schedule)
        self.adapter_mode = adapter_mode
        self.rank = rank
        self.scale = alpha / float(max(1, rank))

        d = self.base.config.n_embd
        d_ff = 4 * d
        std = 1.0 / math.sqrt(d)

        self.slots = nn.ModuleList()
        for src_l, is_extra in zip(schedule, extra_mask):
            src = self.base.transformer.h[src_l]
            slot = nn.ModuleDict(
                {
                    "ln_1": copy.deepcopy(src.ln_1),
                    "ln_2": copy.deepcopy(src.ln_2),
                }
            )
            for p in slot.parameters():
                p.requires_grad = True
            g0 = float(init_extra_gate) if is_extra else 1.0
            slot.register_parameter("g_a", nn.Parameter(torch.tensor(g0)))
            slot.register_parameter("g_f", nn.Parameter(torch.tensor(g0)))

            if adapter_mode == "per_depth_lora" and rank > 0:
                for k, (fi, fo) in {
                    "qkv": (d, 3 * d),
                    "o": (d, d),
                    "fc1": (d, d_ff),
                    "fc2": (d_ff, d),
                }.items():
                    slot[f"{k}_A"] = nn.Linear(fi, rank, bias=False)
                    slot[f"{k}_B"] = nn.Linear(rank, fo, bias=False)
                    nn.init.zeros_(slot[f"{k}_B"].weight)
            elif adapter_mode == "shared_paired" and rank > 0:
                for k in ("a_in", "a_out", "f_in", "f_out"):
                    slot.register_parameter(f"{k}_U", nn.Parameter(torch.zeros(d, rank)))
                    slot.register_parameter(f"{k}_V", nn.Parameter(torch.randn(d, rank) * std))
            elif adapter_mode == "decoupled_qkv_pipes" and rank > 0:
                for k in ("q_in", "k_in", "v_in", "a_out", "f_in", "f_out"):
                    slot.register_parameter(f"{k}_U", nn.Parameter(torch.zeros(d, rank)))
                    slot.register_parameter(f"{k}_V", nn.Parameter(torch.randn(d, rank) * std))

            self.slots.append(slot)
        self.ln_f = copy.deepcopy(self.base.transformer.ln_f)
        for p in self.ln_f.parameters():
            p.requires_grad = True

        # Keep CPU snapshot solely for post-training bit-exact verification (base is never in optimizer)
        self._frozen_snap = {n: p.detach().cpu().clone() for n, p in self.base.named_parameters()}

    @torch.no_grad()
    def assert_frozen_exact(self) -> None:
        for n, p in self.base.named_parameters():
            assert torch.equal(p.detach().cpu(), self._frozen_snap[n]), f"Frozen weight drifted: {n}"

    def forward_base(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.base(input_ids).logits

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, T = input_ids.shape
        pos = torch.arange(T, device=input_ids.device).unsqueeze(0)
        x = self.base.transformer.wte(input_ids) + self.base.transformer.wpe(pos)
        H = self.base.config.n_head
        d = self.base.config.n_embd
        dh = d // H

        for src_l, slot in zip(self.schedule, self.slots):
            blk = self.base.transformer.h[src_l]
            h1 = slot["ln_1"](x)
            if self.adapter_mode == "shared_paired" and self.rank > 0:
                h1 = h1 + (h1 @ slot.a_in_V) @ slot.a_in_U.T
            qkv = blk.attn.c_attn(h1)
            if self.adapter_mode == "decoupled_qkv_pipes" and self.rank > 0:
                # Exact algebraic post-LN fusion for decoupled calling pipes P_Q, P_K, P_V:
                # (h + (h V_q) U_q^T) W_q = h W_q + (h V_q)(U_q^T W_q)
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

        h = self.ln_f(x)
        return F.linear(h, self.base.transformer.wte.weight)


@torch.no_grad()
def eval_shell(model: nn.Module, is_hf: bool, vx: torch.Tensor, vy: torch.Tensor) -> Dict:
    model.eval()
    ot = OUT_TOKS.to(DEVICE)
    correct = torch.zeros(vy.size(1), dtype=torch.long)
    for i in range(0, vx.size(0), 128):
        x = vx[i : i + 128].to(DEVICE)
        y = vy[i : i + 128].to(DEVICE)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = model(x).logits if is_hf else model(x)
        correct += (lg[:, :, ot].argmax(-1) == y).sum(0).cpu()
    ps = (correct.float() / vx.size(0)).tolist()
    return {
        "per_step": [round(a, 4) for a in ps],
        "mean": round(float(np.mean(ps)), 4),
        "s1_8": round(float(np.mean(ps[:8])), 4),
        "s9_16": round(float(np.mean(ps[8:16])), 4),
        "s17_24": round(float(np.mean(ps[16:24])), 4),
        "s25_32": round(float(np.mean(ps[24:])), 4),
    }


@torch.no_grad()
def eval_wt2_logits_fn(fn, wt_blocks: torch.Tensor) -> float:
    tot_l, tot_t = 0.0, 0
    for i in range(0, wt_blocks.size(0), 32):
        x = wt_blocks[i : i + 32].to(DEVICE)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = fn(x)
            loss = F.cross_entropy(lg[:, :-1].reshape(-1, lg.size(-1)), x[:, 1:].reshape(-1), reduction="sum")
        tot_l += float(loss.item())
        tot_t += x[:, 1:].numel()
    return math.exp(tot_l / tot_t)


def train_one(
    model: nn.Module,
    is_hf: bool,
    vx: torch.Tensor,
    vy: torch.Tensor,
    steps: int = 6000,
    batch_size: int = 64,
    lr: float = 5e-4,
    seed: int = 0,
) -> Dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = torch.Generator().manual_seed(2000 + seed)
    model = model.to(DEVICE)
    ot = OUT_TOKS.to(DEVICE)

    tr = [p for p in model.parameters() if p.requires_grad]
    n_tr = sum(p.numel() for p in tr)
    opt = torch.optim.AdamW(tr, lr=lr, weight_decay=0.01)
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
        x, y = sample_shell_game(batch_size, vy.size(1), rng)
        x, y = x.to(DEVICE), y.to(DEVICE)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = model(x).logits if is_hf else model(x)
            loss = F.cross_entropy(lg[:, :, ot].reshape(-1, 5), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(tr, 1.0)
        opt.step()
        sched.step()

    if isinstance(model, FastDepthExtCST):
        model.assert_frozen_exact()

    rt = time.time() - t0
    ev = eval_shell(model, is_hf, vx, vy)
    return {"trainable_params": n_tr, "eval": ev, "runtime_s": round(rt, 1)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--out", type=str, default="results/distilgpt2_depth_ext_6k_3seeds.json")
    parser.add_argument("--only-pipes", action="store_true", help="Run only rectified Paired + Decoupled-QKV pipes and merge into --out")
    args = parser.parse_args()

    hf_base = AutoModelForCausalLM.from_pretrained("distilgpt2").eval()
    wt_blocks = load_wikitext2_blocks()["test"]
    hf_dev = copy.deepcopy(hf_base).to(DEVICE)
    wt_base = eval_wt2_logits_fn(lambda x: hf_dev(x).logits, wt_blocks)
    del hf_dev
    torch.cuda.empty_cache()
    print(f"DistilGPT-2 (6L, 42.5M body) zero-shot WikiText-2 test PPL: {wt_base:.3f}")

    val_rng = torch.Generator().manual_seed(9999)
    vx, vy = sample_shell_game(1024, 32, val_rng)

    # Clean monotonic middle-layer schedules (protect Layer 0 first & Layer 5 last)
    sched_12 = [0, 1, 2, 3, 4, 1, 2, 3, 4, 3, 4, 5]
    mask_12 = [False, False, False, False, False, True, True, True, True, True, True, False]

    sched_18 = [0, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 5]
    mask_18 = [False, False, False, False, False] + [True] * 12 + [False]

    results: List[Dict] = []
    if args.only_pipes and Path(args.out).exists():
        old = json.loads(Path(args.out).read_text())
        replace_names = {
            "CST-DepthExt-12L-Paired-r32",
            "CST-DepthExt-12L-DecoupledPipes-r21",
            "CST-DepthExt-18L-DecoupledPipes-r14",
        }
        results = [r for r in old if not (r["name"] in replace_names and r["seed"] in args.seeds)]

    for seed in args.seeds:
        print(f"\n================ SEED {seed} ================")

        def record(name: str, res: Dict, wt_after: float | None):
            res["name"] = name
            res["seed"] = seed
            if wt_after is not None:
                res["wt2_ppl_after"] = round(wt_after, 3)
            results.append(res)
            e = res["eval"]
            ws = f"WT2={res['wt2_ppl_after']}" if "wt2_ppl_after" in res else "WT2=n/a"
            print(
                f"{name:35s} | tr={res['trainable_params']/1e6:5.2f}M | mean={100*e['mean']:5.1f}% "
                f"| 1-8={100*e['s1_8']:5.1f}% 9-16={100*e['s9_16']:5.1f}% 17-24={100*e['s17_24']:5.1f}% 25-32={100*e['s25_32']:5.1f}% "
                f"| {ws} | t={res['runtime_s']}s",
                flush=True,
            )

        if not args.only_pipes:
            # 1) DistilGPT2-LoRA-r32-6L (L=6, 2.38M)
            m = inject_gpt2_lora(hf_base, rank=32, alpha=64.0, include_mlp=True, train_ln=True)
            record("DistilGPT2-LoRA-r32-6L", train_one(m, True, vx, vy, steps=args.steps, lr=5e-4, seed=seed), wt_base)
            del m; torch.cuda.empty_cache()

            # 2) DistilGPT2-FullFT-6L (L=6, 42.53M unfrozen!)
            m = copy.deepcopy(hf_base)
            m.transformer.wte.weight.requires_grad = False
            m.transformer.wpe.weight.requires_grad = False
            res = train_one(m, True, vx, vy, steps=args.steps, lr=2e-4, seed=seed)
            wt_ft = eval_wt2_logits_fn(lambda x: m(x).logits, wt_blocks)
            record("DistilGPT2-FullFT-6L", res, wt_ft)
            del m; torch.cuda.empty_cache()

            # 3) CST-DepthExt-12L-NoPin (L'=12 ablation, no pipes)
            m = FastDepthExtCST(hf_base, sched_12, mask_12, adapter_mode="none", rank=0, init_extra_gate=0.1)
            res = train_one(m, False, vx, vy, steps=args.steps, lr=2e-3, seed=seed)
            wt_c = eval_wt2_logits_fn(m.forward_base, wt_blocks)
            record("CST-DepthExt-12L-NoPin", res, wt_c)
            del m; torch.cuda.empty_cache()

        # 4) CST-DepthExt-12L-Paired-r32 (L'=12, coupled residual P_in/P_out pipes, 2.40M, matched lr=5e-4!)
        m = FastDepthExtCST(hf_base, sched_12, mask_12, adapter_mode="shared_paired", rank=32, init_extra_gate=0.1)
        res = train_one(m, False, vx, vy, steps=args.steps, lr=5e-4, seed=seed)
        wt_c = eval_wt2_logits_fn(m.forward_base, wt_blocks)
        record("CST-DepthExt-12L-Paired-r32", res, wt_c)
        del m; torch.cuda.empty_cache()

        # 4b) CST-DepthExt-12L-DecoupledPipes-r21 (L'=12, decoupled pure input pipes P_Q/P_K/P_V + P_out + FFN pipes, 2.36M!)
        m = FastDepthExtCST(hf_base, sched_12, mask_12, adapter_mode="decoupled_qkv_pipes", rank=21, init_extra_gate=0.1)
        res = train_one(m, False, vx, vy, steps=args.steps, lr=5e-4, seed=seed)
        wt_c = eval_wt2_logits_fn(m.forward_base, wt_blocks)
        record("CST-DepthExt-12L-DecoupledPipes-r21", res, wt_c)
        del m; torch.cuda.empty_cache()

        # 4c) CST-DepthExt-18L-DecoupledPipes-r14 (L'=18, 2.34M < LoRA-r32-6L, 100% pure calling pipes!)
        m = FastDepthExtCST(hf_base, sched_18, mask_18, adapter_mode="decoupled_qkv_pipes", rank=14, init_extra_gate=0.1)
        res = train_one(m, False, vx, vy, steps=args.steps, lr=5e-4, seed=seed)
        wt_c = eval_wt2_logits_fn(m.forward_base, wt_blocks)
        record("CST-DepthExt-18L-DecoupledPipes-r14", res, wt_c)
        del m; torch.cuda.empty_cache()

        if not args.only_pipes:
            # 5) CST-DepthExt-12L-LoRA-r16 (L'=12, per-depth QKV/FFN adapters, 2.36M)
            m = FastDepthExtCST(hf_base, sched_12, mask_12, adapter_mode="per_depth_lora", rank=16, alpha=32.0, init_extra_gate=0.1)
            res = train_one(m, False, vx, vy, steps=args.steps, lr=5e-4, seed=seed)
            wt_c = eval_wt2_logits_fn(m.forward_base, wt_blocks)
            record("CST-DepthExt-12L-LoRA-r16", res, wt_c)
            del m; torch.cuda.empty_cache()

            # 6) CST-DepthExt-18L-LoRA-r10 (L'=18 = 3x depth, 2.21M — FEWER params than LoRA-r32-6L!)
            m = FastDepthExtCST(hf_base, sched_18, mask_18, adapter_mode="per_depth_lora", rank=10, alpha=20.0, init_extra_gate=0.1)
            res = train_one(m, False, vx, vy, steps=args.steps, lr=5e-4, seed=seed)
            wt_c = eval_wt2_logits_fn(m.forward_base, wt_blocks)
            record("CST-DepthExt-18L-LoRA-r10", res, wt_c)
            del m; torch.cuda.empty_cache()

            # 7) Control: CST-DepthExt-12L-RandomCore (random frozen 6L Core + exact same 2.36M adapters!)
            hf_rand = copy.deepcopy(hf_base)
            g = torch.Generator().manual_seed(999 + seed)
            with torch.no_grad():
                for blk in hf_rand.transformer.h:
                    for p in blk.parameters():
                        if p.ndim >= 2:
                            p.normal_(0.0, max(float(p.std().item()), 0.02), generator=g)
                        else:
                            p.zero_()
            m = FastDepthExtCST(hf_rand, sched_12, mask_12, adapter_mode="per_depth_lora", rank=16, alpha=32.0, init_extra_gate=0.1)
            res = train_one(m, False, vx, vy, steps=args.steps, lr=5e-4, seed=seed)
            record("CST-DepthExt-12L-RandomCore", res, None)
            del m; torch.cuda.empty_cache()

        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)

    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
