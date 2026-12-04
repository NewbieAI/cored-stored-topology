"""Experiment 4A: Post-Hoc Core Folding on Modern 1.5B LLM (Qwen2.5-1.5B: GQA, RoPE, RMSNorm, SwiGLU).

Verifies exact lossless conversion of Qwen2.5-1.5B (28 layers, 12Q/2KV GQA, d=1536, d_ff=8960,
1.31B Transformer body) into CST, then evaluates 50% (14 Core layers) and 64% (10 Core layers)
Frozen-Core Folding on WikiText-2 at EXACTLY MATCHED trainable parameter budgets (~11.0M):

  50% Frozen-Core Compression (14 Core Layers = 655.2M body, ZERO Core weight updates):
    1. Frozen-LayerDrop-ShortGPT-14L     (ShortGPT top-14 layers, RMSNorm only)
    2. Frozen-LayerDrop-Matched14L       (EXACT same 14 protected-end layers, RMSNorm only)
    3. Frozen-LayerDrop-Matched14L-LoRA  (EXACT same 14 layers + 11.01M LoRA r=19, L=14!)
    4. Frozen-CoreFold-14to28-NoPin      (28 depths over same 14 layers, RMSNorm+gates only)
    5. Frozen-CoreFold-14to28-Pin-r64    (28 depths + 11.01M P_in pipes)
    6. Frozen-CoreFold-14to28-Pout-r64   (28 depths + 11.01M P_out pipes)
    7. Frozen-CoreFold-14to28-Paired-r32 (28 depths + 11.01M Paired pipes — exact param match to LoRA!)

  64% Extreme Frozen-Core Compression (10 Core Layers = 468.0M body, ZERO Core weight updates):
    8. Frozen-LayerDrop-Matched10L-LoRA  (10 layers + 11.00M LoRA r=27, L=10)
    9. Frozen-CoreFold-10to28-NoPin      (28 depths over same 10 layers, NoPin)
   10. Frozen-CoreFold-10to28-Paired-r32 (28 depths over same 10 layers + 11.01M Paired pipes)
"""

from __future__ import annotations

import argparse
import copy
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
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_qwen_wt2(path: str = "data/wikitext2_qwen25.pt", seq_len: int = 256) -> Dict[str, torch.Tensor]:
    raw = torch.load(path, weights_only=True)
    out = {}
    for split, ids in raw.items():
        n = (ids.numel() // seq_len) * seq_len
        out[split] = ids[:n].view(-1, seq_len)
    return out


class LoRALinear(nn.Module):
    def __init__(self, base_linear: nn.Linear, rank: int, alpha: float = 32.0):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad = False
        in_f = base_linear.in_features
        out_f = base_linear.out_features
        self.scale = alpha / float(rank)
        self.A = nn.Parameter(torch.randn(in_f, rank, dtype=torch.bfloat16) * (1.0 / math.sqrt(in_f)))
        self.B = nn.Parameter(torch.zeros(rank, out_f, dtype=torch.bfloat16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + ((x @ self.A) @ self.B) * self.scale


class Qwen25CST(nn.Module):
    """Exact CST view over a compact pool of kept Qwen2.5 decoder layers (GQA + RoPE + SwiGLU)."""

    def __init__(
        self,
        hf_model: nn.Module,
        kept_layer_ids: Sequence[int],
        depth_to_core_idx: Sequence[int],
        source_norm_ids: Sequence[int],
        pipe_mode: str = "none",
        pipe_rank: int = 0,
        lora_rank: int = 0,
    ):
        super().__init__()
        self.config = hf_model.config
        d = self.config.hidden_size
        self.d_model = d
        self.pipe_mode = pipe_mode
        self.pipe_rank = pipe_rank
        self.depth_to_core_idx = list(depth_to_core_idx)

        # Shared frozen embeddings, rotary_emb, lm_head
        self.embed_tokens = hf_model.model.embed_tokens
        self.rotary_emb = hf_model.model.rotary_emb
        self.lm_head = hf_model.lm_head
        for m in (self.embed_tokens, self.lm_head):
            for p in m.parameters():
                p.requires_grad = False

        # Core pool: ONLY kept layers (deepcopied cleanly when LoRA is injected, otherwise referenced & frozen)
        self.core_layers = nn.ModuleList()
        for lid in kept_layer_ids:
            layer = copy.deepcopy(hf_model.model.layers[lid])
            for p in layer.parameters():
                p.requires_grad = False
            if lora_rank > 0:
                for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    setattr(layer.self_attn, attr, LoRALinear(getattr(layer.self_attn, attr), rank=lora_rank, alpha=float(lora_rank)))
                for attr in ("gate_proj", "up_proj", "down_proj"):
                    setattr(layer.mlp, attr, LoRALinear(getattr(layer.mlp, attr), rank=lora_rank, alpha=float(lora_rank)))
            self.core_layers.append(layer)

        # Per-depth stored topology slots (RMSNorms + scalar gates + calling-convention pipes)
        self.slots = nn.ModuleList()
        std = 1.0 / math.sqrt(d)
        for src_l in source_norm_ids:
            src = hf_model.model.layers[src_l]
            slot = nn.ModuleDict(
                {
                    "in_norm": copy.deepcopy(src.input_layernorm),
                    "post_norm": copy.deepcopy(src.post_attention_layernorm),
                }
            )
            for p in slot.parameters():
                p.requires_grad = True
            slot.register_parameter("g_a", nn.Parameter(torch.tensor(1.0, dtype=torch.bfloat16)))
            slot.register_parameter("g_f", nn.Parameter(torch.tensor(1.0, dtype=torch.bfloat16)))

            if pipe_rank > 0 and pipe_mode != "none":
                if pipe_mode in ("pin", "paired"):
                    slot.register_parameter("a_in_U", nn.Parameter(torch.zeros(d, pipe_rank, dtype=torch.bfloat16)))
                    slot.register_parameter("a_in_V", nn.Parameter(torch.randn(d, pipe_rank, dtype=torch.bfloat16) * std))
                    slot.register_parameter("f_in_U", nn.Parameter(torch.zeros(d, pipe_rank, dtype=torch.bfloat16)))
                    slot.register_parameter("f_in_V", nn.Parameter(torch.randn(d, pipe_rank, dtype=torch.bfloat16) * std))
                elif pipe_mode == "decoupled_qkv":
                    for k in ("q_in", "k_in", "v_in", "f_in"):
                        slot.register_parameter(f"{k}_U", nn.Parameter(torch.zeros(d, pipe_rank, dtype=torch.bfloat16)))
                        slot.register_parameter(f"{k}_V", nn.Parameter(torch.randn(d, pipe_rank, dtype=torch.bfloat16) * std))
                if pipe_mode in ("pout", "paired", "decoupled_qkv"):
                    slot.register_parameter("a_out_U", nn.Parameter(torch.zeros(d, pipe_rank, dtype=torch.bfloat16)))
                    slot.register_parameter("a_out_V", nn.Parameter(torch.randn(d, pipe_rank, dtype=torch.bfloat16) * std))
                    slot.register_parameter("f_out_U", nn.Parameter(torch.zeros(d, pipe_rank, dtype=torch.bfloat16)))
                    slot.register_parameter("f_out_V", nn.Parameter(torch.randn(d, pipe_rank, dtype=torch.bfloat16) * std))
            self.slots.append(slot)

        self.norm = copy.deepcopy(hf_model.model.norm)
        for p in self.norm.parameters():
            p.requires_grad = True

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, T = input_ids.shape
        x = self.embed_tokens(input_ids)
        pos_ids = torch.arange(T, device=input_ids.device).unsqueeze(0)
        pos_emb = self.rotary_emb(x, pos_ids)

        for core_idx, slot in zip(self.depth_to_core_idx, self.slots):
            blk = self.core_layers[core_idx]
            h1 = slot["in_norm"](x)
            if self.pipe_rank > 0 and self.pipe_mode == "decoupled_qkv":
                # Exact algebraically fused decoupled Q/K/V calling-convention pipes for GQA + RoPE
                sa = blk.self_attn
                input_shape = h1.shape[:-1]
                hidden_shape = (*input_shape, -1, sa.head_dim)
                q = sa.q_proj(h1) + (h1 @ slot.q_in_V) @ (slot.q_in_U.T @ sa.q_proj.weight.T)
                k = sa.k_proj(h1) + (h1 @ slot.k_in_V) @ (slot.k_in_U.T @ sa.k_proj.weight.T)
                v = sa.v_proj(h1) + (h1 @ slot.v_in_V) @ (slot.v_in_U.T @ sa.v_proj.weight.T)
                q = q.view(hidden_shape).transpose(1, 2)
                k = k.view(hidden_shape).transpose(1, 2)
                v = v.view(hidden_shape).transpose(1, 2)
                cos, sin = pos_emb
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                ao = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
                ao = ao.transpose(1, 2).reshape(*input_shape, -1).contiguous()
                y_a = sa.o_proj(ao)
            else:
                if self.pipe_rank > 0 and self.pipe_mode in ("pin", "paired"):
                    h1 = h1 + (h1 @ slot.a_in_V) @ slot.a_in_U.T
                y_a, _ = blk.self_attn(hidden_states=h1, position_embeddings=pos_emb, attention_mask=None)
            if self.pipe_rank > 0 and self.pipe_mode in ("pout", "paired", "decoupled_qkv"):
                y_a = y_a + (y_a @ slot.a_out_V) @ slot.a_out_U.T
            x = x + slot.g_a * y_a

            h2 = slot["post_norm"](x)
            if self.pipe_rank > 0 and self.pipe_mode in ("pin", "paired", "decoupled_qkv"):
                h2 = h2 + (h2 @ slot.f_in_V) @ slot.f_in_U.T
            y_f = blk.mlp(h2)
            if self.pipe_rank > 0 and self.pipe_mode in ("pout", "paired", "decoupled_qkv"):
                y_f = y_f + (y_f @ slot.f_out_V) @ slot.f_out_U.T
            x = x + slot.g_f * y_f

        x = self.norm(x)
        return self.lm_head(x)

    def body_param_count(self) -> int:
        core_p = sum(p.numel() for p in self.core_layers.parameters())
        slot_p = sum(p.numel() for p in self.slots.parameters()) + sum(p.numel() for p in self.norm.parameters())
        return core_p + slot_p


@torch.no_grad()
def eval_ppl_qwen(model: nn.Module, blocks: torch.Tensor, is_hf: bool = False, batch_size: int = 8) -> float:
    model.eval()
    tot_l, tot_t = 0.0, 0
    for i in range(0, blocks.size(0), batch_size):
        x = blocks[i : i + batch_size].to(DEVICE)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = model(x).logits if is_hf else model(x)
            loss = F.cross_entropy(
                lg[:, :-1].float().reshape(-1, lg.size(-1)),
                x[:, 1:].reshape(-1),
                reduction="sum",
            )
        tot_l += float(loss.item())
        tot_t += x[:, 1:].numel()
    return math.exp(tot_l / tot_t)


@torch.no_grad()
def compute_qwen_block_influence(hf_model: nn.Module, calib_blocks: torch.Tensor) -> List[float]:
    hf_model.eval()
    x_ids = calib_blocks[:16].to(DEVICE)
    x = hf_model.model.embed_tokens(x_ids)
    pos_ids = torch.arange(x_ids.size(1), device=DEVICE).unsqueeze(0)
    pos_emb = hf_model.model.rotary_emb(x, pos_ids)
    bis = []
    for layer in hf_model.model.layers:
        x_in = x
        x = layer(x, position_embeddings=pos_emb, attention_mask=None)
        cos = F.cosine_similarity(x_in.float().reshape(-1, x.size(-1)), x.float().reshape(-1, x.size(-1)), dim=-1).mean().item()
        bis.append(1.0 - cos)
    return bis


def make_protected_fold_groups(n_layers: int, n_keep: int, layer_bi: List[float]) -> Tuple[List[int], List[int]]:
    """Keep L0 and L_{N-1} unfolded; partition middle N-2 layers evenly into n_keep-2 contiguous groups."""
    mid = list(range(1, n_layers - 1))
    n_mid_groups = n_keep - 2
    groups: List[List[int]] = [[0]]
    # Evenly split mid into n_mid_groups contiguous chunks
    for g in range(n_mid_groups):
        s = (g * len(mid)) // n_mid_groups
        e = ((g + 1) * len(mid)) // n_mid_groups
        groups.append(mid[s:e])
    groups.append([n_layers - 1])

    kept = []
    depth_to_core = [0] * n_layers
    for core_idx, grp in enumerate(groups):
        best_l = max(grp, key=lambda l: layer_bi[l])
        kept.append(best_l)
        for l in grp:
            depth_to_core[l] = core_idx
    return kept, depth_to_core


def recover_qwen(
    model: Qwen25CST,
    train_blocks: torch.Tensor,
    val_blocks: torch.Tensor,
    test_blocks: torch.Tensor,
    steps: int = 400,
    micro_batch: int = 8,
    grad_accum: int = 2,
    lr: float = 2e-3,
    seed: int = 0,
) -> Dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model.to(DEVICE)

    pre_ppl = eval_ppl_qwen(model, test_blocks)

    # Convert trainable params to fp32 master copy for clean AdamW precision while frozen Core stays bf16!
    tr_params = []
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
            tr_params.append(p)
    n_tr = sum(p.numel() for p in tr_params)

    opt = torch.optim.AdamW(tr_params, lr=lr, weight_decay=0.01)
    warmup = max(20, steps // 15)

    def lr_fn(s: int) -> float:
        if s < warmup:
            return float(s + 1) / float(warmup)
        prog = float(s - warmup) / float(max(1, steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)

    n_train = train_blocks.size(0)
    perm = torch.randperm(n_train)
    ptr = 0
    t0 = time.time()
    model.train()

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            if ptr + micro_batch > n_train:
                perm = torch.randperm(n_train)
                ptr = 0
            idx = perm[ptr : ptr + micro_batch]
            ptr += micro_batch
            x = train_blocks[idx].to(DEVICE)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = model(x)
                loss = F.cross_entropy(
                    lg[:, :-1].float().reshape(-1, lg.size(-1)),
                    x[:, 1:].reshape(-1),
                ) / float(grad_accum)
            loss.backward()
        torch.nn.utils.clip_grad_norm_(tr_params, 1.0)
        opt.step()
        sched.step()

    rt = time.time() - t0
    val_ppl = eval_ppl_qwen(model, val_blocks)
    test_ppl = eval_ppl_qwen(model, test_blocks)

    # Latency benchmark (batch=8, T=256)
    xb = test_blocks[:8].to(DEVICE)
    torch.cuda.synchronize()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(3):
            _ = model(xb)
    torch.cuda.synchronize()
    ti = time.time()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(15):
            _ = model(xb)
    torch.cuda.synchronize()
    inf_ms = (time.time() - ti) * 1000.0 / 15.0

    return {
        "ppl_before": round(pre_ppl, 3),
        "val_ppl": round(val_ppl, 3),
        "test_ppl": round(test_ppl, 3),
        "body_params": model.body_param_count(),
        "trainable_params": n_tr,
        "n_core_layers": len(model.core_layers),
        "n_depths": len(model.slots),
        "runtime_s": round(rt, 1),
        "inf_ms": round(inf_ms, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--out", type=str, default="results/qwen15b_core_folding_3seeds.json")
    parser.add_argument("--only-decoupled", action="store_true", help="Run only DecoupledQKV-r21 (50% & 64%) and merge into --out")
    args = parser.parse_args()

    blocks = load_qwen_wt2()
    hf = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B", dtype=torch.bfloat16).eval().to(DEVICE)

    # 1) Exact lossless conversion test on Qwen2.5-1.5B!
    cst_full = Qwen25CST(hf, list(range(28)), list(range(28)), list(range(28)), pipe_mode="none", pipe_rank=0).to(DEVICE).eval()
    x_chk = blocks["test"][:2, :64].to(DEVICE)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        diff = (hf(x_chk).logits - cst_full(x_chk)).abs().max().item()
    assert diff == 0.0, f"Qwen2.5-1.5B -> CST conversion mismatch: {diff}"
    print(f"VERIFIED EXACT LOSSLESS Qwen2.5-1.5B -> CST conversion: max_abs_diff = {diff}")

    zs_test = eval_ppl_qwen(hf, blocks["test"], is_hf=True)
    zs_val = eval_ppl_qwen(hf, blocks["validation"], is_hf=True)
    full_body = cst_full.body_param_count()
    del cst_full
    print(f"Qwen2.5-1.5B Zero-Shot (28L): val_ppl={zs_val:.3f} test_ppl={zs_test:.3f} body={full_body/1e6:.2f}M")

    bis = compute_qwen_block_influence(hf, blocks["validation"])
    print("Qwen2.5-1.5B Layer BI:", [round(b, 3) for b in bis])
    hf = hf.cpu()
    torch.cuda.empty_cache()

    # Layer selections
    shortgpt_14 = sorted(np.argsort(bis)[-14:].tolist())
    kept_14, map_14to28 = make_protected_fold_groups(28, 14, bis)
    kept_10, map_10to28 = make_protected_fold_groups(28, 10, bis)
    print(f"ShortGPT 14L: {shortgpt_14}")
    print(f"ProtEnds 14L: {kept_14}")
    print(f"ProtEnds 10L: {kept_10}")

    if args.only_decoupled and Path(args.out).exists():
        old = json.loads(Path(args.out).read_text())
        rep = {"Frozen-CoreFold-14to28-DecoupledQKV-r21", "Frozen-CoreFold-10to28-DecoupledQKV-r21"}
        results = [r for r in old if not (r["name"] in rep and r["seed"] in args.seeds)]
    else:
        results: List[Dict] = [
            {
                "name": "Qwen2.5-1.5B-ZeroShot-28L",
                "group": "ref",
                "seed": -1,
                "val_ppl": round(zs_val, 3),
                "test_ppl": round(zs_test, 3),
                "body_params": full_body,
                "trainable_params": 0,
            }
        ]

    for seed in args.seeds:
        print(f"\n================ SEED {seed} ================")

        def run_one(name: str, group: str, m: Qwen25CST, lr: float):
            res = recover_qwen(m, blocks["train"], blocks["validation"], blocks["test"], steps=args.steps, lr=lr, seed=seed)
            res["name"] = name
            res["group"] = group
            res["seed"] = seed
            results.append(res)
            print(
                f"[{group:5s}] {name:38s} | body={res['body_params']/1e6:6.1f}M tr={res['trainable_params']/1e6:5.2f}M "
                f"| pre={res['ppl_before']:8.2f} -> test={res['test_ppl']:6.2f} (val={res['val_ppl']:6.2f}) | inf={res['inf_ms']:5.1f}ms | t={res['runtime_s']}s",
                flush=True,
            )
            del m
            torch.cuda.empty_cache()

        if not args.only_decoupled:
            # ---- 50% Frozen-Core Compression (14 Core Layers = 655M body) ----
            run_one("Frozen-LayerDrop-ShortGPT-14L", "50pct", Qwen25CST(hf, shortgpt_14, list(range(14)), shortgpt_14), lr=2e-3)
            run_one("Frozen-LayerDrop-Matched14L", "50pct", Qwen25CST(hf, kept_14, list(range(14)), kept_14), lr=2e-3)
            run_one("Frozen-LayerDrop-Matched14L-LoRA", "50pct", Qwen25CST(hf, kept_14, list(range(14)), kept_14, lora_rank=19), lr=1e-3)
            run_one("Frozen-CoreFold-14to28-NoPin", "50pct", Qwen25CST(hf, kept_14, map_14to28, list(range(28))), lr=2e-3)
            run_one("Frozen-CoreFold-14to28-Pin-r64", "50pct", Qwen25CST(hf, kept_14, map_14to28, list(range(28)), pipe_mode="pin", pipe_rank=64), lr=1.5e-3)
            run_one("Frozen-CoreFold-14to28-Pout-r64", "50pct", Qwen25CST(hf, kept_14, map_14to28, list(range(28)), pipe_mode="pout", pipe_rank=64), lr=1.5e-3)
            run_one("Frozen-CoreFold-14to28-Paired-r32", "50pct", Qwen25CST(hf, kept_14, map_14to28, list(range(28)), pipe_mode="paired", pipe_rank=32), lr=1.5e-3)
        run_one("Frozen-CoreFold-14to28-DecoupledQKV-r21", "50pct", Qwen25CST(hf, kept_14, map_14to28, list(range(28)), pipe_mode="decoupled_qkv", pipe_rank=21), lr=1.5e-3)

        if not args.only_decoupled:
            # ---- 64% Extreme Frozen-Core Compression (10 Core Layers = 468M body) ----
            run_one("Frozen-LayerDrop-Matched10L-LoRA", "64pct", Qwen25CST(hf, kept_10, list(range(10)), kept_10, lora_rank=27), lr=1e-3)
            run_one("Frozen-CoreFold-10to28-NoPin", "64pct", Qwen25CST(hf, kept_10, map_10to28, list(range(28))), lr=2e-3)
            run_one("Frozen-CoreFold-10to28-Paired-r32", "64pct", Qwen25CST(hf, kept_10, map_10to28, list(range(28)), pipe_mode="paired", pipe_rank=32), lr=1.5e-3)
        run_one("Frozen-CoreFold-10to28-DecoupledQKV-r21", "64pct", Qwen25CST(hf, kept_10, map_10to28, list(range(28)), pipe_mode="decoupled_qkv", pipe_rank=21), lr=1.5e-3)

        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)

    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
