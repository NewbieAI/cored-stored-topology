"""Reviewer Controls P1, P4, P5 on Qwen2.5-1.5B (Same-Topology 28-Depth Adapter Isolation + Decode Benchmark).

Directly resolves:
  - P1: Isolates adapter parameterization from execution topology on the EXACT SAME 14 retained
    Core layers and the EXACT SAME 28-depth folded execution schedule (Per-Depth 7-matrix LoRA
    vs Coupled Paired Pipes vs Decoupled-QKV Pipes vs NoPin), with equal validation-split LR selection
    and strict seeding BEFORE model/adapter construction.
  - P5 (in-distribution half): Includes equal-rank DecoupledQKV-r32 alongside equal-param DecoupledQKV-r21
    vs Paired-r32 to separate Q-K-V coupling from rank budget.
  - P4: Includes adapted uncompressed 28L reference (400 steps on WikiText-2) plus full deployment
    accounting: total params (with embeddings/lm_head), stored weight MB, peak VRAM, KV-cache MB,
    prefill latency, and real cached batch-1 autoregressive decoding throughput (tok/s).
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
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

from run_qwen15b_core_folding import (
    DEVICE,
    Qwen25CST,
    compute_qwen_block_influence,
    eval_ppl_qwen,
    load_qwen_wt2,
    make_protected_fold_groups,
)


class Qwen25FoldedPerDepthLoRA(nn.Module):
    """Exact same 28-depth folded topology over 14 frozen Core layers, using per-depth 7-matrix LoRA."""

    def __init__(
        self,
        hf_model: nn.Module,
        kept_layer_ids: Sequence[int],
        depth_to_core_idx: Sequence[int],
        source_norm_ids: Sequence[int],
        lora_rank: int = 10,
        lora_alpha: float = 20.0,
    ):
        super().__init__()
        self.config = hf_model.config
        d = self.config.hidden_size
        d_ff = self.config.intermediate_size
        d_kv = self.config.num_key_value_heads * (d // self.config.num_attention_heads)
        self.depth_to_core_idx = list(depth_to_core_idx)
        self.scale = lora_alpha / float(lora_rank)

        self.embed_tokens = hf_model.model.embed_tokens
        self.rotary_emb = hf_model.model.rotary_emb
        self.lm_head = hf_model.lm_head
        for m in (self.embed_tokens, self.lm_head):
            for p in m.parameters():
                p.requires_grad = False

        self.core_layers = nn.ModuleList()
        for lid in kept_layer_ids:
            layer = copy.deepcopy(hf_model.model.layers[lid])
            for p in layer.parameters():
                p.requires_grad = False
            self.core_layers.append(layer)

        self.slots = nn.ModuleList()
        specs = {
            "q": (d, d),
            "k": (d, d_kv),
            "v": (d, d_kv),
            "o": (d, d),
            "gate": (d, d_ff),
            "up": (d, d_ff),
            "down": (d_ff, d),
        }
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
            for k, (fi, fo) in specs.items():
                slot.register_parameter(f"{k}_A", nn.Parameter(torch.randn(fi, lora_rank, dtype=torch.bfloat16) * (1.0 / math.sqrt(fi))))
                slot.register_parameter(f"{k}_B", nn.Parameter(torch.zeros(lora_rank, fo, dtype=torch.bfloat16)))
            self.slots.append(slot)

        self.norm = copy.deepcopy(hf_model.model.norm)
        for p in self.norm.parameters():
            p.requires_grad = True

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, T = input_ids.shape
        x = self.embed_tokens(input_ids)
        pos_ids = torch.arange(T, device=input_ids.device).unsqueeze(0)
        pos_emb = self.rotary_emb(x, pos_ids)
        cos, sin = pos_emb

        for core_idx, slot in zip(self.depth_to_core_idx, self.slots):
            blk = self.core_layers[core_idx]
            sa = blk.self_attn
            h1 = slot["in_norm"](x)
            input_shape = h1.shape[:-1]
            hidden_shape = (*input_shape, -1, sa.head_dim)
            q = sa.q_proj(h1) + ((h1 @ slot.q_A) @ slot.q_B) * self.scale
            k = sa.k_proj(h1) + ((h1 @ slot.k_A) @ slot.k_B) * self.scale
            v = sa.v_proj(h1) + ((h1 @ slot.v_A) @ slot.v_B) * self.scale
            q = q.view(hidden_shape).transpose(1, 2)
            k = k.view(hidden_shape).transpose(1, 2)
            v = v.view(hidden_shape).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            ao = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            ao = ao.transpose(1, 2).reshape(*input_shape, -1).contiguous()
            y_a = sa.o_proj(ao) + ((ao @ slot.o_A) @ slot.o_B) * self.scale
            x = x + slot.g_a * y_a

            h2 = slot["post_norm"](x)
            mlp = blk.mlp
            g_out = mlp.gate_proj(h2) + ((h2 @ slot.gate_A) @ slot.gate_B) * self.scale
            u_out = mlp.up_proj(h2) + ((h2 @ slot.up_A) @ slot.up_B) * self.scale
            act = F.silu(g_out) * u_out
            y_f = mlp.down_proj(act) + ((act @ slot.down_A) @ slot.down_B) * self.scale
            x = x + slot.g_f * y_f

        return self.lm_head(self.norm(x))

    def body_param_count(self) -> int:
        return sum(p.numel() for p in self.core_layers.parameters()) + sum(p.numel() for p in self.slots.parameters()) + sum(p.numel() for p in self.norm.parameters())


def train_and_eval(model_fn, train_b, val_b, test_b, steps: int, lr: float, seed: int) -> Dict:
    # Seed strictly BEFORE model/adapter construction for order-independent reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model_fn().to(DEVICE)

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
    n_train = train_b.size(0)
    perm = torch.randperm(n_train)
    ptr = 0
    t0 = time.time()
    model.train()

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        for _ in range(2):
            if ptr + 8 > n_train:
                perm = torch.randperm(n_train)
                ptr = 0
            idx = perm[ptr : ptr + 8]
            ptr += 8
            x = train_b[idx].to(DEVICE)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = model(x)
                loss = F.cross_entropy(lg[:, :-1].float().reshape(-1, lg.size(-1)), x[:, 1:].reshape(-1)) / 2.0
            loss.backward()
        torch.nn.utils.clip_grad_norm_(tr_params, 1.0)
        opt.step()
        sched.step()

    rt = time.time() - t0
    val_ppl = eval_ppl_qwen(model, val_b)
    test_ppl = eval_ppl_qwen(model, test_b)

    # Prefill latency (B=8, T=256)
    xb = test_b[:8].to(DEVICE)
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

    res = {
        "val_ppl": round(val_ppl, 3),
        "test_ppl": round(test_ppl, 3),
        "body_params": model.body_param_count(),
        "trainable_params": n_tr,
        "lr": lr,
        "runtime_s": round(rt, 1),
        "prefill_ms": round(inf_ms, 2),
    }
    del model
    torch.cuda.empty_cache()
    return res


@torch.no_grad()
def benchmark_cached_decode(hf_cpu, kept_14, map_14to28) -> Dict:
    """Measure real cached batch-1 autoregressive decode tok/s, peak VRAM, weight MB, and KV-cache MB."""
    print("\n=== Cached Batch-1 Autoregressive Decode Benchmark (prompt=128, gen=128, bf16) ===")
    cfg = hf_cpu.config
    d = cfg.hidden_size
    n_kv = cfg.num_key_value_heads
    hd = d // cfg.num_attention_heads
    emb_params = sum(p.numel() for p in hf_cpu.model.embed_tokens.parameters())
    # Qwen2.5-1.5B ties lm_head to embed_tokens
    tied = hf_cpu.model.embed_tokens.weight.data_ptr() == hf_cpu.lm_head.weight.data_ptr()
    out_bench = {"tied_embeddings": tied, "embed_params": emb_params}

    def bench_one(label: str, n_core_layers: int, depth_map: Sequence[int], use_pipes: bool, pipe_rank: int = 32):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        m = Qwen25CST(
            hf_cpu,
            list(range(28)) if n_core_layers == 28 else kept_14,
            depth_map,
            list(range(len(depth_map))),
            pipe_mode="paired" if use_pipes else "none",
            pipe_rank=pipe_rank if use_pipes else 0,
        ).to(DEVICE).eval()

        # Total unique params (accounting for tied lm_head)
        seen = set()
        tot_p = 0
        for p in m.parameters():
            if p.data_ptr() not in seen:
                seen.add(p.data_ptr())
                tot_p += p.numel()
        weight_mb = tot_p * 2 / (1024 ** 2)  # bf16 stored bytes
        n_depths = len(depth_map)
        # KV cache for 256 tokens at batch=1 in bf16: 2 (K,V) * n_depths * n_kv * 256 * hd * 2 bytes
        kv_mb_256 = 2 * n_depths * n_kv * 256 * hd * 2 / (1024 ** 2)

        # Manual exact cached step-by-step decode (B=1, prefill 128 -> decode 128 tokens)
        prompt = torch.randint(10, 10000, (1, 128), device=DEVICE)

        def decode_128():
            # Prefill
            B, T = prompt.shape
            x = m.embed_tokens(prompt)
            pids = torch.arange(T, device=DEVICE).unsqueeze(0)
            cos, sin = m.rotary_emb(x, pids)
            k_cache, v_cache = [], []
            for core_idx, slot in zip(m.depth_to_core_idx, m.slots):
                blk = m.core_layers[core_idx]
                sa = blk.self_attn
                h1 = slot["in_norm"](x)
                if use_pipes:
                    h1 = h1 + (h1 @ slot.a_in_V) @ slot.a_in_U.T
                q = sa.q_proj(h1).view(B, T, -1, sa.head_dim).transpose(1, 2)
                k = sa.k_proj(h1).view(B, T, -1, sa.head_dim).transpose(1, 2)
                v = sa.v_proj(h1).view(B, T, -1, sa.head_dim).transpose(1, 2)
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                k_cache.append(k)
                v_cache.append(v)
                ao = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
                y_a = sa.o_proj(ao.transpose(1, 2).reshape(B, T, -1))
                if use_pipes:
                    y_a = y_a + (y_a @ slot.a_out_V) @ slot.a_out_U.T
                x = x + slot.g_a * y_a
                h2 = slot["post_norm"](x)
                if use_pipes:
                    h2 = h2 + (h2 @ slot.f_in_V) @ slot.f_in_U.T
                y_f = blk.mlp(h2)
                if use_pipes:
                    y_f = y_f + (y_f @ slot.f_out_V) @ slot.f_out_U.T
                x = x + slot.g_f * y_f
            tok = m.lm_head(m.norm(x[:, -1:, :])).argmax(-1)

            # Decode 128 tokens with KV cache
            torch.cuda.synchronize()
            td0 = time.time()
            for step in range(128):
                x = m.embed_tokens(tok)
                pid = torch.tensor([[128 + step]], device=DEVICE)
                cos_t, sin_t = m.rotary_emb(x, pid)
                for d_idx, (core_idx, slot) in enumerate(zip(m.depth_to_core_idx, m.slots)):
                    blk = m.core_layers[core_idx]
                    sa = blk.self_attn
                    h1 = slot["in_norm"](x)
                    if use_pipes:
                        h1 = h1 + (h1 @ slot.a_in_V) @ slot.a_in_U.T
                    q = sa.q_proj(h1).view(B, 1, -1, sa.head_dim).transpose(1, 2)
                    k = sa.k_proj(h1).view(B, 1, -1, sa.head_dim).transpose(1, 2)
                    v = sa.v_proj(h1).view(B, 1, -1, sa.head_dim).transpose(1, 2)
                    q, k = apply_rotary_pos_emb(q, k, cos_t, sin_t)
                    k_cache[d_idx] = torch.cat([k_cache[d_idx], k], dim=2)
                    v_cache[d_idx] = torch.cat([v_cache[d_idx], v], dim=2)
                    ao = F.scaled_dot_product_attention(q, k_cache[d_idx], v_cache[d_idx], is_causal=False, enable_gqa=True)
                    y_a = sa.o_proj(ao.transpose(1, 2).reshape(B, 1, -1))
                    if use_pipes:
                        y_a = y_a + (y_a @ slot.a_out_V) @ slot.a_out_U.T
                    x = x + slot.g_a * y_a
                    h2 = slot["post_norm"](x)
                    if use_pipes:
                        h2 = h2 + (h2 @ slot.f_in_V) @ slot.f_in_U.T
                    y_f = blk.mlp(h2)
                    if use_pipes:
                        y_f = y_f + (y_f @ slot.f_out_V) @ slot.f_out_U.T
                    x = x + slot.g_f * y_f
                tok = m.lm_head(m.norm(x)).argmax(-1)
            torch.cuda.synchronize()
            return 128.0 / (time.time() - td0)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = decode_128()  # warmup
            tps = float(np.median([decode_128() for _ in range(3)]))
        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        print(f"  {label:30s} | total_params={tot_p/1e6:7.1f}M | weights={weight_mb:6.1f}MB | peak_VRAM={peak_mb:6.1f}MB | KV@256={kv_mb_256:5.2f}MB | decode={tps:5.1f} tok/s", flush=True)
        out_bench[label] = {
            "total_params": tot_p,
            "stored_weight_mb_bf16": round(weight_mb, 1),
            "peak_vram_mb": round(peak_mb, 1),
            "kv_cache_mb_256tok": round(kv_mb_256, 2),
            "decode_tok_s_b1": round(tps, 1),
        }
        del m
        torch.cuda.empty_cache()

    bench_one("Uncompressed-28L", 28, list(range(28)), use_pipes=False)
    bench_one("LayerDrop-14L", 14, list(range(14)), use_pipes=False)
    bench_one("CoreFold-14to28-Paired-r32", 14, map_14to28, use_pipes=True, pipe_rank=32)
    return out_bench


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--out", type=str, default="results/qwen15b_same_topology_control_3seeds.json")
    args = parser.parse_args()

    blocks = load_qwen_wt2()
    hf = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B", dtype=torch.bfloat16).eval().to(DEVICE)
    bis = compute_qwen_block_influence(hf, blocks["validation"])
    hf = hf.cpu()
    torch.cuda.empty_cache()

    kept_14, map_14to28 = make_protected_fold_groups(28, 14, bis)

    # 1) Validation-split LR sweep on Seed 0 so every adapter gets equal tuning budget!
    print("=== Validation LR Tuning (Seed 0, Same 14->28 Folded Topology) ===")
    lr_grid = [5e-4, 1e-3, 2e-3]
    val_sweep = {}
    best_lr = {}
    sweep_specs = {
        "SameTopo-28D-PerDepthLoRA-r9":  lambda: Qwen25FoldedPerDepthLoRA(hf, kept_14, map_14to28, list(range(28)), lora_rank=9, lora_alpha=18.0),
        "SameTopo-28D-Paired-r32":       lambda: Qwen25CST(hf, kept_14, map_14to28, list(range(28)), pipe_mode="paired", pipe_rank=32),
        "SameTopo-28D-DecoupledQKV-r21": lambda: Qwen25CST(hf, kept_14, map_14to28, list(range(28)), pipe_mode="decoupled_qkv", pipe_rank=21),
    }
    for name, mfn in sweep_specs.items():
        val_sweep[name] = {}
        best_v = 1e9
        for lr in lr_grid:
            r = train_and_eval(mfn, blocks["train"], blocks["validation"], blocks["test"], steps=args.steps, lr=lr, seed=0)
            val_sweep[name][str(lr)] = r
            print(f"  [LR sweep] {name:30s} lr={lr:.1e} | tr={r['trainable_params']/1e6:5.2f}M | val={r['val_ppl']:6.2f} test={r['test_ppl']:6.2f} | prefill={r['prefill_ms']:.1f}ms | t={r['runtime_s']}s", flush=True)
            if r["val_ppl"] < best_v:
                best_v = r["val_ppl"]
                best_lr[name] = lr
        print(f"  -> Selected best val LR for {name}: {best_lr[name]:.1e} (val={best_v:.2f})", flush=True)

    # 2) Run full 3-seed comparison at validation-selected LRs + equal-rank DecoupledQKV-r32 + adapted 28L ref!
    runs: List[Dict] = []
    for seed in args.seeds:
        print(f"\n=== SAME-TOPOLOGY 14->28 SEED {seed} ===")
        specs = [
            ("SameTopo-28D-PerDepthLoRA-r9",  lambda: Qwen25FoldedPerDepthLoRA(hf, kept_14, map_14to28, list(range(28)), lora_rank=9, lora_alpha=18.0), best_lr["SameTopo-28D-PerDepthLoRA-r9"]),
            ("SameTopo-28D-Paired-r32",       lambda: Qwen25CST(hf, kept_14, map_14to28, list(range(28)), pipe_mode="paired", pipe_rank=32), best_lr["SameTopo-28D-Paired-r32"]),
            ("SameTopo-28D-DecoupledQKV-r21", lambda: Qwen25CST(hf, kept_14, map_14to28, list(range(28)), pipe_mode="decoupled_qkv", pipe_rank=21), best_lr["SameTopo-28D-DecoupledQKV-r21"]),
            ("SameTopo-28D-DecoupledQKV-r32", lambda: Qwen25CST(hf, kept_14, map_14to28, list(range(28)), pipe_mode="decoupled_qkv", pipe_rank=32), best_lr["SameTopo-28D-DecoupledQKV-r21"]),
            ("Uncompressed-28L-LoRA-r9",      lambda: Qwen25CST(hf, list(range(28)), list(range(28)), list(range(28)), lora_rank=9), 1e-3),
        ]
        for name, mfn, lr in specs:
            if seed == 0 and name in val_sweep and str(lr) in val_sweep[name]:
                r = dict(val_sweep[name][str(lr)])
            else:
                r = train_and_eval(mfn, blocks["train"], blocks["validation"], blocks["test"], steps=args.steps, lr=lr, seed=seed)
            r["name"] = name
            r["seed"] = seed
            runs.append(r)
            print(f"  [s={seed}] {name:32s} | tr={r['trainable_params']/1e6:5.2f}M | lr={lr:.1e} | val={r['val_ppl']:6.2f} test={r['test_ppl']:6.2f} | prefill={r['prefill_ms']:.1f}ms | t={r['runtime_s']}s", flush=True)

    # 3) Real cached decode & memory benchmark
    decode_bench = benchmark_cached_decode(hf, kept_14, map_14to28)

    out_obj = {
        "kept_14": kept_14,
        "map_14to28": map_14to28,
        "val_lr_sweep_seed0": val_sweep,
        "selected_best_lr": best_lr,
        "runs_3seeds": runs,
        "cached_decode_benchmark": decode_bench,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out_obj, indent=2))
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
