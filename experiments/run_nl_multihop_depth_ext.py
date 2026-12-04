"""Experiment 4B: Natural-Language Multi-Hop Entity-State QA (Zero-CoT Single Forward Pass).

Authentic English-prose multi-hop reasoning benchmark on official DistilGPT-2 (6L -> 12L/18L):
  Prompt example (K English sentences, variable K in [1..20]):
    "Alice has the key. Bob swaps with Carol. Alice swaps with Dave. ... Question: Who has the key? Answer:"
  Target (ONLY the single answer token after "Answer:", ZERO intermediate supervision, ZERO CoT!):
    " Alice" | " Bob" | " Carol" | " Dave" | " Eve"

Evaluates held-out QA accuracy across story depths K in {4, 8, 12, 16, 20} (3 seeds),
comparing fixed-depth LoRA-r32 (2.38M), FullFT-6L (42.53M), CST-DepthExt-12L (2.40M),
CST-DepthExt-18L (2.27M — fewer params than LoRA!), and RandomCore (X-ray control),
plus exact WikiText-2 preservation on base topology T_0.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from cst_attention.pretrained_cst import inject_gpt2_lora
from run_distilgpt2_depth_ext import FastDepthExtCST, eval_wt2_logits_fn
from run_gpt2_core_folding import DEVICE, load_wikitext2_blocks

NAMES = ["Alice", "Bob", "Carol", "Dave", "Eve"]
PAIRS = [(i, j) for i in range(5) for j in range(5) if i != j]


class NLStoryGenerator:
    """Fast pre-tokenized English story generator for single-forward-pass multi-hop QA."""

    def __init__(self, tok: AutoTokenizer) -> None:
        self.tok = tok
        self.ans_ids = [tok.encode(f" {n}")[0] for n in NAMES]
        for n, tid in zip(NAMES, self.ans_ids):
            assert len(tok.encode(f" {n}")) == 1, f"Name {n} not single token"
        self.ans_tensor = torch.tensor(self.ans_ids, dtype=torch.long)
        self.pad_id = tok.eos_token_id

        # Pre-tokenize start sentences, swap sentences, and question suffix
        self.start_toks = [tok.encode(f"{n} has the key.") for n in NAMES]
        self.swap_toks = [tok.encode(f" {NAMES[i]} swaps with {NAMES[j]}.") for i, j in PAIRS]
        self.q_toks = tok.encode(" Question: Who has the key? Answer:")

    def sample_batch(
        self,
        batch_size: int,
        k_min: int,
        k_max: int,
        py_rng: random.Random,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (input_ids [B, T], ans_pos [B], target_cls [B])."""
        seqs: List[List[int]] = []
        ans_pos: List[int] = []
        targets: List[int] = []

        for _ in range(batch_size):
            k = py_rng.randint(k_min, k_max)
            holder = py_rng.randrange(5)
            ids = list(self.start_toks[holder])
            for _ in range(k):
                p_idx = py_rng.randrange(len(PAIRS))
                a, b = PAIRS[p_idx]
                if holder == a:
                    holder = b
                elif holder == b:
                    holder = a
                ids.extend(self.swap_toks[p_idx])
            ids.extend(self.q_toks)
            seqs.append(ids)
            ans_pos.append(len(ids) - 1)
            targets.append(holder)

        max_len = max(len(s) for s in seqs)
        x = torch.full((batch_size, max_len), self.pad_id, dtype=torch.long)
        for i, s in enumerate(seqs):
            x[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        return x, torch.tensor(ans_pos, dtype=torch.long), torch.tensor(targets, dtype=torch.long)


@torch.no_grad()
def eval_nl_qa(
    model: nn.Module,
    is_hf: bool,
    val_sets: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    ans_tensor: torch.Tensor,
) -> Dict:
    model.eval()
    at = ans_tensor.to(DEVICE)
    per_k = {}
    for k, (vx, vpos, vy) in val_sets.items():
        correct = 0
        for i in range(0, vx.size(0), 64):
            x = vx[i : i + 64].to(DEVICE)
            pos = vpos[i : i + 64].to(DEVICE)
            y = vy[i : i + 64].to(DEVICE)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = model(x).logits if is_hf else model(x)
            b_idx = torch.arange(x.size(0), device=DEVICE)
            ans_lg = lg[b_idx, pos, :][:, at]  # [B, 5]
            correct += int((ans_lg.argmax(-1) == y).sum().item())
        per_k[str(k)] = round(correct / vx.size(0), 4)
    return {
        "per_k": per_k,
        "mean": round(float(np.mean(list(per_k.values()))), 4),
    }


def train_nl_qa(
    model: nn.Module,
    is_hf: bool,
    gen: NLStoryGenerator,
    val_sets: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    k_max: int = 20,
    steps: int = 4000,
    batch_size: int = 48,
    lr: float = 5e-4,
    seed: int = 0,
) -> Dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    py_rng = random.Random(3000 + seed)
    model = model.to(DEVICE)
    at = gen.ans_tensor.to(DEVICE)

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

    for step in range(steps):
        # Smooth curriculum on k_max during first 20% of steps, then uniform [1, k_max]
        cur_kmax = min(k_max, max(4, int(4 + (k_max - 4) * min(1.0, step / max(1, steps * 0.25)))))
        x, pos, y = gen.sample_batch(batch_size, 1, cur_kmax, py_rng)
        x, pos, y = x.to(DEVICE), pos.to(DEVICE), y.to(DEVICE)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = model(x).logits if is_hf else model(x)
            b_idx = torch.arange(x.size(0), device=DEVICE)
            ans_lg = lg[b_idx, pos, :][:, at]
            loss = F.cross_entropy(ans_lg, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(tr, 1.0)
        opt.step()
        sched.step()

    if isinstance(model, FastDepthExtCST):
        model.assert_frozen_exact()

    rt = time.time() - t0
    ev = eval_nl_qa(model, is_hf, val_sets, gen.ans_tensor)
    return {"trainable_params": n_tr, "eval": ev, "runtime_s": round(rt, 1)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=4500)
    parser.add_argument("--k-max", type=int, default=20)
    parser.add_argument("--out", type=str, default="results/nl_multihop_qa_3seeds.json")
    parser.add_argument("--only-pipes", action="store_true", help="Run only Decoupled-QKV & Paired pipes and merge into --out")
    args = parser.parse_args()

    tok = AutoTokenizer.from_pretrained("distilgpt2")
    gen = NLStoryGenerator(tok)
    hf_base = AutoModelForCausalLM.from_pretrained("distilgpt2").eval()
    wt_blocks = load_wikitext2_blocks()["test"]

    hf_dev = copy.deepcopy(hf_base).to(DEVICE)
    wt_base = eval_wt2_logits_fn(lambda x: hf_dev(x).logits, wt_blocks)
    del hf_dev
    torch.cuda.empty_cache()

    eval_ks = [4, 8, 12, 16, 20]
    val_rng = random.Random(88888)
    val_sets = {k: gen.sample_batch(320, k, k, val_rng) for k in eval_ks}

    # Show example prompt
    ex_x, ex_p, ex_y = val_sets[4]
    print("Example K=4 prompt:", tok.decode(ex_x[0, : ex_p[0] + 1].tolist()), "->", NAMES[int(ex_y[0])])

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
            pk = res["eval"]["per_k"]
            ks_str = " ".join(f"K{k}={100*pk[str(k)]:5.1f}%" for k in eval_ks)
            ws = f"WT2={res['wt2_ppl_after']}" if "wt2_ppl_after" in res else "WT2=n/a"
            print(f"{name:35s} | tr={res['trainable_params']/1e6:5.2f}M | mean={100*res['eval']['mean']:5.1f}% | {ks_str} | {ws} | t={res['runtime_s']}s", flush=True)

        if not args.only_pipes:
            # 1) LoRA-r32-6L (2.38M, L=6)
            m = inject_gpt2_lora(hf_base, rank=32, alpha=64.0, include_mlp=True, train_ln=True)
            record("DistilGPT2-LoRA-r32-6L", train_nl_qa(m, True, gen, val_sets, args.k_max, args.steps, lr=5e-4, seed=seed), wt_base)
            del m; torch.cuda.empty_cache()

            # 2) FullFT-6L (42.53M, L=6)
            m = copy.deepcopy(hf_base)
            m.transformer.wte.weight.requires_grad = False
            m.transformer.wpe.weight.requires_grad = False
            res = train_nl_qa(m, True, gen, val_sets, args.k_max, args.steps, lr=2e-4, seed=seed)
            wt_ft = eval_wt2_logits_fn(lambda x: m(x).logits, wt_blocks)
            record("DistilGPT2-FullFT-6L", res, wt_ft)
            del m; torch.cuda.empty_cache()

            # 3) CST-DepthExt-12L-LoRA-r16 (2.40M, L'=12)
            m = FastDepthExtCST(hf_base, sched_12, mask_12, adapter_mode="per_depth_lora", rank=16, alpha=32.0, init_extra_gate=0.1)
            res = train_nl_qa(m, False, gen, val_sets, args.k_max, args.steps, lr=5e-4, seed=seed)
            record("CST-DepthExt-12L-LoRA-r16", res, eval_wt2_logits_fn(m.forward_base, wt_blocks))
            del m; torch.cuda.empty_cache()

            # 4) CST-DepthExt-18L-LoRA-r10 (2.27M, L'=18, FEWER params than LoRA-r32!)
            m = FastDepthExtCST(hf_base, sched_18, mask_18, adapter_mode="per_depth_lora", rank=10, alpha=20.0, init_extra_gate=0.1)
            res = train_nl_qa(m, False, gen, val_sets, args.k_max, args.steps, lr=5e-4, seed=seed)
            record("CST-DepthExt-18L-LoRA-r10", res, eval_wt2_logits_fn(m.forward_base, wt_blocks))
            del m; torch.cuda.empty_cache()

            # 5) Control: RandomCore 12L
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
            record("CST-DepthExt-12L-RandomCore", train_nl_qa(m, False, gen, val_sets, args.k_max, args.steps, lr=5e-4, seed=seed), None)
            del m; torch.cuda.empty_cache()

        # 6) CST-DepthExt-12L-DecoupledPipes-r21 (2.36M, 100% pure calling pipes!)
        m = FastDepthExtCST(hf_base, sched_12, mask_12, adapter_mode="decoupled_qkv_pipes", rank=21, init_extra_gate=0.1)
        res = train_nl_qa(m, False, gen, val_sets, args.k_max, args.steps, lr=5e-4, seed=seed)
        record("CST-DepthExt-12L-DecoupledPipes-r21", res, eval_wt2_logits_fn(m.forward_base, wt_blocks))
        del m; torch.cuda.empty_cache()

        # 7) CST-DepthExt-18L-DecoupledPipes-r14 (2.34M < LoRA-r32, 100% pure calling pipes!)
        m = FastDepthExtCST(hf_base, sched_18, mask_18, adapter_mode="decoupled_qkv_pipes", rank=14, init_extra_gate=0.1)
        res = train_nl_qa(m, False, gen, val_sets, args.k_max, args.steps, lr=5e-4, seed=seed)
        record("CST-DepthExt-18L-DecoupledPipes-r14", res, eval_wt2_logits_fn(m.forward_base, wt_blocks))
        del m; torch.cuda.empty_cache()

        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)

    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
