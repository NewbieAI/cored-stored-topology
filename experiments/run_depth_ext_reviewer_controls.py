"""Reviewer Controls P2 & P3: Equal-Compute 6L Baselines, Corrected RandomCore, and NL QA Generalization.

Saves `results/depth_ext_reviewer_controls_3seeds.json` addressing:
  - P2 (Equal-Compute & Depth x Adapter Controls on S5):
      * DistilGPT2-FullFT-6L trained 3x longer (18,000 steps) with learning-curve checkpoints at 3k, 6k, 12k, 18k
      * DistilGPT2-LoRA-r32-6L trained 3x longer (18,000 steps) with checkpoints at 3k, 6k, 12k, 18k
      * CST-6L-Paired-r64 & CST-6L-DecoupledPipes-r42 (depth-6 matched ~2.40M controls)
      * Matching dropout=0.0 across HF and custom CST execution paths; strict seed BEFORE construction
      * Adapted-path WikiText-2 PPL evaluated alongside preserved base-path T_0 PPL
  - P3 (Corrected RandomCore Controls on S5 & NL QA):
      * RandomCore-ProperLN (standard random init, LN weight=1, bias=0)
      * RandomCore-ScaleMatched (per-tensor pretrained std + exact pretrained LN scales, destroyed weight structure)
  - P3 (Held-Out Generalization & Unrestricted-Vocab NL QA):
      * Standard templates (K=4,8,12,16,20) + out-of-length K=24
      * Unseen names (Frank, Grace, Henry, Julia, Kevin)
      * Paraphrased swap & question templates (zero-shot transfer)
      * Distractor sentences inserted between swaps
      * Both 5-way restricted AND unrestricted 50,257-token exact accuracy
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
from run_distilgpt2_depth_ext import (
    DEVICE,
    OUT_TOKS,
    FastDepthExtCST,
    eval_shell,
    eval_wt2_logits_fn,
    sample_shell_game,
)
from run_gpt2_core_folding import load_wikitext2_blocks
from run_nl_multihop_depth_ext import NAMES, PAIRS, NLStoryGenerator

UNSEEN_NAMES = ["Frank", "Grace", "Henry", "Julia", "Kevin"]
DISTRACTORS = [
    " The weather is calm today.",
    " A bird flew past the window.",
    " Someone closed the wooden door.",
    " The clock struck noon.",
]


def disable_dropout(model: nn.Module) -> None:
    """Match dropout=0.0 cleanly across HF and CST paths for controlled comparison."""
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.p = 0.0


def make_random_core(hf_base: nn.Module, mode: str, seed: int) -> nn.Module:
    """Build corrected RandomCore controls with proper LayerNorm scales.
    mode == 'proper_ln'    : standard Gaussian(0, 0.02) on >=2D weights, bias=0, LN weight=1, LN bias=0.
    mode == 'scale_matched': Gaussian(0, pretrained_std) on >=2D weights, exact pretrained LN weight/bias preserved.
    """
    hf_rand = copy.deepcopy(hf_base)
    g = torch.Generator().manual_seed(999 + seed)
    with torch.no_grad():
        for blk in hf_rand.transformer.h:
            for name, p in blk.named_parameters():
                if "ln_" in name:
                    if mode == "proper_ln":
                        if name.endswith("weight"):
                            p.fill_(1.0)
                        else:
                            p.zero_()
                    # scale_matched preserves pretrained LN weight & bias intact
                elif p.ndim >= 2:
                    std = float(p.std().item()) if mode == "scale_matched" else 0.02
                    p.normal_(0.0, max(std, 1e-4), generator=g)
                else:
                    if mode == "scale_matched":
                        std = float(p.std().item())
                        p.normal_(0.0, std, generator=g) if std > 1e-6 else p.zero_()
                    else:
                        p.zero_()
    return hf_rand


def train_s5_with_curve(
    model_fn,
    is_hf: bool,
    vx: torch.Tensor,
    vy: torch.Tensor,
    wt_blocks: torch.Tensor,
    steps: int,
    checkpoints: List[int],
    lr: float,
    seed: int,
) -> Dict:
    # Seed strictly BEFORE model/adapter construction
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model_fn().to(DEVICE)
    disable_dropout(model)

    rng = torch.Generator().manual_seed(2000 + seed)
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
    curve = {}
    ckpt_set = set(checkpoints)

    model.train()
    for step in range(1, steps + 1):
        x, y = sample_shell_game(64, 32, rng)
        x, y = x.to(DEVICE), y.to(DEVICE)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = model(x).logits if is_hf else model(x)
            loss = F.cross_entropy(lg[:, :, ot].reshape(-1, 5), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(tr, 1.0)
        opt.step()
        sched.step()

        if step in ckpt_set:
            ev = eval_shell(model, is_hf, vx, vy)
            curve[str(step)] = {"eval": ev, "elapsed_s": round(time.time() - t0, 1)}
            model.train()

    if isinstance(model, FastDepthExtCST):
        model.assert_frozen_exact()

    wt_adapted = eval_wt2_logits_fn(lambda x: model(x).logits if is_hf else model(x), wt_blocks)
    wt_base = eval_wt2_logits_fn(model.forward_base, wt_blocks) if isinstance(model, FastDepthExtCST) else None
    ev_final = curve[str(steps)]["eval"] if str(steps) in curve else eval_shell(model, is_hf, vx, vy)

    res = {
        "trainable_params": n_tr,
        "steps": steps,
        "lr": lr,
        "runtime_s": round(time.time() - t0, 1),
        "eval": ev_final,
        "curve": curve,
        "wt2_adapted_ppl": round(wt_adapted, 2),
        "wt2_base_ppl": round(wt_base, 3) if wt_base is not None else None,
    }
    del model
    torch.cuda.empty_cache()
    return res


def sample_generalization_batch(
    tok: AutoTokenizer,
    names: List[str],
    variant: str,
    n_samples: int,
    k: int,
    py_rng: random.Random,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate held-out NL QA evaluation sets: standard, unseen_names, paraphrase, distractors."""
    ans_ids = [tok.encode(f" {n}")[0] for n in names]
    for n in names:
        assert len(tok.encode(f" {n}")) == 1, f"Name {n} not single token"
    ans_tensor = torch.tensor(ans_ids, dtype=torch.long)
    pad_id = tok.eos_token_id

    seqs, ans_pos, targets = [], [], []
    for _ in range(n_samples):
        holder = py_rng.randrange(5)
        if variant == "paraphrase":
            text = f"{names[holder]} holds the key."
        else:
            text = f"{names[holder]} has the key."
        for step_i in range(k):
            a, b = PAIRS[py_rng.randrange(len(PAIRS))]
            if holder == a:
                holder = b
            elif holder == b:
                holder = a
            if variant == "paraphrase":
                text += f" {names[a]} trades with {names[b]}."
            else:
                text += f" {names[a]} swaps with {names[b]}."
            if variant == "distractors" and step_i % 2 == 1:
                text += DISTRACTORS[py_rng.randrange(len(DISTRACTORS))]
        if variant == "paraphrase":
            text += " Who holds the key now? Answer:"
        else:
            text += " Question: Who has the key? Answer:"
        ids = tok.encode(text)
        seqs.append(ids)
        ans_pos.append(len(ids) - 1)
        targets.append(holder)

    max_len = max(len(s) for s in seqs)
    x = torch.full((n_samples, max_len), pad_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return x, torch.tensor(ans_pos, dtype=torch.long), torch.tensor(targets, dtype=torch.long), ans_tensor


@torch.no_grad()
def eval_nl_both(model: nn.Module, is_hf: bool, batch_tuple) -> Dict[str, float]:
    """Evaluate BOTH 5-way restricted accuracy AND unrestricted full-50,257-vocab exact-token accuracy."""
    vx, vpos, vy, ans_tensor = batch_tuple
    model.eval()
    at = ans_tensor.to(DEVICE)
    corr_5, corr_full = 0, 0
    for i in range(0, vx.size(0), 64):
        x = vx[i : i + 64].to(DEVICE)
        pos = vpos[i : i + 64].to(DEVICE)
        y = vy[i : i + 64].to(DEVICE)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = model(x).logits if is_hf else model(x)
        b_idx = torch.arange(x.size(0), device=DEVICE)
        full_lg = lg[b_idx, pos, :]  # [B, 50257]
        corr_5 += int((full_lg[:, at].argmax(-1) == y).sum().item())
        corr_full += int((full_lg.argmax(-1) == at[y]).sum().item())
    n = vx.size(0)
    return {"acc_5way": round(corr_5 / n, 4), "acc_unrestricted": round(corr_full / n, 4)}


def train_and_eval_nl_gen(
    model_fn,
    is_hf: bool,
    gen: NLStoryGenerator,
    eval_suites: Dict[str, tuple],
    wt_blocks: torch.Tensor,
    steps: int,
    lr: float,
    seed: int,
) -> Dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model_fn().to(DEVICE)
    disable_dropout(model)

    py_rng = random.Random(3000 + seed)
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
        cur_kmax = min(20, max(4, int(4 + 16 * min(1.0, step / max(1, steps * 0.25)))))
        x, pos, y = gen.sample_batch(48, 1, cur_kmax, py_rng)
        x, pos, y = x.to(DEVICE), pos.to(DEVICE), y.to(DEVICE)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = model(x).logits if is_hf else model(x)
            b_idx = torch.arange(x.size(0), device=DEVICE)
            loss = F.cross_entropy(lg[b_idx, pos, :][:, at], y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(tr, 1.0)
        opt.step()
        sched.step()

    if isinstance(model, FastDepthExtCST):
        model.assert_frozen_exact()

    suites_out = {k: eval_nl_both(model, is_hf, bt) for k, bt in eval_suites.items()}
    wt_ad = eval_wt2_logits_fn(lambda x: model(x).logits if is_hf else model(x), wt_blocks)
    res = {
        "trainable_params": n_tr,
        "runtime_s": round(time.time() - t0, 1),
        "suites": suites_out,
        "wt2_adapted_ppl": round(wt_ad, 2),
    }
    del model
    torch.cuda.empty_cache()
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out", type=str, default="results/depth_ext_reviewer_controls_3seeds.json")
    args = parser.parse_args()

    hf_base = AutoModelForCausalLM.from_pretrained("distilgpt2").eval()
    tok = AutoTokenizer.from_pretrained("distilgpt2")
    gen = NLStoryGenerator(tok)
    wt_blocks = load_wikitext2_blocks()["test"]

    vrng = torch.Generator().manual_seed(9999)
    vx, vy = sample_shell_game(1024, 32, vrng)

    sched_6 = [0, 1, 2, 3, 4, 5]
    mask_6 = [False] * 6
    sched_12 = [0, 1, 2, 3, 4, 1, 2, 3, 4, 3, 4, 5]
    mask_12 = [False, False, False, False, False, True, True, True, True, True, True, False]
    sched_18 = [0, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 5]
    mask_18 = [False, False, False, False, False] + [True] * 12 + [False]

    # Build held-out NL generalization suites (320 unseen stories each)
    erng = random.Random(77777)
    eval_suites = {
        "std_K4":          sample_generalization_batch(tok, NAMES, "standard", 320, 4, erng),
        "std_K8":          sample_generalization_batch(tok, NAMES, "standard", 320, 8, erng),
        "std_K12":         sample_generalization_batch(tok, NAMES, "standard", 320, 12, erng),
        "std_K16":         sample_generalization_batch(tok, NAMES, "standard", 320, 16, erng),
        "std_K20":         sample_generalization_batch(tok, NAMES, "standard", 320, 20, erng),
        "std_K24_ool":     sample_generalization_batch(tok, NAMES, "standard", 320, 24, erng),
        "unseen_names_K4": sample_generalization_batch(tok, UNSEEN_NAMES, "standard", 320, 4, erng),
        "unseen_names_K8": sample_generalization_batch(tok, UNSEEN_NAMES, "standard", 320, 8, erng),
        "paraphrase_K4":   sample_generalization_batch(tok, NAMES, "paraphrase", 320, 4, erng),
        "paraphrase_K8":   sample_generalization_batch(tok, NAMES, "paraphrase", 320, 8, erng),
        "distractors_K4":  sample_generalization_batch(tok, NAMES, "distractors", 320, 4, erng),
        "distractors_K8":  sample_generalization_batch(tok, NAMES, "distractors", 320, 8, erng),
    }

    s5_runs: List[Dict] = []
    nl_runs: List[Dict] = []

    for seed in args.seeds:
        print(f"\n================ REVIEWER CONTROLS SEED {seed} ================", flush=True)

        # ---- P2: Equal-compute 18k-step 6L baselines + Depth-6 pipe controls + Corrected RandomCore on S5 ----
        s5_specs = [
            ("DistilGPT2-FullFT-6L-18k", True,
             lambda: _make_fullft(hf_base), 18000, [3000, 6000, 12000, 18000], 2e-4),
            ("DistilGPT2-LoRA-r32-6L-18k", True,
             lambda: inject_gpt2_lora(hf_base, rank=32, alpha=64.0, include_mlp=True, train_ln=True), 18000, [3000, 6000, 12000, 18000], 5e-4),
            ("CST-6L-Paired-r64-6k", False,
             lambda: FastDepthExtCST(hf_base, sched_6, mask_6, adapter_mode="shared_paired", rank=64, init_extra_gate=0.1), 6000, [6000], 5e-4),
            ("CST-6L-DecoupledPipes-r42-6k", False,
             lambda: FastDepthExtCST(hf_base, sched_6, mask_6, adapter_mode="decoupled_qkv_pipes", rank=42, init_extra_gate=0.1), 6000, [6000], 5e-4),
            ("RandomCore-ProperLN-12L-6k", False,
             lambda s=seed: FastDepthExtCST(make_random_core(hf_base, "proper_ln", s), sched_12, mask_12, adapter_mode="per_depth_lora", rank=16, alpha=32.0, init_extra_gate=0.1), 6000, [6000], 5e-4),
            ("RandomCore-ScaleMatched-12L-6k", False,
             lambda s=seed: FastDepthExtCST(make_random_core(hf_base, "scale_matched", s), sched_12, mask_12, adapter_mode="per_depth_lora", rank=16, alpha=32.0, init_extra_gate=0.1), 6000, [6000], 5e-4),
        ]
        for name, is_hf, mfn, st, ckpts, lr in s5_specs:
            r = train_s5_with_curve(mfn, is_hf, vx, vy, wt_blocks, steps=st, checkpoints=ckpts, lr=lr, seed=seed)
            r["name"] = name
            r["seed"] = seed
            s5_runs.append(r)
            e = r["eval"]
            print(
                f"  [S5 s={seed}] {name:32s} | st={st:5d} | mean={100*e['mean']:5.1f}% | 9-16={100*e['s9_16']:5.1f}% "
                f"| 17-24={100*e['s17_24']:5.1f}% | wt_adapt={r['wt2_adapted_ppl']:.1f} | {r['runtime_s']}s",
                flush=True,
            )

        # ---- P3: Corrected RandomCore + Held-out Generalization & Unrestricted-Vocab NL QA ----
        nl_specs = [
            ("DistilGPT2-LoRA-r32-6L", True,
             lambda: inject_gpt2_lora(hf_base, rank=32, alpha=64.0, include_mlp=True, train_ln=True), 5e-4),
            ("CST-18L-LoRA-r10", False,
             lambda: FastDepthExtCST(hf_base, sched_18, mask_18, adapter_mode="per_depth_lora", rank=10, alpha=20.0, init_extra_gate=0.1), 5e-4),
            ("CST-18L-DecoupledPipes-r14", False,
             lambda: FastDepthExtCST(hf_base, sched_18, mask_18, adapter_mode="decoupled_qkv_pipes", rank=14, init_extra_gate=0.1), 5e-4),
            ("RandomCore-ProperLN-12L", False,
             lambda s=seed: FastDepthExtCST(make_random_core(hf_base, "proper_ln", s), sched_12, mask_12, adapter_mode="per_depth_lora", rank=16, alpha=32.0, init_extra_gate=0.1), 5e-4),
            ("RandomCore-ScaleMatched-12L", False,
             lambda s=seed: FastDepthExtCST(make_random_core(hf_base, "scale_matched", s), sched_12, mask_12, adapter_mode="per_depth_lora", rank=16, alpha=32.0, init_extra_gate=0.1), 5e-4),
        ]
        for name, is_hf, mfn, lr in nl_specs:
            r = train_and_eval_nl_gen(mfn, is_hf, gen, eval_suites, wt_blocks, steps=4500, lr=lr, seed=seed)
            r["name"] = name
            r["seed"] = seed
            nl_runs.append(r)
            su = r["suites"]
            print(
                f"  [NL s={seed}] {name:28s} | K4={100*su['std_K4']['acc_5way']:5.1f}/{100*su['std_K4']['acc_unrestricted']:5.1f} "
                f"| K8={100*su['std_K8']['acc_5way']:5.1f}/{100*su['std_K8']['acc_unrestricted']:5.1f} "
                f"| UnseenK4={100*su['unseen_names_K4']['acc_5way']:5.1f} | ParaK4={100*su['paraphrase_K4']['acc_5way']:5.1f} "
                f"| DistK4={100*su['distractors_K4']['acc_5way']:5.1f} | {r['runtime_s']}s",
                flush=True,
            )

        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"s5_controls": s5_runs, "nl_generalization_controls": nl_runs}, indent=2))

    print(f"\nSaved {args.out}")


def _make_fullft(hf_base: nn.Module) -> nn.Module:
    m = copy.deepcopy(hf_base)
    m.transformer.wte.weight.requires_grad = False
    m.transformer.wpe.weight.requires_grad = False
    return m


if __name__ == "__main__":
    main()
