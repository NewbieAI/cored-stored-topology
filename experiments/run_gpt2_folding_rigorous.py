"""Experiment 1B (Rigorous Multi-Seed): Post-Hoc Core Folding on Pretrained GPT-2 (WikiText-2).

Eliminates every confound from the Seed-0 pilot:
  Part A — 50% Body Compression (<= 42.56M body params, Joint Recovery):
    - LayerDrop-ShortGPT-6L          ([0,7,8,9,10,11], 42.53M)
    - LayerDrop-MatchedLayers-6L     (EXACT same 6 layers as ProtEnds CoreFold, 42.53M)
    - WidthPrune-50%-12L             (top 50% heads & slices/layer, 42.56M)
    - CoreFold-ProtEnds-NoPin        (12 depths over same 6 Core layers, P_in=I, 42.56M)
    - CoreFold-ProtEnds-Pin-Match    (70H/70S + shared P_in r=32, strictly <=42.56M)
    - CoreFold-ProtEnds-Paired-Match (70H/70S + shared Paired r=16, strictly <=42.56M)

  Part B — Frozen-Core 50% Folding (ZERO Core weight updates; isolates calling-convention pipes!):
    - Frozen-LayerDrop-6L            (6 layers frozen, train LN+bias only)
    - Frozen-CoreFold-NoPin          (12 depths, 6 Core layers frozen, train LN+gates+bias only)
    - Frozen-CoreFold-Pin-r32        (12 depths, 6 Core layers frozen, + 1.18M P_in)
    - Frozen-CoreFold-Pout-r32       (12 depths, 6 Core layers frozen, + 1.18M P_out)
    - Frozen-CoreFold-Paired-r16     (12 depths, 6 Core layers frozen, + 1.18M Paired)

  Part C — 75% Extreme Body Compression (<= 21.31M body params = 3 Core layers across 12 depths!):
    - LayerDrop-3L                   ([0,5,11], 21.26M)
    - WidthPrune-75%-12L             (3H/3S per layer, 21.31M)
    - CoreFold-3to12-NoPin           (36H/36S across 12 depths, 21.31M)
    - CoreFold-3to12-Paired-Match    (34H/34S + shared Paired r=16, strictly <=21.31M)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM

from cst_attention.pretrained_cst import PretrainedCSTGPT2
from run_gpt2_core_folding import (
    DEVICE,
    build_compressed_cst,
    eval_ppl,
    load_wikitext2_blocks,
    make_layer_fold_spec,
    profile_pretrained_gpt2,
    recover_model,
)


def make_3to12_fold_spec(
    layer_bi: torch.Tensor,
    head_norms: torch.Tensor,
    slice_norms: torch.Tensor,
    n_kept_heads: int = 36,
    n_kept_slices: int = 36,
) -> Tuple[List[int], List[int], List[List[int]], List[List[int]], List[int]]:
    """Fold 12 layers -> 3 Core layers: L0 (early), middle rep, L11 (late)."""
    groups = [(0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11)]
    rep_layers = [0, int(max((4, 5, 6, 7), key=lambda l: float(layer_bi[l].item()))), 11]
    layer_to_g = {}
    for g_idx, grp in enumerate(groups):
        for l in grp:
            layer_to_g[l] = g_idx

    kept_a = [l * 12 + h for l in rep_layers for h in range(12)]
    kept_f = [l * 12 + s for l in rep_layers for s in range(12)]

    if n_kept_heads < len(kept_a):
        order_a = sorted(kept_a, key=lambda u: float(head_norms[u].item()))
        drop_a = set(order_a[: len(kept_a) - n_kept_heads])
        kept_a = [u for u in kept_a if u not in drop_a]
    if n_kept_slices < len(kept_f):
        order_f = sorted(kept_f, key=lambda u: float(slice_norms[u].item()))
        drop_f = set(order_f[: len(kept_f) - n_kept_slices])
        kept_f = [u for u in kept_f if u not in drop_f]

    a_map = {u: i for i, u in enumerate(kept_a)}
    f_map = {u: i for i, u in enumerate(kept_f)}

    slot_a, slot_f = [], []
    for l in range(12):
        rl = rep_layers[layer_to_g[l]]
        slot_a.append([a_map[rl * 12 + h] for h in range(12) if (rl * 12 + h) in a_map])
        slot_f.append([f_map[rl * 12 + s] for s in range(12) if (rl * 12 + s) in f_map])

    return kept_a, kept_f, slot_a, slot_f, rep_layers


def make_width_prune_spec(
    head_norms: torch.Tensor, slice_norms: torch.Tensor, k_per_layer: int
) -> Tuple[List[int], List[int], List[List[int]], List[List[int]]]:
    a_ids, f_ids, sa, sf = [], [], [], []
    for l in range(12):
        ha = sorted(torch.topk(head_norms[l * 12 : (l + 1) * 12], k=k_per_layer).indices.tolist())
        hs = sorted(torch.topk(slice_norms[l * 12 : (l + 1) * 12], k=k_per_layer).indices.tolist())
        s_a, s_f = len(a_ids), len(f_ids)
        a_ids.extend([l * 12 + h for h in ha])
        f_ids.extend([l * 12 + s for s in hs])
        sa.append(list(range(s_a, s_a + k_per_layer)))
        sf.append(list(range(s_f, s_f + k_per_layer)))
    return a_ids, f_ids, sa, sf


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--out", type=str, default="results/gpt2_folding_rigorous_3seeds.json")
    args = parser.parse_args()

    blocks = load_wikitext2_blocks()
    hf = AutoModelForCausalLM.from_pretrained("gpt2").eval()
    base_cst = PretrainedCSTGPT2.from_hf_gpt2(hf, n_slices_per_layer=12).to(DEVICE)
    zs_test = eval_ppl(base_cst, blocks["test"])
    zs_val = eval_ppl(base_cst, blocks["validation"])
    prof = profile_pretrained_gpt2(base_cst, blocks["validation"])
    base_cst = base_cst.cpu()
    torch.cuda.empty_cache()

    # Deterministic kept-layer sets
    top6_shortgpt = sorted(torch.topk(prof["layer_bi"], k=6).indices.tolist())
    # ProtEnds groups: [(0,), (1,2,3), (4,5), (6,7), (8,9,10), (11,)]
    pe_groups = [(0,), (1, 2, 3), (4, 5), (6, 7), (8, 9, 10), (11,)]
    pe_kept_layers = [max(g, key=lambda l: float(prof["layer_bi"][l].item())) for g in pe_groups]
    print(f"ShortGPT 6L: {top6_shortgpt} | ProtEnds matched 6L: {pe_kept_layers}")

    pe72 = make_layer_fold_spec(prof["layer_bi"], prof["head_norms"], prof["slice_norms"], 72, 72, "protect_ends")
    pe70 = make_layer_fold_spec(prof["layer_bi"], prof["head_norms"], prof["slice_norms"], 70, 70, "protect_ends")
    wp50 = make_width_prune_spec(prof["head_norms"], prof["slice_norms"], k_per_layer=6)

    f3_36 = make_3to12_fold_spec(prof["layer_bi"], prof["head_norms"], prof["slice_norms"], 36, 36)
    f3_34 = make_3to12_fold_spec(prof["layer_bi"], prof["head_norms"], prof["slice_norms"], 34, 34)
    kept3_layers = f3_36[4]
    wp75 = make_width_prune_spec(prof["head_norms"], prof["slice_norms"], k_per_layer=3)
    print(f"75% Compression kept 3L: {kept3_layers}")

    results: List[Dict] = [
        {
            "name": "GPT2-12L-ZeroShot",
            "group": "ref",
            "seed": -1,
            "val_ppl": round(zs_val, 3),
            "test_ppl": round(zs_test, 3),
            "body_params": base_cst.count_body_params()["body_total"],
        }
    ]

    for seed in args.seeds:
        print(f"\n================ SEED {seed} ================")

        def run_one(name: str, group: str, model_obj: PretrainedCSTGPT2, freeze_core: bool = False, lr_core: float = 1e-4, lr_pipe: float = 1e-3):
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
            res["group"] = group
            res["seed"] = seed
            results.append(res)
            print(
                f"[{group:6s}] {name:30s} | body={res['body_params']/1e6:5.2f}M (train={res['trainable_params']/1e6:5.2f}M) "
                f"| pre={res['ppl_before']:7.1f} -> test={res['test_ppl']:6.2f} (val={res['val_ppl']:6.2f}) | inf={res['inf_ms']:5.2f}ms"
            )
            del model_obj
            torch.cuda.empty_cache()

        def make_ld(layers: List[int]) -> PretrainedCSTGPT2:
            a = [l * 12 + h for l in layers for h in range(12)]
            f = [l * 12 + s for l in layers for s in range(12)]
            sa = [list(range(i * 12, (i + 1) * 12)) for i in range(len(layers))]
            sf = [list(range(i * 12, (i + 1) * 12)) for i in range(len(layers))]
            return build_compressed_cst(base_cst, a, f, sa, sf, layers, pipe_mode="none", pipe_rank=0)

        # ---- PART A: 50% Compression (Joint Recovery, strictly <= 42.56M) ----
        run_one("LayerDrop-ShortGPT-6L", "50pct", make_ld(top6_shortgpt), lr_core=1e-4, lr_pipe=1e-4)
        run_one("LayerDrop-Matched6L", "50pct", make_ld(pe_kept_layers), lr_core=1e-4, lr_pipe=1e-4)
        run_one("WidthPrune-50%-12L", "50pct", build_compressed_cst(base_cst, wp50[0], wp50[1], wp50[2], wp50[3], list(range(12))), lr_core=1e-4, lr_pipe=1e-4)
        run_one("CoreFold-ProtEnds-NoPin", "50pct", build_compressed_cst(base_cst, pe72[0], pe72[1], pe72[2], pe72[3], list(range(12))), lr_core=1e-4, lr_pipe=1e-3)
        run_one("CoreFold-ProtEnds-Pin-Match", "50pct", build_compressed_cst(base_cst, pe70[0], pe70[1], pe70[2], pe70[3], list(range(12)), "shared_pin", 32), lr_core=1e-4, lr_pipe=1e-3)
        run_one("CoreFold-ProtEnds-Paired-Match", "50pct", build_compressed_cst(base_cst, pe70[0], pe70[1], pe70[2], pe70[3], list(range(12)), "shared_paired", 16), lr_core=1e-4, lr_pipe=1e-3)

        # ---- PART B: Frozen-Core 50% Folding (ZERO Core weight updates!) ----
        run_one("Frozen-LayerDrop-Matched6L", "frozen", make_ld(pe_kept_layers), freeze_core=True, lr_core=0.0, lr_pipe=2e-3)
        run_one("Frozen-CoreFold-NoPin", "frozen", build_compressed_cst(base_cst, pe72[0], pe72[1], pe72[2], pe72[3], list(range(12))), freeze_core=True, lr_core=0.0, lr_pipe=2e-3)
        run_one("Frozen-CoreFold-Pin-r32", "frozen", build_compressed_cst(base_cst, pe72[0], pe72[1], pe72[2], pe72[3], list(range(12)), "shared_pin", 32), freeze_core=True, lr_core=0.0, lr_pipe=2e-3)
        run_one("Frozen-CoreFold-Pout-r32", "frozen", build_compressed_cst(base_cst, pe72[0], pe72[1], pe72[2], pe72[3], list(range(12)), "shared_pout", 32), freeze_core=True, lr_core=0.0, lr_pipe=2e-3)
        run_one("Frozen-CoreFold-Paired-r16", "frozen", build_compressed_cst(base_cst, pe72[0], pe72[1], pe72[2], pe72[3], list(range(12)), "shared_paired", 16), freeze_core=True, lr_core=0.0, lr_pipe=2e-3)

        # ---- PART C: 75% Extreme Compression (<= 21.31M body params = 3 Core layers!) ----
        run_one("LayerDrop-3L", "75pct", make_ld(kept3_layers), lr_core=1e-4, lr_pipe=1e-4)
        run_one("WidthPrune-75%-12L", "75pct", build_compressed_cst(base_cst, wp75[0], wp75[1], wp75[2], wp75[3], list(range(12))), lr_core=1e-4, lr_pipe=1e-4)
        run_one("CoreFold-3to12-NoPin", "75pct", build_compressed_cst(base_cst, f3_36[0], f3_36[1], f3_36[2], f3_36[3], list(range(12))), lr_core=1e-4, lr_pipe=1e-3)
        run_one("CoreFold-3to12-Paired-Match", "75pct", build_compressed_cst(base_cst, f3_34[0], f3_34[1], f3_34[2], f3_34[3], list(range(12)), "shared_paired", 16), lr_core=1e-4, lr_pipe=1e-3)

        # Save incrementally after each seed
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)

    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
