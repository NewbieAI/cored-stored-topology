# Traceable Operational-Call Result Archive (Section 9, Table 11, Figure 7)

This directory archives the exact per-panel / per-fold summary tables, manifests, provenance hashes, and study plans for the three operational-call studies reported in Section 9 of the CST preprint, allowing `experiments/make_operational_call_figure.py` to rebuild Figure 7 and print Table 11 directly from tracked result files without hardcoded numbers.

## Studies, Provenance, and Independent Uncertainty Units

1. **`detector_reuse/`** (`detector_reuse_20261206`)
   - **Files:** `results.csv`, `differences.csv`, `packed.json`, `audit.json`, `stability_diagnostic.json`, `MANIFEST.json`, `PLAN.txt` (prespecified), `FOLLOWUP.txt` & `STABILITY.txt` (exploratory local-cache & position-0 repair follow-ups).
   - **Metric:** Mean `KL(original || edited)` in nats/token (plotted in millinats/token) on disjoint 384-block primary and 384-block replication WikiText-2 panels (64-token blocks, 24,192 positions/panel) on the same frozen `gpt2` checkpoint.
   - **Uncertainty unit:** 5,000 paired within-panel 64-token text-block bootstrap resamples, conditional on the checkpoint and validation-selected recipient set.
   - **Important scope note:** Fixed-recipient comparisons (`34.52 / 36.64` live vs. `42.28 / 45.01` best earlier cache) rank high-impact targets by validated re-invocation $R^2$ (favorable to live calls); freely selected equal-byte compression on replication (`~1.35 MiB`) gives `3.15` (mean-fold pruning) vs. `7.08` (best earlier cache) vs. `7.20` (position-0 refit sharing; `98.92` before refit).

2. **`ffn_promotion/`** (`ffn_promotion_20261206`)
   - **Files:** `summary.json`, `long_summary.json`, `follow_summary.json`, `audit.json`, `MANIFEST.json`, `PLAN.txt` (prespecified 320-update schedule), `SHARING_PLAN.txt`, `POSITIVE_CONTROL.txt`, `OPTIMIZATION_CHECK.txt` (1,280-update follow-up).
   - **Metric:** Package-balanced exact syntax accuracy (%) across SciPy, Pillow, and fsspec disjoint test files (9,307 events across 59 held-out files), averaged over 3 independently trained 3-depth AST Transformers.
   - **Uncertainty unit:** 3,000 paired held-out file-cluster bootstrap resamples within packages, conditional on the 3 checkpoints.

3. **`daquar_late_queries/`** (`daquar_late_queries_20261206`)
   - **Files:** `pooled.csv`, `paired.csv`, `tuned_pooled.csv`, `tuned_paired.csv`, `tuned_pairs.csv`, `modulated_pooled.csv`, `modulated_paired.csv`, `timing.csv`, `sources.json`, `MANIFEST.json`, `PLAN.txt` (frozen ResNet-18), `ADAPT.txt` (rank-8 final conv), `MODULATION.txt` (exploratory query modulation).
   - **Metric:** Exact normalized-string VQA accuracy (%) at 25% optional-call quota across 3 photo-disjoint outer folds of the official DAQUAR training split (`6,682` deduplicated questions over `794` unique photos; official evaluation split untouched), averaged across 2 seeds.
   - **Uncertainty unit:** Paired photo-cluster bootstrap keeping all questions for a photo and both seeds together.

## Rebuild Figure 7 and Verify Table 11

```bash
uv run python experiments/make_operational_call_figure.py --print-table
```
