# C63 Gradient Centralization AdamW

## Summary

Decision: **stop_gradient_centralization_smoke**.
This tiny cached-image CNN smoke tested AdamW-family gradient/moment centralization without adding optimizer state.

No centralization family passed the C63 gate on either image cell. `gc_before_moments` was mildly positive on MNIST (`-1.04%` early AUC, `-2.41%` final loss vs AdamW) but missed the required `>=3%` early-AUC win and was dominated by exact C-AdamW. On Fashion-MNIST, all centralization variants harmed early AUC and/or final loss. The include-1D control did not rescue the result, and moment centralization was numerically destructive despite not producing nonfinite values.

## Method

- Run ID: `C63_gradient_centralization_adamw_20260501T073000Z_smoke`
- Command: `uv run python /workspace/research/cycle-gradient-centralization-adamw/gradient_centralization_adamw_probe.py --smoke --device cuda --output-dir /workspace/research/cycle-gradient-centralization-adamw/artifacts/C63_gradient_centralization_adamw_20260501T073000Z_smoke --run-id C63_gradient_centralization_adamw_20260501T073000Z_smoke`
- Device: `cuda`; runtime: 2.42 sec
- Tasks: mnist, fashion_mnist; seeds: 0
- Budget: 512 examples/config, batch 64, eval every 128.
- Controls: tuned AdamW, exact C-AdamW, GC before moments with 1D excluded, GC after moment update, moment centralization, and include-1D exclusion-control.
- CUDA emitted PyTorch's deterministic-warning for `adaptive_avg_pool2d_backward_cuda` under `warn_only=True`; the run completed.

## Gate

| task | family | config | early gap | loss gap | acc gap pp | removed norm | state | dominated C-AdamW | pass |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| fashion_mnist | gc_before_moments | gc_before_moments_lr0.01_wd0_b10.9_b20.999_excl1d | 1.78% | 8.66% | 9.28 | 0.403 | 30544 | False | False |
| fashion_mnist | gc_after_moment_update | gc_after_moment_update_lr0.01_wd0_b10.9_b20.999_excl1d | 6.06% | 24.57% | -9.77 | 0.202 | 30544 | True | False |
| fashion_mnist | moment_centralization | moment_centralization_lr0.003_wd0_b10.9_b20.999_excl1d | 602187495790651648.00% | 1220580428596412672.00% | -32.42 | 0.205 | 30544 | True | False |
| fashion_mnist | gc_before_include_1d | gc_before_include_1d_lr0.01_wd0_b10.9_b20.999_incl1d | 2.23% | 10.88% | 8.69 | 0.248 | 30544 | False | False |
| mnist | gc_before_moments | gc_before_moments_lr0.01_wd0_b10.9_b20.999_excl1d | -1.04% | -2.41% | 8.98 | 0.396 | 30544 | True | False |
| mnist | gc_after_moment_update | gc_after_moment_update_lr0.01_wd0_b10.9_b20.999_excl1d | -0.19% | 0.90% | 11.13 | 0.222 | 30544 | True | False |
| mnist | moment_centralization | moment_centralization_lr0.003_wd0_b10.9_b20.999_excl1d | 305149747.49% | 348059519.36% | -3.22 | 0.197 | 30544 | True | False |
| mnist | gc_before_include_1d | gc_before_include_1d_lr0.01_wd0_b10.9_b20.999_incl1d | -0.94% | -2.07% | 8.59 | 0.221 | 30544 | True | False |

Gate metadata: `{"decision": "stop_gradient_centralization_smoke", "gate_rule": "continue only if centralized AdamW beats tuned AdamW by >=3% early AUC on both image cells or one image cell plus stable final improvement, with no state increase and no C42 dominance flags", "one_cell_pass_families": [], "pass_tasks": {"gc_after_moment_update": [], "gc_before_include_1d": [], "gc_before_moments": [], "moment_centralization": []}, "promoted_families": []}`

Gradient centralization removed substantial norm from transformed tensors: `gc_before_moments` removed about `0.40` mean norm fraction on both image cells while keeping persistent state equal to AdamW. That transform magnitude did not translate into gate-passing optimization.

## Best Rows

| task | family | config | early AUC | final loss | final acc | removed norm | state | transient | nonfinite |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| fashion_mnist | adamw | adamw_lr0.01_wd0_b10.9_b20.999_excl1d | 2.041082 | 1.570547 | 0.4346 | nan | 30544 | 45816 | 0 |
| fashion_mnist | cautious_adamw | cautious_adamw_lr0.01_wd0_b10.9_b20.999_excl1d | 1.933425 | 1.367335 | 0.5205 | nan | 30544 | 61088 | 0 |
| fashion_mnist | gc_after_moment_update | gc_after_moment_update_lr0.01_wd0_b10.9_b20.999_excl1d | 2.164805 | 1.956481 | 0.3369 | 0.202 | 30544 | 61088 | 0 |
| fashion_mnist | gc_before_include_1d | gc_before_include_1d_lr0.01_wd0_b10.9_b20.999_incl1d | 2.086625 | 1.741390 | 0.5215 | 0.248 | 30544 | 61088 | 0 |
| fashion_mnist | gc_before_moments | gc_before_moments_lr0.01_wd0_b10.9_b20.999_excl1d | 2.077491 | 1.706578 | 0.5273 | 0.403 | 30544 | 61088 | 0 |
| fashion_mnist | moment_centralization | moment_centralization_lr0.003_wd0_b10.9_b20.999_excl1d | 12291143063873154.000000 | 19169787661778944.000000 | 0.1104 | 0.205 | 30544 | 61088 | 0 |
| mnist | adamw | adamw_lr0.01_wd0_b10.9_b20.999_excl1d | 2.277033 | 2.208833 | 0.1172 | nan | 30544 | 45816 | 0 |
| mnist | cautious_adamw | cautious_adamw_lr0.01_wd0_b10.9_b20.999_excl1d | 2.238010 | 2.056612 | 0.3057 | nan | 30544 | 61088 | 0 |
| mnist | gc_after_moment_update | gc_after_moment_update_lr0.01_wd0_b10.9_b20.999_excl1d | 2.272745 | 2.228752 | 0.2285 | 0.222 | 30544 | 61088 | 0 |
| mnist | gc_before_include_1d | gc_before_include_1d_lr0.01_wd0_b10.9_b20.999_incl1d | 2.255605 | 2.163126 | 0.2031 | 0.221 | 30544 | 61088 | 0 |
| mnist | gc_before_moments | gc_before_moments_lr0.01_wd0_b10.9_b20.999_excl1d | 2.253465 | 2.155546 | 0.2070 | 0.396 | 30544 | 61088 | 0 |
| mnist | moment_centralization | moment_centralization_lr0.003_wd0_b10.9_b20.999_excl1d | 6948363.912704 | 7688054.000000 | 0.0850 | 0.197 | 30544 | 61088 | 0 |

## Methodology Gate

C42 methodology gate was run on the normalized aggregate and seed sidecar:

```bash
uv run python /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py --normalized-csv /workspace/research/cycle-gradient-centralization-adamw/artifacts/C63_gradient_centralization_adamw_20260501T073000Z_smoke/normalized_methodology.csv --seed-csv /workspace/research/cycle-gradient-centralization-adamw/artifacts/C63_gradient_centralization_adamw_20260501T073000Z_smoke/seed_pairs.csv --source C63 --out-dir /workspace/research/cycle-gradient-centralization-adamw/artifacts/C63_gradient_centralization_adamw_20260501T073000Z_smoke/methodology_gate
```

- Decision: `draft`
- Counts: 7 caught, 2 clear, 1 not_available
- Decision-relevant caught flags: final loss+accuracy AND gate, same/lower-byte dominance, early-AUC harm, stable method identity, proxy labels, persistent/transient memory fields
- C-AdamW dominance caught the MNIST centralization rows and several Fashion-MNIST rows; Fashion-MNIST also had direct early-AUC harm.

## Artifacts

- `seed_results`: `/workspace/research/cycle-gradient-centralization-adamw/artifacts/C63_gradient_centralization_adamw_20260501T073000Z_smoke/seed_results.csv`
- `eval_curves`: `/workspace/research/cycle-gradient-centralization-adamw/artifacts/C63_gradient_centralization_adamw_20260501T073000Z_smoke/eval_curves.csv`
- `aggregate`: `/workspace/research/cycle-gradient-centralization-adamw/artifacts/C63_gradient_centralization_adamw_20260501T073000Z_smoke/aggregate.csv`
- `gate`: `/workspace/research/cycle-gradient-centralization-adamw/artifacts/C63_gradient_centralization_adamw_20260501T073000Z_smoke/gate.csv`
- `seed_pairs`: `/workspace/research/cycle-gradient-centralization-adamw/artifacts/C63_gradient_centralization_adamw_20260501T073000Z_smoke/seed_pairs.csv`
- `normalized_methodology`: `/workspace/research/cycle-gradient-centralization-adamw/artifacts/C63_gradient_centralization_adamw_20260501T073000Z_smoke/normalized_methodology.csv`
- `summary`: `/workspace/research/cycle-gradient-centralization-adamw/artifacts/C63_gradient_centralization_adamw_20260501T073000Z_smoke/summary.json`
- `events`: `/workspace/research/cycle-gradient-centralization-adamw/artifacts/C63_gradient_centralization_adamw_20260501T073000Z_smoke/events.jsonl`
- `methodology_gate`: `/workspace/research/cycle-gradient-centralization-adamw/artifacts/C63_gradient_centralization_adamw_20260501T073000Z_smoke/methodology_gate/summary.json`
- `report`: `/workspace/reports/C63_gradient_centralization_adamw.md`

## Changed Files

- `/workspace/research/cycle-gradient-centralization-adamw/gradient_centralization_adamw_probe.py`
- `/workspace/reports/C63_gradient_centralization_adamw.md`
- Generated artifacts under `/workspace/research/cycle-gradient-centralization-adamw/artifacts/C63_gradient_centralization_adamw_20260501T073000Z_smoke/`

## Recommendation

Stop C63 at this smoke. Centralization did not clear the image-cell gate without dominance concerns.

Do not expand C63 without a new centralization-specific signal that beats C-AdamW and avoids Fashion-MNIST early/final loss harm.

## Limitations

- Tiny CNN cached-image smoke only; not a large-model optimizer claim.
- Local gradient centralization implementation, not an external package reproduction.
- Single-process CUDA timing and upper-bound transient-byte accounting.
- If C42 reports dominance, promotion is blocked regardless of raw metric wins.
