# C54 ADOPTW Early-Stability Fast-Lane Probe

## Summary

Recommendation: **stop_archive_or_narrow_revision**.
This is a bounded cached-task early-stability gate, not a broad ADOPTW benchmark. The source-faithful ADOPTW implementation follows the official iShohei220/adopt semantics: first step initializes `exp_avg_sq` and skips the parameter update; later steps normalize the current gradient by the previous second moment, optionally clip that normalized gradient, update momentum, apply decoupled weight decay in AdamW style, apply the parameter update, and only then update `exp_avg_sq` with the current gradient.

## Source And Proxy Boundary

- Primary paper/source boundary: arXiv `2411.02853` v3 / NeurIPS 2024 and official `iShohei220/adopt`.
- Official code boundary used here: `decouple=True` ADOPTW semantics, default clipped mode with `clip_lambda(step)=step**0.25`, and `clip_lambda=None` for the unclipped/original behavior.
- The local `delayed_denom_guard` is a proxy guard control, not an ADOPT source implementation.
- The result must not be read as a large-model, transformer, distributed, fused-kernel, or convergence claim.
- Quarantined artifact warning: `/workspace/research/cycle-adoptw-early-stability/artifacts/C54_adoptw_early_stability_smoke` was produced before the corrective interrupt and is marked invalid for C54 conclusions. Metrics below use only the current run ID.

## Commands

```bash
uv run python /workspace/research/cycle-adoptw-early-stability/adoptw_early_stability_probe.py --equation-tests
uv run python /workspace/research/cycle-adoptw-early-stability/adoptw_early_stability_probe.py --smoke
uv run python /workspace/research/cycle-adoptw-early-stability/adoptw_early_stability_probe.py --smoke --device cpu --output-dir /workspace/research/cycle-adoptw-early-stability/artifacts/C54_adoptw_early_stability_repaired_smoke --run-id C54_adoptw_early_stability_repaired_smoke
uv run python /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py --normalized-csv /workspace/research/cycle-adoptw-early-stability/artifacts/C54_adoptw_early_stability_repaired_smoke/normalized_aggregate.csv --seed-csv /workspace/research/cycle-adoptw-early-stability/artifacts/C54_adoptw_early_stability_repaired_smoke/normalized_seed_sidecar.csv --source C54 --out-dir /workspace/research/cycle-adoptw-early-stability/artifacts/C54_adoptw_early_stability_repaired_smoke/methodology_gate
```

## Method

- Manager: M2 Boole; cycle: C54 adoptw early stability.
- Run ID: `C54_adoptw_early_stability_repaired_smoke`
- Device: `cpu`; torch threads: `2`
- Runtime: 0.51 sec
- Tasks: sklearn_digits; seeds: 0
- Budget: 384 train examples/config, batch 128, eval every 128 examples.
- Grid per method family: LR [0.003, 0.03], WD [0.0, 0.01], beta2 [0.99], schedule ['constant'].
- Matched controls: all optimizer families receive the same LR/WD/schedule/beta2 grid; each task/seed shares initialization, train/eval subset, and sampled batch indices across configs.
- C-AdamW convention: AdamW update masked by `(update * grad) > 0`, rescaled by `numel / kept`, same persistent AdamW `m/v` state.

## Tuning Budget

| method family | configs |
|---|---:|
| adamw | 4 |
| adoptw_clipped | 4 |
| adoptw_unclipped | 4 |
| cautious_adamw | 4 |
| delayed_denom_guard | 4 |

## Gate

| task | pass | ADOPTW clipped cfg | AdamW cfg | early gain vs AdamW | loss harm vs AdamW | acc delta pp | unclipped survives | C-AdamW survives | clip frac |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| sklearn_digits | no | adoptw_clipped_constant_lr0.03_wd0_b10.9_b20.99 | adamw_constant_lr0.03_wd0_b10.9_b20.99 | -7.57% | 26.93% | -21.094 | no | no | 36.28% |

## Best Config Metrics

| task | family | config | early loss AUC | final loss | final acc | beta2 | state bytes | nonfinite | wall sec/config |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| sklearn_digits | adamw | adamw_constant_lr0.03_wd0_b10.9_b20.99 | 2.141585 | 1.793136 | 0.3438 | 0.99 | 71760 | 0 | 0.00 |
| sklearn_digits | adoptw_clipped | adoptw_clipped_constant_lr0.03_wd0_b10.9_b20.99 | 2.303639 | 2.276078 | 0.1328 | 0.99 | 71760 | 0 | 0.00 |
| sklearn_digits | adoptw_unclipped | adoptw_unclipped_constant_lr0.003_wd0.01_b10.9_b20.99 | 2.632112 | 4.229392 | 0.1016 | 0.99 | 71760 | 0 | 0.00 |
| sklearn_digits | cautious_adamw | cautious_adamw_constant_lr0.003_wd0_b10.9_b20.99 | 2.284915 | 2.248938 | 0.1172 | 0.99 | 71760 | 0 | 0.00 |
| sklearn_digits | delayed_denom_guard | delayed_denom_guard_constant_lr0.003_wd0.01_b10.9_b20.99 | 18.056555 | 96.565659 | 0.0625 | 0.99 | 71760 | 0 | 0.00 |

## Seed Signs

Signs are ADOPTW clipped minus the reference. Lower final loss and early AUC use `-` as better for ADOPTW; higher accuracy uses `+` as better for ADOPTW.

| task | reference | loss signs | acc signs | early AUC signs |
|---|---|---:|---:|---:|
| sklearn_digits | adamw | + | - | + |
| sklearn_digits | cautious_adamw | + | + | + |
| sklearn_digits | adoptw_unclipped | - | + | - |

## Artifacts

- `seed_results`: `/workspace/research/cycle-adoptw-early-stability/artifacts/C54_adoptw_early_stability_repaired_smoke/seed_results.csv`
- `eval_curves`: `/workspace/research/cycle-adoptw-early-stability/artifacts/C54_adoptw_early_stability_repaired_smoke/eval_curves.csv`
- `aggregate`: `/workspace/research/cycle-adoptw-early-stability/artifacts/C54_adoptw_early_stability_repaired_smoke/aggregate.csv`
- `gate`: `/workspace/research/cycle-adoptw-early-stability/artifacts/C54_adoptw_early_stability_repaired_smoke/gate.csv`
- `seed_pairs`: `/workspace/research/cycle-adoptw-early-stability/artifacts/C54_adoptw_early_stability_repaired_smoke/seed_pairs.csv`
- `normalized_csv`: `/workspace/research/cycle-adoptw-early-stability/artifacts/C54_adoptw_early_stability_repaired_smoke/normalized_aggregate.csv`
- `normalized_seed_csv`: `/workspace/research/cycle-adoptw-early-stability/artifacts/C54_adoptw_early_stability_repaired_smoke/normalized_seed_sidecar.csv`
- `summary`: `/workspace/research/cycle-adoptw-early-stability/artifacts/C54_adoptw_early_stability_repaired_smoke/summary.json`
- `events`: `/workspace/research/cycle-adoptw-early-stability/artifacts/C54_adoptw_early_stability_repaired_smoke/events.jsonl`
- `methodology_gate_dir`: `/workspace/research/cycle-adoptw-early-stability/artifacts/C54_adoptw_early_stability_repaired_smoke/methodology_gate`
- `report`: `/workspace/reports/C54_adoptw_early_stability.md`

## Negative And Null Findings

- No task passed the full ADOPTW clipped plus unclipped plus exact C-AdamW control gate.
- Any task that beats tuned AdamW but fails the unclipped or C-AdamW control is treated as a local null for the stated hypothesis.

## Limitations

- Fast-lane cached-task MLP probe only; not a broad benchmark.
- The delayed-denominator guard is a local proxy control and is not source-faithful ADOPT.
- Persistent optimizer state is counted exactly for local tensors; transient bytes are an upper-bound accounting field, not a profiler trace.
- Single-process behavior does not validate fused, mixed-precision, or distributed optimizer behavior.
- Three seeds can detect gross sign instability but do not establish a final optimizer ranking.
