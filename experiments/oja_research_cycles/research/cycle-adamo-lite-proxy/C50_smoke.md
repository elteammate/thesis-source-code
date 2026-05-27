# C50 AdamO-Lite Proxy Probe

## Summary

Decision: **stop_archive_proxy_equivalence_or_underperformance**. This is a proxy/control test, not a faithful AdamO reproduction. Geometry checks passed before training. The C50 gate requires `adamo_lite_no_curvature` to beat tuned AdamW by >=3% early eval-loss AUC on at least 2/3 evaluated cells, with <=1% final-loss harm, >=-0.5pp final-accuracy harm, zero nonfinite values, no same/lower-byte dominance by AdamP/radial controls, and separation from those guards.

## Method

- Run ID: `C50_adamo_lite_proxy_smoke_20260501T000001Z`
- Geometry command: `uv run python /workspace/research/cycle-adamo-lite-proxy/geometry_tests.py`
- Training command: `uv run python /workspace/research/cycle-adamo-lite-proxy/adamo_lite_proxy_probe.py --smoke --device cuda --run-id C50_adamo_lite_proxy_smoke_20260501T000001Z --output-dir /workspace/research/cycle-adamo-lite-proxy/artifacts/C50_adamo_lite_proxy_smoke_20260501T000001Z --report-path /workspace/research/cycle-adamo-lite-proxy/C50_smoke.md`
- Device: `cuda`; torch threads: `2`
- Runtime: 2.01 sec
- Tasks: mnist; seeds: 0
- Budget: 512 train examples/config, batch 64, eval every 128 examples.
- Variants: tuned AdamW, exact C-AdamW, AdamP-style tangential projection guard, `radial_norm_ablation`, and `adamo_lite_no_curvature`.
- Models use matched initialization and batch order per task/seed.
- Proxy semantics follow C48: tensor-block flattening, low-norm/ineligible Adam-like fallback, tangential Adam state, scalar per-block radial controller, no curvature-adaptive radial LR.

## Tuning Budget

| family | configs |
|---|---:|
| adamo_lite_no_curvature | 1 |
| adamp_guard | 1 |
| adamw | 1 |
| cautious_adamw | 1 |
| radial_norm_ablation | 1 |

## C50 Gate

| task | adamo config | early gap vs AdamW | loss gap | acc gap pp | state ok | guard edge fracs | dominated by | task pass |
|---|---|---:|---:|---:|---:|---|---|---:|
| mnist | adamo_lite_no_curvature_lr0.001_wd0_schedconstant_rlrr1_br0.9 | -0.02% | -0.05% | 1.465 | no | -0.000189411;-0.000151799 |  | no |

Pass count: `0`; early-win count: `0`; guard-separation count: `1`.

## Best Config Metrics

| task | family | config | early AUC | final loss | final acc | cos to AdamW | radial frac | norm osc | fallback frac | state bytes | transient upper | nonfinite | wall sec |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mnist | adamo_lite_no_curvature | adamo_lite_no_curvature_lr0.001_wd0_schedconstant_rlrr1_br0.9 | 2.293933 | 2.285753 | 0.1748 | 0.7441 | 0.0003 | 0.000006 | 0.0089 | 30556 | 122188 | 0 | 0.07 |
| mnist | adamp_guard | adamp_guard_lr0.001_wd0_schedconstant | 2.294368 | 2.287092 | 0.1562 | 0.9970 | 0.0000 | 0.000022 | 0.0089 | 30544 | 91632 | 0 | 0.04 |
| mnist | adamw | adamw_lr0.001_wd0_schedconstant | 2.294282 | 2.286824 | 0.1602 | 1.0000 | 0.1219 | 0.000480 | 0.0089 | 30544 | 45816 | 0 | 0.32 |
| mnist | cautious_adamw | cautious_adamw_lr0.001_wd0_schedconstant | 2.291568 | 2.280136 | 0.2979 | 0.9538 | 0.1301 | 0.000877 | 0.0089 | 30544 | 61088 | 0 | 0.05 |
| mnist | radial_norm_ablation | radial_norm_ablation_lr0.001_wd0_schedconstant_rlrr1_br0.9 | 2.294282 | 2.286824 | 0.1602 | 1.0000 | 0.1219 | 0.000480 | 0.0089 | 30556 | 61100 | 0 | 0.05 |

## Paired Seed Signs Vs Tuned AdamW

Signs use `-` as better for final loss and early AUC, `+` as better for accuracy.

| task | family | optimizer | loss signs | acc signs | early AUC signs |
|---|---|---|---:|---:|---:|
| mnist | adamo_lite_no_curvature | adamo_lite_no_curvature | - | + | - |
| mnist | adamp_guard | adamp_guard | + | - | + |
| mnist | cautious_adamw | cautious_adamw | - | + | - |
| mnist | radial_norm_ablation | radial_norm_ablation | 0 | 0 | 0 |

## Artifacts

- `seed_results`: `/workspace/research/cycle-adamo-lite-proxy/artifacts/C50_adamo_lite_proxy_smoke_20260501T000001Z/seed_results.csv`
- `eval_curves`: `/workspace/research/cycle-adamo-lite-proxy/artifacts/C50_adamo_lite_proxy_smoke_20260501T000001Z/eval_curves.csv`
- `aggregate`: `/workspace/research/cycle-adamo-lite-proxy/artifacts/C50_adamo_lite_proxy_smoke_20260501T000001Z/aggregate.csv`
- `gate`: `/workspace/research/cycle-adamo-lite-proxy/artifacts/C50_adamo_lite_proxy_smoke_20260501T000001Z/gate.csv`
- `seed_pairs`: `/workspace/research/cycle-adamo-lite-proxy/artifacts/C50_adamo_lite_proxy_smoke_20260501T000001Z/seed_pairs.csv`
- `normalized_methodology`: `/workspace/research/cycle-adamo-lite-proxy/artifacts/C50_adamo_lite_proxy_smoke_20260501T000001Z/normalized_methodology.csv`
- `summary`: `/workspace/research/cycle-adamo-lite-proxy/artifacts/C50_adamo_lite_proxy_smoke_20260501T000001Z/summary.json`
- `events`: `/workspace/research/cycle-adamo-lite-proxy/artifacts/C50_adamo_lite_proxy_smoke_20260501T000001Z/events.jsonl`
- `report`: `/workspace/research/cycle-adamo-lite-proxy/C50_smoke.md`

## Methodology Gate

C42 methodology gate output is added after running the external methodology CLI.

## Limitations

- This is a local proxy/control probe; it omits AdamO curvature-adaptive radial LR and architecture-aware rules.
- Persistent state bytes count optimizer state only; shadow AdamW state used for geometry logging is instrumentation and is not counted as optimizer state.
- Transient memory is a conservative per-step upper-bound accounting field, not a fused-kernel profiler result.
- The run uses small cached MNIST/Fashion cells and should not be read as a long-horizon CIFAR or language-model reproduction.
