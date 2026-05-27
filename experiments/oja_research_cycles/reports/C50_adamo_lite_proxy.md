# C50 AdamO-Lite Proxy Probe

## Summary

Decision: **stop_archive_proxy_equivalence_or_underperformance**. This is a proxy/control test, not a faithful AdamO reproduction. Geometry checks passed before training. The C50 gate requires `adamo_lite_no_curvature` to beat tuned AdamW by >=3% early eval-loss AUC on at least 2/3 evaluated cells, with <=1% final-loss harm, >=-0.5pp final-accuracy harm, zero nonfinite values, no same/lower-byte dominance by AdamP/radial controls, and separation from those guards.

## Method

- Run ID: `C50_adamo_lite_proxy_20260501T000002Z_pilot`
- Geometry command: `uv run python /workspace/research/cycle-adamo-lite-proxy/geometry_tests.py`
- Training command: `uv run python /workspace/research/cycle-adamo-lite-proxy/adamo_lite_proxy_probe.py --tasks mnist,fashion_mnist --seeds 0,1,2 --example-budget 4096 --eval-every-examples 512 --batch-size 64 --image-train-size 4096 --image-eval-size 1024 --lrs 0.001,0.003 --weight-decays 0,0.01 --schedules constant --radial-lr-ratios 0.3,1.0 --device cuda --run-id C50_adamo_lite_proxy_20260501T000002Z_pilot --output-dir /workspace/research/cycle-adamo-lite-proxy/artifacts/C50_adamo_lite_proxy_20260501T000002Z_pilot --report-path /workspace/reports/C50_adamo_lite_proxy.md`
- Device: `cuda`; torch threads: `2`
- Runtime: 52.89 sec
- Tasks: mnist, fashion_mnist; seeds: 0, 1, 2
- Budget: 4096 train examples/config, batch 64, eval every 512 examples.
- Variants: tuned AdamW, exact C-AdamW, AdamP-style tangential projection guard, `radial_norm_ablation`, and `adamo_lite_no_curvature`.
- Models use matched initialization and batch order per task/seed.
- Proxy semantics follow C48: tensor-block flattening, low-norm/ineligible Adam-like fallback, tangential Adam state, scalar per-block radial controller, no curvature-adaptive radial LR.

## Tuning Budget

| family | configs |
|---|---:|
| adamo_lite_no_curvature | 8 |
| adamp_guard | 4 |
| adamw | 4 |
| cautious_adamw | 4 |
| radial_norm_ablation | 8 |

## C50 Gate

| task | adamo config | early gap vs AdamW | loss gap | acc gap pp | state ok | guard edge fracs | dominated by | task pass |
|---|---|---:|---:|---:|---:|---|---|---:|
| fashion_mnist | adamo_lite_no_curvature_lr0.003_wd0_schedconstant_rlrr1_br0.9 | 4.39% | 7.57% | -3.158 | no | -0.0401135;0.043859 | radial_norm_ablation | no |
| mnist | adamo_lite_no_curvature_lr0.003_wd0_schedconstant_rlrr1_br0.9 | 7.18% | 31.70% | -4.036 | no | -0.08459;0.0718026 | radial_norm_ablation | no |

Pass count: `0`; early-win count: `0`; guard-separation count: `1`.

## Best Config Metrics

| task | family | config | early AUC | final loss | final acc | cos to AdamW | radial frac | norm osc | fallback frac | state bytes | transient upper | nonfinite | wall sec |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fashion_mnist | adamo_lite_no_curvature | adamo_lite_no_curvature_lr0.003_wd0_schedconstant_rlrr1_br0.9 | 1.412201 | 0.935502 | 0.6576 | 0.5837 | 0.0109 | 0.002434 | 0.0089 | 30556 | 122188 | 0 | 0.19 |
| fashion_mnist | adamp_guard | adamp_guard_lr0.003_wd0_schedconstant | 1.471217 | 0.966893 | 0.6621 | 0.7631 | 0.0000 | 0.001021 | 0.0089 | 30544 | 91632 | 0 | 0.12 |
| fashion_mnist | adamw | adamw_lr0.003_wd0_schedconstant | 1.352866 | 0.869667 | 0.6891 | 1.0000 | 0.3897 | 0.037772 | 0.0089 | 30544 | 45816 | 0 | 0.17 |
| fashion_mnist | cautious_adamw | cautious_adamw_lr0.003_wd0_schedconstant | 1.249238 | 0.825571 | 0.7041 | 0.8973 | 0.3519 | 0.049696 | 0.0089 | 30544 | 61088 | 0 | 0.13 |
| fashion_mnist | radial_norm_ablation | radial_norm_ablation_lr0.003_wd0_schedconstant_rlrr0.3_br0.9 | 1.352866 | 0.869667 | 0.6891 | 1.0000 | 0.3897 | 0.037772 | 0.0089 | 30556 | 61100 | 0 | 0.14 |
| mnist | adamo_lite_no_curvature | adamo_lite_no_curvature_lr0.003_wd0_schedconstant_rlrr1_br0.9 | 1.527597 | 0.794454 | 0.7744 | 0.5385 | 0.0120 | 0.001136 | 0.0089 | 30556 | 122188 | 0 | 0.52 |
| mnist | adamp_guard | adamp_guard_lr0.003_wd0_schedconstant | 1.668758 | 0.984454 | 0.7533 | 0.7760 | 0.0000 | 0.000741 | 0.0089 | 30544 | 91632 | 0 | 0.31 |
| mnist | adamw | adamw_lr0.003_wd0_schedconstant | 1.425260 | 0.603247 | 0.8148 | 1.0000 | 0.4404 | 0.030876 | 0.0089 | 30544 | 45816 | 0 | 0.25 |
| mnist | cautious_adamw | cautious_adamw_lr0.003_wd0.01_schedconstant | 1.233320 | 0.541949 | 0.8353 | 0.8982 | 0.3910 | 0.042618 | 0.0089 | 30544 | 61088 | 0 | 0.25 |
| mnist | radial_norm_ablation | radial_norm_ablation_lr0.003_wd0_schedconstant_rlrr0.3_br0.9 | 1.425260 | 0.603247 | 0.8148 | 1.0000 | 0.4404 | 0.030876 | 0.0089 | 30556 | 61100 | 0 | 0.49 |

## Paired Seed Signs Vs Tuned AdamW

Signs use `-` as better for final loss and early AUC, `+` as better for accuracy.

| task | family | optimizer | loss signs | acc signs | early AUC signs |
|---|---|---|---:|---:|---:|
| fashion_mnist | adamo_lite_no_curvature | adamo_lite_no_curvature | +++ | --- | +++ |
| fashion_mnist | adamp_guard | adamp_guard | +++ | --- | +++ |
| fashion_mnist | cautious_adamw | cautious_adamw | --- | +++ | --- |
| fashion_mnist | radial_norm_ablation | radial_norm_ablation | 000 | 000 | 000 |
| mnist | adamo_lite_no_curvature | adamo_lite_no_curvature | +++ | --- | +++ |
| mnist | adamp_guard | adamp_guard | +++ | --- | +++ |
| mnist | cautious_adamw | cautious_adamw | --- | +++ | --- |
| mnist | radial_norm_ablation | radial_norm_ablation | 000 | 000 | 000 |

## Artifacts

- `seed_results`: `/workspace/research/cycle-adamo-lite-proxy/artifacts/C50_adamo_lite_proxy_20260501T000002Z_pilot/seed_results.csv`
- `eval_curves`: `/workspace/research/cycle-adamo-lite-proxy/artifacts/C50_adamo_lite_proxy_20260501T000002Z_pilot/eval_curves.csv`
- `aggregate`: `/workspace/research/cycle-adamo-lite-proxy/artifacts/C50_adamo_lite_proxy_20260501T000002Z_pilot/aggregate.csv`
- `gate`: `/workspace/research/cycle-adamo-lite-proxy/artifacts/C50_adamo_lite_proxy_20260501T000002Z_pilot/gate.csv`
- `seed_pairs`: `/workspace/research/cycle-adamo-lite-proxy/artifacts/C50_adamo_lite_proxy_20260501T000002Z_pilot/seed_pairs.csv`
- `normalized_methodology`: `/workspace/research/cycle-adamo-lite-proxy/artifacts/C50_adamo_lite_proxy_20260501T000002Z_pilot/normalized_methodology.csv`
- `summary`: `/workspace/research/cycle-adamo-lite-proxy/artifacts/C50_adamo_lite_proxy_20260501T000002Z_pilot/summary.json`
- `events`: `/workspace/research/cycle-adamo-lite-proxy/artifacts/C50_adamo_lite_proxy_20260501T000002Z_pilot/events.jsonl`
- `report`: `/workspace/reports/C50_adamo_lite_proxy.md`

## Methodology Gate

C42 methodology gate command:

```bash
uv run python /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py --normalized-csv /workspace/research/cycle-adamo-lite-proxy/artifacts/C50_adamo_lite_proxy_20260501T000002Z_pilot/normalized_methodology.csv --seed-csv /workspace/research/cycle-adamo-lite-proxy/artifacts/C50_adamo_lite_proxy_20260501T000002Z_pilot/seed_pairs.csv --source C50 --out-dir /workspace/research/cycle-adamo-lite-proxy/artifacts/C50_adamo_lite_proxy_20260501T000002Z_pilot/methodology_gate
```

Output path: `/workspace/research/cycle-adamo-lite-proxy/artifacts/C50_adamo_lite_proxy_20260501T000002Z_pilot/methodology_gate`

Decision: `draft`; caught flags: `5`; clear checks: `4`; not-available checks: `1`; normalized rows: `10`; seed rows: `32`.

Caught flags that matter for C50:

- `final loss+accuracy AND gate`: `adamo_lite_no_curvature` had final loss and accuracy harm on both image tasks.
- `same-or-lower-byte dominance`: `adamo_lite_no_curvature` was dominated by `radial_norm_ablation` in both tasks.
- `early-AUC harm`: `adamo_lite_no_curvature` was worse than tuned AdamW by `+4.39%` early AUC on Fashion-MNIST and `+7.18%` on MNIST.
- `proxy labels`: expected; AdamO-lite, AdamP guard, and radial ablation are local proxies/controls.
- `persistent/transient memory fields`: expected caveat; AdamO-lite persistent state was `30556` bytes and transient upper bound was `122188` bytes.

The methodology gate reinforces the C50 stop/archive decision; it does not reveal a positive that was missed by the C50 gate.

## Limitations

- This is a local proxy/control probe; it omits AdamO curvature-adaptive radial LR and architecture-aware rules.
- Persistent state bytes count optimizer state only; shadow AdamW state used for geometry logging is instrumentation and is not counted as optimizer state.
- Transient memory is a conservative per-step upper-bound accounting field, not a fused-kernel profiler result.
- The run uses small cached MNIST/Fashion cells and should not be read as a long-horizon CIFAR or language-model reproduction.
