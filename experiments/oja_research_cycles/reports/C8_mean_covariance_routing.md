# C8 Mean-Covariance Mismatch Routing

## Summary

Run `C8_mean_covariance_routing_20260501T031007Z` tested whether disagreement between EMA/mean-gradient directions and centered covariance top subspaces can route away from covariance-projected matrix-weight updates on deterministic sklearn digits.

Gate decision: **stop**.

## Changed Paths

- `/workspace/research/cycle-mean-covariance-routing/mean_covariance_routing_probe.py`
- `/workspace/reports/C8_mean_covariance_routing.md`

## Commands

```bash
uv run python -m py_compile /workspace/research/cycle-mean-covariance-routing/mean_covariance_routing_probe.py
uv run python /workspace/research/cycle-mean-covariance-routing/mean_covariance_routing_probe.py --output-dir /workspace/research/cycle-mean-covariance-routing/logs
```

## Artifacts

- Results JSON: `/workspace/research/cycle-mean-covariance-routing/logs/C8_mean_covariance_routing_20260501T031007Z/C8_mean_covariance_routing_20260501T031007Z_results.json`
- JSONL log: `/workspace/research/cycle-mean-covariance-routing/logs/C8_mean_covariance_routing_20260501T031007Z/C8_mean_covariance_routing_20260501T031007Z.jsonl`

## Setup

- Dataset: sklearn digits, deterministic split.
- Model: `64 -> 64 -> 32 -> 10` MLP.
- Matrix layers routed: `fc1.weight, fc2.weight, fc3.weight`.
- Window/rank: `20` recent gradients, centered SVD rank `4`.
- Comparator: Adam-like full update. Low-rank route projects matrix-weight update directions into the recent centered covariance subspace; biases remain full.
- Projection norm was rescaled per matrix layer to isolate direction quality from trivial step-size shrinkage.

## One-Step Holdout Metrics

| Metric | Value |
|---|---:|
| Events | 200 |
| Holdout events | 120 |
| Lowrank underperform rate | 0.7083 |
| Mismatch AUC | 0.3234 |
| Noise AUC | 0.5765 |
| Norm AUC | 0.4602 |
| Negative-norm AUC | 0.5398 |

| Policy | Mean One-Step Loss | Lowrank Rate | Improvement vs Best Fixed |
|---|---:|---:|---:|
| `always_full` | 0.183189 | 0.000 | +0.000% |
| `always_lowrank` | 0.185812 | 1.000 | -1.432% |
| `random_route` | 0.184182 | 0.542 | -0.543% |
| `mismatch_route` | 0.184168 | 0.300 | -0.535% |
| `noise_route` | 0.185366 | 0.958 | -1.188% |
| `norm_route` | 0.185549 | 0.983 | -1.289% |

## Replay Metrics

| Policy | Final Eval Loss | Final Acc | Lowrank Rate | Final Harm vs Best Fixed |
|---|---:|---:|---:|---:|
| `always_full` | 0.184388 | 0.9471 | 0.000 | +0.000% |
| `always_lowrank` | 1.658239 | 0.6351 | 1.000 | +799.319% |
| `random_route` | 0.407349 | 0.8830 | 0.537 | +120.919% |
| `mismatch_route` | 0.219428 | 0.9387 | 0.206 | +19.003% |
| `noise_route` | 0.248360 | 0.9248 | 0.388 | +34.694% |
| `norm_route` | 0.262605 | 0.9220 | 0.381 | +42.420% |

## Gate Assessment

- Decision: **stop**.
- One-step mismatch route improvement vs best fixed route: `-0.535%`.
- Mismatch route beats simple norm/noise baselines: `true`.
- Mismatch replay final harm vs best fixed: `19.003%`.
- Mismatch low-rank selection rate: `0.300`.
- Mostly one baseline: `false`.

The go threshold required at least `3%` one-step/early-loss gain versus the best fixed route or a clearly better AUC signal, beating simple norm/noise baselines, and no final replay harm.

## Limitations

- Single deterministic sklearn-digits split and tiny MLP only.
- The probe uses exact rolling SVD for measurement, not streaming Oja state.
- One-step labels are local heldout losses and do not prove optimizer-level convergence.
- Projection norm rescaling isolates direction quality; it does not measure raw low-rank step-size behavior.
- CPU-only; no GPU throughput, memory constant, or distributed behavior was validated.

## Recommended Next Step

Stop this C8 route unless McClintock wants a revise probe with a different warning target, such as using mismatch only to flag covariance updates for human diagnostics rather than as an automatic route.
