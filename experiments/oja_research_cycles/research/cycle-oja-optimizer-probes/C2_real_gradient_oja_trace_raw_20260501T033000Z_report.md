# C2 Real-Gradient Oja Trace Diagnostic: `C2_real_gradient_oja_trace_raw_20260501T033000Z`

## Summary
This fast-lane diagnostic trained a tiny MLP only to generate real MNIST gradient traces. Adam/SGD are not compared as optimizers here; the trace optimizer is only the gradient source.

Decision: **stop/revise**. Oja/SVD skip-use agreement 0.55 < 0.80

## Method
- Run ID: `C2_real_gradient_oja_trace_raw_20260501T033000Z`
- Script: `/workspace/research/cycle-oja-optimizer-probes/oja_real_gradient_trace_diagnostic.py`
- Dataset: `/data/vision/mnist` train split, read from `/data`
- Model: tiny MLP, `784 -> 64 -> 10`
- Trace optimizer: `adam`, lr `0.001`; used only to generate gradients
- Device: `cpu`; CPU-only: `True`; peak VRAM: `n/a` GB
- Steps completed: `200` / `200`; batch size `64`
- Selected tensors: `fc1.weight, fc2.weight`
- Oja rank: `8`; Oja beta `0.95`; Oja lr `0.2`
- Oja basis update scale: `none` (`none` is raw covariance Oja; `energy` normalizes the outer-product update by current gradient energy)
- SVD snapshots: rolling window `32`, period `20`, snapshots `20`
- Low-rank label: `use_low_rank` when current or window captured energy >= `0.8`; otherwise `skip_low_rank`
- JSONL log: `/workspace/logs/C2_C2_real_gradient_oja_trace_raw_20260501T033000Z.jsonl`
- Metrics artifact: `/workspace/research/cycle-oja-optimizer-probes/C2_real_gradient_oja_trace_raw_20260501T033000Z_metrics.json`
- Metrics artifact includes full per-step Oja residual fraction and current-gradient captured-energy arrays for each selected tensor.

## Metrics Summary
| Tensor | Mean Oja residual | P90 Oja residual | Mean captured energy | Snapshots | Oja/SVD label agreement | False low-rank positives | Mean projector overlap | Mean captured-energy diff | Oja wall (s) | SVD wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fc1.weight | 0.9808 | 0.9989 | 0.01924 | 10 | 1 | 0 (0) | 0.04424 | 0.5078 | 0.1489 | 0.1777 |
| fc2.weight | 0.6172 | 0.9639 | 0.3828 | 10 | 0.1 | 0 (0) | 0.4556 | 0.3623 | 0.02228 | 0.007518 |

## Spectrum And Rank Snapshot
| Tensor | Final Oja eigenvalue estimates | Final coefficient-covariance spectrum | Mean Oja useful rank | Mean SVD useful rank |
| --- | --- | --- | ---: | ---: |
| fc1.weight | `[0.0272, 0.000672, 0.00139, 0.000789, 0.000309, 0.0002, 0.00126, 0.00185]` | `[0.0651, 0.00284, 0.000553, 0.000127, 9.77e-05, 5.16e-05, 2.11e-05, 1.02e-05]` | 9 | 16.3 |
| fc2.weight | `[0.186, 0.148, 0.212, 0.0262, 0.0856, 0.13, 0.0289, 0.0149]` | `[0.346, 0.252, 0.118, 0.0992, 0.0792, 0.0422, 0.0121, 0.00549]` | 9 | 6.6 |

## Overall Gate
- Oja/SVD skip-use agreement: `0.55` (gate >= `0.80`)
- False low-rank positives: `0` / `20`; rate `0`
- Total Oja update wall time: `0.1712` sec
- Total SVD snapshot wall time: `0.1852` sec
- SVD/Oja diagnostic time ratio: `1.082`
- Nonfinite: `False`; OOM: `False`

## Interpretation
The SVD comparator is a rolling-window diagnostic, not a competing optimizer. Its cost is paid only at sampled windows, so the cost comparison here is diagnostic overhead rather than a full optimizer wall-clock claim.

## Next Gate Recommendation
**stop/revise**: Oja/SVD skip-use agreement 0.55 < 0.80
