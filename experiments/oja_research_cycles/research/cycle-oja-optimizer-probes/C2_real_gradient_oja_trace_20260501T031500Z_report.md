# C2 Real-Gradient Oja Trace Diagnostic: `C2_real_gradient_oja_trace_20260501T031500Z`

## Summary
This fast-lane diagnostic trained a tiny MLP only to generate real MNIST gradient traces. Adam/SGD are not compared as optimizers here; the trace optimizer is only the gradient source.

Decision: **stop/revise**. Oja/SVD skip-use agreement 0.5 < 0.80

## Method
- Run ID: `C2_real_gradient_oja_trace_20260501T031500Z`
- Script: `/workspace/research/cycle-oja-optimizer-probes/oja_real_gradient_trace_diagnostic.py`
- Dataset: `/data/vision/mnist` train split, read from `/data`
- Model: tiny MLP, `784 -> 64 -> 10`
- Trace optimizer: `adam`, lr `0.001`; used only to generate gradients
- Device: `cpu`; CPU-only: `True`; peak VRAM: `n/a` GB
- Steps completed: `200` / `200`; batch size `64`
- Selected tensors: `fc1.weight, fc2.weight`
- Oja rank: `8`; Oja beta `0.95`; scaled Oja lr `0.2`
- SVD snapshots: rolling window `32`, period `20`, snapshots `20`
- Low-rank label: `use_low_rank` when current or window captured energy >= `0.8`; otherwise `skip_low_rank`
- JSONL log: `/workspace/logs/C2_C2_real_gradient_oja_trace_20260501T031500Z.jsonl`
- Metrics artifact: `/workspace/research/cycle-oja-optimizer-probes/C2_real_gradient_oja_trace_20260501T031500Z_metrics.json`
- Metrics artifact includes full per-step Oja residual fraction and current-gradient captured-energy arrays for each selected tensor.

## Metrics Summary
| Tensor | Mean Oja residual | P90 Oja residual | Mean captured energy | Snapshots | Oja/SVD label agreement | False low-rank positives | Mean projector overlap | Mean captured-energy diff | Oja wall (s) | SVD wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fc1.weight | 0.9988 | 0.9998 | 0.001229 | 10 | 1 | 0 (0) | 0.002813 | 0.5217 | 0.2022 | 0.2505 |
| fc2.weight | 0.7353 | 0.9731 | 0.2647 | 10 | 0 | 0 (0) | 0.3181 | 0.5222 | 0.03548 | 0.009261 |

## Spectrum And Rank Snapshot
| Tensor | Final Oja eigenvalue estimates | Final coefficient-covariance spectrum | Mean Oja useful rank | Mean SVD useful rank |
| --- | --- | --- | ---: | ---: |
| fc1.weight | `[0.00189, 5.15e-05, 0.000499, 6.51e-05, 4.67e-05, 0.00014, 0.000285, 0.000526]` | `[0.00682, 0.000552, 8.4e-05, 6.54e-05, 4.45e-05, 3.52e-05, 1.26e-05, 8.39e-06]` | 9 | 16.3 |
| fc2.weight | `[0.166, 0.113, 0.0696, 0.215, 0.0727, 0.0713, 0.0257, 0.00876]` | `[0.334, 0.246, 0.11, 0.0905, 0.0575, 0.0359, 0.00454, 0.00156]` | 9 | 6.6 |

## Overall Gate
- Oja/SVD skip-use agreement: `0.5` (gate >= `0.80`)
- False low-rank positives: `0` / `20`; rate `0`
- Total Oja update wall time: `0.2377` sec
- Total SVD snapshot wall time: `0.2597` sec
- SVD/Oja diagnostic time ratio: `1.093`
- Nonfinite: `False`; OOM: `False`

## Interpretation
The SVD comparator is a rolling-window diagnostic, not a competing optimizer. Its cost is paid only at sampled windows, so the cost comparison here is diagnostic overhead rather than a full optimizer wall-clock claim.

## Next Gate Recommendation
**stop/revise**: Oja/SVD skip-use agreement 0.5 < 0.80
