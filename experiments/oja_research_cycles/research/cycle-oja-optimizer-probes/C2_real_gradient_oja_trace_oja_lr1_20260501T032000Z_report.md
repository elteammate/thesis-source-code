# C2 Real-Gradient Oja Trace Diagnostic: `C2_real_gradient_oja_trace_oja_lr1_20260501T032000Z`

## Summary
This fast-lane diagnostic trained a tiny MLP only to generate real MNIST gradient traces. Adam/SGD are not compared as optimizers here; the trace optimizer is only the gradient source.

Decision: **stop/revise**. Oja/SVD skip-use agreement 0.75 < 0.80

## Method
- Run ID: `C2_real_gradient_oja_trace_oja_lr1_20260501T032000Z`
- Script: `/workspace/research/cycle-oja-optimizer-probes/oja_real_gradient_trace_diagnostic.py`
- Dataset: `/data/vision/mnist` train split, read from `/data`
- Model: tiny MLP, `784 -> 64 -> 10`
- Trace optimizer: `adam`, lr `0.001`; used only to generate gradients
- Device: `cpu`; CPU-only: `True`; peak VRAM: `n/a` GB
- Steps completed: `200` / `200`; batch size `64`
- Selected tensors: `fc1.weight, fc2.weight`
- Oja rank: `8`; Oja beta `0.95`; scaled Oja lr `1.0`
- SVD snapshots: rolling window `32`, period `20`, snapshots `20`
- Low-rank label: `use_low_rank` when current or window captured energy >= `0.8`; otherwise `skip_low_rank`
- JSONL log: `/workspace/logs/C2_C2_real_gradient_oja_trace_oja_lr1_20260501T032000Z.jsonl`
- Metrics artifact: `/workspace/research/cycle-oja-optimizer-probes/C2_real_gradient_oja_trace_oja_lr1_20260501T032000Z_metrics.json`
- Metrics artifact includes full per-step Oja residual fraction and current-gradient captured-energy arrays for each selected tensor.

## Metrics Summary
| Tensor | Mean Oja residual | P90 Oja residual | Mean captured energy | Snapshots | Oja/SVD label agreement | False low-rank positives | Mean projector overlap | Mean captured-energy diff | Oja wall (s) | SVD wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fc1.weight | 0.8829 | 0.9908 | 0.1171 | 10 | 1 | 0 (0) | 0.3196 | 0.3331 | 0.1618 | 0.2105 |
| fc2.weight | 0.4683 | 0.8101 | 0.5317 | 10 | 0.5 | 0 (0) | 0.6977 | 0.1725 | 0.02558 | 0.008633 |

## Spectrum And Rank Snapshot
| Tensor | Final Oja eigenvalue estimates | Final coefficient-covariance spectrum | Mean Oja useful rank | Mean SVD useful rank |
| --- | --- | --- | ---: | ---: |
| fc1.weight | `[0.0371, 0.0602, 0.0266, 0.0184, 0.0101, 0.00722, 0.00483, 0.00756]` | `[0.119, 0.0888, 0.0372, 0.0286, 0.0245, 0.0149, 0.00639, 0.000379]` | 9 | 16.3 |
| fc2.weight | `[0.158, 0.0709, 0.258, 0.106, 0.0993, 0.073, 0.105, 0.0782]` | `[0.337, 0.251, 0.129, 0.12, 0.0876, 0.0726, 0.0518, 0.0436]` | 9 | 6.6 |

## Overall Gate
- Oja/SVD skip-use agreement: `0.75` (gate >= `0.80`)
- False low-rank positives: `0` / `20`; rate `0`
- Total Oja update wall time: `0.1874` sec
- Total SVD snapshot wall time: `0.2191` sec
- SVD/Oja diagnostic time ratio: `1.169`
- Nonfinite: `False`; OOM: `False`

## Interpretation
The SVD comparator is a rolling-window diagnostic, not a competing optimizer. Its cost is paid only at sampled windows, so the cost comparison here is diagnostic overhead rather than a full optimizer wall-clock claim.

## Next Gate Recommendation
**stop/revise**: Oja/SVD skip-use agreement 0.75 < 0.80
