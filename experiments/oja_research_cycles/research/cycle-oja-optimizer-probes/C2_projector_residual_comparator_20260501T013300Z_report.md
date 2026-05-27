# C2 Projector-Residual Comparator

## Summary
This CPU comparator tests whether `oja_projected_sgd_tail` adds value beyond cheaper explicit projector plus residual-SGD baselines on the same synthetic quadratic defaults. All projector-residual variants use the inherited Oja-tail scales: low-rank LR `0.012`, tail LR `0.003`, rank `4`, steps `800`, seeds `0,1,2,3,4`.

Recommendation: **stop/reposition**. explicit projector+residual baselines match Oja within 10% loss at lower wall time: oracle_topk_projector_sgd_tail loss=2.37208e-05, wall=0.33x Oja

## Method
- Run ID: `C2_projector_residual_comparator_20260501T013300Z`
- Script: `/workspace/research/cycle-oja-optimizer-probes/oja_projector_residual_comparator.py`
- Metrics artifact: `/workspace/research/cycle-oja-optimizer-probes/C2_projector_residual_comparator_20260501T013300Z_metrics.json`
- JSONL log: `/workspace/logs/C2_C2_projector_residual_comparator_20260501T013300Z.jsonl`
- Device and dtype: `cpu`, `float32`
- Problem: vector dimension `64`, Oja rank `4`, signal rank `4`, batch size `128`
- Periodic SVD projector: recent-gradient window `64`, recompute period `50`
- Rolling SVD projector: recent-gradient window `16`, recompute every step after the window has rank support
- Total wall time: `9.115` seconds
- Peak resident memory from `resource.getrusage`: `662.6` MB

Command run:

```bash
uv run --with torch python /workspace/research/cycle-oja-optimizer-probes/oja_projector_residual_comparator.py --run-id C2_projector_residual_comparator_20260501T013300Z --write-report
```

For each explicit projector baseline, update cosine is measured against a shadow `oja_projected_sgd_tail` update on the same gradient stream and parameter trajectory. Shadow Oja time is diagnostic-only and is subtracted from the reported optimizer wall time, while SVD refresh time remains charged to SVD baselines. Residual energy is `||g - P g||^2 / ||g||^2` for the projector used by that optimizer on that step. Adam and SGD are included as trajectory references and have no projector residual metric.

## Metrics
| Optimizer | Final loss mean | Final loss std | Threshold hits | Median step | Wall/seed (s) | Wall/Adam | Wall/Oja-tail | Cos to Oja-tail | Residual energy | SVD refreshes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| adam | 0.000147843 | 4.56e-05 | 5/5 | 208 | 0.0313 | 1.00x | 0.11x | n/a | n/a | 0.0 |
| sgd | 1.96589e-05 | 9.69e-06 | 5/5 | 41 | 0.0196 | 0.63x | 0.07x | n/a | n/a | 0.0 |
| oja_projected_sgd_tail | 0.000102076 | 1.92e-05 | 5/5 | 109 | 0.2967 | 9.48x | 1.00x | 1.0000 | 0.6413 | 0.0 |
| frozen_random_projector_sgd_tail | 0.000446407 | 0.000186 | 5/5 | 592 | 0.0962 | 3.07x | 0.32x | 0.7020 | 0.8711 | 0.0 |
| oracle_topk_projector_sgd_tail | 2.37208e-05 | 2.99e-06 | 5/5 | 35 | 0.0966 | 3.09x | 0.33x | 0.8543 | 0.1689 | 0.0 |
| periodic_svd_projector_sgd_tail | 0.000478864 | 0.000167 | 5/5 | 612 | 0.1142 | 3.65x | 0.38x | 0.8662 | 0.2561 | 17.0 |
| rolling_svd_projector_sgd_tail | 0.000153682 | 5.43e-05 | 5/5 | 411 | 0.4509 | 14.41x | 1.52x | 0.8395 | 0.1426 | 797.0 |

## Interpretation
- The decision rule is applied directly against `oja_projected_sgd_tail`: if an explicit projector+residual baseline is within `10%` of Oja final loss at lower wall time, C2 should stop or reposition rather than promote continuous Oja as adding value on this gate.
- The oracle projector is an optimistic explicit baseline using the known top problem basis. The frozen random projector tests whether the residual tail is doing most of the useful work without adaptation. Periodic and rolling SVD projectors test cheaper recompute schedules closer to GaLore-style projector maintenance.
- Same-trajectory cosine near `1.0` means the explicit baseline is making nearly the same local step as Oja-tail on its own path. Residual energy shows how much gradient energy is handled by the tail rather than the low-rank projector.

## Cost Path To <=1.5x Adam
- QR frequency: per-step QR is the largest obvious constant in this toy implementation. Running QR every `m` steps or only when `V^T V` drifts would cut cost, but the method becomes partly stale between corrections and the continuous-Oja claim weakens as `m` grows.
- Rank: wall cost scales with `O(dk)` matvecs plus `O(dk^2)`/QR terms. Keeping rank very small per tensor or layer is the simplest route to `<=1.5x`, but low rank is also the failure mode that required a residual SGD tail here.
- Fused matvecs: `V^T g`, `V coeff`, and residual construction should be fused or implemented with grouped foreach/block kernels. This preserves the update mathematically, but only removes Python/kernel-launch overhead; it does not solve QR cost.
- Per-layer grouping: grouping small tensors into blocks can amortize launches and QR calls. It changes the covariance object being tracked, so it needs a separate validity check against true per-layer Oja behavior.
- No-QR approximations: column normalization, occasional Gram correction, or GHA/Sanger-style triangular competition can reduce orthonormalization cost. These may preserve an approximate online subspace, but drift and vector collapse directly affect projector quality and must be measured with `||V^T V - I||` and loss.
- Reset-only updates: updating Oja only during warmup, phase changes, or fixed reset windows would be much cheaper and close to periodic projector baselines. It likely no longer supports the distinguishing claim of continuous online Oja replacing optimizer memory unless adaptation metrics show resets are enough.

## Limitations
- This is still a CPU toy quadratic, not neural training.
- The problem is stationary, so this run cannot show a nonstationary adaptation advantage for continuous Oja.
- Learning rates were inherited rather than independently swept for each baseline.
- SVD baselines are simple dense PyTorch implementations for timing comparability at this tiny dimension, not optimized GaLore kernels.

## Next Gate Recommendation
**Stop/reposition**. explicit projector+residual baselines match Oja within 10% loss at lower wall time: oracle_topk_projector_sgd_tail loss=2.37208e-05, wall=0.33x Oja
