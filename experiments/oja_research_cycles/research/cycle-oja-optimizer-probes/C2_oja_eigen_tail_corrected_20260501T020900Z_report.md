# C2 Damped Oja Eigen-Tail Probe

## Summary
This CPU fast-lane probe tested damped low-rank Oja eigen-preconditioning with explicit scalar tail handling on two tiny quadratics: an ill-conditioned low-rank-plus-tail task and a covariance/curvature mismatch control. Recommendation: **stop/revise**. ill_conditioned_low_rank_tail: best Oja oja_eigen_tail_alpha_0p5 loss 0.0152918 is matched by low-rank oracle loss 0.00609804, periodic SVD loss 0.00163647, diagonal loss 0.00292494; ill_conditioned_low_rank_tail: best Oja loss 0.0152918 is >1.5x Adam 0.00808941; ill_conditioned_low_rank_tail: best Oja wall 1.68x Adam; covariance_curvature_mismatch: best Oja oja_eigen_tail_alpha_0p5 loss 0.71339 is matched by periodic SVD loss 0.0607575; covariance_curvature_mismatch: best Oja wall 1.78x Adam

## Method
- Run ID: `C2_oja_eigen_tail_corrected_20260501T020900Z`
- Script: `/workspace/research/cycle-oja-optimizer-probes/oja_eigen_tail_probe.py`
- Metrics artifact: `/workspace/research/cycle-oja-optimizer-probes/C2_oja_eigen_tail_corrected_20260501T020900Z_metrics.json`
- JSONL log: `/workspace/logs/C2_C2_oja_eigen_tail_corrected_20260501T020900Z.jsonl`
- Device and dtype: `cpu`, `float32`
- Problem size: dimension `64`, rank `4`, steps `420`, seeds `0,1,2,3,4`
- Candidate Oja variants: alpha `1/4`, `1/2`, `1` with `(lambda + 1.0)^(-alpha)` low-rank scaling and residual tail; plus alpha `1/2` no-tail.
- Baselines: SGD, Adam, RMSProp, AdaGrad, diagonal curvature preconditioner, full curvature oracle, full gradient-second-moment oracle, low-rank curvature oracle with tail, periodic SVD low-rank eigen-tail.
- Total wall time: `7.624` seconds
- Peak resident memory from `resource.getrusage`: `532.5` MB

Command run:

```bash
uv run --with torch python /workspace/research/cycle-oja-optimizer-probes/oja_eigen_tail_probe.py --run-id C2_oja_eigen_tail_corrected_20260501T020900Z --write-report
```

## Results
| Task | Optimizer | Final loss mean | Final loss std | Hits | Median step | Wall/seed (s) | Wall/Adam | Nonfinite |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ill_conditioned_low_rank_tail | sgd | 0.00138044 | 0.000248 | 1/5 | 301 | 0.05787 | 1.43x | 0 |
| ill_conditioned_low_rank_tail | adam | 0.00808941 | 0.00125 | 0/5 | n/a | 0.04060 | 1.00x | 0 |
| ill_conditioned_low_rank_tail | rmsprop | 0.161926 | 0.0354 | 0/5 | n/a | 0.08268 | 2.04x | 0 |
| ill_conditioned_low_rank_tail | adagrad | 0.00726182 | 0.00126 | 0/5 | n/a | 0.08843 | 2.18x | 0 |
| ill_conditioned_low_rank_tail | diag_curvature | 0.00292494 | 0.000738 | 0/5 | n/a | 0.07195 | 1.77x | 0 |
| ill_conditioned_low_rank_tail | full_curvature_oracle | 0.0678313 | 0.0165 | 0/5 | n/a | 0.06658 | 1.64x | 0 |
| ill_conditioned_low_rank_tail | full_gradcov_oracle | 0.00210765 | 0.000346 | 0/5 | n/a | 0.06379 | 1.57x | 0 |
| ill_conditioned_low_rank_tail | low_rank_curvature_oracle_tail | 0.00609804 | 0.000915 | 0/5 | n/a | 0.06405 | 1.58x | 0 |
| ill_conditioned_low_rank_tail | periodic_svd_eigen_tail_alpha_0p5 | 0.00163647 | 0.000305 | 0/5 | n/a | 0.05641 | 1.39x | 0 |
| ill_conditioned_low_rank_tail | oja_eigen_tail_alpha_0p25 | 0.0695701 | 0.0395 | 0/5 | n/a | 0.07934 | 1.95x | 0 |
| ill_conditioned_low_rank_tail | oja_eigen_tail_alpha_0p5 | 0.0152918 | 0.0132 | 0/5 | n/a | 0.06815 | 1.68x | 0 |
| ill_conditioned_low_rank_tail | oja_eigen_tail_alpha_1 | 11.0911 | 12.9 | 0/5 | n/a | 0.06743 | 1.66x | 0 |
| ill_conditioned_low_rank_tail | oja_eigen_notail_alpha_0p5 | 0.014529 | 0.0046 | 0/5 | n/a | 0.06438 | 1.59x | 0 |
| covariance_curvature_mismatch | sgd | 2.56593 | 3.19 | 0/5 | n/a | 0.03299 | 0.88x | 0 |
| covariance_curvature_mismatch | adam | 0.742477 | 0.664 | 0/5 | n/a | 0.03770 | 1.00x | 0 |
| covariance_curvature_mismatch | rmsprop | 0.207922 | 0.183 | 0/5 | n/a | 0.03448 | 0.91x | 0 |
| covariance_curvature_mismatch | adagrad | 0.0850889 | 0.0517 | 0/5 | n/a | 0.03408 | 0.90x | 0 |
| covariance_curvature_mismatch | diag_curvature | 3.89041 | 5.21 | 1/5 | 202 | 0.03227 | 0.86x | 0 |
| covariance_curvature_mismatch | full_curvature_oracle | 88.5966 | 71.3 | 0/5 | n/a | 0.03220 | 0.85x | 0 |
| covariance_curvature_mismatch | full_gradcov_oracle | 0.207754 | 0.242 | 0/5 | n/a | 0.03523 | 0.93x | 0 |
| covariance_curvature_mismatch | low_rank_curvature_oracle_tail | 12.7909 | 18.9 | 0/5 | n/a | 0.05525 | 1.47x | 0 |
| covariance_curvature_mismatch | periodic_svd_eigen_tail_alpha_0p5 | 0.0607575 | 0.0372 | 1/5 | 380 | 0.06663 | 1.77x | 0 |
| covariance_curvature_mismatch | oja_eigen_tail_alpha_0p25 | 3.15255 | 3.98 | 0/5 | n/a | 0.06961 | 1.85x | 0 |
| covariance_curvature_mismatch | oja_eigen_tail_alpha_0p5 | 0.71339 | 0.803 | 1/5 | 285 | 0.06720 | 1.78x | 0 |
| covariance_curvature_mismatch | oja_eigen_tail_alpha_1 | 1.99995 | 1.6 | 0/5 | n/a | 0.06775 | 1.80x | 0 |
| covariance_curvature_mismatch | oja_eigen_notail_alpha_0p5 | 0.70625 | 0.797 | 0/5 | n/a | 0.06559 | 1.74x | 0 |

## Direction, Stability, And Alignment Diagnostics
| Task | Optimizer | Cos SGD | Cos Adam | Cos diag | Cos curvature oracle | Eig min/med/max | Scale min/med/max | Tail var/scale med | Orth err max | Align curv/cov final |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ill_conditioned_low_rank_tail | diag_curvature | 0.9753 | 0.3772 | 1.0000 | 0.9212 | n/a | n/a | n/a | n/a | n/a |
| ill_conditioned_low_rank_tail | full_curvature_oracle | 0.9413 | 0.3360 | 0.9279 | 1.0000 | n/a | n/a | n/a | n/a | n/a |
| ill_conditioned_low_rank_tail | full_gradcov_oracle | 0.5477 | 0.2374 | 0.5695 | 0.9568 | n/a | n/a | n/a | n/a | n/a |
| ill_conditioned_low_rank_tail | low_rank_curvature_oracle_tail | 0.9731 | 0.3268 | 0.9573 | 0.9819 | n/a | 0.105/0.188/0.333 | 0.321/0.87 | n/a | 1.000/1.000 |
| ill_conditioned_low_rank_tail | periodic_svd_eigen_tail_alpha_0p5 | 0.8686 | 0.3822 | 0.8628 | 0.9358 | 0/0.0236/3.05e+03 | 0.0181/0.988/1 | 0.00558/0.997 | n/a | 0.059/0.059 |
| ill_conditioned_low_rank_tail | oja_eigen_tail_alpha_0p25 | 0.9842 | 0.3989 | 0.9647 | 0.5091 | 0.00595/0.222/8.64e+03 | 0.104/0.951/0.999 | 0.0527/0.987 | 7.62e-07 | 0.398/0.398 |
| ill_conditioned_low_rank_tail | oja_eigen_tail_alpha_0p5 | 0.9439 | 0.3709 | 0.9321 | 0.7689 | 0.00543/0.268/3.54e+03 | 0.0168/0.888/0.997 | 0.0508/0.976 | 7.30e-07 | 0.480/0.480 |
| ill_conditioned_low_rank_tail | oja_eigen_tail_alpha_1 | 0.7943 | 0.6265 | 0.7737 | 0.8021 | 0.00947/0.212/1.25e+04 | 8.02e-05/0.825/0.991 | 0.0545/0.948 | 6.65e-07 | 0.325/0.325 |
| ill_conditioned_low_rank_tail | oja_eigen_notail_alpha_0p5 | 0.3313 | 0.1705 | 0.3267 | 0.2208 | 0.00538/0.147/3.54e+03 | 0.0168/0.934/0.997 | 0.0511/0 | 7.12e-07 | 0.310/0.310 |
| covariance_curvature_mismatch | diag_curvature | 0.9898 | 0.0788 | 1.0000 | 0.9948 | n/a | n/a | n/a | n/a | n/a |
| covariance_curvature_mismatch | full_curvature_oracle | 0.9872 | 0.0892 | 0.9966 | 1.0000 | n/a | n/a | n/a | n/a | n/a |
| covariance_curvature_mismatch | full_gradcov_oracle | 0.7342 | 0.2461 | 0.8087 | 0.8267 | n/a | n/a | n/a | n/a | n/a |
| covariance_curvature_mismatch | low_rank_curvature_oracle_tail | 0.9977 | 0.0757 | 0.9997 | 0.9940 | n/a | 0.111/0.255/0.707 | 0.341/0.863 | n/a | 1.000/0.750 |
| covariance_curvature_mismatch | periodic_svd_eigen_tail_alpha_0p5 | 0.7473 | 0.2322 | 0.7752 | 0.8002 | 0/7.74/2.75e+03 | 0.0191/0.338/1 | 0.00229/0.999 | n/a | 0.280/0.518 |
| covariance_curvature_mismatch | oja_eigen_tail_alpha_0p25 | 0.9864 | 0.0908 | 0.9892 | 0.9862 | 0.00857/6.4/2.79e+03 | 0.138/0.606/0.998 | 0.0545/0.987 | 1.24e-06 | 0.329/0.573 |
| covariance_curvature_mismatch | oja_eigen_tail_alpha_0p5 | 0.9296 | 0.1394 | 0.9299 | 0.9275 | 0.00878/19.2/2.6e+03 | 0.0196/0.223/0.996 | 0.0831/0.961 | 9.16e-07 | 0.425/0.650 |
| covariance_curvature_mismatch | oja_eigen_tail_alpha_1 | 0.6916 | 0.2416 | 0.6392 | 0.5225 | 0.0126/55.3/5.47e+03 | 0.000183/0.0178/0.988 | 0.516/0.66 | 1.30e-06 | 0.507/0.645 |
| covariance_curvature_mismatch | oja_eigen_notail_alpha_0p5 | 0.9606 | 0.0821 | 0.9582 | 0.9528 | 0.00881/19.2/2.6e+03 | 0.0196/0.223/0.996 | 0.0852/0 | 9.53e-07 | 0.423/0.635 |

For the mismatch task, `Align curv/cov final` reports final subspace overlap with the population curvature top-`k` eigenspace and the deliberately dominant observed-gradient second-moment directions. The mismatch control is constructed so noise axis `1` dominates observed gradients while curvature axis `0` is the leading population preconditioning direction.

## Negative And Null Findings
- The decision rule did not require promotion unless Oja eigen-tail produced a distinct stable loss improvement and stayed within `1.5x` Adam wall time. The measured wall ratios remain part of the gate, even on this tiny CPU implementation.
- Matching by low-rank oracle, periodic SVD, or diagonal baselines counts against the continuous-Oja claim because it suggests the benefit is not unique to online Oja memory.
- The covariance/curvature mismatch task is intentionally adversarial for covariance preconditioning: alignment with observed covariance can be the wrong basis for curvature reduction.

## Analysis
- Oja eigen-tail uses the post-update Oja subspace on each step, corrected EMA eigenvalues, and an EMA scalar residual variance for the tail. The no-tail variant isolates whether the explicit residual term is carrying the useful update.
- The full curvature oracle is an optimistic population-Hessian preconditioner. The full gradient-second-moment oracle is an optimistic covariance preconditioner and can point at the wrong basis in the mismatch task.
- Periodic SVD is charged for dense refreshes and serves as a cheap GaLore-like low-rank maintenance control, not an optimized implementation claim.

## Limitations
- This is a toy CPU quadratic probe, not neural training.
- Learning rates are hand-set for a bounded fast-lane check rather than equally swept.
- Gradient noise is synthetic and stationary; warmup, phase transitions, layerwise tensors, mixed precision, and distributed behavior are untested.
- Wall time is Python/PyTorch CPU timing at dimension `64`; it is useful for relative constant-factor warning signs, not final systems benchmarking.

## Next Gate Recommendation
**Stop/revise**. ill_conditioned_low_rank_tail: best Oja oja_eigen_tail_alpha_0p5 loss 0.0152918 is matched by low-rank oracle loss 0.00609804, periodic SVD loss 0.00163647, diagonal loss 0.00292494; ill_conditioned_low_rank_tail: best Oja loss 0.0152918 is >1.5x Adam 0.00808941; ill_conditioned_low_rank_tail: best Oja wall 1.68x Adam; covariance_curvature_mismatch: best Oja oja_eigen_tail_alpha_0p5 loss 0.71339 is matched by periodic SVD loss 0.0607575; covariance_curvature_mismatch: best Oja wall 1.78x Adam
