# C2 Direct-Leading-Vector Oja Probe

## Summary
This fast-lane companion probe tests direct-leading-vector optimizer rules after the projected/residual branch was stopped. Oja tracks the top eigenvector of the stochastic gradient outer product, then the direct rule updates only along that vector with `-sign(g^T v) * ||g|| * v`; the eigen-scaled variant uses `sqrt(lambda_hat)` as the magnitude.

Recommendation: **stop/pivot**. direct Oja does not win the mismatch task: loss 0.0735587 vs best simple baseline 0.0041888.

## Method
- Run ID: `C2_direct_vector_20260501T014030Z`
- Script: `/workspace/research/cycle-oja-optimizer-probes/oja_direct_vector_probe.py`
- Metrics artifact: `/workspace/research/cycle-oja-optimizer-probes/C2_direct_vector_20260501T014030Z_metrics.json`
- JSONL log: `/workspace/logs/C2_C2_direct_vector_20260501T014030Z.jsonl`
- Device and dtype: `cpu`, `float32`
- Shape: vector dimension `16`, Oja rank `1`, steps `240`, seeds `0,1,2,3,4`
- Stop budget: `600.0` seconds; stop on nonfinite loss or theta
- Total wall time: `1.495` seconds
- Peak resident memory from `resource.getrusage`: `523.8` MB

Command run:

```bash
uv run --with torch python /workspace/research/cycle-oja-optimizer-probes/oja_direct_vector_probe.py --run-id C2_direct_vector_20260501T014030Z --write-report
```

## Synthetic Tasks
- `mismatch_cov_top_orthogonal`: mean descent direction starts on axis 0, while the dominant gradient-covariance/noise axis is axis 1. This checks whether direct covariance-leading updates hurt when covariance top is not the mean descent direction.
- `collinear_cov_top_aligned`: mean descent and dominant covariance/noise direction both use axis 0. This is the favorable control for direct leading-vector updates.

## Metrics
| Task | Optimizer | Final loss mean | Final loss std | Threshold hits | Median step | Wall/seed (s) | Wall/Adam | Nonfinite |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| mismatch_cov_top_orthogonal | sgd | 0.0500837 | 0.0364 | 5/5 | 77 | 0.01876 | 0.93x | 0 |
| mismatch_cov_top_orthogonal | adam | 0.0110433 | 0.0095 | 0/5 | n/a | 0.02017 | 1.00x | 0 |
| mismatch_cov_top_orthogonal | normalized_momentum | 0.143617 | 0.1 | 1/5 | 174 | 0.01543 | 0.76x | 0 |
| mismatch_cov_top_orthogonal | direct_random | 0.505518 | 0.0461 | 0/5 | n/a | 0.01223 | 0.61x | 0 |
| mismatch_cov_top_orthogonal | sign_grad | 0.0041888 | 0.00206 | 2/5 | 176 | 0.01122 | 0.56x | 0 |
| mismatch_cov_top_orthogonal | normalized_grad | 0.0259935 | 0.0266 | 4/5 | 119 | 0.01113 | 0.55x | 0 |
| mismatch_cov_top_orthogonal | direct_oja | 0.0735587 | 0.0198 | 0/5 | n/a | 0.03311 | 1.64x | 0 |
| mismatch_cov_top_orthogonal | direct_oja_eigenscaled | 0.199798 | 0.0252 | 0/5 | n/a | 0.03443 | 1.71x | 0 |
| collinear_cov_top_aligned | sgd | 0.0471304 | 0.0611 | 5/5 | 49 | 0.01107 | 0.71x | 0 |
| collinear_cov_top_aligned | adam | 0.0282277 | 0.0383 | 0/5 | n/a | 0.01563 | 1.00x | 0 |
| collinear_cov_top_aligned | normalized_momentum | 0.128785 | 0.0963 | 2/5 | 14 | 0.01281 | 0.82x | 0 |
| collinear_cov_top_aligned | direct_random | 0.497749 | 0.0331 | 0/5 | n/a | 0.01102 | 0.70x | 0 |
| collinear_cov_top_aligned | sign_grad | 0.175717 | 0.0661 | 0/5 | n/a | 0.01089 | 0.70x | 0 |
| collinear_cov_top_aligned | normalized_grad | 0.109772 | 0.162 | 3/5 | 79 | 0.01083 | 0.69x | 0 |
| collinear_cov_top_aligned | direct_oja | 0.0630698 | 0.0626 | 1/5 | 78 | 0.03317 | 2.12x | 0 |
| collinear_cov_top_aligned | direct_oja_eigenscaled | 0.0571618 | 0.0715 | 1/5 | 200 | 0.03421 | 2.19x | 0 |

## Direct-Vector Diagnostics
| Task | Optimizer | Cos to SGD | Cos to norm-mom | Cos to Adam | Cos to sign-grad | Cos to random-direct | Sign flips | Oja align cov-top | Oja align mean-descent |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| mismatch_cov_top_orthogonal | direct_oja | 0.7901 | 0.1947 | 0.0813 | 0.2599 | 0.1136 | 115.4 | 0.9988 | 0.5426 |
| mismatch_cov_top_orthogonal | direct_oja_eigenscaled | 0.7414 | 0.1834 | 0.0916 | 0.2513 | 0.1079 | 114.8 | 0.9952 | 0.2156 |
| collinear_cov_top_aligned | direct_oja | 0.8380 | 0.2347 | 0.0549 | 0.2514 | 0.1247 | 119.4 | 0.9995 | 0.5827 |
| collinear_cov_top_aligned | direct_oja_eigenscaled | 0.8849 | 0.2909 | 0.0692 | 0.2476 | 0.1254 | 116.2 | 0.9997 | 0.9325 |

## Interpretation
- `direct_oja` is the main candidate. `direct_oja_eigenscaled` is a cheap scale variant, not a separately tuned optimizer.
- Cosines are measured for direct Oja updates against same-trajectory shadow directions for SGD, Adam, normalized momentum, sign gradient, normalized gradient, and a fixed random direct vector.
- Oja alignment uses absolute cosine of the tracked vector with the known covariance-top axis and with the instantaneous mean-descent direction.
- Sign flips count changes in `sign(g^T v)` across steps; high counts mean the direct rule is being driven by noisy covariance-axis sign rather than a stable descent signal.

## Next Gate Recommendation
**stop/pivot**. direct Oja does not win the mismatch task: loss 0.0735587 vs best simple baseline 0.0041888.
