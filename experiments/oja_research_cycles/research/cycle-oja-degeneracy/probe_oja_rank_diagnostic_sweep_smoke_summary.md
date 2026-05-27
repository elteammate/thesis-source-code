# Oja Rank Diagnostic Threshold Sweep

## Decision

Decision rule did not pass. Do not propose defaults to C2; report the least-bad threshold family below.

Best thresholds: energy `0.90`, residual `0.25`, kmax `8`, Oja rho `0.020`, EWMA beta `0.97`, window `32`, refresh current residual `0.30`, refresh spike `1.5`, refresh q-delta `0.06`, stale capture gap `0.20`.

Best decision metrics: abrupt refresh recall `0.0000`, minimum stable/high-tail/equal skip accuracy `0.0000`, maximum high-tail/equal false low-rank positives `0.0000`.

Cost: Oja diagnostic `111.99` us/step; cached rolling-SVD oracle `180.39` us/step.

## Best Candidate By Case

| Case | Skip acc | False low-rank positive | Refresh recall | Refresh FPR | Event lag | Rank err vs oracle | Oja captured | Oracle captured |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `stable_low_rank` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | n/a | 5.9412 | 0.7976 | 0.9082 |
| `high_tail_full_ish` | 1.0000 | 0.0000 | 0.0000 | 0.0000 | n/a | 0.0000 | 0.1696 | 0.5333 |
| `abrupt_switch` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | n/a | 4.9559 | 0.5382 | 0.8937 |
| `equal_eigs_isotropic` | 1.0000 | 0.0000 | 0.0000 | 0.0000 | n/a | 0.0000 | 0.1174 | 0.4913 |

## Final Candidate Ranking

| # | Score | Pass | Abrupt recall | Min skip acc | Max false low-rank | Refresh FPR | Energy | Residual | kmax | rho | beta | window | Cur resid | Spike | q-delta | Stale gap |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | -0.054 | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.90 | 0.25 | 8 | 0.020 | 0.97 | 32 | 0.30 | 1.5 | 0.06 | 0.20 |
| 2 | -0.054 | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.90 | 0.40 | 8 | 0.020 | 0.97 | 32 | 0.30 | 1.5 | 0.06 | 0.20 |

## Strategy

The full Cartesian sweep was intentionally avoided. The staged grid first swept energy/residual thresholds, kmax, Oja rho, EWMA beta, and rolling-label window on seed 0, then expanded the best base families over refresh thresholds and stale-label capture gap, and finally reran the top candidates on seeds 0, 1, and 2.

Oja-policy decisions used only the Oja coefficient/residual EWMA, current-gradient residual, Oja update drift, and a recent low-rank-confidence memory. Rolling SVD supplied only oracle skip/refresh labels and rank-error measurements.

## Limitations

- Synthetic coordinate-aligned Gaussian streams only; no neural-network gradients or training losses.
- Calibration optimizes against a rolling-SVD toy oracle, so label definitions affect the conclusion.
- Timing is Python CPU wall time for relative probe cost, not a fused optimizer benchmark.
- Passing this gate, if it passes, supports only a diagnostic default for further C2 testing.
