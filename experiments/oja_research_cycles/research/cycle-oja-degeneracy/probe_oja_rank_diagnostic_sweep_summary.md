# Oja Rank Diagnostic Threshold Sweep

## Decision

Decision rule passed. Propose this threshold family to C2 as a toy-calibrated diagnostic default, not as optimizer convergence evidence.

Best thresholds: energy `0.85`, residual `0.40`, kmax `8`, Oja rho `0.040`, EWMA beta `0.95`, window `64`, refresh current residual `0.30`, refresh spike `1.2`, refresh q-delta `0.08`, stale capture gap `0.10`.

Best decision metrics: abrupt refresh recall `0.9931`, minimum stable/high-tail/equal skip accuracy `0.9994`, maximum high-tail/equal false low-rank positives `0.0000`.

Cost: Oja diagnostic `124.51` us/step; cached rolling-SVD oracle `235.75` us/step.

## Best Candidate By Case

| Case | Skip acc | False low-rank positive | Refresh recall | Refresh FPR | Event lag | Rank err vs oracle | Oja captured | Oracle captured |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `stable_low_rank` | 0.9994 | 0.0000 | 1.0000 | 0.4444 | n/a | 0.2763 | 0.8371 | 0.8907 |
| `high_tail_full_ish` | 1.0000 | 0.0000 | 0.0000 | 0.0000 | n/a | 0.0000 | 0.1790 | 0.4271 |
| `abrupt_switch` | 0.8590 | 0.0000 | 0.9931 | 0.4818 | 0.0000 | 1.0468 | 0.8104 | 0.8896 |
| `equal_eigs_isotropic` | 1.0000 | 0.0000 | 0.0000 | 0.0000 | n/a | 0.0000 | 0.1262 | 0.3699 |

## Final Candidate Ranking

| # | Score | Pass | Abrupt recall | Min skip acc | Max false low-rank | Refresh FPR | Energy | Residual | kmax | rho | beta | window | Cur resid | Spike | q-delta | Stale gap |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.190 | yes | 0.9931 | 0.9994 | 0.0000 | 0.2315 | 0.85 | 0.40 | 8 | 0.040 | 0.95 | 64 | 0.30 | 1.2 | 0.08 | 0.10 |
| 2 | 1.190 | yes | 0.9931 | 0.9994 | 0.0000 | 0.2315 | 0.85 | 0.40 | 8 | 0.040 | 0.95 | 64 | 0.30 | 1.5 | 0.08 | 0.10 |
| 3 | 1.190 | yes | 0.9931 | 0.9994 | 0.0000 | 0.2315 | 0.85 | 0.40 | 8 | 0.040 | 0.95 | 64 | 0.30 | 1.7 | 0.08 | 0.10 |
| 4 | 1.176 | yes | 0.9806 | 0.9994 | 0.0000 | 0.2400 | 0.85 | 0.25 | 8 | 0.040 | 0.95 | 64 | 0.30 | 1.2 | 0.08 | 0.20 |
| 5 | 1.176 | yes | 0.9806 | 0.9994 | 0.0000 | 0.2400 | 0.85 | 0.25 | 8 | 0.040 | 0.95 | 64 | 0.30 | 1.5 | 0.08 | 0.20 |
| 6 | 1.116 | yes | 0.9139 | 0.9994 | 0.0000 | 0.2039 | 0.85 | 0.40 | 8 | 0.040 | 0.95 | 64 | 0.45 | 1.2 | 0.08 | 0.20 |
| 7 | 1.116 | yes | 0.9139 | 0.9994 | 0.0000 | 0.2039 | 0.85 | 0.40 | 8 | 0.040 | 0.95 | 64 | 0.45 | 1.5 | 0.08 | 0.20 |
| 8 | 1.116 | yes | 0.9139 | 0.9994 | 0.0000 | 0.2039 | 0.85 | 0.40 | 8 | 0.040 | 0.95 | 64 | 0.45 | 1.7 | 0.08 | 0.20 |

## Strategy

The full Cartesian sweep was intentionally avoided. The staged grid first swept energy/residual thresholds, kmax, Oja rho, EWMA beta, and rolling-label window on seed 0, then expanded the best base families over refresh thresholds and stale-label capture gap, and finally reran the top candidates on seeds 0, 1, and 2.

Oja-policy decisions used only the Oja coefficient/residual EWMA, current-gradient residual, Oja update drift, and a recent low-rank-confidence memory. Rolling SVD supplied only oracle skip/refresh labels and rank-error measurements.

## Limitations

- Synthetic coordinate-aligned Gaussian streams only; no neural-network gradients or training losses.
- Calibration optimizes against a rolling-SVD toy oracle, so label definitions affect the conclusion.
- Timing is Python CPU wall time for relative probe cost, not a fused optimizer benchmark.
- Passing this gate, if it passes, supports only a diagnostic default for further C2 testing.
