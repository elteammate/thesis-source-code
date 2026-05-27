# Oja Rank Diagnostic Cooldown/Budget Sweep

## Decision

Decision rule did not pass. Do not propose refresh defaults; the least-bad policy family is reported below.

Base thresholds held fixed at energy `0.85`, residual `0.40`, kmax `8`, Oja rho `0.040`, beta `0.95`, window `64`, current residual `0.30`, spike `1.2`, q-delta `0.08`, stale gap `0.10`.

Best policy: cooldown `8`, max refreshes/100 `20`, consecutive votes `2`, residual+qdelta conjunction `true`, stable suppression window `16`, suppression residual `0.22`, suppression min-good `12`.

Best decision metrics: max refresh FPR `0.0000`, abrupt recall `0.0000`, event lag `n/a`, min stable/high-tail/equal skip accuracy `0.7778`, max false low-rank positives `0.0000`.

Cost: Oja policy `137.35` us/step; cached rolling-SVD oracle `220.73` us/step.

## Best Policy By Case

| Case | Skip acc | False low-rank positive | Refresh recall | Refresh FPR | Event lag | Refresh rate | Raw vote rate | Rank err vs oracle | Oja captured | Oracle captured |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `stable_low_rank` | 0.7778 | 0.0000 | 0.0000 | 0.0000 | n/a | 0.0000 | 0.0000 | 1.8889 | 0.8381 | 0.8906 |
| `high_tail_full_ish` | 1.0000 | 0.0000 | 0.0000 | 0.0000 | n/a | 0.0000 | 0.0000 | 0.0000 | 0.1704 | 0.4071 |
| `abrupt_switch` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | n/a | 0.0000 | 0.0000 | 4.1111 | 0.5823 | 0.8395 |
| `equal_eigs_isotropic` | 1.0000 | 0.0000 | 0.0000 | 0.0000 | n/a | 0.0000 | 0.0000 | 0.0000 | 0.1113 | 0.3524 |

## Final Policy Ranking

| # | Score | Pass | Abrupt recall | Lag | Max FPR | Mean FPR | Min skip | Max false low-rank | Cooldown | Budget/100 | Votes | Resid+qdelta | Supp win | Supp resid | Supp good |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 0.164 | no | 0.0000 | n/a | 0.0000 | 0.0000 | 0.7778 | 0.0000 | 8 | 20 | 2 | true | 16 | 0.22 | 12 |
| 2 | -0.206 | no | 0.0000 | n/a | 0.3529 | 0.0882 | 0.7778 | 0.0000 | 0 | 100 | 1 | false | 0 | 0.25 | 0 |

## Strategy

The sweep kept the previous best threshold family fixed and ablated only the online refresh gate. The compact grid covered cooldown windows, rolling max refreshes per 100 steps, one- versus two-vote confirmation, any-signal versus residual+q-delta conjunction, and stable-low-rank suppression after recent good current-gradient capture.

Rolling SVD supplied skip/refresh labels and rank-error measurements only. The online policy used Oja EWMA spectrum/residuals, current-gradient residual, Oja projector drift, low-rank confidence, and the policy's own trigger/refresh history.

## Limitations

- Synthetic coordinate-aligned Gaussian streams only; no neural-network gradients or losses.
- Refresh FPR/recall are per-step against a rolling-SVD toy oracle; event-level usefulness may differ.
- The policy does not simulate downstream basis refresh/reset effects after a trigger.
- Timing is Python CPU wall time, not fused optimizer overhead.
