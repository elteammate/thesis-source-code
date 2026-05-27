# Oja Rank Diagnostic Cooldown/Budget Sweep

## Decision

Decision rule did not pass. Do not propose refresh defaults; the least-bad policy family is reported below.

Base thresholds held fixed at energy `0.85`, residual `0.40`, kmax `8`, Oja rho `0.040`, beta `0.95`, window `64`, current residual `0.30`, spike `1.2`, q-delta `0.08`, stale gap `0.10`.

Best policy: cooldown `0`, max refreshes/100 `100`, consecutive votes `1`, residual+qdelta conjunction `false`, stable suppression window `8`, suppression residual `0.18`, suppression min-good `6`.

Best decision metrics: max refresh FPR `0.2651`, abrupt recall `0.9931`, event lag `0.0000`, min stable/high-tail/equal skip accuracy `0.9994`, max false low-rank positives `0.0000`.

Cost: Oja policy `125.90` us/step; cached rolling-SVD oracle `239.73` us/step.

## Best Policy By Case

| Case | Skip acc | False low-rank positive | Refresh recall | Refresh FPR | Event lag | Refresh rate | Raw vote rate | Rank err vs oracle | Oja captured | Oracle captured |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `stable_low_rank` | 0.9994 | 0.0000 | 1.0000 | 0.2184 | n/a | 0.2545 | 0.2545 | 0.2763 | 0.8371 | 0.8907 |
| `high_tail_full_ish` | 1.0000 | 0.0000 | 0.0000 | 0.0000 | n/a | 0.0000 | 0.0000 | 0.0000 | 0.1790 | 0.4271 |
| `abrupt_switch` | 0.8590 | 0.0000 | 0.9931 | 0.2651 | 0.0000 | 0.3295 | 0.3295 | 1.0468 | 0.8104 | 0.8896 |
| `equal_eigs_isotropic` | 1.0000 | 0.0000 | 0.0000 | 0.0000 | n/a | 0.0000 | 0.0000 | 0.0000 | 0.1262 | 0.3699 |

## Final Policy Ranking

| # | Score | Pass | Abrupt recall | Lag | Max FPR | Mean FPR | Min skip | Max false low-rank | Cooldown | Budget/100 | Votes | Resid+qdelta | Supp win | Supp resid | Supp good |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 0.973 | no | 0.9931 | 0.0000 | 0.2651 | 0.1209 | 0.9994 | 0.0000 | 0 | 100 | 1 | false | 8 | 0.18 | 6 |
| 2 | 0.962 | no | 0.9931 | 0.0000 | 0.2727 | 0.1200 | 0.9994 | 0.0000 | 0 | 100 | 1 | false | 16 | 0.20 | 12 |
| 3 | 0.813 | no | 0.7238 | 0.0000 | 0.2038 | 0.0984 | 0.9994 | 0.0000 | 0 | 30 | 1 | false | 16 | 0.20 | 12 |
| 4 | 0.790 | no | 0.5863 | 0.3333 | 0.1300 | 0.0529 | 0.9994 | 0.0000 | 0 | 100 | 2 | false | 16 | 0.20 | 12 |
| 5 | 0.767 | no | 0.5631 | 0.3333 | 0.1273 | 0.0528 | 0.9994 | 0.0000 | 0 | 100 | 2 | false | 8 | 0.18 | 6 |
| 6 | 0.733 | no | 0.5264 | 0.6667 | 0.1357 | 0.0492 | 0.9994 | 0.0000 | 0 | 100 | 2 | false | 32 | 0.22 | 24 |
| 7 | 0.723 | no | 0.5145 | 0.3333 | 0.1039 | 0.0463 | 0.9994 | 0.0000 | 0 | 30 | 2 | false | 16 | 0.20 | 12 |
| 8 | 0.700 | no | 0.4913 | 0.3333 | 0.0998 | 0.0460 | 0.9994 | 0.0000 | 0 | 30 | 2 | false | 8 | 0.18 | 6 |
| 9 | 0.688 | no | 0.4763 | 0.6667 | 0.1061 | 0.0418 | 0.9994 | 0.0000 | 0 | 30 | 2 | false | 32 | 0.22 | 24 |
| 10 | 0.600 | no | 0.5348 | 0.3333 | 0.2159 | 0.1054 | 0.9994 | 0.0000 | 0 | 30 | 2 | false | 0 | 0.25 | 0 |
| 11 | 0.565 | no | 0.9931 | 0.0000 | 0.4818 | 0.2315 | 0.9994 | 0.0000 | 0 | 100 | 1 | false | 0 | 0.25 | 0 |
| 12 | 0.421 | no | 0.1791 | 1.3333 | 0.0091 | 0.0023 | 0.9994 | 0.0000 | 0 | 16 | 1 | true | 0 | 0.25 | 0 |

## Strategy

The sweep kept the previous best threshold family fixed and ablated only the online refresh gate. The compact grid covered cooldown windows, rolling max refreshes per 100 steps, one- versus two-vote confirmation, any-signal versus residual+q-delta conjunction, and stable-low-rank suppression after recent good current-gradient capture.

Rolling SVD supplied skip/refresh labels and rank-error measurements only. The online policy used Oja EWMA spectrum/residuals, current-gradient residual, Oja projector drift, low-rank confidence, and the policy's own trigger/refresh history.

## Limitations

- Synthetic coordinate-aligned Gaussian streams only; no neural-network gradients or losses.
- Refresh FPR/recall are per-step against a rolling-SVD toy oracle; event-level usefulness may differ.
- The policy does not simulate downstream basis refresh/reset effects after a trigger.
- Timing is Python CPU wall time, not fused optimizer overhead.
