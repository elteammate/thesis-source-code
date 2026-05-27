# Oja Rank Diagnostic Event Refresh Analysis

## Decision

Event-collapsed scoring did not rescue refresh scheduling. Stop the refresh branch for C2 defaults and retain only the skip/use diagnostic.

Primary event window `16` steps. Abrupt hit window is `[steps//2, steps//2 + window)`. Negative-case false triggers are collapsed into one event per local window and scored as false events per eligible window.

## Best Normal Policy

| Policy | Cooldown | Budget/100 | Votes | Resid+qdelta | Supp win | Abrupt event recall | Lag | Max event FPR | Max false events/100 | Min skip | Max false low-rank | Pass |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `cd0_b100_v2_any_sup16x12` | 0 | 100 | 2 | false | 16 | 0.0000 | n/a | 0.2500 | 1.7857 | 0.8571 | 0.0000 | no |
| `cd0_b100_v1_any_sup8x6` | 0 | 100 | 1 | false | 8 | 0.0000 | n/a | 0.7500 | 5.3571 | 0.8571 | 0.0000 | no |

## Window Sensitivity

| Window | Abrupt recall | Lag | Max negative event FPR | Max false events/100 | Pass |
| ---: | ---: | ---: | ---: | ---: | --- |
| 16 | 0.0000 | n/a | 0.2500 | 1.7857 | no |
| 32 | 0.0000 | n/a | 0.5000 | 1.7857 | no |

## Per-Case Metrics

| Case | Per-step refresh FPR | Per-step recall | Event FPR | False events/100 | Skip acc | False low-rank | Rank err vs oracle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `stable_low_rank` | 0.0370 | 0.5000 | 0.2500 | 1.7857 | 0.8571 | 0.0000 | 1.2679 |
| `high_tail_full_ish` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| `abrupt_switch` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 4.4107 |
| `equal_eigs_isotropic` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |

## Stateful Oracle-Reset Diagnostic

Oracle reset is non-deployable: after a trigger it aligns Oja state to the rolling-SVD top subspace and clears trigger memory. It tests whether false repeats are caused mostly by stale state.

| Case | Normal false events/100 | Oracle-reset false events/100 | Normal resets | Oracle resets |
| --- | ---: | ---: | ---: | ---: |
| `stable_low_rank` | 1.7857 | 5.3571 | 0.0000 | 8.0000 |
| `high_tail_full_ish` | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| `abrupt_switch` | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| `equal_eigs_isotropic` | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

## Cost And Limitations

Wall clock `0.42` s; Oja policy timing is reported per case in the JSON and cached rolling-SVD oracle averaged `213.53` us/step.

- Synthetic coordinate-aligned Gaussian streams only.
- Event labels use a single abrupt-switch event; real traces need manually defined change windows or task-level loss evidence.
- Oracle reset uses rolling SVD and is only a diagnostic upper bound, not a deployable policy.
