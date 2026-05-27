# Oja Rank Diagnostic Event Refresh Analysis

## Decision

Event-collapsed scoring did not rescue refresh scheduling. Stop the refresh branch for C2 defaults and retain only the skip/use diagnostic.

Primary event window `32` steps. Abrupt hit window is `[steps//2, steps//2 + window)`. Negative-case false triggers are collapsed into one event per local window and scored as false events per eligible window.

## Best Normal Policy

| Policy | Cooldown | Budget/100 | Votes | Resid+qdelta | Supp win | Abrupt event recall | Lag | Max event FPR | Max false events/100 | Min skip | Max false low-rank | Pass |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `cd0_b100_v2_any_sup32x24` | 0 | 100 | 2 | false | 32 | 1.0000 | 0.6667 | 0.3725 | 1.2179 | 0.9994 | 0.0000 | no |
| `cd0_b100_v2_any_sup16x12` | 0 | 100 | 2 | false | 16 | 1.0000 | 0.3333 | 0.5882 | 1.9231 | 0.9994 | 0.0000 | no |
| `cd0_b100_v2_any_sup8x6` | 0 | 100 | 2 | false | 8 | 1.0000 | 0.3333 | 0.6275 | 2.0513 | 0.9994 | 0.0000 | no |
| `cd0_b30_v1_any_sup16x12` | 0 | 30 | 1 | false | 16 | 1.0000 | 0.0000 | 0.8039 | 2.6282 | 0.9994 | 0.0000 | no |
| `cd0_b100_v1_any_sup8x6` | 0 | 100 | 1 | false | 8 | 1.0000 | 0.0000 | 0.8627 | 2.8205 | 0.9994 | 0.0000 | no |
| `cd0_b100_v1_any_sup16x12` | 0 | 100 | 1 | false | 16 | 1.0000 | 0.0000 | 0.8627 | 2.8205 | 0.9994 | 0.0000 | no |

## Window Sensitivity

| Window | Abrupt recall | Lag | Max negative event FPR | Max false events/100 | Pass |
| ---: | ---: | ---: | ---: | ---: | --- |
| 32 | 1.0000 | 0.6667 | 0.3725 | 1.2179 | no |
| 64 | 1.0000 | 0.6667 | 0.5185 | 0.8974 | no |

## Per-Case Metrics

| Case | Per-step refresh FPR | Per-step recall | Event FPR | False events/100 | Skip acc | False low-rank | Rank err vs oracle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `stable_low_rank` | 0.0612 | 0.1175 | 0.3725 | 1.2179 | 0.9994 | 0.0000 | 0.2763 |
| `high_tail_full_ish` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| `abrupt_switch` | 0.1357 | 0.5264 | 0.5833 | 1.7949 | 0.8590 | 0.0000 | 1.0468 |
| `equal_eigs_isotropic` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 |

## Stateful Oracle-Reset Diagnostic

Oracle reset is non-deployable: after a trigger it aligns Oja state to the rolling-SVD top subspace and clears trigger memory. It tests whether false repeats are caused mostly by stale state.

| Case | Normal false events/100 | Oracle-reset false events/100 | Normal resets | Oracle resets |
| --- | ---: | ---: | ---: | ---: |
| `stable_low_rank` | 1.2179 | 2.6282 | 0.0000 | 82.6667 |
| `high_tail_full_ish` | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| `abrupt_switch` | 1.7949 | 2.5000 | 0.0000 | 87.0000 |
| `equal_eigs_isotropic` | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

## Cost And Limitations

Wall clock `17.88` s; Oja policy timing is reported per case in the JSON and cached rolling-SVD oracle averaged `237.60` us/step.

- Synthetic coordinate-aligned Gaussian streams only.
- Event labels use a single abrupt-switch event; real traces need manually defined change windows or task-level loss evidence.
- Oracle reset uses rolling SVD and is only a diagnostic upper bound, not a deployable policy.
