# Streaming Tracker Alternatives

CPU-only synthetic comparison of Oja/GHA against PAST and a simple decayed SVD row sketch.
Rolling-window SVD is used only as the evaluation oracle.

## Decision

No non-Oja tracker materially improved skip/use balanced accuracy or rank MAE at similar state/cost. Stop broad streaming-tracker diagnostics for this cycle.

## Overall Metrics

| Tracker | BAcc vs oracle | Rank MAE | Captured error | Projector dist | False low-rank neg cases | us/step | State floats | State bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| decayed_svd_sketch | 1.0000 | 0.1462 | 0.1421 | 0.8191 | 0.0000 | 186.75 | 1025 | 8200 |
| oja_gha | 0.9646 | 0.3308 | 0.1567 | 1.0026 | 0.0000 | 190.72 | 578 | 4624 |
| past | 0.5000 | 3.9526 | 0.1485 | 1.1285 | 1.0000 | 178.93 | 641 | 5128 |

Rolling-SVD oracle construction averaged 233.02 us/step.

## Case Metrics

| Tracker | Case | BAcc | Use rate | Oracle use | False low-rank | Rank MAE | Captured error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| decayed_svd_sketch | stable_low_rank | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.2724 | 0.0377 |
| decayed_svd_sketch | high_tail_full_ish | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.2426 |
| decayed_svd_sketch | abrupt_switch | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.3122 | 0.0423 |
| decayed_svd_sketch | equal_eigs_isotropic | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.2459 |
| oja_gha | stable_low_rank | 0.9994 | 0.9994 | 1.0000 | 0.0000 | 0.2763 | 0.0539 |
| oja_gha | high_tail_full_ish | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.2491 |
| oja_gha | abrupt_switch | 0.8590 | 0.8590 | 1.0000 | 0.0000 | 1.0468 | 0.0795 |
| oja_gha | equal_eigs_isotropic | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.2443 |
| past | stable_low_rank | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.2833 | 0.0381 |
| past | high_tail_full_ish | 0.0000 | 1.0000 | 0.0000 | 1.0000 | 7.2051 | 0.2557 |
| past | abrupt_switch | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.3340 | 0.0527 |
| past | equal_eigs_isotropic | 0.0000 | 1.0000 | 0.0000 | 1.0000 | 7.9878 | 0.2476 |

## Pivot Check

| Tracker | Similar cost | BAcc gain | Rank MAE gain | State ratio | Time ratio | Material |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| decayed_svd_sketch | true | 0.0354 | 0.1846 | 1.7734 | 0.9791 | false |
| past | true | -0.4646 | -3.6218 | 1.1090 | 0.9382 | false |

## Limitations

- Synthetic coordinate-aligned Gaussian streams only; no optimizer or loss evidence.
- PAST and sketch thresholds are lightly matched to the accepted skip/use diagnostic, not fully calibrated.
- The sketch comparator is a simple decayed SVD row sketch, not a production fused Frequent Directions implementation.
- Timing is Python CPU wall time and should be treated as relative fast-lane evidence.
