# Streaming Tracker Alternatives

CPU-only synthetic comparison of Oja/GHA against PAST and a simple decayed SVD row sketch.
Rolling-window SVD is used only as the evaluation oracle.

## Decision

A non-Oja tracker met the material-improvement rule at similar state/cost; propose a narrow pivot before more Oja-specific diagnostics.

## Overall Metrics

| Tracker | BAcc vs oracle | Rank MAE | Captured error | Projector dist | False low-rank neg cases | us/step | State floats | State bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| decayed_svd_sketch | 1.0000 | 0.1591 | 0.2218 | 0.6564 | 0.0000 | 180.14 | 1025 | 8200 |
| oja_gha | 0.6364 | 2.1648 | 0.2700 | 0.9747 | 0.0000 | 187.75 | 578 | 4624 |
| past | 0.5000 | 3.9574 | 0.2456 | 1.1167 | 1.0000 | 175.73 | 641 | 5128 |

Rolling-SVD oracle construction averaged 190.85 us/step.

## Case Metrics

| Tracker | Case | BAcc | Use rate | Oracle use | False low-rank | Rank MAE | Captured error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| decayed_svd_sketch | stable_low_rank | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0795 | 0.0562 |
| decayed_svd_sketch | high_tail_full_ish | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.3590 |
| decayed_svd_sketch | abrupt_switch | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.5568 | 0.0921 |
| decayed_svd_sketch | equal_eigs_isotropic | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.3799 |
| oja_gha | stable_low_rank | 0.5455 | 0.5455 | 1.0000 | 0.0000 | 3.1818 | 0.0753 |
| oja_gha | high_tail_full_ish | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.3621 |
| oja_gha | abrupt_switch | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 5.4773 | 0.2605 |
| oja_gha | equal_eigs_isotropic | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.3822 |
| past | stable_low_rank | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.1477 | 0.0620 |
| past | high_tail_full_ish | 0.0000 | 1.0000 | 0.0000 | 1.0000 | 7.1364 | 0.3803 |
| past | abrupt_switch | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.5455 | 0.1541 |
| past | equal_eigs_isotropic | 0.0000 | 1.0000 | 0.0000 | 1.0000 | 8.0000 | 0.3859 |

## Pivot Check

| Tracker | Similar cost | BAcc gain | Rank MAE gain | State ratio | Time ratio | Material |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| decayed_svd_sketch | true | 0.3636 | 2.0057 | 1.7734 | 0.9595 | true |
| past | true | -0.1364 | -1.7926 | 1.1090 | 0.9360 | false |

## Limitations

- Synthetic coordinate-aligned Gaussian streams only; no optimizer or loss evidence.
- PAST and sketch thresholds are lightly matched to the accepted skip/use diagnostic, not fully calibrated.
- The sketch comparator is a simple decayed SVD row sketch, not a production fused Frequent Directions implementation.
- Timing is Python CPU wall time and should be treated as relative fast-lane evidence.
