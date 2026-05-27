# Oja Rank Diagnostic Probe

CPU-only toy diagnostic for streaming Oja/GHA eigenvalue and residual-energy signals as a low-rank projection gate.

## Decision

Do not promote as a standalone C2 recommendation. Use narrowly as a skip/refresh diagnostic candidate because at least one toy gate failed.

Oja diagnostic cost averaged 140.62 us/step versus rolling SVD 260.57 us/step.

## Aggregate Metrics

| Case | Oja rank err vs oracle | False low-rank positive | Oja residual | Oja captured | Random captured | Oja use rate | Oracle use rate | Skip acc vs SVD | Refresh recall | Event lag |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| stable_low_rank | 0.6199 | 0.0000 | 0.0863 | 0.8481 | 0.1197 | 0.9109 | 1.0000 | 0.9109 | 0.7917 | n/a |
| high_tail_full_ish | 0.0000 | 0.0000 | 0.7983 | 0.2003 | 0.1236 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | n/a |
| abrupt_switch | 2.4449 | 0.0000 | 0.1251 | 0.8025 | 0.1136 | 0.5955 | 1.0000 | 0.5955 | 0.1068 | 0.0000 |
| equal_eigs_isotropic | 0.0000 | 0.0000 | 0.8754 | 0.1252 | 0.1246 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | n/a |

## Interpretation

- `stable_low_rank` checks whether Oja residual/eigenvalue EWMAs recover a useful small rank and beat a random subspace on captured energy.
- `high_tail_full_ish` and `equal_eigs_isotropic` are false-positive tests: a low-rank gate should skip because residual energy remains high.
- `abrupt_switch` tests whether residual spikes or projector drift can request refresh soon after the covariance subspace moves.
- The rolling SVD oracle is a toy label over a short gradient window, not a production baseline or training metric.

## Limitations

- Synthetic coordinate-aligned Gaussian streams only; no neural-network gradients or loss curves.
- Oja `rho`, EWMA beta, thresholds, and `kmax` are fixed except for CLI overrides.
- Equal-eigen behavior is intentionally degenerate: any selected basis is arbitrary even when metrics look stable.
- Timing is Python-level CPU wall time and should be treated as relative probe evidence only.
