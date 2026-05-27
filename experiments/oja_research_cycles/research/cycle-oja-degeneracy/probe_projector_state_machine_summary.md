# Projector State-Machine Probe

CPU-only vector-gradient toy probe. Primary updates use identity projected SGD; the compressed momentum diagnostic transports the low-rank state through projector changes.

## Configuration

- `d=16`, `rank=2`, `steps=600`, `burn_in=100`
- seeds: `[0, 1, 2]`
- streams: `['stationary', 'rotating', 'abrupt_switch', 'equal_eigs', 'tail_energy']`
- methods: `['galore_svd', 'osd_sgd', 'ori_oja_pp', 'oja_qr', 'gha', 'oja_qr_tail']`
- `svd_window=8`, `refresh_period=20`, `tail_scale=0.1`

## Method Metrics

| Stream | Method | Captured energy mean | Target distance mean | Residual fraction mean | Momentum cos vs identity | Tail=1 rel err max/final | Adapt lag |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| stationary | galore_svd | 0.9628 | 0.2728 | 0.4164 | 0.3496 | 7.52e-17/1.57e-17 |  |
| stationary | osd_sgd | 0.9808 | 0.1506 | 0.3957 | 0.3437 | 6.95e-17/8.84e-18 |  |
| stationary | ori_oja_pp | 0.8585 | 0.4166 | 0.4918 | 0.3406 | 1.07e-16/3.85e-18 |  |
| stationary | oja_qr | 0.9923 | 0.1238 | 0.3862 | 0.3456 | 6.40e-17/7.93e-18 |  |
| stationary | gha | 0.9897 | 0.1433 | 0.3895 | 0.3462 | 7.79e-17/1.57e-17 |  |
| stationary | oja_qr_tail | 0.9923 | 0.1238 | 0.3862 | 0.3453 | 6.40e-17/7.93e-18 |  |
| rotating | galore_svd | 0.9667 | 0.2579 | 0.4112 | 0.3581 | 7.57e-17/1.62e-17 | 20.0 |
| rotating | osd_sgd | 0.9848 | 0.1740 | 0.3915 | 0.3552 | 6.32e-17/3.18e-18 | 84.0 |
| rotating | ori_oja_pp | 0.8864 | 0.4446 | 0.4832 | 0.3558 | 7.98e-17/1.42e-17 | 200.0 |
| rotating | oja_qr | 0.9912 | 0.1339 | 0.3838 | 0.3568 | 5.97e-17/1.30e-17 | 35.7 |
| rotating | gha | 0.9889 | 0.1495 | 0.3868 | 0.3581 | 6.04e-17/1.25e-17 | 34.3 |
| rotating | oja_qr_tail | 0.9912 | 0.1339 | 0.3838 | 0.3560 | 5.97e-17/1.30e-17 | 35.7 |
| abrupt_switch | galore_svd | 0.9303 | 0.2972 | 0.4356 | 0.3461 | 6.79e-17/2.89e-17 | 20.0 |
| abrupt_switch | osd_sgd | 0.6928 | 0.6300 | 0.5942 | 0.3350 | 1.30e-16/1.70e-17 | 202.0 |
| abrupt_switch | ori_oja_pp | 0.4313 | 1.0117 | 0.7647 | 0.3217 | 1.43e-16/1.90e-17 |  |
| abrupt_switch | oja_qr | 0.8977 | 0.2920 | 0.4536 | 0.3419 | 1.30e-16/1.90e-17 | 81.0 |
| abrupt_switch | gha | 0.9051 | 0.2864 | 0.4491 | 0.3459 | 1.40e-16/1.36e-17 | 73.7 |
| abrupt_switch | oja_qr_tail | 0.8977 | 0.2920 | 0.4536 | 0.3392 | 1.30e-16/1.90e-17 | 81.0 |
| equal_eigs | galore_svd | 0.9828 | 0.1297 | 0.7025 | 0.3637 | 1.50e-16/2.91e-17 |  |
| equal_eigs | osd_sgd | 0.9840 | 0.0921 | 0.7095 | 0.3581 | 1.42e-16/2.69e-17 |  |
| equal_eigs | ori_oja_pp | 0.8630 | 0.2938 | 0.7513 | 0.3481 | 1.41e-16/2.00e-17 |  |
| equal_eigs | oja_qr | 0.9936 | 0.0799 | 0.7147 | 0.3597 | 1.42e-16/2.60e-17 |  |
| equal_eigs | gha | 0.9924 | 0.0871 | 0.7068 | 0.3529 | 1.34e-16/7.48e-17 |  |
| equal_eigs | oja_qr_tail | 0.9936 | 0.0799 | 0.7147 | 0.3566 | 1.42e-16/2.60e-17 |  |
| tail_energy | galore_svd | 0.8799 | 0.8158 | 0.6777 | 0.3895 | 1.43e-16/4.60e-17 |  |
| tail_energy | osd_sgd | 0.9364 | 0.6046 | 0.6691 | 0.3612 | 1.25e-16/4.16e-18 |  |
| tail_energy | ori_oja_pp | 0.7750 | 0.8568 | 0.7336 | 0.3482 | 1.43e-16/8.30e-18 |  |
| tail_energy | oja_qr | 0.9490 | 0.5426 | 0.6683 | 0.3530 | 1.40e-16/2.35e-17 |  |
| tail_energy | gha | 0.9379 | 0.6357 | 0.6740 | 0.3619 | 1.30e-16/4.99e-17 |  |
| tail_energy | oja_qr_tail | 0.9490 | 0.5426 | 0.6683 | 0.3498 | 1.40e-16/2.35e-17 |  |

## Selected Pairwise Metrics

| Stream | Pair | Update cosine mean | Relative update error mean | Projector distance mean |
| --- | --- | ---: | ---: | ---: |
| stationary | galore_svd vs oja_qr | 0.9824 | 0.1728 | 0.2511 |
| stationary | galore_svd vs ori_oja_pp | 0.8894 | 0.5529 | 0.4952 |
| stationary | osd_sgd vs oja_qr | 0.9895 | 0.0930 | 0.1337 |
| stationary | oja_qr vs gha | 0.9996 | 0.0259 | 0.0367 |
| stationary | oja_qr vs oja_qr_tail | 0.9975 | 0.0500 | 0.0000 |
| rotating | galore_svd vs oja_qr | 0.9824 | 0.1693 | 0.2368 |
| rotating | galore_svd vs ori_oja_pp | 0.9163 | 0.4074 | 0.4825 |
| rotating | osd_sgd vs oja_qr | 0.9948 | 0.0945 | 0.1286 |
| rotating | oja_qr vs gha | 0.9995 | 0.0282 | 0.0394 |
| rotating | oja_qr vs oja_qr_tail | 0.9958 | 0.0524 | 0.0000 |
| abrupt_switch | galore_svd vs oja_qr | 0.9280 | 0.4800 | 0.3294 |
| abrupt_switch | galore_svd vs ori_oja_pp | 0.5461 | 2.9558 | 0.9875 |
| abrupt_switch | osd_sgd vs oja_qr | 0.7686 | 0.4354 | 0.5178 |
| abrupt_switch | oja_qr vs gha | 0.9921 | 0.0686 | 0.0792 |
| abrupt_switch | oja_qr vs oja_qr_tail | 0.9839 | 0.0870 | 0.0000 |
| equal_eigs | galore_svd vs oja_qr | 0.5118 | 1.1960 | 0.9065 |
| equal_eigs | galore_svd vs ori_oja_pp | 0.4479 | 1.3560 | 1.0234 |
| equal_eigs | osd_sgd vs oja_qr | 0.5985 | 1.0839 | 0.8145 |
| equal_eigs | oja_qr vs gha | 0.7841 | 0.6734 | 0.5172 |
| equal_eigs | oja_qr vs oja_qr_tail | 0.9779 | 0.1528 | 0.0000 |
| tail_energy | galore_svd vs oja_qr | 0.6651 | 0.9316 | 0.7472 |
| tail_energy | galore_svd vs ori_oja_pp | 0.5157 | 1.2945 | 0.9626 |
| tail_energy | osd_sgd vs oja_qr | 0.7033 | 0.8607 | 0.6862 |
| tail_energy | oja_qr vs gha | 0.9499 | 0.3128 | 0.2210 |
| tail_energy | oja_qr vs oja_qr_tail | 0.9820 | 0.1334 | 0.0000 |

## Notes

- `tail_scale=1` is reported as a diagnostic only: with identity projected SGD, `P g + (I-P) g` collapses to full SGD up to floating-point error.
- `equal_eigs` has a degenerate top eigenspace, so low target leakage can coexist with large pairwise projector distance.
- `ori_oja_pp` and `osd_sgd` are abstract projector updates for state-dynamics comparison, not exact implementations of Ori, Oja++, or OSD.
