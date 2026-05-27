# Oja-Local Change Detector Probe

CPU-only vector-gradient toy probe for Oja-local reset/reheat triggers. Local detector triggers do not inspect rolling SVD, eigengaps, or eigenvalues.

## Configuration

- `d=16`, `rank=2`, `steps=600`, `burn_in=100`
- seeds: `[0, 1, 2]`
- streams: `['stationary', 'abrupt_switch', 'equal_eigs', 'tail_energy', 'rotating']`
- methods: `['galore_svd', 'oja_qr', 'oja_adaptive_svd_spike', 'local_residual_reheat', 'local_cosine_reheat', 'local_oja_delta_reheat', 'local_combined_reheat', 'local_residual_mix_reset']`
- rolling SVD window `8`, periodic SVD refresh period `20`
- local EWMA beta `0.96`, warmup `100`, cooldown `25`
- residual trigger: fraction >= `0.68` and ratio >= `1.45`
- cosine trigger: min projected/coef cosine <= `0.1` and projected-fraction ratio <= `0.6`
- delta trigger: Oja-step proxy ratio >= `2.0`
- local reheat LR `0.12` for `25` steps
- residual-mix reset weight `0.85`, cooldown `4`

## Method Metrics

| Stream | Method | Captured energy mean | Lag >=0.90 | Dist to rolling SVD | Residual fraction | Drift mean | Orth err max | Runtime s | Detector s | Triggers | Resets |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| stationary | galore_svd | 0.9628 |  | 0.3243 | 0.4164 | 0.0193 | 1.20e-15 | 0.0039 | 0.0000 | 29.0 | 0.0 |
| stationary | oja_qr | 0.9923 |  | 0.2054 | 0.3862 | 0.0433 | 1.17e-15 | 0.0144 | 0.0000 | 0.0 | 0.0 |
| stationary | oja_adaptive_svd_spike | 0.9909 |  | 0.2044 | 0.3880 | 0.0496 | 1.27e-15 | 0.0502 | 0.0000 | 2.7 | 0.0 |
| stationary | local_residual_reheat | 0.9780 |  | 0.1930 | 0.4030 | 0.1071 | 1.63e-15 | 0.0380 | 0.0251 | 14.0 | 0.0 |
| stationary | local_cosine_reheat | 0.9843 |  | 0.1990 | 0.3957 | 0.0785 | 1.48e-15 | 0.0353 | 0.0230 | 7.7 | 0.0 |
| stationary | local_oja_delta_reheat | 0.9923 |  | 0.2054 | 0.3862 | 0.0433 | 1.17e-15 | 0.0347 | 0.0225 | 0.0 | 0.0 |
| stationary | local_combined_reheat | 0.9843 |  | 0.1990 | 0.3957 | 0.0785 | 1.48e-15 | 0.0343 | 0.0223 | 7.7 | 0.0 |
| stationary | local_residual_mix_reset | 0.8045 |  | 0.5604 | 0.5350 | 0.0895 | 1.25e-15 | 0.0348 | 0.0228 | 16.3 | 16.3 |
| abrupt_switch | galore_svd | 0.9376 | 26.7 | 0.3392 | 0.4314 | 0.0202 | 8.43e-16 | 0.0042 | 0.0000 | 29.0 | 0.0 |
| abrupt_switch | oja_qr | 0.9205 | 56.3 | 0.3004 | 0.4314 | 0.0456 | 1.31e-15 | 0.0151 | 0.0000 | 0.0 | 0.0 |
| abrupt_switch | oja_adaptive_svd_spike | 0.9664 | 20.0 | 0.2250 | 0.4043 | 0.0570 | 1.39e-15 | 0.0527 | 0.0000 | 3.3 | 0.0 |
| abrupt_switch | local_residual_reheat | 0.9591 | 15.7 | 0.2089 | 0.4167 | 0.1164 | 1.47e-15 | 0.0402 | 0.0266 | 15.7 | 0.0 |
| abrupt_switch | local_cosine_reheat | 0.9670 | 16.0 | 0.2181 | 0.4061 | 0.0760 | 1.46e-15 | 0.0372 | 0.0243 | 6.7 | 0.0 |
| abrupt_switch | local_oja_delta_reheat | 0.9393 | 36.3 | 0.2633 | 0.4189 | 0.0521 | 1.38e-15 | 0.0366 | 0.0237 | 1.3 | 0.0 |
| abrupt_switch | local_combined_reheat | 0.9670 | 16.0 | 0.2181 | 0.4061 | 0.0760 | 1.46e-15 | 0.0361 | 0.0235 | 6.7 | 0.0 |
| abrupt_switch | local_residual_mix_reset | 0.7671 | 18.3 | 0.6059 | 0.5514 | 0.0944 | 1.42e-15 | 0.0367 | 0.0241 | 17.3 | 17.3 |
| equal_eigs | galore_svd | 0.9826 |  | 0.8669 | 0.7098 | 0.0519 | 9.21e-16 | 0.0038 | 0.0000 | 29.0 | 0.0 |
| equal_eigs | oja_qr | 0.9939 |  | 0.8793 | 0.7143 | 0.1050 | 1.29e-15 | 0.0138 | 0.0000 | 0.0 | 0.0 |
| equal_eigs | oja_adaptive_svd_spike | 0.9806 |  | 0.6742 | 0.7191 | 0.3035 | 1.61e-15 | 0.0487 | 0.0000 | 23.7 | 0.0 |
| equal_eigs | local_residual_reheat | 0.9917 |  | 0.8320 | 0.7111 | 0.1350 | 1.66e-15 | 0.0375 | 0.0248 | 3.0 | 0.0 |
| equal_eigs | local_cosine_reheat | 0.9835 |  | 0.7209 | 0.7164 | 0.2544 | 1.40e-15 | 0.0348 | 0.0227 | 14.7 | 0.0 |
| equal_eigs | local_oja_delta_reheat | 0.9833 |  | 0.7250 | 0.7161 | 0.2536 | 1.80e-15 | 0.0342 | 0.0222 | 14.7 | 0.0 |
| equal_eigs | local_combined_reheat | 0.9922 |  | 0.8302 | 0.7103 | 0.1280 | 1.47e-15 | 0.0341 | 0.0222 | 2.3 | 0.0 |
| equal_eigs | local_residual_mix_reset | 0.9939 |  | 0.8793 | 0.7143 | 0.1050 | 1.29e-15 | 0.0339 | 0.0221 | 0.0 | 0.0 |
| tail_energy | galore_svd | 0.8582 |  | 0.8332 | 0.6894 | 0.0486 | 1.04e-15 | 0.0039 | 0.0000 | 29.0 | 0.0 |
| tail_energy | oja_qr | 0.9329 |  | 0.7995 | 0.6793 | 0.1038 | 1.21e-15 | 0.0140 | 0.0000 | 0.0 | 0.0 |
| tail_energy | oja_adaptive_svd_spike | 0.8697 |  | 0.6414 | 0.6890 | 0.2971 | 1.32e-15 | 0.0491 | 0.0000 | 23.7 | 0.0 |
| tail_energy | local_residual_reheat | 0.9042 |  | 0.7546 | 0.6878 | 0.1780 | 1.49e-15 | 0.0376 | 0.0249 | 8.0 | 0.0 |
| tail_energy | local_cosine_reheat | 0.8801 |  | 0.6977 | 0.6877 | 0.2350 | 1.39e-15 | 0.0350 | 0.0228 | 14.0 | 0.0 |
| tail_energy | local_oja_delta_reheat | 0.8755 |  | 0.6804 | 0.6893 | 0.2477 | 1.40e-15 | 0.0343 | 0.0223 | 15.0 | 0.0 |
| tail_energy | local_combined_reheat | 0.9110 |  | 0.7862 | 0.6844 | 0.1447 | 1.66e-15 | 0.0342 | 0.0223 | 4.3 | 0.0 |
| tail_energy | local_residual_mix_reset | 0.9329 |  | 0.7995 | 0.6793 | 0.1038 | 1.21e-15 | 0.0341 | 0.0222 | 0.0 | 0.0 |
| rotating | galore_svd | 0.9581 | 20.0 | 0.3269 | 0.4218 | 0.0199 | 9.18e-16 | 0.0039 | 0.0000 | 29.0 | 0.0 |
| rotating | oja_qr | 0.9910 | 33.7 | 0.2081 | 0.3897 | 0.0432 | 1.22e-15 | 0.0139 | 0.0000 | 0.0 | 0.0 |
| rotating | oja_adaptive_svd_spike | 0.9890 | 17.0 | 0.2055 | 0.3923 | 0.0527 | 1.49e-15 | 0.0492 | 0.0000 | 3.3 | 0.0 |
| rotating | local_residual_reheat | 0.9771 | 33.7 | 0.1929 | 0.4066 | 0.1113 | 1.31e-15 | 0.0377 | 0.0250 | 15.0 | 0.0 |
| rotating | local_cosine_reheat | 0.9862 | 33.7 | 0.2036 | 0.3966 | 0.0685 | 1.23e-15 | 0.0350 | 0.0228 | 5.7 | 0.0 |
| rotating | local_oja_delta_reheat | 0.9910 | 33.7 | 0.2081 | 0.3897 | 0.0432 | 1.22e-15 | 0.0344 | 0.0224 | 0.0 | 0.0 |
| rotating | local_combined_reheat | 0.9862 | 33.7 | 0.2036 | 0.3966 | 0.0685 | 1.23e-15 | 0.0340 | 0.0222 | 5.7 | 0.0 |
| rotating | local_residual_mix_reset | 0.8355 | 33.7 | 0.5123 | 0.5061 | 0.0896 | 1.39e-15 | 0.0345 | 0.0227 | 18.0 | 18.0 |

## Pairwise Update Metrics

| Stream | Method | Cos vs Oja | Rel err vs Oja | Cos vs periodic SVD | Rel err vs periodic SVD | Cos vs SVD-trigger | Rel err vs SVD-trigger |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| stationary | local_residual_reheat | 0.9955 | 0.0882 | 0.9757 | 0.2076 | 0.9957 | 0.0855 |
| stationary | local_cosine_reheat | 0.9975 | 0.0522 | 0.9790 | 0.1897 | 0.9973 | 0.0578 |
| stationary | local_oja_delta_reheat | 1.0000 | 0.0000 | 0.9824 | 0.1728 | 0.9995 | 0.0100 |
| stationary | local_combined_reheat | 0.9975 | 0.0522 | 0.9790 | 0.1897 | 0.9973 | 0.0578 |
| stationary | local_residual_mix_reset | 0.8651 | 0.6201 | 0.8504 | 0.6854 | 0.8648 | 0.6225 |
| abrupt_switch | local_residual_reheat | 0.9525 | 0.1742 | 0.9539 | 0.2378 | 0.9880 | 0.1072 |
| abrupt_switch | local_cosine_reheat | 0.9576 | 0.1242 | 0.9601 | 0.2113 | 0.9919 | 0.0579 |
| abrupt_switch | local_oja_delta_reheat | 0.9887 | 0.0452 | 0.9579 | 0.2620 | 0.9684 | 0.1798 |
| abrupt_switch | local_combined_reheat | 0.9576 | 0.1242 | 0.9601 | 0.2113 | 0.9919 | 0.0579 |
| abrupt_switch | local_residual_mix_reset | 0.8158 | 0.7017 | 0.8122 | 0.7621 | 0.8339 | 0.6976 |
| equal_eigs | local_residual_reheat | 0.8130 | 0.5469 | 0.5535 | 1.1815 | 0.6565 | 0.9878 |
| equal_eigs | local_cosine_reheat | 0.6208 | 0.9803 | 0.5548 | 1.0782 | 0.7704 | 0.6569 |
| equal_eigs | local_oja_delta_reheat | 0.5862 | 1.1546 | 0.5612 | 1.1811 | 0.8052 | 0.6229 |
| equal_eigs | local_combined_reheat | 0.7673 | 0.6682 | 0.5436 | 1.2612 | 0.6244 | 1.0911 |
| equal_eigs | local_residual_mix_reset | 1.0000 | 0.0000 | 0.5332 | 1.1962 | 0.6036 | 1.0739 |
| tail_energy | local_residual_reheat | 0.7633 | 0.7340 | 0.6289 | 1.0099 | 0.7530 | 0.7474 |
| tail_energy | local_cosine_reheat | 0.7227 | 0.8163 | 0.6198 | 0.9987 | 0.8050 | 0.6172 |
| tail_energy | local_oja_delta_reheat | 0.7079 | 0.8920 | 0.6176 | 1.0362 | 0.8153 | 0.5836 |
| tail_energy | local_combined_reheat | 0.8082 | 0.5916 | 0.6396 | 0.9567 | 0.7211 | 0.7907 |
| tail_energy | local_residual_mix_reset | 1.0000 | 0.0000 | 0.6236 | 0.9623 | 0.6654 | 0.8855 |
| rotating | local_residual_reheat | 0.9946 | 0.0960 | 0.9703 | 0.2156 | 0.9946 | 0.0938 |
| rotating | local_cosine_reheat | 0.9981 | 0.0409 | 0.9755 | 0.1905 | 0.9977 | 0.0479 |
| rotating | local_oja_delta_reheat | 1.0000 | 0.0000 | 0.9780 | 0.1779 | 0.9992 | 0.0170 |
| rotating | local_combined_reheat | 0.9981 | 0.0409 | 0.9755 | 0.1905 | 0.9977 | 0.0479 |
| rotating | local_residual_mix_reset | 0.8877 | 0.5235 | 0.8732 | 0.5910 | 0.8875 | 0.5258 |

## Decision Rule

Pass requires abrupt-switch lag at least 2x lower than plain Oja/QR, stationary captured-energy drop <= 0.02, stable orthogonality/nonfinite/explosion checks on equal-eigs and tail-energy streams, equal/tail trigger churn materially below the previous SVD-triggered reset comparator, and total method-local toy runtime not above periodic SVD.

| Method | Lag | 2x lag cut | Stationary drop | Stable | Equal/tail triggers | Churn ok | Runtime <= SVD | Pass |
| --- | ---: | --- | ---: | --- | ---: | --- | --- | --- |
| local_residual_reheat | 15.7 | yes | 0.0143 | yes | 5.5 | yes | no | no |
| local_cosine_reheat | 16.0 | yes | 0.0080 | yes | 14.3 | no | no | no |
| local_oja_delta_reheat | 36.3 | no | 0.0000 | yes | 14.8 | no | no | no |
| local_combined_reheat | 16.0 | yes | 0.0080 | yes | 3.3 | yes | no | no |
| local_residual_mix_reset | 18.3 | yes | 0.1879 | yes | 0.0 | yes | no | no |

## Cost Notes

- `galore_svd`: rolling covariance eig/SVD every refresh_period; oracle periodic SVD baseline.
- `oja_qr`: plain O(dk) Oja update plus per-step QR cleanup.
- `oja_adaptive_svd_spike`: previous C3 comparator: Oja update plus rolling-SVD projector-distance trigger.
- `local_residual_reheat`: Oja-local EWMA residual-fraction spike; reheats Oja LR only.
- `local_cosine_reheat`: Oja-local projected-update/coefficient cosine drop; reheats Oja LR only.
- `local_oja_delta_reheat`: Oja-local Oja-step norm proxy spike; reheats Oja LR only.
- `local_combined_reheat`: Oja-local EWMA residual, cosine/drop, and delta votes with cooldown; reheats Oja LR only.
- `local_residual_mix_reset`: Oja-local residual-spike detector; partially replaces one column with the normalized residual direction.
- Rolling SVD is used as a diagnostic metric for all methods, but that diagnostic cost is not charged to local detectors.
- Runtime is Python CPU wall time for each method's update path. Detector-only time is reported separately for local methods.
