# Oja Reset Schedule Probe

CPU-only vector-gradient toy probe for reset, forgetting, adaptive-LR, eigengap-reset, and reduced-QR schedules.

## Configuration

- `d=16`, `rank=2`, `steps=600`, `burn_in=100`
- seeds: `[0, 1, 2]`
- streams: `['stationary', 'abrupt_switch', 'equal_eigs', 'tail_energy', 'rotating']`
- methods: `['galore_svd', 'oja_qr', 'gha', 'cov_decay_power', 'oja_adaptive_svd_spike', 'oja_periodic_reset', 'oja_eigengap_reset', 'oja_qr_every5']`
- rolling SVD window `8`, baseline refresh period `20`
- adaptive trigger: projector distance to rolling SVD >= `0.55`, boost LR `0.12` for `25` steps
- periodic reset: every `40` steps, mix weight `1.0` toward rolling-SVD top vectors
- eigengap reset: check every `20` steps; require gap >= `0.15`, rolling-SVD drift >= `0.35`, distance >= `0.5`

## Method Metrics

| Stream | Method | Captured energy mean | Lag >=0.90 | Dist to rolling SVD | Residual fraction | Drift mean | Orth err max | Runtime s | Triggers |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| stationary | galore_svd | 0.9628 |  | 0.3243 | 0.4164 | 0.0193 | 1.20e-15 | 0.0039 | 29.0 |
| stationary | oja_qr | 0.9923 |  | 0.2054 | 0.3862 | 0.0433 | 1.17e-15 | 0.0146 | 0.0 |
| stationary | gha | 0.9897 |  | 0.1988 | 0.3895 | 0.0538 | 1.23e-15 | 0.0223 | 0.0 |
| stationary | cov_decay_power | 0.9924 |  | 0.2166 | 0.3865 | 0.0229 | 1.41e-15 | 0.0142 | 0.0 |
| stationary | oja_adaptive_svd_spike | 0.9909 |  | 0.2044 | 0.3880 | 0.0496 | 1.27e-15 | 0.0505 | 2.7 |
| stationary | oja_periodic_reset | 0.9853 |  | 0.2240 | 0.3947 | 0.0491 | 1.66e-15 | 0.0125 | 15.0 |
| stationary | oja_eigengap_reset | 0.9908 |  | 0.2085 | 0.3873 | 0.0438 | 1.26e-15 | 0.0137 | 1.0 |
| stationary | oja_qr_every5 | 0.9923 |  | 0.2054 | 0.9204 | 0.0433 | 1.74e+01 | 0.0064 | 0.0 |
| abrupt_switch | galore_svd | 0.9376 | 26.7 | 0.3392 | 0.4314 | 0.0202 | 8.43e-16 | 0.0040 | 29.0 |
| abrupt_switch | oja_qr | 0.9205 | 56.3 | 0.3004 | 0.4314 | 0.0456 | 1.31e-15 | 0.0148 | 0.0 |
| abrupt_switch | gha | 0.9237 | 52.0 | 0.2835 | 0.4306 | 0.0558 | 1.59e-15 | 0.0225 | 0.0 |
| abrupt_switch | cov_decay_power | 0.9511 | 29.7 | 0.2601 | 0.4109 | 0.0262 | 1.35e-15 | 0.0144 | 0.0 |
| abrupt_switch | oja_adaptive_svd_spike | 0.9664 | 20.0 | 0.2250 | 0.4043 | 0.0570 | 1.39e-15 | 0.0513 | 3.3 |
| abrupt_switch | oja_periodic_reset | 0.9510 | 20.0 | 0.2481 | 0.4130 | 0.0498 | 1.75e-15 | 0.0126 | 15.0 |
| abrupt_switch | oja_eigengap_reset | 0.9548 | 20.0 | 0.2383 | 0.4077 | 0.0453 | 1.50e-15 | 0.0139 | 1.3 |
| abrupt_switch | oja_qr_every5 | 0.9205 | 56.3 | 0.3004 | 0.9691 | 0.0456 | 2.73e+01 | 0.0064 | 0.0 |
| equal_eigs | galore_svd | 0.9826 |  | 0.8669 | 0.7098 | 0.0519 | 9.21e-16 | 0.0038 | 29.0 |
| equal_eigs | oja_qr | 0.9939 |  | 0.8793 | 0.7143 | 0.1050 | 1.29e-15 | 0.0142 | 0.0 |
| equal_eigs | gha | 0.9925 |  | 0.8534 | 0.7187 | 0.1222 | 1.25e-15 | 0.0220 | 0.0 |
| equal_eigs | cov_decay_power | 0.9936 |  | 0.8625 | 0.7162 | 0.0796 | 1.44e-15 | 0.0140 | 0.0 |
| equal_eigs | oja_adaptive_svd_spike | 0.9806 |  | 0.6742 | 0.7191 | 0.3035 | 1.61e-15 | 0.0498 | 23.7 |
| equal_eigs | oja_periodic_reset | 0.9913 |  | 0.8586 | 0.7189 | 0.1241 | 1.61e-15 | 0.0123 | 15.0 |
| equal_eigs | oja_eigengap_reset | 0.9897 |  | 0.7988 | 0.7162 | 0.1413 | 1.49e-15 | 0.0139 | 24.7 |
| equal_eigs | oja_qr_every5 | 0.9939 |  | 0.8793 | 0.8556 | 0.1050 | 6.57e+00 | 0.0063 | 0.0 |
| tail_energy | galore_svd | 0.8582 |  | 0.8332 | 0.6894 | 0.0486 | 1.04e-15 | 0.0038 | 29.0 |
| tail_energy | oja_qr | 0.9329 |  | 0.7995 | 0.6793 | 0.1038 | 1.21e-15 | 0.0140 | 0.0 |
| tail_energy | gha | 0.9193 |  | 0.7762 | 0.6768 | 0.1209 | 1.40e-15 | 0.0217 | 0.0 |
| tail_energy | cov_decay_power | 0.9130 |  | 0.7897 | 0.6765 | 0.0704 | 1.24e-15 | 0.0139 | 0.0 |
| tail_energy | oja_adaptive_svd_spike | 0.8697 |  | 0.6414 | 0.6890 | 0.2971 | 1.32e-15 | 0.0490 | 23.7 |
| tail_energy | oja_periodic_reset | 0.8920 |  | 0.7847 | 0.6847 | 0.1214 | 1.86e-15 | 0.0122 | 15.0 |
| tail_energy | oja_eigengap_reset | 0.8857 |  | 0.7581 | 0.6875 | 0.1364 | 1.70e-15 | 0.0138 | 24.7 |
| tail_energy | oja_qr_every5 | 0.9329 |  | 0.7995 | 0.9083 | 0.1038 | 9.86e+00 | 0.0062 | 0.0 |
| rotating | galore_svd | 0.9581 | 20.0 | 0.3269 | 0.4218 | 0.0199 | 9.18e-16 | 0.0039 | 29.0 |
| rotating | oja_qr | 0.9910 | 33.7 | 0.2081 | 0.3897 | 0.0432 | 1.22e-15 | 0.0143 | 0.0 |
| rotating | gha | 0.9888 | 30.3 | 0.2002 | 0.3926 | 0.0538 | 1.44e-15 | 0.0218 | 0.0 |
| rotating | cov_decay_power | 0.9914 | 15.0 | 0.2181 | 0.3896 | 0.0227 | 1.33e-15 | 0.0140 | 0.0 |
| rotating | oja_adaptive_svd_spike | 0.9890 | 17.0 | 0.2055 | 0.3923 | 0.0527 | 1.49e-15 | 0.0496 | 3.3 |
| rotating | oja_periodic_reset | 0.9860 | 32.0 | 0.2185 | 0.3958 | 0.0484 | 1.55e-15 | 0.0122 | 15.0 |
| rotating | oja_eigengap_reset | 0.9899 | 33.7 | 0.2105 | 0.3911 | 0.0439 | 1.32e-15 | 0.0135 | 0.3 |
| rotating | oja_qr_every5 | 0.9910 | 33.7 | 0.2081 | 0.9283 | 0.0432 | 2.05e+01 | 0.0062 | 0.0 |

## Pairwise Update Metrics

| Stream | Method | Cos vs Oja | Rel err vs Oja | Cos vs periodic SVD | Rel err vs periodic SVD |
| --- | --- | ---: | ---: | ---: | ---: |
| stationary | gha | 0.9996 | 0.0259 | 0.9812 | 0.1789 |
| stationary | cov_decay_power | 0.9994 | 0.0337 | 0.9835 | 0.1653 |
| stationary | oja_adaptive_svd_spike | 0.9995 | 0.0101 | 0.9818 | 0.1754 |
| stationary | oja_periodic_reset | 0.9967 | 0.0555 | 0.9849 | 0.1585 |
| stationary | oja_eigengap_reset | 0.9994 | 0.0056 | 0.9825 | 0.1729 |
| stationary | oja_qr_every5 | 0.9785 | 0.3020 | 0.9618 | 0.3756 |
| abrupt_switch | gha | 0.9976 | 0.0480 | 0.9502 | 0.2907 |
| abrupt_switch | cov_decay_power | 0.9789 | 0.0982 | 0.9673 | 0.2162 |
| abrupt_switch | oja_adaptive_svd_spike | 0.9559 | 0.1009 | 0.9590 | 0.2114 |
| abrupt_switch | oja_periodic_reset | 0.9720 | 0.1053 | 0.9723 | 0.2025 |
| abrupt_switch | oja_eigengap_reset | 0.9751 | 0.0601 | 0.9709 | 0.2113 |
| abrupt_switch | oja_qr_every5 | 0.9783 | 0.2893 | 0.9269 | 0.4760 |
| equal_eigs | gha | 0.8092 | 0.6463 | 0.5348 | 1.1390 |
| equal_eigs | cov_decay_power | 0.6407 | 1.0130 | 0.5938 | 1.0862 |
| equal_eigs | oja_adaptive_svd_spike | 0.6036 | 1.1389 | 0.5586 | 1.1639 |
| equal_eigs | oja_periodic_reset | 0.5820 | 1.0733 | 0.6617 | 0.9548 |
| equal_eigs | oja_eigengap_reset | 0.5655 | 1.1574 | 0.8070 | 0.6798 |
| equal_eigs | oja_qr_every5 | 0.9852 | 0.2500 | 0.5244 | 1.0854 |
| tail_energy | gha | 0.8686 | 0.4644 | 0.6367 | 0.9583 |
| tail_energy | cov_decay_power | 0.7600 | 0.7414 | 0.6700 | 0.8999 |
| tail_energy | oja_adaptive_svd_spike | 0.6654 | 0.9355 | 0.6159 | 1.0025 |
| tail_energy | oja_periodic_reset | 0.6973 | 0.8782 | 0.7245 | 0.7815 |
| tail_energy | oja_eigengap_reset | 0.7056 | 0.8863 | 0.8229 | 0.6045 |
| tail_energy | oja_qr_every5 | 0.9829 | 0.2716 | 0.6174 | 0.9015 |
| rotating | gha | 0.9996 | 0.0268 | 0.9766 | 0.1848 |
| rotating | cov_decay_power | 0.9994 | 0.0346 | 0.9793 | 0.1701 |
| rotating | oja_adaptive_svd_spike | 0.9992 | 0.0171 | 0.9768 | 0.1822 |
| rotating | oja_periodic_reset | 0.9974 | 0.0483 | 0.9802 | 0.1642 |
| rotating | oja_eigengap_reset | 0.9994 | 0.0045 | 0.9782 | 0.1775 |
| rotating | oja_qr_every5 | 0.9764 | 0.3021 | 0.9563 | 0.3800 |

## Decision Rule

Recommend to C2 only if a schedule cuts abrupt-switch lag by at least 2x versus plain Oja/QR, keeps stationary captured-energy drop <= 0.02 absolute, stays finite/non-explosive with orthogonality error <= 1e-2 on equal-eigs and tail-energy streams, and measured toy runtime is not above periodic SVD.

| Method | Lag | 2x lag cut | Stationary drop | Stable | Runtime <= SVD | Pass |
| --- | ---: | --- | ---: | --- | --- | --- |
| cov_decay_power | 29.7 | no | -0.0001 | yes | no | no |
| oja_adaptive_svd_spike | 20.0 | yes | 0.0014 | yes | no | no |
| oja_periodic_reset | 20.0 | yes | 0.0070 | yes | no | no |
| oja_eigengap_reset | 20.0 | yes | 0.0015 | yes | no | no |
| oja_qr_every5 | 56.3 | no | -0.0000 | no | no | no |

## Cost Notes

- `galore_svd`: rolling covariance eig/SVD every refresh_period; reference periodic SVD baseline.
- `oja_qr`: O(dk) Oja update plus per-step QR cleanup.
- `gha`: O(dk) GHA/Sanger update plus per-step QR cleanup.
- `cov_decay_power`: diagnostic decayed full covariance sketch, O(d^2) memory/update plus O(d^2 k) multiply.
- `oja_adaptive_svd_spike`: Oja update plus rolling SVD trigger every step in this toy.
- `oja_periodic_reset`: Oja update plus rolling SVD reset every reset_period.
- `oja_eigengap_reset`: Oja update plus rolling covariance eigengap check every eigcheck_period.
- `oja_qr_every5`: Oja update with QR cleanup every qr_cadence steps.
- Scaling `Q` before QR is not implemented as a forgetting mechanism because QR would remove the scale; `cov_decay_power` instead uses a decayed full covariance sketch and is labeled O(d^2).
- Runtime is Python CPU wall time for method-local update work only. The rolling-SVD reference used for metrics is a diagnostic and is not charged to every method.
