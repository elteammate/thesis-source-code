# Direct-Leading-Vector Oja Degeneracy Probe

CPU-only synthetic geometry probe. Oja state is updated with the current gradient before measuring the update.

## Definitions

- Vector Oja state: `Q in R^{d x k}`, updated by `Q <- qr(Q + rho g (Q^T g)^T)`.
- `k=1` signed direct update: `u = sign(g^T q1) q1`; `raw_unsigned_q1 = q1` is only a sign-failure diagnostic.
- `k>1` coefficient-sign update: `u = normalize(Q sign(Q^T g))`; projected update: `u = normalize(Q Q^T g)`.
- Vector baselines: `g/||g||`, normalized EMA momentum, and `normalize(Q Q^T m)`.
- Matrix Oja factors: `U,V` track `E[G G^T]` and `E[G^T G]` by Oja/QR.
- Matrix direct updates: signed `u1 v1^T`, `normalize(U V^T)`, `normalize(U sign(U^T G V) V^T)`, and `normalize(U (U^T G V) V^T)`.
- Matrix baselines: Frobenius-normalized gradient, Frobenius-normalized EMA momentum, and Muon-like `polar(M)` via SVD.

## Vector Cases

| Case | k | Update | cos vs SNGM | cos vs norm mom | cos vs proj mom | uphill | cum align | regret vs SNGM | mean-dir align |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| covariance_top_not_mean | 1 | raw_unsigned_q1 | -0.0000 | 0.0002 | -0.0000 | 0.5000 | 0.0400 | 1110.4785 | 0.1100 |
| covariance_top_not_mean | 1 | signed_q1 | 0.9928 | 0.3755 | 1.0000 | 0.0000 | 1102.5291 | 7.9894 | 8.6579 |
| covariance_top_not_mean | 1 | direct_coeff_sign | 0.9928 | 0.3755 | 1.0000 | 0.0000 | 1102.5291 | 7.9894 | 8.6579 |
| covariance_top_not_mean | 1 | direct_projected | 0.9928 | 0.3755 | 1.0000 | 0.0000 | 1102.5291 | 7.9894 | 8.6579 |
| isotropic_equal_eigs | 1 | raw_unsigned_q1 | -0.0046 | -0.0269 | -0.0707 | 0.5040 | -10.3407 | 1402.2347 | 0.0000 |
| isotropic_equal_eigs | 1 | signed_q1 | 0.3897 | 0.1714 | 0.3400 | 0.0000 | 561.0279 | 830.8660 | 0.0000 |
| isotropic_equal_eigs | 1 | direct_coeff_sign | 0.3897 | 0.1714 | 0.3400 | 0.0000 | 561.0279 | 830.8660 | 0.0000 |
| isotropic_equal_eigs | 1 | direct_projected | 0.3897 | 0.1714 | 0.3400 | 0.0000 | 561.0279 | 830.8660 | 0.0000 |
| k2_ambiguous_top_subspace | 2 | raw_unsigned_q1 | 0.0099 | 0.0270 | 0.0279 | 0.4993 | 5.1218 | 496.1502 | 0.0000 |
| k2_ambiguous_top_subspace | 2 | signed_q1 | 0.6581 | 0.2492 | 0.2496 | 0.0000 | 329.9004 | 171.3717 | 0.0000 |
| k2_ambiguous_top_subspace | 2 | direct_coeff_sign | 0.8940 | 0.3335 | 0.3353 | 0.0000 | 448.3612 | 52.9109 | 0.0000 |
| k2_ambiguous_top_subspace | 2 | direct_projected | 0.9942 | 0.3809 | 0.3826 | 0.0000 | 498.4020 | 2.8701 | 0.0000 |
| positive_collinear | 1 | raw_unsigned_q1 | -0.3333 | -0.3333 | -0.3333 | 0.6667 | -167.3858 | 669.5438 | -166.6665 |
| positive_collinear | 1 | signed_q1 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 502.1578 | 0.0002 | 499.9998 |
| positive_collinear | 1 | direct_coeff_sign | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 502.1578 | 0.0002 | 499.9998 |
| positive_collinear | 1 | direct_projected | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 502.1578 | 0.0002 | 499.9998 |
| random_sign_collinear | 1 | raw_unsigned_q1 | -0.0040 | 0.0480 | 0.0480 | 0.5020 | -0.2019 | 599.6089 | 0.0000 |
| random_sign_collinear | 1 | signed_q1 | 1.0000 | 0.3613 | 0.3613 | 0.0000 | 599.4070 | 0.0000 | 0.0000 |
| random_sign_collinear | 1 | direct_coeff_sign | 1.0000 | 0.3613 | 0.3613 | 0.0000 | 599.4070 | 0.0000 | 0.0000 |
| random_sign_collinear | 1 | direct_projected | 1.0000 | 0.3613 | 0.3613 | 0.0000 | 599.4070 | 0.0000 | 0.0000 |

## Matrix Cases

| Case | k | Update | cos vs SNGM | cos vs norm mom | cos vs polar | norm ratio vs polar | uphill | cum align | regret vs polar unit | mean-dir align |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| covariance_top_not_mean_polar | 1 | raw_unsigned_uv | -0.0000 | 0.0000 | -0.0000 | 0.5774 | 0.5000 | -0.0000 | 793.8566 | 0.0000 |
| covariance_top_not_mean_polar | 1 | signed_uv | 0.9895 | 0.3395 | 0.5774 | 0.5774 | 0.0000 | 1200.0000 | -406.1434 | -0.0000 |
| covariance_top_not_mean_polar | 1 | direct_uv_sum | -0.0000 | 0.0000 | -0.0000 | 0.5774 | 0.5000 | -0.0000 | 793.8566 | 0.0000 |
| covariance_top_not_mean_polar | 1 | direct_coeff_sign | 0.9895 | 0.3395 | 0.5774 | 0.5774 | 0.0000 | 1200.0000 | -406.1434 | -0.0000 |
| covariance_top_not_mean_polar | 1 | direct_projected | 0.9895 | 0.3395 | 0.5774 | 0.5774 | 0.0000 | 1200.0000 | -406.1434 | -0.0000 |
| equal_singular_values_basis_ambiguity | 2 | raw_unsigned_uv | -0.0044 | -0.0034 | -0.0017 | 0.5774 | 0.4907 | -3.2349 | 238.8767 | 0.0000 |
| equal_singular_values_basis_ambiguity | 2 | signed_uv | 0.4558 | 0.1816 | 0.1482 | 0.5774 | 0.0000 | 322.6638 | -87.0220 | 0.0000 |
| equal_singular_values_basis_ambiguity | 2 | direct_uv_sum | -0.0109 | -0.0252 | -0.0218 | 0.5774 | 0.4987 | -7.8309 | 243.4728 | 0.0000 |
| equal_singular_values_basis_ambiguity | 2 | direct_coeff_sign | 0.9013 | 0.3575 | 0.2916 | 0.5774 | 0.0000 | 638.1282 | -402.4864 | 0.0000 |
| equal_singular_values_basis_ambiguity | 2 | direct_projected | 0.9991 | 0.4024 | 0.3283 | 0.5774 | 0.0000 | 707.3551 | -471.7132 | 0.0000 |
| rank1_aligned_positive | 1 | raw_unsigned_uv | 0.3333 | 0.3333 | 0.1924 | 0.5774 | 0.3333 | 233.3029 | 170.7934 | 166.6651 |
| rank1_aligned_positive | 1 | signed_uv | 1.0000 | 1.0000 | 0.5773 | 0.5774 | 0.0000 | 699.9128 | -295.8164 | 499.9981 |
| rank1_aligned_positive | 1 | direct_uv_sum | 0.3333 | 0.3333 | 0.1924 | 0.5774 | 0.3333 | 233.3029 | 170.7934 | 166.6651 |
| rank1_aligned_positive | 1 | direct_coeff_sign | 1.0000 | 1.0000 | 0.5773 | 0.5774 | 0.0000 | 699.9128 | -295.8164 | 499.9981 |
| rank1_aligned_positive | 1 | direct_projected | 1.0000 | 1.0000 | 0.5773 | 0.5774 | 0.0000 | 699.9128 | -295.8164 | 499.9981 |
| rank1_random_sign | 1 | raw_unsigned_uv | -0.0427 | -0.1667 | -0.0962 | 0.5774 | 0.5213 | -32.0153 | 182.5644 | 0.0000 |
| rank1_random_sign | 1 | signed_uv | 1.0000 | 0.3587 | 0.2071 | 0.5774 | 0.0000 | 726.4996 | -575.9505 | 0.0000 |
| rank1_random_sign | 1 | direct_uv_sum | -0.0427 | -0.1667 | -0.0962 | 0.5774 | 0.5213 | -32.0153 | 182.5644 | 0.0000 |
| rank1_random_sign | 1 | direct_coeff_sign | 1.0000 | 0.3587 | 0.2071 | 0.5774 | 0.0000 | 726.4996 | -575.9505 | 0.0000 |
| rank1_random_sign | 1 | direct_projected | 1.0000 | 0.3587 | 0.2071 | 0.5774 | 0.0000 | 726.4996 | -575.9505 | 0.0000 |
| rank2_stable_singular_subspace | 2 | raw_unsigned_uv | 0.2764 | 0.2771 | 0.1924 | 0.5774 | 0.3333 | 301.7854 | 571.8910 | 138.6688 |
| rank2_stable_singular_subspace | 2 | signed_uv | 0.8296 | 0.8317 | 0.5773 | 0.5774 | 0.0000 | 903.2288 | -29.5523 | 416.0092 |
| rank2_stable_singular_subspace | 2 | direct_uv_sum | -0.1956 | -0.1958 | -0.2722 | 0.5774 | 0.3333 | -212.3544 | 1086.0308 | -98.0601 |
| rank2_stable_singular_subspace | 2 | direct_coeff_sign | 0.7018 | 0.6934 | 0.5776 | 0.5774 | 0.0000 | 764.1029 | 109.5736 | 346.5821 |
| rank2_stable_singular_subspace | 2 | direct_projected | 0.9993 | 0.9985 | 0.7988 | 0.5774 | 0.0000 | 1088.0078 | -214.3314 | 498.8331 |

## Pass/Fail Readout

- Positive collinear rank-1 cases are the intended degeneracy: signed direct updates approach SNGM/momentum-like directions after convergence.
- Raw unsigned leading vectors are not descent-safe; their uphill rate exposes sign convention failure.
- In covariance-top-not-mean cases, direct Oja follows high-variance covariance modes rather than the persistent mean/polar-momentum direction.
- In equal-eigenvalue or ambiguous-subspace cases, coefficient-sign and `U V^T` forms are basis-dependent and can trail projected updates badly.
- Treat any direct-leading-vector improvement in current-gradient alignment as geometry-only unless it also improves mean/objective alignment without sign failures.
