# Low-Rank Tail Preconditioner Probe

CPU-only deterministic toy probe for damped low-rank Oja eigen-preconditioning with scalar/diagonal tails and matrix Kronecker factors.

## Key Results At alpha=0.5, eps=1e-8

| Case | Rule | Cosine vs full oracle | Norm ratio | Rel update error | Tail fraction | Progress ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| vector_lowrank_isotropic_tail | scalar tail | 1.000000 | 1.000000 | 0.000000 | 0.944117 | 1.000000 |
| vector_diagonal_anisotropic_tail | scalar tail | 0.810770 | 0.797817 | 0.585508 | 0.959980 | 0.984647 |
| vector_diagonal_anisotropic_tail | diagonal tail | 1.000000 | 1.000000 | 0.000000 | 0.974717 | 1.000000 |
| matrix_separable_rank1 | Kronecker scalar tails | 1.000000 | 1.000000 | 0.000000 | n/a | n/a |
| matrix_separable_rank2 | Kronecker scalar tails | 1.000000 | 1.000000 | 0.000000 | n/a | n/a |
| matrix_nonseparable_marginal_mismatch | marginal Kronecker | 0.993795 | 0.283756 | 0.718698 | n/a | n/a |

## Near-Zero Damping

| alpha | eps | any nonfinite | any norm explosion | max abs finite coefficient |
| ---: | ---: | --- | --- | ---: |
| 0.25 | 0e+00 | True | False | 3162.277660 |
| 0.25 | 1e-08 | False | False | 100.000000 |
| 0.25 | 1e-04 | False | False | 10.000000 |
| 0.50 | 0e+00 | True | False | 1.000e+07 |
| 0.50 | 1e-08 | False | False | 1.000e+04 |
| 0.50 | 1e-04 | False | False | 100.000000 |
| 1.00 | 0e+00 | True | True | 1.000e+14 |
| 1.00 | 1e-08 | False | False | 1.000e+08 |
| 1.00 | 1e-04 | False | False | 1.000e+04 |

## Matrix Alpha Labels

- `alpha=0.25`: Shampoo-style per side / low-rank Shampoo or S-Shampoo.
- `alpha=0.5`: SOAP-like or factor-RMS scaling.
- `alpha=1.0`: Oja-SON/sketched-Newton-like inverse or factored inverse.

At `alpha=0.5`, rank-1 top component scaling was `0.200000` for `matrix_separable_rank1`; rank-2 component scaling was `0.083333, -0.200000, 0.050000, 0.375000` for `matrix_separable_rank2`.

## Online Oja vs True Oracle

| alpha | eps | mean cosine | mean norm ratio | mean rel error | mean tail fraction | progress ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.25 | 0e+00 | 0.982435 | 1.019303 | 0.204612 | 0.653101 | 1.019346 |
| 0.25 | 1e-08 | 0.982435 | 1.019303 | 0.204612 | 0.653101 | 1.019346 |
| 0.25 | 1e-04 | 0.982452 | 1.019328 | 0.204531 | 0.653084 | 1.019353 |
| 0.50 | 0e+00 | 0.893295 | 0.994606 | 0.492994 | 0.824300 | 1.046495 |
| 0.50 | 1e-08 | 0.893295 | 0.994606 | 0.492994 | 0.824300 | 1.046495 |
| 0.50 | 1e-04 | 0.893445 | 0.994831 | 0.492743 | 0.824276 | 1.046544 |
| 1.00 | 0e+00 | 0.549857 | 0.629967 | 0.885603 | 0.974666 | 1.032108 |
| 1.00 | 1e-08 | 0.549857 | 0.629967 | 0.885603 | 0.974666 | 1.032108 |
| 1.00 | 1e-04 | 0.550389 | 0.630879 | 0.885384 | 0.974656 | 1.032526 |

## Known-Baseline Mapping For C2

- `projected_only`: OSD/Ori/GaLore projection ablation.
- `scalar_tail alpha=1/2`: Sketchy/S-AdaGrad-like low-rank + escaped-mass preconditioner if state semantics match.
- `diagonal_tail alpha=1/2`: diagonal RMS/AdaGrad tail baseline.
- `matrix alpha=1/4`: low-rank Shampoo/S-Shampoo.
- Eigenbasis Adam/RMS with `M,V`: SOAP-family, not Oja-only.
- `alpha=1`: Oja-SON/sketched Newton-like inverse.
- `k=1 alpha=1/2` aligned with `g`: normalized gradient.

## Decision

Worth testing only if a finite-damping Oja-only variant is not equivalent to the listed baselines and beats projected-only plus diagonal/RMS tails on toy quadratic progress.
