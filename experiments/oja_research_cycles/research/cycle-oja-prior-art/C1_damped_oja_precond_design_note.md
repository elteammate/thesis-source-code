# C1 Design Note: Damped Oja/GHA Eigen-Preconditioning

Manager: M1 Rawls  
Cycle: C1 `prior-art-bounds`  
Access date: 2026-05-01  
Basis: `/workspace/research/cycle-oja-prior-art/C1_damped_oja_precond_notes.md`  
Compute: no GPU, no training

## Summary

Projected/residual and direct-vector branches are stopped. The last branch worth a C2 probe is damped low-rank Oja/GHA eigen-preconditioning with explicit scalar damping or fixed SGD residual tail. The novelty-safe question is not whether low-rank covariance preconditioning is new; it is whether a strict state inventory using only streaming Oja/GHA eigenvectors/eigenvalues plus scalar damping can behave differently enough from Oja-SON, Sketchy/FD, GGT, AdaGrad/RMSProp, Shampoo/SOAP/EKFAC, Natural GaLore, and KFAC to justify any later optimizer work.

Safe name: `DampedGHA-PrecondProbe`, `OjaEigenPrecond`, or `StreamingEigenstatePrecond`. Avoid `Oja-SON`, `Oja-Shampoo`, `Oja-SOAP`, `Natural Oja`, `Oja-GaLore`, `SketchyOja`, or "new low-rank adaptive preconditioner."

## Candidate Boundary

With Oja/GHA state `Q_t`, eigenvalue estimates `lambda_t`, score `y_t=Q_t^T g_t`:

```text
u_t = -eta [Q_t diag(f(lambda_t)) Q_t^T g_t + tail_t]
f(lambda) in {(lambda+eps)^(-1/2), (lambda+eps)^(-1)}
```

Allowed scalar-tail variants:

```text
projected inverse-root:  -eta Q diag((lambda+eps)^(-1/2)) Q^T g
projected inverse:       -eta Q diag((lambda+eps)^(-1)) Q^T g
fixed SGD tail:          -eta [Q diag(f(lambda)) Q^T g + tau(I-QQ^T)g]
scalar ridge inverse:    -eta (alpha I + Q diag(lambda)Q^T)^(-1)g
scalar ridge inv-root:   -eta (alpha I + Q diag(lambda)Q^T)^(-1/2)g
```

For orthonormal `Q`, the scalar-ridge inverse is:

```text
(alpha I + Q Lambda Q^T)^(-1) g
= alpha^(-1)g + Q[diag((alpha+lambda)^(-1)) - alpha^(-1)I]Q^T g
```

That identity should be logged, because it exposes the off-subspace scalar SGD tail.

## Prior-Art Risks

| Threat | Source | Risk |
| --- | --- | --- |
| Oja-SON / Sketched Online Newton | [arXiv:1602.02202](https://arxiv.org/abs/1602.02202) | Closest match for Oja eigenpairs plus scalar-ridge inverse/Woodbury correction. |
| Sketchy / FD AdaGrad-Shampoo | [arXiv:2302.03764](https://arxiv.org/abs/2302.03764), [OpenReview](https://openreview.net/forum?id=DeZst6dKyi) | Direct threat to low-rank inverse-root covariance plus isotropic escaped/residual tail. |
| GGT | [ICML 2019](https://proceedings.mlr.press/v97/agarwal19b.html) | Low-rank gradient-history inverse-root with explicit off-subspace scalar tail. |
| CompAdaGrad / sparse-low-rank adaptive OCO | [CompAdaGrad](https://arxiv.org/abs/1609.03319), [SLR-FTRL](https://openreview.net/forum?id=V0DfJ7DTyW) | Low-rank/full-matrix subspace plus diagonal/sparse complement. |
| AdaGrad / RMSProp / Adam | [AdaGrad](https://jmlr.org/papers/v12/duchi11a.html), [Adam](https://arxiv.org/abs/1412.6980) | Any diagonal/EMA tail or first-moment buffer reclassifies the method. |
| KFAC / EKFAC | [KFAC](https://proceedings.mlr.press/v37/martens15.html), [EKFAC](https://arxiv.org/abs/1806.03884) | Natural-gradient and eigenbasis scaling baselines for layerwise curvature. |
| SOAP / StEVE | [SOAP](https://arxiv.org/abs/2409.11321), [StEVE](https://openreview.net/forum?id=2KWZjdFwmh) | Adam/RMSProp in an eigenbasis is already occupied. |
| Natural GaLore | [OpenReview PDF](https://openreview.net/pdf?id=e0bTcdF29g) | Woodbury inverse empirical-Fisher low-rank baseline, usually with gradient history and Adam. |

## State Inventory

Strict Oja/GHA-only:

- `Q`, `lambda`, Oja/GHA schedule scalars, fixed scalar `eta/alpha/eps/tau`, temporary `y=Q^Tg`, QR temporaries.
- Closed-form scalar-ridge inverse or inverse-root computed only from `Q`, `lambda`, and fixed scalars.
- Fixed SGD residual tail `tau(I-QQ^T)g` with no tail history.

Near-Oja, disclose explicitly:

- Scalar residual variance/tail accumulator.
- Scalar detector state, reset/reheat counters, eigengap/stress trackers.
- Decayed Oja variants or small `k x k` covariance in the Oja basis for eigenvalue stabilization.
- Woodbury inverse computed only from `Q`, `lambda`, and scalar ridge.

Breaks the Oja/GHA-only claim:

- Adam/RMSProp/AdaGrad `m/v` or per-coordinate diagonal tail.
- FD/Sketchy buffer, escaped-mass state as FD state, gradient-history matrix/window, GGT Gram/Cholesky state.
- KFAC/Shampoo factors, SOAP/StEVE eigenbasis moment state, Natural GaLore gradient-history Woodbury state.
- Periodic SVD projectors, projected Adam moments, momentum used for update direction.

## Tail/Damping Semantics

| Tail/damping | Claim status | Required label |
| --- | --- | --- |
| Fixed scalar ridge `alpha I` | Preserves strict claim | `scalar-ridge Oja eigen-preconditioner` |
| Fixed SGD residual `tau(I-QQ^T)g` | Preserves strict claim | `explicit SGD residual tail` |
| Scalar residual variance EMA | Near-Oja | `scalar residual-memory hybrid` |
| Oja residual "escaped mass" analogue | Near-Oja; Sketchy risk | avoid FD terminology unless comparing to Sketchy |
| Diagonal AdaGrad/RMSProp tail | Breaks strict claim | `Oja + diagonal AdaGrad/RMSProp hybrid` |
| Adam or eigenbasis Adam tail | Breaks strict claim | `eigenbasis Adam baseline/hybrid` |
| FD escaped mass | Breaks strict claim | `Sketchy/FD baseline` |
| KFAC/Shampoo factors | Breaks strict claim | `factored preconditioner baseline` |
| Woodbury from stored gradient history | Breaks strict claim | `GGT/Natural GaLore baseline` |

## Mandatory C2 Baselines

Before any promotion, C2 must run no-GPU equation comparators on identical gradient streams and tiny CPU quadratics:

- SGD, projected SGD, projected SGD plus fixed residual tail.
- Diagonal AdaGrad, RMSProp, and Adam.
- Full covariance oracle for small `d`: `(C_t + alpha I)^(-p)g`, `p in {1/2,1}`.
- Oja-SON-style scalar-ridge inverse using the same `Q/lambda/scaling`.
- Sketchy/FD AdaGrad inverse-root with isotropic tail.
- GGT gradient-history inverse-root with scalar off-subspace tail.
- CompAdaGrad-style low-rank subspace plus diagonal complement.
- Matrix-shaped Shampoo, EKFAC, SOAP analogues where applicable.
- Natural GaLore/Woodbury low-rank inverse as a baseline only.

Required diagnostics:

- State tensor table with names, shapes, dtypes, bytes, update frequency, and category.
- Update cosine matrix against all baselines.
- Scalar-fit residual `||u_candidate - alpha u_base|| / ||u_candidate||`.
- Tail dominance `||tail|| / (||low_rank|| + ||tail|| + eps)`.
- Effective exponent fit: `lambda^0`, `lambda^-1/2`, `lambda^-1`, clipped inverse, or scalar.
- Residual energy, eigengap/eigenvalue health, clipping/NaN rate.
- Nonstationary recovery on covariance-shift streams.
- CPU wall time, memory, QR/GHA time, and preconditioner application time versus Adam/RMSProp/GGT/FD.
- Descent sanity on positive-definite quadratics: `g^T u < 0` and actual loss decrease.

## Stop Criteria

Stop or reframe as a known-method ablation before GPU or optimizer training if:

- Median `|cos(candidate, baseline)| >= 0.99` and scalar-fit residual `<= 0.05` against Oja-SON, GGT, Sketchy/FD, diagonal AdaGrad/RMSProp, projected SGD, or SGD-tail comparator.
- The best variant requires Adam `m/v`, diagonal AdaGrad/RMSProp tail, KFAC/Shampoo factors, FD sketch, or gradient-history `G`.
- Tail dominance median is `>= 0.8`; the result is mostly SGD/diagonal tail.
- Diagonal-tail hybrid wins but scalar-tail variants do not beat diagonal AdaGrad/RMSProp.
- Scalar-ridge inverse is algebraically identical to Oja-SON under chosen scaling and no meaningful DL-specific state distinction remains.
- Eigenvalues are unstable: NaN/inf, repeated ordering failures, or clipping in more than 5% of post-burn-in stationary steps.
- Nonstationary covariance shifts fail while GGT/FD/windowed baselines recover.
- CPU overhead exceeds 2x Adam/RMSProp at target `k` without a matching mechanism win.
- C2 cannot implement the mandatory comparator set; promotion would be uninterpretable.

## Gate Recommendation

C2 should run a CPU-only equation comparator suite for `DampedGHA-PrecondProbe` with `p in {1/2,1}`, scalar ridge, and fixed SGD residual tail. No GPU and no neural optimizer training until state inventory, update-cosine/scalar-fit, tail-dominance, eigenvalue-stability, nonstationary recovery, and cost gates pass against the mandatory baselines.
