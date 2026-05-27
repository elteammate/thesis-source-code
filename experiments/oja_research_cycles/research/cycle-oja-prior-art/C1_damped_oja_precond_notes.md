# C1 Damped Oja/GHA Eigen-Preconditioning Notes

Manager: M1 Rawls  
Cycle: C1 `prior-art-bounds`  
Workspace: `/workspace/research/cycle-oja-prior-art`  
Access date: 2026-05-01  
Scope: bounded primary-source prior-art pass for damped low-rank Oja/GHA eigen-preconditioning with scalar or diagonal tail. No GPU, no optimizer training, no queue edits, no git.

## Decision Summary

The damped eigen-preconditioning branch is the only candidate worth carrying into C2, but only as a narrow state-semantics probe. The broad idea "low-rank covariance preconditioner plus damping/tail" is not novelty-safe. It is directly crowded by Oja-SON / Sketched Online Newton, Sketchy / Frequent Directions AdaGrad and Shampoo, CompAdaGrad, GGT, KFAC/EKFAC, Shampoo/SOAP, Natural GaLore, AdaGrad/RMSProp/Adam, and recent sparse-plus-low-rank adaptive OCO work.

Safe surviving frame:

> Test whether an optimizer whose adaptive memory is restricted to streaming Oja/GHA covariance eigenvectors and eigenvalue estimates, plus at most explicit scalar damping/tail state, has any mechanism-level advantage over known low-rank, diagonal, factored, and Woodbury preconditioners.

Promotion is blocked until C2 implements exact no-GPU equation/state baselines and shows the candidate is not just Oja-SON, Sketchy/FD, GGT, diagonal AdaGrad/RMSProp, SOAP/EKFAC, Natural GaLore, or SGD with a low-rank correction under another name.

## Candidate Equation Boundary

Let `g_t in R^d`, `Q_t in R^{d x k}` with `Q_t^T Q_t = I`, `y_t = Q_t^T g_t`, and `lambda_t in R^k_+`. A GHA-style state update is:

```text
y_t = Q_t^T g_t
Q_raw = Q_t + rho_t (g_t y_t^T - Q_t tril(y_t y_t^T))
Q_{t+1} = orth(Q_raw)
lambda_{t+1,i} = beta lambda_{t,i} + (1-beta) y_{t,i}^2
```

The branch under review is not projection-only. Its update family is:

```text
u_t = -eta [ Q_t diag(f(lambda_t)) Q_t^T g_t + tail_t(g_t, Q_t, lambda_t) ]
```

Relevant concrete tails/preconditioners:

```text
projected inverse-root:    -eta Q diag((lambda + eps)^(-1/2)) Q^T g
projected inverse:         -eta Q diag((lambda + eps)^(-1)) Q^T g
SGD residual tail:         -eta [Q diag(f(lambda)) Q^T g + tau (I - QQ^T)g]
ridge full-rank inverse:   -eta (alpha I + Q diag(lambda) Q^T)^(-1) g
ridge inverse-root:        -eta (alpha I + Q diag(lambda) Q^T)^(-1/2) g
diagonal tail:             -eta [Q diag(f(lambda)) Q^T g + D_t^{-1/2}(I - QQ^T)g]
```

For orthonormal `Q`, the scalar-ridge inverse has a closed form:

```text
(alpha I + Q Lambda Q^T)^(-1) g
= alpha^(-1) g + Q [diag((alpha + lambda)^(-1)) - alpha^(-1)I] Q^T g
```

This is useful for implementation, but it also makes the SGD-tail interpretation explicit: off-subspace coordinates receive a scalar `alpha^(-1)` step.

## Source-Backed Prior-Art Risk Map

| Threat | Source and update/state semantics | Risk to damped Oja preconditioning | Boundary if kept |
| --- | --- | --- | --- |
| Oja-SON / Sketched Online Newton | Luo et al., "Efficient Second Order Online Learning by Sketching", arXiv:1602.02202. SON sketches `A_t = alpha I + G_t^T G_t`; the update is `w_t - alpha^{-1}(g_t - S^T H S g_t)` in Algorithm 1. Its Oja sketch stores `t, Lambda, V, H`; Eq. 4 updates Oja eigenvectors/eigenvalues and forms `S_t = (t Lambda_t)^{1/2} V_t`. Source: https://arxiv.org/abs/1602.02202 and PDF lines for Oja update/experiments. | Closest equation-level threat. It already uses Oja eigenpairs to approximate a second-order preconditioner with scalar ridge and low-rank correction. | Only safe distinction is modern DL optimizer-state semantics: no ONS projection machinery, no exp-concavity assumptions, no extra `H` beyond closed-form scalar ridge, and no claim that Oja eigen-preconditioning itself is new. |
| Sketchy / FD AdaGrad and Shampoo | Feinberg et al., NeurIPS 2023, "Sketchy". Maintains FD sketch `Gbar_t` of `G_t = sum g_s g_s^T`, cumulative escaped mass `rho_{1:t}`, and uses `Gtilde_t = Gbar_t + rho_{1:t} I`; S-AdaGrad update is `x_t - eta Gtilde_t^{-1/2} g_t`. It extends the same escaped-mass construction to Shampoo. Source: https://arxiv.org/abs/2302.03764, https://openreview.net/forum?id=DeZst6dKyi. | Direct threat to low-rank covariance inverse-root plus isotropic tail, especially any "escaped mass" or residual-variance scalar. | Oja/GHA state must be distinguished from FD sketching. Do not call a residual scalar "escaped mass" unless explicitly framed as a Sketchy/FD analogue. |
| CompAdaGrad | Mehta et al., arXiv:1609.03319. It performs full-matrix AdaGrad in a low-dimensional subspace and diagonal AdaGrad in the complementary subspace via projectors `P` and `P_perp`; Eq. 4 adds a diagonal approximation on `P_perp G_t P_perp`. Source: https://arxiv.org/abs/1609.03319. | Direct prior for "low-rank/full-matrix in a subspace plus diagonal tail." | A diagonal tail breaks an Oja/GHA-only state claim unless the method is explicitly reframed as an Oja-subspace plus diagonal-AdaGrad hybrid. |
| GGT full-matrix adaptive regularization | Agarwal et al., ICML 2019. Uses a gradient-history window `G_t=[g_t,...,g_{t-r+1}]` and update `x_{t+1}=x_t - eta_t [(G_t G_t^T)^{1/2}+eps I]^{-1} grad`. The low-rank closed form includes an explicit off-subspace `eps^{-1}(I-UU^T)g` SGD-like tail. Source: https://proceedings.mlr.press/v97/agarwal19b.html / PDF. | Very strong threat to scalar-ridge inverse-root plus SGD tail. It also motivates forgetting for changing curvature. | Safe distinction requires no gradient-history matrix/window, no SVD of `G_t^T G_t`, and continuous Oja/GHA eigenpair state only. |
| AdaGrad / RMSProp / Adam | AdaGrad uses `H_t = delta I + G_t^{1/2}` or `delta I + diag(G_t)^{1/2}` with `G_t=sum g_s g_s^T`; Adam uses adaptive estimates of lower-order moments, with first and second moment EMAs. Sources: Duchi et al. JMLR 2011 https://jmlr.org/papers/v12/duchi11a.html; Kingma and Ba https://arxiv.org/abs/1412.6980. | Any diagonal tail with cumulative or EMA squared gradients is AdaGrad/RMSProp/Adam-family state. Any first-moment buffer breaks the no-Adam-memory claim. | Diagonal baselines are mandatory. The candidate may only preserve Oja/GHA-only semantics with fixed scalar damping or scalar-only residual statistics. |
| KFAC | Martens and Grosse, ICML 2015. Approximates layer Fisher blocks as Kronecker products and applies `A^{-1} ⊗ G^{-1}` to gradients; damping is central. Source: https://proceedings.mlr.press/v37/martens15.html. | Threatens "natural gradient / empirical Fisher preconditioning" framing and any per-layer matrix covariance claim. | Do not frame the method as a new natural-gradient approximation unless compared to KFAC/EKFAC. KFAC factors are not Oja/GHA-only state. |
| EKFAC | George et al., NeurIPS 2018, "Fast Approximate Natural Gradient Descent in a Kronecker-factored Eigenbasis". Tracks diagonal variance in a Kronecker-factored eigenbasis rather than parameter coordinates. Source: https://arxiv.org/abs/1806.03884. | Strong threat to "eigenbasis diagonal scaling" and "eigenvalue-corrected preconditioning." | Safe only if basis is streaming Oja/GHA over gradient covariance, not KFAC factors, and no general eigenbasis-diagonal variance is claimed novel. |
| SOAP / StEVE | SOAP shows Shampoo with `1/2` power is equivalent to Adafactor in the Shampoo eigenbasis and runs Adam in the preconditioner's eigenbasis; it continually updates second moments in the changing basis. Source: https://arxiv.org/abs/2409.11321. StEVE estimates moments in the Kronecker-factored eigenbasis. Source: https://openreview.net/forum?id=2KWZjdFwmh. | Any "Adam/RMSProp in Oja eigenbasis" framing is unsafe. | Do not use Adam moment state in the candidate. If added, rename as an eigenbasis-Adam baseline/hybrid, not Oja/GHA-only. |
| Natural GaLore / low-rank natural gradient | Natural GaLore applies inverse empirical FIM to low-rank gradients using Woodbury: `Fhat = lambda I + G G^T`, `gtilde = lambda^{-1}g - lambda^{-2}G z`, with `z` solving `(I + lambda^{-1}G^T G)z = G^T g`, then sends the result to Adam. Source: OpenReview PDF https://openreview.net/pdf?id=e0bTcdF29g. | Direct threat to Woodbury low-rank inverse and natural-gradient framing. | Oja/GHA variant cannot store gradient history `G` or pass through Adam if claiming Oja/GHA-only memory. |
| Sparse-plus-low-rank adaptive OCO | SLR-FTRL decomposes gradient preconditioning into sparse and low-rank components and combines structurally matched FTRL sub-algorithms. Source: https://openreview.net/forum?id=V0DfJ7DTyW. | Recent threat to "combine diagonal/sparse and low-rank adaptive preconditioning." | Treat diagonal-tail variants as hybrid adaptive preconditioners, not a clean Oja-only optimizer. |
| AdaGram / dynamic low-rank preconditioners | AdaGram maintains a low-rank full-matrix adaptive preconditioner along the optimization trajectory using matrix integrator methods. Source: https://arxiv.org/abs/2508.21106. | Current naming risk for "dynamic low-rank full-matrix adaptive optimizer." | Only cite as adjacent; exact overlap is weaker than GGT/Sketchy/Oja-SON unless candidate uses dynamic low-rank preconditioner language. |

## Closest Threats Ranked

1. **Oja-SON**: closest if update is `(alpha I + Q Lambda Q^T)^{-1}g` or an equivalent Woodbury/scalar-ridge correction using Oja eigenpairs.
2. **Sketchy / FD AdaGrad**: closest if update is inverse-root low-rank covariance plus isotropic escaped/residual tail.
3. **GGT**: closest if update is inverse-root low-rank covariance plus scalar off-subspace SGD tail, especially with finite-memory or decayed gradients.
4. **CompAdaGrad / SLR-FTRL**: closest if a diagonal or sparse tail is added to cover coordinates outside the Oja subspace.
5. **EKFAC / SOAP / StEVE**: closest if the method estimates per-mode variances in a moving eigenbasis or reintroduces Adam/RMSProp behavior.
6. **Natural GaLore / KFAC**: closest if the pitch shifts toward empirical-Fisher inverse, Woodbury natural gradient, or Kronecker curvature.

## Safe Naming And Framing

Recommended names for C2 artifacts:

- `GHA-EigenPrecond`
- `OjaEigenPrecond`
- `StreamingEigenstatePrecond`
- `DampedGHA-PrecondProbe`

Safe framing:

- "Oja/GHA eigenpair-state preconditioning probe."
- "The tested distinction is optimizer-state inventory, not the invention of low-rank covariance preconditioning."
- "Scalar damping and SGD residual tails are explicit baselines/tails, not novelty claims."
- "Diagonal or Adam tails are hybrid baselines and break the Oja/GHA-only claim."

Avoid:

- `Oja-SON`, unless intentionally reimplementing Oja-SON.
- `SketchyOja`, `Oja-FD`, or `EscapedMassOja`, unless directly comparing to Sketchy and acknowledging the analogy.
- `Oja-Shampoo`, `Oja-SOAP`, `Oja-KFAC`, `Oja-NaturalGradient`, `Natural Oja`, or `Oja-GaLore`.
- "new low-rank adaptive preconditioner", "new eigenbasis Adam", "new natural gradient", or "first online PCA preconditioner."

Publication-safe sentence if C2 survives:

> In this bounded source slice, the only potentially distinct claim is that the adaptive optimizer state is restricted to continuously updated Oja/GHA covariance eigenpairs, with explicit scalar damping/tail choices and no Adam-style moment buffers, FD sketch, gradient-history matrix, or Kronecker factors.

## State Inventory Boundary

### Core Oja/GHA-Only State

Counts as core:

- `Q`: orthonormal Oja/GHA eigenvectors per declared tensor/block.
- `lambda`: per-Oja-vector eigenvalue/score estimates from projected squared gradients.
- Oja/GHA learning-rate schedule scalars: `rho_t`, `beta_lambda`, `t`.
- Fixed scalar hyperparameters: `eta`, `alpha`, `eps`, clipping constants.
- Temporary per-step values: `y = Q^T g`, `Q_raw`, QR/R reorthogonalization outputs, current gradient.
- Closed-form scalar-ridge inverse or inverse-root computed from `Q`, `lambda`, and fixed scalars.
- Fixed SGD residual tail `tau(I-QQ^T)g` when `tau` is a hyperparameter and no tail history is stored.

### Near-Oja State

Still plausibly related, but cannot be sold as strict Oja/GHA-only without disclosure:

- Scalar residual variance or scalar total-gradient-variance accumulator, e.g. EMA of `||g||^2 - ||Q^T g||^2`.
- Scalar tail coefficient adapted from current residual energy.
- Oja reset/reheat detectors, scalar stress scores, eigengap trackers, or phase-change counters.
- Finite-memory or decayed Oja variants.
- A small `k x k` covariance in the Oja basis if used only to stabilize eigenvalue estimates.
- Woodbury inverse computed only from `Q`, `lambda`, and scalar ridge, with no stored gradient history.

### Breaks The Oja/GHA-Only Claim

Breaks strict state semantics:

- Adam first moment `m`, Adam/RMSProp second moment `v`, bias-correction state, or projected Adam states.
- Per-coordinate diagonal AdaGrad/RMSProp tail in parameter coordinates.
- FD/Sketchy buffer `B`, cumulative FD escaped mass as FD state, or any non-Oja sketch matrix.
- Gradient-history matrix/window `G`, Gram matrix `G^T G`, Cholesky factors over stored gradients, or GGT-style cyclic buffer.
- KFAC/Shampoo factors `A`, `G`, `L`, `R`, their eigensystems, or Kronecker-factored eigenbasis state.
- SOAP/StEVE-style moments in a moving eigenbasis.
- Momentum buffer used for update direction or sign orientation.
- Periodic SVD projectors from current/window gradients.
- Low-rank natural-gradient/Fisher state not reducible to `Q, lambda, scalar`.

## Tail And Damping Semantics

| Tail/damping form | Preserves Oja/GHA-only? | Prior-art risk | Required label |
| --- | --- | --- | --- |
| Fixed scalar ridge `alpha I` in `(alpha I + Q Lambda Q^T)^{-p}` | Yes, if `alpha` is a hyperparameter | Oja-SON, GGT | `scalar-ridge Oja eigen-preconditioner` |
| Fixed SGD residual tail `tau(I-QQ^T)g` | Yes, if `tau` is fixed | GGT scalar tail, projected-gradient ablations | `explicit SGD residual tail` |
| Scalar residual variance EMA | Near-Oja only | Sketchy escaped mass, RMSProp-like scalar norm | `scalar residual-memory hybrid` |
| Scalar "escaped mass" from Oja residual | Near-Oja only; do not borrow FD terminology casually | Sketchy/FD | `Oja residual-mass analogue`, not `escaped mass` |
| Diagonal AdaGrad tail `D_t = sum diag(g g^T)` | No | AdaGrad, CompAdaGrad | `Oja + diagonal AdaGrad hybrid` |
| Diagonal RMSProp tail `D_t = beta D_{t-1} + (1-beta)g^2` | No | RMSProp/Adam, SOAP if in eigenbasis | `Oja + RMSProp tail hybrid` |
| Adam tail or Adam in Oja basis | No | Adam, SOAP, StEVE, GaLore/Ori | `eigenbasis Adam baseline/hybrid` |
| FD escaped-mass tail `Gbar + rho I` | No for Oja/GHA-only | Sketchy | `Sketchy/FD baseline` |
| KFAC/Shampoo factors as tail | No | KFAC/Shampoo/SOAP | `factored preconditioner baseline` |
| Woodbury inverse from `Q,Lambda,alpha` only | Yes/near-Oja depending on implementation | Oja-SON | `closed-form ridge inverse` |
| Woodbury inverse from stored gradient matrix `G` | No | GGT, Natural GaLore | `gradient-history Woodbury baseline` |

## Exact C2 Baselines Before Promotion

C2 should implement these as no-GPU equation comparators on synthetic gradient streams and tiny CPU quadratic objectives before any optimizer training claim. Use identical gradient streams, learning-rate grids, damping grids, and tensor flattening/blocking.

### Candidate Family

```text
u_oja_p_tail = -eta [Q diag((lambda + eps)^(-p)) Q^T g + tau (I-QQ^T)g]
p in {1/2, 1}
tau in {0, 1, alpha^(-1), tuned scalar}
```

Also include exact ridge versions:

```text
u_oja_ridge_inv = -eta (alpha I + Q diag(lambda) Q^T)^(-1) g
u_oja_ridge_sqrt = -eta (alpha I + Q diag(lambda) Q^T)^(-1/2) g
```

### Mandatory Comparators

1. **SGD and projected SGD**

```text
u_sgd = -eta g
u_proj = -eta Q Q^T g
u_proj_tail = -eta [Q Q^T g + tau(I-QQ^T)g]
```

2. **Diagonal AdaGrad / RMSProp**

```text
A_t = A_{t-1} + g_t^2
u_adagrad = -eta g_t / (sqrt(A_t) + eps)

R_t = beta R_{t-1} + (1-beta) g_t^2
u_rmsprop = -eta g_t / (sqrt(R_t) + eps)
```

3. **Adam without claiming equivalence**

```text
m_t = beta1 m_{t-1} + (1-beta1)g_t
v_t = beta2 v_{t-1} + (1-beta2)g_t^2
u_adam = -eta mhat_t / (sqrt(vhat_t) + eps)
```

4. **Full covariance oracle, small `d` only**

```text
C_t = beta C_{t-1} + (1-beta) g_t g_t^T
u_full_p = -eta (C_t + alpha I)^(-p) g_t, p in {1/2, 1}
```

5. **Oja-SON-style scalar-ridge inverse**

```text
A_oja = alpha I + Q diag(lambda_scaled) Q^T
u_ojson = -eta A_oja^(-1) g
```

This may be algebraically identical to `u_oja_ridge_inv`; if so, label the candidate as Oja-SON-family rather than novel.

6. **Sketchy/FD AdaGrad**

```text
(rho_t, Gbar_t) = FD_update(Gbar_{t-1}, g_t g_t^T)
Gtilde_t = Gbar_t + rho_{1:t} I
u_sketchy = -eta Gtilde_t^(-1/2) g_t
```

7. **GGT / gradient-history low-rank inverse-root**

```text
G_t = [g_t, beta2 g_{t-1}, ..., beta2^(r-1) g_{t-r+1}]
u_ggt = -eta [(G_t G_t^T)^(1/2) + eps I]^(-1) g_t
```

8. **CompAdaGrad-style subspace plus diagonal complement**

Use the same `Q` as an intentionally favorable basis and also a random/frozen basis:

```text
P = QQ^T
A_low = sum (Q^T g_s)(Q^T g_s)^T
D_tail = diag(sum ((I-P)g_s)^2)
u_comp = -eta [Q(A_low + eps I)^(-1/2)Q^T g + D_tail^(-1/2)(I-P)g]
```

9. **KFAC/EKFAC/SOAP small-matrix analogues**

For matrix-shaped parameters, include:

```text
Shampoo: u = -eta (L + eps I)^(-1/4) G (R + eps I)^(-1/4)
EKFAC analogue: rotate into Kronecker/eigenbasis, scale by diagonal variances, rotate back
SOAP analogue: Adam/RMSProp second moments in the Shampoo eigenbasis
```

10. **Natural GaLore / Woodbury low-rank inverse**

For a stored gradient window `G_hist`:

```text
S = I + lambda^(-1) G_hist^T G_hist
z = solve(S, G_hist^T g)
u_natgalore = -eta [lambda^(-1)g - lambda^(-2)G_hist z]
```

This is a baseline only; using `G_hist` breaks the Oja/GHA-only state claim.

## Required Diagnostics

Log these before any training promotion:

- State inventory: tensor names, shapes, dtypes, bytes, update frequency; assert absence/presence of `m`, `v`, FD sketch, gradient history, Kronecker factors, SVD projectors.
- Update cosine matrix against all mandatory comparators:

```text
cos(u, v) = <u,v> / (||u|| ||v|| + eps)
```

- Scalar-fit residual:

```text
alpha_fit = <u_candidate, u_base> / (||u_base||^2 + eps)
rel_resid = ||u_candidate - alpha_fit u_base|| / (||u_candidate|| + eps)
```

- Tail dominance:

```text
tail_frac = ||tail_t|| / (||Q diag(f(lambda))Q^T g|| + ||tail_t|| + eps)
```

- Effective exponent fit: estimate whether candidate behaves like `lambda^0`, `lambda^-1/2`, `lambda^-1`, clipped inverse, or constant scalar.
- Residual energy: `||g - QQ^Tg||^2 / ||g||^2`.
- Eigenvalue health: `lambda_i`, eigengap, ordering violations, negative/NaN/inf values, clipping rate.
- Nonstationarity: principal angle to windowed covariance top-k, drift `||Q_tQ_t^T - Q_{t-1}Q_{t-1}^T||_F`, recovery time after synthetic covariance shifts.
- Cost: CPU wall-time/update, memory bytes, QR/GHA time, preconditioner application time, overhead ratio versus Adam/RMSProp and GGT/FD at matched `d,k`.
- Descent sanity on CPU quadratics: `g^T u < 0`, loss decrease for positive-definite quadratic, sensitivity to `alpha, eps, tau`.

## Stop Criteria Before Any GPU Or Optimizer Training

Stop or reframe as a known-method ablation if any condition holds:

- Median `|cos(u_candidate, u_baseline)| >= 0.99` and median scalar-fit `rel_resid <= 0.05` against Oja-SON, GGT, Sketchy/FD, diagonal AdaGrad/RMSProp, projected SGD, or SGD-tail comparator over non-burn-in windows.
- The best variant requires Adam `m/v`, per-coordinate RMSProp/AdaGrad tail, KFAC/Shampoo factors, FD sketch, or gradient-history `G`.
- Tail dominance median `tail_frac >= 0.8`; the result is mostly SGD or diagonal tail, not Oja eigen-preconditioning.
- The diagonal-tail hybrid beats scalar-tail variants, but scalar-tail variants do not beat diagonal AdaGrad/RMSProp on the same CPU tasks.
- Scalar-ridge inverse is algebraically identical to the Oja-SON comparator under the chosen scaling and no meaningful DL-specific state distinction remains.
- Oja/GHA eigenvalues are unstable: repeated ordering inversions, NaN/inf, or update clipping in more than 5% of post-burn-in steps on simple stationary streams.
- Nonstationary covariance-shift streams fail to recover top-k alignment within the predeclared window while GGT/FD/windowed baselines recover.
- Candidate wall-time overhead versus Adam/RMSProp is greater than 2x on CPU synthetic/tiny quadratic settings at target `k`, without a matching loss/progress advantage over exact full covariance oracle or GGT.
- C2 cannot implement at least SGD, diagonal AdaGrad/RMSProp, full covariance oracle, Oja-SON ridge inverse, Sketchy/FD, and GGT comparators. Without these, promotion would be uninterpretable.

## Literature Gaps And Negative Search Bounds

Searched in this pass:

- Oja-SON / Sketched Online Newton update semantics.
- Sketchy / Frequent Directions AdaGrad and Shampoo escaped-mass semantics.
- CompAdaGrad low-dimensional full-matrix plus diagonal complement.
- GGT low-rank inverse-root with scalar off-subspace tail.
- AdaGrad/RMSProp/Adam state semantics.
- KFAC/EKFAC, SOAP/StEVE eigenbasis moment scaling.
- Natural GaLore Woodbury inverse empirical Fisher.
- Recent sparse-plus-low-rank adaptive OCO and dynamic low-rank preconditioner work.

Not fully searched:

- Older adaptive filtering literature using GHA/PAST/RLS as a preconditioner.
- Non-English or unpublished optimizer repos using Oja naming.
- Full citation graph around Oja-SON, Ada-FD, RFD-SON, and older matrix-sketching adaptive methods.
- Recent 2026 optimizer preprints beyond targeted searches.
- Exact code behavior of SOAP/StEVE/Natural GaLore implementations.

Bounded negative result:

I did not find a primary source in this pass that cleanly matches "modern deep-learning optimizer whose only adaptive memory is plain Oja/GHA covariance eigenpairs plus fixed scalar damping." This is not novelty evidence strong enough for a claim; it only justifies a no-GPU C2 boundary/equivalence probe.

## Skeptic Objections

- The scalar-ridge inverse version is too close to Oja-SON. A reviewer can reasonably say the method is Oja-SON-style sketching repackaged for DL unless the state/use case distinction is exact and empirically meaningful.
- The inverse-root scalar-tail version is too close to GGT and Sketchy. Replacing the FD/window sketch with Oja/GHA may be an implementation tradeoff, not a conceptual contribution.
- A diagonal tail probably makes the useful method a CompAdaGrad/RMSProp hybrid. If the diagonal tail supplies most progress, the Oja state is decorative.
- EKFAC/SOAP/StEVE already occupy "scale gradients in an eigenbasis." Avoid eigenbasis-adaptive language unless baselines are present.
- Natural-gradient framing is dangerous. Oja covariance over gradients is an empirical-Fisher-like object, and Woodbury inverse variants invite KFAC/Natural GaLore comparisons immediately.
- Oja's stationarity assumption remains a live risk. Damping/tails can hide bad subspace tracking rather than fixing it.
- The most likely positive result is narrow: scalar tail prevents catastrophic off-subspace blindness while Oja eigenvalues help on synthetic ill-conditioning. That is useful for mechanism triage but not a training-method claim.

## C2 Handoff

Recommended C2 action: implement a CPU-only equation comparator suite for `DampedGHA-PrecondProbe` with `p in {1/2,1}`, scalar ridge/SGD tail variants, and the mandatory baselines above. Do not use GPU and do not train a neural optimizer until the state inventory, update-cosine, scalar-fit, tail-dominance, and cost gates pass.

Minimum artifact C2 should return:

- A table of candidate variants and exact state tensors.
- A table of median/max cosine and scalar-fit residual against each baseline.
- Tail-dominance and effective-exponent diagnostics.
- CPU wall-time and memory overhead.
- A stop/continue decision for scalar-tail Oja/GHA eigen-preconditioning only.
