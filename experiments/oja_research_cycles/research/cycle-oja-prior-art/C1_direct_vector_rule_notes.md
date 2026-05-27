# C1 Direct-Leading-Oja-Vector Rule Notes

Access date: 2026-05-01. Scope: bounded prior-art and test-design note for the remaining candidate rule: use leading Oja/GHA covariance eigenvectors directly as the optimizer update direction, with magnitude from `||g_t||`, projected coefficients, or eigenvalue estimates. No GPU or training was run. This is not an exhaustive survey.

## Bottom Line

The direct-leading-vector branch is more novelty-fragile than the eigenvalue-preconditioning branch. It has no safe broad claim as "spectral descent", "normalized gradient", "principal gradient", or "online PCA optimizer." Those are already occupied by normalized/SNGM, signSGD/Signum, Muon/SpecGD, PGrad, OSD/Ori/GaLore, and Oja-SON-style covariance methods.

The only safe surviving frame is narrow:

> A covariance-principal-direction optimizer diagnostic: the update direction is the signed leading eigenvector(s) of a streaming Oja/GHA estimate of the gradient second moment, with no Adam EMA buffers and no periodic SVD, tested only after it is shown not to collapse by cosine, sign, and scaling to normalized gradient/momentum, sign methods, Muon/polar momentum, spectral descent, or PGrad-style principal-gradient aggregation.

Working names: `OjaPrincipalStep`, `GHA-PrincipalStep`, `CovTopDirStep`. Avoid `Spectral Oja`, `Oja-Muon`, `Principal Gradient`, `EigenGrad`, or `Oja-GaLore`.

## Prior-Art Risk Map

| Threat | Source-backed semantics | Why it threatens this branch | Boundary if kept |
| --- | --- | --- | --- |
| Normalized gradient descent / block-normalized GD | Yu et al. normalize each block gradient as `g_t^i = F_i'(x_t, xi_t) / ||F_i'(x_t, xi_t)||_2` and update `x_{t+1}=x_t - tau_t o g_t` ([arXiv:1707.04822](https://arxiv.org/abs/1707.04822), Alg. 1; local source `sec_algo.tex`). Murray et al. treat NGD as a natural GD modification and analyze saddle escape ([arXiv:1711.05224](https://arxiv.org/abs/1711.05224)). | If `q_t` is chosen by current `g_t` sign/alignment and magnitude is `||g_t||` or fixed, direct Oja can become a delayed or smoothed normalized-gradient direction. | Must show `cos(u_oja, g_t/||g_t||)` is not near 1 except in deliberately rank-1 streams, and that covariance-top-vs-mean-gradient tests separate it from normalized GD. |
| SNGM / normalized momentum | SNGM uses `u_{t+1}=beta u_t + g_t/||g_t||`, `w_{t+1}=w_t - eta u_{t+1}`; equivalently `w_{t+1}=w_t - eta g_t/||g_t|| + beta(w_t-w_{t-1})` ([arXiv:2007.13985](https://arxiv.org/abs/2007.13985), Sec. 4 / Alg. 1; local `scis_paper.tex`). | For `k=1`, Oja under slowly rotating or nearly collinear gradients may track the same line as normalized momentum, especially with sign from `q_t^T g_t`. | C2/C3 must compare against SNGM over the same stream and report update cosine, norm ratio, sign agreement, and lag. |
| signSGD / Signum | Signum with majority vote keeps `v_m <- (1-beta) g_m + beta v_m`, sends `sign(v_m)`, aggregates `sign(V)`, then updates `x <- x - eta(sign(V)+lambda x)`; `beta=0` gives signSGD ([arXiv:1810.05291](https://arxiv.org/abs/1810.05291), Alg. 1; local `algorithm/signumMajority.tex`). The same paper notes signSGD is an Adam special case when `beta1=beta2=epsilon=0`, yielding `-g/|g|`. | If the direct Oja update uses `sign(q_t)` or per-coordinate sign of an eigenvector, or if `q_t` becomes sparse/sign-like, the method risks being a sign method with covariance-smoothed sign source. | Include coordinate-sign agreement and `L1/L2` norm diagnostics against `sign(g_t)`, `sign(m_t)`, and `sign(q_t)`. |
| Spectral descent / SpecGD | Carlson et al. SSD applies a sharp operator; for matrices it takes the SVD of the gradient and replaces singular values with trace/nuclear-norm scaling; RBM algorithm updates `W <- W - alpha (||lambda||_1/MJ) A B^T` ([PMLR AISTATS 2015](https://proceedings.mlr.press/v38/carlson15.html); local PDF text). Preconditioned Spectral Descent states for `X=U diag(s) V^T`, the Schatten-infinity sharp operator is `X# = ||s||_1 U V^T` ([NeurIPS 2015](https://proceedings.neurips.cc/paper/5795-preconditioned-spectral-descent-for-deep-learning)). | Any matrix direct-vector rule using leading left/right singular/eigen directions, unit singular values, nuclear scaling, or polar factors becomes spectral descent or a low-rank approximation to it. | For matrix parameters, compare to `polar(G_t)`, rank-1 `u_1 v_1^T`, Muon `polar(M_t)`, and SpecGD `||G||_* polar(G) / L_op`. |
| Muon / polar momentum | Muon: `M_t = mu M_{t-1} + grad`, `O_t = Newton-Schulz(M_t) approx (M_t M_t^T)^(-1/2) M_t = U V^T`, `W_t = W_{t-1}-eta_t O_t` ([arXiv:2502.16982](https://arxiv.org/abs/2502.16982), Sec. 2.1; local `muon_moonlight.txt`). Recent theory treats Muon with Newton-Schulz as matching polar/SVD behavior up to constants ([arXiv:2601.19156](https://arxiv.org/abs/2601.19156)). Newton-Muon further uses `W <- W - eta msgn(G(ZZ^T)^-1)` where `msgn(X)=UV^T` ([arXiv:2604.01472](https://arxiv.org/abs/2604.01472)). | Direct Oja for matrices can be mistaken for orthogonalized momentum if the Oja vector pair tracks dominant singular directions of momentum/gradient and update magnitude is normalized. | Must show covariance-eigenvector source differs from first-moment/polar source; log `cos(vec(UV^T), update)` and `cos(vec(polar(M_t)), update)`. |
| When spectral updates help | Davis & Drusvyatskiy compare `Delta_GD ~ ||G||_F^2/||A||_op^2` vs `Delta_Spec ~ ||G||_*^2/||A||_F^2`; spectral is favored when nuclear rank `||G||_*^2/||G||_F^2` exceeds stable rank `||A||_F^2/||A||_op^2` ([arXiv:2512.04299](https://arxiv.org/abs/2512.04299), v2 Jan. 14 2026; local source `spectral_updates_extract/main.tex`). | Gives a strong current framework for direct spectral/polar update benefit. If our branch claims "leading eigenvector direction beats gradient" without this diagnostic, it is under-specified. | Synthetic tasks should include nuclear-rank/stable-rank diagnostics where applicable, but direct covariance-top-vector is not full SpecGD and should not claim SpecGD theory. |
| PGrad / principal gradients | PGrad constructs PCA directions from a sampled optimization trajectory, flips each eigenvector by a reference direction, and aggregates `pgrad = sum_{z=0}^k lambda_z ||rgrad||_2 / ||lambda[:k]||_2 * w_z`, then `theta^{t+1}=theta^t - gamma pgrad` ([OpenReview ICLR 2023](https://openreview.net/forum?id=CgCmwcfgEdH); [arXiv:2305.01134](https://arxiv.org/abs/2305.01134); local `pgrad_extract/files/030method.tex`). | This is a direct "principal directions as gradient direction" precedent, albeit from trajectory/domain covariance and Hessian/FIM approximation rather than online gradient covariance. | Do not use "principal gradient" naming. Compare direct Oja to PCA-of-gradient-trajectory baselines on toy streams. |
| OSD/Ori/GaLore/Sketchy/Oja-SON/SOAP/Shampoo | Covered in existing C1 notes. OSD/Ori/GaLore threaten online/projected low-rank optimizer state; Oja-SON threatens Oja covariance eigenpairs for inverse preconditioning; SOAP/Shampoo threaten eigenbasis preconditioning. | Direct rule is less overlapped than projected/residual Oja, but any use of `Q Q^T g`, projected Adam states, inverse eigenvalue preconditioning, or full/axis covariance moves into these branches. | Maintain state inventory and update taxonomy for every run. |

Negative searches in this bounded pass: no primary source was found that cleanly uses plain streaming Oja/GHA top eigenvectors of `E[g g^T]` as the only optimizer memory and directly updates parameters along those eigenvectors in modern deep learning. This absence is weak evidence only; searches included `"power method" optimizer "gradient covariance" eigenvector update direction`, `"principal direction" optimizer gradient covariance eigenvector`, `"EigenGrad" optimizer gradient eigenvector`, `"covariance" "top eigenvector" "gradient descent" optimizer`, and variants around spectral descent, principal gradients, sign, normalized momentum, and Muon.

## Candidate Rule Family To Test

Let `g_t in R^d`, Oja/GHA state `Q_t=[q_{t,1},...,q_{t,k}]`, `Q_t^T Q_t = I`, score `y_t = Q_t^T g_t`, optional decayed eigenvalues `lambda_{t,i}`.

Oja/GHA state update:

```text
y_t = Q_t^T g_t
Q_raw = Q_t + rho_t (g_t y_t^T - Q_t tril(y_t y_t^T))  # GHA form
Q_{t+1} = orth(Q_raw)                                  # QR/Oja-QR variant
lambda_{t+1,i} = beta lambda_{t,i} + (1-beta) y_{t,i}^2
```

Direct-leading-vector update variants:

```text
u_top       = - s_t q_{t,1}
u_coeff     = - s_t sign(q_{t,1}^T g_t) q_{t,1}
u_multik    = - s_t sum_{i=1}^k a_{t,i} q_{t,i}
a_{t,i}     in { sign(y_i), y_i/||y||, lambda_i^p sign(y_i), softmax(lambda)_i sign(y_i) }
s_t         in { eta, eta ||g_t||, eta ||Q_t^T g_t||, eta sqrt(lambda_1), eta ||g_t||/sqrt(lambda_1+eps) }
```

The only branch worth testing first is `u_coeff`/`u_multik` with explicit sign from the current gradient coefficient. A signless `-q_1` is not an optimizer direction unless eigenvector orientation is made deterministic; eigenvectors are unoriented and can flip without changing the covariance estimate.

## Mandatory Degeneracy Checks For C2/C3

All checks are CPU-only stream diagnostics. Run them before any optimizer training. Stop or rename as a baseline if the tested variant matches a known update under ordinary scaling.

### 1. State Inventory

For every variant, emit per parameter group:

- State tensors and bytes: `Q`, `lambda`, Oja step accumulators, detector scalars.
- Assert absent: Adam/RMSProp `m/v`, projected Adam states, gradient EMA used as update direction, full/window covariance, FD/Sketchy buffer, PAST/RLS inverse-correlation state, periodic SVD.
- Label if near-Oja rather than Oja-only: decayed AdaOja accumulator, detector-controlled Oja learning rate, stored `Q_prev`, non-scalar reset policies.

### 2. Direction Cosine Matrix

For each step/window compute:

```text
cos(a,b) = <a,b> / (||a|| ||b|| + eps)
```

Candidate update `u_oja` versus:

- `-g_t`, `-g_t/||g_t||`.
- Momentum: `m_t = beta m_{t-1} + (1-beta) g_t`; `-m_t`, `-m_t/||m_t||`.
- SNGM: `s_t = beta s_{t-1} + g_t/||g_t||`; `-s_t`, `-s_t/||s_t||`.
- signSGD/Signum: `-sign(g_t)`, `-sign(m_t)`.
- Projection: `-Q_t Q_t^T g_t`, `-Q_t y_t/||y_t||`.
- Matrix-only: `-polar(G_t)`, `-polar(M_t)`, rank-1 `-u_1 v_1^T`, SpecGD `-||G_t||_* polar(G_t)`.
- Random/frozen controls: random fixed `q_0`, frozen PCA vector from first window.

Kill or reframe if median `|cos(u_oja, comparator)| >= 0.99` over the non-burn-in window with norm ratio explained by a scalar fit.

### 3. Norm And Scalar-Fit Tests

For each comparator `v_t`, fit scalar `alpha_t = <u_t,v_t> / (||v_t||^2+eps)` and residual:

```text
rel_resid_t = ||u_t - alpha_t v_t|| / (||u_t|| + eps)
norm_ratio_t = ||u_t|| / (||v_t|| + eps)
```

Flag degeneracy if median `rel_resid < 0.05` and the scalar law matches one of:

- Constant learning-rate normalization: `||u_t|| ~= eta`.
- Gradient norm scaling: `||u_t|| ~= eta ||g_t||`.
- Projected norm scaling: `||u_t|| ~= eta ||Q_t^T g_t||`.
- Eigenvalue scaling: `||u_t|| ~= eta lambda_1^p` for `p in {-1/2, 0, 1/2, 1}`.

### 4. Sign-Source Tests

Because covariance eigenvectors are sign-invariant, direct update orientation is the main degeneracy risk.

Log four variants with identical `Q_t`:

```text
u_none  = -q_1                     # deterministic only if q_1 sign is canonicalized
u_g     = -sign(q_1^T g_t) q_1
u_m     = -sign(q_1^T m_t) q_1
u_prev  = -sign(q_1^T q_{1,t-1}) q_1  # continuity sign
```

Compare loss proxy / descent dot:

```text
descent_dot = <u, -g_t>
sign_agree_g = 1[sign_source == sign(q_1^T g_t)]
```

Stop if useful behavior requires `sign(q_1^T m_t)` or a hidden gradient EMA; that collapses into momentum semantics. Stop signless variants if `P(descent_dot > 0)` is near 0.5 on centered streams.

### 5. Covariance-Top Vs Mean-Gradient Split

Construct streams where covariance top eigenvector and mean gradient are independently controllable:

```text
g_t = mu + z_t
z_t = a_t v + sigma eps_t
E[a_t]=0, Var(a_t)=A^2, eps isotropic
```

Then:

- Mean-gradient direction: `mu/||mu||`.
- Covariance top direction: top eigenvector of `E[g g^T] = mu mu^T + A^2 vv^T + sigma^2 I`.
- If `A^2 >> ||mu||^2`, covariance top is `v`; if `||mu||^2 >> A^2`, it is `mu`.

Required metrics:

```text
cos(q_1, v), cos(q_1, mu), cos(m_t, mu), cos(sngm_t, mu)
descent probability P(<-sign(q^T g)q, -mu> > 0)
expected progress proxy E[<u_t, -mu>]
```

A direct covariance-top update is only interesting if it helps on a task where the objective's useful descent direction is tied to high-variance `v`, not just mean `mu`. On ordinary smooth objectives where `mu = E[g]` is the true gradient, stepping along covariance-top `v` can be actively wrong.

### 6. Matrix Muon/Polar Comparisons

For matrix streams `G_t in R^{m x n}`:

```text
M_t = beta M_{t-1} + G_t
U_oja = reshape(u_oja)
P_g = polar(G_t)
P_m = polar(M_t)
R1_g = u1(G_t) v1(G_t)^T
```

Log:

```text
cos(vec(U_oja), vec(P_g))
cos(vec(U_oja), vec(P_m))
cos(vec(U_oja), vec(R1_g))
rank_proxy = ||U_oja||_*^2 / ||U_oja||_F^2
```

Stop if the direct Oja update is rank-1 SpecGD/Muon under another sign/scale.

## CPU Synthetic Tasks Worth Running

These are not optimizer-training claims. They are mechanism probes to decide whether this branch deserves any later training.

### Task A: Spiked Covariance With Orthogonal Mean

Question: Can direct Oja intentionally follow a high-variance gradient mode that normalized momentum ignores?

Stream:

```text
d = 64
mu = e1 * m
v = e2
g_t = mu + a_t v + sigma eps_t
a_t ~ Rademacher(A)
eps_t ~ N(0, I/d)
choose A in {0.5, 2, 8}, m in {0.1, 1}
```

Baselines: normalized GD, SNGM, signSGD, direct Oja `u_g`, projected `Q Q^T g`, oracle covariance top, oracle mean.

Metric: direction tracking `cos(q_1,v)` and progress proxy to a declared target. Run two target definitions:

- Mean-descent target: reward `R_mu(u)=<u,-mu>`. Direct Oja should lose when `v orthogonal to mu`; that is a kill signal for ordinary optimization.
- Hidden-mode target: reward `R_v(u)=|<u,v>|` or descent on synthetic objective whose true gradient is `v` but observations have small mean bias `mu`. Direct Oja can win only here.

Decision rule: keep only if it cleanly separates from momentum (`median |cos(u_oja,u_sngm)| < 0.8`) and wins the hidden-mode target by at least 25% over SNGM without claiming relevance to ordinary gradient descent. Kill for optimizer training if it loses or is harmful under `R_mu`.

Failure mode: covariance tracks noise amplitude, not useful descent; sign from `q^T g` gives zero mean progress when coefficient signs are symmetric.

### Task B: Rare Large Coherent Bursts

Question: Does Oja capture a rare but coherent direction faster than first-moment methods whose mean is diluted?

Stream:

```text
d = 128
useful direction v=e1
common small gradients: g_t = mu_c + sigma eps_t, probability 0.95
rare bursts: g_t = B v + sigma eps_t, probability 0.05
set mu_c orthogonal or weakly anti-aligned with v
```

Baselines: SNGM, EMA momentum, signSGD, random fixed vector, Oja with and without coefficient sign.

Metric: time to `cos(q_1,v)>0.9`; cumulative hidden-mode reward `sum |<u_t,v>|`; ordinary progress `sum <u_t,-E[g]>`.

Decision rule: keep only if Oja reaches `cos(q_1,v)>0.9` at least 2x faster than momentum reaches `cos(m,v)>0.9` and does not require using future labels or hidden target signs. Stop if ordinary progress is negative for more than 10% of steps after burn-in.

Failure mode: top covariance is an outlier detector; it may chase rare noise bursts rather than a descent direction.

### Task C: Two-Mode Sign Ambiguity

Question: Is the sign-source rule enough to make covariance eigenvectors into descent directions?

Stream:

```text
g_t = b_t v + c_t w + sigma eps_t
b_t ~ N(delta, A^2), c_t ~ N(0, C^2)
v,w orthogonal
vary delta/A from 0 to 1
```

Baselines: `u_none`, `u_g`, `u_m`, SNGM, normalized GD.

Metric: `P(<u,-E[g]> > 0)`, sign flip rate, `cos(q_1,v)`, `cos(q_1,w)`.

Decision rule: kill signless rule unless it has deterministic canonicalization and descent probability `>0.75` when `delta/A >= 0.25`. Kill momentum-sign rule as novel branch if it is the only successful sign source.

Failure mode: eigenvectors are unoriented; top covariance can be correct while the update direction is a coin flip.

### Task D: Low-Stable-Rank Matrix Toy For Spectral Comparisons

Question: Is direct Oja anything other than rank-1 spectral descent or Muon?

Task:

```text
min_W 0.5/n ||W A - Y||_F^2
A in R^{r x n} low stable rank via A = spike + noise
Y = W_star A
stream minibatch gradients G_t = (W A_b - Y_b) A_b^T / b
```

Candidate: Oja over vectorized `G_t`, reshape top `q_1` to matrix update; coefficient sign from `<q_1, vec(G_t)>`.

Baselines: GD, normalized GD, rank-1 SVD update `u1 v1^T`, full SpecGD/polar, Muon-style polar momentum, SNGM over vectorized gradients.

Metrics: one-step loss decrease, update cosine matrix, `nr(G)` vs `st(A)`, wall time on CPU.

Decision rule: keep only if direct Oja has median cosine `<0.9` against rank-1 SVD, polar gradient, and polar momentum, while achieving at least 80% of rank-1 SVD's one-step decrease. If it only matches rank-1 SVD, rename as an online rank-1 spectral-descent approximation.

Failure mode: vectorized covariance top does not respect matrix left/right geometry and underperforms rank-1 SVD/Muon at the same CPU scale.

### Task E: Nonstationary Phase Switch Sanity

Question: Does direct Oja fail immediately under phase changes already seen to hurt plain Oja?

Stream:

```text
phase 1 top covariance v1 for 1000 steps
phase 2 top covariance v2 orthogonal for 1000 steps
optional mean mu fixed or switches independently
```

Baselines: decreasing-gain Oja, constant-step Oja, window SVD oracle, SNGM.

Metrics: recovery time to `cos(q_1,v2)>0.9`, wrong-direction progress, false/stale sign rate.

Decision rule: do not send to optimizer training unless recovery is within 2x of window-SVD on this toy or the method has an explicit low-cost reset/reheat mechanism already accepted by C1/C2.

Failure mode: Oja state is stale; direct vector update turns stale covariance into wrong optimizer steps.

## Stop Criteria Before Optimizer Training

Kill or reframe the direct-leading-vector branch before GPU training if any of the following hold:

- Equivalence: median update cosine `>=0.99` and scalar residual `<0.05` against normalized GD, SNGM, Signum/signSGD, projection `Q Q^T g`, rank-1 SVD/SpecGD, or Muon/polar momentum on relevant toy streams.
- Sign failure: signless or continuity-sign variants have descent probability near chance; successful variants require hidden momentum/EMA sign.
- Mean-gradient harm: on streams where `E[g]` is the declared true gradient, cumulative progress is worse than normalized GD/SNGM by more than 10% after burn-in.
- Matrix collapse: vectorized Oja top direction is just rank-1 spectral descent but slower or less stable.
- Nonstationarity: recovery after a covariance switch is more than 2x slower than window-SVD and no accepted Oja-only reset/reheat mechanism fixes it.
- Cost: CPU optimizer-step overhead is more than 2x Adam/SNGM on small tensors without a clear mechanism win.
- State contamination: any run uses Adam `m/v`, projected Adam states, window covariance/SVD, PAST/RLS, or FD/Sketchy buffers while being labeled Oja/GHA-only.

## Skeptic Objections

- Covariance top is not a descent direction. `E[g g^T]` tracks energy, including noise and curvature-induced oscillation; ordinary optimization descends along `E[g]`.
- Eigenvector sign is arbitrary. Any useful direct update needs an external sign source, and that source can quietly become the real optimizer memory.
- The closest useful matrix version is probably already spectral descent/Muon. If the method needs polar factors or left/right singular geometry, vectorized Oja is the wrong abstraction.
- PGrad already uses principal directions directly as updates in a different setting. The branch must not claim the principal-direction update idea.
- Oja's stationarity assumption remains live. Direct use of stale eigenvectors is more dangerous than projected-gradient use because it can step even when current gradient has low coefficient in the tracked subspace.
- Toy wins may be target-selection artifacts. If the synthetic reward defines the high-variance mode as useful, Oja will look good by construction; C2 must separately show why that mode corresponds to descent in a real loss.

## Literature Gaps

- Older neural-network/adaptive-filtering papers may contain direct PCA/Oja update-direction optimizers not found in this bounded search.
- Recent Muon variants beyond the checked sources could include low-rank or covariance-shaped polar approximations closer to direct Oja.
- Need a deeper search for "principal gradients" outside domain generalization and continual learning.
- Need theory separating covariance-top directions from first-moment directions under stochastic gradients from an actual loss, not arbitrary streams.

## Stage-2 Handoff

C2/C3 should implement only the CPU diagnostic suite above. No optimizer training and no GPU until one direct-vector variant survives:

1. State inventory passes Oja/GHA-only constraints.
2. Cosine/norm/sign tests show non-equivalence to normalized, sign, projected, spectral, and Muon baselines.
3. At least one synthetic task has a predeclared reason why covariance-top is useful for descent, not just high variance.
4. Nonstationary toy does not immediately fail, or an accepted low-cost reset/reheat policy is included.

If those gates fail, stop this branch and preserve the result as a negative boundary: direct covariance eigenvectors are at best a diagnostic or a baseline, not a candidate optimizer update rule.
