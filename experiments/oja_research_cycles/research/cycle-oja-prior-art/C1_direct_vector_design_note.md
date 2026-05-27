# C1 Design Note: Direct Leading Oja Vector Updates

Manager: M1 Rawls  
Cycle: C1 `prior-art-bounds`  
Access date: 2026-05-01  
Basis: `/workspace/research/cycle-oja-prior-art/C1_direct_vector_rule_notes.md`  
Compute: no GPU, no training

## Summary

The projected/residual Oja branch is stopped. The remaining direct-vector rule is more novelty-fragile than eigenvalue preconditioning: using covariance top eigenvectors as update directions is easily confused with normalized gradient/momentum, sign methods, spectral descent, Muon/polar momentum, and principal-gradient methods. It should be treated as a CPU diagnostic branch until it survives strict cosine, sign, norm, and synthetic-task gates.

Safe narrow framing:

> A covariance-principal-direction step diagnostic: the update direction is the signed leading eigenvector or eigenvector combination of a streaming Oja/GHA estimate of gradient second moment, with no Adam EMA buffers, no periodic SVD, and explicit tests against normalized, sign, spectral, Muon, and principal-gradient baselines.

Preferred names: `CovTopDirStep`, `OjaPrincipalStep`, `GHA-PrincipalStep`. Avoid `Spectral Oja`, `Oja-Muon`, `Principal Gradient`, `EigenGrad`, or `Oja-GaLore`.

## Prior-Art Risks

| Threat | Source | Risk |
| --- | --- | --- |
| Normalized GD / block-normalized GD | [Block-normalized GD](https://arxiv.org/abs/1707.04822), [NGD saddle analysis](https://arxiv.org/abs/1711.05224) | If the Oja vector is aligned to current `g_t` and magnitude is fixed or `||g_t||`, the rule can become delayed normalized GD. |
| SNGM / normalized momentum | [SNGM](https://arxiv.org/abs/2007.13985) | `k=1` Oja can share the same line as normalized momentum under collinearity/slow rotation; sign source can hide momentum semantics. |
| signSGD / Signum | [signSGD](https://arxiv.org/abs/1810.05291) | Per-coordinate sign of `q`, `g`, or momentum can make the branch a covariance-smoothed sign method. |
| Spectral descent / SpecGD | [AISTATS spectral descent](https://proceedings.mlr.press/v38/carlson15.html), [Preconditioned spectral descent](https://proceedings.neurips.cc/paper/5795-preconditioned-spectral-descent-for-deep-learning), [spectral update analysis](https://arxiv.org/abs/2512.04299) | Matrix direct-vector rules using leading singular/eigen directions, polar factors, or nuclear scaling enter spectral-descent territory. |
| Muon / polar momentum | [Muon](https://arxiv.org/abs/2502.16982) | Matrix direct Oja can collapse to rank-1 or low-rank polar/orthogonalized momentum under sign/scale choices. |
| PGrad / principal gradients | [PGrad OpenReview](https://openreview.net/forum?id=CgCmwcfgEdH), [PGrad arXiv](https://arxiv.org/abs/2305.01134) | Direct principal directions as update directions already exist in a different setting; avoid "principal gradient" naming. |

Bounded negative result: the specialist did not find a primary source that exactly uses plain streaming Oja/GHA top eigenvectors of `E[g g^T]` as the only modern deep-learning optimizer memory and directly updates parameters along those eigenvectors. This is not proof of novelty.

## Candidate Rule Family

With `Q_t=[q_1,...,q_k]`, `Q_t^T Q_t=I`, `y_t=Q_t^T g_t`, and optional decayed `lambda_i`:

```text
u_coeff  = -eta * s_t * sign(q_1^T g_t) q_1
u_multik = -eta * s_t * sum_i a_i q_i
a_i in {sign(y_i), y_i/||y||, lambda_i^p sign(y_i), softmax(lambda)_i sign(y_i)}
s_t in {1, ||g_t||, ||Q_t^T g_t||, sqrt(lambda_1), ||g_t||/sqrt(lambda_1+eps)}
```

Signless `-q_1` is not a valid optimizer direction unless orientation is canonicalized; covariance eigenvectors are sign-invariant. The first variant worth testing is `u_coeff` with sign from the current gradient coefficient, not from a hidden momentum buffer.

## Required Degeneracy Checks

1. **State inventory.** Emit `Q`, `lambda`, detector/scalar state, bytes, and assert no Adam/RMSProp `m/v`, projected Adam state, gradient EMA used as update direction, full/window covariance, SVD, PAST/RLS, FD/Sketchy buffer.
2. **Cosine matrix.** Compare candidate update against `-g`, `-g/||g||`, EMA momentum, normalized momentum/SNGM, `-sign(g)`, `-sign(m)`, `-Q Q^T g`, `-Qy/||y||`, random/frozen PCA controls, and for matrices `polar(G)`, `polar(M)`, rank-1 SVD, and SpecGD-style polar/nuclear scaling.
3. **Scalar-fit test.** For each comparator `v`, fit `alpha=<u,v>/||v||^2`; flag degeneracy if median `||u-alpha v||/||u|| < 0.05` and median `|cos(u,v)| >= 0.99`.
4. **Sign-source test.** Compare `u_none=-q_1`, `u_g=-sign(q_1^Tg)q_1`, `u_m=-sign(q_1^Tm)q_1`, and continuity sign. Stop if only momentum-sign works.
5. **Covariance-top vs mean-gradient split.** Use `g_t=mu+a_t v+sigma eps` with `E[a_t]=0`; log `cos(q_1,v)`, `cos(q_1,mu)`, momentum alignment, descent probability, and expected progress to declared target.
6. **Matrix Muon/polar comparison.** For matrix streams, compare reshaped Oja update to `polar(G_t)`, `polar(M_t)`, and rank-1 `u_1v_1^T`; stop if it is rank-1 spectral descent or Muon under another scale.

## Synthetic CPU Tasks

1. **Spiked covariance with orthogonal mean.** `g_t=mu+a_t v+sigma eps`, with `mu ⟂ v`. Evaluate both ordinary mean-gradient reward `<u,-mu>` and hidden-mode reward `|<u,v>|`. Direct Oja is only promising if it separates from SNGM and wins the hidden-mode target; harm on mean-gradient reward is a major warning.
2. **Rare coherent bursts.** Common small gradients plus rare large bursts along `v`. Test whether Oja captures a useful rare direction faster than momentum without chasing arbitrary outliers. Stop if ordinary progress is negative after burn-in.
3. **Two-mode sign ambiguity.** `g_t=b_t v+c_t w+noise` with small mean in `b_t`. Test signless, current-gradient sign, and momentum sign. Kill signless unless descent probability is reliably above chance; kill novelty if momentum sign is required.
4. **Low-stable-rank matrix toy.** Linear regression matrix gradients with low stable-rank data. Compare direct vectorized Oja to GD, normalized GD, rank-1 SVD, full polar/SpecGD, Muon-style polar momentum, and SNGM. Keep only if it is not just rank-1 SVD/Muon and reaches at least 80% of rank-1 SVD one-step decrease.
5. **Nonstationary phase switch.** Switch covariance top direction from `v1` to `v2`. Do not promote unless recovery is within 2x of window-SVD or an accepted low-cost Oja-only reset/reheat policy is included.

## Stop Criteria

Stop or reframe as a baseline before optimizer training if any holds:

- Median update cosine `>=0.99` and scalar-fit residual `<0.05` against normalized GD, SNGM, signSGD/Signum, projection, rank-1 SVD/SpecGD, or Muon/polar momentum.
- Signless or continuity-sign variants have descent probability near chance, or useful behavior requires hidden momentum/EMA sign.
- On streams where `E[g]` is the true gradient, cumulative progress is more than 10% worse than normalized GD/SNGM after burn-in.
- Matrix version is just rank-1 spectral descent but slower or less stable.
- Covariance-switch recovery is more than 2x slower than window-SVD with no accepted low-cost reset/reheat fix.
- CPU optimizer-step overhead exceeds 2x Adam/SNGM on small tensors without a mechanism win.
- Any run uses Adam `m/v`, projected Adam state, SVD/window covariance, PAST/RLS, or FD/Sketchy buffers while labeled Oja/GHA-only.

## Gate Recommendation

C2/C3 should run only CPU diagnostics for this branch. No optimizer training and no GPU until a direct-vector variant passes state inventory, non-equivalence checks, a synthetic task with a predeclared reason covariance-top direction is useful for descent, and the nonstationary phase-switch sanity check. If these gates fail, stop the direct-vector branch and preserve it as a negative boundary: covariance top eigenvectors are useful diagnostics, not optimizer update directions.
