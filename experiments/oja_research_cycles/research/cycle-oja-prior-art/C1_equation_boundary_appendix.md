# C1 Appendix: Equation Boundary For Oja/GHA-Only Optimizer Claims

Manager: M1 Rawls  
Cycle: C1 `prior-art-bounds`  
Access date: 2026-05-01  
Basis: primary-source extraction in `/workspace/research/cycle-oja-prior-art/C1_equation_boundary_notes.md`  
Compute: no GPU, no training

## Boundary Summary

The novelty-safe claim is not "online Oja replaces SVD" or "low-rank covariance preconditioning." Those are already occupied. The remaining defensible claim is narrower:

> An Oja/GHA-only optimizer-state variant whose adaptive memory is limited to streaming covariance eigenvectors and optional eigenvalue estimates, with Adam-style EMA first/second moment buffers removed.

This claim remains bounded, not proven novel. It must be audited by state inventory and update-equivalence diagnostics before any training result is treated as evidence for a new optimizer.

## Equivalence-Threat Table

| Prior method | Source-linked update/state semantics | Matching conditions that collapse our candidate | Non-matching conditions | Novelty implication |
| --- | --- | --- | --- | --- |
| OSD | `W_{t+1}=W_t+P_t phi_t(S_hat_t)`, `S_hat_t=psi_t(S_hat_{t-1}, P_t^T grad L(W_t))`; projected-GD case `W_{t+1}=W_t-eps P_t P_t^T G_t`; `P_t` updated by online PCA objective. Source: [OSD arXiv:2408.12857](https://arxiv.org/abs/2408.12857), Algorithm 1, Sec. 3.1-3.2, Eq. 4-6. | Our update is just `-eta Q Q^T g`, or projected Adam/Lion in `Q`, with an online PCA-style `Q/P` update and projected optimizer state. | No Adam/Lion/projected optimizer state; Oja/GHA eigenvalues are stored and used directly; update is not merely projection. | Candidate rule 1 is not novelty-safe unless framed as OSD/Ori/GaLore-family ablation. |
| Ori / Oja++ | Projector update `Q <- QR((I + eta x_t x_t^T)Q)`; AdamW-with-Ori keeps `Q/P` plus low-rank Adam states `M_t,V_t`, updates `R_t=P_t^T G_t`, then AdamW in projected space. Source: [Ori OpenReview](https://openreview.net/forum?id=jKLvOzsMH7), Algorithm 1, Eq. 2, Appendix C Algorithm 2. | Oja/Oja++ tracks projector and low-rank AdamW moments `M,V` drive the step. | Oja/GHA eigenpairs are the only adaptive memory; no low-rank Adam moments or moment transfer. | Strongest modern DL threat to "Oja streaming projector"; still leaves a narrow "no Adam buffers" state-semantics claim. |
| GaLore | `Gtilde_t=P_t rho_t(P_t^T G_t Q_t)Q_t^T`, where projectors are periodic SVD top vectors and `rho_t` can be Adam. Source: [GaLore arXiv:2403.03507](https://arxiv.org/abs/2403.03507), Definition 3.6, Eq. 10, Eq. 12-13, Algorithm 2. | Same projected optimizer-state dynamics, with SVD-supplied projectors or equivalent subspace refresh. | Continuous Oja/GHA update; no low-rank Adam state; eigenvalue-preconditioned or direct eigenvector update. | "Low-rank projected optimizer memory" is crowded; claim must be SVD-free state semantics and update difference. |
| Sketchy / FD | Frequent-directions sketch `B_t` of `sum_s g_s g_s^T` plus escaped mass `rho`; S-AdaGrad uses `(B_t B_t^T + rho I)^(-1/2)g_t`; S-Shampoo sketches left/right covariances. Source: [Sketchy arXiv:2302.03764](https://arxiv.org/abs/2302.03764), Algorithms 1-3. | Candidate is only a low-rank covariance sketch/preconditioner, especially with diagonal/isotropic tail compensation. | State is specifically continuous Oja/GHA eigenvectors/eigenvalues, not FD; no escaped-mass tail unless explicitly added and named. | "O(dk) covariance sketch/preconditioner" is not novel. |
| Oja-SON | ONS uses `A_t=alpha I + sum_s (...) g_s g_s^T`; sketched version keeps Oja eigenvectors/eigenvalues and applies Woodbury inverse. Source: [Sketched Online Newton arXiv:1602.02202](https://arxiv.org/abs/1602.02202), Eq. 2, Algorithm 1, Algorithm 3, Eq. 4. | Oja eigenpairs of gradient covariance feed Newton/AdaGrad-style inverse preconditioning. | Modern nonconvex DL optimizer; no ONS projection machinery or extra `H/A_t` state; only Oja/GHA state. | Closest equation-level threat to eigenvalue-preconditioned Oja; claim should be modern DL optimizer-state semantics, not the primitive. |
| Shampoo | Matrix update keeps `L_t=L_{t-1}+G_tG_t^T`, `R_t=R_{t-1}+G_t^TG_t`, and applies `L_t^{-1/4}G_tR_t^{-1/4}`. Source: [Shampoo arXiv:1802.09568](https://arxiv.org/abs/1802.09568), Algorithm 1. | Candidate behaves like full/factored covariance-root preconditioning. | Low-rank continuous Oja/GHA state; no full axis covariances. | Do not claim covariance-root preconditioning novelty. |
| SOAP | Rotates gradient/momentum into Shampoo eigenbasis; keeps Adam-style `M,V` plus Shampoo covariances/eigenvectors. Source: [SOAP arXiv:2409.11321](https://arxiv.org/abs/2409.11321), Algorithm 3, Claim 1, Sec. 7.2. | Candidate is Adam/Adafactor in a covariance eigenbasis, or stores equivalent `M,V`. | No Adam `M,V`; no full/factored `L,R`; Oja/GHA eigenpair state is the entire adaptive memory. | "Adam in eigenbasis" is not novel. |
| Muon / normalized momentum | Muon: `M_t=mu M_{t-1}+grad`, `O_t=Newton-Schulz(M_t) approx U V^T`, update by polar/orthogonalized momentum. Normalized momentum/SNGM accumulates normalized gradients. Sources: [Muon technical report arXiv:2502.16982](https://arxiv.org/abs/2502.16982), Sec. 2.1, Eq. 1-2, Algorithm 1; [Muon blog](https://kellerjordan.github.io/posts/muon/); [SNGM PDF](https://cs.nju.edu.cn/lwj/paper/SCIS2023_SNGM.pdf), Eq. 7-9. | `k=1` or direct-vector update has cosine near 1 with normalized momentum/SNGM/Muon after sign and scale choices. | Direction comes from second-moment covariance PCA rather than first-moment accumulation; eigenvalue scaling changes norm; residual subspace energy is material. | Direct-leading-vector rule is fragile until cosine diagnostics show it is not normalized or orthogonalized momentum. |

## Recommended Names And Framing

Safe phrasing:

- "Oja/GHA-only optimizer state"
- "streaming covariance eigenstate optimizer"
- "adaptive memory limited to Oja/GHA eigenvectors and eigenvalues"
- "Adam-style EMA buffers removed"

Unsafe or high-risk phrasing:

- "first Oja optimizer for deep learning"
- "continuous Oja replaces SVD" as the central novelty claim
- "low-rank covariance preconditioner" as a novelty claim
- "Adam in an Oja eigenbasis" unless explicitly positioned as a SOAP/Shampoo comparison

Working names that keep the claim narrow: `OjaEigenState`, `GHA-Eigenstate`, or `Streaming Eigenstate Optimizer`. Avoid `Oja-GaLore` unless the implementation is intentionally an Ori/GaLore-family ablation.

## Diagnostics C2 Should Log

- State inventory per parameter group/layer: state tensor names, shapes, dtypes, bytes, and an assertion that no Adam `M,V` or projection-optimizer state exists in Oja/GHA-only runs.
- Update cosine matrix over time: candidate vs `Q Q^T g`, OSD/GaLore-style projected gradient, Ori-style projected Adam if implemented, normalized momentum/SNGM, Muon/polar update for matrices, and small-layer SOAP/Shampoo preconditioned update.
- Subspace residual: `||g - Q Q^T g||^2 / ||g||^2`; principal angles to instantaneous gradient SVD top-k and running-window covariance SVD top-k.
- Rank-1 degeneracy checks: `cos(q_t,g_t)`, `cos(q_t,ema_g_t)`, `q_t^T g_t`, sign flips, update norm, and whether rescaling alone explains the step.
- Eigenvalue behavior: `lambda_i`, ordering violations, eigengaps, condition number, decay schedule, clipping, and effective exponent (`lambda^-1`, `lambda^-1/2`, normalized, or other).
- Tail behavior: zero tail, SGD tail, diagonal tail, or escaped-mass-like tail; if any tail is added, compare explicitly against Sketchy/AdaGrad-family semantics.
- Cost: optimizer wall time, QR/GHA time, memory, and step throughput relative to AdamW, GaLore/OSD-style projection, and Muon on identical CPU or small-model settings.

## Next Literature Gaps

- Older adaptive-filtering and neural-network optimization papers using Oja, GHA, Sanger's rule, or online PCA as optimizer memory rather than representation learning.
- Ori revision trail, code, and any later accepted or withdrawn replacement.
- Oja++ primary theory, especially Allen-Zhu/Li-style block updates, to separate plain Oja/GHA from Oja++ projector claims.
- Low-rank momentum-state papers beyond GaLore/Ori/OSD, including MoFaSGD/subspace momentum and recent Muon-family variants such as Dion/NorMuon/Root-style methods.
- KFAC/E-KFAC/CASPR/MKOR variants for optimizer-in-curvature-eigenbasis analogues.
- Sketchy variants with diagonal or escaped-mass tails, because adding a tail fallback may erase the distinction from FD/AdaGrad-family methods.

## Gate Recommendation

C2 should not promote a training comparison until it can show, on no-GPU or cheap CPU probes, that the candidate has no hidden Adam-style moment buffers and its update is not equivalent by cosine/norm to OSD/Ori/GaLore projection, SOAP/Shampoo eigenbasis Adam, Oja-SON-style inverse preconditioning, or Muon/normalized momentum under the tested setting. If a variant fails this diagnostic gate, it should be renamed as a baseline/ablation rather than a novel optimizer.
