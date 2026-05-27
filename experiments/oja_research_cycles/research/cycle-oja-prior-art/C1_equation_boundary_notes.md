# C1 Equation Boundary Notes: Oja/GHA-Only Optimizer Claim

Manager: M1 Rawls  
Cycle: C1 `prior-art-bounds`  
Access date: 2026-05-01  
Scope: bounded primary-source equation check. No GPU, no training.  
Question: which prior art matches or threatens a deep-learning optimizer whose only optimizer memory is continuous Oja/GHA state over gradient covariance eigenpairs, updated in about `O(dk)`, with no Adam-style first/second EMA buffers.

## Source Map And Update Semantics

| Method | Primary source location | Compact update/state semantics | Boundary for our candidate |
| --- | --- | --- | --- |
| OSD, Online Subspace Descent | Liang et al., NeurIPS 2024 / arXiv:2408.12857, Algorithm 1, Sec. 3.1-3.2, Eq. (4)-(6), https://arxiv.org/abs/2408.12857 | Keeps projection `P_t` and a low-rank optimizer state `S_hat_t`. Generic form: `W_{t+1}=W_t+P_t phi_t(S_hat_t)`, `S_hat_t=psi_t(S_hat_{t-1}, P_t^T grad L(W_t))`. Projected-GD case: `W_{t+1}=W_t-eps P_t P_t^T G_t`. Updates `P_t` by one optimizer step on online PCA objective `L_G(P)=||PP^T G_t/||G_t|| - G_t/||G_t||||^2 + lambda ||P^T P-I||^2`; if `OptimizerP=Adam`, there is also projection-optimizer state `S^P_t`. | Direct threat to "continuous online PCA projector instead of SVD" and candidate rule 1. Not the same as Oja/GHA-only memory if our method has no `S_hat_t`, no `S^P_t`, stores covariance eigenvalues, and uses eigenpairs directly as the optimizer memory. |
| Ori / Oja++ | Luo et al., OpenReview ICLR 2026 desk-rejected submission, Algorithm 1, Eq. (2), Appendix C Algorithm 2, https://openreview.net/forum?id=jKLvOzsMH7 and PDF https://openreview.net/pdf/49d103e102156158757966b40513c0efaf9c469e.pdf | Projector update: `Q <- QR((I + eta x_t x_t^T) Q)` in Eq. (2). Algorithm 1 uses `Q_init=rho Q + (1-rho) Randn`, blockwise Oja++, and inner step `Q <- Q + eta G_sub (G_sub^T Q)`. AdamW-with-Ori stores `Q/P` plus low-rank Adam states `M_t,V_t`, projects `R_t=P_t^T G_t`, updates `M_t=beta1 M_{t-1}+(1-beta1)R_t`, `V_t=beta2 V_{t-1}+(1-beta2)R_t^2`, and applies `Gtilde_t=gamma P_t (Mhat_t/(sqrt(Vhat_t)+eps))`. | Strongest direct threat to any "Oja-style streaming projector for low-rank LLM training" claim. It is not Oja/GHA-only because Adam first/second moments remain central optimizer memory. |
| GaLore | Zhao et al., ICML 2024 / arXiv:2403.03507v2, Definition 3.6, Eq. (10), Eq. (12)-(13), Algorithm 2, https://arxiv.org/abs/2403.03507 | General rule: `Gtilde_t = P_t rho_t(P_t^T G_t Q_t) Q_t^T`, where `rho_t` can be Adam. Projectors come from periodic SVD of current gradient: `G_t=U S V^T`, `P_t=[u_1,...,u_r]`, `Q_t=[v_1,...,v_r]`. Algorithm 2 one-sided Adam stores low-rank `M_t,V_t`, reuses `P_t` between SVD refreshes, projects `R_t=P_t^T G_t`, Adam-updates `R_t`, projects back `Gtilde_t=alpha P_t N_t`. | Makes low-rank projected optimizer-state memory crowded. Does not cover continuous Oja/GHA state, but our projected-gradient variant collapses to GaLore when `P_t` is supplied by SVD and the same low-rank Adam state is used. |
| Sketchy / FD | Feinberg et al., NeurIPS 2023 / arXiv:2302.03764v2, Algorithm 1 FD-update, Algorithm 2 S-AdaGrad, Algorithm 3 S-Shampoo, https://arxiv.org/abs/2302.03764 | FD keeps sketch `B_t in R^{d x l}` of running covariance `G_t=sum_s g_s g_s^T`, with escaped mass `rho_{1:t}`. S-AdaGrad: `(rho_t,Gbar_t)=FD-update(Gbar_{t-1}, g_t g_t^T)`, `Gtilde_t=Gbar_t+rho_{1:t} I`, `y_{t+1}=x_t-eta Gtilde_t^{-1/2} g_t`. S-Shampoo sketches `G_t G_t^T` and `G_t^T G_t`, then updates `X_{t+1}=X_t-eta Ltilde_t^{-1/4} G_t Rtilde_t^{-1/4}`. | Threatens "low-rank covariance sketch/preconditioner with `O(dk)` memory." Non-match if our state is specifically continuous Oja/GHA eigenvectors/eigenvalues rather than FD plus isotropic escaped-mass compensation. |
| SON / Oja-SON | Luo et al., NeurIPS 2016 / arXiv:1602.02202, Eq. (2), Algorithm 1, Algorithm 3, Eq. (4), https://arxiv.org/abs/1602.02202 | Online Newton uses `A_t=alpha I + sum_s (sigma_s+eta_s) g_s g_s^T`; sketched version keeps `S_t` so `A_t approx alpha I + S_t^T S_t`, with Woodbury inverse. Oja sketch state: eigenvectors `V_t`, eigenvalues `Lambda_t`, `H`; update `Lambda_t=(I-Gamma_t)Lambda_{t-1}+Gamma_t diag(V_{t-1} ghat_t)^2`, `V_t <-orth V_{t-1}+Gamma_t V_{t-1} ghat_t ghat_t^T`; sketch `S_t=(t Lambda_t)^{1/2} V_t`. | Closest older equation-level threat to "Oja eigenpairs of gradient covariance as optimizer memory." Non-match: OCO/second-order ONS with projection and `H`, not a modern DL optimizer replacing Adam buffers; still a serious preconditioning prior. |
| Shampoo | Gupta et al., ICML 2018 / arXiv:1802.09568, Algorithm 1 matrix case, https://arxiv.org/abs/1802.09568 | For `W in R^{m x n}`, keeps full axis covariances `L_t=L_{t-1}+G_t G_t^T`, `R_t=R_{t-1}+G_t^T G_t`; update `W_{t+1}=W_t-eta L_t^{-1/4} G_t R_t^{-1/4}`. General tensor case keeps one preconditioner per tensor dimension. | Threatens covariance-root/eigenbasis preconditioning claims, but not low-rank Oja/GHA state or "only Oja state" semantics. |
| SOAP | Vyas et al., arXiv:2409.11321, Algorithm 3, Claim 1, Sec. 7.2, https://arxiv.org/abs/2409.11321 | Maintains `L,R,Q_L,Q_R,M,V` per matrix. Rotate gradient `G'=Q_L^T G Q_R`; momentum `M=beta1 M+(1-beta1)G`, rotate `M'=Q_L^T M Q_R`; Adam second moment in rotated basis `V=beta2 V+(1-beta2)(G' o G')`; update `N=Q_L (M'/(sqrt(V)+eps)) Q_R^T`; update `L=beta2 L+(1-beta2)GG^T`, `R=beta2 R+(1-beta2)G^T G`, refresh eigenvectors periodically. | Makes "Adam in a covariance eigenbasis" non-novel. Non-match if our method does not store Adam `M,V` or full/factored `L,R`, and uses Oja/GHA eigenpairs as the entire adaptive state. |
| Muon | Jordan 2024 blog as cited by Moonlight; Liu et al. 2025 technical report, Sec. 2.1, Eq. (1)-(2), Algorithm 1, https://arxiv.org/abs/2502.16982 and https://kellerjordan.github.io/posts/muon/ | Matrix momentum only: `M_t=mu M_{t-1}+grad L_t(W_{t-1})`; `O_t=Newton-Schulz(M_t) approx (M_t M_t^T)^{-1/2} M_t = U V^T`; `W_t=W_{t-1}-eta_t O_t`. Newton-Schulz initializes `X_0=M_t/||M_t||_F` and applies a polynomial iteration. Uses one momentum buffer; no covariance eigenpairs. | Threatens direct-vector/direct-spectral update rules if they become normalized or orthogonalized momentum. Non-match if our vector is a covariance eigenvector from Oja/GHA, not first-moment momentum/polar factor, and if eigenvalue preconditioning is used. |
| Normalized momentum / SNGM comparator | Zhao et al., Science China Information Sciences, "Stochastic Normalized Gradient Descent with Momentum", Sec. 4, Eq. (7)-(9), Algorithm 1, https://cs.nju.edu.cn/lwj/paper/SCIS2023_SNGM.pdf | `u_{t+1}=beta u_t + g_t/||g_t||`; `w_{t+1}=w_t-eta u_{t+1}`; equivalently `w_{t+1}=w_t-eta g_t/||g_t|| + beta(w_t-w_{t-1})`. One first-moment-like buffer over normalized gradients. | Threatens rank-1/direct-direction variants if Oja state tracks the recent gradient direction and the step is just a normalized direction. Non-match if the state is second-moment/covariance PCA rather than normalized first-moment accumulation. |

## Equivalence-Threat Table

| Prior method | Matching conditions where our candidate collapses | Non-matching conditions | Novelty implication |
| --- | --- | --- | --- |
| OSD | Update is `-eta Q Q^T g` or projected Adam/Lion in `Q`; `Q` updated by online PCA-style objective; candidate keeps projected optimizer state. | No Adam/Lion state; Oja/GHA eigenvalues are stored and used; update is not just projection. | Rule 1 is not novelty-safe unless framed as OSD/Ori/GaLore ablation. |
| Ori | `Q` is updated by Oja/Oja++ on gradient samples, with projected AdamW state `M,V` in low rank. | Oja/GHA eigenpairs are the only memory; no low-rank Adam moments; no moment transfer. | Cannot claim "Oja streaming projector replacing periodic SVD" as novel. |
| GaLore | Projection matrices are SVD top singular vectors; low-rank Adam states drive update. | Continuous Oja/GHA update; no Adam states; eigenvalue-preconditioned or direct eigenvector update. | "Low-rank projected optimizer state" is crowded; SVD-free and state semantics must be the claim. |
| Sketchy / FD | Candidate is a low-rank covariance sketch used through inverse-square-root preconditioning. | Oja/GHA rather than FD; no escaped-mass diagonal tail; uses exact streaming eigenpairs as state. | "Low-rank covariance preconditioning" is not novel. |
| Oja-SON | Candidate maintains Oja eigenvectors/eigenvalues of gradient covariance and applies a Newton/AdaGrad-style inverse preconditioner. | DL nonconvex optimizer; no ONS projection machinery; no `A_t=alpha I+S^T S` or `H` state; only Oja/GHA state. | Strongest threat to eigenvalue-preconditioned rule; claim must be modern DL state semantics, not the math primitive. |
| Shampoo/SOAP | Candidate behaves like covariance eigenbasis preconditioning or Adam in eigenbasis, especially with full-rank/factored covariances. | Low-rank continuous Oja/GHA state; no full `L,R`, no Adam `M,V`; one global flattened or per-layer Oja state. | Do not claim eigenbasis preconditioning or rotated Adam novelty. |
| Muon / normalized momentum | `k=1` direct-vector update has cosine near 1 with normalized momentum, SNGM, or matrix polar/orthogonalized momentum after sign/scale choices. | Direction comes from covariance top eigenvector rather than first moment; eigenvalue scaling changes norm; off-subspace residual is meaningful. | Direct-leading-vector rule is novelty-fragile until cosine diagnostics disprove collapse. |

## Safe Naming And Framing

Recommended framing:

- "We test an Oja/GHA-only optimizer-state variant: the adaptive memory is limited to streaming covariance eigenvectors and optional eigenvalue estimates, updated continuously, with Adam-style EMA buffers removed."
- "The novelty candidate is state semantics and update use, not online PCA, low-rank projection, covariance preconditioning, or eigenbasis Adam."
- "The projected-gradient variant should be labeled an OSD/Ori/GaLore-family ablation unless it removes projected optimizer moments and uses the Oja/GHA eigenpair state in a materially different update."
- "Use bounded language: in this primary-source slice, I did not find a modern DL optimizer that uses plain Oja/GHA covariance eigenpairs as the only optimizer memory replacing both first and second Adam moments."

Avoid:

- "first Oja optimizer for deep learning"
- "continuous Oja replaces SVD" as a standalone claim
- "low-rank covariance preconditioning" as a novelty claim
- "Adam in Oja eigenbasis" unless explicitly positioned against SOAP/Shampoo

Possible names that keep the claim narrow: `GHA-Eigenstate`, `OjaEigenState`, `Streaming Eigenstate Optimizer`. Avoid `Oja-GaLore` unless the method is intentionally a GaLore/Ori baseline variant.

## Diagnostics C2 Should Log

- State inventory per layer: tensor names, shapes, dtypes, bytes. Assert no hidden Adam `M,V` or projection-optimizer `S^P` when testing the Oja/GHA-only claim.
- Update cosine matrix each step/window: candidate vs `Q Q^T g`, GaLore/OSD-style projected gradient, Ori-style projected Adam if implemented, normalized momentum/SNGM, Muon/polar update for matrices, and Shampoo/SOAP-style preconditioned update on small layers.
- Rank-1 degeneracy diagnostics: `cos(q_t, g_t)`, `cos(q_t, ema_g_t)`, sign flips, `q_t^T g_t`, update norm, and whether rescaling alone explains the step.
- Subspace diagnostics: residual energy `||g-Q Q^T g||^2/||g||^2`, principal angles to instantaneous SVD top-k, principal angles to a running-window covariance SVD, projector drift `||Q_t Q_t^T-Q_{t-1} Q_{t-1}^T||_F`.
- Eigenvalue diagnostics: Oja/GHA `lambda_i`, ordering violations, eigengaps, condition number, decay schedule, and whether preconditioning effectively uses `lambda_i^{-1/2}`, `lambda_i^{-1}`, clipping, or normalization.
- Off-subspace behavior: whether tail update is zero, SGD tail, diagonal tail, or escaped-mass-like tail; compare to Sketchy/S-Shampoo assumptions.
- Cost diagnostics: optimizer wall time, matmul/QR/GHA time, peak memory, and update throughput relative to AdamW, GaLore, and Muon on identical CPU/small-model settings before GPU runs.

## Next Literature Gaps

- Older adaptive-filtering/neural-net literature using Oja, GHA, Sanger's rule, or online PCA as optimizer memory rather than representation learning.
- Follow-up and revision trail for Ori, including code and any later camera-ready or withdrawn replacement.
- Oja++ primary theory (Allen-Zhu and Li) to separate plain Oja/GHA claims from Oja++ block-update claims.
- Low-rank momentum-state papers beyond GaLore/Ori/OSD, especially MoFaSGD/subspace momentum and recent Dion/NorMuon/Root-style Muon variants.
- KFAC/E-KFAC/CASPR/MKOR details for "Adam/diagonal optimizer in a curvature eigenbasis" analogues.
- Sketchy variants with diagonal/off-subspace tails, because a tail fallback could erase the distinction from FD/AdaGrad-family methods.

## Skeptic Objections And Ambiguities

- Ori is a desk-rejected OpenReview submission, but it is still a primary public source and directly threatens novelty around Oja++ projector tracking.
- Some source equations were extracted from PDF text and can lose typography; the artifact therefore cites algorithm/equation/section locations rather than relying on extracted line formatting.
- Equivalence threats above are algebraic boundary conditions, not formal proofs. C2/C3 should verify with exact implemented update cosines.
- Tensor shape conventions differ: GaLore/Ori often use one-sided projections for `m <= n`, while Shampoo/SOAP use left/right Kronecker factors. A candidate implementation must declare flattened vs per-matrix covariance semantics.
- "Only optimizer memory" is implementation-sensitive. Master weights, weight decay state, gradient accumulation buffers, and optimizer bookkeeping should be excluded or explicitly listed so the state claim is auditable.
- Absence of a found modern "plain GHA-only memory" optimizer is a bounded negative result, not a novelty proof.
