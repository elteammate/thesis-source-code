# C1 Prior-Art Bounds: Oja/GHA Optimizer State

Manager: M1 Rawls  
Cycle: C1 `prior-art-bounds`  
Workspace: `/workspace/research/cycle-oja-prior-art`  
Primary artifact: `/workspace/research/cycle-oja-prior-art/C1_prior_art_notes.md`  
Equation-boundary appendix: `/workspace/research/cycle-oja-prior-art/C1_equation_boundary_appendix.md`  
Nonstationary design note: `/workspace/research/cycle-oja-prior-art/C1_nonstationary_design_note.md`  
Low-cost detector design note: `/workspace/research/cycle-oja-prior-art/C1_low_cost_detector_design_note.md`  
Direct-vector design note: `/workspace/research/cycle-oja-prior-art/C1_direct_vector_design_note.md`  
Damped preconditioner design note: `/workspace/research/cycle-oja-prior-art/C1_damped_oja_precond_design_note.md`  
Diagnostic/control opportunity note: `/workspace/research/cycle-oja-prior-art/C1_oja_diagnostic_opportunities.md`  
Real-gradient trace validation memo: `/workspace/research/cycle-oja-prior-art/C1_real_gradient_trace_validation_memo.md`  
Real-gradient failure critique memo: `/workspace/research/cycle-oja-prior-art/C1_real_trace_failure_critique_memo.md`  
Diagnostic boundary synthesis: `/workspace/research/cycle-oja-prior-art/C1_diagnostic_boundary_synthesis.md`  
Streaming tracker pivot scan: `/workspace/research/cycle-oja-prior-art/C1_streaming_tracker_pivot_scan.md`  
C4/C5 source boundary: `/workspace/research/cycle-oja-prior-art/C1_c4_c5_source_boundary.md`  
C5b/C6 source boundary: `/workspace/research/cycle-oja-prior-art/C1_c5b_c6_source_boundary.md`  
C7/C8 source boundary: `/workspace/research/cycle-oja-prior-art/C1_c7_c8_source_boundary.md`  
C9 Muon/polar boundary: `/workspace/research/cycle-oja-prior-art/C1_c9_muon_boundary.md`  
C10/C11 source boundary: `/workspace/research/cycle-oja-prior-art/C1_c10_c11_source_boundary.md`  
Access date: 2026-05-01  
Compute: no GPU, no training

## Summary

The broad novelty claim does not survive this stage-1 scan. Continuous or online low-rank subspace tracking as a replacement for periodic SVD in low-rank deep-learning optimizers is already covered by Online Subspace Descent and, more directly for Oja-family updates, Ori. The surviving novelty is narrower: using exact Oja/GHA covariance eigenpair state as the only optimizer memory, replacing EMA first- and second-moment buffers, especially for eigenvalue-preconditioned or direct-leading-vector updates.

Gate decision: projected/residual, direct-vector, and damped eigen-tail update-rule branches are stopped by cheap C2/C3 gates. C1 is pivoting to Oja/GHA as a diagnostic/control signal for low-rank optimizer maintenance, not as an Adam replacement.

## Key Sources

| Source | Link | Relevance |
| --- | --- | --- |
| Oja 1982, "A Simplified Neuron Model as a Principal Component Analyzer" | https://www.cs.cmu.edu/afs/cs/user/bhiksha/WWW/courses/deeplearning/Fall.2016/pdfs/OJA.pca.pdf | Foundational online PCA rule and stationary-covariance assumption. |
| Shampoo, Gupta et al. ICML 2018 | https://proceedings.mlr.press/v80/gupta18a.html | Tensor-axis second-moment preconditioning; not Oja/GHA optimizer memory. |
| CASPR, Duvvuri et al. ICLR 2024 | https://openreview.net/forum?id=8j9hz8DVi8 | Kronecker-sum axis preconditioning; Shampoo special case; not Oja/GHA. |
| Sketchy, Feinberg et al. NeurIPS 2023 | https://openreview.net/forum?id=DeZst6dKyi | Low-rank sketches of gradient covariance/preconditioners with `O(dk)` memory. |
| Sketched Online Newton, Luo et al. | https://arxiv.org/abs/1602.02202 | OCO second-order method using sketches including Oja variants. |
| GaLore, Zhao et al. ICML 2024 | https://arxiv.org/abs/2403.03507 | Periodic-SVD low-rank gradient projection and projected optimizer state. |
| Online Subspace Descent, Liang et al. NeurIPS 2024 | https://arxiv.org/abs/2408.12857 | Low-rank optimizer without SVD; projection matrix updated by online PCA. Direct threat to rule 1. |
| SOAP, Vyas et al. | https://arxiv.org/abs/2409.11321 | Adam/Adafactor in Shampoo eigenbasis; threat to eigenbasis-preconditioning framing. |
| Natural GaLore, Das 2024 | https://arxiv.org/abs/2410.16029 | Low-rank gradients with inverse empirical Fisher via Woodbury. |
| Q-GaLore, Zhang et al. 2024 | https://arxiv.org/abs/2407.08296 | SVD-overhead mitigation for GaLore-style optimizers. |
| MoFaSGD, Mahdavinia and Mahdavi TMLR 2025 | https://openreview.net/forum?id=W3D3TVo9a3 | Dynamically updated low-rank SVD momentum state. |
| Muon, Jordan 2024; Liu et al. 2025 | https://kellerjordan.github.io/posts/muon/ and https://arxiv.org/abs/2502.16982 | Orthogonalized momentum via Newton-Schulz; threat to direct-vector variants. |
| Ori, Luo et al. OpenReview 2025/2026 | https://openreview.net/forum?id=jKLvOzsMH7 | Streaming k-PCA/Oja++ low-rank optimizer tracking gradient-subspace drift. Direct Oja-family threat. |

## Central Claims Checked

- Shampoo and CASPR cover covariance-derived preconditioning, but not continuous Oja/GHA state as the only optimizer memory.
- Sketchy and Sketched Online Newton cover low-rank online covariance/preconditioner sketches, including Oja-sketch variants in OCO settings.
- GaLore covers projected optimizer state with periodic SVD, making low-rank projected-state memory crowded but not continuous Oja/GHA.
- Online Subspace Descent and Ori directly cover online/streaming PCA or Oja-family projection updates replacing periodic SVD. This largely absorbs candidate rule 1 if the rule is just projected gradients in an online-tracked subspace.
- SOAP covers Adam/Adafactor in a Shampoo eigenbasis. It threatens novelty claims around eigenbasis preconditioning, but not exact Oja/GHA-only state.
- Muon covers orthogonalized momentum, not covariance tracking. It threatens direct-leading-vector rules if they collapse to normalized or spectral momentum behavior.

## Negative Searches

The researcher checked these query themes:

- `"continuous Oja" optimizer "gradient covariance"`
- `"GHA" "gradient covariance" optimizer`
- `"Oja" "GaLore" optimizer`
- `"Oja" "Shampoo" optimizer`
- `"Oja" optimizer "gradient covariance" "deep learning"`
- `"Oja" "Online Newton Step" optimizer`

Found: OSD and Ori for online/streaming PCA projection optimizers. Not found in this bounded scan: a primary source clearly using plain GHA/Oja covariance eigenpairs as the only optimizer memory replacing both first- and second-moment EMA buffers, or a modern deep-learning optimizer using leading Oja vectors directly as the update direction.

## Closest Prior-Art Threats

1. OSD and Ori: strongest threat. They make continuous online PCA/Oja-like subspace tracking instead of periodic SVD non-novel for projected low-rank optimization.
2. Sketchy and Sketched Online Newton: make low-rank online covariance tracking/sketching as an optimizer preconditioner non-novel.
3. GaLore, Q-GaLore, and Natural GaLore: make low-rank projected optimizer-state memory and SVD-overhead mitigation crowded.
4. SOAP, Shampoo, and CASPR: make eigenbasis/preconditioning claims crowded.
5. MoFaSGD and related subspace-momentum work: threaten claims about low-rank optimizer memory replacing conventional momentum state.
6. Muon and spectral descent: threaten direct-vector update rules under rank-1, normalized, or orthogonalized-momentum degeneracies.

## Ranked Hypotheses For C2/C3

1. **Mandatory equivalence gate, highest cheapness and highest decision value.** Derive exact update equations and run synthetic-gradient cosine/update-norm checks against OSD, Ori/Oja++, GaLore, Sketchy/FD, Oja-SON, SOAP/Shampoo, normalized momentum, and Muon. Stop or reposition rule 1 as replication/ablation if it is only online-tracked projection.
2. **Oja eigenvalue-preconditioning, moderate novelty and cheapness.** Test whether Oja/GHA eigenpairs as the only adaptive state improve ill-conditioned synthetic quadratics and tiny NNs over projected-only updates. Baselines: SGD, Adam/RMSProp, full covariance oracle where feasible, Sketchy/FD, SOAP/Shampoo-style eigenbasis, and Oja-SON conceptual baseline. Promote only if stable across at least 3 seeds and not equivalent to known methods.
3. **Direct-leading-vector update, highest novelty but weakest prior.** Test whether leading Oja vectors provide useful denoised or spectral directions. Baselines: normalized momentum, Muon, rank-1 GaLore/OSD/Ori, random subspace, and frozen subspace. Stop if update cosine similarity to the closest baseline exceeds `0.99` under common scalings, or if toy loss is unstable.

## Current Downstream Evidence

C2 has already run a CPU toy quadratic probe. In that setting, SGD and Adam solved the problem reliably, while minimal online Oja projected and Oja eigen-preconditioned variants were stable but slower and less accurate. This does not falsify the narrow Oja/GHA-only idea, but it weakens any claim that the naive variants are immediately competitive.

C3 has already run no-GPU degeneracy analysis. It found exact `k=1` equivalence to normalized momentum, Shampoo/SOAP-like rules, or GaLore only under restrictive collinearity, scaling, sign, and subspace-timing conditions. This preserves some formal distinction, but C3 also recommends adding diagnostics before promoting optimizer comparisons.

## Gate Recommendation

- The equation-boundary appendix refines this gate: C2 should first prove the tested variant has no hidden Adam-style moment buffers and does not match OSD/Ori/GaLore projection, SOAP/Shampoo eigenbasis Adam, Oja-SON-style inverse preconditioning, or Muon/normalized momentum by update cosine/norm under the tested setting.
- The nonstationary design note adds a prerequisite after C3's covariance-shift result: C3 should test finite-memory GHA, decayed AdaOja/reheat, and partial restart schedules on no-GPU covariance-shift streams before C2 promotes any optimizer run.
- The low-cost detector note sharpens the rescue path after SVD-triggered resets failed the cost test: C3 should implement residual EWMA/CUSUM first, log Oja stress/lambda innovation second, and add score-shape/eigengap triggers only for missed within-subspace shifts. C2 should not resume optimizer promotion unless one O(dk) detector-action pair matches the detector gate without breaking the state-inventory claim.
- The direct-vector design note stops the direct-vector branch unless retained only as a diagnostic/baseline: use safe names such as `CovTopDirStep` or `OjaPrincipalStep`, avoid spectral/principal-gradient naming, and stop before training if update cosine/scalar-fit matches normalized GD, SNGM, sign methods, projection, rank-1 SVD/SpecGD, or Muon/polar momentum.
- The damped preconditioner design note is now the active final branch: C2 must compare `DampedGHA-PrecondProbe` against Oja-SON, Sketchy/FD, GGT, CompAdaGrad, diagonal AdaGrad/RMSProp/Adam, full covariance oracle, Shampoo/SOAP/EKFAC, Natural GaLore, SGD, and projected SGD before any promotion.
- The diagnostic/control opportunity note supersedes optimizer-update promotion: rank allocation, event-triggered projector refresh, phase-change detection, low-rankness measurement, and gradient-noise subspace monitoring are now the only recommended C1 continuations.
- The real-gradient trace validation memo narrows the next C2 gate: validate the rank/residual skip diagnostic only on static real-gradient traces with periodic SVD and Q-GaLore-style lazy SVD labels; do not request training from synthetic evidence alone.
- The real-gradient failure critique memo rejects the first C2 real-gradient gate (`0.55` raw agreement; scaled update only `0.75`) and requires ternary labels, matched raw-vs-normalized SVD/Oja scoring, broader layer coverage, and a Q-GaLore-style lazy-SVD comparator before any further promotion.
- The diagnostic boundary synthesis records the current narrowed decision after additional negative gates: Oja residual/effective-rank may remain only as a conservative logging diagnostic. It must not be framed as optimizer control, refresh scheduling, rank allocation, projection, preconditioning, or an SVD/GaLore/Q-GaLore replacement.
- The streaming tracker pivot scan finds no method-novelty-safe pivot from Oja/GHA to broad streaming low-rankness diagnostics. PAST/OPAST, Krasulina, Frequent Directions, Sketchy, OSD/Ori, Q-GaLore, SubTrack-Grad, and InGaLore already cover the main territory. A non-Oja tracker can only be tested as logging instrumentation against the failed C2/C3 labels.
- The C4/C5 source boundary supports two adjacent non-Oja directions: C4 may audit gradient covariance versus Hessian/GGN/noise-covariance alignment and projected-step loss effects; C5 may test AdamW first-moment compression against optimizer-state compression baselines. Neither direction revives Oja optimizer/control claims.
- The C5b/C6 source boundary narrows denominator-aware Adam compression to update-fidelity experiments under fixed byte/rank budgets, and scalar Adam nonstationarity controls to AdamW reset/reheat policies. It requires comparisons against low-rank/state compression, update compression/error feedback, sign/normalized updates, RAdam/AdaBelief/AdaBound/AdaMod, YellowFin, D-Adaptation, hypergradient/MoMo, restart, gradient-noise, and spike-aware Adam baselines before any positive claim.
- The C7/C8 source boundary admits only non-Oja adjacent probes: C7 may rank known candidate updates by held-out microbatch shadow-step loss under strict validation-reuse controls, and C8 may use mean-vs-covariance direction mismatch as a warning/routing feature. It requires comparisons against stochastic line search, L4, hypergradient/Lookahead/SAM, learned/layerwise optimizer selection, optimizer switching, gradient-conflict, gradient-noise, and simple norm/SNR routing baselines before any positive claim.
- The C9 Muon/polar boundary admits Muon/polar momentum only as a positive-control/baseline reproduction, not a novelty direction. It requires comparisons against AdamW, SGD/Nesterov, full/normalized gradients, signSGD/Signum, Lion, exact polar/SVD or Newton-Schulz ablations, and Shampoo/SOAP only for matrix-preconditioning/eigenbasis claims. C7 fixed-baseline wins may claim local selector signal only under matched compute and validation-reuse controls.
- The C10/C11 source boundary admits only a frozen, early-calibrated per-layer optimizer-state allocation policy plus a simple-baseline audit. C10 must compare against Adafactor, SM3, CAME, Adam-mini, GaLore/Q-GaLore, 8-bit AdamW, LARS/LAMB, SWATS-like switching, and static hand/random allocation controls before any state-budget claim. C11 must tune AdamW, SGD/Nesterov, normalized momentum/SNGM, signSGD/Signum, Lion, and AdEMAMix before attributing wins to a new mechanism.
- C3 should produce or extend a no-GPU equivalence table that explicitly maps each candidate rule to OSD, Ori, GaLore, Sketchy/FD, Oja-SON, SOAP/Shampoo, normalized momentum, and Muon.
- C2 should add diagnostics before further optimizer claims: update cosine to normalized momentum/Muon/rank-1 GaLore or OSD, residual energy outside the Oja subspace, effective preconditioning exponent, Oja eigenvalue stability, and wall-time overhead versus Adam.
- Do not run GPU training for Oja optimizer branches. Keep next work CPU-only and novelty-safe: C2 should analyze static real-gradient traces for rank/residual skip quality; C3 should maintain rank/diagnostic harnesses.

## Open Risks

- The scan is bounded, not exhaustive. Oja/GHA optimizer variants may appear under older adaptive filtering, online Newton, natural-gradient, or sketching terminology.
- Ori is currently an OpenReview 2025/2026 submission rather than an established accepted paper, but it is still a direct novelty threat.
- Absence of a found "Oja/GHA-only memory" optimizer is not proof of novelty; it is only a bounded negative result.
- C2's toy result used hand-tuned short runs and no tail fallback, so it should not be treated as a benchmark conclusion.

## Continuity

C1 is at the end of stage 1. The active specialist Lovelace completed and was closed. M1 Rawls should be resumed or messaged for any follow-up on prior-art framing, especially if C2/C3 finds a surviving update rule. No compute proposal is pending. Exact next decision: wait for C2/C3 no-GPU equivalence and diagnostics before admitting any Oja optimizer training beyond cheap probes.
