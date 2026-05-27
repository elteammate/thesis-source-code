# Team Next Direction Backlog

Updated: 2026-05-01

This is a team-lead holding area for directions found while all three manager
slots are occupied. It is not a live queue and should not be treated as an
accepted experiment list.

## Source Scan

| Direction | Primary source | Relevant claim | Project interpretation |
| --- | --- | --- | --- |
| Multi-timescale momentum | AdEMAMix, arXiv:2409.03137 / ICLR 2025 OpenReview, accessed 2026-05-01: https://arxiv.org/abs/2409.03137 and https://openreview.net/forum?id=jj7b3p5kLY | A mixture of two gradient EMAs can retain useful older gradients and improve LLM/image training efficiency. | Already admitted as C30, but should remain a prior-art control rather than a novelty lane. |
| Cautious update masking | Cautious Optimizers, arXiv:2411.16085v4 / ICLR 2026 OpenReview, accessed 2026-05-01: https://arxiv.org/abs/2411.16085 and https://openreview.net/forum?id=zBPZeRjfgu | Momentum-based optimizers can mask update coordinates whose optimizer update disagrees with the current gradient, with reported speedups and low tuning burden. | Candidate C32: cheap adapter on cached tasks; directly tests C8/C19 alignment failures from a different angle. |
| Cautious weight decay | ICLR 2026 paper PDF, accessed 2026-05-01: https://openreview.net/pdf/2d9737e099539cd79c2a778e51f3ea2b11f19274.pdf | Applies decoupled weight decay only where update and parameter signs align; reports gains for AdamW/Lion/Muon under matched hyperparameters on LLM and ImageNet settings. | Candidate after C39: cheap sidecar testing whether C-AdamW gains compound with or are explained by sign-selective weight decay. |
| Hierarchical cautious AdamW | ICLR 2026 submission PDF, accessed 2026-05-01: https://openreview.net/pdf/d897a9c398c3efccb758845ba77ab7000eef766d.pdf | Uses a rescaled cautious gate in a hierarchical/labeled-unlabeled update setting. | Source boundary for C-AdamW variants; not an immediate task unless future data show simple C-AdamW is robust and C39 does not erase it. |
| Slow-gradient amplification | Grokfast, arXiv:2405.20233, accessed 2026-05-01: https://arxiv.org/abs/2405.20233 | Low-pass filtered or slow gradient components can accelerate delayed generalization regimes. | Candidate only for a grokking-style tiny task, not for current cached vision probes unless the metric is explicitly delayed generalization. |
| Full-rank residual under low-rank optimizer state | Fira, arXiv:2410.01623v3 / NeurIPS 2025, accessed 2026-05-01: https://arxiv.org/abs/2410.01623 | Low-rank optimizer state can be combined with norm-based full-rank updates and a norm-growth limiter to reduce the low-rank performance gap. | Candidate C33: safer than another pure projected-gradient Oja test because it explicitly preserves a full-rank path; must use proxy labels unless faithful. |
| Streaming k-PCA low-rank optimizer | Ori ICLR 2026 submission PDF, accessed 2026-05-01: https://openreview.net/pdf/49d103e102156158757966b40513c0efaf9c469e.pdf | Slow gradient-subspace drift motivates high-frequency Oja++/streaming k-PCA instead of periodic SVD, with optimizer-state transfer across rotations. | Crowds the original Oja novelty claim; useful as a source boundary and possible diagnostic target for C29, not a near-term optimizer claim. |
| Sparse-low-rank adaptive decomposition | SLR-FTRL TMLR submission, accessed 2026-05-01: https://openreview.net/forum?id=V0DfJ7DTyW | A sparse plus low-rank preconditioner decomposition can combine diagonal and low-rank online convex optimization advantages. | Theoretical/OCO-heavy; possible source boundary for any future sparse+low-rank memory claim. |
| Dynamic low-rank full-matrix preconditioner | AdaGram, arXiv:2508.21106, accessed 2026-05-01: https://arxiv.org/abs/2508.21106 | Maintains a low-rank approximation of a full-matrix adaptive preconditioner using matrix-integrator methods. | Source boundary for low-rank preconditioner maintenance; likely too GLM/theory-focused for immediate cached-task probe. |
| Muon Newton-Schulz theory/cost | Convergence of Muon with Newton-Schulz, ICLR 2026 OpenReview, accessed 2026-05-01: https://openreview.net/forum?id=lJSfxtLpLm | A few Newton-Schulz steps can approach exact polar behavior and improve rank dependence over vector momentum. | Candidate C34: local cost/quality audit of reduced Newton-Schulz steps if Muon remains a useful positive control. |

## Candidate Gates

- C32 cautious optimizer controls: implement C-AdamW/C-Lion-style update masking as a proxy control on cached tasks. Promote only if it beats tuned AdamW by >=3% early-loss AUC on 2/3 tasks without final harm and without increasing state bytes.
- C33 full-rank residual low-state proxy: compare low-rank/norm-scaled residual updates against C18b memory-efficient proxy rows. Promote only if it clears C23 same-or-lower-byte dominance and early-AUC gates on 2/3 tasks.
- C34 Muon cost-quality audit: compare exact-polar, Newton-Schulz step counts, and reduced-cadence orthogonalization on tiny matrix-heavy models. Promote only as a control if lower-cost variants match Muon quality and beat AdamW under C23 gates.
- C41 cautious weight-decay sidecar: on C38 tiny CNN or C35 MLP promoted tasks, compare AdamW, C-AdamW, AdamW+CWD, and C-AdamW+CWD with equal LR/WD budget. Promote only if the effect is not just a wider-weight-decay tuning artifact and passes the same loss+accuracy+early-AUC gates.

## Negative Bounds

- Do not restart broad Oja threshold sweeps. C2/C3 already failed Oja optimizer/control/diagnostic gates and Ori/OSD-style work crowds the novelty boundary.
- Do not promote proxy implementations as faithful paper reproductions without equation and implementation checks.
- Do not admit another memory-efficient optimizer probe unless it has the C23/C28 schema from the start.
