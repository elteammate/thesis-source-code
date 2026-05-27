# C1 C9 Muon/Polar Momentum Boundary

Manager: team-lead continuation for C1/Ampere  
Date: 2026-05-01  
Scope: concise source-boundary note for C9 Muon/polar momentum positive control; no GPU, no training, no git

## Decision Summary

C9 is admissible only as a **positive-control/baseline reproduction** for matrix-structured momentum updates. It should test whether a known Muon/polar/orthogonalized-momentum update behaves as expected in the local harness, not claim optimizer novelty or revive Oja/covariance update rules.

The safe purpose is calibration: if Muon/polar momentum wins where sign/normalized/full-gradient baselines do not, the harness can detect a real matrix-geometry optimizer effect. If it fails, C7/C2 claims based on weaker low-rank or covariance candidates should be treated skeptically.

## Source List

| Source | Primary link | Boundary relevance |
| --- | --- | --- |
| Muon, Jordan 2024 | https://kellerjordan.github.io/posts/muon/ | Introduces MomentUm Orthogonalized by Newton-Schulz for 2D neural-network parameters; direct C9 target, but blog/source artifact rather than formal venue. |
| Muon is Scalable for LLM Training, Liu et al. 2025 | arXiv `2502.16982`, https://arxiv.org/abs/2502.16982 | Primary scalable Muon source; emphasizes matrix orthogonalization, weight decay, and update-scale matching. |
| Convergence of Muon with Newton-Schulz, 2026 | arXiv `2601.19156`, https://arxiv.org/abs/2601.19156 | Analyzes Newton-Schulz approximation to exact polar/SVD behavior; direct polar-momentum boundary. |
| CANS / Chebyshev Newton-Schulz, 2025 | arXiv `2506.10935`, https://arxiv.org/abs/2506.10935 | Optimizes Newton-Schulz orthogonalization used in Muon; relevant if C9 changes NS coefficients/iterations. |
| Scalable Optimization in the Modular Norm, Large et al. 2024 | arXiv `2405.14813`, https://arxiv.org/abs/2405.14813; NeurIPS PDF, https://proceedings.neurips.cc/paper_files/paper/2024/file/8629b0fff229b8a27efb1422e990605f-Paper-Conference.pdf | Related update-normalization geometry for scalable neural-network optimization. |
| signSGD / Signum, Bernstein et al. 2018 | PMLR, https://proceedings.mlr.press/v80/bernstein18a.html; arXiv `1810.05291`, https://arxiv.org/abs/1810.05291 | Sign/normalized momentum comparator; prevents framing Muon as merely "large sign update" without comparison. |
| Lion, Chen et al. 2023 | arXiv `2302.06675`, https://arxiv.org/abs/2302.06675; OpenReview, https://openreview.net/forum?id=ne6zeqLFCZ | Sign-momentum optimizer with one momentum buffer; mandatory comparator if C9 uses first-moment-only memory or sign-like claims. |
| ND-Adam, Zhang et al. 2017 | arXiv `1709.04546`, https://arxiv.org/abs/1709.04546; OpenReview, https://openreview.net/forum?id=HJSA_e1AW | Normalized direction-preserving Adam; comparator for normalized update-direction framing. |
| Shampoo, Gupta et al. 2018 | arXiv `1802.09568`, https://arxiv.org/abs/1802.09568; PMLR, https://proceedings.mlr.press/v80/gupta18a.html | Matrix/tensor preconditioning baseline; relevant distinction: Shampoo preconditions with Kronecker second moments, while Muon orthogonalizes momentum/update matrices. |
| SOAP, Vyas et al. 2024 | arXiv `2409.11321`, https://arxiv.org/abs/2409.11321; OpenReview, https://openreview.net/forum?id=IDxZhXrpNf | Adam in Shampoo eigenbasis; relevant if C9 compares polar momentum to eigenbasis/preconditioned Adam behavior. |
| Crowded Valley optimizer benchmark, Schmidt et al. 2021 | arXiv `2007.01547`, https://arxiv.org/abs/2007.01547; PMLR, https://proceedings.mlr.press/v139/schmidt21a.html | Optimizer performance is task-dependent; supports treating C9 as local positive control, not universal optimizer evidence. |

## Safe Claims

- "C9 reproduces a known Muon/polar momentum baseline in the local harness."
- "On the tested model/layers, orthogonalized momentum is a stronger/weaker fixed baseline than full-gradient, SGD-momentum, AdamW, sign/Lion, and normalized-gradient controls."
- "A positive C9 result validates that the harness can detect a matrix-geometry update effect."
- "If C7 fixed-baseline selection beats fixed momentum/full-gradient baselines, C7 may claim that its held-out-loss selector found useful local update-choice signal on the tested workload, at matched compute and with validation-reuse controls."

## Unsafe Claims

- "New Muon variant," "new polar optimizer," or "new orthogonalized momentum method" without a separately sourced novelty review.
- "Oja/covariance directions explain Muon" unless directly tested against Muon, polar/SVD, sign, normalized, and Shampoo/SOAP baselines.
- "Muon replacement for AdamW" from toy, single-seed, small-model, or partial-layer evidence.
- "C7 is generally better than momentum/full-gradient" if the result only beats fixed baselines in one harness or reuses the same microbatch for selection.
- "Loss-validated selection is a trust-region/line-search guarantee" from C7 fixed-baseline evidence.

## Minimum Comparators

- AdamW with tuned or standard schedule, precision, clipping, and decoupled weight decay.
- SGD with momentum/Nesterov and the same global update scale budget.
- Full gradient and normalized full-gradient updates.
- signSGD/Signum and Lion-style sign momentum.
- Exact polar/SVD update where matrix sizes make it cheap, plus Newton-Schulz Muon with iteration/scale ablations.
- Shampoo/SOAP if claiming comparison to matrix preconditioning or eigenbasis Adam.
- Random orthogonal/polarized update and random sign/normalized update as sanity controls where cheap.
- For C7 fixed-baseline interpretation: always-fixed best baseline, previous-winner selector, random selector at matched candidate count, train-microbatch selector, and fresh held-out microbatch selector.

## Required Metrics

- Per-layer update cosine and norm versus Muon exact-polar/SVD, full gradient, AdamW, sign/Lion, and normalized-gradient baselines.
- Shadow-step loss and next-batch loss if used in C7.
- Train/eval loss, task metric, instability/nonfinite count, wall time, extra matrix-orthogonalization cost, and peak memory.
- Layer coverage: report which parameters used Muon/polar momentum and which remained AdamW/SGD.
- At least 3 seeds before any positive baseline-strength claim; single-seed results are only harness checks.

## Search Bounds

Searched primary arXiv, PMLR, OpenReview, NeurIPS, Keller Jordan's Muon artifact, and existing local C1 notes. This is a bounded source-boundary scan, not a full Muon literature review. No code, GPU, or training was run.
