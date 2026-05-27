# C98 REG/RACS Row-Column Source Scout

## Research Question

Does `REG: A Regularization Optimizer for Robust Training Dynamics` define a RACS mechanism distinct enough from stopped row/column normalization, Muon/AdaMuon, APOLLO, and matrix-preconditioning controls to justify a new diagnostic?

## Source Boundary

- Source: `REG: A Regularization Optimizer for Robust Training Dynamics`.
- OpenReview: `https://openreview.net/forum?id=RNfLfgul4e`.
- Version/date: ICLR 2026 withdrawn submission; dated `2025-09-11`; modified `2025-11-12`; accessed `2026-05-01`.
- Source abstract claims REG replaces Muon's aggressive matrix sign with a Row-and-Column-Scaling operator grounded in matrix balancing, aiming for less drastic update regularization and better AdamW fine-tuning compatibility.

## Portfolio Comparison

- C69 row/column matrix-normalization: no-training geometry passed, but CPU training smoke passed `0/3` compact cells and lost to AdamW/C-AdamW/scalar controls.
- C83 AdaMuon: stopped; distinct but no clean conditioning advantage, high polar residual, `2x` Muon state.
- C86 AdaGO: stopped; one-scalar Muon schedule, directionally identical to Muon.
- C90 APOLLO: stopped; row/column or periodic-SVD controls matched/dominated structured LR scaling.
- C96 benchmark scout: matrix optimizer positives require tuning fairness, equal-compute/state accounting, end-of-budget evaluation, and scale caveats.

## Decision

Decision: **revise_before_diagnostic**.

The abstract-level source is not enough to justify another row/column proxy. RACS may be distinct if its matrix-balancing operator differs from simple row/column v-scaling and from Muon polar/sign normalization, but this must be established from equations or code first. The withdrawn status and overlap with already-stopped row/column and Muon-family lanes raise the bar for a new experiment.

## Required Future Gate

Resume only if the PDF/code extraction provides exact RACS equations. Then run a no-training matrix replay with:

- Controls: raw AdamW update, row-only scaling, column-only scaling, row+column normalization from C69, scalar/tensor-v, Muon/polar/sign-Muon, periodic-SVD/SOAP-style proxy, and APOLLO-like structured scaling if cheap.
- Metrics: cosine to AdamW and Muon, row/column norm balance, predicted-decrease error, state/transient bytes, per-shape stability, and C79 equal-compute fields.
- Continue only if RACS beats row/column and Muon controls in at least `2/3` cells while meeting C96 tuning/equal-compute caveats.

## Recommendation

Park C98 until RACS equations are extracted. Do not run a generic row/column balancing proxy from the abstract alone.
