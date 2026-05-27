# C102 Source-Equation Extraction Backlog

## Decision

Decision: **select C93 COSMOS for next extraction**.

Among parked C92/C93/C97/C98/C99, C93 COSMOS has the highest expected value for equation-level extraction because it is an accepted ICLR 2026 poster, directly targets matrix/eigensubspace preconditioning, and its PDF exposes concrete algorithmic definitions.

## Candidates

| Cycle | Source | Status | Extraction Value | Reason |
|---|---|---|---|---|
| C92 evolved optimizer | arXiv:2512.11853v1 | parked | medium | Primitive mix may be cheap, but source details/code needed; likely decomposes into sign/lower-beta/schedule controls. |
| C93 COSMOS | OpenReview `j2QTOOtM8R`, ICLR 2026 poster | selected | high | PDF exposes hybrid SOAP/Muon decomposition, leading eigensubspace versus residual eigensubspace, matrix sign, Newton-Schulz, normalization, and QR definitions. |
| C97 Adam++ | OpenReview `dHxM51W120` | parked | medium | Abstract promising, but prior C26 parameter-free negatives and missing equations make generic proxy risky. |
| C98 REG/RACS | OpenReview `RNfLfgul4e`, withdrawn | parked | low/medium | Needs exact RACS equations; overlaps stopped C69/C83/C90. |
| C99 HMAdam | OpenReview `xRxh48OAAM`, desk rejected | parked | medium | Needs exact first-moment folding and total-memory accounting; otherwise duplicates C12/C15. |

## COSMOS Extraction Notes

Primary source: `https://openreview.net/pdf?id=j2QTOOtM8R`, ICLR 2026 poster, published `2026-01-26`, modified `2026-04-11`, accessed `2026-05-01`.

Relevant source facts checked:

- COSMOS decomposes a gradient matrix into leading eigensubspace and remaining eigensubspace.
- It applies SOAP-like optimization in the leading eigensubspace and MUON in the remaining eigensubspace.
- The PDF defines `MatSgn(X)=UV^T` for reduced SVD `X=UDV^T`.
- It defines an `NS5` Newton-Schulz transform and a Frobenius normalization operator.

## Next C93 Plan

Resume C93 when manager budget is available, or run locally if it remains blocked:

- Extract Algorithm 1 enough to implement a no-training proxy.
- Build controls: AdamW reference, periodic-SVD/SOAP-like leading-subspace, Muon residual-only, full Muon, row/column-v, scalar/tensor-v, and APOLLO-like structured scaling if cheap.
- Gate: continue only if COSMOS-like hybrid beats both pure SOAP/SVD-leading and pure Muon/residual controls in at least `2/3` matrix streams while meeting C96 equal-compute/state caveats.

## Recommendation

Keep C92/C97/C98/C99 parked. Prioritize C93 COSMOS equation extraction next.
