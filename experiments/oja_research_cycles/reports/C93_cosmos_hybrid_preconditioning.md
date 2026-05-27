# C93 COSMOS Hybrid Preconditioning Diagnostic

## Current Stage

Status: **equation_extraction_complete_proxy_pending**.

C93 was selected by C102 as the highest-value equation-extraction target. The ICLR 2026 COSMOS PDF exposes enough algorithm detail to implement a bounded no-training proxy next.

## Source Boundary

- Source: `COSMOS: A Hybrid Adaptive Optimizer for Efficient Training of Large Language Models`.
- OpenReview: `https://openreview.net/forum?id=j2QTOOtM8R`.
- PDF: `https://openreview.net/pdf?id=j2QTOOtM8R`.
- Version/date: ICLR 2026 poster; published `2026-01-26`; modified `2026-04-11`; accessed `2026-05-01`.

## Extracted Algorithm Boundary

For an `m x n` matrix layer, COSMOS maintains four matrices:

- momentum `M_t in R^{m x n}`
- basis `U_t in R^{n x r}`
- projected second moment `S_t in R^{r x r}`
- projected-gradient second moment `V_t in R^{m x r}`

Key definitions from the source:

- `MatSgn(X)=U V^T` for reduced SVD `X=U D V^T`.
- `NS5` approximates matrix sign via five Newton-Schulz iterations.
- `NORM(X)=sqrt(n) X / ||X||_F`.
- The dominant eigenspace update uses a one-step power/QR update from an approximate `H_t = beta2 H_{t-1} + (1-beta2) G_t^T G_t`.
- The SOAP-like component adapts the projected gradient `M_t U_t` using `V_t`.
- The residual component applies MUON-like `NORM(NS5(residual momentum / ||residual||_F))` to `M_t(I-U_tU_t^T)`.
- The final update combines `A_t + gamma B_t sqrt(m)` and normalizes the result.

## Required No-Training Proxy

Next implementation should run CPU no-training replay on analytic matrix streams and sklearn digits MLP matrix layers.

Required controls:

- AdamW reference.
- one-sided SOAP/SVD leading-subspace control.
- full Muon/matrix-sign control.
- residual-only Muon control.
- row/column-v controls from C69/C90.
- scalar/tensor-v controls.
- APOLLO-like structured scaling if cheap.

Metrics:

- cosine to AdamW, SOAP/SVD, and Muon controls.
- relative update-norm error and predicted-decrease error.
- leading/residual energy split.
- hybrid gain over pure leading-subspace and pure residual controls.
- persistent/transient state bytes.
- C96 equal-compute and scale caveats.
- C101 gradient-tail metrics for analytic streams if gradients are emitted.

Gate:

Continue only if a COSMOS-like proxy beats pure SOAP/SVD-leading and pure Muon/residual controls in at least `2/3` cells while meeting absolute geometry thresholds and source-faithfulness notes. Otherwise stop before training.

## Current Decision

Proceed to a bounded no-training proxy when local/manager budget allows. No GPU or training is admitted yet.
