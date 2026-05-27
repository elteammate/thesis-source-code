# C100 DNT Optimizer-Dependence Source Scout

## Research Question

Should architecture-side gradient-tail normalization become a required confounder/control when evaluating AdamW replacement optimizers?

## Source Boundary

- Source: `DNT: a Deeply Normalized Transformer that can be trained by Momentum SGD`.
- OpenReview: `https://openreview.net/forum?id=62pn18XmAg`.
- Version/date: ICLR 2026 poster; published `2026-01-26`; modified `2026-04-11`; accessed `2026-05-01`.
- Source abstract claims Transformers typically need AdamW rather than momentum SGDW because of heavy-tailed gradients; DNT integrates normalization to modulate Jacobians, balance weights/activations/interactions, concentrate gradient distributions, and train ViT/GPT with vanilla mSGDW on par with AdamW-optimized Transformers.

## Portfolio Relevance

The portfolio has repeatedly found that many optimizer mechanisms collapse to controls on small tasks. DNT suggests an orthogonal confounder: the observed need for AdamW-style adaptivity may be architecture/gradient-distribution dependent, not purely optimizer-state dependent.

This matters for:

- First-moment and v-only claims (C12/C15/C99): first-moment utility may change when gradient tails are normalized.
- Sign and bounded-update claims (C19/C87/C94/C95): sign-like methods may look better or worse depending on gradient-tail concentration.
- Matrix/hybrid claims (C69/C83/C90/C93): coordinate/matrix preconditioning value may shrink if architecture normalizes Jacobian and gradient distributions.

## Decision

Decision: **promote_support_guidance**.

DNT is not an optimizer to implement in this portfolio, but it should become a confounder note in future optimizer claims. A future training claim should avoid saying "optimizer X replaces AdamW" unless the architecture/normalization regime is specified and gradient-tail statistics are reported.

## Recommended Diagnostic Add-On

Future optimizer probes that reach training smoke should log:

- Gradient tail metrics: kurtosis or robust tail ratio per layer.
- Whether the architecture uses normalization changes that concentrate gradients.
- AdamW-vs-SGD/momentum baseline under the same architecture.
- Candidate benefit stratified by high-tail versus low-tail layers or streams.

For cheap no-training probes, add synthetic heavy-tail versus concentrated-gradient streams before promoting sign, denominator, or matrix preconditioner claims.

## Recommendation

Promote C100 as support guidance. No compute-heavy job is admitted.
