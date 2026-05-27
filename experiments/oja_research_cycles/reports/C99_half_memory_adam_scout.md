# C99 Half-Memory Adam Source Scout

## Research Question

Does `Eliminating the first moment state in Adam optimizer` justify a new memory-state diagnostic beyond prior v-only, first-moment utility, IO-Adam, LoRA-Pre, and LDAdam negatives?

## Source Boundary

- Source: `Eliminating the first moment state in Adam optimizer`.
- OpenReview: `https://openreview.net/forum?id=xRxh48OAAM`.
- Version/date: ICLR 2026 desk-rejected submission; dated `2025-09-20`; modified `2026-02-12`; accessed `2026-05-01`.
- Source abstract claims HMAdam/HMAdamW reduce Adam from two state variables to one by exploiting variance information in the first-moment EMA and repurposing the gradient buffer to handle gradient accumulation and a proxy for first moment, while retaining Adam update rule/hyperparameters.

## Portfolio Comparison

- C12 no-first-moment AdamW stopped: v-only saved state and passed MNIST, but failed Fashion-MNIST and sklearn digits.
- C15 first-moment utility diagnostic stopped: no early statistic predicted first-moment utility robustly.
- C74/C81/C89 low-dimensional or factored state compression all stopped before training gates due poor update geometry, equal-byte controls, or residual growth.
- C20 boundary memo already warns that memory-efficient claims need symmetric total-memory accounting and faithful implementations.

## Decision

Decision: **revise_before_diagnostic**.

Do not run a proxy from the abstract alone. HMAdam's central claim depends on exact algebra for folding first moment into gradient/accumulation buffers and on total-memory accounting. A naive v-only or gradient-buffer proxy would duplicate C12/C15 and could miscount transient memory.

## Required Future Gate

Resume only with equation-level extraction from PDF/code. The first diagnostic should be no-training update replay:

- Reference: full AdamW update with `m` and `v`.
- Candidate: exact HMAdamW equations, including gradient-buffer reuse semantics.
- Controls: v-only AdamW, beta1=0 AdamW/RMSprop, scalar-v/factored-v controls, IO-Adam/LDAdam-style low-state comparisons where shape-compatible, and tuned AdamW.
- Metrics: cosine to AdamW, relative update-norm error, predicted-decrease error, persistent bytes, transient/gradient-buffer bytes, total-memory peak estimate, and sensitivity to gradient accumulation.
- Continue only if HMAdamW reaches near-AdamW geometry while actually reducing total memory under symmetric accounting.

## Recommendation

Park C99 until equations and memory-accounting details are extracted. No compute-heavy job is admitted.
