# C96 Optimizer Benchmark Source Scout

## Research Question

What admission constraints should the portfolio use for new optimizer claims after many local proxy failures, given current ICLR 2026 source evidence that fair pretraining comparisons require optimizer-specific tuning, end-of-budget evaluation, scale sweeps, and matrix-optimizer speedups shrink with model size?

## Primary Source

| Paper | Version/Date | Source | Relevant Claim | Portfolio Implication |
|---|---|---|---|---|
| `Fantastic Pretraining Optimizers and Where to Find Them` | ICLR 2026 poster; published `2026-01-26`; modified `2026-04-11`; accessed `2026-05-01` | `https://openreview.net/forum?id=2J51qUZ0iG` | Fair comparisons need rigorous optimizer-specific hyperparameter tuning and evaluation across model scales/data budgets; intermediate checkpoints can mislead; matrix optimizers such as Muon/SOAP are fastest but their speedup shrinks from `1.4x` at `0.1B` to `1.1x` at `1.2B`. | Do not promote local optimizer positives from transferred AdamW hyperparameters, early checkpoints alone, or tiny-matrix speedups. Matrix/hybrid positives need scale and equal-compute caveats. |
| `COSMOS: A Hybrid Adaptive Optimizer for Efficient Training of Large Language Models` | ICLR 2026 poster; published `2026-01-26`; modified `2026-04-11`; accessed `2026-05-01` | `https://openreview.net/forum?id=j2QTOOtM8R` | Claims gradient eigensubspaces differ in usefulness and proposes hybrid adaptive preconditioning for AdamW limitations, memory, and coordinate interdependencies. | C93 should be no-training/source-bound first; require SVD/SOAP/Shampoo/Muon/row-column controls before any GPU spend. |
| `SAGE: Sign-Adaptive Gradient for Memory-Efficient LLM Optimization` | ACL ARR 2026 January submission; dated `2026-01-02`; modified `2026-03-20`; accessed `2026-05-01` | `https://openreview.net/forum?id=CKOJlBPqyU` | Claims Lion-style direction plus `O(d)` bounded adaptive scale resolves sparse high-variance embedding gradients. | Sparse/embedding claims need sparse-specific stress, not dense MLP evidence; C94 proxy stopped because damping did not survive controls. |
| `SoftSignSGD(S3)` | arXiv:2507.06464v1; submitted `2025-07-09`; accessed `2026-05-01` | `https://arxiv.org/abs/2507.06464` | Claims p-th order denominator, bounded updates, unified EMA, and NAG reduce loss spikes and allow larger LR. | Spike-stability claims require spike and nonstationary controls plus stationary-regret guard; C95 proxy stopped after only one narrow spike pass. |

## Search Bounds

- Checked primary pages for ICLR 2026 benchmark evidence, COSMOS, SAGE, and S3.
- Did not inspect full PDFs or official code in this support cycle.
- This report is an admission-policy scout, not a complete prior-art survey.

## Admission Constraints

Future optimizer probes should be admitted only if they satisfy the relevant tier:

1. **No-training geometry/dynamics tier**
   - Must include AdamW, tuned scalar/tensor-v, row/column-v, sign/Lion, C-AdamW/Grams-like sign controls, update clipping, and periodic-SVD/SOAP/Muon controls when mechanistically adjacent.
   - Must report state bytes, transient bytes, backward-equivalent compute, wall proxy if available, and source-faithfulness label.
   - Matrix/eigensubspace claims must beat equal-byte controls in at least `2/3` cells and not rely only on tiny-layer low-rank compressibility.

2. **Tiny training smoke tier**
   - Only admitted after no-training pass unless the method cannot be meaningfully replayed.
   - Must tune the candidate and AdamW/C-AdamW controls separately enough to avoid blind AdamW hyperparameter transfer.
   - Must include final metrics and early AUC; do not promote from intermediate-checkpoint ranking alone.

3. **GPU/pretraining tier**
   - Not admitted from any current local proxy.
   - Would require a prior tiny smoke with stable seed signs, equal-compute accounting, and a mechanism that survives decomposition controls.
   - Matrix optimizer claims must carry scale caveats because source evidence says speedups shrink with model size.

## Consequences For Live/Parked Work

- C92 evolved-optimizer primitive mix should be a decomposition diagnostic first. A positive must survive schedule-only, lower-beta-only, no-bias-only, sign-only, AdamW, C-AdamW, and Grams controls before any training.
- C93 COSMOS should remain source-bound/no-training until a selective eigensubspace proxy beats periodic-SVD/SOAP-style, row/column, scalar, and Muon controls.
- New sign/denominator papers should not be admitted to training unless they beat both spike/nonstationary controls and stationary-regret guards.
- A small positive on sklearn digits or analytic streams should be described as a mechanism lead, not an optimizer speedup claim.

## Recommendation

Promote C96 as support guidance. The portfolio should keep using cheap falsification, but future claims need stricter tuning-fairness and scale caveats before any GPU or training spend. No compute-heavy job is admitted from this scout.
