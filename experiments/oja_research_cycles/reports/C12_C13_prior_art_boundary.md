# C12/C13 Prior-Art Boundary

Date: 2026-05-01  
Owner: C1/Ampere continuation  
Scope: C12 no-first-moment / second-moment-only Adam(W) variants and C13 Adam-vs-AdamW discrepancy controls  
Compute: no GPU, no training, no git

## Sources

| Source | Link | Boundary relevance |
| --- | --- | --- |
| Adam, Kingma and Ba 2014 | https://arxiv.org/abs/1412.6980 | Defines Adam as first- and second-moment adaptive optimization; `beta1=0` is a direct no-first-moment setting to control. |
| AdamW, Loshchilov and Hutter 2019 | https://arxiv.org/abs/1711.05101; https://openreview.net/forum?id=Bkg6RiCqY7 | Primary coupled-vs-decoupled weight decay source; LR/weight-decay coupling is central to C13. |
| PyTorch AdamW docs | https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html | Current implementation practice: AdamW decay does not accumulate in momentum or variance. |
| Adafactor, Shazeer and Stern 2018 | https://arxiv.org/abs/1804.04235; https://proceedings.mlr.press/v80/shazeer18a.html | Factored second-moment optimizer; explicitly combines factored state, clipping, parameter-scale updates, and dropping momentum. |
| SM3, Anil et al. 2019 | https://arxiv.org/abs/1901.11150; https://openreview.net/forum?id=SylMyBHg8S | Memory-efficient adaptive optimizer with reduced second-order statistics. |
| CAME, Luo et al. 2023 | https://aclanthology.org/2023.acl-long.243/; DOI `10.18653/v1/2023.acl-long.243`; https://arxiv.org/abs/2307.02047 | Confidence-guided memory-efficient adaptive optimizer; required stability comparator. |
| 8-bit optimizers, Dettmers et al. 2022 | https://arxiv.org/abs/2110.02861; https://openreview.net/forum?id=shpkpVXzo3h | Quantized Adam/state baseline; memory claim must beat this or be clearer about tradeoff. |
| Adam-mini, Zhang et al. 2024/2025 | https://arxiv.org/abs/2406.16793; https://openreview.net/forum?id=iBExhaU3Lc | Reduces Adam learning-rate resources via parameter partitioning; direct one-state/state-budget threat. |
| GaLore and Q-GaLore | https://arxiv.org/abs/2403.03507; https://arxiv.org/abs/2407.08296 | Memory-efficient optimizer-state reduction via low-rank/quantized gradients; required for memory claims. |
| MicroAdam / LDAdam | https://arxiv.org/abs/2405.15593; https://arxiv.org/abs/2410.16103 | Recent memory-efficient Adam variants via compression/error feedback and low-dimensional statistics. |
| HMAdam/HMAdamW, Sadeghi 2025/2026 | https://openreview.net/forum?id=xRxh48OAAM | Direct OpenReview prior on eliminating first-moment optimizer state; desk rejected, but still a novelty red flag. |
| signSGD/Signum and Lion | https://proceedings.mlr.press/v80/bernstein18a.html; https://arxiv.org/abs/2302.06675 | One-state or low-state sign/momentum baselines; required if C12 claims memory-efficient optimization. |
| SNGM and optimizer benchmarks | https://arxiv.org/abs/2007.13985; https://arxiv.org/abs/2102.06356; https://arxiv.org/abs/2007.01547; https://arxiv.org/abs/1910.05446 | Normalized-gradient and tuning-protocol controls; metric and hyperparameter sensitivity are central to C13. |

## Decisive Boundary Bullets

1. C12 is not novelty-safe if it is simply `Adam/AdamW` with `beta1=0` or update `g / (sqrt(v) + eps)`: that is a no-first-moment Adam setting and is close to RMSProp/Adafactor-style second-moment-only adaptation.
2. Adafactor is the closest old prior for "second-moment-only, low-memory Adam-like training": it uses factored second-moment estimates for matrices, update clipping, parameter-scale updates, and drops momentum in its Transformer setting.
3. A one-state C12 memory claim is crowded by SM3, CAME, Adam-mini, 8-bit AdamW, GaLore/Q-GaLore, MicroAdam, LDAdam, and the direct HMAdam/HMAdamW submission. Frame C12 as a local ablation, not a new optimizer family.
4. If C12 reuses the gradient buffer to avoid storing `m`, HMAdam/HMAdamW is a direct red flag even though it is a desk-rejected OpenReview submission; it makes "eliminating first moment state" unsafe as a novelty claim.
5. C12 can still be useful if it cleanly answers: "Does the first moment help this local workload enough to justify one extra state tensor?" The safe output is a memory/performance tradeoff under matched schedules and byte accounting.
6. C13 Adam-vs-AdamW discrepancies are uninterpretable until weight decay semantics are isolated. Adam with `weight_decay` usually means coupled L2-style decay in the gradient path; AdamW applies decoupled decay outside the moment estimates.
7. For C13, LR and weight decay must be co-tuned. AdamW was introduced partly because decoupling changes the LR/decay interaction, so using the same LR/WD grid for Adam and AdamW can create an artifact.
8. Checkpoint/warm-start effects can dominate C13. Loading model weights but resetting optimizer state, loading incompatible Adam/AdamW state, or measuring inside warmup/bias-correction transients changes effective step size and decay behavior.
9. Metric choice is a gate variable. Early AUC, train loss, validation loss, final AUC, wall time, and memory can rank optimizers differently; optimizer-benchmark sources emphasize tuning protocol and task dependence.
10. If C12 or C13 has only single-seed, early-window, or untuned evidence, it can guide the next probe but cannot support a positive optimizer claim.

## Recommended Comparator Set

For C12:

- AdamW full two-state baseline; Adam with coupled decay; Adam/AdamW with `beta1=0`; RMSProp if available.
- Adafactor, SM3, CAME, Adam-mini, 8-bit AdamW, GaLore/Q-GaLore, and any local compressed-Adam baseline.
- MicroAdam, LDAdam, or HMAdam/HMAdamW if implementation cost is reasonable; otherwise cite as unimplemented prior-art threats.
- SGD, momentum, Nesterov, normalized gradient, SNGM, signSGD/Signum, and Lion.
- Controls: no weight decay, coupled decay, decoupled decay, matched update norm, matched state bytes, same clipping/warmup/schedule, and at least 3 seeds before a positive claim.

For C13:

- Adam and AdamW with `weight_decay=0` to verify implementation equivalence except decoupling path.
- Adam coupled L2, AdamW decoupled decay, and AdamW with parameter groups excluding bias/LayerNorm where relevant.
- Independent LR/WD sweeps for Adam and AdamW; do not reuse a single tuned pair across both.
- Warm-start matrix: fresh optimizer state, loaded compatible state, loaded model-only checkpoint, and post-warmup measurement window.
- Metrics: early AUC, final AUC, validation loss, train loss, calibration metric if used, step norm, parameter norm, update cosine, wall time, and peak optimizer-state memory.

## Safe Claim Language

C12:

- Safe: "A no-first-moment AdamW ablation matched or missed full AdamW on this workload while using one fewer persistent moment tensor."
- Safe: "The first-moment buffer was not worth its memory cost under this specific schedule, model, metric, and comparator set."
- Unsafe: "New one-state Adam," "novel second-moment-only AdamW," or "Adam momentum is unnecessary" without beating the mandatory memory-efficient and simple baselines.

C13:

- Safe: "The observed Adam-vs-AdamW discrepancy is explained or not explained by weight-decay coupling, LR/WD retuning, checkpoint state, and metric choice under the tested controls."
- Safe: "For this workload and metric, decoupled decay changed early AUC/final AUC relative to coupled decay after independent tuning."
- Unsafe: "Adam is better than AdamW" or "AdamW is better than Adam" unless the comparison controls weight decay semantics, tuning budget, warm start, metric, and seeds.

## Gate Red Flags

- Stop or downgrade C12 if `beta1=0` AdamW, Adafactor, or RMSProp matches it within noise at the same state bytes.
- Stop novelty language for C12 if HMAdam/HMAdamW-style gradient-buffer reuse is part of the method.
- Require a stronger gate if memory savings are smaller than 8-bit AdamW or Adam-mini at equal quality.
- Require rerun for C13 if Adam and AdamW differ when `weight_decay=0`; that suggests implementation, state-loading, or schedule mismatch.
- Require rerun if Adam-vs-AdamW rankings flip between early AUC and final validation metric; report both and preselect the decision metric before promotion.
- Do not promote either direction from single-seed, untuned, or warmup-only evidence.

## Search Bounds

This is a bounded source-boundary scan using primary arXiv, PMLR, ACL Anthology, OpenReview, official PyTorch docs, and existing local C1 context. It is not an exhaustive optimizer survey, and no training or code validation was run.
