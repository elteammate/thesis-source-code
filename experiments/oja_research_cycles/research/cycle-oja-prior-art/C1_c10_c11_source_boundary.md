# C1 C10/C11 Source Boundary

Manager: team-lead continuation for C1/Ampere  
Date: 2026-05-01  
Scope: C10 layerwise state-budget curriculum and C11 simple momentum/normalization audit; no GPU, no training, no git

## Decision Summary

C7 loss-validated selection and C9 Muon/polar positive-control are stopped. The active follow-up is not another online selector; it is a static state-budget allocation pass plus a stricter simple-baseline audit.

C10 is admissible only as a **static, early-calibrated optimizer-state allocation policy**: use an initial no/low-cost calibration window with exact SVD, gradient-noise, norm, shape, and layer metadata, then freeze per-layer choices such as AdamW, Adafactor/CAME/SM3-style factored state, GaLore/Q-GaLore-style low-rank state, 8-bit state, SGD/momentum, Lion/sign, or normalized updates. It must not be framed as online Oja control, adaptive routing, or a new optimizer family.

C11 is admissible as a **baseline audit**. Since fixed momentum/full-gradient often survived cheap gates and C9 Muon did not beat AdamW early AUC, the next value is careful tuning, scale matching, and diagnostics for simple optimizers before adding any new mechanism.

## Source List

| Source | Primary link | Boundary relevance |
| --- | --- | --- |
| AdamW, Loshchilov and Hutter 2019 | arXiv `1711.05101`, https://arxiv.org/abs/1711.05101; OpenReview, https://openreview.net/forum?id=Bkg6RiCqY7 | Required strong adaptive baseline with decoupled weight decay. |
| Adafactor, Shazeer and Stern 2018 | arXiv `1804.04235`, https://arxiv.org/abs/1804.04235 | Factored second-moment memory for matrices; direct prior for cheap state on selected layers. |
| SM3, Anil et al. 2019 | arXiv `1901.11150`, https://arxiv.org/abs/1901.11150; OpenReview, https://openreview.net/forum?id=SylMyBHg8S | Memory-efficient adaptive state with reduced auxiliary memory; comparator for state-budget allocation. |
| 8-bit optimizers, Dettmers et al. 2022 | arXiv `2110.02861`, https://arxiv.org/abs/2110.02861; OpenReview, https://openreview.net/forum?id=shpkpVXzo3h | Quantized optimizer-state baseline; layer exceptions such as embeddings are relevant to C10 routing. |
| CAME, Luo et al. 2023 | ACL Anthology, https://aclanthology.org/2023.acl-long.243/; DOI `10.18653/v1/2023.acl-long.243`; arXiv `2307.02047`, https://arxiv.org/abs/2307.02047 | Confidence-guided memory-efficient adaptive optimizer; required if claiming stability under cheap state. |
| Adam-mini, Zhang et al. 2024 | arXiv `2406.16793`, https://arxiv.org/abs/2406.16793; OpenReview, https://openreview.net/forum?id=iBExhaU3Lc | Direct prior for reducing Adam's per-parameter learning-rate resources via block/layer structure. |
| GaLore, Zhao et al. 2024 | PMLR, https://proceedings.mlr.press/v235/zhao24s.html; arXiv `2403.03507`, https://arxiv.org/abs/2403.03507 | Low-rank gradient projection and optimizer-state memory reduction; comparator for SVD-derived allocation. |
| Q-GaLore, Zhang et al. 2024 | arXiv `2407.08296`, https://arxiv.org/abs/2407.08296 | Layer-adaptive low-rank gradients and projection update frequency based on convergence statistics. |
| LARS, You et al. 2017 | arXiv `1708.03888`, https://arxiv.org/abs/1708.03888 | Layerwise update scaling for momentum; relevant to C11 layerwise normalized baselines. |
| LAMB, You et al. 2019 | arXiv `1904.00962`, https://arxiv.org/abs/1904.00962; OpenReview, https://openreview.net/forum?id=Syx4wnEtvH | Layerwise adaptive moments; required comparator for layerwise adaptive claims. |
| Large-batch optimizer reality check, Nado et al. 2021 | arXiv `2102.06356`, https://arxiv.org/abs/2102.06356 | Shows strong Nesterov/Adam baselines can match layerwise optimizers; supports C11 audit-first framing. |
| Gradient noise scale, McCandlish et al. 2018 | arXiv `1812.06162`, https://arxiv.org/abs/1812.06162 | Primary source for gradient-noise features used in C10 calibration. |
| SWATS, Keskar and Socher 2017 | arXiv `1712.07628`, https://arxiv.org/abs/1712.07628 | Adam-to-SGD switching prior; C10 must distinguish frozen per-layer allocation from dynamic switching. |
| signSGD/Signum, Bernstein et al. 2018 | PMLR, https://proceedings.mlr.press/v80/bernstein18a.html; arXiv `1810.05291`, https://arxiv.org/abs/1810.05291 | Sign and sign-momentum baselines for C11 and cheap-state layers. |
| Lion, Chen et al. 2023 | arXiv `2302.06675`, https://arxiv.org/abs/2302.06675; OpenReview, https://openreview.net/forum?id=ne6zeqLFCZ | One-buffer sign momentum optimizer; required simple-state comparator. |
| ND-Adam, Zhang et al. 2017 | arXiv `1709.04546`, https://arxiv.org/abs/1709.04546; OpenReview, https://openreview.net/forum?id=HJSA_e1AW | Normalized direction-preserving adaptive baseline. |
| SNGM, Zhao et al. 2020 | arXiv `2007.13985`, https://arxiv.org/abs/2007.13985; OpenReview, https://openreview.net/forum?id=xoPj3G-OKNM | Stochastic normalized gradient descent with momentum; direct C11 normalized-momentum comparator. |
| AdEMAMix, Pagliardini et al. 2024 | arXiv `2409.03137`, https://arxiv.org/abs/2409.03137; OpenReview, https://openreview.net/forum?id=jj7b3p5kLY | Strong Adam-family baseline using mixed EMAs; include before claiming simple baselines are saturated. |

## Safe Claims

- "C10 tests whether a frozen per-layer state-budget policy chosen from an early exact-SVD/noise calibration window improves the local memory/performance tradeoff."
- "C10 is an empirical allocation heuristic over known optimizers/states, not an online controller or new optimizer."
- "Layer features such as rank, noise scale, update norm, tensor shape, and early loss sensitivity can be reported as predictors only for the tested workload."
- "C11 audits whether tuned SGD/Nesterov, normalized momentum, sign/Lion, and AdamW-family baselines explain previous apparent wins."
- "If C10 wins, the safe claim is local memory savings at matched loss/quality versus a fixed baseline under a frozen policy and fixed byte budget."

## Unsafe Claims

- "Novel optimizer-state allocation" without comparing Adam-mini, Adafactor, SM3, CAME, GaLore, Q-GaLore, 8-bit optimizers, LARS/LAMB, and SWATS-like hybrids.
- "Oja-free control solves layer routing" if the policy is trained/tuned online or adjusted after calibration.
- "Exact SVD calibration is practical at scale" without wall-time, memory, and calibration-token accounting.
- "SGD/momentum is better than AdamW" from untuned or unmatched schedules, weight decay, clipping, warmup, or update norm budgets.
- "C10 generalizes across architectures" from a single model, seed, token budget, or layer taxonomy.

## Minimum Comparators

- Full AdamW and 8-bit AdamW with matched schedule, warmup, clipping, weight decay, precision, and token budget.
- Adafactor, SM3, CAME, Adam-mini, GaLore, Q-GaLore, and any available local compressed-Adam baseline under the same state-byte budget.
- SGD, momentum, Nesterov, LARS, LAMB, normalized gradient, normalized momentum/SNGM, signSGD/Signum, Lion, and AdEMAMix.
- Static hand baselines: all-AdamW, all-cheap-state, embeddings/heads full AdamW with cheap state elsewhere, attention/MLP split, high-rank-only AdamW, high-noise-only AdamW.
- Policy controls: random layer allocation at same byte budget, same allocation from shuffled calibration labels, and oracle-after-run allocation reported only as an upper bound.
- For C11: tune learning rate, weight decay, momentum/beta, clipping, warmup, and update-norm scale with at least 3 seeds before any positive claim.

## Required Metrics

- Memory: optimizer-state bytes per layer and total, peak memory, calibration overhead, and steady-state wall time.
- Quality: train loss, validation loss/AUC or task metric, early AUC, final metric, instability/nonfinite count.
- Diagnostics: per-layer rank spectrum, explained gradient energy, gradient-noise scale/SNR, update norm, update cosine among AdamW, SGD/momentum, normalized, sign/Lion, and selected cheap state.
- Decision audit: frozen layer assignment, feature thresholds, byte budget, and all excluded layers.

## Search Bounds

Searched primary arXiv, PMLR, ACL Anthology, OpenReview, NeurIPS/OpenReview artifacts, and existing local C1 notes for memory-efficient optimizers, layerwise adaptation, low-rank/rank allocation, quantized optimizer states, optimizer switching, sign/normalized momentum, and strong simple baselines. This is a bounded source-boundary scan, not an exhaustive optimizer survey. No code, GPU, or training was run.
