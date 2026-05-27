# C1 Source Boundary For C5b/C6

Manager: replacement for C1 Rawls  
Date: 2026-05-01  
Scope: narrow source-boundary memo for C5b denominator-aware Adam compression and C6 scalar Adam nonstationarity controls; primary sources preferred; no GPU, no training, no git

## Decision Summary

- **C5b is admissible only as denominator-aware AdamW update fidelity under memory budget.** The C5 result showed raw first-moment cosine can be misleading: rank-16 SVD preserved `m` cosine (`0.9999`) while Adam update cosine collapsed (`0.1174`) after division by `sqrt(v_hat)+eps`. Any follow-up must optimize or constrain the preconditioned update, not claim generic low-rank momentum novelty.
- **C6 is admissible only as scalar control around AdamW.** It should test innovation/noise/loss-slope triggered beta changes, moment reset, or reheat without subspace tracking. The claim space is crowded by Adam variants that already rectify variance, use gradient prediction error, bound effective learning rates, adapt learning rates, or reset around spikes.
- **Minimum positive claim:** "On these tasks and budgets, this controller/compressor improved AdamW update fidelity, stability, memory, or recovery versus the listed comparators." Do not claim a new optimizer family, general Adam replacement, or novelty in low-rank momentum/adaptive control.

## Source List

| Source | Primary link | Boundary relevance |
| --- | --- | --- |
| Adam, Kingma and Ba 2014 | arXiv `1412.6980`, https://arxiv.org/abs/1412.6980 | Defines first/second moment EMA and bias-corrected update. C5b/C6 must preserve or explicitly alter this reference. |
| AdamW, Loshchilov and Hutter 2017 | arXiv `1711.05101`, https://arxiv.org/abs/1711.05101 | Decoupled weight decay reference; comparisons must not confound compression/control with L2-vs-weight-decay behavior. |
| AMSGrad, Reddi et al. 2018 | arXiv `1904.09237`, https://arxiv.org/abs/1904.09237 | Adam convergence/second-moment failure baseline; relevant when changing denominator behavior. |
| Yogi, Zaheer et al. 2018 | NeurIPS PDF, https://proceedings.neurips.cc/paper/2018/file/90365351ccc7437a1309dc64e4db32a3-Paper.pdf | Controls adaptive second-moment growth; comparator if C6 changes beta2/denominator dynamics. |
| Adafactor, Shazeer and Stern 2018 | arXiv `1804.04235`, https://arxiv.org/abs/1804.04235; PMLR, https://proceedings.mlr.press/v80/shazeer18a.html | Factorized second-moment memory and update clipping/scale practices crowd denominator-aware memory claims. |
| 8-bit Optimizers, Dettmers et al. 2022 | arXiv `2110.02861`, https://arxiv.org/abs/2110.02861; OpenReview, https://openreview.net/forum?id=shpkpVXzo3h | Mandatory memory baseline for optimizer-state compression. |
| GaLore, Zhao et al. 2024 | arXiv `2403.03507`, https://arxiv.org/abs/2403.03507; PMLR, https://proceedings.mlr.press/v235/zhao24s.html | Gradient low-rank projection with projected optimizer states; crowds low-rank Adam-state framing. |
| Q-GaLore, Zhang et al. 2024 | arXiv `2407.08296`, https://arxiv.org/abs/2407.08296 | Quantized low-rank projection and adaptive projector updates; mandatory if claiming practical memory efficiency. |
| LDAdam | OpenReview, https://openreview.net/forum?id=Zkp1GuHerF | Low-dimensional adaptive optimization from projected gradient statistics; direct boundary for projection-aware Adam-state claims. |
| H-Fac, Nguyen et al. 2024 | arXiv `2406.09958`, https://arxiv.org/abs/2406.09958; OpenReview, https://openreview.net/forum?id=2soEM2biI3 | Rank-1 factorization for momentum and scaling estimators; direct factorized Adam-state threat. |
| MoFaSGD, Mahdavinia and Mahdavi 2025 | OpenReview `W3D3TVo9a3`, https://openreview.net/forum?id=W3D3TVo9a3 | Dynamically updated low-rank SVD representation of first-order momentum; direct low-rank momentum comparator. |
| MLorc, Shen et al. 2025 | arXiv `2506.01897`, https://arxiv.org/abs/2506.01897; OpenReview, https://openreview.net/forum?id=sw7gHBmXls | Direct momentum low-rank compression for LLM adaptation; strongly crowds C5b if momentum is reconstructed. |
| LoRA-Pre / Taming Momentum, Wang et al. 2026 | arXiv `2602.24283`, https://arxiv.org/abs/2602.24283; OpenReview, https://openreview.net/forum?id=9Q0dNBYeEY | Low-rank decomposition of Adam/Muon momentum state; very direct 2026 threat. |
| Update compression / error feedback, Karimireddy et al. 2019 | arXiv `1901.09847`, https://arxiv.org/abs/1901.09847; PMLR, https://proceedings.mlr.press/v97/karimireddy19a.html | If C5b compresses `m_hat/(sqrt(v_hat)+eps)` or Adam updates, it enters biased compression/error-feedback territory. |
| Deep Gradient Compression, Lin et al. 2017 | arXiv `1712.01887`, https://arxiv.org/abs/1712.01887; OpenReview, https://openreview.net/forum?id=SkhQHMW0W | Sparse update/gradient compression and momentum correction; comparator for update-space compression. |
| signSGD, Bernstein et al. 2018 | arXiv `1810.05291`, https://arxiv.org/abs/1810.05291; OpenReview, https://openreview.net/forum?id=BJxhijAcY7 | If denominator floors/masks make updates sign-like, compare to sign update methods. |
| Lion, Chen et al. 2023 | arXiv `2302.06675`, https://arxiv.org/abs/2302.06675; OpenReview, https://openreview.net/forum?id=ne6zeqLFCZ | Sign-momentum optimizer with one momentum buffer; mandatory if C5b/C6 becomes sign/normalized-momentum-like. |
| ND-Adam, Zhang et al. 2017 | arXiv `1709.04546`, https://arxiv.org/abs/1709.04546 | Normalized direction-preserving Adam; boundary for normalized update claims. |
| LAMB, You et al. 2019 | arXiv `1904.00962`, https://arxiv.org/abs/1904.00962 | Layerwise adaptive moments with normalized/trust-ratio behavior; comparator for normalized Adam-like update controls. |
| RAdam, Liu et al. 2019 | arXiv `1908.03265`, https://arxiv.org/abs/1908.03265 | Rectifies high early variance of adaptive learning rates; key C6 baseline for warmup/nonstationarity controls. |
| AdaBelief, Zhuang et al. 2020 | arXiv `2010.07468`, https://arxiv.org/abs/2010.07468; NeurIPS PDF, https://papers.nips.cc/paper/2020/file/d9d4f495e875a2e075a1a4a6e1b9770f-Paper.pdf | Uses gradient prediction error `(g_t - m_t)^2`; directly crowds innovation-triggered controls. |
| AdaBound, Luo et al. 2019 | arXiv `1902.09843`, https://arxiv.org/abs/1902.09843; OpenReview, https://openreview.net/forum?id=Bkg3g2R9FX | Bounds Adam effective learning rates and transitions toward SGD; comparator for denominator/effective-step clipping. |
| AdaMod, Ding et al. 2019 | arXiv `1910.12249`, https://arxiv.org/abs/1910.12249 | Smooths unexpected large adaptive learning rates with a momental upper bound; comparator for spike/floor controls. |
| YellowFin, Zhang and Mitliagkas 2017 | arXiv `1706.03471`, https://arxiv.org/abs/1706.03471 | Estimates curvature/noise/distance to tune learning rate and momentum; C6 noise/momentum adaptation is not novel broadly. |
| D-Adaptation, Defazio and Mishchenko 2023 | arXiv `2301.07733`, https://arxiv.org/abs/2301.07733; PMLR, https://proceedings.mlr.press/v202/defazio23a.html | Learning-rate-free SGD/Adam variants; comparator if C6 adapts scalar step scale. |
| Hypergradient descent, Baydin et al. 2017/2018 | arXiv `1703.04782`, https://arxiv.org/abs/1703.04782; OpenReview, https://openreview.net/forum?id=BkrsAzWAb | Online learning-rate adaptation for SGD, Nesterov momentum, and Adam; crowds loss-slope/online scalar LR control. |
| MoMo, Schaipp et al. 2024 | PMLR, https://proceedings.mlr.press/v235/schaipp24a.html | Model-based adaptive learning rates for momentum methods, including MoMo-Adam; comparator for scalar Adam LR controllers. |
| SGDR, Loshchilov and Hutter 2016/2017 | arXiv `1608.03983`, https://arxiv.org/abs/1608.03983; OpenReview PDF, https://openreview.net/pdf?id=Skq89Scxx | Scheduled warm restarts; boundary for restart/reheat language. |
| SRSGD, Lu et al. 2020 | arXiv `2002.10583`, https://arxiv.org/abs/2002.10583; OpenReview, https://openreview.net/forum?id=4xzY5yod28y | Scheduled restart momentum; direct comparator for momentum reset/restart variants. |
| Gradient noise scale, McCandlish et al. 2018 | arXiv `1812.06162`, https://arxiv.org/abs/1812.06162 | Establishes measurable gradient-noise scale for batch/optimization decisions. |
| AdaScale SGD, Johnson et al. 2020 | arXiv `2007.05105`, https://arxiv.org/abs/2007.05105 | Adapts learning rates for large-batch training from gradient-noise estimates; comparator for noise-triggered scalar adaptation. |
| diffGrad, Dubey et al. 2019 | arXiv `1909.11015`, https://arxiv.org/abs/1909.11015; IEEE, https://ieeexplore.ieee.org/document/8939562 | Adapts step sizes from immediate gradient differences; relevant to C6 innovation/gradient-change triggers. |
| AdaShift, Zhou et al. 2018 | arXiv `1810.00143`, https://arxiv.org/abs/1810.00143 | Alters Adam denominator timing to decorrelate `v_t` and `g_t`; relevant if C6 changes beta2 or stale/shifted denominators. |
| SPAM, Spike-Aware Adam, 2025 | arXiv `2501.06842`, https://arxiv.org/abs/2501.06842 | Loss/gradient spike-aware Adam with momentum reset and clipping; direct C6 threat for loss-spike controls. |

## C5b: Denominator-Aware Adam Compression

### Safe framing

- "C5b tests whether compressed AdamW state can preserve the **preconditioned update** under a fixed byte/rank budget, after C5 showed raw `m_t` fidelity was insufficient."
- "Variants may compress raw first moment with denominator floors/masks, or compress an update-like tensor `u_t = m_hat/(sqrt(v_hat)+eps)` with an explicit reconstruction/error policy."
- "Denominator floors/masks are stability guards against off-support amplification, not a new adaptive optimizer unless they change the effective learning-rate rule."
- "Positive evidence is task-, rank-, dtype-, schedule-, and implementation-specific. It may justify a larger benchmark only if update cosine, loss, memory, and wall time all clear the gate."

### Unsafe framing

- "Novel low-rank momentum compression" without ruling out MoFaSGD, MLorc, LoRA-Pre, H-Fac, and LDAdam-style projected adaptive state.
- "Adam memory replacement" if the second moment remains dense, hidden, reconstructed transiently at full size, or only moved into a quantized/factorized side state.
- "Denominator-aware compression is new" without checking Adafactor, AdaBound/AdaMod, MLorc/H-Fac/LoRA-Pre equations, and update-compression/error-feedback literature.
- "Compressing the Adam update proves optimizer equivalence." It only proves fidelity under the measured trajectories; it does not prove training robustness under distribution shift.
- "Sign-like or normalized update is an Adam-compression result" if floors/masks collapse to signSGD/Lion/ND-Adam/LAMB-style behavior.

### Minimum comparators before any positive C5b claim

- Full AdamW with identical schedule, precision, clipping, weight decay, and seed.
- The failed C5 naive baselines: raw first-moment SVD, random sketch, and row/column factorization, plus a no-first-moment/SGD-like ablation.
- Denominator-aware ablations: denominator floor grid, energy mask grid, update-like compression, and each variant with/without residual error feedback.
- Memory baselines: 8-bit AdamW/optimizer-state quantization, Adafactor or comparable factorized second moment, GaLore, Q-GaLore, LDAdam, H-Fac, MoFaSGD, MLorc, and LoRA-Pre at matched persistent bytes where implementations permit. If not implemented, include equation-level and memory-inventory comparisons.
- Update-compression baselines: low-rank/SVD update compression with error feedback, sparse/top-k update compression with error feedback, signSGD/Lion, ND-Adam or LAMB if updates are normalized.
- Metrics: per-layer and aggregate update cosine after denominator, relative update norm, denominator-amplified residual norm, eval/train loss, task metric, persistent and peak optimizer-state bytes, temporary reconstruction bytes, wall time, nonfinite/spike count, and at least 3 seeds before a positive direction claim.

## C6: Scalar Adam Nonstationarity Controls

### Safe framing

- "C6 tests scalar controllers layered on AdamW: beta1/beta2 changes, partial/full moment reset, or temporary reheat triggered by innovation, gradient noise, loss slope, or loss/gradient spike signals."
- "The method uses no Oja, no subspace tracking, and no low-rank projector. It is an AdamW control policy."
- "A positive result means improved recovery/stability under specified nonstationary stressors at matched compute and tuning budget."
- "Triggers must be audited for false positives: warmup, scheduled LR changes, data-order changes, mixed-precision scaler events, clipping, and checkpoint restarts can all mimic nonstationarity."

### Unsafe framing

- "Novel Adam nonstationarity solution" without comparison to RAdam, AdaBelief, AdaBound/AdaMod, YellowFin, D-Adaptation, hypergradient/MoMo, SGDR/SRSGD, diffGrad/AdaShift, and SPAM.
- "Innovation-based Adam" as broad novelty: AdaBelief already uses prediction error `(g_t - m_t)^2`; diffGrad uses gradient differences.
- "Loss-spike triggered reset is new": SPAM directly targets gradient/loss spikes with momentum reset and clipping.
- "Noise-adaptive momentum/LR is new": YellowFin, gradient-noise-scale work, and AdaScale already use noise/curvature/batch signals for adaptation.
- "Learning-rate-free" or "tuning-free" unless D-Adaptation/hypergradient/MoMo-style baselines are matched under equal tuning budget.

### Minimum comparators before any positive C6 claim

- Strong AdamW baseline with tuned LR, warmup, cosine/linear decay, clipping, decoupled weight decay, and unchanged betas.
- AdamW restart/reset ablations: scheduled reset, random reset, loss-spike reset, beta1-only reset, beta2-only reset, full moment reset, and LR-only reheat without moment reset.
- Adaptive Adam variants: RAdam, AdaBelief, AdaBound or AdaMod, AMSGrad/Yogi, AdaShift or diffGrad where innovation/gradient-difference triggers are used.
- Scalar tuning methods: YellowFin, D-Adapt Adam/SGD, hypergradient Adam, and MoMo-Adam where practical.
- Spike/noise baselines: SPAM for loss/gradient spikes; gradient-noise-scale or AdaScale-style rule if the trigger uses noise estimates.
- Restart comparators: SGDR and SRSGD if reheat/restart language or schedules are used.
- Metrics: loss area after induced shift/spike, recovery time to pre-shift loss trend, final metric, instability/nonfinite count, false-trigger rate in stationary segments, trigger latency, update norm spike ratio, effective LR distribution, beta/reset history, and at least 3 seeds for a positive stability claim.

## Search Bounds

Searched primary arXiv, PMLR, NeurIPS, OpenReview, IEEE pages, and existing local C1/C5 artifacts. This is a bounded source-boundary scan, not an exhaustive optimizer survey. I did not inspect every PDF equation in full, did not run code or training, and did not validate implementation availability for every comparator. The main unresolved source risk is exact denominator handling inside the newest low-rank momentum methods; C5b should check MLorc, LoRA-Pre, H-Fac, and LDAdam equations before claiming any denominator-specific distinction.
