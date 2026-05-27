# C17 First-Moment Utility Prior And Direction Scout

Date: 2026-05-01  
Owner: C17/Ampere continuation  
Scope: bounded prior-art scan and cheap directions for predicting when Adam's first-moment buffer is worth memory/compute  
Workspace: `research/cycle-first-moment-utility-prior/`  
Compute: no GPU, no training, no git

## Summary

The safe C17 target is not a new optimizer. It is a diagnostic: predict, from a short matched-gradient window, whether AdamW's first-moment buffer improves a predeclared downstream metric enough to justify one extra persistent state tensor. The prior art already covers momentum usefulness, gradient-noise scale, adaptive momentum/LR tuning, learned optimizers, and memory-efficient Adam variants. A useful next cycle should test low-dimensional predictors under strict task/LR/warm-start controls.

## Primary Sources

| Source | Link | Boundary relevance |
| --- | --- | --- |
| Adam, Kingma and Ba 2014 | https://arxiv.org/abs/1412.6980 | Defines first- and second-moment estimates; `beta1=0` is a built-in no-first-moment ablation. |
| Momentum and initialization, Sutskever et al. 2013 | https://proceedings.mlr.press/v28/sutskever13.html | Shows momentum can be crucial with careful initialization and schedules; not a memory-utility predictor. |
| Why Momentum Really Works, Goh 2017 | https://distill.pub/2017/momentum | Mechanistic boundary: momentum accelerates persistent directions but can oscillate; diagnostic framing should use direction persistence, not vague "smoothing." |
| YellowFin, Zhang and Mitliagkas 2017 | https://arxiv.org/abs/1706.03471 | Crowds adaptive momentum/LR tuning; C17 should not claim adaptive beta novelty without comparing this family. |
| Gradient noise scale, McCandlish et al. 2018 | https://arxiv.org/abs/1812.06162 | Primary source for small-sample signal/noise diagnostics; useful covariate but not first-moment-specific by itself. |
| Hyperparameter discipline, Smith 2018 | https://arxiv.org/abs/1803.09820 | LR, batch size, momentum, and weight decay are coupled; C15/C17 must control LR and schedule. |
| RAdam, Liu et al. 2019 | https://arxiv.org/abs/1908.03265 | Early-stage adaptive-learning-rate variance/warmup prior; first-moment utility can be confused with warmup/bias-correction effects. |
| AdaBelief, Zhuang et al. 2020 | https://arxiv.org/abs/2010.07468; https://openreview.net/forum?id=VMSb9HxqO8 | Uses deviation from EMA gradient as trust signal; directly crowds "gradient prediction residual" diagnostics. |
| signSGD/Signum, Bernstein et al. 2018 | https://proceedings.mlr.press/v80/bernstein18a.html; https://arxiv.org/abs/1810.05291 | Sign persistence and majority direction are established optimizer mechanisms; required comparator for sign-based predictors. |
| SNGM, Zhao et al. 2020 | https://arxiv.org/abs/2007.13985; https://openreview.net/forum?id=xoPj3G-OKNM | Normalized-momentum comparator; prevents over-attributing direction persistence to Adam first moment. |
| Adafactor, Shazeer and Stern 2018 | https://arxiv.org/abs/1804.04235; https://proceedings.mlr.press/v80/shazeer18a.html | Memory-efficient adaptive optimizer with momentum dropped in the main Transformer setup; a direct boundary for no-first-moment memory claims. |
| Adam-mini, Zhang et al. 2024 | https://arxiv.org/abs/2406.16793; https://openreview.net/forum?id=iBExhaU3Lc | Memory-efficient Adam-state allocation prior; C17 should frame state allocation as local heuristic unless compared. |
| Learned optimizer work, Andrychowicz et al. 2016 | https://arxiv.org/abs/1606.04474 | Crowds learned state-allocation/update policies from gradient histories; C17 should keep predictors scalar/simple. |
| Hypergradient descent, Baydin et al. 2017/2018 | https://arxiv.org/abs/1703.04782 | Crowds online optimizer hyperparameter adaptation; useful comparator family for adaptive beta/LR claims. |
| BigGAN, Brock et al. 2018 | https://arxiv.org/abs/1809.11096 | Practical reminder that low/zero `beta1` can be a valid task-specific setting; absence of first moment is not inherently broken. |

## Boundary Bullets

- Known: Adam's first moment is an EMA gradient predictor/update smoother; the clean no-first-moment control is Adam/AdamW with `beta1=0`, not a new method.
- Known: momentum is valuable when gradient directions persist and the LR/momentum pair is well tuned; it is harmful or unnecessary when directions oscillate, noise dominates, or LR already accounts for the useful displacement.
- Known: gradient noise scale is a primary signal/noise diagnostic, but it predicts batch-size/useful-noise regimes more directly than first-moment utility. It must be combined with direction persistence or innovation statistics.
- Crowded: adaptive momentum or beta1 policies are covered by YellowFin, hypergradient methods, D-Adaptation/Prodigy-style LR adaptation, learned optimizers, and many Adam variants. C17 should not propose online beta1 control as novelty.
- Crowded: "gradient prediction residual" is close to AdaBelief's use of `g_t - m_t`; safe use is as an explanatory diagnostic or offline predictor.
- Crowded: sign persistence is an optimizer family boundary because signSGD/Signum and Lion-style sign momentum already exploit sign-level direction stability.
- Crowded: memory-worth claims must compare Adafactor, Adam-mini, 8-bit/quantized-state proxies, sign/Lion, SGD/momentum/Nesterov, and normalized/SNGM when moving beyond diagnostics.
- Safe language: "early statistic X predicts the paired AdamW-vs-vonly gap on these cached tasks after controlling for LR/task/seed" or "statistic X is a useful diagnostic for whether the first-moment buffer paid for itself locally."
- Unsafe language: "momentum is unnecessary," "new adaptive first-moment allocator," "general predictor of Adam utility," or "gradient noise scale explains Adam's first moment" from small cached tasks.

## Cheap Follow-Up Hypotheses

### H1: Directional Autocorrelation Predicts First-Moment Utility

Hypothesis: high early lag-1/lag-k gradient cosine predicts positive AdamW-vs-vonly utility because the EMA direction is a useful low-pass predictor.

- Statistics: per-parameter and per-layer `cos(g_t, g_{t-1})`, `cos(g_t, EMA(g)_{t-1})`, autocorrelation half-life, and fraction of negative-lag windows.
- Target: paired utility `U = metric(vonly) - metric(AdamW)` for loss-like metrics, or `U = metric(AdamW) - metric(vonly)` for accuracy/AUC, under matched LR/WD and also best-per-family LR.
- Baselines: gradient norm, update norm, random statistic, task ID, LR-only predictor, noise scale alone, sign persistence alone.
- Stop: Spearman within task/LR < `0.3`, ROC-AUC for top-tertile utility < `0.65`, or signal disappears under leave-one-task-out.
- Promote: within-task Spearman >= `0.5` and leave-one-task-out ROC-AUC >= `0.7` across at least two cached tasks.

### H2: Sign Persistence Separates Momentum Benefit From Sign/Lion Benefit

Hypothesis: coordinate sign persistence predicts whether first-moment memory helps, but if sign baselines match AdamW then the signal is not specifically Adam first-moment utility.

- Statistics: coordinate sign agreement `mean(1[sign(g_t)=sign(g_{t-1})])`, sign-flip rate, sign majority margin over calibration window, and layerwise sign entropy.
- Baselines: signSGD/Signum, Lion-like sign momentum, SGD/Nesterov, normalized momentum/SNGM, v-only AdamW.
- Stop: sign persistence predicts Lion/sign wins as well as AdamW-vonly gap, or the statistic is only a proxy for LR/update norm.
- Promote: sign persistence predicts AdamW-vonly utility after controlling for sign/Lion performance and LR, with partial Spearman >= `0.4`.

### H3: Innovation Ratio Detects Harmful Or Useless First Moment

Hypothesis: large normalized innovation `||g_t - m_{t-1}|| / (||g_t|| + eps)` predicts cases where first moment is stale or harmful; small innovation predicts useful momentum.

- Statistics: AdaBelief-style residual norm, residual sign-flip rate, cosine between residual and current gradient, and per-layer innovation spikes.
- Baselines: AdaBelief-style centered second moment if cheap, RAdam/warmup control, v-only AdamW, full AdamW, Nesterov.
- Stop: innovation only tracks early loss or warmup step number, or loses significance when measured after bias-correction/warm-start controls.
- Promote: innovation ratio explains >`25%` of cross-cell paired utility variance beyond task/LR fixed effects, and high-innovation cells are reliably better with v-only or lower beta1.

### H4: Noise-Scale-Conditioned Direction Persistence

Hypothesis: momentum is worth memory only in cells with both enough directional persistence and not-too-high gradient noise scale. Autocorrelation alone should fail in high-noise cells.

- Statistics: McCandlish-style small-batch gradient noise scale, gradient SNR `||mean(g)||^2 / trace(cov(g))`, autocorrelation, and interaction `autocorr / (1 + noise_scale)`.
- Baselines: noise-only predictor, autocorr-only predictor, LR-only predictor, batch-size proxy, AdamW/v-only at matched LR.
- Stop: interaction term fails to beat either component alone by at least `0.05` ROC-AUC.
- Promote: interaction improves top-tertile first-moment utility ROC-AUC by >= `0.08` over the best single statistic on at least two tasks.

### H5: Frozen Per-Layer Beta1 Allocation From Calibration Stats

Hypothesis: a frozen layerwise choice `beta1 in {0, 0.9}` based on early autocorrelation/innovation can match AdamW with less state than full first moment.

- Method: calibrate for `K` steps, assign first-moment state only to layers with high autocorrelation and low innovation/noise, then freeze; no online routing.
- Baselines: all AdamW, all v-only, random same-byte allocation, size-only allocation, high-autocorr-only, low-innovation-only, Adam-mini/Adafactor if moving to memory claims.
- Stop: random or size-only same-byte allocation matches within `1%` loss and `0.5` pp accuracy, or all-vonly/all-AdamW dominates.
- Promote: frozen diagnostic allocation saves >= `25%` first-moment state and matches AdamW within `1%` loss on >= `2/3` tasks while beating same-byte controls.

## Advice For Interpreting C15

Meaningful C15 statistics:

- Paired statistics computed on the same batches, same checkpoint, same LR/WD, and same evaluation horizon as the AdamW-vonly comparison.
- Within-task and within-LR rank correlations; pooled correlations are secondary because C13 showed LR grid can flip winners.
- Leave-one-task-out prediction from cached MNIST/Fashion-MNIST/digits cells; a statistic that fails transfer is only a task descriptor.
- Partial correlations or simple regressions with fixed effects for task, LR, seed, warm-start/cold-start, and horizon style.
- Directional metrics: `cos(g_t,g_{t-1})`, `cos(g_t,m_{t-1})`, sign persistence, innovation ratio, gradient SNR/noise scale, update norm, and AdamW-vonly update cosine.
- Layerwise distributions, not only global means: top-layer or bias/vector dominance can fake a global signal.

Likely confounds:

- LR grid/task confound: C13 found the LR grid explained C10/C11 ranking flips. If C15 uses best-per-optimizer LR without paired same-LR analysis, first-moment utility is not identified.
- Warm-start/bias-correction confound: inherited Adam moments versus fresh v-only state can change early effective step size. Report both or keep C15 strictly paired from identical initialization.
- Metric confound: early AUC, final loss, and final accuracy can disagree. Preselect the target before fitting predictors and report the others as secondary.
- Update-scale confound: momentum can look useful because its update norm is better tuned. Include matched update-norm or normalized-step controls.
- Task-difficulty confound: high noise scale may just identify Fashion-MNIST versus digits. Require within-task evidence.

Interpretation rule: C15 can promote a direction only if a statistic predicts the paired AdamW-vonly gap within at least two tasks after LR/task controls. Otherwise, treat it as descriptive logging.

## Recommended Next Cycles After C15/C16

1. If C15 finds a robust predictor: run a **C18 frozen beta1 allocation probe** using H5 with random/size-only same-byte controls and no online routing.
2. If C15 finds only autocorrelation/noise descriptive signal: run a **C18 diagnostic replication** on a second model family or cached CIFAR-10 subset before any optimizer intervention.
3. If C15 is negative and C16 confirms LR artifacts: stop first-moment utility prediction as an active branch; keep C14 comparator notes as support only.
4. If C16 shows Adam-family LR retuning erases v-only/simple wins: require all future first-moment claims to use independent LR/WD sweeps and matched update-norm analysis.
5. If C15 points to sign persistence rather than EMA utility: pivot only to a **sign/Lion baseline audit**, not to Adam first-moment allocation.

## Search Bounds

Searched primary arXiv, PMLR, OpenReview, Distill, and local reports/portfolio for first-moment Adam, momentum, gradient noise scale, sign persistence, adaptive beta/LR, learned optimizers, and memory-efficient Adam variants. This is a bounded direction scout, not a broad optimizer survey. No GPU or training was run.
