# C58 Introspection Next Directions

## Introspector View

C58 is a no-training scout after the C52 backlog was mostly consumed: C54 ADOPTW, C55 spike/norm control, C56 MARS-AdamW, and active C57 LR-squared weight decay cover the most obvious post-AGC AdamW-family variants. The useful next portfolio move is not another masking, clipping, Oja, Muon, sign, memory-state, or previous-gradient correction cycle. The best fresh lanes are cheap mechanisms that change AdamW's denominator semantics, curvature signal, sharpness target, or outer-loop averaging while keeping AdamW/C-AdamW tuning fairness and C23/C42 methodology gates from the start.

This is a bounded scout, not a literature review. Online spot checks were limited to sources that materially changed the direction set:

- Adam+/SNR-guided centered variance: OpenReview `ll6bxOyKf0`, accessed 2026-05-01, https://openreview.net/forum?id=ll6bxOyKf0
- VRAdam: ICLR 2026 OpenReview `6BhduwrCp3` and arXiv `2505.13196`, accessed 2026-05-01, https://openreview.net/forum?id=6BhduwrCp3 and https://arxiv.org/abs/2505.13196
- Sophia: OpenReview `WAujq2apRW` / arXiv `2305.14342`, accessed 2026-05-01, https://openreview.net/forum?id=WAujq2apRW and https://arxiv.org/abs/2305.14342
- Lookahead: OpenReview `BklyySSlIS`, accessed 2026-05-01, https://openreview.net/forum?id=BklyySSlIS
- SAM: arXiv `2010.01412`, accessed 2026-05-01, https://arxiv.org/abs/2010.01412
- Gradient Centralization: arXiv `2004.01461`, accessed 2026-05-01, https://arxiv.org/abs/2004.01461
- LAMB: Papers With Code method page and original large-batch framing, accessed 2026-05-01, https://paperswithcode.com/method/lamb
- Optimizer benchmarking caution: ICLR 2026 OpenReview `2J51qUZ0iG`, accessed 2026-05-01, https://openreview.net/forum?id=2J51qUZ0iG

## Strategy Risks

- **Tuning artifacts remain the dominant failure mode.** C39 and the ICLR 2026 optimizer-benchmarking spot check both warn that under-tuned AdamW can create false optimizer wins. Every hypothesis below requires matched AdamW/C-AdamW LR, WD, beta, schedule, and where relevant equal-backward or equal-wall controls.
- **Several fresh mechanisms are adjacent to stopped branches.** VRAdam and LAMB touch update norms, Sophia and SAM use clipping or curvature, and centered-variance AdamW resembles AdaBelief. These are admissible only with explicit identity controls that prove the result is not C55 spike/norm control, C57 WD scheduling, C45/C51 clipping, C4 covariance, or old AdaBelief with a renamed denominator.
- **Cached small tasks are falsifiers, not validators.** Passing MNIST/Fashion/digits would justify promotion to a reviewed plan, not a broad LLM, ImageNet, or distributed-optimizer claim.

## Fresh Hypotheses

### H1: Centered-Variance AdamW / SNR-Denominator Control

- **Hypothesis:** Replacing AdamW's raw second moment with a central/noise estimate, such as `E[g^2] - E[g]^2` or an AdaBelief-style residual `(g - m)^2`, improves early optimization when AdamW's denominator over-penalizes high-signal coordinates.
- **Source grounding:** Adam+/SNR-guided OpenReview submission and AdaBelief lineage; this is a denominator-semantics lane, not a new first-moment or sign lane.
- **Explicit exclusions:** Not v-only/no-first-moment, not Lion/sign, not ADOPTW delayed-denominator ordering, not MARS previous-gradient correction, not C55 norm clipping, not C57 weight decay.
- **Required controls:** Tuned AdamW, exact C-AdamW, AdaBelief-style residual variance, raw-moment AdamW with the same beta/epsilon grid, centered variance with floor/epsilon sweeps, and a denominator-floor ablation.
- **Cheap gate:** CPU-only smoke on `sklearn_digits` plus optional cached MNIST/Fashion if smoke survives; 3 seeds before promotion. Continue only if the centered-denominator method beats tuned AdamW by `>=3%` early-loss AUC on at least `2/3` tasks, has final loss within `1%`, accuracy within `0.5 pp`, and survives the AdaBelief/residual and epsilon/floor controls.
- **Stop rule:** Stop if the gain disappears under matched epsilon/beta2/floor tuning, if AdaBelief explains the result, or if the central variance frequently goes near-zero and becomes an implicit sign/normalized-gradient method.

### H2: VRAdam-Style Velocity Damping At The Edge Of Stability

- **Hypothesis:** Penalizing large optimizer velocity can widen the stable LR band and reduce high-LR oscillation without the clean-regime false positives that hurt C55 or the per-coordinate clipping failures from C45/C51.
- **Source grounding:** VRAdam ICLR 2026 poster/arXiv; mechanism is global or groupwise velocity-regularized damping layered on Adam, not spike detection.
- **Explicit exclusions:** Not AGC, RMS update clipping, global gradient clipping, C55 spike reset, C57 WD scaling, Orthogonal-AdamW, or MARS.
- **Required controls:** Tuned AdamW over a widened LR grid, exact C-AdamW, AdamW with matched update-RMS clipping, AdamW with post-update norm cap, and VRAdam with damping disabled.
- **Cheap gate:** No-GPU CPU high-LR stress on digits first, then one tiny `<=2GB` image smoke only if digits shows a larger stable LR band. Continue only if VRAdam expands the non-divergent LR region and its best tuned row beats tuned AdamW by `>=3%` early-loss AUC on `2/3` cells with `<=1%` clean-regime regression.
- **Stop rule:** Stop if a matched update-clipping or lower-LR AdamW row matches it, if damping simply selects a smaller effective LR, or if wall time exceeds `1.25x` AdamW for no metric-linked stability gain.

### H3: Sophia-G / Diagonal Curvature AdamW Smoke

- **Hypothesis:** A cheap diagonal Gauss-Newton/Hessian EMA can outperform AdamW's gradient-variance denominator on regimes where curvature scale, not gradient covariance, is the actionable preconditioner.
- **Source grounding:** Sophia uses lightweight diagonal Hessian/Gauss-Newton estimates and clipped second-order updates.
- **Explicit exclusions:** Not Oja/covariance subspaces, not C4 covariance-curvature alignment, not Shampoo/SOAP/Muon, and not a generic clipping revival.
- **Required controls:** Tuned AdamW, exact C-AdamW, Sophia-G or Sophia-H, AdamW with the same ratio clipping but no curvature denominator, AdamW with same extra backward/equal wall budget, and a stale-curvature ablation.
- **Cheap gate:** First run a no-training or tiny-batch diagnostic measuring diagonal curvature stability and curvature-denominator correlation with per-coordinate update clipping. Only if positive, admit a `<=2GB` tiny smoke. Continue if Sophia beats tuned AdamW by `>=3%` early-loss AUC on at least `2/3` tasks, has final no-harm, and overhead is `<=1.5x` under equal examples.
- **Stop rule:** Stop if diagonal curvature is too noisy, if ratio clipping explains the gain, or if equal-wall AdamW/C-AdamW catches up.

### H4: Lookahead / Slow-Weight AdamW Wrapper

- **Hypothesis:** A slow-weight outer loop can reduce optimizer trajectory variance and improve final generalization without changing AdamW's internal moment semantics.
- **Source grounding:** Lookahead maintains fast and slow weights around an inner optimizer and is explicitly orthogonal to Adam-style moment changes.
- **Explicit exclusions:** Not C6 scalar reset, not C55 reset-on-spike, not C26 schedule-free/DoG/D-Adaptation, not v-only, not C-AdamW mask cadence.
- **Required controls:** Tuned AdamW, exact C-AdamW, AdamW with EMA evaluation-only weights, SWA-style checkpoint averaging if cheap, Lookahead+AdamW, and Lookahead+C-AdamW only if the first pass survives.
- **Cheap gate:** CPU cached tasks with no extra backward; account for extra slow-weight persistent bytes. Continue if Lookahead improves final loss by `>=2%` or accuracy by `>=0.5 pp` on `2/3` tasks while early-loss AUC regresses by `<=1%` versus the same tuned inner optimizer.
- **Stop rule:** Stop if EMA-only evaluation matches it, if benefits appear only under under-tuned inner AdamW, or if extra weight state violates the local memory/accounting gate.

### H5: Periodic SAM / Sharpness-Aware AdamW As An Equal-Compute Wrapper

- **Hypothesis:** Sharpness-aware perturbation can improve final validation quality where early-loss optimizers saturate, but only if it survives equal-backward and equal-wall controls.
- **Source grounding:** SAM minimizes neighborhood loss rather than only current loss; recent SAM variants keep the sharpness mechanism active in optimizer work.
- **Explicit exclusions:** Not C4 curvature-covariance, not Sophia's diagonal curvature denominator, not update clipping, not gradient-agreement filtering, and not a memory-efficient optimizer.
- **Required controls:** Tuned AdamW and C-AdamW with equal backward budget, AdamW with doubled steps or matched wall time, SAM-AdamW every step, periodic SAM every `k` steps, and perturbation-radius sweeps.
- **Cheap gate:** One CPU or `<=2GB` tiny CNN/digits smoke. Promote only if periodic SAM improves final validation loss/accuracy on `2/3` cells after equal-backward accounting and does not worsen early-loss AUC per wall-clock by more than `1%`.
- **Stop rule:** Stop if extra compute explains the result, if only final training loss improves, or if perturbation radius tuning is more important than the sharpness mechanism.

### H6: Gradient Centralization / Moment Centralization AdamW

- **Hypothesis:** Centering weight gradients or moment tensors within convolutional/linear filters removes unhelpful mean-gradient components and improves conditioning before AdamW moments are computed.
- **Source grounding:** Gradient Centralization and moment-centralization papers report this as a direct gradient/moment transformation compatible with Adam-like optimizers.
- **Explicit exclusions:** Not Orthogonal-AdamW because it does not use previous-gradient Gram-Schmidt; not GAF because it does not filter microbatches; not Oja because it does not track subspaces; not C55 norm stabilization.
- **Required controls:** Tuned AdamW, exact C-AdamW, AdamW with gradient centralization before moment update, AdamW with centralization after moment update, bias/LayerNorm exclusion, and a CNN-only versus MLP ablation.
- **Cheap gate:** CPU or tiny `<=2GB` Fashion/MNIST CNN first; digits MLP is a continuity check, not the main gate. Continue only if centralized AdamW beats tuned AdamW by `>=3%` early-loss AUC on both image CNN cells or one image cell plus stable final improvement, with no state increase and no C42 flags.
- **Stop rule:** Stop if gains are confined to excluded parameter groups, if C-AdamW explains the effect, or if centralization harms shuffled/IID clean cells.

### H7: Layerwise Trust-Ratio AdamW For Large-Batch Stress

- **Hypothesis:** Layerwise update-to-weight trust ratios can stabilize high-batch or high-LR regimes where per-parameter AdamW adaptivity chooses poor layerwise step magnitudes.
- **Source grounding:** LAMB/LARS-style layerwise adaptive scaling remains a distinct mechanism from per-coordinate AdamW and is widely used for large-batch training.
- **Explicit exclusions:** Not AGC or update clipping because it scales the optimizer update by layerwise trust ratio rather than clipping gradients; not C57 weight-decay scheduling; not C25 layerwise state allocation.
- **Required controls:** Tuned AdamW across LR/batch grid, exact C-AdamW, AGC-style AdamW only as a negative/historical control, global clipping, trust-ratio AdamW with and without weight-decay exclusion, and same-batch-size AdamW with lower LR.
- **Cheap gate:** No-GPU large-batch stress on cached digits/image subsets; promote only if trust-ratio AdamW reduces large-batch early-AUC harm by `>=3%` versus tuned AdamW/C-AdamW with final no-harm and `<=1%` regression in normal-batch clean cells.
- **Stop rule:** Stop if tuned LR or batch-size reduction explains the result, if AGC/global clipping matches it, or if layerwise ratios are unstable in small layers.

## Instrumental Goals

- Use C23/C42 schema from the first smoke: normalized aggregates, seed sidecars, paired seed signs, persistent/transient memory fields, wall time, nonfinite counts, and proxy/source-faithfulness labels.
- Keep the first admitted cycle CPU-only unless a later smoke is explicitly capped at `<=2GB` GPU.
- Add mechanism diagnostics directly to artifacts: denominator distributions for H1, effective LR/damping for H2, curvature-denominator stability for H3, slow/fast distance for H4, extra backward accounting for H5, centered-gradient norms for H6, and trust-ratio histograms for H7.

## C23/C42 Needs By Direction

| direction | C23/C42 required fields beyond standard metrics |
| --- | --- |
| H1 centered-variance AdamW | `method_identity`, `is_proxy`, denominator type, beta/epsilon/floor, denominator min/median/p95, sign-normalization collapse flag, paired seed signs, final loss+accuracy AND gate, same-state-byte dominance. |
| H2 VRAdam | damping coefficient, effective LR multiplier, velocity/update RMS, matched clipping identity, nonfinite/divergence counts, wall ratio, clean-regression flag, paired seed signs. |
| H3 Sophia-G | curvature estimator type, refresh cadence, extra backward/HVP count, ratio-clip threshold, stale-curvature ablation id, transient bytes, equal-wall/equal-backward accounting. |
| H4 Lookahead | slow-weight bytes, sync period, interpolation alpha, slow/fast distance, EMA/SWA comparator id, final-quality gate, early-AUC regression flag. |
| H5 periodic SAM | perturbation radius, SAM cadence, backward multiplier, equal-backward baseline id, sharpness/loss-neighborhood proxy if logged, wall-normalized early AUC. |
| H6 gradient centralization | centralization location before/after moments, parameter-group exclusions, centered-gradient norm stats, CNN/MLP task tag, no-extra-state assertion. |
| H7 trust-ratio AdamW | batch-size/LR stress tag, trust-ratio min/median/p95 by layer, WD exclusion flag, AGC/global-clip control id, normal-batch clean regression flag. |

## Side Opportunities

- Use the ICLR 2026 optimizer-benchmarking paper as a standing methodology warning: any positive direction should include a widened AdamW LR/schedule row before claiming novelty.
- If C57 returns positive, exclude H7 until the team separates trust-ratio effects from LR-squared decay and parameter-norm effects. If C57 is negative, H7 remains a distinct large-batch stress lane.
- If C55 is formally stopped, its AGC/global/random reset rows are useful negative controls for H2 and H7, but should not be revived as candidate methods.

## Advice To Manager

Admit **H1 Centered-Variance AdamW / SNR-Denominator Control** next if a manager slot frees. It is the cheapest CPU-first falsifier, has a recent source hook, stays away from active C55/C57, and tests a denominator mechanism not already killed by ADOPTW, MARS, C-AdamW masking, sign methods, Muon, Oja, or memory-state probes. Make H2 VRAdam the second choice if the team wants an ICLR-2026 accepted source and can afford careful update-clipping controls. H3 Sophia is higher potential but should start with a diagnostic because extra backward/HVP cost can dominate small tasks.

## Confidence And Limits

I inspected `reports/TEAM_PORTFOLIO.md`, `reports/TEAM_NEXT_DIRECTION_BACKLOG.md`, C52, C54, C55, C56, and C57 workspace status. I did a bounded online spot check, not a full optimizer literature review. I did not inspect implementation code for the proposed methods and did not run training. Confidence is moderate for the ranking as a cheap local research agenda, low for any claim that these methods will transfer beyond cached small tasks.
