# C44 Post-Cautious Optimizer Source Scout

## Summary

C-AdamW should remain a matched-tuning-budget prior-art control after C39, not the next default winner. The most decision-useful adjacent directions are: update/gradient-alignment variants only if compared against exact C-AdamW, magnitude/update clipping as a cheap control for C39-style schedule stress, and orthogonal-gradient AdamW only under an explicit non-IID or correlated-batch proxy. Do not admit another generic Lion/Muon/Oja cycle from this scout.

## Evidence Table

| Source | URL | What it can support | Warning label |
|---|---|---|---|
| Cautious Optimizers, ICLR 2026 | https://arxiv.org/abs/2411.16085 ; https://openreview.net/pdf?id=zBPZeRjfgu | Elementwise mask where optimizer update and current gradient agree; applies to momentum optimizers including AdamW/Lion; official algorithm includes kept-coordinate rescaling. | Crowded prior art; local C32/C35/C38 positives were downgraded by C39 fair-LR/schedule stress. |
| C-Optim official implementation | https://github.com/kyleliang919/C-Optim | Implementation reference for C-AdamW, C-Lion, C-Adafactor, C-Muon and large-scale scripts. | Code supports implementation semantics, not independent benchmark validity. |
| Cautious Weight Decay, ICLR 2026 | https://arxiv.org/abs/2510.12402 ; https://openreview.net/forum?id=Gwe6gbGng5 | Sign-selective decoupled weight decay: apply decay only where parameter and update signs align; no new hyperparameters claimed. | C41 local smoke archived it as optional/tuning-sensitive; do not treat as new optimizer direction without stronger sidecar. |
| Decoupled Orthogonal Dynamics / AdamO | https://arxiv.org/abs/2602.05136 ; https://openreview.net/forum?id=gQCstM1Cjj | Separates radial norm control from tangential Adam-style preconditioning; directly relevant to weight-decay/update-direction conflict. | 2026 preprint/OpenReview item; novelty and reproduction risk high. |
| Orthogonal Gradients for Streaming Video, CVPR 2025 | https://arxiv.org/abs/2504.01961 ; https://cvpr.thecvf.com/virtual/2025/poster/33786 | Orthogonalizes current gradients against previous correlated gradients; demonstrated with SGD and AdamW for sequential video streams. | Domain is streaming video/non-IID order; cached MNIST/Fashion would be a proxy, not a reproduction. |
| Adafactor, ICML 2018 | https://arxiv.org/abs/1804.04235 ; https://proceedings.mlr.press/v80/shazeer18a/shazeer18a.pdf | Update clipping and increasing second-moment decay as remedies for oversized adaptive updates; low-memory optimizer precedent. | Older transformer-focused method; update clipping is not novel. |
| NFNet Adaptive Gradient Clipping, ICML 2021 | https://proceedings.mlr.press/v139/brock21a/brock21a.pdf | Unitwise gradient-to-parameter norm clipping can stabilize large-batch unnormalized networks. | Architecture-specific motivation; AGC on tiny cached tasks is a proxy control. |
| AdamWClip package | https://pypi.org/project/AdamWClip/0.1.4/ | Implementation-relevant idea: AdamW with adaptive gradient clipping using Adam state and no claimed extra memory. | Unreviewed package page, not primary paper evidence; label any use as proxy. |
| Gradient Agreement Filtering | https://arxiv.org/abs/2412.18052 | Microbatch gradient agreement filtering can remove conflicting micro-gradients before averaging; reports CIFAR-100/CIFAR-100N robustness. | Changes data/gradient aggregation, not just optimizer step; compute overhead and noisy-label scope. |
| Lion / evolved optimizer | https://arxiv.org/abs/2302.06675 ; NeurIPS PDF: https://proceedings.neurips.cc/paper_files/paper/2023/file/9a39b4925e35cf447ccba8757137d84f-Paper-Conference.pdf | Evolved sign-momentum prior art; smaller LR than Adam is expected because sign updates have larger norm. | Already used as guard in C32/C35/C38; do not repeat unless testing a new Cautious-specific variant. |
| Schedule-Free optimizers | https://arxiv.org/abs/2405.15682 ; https://openreview.net/forum?id=0XeNkkENuI | Schedule-Free AdamW is a primary-source schedule/tuning baseline and won MLCommons 2024 AlgoPerf self-tuning track per paper. | C26 already covered schedule-free controls; only relevant as matched schedule-budget guard after C39. |

## Probe Proposals

### 1. AdamW Update-Clipping Control

- Hypothesis: C39’s widened/scheduled AdamW challenger may be closing C-AdamW by controlling update magnitude, so Adafactor-style RMS update clipping or AGC-style unitwise clipping will match C-AdamW early-AUC gains without C-AdamW’s mask overhead.
- Budget: cached sklearn_digits, MNIST, Fashion-MNIST; tiny MLP/CNN already used in C32/C35/C38; 3-5 seeds; CPU or <=2GB GPU; no more than 30 minutes.
- Baseline/control boundary: tuned AdamW, matched-budget C-AdamW, AdamW+global grad clipping, AdamW+update RMS clipping, optional AdamWClip-style proxy. Same LR/WD/schedule grid for AdamW-family rows.
- Novelty risk: high prior art; this is a control/falsification probe, not a novelty claim.
- C23/C42 needs: normalized aggregate CSV, seed sidecar with early-AUC signs, persistent and transient bytes, clipping threshold fields, `is_proxy=true` for AdamWClip-style implementation unless tied to primary Adafactor/AGC semantics.
- Stop criterion: stop if update clipping fails to beat tuned AdamW by >=3% early-loss AUC on at least 2/3 tasks or introduces final loss/accuracy harm; archive if it only matches C-AdamW with extra transient memory.

### 2. Orthogonal-Gradient AdamW Non-IID Order Stress

- Hypothesis: Orthogonal-gradient AdamW should help mainly when consecutive batches are highly correlated; it should not be promoted from IID cached tasks alone.
- Budget: cached MNIST/Fashion sorted-by-label or class-blocked order plus shuffled-order control; tiny CNN; 3 seeds; <=2GB GPU or CPU.
- Baseline/control boundary: AdamW, C-AdamW, Orthogonal-AdamW, and AdamW with LR multiplier matched to the measured gradient cosine reduction. Same LR/WD/schedule budget.
- Novelty risk: crowded in streaming video; cached classification is only a cheap proxy for non-IID correlation.
- C23/C42 needs: schema fields for `order_mode`, previous-gradient buffer bytes, measured consecutive-gradient cosine, seed sidecar, early-AUC seed signs, and transient memory upper bound.
- Stop criterion: admit follow-up only if Orthogonal-AdamW beats AdamW and C-AdamW by >=3% early-AUC on correlated-order cells with no shuffled-order regression and no final no-harm failure.

### 3. Cautious Mask Variant Boundary Probe

- Hypothesis: a soft or thresholded alignment mask may preserve C-AdamW’s early descent while reducing final-loss mixed signs seen in C32/C35 exceptions.
- Budget: reuse C35 promoted tiny-MLP setup plus sklearn exception; 5 seeds; only 2-3 variants: exact C-AdamW, no-rescale C-AdamW, soft agreement scale such as `relu(update*grad)` normalized per tensor.
- Baseline/control boundary: exact C-AdamW is the reference, not just AdamW. Matched AdamW and Nesterov/Lion guard remain required.
- Novelty risk: very high; Cautious paper already describes a mask-function family. Treat as implementation boundary exploration.
- C23/C42 needs: method labels must distinguish `cautious_adamw_prior_art_control` from experimental mask variants; seed sidecar must report final-loss and early-AUC signs; persistent/transient masks must be counted.
- Stop criterion: stop unless a variant beats exact C-AdamW by >=1.5% early-AUC on at least 2/3 promoted cells while removing the sklearn final-loss exception and keeping clean methodology flags.

### 4. Microbatch Gradient Agreement Filtering

- Hypothesis: if C-AdamW’s benefit comes from suppressing conflicting directions, filtering conflicting microbatch gradients before AdamW should help more under label noise or class-blocked batches than under clean IID batches.
- Budget: sklearn_digits plus one MNIST/Fashion task; 3 seeds; small microbatch count only, because this multiplies backward passes.
- Baseline/control boundary: same macrobatch examples per update for AdamW/C-AdamW/GAF-AdamW; include a random-filter same-compute control.
- Novelty risk: primary source is distributed/microbatch robustness, not optimizer replacement.
- C23/C42 needs: explicit compute multiplier, microbatch count, agreement threshold, random-filter control, seed sidecar, and proxy label.
- Stop criterion: stop if GAF does not beat random-filter and AdamW on noisy/correlated cells, or if clean IID performance regresses.

## Recommendation

Admit next, after either C41 or C43 frees a slot:

1. **Update-clipping AdamW/C-AdamW control.** It is the cheapest and most directly addresses C39: determine whether C-AdamW’s remaining value is alignment-specific or just update magnitude/schedule control. Use strict proxy labels for AdamWClip-style code.
2. **Orthogonal-gradient AdamW non-IID order stress.** Admit only as a proxy stress cycle with correlated-order and shuffled-order cells. It is more novel for this portfolio than another sign optimizer run, but it must not be reported as a CVPR streaming-video reproduction.

Hold Cautious mask variants until C43 transient profiling is known; mask variants are too close to C-AdamW to justify another cycle if the base mask has meaningful transient/peak overhead. Keep GAF as a lower-priority robustness sidecar because it changes gradient aggregation and compute budget more than the optimizer step.

## Search Bounds And Limitations

- Searched primary or official sources for update/gradient alignment, cautious variants, sign-selective weight decay, orthogonal-gradient AdamW, update/gradient clipping, evolved sign optimizers, and schedule-free optimizers.
- Did not perform training, GPU work, exhaustive citation chasing, or source-code audits beyond official pages.
- AdamWClip evidence is package-level only; any experiment using that exact package must be labeled proxy/unreviewed.
- Small cached tasks cannot validate large-language-model, streaming-video, or ImageNet claims. They can only falsify cheap local controls before a manager spends a larger slot.

## Artifacts

- Source index: `/workspace/research/cycle-post-cautious-source-scout/artifacts/source_index.md`
- Report: `/workspace/reports/C44_post_cautious_optimizer_source_scout.md`
