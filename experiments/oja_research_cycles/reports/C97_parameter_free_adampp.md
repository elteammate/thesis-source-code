# C97 Parameter-Free Adam++ Source Scout

## Research Question

Does `Towards Simple and Provable Parameter-Free Adaptive Gradient Methods` justify a new cheap diagnostic for Adam++/AdaGrad++ after prior C26 schedule-free/parameter-free proxies failed, or should the portfolio require equation-level source extraction before any experiment?

## Source Boundary

- Source: `Towards Simple and Provable Parameter-Free Adaptive Gradient Methods`.
- OpenReview: `https://openreview.net/forum?id=dHxM51W120`.
- Version/date: submitted to ICLR 2026; dated `2025-09-19`; modified `2026-02-11`; accessed `2026-05-01`.
- Source abstract claims AdaGrad++ and Adam++ are simple parameter-free variants with convergence guarantees, matching AdaGrad/Adam rates without predefined learning-rate assumptions, and competitive deep-learning results.

## Relation To Existing Portfolio

- C26 already stopped local schedule-free/parameter-free proxies: no proxy family passed any cached task; schedule-free matched one final metric but had large early-AUC harm, and DoG-style proxy failed all tasks.
- C96 support guidance now requires optimizer-specific tuning fairness and warns against interpreting transferred hyperparameters or early checkpoints.
- A parameter-free claim is not automatically useful unless it beats tuned AdamW/C-AdamW and explicit LR-grid controls under equal compute.

## Decision

Decision: **revise_before_diagnostic**.

Do not run a generic parameter-free proxy from the abstract alone. The source abstract does not expose enough update equations to distinguish Adam++ from prior schedule-free/DoG/D-Adaptation-style proxies or from LR-grid/tuning-budget artifacts. A diagnostic becomes worthwhile only after equation-level extraction from the PDF or code.

## Required Future Gate

If resumed, the smallest useful diagnostic is:

- Extract Adam++ and AdaGrad++ update equations from the PDF or official code.
- Implement source-faithful scalar/2D dynamics and a tiny no-training sklearn digits replay if equations are unambiguous.
- Controls: tuned AdamW LR grid, AdamW with schedule-free wrapper if faithful, DoG/D-Adaptation-style controls from C26 where available, beta1=0/RMSprop, scalar LR oracle, and equal-compute/wall fields.
- Metrics: regret across LR-sensitive scalar streams, LR-grid regret versus tuned AdamW, update cosine/norm to AdamW/RMSprop, parameter-free overhead, state bytes, and C96 tuning-fairness notes.
- Continue only if Adam++ beats tuned LR-grid controls without relying on an oracle or hidden tuning budget.

## Recommendation

Park C97 until equation-level source extraction is available. No compute-heavy job is admitted, and no local proxy should be interpreted as Adam++ evidence without the equations.
