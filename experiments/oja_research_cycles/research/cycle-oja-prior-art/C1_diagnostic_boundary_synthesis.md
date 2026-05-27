# C1 Diagnostic Boundary Synthesis

Manager: M1 Rawls  
Cycle: C1 `prior-art-bounds`  
Date: 2026-05-01  
Scope: no GPU, no new web search, no new training

## Decision Summary

The optimizer-rule program is stopped. Negative gates now cover projected/residual Oja updates, direct-leading-vector updates, damped eigen-tail preconditioning, event-burst maintenance, the first real-gradient trace, offline reanalysis, and cooldown/budget refresh scheduling. The remaining defensible line is:

> Oja/GHA residual energy and effective-rank statistics may be logged as conservative, low-state diagnostics of per-layer gradient-trace low-rankness or instability.

This is a diagnostic/logging claim only. It is not an optimizer, not a projector-refresh default, not a GaLore replacement, and not evidence that Oja improves training.

## Defensible Claims

- Oja/GHA state can be evaluated as a streaming summary of gradient-trace energy concentration, with metrics such as residual energy, estimated captured energy, rank-to-energy, rank churn, and update stress.
- A broader static trace can test whether those summaries conservatively agree with periodic SVD or lazy-SVD labels on the same stored gradients.
- A conservative logger may be useful if it has very low false "safe low-rank" or false "safe skip refresh" rates, even if it over-abstains.
- The safe product wording is "Oja residual/effective-rank diagnostic" or "streaming low-rankness logger." Avoid "Oja optimizer," "Oja refresh scheduler," "Oja GaLore," "online GaLore," "adaptive-rank optimizer," or "SVD replacement."

## Claims No Longer Defensible

- Oja/GHA replaces Adam-style momentum or second moments.
- Continuous Oja/GHA projector tracking is novel as a replacement for periodic SVD.
- Oja/GHA should control projector refresh, rank allocation, or optimizer switching by default.
- Oja residuals predict loss improvement, convergence, or downstream optimizer quality.
- Oja/GHA eigenvectors, eigenvalues, or tails define a competitive update rule without new positive gates.
- Synthetic covariance-shift success is enough to justify real-training control.

## What The Broader C2 Static Trace Can Establish

The next broader C2 trace can establish only trace-level diagnostic validity:

- Agreement between Oja/GHA residual or effective-rank summaries and SVD-derived labels on fixed real gradient windows.
- Whether raw-gradient and row-normalized-gradient variants track different covariance objects and which one is less misleading.
- Layer-family robustness across attention, MLP, embedding/head, classifier, or equivalent matrix groups.
- Conservative safety rates: false "low-rank safe" and false "skip-refresh safe" rates under predeclared thresholds.
- Whether Oja logging is cheaper or lower-workspace than periodic SVD snapshots for the same trace-analysis objective.
- Whether a Q-GaLore-style lazy-SVD comparator already explains the useful skip/refresh labels.

It cannot establish:

- Training speed, final loss, quality, stability, or optimizer superiority.
- That Oja should control rank, refresh, projection, or optimizer switching online.
- Novelty over GaLore/Q-GaLore/OSD/Ori/Sketchy/Oja-SON.
- Generalization to other architectures, datasets, optimizers, batch sizes, accumulation modes, or training phases unless those are included and stratified.
- A causal relation between low residual energy and useful descent directions.

## Prior-Art Comparison Wording

| Prior art | Safe wording | Unsafe wording |
| --- | --- | --- |
| GaLore | "Unlike GaLore's periodic SVD projector and projected optimizer state, this logs Oja residual/effective-rank summaries on gradient traces and does not define an optimizer update." | "Oja replaces GaLore SVD" or "online GaLore." |
| Q-GaLore | "Q-GaLore-style lazy SVD is the required comparator for any refresh-skip claim; Oja is only an auxiliary logger unless it beats that comparator under predeclared error and cost gates." | "Oja is a refresh scheduler" without beating lazy SVD. |
| OSD / Ori | "OSD and Ori already cover online PCA/Oja-family projector maintenance; the remaining claim avoids projector maintenance and concerns logging-only residual/rank diagnostics." | "Continuous Oja projector tracking is novel." |
| SOAP / Shampoo | "SOAP/Shampoo are eigenbasis or matrix preconditioning methods; this diagnostic does not precondition updates or run Adam in an eigenbasis." | "Oja provides a Shampoo/SOAP alternative" or "eigen-preconditioner." |
| Sketchy / Frequent Directions | "Sketchy and FD-style methods cover low-rank covariance/preconditioner sketches; this logger should be compared to them conceptually as a cheaper/no-control diagnostic, not a sketched optimizer." | "Oja is the first low-rank covariance optimizer state." |
| Oja-SON / sketched online Newton | "Oja-SON covers Oja/sketch state for online Newton-style preconditioning; this diagnostic does not form or apply inverse-covariance updates." | "Oja eigenvalues make a new online Newton optimizer." |

## Go/No-Go Rubric For The Broader Trace

### Data Integrity Gate

Go only if the trace has:

- At least `12` eligible matrix tensors from at least `3` layer families or shape regimes.
- At least `200` post-warmup optimizer steps per included tensor, with SVD window `32` or `64`.
- Raw gradients or sufficient stored windows to recompute both raw and row-normalized spectra.
- Explicit metadata for layer orientation, accumulation, clipping/loss scaling, dtype, LR schedule phase, and missing/nonfinite filtering.
- Predeclared thresholds before seeing the evaluation labels.

No-go if any of these are missing. A smaller trace may debug the analyzer, but it cannot promote the diagnostic.

### Diagnostic Validity Gate

Go only as a logging-only diagnostic if all pass:

- False "safe low-rank" rate `<= 0.05` overall and `<= 0.10` in every included layer family.
- False "safe skip refresh" rate versus lazy-SVD labels `<= 0.05`; missed mandatory-refresh rate `<= 0.20`; median lag `<= 1` SVD period.
- Balanced accuracy on non-ambiguous low-rank labels `>= 0.70` and at least `0.10` above `always_skip`, `always_use`, and random same-rate baselines.
- Median matched-target energy error `|E_oja(k)-E_svd(k)| <= 0.15`.
- Spearman correlation of `r_oja90` and `r_svd90 >= 0.50`.
- Results remain interpretable when stratified by layer family; no aggregate-only pass.

No-go if the diagnostic passes only after excluding hard layers, tuning thresholds on evaluation windows, mixing raw Oja with normalized SVD labels, or relying on a high-refresh-FPR schedule.

### Prior-Art/Use Gate

Go means "keep logging in future traces" only. It allows C2 to include Oja residual/effective-rank columns in trace reports and to compare them with SVD/lazy-SVD labels.

No-go for optimizer control remains in force unless a separate future cycle proposes and passes a new controlled experiment. Even a successful broader trace should not authorize Oja-controlled refresh, rank allocation, projection, preconditioning, or training runs.

## Next Gate Recommendation

C2 should run the broader static trace only if the team lead wants diagnostic observability. The pass condition is a conservative logger with low false-safe rates and clear prior-art-safe wording. If the broader trace fails any data-integrity or false-safe gate, C1 should close the Oja diagnostic line as useful negative evidence and stop further Oja-specific optimizer work.

## Continuity

M1 Rawls remains the C1 owner. No specialist is active, no GPU use is authorized, and no compute proposal is pending. The exact next decision is whether the broader static trace is worth collecting for logging-only observability.
