# C1 Memo: Real-Gradient Oja Diagnostic Failure Critique

Manager: M1 Rawls  
Cycle: C1 `prior-art-bounds`  
Date: 2026-05-01  
Scope: no GPU, no new training  
Basis: C2 real-gradient reports `C2_real_gradient_oja_trace_raw_20260501T033000Z` and `C2_real_gradient_oja_trace_oja_lr1_20260501T032000Z`; C3 synthetic rank-diagnostic sweep.

## Summary

The first real-gradient gate should remain rejected. The raw Oja trace analyzer reached only `0.55` Oja/SVD skip-use agreement over `20` snapshots, with `fc1.weight` at `1.00` agreement because both methods mostly skipped and `fc2.weight` at `0.10`. Raising/scaling the Oja update reached `0.75`, still below the predeclared `0.80` gate. This is not enough evidence to claim a useful diagnostic, but it is enough to identify the next minimum analyzer design.

The most likely failure modes are crude binary labels, mismatched raw-vs-normalized covariance targets, and too few selected layers. The next step should be a CPU-only analyzer revision on the existing trace only if it has enough stored information to recompute matched raw and normalized SVD/Oja labels and lazy-SVD comparator labels. Otherwise C2 should collect a broader static trace before spending any optimizer-training budget.

## Failure Critique

| Issue | Evidence | Interpretation | Required fix |
| --- | --- | --- | --- |
| Binary labels are too crude | C2 labeled `use_low_rank` when either current or window captured energy exceeded `0.80`; raw run had `0` false low-rank positives but low agreement. | The metric conflates safe conservatism with failure. A diagnostic that never falsely says "use low-rank" may still have low agreement because it over-skips. | Use ternary labels: `definite_use`, `ambiguous`, `definite_skip`. Report false-use, false-skip, balanced accuracy on non-ambiguous windows, rank error, and energy error. |
| Current-vs-window OR label is unstable | `fc2.weight` SVD current energy was often high while Oja current/window estimates lagged; agreement collapsed for that tensor. | A single current gradient can trigger `use` even when the rolling spectrum is near threshold, and Oja lag gets scored as a hard error. | Separate labels for current-gradient capture and rolling-window capture. The primary low-rank-maintenance label should be rolling-window based; current capture is a stress signal. |
| Raw vs energy-normalized Oja matters | Raw update agreement was `0.55`; scaled update was `0.75`; mean captured-energy diff on `fc2.weight` improved from `0.3623` to `0.1725`. | Normalization changes both optimization dynamics and the statistical target. Raw Oja estimates covariance energy dominated by gradient magnitude; normalized Oja estimates directional/correlation structure. | Run paired modes and compare each to matching labels: raw Oja vs raw-window SVD; row-normalized Oja vs row-normalized-window SVD. Do not mix normalized Oja with raw SVD labels. |
| Layer sample is too small | C2 used only `fc1.weight` and `fc2.weight`, `10` snapshots each, on a tiny MNIST MLP. | The overall score is dominated by one easy all-skip tensor plus one unstable output tensor. It cannot establish layer-family robustness. | Require all eligible matrix layers or at least `3` layer families and enough windows for stratified per-family metrics. |
| C3 synthetic defaults have high refresh FPR | C3 sweep found strong skip accuracy and recall, but refresh FPR around `0.20-0.24` in ranking and case-level high values. | The synthetic defaults may be useful for conservative skip/no-skip triage, but not for refresh control without a stronger comparator. | Treat refresh signals as advisory until they beat a Q-GaLore-style lazy-SVD comparator with an explicit false-fire cap. |

## Minimum Analyzer Design

C2 should revise the analyzer before collecting more traces only if the existing metrics artifact or raw gradient trace can support these computations without rerunning training:

- Per snapshot and layer: `E_svd_raw(k)`, `E_svd_norm(k)`, `E_oja_raw(k)`, `E_oja_norm(k)`, `r_svd90`, `r_oja90`, stable rank, entropy effective rank, projector distance, and gradient-norm statistics.
- Ternary SVD labels at each `k`: `definite_use` if `E_svd(k) >= 0.85`, `definite_skip` if `E_svd(k) <= 0.70`, and `ambiguous` otherwise. Report ambiguous rate instead of forcing agreement near thresholds.
- Matched Oja policies: raw-energy Oja can only be scored against raw SVD; row-normalized or energy-normalized Oja can only be scored against row-normalized SVD.
- Asymmetric errors: `false_use = Oja use and SVD skip`, `false_skip = Oja skip and SVD use`, plus balanced accuracy on non-ambiguous labels.
- Rank quality: Spearman correlation of `r_oja90` vs `r_svd90`, median `|r_oja90-r_svd90|`, and median `|E_oja(k)-E_svd(k)|`.
- Stratification: unweighted and parameter-weighted summaries by layer family, shape bucket, and phase. Do not report only an aggregate score.

## Q-GaLore-Style Lazy SVD Comparator

The comparator should be a policy baseline, not just a periodic SVD oracle. For each layer and SVD window, compute the current top-`k` SVD projector `P_t` and compare with the previous materialized projector `P_ref`:

- Projector similarity: `sim_t = ||V_t^T V_ref||_F^2 / k`.
- Projector distance: `dist_t = sqrt(max(0, 1 - sim_t))`.
- Energy drift: `delta_E_t = |E_svd_t(k) - E_svd_ref(k)|`.
- Lazy skip label: skip refresh when `dist_t <= 0.20` and `delta_E_t <= 0.05`.
- Mandatory refresh label: refresh when `dist_t >= 0.35` or `E_svd_t(k)` drops by at least `0.10` from the reference.
- Ambiguous label: everything between those bands.

Oja should be compared to this lazy-SVD policy using the same action vocabulary: `safe_skip_refresh`, `refresh_now`, or `ambiguous`. A useful Oja diagnostic must either reduce SVD work at matched false-refresh/missed-refresh rates or be framed only as a cheap logging signal.

## Existing Trace Reanalysis Gate

Reanalyze the existing C2 trace only if all of these are true:

- Stored gradients or sufficient per-window data allow both raw and row-normalized SVD labels to be recomputed without new training.
- At least `40` eligible non-ambiguous layer-windows remain after ternary labeling. The current `20` snapshot run is acceptable only for analyzer debugging, not for promotion.
- At least `2` distinct matrix layer families or shape regimes are present. The current `fc1/fc2` tiny-MLP trace is not enough for robustness claims.
- The analyzer can compute lazy-SVD projector similarity between adjacent SVD windows.
- Metadata records layer name, shape/orientation, optimizer step, gradient accumulation status, clipping/loss-scale status, dtype, LR, and missing/nonfinite filtering.

Accept reanalysis as a C2 pass only if:

- False-use rate `<= 0.05` on non-ambiguous windows.
- False-skip rate `<= 0.25` on non-ambiguous windows.
- Balanced accuracy `>= 0.70` and at least `0.10` above `always_skip`, `always_use`, and random same-use-rate baselines.
- Median `|E_oja(k)-E_svd(k)| <= 0.15` for the matched raw or normalized target.
- Spearman `r_oja90` vs `r_svd90 >= 0.50`.
- Against lazy SVD: Oja captures at least `70%` of safe-skip windows with false safe-skip `<= 0.05`, and misses at most `20%` of mandatory-refresh windows with median lag `<= 1` SVD period.

Reject reanalysis and collect a broader trace if any of these hold:

- Fewer than `40` non-ambiguous layer-windows are available.
- Only the two tiny-MLP layers are available.
- Raw gradients cannot be reconstructed well enough to compute row-normalized SVD labels.
- Lazy-SVD projector-distance labels cannot be computed.
- Agreement improves only by excluding the unstable layer or by tuning thresholds on the same evaluation windows.

## Broader Trace Minimum

If C2 must collect a new trace, the minimum useful design is logging-only and static-analysis oriented:

- Include all eligible matrix layers from at least `3` families: attention projections if using a transformer, MLP up/down/gate or equivalent, and embedding/head or classifier matrices.
- Collect at least `12` matrix tensors and at least `200` post-warmup optimizer steps; use SVD window `32` or `64` and SVD period no larger than `20`.
- Store enough information to recompute both raw and row-normalized window spectra.
- Preserve layer orientation exactly as a GaLore-style projector would see it.
- Report aggregate, per-family, and worst-family gates; a single aggregate pass is insufficient.

## Gate Recommendation

Do not promote the Oja rank/residual diagnostic to optimizer control or training. C2 should first revise the analyzer and run the existing trace through the ternary-label, matched-normalization, and lazy-SVD comparator gates. If the existing trace lacks the required gradients, layer coverage, or adjacent SVD labels, collect a broader static trace. Only after that pass should C2 request a logging-only real-training trace; no optimizer update-rule experiment is justified.

## Continuity

M1 Rawls remains the C1 manager. No primary specialist is active, no GPU or compute proposal is pending, and the next decision is a C2 analyzer/trace sufficiency gate rather than a training gate.
