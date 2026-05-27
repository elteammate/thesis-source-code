# C1 Real-Gradient Trace Validation Notes

Manager: M1 Rawls  
Cycle: C1 `prior-art-bounds`  
Decision target: validate the remaining narrow C3 Oja rank/residual skip diagnostic on real neural gradient traces  
Access date: 2026-05-01  
Compute: CPU-only trace analysis; no GPU, no training  
Writable scope: `/workspace/research/cycle-oja-prior-art`  

## Research Summary

Question: can the C3 Oja/GHA rank/residual diagnostic remain useful on real neural gradient traces as a control signal for low-rank optimizer maintenance, without claiming that Oja replaces Adam or that Oja is a new projector-update method?

Scope searched: existing C1/C2/C3 artifacts, GaLore/Q-GaLore/OSD/Ori primary pages, adaptive LoRA rank-allocation papers, gradient low-rank/stable-rank sources, tiny-subspace work, gradient-noise scale and anisotropic/noise-covariance work. This is a bounded evidence slice, not an exhaustive survey of every subspace-tracking, PEFT, or gradient-compression paper.

Not searched exhaustively: recent 2026 PEFT rank schedulers beyond representative hits, full IEEE subspace-tracking literature, all Q-GaLore code paths, all GaLore forks, and benchmark-specific optimizer logging papers.

Fast-lane skeptic note: no separate delegated skeptic review was run because the next recommended action is a CPU-only trace diagnostic with no training and no broader claim. Its result must not be promoted to an optimizer, novelty, or benchmark claim without retroactive skeptic review.

## Prior Art Map

| Source | Evidence checked | What is crowded | What remains novelty-safe |
| --- | --- | --- | --- |
| [GaLore, ICML 2024, arXiv v2](https://arxiv.org/abs/2403.03507) | Low-rank gradient projection, projected Adam state, SVD projector refresh, rank/frequency/scale hyperparameters. The paper says subspace switching frequency is a hyperparameter and too frequent or too slow switching can hurt convergence; rank trades memory for steps. | Low-rank projected optimizer state, periodic SVD projector refresh, rank as a memory/performance knob, low-rank gradient assumption. | Using Oja only as an external trace diagnostic for whether a GaLore-style low-rank route should be skipped or refreshed. |
| [Q-GaLore, arXiv v1](https://arxiv.org/abs/2407.08296) | Layerwise projector convergence, lazy layerwise SVD updates, INT4 projection matrices. The paper monitors adjacent projection-matrix similarity and reports large SVD-call reductions. | Adaptive layerwise SVD cadence and projector-convergence statistics are already direct prior art. | Oja rank/residual as a cheaper diagnostic compared against Q-GaLore-style SVD-similarity labels, not as a new lazy-update method. |
| [Online Subspace Descent, arXiv 2024](https://arxiv.org/abs/2408.12857) | Online PCA updates projection matrices without SVD for low-rank LLM optimizers. | Online PCA as the projector-maintenance mechanism. | A separate offline diagnostic harness that estimates whether low-rank assumptions hold in a trace. |
| [Ori, OpenReview 2025/2026 desk-rejected submission](https://openreview.net/forum?id=jKLvOzsMH7) | Streaming k-PCA/Oja++ for gradient subspace drift in very low-rank LLM training. | Oja-family online projector tracking for low-rank optimizer training. | Treating Oja/GHA statistics as logged diagnostics/control signals only. |
| [AdaLoRA, arXiv 2023](https://arxiv.org/abs/2303.10512), [SoRA, arXiv 2023](https://arxiv.org/abs/2311.11696), [AutoLoRA, ACL 2024](https://aclanthology.org/2024.naacl-long.282/), [IGU-LoRA, arXiv 2026](https://arxiv.org/abs/2603.13792) | Adaptive rank allocation from importance scores, gates, meta-learning, or integrated-gradient/uncertainty scoring. | Any broad "adaptive rank allocation" claim, even if PEFT rather than optimizer-state projection. | A diagnostic for gradient-trace low-rankness is a useful ablation if it is not framed as PEFT rank selection. |
| [Gradient Descent Happens in a Tiny Subspace, ICLR 2019/OpenReview](https://openreview.net/forum?id=ByeTHsAqtX) | Gradients can dynamically concentrate in a small Hessian-top subspace after early training. | Low-dimensional training subspace observations. | Checking whether this holds layerwise and timewise in the specific traces used by C2. |
| [PowerSGD, NeurIPS 2019](https://papers.nips.cc/paper/9571-powersgd-practical-low-rank-gradient-compression-for-distributed-optimization) | Practical low-rank gradient compression with power iteration and wall-clock speedup claims. | Low-rank gradient approximation as useful systems infrastructure. | Oja diagnostic can be compared as a low-rankness measurement, not a compressor. |
| [On the Overlooked Structure of Stochastic Gradients, NeurIPS 2023/OpenReview](https://openreview.net/forum?id=H4GsteoL0M) | Reports power-law covariance spectra in stochastic gradients and statistical tests over parameters/iterations. | Gradient covariance spectrum measurement is already studied. | Use stable/effective rank and spectrum shape as validation metrics, not new science. |
| [Gradient noise scale, McCandlish et al. 2018](https://arxiv.org/abs/1812.06162) and [anisotropic SGD noise, Zhu et al. ICML 2019](https://proceedings.mlr.press/v97/zhu19e.html) | Scalar gradient-noise scale predicts useful batch size; anisotropic noise covariance alignment matters. | Noise diagnostics and covariance alignment are crowded. | Include scalar noise and norm baselines so Oja residuals are not over-interpreted as optimization signal. |

Bottom line: crowded territory includes low-rank gradient assumptions, rank selection, projector refresh cadence, online PCA/Oja projector tracking, and adaptive rank allocation. Novelty-safe territory is much narrower: "On fixed real gradient traces, Oja/GHA rank and residual statistics can be evaluated as a cheap diagnostic/control signal for whether a low-rank optimizer maintenance action would have been safe."

Useful ablation only: if Oja matches a periodic SVD label or Q-GaLore-style lazy SVD label, that is evidence that the diagnostic is usable. It is not evidence that Oja is a better optimizer, a better projector update, or a new adaptive-rank algorithm.

## Hypothesis

Falsifiable narrow hypothesis:

On real neural gradient traces, an Oja/GHA state with rank `kmax` can predict the same layer-window low-rank/use/skip decisions as a periodic SVD snapshot with enough accuracy and lower diagnostic cost to justify logging it in a later admitted small training run.

Expected effect direction:

- Oja-estimated captured energy and residual fraction should rank layer-windows similarly to SVD snapshot captured energy.
- Oja rank recommendations should correlate with SVD rank recommendations.
- Oja skip decisions should avoid false low-rank positives on high-tail, isotropic, noisy, or unstable layers.
- Oja should be useful as a triage signal even when it is not accurate enough to control projector refresh by itself.

## Predeclared Trace Metrics

### Trace Unit

For each trainable matrix-shaped layer `l` and optimizer step or logged minibatch `t`, define `g_{l,t}` as the flattened gradient in `R^d`, or the matrix gradient `G_{l,t}` in the same row/column orientation that a GaLore-style projector would use. Biases, norm parameters, embeddings, and fused tensors must be logged separately and may be excluded from pass/fail if they are not matrix-shaped.

The trace analysis must record: model name, layer name, parameter shape, dtype at capture, gradient scale/unscale status, optimizer step index, microbatch index if gradient accumulation is used, learning-rate schedule value, loss value if available, random seed or data-order identifier if available, and whether the logged gradient is per-microbatch, accumulated-minibatch, or post-clip.

### Oja/GHA Diagnostics

For each layer-window:

- Oja spectrum: `lambda_hat_i = EWMA((q_i^T g_t)^2)` for `i <= kmax`, sorted after orthonormalization.
- Projected energy: `E_oja_k(t) = sum_{i<=k} (q_i^T g_t)^2 / (||g_t||_2^2 + eps)`.
- Residual fraction: `R_oja_k(t) = ||g_t - Q_k Q_k^T g_t||_2^2 / (||g_t||_2^2 + eps) = 1 - E_oja_k(t)`.
- Tail proxy: `tail_hat(t) = EWMA(||g_t - Q_{kmax} Q_{kmax}^T g_t||_2^2)`.
- Oja total-energy proxy: `T_oja = sum_i lambda_hat_i + tail_hat`.
- Oja cumulative fraction: `C_oja(k) = sum_{i<=k} lambda_hat_i / (T_oja + eps)`.
- Oja rank recommendation: `r_oja_alpha = min{k: C_oja(k) >= alpha}`, with `alpha in {0.80, 0.90, 0.95}`. If no `k <= kmax` reaches `alpha`, report `r_oja_alpha = >kmax`.
- Oja skip decision for budget `k_budget`: `use_oja = (C_oja(k_budget) >= 0.80) and (median R_oja_k_budget over window <= 0.25) and (rank churn <= 2 changes/window)`. Otherwise `skip_oja`.

### Periodic SVD Snapshot Labels

For each layer and snapshot window `W` over recent gradients, form `X_l in R^{W x d}` after the same gradient scaling and clipping policy as the trace. Use exact SVD if feasible; otherwise use randomized SVD with an explicitly logged oversampling and power-iteration setting.

Labels and comparators:

- SVD spectrum: squared singular values `sigma_i^2`.
- SVD captured energy: `E_svd(k) = sum_{i<=k} sigma_i^2 / sum_i sigma_i^2`.
- SVD residual fraction: `R_svd(k) = 1 - E_svd(k)`.
- Stable rank: `srank = sum_i sigma_i^2 / (sigma_1^2 + eps)`.
- Entropy effective rank: `erank = exp(-sum_i p_i log(p_i + eps))`, where `p_i = sigma_i^2 / sum_j sigma_j^2`.
- Participation rank: `prank = (sum_i sigma_i^2)^2 / (sum_i sigma_i^4 + eps)`.
- SVD rank recommendation: `r_svd_alpha = min{k: E_svd(k) >= alpha}`, with `alpha in {0.80, 0.90, 0.95}`.
- SVD oracle use label for `k_budget`: `use_svd = (E_svd(k_budget) >= 0.80) and (R_svd(k_budget) <= 0.20)`. Otherwise `skip_svd`.
- Projector agreement: principal-angle summary or normalized projector distance `D_proj = ||Q_oja Q_oja^T - V_svd,k V_svd,k^T||_F / sqrt(2k)`.
- Captured-energy gap: `delta_E = E_svd(k_budget) - mean_t E_oja_k_budget(t)` over the same window.

### Skip, Miss, And Refresh Metrics

Use the SVD labels only as diagnostic labels, not as a training target.

- False use / false low-rank positive: `use_oja` and `skip_svd`.
- False skip / missed opportunity: `skip_oja` and `use_svd`.
- Skip balanced accuracy: average of true-use rate and true-skip rate against `use_svd`.
- Rank MAE: `|r_oja_90 - r_svd_90|`, with `>kmax` encoded as `kmax+1`.
- Rank correlation: Spearman correlation between `r_oja_90` and `r_svd_90` across layer-windows.
- Change event label: an SVD projector-change event occurs when `D_svd_adjacent = ||P_svd(t)-P_svd(t-W)||_F / sqrt(2k) >= 0.35` or `E_svd(k_budget)` drops by `>= 0.15` between adjacent windows.
- Oja change fire: any predeclared residual/rank-churn trigger crossing threshold within the same or next window.
- Change miss: SVD event with no Oja fire within one window.
- False fire: Oja fire with no SVD event in the previous/current/next window.
- Event lag: number of trace windows from SVD event to first Oja fire.

### Layerwise And Timewise Summaries

Report both macro averages over layer-windows and stratified summaries:

- By module family: attention `Q/K/V/O`, MLP up/down/gate, embedding/head, norm/bias if included.
- By shape bucket: tall, wide, square-ish, small matrices, embedding-like matrices.
- By training phase: warmup, post-warmup plateau, LR decay, known schedule restart, and any phase boundary visible in the trace.
- By gradient source: per-microbatch, accumulated minibatch, clipped, unscaled mixed-precision, or post-optimizer hook.
- Per layer: median/IQR of `E_oja`, `R_oja`, `E_svd`, `srank`, `erank`, `r_oja_90`, `r_svd_90`, false-use rate, false-skip rate, event lag, and diagnostic wall time.
- Overall: weighted by parameter count and unweighted by layer count. Both must be shown because large embeddings/heads can dominate parameter-weighted averages.

### Cost And State Accounting

For each layer:

- Oja state bytes: `bytes(Q) + bytes(lambda_hat) + bytes(detector scalars)`. If matrix-factor Oja is used, report row and column state separately.
- Oja update FLOP proxy: `2*d*kmax` for projections plus orthonormalization cost; log actual CPU wall time separately.
- SVD snapshot transient bytes: `W*d*dtype_bytes` if full trace window is materialized, or the randomized/streaming workspace actually used.
- SVD snapshot wall time: amortized per optimizer step at the declared snapshot interval.
- Trace I/O time and bytes: reported separately and never counted as Oja or SVD method time.
- Adam/GaLore state comparator: projected optimizer-state bytes for GaLore rank `k_budget`, full Adam first/second moments, and any Q-GaLore INT4/INT8 assumption if used as a comparison.

## Failure Modes On Real Neural Gradient Traces

- Warmup and LR changes: early gradients and low-precision weight updates can be unusually small or unstable. Q-GaLore reports warmup sensitivity for low-precision updates, so warmup must be stratified rather than averaged away.
- Gradient accumulation: per-microbatch gradients estimate different covariance than accumulated gradients. The trace must label which one is used; do not mix them in one SVD window.
- Mixed precision and loss scaling: unscaled BF16/FP16 gradients, clipping, or zero/inf handling can dominate residuals. Analyze only after consistent unscale/clip policy is recorded.
- Batch noise and data order: Oja may track data-order artifacts or rare batches. Compare adjacent windows and report seed/data-order metadata if present.
- Layer shape differences: attention, MLP, embedding/head, and small matrices have different feasible ranks and different GaLore projector orientations.
- LoRA/adaptive-rank confounds: AdaLoRA/SoRA/AutoLoRA/IGU-LoRA make adaptive rank allocation crowded. Any layerwise rank result must be called a diagnostic, not a rank-allocation contribution.
- Q-GaLore overlap: Q-GaLore already uses layerwise projector-convergence statistics to reduce SVD calls. Any skip/refresh result must compare against a Q-GaLore-style lazy SVD baseline.
- Trace storage bias: saving only selected layers, selected steps, compressed gradients, or post-processed gradients can make low-rankness look better than it is.
- Per-sample vs minibatch ambiguity: `E[g g^T]`, covariance of minibatch gradients, covariance of per-sample gradients, and covariance of accumulated optimizer steps are not the same object.
- Gradient clipping and norm spikes: residual spikes may reflect norm clipping or outliers, not subspace drift.
- Degenerate/equal spectra: basis identity is arbitrary when eigengaps are small; use energy/rank metrics, not leading-vector identity, as the primary evidence.
- Curvature/noise ambiguity: high covariance energy can be noise-dominated or misaligned with descent. Noise-scale and anisotropic-noise prior art make this a known confound.

## Research Plan

Decision: run only CPU trace analysis if a real gradient trace already exists or can be provided as a static artifact. Do not train, do not use GPU, and do not propose an admitted training/logging run unless the CPU trace gate below passes.

### Baselines

All baselines must operate on the same trace windows.

1. `always_skip`: never use the low-rank route.
2. `always_use_fixed_rank`: use `k_budget` for every eligible matrix layer.
3. `uniform_rank`: fixed layerwise rank budget proportional only to layer count.
4. `param_count_rank`: distribute rank budget proportional to parameter count or matrix smaller dimension.
5. `periodic_svd`: GaLore-style SVD snapshot every `W` steps with fixed `k_budget`.
6. `qgalore_lazy_svd`: Q-GaLore-style baseline using adjacent SVD projector similarity; if similarity stays above `0.40` for `m=2` intervals, double that layer's SVD interval up to `4W`; otherwise keep or reset to `W`.
7. `random_same_use_rate`: random use/skip decisions matched to Oja's layerwise use rate.
8. `norm_noise_baseline`: skip/use from gradient norm EWMA and scalar gradient-noise proxy only.

Recommended initial constants for CPU analysis: `W=32` trace steps, `kmax=16`, `k_budget in {4, 8}`, `alpha=0.90`, and SVD randomized oversampling `p=8` if exact SVD is too slow. If the trace has fewer than 200 post-warmup steps or fewer than 3 distinct layer families, the gate is "insufficient trace", not pass.

### Pass/Fail Gates For C2

Proceed to request a later admitted small training/logging run only if all required gates pass on the static trace:

1. Data integrity gate: at least 200 post-warmup windows or steps per included layer family, at least 3 matrix layer families, no more than 5% missing or nonfinite gradients after documented filtering, and explicit labels for accumulation/mixed-precision/clipping. Otherwise fail as uninterpretable.
2. Spectrum agreement gate: median `|delta_E| <= 0.10`, 90th percentile `|delta_E| <= 0.20`, and Spearman correlation `>= 0.60` between `r_oja_90` and `r_svd_90` across layer-windows.
3. Skip decision gate: Oja skip balanced accuracy `>= 0.75`, improvement `>= 0.10` over `always_skip`, `always_use_fixed_rank`, and `random_same_use_rate`, false-use rate `<= 0.05`, and false-skip rate `<= 0.15`.
4. Layer robustness gate: no included layer family has false-use rate `> 0.10` or median `|delta_E| > 0.20`. A method that works only on one layer family is a logging ablation, not a promotion signal.
5. Q-GaLore overlap gate: Oja must beat `qgalore_lazy_svd` by at least one of these predeclared margins while not losing the others: `>= 0.10` better skip balanced accuracy, `>= 25%` lower amortized diagnostic wall time, or `>= 25%` lower diagnostic state/workspace bytes. If it merely ties Q-GaLore-style labels, call it an implementation alternative.
6. Event gate if refresh is claimed: change-miss rate `<= 0.20`, false-fire rate `<= 0.10` per layer-window, and median event lag `<= 1` SVD window. If this fails, only rank/use/skip claims may survive.
7. Cost gate: Oja diagnostic wall time excluding trace I/O must be `<= 0.75x` amortized `periodic_svd` diagnostic time, or Oja state/workspace bytes must be `<= 0.50x` periodic SVD snapshot workspace. If neither holds, no later run is justified by efficiency.
8. Stability gate: results must still pass gates 2 and 3 after excluding warmup and after separately analyzing accumulated-gradient versus per-microbatch traces if both exist.

Fail action: if any required gate fails, keep the result as a useful ablation/logging diagnostic and do not request training.  
Revise action: if only the cost gate fails but spectrum/skip gates pass, request an implementation-cost audit, not training.  
Pass action: if all required gates pass, C2 may ask the team lead for a small logging-only run whose sole purpose is to collect better traces; optimizer replacement remains out of scope.

## Recommended Safe Claim Wording

Safe:

- "On fixed real gradient traces, Oja/GHA rank and residual statistics were evaluated as CPU-only diagnostics for low-rank optimizer maintenance decisions."
- "The diagnostic predicts when a layer-window appears low-rank under a periodic SVD snapshot label, subject to trace and threshold limitations."
- "This supports adding Oja rank/residual logging to a later small run, not replacing Adam or GaLore."
- "Q-GaLore, GaLore, OSD, Ori, and adaptive LoRA methods cover the broad method space; this result is a control-signal ablation."

Unsafe:

- "Oja replaces Adam."
- "Oja is a novel adaptive projector-refresh method."
- "Oja rank allocation is new."
- "The diagnostic proves neural gradients are low-rank."
- "CPU trace agreement with SVD predicts final training quality."

## Skeptic Review

Verdict: revise/guard. A real-gradient trace validation is worth doing only as CPU instrumentation. It cannot rescue the stopped optimizer branches or establish novelty.

Strongest objections:

- Q-GaLore is a direct threat to any lazy-update or projector-skip framing because it already uses layerwise projector-convergence statistics to reduce SVD calls.
- OSD and Ori make online PCA/Oja-family projector maintenance non-novel, even if Ori is desk-rejected.
- Periodic SVD labels are not truth. They are a diagnostic comparator over a finite trace window and can be biased by window length, trace selection, or data order.
- Minibatch gradient covariance may reflect noise, not useful descent directions. Gradient-noise scale and anisotropic-noise literature make this a central confound.
- Adaptive LoRA rank allocation makes broad rank-selection claims crowded, even though PEFT rank and optimizer-gradient rank are not identical.
- Passing a trace gate still does not show that controlling an optimizer with the diagnostic improves loss, memory, or wall time.

Revisions made in this note:

- The hypothesis is limited to trace-level prediction of SVD-style low-rank/use labels.
- Q-GaLore-style lazy SVD is mandatory as a baseline.
- False-use is capped more strictly than false-skip because incorrectly treating a high-tail layer as low-rank is the dangerous error.
- Cost/state accounting separates trace I/O, Oja state, SVD workspace, and Adam/GaLore optimizer-state bytes.
- Any later run is logging-only unless a team-lead decision separately admits training.

Residual risks:

- The thresholds are somewhat arbitrary but intentionally conservative.
- The trace may be too small or too biased to represent real training.
- Real model gradients may show low-rankness in some layers and not others, producing ambiguous aggregate metrics.
- A cheap Oja diagnostic may still be redundant if Q-GaLore-style SVD similarity is already affordable at the intended cadence.

## Stage-2 Handoff

Do not implement optimizer changes. If C2 receives a static real-gradient trace, write a CPU-only analyzer that emits:

- Per-layer Oja spectra, residual fractions, stable/effective ranks, rank recommendations, skip decisions, SVD snapshot labels, false-use/false-skip counts, event miss/false-fire counts, and cost/state accounting.
- A single Markdown report with pass/fail against the gates above.
- Raw metrics JSON for audit.

Suggested output paths inside the active C2 workspace, not this C1 note:

- `C2_real_trace_oja_rank_residual_metrics.json`
- `C2_real_trace_oja_rank_residual_report.md`

Stop if the trace is missing, too small, unlabeled for accumulation/precision/clipping, or requires GPU/training to produce.
