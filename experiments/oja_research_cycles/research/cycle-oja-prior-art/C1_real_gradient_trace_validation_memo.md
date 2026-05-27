# C1 Memo: Real-Gradient Trace Validation For Oja Rank/Residual Diagnostic

Manager: M1 Rawls  
Cycle: C1 `prior-art-bounds`  
Access date: 2026-05-01  
Basis: `/workspace/research/cycle-oja-prior-art/C1_real_gradient_trace_validation_notes.md`  
Compute: no GPU, no training

## Summary

C2/C3 have stopped Oja update-rule branches. The surviving narrow positive is an Oja/GHA rank and residual skip diagnostic. The only novelty-safe claim is trace-level instrumentation:

> On fixed real neural gradient traces, Oja/GHA rank and residual statistics can be tested as CPU-only diagnostics for whether a layer-window appears suitable for low-rank optimizer maintenance.

This does not claim Oja replaces Adam, improves GaLore, invents adaptive rank allocation, or predicts final training quality.

## Prior-Art/Skeptic Map

| Area | Prior-art threat | Safe boundary |
| --- | --- | --- |
| GaLore rank/projection | [GaLore](https://arxiv.org/abs/2403.03507) already uses periodic SVD projectors and rank/frequency hyperparameters. | Compare Oja diagnostic to SVD snapshot labels; do not claim a new low-rank optimizer. |
| Adaptive refresh | [Q-GaLore](https://arxiv.org/abs/2407.08296) already uses layerwise projector convergence to reduce SVD calls. | Q-GaLore-style lazy SVD is mandatory baseline. Oja can be a cheaper diagnostic ablation only. |
| Streaming PCA projectors | [OSD](https://arxiv.org/abs/2408.12857), [Ori](https://openreview.net/forum?id=jKLvOzsMH7) cover online PCA/Oja-family projector maintenance. | Use Oja as offline trace diagnostic/control signal, not projector update method. |
| Adaptive rank allocation | AdaLoRA/SoRA/AutoLoRA and related PEFT work crowd broad rank-allocation claims. | Call this gradient-trace low-rankness instrumentation, not adaptive LoRA/rank method. |
| Gradient rank/noise science | Tiny-subspace, stable-rank, gradient-noise-scale, and anisotropic-noise papers already study these phenomena. | Include scalar/noise baselines; claim only diagnostic agreement on the provided traces. |

## Predeclared Trace Metrics

Trace unit: matrix-shaped layer `l`, window `t:t+W`, flattened gradients `g_{l,t}` or matrix gradients in the same orientation a GaLore projector would use. Every trace must record layer name, parameter shape, dtype, gradient scale/unscale status, optimizer step, microbatch/accumulation status, LR, clipping status, and loss if available.

Oja/GHA metrics:

- `lambda_hat_i = EWMA((q_i^T g_t)^2)` for `i <= kmax`.
- `E_oja_k = sum_{i<=k}(q_i^Tg_t)^2 / (||g_t||^2 + eps)`.
- `R_oja_k = 1 - E_oja_k`.
- `tail_hat = EWMA(||g_t - Q_kQ_k^Tg_t||^2)`.
- `C_oja(k) = sum_{i<=k} lambda_hat_i / (sum_i lambda_hat_i + tail_hat + eps)`.
- `r_oja_alpha = min{k: C_oja(k) >= alpha}`, `alpha in {0.80, 0.90, 0.95}`.
- `use_oja(k_budget) = C_oja(k_budget) >= 0.80 and median(R_oja_k_budget) <= 0.25 and rank_churn <= 2/window`.

SVD snapshot labels:

- Build `X_l in R^{W x d}` over the same trace window.
- `E_svd(k) = sum_{i<=k} sigma_i^2 / sum_i sigma_i^2`.
- `R_svd(k) = 1 - E_svd(k)`.
- Stable rank `sum_i sigma_i^2 / (sigma_1^2 + eps)`.
- Entropy effective rank `exp(-sum_i p_i log(p_i+eps))`.
- Participation rank `(sum_i sigma_i^2)^2 / (sum_i sigma_i^4 + eps)`.
- `r_svd_alpha = min{k: E_svd(k) >= alpha}`.
- `use_svd(k_budget) = E_svd(k_budget) >= 0.80 and R_svd(k_budget) <= 0.20`.
- Projector distance `||P_oja - P_svd||_F / sqrt(2k)`.

Decision metrics:

- False use: `use_oja` and `skip_svd`.
- False skip: `skip_oja` and `use_svd`.
- Balanced accuracy against `use_svd`.
- Rank MAE `|r_oja_90 - r_svd_90|`.
- Spearman correlation between `r_oja_90` and `r_svd_90`.
- Event miss/false fire for projector-change events.
- Oja diagnostic wall time, state bytes, SVD snapshot wall time/workspace, trace I/O separately.

Summaries must be both unweighted by layer and parameter-count weighted, and stratified by attention, MLP, embedding/head, shape bucket, and training phase.

## Failure Modes

- Warmup/LR changes can dominate rank/residual signals; stratify, do not average away.
- Gradient accumulation changes the covariance object; per-microbatch and accumulated traces cannot be mixed.
- Mixed precision, loss scaling, clipping, and nonfinite filtering can create artificial residuals.
- Batch noise and data order may make Oja track artifacts.
- Layer shapes and orientations matter for GaLore-style projectors.
- Adaptive LoRA/rank allocation prior art makes broad rank claims unsafe.
- Q-GaLore may already explain any useful lazy-refresh signal.
- Stored traces can be biased by layer/step selection or compression.
- Minibatch covariance, per-sample covariance, and optimizer-step covariance are different objects.
- Degenerate spectra make basis identity meaningless; use energy/rank metrics, not leading-vector identity.
- Noise covariance may not imply useful descent without curvature information.

## C2 Decision Gates

C2 may only run CPU trace analysis on existing/static real-gradient traces. No GPU, no model training.

Required pass gates before any later logging-only run request:

1. Data integrity: at least 200 post-warmup steps/windows per included layer family, at least 3 matrix layer families, no more than 5% missing/nonfinite gradients after documented filtering, explicit accumulation/precision/clipping labels.
2. Spectrum agreement: median `|E_svd(k)-E_oja(k)| <= 0.10`, 90th percentile `<= 0.20`, and Spearman `>= 0.60` for `r_oja_90` vs `r_svd_90`.
3. Skip decision: balanced accuracy `>= 0.75`, at least `0.10` better than `always_skip`, `always_use_fixed_rank`, and `random_same_use_rate`, false-use `<= 0.05`, false-skip `<= 0.15`.
4. Layer robustness: no included layer family has false-use `> 0.10` or median `|delta_E| > 0.20`.
5. Q-GaLore overlap: Oja must beat Q-GaLore-style lazy SVD by at least one margin without losing the others: `>=0.10` better balanced accuracy, `>=25%` lower diagnostic wall time, or `>=25%` lower diagnostic workspace/state bytes. If tied, call it implementation alternative only.
6. Event gate if refresh is claimed: change-miss `<=0.20`, false-fire `<=0.10` per layer-window, median event lag `<=1` SVD window.
7. Cost: Oja diagnostic wall time excluding trace I/O `<=0.75x` amortized periodic SVD, or Oja state/workspace bytes `<=0.50x` periodic SVD workspace.
8. Stability: gates 2 and 3 still pass after excluding warmup and when separately analyzing accumulated vs microbatch traces.

Fail action: keep as a useful ablation/logging diagnostic; no training request.  
Revise action: if only cost fails, request implementation-cost audit, not training.  
Pass action: C2 may request a small logging-only run to collect better traces; optimizer replacement remains out of scope.

## Next Gate Recommendation

C2 should implement a CPU-only analyzer for static real-gradient traces and report the metrics/gates above. Required baselines: `always_skip`, `always_use_fixed_rank`, uniform rank, parameter-count rank, periodic SVD, Q-GaLore-style lazy SVD, random same-use-rate, and norm/noise baseline. Do not request GPU or training until the CPU trace gate passes and a skeptic review confirms the result is not just Q-GaLore, GaLore, OSD, Ori, or adaptive-rank prior art under another name.
