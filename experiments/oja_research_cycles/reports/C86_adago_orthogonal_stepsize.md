# C86 AdaGO Orthogonal-Stepsize Diagnostic

## Source and Proxy Boundary

- Source: [AdaGrad Meets Muon: Adaptive Stepsizes for Orthogonal Updates](https://openreview.net/forum?id=280iEseqgx).
- Published: 2025-09-22; OpenReview modified date used: 2025-12-01.
- Source notes artifact: `/workspace/research/cycle-adago_orthogonal_stepsize/source_notes.md`.
- Proxy warning: Local method is_proxy=true, proxy_target=AdaGO: this no-training diagnostic implements the paper-level scalar accumulator equation from the checked OpenReview source, but does not verify author code or train an optimizer.
- The local AdaGO row is `is_proxy=true`, `proxy_target=AdaGO`.
- No optimizer training, parameter update, official code check, or GPU run was performed.

## Proxy Equation

- Gradient stream: fixed sklearn digits MLP plus cheap analytic spiked matrix streams; parameters stay fixed.
- Shared Muon momentum: `M_t=0.95 M_(t-1)+(1-0.95) G_t`.
- Orthogonal update: `O_t=polar(M_t)` using the rectangular SVD polar factor for this run.
- AdaGO proxy scalar accumulator: `v_t^2=v_(t-1)^2+min(||G_t||_F^2, gamma^2)`, with `v0=1e-08`, `gamma=inf`.
- AdaGO proxy step: `alpha_t=max(1e-08, 1.0 * min(||G_t||_F, gamma) / v_t)` and update direction to subtract is `alpha_t O_t`.
- Muon proxy: `1.0 * O_t`; sign-Muon: `1.0 * polar(sign(M_t))`.
- RMS-rescaled Muon control: `O_t` scaled to the current raw-gradient RMS.
- Fixed scalar controls: `O_t` scaled to AdaGO's per-stream mean, min, and max alpha.
- Scalar/RMS controls: raw gradient scaled to AdaGO update norm or AdamW update RMS.
- `predicted_decrease` is `<grad, update_to_subtract>`; equivalently it is `-<grad, parameter_delta>` for `parameter_delta=-update_to_subtract`.

## Commands

```bash
uv run python -m py_compile research/cycle-adago_orthogonal_stepsize/adago_orthogonal_stepsize_diagnostic.py
uv run python research/cycle-adago_orthogonal_stepsize/adago_orthogonal_stepsize_diagnostic.py --output-dir /workspace/research/cycle-adago_orthogonal_stepsize --report-path /workspace/reports/C86_adago_orthogonal_stepsize.md --run-id C86_adago_orthogonal_stepsize_20260501T120000Z --tasks sklearn_digits,analytic_spiked --seeds 0,1,2 --batches 12 --batch-size 64 --digits-train-size 1200 --digits-eval-size 360 --hidden 96 --polar svd --ns-steps 5 --torch-threads 1 --beta 0.95 --adam-beta1 0.9 --adam-beta2 0.95 --adam-eps 1e-8 --adago-eta 1.0 --adago-eps-floor 1e-8 --adago-v0 1e-8 --adago-gamma inf --muon-lr 1.0 --device cpu
```

## Run

- Run ID: `C86_adago_orthogonal_stepsize_20260501T120000Z`.
- Device: `cpu`; torch threads: 1; elapsed: 1.37 sec.
- Tasks: sklearn_digits, analytic_spiked; seeds: 0, 1, 2; batches per seed: 12; batch size: 64.
- Normalized rows: 1800.

## Gate Metrics

| task | matrix | cos Muon | alpha mean | alpha min | alpha max | alpha CV | align | fixed mean diff | RMS diff | state bytes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| analytic_spiked | analytic.square_32x32 | 1 | 0.4125 | 0.1416 | 1 | 0.7342 | 0.4509 | 0.06695 | 0.2 | 4104 |
| analytic_spiked | analytic.wide_16x64 | 1 | 0.4128 | 0.144 | 1 | 0.7361 | 0.5853 | 0.07676 | 0.1824 | 4104 |
| sklearn_digits | net.0.weight | 1 | 0.472 | 0.2802 | 1 | 0.4235 | 0.3083 | 0.02677 | 0.9721 | 2.458e+04 |
| sklearn_digits | net.2.weight | 1 | 0.4716 | 0.2625 | 1 | 0.4234 | 0.2398 | 0.02452 | 0.9739 | 3.687e+04 |
| sklearn_digits | net.4.weight | 1 | 0.4727 | 0.2562 | 1 | 0.432 | 0.6098 | 0.02511 | 0.9214 | 3848 |

## Method Aggregate

| task | matrix | method | cos AdaGO | cos Muon | RMS/AdaGO | dec/grad | align | polar residual | state bytes | nonfinite |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| analytic_spiked | analytic.square_32x32 | adago_proxy | 1 | 1 | 1 | 1.128 | 0.4509 | 9.046e-07 | 4104 | 0 |
| analytic_spiked | analytic.square_32x32 | muon_proxy | 1 | 1 | 3.915 | 2.551 | 0.4509 | 9.054e-07 | 4096 | 0 |
| analytic_spiked | analytic.square_32x32 | rms_rescaled_muon | 1 | 1 | 1.122 | 0.9022 | 0.4509 | 9.067e-07 | 4096 | 0 |
| analytic_spiked | analytic.square_32x32 | muon_fixed_adago_mean | 1 | 1 | 1.615 | 1.052 | 0.4509 | 9.035e-07 | 4096 | 0 |
| analytic_spiked | analytic.square_32x32 | muon_fixed_adago_min | 1 | 1 | 0.5887 | 0.3841 | 0.4509 | 9.057e-07 | 4096 | 0 |
| analytic_spiked | analytic.square_32x32 | muon_fixed_adago_max | 1 | 1 | 3.915 | 2.551 | 0.4509 | 9.054e-07 | 4096 | 0 |
| analytic_spiked | analytic.square_32x32 | adamw_proxy | 0.4526 | 0.4526 | 13.76 | 15.44 | 0.7068 | 2.508 | 8192 | 0 |
| analytic_spiked | analytic.square_32x32 | sign_muon | 0.2896 | 0.2896 | 3.915 | 1.668 | 0.2948 | 8.852e-07 | 4096 | 0 |
| analytic_spiked | analytic.square_32x32 | scalar_grad_to_adago_norm | 0.4305 | 0.4305 | 1 | 2.334 | 1 | 2.174 | 0 | 0 |
| analytic_spiked | analytic.square_32x32 | scalar_grad_to_adamw_rms | 0.4305 | 0.4305 | 13.76 | 21.58 | 1 | 2.174 | 0 | 0 |
| analytic_spiked | analytic.wide_16x64 | adago_proxy | 1 | 1 | 1 | 1.047 | 0.5853 | 6.895e-07 | 4104 | 0 |
| analytic_spiked | analytic.wide_16x64 | muon_proxy | 1 | 1 | 3.937 | 2.341 | 0.5853 | 6.87e-07 | 4096 | 0 |
| analytic_spiked | analytic.wide_16x64 | rms_rescaled_muon | 1 | 1 | 1.604 | 1.238 | 0.5853 | 6.865e-07 | 4096 | 0 |
| analytic_spiked | analytic.wide_16x64 | muon_fixed_adago_mean | 1 | 1 | 1.625 | 0.9665 | 0.5853 | 6.816e-07 | 4096 | 0 |
| analytic_spiked | analytic.wide_16x64 | muon_fixed_adago_min | 1 | 1 | 0.5867 | 0.3491 | 0.5853 | 6.891e-07 | 4096 | 0 |
| analytic_spiked | analytic.wide_16x64 | muon_fixed_adago_max | 1 | 1 | 3.937 | 2.341 | 0.5853 | 6.87e-07 | 4096 | 0 |
| analytic_spiked | analytic.wide_16x64 | adamw_proxy | 0.5953 | 0.5953 | 19.84 | 15.74 | 0.7116 | 1.492 | 8192 | 0 |
| analytic_spiked | analytic.wide_16x64 | sign_muon | 0.438 | 0.438 | 3.937 | 1.623 | 0.4056 | 6.896e-07 | 4096 | 0 |
| analytic_spiked | analytic.wide_16x64 | scalar_grad_to_adago_norm | 0.5438 | 0.5438 | 1 | 1.651 | 1 | 1.302 | 0 | 0 |
| analytic_spiked | analytic.wide_16x64 | scalar_grad_to_adamw_rms | 0.5438 | 0.5438 | 19.84 | 21.85 | 1 | 1.302 | 0 | 0 |
| sklearn_digits | net.0.weight | adago_proxy | 1 | 1 | 1 | 1.196 | 0.3083 | 1.021e-06 | 2.458e+04 | 0 |
| sklearn_digits | net.0.weight | muon_proxy | 1 | 1 | 2.413 | 2.466 | 0.3083 | 1.02e-06 | 2.458e+04 | 0 |
| sklearn_digits | net.0.weight | rms_rescaled_muon | 1 | 1 | 0.03288 | 0.03343 | 0.3083 | 1.022e-06 | 2.458e+04 | 0 |
| sklearn_digits | net.0.weight | muon_fixed_adago_mean | 1 | 1 | 1.139 | 1.164 | 0.3083 | 1.019e-06 | 2.458e+04 | 0 |
| sklearn_digits | net.0.weight | muon_fixed_adago_min | 1 | 1 | 0.6956 | 0.7116 | 0.3083 | 1.022e-06 | 2.458e+04 | 0 |
| sklearn_digits | net.0.weight | muon_fixed_adago_max | 1 | 1 | 2.413 | 2.466 | 0.3083 | 1.02e-06 | 2.458e+04 | 0 |
| sklearn_digits | net.0.weight | adamw_proxy | 0.3389 | 0.3389 | 13.67 | 29.59 | 0.6275 | 3.408 | 4.915e+04 | 0 |
| sklearn_digits | net.0.weight | sign_muon | 0.2123 | 0.2123 | 2.413 | 1.55 | 0.1938 | 1.117e-06 | 2.458e+04 | 0 |
| sklearn_digits | net.0.weight | scalar_grad_to_adago_norm | 0.3069 | 0.3069 | 1 | 3.776 | 1 | 4.852 | 0 | 0 |
| sklearn_digits | net.0.weight | scalar_grad_to_adamw_rms | 0.3069 | 0.3069 | 13.67 | 47.01 | 1 | 4.852 | 0 | 0 |
| sklearn_digits | net.2.weight | adago_proxy | 1 | 1 | 1 | 1.136 | 0.2398 | 1.112e-06 | 3.687e+04 | 0 |
| sklearn_digits | net.2.weight | muon_proxy | 1 | 1 | 2.419 | 2.35 | 0.2398 | 1.109e-06 | 3.686e+04 | 0 |
| sklearn_digits | net.2.weight | rms_rescaled_muon | 1 | 1 | 0.03071 | 0.02961 | 0.2398 | 1.113e-06 | 3.686e+04 | 0 |
| sklearn_digits | net.2.weight | muon_fixed_adago_mean | 1 | 1 | 1.141 | 1.108 | 0.2398 | 1.111e-06 | 3.686e+04 | 0 |
| sklearn_digits | net.2.weight | muon_fixed_adago_min | 1 | 1 | 0.6587 | 0.6409 | 0.2398 | 1.113e-06 | 3.686e+04 | 0 |
| sklearn_digits | net.2.weight | muon_fixed_adago_max | 1 | 1 | 2.419 | 2.35 | 0.2398 | 1.109e-06 | 3.686e+04 | 0 |
| sklearn_digits | net.2.weight | adamw_proxy | 0.2656 | 0.2656 | 14.11 | 32.78 | 0.5497 | 3.496 | 7.373e+04 | 0 |
| sklearn_digits | net.2.weight | sign_muon | 0.1409 | 0.1409 | 2.419 | 1.463 | 0.1493 | 1.252e-06 | 3.686e+04 | 0 |
| sklearn_digits | net.2.weight | scalar_grad_to_adago_norm | 0.2418 | 0.2418 | 1 | 4.621 | 1 | 6.088 | 0 | 0 |
| sklearn_digits | net.2.weight | scalar_grad_to_adamw_rms | 0.2418 | 0.2418 | 14.11 | 59.3 | 1 | 6.088 | 0 | 0 |
| sklearn_digits | net.4.weight | adago_proxy | 1 | 1 | 1 | 0.9349 | 0.6098 | 5.687e-07 | 3848 | 0 |
| sklearn_digits | net.4.weight | muon_proxy | 1 | 1 | 2.43 | 1.928 | 0.6098 | 5.751e-07 | 3840 | 0 |
| sklearn_digits | net.4.weight | rms_rescaled_muon | 1 | 1 | 0.0932 | 0.07348 | 0.6098 | 5.737e-07 | 3840 | 0 |
| sklearn_digits | net.4.weight | muon_fixed_adago_mean | 1 | 1 | 1.148 | 0.9115 | 0.6098 | 5.68e-07 | 3840 | 0 |
| sklearn_digits | net.4.weight | muon_fixed_adago_min | 1 | 1 | 0.6403 | 0.5086 | 0.6098 | 5.758e-07 | 3840 | 0 |
| sklearn_digits | net.4.weight | muon_fixed_adago_max | 1 | 1 | 2.43 | 1.928 | 0.6098 | 5.751e-07 | 3840 | 0 |
| sklearn_digits | net.4.weight | adamw_proxy | 0.6397 | 0.6397 | 16.08 | 11.57 | 0.5278 | 0.7006 | 7680 | 0 |
| sklearn_digits | net.4.weight | sign_muon | 0.5782 | 0.5782 | 2.43 | 1.355 | 0.4283 | 6.062e-07 | 3840 | 0 |
| sklearn_digits | net.4.weight | scalar_grad_to_adago_norm | 0.6193 | 0.6193 | 1 | 1.495 | 1 | 1.776 | 0 | 0 |
| sklearn_digits | net.4.weight | scalar_grad_to_adamw_rms | 0.6193 | 0.6193 | 16.08 | 21.65 | 1 | 1.776 | 0 | 0 |

## Gate Decision

- Decision: **stop**.
- Smoke proposed: **no**.
- Reason: AdaGO is directionally identical to Muon here; only the scalar schedule changes.
- Median AdaGO cosine to Muon: 1.
- Median AdaGO cosine to RMS-rescaled Muon: 1.
- Median fixed-mean relative predicted-decrease difference: 0.02677.
- Median RMS-rescaled relative predicted-decrease difference: 0.9214.
- Median AdaGO alpha CV: 0.432.
- Median AdaGO polar residual: 9.046e-07.
- AdaGO persistent state vs Muon: 1.002x.
- Nonfinite count: 0.

## Artifacts

- `normalized_rows`: `/workspace/research/cycle-adago_orthogonal_stepsize/normalized_diagnostic_rows.csv`
- `seed_batch_sidecar`: `/workspace/research/cycle-adago_orthogonal_stepsize/seed_batch_sidecar.csv`
- `aggregate_metrics`: `/workspace/research/cycle-adago_orthogonal_stepsize/aggregate_metrics.csv`
- `gate_metrics`: `/workspace/research/cycle-adago_orthogonal_stepsize/gate_metrics.csv`
- `summary`: `/workspace/research/cycle-adago_orthogonal_stepsize/summary.json`
- `source_notes`: `/workspace/research/cycle-adago_orthogonal_stepsize/source_notes.md`
- `status`: `/workspace/research/cycle-adago_orthogonal_stepsize/C86_status.md`

## Changed Files

- `research/cycle-adago_orthogonal_stepsize/adago_orthogonal_stepsize_diagnostic.py`
- `reports/C86_adago_orthogonal_stepsize.md`
- `research/cycle-adago_orthogonal_stepsize/C86_status.md`

## Limitations

- This is a no-training analytic/gradient-stream diagnostic; it cannot establish convergence, final loss, or tuned LR behavior.
- The AdaGO row is a paper-equation proxy and is not an official implementation check.
- SVD polar on CPU gives exact local geometry but does not test Newton-Schulz approximation, bf16, GPU kernels, distributed behavior, or large models.
- AdamW and scalar controls are local direction proxies without weight decay or parameter-update side effects.

## Recommendation

Stop C86 at the diagnostic. AdaGO's local update is Muon with a one-scalar schedule; the no-training evidence does not justify a training smoke over fixed/RMS scalar controls.
