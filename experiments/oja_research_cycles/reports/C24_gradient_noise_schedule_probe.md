# C24 Gradient-Noise Schedule Probe

- Run ID: `C24_gradient_noise_20260501T_online_exact_budget`
- Command: `uv run --with torch --with scikit-learn --with numpy --with datasets --with pillow python /workspace/research/cycle-gradient-noise-schedule-probe/gradient_noise_schedule_probe.py --tasks sklearn_digits,mnist,fashion_mnist --seeds 0,1 --example-budget 8192 --eval-every-examples 1024 --estimate-steps 24 --microbatches 4 --microbatch-size 16 --digits-train-size 1200 --digits-eval-size 360 --image-train-size 4096 --image-eval-size 1024 --device cuda --torch-threads 2 --run-id C24_gradient_noise_20260501T_online_exact_budget`
- Device: `cuda`; torch threads: `2`
- Runtime: 7.61 sec
- Tasks: sklearn_digits, mnist, fashion_mnist; seeds: 0, 1
- Budget: 8192 training examples per policy cell; eval every 1024 examples.
- Noise estimate: 24 online calibration steps x 4 microbatches x 16 examples.

## Gate

- Decision: **STOP**
- Promotion count: 0/3 tasks met >=3% AUC gain with no final metric harm; harmed tasks: 3.

| task | selected effective policy | selected AUC | best control | best control AUC | rel AUC gain | final loss delta | final acc delta | promote |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fashion_mnist | scheduled_batch | 0.863331 | scheduled_batch | 0.863331 | 0.00% | 0.024124 | -0.0181 | False |
| mnist | scheduled_batch | 0.640424 | scheduled_batch | 0.640424 | 0.00% | 0.005119 | 0.0000 | False |
| sklearn_digits | scheduled_batch | 0.795643 | fixed_small | 0.776226 | -2.50% | 0.033241 | -0.0042 | False |

## Metrics By Task And Policy

| task | policy | effective | loss AUC | final loss | final acc | wall sec | peak GPU MB | nonfinite | n |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| fashion_mnist | adascale_simple | adascale_simple | 0.921684 | 0.634370 | 0.7764 | 0.13 | 36.1 | 0 | 2 |
| fashion_mnist | fixed_large | fixed_large | 0.976183 | 0.651091 | 0.7588 | 0.05 | 36.1 | 0 | 2 |
| fashion_mnist | fixed_small | fixed_small | 0.863429 | 0.593958 | 0.7900 | 0.18 | 36.1 | 0 | 2 |
| fashion_mnist | lr_decay_reheat | lr_decay_reheat | 1.040859 | 0.714654 | 0.7549 | 0.07 | 36.1 | 0 | 2 |
| fashion_mnist | noise_selected | scheduled_batch | 0.863331 | 0.618082 | 0.7720 | 0.12 | 36.1 | 0 | 2 |
| fashion_mnist | scheduled_batch | scheduled_batch | 0.863331 | 0.618082 | 0.7720 | 0.11 | 36.1 | 0 | 2 |
| mnist | adascale_simple | adascale_simple | 0.800743 | 0.364864 | 0.8945 | 0.08 | 36.1 | 0 | 2 |
| mnist | fixed_large | fixed_large | 0.800152 | 0.364102 | 0.8901 | 0.05 | 36.1 | 0 | 2 |
| mnist | fixed_small | fixed_small | 0.641098 | 0.327177 | 0.8960 | 0.19 | 36.1 | 0 | 2 |
| mnist | lr_decay_reheat | lr_decay_reheat | 0.911447 | 0.404656 | 0.8843 | 0.08 | 36.1 | 0 | 2 |
| mnist | noise_selected | scheduled_batch | 0.640424 | 0.332296 | 0.8965 | 0.12 | 36.1 | 0 | 2 |
| mnist | scheduled_batch | scheduled_batch | 0.640424 | 0.332296 | 0.8965 | 0.12 | 36.1 | 0 | 2 |
| sklearn_digits | adascale_simple | adascale_simple | 1.159663 | 0.300757 | 0.9290 | 0.07 | 18.2 | 0 | 2 |
| sklearn_digits | fixed_large | fixed_large | 1.151487 | 0.297385 | 0.9304 | 0.04 | 18.2 | 0 | 2 |
| sklearn_digits | fixed_small | fixed_small | 0.776226 | 0.196761 | 0.9513 | 0.18 | 18.2 | 0 | 2 |
| sklearn_digits | lr_decay_reheat | lr_decay_reheat | 1.452471 | 0.439573 | 0.9123 | 0.07 | 18.2 | 0 | 2 |
| sklearn_digits | noise_selected | scheduled_batch | 0.795643 | 0.230002 | 0.9471 | 0.12 | 18.2 | 0 | 2 |
| sklearn_digits | scheduled_batch | scheduled_batch | 0.795643 | 0.230002 | 0.9471 | 0.11 | 18.2 | 0 | 2 |

## Noise Estimates

| task | seed | noise scale median | grad norm CV | adjacent grad cosine | chosen policy | reason |
|---|---:|---:|---:|---:|---|---|
| sklearn_digits | 0 | 34.265 | 0.204 | 0.419 | scheduled_batch | noise_scale_median 34.26 in mid-noise band |
| sklearn_digits | 1 | 37.803 | 0.224 | 0.436 | scheduled_batch | noise_scale_median 37.80 in mid-noise band |
| mnist | 0 | 33.893 | 0.357 | 0.448 | scheduled_batch | noise_scale_median 33.89 in mid-noise band |
| mnist | 1 | 34.472 | 0.396 | 0.447 | scheduled_batch | noise_scale_median 34.47 in mid-noise band |
| fashion_mnist | 0 | 32.091 | 0.360 | 0.450 | scheduled_batch | noise_scale_median 32.09 in mid-noise band |
| fashion_mnist | 1 | 29.950 | 0.489 | 0.526 | scheduled_batch | noise_scale_median 29.95 in mid-noise band |

## Interpretation

The noise-conditioned selector did not beat the best fixed/scheduled/AdaScale-style control on 2/3 tasks. In this probe, task identity and the strongest fixed control explain early-loss AUC better than the cheap initial noise estimate.
Because `noise_selected` chooses from the same predeclared controls, a per-task best-control comparison is intentionally hard: the selector must identify the best control without oracle access and cannot exceed the chosen control's own run except through run-order noise.

## Artifacts

- `noise_csv`: `/workspace/research/cycle-gradient-noise-schedule-probe/C24_gradient_noise_20260501T_online_exact_budget/noise_estimates.csv` (1934 bytes)
- `results_csv`: `/workspace/research/cycle-gradient-noise-schedule-probe/C24_gradient_noise_20260501T_online_exact_budget/policy_results.csv` (7722 bytes)
- `eval_curve_csv`: `/workspace/research/cycle-gradient-noise-schedule-probe/C24_gradient_noise_20260501T_online_exact_budget/eval_curves.csv` (27572 bytes)
- `aggregate_csv`: `/workspace/research/cycle-gradient-noise-schedule-probe/C24_gradient_noise_20260501T_online_exact_budget/aggregate_metrics.csv` (2537 bytes)
- `summary_json`: `/workspace/research/cycle-gradient-noise-schedule-probe/C24_gradient_noise_20260501T_online_exact_budget/summary.json` (4547 bytes)
- `events_jsonl`: `/workspace/research/cycle-gradient-noise-schedule-probe/C24_gradient_noise_20260501T_online_exact_budget/events.jsonl` (25287 bytes)

## Limitations

- Single small MLP architecture; no convolutional model or transformer coverage.
- Cached subsets only; full-dataset convergence and multi-seed variance remain unvalidated.
- Noise is estimated on a separate early calibration rollout before policy training, not continuously re-estimated after nonstationary phase changes.
- AdamW only; Nesterov and v-only proxies were left out to keep the schedule-policy question inside the runtime budget.
