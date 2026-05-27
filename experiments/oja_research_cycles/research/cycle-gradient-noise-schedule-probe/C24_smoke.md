# C24 Gradient-Noise Schedule Probe

- Run ID: `C24_smoke_online`
- Command: `uv run --with torch --with scikit-learn --with numpy --with datasets --with pillow python /workspace/research/cycle-gradient-noise-schedule-probe/gradient_noise_schedule_probe.py --tasks sklearn_digits --seeds 0 --example-budget 512 --eval-every-examples 128 --estimate-steps 2 --microbatches 2 --microbatch-size 8 --digits-train-size 256 --digits-eval-size 128 --device cpu --torch-threads 1 --run-id C24_smoke_online --smoke-report-path /workspace/research/cycle-gradient-noise-schedule-probe/C24_smoke.md`
- Device: `cpu`; torch threads: `1`
- Runtime: 0.52 sec
- Tasks: sklearn_digits; seeds: 0
- Budget: 512 training examples per policy cell; eval every 128 examples.
- Noise estimate: 2 online calibration steps x 2 microbatches x 8 examples.

## Gate

- Decision: **STOP**
- Promotion count: 0/1 tasks met >=3% AUC gain with no final metric harm; harmed tasks: 1.

| task | selected effective policy | selected AUC | best control | best control AUC | rel AUC gain | final loss delta | final acc delta | promote |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sklearn_digits | lr_decay_reheat | 2.280689 | adascale_simple | 2.250126 | -1.36% | 0.062968 | -0.0859 | False |

## Metrics By Task And Policy

| task | policy | effective | loss AUC | final loss | final acc | wall sec | peak GPU MB | nonfinite | n |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| sklearn_digits | adascale_simple | adascale_simple | 2.250126 | 2.193656 | 0.3438 | 0.01 | 0.0 | 0 | 1 |
| sklearn_digits | fixed_large | fixed_large | 2.271181 | 2.241787 | 0.3125 | 0.00 | 0.0 | 0 | 1 |
| sklearn_digits | fixed_small | fixed_small | 2.250126 | 2.193656 | 0.3438 | 0.01 | 0.0 | 0 | 1 |
| sklearn_digits | lr_decay_reheat | lr_decay_reheat | 2.280689 | 2.256625 | 0.2578 | 0.00 | 0.0 | 0 | 1 |
| sklearn_digits | noise_selected | lr_decay_reheat | 2.280689 | 2.256625 | 0.2578 | 0.00 | 0.0 | 0 | 1 |
| sklearn_digits | scheduled_batch | scheduled_batch | 2.257514 | 2.225439 | 0.2734 | 0.01 | 0.0 | 0 | 1 |

## Noise Estimates

| task | seed | noise scale median | grad norm CV | adjacent grad cosine | chosen policy | reason |
|---|---:|---:|---:|---:|---|---|
| sklearn_digits | 0 | 14.911 | 0.010 | -0.314 | lr_decay_reheat | unstable early gradients: cosine -0.314, norm_cv 0.010 |

## Interpretation

The noise-conditioned selector did not beat the best fixed/scheduled/AdaScale-style control on 2/3 tasks. In this probe, task identity and the strongest fixed control explain early-loss AUC better than the cheap initial noise estimate.
Because `noise_selected` chooses from the same predeclared controls, a per-task best-control comparison is intentionally hard: the selector must identify the best control without oracle access and cannot exceed the chosen control's own run except through run-order noise.

## Artifacts

- `noise_csv`: `/workspace/research/cycle-gradient-noise-schedule-probe/C24_smoke_online/noise_estimates.csv` (588 bytes)
- `results_csv`: `/workspace/research/cycle-gradient-noise-schedule-probe/C24_smoke_online/policy_results.csv` (1354 bytes)
- `eval_curve_csv`: `/workspace/research/cycle-gradient-noise-schedule-probe/C24_smoke_online/eval_curves.csv` (2494 bytes)
- `aggregate_csv`: `/workspace/research/cycle-gradient-noise-schedule-probe/C24_smoke_online/aggregate_metrics.csv` (878 bytes)
- `summary_json`: `/workspace/research/cycle-gradient-noise-schedule-probe/C24_smoke_online/summary.json` (2923 bytes)
- `events_jsonl`: `/workspace/research/cycle-gradient-noise-schedule-probe/C24_smoke_online/events.jsonl` (4236 bytes)

## Limitations

- Single small MLP architecture; no convolutional model or transformer coverage.
- Cached subsets only; full-dataset convergence and multi-seed variance remain unvalidated.
- Noise is estimated on a separate early calibration rollout before policy training, not continuously re-estimated after nonstationary phase changes.
- AdamW only; Nesterov and v-only proxies were left out to keep the schedule-policy question inside the runtime budget.
