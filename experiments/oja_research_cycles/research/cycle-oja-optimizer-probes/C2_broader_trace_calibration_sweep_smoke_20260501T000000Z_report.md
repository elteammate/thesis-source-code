# C2 Broader Trace Calibration Sweep: `C2_broader_trace_calibration_sweep_smoke_20260501T000000Z`

## Summary

This is a CPU-only static diagnostic sweep over the broader Fashion-MNIST hybrid-model gradient trace. It does not train or evaluate an Oja optimizer and makes no convergence claim.

Decision: **structural_stop_for_oja_diagnostics_on_this_trace**.
Best predeclared config reached balanced accuracy `n/a`, false-use rate `0`, and false-skip rate `0` on non-ambiguous exact-SVD labels.

## Grid

- Ranks: `[4]`.
- Oja learning rates: `[0.01]`.
- Lazy-SVD rho values: `[0.04]`.
- Scoring scopes: `['raw', 'row_norm', 'combined']`.
- Oja prediction use thresholds: `[0.85]`.
- Oja prediction residual thresholds: `[0.4]`.
- Truth labels: exact SVD labels at use `0.85` and residual `0.4`; ambiguous truth labels are excluded.
- Grid reduced for runtime: `False`.
- Factor storage: `False`.

## Top Scored Configs

| Rank | Oja lr | Rho | Scope | Use th. | Residual th. | Bal. acc. | False-use | False-skip | TP/TN/FP/FN | Definite n | Pass |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 4 | 0.01 | 0.04 | raw | 0.85 | 0.4 | n/a | 0 | 0 | 0/0/0/0 | 0 | False |
| 4 | 0.01 | 0.04 | row_norm | 0.85 | 0.4 | n/a | 0 | 0 | 0/0/0/0 | 0 | False |
| 4 | 0.01 | 0.04 | combined | 0.85 | 0.4 | n/a | 0 | 0 | 0/0/0/0 | 0 | False |

## Runtime And Artifacts

- Total wall time: `0.6937` sec.
- Trace runs completed: `1`.
- Scored configs: `3`.
- Metrics JSON: `/workspace/research/cycle-oja-optimizer-probes/C2_broader_trace_calibration_sweep_smoke_20260501T000000Z_metrics.json`.
- Report: `/workspace/research/cycle-oja-optimizer-probes/C2_broader_trace_calibration_sweep_smoke_20260501T000000Z_report.md`.
- Per-run trace metrics/logs are listed in the metrics JSON; no factor `.pt` artifacts were written by this sweep.

## Commands

```bash
uv run --with torch --with datasets --with numpy python /workspace/research/cycle-oja-optimizer-probes/broader_trace_calibration_sweep.py --run-id C2_broader_trace_calibration_sweep_smoke_20260501T000000Z --ranks 4 --oja-lrs 0.01 --rhos 0.04 --pred-use-thresholds 0.85 --pred-residual-thresholds 0.40 --steps 5 --batch-size 64 --dataset-limit 256 --torch-num-threads 4 --max-total-wall-time-sec 120.0
```

## Limitations

- Predictor thresholds were calibrated against fixed C1/C3 exact-SVD labels from the same static trace protocol.
- This is still a static diagnostic over gradient traces from Adam as a gradient source, not an optimizer training test.
- Single seed and one Fashion-MNIST hybrid model; results decide only the next C2 gate on this trace.

## Next Gate Recommendation

Structural stop for Oja diagnostics on this trace: the predeclared calibration grid did not satisfy the false-use/false-skip decision rule.
