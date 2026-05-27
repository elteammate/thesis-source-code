# C82 AdamW stability/limit-cycle diagnostic

## Summary

Decision: `promote_support_tooling`.

The scalar-only deterministic grid identifies nontrivial AdamW stability boundaries at fixed LR, including beta-order, weight-decay, and epsilon/floor changes. These are not just `all high LR bad` labels because the same LR can switch classification when beta order, weight decay, or epsilon changes.

## Source Boundary

- Source: `The Curious Case of AdamW`.
- URL: https://openreview.net/forum?id=kW5hSRG5wq
- PDF: https://openreview.net/pdf?id=kW5hSRG5wq
- Status/date: `ICLR 2026 submission, under review`, modified `2026-02-11`.
- Claim used: AdamW fixed points can be unstable; simple 1D settings can show non-convergence or persistent limit cycles depending on curvature, weight decay, beta1/beta2, and epsilon.

The implementation follows the paper's AdamW update form with bias-corrected moments, denominator `sqrt(v_hat)+eps`, and decoupled weight decay. It is a deterministic diagnostic, not a reproduction of every figure or theorem.

## Commands

```bash
uv run python -m py_compile /workspace/research/cycle-adamw-stability-dynamics/adamw_stability_dynamics.py
uv run python /workspace/research/cycle-adamw-stability-dynamics/adamw_stability_dynamics.py --out-dir /workspace/research/cycle-adamw-stability-dynamics/artifacts/C82_adamw_stability_dynamics_20260501T062800Z_scalar --run-id C82_adamw_stability_dynamics_20260501T062800Z_scalar --report-path /workspace/reports/C82_adamw_stability_dynamics.md --steps 1000 --scalar-only
```

## Artifacts

- Raw grid: `/workspace/research/cycle-adamw-stability-dynamics/artifacts/C82_adamw_stability_dynamics_20260501T062800Z_scalar/stability_grid.csv`
- Summary metrics: `/workspace/research/cycle-adamw-stability-dynamics/artifacts/C82_adamw_stability_dynamics_20260501T062800Z_scalar/stability_summary.csv`
- Boundary examples: `/workspace/research/cycle-adamw-stability-dynamics/artifacts/C82_adamw_stability_dynamics_20260501T062800Z_scalar/boundary_examples.csv`
- Summary JSON: `/workspace/research/cycle-adamw-stability-dynamics/artifacts/C82_adamw_stability_dynamics_20260501T062800Z_scalar/summary.json`
- Report: `/workspace/reports/C82_adamw_stability_dynamics.md`

## Results

| Metric | Value |
|---|---:|
| `adamw_class_converged` | `24` |
| `adamw_class_limit_cycle_or_oscillation` | `53` |
| `adamw_class_near_converged` | `18` |
| `adamw_class_slow_drift_or_unsettled` | `121` |
| `beta_order_boundary_count` | `39` |
| `weight_decay_boundary_count` | `37` |
| `epsilon_floor_boundary_count` | `3` |
| `control_rescue_adam_coupled_wd` | `18` |
| `control_rescue_adamw_beta1_zero` | `20` |
| `control_rescue_adamw_cosine_schedule` | `42` |
| `control_rescue_adamw_norm_cap` | `0` |
| `control_rescue_adamw_periodic_reset` | `6` |
| `control_rescue_adamw_update_clip` | `0` |

Historical mapping:
- C60 floor/collapse: `True` via epsilon/floor boundary count `3`.
- C61 velocity damping/update clipping: `True` via beta1-zero or update-clip rescues `20` / `0`.
- C71 C-AdamW boundary/fair schedules: `True` via schedule rescues or WD boundary.
- C80 stationary regression caution: `True` via beta-order changes on stationary quadratics.

## Recommended Use

Use this as a pre-training support diagnostic when a candidate changes AdamW moments, clipping, epsilon floors, schedules, resets, or weight decay. Inspect `boundary_examples.csv` first, then require future rows to include `classification`, `tail_range`, `tail_drift`, `oscillation_score`, `update_norm_p95`, and the matched LR/beta/WD/epsilon tags so managers can distinguish a real stability boundary from a generic high-LR failure.

## Limitations

- CPU deterministic toy dynamics only; no neural network training was run.
- Limit-cycle detection is empirical tail-shape classification, not a formal proof.
- The final run is restricted to 1D quadratic probes; the OpenReview paper includes broader theory, 2D cases, and examples not fully reproduced here.
- Controls are simple local variants, not source-faithful implementations of C-AdamW or every historical optimizer.

## Recommendation

Promote as support tooling. The detector should be run before expanding AdamW-family candidates whose mechanism could be explained by clipping, schedules/resets, epsilon floors, beta-order dynamics, or decoupled weight-decay interactions.

## Changed Files

- `/workspace/research/cycle-adamw-stability-dynamics/adamw_stability_dynamics.py`
- `/workspace/research/cycle-adamw-stability-dynamics/artifacts/C82_adamw_stability_dynamics_20260501T062800Z_scalar/stability_grid.csv`
- `/workspace/research/cycle-adamw-stability-dynamics/artifacts/C82_adamw_stability_dynamics_20260501T062800Z_scalar/stability_summary.csv`
- `/workspace/research/cycle-adamw-stability-dynamics/artifacts/C82_adamw_stability_dynamics_20260501T062800Z_scalar/boundary_examples.csv`
- `/workspace/research/cycle-adamw-stability-dynamics/artifacts/C82_adamw_stability_dynamics_20260501T062800Z_scalar/summary.json`
- `/workspace/reports/C82_adamw_stability_dynamics.md`
