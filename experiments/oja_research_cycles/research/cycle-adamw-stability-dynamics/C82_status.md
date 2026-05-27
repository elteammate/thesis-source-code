# C82 status

Status: complete.

Decision: `promote_support_tooling`.

Final run ID: `C82_adamw_stability_dynamics_20260501T062800Z_scalar`.

Owned paths:

- Workspace: `/workspace/research/cycle-adamw-stability-dynamics`
- Report: `/workspace/reports/C82_adamw_stability_dynamics.md`

Source boundary:

- Source: OpenReview ICLR 2026 submission `The Curious Case of AdamW`
- URL: `https://openreview.net/forum?id=kW5hSRG5wq`
- PDF: `https://openreview.net/pdf?id=kW5hSRG5wq`
- Modified: `2026-02-11`
- Claim used: AdamW fixed points can be unstable; simple 1D settings can show persistent non-convergence or limit-cycle behavior depending on curvature, weight decay, beta parameters, and epsilon.

Commands run:

```bash
uv run python -m py_compile /workspace/research/cycle-adamw-stability-dynamics/adamw_stability_dynamics.py
uv run python /workspace/research/cycle-adamw-stability-dynamics/adamw_stability_dynamics.py --out-dir /workspace/research/cycle-adamw-stability-dynamics/artifacts/C82_adamw_stability_dynamics_20260501T062800Z_scalar --run-id C82_adamw_stability_dynamics_20260501T062800Z_scalar --report-path /workspace/reports/C82_adamw_stability_dynamics.md --steps 1000 --scalar-only
```

Artifact paths:

- `/workspace/research/cycle-adamw-stability-dynamics/artifacts/C82_adamw_stability_dynamics_20260501T062800Z_scalar/stability_grid.csv`
- `/workspace/research/cycle-adamw-stability-dynamics/artifacts/C82_adamw_stability_dynamics_20260501T062800Z_scalar/stability_summary.csv`
- `/workspace/research/cycle-adamw-stability-dynamics/artifacts/C82_adamw_stability_dynamics_20260501T062800Z_scalar/boundary_examples.csv`
- `/workspace/research/cycle-adamw-stability-dynamics/artifacts/C82_adamw_stability_dynamics_20260501T062800Z_scalar/summary.json`
- `/workspace/reports/C82_adamw_stability_dynamics.md`

Result: the scalar grid found nontrivial fixed-LR stability boundaries: beta-order boundary count `39`, weight-decay boundary count `37`, epsilon/floor boundary count `3`. AdamW baseline labels included `24` converged, `53` limit-cycle/oscillation, `18` near-converged, and `121` slow-drift/unsettled cells.

Historical mapping: C60 floor/collapse via epsilon boundaries; C61 velocity/momentum damping via beta1-zero rescues; C71 schedule/AdamW boundary via cosine schedule rescues and weight-decay boundaries; C80 stationary-regression caution via beta-order changes on stationary scalar quadratics.

Recommendation: promote as support tooling. Run this detector before expanding AdamW-family candidates that change momentum, clipping, epsilon floors, schedules/resets, or decoupled weight decay.
