# C79 Equal-Compute Wrapper Status

Decision: `promote_support_tooling_only`.

This is support tooling only. It normalizes existing read-only optimizer
artifact rows for equal-backward/equal-wall accounting and dominance checks. No
training, GPU use, git, queue, portfolio, or team-lead-private edits were used.

## Commands

```bash
uv run python -m py_compile /workspace/research/cycle-equal-compute-wrapper/equal_compute_wrapper.py
uv run python /workspace/research/cycle-equal-compute-wrapper/equal_compute_wrapper.py --manifest /workspace/research/cycle-equal-compute-wrapper/historical_inputs.json --outdir /workspace/research/cycle-equal-compute-wrapper/artifacts
```

## Inputs

- `/workspace/research/cycle-periodic-sam-equal-compute/artifacts/C65_periodic_sam_equal_compute_20260501T055220Z_cpu_digits_smoke/aggregate.csv`
- `/workspace/research/cycle-gradient-agreement-filtering-proxy/artifacts/C49_gradient_agreement_filtering_proxy_20260501T051642Z/aggregate_metrics.csv`
- `/workspace/research/cycle-orthogonal-gradient-order-stress/artifacts/C46_orthogonal_gradient_order_stress_20260501T051100Z/aggregate.csv`
- `/workspace/research/cycle-vradam-velocity-damping/artifacts/C61_vradam_velocity_damping_20260501T054600Z_digits/aggregate.csv`
- `/workspace/research/cycle-sophia-g-diagonal-curvature/artifacts/C62_sophia_g_diagonal_curvature_20260501T071000Z_optimizer_smoke/aggregate.csv`
- `/workspace/research/cycle-cadamw-boundary-grid/artifacts/C71_cadamw_boundary_grid_20260501T091500Z_pilot/aggregate.csv`
- `/workspace/research/cycle-rowcol-matrix-normalization/artifacts/C69_rowcol_matrix_normalization_20260501T121500Z_smoke/normalized_smoke_aggregate.csv`

## Results

- Row count: `336`
- Caught failure count: `115`
- Extra-compute or equal-wall caught count: `59`
- Preserved control-positive count: `51`

Caught examples include C65 periodic SAM (`1.5x` backward multiplier), C49 GAF
(`8.0x` backward multiplier), C46 orthogonal proxy, C61 VRAdam controls, C62
Sophia-G proxy rows, and C69 row/column normalization rows.

## Artifacts

- `/workspace/research/cycle-equal-compute-wrapper/artifacts/normalized_support_summary.csv`
- `/workspace/research/cycle-equal-compute-wrapper/artifacts/normalized_support_summary.json`
- `/workspace/reports/C79_equal_compute_wrapper.md`

## Missing Field Caveats

Future cycles should emit row-level:

- `backward_equivalent_units`
- `backward_equivalent_multiplier`
- `wall_normalized_early_loss_auc`
- `persistent_state_bytes`
- `transient_state_bytes`
- tuned AdamW, C-AdamW, and equal-compute control rows
- stable grouping fields for task/cell/condition/architecture/width/config

C46, C61, C69, and C71 did not expose all backward-equivalent fields directly.
C49 exposed a multiplier but not units. C69 lacked wall-normalized AUC in the
adapted table.

## Limitations

Dominance grouping is heuristic and row-table based. The adapter does not parse
free-form Markdown reports or rerun training. Counts are diagnostic row counts,
not independent benchmark conclusions.

## Changed Files

- `/workspace/research/cycle-equal-compute-wrapper/equal_compute_wrapper.py`
- `/workspace/research/cycle-equal-compute-wrapper/historical_inputs.json`
- `/workspace/research/cycle-equal-compute-wrapper/C79_status.md`
- `/workspace/reports/C79_equal_compute_wrapper.md`
