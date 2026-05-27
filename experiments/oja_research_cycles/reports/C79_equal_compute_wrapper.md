# C79 Equal-Compute Wrapper Harness Diagnostic

## Summary

This is support tooling only, not a new optimizer result. The adapter in
`/workspace/research/cycle-equal-compute-wrapper/equal_compute_wrapper.py`
normalizes existing row-level optimizer artifacts into reusable equal-compute
accounting fields and emits dominance diagnostics against tuned AdamW,
C-AdamW, same-or-lower-byte controls, and equal-compute controls when present.

Gate result: promote as support tooling only. On the historical manifest it
adapted 336 rows from 7 read-only artifact tables, caught 115 dominated
candidate rows across 6 cycles, caught 59 rows with extra-compute or wall
overhead symptoms, and preserved 51 non-dominated control rows.

## Source And Tooling Warning

- Historical inputs were read-only. No historical artifact, queue file,
  portfolio report, or team-lead-private file was edited.
- The wrapper is a schema adapter and diagnostic. Its dominance flags are only
  as reliable as the emitted row metrics and grouping fields.
- The adapter uses stdlib CSV/JSON parsing and column synonyms. It does not
  re-run training, recompute raw curves, or certify benchmark conclusions.

## Changed Files

- `/workspace/research/cycle-equal-compute-wrapper/equal_compute_wrapper.py`
- `/workspace/research/cycle-equal-compute-wrapper/historical_inputs.json`
- `/workspace/research/cycle-equal-compute-wrapper/artifacts/normalized_support_summary.csv`
- `/workspace/research/cycle-equal-compute-wrapper/artifacts/normalized_support_summary.json`
- `/workspace/reports/C79_equal_compute_wrapper.md`

## Commands

```bash
uv run python -m py_compile /workspace/research/cycle-equal-compute-wrapper/equal_compute_wrapper.py
uv run python /workspace/research/cycle-equal-compute-wrapper/equal_compute_wrapper.py --manifest /workspace/research/cycle-equal-compute-wrapper/historical_inputs.json --outdir /workspace/research/cycle-equal-compute-wrapper/artifacts
```

Both commands completed successfully on CPU. No GPU or optimizer training was
used.

## Input Artifacts

- `/workspace/research/cycle-periodic-sam-equal-compute/artifacts/C65_periodic_sam_equal_compute_20260501T055220Z_cpu_digits_smoke/aggregate.csv`
- `/workspace/research/cycle-gradient-agreement-filtering-proxy/artifacts/C49_gradient_agreement_filtering_proxy_20260501T051642Z/aggregate_metrics.csv`
- `/workspace/research/cycle-orthogonal-gradient-order-stress/artifacts/C46_orthogonal_gradient_order_stress_20260501T051100Z/aggregate.csv`
- `/workspace/research/cycle-vradam-velocity-damping/artifacts/C61_vradam_velocity_damping_20260501T054600Z_digits/aggregate.csv`
- `/workspace/research/cycle-sophia-g-diagonal-curvature/artifacts/C62_sophia_g_diagonal_curvature_20260501T071000Z_optimizer_smoke/aggregate.csv`
- `/workspace/research/cycle-cadamw-boundary-grid/artifacts/C71_cadamw_boundary_grid_20260501T091500Z_pilot/aggregate.csv`
- `/workspace/research/cycle-rowcol-matrix-normalization/artifacts/C69_rowcol_matrix_normalization_20260501T121500Z_smoke/normalized_smoke_aggregate.csv`

## Normalized Outputs

The CSV emits these support fields per row when available or derivable:

- `backward_equivalent_units`
- `backward_equivalent_multiplier`
- `wall_normalized_early_loss_auc`
- `persistent_state_bytes`
- `transient_state_bytes`
- `dominated_by_tuned_adamw`
- `dominated_by_c_adamw`
- `dominated_by_same_or_lower_byte_control`
- `dominated_by_equal_compute_control`
- `missing_fields`

Output artifacts:

- `/workspace/research/cycle-equal-compute-wrapper/artifacts/normalized_support_summary.csv`
- `/workspace/research/cycle-equal-compute-wrapper/artifacts/normalized_support_summary.json`

## Results

| Source | Rows | Caught candidate failures | Caught methods | Preserved controls | Missing required fields |
| --- | ---: | ---: | --- | ---: | --- |
| C65 | 92 | 36 | `periodic_sam_adamw`, `sam_adamw_every_step` | 19 | none |
| C49 | 8 | 2 | `gaf_adamw` | 4 | `backward_equivalent_units` |
| C46 | 16 | 2 | `orthogonal_adamw` | 5 | `backward_equivalent_units`, `backward_equivalent_multiplier` |
| C61 | 96 | 63 | `adamw_post_update_norm_cap`, `adamw_update_rms_clip`, `vradam_damping`, `vradam_damping_disabled` | 3 | `backward_equivalent_units`, `backward_equivalent_multiplier` |
| C62 | 10 | 6 | `ratio_clip_only_no_curvature`, `sophia_g_proxy`, `sophia_g_proxy_stale4` | 2 | none |
| C69 | 18 | 6 | `gradient_centralization_control`, `row_column_norm_proxy` | 6 | `backward_equivalent_units`, `backward_equivalent_multiplier`, `wall_normalized_early_loss_auc` |
| C71 | 96 | 0 | none | 12 | `backward_equivalent_units`, `backward_equivalent_multiplier` |

Examples of caught failures:

- C65 periodic SAM: `periodic_sam_adamw_k2_rho0.01_lr0.003_wd0`
  had `backward_equivalent_multiplier=1.5`, `wall_ratio_vs_tuned_adamw=1.271`,
  and was dominated by tuned AdamW, C-AdamW, same-or-lower-byte AdamW, and the
  matching equal-backward control.
- C49 GAF: `gaf_adamw_lr0.003_wd0_b10.9_b20.999` had
  `backward_equivalent_multiplier=8.0`, derived wall ratio `3.341`, and was
  dominated by tuned AdamW/C-AdamW and same-or-lower-byte controls.
- C46 orthogonal proxy: `orthogonal_adamw_lr0.001_wd0.01_b10.9_b20.999`
  had higher persistent/transient bytes and worse early AUC, final loss, and
  accuracy than tuned AdamW on the shuffled-IID cell.
- C69 row/column normalization: `row_column_norm_proxy_lr0.03_wd0` was caught
  by the same-or-lower-byte scalar normalization control.

## Missing Field Diagnostics

Historical gaps that future cycles should close:

- Emit both `backward_equivalent_units` and
  `backward_equivalent_multiplier`. C46, C61, C69, and C71 did not expose these
  directly in the adapted row tables; C49 exposed only a multiplier.
- Emit `wall_normalized_early_loss_auc` or enough stable wall accounting to
  derive it. C69 lacked a wall-normalized AUC field in the adapted smoke table.
- Include row-level persistent and transient state bytes. All selected inputs
  had these fields.
- Include explicit comparable control rows for tuned AdamW and C-AdamW, plus
  `control_of_config_id` for equal-backward/equal-wall controls when those are
  generated. C65 was the cleanest historical example because it exposed direct
  equal-backward/equal-wall controls.

## Recommendation

Promote this as a reusable support-tooling diagnostic, with one condition:
future optimizer cycles should emit the normalized fields above as first-class
row columns. The adapter is cycle-agnostic enough for row-table artifacts with
common optimizer-probe columns, and the historical manifest shows it catches at
least two known extra-compute/equal-wall failures while preserving control rows.

## Limitations

- Dominance grouping is heuristic: source, cell/task, condition/order mode,
  architecture, and width define comparable groups. Unusual future artifacts
  may need a small manifest or extra grouping column.
- Wall-normalized AUC is derived as `early_loss_auc * wall_ratio` only when
  wall ratio is available or derivable from tuned AdamW wall time in the same
  group.
- Caught-failure counts are diagnostic counts, not independent research
  conclusions. Several rows are different hyperparameter cells from the same
  cycle.
- The tool does not parse free-form Markdown reports; future cycles should emit
  machine-readable row tables.
