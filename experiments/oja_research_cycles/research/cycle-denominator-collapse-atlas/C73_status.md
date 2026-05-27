# C73 Denominator Collapse Atlas Status

Status: first no-training CPU denominator replay diagnostic completed.

Run ID: `C73_denominator_collapse_atlas_20260501T103000Z_diagnostic`

Decision: `promote_support_tooling`

Artifacts:

- Report: `/workspace/reports/C73_denominator_collapse_atlas.md`
- Summary: `/workspace/research/cycle-denominator-collapse-atlas/artifacts/C73_denominator_collapse_atlas_20260501T103000Z_diagnostic/summary.json`
- Diagnostics CSV: `/workspace/research/cycle-denominator-collapse-atlas/artifacts/C73_denominator_collapse_atlas_20260501T103000Z_diagnostic/denominator_diagnostics.csv`
- Aggregate CSV: `/workspace/research/cycle-denominator-collapse-atlas/artifacts/C73_denominator_collapse_atlas_20260501T103000Z_diagnostic/aggregate.csv`

Runnable command:

```bash
uv run python /workspace/research/cycle-denominator-collapse-atlas/denominator_collapse_atlas.py --tasks sklearn_digits,mnist --seeds 0,1,2 --batches 8 --batch-size 64 --digits-train-size 1200 --image-train-size 1024 --beta2s 0.99,0.999 --epsilons 1e-8,1e-6 --floors 0,1e-8,1e-6,0.0001 --device cpu --torch-threads 2 --run-id C73_denominator_collapse_atlas_20260501T103000Z_diagnostic --output-dir /workspace/research/cycle-denominator-collapse-atlas/artifacts/C73_denominator_collapse_atlas_20260501T103000Z_diagnostic --report-path /workspace/reports/C73_denominator_collapse_atlas.md
```
