# C73 Denominator Collapse Atlas

## Summary

Decision: **promote_support_tooling**.
This no-training replay atlas computes denominator diagnostics from fixed minibatch gradients and separates centered-variance floor/collapse behavior from AdaBelief residual, AdamW, delayed-denominator, scalar-v, and sign-normalization controls.

## Command

```bash
uv run python -m py_compile /workspace/research/cycle-denominator-collapse-atlas/denominator_collapse_atlas.py
uv run python /workspace/research/cycle-denominator-collapse-atlas/denominator_collapse_atlas.py --tasks sklearn_digits,mnist --seeds 0,1,2 --batches 8 --batch-size 64 --digits-train-size 1200 --image-train-size 1024 --beta2s 0.99,0.999 --epsilons 1e-8,1e-6 --floors 0,1e-8,1e-6,0.0001 --device cpu --torch-threads 2 --run-id C73_denominator_collapse_atlas_20260501T103000Z_diagnostic --output-dir /workspace/research/cycle-denominator-collapse-atlas/artifacts/C73_denominator_collapse_atlas_20260501T103000Z_diagnostic --report-path /workspace/reports/C73_denominator_collapse_atlas.md
```

## Setup

- Run ID: `C73_denominator_collapse_atlas_20260501T103000Z_diagnostic`
- Device: `cpu`; runtime: 11.64 sec; max RSS: 874.48 MB
- Tasks: sklearn_digits, mnist; seeds: 0, 1, 2
- Replay batches: 8; batch size: 64; no parameter updates.
- Beta2 grid: 0.99, 0.999; eps grid: 1e-08, 1e-06; floor grid: 0.0, 1e-08, 1e-06, 0.0001.

## Gate

`{"adabelief_rows": 32, "all_non_adamw_blocked": false, "centered_floor_or_collapse_rows": 32, "decision": "promote_support_tooling", "delayed_rows": 16, "gate_rule": "promote if atlas separates C60-style centered floor/collapse behavior from AdaBelief/AdamW/scalar-v controls and emits reusable diagnostics", "scalar_rows": 32}`

## Method Summary

| task | method | beta2 | eps | floor | denom med | floor frac | collapse frac | corr AdamW | update cos AdamW | sign-like | flags | verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| mnist | adabelief_residual | 0.99 | 1e-08 | 0.0001 | 0.01 | 1.000 | nan | 0.017 | 0.738 | 0.000 | floor_dependent | block_claim |
| mnist | adamw | 0.99 | 1e-08 | 0 | 0.0001925 | nan | nan | 1.000 | 1.000 | 0.029 |  | ok_distinct |
| mnist | adopt_delayed | 0.99 | 1e-08 | 0 | 0.0001105 | nan | nan | 0.992 | 0.888 | 0.000 | clip_dependent;delayed_first_step | block_claim |
| mnist | centered_variance | 0.99 | 1e-08 | 0.0001 | 0.01 | 1.000 | 0.415 | 0.017 | 0.738 | 0.000 | collapse_dependent;floor_dependent | block_claim |
| mnist | scalar_v | 0.99 | 1e-08 | 0.0001 | 0.01 | 1.000 | nan | 0.000 | 0.712 | 0.000 | floor_dependent | block_claim |
| mnist | sign_normalized | 0.99 | 1e-08 | 0 | 7.351e-05 | nan | 0.338 | 0.987 | 0.890 | 0.699 | collapse_dependent;sign_like | block_claim |
| sklearn_digits | adabelief_residual | 0.99 | 1e-08 | 0.0001 | 0.01 | 0.999 | nan | 0.038 | 0.690 | 0.001 | floor_dependent | block_claim |
| sklearn_digits | adamw | 0.99 | 1e-08 | 0 | 0.0003516 | nan | nan | 1.000 | 1.000 | 0.098 |  | ok_distinct |
| sklearn_digits | adopt_delayed | 0.99 | 1e-08 | 0 | 0.0002522 | nan | nan | 0.989 | 0.918 | 0.000 | clip_dependent;delayed_first_step | block_claim |
| sklearn_digits | centered_variance | 0.99 | 1e-08 | 0.0001 | 0.01 | 0.999 | 0.295 | 0.038 | 0.687 | 0.001 | collapse_dependent;floor_dependent | block_claim |
| sklearn_digits | scalar_v | 0.99 | 1e-08 | 0.0001 | 0.01 | 1.000 | nan | -0.000 | 0.663 | 0.001 | floor_dependent | block_claim |
| sklearn_digits | sign_normalized | 0.99 | 1e-08 | 0 | 0.0001816 | nan | 0.202 | 0.982 | 0.903 | 0.831 | sign_like | block_claim |

## Admission Filter

Future denominator-family candidates should stop before training expansion if any of these hold on a replay atlas:

- `floor_fraction >= 0.25` or `collapse_fraction >= 0.25` for the claimed best denominator.
- `sign_like_fraction >= 0.90` or update cosine to sign is near 1.0 without an explicit sign-method claim.
- Denominator log-correlation to AdamW is >=0.95 and no metric-side evidence beats tuned AdamW.
- ADOPT-like delayed denominator rows require clipping or first-step skipping to avoid instability.
- Scalar-v or sign-normalized controls match the same predicted step norm/update geometry.

## Artifacts

- `diagnostics_csv`: `/workspace/research/cycle-denominator-collapse-atlas/artifacts/C73_denominator_collapse_atlas_20260501T103000Z_diagnostic/denominator_diagnostics.csv`
- `aggregate_csv`: `/workspace/research/cycle-denominator-collapse-atlas/artifacts/C73_denominator_collapse_atlas_20260501T103000Z_diagnostic/aggregate.csv`
- `summary_json`: `/workspace/research/cycle-denominator-collapse-atlas/artifacts/C73_denominator_collapse_atlas_20260501T103000Z_diagnostic/summary.json`
- `events`: `/workspace/research/cycle-denominator-collapse-atlas/artifacts/C73_denominator_collapse_atlas_20260501T103000Z_diagnostic/events.jsonl`
- `report`: `/workspace/reports/C73_denominator_collapse_atlas.md`

## Limitations

- This is a fixed-gradient replay, not a training benchmark; it predicts mechanism risk rather than final task quality.
- Tiny MLP gradients are enough to expose floor/collapse artifacts, but not enough to validate large-model denominator behavior.
- The ADOPT-like rows are local denominator semantics based on C54; they are not a full optimizer reproduction.

## Changed Files

- `/workspace/research/cycle-denominator-collapse-atlas/denominator_collapse_atlas.py`
- `/workspace/reports/C73_denominator_collapse_atlas.md`
- Generated artifacts under the C73 output directory.
