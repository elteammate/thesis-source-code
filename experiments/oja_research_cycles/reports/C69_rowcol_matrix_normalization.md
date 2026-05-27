# C69 Row/Column Matrix-Normalization Diagnostic

## Summary

Decision: **continue_propose_cpu_only_smoke**.
This is a source/proxy diagnostic for MOGA-style row/column matrix-gradient normalization. It computed minibatch gradients and update-direction candidates only; it ran no optimizer training and made no parameter updates.
Run ID: `C69_rowcol_matrix_normalization_20260501T120000Z_diagnostic`. CPU-only runtime was `0.77` seconds.

## Method

- Command: `uv run python /workspace/research/cycle-rowcol-matrix-normalization/rowcol_matrix_normalization_diagnostic.py --run-id C69_rowcol_matrix_normalization_20260501T120000Z_diagnostic --output-dir /workspace/research/cycle-rowcol-matrix-normalization/artifacts/C69_rowcol_matrix_normalization_20260501T120000Z_diagnostic --report-path /workspace/reports/C69_rowcol_matrix_normalization.md`
- Tasks: `sklearn_digits10, sklearn_digits_evenodd` from `sklearn.datasets.load_digits`.
- Model family: `TinyMLP`; widths: `32, 128`.
- Seeds: `0, 1`; batches per seed: `4`; batch size: `128`.
- Eligible parameters: matrix weights with `ndim >= 2`; MLP biases were excluded.
- Controls: scalar-normalized gradient, AdamW first-step gradient-only proxy, gradient centralization, and layerwise trust-ratio scaling.
- Warning: all method rows are `is_proxy=true`, `proxy_target=MOGA`; AdamW and trust-ratio controls are no-training direction proxies, not optimizer reproductions.

## Validation Commands

```bash
uv run python -m py_compile /workspace/research/cycle-rowcol-matrix-normalization/rowcol_matrix_normalization_diagnostic.py
uv run python /workspace/research/cycle-rowcol-matrix-normalization/rowcol_matrix_normalization_diagnostic.py --run-id C69_rowcol_matrix_normalization_20260501T120000Z_diagnostic --output-dir /workspace/research/cycle-rowcol-matrix-normalization/artifacts/C69_rowcol_matrix_normalization_20260501T120000Z_diagnostic --report-path /workspace/reports/C69_rowcol_matrix_normalization.md
```

## Gate

- Rule: continue only if row/column dispersion is not low, row/column update candidates are not all cosine >0.98 with scalar or AdamW first-step controls, and width-transfer multipliers are not task-specific by >25% spread across task cells
- All dispersion low: `False`
- All row/column candidates equivalent to scalar or AdamW controls: `False`
- Width-transfer task-specific by gate threshold: `False`
- CPU smoke proposed: `True`; admitted/run: `False`

### Dispersion Cells

| task | width | max row cv | max col cv | max row p90/p10 | max col p90/p10 | low |
| --- | --- | --- | --- | --- | --- | --- |
| sklearn_digits10 | 32 | 0.5149 | 0.7708 | 3.509 | 1.048e+10 | False |
| sklearn_digits10 | 128 | 0.4829 | 0.7594 | 3.738 | 1.059e+10 | False |
| sklearn_digits_evenodd | 32 | 0.7989 | 0.9703 | 13.25 | 5.37e+09 | False |
| sklearn_digits_evenodd | 128 | 0.7875 | 0.9959 | 11.71 | 9.781e+09 | False |

### Hidden-To-Hidden Row/Column Candidate Cosines

| task | width | method | row cv | col cv | cos scalar | cos AdamW proxy | cos GC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sklearn_digits10 | 32 | column_only_norm_proxy | 0.395 | 0.5419 | 0.879 | 0.7952 | 0.8741 |
| sklearn_digits10 | 32 | row_column_norm_proxy | 0.395 | 0.5419 | 0.8289 | 0.8397 | 0.8241 |
| sklearn_digits10 | 32 | row_only_norm_proxy | 0.395 | 0.5419 | 0.9293 | 0.7545 | 0.9139 |
| sklearn_digits10 | 128 | column_only_norm_proxy | 0.3213 | 0.5018 | 0.8936 | 0.8047 | 0.9006 |
| sklearn_digits10 | 128 | row_column_norm_proxy | 0.3213 | 0.5018 | 0.8576 | 0.8353 | 0.8647 |
| sklearn_digits10 | 128 | row_only_norm_proxy | 0.3213 | 0.5018 | 0.9518 | 0.7562 | 0.9426 |
| sklearn_digits_evenodd | 32 | column_only_norm_proxy | 0.7332 | 0.9313 | 0.7327 | 0.7707 | 0.7117 |
| sklearn_digits_evenodd | 32 | row_column_norm_proxy | 0.7332 | 0.9313 | 0.5888 | 0.9567 | 0.5706 |
| sklearn_digits_evenodd | 32 | row_only_norm_proxy | 0.7332 | 0.9313 | 0.8065 | 0.7222 | 0.7863 |
| sklearn_digits_evenodd | 128 | column_only_norm_proxy | 0.7073 | 0.8386 | 0.7664 | 0.7913 | 0.7693 |
| sklearn_digits_evenodd | 128 | row_column_norm_proxy | 0.7073 | 0.8386 | 0.6261 | 0.9676 | 0.6284 |
| sklearn_digits_evenodd | 128 | row_only_norm_proxy | 0.7073 | 0.8386 | 0.8164 | 0.7594 | 0.809 |

## Matrix Geometry

| task | width | param | rows | cols | grad fro | row p10 | row p50 | row p90 | col p10 | col p50 | col p90 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sklearn_digits10 | 32 | input_to_hidden | 32 | 64 | 0.05317 | 0.003758 | 0.007647 | 0.01283 | 0 | 0.005426 | 0.01048 |
| sklearn_digits10 | 32 | hidden_to_hidden | 32 | 32 | 0.03899 | 0.003636 | 0.006003 | 0.009871 | 0.003176 | 0.00497 | 0.01074 |
| sklearn_digits10 | 32 | hidden_to_output | 10 | 32 | 0.04632 | 0.009903 | 0.01244 | 0.01878 | 0.004166 | 0.006945 | 0.01111 |
| sklearn_digits10 | 128 | input_to_hidden | 128 | 64 | 0.05481 | 0.001942 | 0.004023 | 0.007228 | 0 | 0.005864 | 0.01059 |
| sklearn_digits10 | 128 | hidden_to_hidden | 128 | 128 | 0.07353 | 0.003842 | 0.005909 | 0.008785 | 0.003209 | 0.00496 | 0.009696 |
| sklearn_digits10 | 128 | hidden_to_output | 10 | 128 | 0.0772 | 0.01558 | 0.02225 | 0.02999 | 0.003762 | 0.005836 | 0.00949 |
| sklearn_digits_evenodd | 32 | input_to_hidden | 32 | 64 | 0.03949 | 0.001155 | 0.004201 | 0.01101 | 2.829e-06 | 0.002745 | 0.008092 |
| sklearn_digits_evenodd | 32 | hidden_to_hidden | 32 | 32 | 0.02952 | 0.0006625 | 0.003609 | 0.008577 | 0.0007445 | 0.002623 | 0.00823 |
| sklearn_digits_evenodd | 32 | hidden_to_output | 2 | 32 | 0.03162 | 0.02236 | 0.02236 | 0.02236 | 0.000787 | 0.003573 | 0.008967 |
| sklearn_digits_evenodd | 128 | input_to_hidden | 128 | 64 | 0.04769 | 0.0006484 | 0.002726 | 0.006614 | 0 | 0.003278 | 0.009781 |
| sklearn_digits_evenodd | 128 | hidden_to_hidden | 128 | 128 | 0.05827 | 0.0007345 | 0.003508 | 0.008088 | 0.0007109 | 0.003223 | 0.007974 |
| sklearn_digits_evenodd | 128 | hidden_to_output | 2 | 128 | 0.06264 | 0.04429 | 0.04429 | 0.04429 | 0.0007592 | 0.00369 | 0.00908 |

## Width Transfer Rules

| task | param | base | target | scalar | row | column | row+col | sqrt |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sklearn_digits10 | hidden_to_hidden | 32 | 128 | 0.5302 | 1.016 | 1.002 | 1.009 | 0.5 |
| sklearn_digits10 | hidden_to_output | 32 | 128 | 0.6 | 0.5594 | 1.19 | 0.8159 | 0.5 |
| sklearn_digits10 | input_to_hidden | 32 | 128 | 0.97 | 1.901 | 0.9254 | 1.326 | 0.5 |
| sklearn_digits_evenodd | hidden_to_hidden | 32 | 128 | 0.5066 | 1.029 | 0.8139 | 0.915 | 0.5 |
| sklearn_digits_evenodd | hidden_to_output | 32 | 128 | 0.5048 | 0.5048 | 0.9683 | 0.6991 | 0.5 |
| sklearn_digits_evenodd | input_to_hidden | 32 | 128 | 0.828 | 1.541 | 0.8373 | 1.136 | 0.5 |

## Full-Model Controls

| task | width | seed | batch | loss | row scalar | col scalar | row+col scalar | trust scalar | max delta |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sklearn_digits10 | 32 | 0 | 0 | 2.324 | 0.903 | 0.8529 | 0.7891 | 0.9693 | 0 |
| sklearn_digits10 | 32 | 0 | 1 | 2.289 | 0.9295 | 0.8943 | 0.8367 | 0.9693 | 0 |
| sklearn_digits10 | 32 | 0 | 2 | 2.328 | 0.924 | 0.8759 | 0.8192 | 0.9693 | 0 |
| sklearn_digits10 | 32 | 0 | 3 | 2.305 | 0.9436 | 0.8938 | 0.8492 | 0.9693 | 0 |
| sklearn_digits10 | 32 | 1 | 0 | 2.303 | 0.9342 | 0.9064 | 0.8596 | 0.9727 | 0 |
| sklearn_digits10 | 32 | 1 | 1 | 2.311 | 0.9069 | 0.8892 | 0.8227 | 0.9727 | 0 |
| sklearn_digits10 | 32 | 1 | 2 | 2.302 | 0.9228 | 0.8959 | 0.8417 | 0.9727 | 0 |
| sklearn_digits10 | 32 | 1 | 3 | 2.307 | 0.9145 | 0.8887 | 0.8231 | 0.9727 | 0 |
| sklearn_digits10 | 128 | 0 | 0 | 2.303 | 0.9341 | 0.9041 | 0.8569 | 0.9133 | 0 |
| sklearn_digits10 | 128 | 0 | 1 | 2.299 | 0.9364 | 0.8972 | 0.8519 | 0.9133 | 0 |
| sklearn_digits10 | 128 | 0 | 2 | 2.3 | 0.933 | 0.8974 | 0.8513 | 0.9133 | 0 |
| sklearn_digits10 | 128 | 0 | 3 | 2.302 | 0.9387 | 0.9051 | 0.8599 | 0.9133 | 0 |

## Normalized Row Paths

- Per-minibatch normalized rows: `/workspace/research/cycle-rowcol-matrix-normalization/artifacts/C69_rowcol_matrix_normalization_20260501T120000Z_diagnostic/normalized_diagnostic_rows.csv`
- Aggregate normalized rows: `/workspace/research/cycle-rowcol-matrix-normalization/artifacts/C69_rowcol_matrix_normalization_20260501T120000Z_diagnostic/normalized_diagnostic_aggregate.csv`
- Seed/batch sidecar: `/workspace/research/cycle-rowcol-matrix-normalization/artifacts/C69_rowcol_matrix_normalization_20260501T120000Z_diagnostic/seed_batch_sidecar.csv`
- Pairwise update cosines: `/workspace/research/cycle-rowcol-matrix-normalization/artifacts/C69_rowcol_matrix_normalization_20260501T120000Z_diagnostic/pairwise_update_cosines.csv`
- Width-transfer rules: `/workspace/research/cycle-rowcol-matrix-normalization/artifacts/C69_rowcol_matrix_normalization_20260501T120000Z_diagnostic/width_transfer_rules.csv`

## Artifacts

- `normalized_diagnostic_rows`: `/workspace/research/cycle-rowcol-matrix-normalization/artifacts/C69_rowcol_matrix_normalization_20260501T120000Z_diagnostic/normalized_diagnostic_rows.csv`
- `normalized_diagnostic_aggregate`: `/workspace/research/cycle-rowcol-matrix-normalization/artifacts/C69_rowcol_matrix_normalization_20260501T120000Z_diagnostic/normalized_diagnostic_aggregate.csv`
- `matrix_geometry_aggregate`: `/workspace/research/cycle-rowcol-matrix-normalization/artifacts/C69_rowcol_matrix_normalization_20260501T120000Z_diagnostic/matrix_geometry_aggregate.csv`
- `pairwise_update_cosines`: `/workspace/research/cycle-rowcol-matrix-normalization/artifacts/C69_rowcol_matrix_normalization_20260501T120000Z_diagnostic/pairwise_update_cosines.csv`
- `pairwise_update_cosines_aggregate`: `/workspace/research/cycle-rowcol-matrix-normalization/artifacts/C69_rowcol_matrix_normalization_20260501T120000Z_diagnostic/pairwise_update_cosines_aggregate.csv`
- `seed_batch_sidecar`: `/workspace/research/cycle-rowcol-matrix-normalization/artifacts/C69_rowcol_matrix_normalization_20260501T120000Z_diagnostic/seed_batch_sidecar.csv`
- `cell_aggregate`: `/workspace/research/cycle-rowcol-matrix-normalization/artifacts/C69_rowcol_matrix_normalization_20260501T120000Z_diagnostic/cell_aggregate.csv`
- `width_transfer_rules`: `/workspace/research/cycle-rowcol-matrix-normalization/artifacts/C69_rowcol_matrix_normalization_20260501T120000Z_diagnostic/width_transfer_rules.csv`
- `summary`: `/workspace/research/cycle-rowcol-matrix-normalization/artifacts/C69_rowcol_matrix_normalization_20260501T120000Z_diagnostic/summary.json`
- `events`: `/workspace/research/cycle-rowcol-matrix-normalization/artifacts/C69_rowcol_matrix_normalization_20260501T120000Z_diagnostic/events.jsonl`
- `report`: `/workspace/reports/C69_rowcol_matrix_normalization.md`

## Changed Files

- `/workspace/research/cycle-rowcol-matrix-normalization/rowcol_matrix_normalization_diagnostic.py`
- `/workspace/reports/C69_rowcol_matrix_normalization.md`

## Recommendation

Propose, but do not admit here, a CPU-only no-momentum training smoke using the same digits MLP widths and only the row/column-normalized candidate against scalar-normalized and AdamW controls. The smoke should stay sub-minute, use at least two seeds, and preserve the C23/C42 normalized rows.

## Limitations

- Single small sklearn digits source; this is geometry evidence, not optimizer-quality evidence.
- AdamW control is a first-step gradient-only proxy with no moment history and no decoupled weight decay term.
- Trust-ratio is direction-identical to scalar normalization within each matrix; only the full-model layerwise vector can differ.
- The >25% task-specific width-transfer threshold is a diagnostic heuristic, not a literature-validated rule.
- No GPU, no long training, no convergence, and no distributed behavior were tested.
## Accepted CPU Training Smoke Addendum

Decision: **archive_rowcol_smoke**.
Run ID: `C69_rowcol_matrix_normalization_20260501T121500Z_smoke`. Runtime: `6.17` seconds on CPU.
Selected candidate: `row_column_norm_proxy`. Reason: The no-training diagnostic showed row+column had the lowest row/column-candidate cosine to scalar or AdamW controls in each compact cell.
This smoke used training updates, but the row/column, scalar, gradient-centralization, and trust-ratio methods used no momentum. AdamW and C-AdamW were included as tuned controls with matched LR/WD budget.

### Commands

```bash
uv run python -m py_compile /workspace/research/cycle-rowcol-matrix-normalization/rowcol_matrix_normalization_smoke.py
uv run python /workspace/research/cycle-rowcol-matrix-normalization/rowcol_matrix_normalization_smoke.py --run-id C69_rowcol_matrix_normalization_20260501T121500Z_smoke --output-dir /workspace/research/cycle-rowcol-matrix-normalization/artifacts/C69_rowcol_matrix_normalization_20260501T121500Z_smoke --report-path /workspace/reports/C69_rowcol_matrix_normalization.md
uv run python /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py --normalized-csv /workspace/research/cycle-rowcol-matrix-normalization/artifacts/C69_rowcol_matrix_normalization_20260501T121500Z_smoke/normalized_smoke_aggregate.csv --seed-csv /workspace/research/cycle-rowcol-matrix-normalization/artifacts/C69_rowcol_matrix_normalization_20260501T121500Z_smoke/seed_sidecar.csv --source C69 --out-dir /workspace/research/cycle-rowcol-matrix-normalization/artifacts/C69_rowcol_matrix_normalization_20260501T121500Z_smoke/methodology_gate
```

### Smoke Gate

- Rule: continue only if row+column beats scalar-normalized and tuned AdamW with no final accuracy harm and is not C-AdamW metric-dominated on at least 2/3 compact cells
- Passed cells: `0/3`; required: `2`.

| cell | rowcol loss | scalar loss | AdamW loss | C-AdamW loss | rowcol acc | AdamW acc | rowcol AUC | pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sklearn_digits10_w32 | 2.29 | 2.288 | 1.116 | 0.8631 | 0.1348 | 0.6309 | 2.299 | False |
| sklearn_digits10_w128 | 2.288 | 2.288 | 0.8436 | 0.6804 | 0.08887 | 0.7773 | 2.296 | False |
| sklearn_digits_evenodd_w128 | 0.6787 | 0.6686 | 0.341 | 0.3859 | 0.4795 | 0.8564 | 0.6827 | False |

### Winner Configs

| task | width | method | config | loss | acc | AUC | state | transient |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sklearn_digits10 | 32 | adamw | adamw_lr0.03_wd0 | 1.116 | 0.6309 | 1.745 | 27728 | 55456 |
| sklearn_digits10 | 32 | cautious_adamw | cautious_adamw_lr0.03_wd0 | 0.8631 | 0.7734 | 1.707 | 27728 | 86650 |
| sklearn_digits10 | 32 | gradient_centralization_control | gradient_centralization_control_lr0.03_wd0 | 2.288 | 0.1504 | 2.298 | 0 | 14160 |
| sklearn_digits10 | 32 | row_column_norm_proxy | row_column_norm_proxy_lr0.03_wd0 | 2.29 | 0.1348 | 2.299 | 0 | 14672 |
| sklearn_digits10 | 32 | scalar_norm_control | scalar_norm_control_lr0.03_wd0 | 2.288 | 0.1357 | 2.299 | 0 | 13864 |
| sklearn_digits10 | 32 | trust_ratio_layerwise_control | trust_ratio_layerwise_control_lr0.03_wd0 | 2.229 | 0.2285 | 2.275 | 0 | 13864 |
| sklearn_digits10 | 128 | adamw | adamw_lr0.01_wd0 | 0.8436 | 0.7773 | 1.759 | 208976 | 417952 |
| sklearn_digits10 | 128 | cautious_adamw | cautious_adamw_lr0.01_wd0 | 0.6804 | 0.8057 | 1.64 | 208976 | 653050 |
| sklearn_digits10 | 128 | gradient_centralization_control | gradient_centralization_control_lr0.03_wd0 | 2.287 | 0.08301 | 2.296 | 0 | 105552 |
| sklearn_digits10 | 128 | row_column_norm_proxy | row_column_norm_proxy_lr0.03_wd0 | 2.288 | 0.08887 | 2.296 | 0 | 106832 |
| sklearn_digits10 | 128 | scalar_norm_control | scalar_norm_control_lr0.03_wd0 | 2.288 | 0.08301 | 2.297 | 0 | 104488 |
| sklearn_digits10 | 128 | trust_ratio_layerwise_control | trust_ratio_layerwise_control_lr0.03_wd0 | 2.142 | 0.25 | 2.241 | 0 | 104488 |
| sklearn_digits_evenodd | 128 | adamw | adamw_lr0.01_wd0.01 | 0.341 | 0.8564 | 0.5137 | 200720 | 401440 |
| sklearn_digits_evenodd | 128 | cautious_adamw | cautious_adamw_lr0.01_wd0 | 0.3859 | 0.8662 | 0.4996 | 200720 | 627250 |
| sklearn_digits_evenodd | 128 | gradient_centralization_control | gradient_centralization_control_lr0.03_wd0 | 0.6679 | 0.5059 | 0.6778 | 0 | 101392 |
| sklearn_digits_evenodd | 128 | row_column_norm_proxy | row_column_norm_proxy_lr0.03_wd0 | 0.6787 | 0.4795 | 0.6827 | 0 | 102672 |
| sklearn_digits_evenodd | 128 | scalar_norm_control | scalar_norm_control_lr0.03_wd0 | 0.6686 | 0.4961 | 0.6781 | 0 | 100360 |
| sklearn_digits_evenodd | 128 | trust_ratio_layerwise_control | trust_ratio_layerwise_control_lr0.03_wd0 | 0.5116 | 0.7568 | 0.6065 | 0 | 100360 |

### Seed Signs For Row+Column Candidate

| task | width | ref | loss signs | acc signs | AUC signs |
| --- | --- | --- | --- | --- | --- |
| sklearn_digits10 | 32 | adamw | ++ | -- | ++ |
| sklearn_digits10 | 32 | scalar_norm_control | ++ | -+ | ++ |
| sklearn_digits10 | 32 | cautious_adamw | ++ | -- | ++ |
| sklearn_digits10 | 128 | adamw | ++ | -- | ++ |
| sklearn_digits10 | 128 | scalar_norm_control | +- | 0+ | -- |
| sklearn_digits10 | 128 | cautious_adamw | ++ | -- | ++ |
| sklearn_digits_evenodd | 128 | adamw | ++ | -- | ++ |
| sklearn_digits_evenodd | 128 | scalar_norm_control | ++ | 0- | ++ |
| sklearn_digits_evenodd | 128 | cautious_adamw | ++ | -- | ++ |

### Methodology Gate

- Output: `/workspace/research/cycle-rowcol-matrix-normalization/artifacts/C69_rowcol_matrix_normalization_20260501T121500Z_smoke/methodology_gate`
- Return code: `0`

### Smoke Artifacts

- `raw_seed_results`: `/workspace/research/cycle-rowcol-matrix-normalization/artifacts/C69_rowcol_matrix_normalization_20260501T121500Z_smoke/raw_seed_results.csv`
- `eval_curves`: `/workspace/research/cycle-rowcol-matrix-normalization/artifacts/C69_rowcol_matrix_normalization_20260501T121500Z_smoke/eval_curves.csv`
- `all_config_aggregate`: `/workspace/research/cycle-rowcol-matrix-normalization/artifacts/C69_rowcol_matrix_normalization_20260501T121500Z_smoke/all_config_aggregate.csv`
- `normalized_smoke_aggregate`: `/workspace/research/cycle-rowcol-matrix-normalization/artifacts/C69_rowcol_matrix_normalization_20260501T121500Z_smoke/normalized_smoke_aggregate.csv`
- `seed_sidecar`: `/workspace/research/cycle-rowcol-matrix-normalization/artifacts/C69_rowcol_matrix_normalization_20260501T121500Z_smoke/seed_sidecar.csv`
- `smoke_gate`: `/workspace/research/cycle-rowcol-matrix-normalization/artifacts/C69_rowcol_matrix_normalization_20260501T121500Z_smoke/smoke_gate.csv`
- `summary`: `/workspace/research/cycle-rowcol-matrix-normalization/artifacts/C69_rowcol_matrix_normalization_20260501T121500Z_smoke/summary_smoke.json`
- `events`: `/workspace/research/cycle-rowcol-matrix-normalization/artifacts/C69_rowcol_matrix_normalization_20260501T121500Z_smoke/events_smoke.jsonl`
- `methodology_gate`: `/workspace/research/cycle-rowcol-matrix-normalization/artifacts/C69_rowcol_matrix_normalization_20260501T121500Z_smoke/methodology_gate`
- `report`: `/workspace/reports/C69_rowcol_matrix_normalization.md`

### Smoke Recommendation

Archive the row/column-normalized training direction for now. It did not satisfy the accepted smoke gate against scalar-normalized, tuned AdamW, and C-AdamW controls.

### Smoke Limitations

- Compact sklearn digits cells only; no image CNN, transformer, GPU, or long-run convergence evidence.
- The row/column candidate is a local proxy using per-matrix row+column norm equalization and scalar bias updates.
- LR/WD budget is matched across methods, but the grid is intentionally small to keep the accepted smoke sub-minute.
- C-AdamW dominance is evaluated by metrics, not by persistent bytes; row/column has lower persistent state.
