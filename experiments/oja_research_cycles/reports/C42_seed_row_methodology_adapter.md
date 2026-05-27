# C42 Seed-Row Methodology Adapter

## Summary

C42 extends the C28/C31 methodology gate so normalized optimizer-probe audits can ingest paired seed rows through `--seed-csv` / `--seed-sidecar` and emit final-loss and early-AUC seed-sign consistency checks. The gate promotes as support tooling: the final runs preserve `--example-historical` and `--example-expanded`, ingest C32/C35/C38 normalized sidecars, add a C39 adapter for its `gate.csv` + `seed_pairs.csv` format, and reproduce the requested historical seed findings.

## Changed Files

- `/workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py`
- `/workspace/reports/C42_seed_row_methodology_adapter.md`

Generated validation artifacts:

- `/workspace/research/cycle-methodology-gate-cli/outputs/C42_final_backward_compat_historical/`
- `/workspace/research/cycle-methodology-gate-cli/outputs/C42_final_backward_compat_expanded/`
- `/workspace/research/cycle-methodology-gate-cli/outputs/C42_final_C32_seed_sidecar/`
- `/workspace/research/cycle-methodology-gate-cli/outputs/C42_final_C35_seed_sidecar_all_controls/`
- `/workspace/research/cycle-methodology-gate-cli/outputs/C42_final_C35_promoted_seed_sidecar/`
- `/workspace/research/cycle-methodology-gate-cli/outputs/C42_final_C38_seed_sidecar/`
- `/workspace/research/cycle-methodology-gate-cli/outputs/C42_final_C39_seed_adapter/`

## Implementation

- Added normalized CSV seed-sidecar ingestion via `--seed-csv` and alias `--seed-sidecar`.
- Added paired-delta seed sidecar support for columns such as `final_loss_delta`, `final_acc_delta_pp`, and `early_auc_delta_frac`, including compact `seed=signs` rows.
- Kept raw per-seed metric support for older adapters.
- Added an `early-AUC seed sign consistency` risk flag in addition to final-loss seed sign consistency.
- Added `normalized_seed_sidecar_schema.csv` to emitted schema artifacts and updated the checklist/schema JSON to document sidecar seed rows.
- Added a C39 adapter for the fair-LR stress artifact shape, reading C39 `gate.csv` and `seed_pairs.csv`.
- Fixed normalized source-label handling so explicit `--source` overrides apply consistently to aggregate and seed rows; omitted source labels infer a single existing CSV source when available.

## Commands

```bash
uv run python -m py_compile /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py
uv run python /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py --example-historical --out-dir /workspace/research/cycle-methodology-gate-cli/outputs/C42_final_backward_compat_historical
uv run python /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py --example-expanded --out-dir /workspace/research/cycle-methodology-gate-cli/outputs/C42_final_backward_compat_expanded
uv run python /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py --normalized-csv /workspace/research/cycle-cautious-optimizer-controls/artifacts/C32_cautious_optimizer_controls_20260501T043200Z_pilot/normalized_methodology.csv --seed-csv /workspace/research/cycle-cautious-optimizer-controls/artifacts/C32_cautious_optimizer_controls_20260501T043200Z_pilot/seed_pairs.csv --source C32 --out-dir /workspace/research/cycle-methodology-gate-cli/outputs/C42_final_C32_seed_sidecar
uv run python /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py --normalized-csv /workspace/research/cycle-cautious-adamw-confirmation/artifacts/C35_cautious_adamw_confirmation_20260501T043600Z_pilot/normalized_all_controls.csv --seed-csv /workspace/research/cycle-cautious-adamw-confirmation/artifacts/C35_cautious_adamw_confirmation_20260501T043600Z_pilot/seed_pairs.csv --source C35 --out-dir /workspace/research/cycle-methodology-gate-cli/outputs/C42_final_C35_seed_sidecar_all_controls
uv run python /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py --normalized-csv /workspace/research/cycle-cautious-adamw-confirmation/artifacts/C35_cautious_adamw_confirmation_20260501T043600Z_pilot/normalized_methodology.csv --seed-sidecar /workspace/research/cycle-cautious-adamw-confirmation/artifacts/C35_cautious_adamw_confirmation_20260501T043600Z_pilot/seed_pairs.csv --out-dir /workspace/research/cycle-methodology-gate-cli/outputs/C42_final_C35_promoted_seed_sidecar
uv run python /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py --normalized-csv /workspace/research/cycle-cautious-adamw-architecture-extension/artifacts/C38_cautious_adamw_architecture_extension_20260501T044200Z_pilot/normalized_methodology.csv --seed-csv /workspace/research/cycle-cautious-adamw-architecture-extension/artifacts/C38_cautious_adamw_architecture_extension_20260501T044200Z_pilot/seed_pairs.csv --source C38 --out-dir /workspace/research/cycle-methodology-gate-cli/outputs/C42_final_C38_seed_sidecar
uv run python /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py --adapter c39:/workspace/research/cycle-cautious-adamw-fairlr-stress/artifacts/C39_cautious_adamw_fairlr_stress_20260501T045000Z_pilot --out-dir /workspace/research/cycle-methodology-gate-cli/outputs/C42_final_C39_seed_adapter
```

## Results

| Run | Decision | Rows | Seed rows | Key reproduced seed finding |
|---|---:|---:|---:|---|
| C42 final historical | promote_support_tooling | 87 | 882 | Backward-compatible C18/C18b/C19 path still runs and promotes |
| C42 final expanded | promote_support_tooling | 149 | 918 | Backward-compatible C13/C16/C18/C18b/C19/C24/C25/C26/C27 path still runs and promotes |
| C32 sidecar | draft | 6 | 48 | C-AdamW early-AUC signs stable on 3/3 tasks: `---`, `---`, `---`; final loss mixed on Fashion/MNIST: `--+`, `--+` |
| C35 all-controls sidecar | draft | 15 | 72 | C-AdamW early-AUC signs stable on 3/3 tasks: `-----`; sklearn final-loss mixed exception reproduced: `-++-+` |
| C35 promoted sidecar | draft | 4 | 72 | Promoted C-AdamW cells keep stable loss and early-AUC signs on Fashion/MNIST: `-----`, `-----` |
| C38 sidecar | draft | 6 | 72 | C-AdamW stable loss and early-AUC signs on 3/3 tasks: `-----` |
| C39 adapter | draft | 4 | 12 | MNIST AdamW challenger signs stable: loss `-----`, accuracy `+++++`, early AUC `-----`; Fashion final loss remains mixed `+---+` |

The single C32/C35/C38/C39 runs report `draft` because the global CLI promotion rule is still the C28/C31 historical-risk reproduction rule. For C42, the relevant gate is the seed-sidecar functionality plus historical backward compatibility, and that gate passes.

## Limitations

- The seed-sidecar matching is task/optimizer/config based. It handles current C32/C35/C38/C39 sidecars, but future artifacts with multiple references per optimizer should include explicit `ref_optimizer` and config IDs.
- Sign strings encode direction, not effect magnitude. The numeric per-seed rows remain available in the sidecars for magnitude review.
- C39 support is an adapter for the observed fair-LR stress artifact shape, not a general converter for every future challenger-vs-reference gate file.
- No training or GPU validation was run, by design.

## Recommendation

Promote C42 as support tooling. Future optimizer probes should emit both normalized aggregate rows and `normalized_seed_sidecar_schema.csv`-compatible paired seed rows so seed-sign checks do not collapse to `not_available`.
