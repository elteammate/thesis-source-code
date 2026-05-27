# C72 Dominance-First Kill-Sheet Harness

## Summary

Decision: **promote_support_tooling**.

The C72 harness generated reusable per-candidate kill sheets from C65 and C71 normalized artifacts without per-cycle special cases. It passed the support-tooling gate because the emitted rows recover the known blockers:

- C65 periodic SAM: same/lower-byte dominance, early-AUC harm, equal-compute accounting failure, and mixed seed signs.
- C71 C-AdamW boundary grid: digits cells stopped for final loss+accuracy AND failure and early-AUC harm; the MNIST CNN near-positive is stopped by mixed seed signs, matching the C71 conclusion that C-AdamW was not a stable unconditional winner.

No GPU, training, queue, portfolio, team-lead-private, or git operation was used.

## Command

```bash
uv run python -m py_compile /workspace/research/cycle-dominance-first-killsheet/dominance_first_killsheet.py

uv run python /workspace/research/cycle-dominance-first-killsheet/dominance_first_killsheet.py --source C71=/workspace/research/cycle-cadamw-boundary-grid/artifacts/C71_cadamw_boundary_grid_20260501T091500Z_pilot/normalized_methodology.csv:/workspace/research/cycle-cadamw-boundary-grid/artifacts/C71_cadamw_boundary_grid_20260501T091500Z_pilot/seed_pairs.csv --source C65=/workspace/research/cycle-periodic-sam-equal-compute/artifacts/C65_periodic_sam_equal_compute_20260501T055220Z_cpu_digits_smoke/normalized_methodology.csv:/workspace/research/cycle-periodic-sam-equal-compute/artifacts/C65_periodic_sam_equal_compute_20260501T055220Z_cpu_digits_smoke/seed_pairs.csv --out-dir /workspace/research/cycle-dominance-first-killsheet/artifacts/C72_dominance_first_killsheet_20260501T101500Z
```

## Inputs

| source | normalized rows | candidate rows | seed rows | unsupported core fields |
|---|---:|---:|---:|---|
| C71 | 6 | 3 | 12 | none |
| C65 | 6 | 5 | 16 | none |

Input paths:

- C71 normalized: `/workspace/research/cycle-cadamw-boundary-grid/artifacts/C71_cadamw_boundary_grid_20260501T091500Z_pilot/normalized_methodology.csv`
- C71 seed sidecar: `/workspace/research/cycle-cadamw-boundary-grid/artifacts/C71_cadamw_boundary_grid_20260501T091500Z_pilot/seed_pairs.csv`
- C65 normalized: `/workspace/research/cycle-periodic-sam-equal-compute/artifacts/C65_periodic_sam_equal_compute_20260501T055220Z_cpu_digits_smoke/normalized_methodology.csv`
- C65 seed sidecar: `/workspace/research/cycle-periodic-sam-equal-compute/artifacts/C65_periodic_sam_equal_compute_20260501T055220Z_cpu_digits_smoke/seed_pairs.csv`

Optional fields not present in both sources are reported as `not_available` per row, not treated as schema blockers. Examples: C71 lacks normalized `backward_multiplier` / `wall_ratio`; both C65 and C71 lack clean/stress regression fields because neither artifact is a paired clean/stress probe.

## Generated Artifacts

- Kill-sheet CSV: `/workspace/research/cycle-dominance-first-killsheet/artifacts/C72_dominance_first_killsheet_20260501T101500Z/kill_sheet.csv`
- Kill-sheet Markdown: `/workspace/research/cycle-dominance-first-killsheet/artifacts/C72_dominance_first_killsheet_20260501T101500Z/kill_sheet.md`
- Summary JSON: `/workspace/research/cycle-dominance-first-killsheet/artifacts/C72_dominance_first_killsheet_20260501T101500Z/summary.json`
- Script: `/workspace/research/cycle-dominance-first-killsheet/dominance_first_killsheet.py`

Summary JSON reports `decision=promote_support_tooling`, `row_count=8`, with zero unsupported core fields for both required sources.

## Kill-Sheet Findings

| source | candidate | primary stop reason |
|---|---|---|
| C71 | `cautious_adamw` on `mnist_b64_tiny_cnn` | Mixed seed signs despite final-loss/early near-positive. |
| C71 | `cautious_adamw` on `sklearn_digits_b256_tiny_mlp` | Final loss+accuracy AND failure and early-AUC harm. |
| C71 | `cautious_adamw` on `sklearn_digits_b64_tiny_mlp` | Final loss+accuracy AND failure, early-AUC harm, mixed seed signs. |
| C65 | `sam_adamw_every_step` | Same/lower-byte dominance, early-AUC harm, equal-compute accounting failure. |
| C65 | `periodic_sam_adamw` | Same/lower-byte dominance, early-AUC harm, equal-compute accounting failure, mixed seed signs. |
| C65 | `equal_backward_adamw` / `equal_wall_adamw` controls | Early-AUC harm and same/lower-byte dominance flags remain visible. |

This is artifact logic rather than prose classification: the script uses normalized metric columns, candidate/ref fields, state bytes, optional compute fields, and seed sidecar deltas.

## Compatibility Notes

Future C69/C70-style outputs should include these fields for best kill-sheet coverage:

- Required: `source`, `task`, `optimizer`, `method_identity`, `final_loss`, `final_acc`, `early_loss_auc`, `ref_*` metrics, `loss_ok`, `acc_ok`, `early_ok`, `state_bytes_persistent`, `state_bytes_transient_upper`.
- Strongly recommended: `config_id`, `dominated_by`, `not_dominated`, `is_proxy`, `proxy_target`, `gate_pass`.
- For compute-heavy wrappers: `backward_multiplier`, `total_backward_calls`, `wall_ratio`.
- For clean/stress probes: `condition`, `clean_regression_pct`, `stress_win_pct`.
- Seed sidecar: `task`, `seed`, candidate identifier (`candidate_config_id` or `optimizer`), `final_loss_delta`, `final_acc_delta_pp`, `early_auc_delta_frac`, and AdamW/tuned-AdamW reference labels where applicable.

## Limitations

- The harness does not infer experiment intent beyond normalized fields. If a future artifact omits `dominated_by`, the script computes strict same/lower-byte dominance from final loss, accuracy, early AUC, and persistent bytes only.
- C65 seed sidecar only provides periodic SAM paired seed rows; other C65 candidates report seed signs as `not_available`.
- Stable method identity is a generic artifact check, not a statistical test.

## Changed Files

- `/workspace/research/cycle-dominance-first-killsheet/dominance_first_killsheet.py`
- `/workspace/reports/C72_dominance_first_killsheet.md`
- Generated artifacts under `/workspace/research/cycle-dominance-first-killsheet/artifacts/C72_dominance_first_killsheet_20260501T101500Z/`
