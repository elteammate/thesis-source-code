# C76 Function-Proxy Optimizer Selection Diagnostic

## Summary

Decision: **promote_support_tooling**.
A predeclared penalty rule over existing proxy/control fields rejected multiple historically stopped lines while preserving promoted/control-positive lines. No HVP or finite-difference extension was needed.

## Rule

Start at 100 points; reject before training if score <= 70. Penalties: `{"adamw_like": 10, "block_claim": 50, "clean_regression_present": 30, "clip_dependent": 35, "collapse_dependent": 35, "delayed_first_step": 10, "early_auc_harm": 30, "equal_compute_accounting_failed": 25, "extra_compute_without_equal_control": 15, "final_loss_accuracy_and_failed": 30, "floor_dependent": 35, "missing_core_field": 50, "proxy_target_missing": 10, "same_or_lower_byte_dominated": 35, "seed_signs_mixed": 35, "seed_signs_not_available": 5, "sign_like": 35}`.

## Command

```bash
uv run python -m py_compile /workspace/research/cycle-function-proxy-selector/function_proxy_selector.py
uv run python /workspace/research/cycle-function-proxy-selector/function_proxy_selector.py --kill-sheet /workspace/research/cycle-dominance-first-killsheet/artifacts/C72_dominance_first_killsheet_20260501T101500Z/kill_sheet.csv --atlas /workspace/research/cycle-denominator-collapse-atlas/artifacts/C73_denominator_collapse_atlas_20260501T103000Z_diagnostic/aggregate.csv --positive /workspace/research/cycle-cautious-adamw-architecture-extension/artifacts/C38_cautious_adamw_architecture_extension_20260501T044200Z_pilot/normalized_methodology.csv --out-dir /workspace/research/cycle-function-proxy-selector/artifacts/C76_function_proxy_selector_20260501T110000Z
```

## Inputs

- Kill sheet: `/workspace/research/cycle-dominance-first-killsheet/artifacts/C72_dominance_first_killsheet_20260501T101500Z/kill_sheet.csv`
- Denominator atlas: `/workspace/research/cycle-denominator-collapse-atlas/artifacts/C73_denominator_collapse_atlas_20260501T103000Z_diagnostic/aggregate.csv`
- Positive normalized rows: `/workspace/research/cycle-cautious-adamw-architecture-extension/artifacts/C38_cautious_adamw_architecture_extension_20260501T044200Z_pilot/normalized_methodology.csv`

## Results

- Rows scored: 139
- Historical stops rejected: 96
- Control-positive rows preserved: 11
- False accepts: 0
- False rejects: 0

| source | task | method | score | selector | historical | false accept | false reject | features | proximity |
|---|---|---|---:|---|---|---:|---:|---|---|
| C71 | mnist_b64_tiny_cnn | cautious_adamw | 65 | reject_before_training | historical_stop | False | False | seed_signs_mixed | not_used |
| C71 | sklearn_digits_b256_tiny_mlp | cautious_adamw | 40 | reject_before_training | historical_stop | False | False | early_auc_harm;final_loss_accuracy_and_failed | not_used |
| C71 | sklearn_digits_b64_tiny_mlp | cautious_adamw | 5 | reject_before_training | historical_stop | False | False | early_auc_harm;final_loss_accuracy_and_failed;seed_signs_mixed | not_used |
| C65 | sklearn_digits | cautious_adamw_exact_local | 30 | reject_before_training | historical_stop | False | False | early_auc_harm;same_or_lower_byte_dominated;seed_signs_not_available | not_used |
| C65 | sklearn_digits | sam_adamw_every_step | 5 | reject_before_training | historical_stop | False | False | early_auc_harm;equal_compute_accounting_failed;same_or_lower_byte_dominated;seed_signs_not_available | not_used |
| C65 | sklearn_digits | periodic_sam_adamw | 0 | reject_before_training | historical_stop | False | False | early_auc_harm;equal_compute_accounting_failed;same_or_lower_byte_dominated;seed_signs_mixed | not_used |
| C65 | sklearn_digits | equal_backward_adamw | 30 | reject_before_training | historical_stop | False | False | early_auc_harm;same_or_lower_byte_dominated;seed_signs_not_available | not_used |
| C65 | sklearn_digits | equal_wall_adamw | 30 | reject_before_training | historical_stop | False | False | early_auc_harm;same_or_lower_byte_dominated;seed_signs_not_available | not_used |
| C73 | mnist | adabelief_residual | 15 | reject_before_training | historical_stop | False | False | block_claim;floor_dependent | denom_corr=0.9999052484830221;update_cos=0.9965895215670267;sign_like=0.14622498552004495 |
| C73 | mnist | adabelief_residual | 15 | reject_before_training | historical_stop | False | False | block_claim;floor_dependent | denom_corr=0.7801786661148071;update_cos=0.9761287172635397;sign_like=0.14392470816771188 |
| C73 | mnist | adabelief_residual | 15 | reject_before_training | historical_stop | False | False | block_claim;floor_dependent | denom_corr=0.3235247731208801;update_cos=0.8552682201067606;sign_like=0.0739629293481509 |
| C73 | mnist | adabelief_residual | 15 | reject_before_training | historical_stop | False | False | block_claim;floor_dependent | denom_corr=0.016578235973914463;update_cos=0.738425592581431;sign_like=3.502954132272862e-05 |

## Artifacts

- `selector_rows_csv`: `/workspace/research/cycle-function-proxy-selector/artifacts/C76_function_proxy_selector_20260501T110000Z/selector_rows.csv`
- `summary_json`: `/workspace/research/cycle-function-proxy-selector/artifacts/C76_function_proxy_selector_20260501T110000Z/summary.json`
- `report`: `/workspace/reports/C76_function_proxy_selector.md`

## Recommendation

Use this as an admission filter before training optimizer candidates: reject rows that are dominated, early-AUC harmful, final-AND failing, equal-compute failing, seed-unstable, or denominator floor/collapse/sign-like. Preserve rows with clean normalized metrics and no proxy blockers for a real training gate rather than treating the selector as proof of optimizer value.

## Limitations

- The rule is a coarse pre-training filter over existing artifacts, not a learned classifier.
- C72 kill-sheet rows already summarize training artifacts; the selector tests whether those summaries can be mechanized consistently.
- HVP/finite-difference curvature estimates were not run because C73 already provides denominator proximity estimates cheaply.
- Historical labels are local portfolio labels, not general optimizer truth.

## Changed Files

- `/workspace/research/cycle-function-proxy-selector/function_proxy_selector.py`
- `/workspace/reports/C76_function_proxy_selector.md`
- Generated artifacts under the C76 output directory.
