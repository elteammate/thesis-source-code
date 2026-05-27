# C29 Oja/Covariance Regime Taxonomy

## Summary
Run `C29_oja_covariance_regime_taxonomy_20260501T000000Z` tested whether short Oja/covariance logging adds held-out classification value for identifying task/seed regimes where memory-efficient or one-state optimizers are risky. Primary gate result: **stop_non_actionable_logging**.
On the primary leave-one-seed protocol, best control ROC-AUC was `0.7081` and best Oja/covariance ROC-AUC was `0.6708`; best control macro-F1 was `0.6591` and best Oja/covariance macro-F1 was `0.6306`. Gains were ROC-AUC `-0.0373` and macro-F1 `-0.0284`.

## Method
- Cells: `30` task/seed cells over tasks `sklearn_digits,mnist,fashion_mnist` and seeds `0,1,2,3,4,5,6,7,8,9`.
- Label: `risk_label=1` when no non-AdamW memory-efficient or one-state candidate in C18b matched tuned AdamW within 3% final loss and no more than 0.5 percentage point lower final accuracy on the same task/seed.
- Short traces: CPU `TinyMLP`, `24` gradient batches, batch `128`, rank `8`, scaled Oja lr `0.5`; raw gradient vectors were not saved.
- Primary held-out protocol: leave-one-seed. Secondary audits: leave-one-cell and leave-one-task.

## Commands
```bash
uv run --with torch --with scikit-learn --with numpy --with pandas --with datasets --with pillow python /workspace/research/cycle-oja-covariance-regime-taxonomy/oja_covariance_regime_taxonomy.py --run-id C29_oja_covariance_regime_taxonomy_20260501T000000Z --tasks sklearn_digits,mnist,fashion_mnist --seeds 0,1,2,3,4,5,6,7,8,9 --stat-steps 24 --batch-size 128 --rank 8 --oja-lr 0.5 --torch-threads 2 --output-dir /workspace/research/cycle-oja-covariance-regime-taxonomy/artifacts --report-path /workspace/reports/C29_oja_covariance_regime_taxonomy.md
```

## Artifacts
- `events_jsonl`: `/workspace/research/cycle-oja-covariance-regime-taxonomy/artifacts/C29_oja_covariance_regime_taxonomy_20260501T000000Z/events.jsonl` (11566 bytes)
- `trace_features_csv`: `/workspace/research/cycle-oja-covariance-regime-taxonomy/artifacts/C29_oja_covariance_regime_taxonomy_20260501T000000Z/trace_features.csv` (22610 bytes)
- `classification_dataset_csv`: `/workspace/research/cycle-oja-covariance-regime-taxonomy/artifacts/C29_oja_covariance_regime_taxonomy_20260501T000000Z/classification_dataset.csv` (34470 bytes)
- `feature_set_metrics_csv`: `/workspace/research/cycle-oja-covariance-regime-taxonomy/artifacts/C29_oja_covariance_regime_taxonomy_20260501T000000Z/feature_set_metrics.csv` (9615 bytes)
- `heldout_predictions_csv`: `/workspace/research/cycle-oja-covariance-regime-taxonomy/artifacts/C29_oja_covariance_regime_taxonomy_20260501T000000Z/heldout_predictions.csv` (45857 bytes)
- `summary_json`: `/workspace/research/cycle-oja-covariance-regime-taxonomy/artifacts/C29_oja_covariance_regime_taxonomy_20260501T000000Z/summary.json` (3235 bytes)

## Data Sources
| source | role | present | bytes | path |
| --- | --- | ---: | ---: | --- |
| C15 cells | cheap-feature baseline definition and overlapping seed 0-2 auxiliary labels | True | 5330 | `/workspace/research/cycle-first-moment-utility-diagnostic/artifacts/C15_first_moment_utility_diagnostic_20260501T000600Z/C15_first_moment_utility_diagnostic_20260501T000600Z_cells.csv` |
| C18b seed labels | primary task/seed risk labels and AdamW early-loss controls | True | 170523 | `/workspace/research/cycle-memory-efficient-state-pareto/artifacts/C18b_pareto_confirmation_20260501T000000Z/C18b_pareto_confirmation_20260501T000000Z_seed.csv` |
| C24 noise estimates | read-only auxiliary overlap columns for seeds 0-1 | True | 1934 | `/workspace/research/cycle-gradient-noise-schedule-probe/C24_gradient_noise_20260501T_online_exact_budget/noise_estimates.csv` |
| C27 trace summaries | read-only auxiliary overlap columns for seeds 0-1 and prior negative stress result | True | 1465 | `/workspace/research/cycle-replayable-optimizer-stress/artifacts/C27_replayable_optimizer_stress_20260501T000000Z/trace_summaries.csv` |
| C2 calibration metrics | context-only prior Oja diagnostic failure; not relabelled into C29 cells | True | 2700408 | `/workspace/research/cycle-oja-optimizer-probes/C2_broader_trace_calibration_sweep_20260501T023408Z_metrics.json` |
| C12 summary | context-only v-only AdamW audit; C18b supersedes for seed-level labels | True | 3754 | `/workspace/research/cycle-vonly-adamw-audit/artifacts/C12_vonly_adamw_audit_20260501T033500Z/C12_vonly_adamw_audit_20260501T033500Z_summary.json` |
| C19 report | context-only sign/Lion audit; C18b supersedes for seed-level labels | True | 13274 | `/workspace/reports/C19_sign_lion_one_state_audit.md` |

## Label Counts
- Safe/non-risk cells: `23`
- Risk cells: `7`

## Primary Metrics
| feature set | macro-F1 | ROC-AUC |
| --- | ---: | ---: |
| c15_cheap_recreated | 0.6591 | 0.7081 |
| cheap_plus_early | 0.5764 | 0.5714 |
| early_loss_control | 0.4750 | 0.4410 |
| oja_cov_only | 0.4976 | 0.4596 |
| oja_cov_plus_cheap | 0.6306 | 0.6708 |
| oja_cov_plus_cheap_early | 0.5238 | 0.5714 |
| task_identity | 0.5238 | 0.5217 |

## Gate
- Rule: promote only if an Oja/covariance feature set improves held-out macro-F1 or ROC-AUC by >=0.10 over C15 cheap, task identity, and early-loss controls.
- Promote: `False`.
- Recommendation: **stop_non_actionable_logging**.

## Runtime
- Device: `cpu`; torch threads `2`.
- Wall time: `9.68` sec.
- Peak RSS: `923.9` MB.
- CUDA/GPU memory: not used.

## Negative And Null Findings
- Oja/covariance logging did not clear the required >=0.10 held-out improvement over the C15-style cheap-feature, task-identity, and early-loss controls.
- Historical C2 Oja diagnostic artifacts remain negative for optimizer/control use; this run tested logging-only classification.

## Limitations
- Small MLPs and short CPU traces only; no convolutional, transformer, GPU, or full convergence validation.
- Labels inherit C18b's compact optimizer grids and thresholds; a broader tuning sweep could relabel some cells.
- Task/seed count is small, so ROC-AUC and macro-F1 have high variance.
- Oja features use a scaled streaming subspace logger and exact Gram/SVD summaries; they are not optimizer interventions.

## Recommendation
Stop as non-actionable logging for now; retain C29 artifacts as a reproducible negative screen.
