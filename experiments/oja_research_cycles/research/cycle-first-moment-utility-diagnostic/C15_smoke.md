# C15 First-Moment Utility Diagnostic

## Summary
Run ID: `C15_first_moment_utility_diagnostic_smoke_20260501T000500Z`. Recommendation: **stop**. no predeclared statistic or held-out ridge probe cleared the promotion gate without task-identity caveat.
Completed cells: `3`; positive first-moment-useful labels: `0`. Label rule: `first_moment_useful_label = 1 when (vonly_best_loss - adamw_best_loss) / adamw_best_loss >= 0.03`.

## Method
- Tasks: `sklearn_digits, mnist, fashion_mnist`; vision tasks loaded from cached `/data/vision/mnist` and `/data/vision/fashion_mnist` via `datasets.load_from_disk`.
- Seeds: `0`; training steps `2`; early-stat steps `2`; batch `32`; eval every `1`.
- Shared LR grid for both AdamW and v-only AdamW: `0.00100,0.00300,0.01000`.
- Early statistics were collected at the shared initialization before optimizer updates: adjacent gradient cosine, sign persistence, gradient norm CV, batch-noise proxy, AdamW/v-only update cosine, update-to-gradient cosines, and matrix-gradient rank proxies.
- Device: `cpu`; torch threads `2`; wall time `0.89` sec; max RSS `861.1` MB; CUDA max memory `0.0` MB.

## Commands
```bash
uv run --with torch --with scikit-learn --with numpy --with datasets python /workspace/research/cycle-first-moment-utility-diagnostic/first_moment_utility_diagnostic.py --seeds 0 --steps 2 --stat-steps 2 --eval-every 1 --batch-size 32 --digits-train-size 64 --digits-eval-size 32 --image-train-size 64 --image-eval-size 32 --run-id C15_first_moment_utility_diagnostic_smoke_20260501T000500Z --output-dir /workspace/research/cycle-first-moment-utility-diagnostic/artifacts --report-path /workspace/research/cycle-first-moment-utility-diagnostic/C15_smoke.md
```

## Artifacts
- jsonl_log: `/workspace/research/cycle-first-moment-utility-diagnostic/artifacts/C15_first_moment_utility_diagnostic_smoke_20260501T000500Z/C15_first_moment_utility_diagnostic_smoke_20260501T000500Z.jsonl` (18116 bytes)
- stat_csv: `/workspace/research/cycle-first-moment-utility-diagnostic/artifacts/C15_first_moment_utility_diagnostic_smoke_20260501T000500Z/C15_first_moment_utility_diagnostic_smoke_20260501T000500Z_stat.csv` (1417 bytes)
- train_csv: `/workspace/research/cycle-first-moment-utility-diagnostic/artifacts/C15_first_moment_utility_diagnostic_smoke_20260501T000500Z/C15_first_moment_utility_diagnostic_smoke_20260501T000500Z_train.csv` (4091 bytes)
- best_csv: `/workspace/research/cycle-first-moment-utility-diagnostic/artifacts/C15_first_moment_utility_diagnostic_smoke_20260501T000500Z/C15_first_moment_utility_diagnostic_smoke_20260501T000500Z_best.csv` (1553 bytes)
- cell_csv: `/workspace/research/cycle-first-moment-utility-diagnostic/artifacts/C15_first_moment_utility_diagnostic_smoke_20260501T000500Z/C15_first_moment_utility_diagnostic_smoke_20260501T000500Z_cells.csv` (2150 bytes)
- predictor_csv: `/workspace/research/cycle-first-moment-utility-diagnostic/artifacts/C15_first_moment_utility_diagnostic_smoke_20260501T000500Z/C15_first_moment_utility_diagnostic_smoke_20260501T000500Z_predictors.csv` (622 bytes)
- summary_json: `/workspace/research/cycle-first-moment-utility-diagnostic/artifacts/C15_first_moment_utility_diagnostic_smoke_20260501T000500Z/C15_first_moment_utility_diagnostic_smoke_20260501T000500Z_summary.json` (3123 bytes)

## Task/Seed Cells
| task | seed | AdamW lr | AdamW loss | v-only lr | v-only loss | rel gap | useful | grad cos | sign persist | norm CV | noise | upd cos | top energy | state saving |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fashion_mnist | 0 | 0.00300 | 2.1888 | 0.00300 | 2.1899 | 0.0005 | 0 | 0.6235 | 0.7027 | 0.0094 | 0.4817 | 0.9222 | 0.6957 | 0.5000 |
| mnist | 0 | 0.00300 | 2.2808 | 0.00300 | 2.2895 | 0.0038 | 0 | 0.5987 | 0.5982 | 0.1492 | 0.5213 | 0.9045 | 0.6317 | 0.5000 |
| sklearn_digits | 0 | 0.01000 | 2.2163 | 0.01000 | 2.2150 | -0.0006 | 0 | 0.3785 | 0.6283 | 0.0483 | 0.6728 | 0.9133 | 0.5306 | 0.5000 |

## Best Optimizer Rows
| task | seed | optimizer | lr | final loss | final acc | state bytes | update norm | cos-to-grad | nonfinite |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fashion_mnist | 0 | adamw | 0.00300 | 2.1888 | 0.2188 | 946256 | 0.8121 | 0.5361 | 0 |
| fashion_mnist | 0 | vonly_adamw | 0.00300 | 2.1899 | 0.2188 | 473128 | 0.8881 | 0.6307 | 0 |
| mnist | 0 | adamw | 0.00300 | 2.2808 | 0.2500 | 946256 | 0.6510 | 0.4839 | 0 |
| mnist | 0 | vonly_adamw | 0.00300 | 2.2895 | 0.1562 | 473128 | 0.7280 | 0.5520 | 0 |
| sklearn_digits | 0 | adamw | 0.01000 | 2.2163 | 0.2812 | 132176 | 0.9339 | 0.5018 | 0 |
| sklearn_digits | 0 | vonly_adamw | 0.01000 | 2.2150 | 0.2812 | 66088 | 1.0649 | 0.5834 | 0 |

## Predictor Metrics
- Best univariate Spearman: `grad_cosine_adjacent_mean` = `0.5000`; within-task residual Spearman `nan`.
- Best univariate raw ROC-AUC: `grad_cosine_adjacent_mean` = `nan` (absolute orientation diagnostic `nan`).
- Ridge all-stat LOOCV Spearman `-1.0000`, raw ROC-AUC `nan` (absolute `nan`).
- Ridge leave-one-task Spearman `nan`, raw ROC-AUC `nan` (absolute `nan`).
- In-sample task-identity Spearman `1.0000`.

| predictor | Spearman gap | within-task Spearman | ROC-AUC | abs ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| grad_cosine_adjacent_mean | 0.5000 | nan | nan | nan |
| sign_persistence_mean | -0.5000 | nan | nan | nan |
| grad_norm_cv | 0.5000 | nan | nan | nan |
| batch_noise_proxy | -0.5000 | nan | nan | nan |
| mean_grad_norm_ratio | 0.5000 | nan | nan | nan |
| adamw_vonly_update_cosine_mean | -0.5000 | nan | nan | nan |
| adamw_update_cosine_to_grad_mean | 0.5000 | nan | nan | nan |
| vonly_update_cosine_to_grad_mean | 0.5000 | nan | nan | nan |
| matrix_top_energy_mean | 0.5000 | nan | nan | nan |
| matrix_stable_rank_mean | -0.5000 | nan | nan | nan |
| matrix_effective_rank_mean | -0.5000 | nan | nan | nan |
| stat_loss_initial | -0.5000 | nan | nan | nan |
| stat_loss_final | 0.5000 | nan | nan | nan |

## Negative And Null Findings
- The promotion gate was not met after the task-identity caution; the observed predictive signal is not strong enough to justify a larger run from this probe alone.
- No tasks failed to load or run.

## Limitations
- This is a short-horizon probe on small MLPs; it does not establish convergence behavior.
- Early gradient statistics were collected at initialization, not across later phase changes.
- Leave-one-task and leave-one-seed style estimates are high variance with this small number of cells.
- CUDA/distributed behavior was not validated unless the selected device was CUDA for this run.
