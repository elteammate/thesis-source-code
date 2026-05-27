# C15 First-Moment Utility Diagnostic

## Summary
Run ID: `C15_first_moment_utility_diagnostic_20260501T000600Z`. Recommendation: **stop**. no predeclared statistic or held-out ridge probe cleared the promotion gate without task-identity caveat.
Completed cells: `9`; positive first-moment-useful labels: `7`. Label rule: `first_moment_useful_label = 1 when (vonly_best_loss - adamw_best_loss) / adamw_best_loss >= 0.03`.

## Method
- Tasks: `sklearn_digits, mnist, fashion_mnist`; vision tasks loaded from cached `/data/vision/mnist` and `/data/vision/fashion_mnist` via `datasets.load_from_disk`.
- Seeds: `0,1,2`; training steps `80`; early-stat steps `24`; batch `128`; eval every `20`.
- Shared LR grid for both AdamW and v-only AdamW: `0.00100,0.00300,0.01000`.
- Early statistics were collected at the shared initialization before optimizer updates: adjacent gradient cosine, sign persistence, gradient norm CV, batch-noise proxy, AdamW/v-only update cosine, update-to-gradient cosines, and matrix-gradient rank proxies.
- Device: `cpu`; torch threads `2`; wall time `6.57` sec; max RSS `885.7` MB; CUDA max memory `0.0` MB.

## Commands
```bash
uv run --with torch --with scikit-learn --with numpy --with datasets python /workspace/research/cycle-first-moment-utility-diagnostic/first_moment_utility_diagnostic.py --seeds 0,1,2 --steps 80 --stat-steps 24 --eval-every 20 --batch-size 128 --digits-train-size 1400 --digits-eval-size 360 --image-train-size 2048 --image-eval-size 512 --run-id C15_first_moment_utility_diagnostic_20260501T000600Z --output-dir /workspace/research/cycle-first-moment-utility-diagnostic/artifacts --report-path /workspace/reports/C15_first_moment_utility_diagnostic.md
```

## Artifacts
- jsonl_log: `/workspace/research/cycle-first-moment-utility-diagnostic/artifacts/C15_first_moment_utility_diagnostic_20260501T000600Z/C15_first_moment_utility_diagnostic_20260501T000600Z.jsonl` (54556 bytes)
- stat_csv: `/workspace/research/cycle-first-moment-utility-diagnostic/artifacts/C15_first_moment_utility_diagnostic_20260501T000600Z/C15_first_moment_utility_diagnostic_20260501T000600Z_stat.csv` (3557 bytes)
- train_csv: `/workspace/research/cycle-first-moment-utility-diagnostic/artifacts/C15_first_moment_utility_diagnostic_20260501T000600Z/C15_first_moment_utility_diagnostic_20260501T000600Z_train.csv` (12966 bytes)
- best_csv: `/workspace/research/cycle-first-moment-utility-diagnostic/artifacts/C15_first_moment_utility_diagnostic_20260501T000600Z/C15_first_moment_utility_diagnostic_20260501T000600Z_best.csv` (4514 bytes)
- cell_csv: `/workspace/research/cycle-first-moment-utility-diagnostic/artifacts/C15_first_moment_utility_diagnostic_20260501T000600Z/C15_first_moment_utility_diagnostic_20260501T000600Z_cells.csv` (5330 bytes)
- predictor_csv: `/workspace/research/cycle-first-moment-utility-diagnostic/artifacts/C15_first_moment_utility_diagnostic_20260501T000600Z/C15_first_moment_utility_diagnostic_20260501T000600Z_predictors.csv` (1273 bytes)
- summary_json: `/workspace/research/cycle-first-moment-utility-diagnostic/artifacts/C15_first_moment_utility_diagnostic_20260501T000600Z/C15_first_moment_utility_diagnostic_20260501T000600Z_summary.json` (3253 bytes)

## Task/Seed Cells
| task | seed | AdamW lr | AdamW loss | v-only lr | v-only loss | rel gap | useful | grad cos | sign persist | norm CV | noise | upd cos | top energy | state saving |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fashion_mnist | 0 | 0.00300 | 0.5785 | 0.00300 | 0.6310 | 0.0907 | 1 | 0.6009 | 0.6817 | 0.0842 | 0.7482 | 0.7326 | 0.6156 | 0.5000 |
| fashion_mnist | 1 | 0.00300 | 0.6277 | 0.00300 | 0.6843 | 0.0902 | 1 | 0.6102 | 0.6767 | 0.0798 | 0.7876 | 0.7272 | 0.6298 | 0.5000 |
| fashion_mnist | 2 | 0.01000 | 0.6015 | 0.00300 | 0.7324 | 0.2176 | 1 | 0.6247 | 0.6741 | 0.0796 | 0.7135 | 0.7296 | 0.5942 | 0.5000 |
| mnist | 0 | 0.00300 | 0.3950 | 0.00300 | 0.4382 | 0.1093 | 1 | 0.5024 | 0.6016 | 0.0675 | 0.9074 | 0.6769 | 0.4600 | 0.5000 |
| mnist | 1 | 0.01000 | 0.3675 | 0.00300 | 0.3570 | -0.0285 | 0 | 0.5478 | 0.6048 | 0.1059 | 0.8712 | 0.6812 | 0.4720 | 0.5000 |
| mnist | 2 | 0.00300 | 0.2679 | 0.01000 | 0.2808 | 0.0481 | 1 | 0.4296 | 0.5841 | 0.0703 | 1.0574 | 0.6614 | 0.4943 | 0.5000 |
| sklearn_digits | 0 | 0.01000 | 0.1103 | 0.00300 | 0.2028 | 0.8388 | 1 | 0.5087 | 0.7007 | 0.1136 | 0.9474 | 0.7484 | 0.4773 | 0.5000 |
| sklearn_digits | 1 | 0.01000 | 0.1240 | 0.01000 | 0.1484 | 0.1968 | 1 | 0.5391 | 0.6849 | 0.1208 | 0.8717 | 0.7382 | 0.5174 | 0.5000 |
| sklearn_digits | 2 | 0.01000 | 0.1934 | 0.01000 | 0.1505 | -0.2218 | 0 | 0.5328 | 0.7011 | 0.1007 | 0.8975 | 0.7528 | 0.5534 | 0.5000 |

## Best Optimizer Rows
| task | seed | optimizer | lr | final loss | final acc | state bytes | update norm | cos-to-grad | nonfinite |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fashion_mnist | 0 | adamw | 0.00300 | 0.5785 | 0.7910 | 946256 | 0.2640 | 0.1394 | 0 |
| fashion_mnist | 0 | vonly_adamw | 0.00300 | 0.6310 | 0.7520 | 473128 | 0.8290 | 0.4093 | 0 |
| fashion_mnist | 1 | adamw | 0.00300 | 0.6277 | 0.7734 | 946256 | 0.2670 | 0.1458 | 0 |
| fashion_mnist | 1 | vonly_adamw | 0.00300 | 0.6843 | 0.7422 | 473128 | 0.8480 | 0.4384 | 0 |
| fashion_mnist | 2 | adamw | 0.01000 | 0.6015 | 0.7891 | 946256 | 0.6168 | 0.1246 | 0 |
| fashion_mnist | 2 | vonly_adamw | 0.00300 | 0.7324 | 0.7363 | 473128 | 0.8376 | 0.3992 | 0 |
| mnist | 0 | adamw | 0.00300 | 0.3950 | 0.8809 | 946256 | 0.2724 | 0.2015 | 0 |
| mnist | 0 | vonly_adamw | 0.00300 | 0.4382 | 0.8535 | 473128 | 0.8350 | 0.5046 | 0 |
| mnist | 1 | adamw | 0.01000 | 0.3675 | 0.8926 | 946256 | 0.6465 | 0.1697 | 0 |
| mnist | 1 | vonly_adamw | 0.00300 | 0.3570 | 0.8906 | 473128 | 0.8110 | 0.5207 | 0 |
| mnist | 2 | adamw | 0.00300 | 0.2679 | 0.9141 | 946256 | 0.2773 | 0.1949 | 0 |
| mnist | 2 | vonly_adamw | 0.01000 | 0.2808 | 0.9102 | 473128 | 1.9210 | 0.5254 | 0 |
| sklearn_digits | 0 | adamw | 0.01000 | 0.1103 | 0.9666 | 132176 | 0.2851 | 0.2713 | 0 |
| sklearn_digits | 0 | vonly_adamw | 0.00300 | 0.2028 | 0.9526 | 66088 | 0.3868 | 0.6864 | 0 |
| sklearn_digits | 1 | adamw | 0.01000 | 0.1240 | 0.9582 | 132176 | 0.2883 | 0.2452 | 0 |
| sklearn_digits | 1 | vonly_adamw | 0.01000 | 0.1484 | 0.9610 | 66088 | 0.9297 | 0.6306 | 0 |
| sklearn_digits | 2 | adamw | 0.01000 | 0.1934 | 0.9387 | 132176 | 0.2884 | 0.2770 | 0 |
| sklearn_digits | 2 | vonly_adamw | 0.01000 | 0.1505 | 0.9443 | 66088 | 0.9333 | 0.6244 | 0 |

## Predictor Metrics
- Best univariate Spearman: `adamw_vonly_update_cosine_mean` = `0.2000`; within-task residual Spearman `-0.2000`.
- Best univariate raw ROC-AUC: `adamw_update_cosine_to_grad_mean` = `0.6429` (absolute orientation diagnostic `0.6429`).
- Ridge all-stat LOOCV Spearman `0.4333`, raw ROC-AUC `0.4286` (absolute `0.5714`).
- Ridge leave-one-task Spearman `-0.2833`, raw ROC-AUC `0.2143` (absolute `0.7857`).
- In-sample task-identity Spearman `0.3162`.

| predictor | Spearman gap | within-task Spearman | ROC-AUC | abs ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| grad_cosine_adjacent_mean | 0.1167 | -0.3000 | 0.5000 | 0.5000 |
| sign_persistence_mean | 0.1333 | -0.1667 | 0.3571 | 0.6429 |
| grad_norm_cv | 0.1167 | -0.2333 | 0.2857 | 0.7143 |
| batch_noise_proxy | -0.0833 | 0.2167 | 0.5000 | 0.5000 |
| mean_grad_norm_ratio | 0.1667 | -0.3833 | 0.5714 | 0.5714 |
| adamw_vonly_update_cosine_mean | 0.2000 | -0.2000 | 0.3571 | 0.6429 |
| adamw_update_cosine_to_grad_mean | 0.0000 | -0.3333 | 0.6429 | 0.6429 |
| vonly_update_cosine_to_grad_mean | -0.1000 | -0.3333 | 0.6429 | 0.6429 |
| matrix_top_energy_mean | -0.0500 | -0.7000 | 0.6429 | 0.6429 |
| matrix_stable_rank_mean | 0.0500 | 0.7333 | 0.3571 | 0.6429 |
| matrix_effective_rank_mean | -0.0500 | 0.8167 | 0.4286 | 0.5714 |
| stat_loss_initial | -0.3667 | -0.1667 | 0.0000 | 1.0000 |
| stat_loss_final | -0.1167 | -0.1000 | 0.5000 | 0.5000 |

## Negative And Null Findings
- The promotion gate was not met after the task-identity caution; the observed predictive signal is not strong enough to justify a larger run from this probe alone.
- No tasks failed to load or run.

## Limitations
- This is a short-horizon probe on small MLPs; it does not establish convergence behavior.
- Early gradient statistics were collected at initialization, not across later phase changes.
- Leave-one-task and leave-one-seed style estimates are high variance with this small number of cells.
- CUDA/distributed behavior was not validated unless the selected device was CUDA for this run.
