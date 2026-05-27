# C9 Muon Polar Baseline Probe

## Summary
This is a cheap CPU positive-control probe on sklearn digits, not a novelty claim. The Muon-like `muon_svd` update used exact SVD polar factors for 2D matrix weights and SGD-style momentum for bias/vector parameters. Gate recommendation: `stop`. Reason: Muon-like update did not clear >=3% early-loss AUC reduction or +0.03 final accuracy over both baselines.

## Method
- Run ID: `C9_muon_polar_baseline_20260501T031642Z`
- Dataset: `sklearn_digits`, stratified train/eval split per seed.
- Seeds: `0,1,2`
- Steps: `120` minibatch steps; early-loss AUC integrates eval loss from step 0 through step `40` and lower is better.
- Batch size: `128`; train size cap: `1400`; eval size cap: `360`.
- Device: `cpu`; torch threads: `2`.
- Required baselines: `adamw`, `sgd_momentum`, `sign_momentum`; extra normalized control: `normalized_momentum`.
- Muon-like vector/bias policy: SGD-style momentum, not Adam.

Commands:
```bash
uv run python -m py_compile /workspace/research/cycle-muon-polar-baseline/muon_polar_baseline_probe.py
uv run python /workspace/research/cycle-muon-polar-baseline/muon_polar_baseline_probe.py --run-id C9_muon_polar_baseline_20260501T031642Z
```

Artifacts:
- Results JSON: `/workspace/research/cycle-muon-polar-baseline/artifacts/C9_muon_polar_baseline_20260501T031642Z_results.json`
- JSONL log: `/workspace/research/cycle-muon-polar-baseline/artifacts/C9_muon_polar_baseline_20260501T031642Z.jsonl`
- Report: `/workspace/reports/C9_muon_polar_baseline.md`

## Best Per Optimizer
| optimizer | best_auc_lr | early_loss_auc | best_acc_lr | final_acc | matrix_cos_to_-grad | matrix_update_norm | wall_sec |
| --- | --- | --- | --- | --- | --- | --- | --- |
| adamw | 0.01000 | 0.7012 | 0.01000 | 0.9545 | 0.2670 | 0.2418 | 0.08 |
| muon_svd | 0.03000 | 1.4021 | 0.03000 | 0.9656 | 0.1617 | 0.3912 | 0.16 |
| normalized_momentum | 0.30000 | 0.8965 | 0.10000 | 0.9545 | 0.4298 | 0.5196 | 0.06 |
| sgd_momentum | 0.30000 | 1.2618 | 0.30000 | 0.9526 | 0.4396 | 0.4494 | 0.07 |
| sign_momentum | 0.00300 | 1.1440 | 0.00300 | 0.9461 | 0.2437 | 0.3611 | 0.06 |

## LR Grid Means
| optimizer | lr | n | early_loss_auc | final_loss | final_acc | matrix_cos_to_-grad | polar_err | wall_sec | nonfinite |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adamw | 0.00100 | 3 | 2.0272 | 0.2949 | 0.9248 | 0.4580 | nan | 0.09 | 0 |
| adamw | 0.00300 | 3 | 1.2798 | 0.1576 | 0.9499 | 0.3261 | nan | 0.08 | 0 |
| adamw | 0.01000 | 3 | 0.7012 | 0.1429 | 0.9545 | 0.2670 | nan | 0.08 | 0 |
| muon_svd | 0.00100 | 3 | 2.2893 | 2.2122 | 0.4280 | 0.3221 | 0.00 | 0.16 | 0 |
| muon_svd | 0.00300 | 3 | 2.2611 | 1.9015 | 0.8431 | 0.3248 | 0.00 | 0.16 | 0 |
| muon_svd | 0.01000 | 3 | 2.1217 | 0.3037 | 0.9331 | 0.2983 | 0.00 | 0.16 | 0 |
| muon_svd | 0.03000 | 3 | 1.4021 | 0.1120 | 0.9656 | 0.1617 | 0.00 | 0.16 | 0 |
| normalized_momentum | 0.03000 | 3 | 2.0827 | 0.4158 | 0.8886 | 0.6719 | nan | 0.06 | 0 |
| normalized_momentum | 0.10000 | 3 | 1.3297 | 0.1510 | 0.9545 | 0.4843 | nan | 0.06 | 0 |
| normalized_momentum | 0.30000 | 3 | 0.8965 | 0.2350 | 0.9359 | 0.4298 | nan | 0.06 | 0 |
| sgd_momentum | 0.03000 | 3 | 2.1922 | 0.2676 | 0.9192 | 0.6294 | nan | 0.07 | 0 |
| sgd_momentum | 0.10000 | 3 | 1.5339 | 0.1742 | 0.9443 | 0.4910 | nan | 0.07 | 0 |
| sgd_momentum | 0.30000 | 3 | 1.2618 | 0.2062 | 0.9526 | 0.4396 | nan | 0.07 | 0 |
| sign_momentum | 0.00030 | 3 | 2.2410 | 1.4936 | 0.7716 | 0.4929 | nan | 0.06 | 0 |
| sign_momentum | 0.00100 | 3 | 1.9741 | 0.2186 | 0.9294 | 0.3428 | nan | 0.06 | 0 |
| sign_momentum | 0.00300 | 3 | 1.1440 | 0.1792 | 0.9461 | 0.2437 | nan | 0.06 | 0 |

## Per Seed Metrics
| optimizer | lr | seed | early_loss_auc | final_loss | final_acc | matrix_cos_to_-grad | wall_sec | nonfinite |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adamw | 0.00100 | 0 | 2.0412 | 0.2693 | 0.9304 | 0.4623 | 0.09 | False |
| adamw | 0.00100 | 1 | 2.0181 | 0.2979 | 0.9331 | 0.4620 | 0.08 | False |
| adamw | 0.00100 | 2 | 2.0223 | 0.3176 | 0.9109 | 0.4498 | 0.08 | False |
| adamw | 0.00300 | 0 | 1.2931 | 0.1362 | 0.9582 | 0.3361 | 0.08 | False |
| adamw | 0.00300 | 1 | 1.2574 | 0.1626 | 0.9526 | 0.3329 | 0.08 | False |
| adamw | 0.00300 | 2 | 1.2890 | 0.1740 | 0.9387 | 0.3093 | 0.08 | False |
| adamw | 0.01000 | 0 | 0.6946 | 0.1235 | 0.9610 | 0.2780 | 0.08 | False |
| adamw | 0.01000 | 1 | 0.6860 | 0.1236 | 0.9694 | 0.2636 | 0.08 | False |
| adamw | 0.01000 | 2 | 0.7230 | 0.1816 | 0.9331 | 0.2594 | 0.08 | False |
| muon_svd | 0.00100 | 0 | 2.2866 | 2.2115 | 0.4262 | 0.3296 | 0.16 | False |
| muon_svd | 0.00100 | 1 | 2.2912 | 2.2134 | 0.4373 | 0.3220 | 0.16 | False |
| muon_svd | 0.00100 | 2 | 2.2902 | 2.2116 | 0.4206 | 0.3146 | 0.16 | False |
| muon_svd | 0.00300 | 0 | 2.2598 | 1.9015 | 0.8496 | 0.3303 | 0.16 | False |
| muon_svd | 0.00300 | 1 | 2.2626 | 1.8970 | 0.8663 | 0.3248 | 0.16 | False |
| muon_svd | 0.00300 | 2 | 2.2610 | 1.9061 | 0.8134 | 0.3193 | 0.16 | False |
| muon_svd | 0.01000 | 0 | 2.1228 | 0.2924 | 0.9331 | 0.3028 | 0.16 | False |
| muon_svd | 0.01000 | 1 | 2.1205 | 0.2743 | 0.9499 | 0.2995 | 0.16 | False |
| muon_svd | 0.01000 | 2 | 2.1218 | 0.3444 | 0.9164 | 0.2925 | 0.16 | False |
| muon_svd | 0.03000 | 0 | 1.4001 | 0.0949 | 0.9666 | 0.1598 | 0.16 | False |
| muon_svd | 0.03000 | 1 | 1.3818 | 0.1554 | 0.9638 | 0.1650 | 0.16 | False |
| muon_svd | 0.03000 | 2 | 1.4244 | 0.0856 | 0.9666 | 0.1602 | 0.16 | False |
| normalized_momentum | 0.03000 | 0 | 2.0865 | 0.3921 | 0.9109 | 0.6741 | 0.06 | False |
| normalized_momentum | 0.03000 | 1 | 2.0781 | 0.4018 | 0.9025 | 0.6658 | 0.06 | False |
| normalized_momentum | 0.03000 | 2 | 2.0833 | 0.4534 | 0.8524 | 0.6757 | 0.06 | False |
| normalized_momentum | 0.10000 | 0 | 1.3359 | 0.1454 | 0.9526 | 0.4799 | 0.06 | False |
| normalized_momentum | 0.10000 | 1 | 1.3126 | 0.1049 | 0.9638 | 0.4856 | 0.06 | False |
| normalized_momentum | 0.10000 | 2 | 1.3407 | 0.2026 | 0.9471 | 0.4873 | 0.06 | False |
| normalized_momentum | 0.30000 | 0 | 0.8792 | 0.1653 | 0.9443 | 0.4237 | 0.06 | False |
| normalized_momentum | 0.30000 | 1 | 0.8979 | 0.2558 | 0.9304 | 0.4313 | 0.06 | False |
| normalized_momentum | 0.30000 | 2 | 0.9123 | 0.2837 | 0.9331 | 0.4344 | 0.06 | False |
| sgd_momentum | 0.03000 | 0 | 2.2041 | 0.2563 | 0.9276 | 0.6334 | 0.07 | False |
| sgd_momentum | 0.03000 | 1 | 2.1934 | 0.2562 | 0.9331 | 0.6208 | 0.07 | False |
| sgd_momentum | 0.03000 | 2 | 2.1792 | 0.2904 | 0.8969 | 0.6342 | 0.07 | False |
| sgd_momentum | 0.10000 | 0 | 1.5603 | 0.1707 | 0.9554 | 0.4932 | 0.07 | False |
| sgd_momentum | 0.10000 | 1 | 1.5324 | 0.1411 | 0.9526 | 0.4971 | 0.07 | False |
| sgd_momentum | 0.10000 | 2 | 1.5089 | 0.2108 | 0.9248 | 0.4825 | 0.07 | False |
| sgd_momentum | 0.30000 | 0 | 1.3246 | 0.2170 | 0.9638 | 0.4434 | 0.07 | False |
| sgd_momentum | 0.30000 | 1 | 1.3212 | 0.2068 | 0.9443 | 0.4351 | 0.07 | False |
| sgd_momentum | 0.30000 | 2 | 1.1396 | 0.1948 | 0.9499 | 0.4402 | 0.07 | False |
| sign_momentum | 0.00030 | 0 | 2.2430 | 1.5144 | 0.7632 | 0.4917 | 0.06 | False |
| sign_momentum | 0.00030 | 1 | 2.2395 | 1.4879 | 0.8189 | 0.4915 | 0.06 | False |
| sign_momentum | 0.00030 | 2 | 2.2406 | 1.4787 | 0.7326 | 0.4956 | 0.06 | False |
| sign_momentum | 0.00100 | 0 | 1.9905 | 0.2162 | 0.9304 | 0.3417 | 0.06 | False |
| sign_momentum | 0.00100 | 1 | 1.9664 | 0.2072 | 0.9415 | 0.3422 | 0.06 | False |
| sign_momentum | 0.00100 | 2 | 1.9654 | 0.2323 | 0.9164 | 0.3443 | 0.06 | False |
| sign_momentum | 0.00300 | 0 | 1.1544 | 0.1327 | 0.9582 | 0.2356 | 0.06 | False |
| sign_momentum | 0.00300 | 1 | 1.1161 | 0.1442 | 0.9582 | 0.2492 | 0.06 | False |
| sign_momentum | 0.00300 | 2 | 1.1614 | 0.2605 | 0.9220 | 0.2464 | 0.06 | False |

## Gate Assessment
- Early-loss AUC gain vs AdamW: `-0.9996`; vs SGD+momentum: `-0.1112`. Positive means lower loss AUC for Muon-like.
- Final accuracy gain vs AdamW: `0.0111`; vs SGD+momentum: `0.0130`.
- Decision rule: go only if Muon-like beats both AdamW and SGD+momentum by at least 3% relative early-loss AUC reduction or +0.03 absolute final accuracy.
- Recommendation: `stop`.

## Negative And Null Findings
If the gate is `stop`, the tested Muon-like polar update did not produce the required positive-control margin under this cheap setting. Matching or losing here should not be reported as a negative result on Muon generally; it only stops this exact tiny sklearn-digits branch unless a manager assigns a revised task.

## Limitations
- Single task only: sklearn digits tiny MLP. Fashion-MNIST was not used because the assignment preferred digits unless local Fashion-MNIST was already available without slow download.
- This is a small CPU probe, not a convergence benchmark.
- The Muon-like optimizer uses exact SVD polar factors, not Newton-Schulz, distributed Muon, or a tuned production implementation.
- LR grids are intentionally tiny; a positive result would still need a larger seed/task check for the team-lead gate.
- Geometry metrics are measured on each optimizer's actual trajectory, so cosines compare update character but are not same-parameter pairwise direction tests.

## Next Step
Stop this branch and return the null result to McClintock.
