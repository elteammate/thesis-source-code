# C19 Sign/Lion One-State Baseline Audit

## Summary
Run `C19_sign_lion_full_20260501T035800Z` executed `612` trajectories on `sklearn_digits,mnist,fashion_mnist` with seeds `0,1,2`. Gate recommendation: **STOP** (`0/3` task passes; promotion requires `2`). Total script wall time was `46.99` sec; peak RSS was `908.7` MB.

## Artifacts

- Script: `/workspace/research/cycle-sign-lion-one-state-audit/sign_lion_one_state_audit.py`
- Report: `/workspace/reports/C19_sign_lion_one_state_audit.md`
- Artifact directory: `/workspace/research/cycle-sign-lion-one-state-audit/artifacts/C19_sign_lion_full_20260501T035800Z`
- JSONL log: `/workspace/research/cycle-sign-lion-one-state-audit/artifacts/C19_sign_lion_full_20260501T035800Z/run.jsonl`
- Raw summaries: `/workspace/research/cycle-sign-lion-one-state-audit/artifacts/C19_sign_lion_full_20260501T035800Z/trajectory_summaries.csv` and `/workspace/research/cycle-sign-lion-one-state-audit/artifacts/C19_sign_lion_full_20260501T035800Z/trajectory_summaries.json`
- Step logs: `/workspace/research/cycle-sign-lion-one-state-audit/artifacts/C19_sign_lion_full_20260501T035800Z/step_logs.csv`

## Commands

```bash
uv run --with torch --with scikit-learn --with datasets --with pillow --with numpy python -m py_compile /workspace/research/cycle-sign-lion-one-state-audit/sign_lion_one_state_audit.py
uv run --with torch --with scikit-learn --with datasets --with pillow --with numpy python /workspace/research/cycle-sign-lion-one-state-audit/sign_lion_one_state_audit.py --run-id C19_sign_lion_full_20260501T035800Z
```

## Method

- Model: fp32 `TinyMLP`, hidden `96` for sklearn digits and `128` for MNIST/Fashion-MNIST.
- Data: sklearn digits `1400/360` cap; image tasks `2048/512` cap from local HF Arrow directories.
- Horizon: digits `100` steps, image tasks `80` steps, batch `128`, eval every `10`, early AUC through `30` steps.
- Weight decay grid: `0.0,0.01`; WD=0 is the primary table below.
- Optimizers: AdamW, Adam, v-only AdamW, SGD+momentum, Nesterov, normalized momentum, sign momentum, and Lion-like one-state sign update.
- Persistent fp32 state accounting: Adam/AdamW `2 * params * 4`; one-state methods `1 * params * 4`; plain SGD `0` if enabled.

## Gate Table

Rule: Promote only if sign/Lion matches AdamW within 1% final loss or 0.5 pp accuracy on at least 2/3 tasks, beats tuned SGD/Nesterov and v-only at same/lower state, and is not worse than AdamW early AUC by more than 3%.

| task | pass | match_adamw | beat_ctrl | early_ok | sign_loss | adamw_loss | loss_gap | sign_acc | adamw_acc | acc_gap | early_gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fashion_mnist | no | yes | yes | no | 0.6419 | 0.6211 | 0.0335 | 0.7878 | 0.7702 | 0.0176 | 0.0742 |
| mnist | no | no | no | no | 0.3972 | 0.3260 | 0.2182 | 0.8913 | 0.9115 | -0.0202 | 0.0960 |
| sklearn_digits | no | yes | yes | no | 0.1313 | 0.1406 | -0.0664 | 0.9536 | 0.9610 | -0.0074 | 0.0525 |

## Per-Task Winners

| task | metric | optimizer | lr | wd | value | state_B |
| --- | --- | --- | --- | --- | --- | --- |
| fashion_mnist | early_loss_auc | adamw | 0.0100 | 0.0100 | 1.1174 | 946256.0000 |
| fashion_mnist | final_loss | adamw | 0.0100 | 0.0100 | 0.6211 | 946256.0000 |
| fashion_mnist | final_acc | lion_like | 0.0030 | 0.0000 | 0.7878 | 473128.0000 |
| mnist | early_loss_auc | adam | 0.0100 | 0.0000 | 0.8765 | 946256.0000 |
| mnist | final_loss | adam | 0.0100 | 0.0000 | 0.3260 | 946256.0000 |
| mnist | final_acc | adam | 0.0100 | 0.0000 | 0.9115 | 946256.0000 |
| sklearn_digits | early_loss_auc | adam | 0.0100 | 0.0000 | 0.8418 | 132176.0000 |
| sklearn_digits | final_loss | sign_momentum | 0.0030 | 0.0000 | 0.1313 | 66088.0000 |
| sklearn_digits | final_acc | sgd_momentum | 0.3000 | 0.0000 | 0.9629 | 66088.0000 |

## Best Optimizer Rows

| task | optimizer | loss_lr | loss_wd | final_loss | acc_lr | final_acc | auc_lr | early_auc | state_save | upd_norm | cos_grad |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fashion_mnist | adam | 0.0030 | 0.0000 | 0.6332 | 0.0030 | 0.7689 | 0.0100 | 1.1188 | 0.0000 | 0.2727 | 0.1418 |
| fashion_mnist | adamw | 0.0100 | 0.0100 | 0.6211 | 0.0100 | 0.7702 | 0.0100 | 1.1174 | 0.0000 | 0.6619 | 0.1246 |
| fashion_mnist | lion_like | 0.0030 | 0.0100 | 0.6419 | 0.0030 | 0.7878 | 0.0030 | 1.2369 | 0.5000 | 1.0124 | 0.2136 |
| fashion_mnist | nesterov | 0.1000 | 0.0000 | 0.6699 | 0.1000 | 0.7467 | 0.1000 | 1.5848 | 0.5000 | 0.2678 | 0.7984 |
| fashion_mnist | normalized_momentum | 0.3000 | 0.0000 | 0.7198 | 0.3000 | 0.7266 | 0.3000 | 1.3731 | 0.5000 | 0.3000 | 0.4762 |
| fashion_mnist | sgd_momentum | 0.1000 | 0.0000 | 0.7200 | 0.1000 | 0.7259 | 0.1000 | 1.6909 | 0.5000 | 0.2403 | 0.4849 |
| fashion_mnist | sign_momentum | 0.0010 | 0.0000 | 0.6770 | 0.0030 | 0.7669 | 0.0030 | 1.2003 | 0.5000 | 0.3383 | 0.1593 |
| fashion_mnist | vonly_adamw | 0.0030 | 0.0100 | 0.7912 | 0.0010 | 0.7090 | 0.0030 | 1.3825 | 0.5000 | 0.8299 | 0.4257 |
| mnist | adam | 0.0100 | 0.0000 | 0.3260 | 0.0100 | 0.9115 | 0.0100 | 0.8765 | 0.0000 | 0.6598 | 0.1719 |
| mnist | adamw | 0.0100 | 0.0000 | 0.3260 | 0.0100 | 0.9115 | 0.0100 | 0.8765 | 0.0000 | 0.6598 | 0.1719 |
| mnist | lion_like | 0.0010 | 0.0000 | 0.5086 | 0.0030 | 0.8913 | 0.0100 | 1.0006 | 0.5000 | 0.3062 | 0.3098 |
| mnist | nesterov | 0.1000 | 0.0000 | 0.3914 | 0.1000 | 0.8841 | 0.1000 | 1.5284 | 0.5000 | 0.2277 | 0.7764 |
| mnist | normalized_momentum | 0.3000 | 0.0100 | 0.4223 | 0.3000 | 0.8672 | 0.3000 | 1.2307 | 0.5000 | 0.2930 | 0.4916 |
| mnist | sgd_momentum | 0.1000 | 0.0100 | 0.4260 | 0.1000 | 0.8678 | 0.3000 | 1.2876 | 0.5000 | 0.2135 | 0.4939 |
| mnist | sign_momentum | 0.0010 | 0.0100 | 0.3972 | 0.0030 | 0.8750 | 0.0100 | 0.9606 | 0.5000 | 0.3052 | 0.2109 |
| mnist | vonly_adamw | 0.0100 | 0.0100 | 0.3305 | 0.0100 | 0.9069 | 0.0030 | 1.1841 | 0.5000 | 1.8876 | 0.5124 |
| sklearn_digits | adam | 0.0100 | 0.0000 | 0.1432 | 0.0300 | 0.9564 | 0.0100 | 0.8418 | 0.0000 | 0.2553 | 0.2783 |
| sklearn_digits | adamw | 0.0100 | 0.0100 | 0.1406 | 0.0300 | 0.9610 | 0.0100 | 0.8418 | 0.0000 | 0.2552 | 0.2779 |
| sklearn_digits | lion_like | 0.0030 | 0.0100 | 0.2942 | 0.0100 | 0.9508 | 0.0100 | 1.0532 | 0.5000 | 0.3632 | 0.4085 |
| sklearn_digits | nesterov | 0.1000 | 0.0000 | 0.1580 | 0.1000 | 0.9443 | 0.3000 | 1.5070 | 0.5000 | 0.1717 | 0.7794 |
| sklearn_digits | normalized_momentum | 0.3000 | 0.0100 | 0.1467 | 0.3000 | 0.9489 | 0.3000 | 1.2152 | 0.5000 | 0.2905 | 0.4936 |
| sklearn_digits | sgd_momentum | 0.3000 | 0.0000 | 0.1568 | 0.3000 | 0.9629 | 0.3000 | 1.4887 | 0.5000 | 0.4403 | 0.4562 |
| sklearn_digits | sign_momentum | 0.0030 | 0.0000 | 0.1313 | 0.0030 | 0.9536 | 0.0100 | 0.8860 | 0.5000 | 0.3630 | 0.2473 |
| sklearn_digits | vonly_adamw | 0.0100 | 0.0000 | 0.1351 | 0.0100 | 0.9526 | 0.0100 | 1.1660 | 0.5000 | 0.8517 | 0.6329 |

## Primary WD=0 Top Rows By Early AUC

| task | optimizer | lr | early_auc | final_loss | final_acc | nonfinite |
| --- | --- | --- | --- | --- | --- | --- |
| fashion_mnist | adam | 0.0100 | 1.1188 | 0.6592 | 0.7552 | 0.0000 |
| fashion_mnist | adamw | 0.0100 | 1.1188 | 0.6592 | 0.7552 | 0.0000 |
| fashion_mnist | adam | 0.0030 | 1.1937 | 0.6332 | 0.7689 | 0.0000 |
| fashion_mnist | adamw | 0.0030 | 1.1937 | 0.6332 | 0.7689 | 0.0000 |
| fashion_mnist | sign_momentum | 0.0030 | 1.2003 | 0.6794 | 0.7669 | 0.0000 |
| fashion_mnist | lion_like | 0.0030 | 1.2369 | 0.6527 | 0.7878 | 0.0000 |
| fashion_mnist | sign_momentum | 0.0100 | 1.2810 | 0.8772 | 0.7259 | 0.0000 |
| fashion_mnist | lion_like | 0.0100 | 1.2848 | 0.8357 | 0.7370 | 0.0000 |
| fashion_mnist | adam | 0.0300 | 1.3177 | 0.7317 | 0.7487 | 0.0000 |
| fashion_mnist | adamw | 0.0300 | 1.3177 | 0.7317 | 0.7487 | 0.0000 |
| fashion_mnist | normalized_momentum | 0.3000 | 1.4208 | 0.7198 | 0.7266 | 0.0000 |
| fashion_mnist | sign_momentum | 0.0010 | 1.4275 | 0.6770 | 0.7474 | 0.0000 |
| mnist | adam | 0.0100 | 0.8765 | 0.3260 | 0.9115 | 0.0000 |
| mnist | adamw | 0.0100 | 0.8765 | 0.3260 | 0.9115 | 0.0000 |
| mnist | sign_momentum | 0.0100 | 0.9606 | 0.6137 | 0.8548 | 0.0000 |
| mnist | adam | 0.0300 | 0.9810 | 0.5028 | 0.8867 | 0.0000 |
| mnist | adamw | 0.0300 | 0.9810 | 0.5028 | 0.8867 | 0.0000 |
| mnist | lion_like | 0.0100 | 1.0026 | 1.1048 | 0.8594 | 0.0000 |
| mnist | sign_momentum | 0.0030 | 1.0345 | 0.4912 | 0.8750 | 0.0000 |
| mnist | adam | 0.0030 | 1.0756 | 0.3827 | 0.8893 | 0.0000 |
| mnist | adamw | 0.0030 | 1.0756 | 0.3827 | 0.8893 | 0.0000 |
| mnist | lion_like | 0.0030 | 1.0856 | 0.5161 | 0.8848 | 0.0000 |
| mnist | vonly_adamw | 0.0030 | 1.1841 | 0.3374 | 0.8932 | 0.0000 |
| mnist | lion_like | 0.0300 | 1.2173 | 1.5840 | 0.7253 | 0.0000 |
| sklearn_digits | adam | 0.0100 | 0.8418 | 0.1432 | 0.9536 | 0.0000 |
| sklearn_digits | adamw | 0.0100 | 0.8418 | 0.1432 | 0.9536 | 0.0000 |
| sklearn_digits | adam | 0.0300 | 0.8596 | 0.1595 | 0.9564 | 0.0000 |
| sklearn_digits | adamw | 0.0300 | 0.8596 | 0.1595 | 0.9564 | 0.0000 |
| sklearn_digits | sign_momentum | 0.0100 | 0.8860 | 0.2100 | 0.9489 | 0.0000 |
| sklearn_digits | lion_like | 0.0100 | 1.0532 | 0.5671 | 0.9508 | 0.0000 |
| sklearn_digits | lion_like | 0.0300 | 1.0677 | 1.0991 | 0.9099 | 0.0000 |
| sklearn_digits | vonly_adamw | 0.0100 | 1.1660 | 0.1351 | 0.9480 | 0.0000 |
| sklearn_digits | sign_momentum | 0.0300 | 1.1741 | 0.5726 | 0.9155 | 0.0000 |
| sklearn_digits | normalized_momentum | 0.3000 | 1.2152 | 0.1734 | 0.9424 | 0.0000 |
| sklearn_digits | vonly_adamw | 0.0030 | 1.3367 | 0.2202 | 0.9248 | 0.0000 |
| sklearn_digits | sign_momentum | 0.0030 | 1.3923 | 0.1313 | 0.9536 | 0.0000 |

## Primary WD=0 Top Rows By Final Loss

| task | optimizer | lr | final_loss | final_acc | early_auc | nonfinite |
| --- | --- | --- | --- | --- | --- | --- |
| fashion_mnist | adam | 0.0030 | 0.6332 | 0.7689 | 1.1937 | 0.0000 |
| fashion_mnist | adamw | 0.0030 | 0.6332 | 0.7689 | 1.1937 | 0.0000 |
| fashion_mnist | lion_like | 0.0030 | 0.6527 | 0.7878 | 1.2369 | 0.0000 |
| fashion_mnist | adam | 0.0100 | 0.6592 | 0.7552 | 1.1188 | 0.0000 |
| fashion_mnist | adamw | 0.0100 | 0.6592 | 0.7552 | 1.1188 | 0.0000 |
| fashion_mnist | nesterov | 0.1000 | 0.6699 | 0.7467 | 1.5848 | 0.0000 |
| fashion_mnist | sign_momentum | 0.0010 | 0.6770 | 0.7474 | 1.4275 | 0.0000 |
| fashion_mnist | sign_momentum | 0.0030 | 0.6794 | 0.7669 | 1.2003 | 0.0000 |
| fashion_mnist | adam | 0.0010 | 0.6907 | 0.7448 | 1.5177 | 0.0000 |
| fashion_mnist | adamw | 0.0010 | 0.6907 | 0.7448 | 1.5177 | 0.0000 |
| fashion_mnist | lion_like | 0.0010 | 0.7187 | 0.7441 | 1.4323 | 0.0000 |
| fashion_mnist | normalized_momentum | 0.3000 | 0.7198 | 0.7266 | 1.4208 | 0.0000 |
| mnist | adam | 0.0100 | 0.3260 | 0.9115 | 0.8765 | 0.0000 |
| mnist | adamw | 0.0100 | 0.3260 | 0.9115 | 0.8765 | 0.0000 |
| mnist | vonly_adamw | 0.0030 | 0.3374 | 0.8932 | 1.1841 | 0.0000 |
| mnist | vonly_adamw | 0.0100 | 0.3447 | 0.9004 | 1.5309 | 0.0000 |
| mnist | adam | 0.0030 | 0.3827 | 0.8893 | 1.0756 | 0.0000 |
| mnist | adamw | 0.0030 | 0.3827 | 0.8893 | 1.0756 | 0.0000 |
| mnist | nesterov | 0.1000 | 0.3914 | 0.8841 | 1.5284 | 0.0000 |
| mnist | sign_momentum | 0.0010 | 0.3993 | 0.8724 | 1.5441 | 0.0000 |
| mnist | adam | 0.0010 | 0.4225 | 0.8698 | 1.6917 | 0.0000 |
| mnist | adamw | 0.0010 | 0.4225 | 0.8698 | 1.6917 | 0.0000 |
| mnist | vonly_adamw | 0.0010 | 0.4270 | 0.8783 | 1.4945 | 0.0000 |
| mnist | sgd_momentum | 0.1000 | 0.4338 | 0.8678 | 1.6148 | 0.0000 |
| sklearn_digits | sign_momentum | 0.0030 | 0.1313 | 0.9536 | 1.3923 | 0.0000 |
| sklearn_digits | vonly_adamw | 0.0100 | 0.1351 | 0.9480 | 1.1660 | 0.0000 |
| sklearn_digits | adam | 0.0100 | 0.1432 | 0.9536 | 0.8418 | 0.0000 |
| sklearn_digits | adamw | 0.0100 | 0.1432 | 0.9536 | 0.8418 | 0.0000 |
| sklearn_digits | sgd_momentum | 0.3000 | 0.1568 | 0.9629 | 1.5207 | 0.0000 |
| sklearn_digits | sgd_momentum | 0.1000 | 0.1579 | 0.9424 | 1.8408 | 0.0000 |
| sklearn_digits | nesterov | 0.1000 | 0.1580 | 0.9443 | 1.7508 | 0.0000 |
| sklearn_digits | adam | 0.0300 | 0.1595 | 0.9564 | 0.8596 | 0.0000 |
| sklearn_digits | adamw | 0.0300 | 0.1595 | 0.9564 | 0.8596 | 0.0000 |
| sklearn_digits | adam | 0.0030 | 0.1642 | 0.9480 | 1.5326 | 0.0000 |
| sklearn_digits | adamw | 0.0030 | 0.1642 | 0.9480 | 1.5326 | 0.0000 |
| sklearn_digits | normalized_momentum | 0.3000 | 0.1734 | 0.9424 | 1.2152 | 0.0000 |

## Nonfinite And Runtime

- Nonfinite trajectories: `0/612`.
- Mean per-trajectory wall time: `0.0717` sec.
- Peak RSS: `908.7` MB.

## Negative And Null Findings

- Sign/Lion-like one-state variants are treated as positive controls, not novelty. Promotion requires clearing the gate above; failing any task-level condition is a stop signal for this baseline lane.

## Limitations

- This is a compact fast-lane CPU probe with small MLPs, short horizons, and small image subsets; it is not a convergence benchmark.
- Hyperparameter grids are intentionally cheap. A method just outside the LR grid could be under-ranked.
- The Lion-like variant uses one persistent momentum tensor and decoupled weight decay; it is labeled Lion-like to avoid overclaiming exact parity with every official implementation detail.
- Early AUC is based on periodic evaluation points, not every step.
