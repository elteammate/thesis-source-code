# C19 Sign/Lion One-State Baseline Audit Smoke

## Summary
Run `C19_sign_lion_smoke_20260501T035800Z` executed `20` trajectories on `sklearn_digits,mnist` with seeds `0`. Gate recommendation: **PROMOTE** (`2/2` task passes; promotion requires `2`). Total script wall time was `1.10` sec; peak RSS was `843.2` MB.

## Artifacts

- Script: `/workspace/research/cycle-sign-lion-one-state-audit/sign_lion_one_state_audit.py`
- Report: `/workspace/research/cycle-sign-lion-one-state-audit/C19_smoke.md`
- Artifact directory: `/workspace/research/cycle-sign-lion-one-state-audit/artifacts/C19_sign_lion_smoke_20260501T035800Z`
- JSONL log: `/workspace/research/cycle-sign-lion-one-state-audit/artifacts/C19_sign_lion_smoke_20260501T035800Z/run.jsonl`
- Raw summaries: `/workspace/research/cycle-sign-lion-one-state-audit/artifacts/C19_sign_lion_smoke_20260501T035800Z/trajectory_summaries.csv` and `/workspace/research/cycle-sign-lion-one-state-audit/artifacts/C19_sign_lion_smoke_20260501T035800Z/trajectory_summaries.json`
- Step logs: `/workspace/research/cycle-sign-lion-one-state-audit/artifacts/C19_sign_lion_smoke_20260501T035800Z/step_logs.csv`

## Commands

```bash
uv run --with torch --with scikit-learn --with datasets --with pillow --with numpy python -m py_compile /workspace/research/cycle-sign-lion-one-state-audit/sign_lion_one_state_audit.py
uv run --with torch --with scikit-learn --with datasets --with pillow --with numpy python /workspace/research/cycle-sign-lion-one-state-audit/sign_lion_one_state_audit.py --smoke --run-id C19_sign_lion_smoke_20260501T035800Z
```

## Method

- Model: fp32 `TinyMLP`, hidden `96` for sklearn digits and `128` for MNIST/Fashion-MNIST.
- Data: sklearn digits `256/128` cap; image tasks `256/128` cap from local HF Arrow directories.
- Horizon: digits `8` steps, image tasks `8` steps, batch `128`, eval every `4`, early AUC through `4` steps.
- Weight decay grid: `0.0`; WD=0 is the primary table below.
- Optimizers: AdamW, Adam, v-only AdamW, SGD+momentum, Nesterov, normalized momentum, sign momentum, and Lion-like one-state sign update.
- Persistent fp32 state accounting: Adam/AdamW `2 * params * 4`; one-state methods `1 * params * 4`; plain SGD `0` if enabled.

## Gate Table

Rule: Promote only if sign/Lion matches AdamW within 1% final loss or 0.5 pp accuracy on at least 2/3 tasks, beats tuned SGD/Nesterov and v-only at same/lower state, and is not worse than AdamW early AUC by more than 3%.

| task | pass | match_adamw | beat_ctrl | early_ok | sign_loss | adamw_loss | loss_gap | sign_acc | adamw_acc | acc_gap | early_gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mnist | yes | yes | yes | yes | 1.2658 | 1.5026 | -0.1575 | 0.6172 | 0.6172 | 0.0000 | -0.0569 |
| sklearn_digits | yes | yes | yes | yes | 0.8947 | 2.0618 | -0.5660 | 0.7734 | 0.4688 | 0.3047 | -0.0922 |

## Per-Task Winners

| task | metric | optimizer | lr | wd | value | state_B |
| --- | --- | --- | --- | --- | --- | --- |
| mnist | early_loss_auc | lion_like | 0.0100 | 0.0000 | 2.0571 | 473128.0000 |
| mnist | final_loss | lion_like | 0.0100 | 0.0000 | 1.2658 | 473128.0000 |
| mnist | final_acc | adam | 0.0030 | 0.0000 | 0.6172 | 946256.0000 |
| sklearn_digits | early_loss_auc | sign_momentum | 0.0100 | 0.0000 | 2.0466 | 66088.0000 |
| sklearn_digits | final_loss | sign_momentum | 0.0100 | 0.0000 | 0.8947 | 66088.0000 |
| sklearn_digits | final_acc | sign_momentum | 0.0100 | 0.0000 | 0.7734 | 66088.0000 |

## Best Optimizer Rows

| task | optimizer | loss_lr | loss_wd | final_loss | acc_lr | final_acc | auc_lr | early_auc | state_save | upd_norm | cos_grad |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mnist | adam | 0.0030 | 0.0000 | 1.5026 | 0.0030 | 0.6172 | 0.0030 | 2.1813 | 0.0000 | 0.5916 | 0.4717 |
| mnist | adamw | 0.0030 | 0.0000 | 1.5026 | 0.0030 | 0.6172 | 0.0030 | 2.1813 | 0.0000 | 0.5916 | 0.4717 |
| mnist | lion_like | 0.0100 | 0.0000 | 1.2658 | 0.0100 | 0.6172 | 0.0100 | 2.0571 | 0.5000 | 2.9089 | 0.3475 |
| mnist | nesterov | 0.1000 | 0.0000 | 2.2199 | 0.1000 | 0.0703 | 0.1000 | 2.2931 | 0.5000 | 0.1067 | 0.9186 |
| mnist | normalized_momentum | 0.1000 | 0.0000 | 2.2215 | 0.1000 | 0.0703 | 0.1000 | 2.2894 | 0.5000 | 0.1000 | 0.8511 |
| mnist | sgd_momentum | 0.1000 | 0.0000 | 2.2384 | 0.1000 | 0.0703 | 0.1000 | 2.2970 | 0.5000 | 0.0853 | 0.8494 |
| mnist | sign_momentum | 0.0100 | 0.0000 | 1.6047 | 0.0100 | 0.4062 | 0.0100 | 2.0679 | 0.5000 | 2.9040 | 0.2490 |
| mnist | vonly_adamw | 0.0030 | 0.0000 | 1.6383 | 0.0030 | 0.4609 | 0.0030 | 2.2752 | 0.5000 | 0.9942 | 0.5840 |
| sklearn_digits | adam | 0.0030 | 0.0000 | 2.0618 | 0.0030 | 0.4688 | 0.0030 | 2.2545 | 0.0000 | 0.2530 | 0.5559 |
| sklearn_digits | adamw | 0.0030 | 0.0000 | 2.0618 | 0.0030 | 0.4688 | 0.0030 | 2.2545 | 0.0000 | 0.2530 | 0.5559 |
| sklearn_digits | lion_like | 0.0100 | 0.0000 | 1.2620 | 0.0100 | 0.6719 | 0.0100 | 2.0820 | 0.5000 | 1.1635 | 0.5515 |
| sklearn_digits | nesterov | 0.1000 | 0.0000 | 2.2318 | 0.1000 | 0.2734 | 0.1000 | 2.2888 | 0.5000 | 0.0699 | 0.9017 |
| sklearn_digits | normalized_momentum | 0.1000 | 0.0000 | 2.1978 | 0.1000 | 0.2266 | 0.1000 | 2.2772 | 0.5000 | 0.1000 | 0.8286 |
| sklearn_digits | sgd_momentum | 0.1000 | 0.0000 | 2.2446 | 0.1000 | 0.2734 | 0.1000 | 2.2918 | 0.5000 | 0.0577 | 0.8303 |
| sklearn_digits | sign_momentum | 0.0100 | 0.0000 | 0.8947 | 0.0100 | 0.7734 | 0.0100 | 2.0466 | 0.5000 | 1.1639 | 0.4345 |
| sklearn_digits | vonly_adamw | 0.0030 | 0.0000 | 1.8766 | 0.0030 | 0.6484 | 0.0030 | 2.2428 | 0.5000 | 0.4292 | 0.6283 |

## Primary WD=0 Top Rows By Early AUC

| task | optimizer | lr | early_auc | final_loss | final_acc | nonfinite |
| --- | --- | --- | --- | --- | --- | --- |
| mnist | lion_like | 0.0100 | 2.0571 | 1.2658 | 0.6172 | 0.0000 |
| mnist | sign_momentum | 0.0100 | 2.0679 | 1.6047 | 0.4062 | 0.0000 |
| mnist | adam | 0.0030 | 2.1813 | 1.5026 | 0.6172 | 0.0000 |
| mnist | adamw | 0.0030 | 2.1813 | 1.5026 | 0.6172 | 0.0000 |
| mnist | sign_momentum | 0.0010 | 2.2623 | 2.0635 | 0.3125 | 0.0000 |
| mnist | lion_like | 0.0010 | 2.2626 | 2.0731 | 0.2734 | 0.0000 |
| mnist | vonly_adamw | 0.0030 | 2.2752 | 1.6383 | 0.4609 | 0.0000 |
| mnist | normalized_momentum | 0.1000 | 2.2894 | 2.2215 | 0.0703 | 0.0000 |
| mnist | nesterov | 0.1000 | 2.2931 | 2.2199 | 0.0703 | 0.0000 |
| mnist | sgd_momentum | 0.1000 | 2.2970 | 2.2384 | 0.0703 | 0.0000 |
| sklearn_digits | sign_momentum | 0.0100 | 2.0466 | 0.8947 | 0.7734 | 0.0000 |
| sklearn_digits | lion_like | 0.0100 | 2.0820 | 1.2620 | 0.6719 | 0.0000 |
| sklearn_digits | vonly_adamw | 0.0030 | 2.2428 | 1.8766 | 0.6484 | 0.0000 |
| sklearn_digits | adam | 0.0030 | 2.2545 | 2.0618 | 0.4688 | 0.0000 |
| sklearn_digits | adamw | 0.0030 | 2.2545 | 2.0618 | 0.4688 | 0.0000 |
| sklearn_digits | normalized_momentum | 0.1000 | 2.2772 | 2.1978 | 0.2266 | 0.0000 |
| sklearn_digits | sign_momentum | 0.0010 | 2.2844 | 2.2303 | 0.3047 | 0.0000 |
| sklearn_digits | lion_like | 0.0010 | 2.2852 | 2.2325 | 0.2734 | 0.0000 |
| sklearn_digits | nesterov | 0.1000 | 2.2888 | 2.2318 | 0.2734 | 0.0000 |
| sklearn_digits | sgd_momentum | 0.1000 | 2.2918 | 2.2446 | 0.2734 | 0.0000 |

## Primary WD=0 Top Rows By Final Loss

| task | optimizer | lr | final_loss | final_acc | early_auc | nonfinite |
| --- | --- | --- | --- | --- | --- | --- |
| mnist | lion_like | 0.0100 | 1.2658 | 0.6172 | 2.0571 | 0.0000 |
| mnist | adam | 0.0030 | 1.5026 | 0.6172 | 2.1813 | 0.0000 |
| mnist | adamw | 0.0030 | 1.5026 | 0.6172 | 2.1813 | 0.0000 |
| mnist | sign_momentum | 0.0100 | 1.6047 | 0.4062 | 2.0679 | 0.0000 |
| mnist | vonly_adamw | 0.0030 | 1.6383 | 0.4609 | 2.2752 | 0.0000 |
| mnist | sign_momentum | 0.0010 | 2.0635 | 0.3125 | 2.2623 | 0.0000 |
| mnist | lion_like | 0.0010 | 2.0731 | 0.2734 | 2.2626 | 0.0000 |
| mnist | nesterov | 0.1000 | 2.2199 | 0.0703 | 2.2931 | 0.0000 |
| mnist | normalized_momentum | 0.1000 | 2.2215 | 0.0703 | 2.2894 | 0.0000 |
| mnist | sgd_momentum | 0.1000 | 2.2384 | 0.0703 | 2.2970 | 0.0000 |
| sklearn_digits | sign_momentum | 0.0100 | 0.8947 | 0.7734 | 2.0466 | 0.0000 |
| sklearn_digits | lion_like | 0.0100 | 1.2620 | 0.6719 | 2.0820 | 0.0000 |
| sklearn_digits | vonly_adamw | 0.0030 | 1.8766 | 0.6484 | 2.2428 | 0.0000 |
| sklearn_digits | adam | 0.0030 | 2.0618 | 0.4688 | 2.2545 | 0.0000 |
| sklearn_digits | adamw | 0.0030 | 2.0618 | 0.4688 | 2.2545 | 0.0000 |
| sklearn_digits | normalized_momentum | 0.1000 | 2.1978 | 0.2266 | 2.2772 | 0.0000 |
| sklearn_digits | sign_momentum | 0.0010 | 2.2303 | 0.3047 | 2.2844 | 0.0000 |
| sklearn_digits | nesterov | 0.1000 | 2.2318 | 0.2734 | 2.2888 | 0.0000 |
| sklearn_digits | lion_like | 0.0010 | 2.2325 | 0.2734 | 2.2852 | 0.0000 |
| sklearn_digits | sgd_momentum | 0.1000 | 2.2446 | 0.2734 | 2.2918 | 0.0000 |

## Nonfinite And Runtime

- Nonfinite trajectories: `0/20`.
- Mean per-trajectory wall time: `0.0069` sec.
- Peak RSS: `843.2` MB.

## Negative And Null Findings

- Sign/Lion-like one-state variants are treated as positive controls, not novelty. Promotion requires clearing the gate above; failing any task-level condition is a stop signal for this baseline lane.

## Limitations

- This is a compact fast-lane CPU probe with small MLPs, short horizons, and small image subsets; it is not a convergence benchmark.
- Hyperparameter grids are intentionally cheap. A method just outside the LR grid could be under-ranked.
- The Lion-like variant uses one persistent momentum tensor and decoupled weight decay; it is labeled Lion-like to avoid overclaiming exact parity with every official implementation detail.
- Early AUC is based on periodic evaluation points, not every step.
