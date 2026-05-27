# C13 Adam-vs-AdamW Discrepancy Audit

## Summary
Run ID: `C13_adamw_discrepancy_audit_20260501T000000Z`. Controlled sklearn-digits factorial replay over `2688` trajectories, seeds `0,1,2`, CPU, elapsed `110.02` sec.
Gate: smallest observed single-factor candidates are ranked by matched-pair flips; `lr_grid` had 32 simple->full-Adam early-AUC flips over 32 matched pairs.

## Changed Paths

- `/workspace/research/cycle-adamw-discrepancy-audit/adamw_discrepancy_audit.py`
- `/workspace/reports/C13_adamw_discrepancy_audit.md`
- `/workspace/research/cycle-adamw-discrepancy-audit/artifacts/C13_adamw_discrepancy_audit_20260501T000000Z`

## Commands Run

```bash
uv run --with torch --with scikit-learn --with numpy python -m py_compile /workspace/research/cycle-adamw-discrepancy-audit/adamw_discrepancy_audit.py
uv run --with torch --with scikit-learn --with numpy python /workspace/research/cycle-adamw-discrepancy-audit/adamw_discrepancy_audit.py --run-id C13_adamw_discrepancy_audit_20260501T000000Z --seeds 0,1,2 --output-dir /workspace/research/cycle-adamw-discrepancy-audit/artifacts --report-path /workspace/reports/C13_adamw_discrepancy_audit.md
```

## Factor Definitions

- Task: sklearn digits only.
- C10 model/split/horizon: `TinyMLP(64,128,64,10)`, stratified 1200/400 split, 80 post-start steps, batch 64, eval every step, early window 20 steps.
- C11 model/split/horizon: `TinyMLP(64,96,96,10)`, stratified 1400/359 split, 120 steps, batch 128, eval every 10 steps, early window 40 steps.
- Warm-start: 16 Adam calibration steps at lr 0.001; Adam-family variants inherit matching `m`/`v` state, and momentum controls inherit the calibration first-moment buffer.
- LR grid C10: Adam-family lr 0.001, momentum lr/norm 0.05, sign lr 0.001. LR grid C11: Adam-family 0.001/0.003/0.01, momentum/norm 0.03/0.1/0.3, sign 0.0003/0.001/0.003.
- Weight decay: 0 or 0.01. `adam` uses coupled L2; `adamw`, `vonly`, `momentum_only`, normalized, and sign controls use decoupled decay.
- Metrics: `early_auc_c10_mean` is the mean of available eval losses through the early window; `early_auc_c11_trap` is trapezoid-normalized eval-loss AUC through the same horizon style's early window.

## Anchor Winners

| anchor | metric | winner | family | lr | metric_mean | final_loss | final_acc | state_bytes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C10-like | early_auc_c10_mean | adam_vonly | vonly | 0.0010 | 1.9202 | 0.4781 | 0.8858 | 68904.0000 |
| C10-like | early_auc_c11_trap | adam_vonly | vonly | 0.0010 | 1.9218 | 0.4781 | 0.8858 | 68904.0000 |
| C10-like | final_loss | sgd_momentum | sgd_momentum | 0.0500 | 0.3046 | 0.3046 | 0.9075 | 68904.0000 |
| C10-like | final_acc | sgd_momentum | sgd_momentum | 0.0500 | 0.9075 | 0.3046 | 0.9075 | 68904.0000 |
| C11-like | early_auc_c10_mean | adam | full_adam | 0.0100 | 0.7740 | 0.1305 | 0.9582 | 132176.0000 |
| C11-like | early_auc_c11_trap | adam | full_adam | 0.0100 | 0.6534 | 0.1305 | 0.9582 | 132176.0000 |
| C11-like | final_loss | adam | full_adam | 0.0100 | 0.1305 | 0.1305 | 0.9582 | 132176.0000 |
| C11-like | final_acc | adam | full_adam | 0.0100 | 0.9582 | 0.1305 | 0.9582 | 132176.0000 |

## C10-Like Top Configs By C11 Early AUC

| optimizer | family | lr | early_auc | final_loss | final_acc | state_bytes |
| --- | --- | --- | --- | --- | --- | --- |
| adam_vonly | vonly | 0.0010 | 1.9218 | 0.4781 | 0.8858 | 68904.0000 |
| sgd_momentum | sgd_momentum | 0.0500 | 1.9736 | 0.3046 | 0.9075 | 68904.0000 |
| sign_momentum | sign_momentum | 0.0010 | 1.9740 | 0.4241 | 0.8675 | 68904.0000 |
| adam | full_adam | 0.0010 | 2.0155 | 0.5198 | 0.8858 | 137808.0000 |
| adamw | full_adam | 0.0010 | 2.0155 | 0.5198 | 0.8858 | 137808.0000 |
| normalized_momentum | normalized_momentum | 0.0500 | 2.0478 | 0.7401 | 0.8575 | 68904.0000 |
| adam_momentum_only | adam_momentum_only | 0.0500 | 2.1467 | 1.8101 | 0.7125 | 68904.0000 |

## C11-Like Top Configs By C11 Early AUC

| optimizer | family | lr | early_auc | final_loss | final_acc | state_bytes |
| --- | --- | --- | --- | --- | --- | --- |
| adam | full_adam | 0.0100 | 0.6534 | 0.1305 | 0.9582 | 132176.0000 |
| adamw | full_adam | 0.0100 | 0.6534 | 0.1305 | 0.9582 | 132176.0000 |
| normalized_momentum | normalized_momentum | 0.3000 | 0.9785 | 0.1989 | 0.9415 | 66088.0000 |
| adam_vonly | vonly | 0.0100 | 1.0349 | 0.2668 | 0.9118 | 66088.0000 |
| sign_momentum | sign_momentum | 0.0030 | 1.1238 | 0.1544 | 0.9545 | 66088.0000 |
| adam_vonly | vonly | 0.0030 | 1.1476 | 0.1745 | 0.9545 | 66088.0000 |
| sgd_momentum | sgd_momentum | 0.3000 | 1.1976 | 0.1823 | 0.9489 | 66088.0000 |
| adam | full_adam | 0.0030 | 1.2554 | 0.1551 | 0.9489 | 132176.0000 |

## Paired Factor Attribution

Matched pairs differ in exactly one factor; values are C10-side to C11-side for each factor.

| metric | factor | pairs | flips | simple_to_adam | adam_to_simple | flip_rate |
| --- | --- | --- | --- | --- | --- | --- |
| early_auc_c11_trap | model_style | 32 | 2 | 0 | 0 | 0.0625 |
| early_auc_c11_trap | split_style | 32 | 0 | 0 | 0 | 0.0000 |
| early_auc_c11_trap | warm_start | 32 | 6 | 0 | 0 | 0.1875 |
| early_auc_c11_trap | horizon_style | 32 | 6 | 0 | 0 | 0.1875 |
| early_auc_c11_trap | lr_grid | 32 | 32 | 32 | 0 | 1.0000 |
| early_auc_c11_trap | weight_decay | 32 | 2 | 0 | 0 | 0.0625 |

Final-loss attribution:

| metric | factor | pairs | flips | simple_to_adam | adam_to_simple | flip_rate |
| --- | --- | --- | --- | --- | --- | --- |
| final_loss | model_style | 32 | 5 | 2 | 3 | 0.1562 |
| final_loss | split_style | 32 | 5 | 4 | 1 | 0.1562 |
| final_loss | warm_start | 32 | 3 | 2 | 1 | 0.0938 |
| final_loss | horizon_style | 32 | 11 | 3 | 0 | 0.3438 |
| final_loss | lr_grid | 32 | 32 | 23 | 0 | 1.0000 |
| final_loss | weight_decay | 32 | 17 | 0 | 9 | 0.5312 |

## Adam vs AdamW Check

| cell | lr | early_delta | loss_delta |
| --- | --- | --- | --- |
| mc10_sc10_cold_hc10_lrc10_wd0 | 0.0010 | 0.0000 | 0.0000 |
| mc10_sc10_cold_hc10_lrc11_wd0 | 0.0010 | 0.0000 | 0.0000 |
| mc10_sc10_cold_hc10_lrc11_wd0 | 0.0030 | 0.0000 | 0.0000 |
| mc10_sc10_cold_hc10_lrc11_wd0 | 0.0100 | 0.0000 | 0.0000 |
| mc10_sc10_cold_hc11_lrc10_wd0 | 0.0010 | 0.0000 | 0.0000 |
| mc10_sc10_cold_hc11_lrc11_wd0 | 0.0010 | 0.0000 | 0.0000 |
| mc10_sc10_cold_hc11_lrc11_wd0 | 0.0030 | 0.0000 | 0.0000 |
| mc10_sc10_cold_hc11_lrc11_wd0 | 0.0100 | 0.0000 | 0.0000 |

## Artifacts

- Results JSON: `/workspace/research/cycle-adamw-discrepancy-audit/artifacts/C13_adamw_discrepancy_audit_20260501T000000Z/C13_adamw_discrepancy_audit_20260501T000000Z_results.json`
- Per-config CSV: `/workspace/research/cycle-adamw-discrepancy-audit/artifacts/C13_adamw_discrepancy_audit_20260501T000000Z/C13_adamw_discrepancy_audit_20260501T000000Z_config_means.csv`
- Best-by-cell CSV: `/workspace/research/cycle-adamw-discrepancy-audit/artifacts/C13_adamw_discrepancy_audit_20260501T000000Z/C13_adamw_discrepancy_audit_20260501T000000Z_best_by_cell.csv`
- Attribution CSV: `/workspace/research/cycle-adamw-discrepancy-audit/artifacts/C13_adamw_discrepancy_audit_20260501T000000Z/C13_adamw_discrepancy_audit_20260501T000000Z_attribution.csv`
- Step CSV: `/workspace/research/cycle-adamw-discrepancy-audit/artifacts/C13_adamw_discrepancy_audit_20260501T000000Z/C13_adamw_discrepancy_audit_20260501T000000Z_steps.csv`
- JSONL log: `/workspace/research/cycle-adamw-discrepancy-audit/artifacts/C13_adamw_discrepancy_audit_20260501T000000Z/C13_adamw_discrepancy_audit_20260501T000000Z.jsonl`

## Limitations

- This is a CPU sklearn-digits replay, not C12's cross-task benchmark.
- Weight decay 0.01 is a small audit setting, not tuned for each optimizer.
- Single-factor attribution counts matched winner-family flips; interactions can still matter when two factors change together.
- Seeds are enough for a discrepancy audit but not for a final optimizer ranking claim.

## Recommended Next Step

Promote only the smallest flip candidate above to a tighter paired replay with more seeds and the same LR budget per family.
