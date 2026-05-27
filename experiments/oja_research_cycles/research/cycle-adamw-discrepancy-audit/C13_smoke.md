# C13 Adam-vs-AdamW Discrepancy Audit

## Summary
Run ID: `C13_smoke`. Controlled sklearn-digits factorial replay over `28` trajectories, seeds `0`, CPU, elapsed `1.62` sec.
Gate: smallest observed single-factor candidates are ranked by matched-pair flips; `model_style` had 0 simple->full-Adam early-AUC flips over 0 matched pairs.

## Changed Paths

- `/workspace/research/cycle-adamw-discrepancy-audit/adamw_discrepancy_audit.py`
- `/workspace/research/cycle-adamw-discrepancy-audit/C13_smoke.md`
- `/workspace/research/cycle-adamw-discrepancy-audit/artifacts/C13_smoke`

## Commands Run

```bash
uv run --with torch --with scikit-learn --with numpy python -m py_compile /workspace/research/cycle-adamw-discrepancy-audit/adamw_discrepancy_audit.py
uv run --with torch --with scikit-learn --with numpy python /workspace/research/cycle-adamw-discrepancy-audit/adamw_discrepancy_audit.py --run-id C13_smoke --seeds 0 --output-dir /workspace/research/cycle-adamw-discrepancy-audit/artifacts --report-path /workspace/research/cycle-adamw-discrepancy-audit/C13_smoke.md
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
| C10-like | early_auc_c10_mean | adam_vonly | vonly | 0.0010 | 1.9240 | 0.4483 | 0.9025 | 68904.0000 |
| C10-like | early_auc_c11_trap | adam_vonly | vonly | 0.0010 | 1.9251 | 0.4483 | 0.9025 | 68904.0000 |
| C10-like | final_loss | sgd_momentum | sgd_momentum | 0.0500 | 0.3669 | 0.3669 | 0.8900 | 68904.0000 |
| C10-like | final_acc | adam_vonly | vonly | 0.0010 | 0.9025 | 0.4483 | 0.9025 | 68904.0000 |
| C11-like | early_auc_c10_mean | adam | full_adam | 0.0100 | 0.7519 | 0.0893 | 0.9777 | 132176.0000 |
| C11-like | early_auc_c11_trap | adam | full_adam | 0.0100 | 0.6326 | 0.0893 | 0.9777 | 132176.0000 |
| C11-like | final_loss | adam | full_adam | 0.0100 | 0.0893 | 0.0893 | 0.9777 | 132176.0000 |
| C11-like | final_acc | adam | full_adam | 0.0100 | 0.9777 | 0.0893 | 0.9777 | 132176.0000 |

## C10-Like Top Configs By C11 Early AUC

| optimizer | family | lr | early_auc | final_loss | final_acc | state_bytes |
| --- | --- | --- | --- | --- | --- | --- |
| adam_vonly | vonly | 0.0010 | 1.9251 | 0.4483 | 0.9025 | 68904.0000 |
| sign_momentum | sign_momentum | 0.0010 | 1.9792 | 0.4281 | 0.8475 | 68904.0000 |
| sgd_momentum | sgd_momentum | 0.0500 | 1.9845 | 0.3669 | 0.8900 | 68904.0000 |
| adam | full_adam | 0.0010 | 2.0201 | 0.5071 | 0.8725 | 137808.0000 |
| adamw | full_adam | 0.0010 | 2.0201 | 0.5071 | 0.8725 | 137808.0000 |
| normalized_momentum | normalized_momentum | 0.0500 | 2.0526 | 0.7585 | 0.8550 | 68904.0000 |
| adam_momentum_only | adam_momentum_only | 0.0500 | 2.1528 | 1.8229 | 0.6300 | 68904.0000 |

## C11-Like Top Configs By C11 Early AUC

| optimizer | family | lr | early_auc | final_loss | final_acc | state_bytes |
| --- | --- | --- | --- | --- | --- | --- |
| adam | full_adam | 0.0100 | 0.6326 | 0.0893 | 0.9777 | 132176.0000 |
| adamw | full_adam | 0.0100 | 0.6326 | 0.0893 | 0.9777 | 132176.0000 |
| normalized_momentum | normalized_momentum | 0.3000 | 0.9906 | 0.3031 | 0.9164 | 66088.0000 |
| adam_vonly | vonly | 0.0100 | 0.9981 | 0.1471 | 0.9471 | 66088.0000 |
| sign_momentum | sign_momentum | 0.0030 | 1.1225 | 0.1413 | 0.9554 | 66088.0000 |
| adam_vonly | vonly | 0.0030 | 1.1429 | 0.1726 | 0.9471 | 66088.0000 |
| adam | full_adam | 0.0030 | 1.2603 | 0.1512 | 0.9526 | 132176.0000 |
| adamw | full_adam | 0.0030 | 1.2603 | 0.1512 | 0.9526 | 132176.0000 |

## Paired Factor Attribution

Matched pairs differ in exactly one factor; values are C10-side to C11-side for each factor.

| metric | factor | pairs | flips | simple_to_adam | adam_to_simple | flip_rate |
| --- | --- | --- | --- | --- | --- | --- |
| early_auc_c11_trap | model_style | 0 | 0 | 0 | 0 | nan |
| early_auc_c11_trap | split_style | 0 | 0 | 0 | 0 | nan |
| early_auc_c11_trap | warm_start | 0 | 0 | 0 | 0 | nan |
| early_auc_c11_trap | horizon_style | 0 | 0 | 0 | 0 | nan |
| early_auc_c11_trap | lr_grid | 0 | 0 | 0 | 0 | nan |
| early_auc_c11_trap | weight_decay | 0 | 0 | 0 | 0 | nan |

Final-loss attribution:

| metric | factor | pairs | flips | simple_to_adam | adam_to_simple | flip_rate |
| --- | --- | --- | --- | --- | --- | --- |
| final_loss | model_style | 0 | 0 | 0 | 0 | nan |
| final_loss | split_style | 0 | 0 | 0 | 0 | nan |
| final_loss | warm_start | 0 | 0 | 0 | 0 | nan |
| final_loss | horizon_style | 0 | 0 | 0 | 0 | nan |
| final_loss | lr_grid | 0 | 0 | 0 | 0 | nan |
| final_loss | weight_decay | 0 | 0 | 0 | 0 | nan |

## Adam vs AdamW Check

| cell | lr | early_delta | loss_delta |
| --- | --- | --- | --- |
| mc10_sc10_warm_hc10_lrc10_wd0 | 0.0010 | 0.0000 | 0.0000 |
| mc11_sc11_cold_hc11_lrc11_wd0 | 0.0010 | 0.0000 | 0.0000 |
| mc11_sc11_cold_hc11_lrc11_wd0 | 0.0030 | 0.0000 | 0.0000 |
| mc11_sc11_cold_hc11_lrc11_wd0 | 0.0100 | 0.0000 | 0.0000 |

## Artifacts

- Results JSON: `/workspace/research/cycle-adamw-discrepancy-audit/artifacts/C13_smoke/C13_smoke_results.json`
- Per-config CSV: `/workspace/research/cycle-adamw-discrepancy-audit/artifacts/C13_smoke/C13_smoke_config_means.csv`
- Best-by-cell CSV: `/workspace/research/cycle-adamw-discrepancy-audit/artifacts/C13_smoke/C13_smoke_best_by_cell.csv`
- Attribution CSV: `/workspace/research/cycle-adamw-discrepancy-audit/artifacts/C13_smoke/C13_smoke_attribution.csv`
- Step CSV: `/workspace/research/cycle-adamw-discrepancy-audit/artifacts/C13_smoke/C13_smoke_steps.csv`
- JSONL log: `/workspace/research/cycle-adamw-discrepancy-audit/artifacts/C13_smoke/C13_smoke.jsonl`

## Limitations

- This is a CPU sklearn-digits replay, not C12's cross-task benchmark.
- Weight decay 0.01 is a small audit setting, not tuned for each optimizer.
- Single-factor attribution counts matched winner-family flips; interactions can still matter when two factors change together.
- Seeds are enough for a discrepancy audit but not for a final optimizer ranking claim.

## Recommended Next Step

Promote only the smallest flip candidate above to a tighter paired replay with more seeds and the same LR budget per family.
