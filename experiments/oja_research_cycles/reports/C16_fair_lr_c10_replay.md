# C16 Fair-LR C10 Replay

## Summary
Run ID: `C16_fair_lr_c10_replay_20260501T000000Z`. C10-like sklearn-digits replay over `560` trajectories, seeds `0,1,2,3,4,5,6,7,8,9`, CPU, elapsed `21.79` sec, peak RSS `793.7` MB.
Gate: C10 all-vonly/momentum result is an under-tuned-Adam artifact; stop.

## Changed Paths

- `/workspace/research/cycle-fair-lr-c10-replay/fair_lr_c10_replay.py`
- `/workspace/research/cycle-fair-lr-c10-replay/C16_smoke.md`
- `/workspace/reports/C16_fair_lr_c10_replay.md`
- `/workspace/research/cycle-fair-lr-c10-replay/artifacts/C16_fair_lr_c10_replay_20260501T000000Z`

## Commands Run

```bash
uv run --with torch --with scikit-learn --with numpy python -m py_compile /workspace/research/cycle-fair-lr-c10-replay/fair_lr_c10_replay.py
uv run --with torch --with scikit-learn --with numpy python /workspace/research/cycle-fair-lr-c10-replay/fair_lr_c10_replay.py --run-id C16_smoke_20260501T000000Z --smoke --seeds 0 --weight-decays 0 --include-adam-lr-0.03 --output-dir /workspace/research/cycle-fair-lr-c10-replay/artifacts --report-path /workspace/research/cycle-fair-lr-c10-replay/C16_smoke.md
uv run --with torch --with scikit-learn --with numpy python -m py_compile /workspace/research/cycle-fair-lr-c10-replay/fair_lr_c10_replay.py
uv run --with torch --with scikit-learn --with numpy python /workspace/research/cycle-fair-lr-c10-replay/fair_lr_c10_replay.py --run-id C16_fair_lr_c10_replay_20260501T000000Z --seeds 0,1,2,3,4,5,6,7,8,9 --weight-decays 0,0.01 --include-adam-lr-0.03 --output-dir /workspace/research/cycle-fair-lr-c10-replay/artifacts --report-path /workspace/reports/C16_fair_lr_c10_replay.md
```

The first smoke attempt used the same smoke command and failed before training because argparse treated the dot in `--include-adam-lr-0.03` as part of the destination name. The parser destination was fixed, the partial smoke artifact directory was removed, and the smoke command above then completed successfully.

## Method

- Dataset/model: `sklearn.datasets.load_digits`, fp32 pixels divided by 16, `TinyMLP(64,128,64,10)`.
- Split/horizon: stratified `1200/400`, batch `64`, `16` Adam calibration steps at lr `0.001`, then `80` post-start steps and early window `20`.
- Optimizers: full `adam`/`adamw`, `adamw_vonly`, `adam_momentum_only`, `sgd`, `sgd_momentum`, `normalized_momentum`, and `sign_momentum`.
- LR grids: Adam-family `0.001,0.003,0.01` plus `0.03` when enabled; momentum/normalized `0.03,0.1,0.3`; sign `0.0003,0.001,0.003,0.01`.
- Metrics: point-mean early eval-loss AUC through the early window, final eval loss/accuracy, persistent fp32 optimizer-state bytes, nonfinite count, and trajectory wall time.

## Gate Assessment

| wd | seeds | early_full_wins | final_full_wins | early_rate | final_rate | pass |
| --- | --- | --- | --- | --- | --- | --- |
| 0.0000 | 10 | 10 | 4 | 1.0000 | 0.4000 | True |

## Primary WD=0 Top Configs By Early AUC

| optimizer | family | lr | early_auc | final_loss | final_acc | state_bytes | nonfinite |
| --- | --- | --- | --- | --- | --- | --- | --- |
| adam | full_adam | 0.0300 | 0.9052 | 0.2208 | 0.9367 | 137808.0000 | 0 |
| adamw | full_adam | 0.0300 | 0.9052 | 0.2208 | 0.9367 | 137808.0000 | 0 |
| adam | full_adam | 0.0100 | 0.9546 | 0.1703 | 0.9465 | 137808.0000 | 0 |
| adamw | full_adam | 0.0100 | 0.9546 | 0.1703 | 0.9465 | 137808.0000 | 0 |
| sign_momentum | sign_lion_like | 0.0100 | 0.9906 | 0.3061 | 0.9210 | 68904.0000 | 0 |
| normalized_momentum | normalized_momentum | 0.3000 | 1.2882 | 0.2707 | 0.9193 | 68904.0000 | 0 |
| sgd_momentum | sgd_momentum | 0.3000 | 1.3642 | 0.4053 | 0.8880 | 68904.0000 | 0 |
| adamw_vonly | vonly | 0.0030 | 1.4520 | 0.2411 | 0.9342 | 68904.0000 | 0 |
| sign_momentum | sign_lion_like | 0.0030 | 1.4606 | 0.2128 | 0.9350 | 68904.0000 | 0 |
| adam | full_adam | 0.0030 | 1.5957 | 0.2204 | 0.9360 | 137808.0000 | 0 |
| adamw | full_adam | 0.0030 | 1.5957 | 0.2204 | 0.9360 | 137808.0000 | 0 |
| adamw_vonly | vonly | 0.0100 | 1.6245 | 0.2579 | 0.9202 | 68904.0000 | 0 |

## Primary WD=0 Top Configs By Final Loss

| optimizer | family | lr | early_auc | final_loss | final_acc | state_bytes | nonfinite |
| --- | --- | --- | --- | --- | --- | --- | --- |
| adam | full_adam | 0.0100 | 0.9546 | 0.1703 | 0.9465 | 137808.0000 | 0 |
| adamw | full_adam | 0.0100 | 0.9546 | 0.1703 | 0.9465 | 137808.0000 | 0 |
| sign_momentum | sign_lion_like | 0.0030 | 1.4606 | 0.2128 | 0.9350 | 68904.0000 | 0 |
| adam | full_adam | 0.0030 | 1.5957 | 0.2204 | 0.9360 | 137808.0000 | 0 |
| adamw | full_adam | 0.0030 | 1.5957 | 0.2204 | 0.9360 | 137808.0000 | 0 |
| adam | full_adam | 0.0300 | 0.9052 | 0.2208 | 0.9367 | 137808.0000 | 0 |
| adamw | full_adam | 0.0300 | 0.9052 | 0.2208 | 0.9367 | 137808.0000 | 0 |
| sgd_momentum | sgd_momentum | 0.1000 | 1.6563 | 0.2299 | 0.9262 | 68904.0000 | 0 |
| adamw_vonly | vonly | 0.0030 | 1.4520 | 0.2411 | 0.9342 | 68904.0000 | 0 |
| adamw_vonly | vonly | 0.0100 | 1.6245 | 0.2579 | 0.9202 | 68904.0000 | 0 |
| normalized_momentum | normalized_momentum | 0.3000 | 1.2882 | 0.2707 | 0.9193 | 68904.0000 | 0 |
| sign_momentum | sign_lion_like | 0.0100 | 0.9906 | 0.3061 | 0.9210 | 68904.0000 | 0 |

## Per-Seed Winners At WD=0

Early AUC winners:

| seed | optimizer | family | lr | early_auc | final_loss | final_acc | state_bytes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | adam | full_adam | 0.0100 | 0.9711 | 0.1937 | 0.9500 | 137808 |
| 1 | adam | full_adam | 0.0300 | 0.8378 | 0.2090 | 0.9475 | 137808 |
| 2 | adam | full_adam | 0.0300 | 0.8782 | 0.1949 | 0.9425 | 137808 |
| 3 | adam | full_adam | 0.0100 | 0.9509 | 0.1257 | 0.9650 | 137808 |
| 4 | adam | full_adam | 0.0300 | 0.9565 | 0.2294 | 0.9250 | 137808 |
| 5 | adam | full_adam | 0.0300 | 0.7982 | 0.1581 | 0.9575 | 137808 |
| 6 | adam | full_adam | 0.0300 | 0.8742 | 0.2924 | 0.9275 | 137808 |
| 7 | adam | full_adam | 0.0300 | 0.9030 | 0.3209 | 0.9125 | 137808 |
| 8 | adam | full_adam | 0.0300 | 0.9752 | 0.3046 | 0.9025 | 137808 |
| 9 | adam | full_adam | 0.0300 | 0.8817 | 0.1269 | 0.9675 | 137808 |

Final loss winners:

| seed | optimizer | family | lr | early_auc | final_loss | final_acc | state_bytes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | sgd_momentum | sgd_momentum | 0.1000 | 1.6785 | 0.1464 | 0.9600 | 68904 |
| 1 | adamw_vonly | vonly | 0.0100 | 1.5849 | 0.1673 | 0.9600 | 68904 |
| 2 | sgd_momentum | sgd_momentum | 0.1000 | 1.6669 | 0.1719 | 0.9450 | 68904 |
| 3 | adam | full_adam | 0.0100 | 0.9509 | 0.1257 | 0.9650 | 137808 |
| 4 | sign_momentum | sign_lion_like | 0.0100 | 1.0613 | 0.2014 | 0.9475 | 68904 |
| 5 | adam | full_adam | 0.0100 | 0.9327 | 0.0967 | 0.9700 | 137808 |
| 6 | adam | full_adam | 0.0100 | 0.9303 | 0.1654 | 0.9375 | 137808 |
| 7 | adamw_vonly | vonly | 0.0100 | 1.5594 | 0.1889 | 0.9275 | 68904 |
| 8 | adamw_vonly | vonly | 0.0100 | 1.5990 | 0.1904 | 0.9450 | 68904 |
| 9 | adam | full_adam | 0.0300 | 0.8817 | 0.1269 | 0.9675 | 137808 |

## WD Sweep Check

| wd | optimizer | family | lr | early_auc | final_loss | final_acc | state_bytes | nonfinite |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0000 | adam | full_adam | 0.0300 | 0.9052 | 0.2208 | 0.9367 | 137808.0000 | 0 |
| 0.0000 | adamw | full_adam | 0.0300 | 0.9052 | 0.2208 | 0.9367 | 137808.0000 | 0 |
| 0.0000 | adam | full_adam | 0.0100 | 0.9546 | 0.1703 | 0.9465 | 137808.0000 | 0 |
| 0.0000 | adamw | full_adam | 0.0100 | 0.9546 | 0.1703 | 0.9465 | 137808.0000 | 0 |
| 0.0000 | sign_momentum | sign_lion_like | 0.0100 | 0.9906 | 0.3061 | 0.9210 | 68904.0000 | 0 |
| 0.0000 | normalized_momentum | normalized_momentum | 0.3000 | 1.2882 | 0.2707 | 0.9193 | 68904.0000 | 0 |
| 0.0000 | sgd_momentum | sgd_momentum | 0.3000 | 1.3642 | 0.4053 | 0.8880 | 68904.0000 | 0 |
| 0.0000 | adamw_vonly | vonly | 0.0030 | 1.4520 | 0.2411 | 0.9342 | 68904.0000 | 0 |
| 0.0000 | sign_momentum | sign_lion_like | 0.0030 | 1.4606 | 0.2128 | 0.9350 | 68904.0000 | 0 |
| 0.0000 | adam | full_adam | 0.0030 | 1.5957 | 0.2204 | 0.9360 | 137808.0000 | 0 |
| 0.0000 | adamw | full_adam | 0.0030 | 1.5957 | 0.2204 | 0.9360 | 137808.0000 | 0 |
| 0.0000 | adamw_vonly | vonly | 0.0100 | 1.6245 | 0.2579 | 0.9202 | 68904.0000 | 0 |
| 0.0000 | sgd_momentum | sgd_momentum | 0.1000 | 1.6563 | 0.2299 | 0.9262 | 68904.0000 | 0 |
| 0.0000 | sgd | sgd | 0.3000 | 1.8630 | 0.3649 | 0.8865 | 0.0000 | 0 |
| 0.0000 | normalized_momentum | normalized_momentum | 0.1000 | 1.8806 | 0.3205 | 0.9028 | 68904.0000 | 0 |
| 0.0000 | adamw_vonly | vonly | 0.0010 | 1.9142 | 0.4685 | 0.9022 | 68904.0000 | 0 |
| 0.0000 | adam_momentum_only | momentum_only | 0.3000 | 1.9615 | 0.3085 | 0.9093 | 68904.0000 | 0 |
| 0.0000 | sign_momentum | sign_lion_like | 0.0010 | 1.9678 | 0.3735 | 0.9043 | 68904.0000 | 0 |
| 0.0000 | adam | full_adam | 0.0010 | 2.0072 | 0.5239 | 0.8872 | 137808.0000 | 0 |
| 0.0000 | adamw | full_adam | 0.0010 | 2.0072 | 0.5239 | 0.8872 | 137808.0000 | 0 |
| 0.0000 | sgd_momentum | sgd_momentum | 0.0300 | 2.0566 | 0.3335 | 0.9017 | 68904.0000 | 0 |
| 0.0000 | normalized_momentum | normalized_momentum | 0.0300 | 2.0962 | 1.2899 | 0.7910 | 68904.0000 | 0 |
| 0.0000 | sgd | sgd | 0.1000 | 2.0983 | 0.9552 | 0.8222 | 0.0000 | 0 |
| 0.0000 | adam_momentum_only | momentum_only | 0.1000 | 2.1122 | 1.0909 | 0.8033 | 68904.0000 | 0 |

WD=0.01 top configs by early AUC:

| wd | optimizer | family | lr | early_auc | final_loss | final_acc | state_bytes | nonfinite |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0100 | adamw | full_adam | 0.0300 | 0.9039 | 0.1990 | 0.9422 | 137808 | 0 |
| 0.0100 | adam | full_adam | 0.0300 | 0.9226 | 0.2854 | 0.9218 | 137808 | 0 |
| 0.0100 | adamw | full_adam | 0.0100 | 0.9550 | 0.1691 | 0.9485 | 137808 | 0 |
| 0.0100 | sign_momentum | sign_lion_like | 0.0100 | 0.9910 | 0.2763 | 0.9285 | 68904 | 0 |
| 0.0100 | adam | full_adam | 0.0100 | 1.0006 | 0.2562 | 0.9330 | 137808 | 0 |
| 0.0100 | normalized_momentum | normalized_momentum | 0.3000 | 1.3152 | 0.2753 | 0.9140 | 68904 | 0 |
| 0.0100 | sgd_momentum | sgd_momentum | 0.3000 | 1.3971 | 0.3993 | 0.8665 | 68904 | 0 |
| 0.0100 | adamw_vonly | vonly | 0.0030 | 1.4523 | 0.2423 | 0.9332 | 68904 | 0 |

At WD=0.01, full Adam-family wins early AUC on `9/10` seeds and final loss on `6/10` seeds. This keeps the WD sensitivity aligned with the primary WD=0 gate rather than reversing it.

## Runtime And Artifacts

- Nonfinite trajectories: `0` / `560`.
- Results JSON: `/workspace/research/cycle-fair-lr-c10-replay/artifacts/C16_fair_lr_c10_replay_20260501T000000Z/C16_fair_lr_c10_replay_20260501T000000Z_results.json`
- Seed summary CSV: `/workspace/research/cycle-fair-lr-c10-replay/artifacts/C16_fair_lr_c10_replay_20260501T000000Z/C16_fair_lr_c10_replay_20260501T000000Z_seed_summary.csv`
- Config means CSV: `/workspace/research/cycle-fair-lr-c10-replay/artifacts/C16_fair_lr_c10_replay_20260501T000000Z/C16_fair_lr_c10_replay_20260501T000000Z_config_means.csv`
- Per-seed winners CSV: `/workspace/research/cycle-fair-lr-c10-replay/artifacts/C16_fair_lr_c10_replay_20260501T000000Z/C16_fair_lr_c10_replay_20260501T000000Z_winners.csv`
- Step CSV: `/workspace/research/cycle-fair-lr-c10-replay/artifacts/C16_fair_lr_c10_replay_20260501T000000Z/C16_fair_lr_c10_replay_20260501T000000Z_steps.csv`
- JSONL log: `/workspace/research/cycle-fair-lr-c10-replay/artifacts/C16_fair_lr_c10_replay_20260501T000000Z/C16_fair_lr_c10_replay_20260501T000000Z.jsonl`

## Analysis

Full Adam/AdamW wins at least one primary metric on >=80% of WD=0 seeds under the fair Adam-family LR grid, so the C10 all-vonly/momentum interpretation should be closed as an under-tuned-Adam artifact for this setup.

## Limitations

- This is a CPU sklearn-digits replay, not a larger dataset or architecture.
- The 0.03 Adam-family LR is included only as a stability-checked extra grid point, not as a separately tuned schedule.
- Weight decay 0.01 is a cheap sensitivity check; the primary gate is WD=0.
- Single run uses deterministic CPU paths and matched minibatches, but it is still a small benchmark-style probe.
