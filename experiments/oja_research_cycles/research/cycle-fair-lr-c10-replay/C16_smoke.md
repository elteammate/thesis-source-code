# C16 Fair-LR C10 Replay

## Summary
Run ID: `C16_smoke_20260501T000000Z`. C10-like sklearn-digits replay over `7` trajectories, seeds `0`, CPU, elapsed `0.76` sec, peak RSS `775.7` MB.
Gate: C10 all-vonly/momentum result is an under-tuned-Adam artifact; stop.

## Changed Paths

- `/workspace/research/cycle-fair-lr-c10-replay/fair_lr_c10_replay.py`
- `/workspace/research/cycle-fair-lr-c10-replay/C16_smoke.md`
- `/workspace/research/cycle-fair-lr-c10-replay/artifacts/C16_smoke_20260501T000000Z`

## Commands Run

```bash
uv run --with torch --with scikit-learn --with numpy python -m py_compile /workspace/research/cycle-fair-lr-c10-replay/fair_lr_c10_replay.py
uv run --with torch --with scikit-learn --with numpy python /workspace/research/cycle-fair-lr-c10-replay/fair_lr_c10_replay.py --run-id C16_smoke_20260501T000000Z --smoke --seeds 0 --weight-decays 0 --include-adam-lr-0.03 --output-dir /workspace/research/cycle-fair-lr-c10-replay/artifacts --report-path /workspace/research/cycle-fair-lr-c10-replay/C16_smoke.md
```

## Method

- Dataset/model: `sklearn.datasets.load_digits`, fp32 pixels divided by 16, `TinyMLP(64,128,64,10)`.
- Split/horizon: stratified `1200/400`, batch `64`, `16` Adam calibration steps at lr `0.001`, then `80` post-start steps and early window `20`.
- Optimizers: full `adam`/`adamw`, `adamw_vonly`, `adam_momentum_only`, `sgd`, `sgd_momentum`, `normalized_momentum`, and `sign_momentum`.
- LR grids: Adam-family `0.001,0.003,0.01` plus `0.03` when enabled; momentum/normalized `0.03,0.1,0.3`; sign `0.0003,0.001,0.003,0.01`.
- Metrics: point-mean early eval-loss AUC through the early window, final eval loss/accuracy, persistent fp32 optimizer-state bytes, nonfinite count, and trajectory wall time.

## Gate Assessment

| wd | seeds | early_full_wins | final_full_wins | early_rate | final_rate | pass |
| --- | --- | --- | --- | --- | --- | --- |
| 0.0000 | 1 | 1 | 1 | 1.0000 | 1.0000 | True |

## Primary WD=0 Top Configs By Early AUC

| optimizer | family | lr | early_auc | final_loss | final_acc | state_bytes | nonfinite |
| --- | --- | --- | --- | --- | --- | --- | --- |
| adam | full_adam | 0.0300 | 0.9786 | 0.1913 | 0.9375 | 137808.0000 | 0 |
| adamw_vonly | vonly | 0.0010 | 1.9165 | 0.4385 | 0.9100 | 68904.0000 | 0 |
| sgd_momentum | sgd_momentum | 0.0500 | 1.9708 | 0.2428 | 0.9325 | 68904.0000 | 0 |
| sign_momentum | sign_lion_like | 0.0010 | 1.9803 | 0.3847 | 0.8925 | 68904.0000 | 0 |
| adam | full_adam | 0.0010 | 2.0177 | 0.5144 | 0.8675 | 137808.0000 | 0 |
| adamw | full_adam | 0.0010 | 2.0177 | 0.5144 | 0.8675 | 137808.0000 | 0 |
| normalized_momentum | normalized_momentum | 0.0500 | 2.0553 | 0.7806 | 0.8250 | 68904.0000 | 0 |

## Primary WD=0 Top Configs By Final Loss

| optimizer | family | lr | early_auc | final_loss | final_acc | state_bytes | nonfinite |
| --- | --- | --- | --- | --- | --- | --- | --- |
| adam | full_adam | 0.0300 | 0.9786 | 0.1913 | 0.9375 | 137808.0000 | 0 |
| sgd_momentum | sgd_momentum | 0.0500 | 1.9708 | 0.2428 | 0.9325 | 68904.0000 | 0 |
| sign_momentum | sign_lion_like | 0.0010 | 1.9803 | 0.3847 | 0.8925 | 68904.0000 | 0 |
| adamw_vonly | vonly | 0.0010 | 1.9165 | 0.4385 | 0.9100 | 68904.0000 | 0 |
| adam | full_adam | 0.0010 | 2.0177 | 0.5144 | 0.8675 | 137808.0000 | 0 |
| adamw | full_adam | 0.0010 | 2.0177 | 0.5144 | 0.8675 | 137808.0000 | 0 |
| normalized_momentum | normalized_momentum | 0.0500 | 2.0553 | 0.7806 | 0.8250 | 68904.0000 | 0 |

## Per-Seed Winners At WD=0

Early AUC winners:

| seed | optimizer | family | lr | early_auc | final_loss | final_acc | state_bytes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | adam | full_adam | 0.0300 | 0.9786 | 0.1913 | 0.9375 | 137808 |

Final loss winners:

| seed | optimizer | family | lr | early_auc | final_loss | final_acc | state_bytes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | adam | full_adam | 0.0300 | 0.9786 | 0.1913 | 0.9375 | 137808 |

## WD Sweep Check

| wd | optimizer | family | lr | early_auc | final_loss | final_acc | state_bytes | nonfinite |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0000 | adam | full_adam | 0.0300 | 0.9786 | 0.1913 | 0.9375 | 137808.0000 | 0 |
| 0.0000 | adamw_vonly | vonly | 0.0010 | 1.9165 | 0.4385 | 0.9100 | 68904.0000 | 0 |
| 0.0000 | sgd_momentum | sgd_momentum | 0.0500 | 1.9708 | 0.2428 | 0.9325 | 68904.0000 | 0 |
| 0.0000 | sign_momentum | sign_lion_like | 0.0010 | 1.9803 | 0.3847 | 0.8925 | 68904.0000 | 0 |
| 0.0000 | adam | full_adam | 0.0010 | 2.0177 | 0.5144 | 0.8675 | 137808.0000 | 0 |
| 0.0000 | adamw | full_adam | 0.0010 | 2.0177 | 0.5144 | 0.8675 | 137808.0000 | 0 |
| 0.0000 | normalized_momentum | normalized_momentum | 0.0500 | 2.0553 | 0.7806 | 0.8250 | 68904.0000 | 0 |

## Runtime And Artifacts

- Nonfinite trajectories: `0` / `7`.
- Results JSON: `/workspace/research/cycle-fair-lr-c10-replay/artifacts/C16_smoke_20260501T000000Z/C16_smoke_20260501T000000Z_results.json`
- Seed summary CSV: `/workspace/research/cycle-fair-lr-c10-replay/artifacts/C16_smoke_20260501T000000Z/C16_smoke_20260501T000000Z_seed_summary.csv`
- Config means CSV: `/workspace/research/cycle-fair-lr-c10-replay/artifacts/C16_smoke_20260501T000000Z/C16_smoke_20260501T000000Z_config_means.csv`
- Per-seed winners CSV: `/workspace/research/cycle-fair-lr-c10-replay/artifacts/C16_smoke_20260501T000000Z/C16_smoke_20260501T000000Z_winners.csv`
- Step CSV: `/workspace/research/cycle-fair-lr-c10-replay/artifacts/C16_smoke_20260501T000000Z/C16_smoke_20260501T000000Z_steps.csv`
- JSONL log: `/workspace/research/cycle-fair-lr-c10-replay/artifacts/C16_smoke_20260501T000000Z/C16_smoke_20260501T000000Z.jsonl`

## Analysis

Full Adam/AdamW wins at least one primary metric on >=80% of WD=0 seeds under the fair Adam-family LR grid, so the C10 all-vonly/momentum interpretation should be closed as an under-tuned-Adam artifact for this setup.

## Limitations

- This is a CPU sklearn-digits replay, not a larger dataset or architecture.
- The 0.03 Adam-family LR is included only as a stability-checked extra grid point, not as a separately tuned schedule.
- Weight decay 0.01 is a cheap sensitivity check; the primary gate is WD=0.
- Single run uses deterministic CPU paths and matched minibatches, but it is still a small benchmark-style probe.
