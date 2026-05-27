# C30 Multi-Timescale Momentum Controls Audit

## Summary

Decision: **stop_not_useful_here**. This probe tested a simplified two-timescale first-moment AdamW proxy against tuned constant-LR AdamW, alternate-beta1 AdamW controls, and SGD momentum/Nesterov controls on small cached tasks.
The two-EMA rows are labeled `two_ema_adamw_proxy`; they are AdEMAMix-style local controls, not faithful AdEMAMix results.

## Method

- Run ID: `C30_multitimescale_momentum_controls_postclean_20260501T000000Z`
- Command: `uv run python /workspace/research/cycle-multitimescale-momentum-controls/multitimescale_momentum_controls_probe.py --device cuda --torch-threads 2 --run-id C30_multitimescale_momentum_controls_postclean_20260501T000000Z --report-path /workspace/reports/C30_multitimescale_momentum_controls.md`
- Device: `cuda`; torch threads: `2`
- Runtime: 29.12 sec
- Tasks: sklearn_digits, mnist, fashion_mnist; seeds: 0, 1, 2
- Budget: 8192 train examples per config, batch 128, eval every 1024 examples.
- Model: tiny two-hidden-layer MLP with matched initialization and batch order per task/seed.
- AdamW baseline is constant LR; `tuned AdamW` means selection from the predeclared AdamW LR/WD grid.
- Gate gaps use metric-wise tuned AdamW references: minimum final loss, maximum final accuracy, and minimum early-loss AUC.
- Gate rule: two-EMA must improve early-loss AUC by at least 3% on at least 2/3 tasks, with final loss within 1% and final accuracy within 0.5 pp of tuned AdamW.

## Validation Commands

```bash
uv run --with torch --with scikit-learn --with numpy --with datasets --with pillow python -m py_compile /workspace/research/cycle-multitimescale-momentum-controls/multitimescale_momentum_controls_probe.py
uv run --with torch --with scikit-learn --with numpy --with datasets --with pillow python /workspace/research/cycle-multitimescale-momentum-controls/multitimescale_momentum_controls_probe.py --smoke --device cuda --torch-threads 2 --report-path /workspace/research/cycle-multitimescale-momentum-controls/C30_smoke_postclean.md --run-id C30_multitimescale_smoke_postclean_20260501T000000Z
uv run --with torch --with scikit-learn --with numpy --with datasets --with pillow python /workspace/research/cycle-multitimescale-momentum-controls/multitimescale_momentum_controls_probe.py --device cuda --torch-threads 2 --run-id C30_multitimescale_momentum_controls_postclean_20260501T000000Z --report-path /workspace/reports/C30_multitimescale_momentum_controls.md
```

Full run executed `306` trajectories with `0` nonfinite terminations. Max observed CUDA allocation was `37.15` MB, below the `<=2GB` cap; max RSS was `1552.99` MB.

## Tuning Budget

| method family | configs |
|---|---:|
| adamw | 8 |
| adamw_beta1_0.5 | 2 |
| adamw_beta1_0.99 | 2 |
| nesterov | 3 |
| sgd_momentum | 3 |
| two_ema_adamw_proxy | 16 |

## Gate Components

| task | family | best early config | loss gap | acc gap pp | early AUC gap | loss ok | acc ok | early win | state bytes | total lower bound | task pass |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fashion_mnist | two_ema_adamw_proxy | two_ema_adamw_proxy_lr0.01_wd0.01_bf0.9_bs0.99_a0.5 | -0.57% | -0.033 | 0.40% | yes | yes | no | 1419384 | 2365640 | no |
| mnist | two_ema_adamw_proxy | two_ema_adamw_proxy_lr0.01_wd0.01_bf0.9_bs0.999_a0.5 | -4.82% | -0.098 | 2.97% | yes | yes | no | 1419384 | 2365640 | no |
| sklearn_digits | two_ema_adamw_proxy | two_ema_adamw_proxy_lr0.01_wd0.01_bf0.9_bs0.99_a0.5 | 13.31% | -0.186 | 12.03% | no | yes | no | 198264 | 330440 | no |

Stable identity task pass counts: `{"two_ema_adamw_proxy": 0}`. Early-AUC win counts (>=3% better than tuned AdamW): `{"two_ema_adamw_proxy": 0}`.

## Best Config Metrics

| task | family | optimizer | config | early loss AUC | final loss | final acc | state bytes | total lower bound | nonfinite | wall sec |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| fashion_mnist | adamw | adamw | adamw_lr0.01_wd0_b10.9 | 0.844474 | 0.607891 | 0.7689 | 946256 | 1892512 | 0 | 0.07 |
| fashion_mnist | adamw_beta1_0.5 | adamw_beta1_control | adamw_beta1_control_lr0.003_wd0_b10.5 | 0.941549 | 0.642929 | 0.7591 | 946256 | 1892512 | 0 | 0.05 |
| fashion_mnist | adamw_beta1_0.99 | adamw_beta1_control | adamw_beta1_control_lr0.01_wd0_b10.99 | 0.897237 | 0.621989 | 0.7777 | 946256 | 1892512 | 0 | 0.05 |
| fashion_mnist | nesterov | nesterov | nesterov_lr0.1_wd0_mom0.9 | 1.135395 | 0.636926 | 0.7699 | 473128 | 1419384 | 0 | 0.04 |
| fashion_mnist | sgd_momentum | sgd_momentum | sgd_momentum_lr0.1_wd0_mom0.9 | 1.145508 | 0.672300 | 0.7520 | 473128 | 1419384 | 0 | 0.04 |
| fashion_mnist | two_ema_adamw_proxy | two_ema_adamw_proxy | two_ema_adamw_proxy_lr0.01_wd0.01_bf0.9_bs0.99_a0.5 | 0.847887 | 0.592976 | 0.7816 | 1419384 | 2365640 | 0 | 0.06 |
| mnist | adamw | adamw | adamw_lr0.01_wd0.01_b10.9 | 0.543442 | 0.309336 | 0.9053 | 946256 | 1892512 | 0 | 0.12 |
| mnist | adamw_beta1_0.5 | adamw_beta1_control | adamw_beta1_control_lr0.01_wd0_b10.5 | 0.599186 | 0.306328 | 0.9020 | 946256 | 1892512 | 0 | 0.12 |
| mnist | adamw_beta1_0.99 | adamw_beta1_control | adamw_beta1_control_lr0.01_wd0_b10.99 | 0.615243 | 0.339558 | 0.8988 | 946256 | 1892512 | 0 | 0.12 |
| mnist | nesterov | nesterov | nesterov_lr0.1_wd0_mom0.9 | 0.940716 | 0.338227 | 0.8952 | 473128 | 1419384 | 0 | 0.16 |
| mnist | sgd_momentum | sgd_momentum | sgd_momentum_lr0.3_wd0_mom0.9 | 0.914586 | 0.412444 | 0.8831 | 473128 | 1419384 | 0 | 0.17 |
| mnist | two_ema_adamw_proxy | two_ema_adamw_proxy | two_ema_adamw_proxy_lr0.01_wd0.01_bf0.9_bs0.999_a0.5 | 0.559608 | 0.289481 | 0.9102 | 1419384 | 2365640 | 0 | 0.06 |
| sklearn_digits | adamw | adamw | adamw_lr0.03_wd0_b10.9 | 0.440878 | 0.157965 | 0.9526 | 132176 | 264352 | 0 | 0.05 |
| sklearn_digits | adamw_beta1_0.5 | adamw_beta1_control | adamw_beta1_control_lr0.01_wd0_b10.5 | 0.530873 | 0.154801 | 0.9461 | 132176 | 264352 | 0 | 0.05 |
| sklearn_digits | adamw_beta1_0.99 | adamw_beta1_control | adamw_beta1_control_lr0.01_wd0_b10.99 | 0.567778 | 0.306143 | 0.9369 | 132176 | 264352 | 0 | 0.05 |
| sklearn_digits | nesterov | nesterov | nesterov_lr0.1_wd0_mom0.9 | 1.007837 | 0.208470 | 0.9285 | 66088 | 198264 | 0 | 0.04 |
| sklearn_digits | sgd_momentum | sgd_momentum | sgd_momentum_lr0.3_wd0_mom0.9 | 0.774382 | 0.203747 | 0.9331 | 66088 | 198264 | 0 | 0.04 |
| sklearn_digits | two_ema_adamw_proxy | two_ema_adamw_proxy | two_ema_adamw_proxy_lr0.01_wd0.01_bf0.9_bs0.99_a0.5 | 0.493920 | 0.166243 | 0.9526 | 198264 | 330440 | 0 | 0.06 |

## Paired Seed Signs Vs Tuned AdamW

Signs use `-` as better for final loss and early AUC, `+` as better for accuracy.

| task | family | loss signs | acc signs | early AUC signs |
|---|---|---:|---:|---:|
| fashion_mnist | adamw_beta1_0.5 | ++- | --+ | +++ |
| mnist | adamw_beta1_0.5 | -+- | +-- | +++ |
| sklearn_digits | adamw_beta1_0.5 | --+ | -+- | +++ |
| fashion_mnist | adamw_beta1_0.99 | ++- | -++ | +++ |
| mnist | adamw_beta1_0.99 | +++ | --- | +++ |
| sklearn_digits | adamw_beta1_0.99 | +++ | --- | +++ |
| fashion_mnist | nesterov | ++- | --+ | +++ |
| mnist | nesterov | -++ | 0-- | +++ |
| sklearn_digits | nesterov | +++ | --- | +++ |
| fashion_mnist | sgd_momentum | ++- | --+ | +++ |
| mnist | sgd_momentum | +++ | --- | +++ |
| sklearn_digits | sgd_momentum | +++ | --- | +++ |
| fashion_mnist | two_ema_adamw_proxy | +-- | -++ | -++ |
| mnist | two_ema_adamw_proxy | -+- | 0-+ | +++ |
| sklearn_digits | two_ema_adamw_proxy | +-+ | -+- | +++ |

## Negative And Null Findings

- The two-EMA proxy did not beat tuned AdamW by at least 3% early-loss AUC on 2/3 tasks while preserving final loss and accuracy.
- AdamW beta1 controls, SGD momentum, and Nesterov are comparison controls; only the two-EMA proxy is evaluated for mandatory-baseline promotion.

## Artifacts

- `config_results_csv`: `/workspace/research/cycle-multitimescale-momentum-controls/artifacts/C30_multitimescale_momentum_controls_postclean_20260501T000000Z/config_results.csv` (144860 bytes)
- `aggregate_csv`: `/workspace/research/cycle-multitimescale-momentum-controls/artifacts/C30_multitimescale_momentum_controls_postclean_20260501T000000Z/aggregate.csv` (38280 bytes)
- `gate_csv`: `/workspace/research/cycle-multitimescale-momentum-controls/artifacts/C30_multitimescale_momentum_controls_postclean_20260501T000000Z/gate.csv` (1711 bytes)
- `seed_pairs_csv`: `/workspace/research/cycle-multitimescale-momentum-controls/artifacts/C30_multitimescale_momentum_controls_postclean_20260501T000000Z/seed_pairs.csv` (8190 bytes)
- `eval_curves_csv`: `/workspace/research/cycle-multitimescale-momentum-controls/artifacts/C30_multitimescale_momentum_controls_postclean_20260501T000000Z/eval_curves.csv` (342831 bytes)
- `summary_json`: `/workspace/research/cycle-multitimescale-momentum-controls/artifacts/C30_multitimescale_momentum_controls_postclean_20260501T000000Z/summary.json` (21067 bytes)
- `events_jsonl`: `/workspace/research/cycle-multitimescale-momentum-controls/artifacts/C30_multitimescale_momentum_controls_postclean_20260501T000000Z/events.jsonl` (177185 bytes)

## Limitations

- `two_ema_adamw_proxy` is a simplified AdEMAMix-style control: AdamW second moment plus fast and slow bias-corrected first-moment EMAs combined as `(m_fast + alpha*m_slow)/(1+alpha)`.
- Single tiny MLP and cached subsets only; no convolutional, transformer, full-dataset, or long-horizon convergence coverage.
- AdamW is tuned over a small LR/WD grid. Wider grids could change the tuned reference and therefore the gate.
- Two-EMA tuning is intentionally compact; a broader alpha/slow-beta/LR grid could change which proxy config is strongest.
- Results are a fast-lane baseline-control audit; they should be handed to result critique before changing broader research direction.
