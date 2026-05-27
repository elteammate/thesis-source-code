# C30 Multi-Timescale Momentum Controls Audit

## Summary

Decision: **stop_not_useful_here**. This probe tested a simplified two-timescale first-moment AdamW proxy against tuned constant-LR AdamW, alternate-beta1 AdamW controls, and SGD momentum/Nesterov controls on small cached tasks.
The two-EMA rows are labeled `two_ema_adamw_proxy`; they are AdEMAMix-style local controls, not faithful AdEMAMix results.

## Method

- Run ID: `C30_multitimescale_smoke_postclean_20260501T000000Z`
- Command: `uv run python /workspace/research/cycle-multitimescale-momentum-controls/multitimescale_momentum_controls_probe.py --smoke --device cuda --torch-threads 2 --report-path /workspace/research/cycle-multitimescale-momentum-controls/C30_smoke_postclean.md --run-id C30_multitimescale_smoke_postclean_20260501T000000Z`
- Device: `cuda`; torch threads: `2`
- Runtime: 1.13 sec
- Tasks: sklearn_digits; seeds: 0
- Budget: 1024 train examples per config, batch 128, eval every 512 examples.
- Model: tiny two-hidden-layer MLP with matched initialization and batch order per task/seed.
- AdamW baseline is constant LR; `tuned AdamW` means selection from the predeclared AdamW LR/WD grid.
- Gate gaps use metric-wise tuned AdamW references: minimum final loss, maximum final accuracy, and minimum early-loss AUC.
- Gate rule: two-EMA must improve early-loss AUC by at least 3% on at least 2/3 tasks, with final loss within 1% and final accuracy within 0.5 pp of tuned AdamW.

## Tuning Budget

| method family | configs |
|---|---:|
| adamw | 1 |
| adamw_beta1_0.99 | 1 |
| nesterov | 1 |
| sgd_momentum | 1 |
| two_ema_adamw_proxy | 1 |

## Gate Components

| task | family | best early config | loss gap | acc gap pp | early AUC gap | loss ok | acc ok | early win | state bytes | total lower bound | task pass |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sklearn_digits | two_ema_adamw_proxy | two_ema_adamw_proxy_lr0.003_wd0_bf0.9_bs0.99_a1 | 0.42% | -4.457 | 0.12% | yes | no | no | 198264 | 330440 | no |

Stable identity task pass counts: `{"two_ema_adamw_proxy": 0}`. Early-AUC win counts (>=3% better than tuned AdamW): `{"two_ema_adamw_proxy": 0}`.

## Best Config Metrics

| task | family | optimizer | config | early loss AUC | final loss | final acc | state bytes | total lower bound | nonfinite | wall sec |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| sklearn_digits | adamw | adamw | adamw_lr0.003_wd0_b10.9 | 2.193451 | 2.057774 | 0.5794 | 132176 | 264352 | 0 | 0.24 |
| sklearn_digits | adamw_beta1_0.99 | adamw_beta1_control | adamw_beta1_control_lr0.003_wd0_b10.99 | 2.198733 | 2.075062 | 0.5042 | 132176 | 264352 | 0 | 0.04 |
| sklearn_digits | nesterov | nesterov | nesterov_lr0.1_wd0_mom0.9 | 2.271998 | 2.235574 | 0.1699 | 66088 | 198264 | 0 | 0.03 |
| sklearn_digits | sgd_momentum | sgd_momentum | sgd_momentum_lr0.1_wd0_mom0.9 | 2.277884 | 2.247762 | 0.1421 | 66088 | 198264 | 0 | 0.03 |
| sklearn_digits | two_ema_adamw_proxy | two_ema_adamw_proxy | two_ema_adamw_proxy_lr0.003_wd0_bf0.9_bs0.99_a1 | 2.196095 | 2.066438 | 0.5348 | 198264 | 330440 | 0 | 0.03 |

## Paired Seed Signs Vs Tuned AdamW

Signs use `-` as better for final loss and early AUC, `+` as better for accuracy.

| task | family | loss signs | acc signs | early AUC signs |
|---|---|---:|---:|---:|
| sklearn_digits | adamw_beta1_0.99 | + | - | + |
| sklearn_digits | nesterov | + | - | + |
| sklearn_digits | sgd_momentum | + | - | + |
| sklearn_digits | two_ema_adamw_proxy | + | - | + |

## Negative And Null Findings

- The two-EMA proxy did not beat tuned AdamW by at least 3% early-loss AUC on 2/3 tasks while preserving final loss and accuracy.
- AdamW beta1 controls, SGD momentum, and Nesterov are comparison controls; only the two-EMA proxy is evaluated for mandatory-baseline promotion.

## Artifacts

- `config_results_csv`: `/workspace/research/cycle-multitimescale-momentum-controls/artifacts/C30_multitimescale_smoke_postclean_20260501T000000Z/config_results.csv` (2484 bytes)
- `aggregate_csv`: `/workspace/research/cycle-multitimescale-momentum-controls/artifacts/C30_multitimescale_smoke_postclean_20260501T000000Z/aggregate.csv` (1821 bytes)
- `gate_csv`: `/workspace/research/cycle-multitimescale-momentum-controls/artifacts/C30_multitimescale_smoke_postclean_20260501T000000Z/gate.csv` (850 bytes)
- `seed_pairs_csv`: `/workspace/research/cycle-multitimescale-momentum-controls/artifacts/C30_multitimescale_smoke_postclean_20260501T000000Z/seed_pairs.csv` (1141 bytes)
- `eval_curves_csv`: `/workspace/research/cycle-multitimescale-momentum-controls/artifacts/C30_multitimescale_smoke_postclean_20260501T000000Z/eval_curves.csv` (1914 bytes)
- `summary_json`: `/workspace/research/cycle-multitimescale-momentum-controls/artifacts/C30_multitimescale_smoke_postclean_20260501T000000Z/summary.json` (6924 bytes)
- `events_jsonl`: `/workspace/research/cycle-multitimescale-momentum-controls/artifacts/C30_multitimescale_smoke_postclean_20260501T000000Z/events.jsonl` (3579 bytes)

## Limitations

- `two_ema_adamw_proxy` is a simplified AdEMAMix-style control: AdamW second moment plus fast and slow bias-corrected first-moment EMAs combined as `(m_fast + alpha*m_slow)/(1+alpha)`.
- Single tiny MLP and cached subsets only; no convolutional, transformer, full-dataset, or long-horizon convergence coverage.
- AdamW is tuned over a small LR/WD grid. Wider grids could change the tuned reference and therefore the gate.
- Two-EMA tuning is intentionally compact; a broader alpha/slow-beta/LR grid could change which proxy config is strongest.
- Results are a fast-lane baseline-control audit; they should be handed to result critique before changing broader research direction.
