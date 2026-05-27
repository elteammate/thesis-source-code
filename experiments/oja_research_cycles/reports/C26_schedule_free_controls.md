# C26 Schedule-Free Controls Audit

## Summary

Decision: **stop_not_useful_here**. This probe tested schedule-free and parameter-free **proxy** controls as mandatory future baselines against a tuned constant-LR AdamW family grid on small cached tasks.
Proxy rows can support a baseline-control recommendation, but they do not establish faithful Schedule-Free, DoG, or D-Adaptation performance.

## Method

- Run ID: `C26_schedule_free_controls_20260501T002000Z`
- Command: `uv run python /workspace/research/cycle-schedule-free-controls/schedule_free_controls_probe.py --tasks sklearn_digits,mnist,fashion_mnist --seeds 0,1,2 --example-budget 8192 --eval-every-examples 1024 --digits-train-size 1400 --digits-eval-size 360 --image-train-size 4096 --image-eval-size 1024 --device cuda --torch-threads 2 --report-path /workspace/reports/C26_schedule_free_controls.md --run-id C26_schedule_free_controls_20260501T002000Z`
- Device: `cuda`; torch threads: `2`
- Runtime: 15.74 sec
- Tasks: sklearn_digits, mnist, fashion_mnist; seeds: 0, 1, 2
- Budget: 8192 train examples per config, batch 128, eval every 1024 examples.
- Model: tiny two-hidden-layer MLP with matched initialization and batch order per task/seed.
- AdamW baseline is constant LR; `tuned AdamW` means selection from the predeclared AdamW LR/WD grid, not a scheduled baseline.
- Gate gaps use metric-wise tuned AdamW references: minimum final loss, maximum final accuracy, and minimum early-loss AUC.

## Tuning Budget

| method family | configs | <=50% AdamW budget |
|---|---:|---:|
| adamw | 8 | yes |
| nesterov | 4 | yes |
| parameter_free_proxy | 1 | yes |
| schedule_free_proxy | 4 | yes |

## Gate Components

| task | family | best config | loss gap | acc gap pp | early AUC gap | loss ok | acc ok | early ok | budget ok | state bytes | task pass |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fashion_mnist | parameter_free_proxy | dog_sgd_proxy_wd0_rel0.01_cap0.1 | 81.94% | -18.457 | 103.04% | no | no | no | yes | 473144 | no |
| mnist | parameter_free_proxy | dog_sgd_proxy_wd0_rel0.01_cap0.1 | 356.38% | -25.716 | 272.26% | no | no | no | yes | 473144 | no |
| sklearn_digits | parameter_free_proxy | dog_sgd_proxy_wd0_rel0.01_cap0.1 | 1279.87% | -28.784 | 399.67% | no | no | no | yes | 66104 | no |
| fashion_mnist | schedule_free_proxy | schedule_free_adamw_proxy_lr0.01_wd0.01 | 6.71% | -2.018 | 11.35% | no | no | no | yes | 1419384 | no |
| mnist | schedule_free_proxy | schedule_free_adamw_proxy_lr0.01_wd0 | -2.74% | 0.033 | 21.15% | yes | yes | no | yes | 1419384 | no |
| sklearn_digits | schedule_free_proxy | schedule_free_adamw_proxy_lr0.01_wd0 | 48.75% | -1.578 | 73.51% | no | no | no | yes | 198264 | no |

Stable identity task pass counts: `{"parameter_free_proxy": 0, "schedule_free_proxy": 0}`. Early-AUC harm counts (>3% worse than tuned AdamW): `{"parameter_free_proxy": 3, "schedule_free_proxy": 3}`.

## Best Config Metrics

| task | family | optimizer | config | early loss AUC | final loss | final acc | state bytes | nonfinite | wall sec |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| fashion_mnist | adamw | adamw | adamw_lr0.01_wd0.01 | 0.845770 | 0.596383 | 0.7799 | 946256 | 0 | 0.04 |
| fashion_mnist | nesterov | nesterov | nesterov_lr0.1_wd0 | 1.135395 | 0.636926 | 0.7699 | 473128 | 0 | 0.04 |
| fashion_mnist | parameter_free_proxy | dog_sgd_proxy | dog_sgd_proxy_wd0_rel0.01_cap0.1 | 1.714609 | 1.085071 | 0.5973 | 473144 | 0 | 0.06 |
| fashion_mnist | schedule_free_proxy | schedule_free_adamw_proxy | schedule_free_adamw_proxy_lr0.01_wd0.01 | 0.940286 | 0.636414 | 0.7617 | 1419384 | 0 | 0.05 |
| mnist | adamw | adamw | adamw_lr0.01_wd0 | 0.543766 | 0.304147 | 0.9111 | 946256 | 0 | 0.07 |
| mnist | nesterov | nesterov | nesterov_lr0.1_wd0 | 0.940716 | 0.338227 | 0.8952 | 473128 | 0 | 0.04 |
| mnist | parameter_free_proxy | dog_sgd_proxy | dog_sgd_proxy_wd0_rel0.01_cap0.1 | 2.023023 | 1.388070 | 0.6540 | 473144 | 0 | 0.06 |
| mnist | schedule_free_proxy | schedule_free_adamw_proxy | schedule_free_adamw_proxy_lr0.01_wd0 | 0.658379 | 0.295814 | 0.9115 | 1419384 | 0 | 0.05 |
| sklearn_digits | adamw | adamw | adamw_lr0.01_wd0 | 0.485114 | 0.146720 | 0.9480 | 132176 | 0 | 0.11 |
| sklearn_digits | nesterov | nesterov | nesterov_lr0.1_wd0 | 1.007837 | 0.208470 | 0.9285 | 66088 | 0 | 0.11 |
| sklearn_digits | parameter_free_proxy | dog_sgd_proxy | dog_sgd_proxy_wd0_rel0.01_cap0.1 | 2.202928 | 2.024542 | 0.6667 | 66104 | 0 | 0.13 |
| sklearn_digits | schedule_free_proxy | schedule_free_adamw_proxy | schedule_free_adamw_proxy_lr0.01_wd0 | 0.764978 | 0.218253 | 0.9387 | 198264 | 0 | 0.12 |

## Paired Seed Signs Vs Tuned AdamW

Signs use `-` as better for final loss and early AUC, `+` as better for accuracy.

| task | family | loss signs | acc signs | early AUC signs |
|---|---|---:|---:|---:|
| fashion_mnist | nesterov | +++ | --- | +++ |
| mnist | nesterov | -++ | --- | +++ |
| sklearn_digits | nesterov | +++ | --- | +++ |
| fashion_mnist | parameter_free_proxy | +++ | --- | +++ |
| mnist | parameter_free_proxy | +++ | --- | +++ |
| sklearn_digits | parameter_free_proxy | +++ | --- | +++ |
| fashion_mnist | schedule_free_proxy | ++- | --- | +++ |
| mnist | schedule_free_proxy | -++ | +-+ | +++ |
| sklearn_digits | schedule_free_proxy | +++ | --- | +++ |

## Negative And Null Findings

- No schedule-free or parameter-free proxy family matched tuned AdamW on 2/3 tasks after the early-AUC guardrail and tuning-budget constraint.
- Nesterov was included as a non-proxy momentum control but was not part of the schedule-free/parameter-free promotion gate.

## Artifacts

- `config_results_csv`: `/workspace/research/cycle-schedule-free-controls/artifacts/C26_schedule_free_controls_20260501T002000Z/config_results.csv` (57697 bytes)
- `aggregate_csv`: `/workspace/research/cycle-schedule-free-controls/artifacts/C26_schedule_free_controls_20260501T002000Z/aggregate.csv` (14897 bytes)
- `gate_csv`: `/workspace/research/cycle-schedule-free-controls/artifacts/C26_schedule_free_controls_20260501T002000Z/gate.csv` (2313 bytes)
- `seed_pairs_csv`: `/workspace/research/cycle-schedule-free-controls/artifacts/C26_schedule_free_controls_20260501T002000Z/seed_pairs.csv` (4559 bytes)
- `eval_curves_csv`: `/workspace/research/cycle-schedule-free-controls/artifacts/C26_schedule_free_controls_20260501T002000Z/eval_curves.csv` (141410 bytes)
- `summary_json`: `/workspace/research/cycle-schedule-free-controls/artifacts/C26_schedule_free_controls_20260501T002000Z/summary.json` (12094 bytes)
- `events_jsonl`: `/workspace/research/cycle-schedule-free-controls/artifacts/C26_schedule_free_controls_20260501T002000Z/events.jsonl` (83136 bytes)

## Limitations

- Schedule-free and DoG-style rows are local proxies, not equation- or library-verified faithful implementations.
- Single tiny MLP and cached subsets only; no convolutional, transformer, full-dataset, or long-horizon convergence coverage.
- AdamW is tuned over a small LR/WD grid. Wider grids could change the tuned reference and therefore the gate.
- The parameter-free proxy uses fixed stability constants (`dog_init_rel`, `dog_lr_cap`), so it is parameter-free-like rather than strictly parameter-free.
- Results are a fast-lane baseline-control audit; they should be handed to result critique before changing broader research direction.
