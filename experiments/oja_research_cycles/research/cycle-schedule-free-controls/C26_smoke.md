# C26 Schedule-Free Controls Audit

## Summary

Decision: **stop_not_useful_here**. This probe tested schedule-free and parameter-free **proxy** controls as mandatory future baselines against a tuned constant-LR AdamW family grid on small cached tasks.
Proxy rows can support a baseline-control recommendation, but they do not establish faithful Schedule-Free, DoG, or D-Adaptation performance.

## Method

- Run ID: `C26_schedule_free_controls_smoke_20260501T002000Z`
- Command: `uv run python /workspace/research/cycle-schedule-free-controls/schedule_free_controls_probe.py --smoke --device cpu --torch-threads 2 --report-path /workspace/research/cycle-schedule-free-controls/C26_smoke.md --run-id C26_schedule_free_controls_smoke_20260501T002000Z`
- Device: `cpu`; torch threads: `2`
- Runtime: 0.48 sec
- Tasks: sklearn_digits; seeds: 0
- Budget: 1024 train examples per config, batch 128, eval every 512 examples.
- Model: tiny two-hidden-layer MLP with matched initialization and batch order per task/seed.
- AdamW baseline is constant LR; `tuned AdamW` means selection from the predeclared AdamW LR/WD grid, not a scheduled baseline.
- Gate gaps use metric-wise tuned AdamW references: minimum final loss, maximum final accuracy, and minimum early-loss AUC.

## Tuning Budget

| method family | configs | <=50% AdamW budget |
|---|---:|---:|
| adamw | 1 | yes |
| nesterov | 1 | no |
| parameter_free_proxy | 1 | no |
| schedule_free_proxy | 1 | no |

## Gate Components

| task | family | best config | loss gap | acc gap pp | early AUC gap | loss ok | acc ok | early ok | budget ok | state bytes | task pass |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sklearn_digits | parameter_free_proxy | dog_sgd_proxy_wd0_rel0.01_cap0.1 | 11.03% | -46.797 | 4.48% | no | no | no | no | 66104 | no |
| sklearn_digits | schedule_free_proxy | schedule_free_adamw_proxy_lr0.003_wd0 | 7.04% | -36.490 | 2.72% | no | no | yes | no | 198264 | no |

Stable identity task pass counts: `{"parameter_free_proxy": 0, "schedule_free_proxy": 0}`. Early-AUC harm counts (>3% worse than tuned AdamW): `{"parameter_free_proxy": 1, "schedule_free_proxy": 0}`.

## Best Config Metrics

| task | family | optimizer | config | early loss AUC | final loss | final acc | state bytes | nonfinite | wall sec |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| sklearn_digits | adamw | adamw | adamw_lr0.003_wd0 | 2.193451 | 2.057774 | 0.5794 | 132176 | 0 | 0.01 |
| sklearn_digits | nesterov | nesterov | nesterov_lr0.1_wd0 | 2.271998 | 2.235574 | 0.1699 | 66088 | 0 | 0.00 |
| sklearn_digits | parameter_free_proxy | dog_sgd_proxy | dog_sgd_proxy_wd0_rel0.01_cap0.1 | 2.291777 | 2.284740 | 0.1114 | 66104 | 0 | 0.00 |
| sklearn_digits | schedule_free_proxy | schedule_free_adamw_proxy | schedule_free_adamw_proxy_lr0.003_wd0 | 2.253211 | 2.202563 | 0.2145 | 198264 | 0 | 0.00 |

## Paired Seed Signs Vs Tuned AdamW

Signs use `-` as better for final loss and early AUC, `+` as better for accuracy.

| task | family | loss signs | acc signs | early AUC signs |
|---|---|---:|---:|---:|
| sklearn_digits | nesterov | + | - | + |
| sklearn_digits | parameter_free_proxy | + | - | + |
| sklearn_digits | schedule_free_proxy | + | - | + |

## Negative And Null Findings

- No schedule-free or parameter-free proxy family matched tuned AdamW on 2/3 tasks after the early-AUC guardrail and tuning-budget constraint.
- Nesterov was included as a non-proxy momentum control but was not part of the schedule-free/parameter-free promotion gate.

## Artifacts

- `config_results_csv`: `/workspace/research/cycle-schedule-free-controls/artifacts/C26_schedule_free_controls_smoke_20260501T002000Z/config_results.csv` (1905 bytes)
- `aggregate_csv`: `/workspace/research/cycle-schedule-free-controls/artifacts/C26_schedule_free_controls_smoke_20260501T002000Z/aggregate.csv` (1283 bytes)
- `gate_csv`: `/workspace/research/cycle-schedule-free-controls/artifacts/C26_schedule_free_controls_smoke_20260501T002000Z/gate.csv` (1021 bytes)
- `seed_pairs_csv`: `/workspace/research/cycle-schedule-free-controls/artifacts/C26_schedule_free_controls_smoke_20260501T002000Z/seed_pairs.csv` (821 bytes)
- `eval_curves_csv`: `/workspace/research/cycle-schedule-free-controls/artifacts/C26_schedule_free_controls_smoke_20260501T002000Z/eval_curves.csv` (1483 bytes)
- `summary_json`: `/workspace/research/cycle-schedule-free-controls/artifacts/C26_schedule_free_controls_smoke_20260501T002000Z/summary.json` (5050 bytes)
- `events_jsonl`: `/workspace/research/cycle-schedule-free-controls/artifacts/C26_schedule_free_controls_smoke_20260501T002000Z/events.jsonl` (2967 bytes)

## Limitations

- Schedule-free and DoG-style rows are local proxies, not equation- or library-verified faithful implementations.
- Single tiny MLP and cached subsets only; no convolutional, transformer, full-dataset, or long-horizon convergence coverage.
- AdamW is tuned over a small LR/WD grid. Wider grids could change the tuned reference and therefore the gate.
- The parameter-free proxy uses fixed stability constants (`dog_init_rel`, `dog_lr_cap`), so it is parameter-free-like rather than strictly parameter-free.
- Results are a fast-lane baseline-control audit; they should be handed to result critique before changing broader research direction.
