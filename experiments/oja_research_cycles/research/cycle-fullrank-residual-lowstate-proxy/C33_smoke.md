# C33 Full-Rank Residual Low-State Proxy

## Summary

Decision: **stop_not_useful_here**. This fast-lane local proxy/control audit tested `fullrank_residual_norm_proxy` against tuned AdamW and low-state/one-state controls on small cached tasks.
The candidate is proxy-labeled. It uses full gradients with scalar per-tensor norm scaling and a norm-growth limiter; it is not a faithful Fira implementation.
Source anchors for motivation only: arXiv 2410.01623 and OpenReview `7aSBAw7tJf`.

## Method

- Run ID: `C33_fullrank_residual_lowstate_proxy_smoke_20260501T000000Z`
- Command: `uv run python /workspace/research/cycle-fullrank-residual-lowstate-proxy/fullrank_residual_lowstate_proxy.py --smoke --device cuda --torch-threads 2 --run-id C33_fullrank_residual_lowstate_proxy_smoke_20260501T000000Z --report-path /workspace/research/cycle-fullrank-residual-lowstate-proxy/C33_smoke.md`
- Device: `cuda`; torch threads: `2`
- Runtime: 0.83 sec
- Tasks: sklearn_digits; seeds: 0
- Budget: 1024 train examples per config, batch 128, eval every 512 examples.
- Model: tiny two-hidden-layer MLP with matched initialization and batch order per task/seed.
- AdamW baseline is constant LR; `tuned AdamW` means selection from the predeclared AdamW LR/WD grid.
- Gate gaps use metric-wise tuned AdamW references: minimum final loss, maximum final accuracy, and minimum early-loss AUC.
- Gate rule: candidate must pass on at least 2/3 tasks: final loss within 1%, final accuracy within 0.5 pp, early-loss AUC harm <=3%, >=50% persistent-state saving, no same-or-lower-byte dominance, and no nonfinite trajectories.

## Tuning Budget

| method family | configs |
|---|---:|
| adafactor_factored_v_proxy | 1 |
| adamw | 1 |
| fullrank_residual_norm_proxy | 1 |
| lion_sign_proxy | 1 |
| nesterov | 1 |
| sgd_momentum | 1 |
| vonly_adamw | 1 |

## Gate Components

| task | family | best early config | loss gap | acc gap pp | early AUC gap | mem saving | loss ok | acc ok | early ok | memory ok | dominance ok | state bytes | task pass |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sklearn_digits | fullrank_residual_norm_proxy | fullrank_residual_norm_proxy_lr0.003_wd0_gf1.5 | -13.44% | -1.393 | -5.19% | 99.9% | yes | no | yes | yes | yes | 72 | no |

Stable identity task pass counts: `{"fullrank_residual_norm_proxy": 0}`. Early-AUC-ok counts (<=3% harm): `{"fullrank_residual_norm_proxy": 1}`.

## Best Config Metrics

| task | family | optimizer | config | early loss AUC | final loss | final acc | persistent bytes | transient lower/upper | total lower bound | nonfinite | wall sec |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sklearn_digits | adafactor_factored_v_proxy | adafactor_factored_v_proxy | adafactor_factored_v_proxy_lr0.003_wd0 | 2.118810 | 1.861526 | 0.7688 | 2640 | 66088/132176 | 134816 | 0 | 0.03 |
| sklearn_digits | adamw | adamw | adamw_lr0.003_wd0 | 2.193451 | 2.057774 | 0.5794 | 132176 | 66088/132176 | 264352 | 0 | 0.16 |
| sklearn_digits | fullrank_residual_norm_proxy | fullrank_residual_norm_proxy | fullrank_residual_norm_proxy_lr0.003_wd0_gf1.5 | 2.079520 | 1.781264 | 0.5655 | 72 | 66088/132176 | 132248 | 0 | 0.04 |
| sklearn_digits | lion_sign_proxy | lion_sign_proxy | lion_sign_proxy_lr0.001_wd0 | 2.266285 | 2.230175 | 0.1950 | 66088 | 66088/66088 | 198264 | 0 | 0.01 |
| sklearn_digits | nesterov | nesterov | nesterov_lr0.1_wd0_mom0.9 | 2.271998 | 2.235574 | 0.1699 | 66088 | 66088/66088 | 198264 | 0 | 0.01 |
| sklearn_digits | sgd_momentum | sgd_momentum | sgd_momentum_lr0.1_wd0_mom0.9 | 2.277884 | 2.247762 | 0.1421 | 66088 | 66088/66088 | 198264 | 0 | 0.01 |
| sklearn_digits | vonly_adamw | vonly_adamw | vonly_adamw_lr0.003_wd0 | 2.141622 | 1.899942 | 0.6128 | 66088 | 66088/66088 | 198264 | 0 | 0.01 |

## Paired Seed Signs Vs Tuned AdamW

Signs use `-` as better for final loss and early AUC, `+` as better for accuracy.

| task | family | loss signs | acc signs | early AUC signs |
|---|---|---:|---:|---:|
| sklearn_digits | adafactor_factored_v_proxy | - | + | - |
| sklearn_digits | fullrank_residual_norm_proxy | - | - | - |
| sklearn_digits | lion_sign_proxy | + | - | + |
| sklearn_digits | nesterov | + | - | + |
| sklearn_digits | sgd_momentum | + | - | + |
| sklearn_digits | vonly_adamw | - | + | - |

## Negative And Null Findings

- The full-rank residual/norm proxy did not clear the combined C23/C31 local gate on at least 2/3 tasks.
- AdamW, v-only AdamW, factored-v, SGD momentum/Nesterov, and Lion-sign rows are comparison controls; only the full-rank residual/norm proxy is evaluated for the C33 decision.

## Artifacts

- `config_results_csv`: `/workspace/research/cycle-fullrank-residual-lowstate-proxy/artifacts/C33_fullrank_residual_lowstate_proxy_smoke_20260501T000000Z/config_results.csv` (3580 bytes)
- `aggregate_csv`: `/workspace/research/cycle-fullrank-residual-lowstate-proxy/artifacts/C33_fullrank_residual_lowstate_proxy_smoke_20260501T000000Z/aggregate.csv` (2593 bytes)
- `gate_csv`: `/workspace/research/cycle-fullrank-residual-lowstate-proxy/artifacts/C33_fullrank_residual_lowstate_proxy_smoke_20260501T000000Z/gate.csv` (984 bytes)
- `seed_pairs_csv`: `/workspace/research/cycle-fullrank-residual-lowstate-proxy/artifacts/C33_fullrank_residual_lowstate_proxy_smoke_20260501T000000Z/seed_pairs.csv` (1571 bytes)
- `eval_curves_csv`: `/workspace/research/cycle-fullrank-residual-lowstate-proxy/artifacts/C33_fullrank_residual_lowstate_proxy_smoke_20260501T000000Z/eval_curves.csv` (2690 bytes)
- `summary_json`: `/workspace/research/cycle-fullrank-residual-lowstate-proxy/artifacts/C33_fullrank_residual_lowstate_proxy_smoke_20260501T000000Z/summary.json` (9545 bytes)
- `events_jsonl`: `/workspace/research/cycle-fullrank-residual-lowstate-proxy/artifacts/C33_fullrank_residual_lowstate_proxy_smoke_20260501T000000Z/events.jsonl` (4786 bytes)

## Limitations

- `fullrank_residual_norm_proxy` is a simple local proxy: it stores scalar per-tensor gradient-RMS EMA, scalar target-norm EMA, and previous update norm, then applies the current full gradient direction scaled to the low-state target norm.
- Single tiny MLP and cached subsets only; no convolutional, transformer, full-dataset, or long-horizon convergence coverage.
- AdamW is tuned over a small LR/WD grid. Wider grids could change the tuned reference and therefore the gate.
- The proxy is not faithful Fira and does not implement Fira's complete optimizer mechanics; source anchors are only motivation boundaries.
- Proxy tuning is intentionally compact; broader norm targets, grouping choices, or limiter schedules could change which config is strongest.
- Results are a fast-lane baseline-control audit; they should be handed to result critique before changing broader research direction.
