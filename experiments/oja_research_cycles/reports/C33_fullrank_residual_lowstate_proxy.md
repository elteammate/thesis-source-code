# C33 Full-Rank Residual Low-State Proxy

## Summary

Decision: **stop_not_useful_here**. This fast-lane local proxy/control audit tested `fullrank_residual_norm_proxy` against tuned AdamW and low-state/one-state controls on small cached tasks.
The candidate is proxy-labeled. It uses full gradients with scalar per-tensor norm scaling and a norm-growth limiter; it is not a faithful Fira implementation.
Source anchors for motivation only: https://arxiv.org/abs/2410.01623 and https://openreview.net/forum?id=7aSBAw7tJf.

## Method

- Run ID: `C33_fullrank_residual_lowstate_proxy_20260501T000000Z`
- Command: `uv run python /workspace/research/cycle-fullrank-residual-lowstate-proxy/fullrank_residual_lowstate_proxy.py --device cuda --torch-threads 2 --run-id C33_fullrank_residual_lowstate_proxy_20260501T000000Z --report-path /workspace/reports/C33_fullrank_residual_lowstate_proxy.md`
- Device: `cuda`; torch threads: `2`
- Runtime: 40.67 sec
- Max observed CUDA allocation: 37.08 MB; max RSS: 1749.94 MB.
- Tasks: sklearn_digits, mnist, fashion_mnist; seeds: 0, 1, 2
- Budget: 8192 train examples per config, batch 128, eval every 1024 examples.
- Model: tiny two-hidden-layer MLP with matched initialization and batch order per task/seed.
- AdamW baseline is constant LR; `tuned AdamW` means selection from the predeclared AdamW LR/WD grid.
- Gate gaps use metric-wise tuned AdamW references: minimum final loss, maximum final accuracy, and minimum early-loss AUC.
- Gate rule: candidate must pass on at least 2/3 tasks: final loss within 1%, final accuracy within 0.5 pp, early-loss AUC harm <=3%, >=50% persistent-state saving, no same-or-lower-byte dominance, and no nonfinite trajectories.

## Tuning Budget

| method family | configs |
|---|---:|
| adafactor_factored_v_proxy | 8 |
| adamw | 8 |
| fullrank_residual_norm_proxy | 18 |
| lion_sign_proxy | 3 |
| nesterov | 3 |
| sgd_momentum | 3 |
| vonly_adamw | 8 |

## Gate Components

| task | family | best early config | loss gap | acc gap pp | early AUC gap | mem saving | loss ok | acc ok | early ok | memory ok | dominance ok | state bytes | task pass |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fashion_mnist | fullrank_residual_norm_proxy | fullrank_residual_norm_proxy_lr0.001_wd0_gf1.5 | 40.10% | -10.384 | 44.81% | 100.0% | no | no | no | yes | no | 72 | no |
| mnist | fullrank_residual_norm_proxy | fullrank_residual_norm_proxy_lr0.003_wd0_gf1.1 | 42.34% | -4.785 | 71.66% | 100.0% | no | no | no | yes | no | 72 | no |
| sklearn_digits | fullrank_residual_norm_proxy | fullrank_residual_norm_proxy_lr0.01_wd0.01_gf1.5 | 141.16% | -7.242 | 115.40% | 99.9% | no | no | no | yes | no | 72 | no |

Stable identity task pass counts: `{"fullrank_residual_norm_proxy": 0}`. Early-AUC-ok counts (<=3% harm): `{"fullrank_residual_norm_proxy": 0}`.

## Best Config Metrics

| task | family | optimizer | config | early loss AUC | final loss | final acc | persistent bytes | transient lower/upper | total lower bound | nonfinite | wall sec |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fashion_mnist | adafactor_factored_v_proxy | adafactor_factored_v_proxy | adafactor_factored_v_proxy_lr0.003_wd0.01 | 1.064375 | 0.709945 | 0.7340 | 6288 | 473128/946256 | 952544 | 0 | 0.06 |
| fashion_mnist | adamw | adamw | adamw_lr0.01_wd0 | 0.844474 | 0.607891 | 0.7689 | 946256 | 473128/946256 | 1892512 | 0 | 0.05 |
| fashion_mnist | fullrank_residual_norm_proxy | fullrank_residual_norm_proxy | fullrank_residual_norm_proxy_lr0.001_wd0_gf1.5 | 1.222882 | 0.835506 | 0.6781 | 72 | 473128/946256 | 946328 | 0 | 0.08 |
| fashion_mnist | lion_sign_proxy | lion_sign_proxy | lion_sign_proxy_lr0.003_wd0 | 0.947227 | 0.603660 | 0.7767 | 473128 | 473128/473128 | 1419384 | 0 | 0.04 |
| fashion_mnist | nesterov | nesterov | nesterov_lr0.1_wd0_mom0.9 | 1.135395 | 0.636926 | 0.7699 | 473128 | 473128/473128 | 1419384 | 0 | 0.04 |
| fashion_mnist | sgd_momentum | sgd_momentum | sgd_momentum_lr0.1_wd0_mom0.9 | 1.145508 | 0.672300 | 0.7520 | 473128 | 473128/473128 | 1419384 | 0 | 0.04 |
| fashion_mnist | vonly_adamw | vonly_adamw | vonly_adamw_lr0.003_wd0.01 | 1.054343 | 0.706338 | 0.7272 | 473128 | 473128/473128 | 1419384 | 0 | 0.05 |
| mnist | adafactor_factored_v_proxy | adafactor_factored_v_proxy | adafactor_factored_v_proxy_lr0.003_wd0.01 | 0.740934 | 0.386925 | 0.8773 | 6288 | 473128/946256 | 952544 | 0 | 0.06 |
| mnist | adamw | adamw | adamw_lr0.01_wd0.01 | 0.543442 | 0.309336 | 0.9053 | 946256 | 473128/946256 | 1892512 | 0 | 0.05 |
| mnist | fullrank_residual_norm_proxy | fullrank_residual_norm_proxy | fullrank_residual_norm_proxy_lr0.003_wd0_gf1.1 | 0.932861 | 0.432913 | 0.8633 | 72 | 473128/946256 | 946328 | 0 | 0.08 |
| mnist | lion_sign_proxy | lion_sign_proxy | lion_sign_proxy_lr0.003_wd0 | 0.725625 | 0.342034 | 0.9027 | 473128 | 473128/473128 | 1419384 | 0 | 0.04 |
| mnist | nesterov | nesterov | nesterov_lr0.1_wd0_mom0.9 | 0.940716 | 0.338227 | 0.8952 | 473128 | 473128/473128 | 1419384 | 0 | 0.04 |
| mnist | sgd_momentum | sgd_momentum | sgd_momentum_lr0.3_wd0_mom0.9 | 0.914586 | 0.412444 | 0.8831 | 473128 | 473128/473128 | 1419384 | 0 | 0.04 |
| mnist | vonly_adamw | vonly_adamw | vonly_adamw_lr0.01_wd0 | 0.823878 | 0.421029 | 0.8620 | 473128 | 473128/473128 | 1419384 | 0 | 0.04 |
| sklearn_digits | adafactor_factored_v_proxy | adafactor_factored_v_proxy | adafactor_factored_v_proxy_lr0.01_wd0 | 0.671886 | 0.195539 | 0.9313 | 2640 | 66088/132176 | 134816 | 0 | 0.14 |
| sklearn_digits | adamw | adamw | adamw_lr0.03_wd0 | 0.440878 | 0.157965 | 0.9526 | 132176 | 66088/132176 | 264352 | 0 | 0.12 |
| sklearn_digits | fullrank_residual_norm_proxy | fullrank_residual_norm_proxy | fullrank_residual_norm_proxy_lr0.01_wd0.01_gf1.5 | 0.949671 | 0.353826 | 0.8821 | 72 | 66088/132176 | 132248 | 0 | 0.18 |
| sklearn_digits | lion_sign_proxy | lion_sign_proxy | lion_sign_proxy_lr0.003_wd0 | 0.835712 | 0.285799 | 0.9257 | 66088 | 66088/66088 | 198264 | 0 | 0.04 |
| sklearn_digits | nesterov | nesterov | nesterov_lr0.1_wd0_mom0.9 | 1.007837 | 0.208470 | 0.9285 | 66088 | 66088/66088 | 198264 | 0 | 0.05 |
| sklearn_digits | sgd_momentum | sgd_momentum | sgd_momentum_lr0.3_wd0_mom0.9 | 0.774382 | 0.203747 | 0.9331 | 66088 | 66088/66088 | 198264 | 0 | 0.04 |
| sklearn_digits | vonly_adamw | vonly_adamw | vonly_adamw_lr0.01_wd0 | 0.740727 | 0.196356 | 0.9304 | 66088 | 66088/66088 | 198264 | 0 | 0.11 |

## Paired Seed Signs Vs Tuned AdamW

Signs use `-` as better for final loss and early AUC, `+` as better for accuracy.

| task | family | loss signs | acc signs | early AUC signs |
|---|---|---:|---:|---:|
| fashion_mnist | adafactor_factored_v_proxy | +++ | --+ | +++ |
| mnist | adafactor_factored_v_proxy | -++ | --- | +++ |
| sklearn_digits | adafactor_factored_v_proxy | -++ | --- | +++ |
| fashion_mnist | fullrank_residual_norm_proxy | +++ | --- | +++ |
| mnist | fullrank_residual_norm_proxy | +++ | --- | +++ |
| sklearn_digits | fullrank_residual_norm_proxy | +++ | --- | +++ |
| fashion_mnist | lion_sign_proxy | ++- | -++ | +++ |
| mnist | lion_sign_proxy | +++ | +-+ | +++ |
| sklearn_digits | lion_sign_proxy | +++ | --- | +++ |
| fashion_mnist | nesterov | ++- | --+ | +++ |
| mnist | nesterov | -++ | 0-- | +++ |
| sklearn_digits | nesterov | +++ | --- | +++ |
| fashion_mnist | sgd_momentum | ++- | --+ | +++ |
| mnist | sgd_momentum | +++ | --- | +++ |
| sklearn_digits | sgd_momentum | +++ | --- | +++ |
| fashion_mnist | vonly_adamw | +++ | --- | +++ |
| mnist | vonly_adamw | +++ | --- | +++ |
| sklearn_digits | vonly_adamw | +++ | -0- | +++ |

## Negative And Null Findings

- The full-rank residual/norm proxy did not clear the combined C23/C31 local gate on at least 2/3 tasks.
- AdamW, v-only AdamW, factored-v, SGD momentum/Nesterov, and Lion-sign rows are comparison controls; only the full-rank residual/norm proxy is evaluated for the C33 decision.

## Artifacts

- `config_results_csv`: `/workspace/research/cycle-fullrank-residual-lowstate-proxy/artifacts/C33_fullrank_residual_lowstate_proxy_20260501T000000Z/config_results.csv` (224292 bytes)
- `aggregate_csv`: `/workspace/research/cycle-fullrank-residual-lowstate-proxy/artifacts/C33_fullrank_residual_lowstate_proxy_20260501T000000Z/aggregate.csv` (61048 bytes)
- `gate_csv`: `/workspace/research/cycle-fullrank-residual-lowstate-proxy/artifacts/C33_fullrank_residual_lowstate_proxy_20260501T000000Z/gate.csv` (2348 bytes)
- `seed_pairs_csv`: `/workspace/research/cycle-fullrank-residual-lowstate-proxy/artifacts/C33_fullrank_residual_lowstate_proxy_20260501T000000Z/seed_pairs.csv` (9243 bytes)
- `eval_curves_csv`: `/workspace/research/cycle-fullrank-residual-lowstate-proxy/artifacts/C33_fullrank_residual_lowstate_proxy_20260501T000000Z/eval_curves.csv` (534422 bytes)
- `summary_json`: `/workspace/research/cycle-fullrank-residual-lowstate-proxy/artifacts/C33_fullrank_residual_lowstate_proxy_20260501T000000Z/summary.json` (25409 bytes)
- `events_jsonl`: `/workspace/research/cycle-fullrank-residual-lowstate-proxy/artifacts/C33_fullrank_residual_lowstate_proxy_20260501T000000Z/events.jsonl` (260751 bytes)

## Limitations

- `fullrank_residual_norm_proxy` is a simple local proxy: it stores scalar per-tensor gradient-RMS EMA, scalar target-norm EMA, and previous update norm, then applies the current full gradient direction scaled to the low-state target norm.
- Single tiny MLP and cached subsets only; no convolutional, transformer, full-dataset, or long-horizon convergence coverage.
- AdamW is tuned over a small LR/WD grid. Wider grids could change the tuned reference and therefore the gate.
- The proxy is not faithful Fira and does not implement Fira's complete optimizer mechanics; source anchors are only motivation boundaries.
- Proxy tuning is intentionally compact; broader norm targets, grouping choices, or limiter schedules could change which config is strongest.
- Results are a fast-lane baseline-control audit; they should be handed to result critique before changing broader research direction.
