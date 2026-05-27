# C27 Replayable Optimizer Stress Tests

## Summary
Decision: **PROMOTE**. The pooled task-local rank correlation was `0.868` and the replay flags caught `3` historical failures. Promotion required correlation `>=0.5` and at least two caught failures.

## Method
- Run ID: `C27_smoke_20260501T000000Z`.
- Tasks: `sklearn_digits` using sklearn digits and local HF datasets under `/data/vision`.
- Trace seeds: `0`; replay seeds: `0`.
- Short trace: `4` real gradient steps per task/seed from `TinyMLP` with AdamW trace motion, batch `64`.
- Fitted stream parameters: mean direction, low-rank covariance rank `2`, residual tail variance, lag autocorrelation, sign persistence, drift cosine, eigengap.
- Replay scenarios: `stationary_mean_noise, high_noise, drift_switch, mean_covariance_mismatch, low_rank_covariance_tail`.
- Replay update rules: AdamW, v-only AdamW, SGD momentum, Nesterov, sign/Lion-like, block-Adafactor-like proxy.

## Commands
```bash
uv run --with torch --with scikit-learn --with numpy --with datasets --with pillow python /workspace/research/cycle-replayable-optimizer-stress/replayable_optimizer_stress.py --run-id C27_smoke_20260501T000000Z --tasks sklearn_digits --trace-seeds 0 --replay-seeds 0 --trace-steps 4 --replay-steps 8 --early-steps 4 --batch-size 64 --rank 2 --report-path /workspace/research/cycle-replayable-optimizer-stress/C27_smoke.md --smoke-report-path /workspace/research/cycle-replayable-optimizer-stress/C27_smoke.md
```

## Results
- Runtime/device: CPU, torch threads `2`, elapsed `0.57` sec, peak RSS `783.5` MB, CUDA memory `0 GB`.
- Artifact directory: `/workspace/research/cycle-replayable-optimizer-stress/artifacts/C27_smoke_20260501T000000Z`.
- `events.jsonl`: `1979` bytes
- `failure_flags.csv`: `531` bytes
- `historical_rank_inputs.csv`: `6549` bytes
- `rank_correlations.csv`: `451` bytes
- `replay_best.csv`: `1213` bytes
- `replay_config_means.csv`: `13777` bytes
- `replay_raw.csv`: `14182` bytes
- `replay_scenario_ranks.csv`: `4262` bytes
- `summary.json`: `2246` bytes
- `trace_summaries.csv`: `322` bytes

### Trace Summary
| task | seed | mean norm | noise/mean | lag autocorr | sign persistence | eigengap | drift cosine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sklearn_digits | 0 | 0.2018 | 1.372 | -0.196 | 0.678 | 2.751 | 0.194 |

### Replay Best Rows
| task | optimizer | mean scenario rank | best early scenario | early AUC | best final scenario | final proxy loss |
| --- | --- | ---: | --- | ---: | --- | ---: |
| sklearn_digits | adafactor_block_proxy | 2.60 | stationary_mean_noise@0.01 | -2.0471 | stationary_mean_noise@0.01 | -6.3855 |
| sklearn_digits | adamw | 2.60 | stationary_mean_noise@0.03 | -3.0749 | stationary_mean_noise@0.03 | -10.0476 |
| sklearn_digits | sign_lion_proxy | 3.20 | stationary_mean_noise@0.01 | -1.3251 | stationary_mean_noise@0.01 | -4.3799 |
| sklearn_digits | vonly_adamw | 3.20 | stationary_mean_noise@0.01 | -1.1077 | stationary_mean_noise@0.01 | -3.5224 |
| sklearn_digits | nesterov | 4.00 | low_rank_covariance_tail@0.3 | -0.7805 | low_rank_covariance_tail@0.3 | -3.1257 |
| sklearn_digits | sgd_momentum | 5.40 | low_rank_covariance_tail@0.3 | -0.5792 | low_rank_covariance_tail@0.3 | -2.6742 |

### Rank Correlations
| source | task | n | Spearman rho | common optimizers |
| --- | --- | ---: | ---: | --- |
| C18b | sklearn_digits | 6 | 0.774 | adafactor_block_proxy,adamw,nesterov,sgd_momentum,sign_lion_proxy,vonly_adamw |
| C19 | sklearn_digits | 5 | 0.730 | adamw,nesterov,sgd_momentum,sign_lion_proxy,vonly_adamw |
| C16 | sklearn_digits | 4 | 0.419 | adamw,sgd_momentum,sign_lion_proxy,vonly_adamw |
| pooled | all_comparable | 15 | 0.868 | task-local pooled ranks |

### Caught And Missed Failure Flags
| failure | task | predicted | source present | early gap vs AdamW | final gap vs AdamW | notes |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| v-only failure | sklearn_digits | True | True | 0.640 | 0.649 |  |
| sign/Lion early-AUC harm | sklearn_digits | True | True | 0.569 | 0.564 |  |
| proxy frontier task dependence | sklearn_digits | True | True | 0.334 | 0.364 |  |
| noise-schedule selector collapse | all | False | True |  |  | {"sklearn_digits": "fixed_large"} |

## Missing Historical Sources
- None. C16, C18b, C19, and C24 artifact sources were present.

## Negative And Null Findings
- The replay score is a proxy local-update loss, not a real training loss. It can flag optimizer dynamics but cannot certify convergence rankings.
- The synthetic stress did not encode task labels; however, the C24 schedule-collapse check uses a hand-written noise-band selector over fitted noise/mean ratios, so it is weaker evidence than optimizer replay rankings.

## Recommendation
Promote this as a cheap preflight only if the gate above passes. 

## Limitations
- CPU-only short traces with small MLPs; no GPU kernels, convolutional models, transformers, or full-dataset convergence were validated.
- Replay streams keep only low-rank covariance plus isotropic tail and approximate autocorrelation; minibatch-label structure is discarded.
- Rank correlations are based on available historical artifacts and task-local early-AUC rankings. A missing or changed historical artifact would change the comparison set.
