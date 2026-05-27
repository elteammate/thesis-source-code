# C27 Replayable Optimizer Stress Tests

## Summary
Decision: **STOP**. The pooled task-local rank correlation was `-0.376` and the replay flags caught `3` distinct historical failure categories (`9` task-level flags). Promotion required correlation `>=0.5` and at least two caught failure categories.

## Method
- Run ID: `C27_replayable_optimizer_stress_20260501T000000Z`.
- Tasks: `sklearn_digits,mnist,fashion_mnist` using sklearn digits and local HF datasets under `/data/vision`.
- Trace seeds: `0,1`; replay seeds: `0,1`.
- Short trace: `24` real gradient steps per task/seed from `TinyMLP` with AdamW trace motion, batch `128`.
- Fitted stream parameters: mean direction, low-rank covariance rank `8`, residual tail variance, lag autocorrelation, sign persistence, drift cosine, eigengap.
- Replay scenarios: `stationary_mean_noise, high_noise, drift_switch, mean_covariance_mismatch, low_rank_covariance_tail`.
- Replay update rules: AdamW, v-only AdamW, SGD momentum, Nesterov, sign/Lion-like, block-Adafactor-like proxy.

## Commands
```bash
uv run --with torch --with scikit-learn --with numpy --with datasets --with pillow python -m py_compile /workspace/research/cycle-replayable-optimizer-stress/replayable_optimizer_stress.py
uv run --with torch --with scikit-learn --with numpy --with datasets --with pillow python /workspace/research/cycle-replayable-optimizer-stress/replayable_optimizer_stress.py --run-id C27_smoke_20260501T000000Z --tasks sklearn_digits --trace-seeds 0 --replay-seeds 0 --trace-steps 4 --replay-steps 8 --early-steps 4 --batch-size 64 --rank 2 --report-path /workspace/research/cycle-replayable-optimizer-stress/C27_smoke.md --smoke-report-path /workspace/research/cycle-replayable-optimizer-stress/C27_smoke.md
uv run --with torch --with scikit-learn --with numpy --with datasets --with pillow python -m py_compile /workspace/research/cycle-replayable-optimizer-stress/replayable_optimizer_stress.py
uv run --with torch --with scikit-learn --with numpy --with datasets --with pillow python /workspace/research/cycle-replayable-optimizer-stress/replayable_optimizer_stress.py --run-id C27_replayable_optimizer_stress_20260501T000000Z --tasks sklearn_digits,mnist,fashion_mnist --trace-seeds 0,1 --replay-seeds 0,1 --trace-steps 24 --replay-steps 80 --early-steps 30 --batch-size 128 --rank 8 --torch-threads 2 --report-path /workspace/reports/C27_replayable_optimizer_stress.md
uv run --with torch --with scikit-learn --with numpy --with datasets --with pillow python -m py_compile /workspace/research/cycle-replayable-optimizer-stress/replayable_optimizer_stress.py
uv run --with torch --with scikit-learn --with numpy --with datasets --with pillow python /workspace/research/cycle-replayable-optimizer-stress/replayable_optimizer_stress.py --run-id C27_replayable_optimizer_stress_20260501T000000Z --tasks sklearn_digits,mnist,fashion_mnist --trace-seeds 0,1 --replay-seeds 0,1 --trace-steps 24 --replay-steps 80 --early-steps 30 --batch-size 128 --rank 8 --torch-threads 2 --report-path /workspace/reports/C27_replayable_optimizer_stress.md
uv run --with torch --with scikit-learn --with numpy --with datasets --with pillow python -m py_compile /workspace/research/cycle-replayable-optimizer-stress/replayable_optimizer_stress.py
uv run --with torch --with scikit-learn --with numpy --with datasets --with pillow python /workspace/research/cycle-replayable-optimizer-stress/replayable_optimizer_stress.py --run-id C27_replayable_optimizer_stress_20260501T000000Z --tasks sklearn_digits,mnist,fashion_mnist --trace-seeds 0,1 --replay-seeds 0,1 --trace-steps 24 --replay-steps 80 --early-steps 30 --batch-size 128 --rank 8 --torch-threads 2 --report-path /workspace/reports/C27_replayable_optimizer_stress.md
```

## Results
- Runtime/device: CPU, torch threads `2`, elapsed `29.33` sec, peak RSS `1093.5` MB, CUDA memory `0 GB`.
- Artifact directory: `/workspace/research/cycle-replayable-optimizer-stress/artifacts/C27_replayable_optimizer_stress_20260501T000000Z`.
- `events.jsonl`: `18874` bytes
- `failure_flags.csv`: `1112` bytes
- `historical_rank_inputs.csv`: `6549` bytes
- `rank_correlations.csv`: `885` bytes
- `replay_best.csv`: `2847` bytes
- `replay_config_means.csv`: `39660` bytes
- `replay_raw.csv`: `163171` bytes
- `replay_scenario_ranks.csv`: `12212` bytes
- `summary.json`: `4828` bytes
- `trace_summaries.csv`: `1465` bytes

### Trace Summary
| task | seed | mean norm | noise/mean | lag autocorr | sign persistence | eigengap | drift cosine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sklearn_digits | 0 | 0.2273 | 5.344 | 0.294 | 0.730 | 1.392 | 0.019 |
| sklearn_digits | 1 | 0.2604 | 4.917 | 0.385 | 0.767 | 2.525 | 0.039 |
| mnist | 0 | 0.1737 | 11.318 | 0.103 | 0.721 | 1.293 | -0.522 |
| mnist | 1 | 0.1646 | 11.797 | 0.173 | 0.727 | 1.424 | -0.536 |
| fashion_mnist | 0 | 0.2234 | 10.022 | 0.185 | 0.715 | 1.513 | -0.244 |
| fashion_mnist | 1 | 0.2661 | 9.377 | 0.151 | 0.726 | 1.492 | -0.100 |

### Replay Best Rows
| task | optimizer | mean scenario rank | best early scenario | early AUC | best final scenario | final proxy loss |
| --- | --- | ---: | --- | ---: | --- | ---: |
| fashion_mnist | sgd_momentum | 1.40 | drift_switch@0.3 | -7.6435 | drift_switch@0.3 | -41.6463 |
| fashion_mnist | nesterov | 2.40 | drift_switch@0.3 | -7.5172 | drift_switch@0.3 | -40.4554 |
| fashion_mnist | adamw | 2.80 | drift_switch@0.01 | -2.0382 | drift_switch@0.01 | -10.7829 |
| fashion_mnist | sign_lion_proxy | 3.40 | drift_switch@0.003 | -1.4482 | stationary_mean_noise@0.003 | -7.2428 |
| fashion_mnist | adafactor_block_proxy | 5.40 | drift_switch@0.003 | -0.7413 | drift_switch@0.003 | -2.2673 |
| fashion_mnist | vonly_adamw | 5.60 | drift_switch@0.003 | -0.4652 | drift_switch@0.001 | -1.3223 |
| mnist | sgd_momentum | 1.20 | drift_switch@0.3 | -6.6480 | drift_switch@0.3 | -52.2445 |
| mnist | nesterov | 1.80 | drift_switch@0.3 | -6.6721 | drift_switch@0.3 | -52.3435 |
| mnist | adamw | 3.40 | drift_switch@0.01 | -1.9787 | stationary_mean_noise@0.01 | -14.0747 |
| mnist | sign_lion_proxy | 3.60 | drift_switch@0.003 | -1.4355 | stationary_mean_noise@0.003 | -10.0738 |
| mnist | adafactor_block_proxy | 5.00 | drift_switch@0.003 | -0.9402 | drift_switch@0.003 | -5.2406 |
| mnist | vonly_adamw | 6.00 | drift_switch@0.003 | -0.4710 | drift_switch@0.003 | -2.5259 |
| sklearn_digits | nesterov | 2.00 | drift_switch@0.3 | -9.8039 | drift_switch@0.3 | -62.1861 |
| sklearn_digits | sgd_momentum | 2.00 | drift_switch@0.3 | -9.2895 | drift_switch@0.3 | -61.4613 |
| sklearn_digits | adamw | 2.40 | drift_switch@0.03 | -9.4872 | drift_switch@0.03 | -43.9277 |
| sklearn_digits | sign_lion_proxy | 3.60 | drift_switch@0.01 | -5.3451 | drift_switch@0.01 | -26.6679 |
| sklearn_digits | adafactor_block_proxy | 5.20 | drift_switch@0.01 | -4.6712 | drift_switch@0.01 | -18.9693 |
| sklearn_digits | vonly_adamw | 5.80 | drift_switch@0.01 | -3.1371 | drift_switch@0.01 | -12.6931 |

### Rank Correlations
| source | task | n | Spearman rho | common optimizers |
| --- | --- | ---: | ---: | --- |
| C18b | fashion_mnist | 6 | -0.311 | adafactor_block_proxy,adamw,nesterov,sgd_momentum,sign_lion_proxy,vonly_adamw |
| C18b | mnist | 6 | -0.415 | adafactor_block_proxy,adamw,nesterov,sgd_momentum,sign_lion_proxy,vonly_adamw |
| C18b | sklearn_digits | 6 | -0.442 | adafactor_block_proxy,adamw,nesterov,sgd_momentum,sign_lion_proxy,vonly_adamw |
| C19 | fashion_mnist | 5 | -0.384 | adamw,nesterov,sgd_momentum,sign_lion_proxy,vonly_adamw |
| C19 | mnist | 5 | -0.473 | adamw,nesterov,sgd_momentum,sign_lion_proxy,vonly_adamw |
| C19 | sklearn_digits | 5 | -0.235 | adamw,nesterov,sgd_momentum,sign_lion_proxy,vonly_adamw |
| C16 | sklearn_digits | 4 | 0.650 | adamw,sgd_momentum,sign_lion_proxy,vonly_adamw |
| pooled | all_comparable | 37 | -0.376 | task-local pooled ranks |

### Caught And Missed Failure Flags
| failure | task | predicted | source present | early gap vs AdamW | final gap vs AdamW | notes |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| v-only failure | fashion_mnist | True | True | 0.772 | 0.877 |  |
| sign/Lion early-AUC harm | fashion_mnist | True | True | 0.289 | 0.328 |  |
| proxy frontier task dependence | fashion_mnist | True | True | 0.636 | 0.790 |  |
| v-only failure | mnist | True | True | 0.762 | 0.821 |  |
| sign/Lion early-AUC harm | mnist | True | True | 0.275 | 0.284 |  |
| proxy frontier task dependence | mnist | True | True | 0.525 | 0.628 |  |
| v-only failure | sklearn_digits | True | True | 0.669 | 0.711 |  |
| sign/Lion early-AUC harm | sklearn_digits | True | True | 0.437 | 0.393 |  |
| proxy frontier task dependence | sklearn_digits | True | True | 0.508 | 0.568 |  |
| noise-schedule selector collapse | all | False | True |  |  | {"fashion_mnist": "scheduled_batch", "mnist": "scheduled_batch", "sklearn_digits": "fixed_large"} |

## Missing Historical Sources
- None. C16, C18b, C19, and C24 artifact sources were present.

## Negative And Null Findings
- The replay score is a proxy local-update loss, not a real training loss. It can flag optimizer dynamics but cannot certify convergence rankings.
- The synthetic stress did not encode task labels; however, the C24 schedule-collapse check uses a hand-written noise-band selector over fitted noise/mean ratios, so it is weaker evidence than optimizer replay rankings.

## Recommendation
Stop as an unfaithful synthetic stress for decision-making until the proxy loss is better calibrated against real early-loss AUC.

## Limitations
- CPU-only short traces with small MLPs; no GPU kernels, convolutional models, transformers, or full-dataset convergence were validated.
- Replay streams keep only low-rank covariance plus isotropic tail and approximate autocorrelation; minibatch-label structure is discarded.
- Rank correlations are based on available historical artifacts and task-local early-AUC rankings. A missing or changed historical artifact would change the comparison set.
