# C25 Layerwise Oracle Controls

## Summary
Run ID: `C25_smoke_20260501T000000Z`. Tasks `sklearn_digits`, seeds `0`, `37` trajectories, elapsed `0.59` sec, peak RSS `775.5` MB.
Recommendation: **scout_only_no_promote**. Only one task was run; C25 gate requires at least two tasks.

## Changed Paths

- `/workspace/research/cycle-layerwise-oracle-controls/layerwise_oracle_controls.py`
- `/workspace/research/cycle-layerwise-oracle-controls/C25_smoke.md`
- `/workspace/research/cycle-layerwise-oracle-controls/results/C25_smoke_20260501T000000Z`

## Commands Run

```bash
uv run --with torch --with scikit-learn --with numpy --with datasets /opt/venv/bin/python3 /workspace/research/cycle-layerwise-oracle-controls/layerwise_oracle_controls.py --smoke --run-id C25_smoke_20260501T000000Z --report-path /workspace/research/cycle-layerwise-oracle-controls/C25_smoke.md --output-dir /workspace/research/cycle-layerwise-oracle-controls/results
```

## Method

- Dataset/model: sklearn digits first; optional MNIST/Fashion-MNIST from local `/data` when requested. All tasks use a small MLP with three `Linear` layers.
- Search space: static assignments over `['net.0', 'net.2', 'net.4']` with families `adamw`, `vonly_adamw`, `nesterov`, and `adafactor_factored_v_proxy`.
- Fixed persistent-state budget: one fp32 slot per parameter, equal to uniform `vonly_adamw`/`nesterov`; task-specific budget bytes are recorded in `/workspace/research/cycle-layerwise-oracle-controls/results/C25_smoke_20260501T000000Z/C25_smoke_20260501T000000Z_task_meta.csv`.
- LR budget: compact grid adaptive LRs `(0.003,)` and Nesterov LRs `(0.1,)`. Mixed assignments use both; uniform families only consume their relevant axis.
- Baselines: uniform AdamW over-budget reference, uniform v-only, uniform Nesterov, uniform factored proxy, size-only same-budget allocation, random same-budget allocations, and best uniform same-byte baseline.
- Predictor: optimistic first-window predictor chooses the same-budget static config with best first-20-step validation-loss AUC, then reports its full-horizon final loss. This is a predictor-value upper-bound, not a deployable cheap rule.

## Gate

| tasks | oracle_ge_3pct | predictor_gate | promote | recommendation |
| --- | --- | --- | --- | --- |
| 1 | 0 | 0 | False | scout_only_no_promote |

## Oracle And Controls

| task | oracle_loss | uniform_loss | oracle_gain_% | pred_loss | pred_recovers | size_loss | random_best | adamw_ref |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sklearn_digits | 2.1857 | 2.1857 | 0.0000 | 2.1857 | nan | 2.2088 | 2.2467 | 2.2241 |

## Oracle Assignments

| task | oracle | signature | bytes | acc | uniform | predictor |
| --- | --- | --- | --- | --- | --- | --- |
| sklearn_digits | uniform_adafactor_factored_v_proxy|a0.003|m0.1 | net.0:adafactor_factored_v_proxy,net.2:adafactor_factored_v_proxy,net.4:adafactor_factored_v_proxy | 2640 | 0.2981 | uniform_adafactor_factored_v_proxy|a0.003|m0.1 | uniform_adafactor_factored_v_proxy|a0.003|m0.1 |

## Top Configs By Task

| task | run_spec | tags | bytes | early_auc | loss | acc |
| --- | --- | --- | --- | --- | --- | --- |
| sklearn_digits | uniform_adafactor_factored_v_proxy|a0.003|m0.1 | oracle_candidate|same_budget|uniform | 2640 | 2.2774 | 2.1857 | 0.2981 |
| sklearn_digits | assign_FFV|a0.003|m0.1 | oracle_candidate|same_budget | 6056 | 2.2782 | 2.1881 | 0.3036 |
| sklearn_digits | assign_FFA|a0.003|m0.1 | oracle_candidate|same_budget | 9936 | 2.2784 | 2.1927 | 0.2897 |
| sklearn_digits | assign_VFF|a0.003|m0.1 | oracle_candidate|same_budget | 26576 | 2.2789 | 2.1939 | 0.2786 |
| sklearn_digits | assign_FVF|a0.003|m0.1 | oracle_candidate|same_budget | 38736 | 2.2793 | 2.1972 | 0.2479 |
| sklearn_digits | assign_VFV|a0.003|m0.1 | oracle_candidate|same_budget | 29992 | 2.2797 | 2.1973 | 0.2813 |
| sklearn_digits | assign_FVV|a0.003|m0.1 | oracle_candidate|same_budget | 42152 | 2.2800 | 2.2001 | 0.2479 |
| sklearn_digits | assign_AFF|a0.003|m0.1 | oracle_candidate|same_budget | 51536 | 2.2790 | 2.2012 | 0.2396 |
| sklearn_digits | assign_VFA|a0.003|m0.1 | oracle_candidate|same_budget | 33872 | 2.2799 | 2.2017 | 0.2591 |
| sklearn_digits | assign_FVA|a0.003|m0.1 | oracle_candidate|same_budget | 46032 | 2.2802 | 2.2042 | 0.2340 |

## Artifacts

- Summary JSON: `/workspace/research/cycle-layerwise-oracle-controls/results/C25_smoke_20260501T000000Z/C25_smoke_20260501T000000Z_summary.json`
- Trajectory CSV: `/workspace/research/cycle-layerwise-oracle-controls/results/C25_smoke_20260501T000000Z/C25_smoke_20260501T000000Z_trajectories.csv`
- Config means CSV: `/workspace/research/cycle-layerwise-oracle-controls/results/C25_smoke_20260501T000000Z/C25_smoke_20260501T000000Z_config_means.csv`
- Gate CSV: `/workspace/research/cycle-layerwise-oracle-controls/results/C25_smoke_20260501T000000Z/C25_smoke_20260501T000000Z_gate.csv`
- Task metadata CSV: `/workspace/research/cycle-layerwise-oracle-controls/results/C25_smoke_20260501T000000Z/C25_smoke_20260501T000000Z_task_meta.csv`
- Step CSV: `/workspace/research/cycle-layerwise-oracle-controls/results/C25_smoke_20260501T000000Z/C25_smoke_20260501T000000Z_steps.csv`
- JSONL log: `/workspace/research/cycle-layerwise-oracle-controls/results/C25_smoke_20260501T000000Z/C25_smoke_20260501T000000Z.jsonl`

## Limitations

- Static oracle is searched on tiny MLPs only; it does not establish value for CNNs, transformers, or longer horizons.
- Same-byte means same fixed budget cap, not exact byte equality for every candidate; lower-byte candidates are allowed under the cap.
- The first-20-step predictor is optimistic because it ranks all candidate assignments by early validation AUC. A practical predictor would need cheaper layer diagnostics.
- `adafactor_factored_v_proxy` is a local proxy for matrix weights with v-only fallback for biases, not a faithful Adafactor implementation.
- Results are preliminary single-harness evidence; seed variance remains visible in the per-trajectory CSV.
