# C25 Layerwise Oracle Controls

## Summary
Run ID: `C25_layerwise_oracle_controls_20260501T041000Z`. Tasks `sklearn_digits,mnist,fashion_mnist`, seeds `0,1,2`, `1557` trajectories, elapsed `94.80` sec, peak RSS `905.0` MB.
Recommendation: **stop**. Oracle beat uniform on at least two tasks, but not the best size/random/uniform same-budget control by >=3% on two tasks.

## Changed Paths

- `/workspace/research/cycle-layerwise-oracle-controls/layerwise_oracle_controls.py`
- `/workspace/research/cycle-layerwise-oracle-controls/C25_smoke.md`
- `/workspace/reports/C25_layerwise_oracle_controls.md`
- `/workspace/research/cycle-layerwise-oracle-controls/results/C25_layerwise_oracle_controls_20260501T041000Z`

## Commands Run

```bash
uv run --with torch --with scikit-learn --with numpy --with datasets python -m py_compile /workspace/research/cycle-layerwise-oracle-controls/layerwise_oracle_controls.py
uv run --with torch --with scikit-learn --with numpy --with datasets python /workspace/research/cycle-layerwise-oracle-controls/layerwise_oracle_controls.py --smoke --run-id C25_smoke_20260501T000000Z --report-path /workspace/research/cycle-layerwise-oracle-controls/C25_smoke.md --output-dir /workspace/research/cycle-layerwise-oracle-controls/results
uv run --with torch --with scikit-learn --with numpy --with datasets /opt/venv/bin/python3 /workspace/research/cycle-layerwise-oracle-controls/layerwise_oracle_controls.py --tasks sklearn_digits,mnist,fashion_mnist --seeds 0,1,2 --steps 80 --early-steps 20 --eval-every 5 --batch-size 64 --adaptive-lrs 0.003,0.01,0.03 --momentum-lrs 0.1,0.3 --run-id C25_layerwise_oracle_controls_20260501T041000Z --output-dir /workspace/research/cycle-layerwise-oracle-controls/results --report-path /workspace/reports/C25_layerwise_oracle_controls.md
```

## Method

- Dataset/model: sklearn digits first; optional MNIST/Fashion-MNIST from local `/data` when requested. All tasks use a small MLP with three `Linear` layers.
- Search space: static assignments over `['net.0', 'net.2', 'net.4']` with families `adamw`, `vonly_adamw`, `nesterov`, and `adafactor_factored_v_proxy`.
- Fixed persistent-state budget: one fp32 slot per parameter, equal to uniform `vonly_adamw`/`nesterov`; task-specific budget bytes are recorded in `/workspace/research/cycle-layerwise-oracle-controls/results/C25_layerwise_oracle_controls_20260501T041000Z/C25_layerwise_oracle_controls_20260501T041000Z_task_meta.csv`.
- LR budget: compact grid adaptive LRs `(0.003, 0.01, 0.03)` and Nesterov LRs `(0.1, 0.3)`. Mixed assignments use both; uniform families only consume their relevant axis.
- Baselines: uniform AdamW over-budget reference, uniform v-only, uniform Nesterov, uniform factored proxy, size-only same-budget allocation, random same-budget allocations, and best uniform same-byte baseline.
- Predictor: optimistic first-window predictor chooses the same-budget static config with best first-20-step validation-loss AUC, then reports its full-horizon final loss. This is a predictor-value upper-bound, not a deployable cheap rule.

## Gate

| tasks | oracle_ge_3pct | control_ge_3pct | predictor_gate | promote | recommendation |
| --- | --- | --- | --- | --- | --- |
| 3 | 3 | 0 | 0 | False | stop |

## Oracle And Controls

| task | oracle_loss | uniform_loss | oracle_gain_% | control_gain_% | pred_loss | pred_recovers | size_loss | random_best | adamw_ref |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sklearn_digits | 0.1427 | 0.1945 | 26.6561 | 2.7720 | 0.2434 | -0.9413 | 0.1468 | 0.1468 | 0.1778 |
| mnist | 0.3704 | 0.3945 | 6.1051 | 0.0000 | 0.4627 | -2.8345 | 0.4180 | 0.3704 | 0.4250 |
| fashion_mnist | 0.6468 | 0.7071 | 8.5397 | 1.9763 | 0.6958 | 0.1878 | 0.6958 | 0.6598 | 0.6781 |

## Oracle Assignments

| task | oracle | signature | bytes | acc | uniform | predictor |
| --- | --- | --- | --- | --- | --- | --- |
| sklearn_digits | assign_AFN|a0.01|m0.3 | net.0:adamw,net.2:adafactor_factored_v_proxy,net.4:nesterov | 54952 | 0.9554 | uniform_nesterov|a0.003|m0.1 | assign_AFA|a0.03|m0.1 |
| mnist | assign_NVV|a0.003|m0.3 | net.0:nesterov,net.2:vonly_adamw,net.4:vonly_adamw | 473128 | 0.8906 | uniform_nesterov|a0.003|m0.1 | assign_FAA|a0.01|m0.1 |
| fashion_mnist | assign_NFA|a0.003|m0.3 | net.0:nesterov,net.2:adafactor_factored_v_proxy,net.4:adamw | 413776 | 0.7601 | uniform_nesterov|a0.003|m0.1 | assign_FAA|a0.003|m0.1 |

## Top Configs By Task

| task | run_spec | tags | bytes | early_auc | loss | acc |
| --- | --- | --- | --- | --- | --- | --- |
| sklearn_digits | assign_AFN|a0.01|m0.3 | oracle_candidate|same_budget | 54952 | 1.1566 | 0.1427 | 0.9554 |
| sklearn_digits | assign_AFA|a0.01|m0.1 | oracle_candidate|random_same_budget|same_budget|size_only | 58832 | 1.1290 | 0.1468 | 0.9573 |
| sklearn_digits | assign_AFN|a0.01|m0.1 | oracle_candidate|same_budget | 54952 | 1.2105 | 0.1505 | 0.9554 |
| sklearn_digits | assign_NFN|a0.003|m0.3 | oracle_candidate|same_budget | 29992 | 1.6553 | 0.1510 | 0.9536 |
| sklearn_digits | assign_NFA|a0.01|m0.3 | oracle_candidate|same_budget | 33872 | 1.3757 | 0.1517 | 0.9554 |
| sklearn_digits | assign_AFN|a0.03|m0.1 | oracle_candidate|same_budget | 54952 | 1.1031 | 0.1527 | 0.9554 |
| sklearn_digits | assign_NFV|a0.01|m0.3 | oracle_candidate|same_budget | 29992 | 1.4773 | 0.1532 | 0.9526 |
| sklearn_digits | assign_AFF|a0.03|m0.1 | oracle_candidate|same_budget | 51536 | 1.2350 | 0.1551 | 0.9564 |
| sklearn_digits | assign_NNV|a0.01|m0.1 | oracle_candidate|same_budget | 66088 | 1.7656 | 0.1554 | 0.9582 |
| sklearn_digits | assign_AFN|a0.003|m0.3 | oracle_candidate|same_budget | 54952 | 1.5652 | 0.1601 | 0.9526 |
| mnist | assign_NVV|a0.003|m0.3 | oracle_candidate|random_same_budget|same_budget | 473128 | 1.4550 | 0.3704 | 0.8906 |
| mnist | assign_NFA|a0.01|m0.3 | oracle_candidate|same_budget | 413776 | 1.3475 | 0.3707 | 0.8942 |
| mnist | assign_NFA|a0.01|m0.1 | oracle_candidate|same_budget | 413776 | 1.3777 | 0.3751 | 0.8971 |
| mnist | assign_NVN|a0.003|m0.1 | oracle_candidate|same_budget | 473128 | 1.6532 | 0.3754 | 0.8949 |
| mnist | assign_NFN|a0.01|m0.1 | oracle_candidate|same_budget | 408616 | 1.5937 | 0.3756 | 0.8916 |
| mnist | assign_FAN|a0.003|m0.3 | oracle_candidate|same_budget | 141416 | 1.3184 | 0.3819 | 0.8874 |
| mnist | assign_NVF|a0.003|m0.3 | oracle_candidate|same_budget | 468560 | 1.4316 | 0.3834 | 0.8896 |
| mnist | assign_NFN|a0.003|m0.1 | oracle_candidate|same_budget | 408616 | 1.6130 | 0.3860 | 0.8900 |
| mnist | assign_NFA|a0.003|m0.3 | oracle_candidate|same_budget | 413776 | 1.3952 | 0.3895 | 0.8877 |
| mnist | assign_NFV|a0.003|m0.3 | oracle_candidate|same_budget | 408616 | 1.4142 | 0.3909 | 0.8867 |
| fashion_mnist | assign_NFA|a0.003|m0.3 | oracle_candidate|same_budget | 413776 | 1.4452 | 0.6468 | 0.7601 |
| fashion_mnist | assign_NFA|a0.01|m0.1 | oracle_candidate|same_budget | 413776 | 1.5089 | 0.6509 | 0.7507 |
| fashion_mnist | assign_NFN|a0.003|m0.1 | oracle_candidate|same_budget | 408616 | 1.6412 | 0.6578 | 0.7461 |
| fashion_mnist | assign_NFA|a0.003|m0.1 | oracle_candidate|same_budget | 413776 | 1.5580 | 0.6594 | 0.7526 |
| fashion_mnist | assign_NVV|a0.003|m0.1 | oracle_candidate|random_same_budget|same_budget | 473128 | 1.6025 | 0.6598 | 0.7484 |
| fashion_mnist | assign_NFV|a0.003|m0.1 | oracle_candidate|same_budget | 408616 | 1.5811 | 0.6643 | 0.7471 |
| fashion_mnist | assign_NFF|a0.003|m0.1 | oracle_candidate|same_budget | 404048 | 1.5642 | 0.6662 | 0.7533 |
| fashion_mnist | assign_NNV|a0.003|m0.1 | oracle_candidate|random_same_budget|same_budget | 473128 | 1.7059 | 0.6692 | 0.7480 |
| fashion_mnist | assign_NVN|a0.003|m0.1 | oracle_candidate|same_budget | 473128 | 1.6587 | 0.6729 | 0.7396 |
| fashion_mnist | assign_NNF|a0.01|m0.1 | oracle_candidate|same_budget | 468560 | 1.6001 | 0.6747 | 0.7438 |

## Artifacts

- Summary JSON: `/workspace/research/cycle-layerwise-oracle-controls/results/C25_layerwise_oracle_controls_20260501T041000Z/C25_layerwise_oracle_controls_20260501T041000Z_summary.json`
- Trajectory CSV: `/workspace/research/cycle-layerwise-oracle-controls/results/C25_layerwise_oracle_controls_20260501T041000Z/C25_layerwise_oracle_controls_20260501T041000Z_trajectories.csv`
- Config means CSV: `/workspace/research/cycle-layerwise-oracle-controls/results/C25_layerwise_oracle_controls_20260501T041000Z/C25_layerwise_oracle_controls_20260501T041000Z_config_means.csv`
- Gate CSV: `/workspace/research/cycle-layerwise-oracle-controls/results/C25_layerwise_oracle_controls_20260501T041000Z/C25_layerwise_oracle_controls_20260501T041000Z_gate.csv`
- Task metadata CSV: `/workspace/research/cycle-layerwise-oracle-controls/results/C25_layerwise_oracle_controls_20260501T041000Z/C25_layerwise_oracle_controls_20260501T041000Z_task_meta.csv`
- Step CSV: `/workspace/research/cycle-layerwise-oracle-controls/results/C25_layerwise_oracle_controls_20260501T041000Z/C25_layerwise_oracle_controls_20260501T041000Z_steps.csv`
- JSONL log: `/workspace/research/cycle-layerwise-oracle-controls/results/C25_layerwise_oracle_controls_20260501T041000Z/C25_layerwise_oracle_controls_20260501T041000Z.jsonl`

## Limitations

- Static oracle is searched on tiny MLPs only; it does not establish value for CNNs, transformers, or longer horizons.
- Same-byte means same fixed budget cap, not exact byte equality for every candidate; lower-byte candidates are allowed under the cap.
- The first-20-step predictor is optimistic because it ranks all candidate assignments by early validation AUC. A practical predictor would need cheaper layer diagnostics.
- `adafactor_factored_v_proxy` is a local proxy for matrix weights with v-only fallback for biases, not a faithful Adafactor implementation.
- Results are preliminary single-harness evidence; seed variance remains visible in the per-trajectory CSV.
