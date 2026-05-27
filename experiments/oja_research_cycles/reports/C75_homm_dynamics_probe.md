# C75 Homogeneous Momentum Dynamics Probe

## Summary

Decision: **stop_nonstationary_worse_than_nesterov**. This was a no-training deterministic math replay of a local HomM-style proxy against SGDM, Nesterov, normalized momentum, HomM ablations, normalized-gradient, and simple AdamW controls. The local method is explicitly marked `is_proxy=true`, `proxy_target=HomM`; no primary-source HomM equations were implemented.

## Proxy Equation

For the HomM proxy, with learning rate $\eta$, momentum $\beta=0.9$, and homogeneity exponent $\alpha=1$, the replay uses

$$h_\alpha(g)=g/(\lVert g\rVert_2+\epsilon)^\alpha.$$

The semi-implicit proxy evaluates the objective gradient at a momentum lookahead point

$$y_t=x_t-\eta\beta v_t,$$

then applies

$$v_{t+1}=\beta v_t+h_\alpha(\nabla f_t(y_t)), \quad x_{t+1}=x_t-\eta v_{t+1}.$$

`homm_ablation_homogeneous_scaling_disabled` sets $\alpha=0$ and uses raw gradients at the same lookahead point. `homm_ablation_semiimplicit_disabled` keeps $\alpha=1$ but evaluates the gradient at $x_t$; in this replay that is algebraically the same update rule as the `normalized_momentum` control.

## Method

- Run ID: `C75_homm_dynamics_probe_20260501T000000Z`
- Runtime: `7.62` sec CPU replay; no GPU and no training.
- Objectives: scalar quadratic, 16D diagonal ill-conditioned quadratic with condition number 1000, and deterministic nonstationary scalar objective with two center/curvature switches.
- LR grid: `72` log-spaced points plus anchors from `1e-05` to `30`.
- Stability criterion: nonfinite state, objective above `1e+12`, or parameter norm above `1e+08` is divergent.
- Best LR selection: final objective for stationary quadratics; cumulative regret for nonstationary replay.
- Cosine-to-normalized-momentum uses the best stable normalized-momentum LR match from the replay grid for each selected method trajectory.

## Validation Commands

```bash
uv run --with numpy python -m py_compile /workspace/research/cycle-homm-dynamics-probe/homm_dynamics_probe.py
uv run --with numpy python /workspace/research/cycle-homm-dynamics-probe/homm_dynamics_probe.py --run-id C75_homm_dynamics_probe_20260501T000000Z --output-dir /workspace/research/cycle-homm-dynamics-probe --report-path /workspace/reports/C75_homm_dynamics_probe.md
```

## HomM Proxy Replay Rows

| objective | stable_lr_interval | max_stable_lr | divergence_count | best_lr | best_final_objective | best_cumulative_regret | best_switch_window_regret | state_bytes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ill_conditioned_quadratic | 1e-05..30 | 30 | 0 | 0.003 | 0.000187284 | 32580.2 |  | 128 |
| nonstationary_scalar | 1e-05..30 | 30 | 0 | 0.449345 | 0.0161264 | 150.601 | 108.412 | 8 |
| scalar_quadratic | 1e-05..30 | 30 | 0 | 0.00358391 | 1.36128e-07 | 679.976 |  | 8 |

## Normalized Gate Rows

| objective | max_stable_lr_ratio_vs_best_sgdm_or_nesterov | best_final_objective_ratio_vs_best_sgdm_or_nesterov | best_cumulative_regret_ratio_vs_best_sgdm_or_nesterov | nonstationary_regret_ratio_vs_nesterov | update_cosine_to_normalized_momentum_after_best_lr_rescaling | best_lr_rescale_to_normalized_momentum |
| --- | --- | --- | --- | --- | --- | --- |
| ill_conditioned_quadratic | 8370.73 | 2.78038e+12 | 14.5975 |  | 0.994215 | 0.984822 |
| nonstationary_scalar | 100 | 3915.48 | 1.99798 | 1.99798 | 0.351916 | 0.23198 |
| scalar_quadratic | 8.17091 | nan | 67.1581 |  | 0.989863 | 0.979298 |

## Nonstationary Scalar Behavior

| method_identity | max_stable_lr | best_cumulative_regret_ratio_vs_best_sgdm_or_nesterov | nonstationary_regret_ratio_vs_nesterov | nonstationary_switch_regret_ratio_vs_nesterov | update_cosine_to_normalized_momentum_after_best_lr_rescaling |
| --- | --- | --- | --- | --- | --- |
| adamw_simple | 30 | 5.62062 | 5.62062 | 5.79356 | 0.407 |
| homm_ablation_homogeneous_scaling_disabled | 0.103274 | 0.509225 | 0.509225 | 0.392104 | 0.312503 |
| homm_ablation_semiimplicit_disabled | 30 | 6.11277 | 6.11277 | 6.12856 | 1 |
| homm_proxy_alpha1_semiimplicit | 30 | 1.99798 | 1.99798 | 1.79458 | 0.351916 |
| nesterov | 0.103274 | 1 | 1 | 1 | 0.213799 |
| normalized_gradient | 30 | 2.6225 | 2.6225 | 2.24909 | 0.143607 |
| normalized_momentum | 30 | 6.11277 | 6.11277 | 6.12856 | 1 |
| sgdm | 0.3 | 6.4822 | 6.4822 | 6.57998 | 0.376788 |

## Decision Reasons

- nonstationary_scalar: cumulative regret ratio vs Nesterov was 1.998.

## Artifacts

- `per_config_csv`: `/workspace/research/cycle-homm-dynamics-probe/artifacts/C75_homm_dynamics_probe_20260501T000000Z/per_config.csv` (691521 bytes)
- `aggregate_csv`: `/workspace/research/cycle-homm-dynamics-probe/artifacts/C75_homm_dynamics_probe_20260501T000000Z/aggregate.csv` (6822 bytes)
- `normalized_aggregate_csv`: `/workspace/research/cycle-homm-dynamics-probe/artifacts/C75_homm_dynamics_probe_20260501T000000Z/normalized_aggregate.csv` (4820 bytes)
- `trajectory_sidecar_csv`: `/workspace/research/cycle-homm-dynamics-probe/artifacts/C75_homm_dynamics_probe_20260501T000000Z/trajectory_sidecar.csv` (41889 bytes)
- `summary_json`: `/workspace/research/cycle-homm-dynamics-probe/artifacts/C75_homm_dynamics_probe_20260501T000000Z/summary.json` (7154 bytes)
- `events_jsonl`: `/workspace/research/cycle-homm-dynamics-probe/artifacts/C75_homm_dynamics_probe_20260501T000000Z/events.jsonl` (4177 bytes)

## Changed Files

- `/workspace/research/cycle-homm-dynamics-probe/homm_dynamics_probe.py`
- `/workspace/reports/C75_homm_dynamics_probe.md`

## Limitations

- This is a local proxy, not an exact HomM implementation from a checked primary source.
- The objectives are analytic toy replays; no cached-task training, minibatch noise, model gradients, or GPU behavior was tested.
- Stability uses a finite-horizon boundedness criterion over the declared LR grid, not an analytic proof of stability.
- The nonstationary replay is deterministic and single-scenario; it is useful for first-gate dynamics only.
- Cosine equivalence is evaluated by matching each selected best stable trajectory to the closest stable normalized-momentum LR in the replay grid; it does not prove global algebraic equivalence outside the explicitly identical semi-implicit-disabled ablation.
