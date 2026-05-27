# C78 optimizer stress-generator calibration

## Decision

Decision: `promote_support_tooling`.

The harness passes the support-tooling gate: historical calibration catches 4 stopped failure classes (clean_regression_guard, gradient_spike, high_lr_oscillation, update_clipping_equivalence) and preserves 3 known C38 C-AdamW control-positive rows with zero false rejects.

This is not a training result. It is a pre-training stress labeling and artifact-audit helper.

## Commands

```bash
uv run python -m py_compile /workspace/research/cycle-stress-generator-calibration/stress_generator_calibration.py
uv run python /workspace/research/cycle-stress-generator-calibration/stress_generator_calibration.py --out-dir /workspace/research/cycle-stress-generator-calibration/artifacts/C78_stress_generator_calibration_20260501T061700Z --run-id C78_stress_generator_calibration_20260501T061700Z --report-path /workspace/reports/C78_stress_generator_calibration.md --seed 123 --batches 18 --batch-size 64
```

## Inputs

- `/workspace/research/cycle-spike-norm-control/artifacts/C55_smoke_clean_spike_20260501T053000Z/normalized_methodology.csv`
- `/workspace/research/cycle-trust-ratio-large-batch-stress/artifacts/C66_trust_ratio_large_batch_stress_20260501T080000Z_cpu_digits_smoke/normalized_methodology.csv`
- `/workspace/research/cycle-vradam-velocity-damping/artifacts/C61_vradam_velocity_damping_20260501T054600Z_digits/normalized_methodology.csv`
- `/workspace/research/cycle-cautious-adamw-architecture-extension/artifacts/C38_cautious_adamw_architecture_extension_20260501T044200Z_pilot/normalized_methodology.csv`

## Generated Artifacts

- `historical_csv`: `/workspace/research/cycle-stress-generator-calibration/artifacts/C78_stress_generator_calibration_20260501T061700Z/historical_stress_calibration.csv`
- `replay_csv`: `/workspace/research/cycle-stress-generator-calibration/artifacts/C78_stress_generator_calibration_20260501T061700Z/stress_replay_diagnostics.csv`
- `summary_json`: `/workspace/research/cycle-stress-generator-calibration/artifacts/C78_stress_generator_calibration_20260501T061700Z/summary.json`

## Historical Calibration

| Caught class | Historical support | Reusable reject condition |
|---|---|---|
| `clean_regression_guard` | C55 clean false positives; C66 normal-batch trust-ratio harm | Reject stress-only candidates that also regress paired clean/no-op cells. |
| `gradient_spike` | C55 spike/norm reset smoke | Reject only with paired clean/no-op check: candidate must not fire false resets or regress clean early AUC/final metrics. |
| `high_lr_oscillation` | C66 trust-ratio large-batch/high-LR stress | Reject when the candidate worsens high-LR early AUC/final metrics versus tuned AdamW/C-AdamW and also regresses normal-batch clean. |
| `update_clipping_equivalence` | C61 velocity damping/update-clipping controls | Reject mechanism claims when update clipping/norm-cap rows match or dominate the candidate under the same budget. |

Known-positive guard: C38 exact `cautious_adamw` rows are preserved, so the current rules do not simply reject every non-AdamW control.

## Tiny Replay Diagnostic

| Stress stream | Family | spike ratio p95/median | lag grad cosine | C-AdamW keep | global clip active | update clip active | AGC proxy active |
|---|---:|---:|---:|---:|---:|---:|---:|
| `clean` | `clean_cached_task` | 1.215 | 0.532 | 0.611 | 0.278 | 0.278 | 1.000 |
| `random_noop_label` | `random_or_noop_stress_label` | 1.215 | 0.532 | 0.611 | 0.278 | 0.278 | 1.000 |
| `gradient_spike` | `gradient_spike` | 11.173 | 0.532 | 0.605 | 0.333 | 0.278 | 1.000 |
| `label_noise_outlier` | `label_noise_batch_outlier` | 1.213 | 0.460 | 0.594 | 0.222 | 0.111 | 1.000 |
| `nonstationary_curvature` | `nonstationary_curvature` | 1.329 | 0.552 | 0.621 | 0.722 | 0.611 | 1.000 |
| `order_correlation` | `order_correlation` | 1.104 | 0.703 | 0.446 | 1.000 | 0.222 | 1.000 |

Replay interpretation:
- Gradient spikes are separable in this toy replay: spike ratio 11.173 versus clean 1.215.
- Label-noise and order/correlation streams emit fields, but are not historically validated here; their labels remain diagnostic-only.
- Order/correlation stress changes lag gradient cosine to 0.703; no historical stopped class currently calibrates that threshold.

## Trustworthy Labels

- `gradient_spike`: conditionally trustworthy only with clean/no-op paired false-positive checks.
- `high_lr_oscillation`: trustworthy for rejection when paired with normal-batch clean and same-batch lower-LR AdamW controls.
- `update_clipping_equivalence`: trustworthy as a mechanism-kill label, not as a candidate promotion label.
- `label_noise_batch_outlier`, `nonstationary_curvature`, and `order_correlation`: emitted as reusable fields but not yet trusted for rejection without future historical calibration.

## Future Admission Filter

Future optimizer probes should write stress rows with `stress_family`, `stress_id`, `clean_pair_id`, `batch_lr_tag`, `random_or_noop_control`, `spike_count`, `reset_count`, `clip_active_frac`, `candidate_over_best_control_early_auc_frac`, and `clean_regression_frac`. A candidate should be rejected pre-expansion when a calibrated stress family catches a stopped mechanism and the paired clean/no-op guard shows no artifact-only explanation.

## Limitations

- Historical calibration is limited to available normalized rows; thresholds are labels and guard logic, not learned predictors.
- The replay is no-training sklearn digits on an untrained tiny MLP, so it validates field emission and separability only.
- AGC is represented in replay by a flat norm proxy; source-faithful unitwise AGC still requires a training artifact row.
- C-AdamW appears only as a historical positive guard and replay mask statistic, not as a promoted optimizer result in this cycle.

## Changed Files

- `/workspace/research/cycle-stress-generator-calibration/stress_generator_calibration.py`
- `/workspace/research/cycle-stress-generator-calibration/artifacts/C78_stress_generator_calibration_20260501T061700Z/historical_stress_calibration.csv`
- `/workspace/research/cycle-stress-generator-calibration/artifacts/C78_stress_generator_calibration_20260501T061700Z/stress_replay_diagnostics.csv`
- `/workspace/research/cycle-stress-generator-calibration/artifacts/C78_stress_generator_calibration_20260501T061700Z/summary.json`
- `/workspace/reports/C78_stress_generator_calibration.md`
