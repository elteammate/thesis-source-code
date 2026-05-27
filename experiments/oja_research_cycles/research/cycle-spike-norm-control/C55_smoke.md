# C55 Spike Norm Control

## Summary

Decision: **stop_clean_iid_regression**.
This proxy probe tests whether direction-preserving gradient-norm stabilization plus AdamW moment reset helps injected spike/state-contamination regimes without regressing clean IID digits.
Gate: continue only if the same `spike_norm_reset` method identity beats the best AdamW/C-AdamW/AGC/global-clip/random-reset/norm-only/reset-only control by >=3% early-loss AUC on spike stress with final no-harm, and clean-IID early-AUC regression is <=1%.

## Method

- Run ID: `C55_smoke_clean_spike_20260501T053000Z`
- Command: `uv run python /workspace/research/cycle-spike-norm-control/spike_norm_control_probe.py --smoke --device cuda --output-dir /workspace/research/cycle-spike-norm-control/artifacts/C55_smoke_clean_spike_20260501T053000Z --run-id C55_smoke_clean_spike_20260501T053000Z --report-path /workspace/research/cycle-spike-norm-control/C55_smoke.md`
- Device: `cuda`; torch threads: `2`
- Runtime: 1.07 sec
- Tasks: sklearn_digits_clean, sklearn_digits_spike; seeds: 0
- Budget: 512 train examples per config, batch 64, eval every 128 examples.
- Injected spike steps: `2,5`; spike scale: `25`; spike noise: `1`.
- Architecture: sklearn digits uses tiny MLP; optional cached Fashion-MNIST stress uses tiny CNN.
- Models use matched initialization and batch order per task/seed.
- `spike_norm_reset` scales detected spike gradients toward a running norm-stat target and resets AdamW moments; all spike/norm methods are proxy-labeled.
- Required controls included tuned AdamW, exact C-AdamW, AGC-style AdamW, global clipping, random reset with the injected reset count, norm-stat transform without reset, and reset without norm-stat transform.

## Tuning Budget

| method family | configs |
|---|---:|
| adamw | 1 |
| adamw_agc | 1 |
| adamw_global_clip | 1 |
| cautious_adamw | 1 |
| spike_norm_only | 1 |
| spike_norm_reset | 1 |
| spike_random_reset | 1 |
| spike_reset_only | 1 |

## Gate Components

| task | regime | arch | candidate config | best control | early gap vs best | early gap vs AdamW | loss gap vs best | acc gap pp | injected | detected | resets | clean ok | task pass |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sklearn_digits_clean | clean | tiny_mlp | spike_norm_reset_lr0.003_wd0_schedconstant_b10.9_b20.999_thr2_target1 | cautious_adamw:cautious_adamw_lr0.003_wd0_schedconstant_b10.9_b20.999 | 4.91% | 1.10% | 16.67% | -23.398 | 0.0 | 6.0 | 6.0 | no | no |
| sklearn_digits_spike | spike | tiny_mlp | spike_norm_reset_lr0.003_wd0_schedconstant_b10.9_b20.999_thr2_target1 | cautious_adamw:cautious_adamw_lr0.003_wd0_schedconstant_b10.9_b20.999 | 1.04% | -0.73% | 2.75% | -5.292 | 2.0 | 6.0 | 6.0 | yes | no |

Gate metadata: `{"budgets": {"adamw": 1, "adamw_agc": 1, "adamw_global_clip": 1, "cautious_adamw": 1, "spike_norm_only": 1, "spike_norm_reset": 1, "spike_random_reset": 1, "spike_reset_only": 1}, "candidate_family": "spike_norm_reset", "clean_ok": false, "clean_tasks": ["sklearn_digits_clean"], "control_families": ["adamw", "cautious_adamw", "adamw_agc", "adamw_global_clip", "spike_random_reset", "spike_norm_only", "spike_reset_only"], "decision": "stop_clean_iid_regression", "gate_rule": "continue only if spike_norm_reset beats the best control by >=3% early-AUC in spike stress with final no-harm, and clean-IID early-AUC regression is <=1%", "spike_pass_tasks": [], "stress_ok": false, "stress_tasks": ["sklearn_digits_spike"]}`

## Best Config Metrics

| task | regime | arch | family | config | early loss AUC | final loss | final acc | injected | detected | resets | norm scale | persistent state | transient upper | nonfinite |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sklearn_digits_clean | clean | tiny_mlp | adamw | adamw_lr0.003_wd0_schedconstant_b10.9_b20.999 | 2.204284 | 2.075315 | 0.4067 | 0.0 | 0.0 | 0.0 | 1.000 | 132176 | 198264 | 0 |
| sklearn_digits_clean | clean | tiny_mlp | adamw_agc | adamw_agc_lr0.003_wd0_schedconstant_b10.9_b20.999_agc0.01 | 2.203172 | 2.073602 | 0.4290 | 0.0 | 0.0 | 0.0 | 1.000 | 132176 | 264352 | 0 |
| sklearn_digits_clean | clean | tiny_mlp | adamw_global_clip | adamw_global_clip_lr0.003_wd0_schedconstant_b10.9_b20.999_gclip1 | 2.204284 | 2.075315 | 0.4067 | 0.0 | 0.0 | 0.0 | 1.000 | 132176 | 264352 | 0 |
| sklearn_digits_clean | clean | tiny_mlp | cautious_adamw | cautious_adamw_lr0.003_wd0_schedconstant_b10.9_b20.999 | 2.124096 | 1.850660 | 0.5905 | 0.0 | 0.0 | 0.0 | 1.000 | 132176 | 264352 | 0 |
| sklearn_digits_clean | clean | tiny_mlp | spike_norm_only | spike_norm_only_lr0.003_wd0_schedconstant_b10.9_b20.999_thr2_target1 | 2.213079 | 2.104732 | 0.3872 | 0.0 | 6.0 | 0.0 | 0.502 | 132176 | 264352 | 0 |
| sklearn_digits_clean | clean | tiny_mlp | spike_norm_reset | spike_norm_reset_lr0.003_wd0_schedconstant_b10.9_b20.999_thr2_target1 | 2.228488 | 2.159159 | 0.3565 | 0.0 | 6.0 | 6.0 | 0.514 | 132176 | 264352 | 0 |
| sklearn_digits_clean | clean | tiny_mlp | spike_random_reset | spike_random_reset_lr0.003_wd0_schedconstant_b10.9_b20.999_thr2_target1 | 2.204284 | 2.075315 | 0.4067 | 0.0 | 0.0 | 0.0 | 1.000 | 132176 | 264352 | 0 |
| sklearn_digits_clean | clean | tiny_mlp | spike_reset_only | spike_reset_only_lr0.003_wd0_schedconstant_b10.9_b20.999_thr2_target1 | 2.226349 | 2.152840 | 0.3538 | 0.0 | 5.0 | 5.0 | 1.000 | 132176 | 264352 | 0 |
| sklearn_digits_spike | spike | tiny_mlp | adamw | adamw_lr0.003_wd0_schedconstant_b10.9_b20.999 | 2.262631 | 2.254008 | 0.1588 | 2.0 | 0.0 | 0.0 | 1.000 | 132176 | 198264 | 0 |
| sklearn_digits_spike | spike | tiny_mlp | adamw_agc | adamw_agc_lr0.003_wd0_schedconstant_b10.9_b20.999_agc0.01 | 2.225286 | 2.140552 | 0.3370 | 2.0 | 0.0 | 0.0 | 1.000 | 132176 | 264352 | 0 |
| sklearn_digits_spike | spike | tiny_mlp | adamw_global_clip | adamw_global_clip_lr0.003_wd0_schedconstant_b10.9_b20.999_gclip1 | 2.239827 | 2.186300 | 0.3064 | 2.0 | 2.0 | 0.0 | 0.752 | 132176 | 264352 | 0 |
| sklearn_digits_spike | spike | tiny_mlp | cautious_adamw | cautious_adamw_lr0.003_wd0_schedconstant_b10.9_b20.999 | 2.223034 | 2.160729 | 0.3175 | 2.0 | 0.0 | 0.0 | 1.000 | 132176 | 264352 | 0 |
| sklearn_digits_spike | spike | tiny_mlp | spike_norm_only | spike_norm_only_lr0.003_wd0_schedconstant_b10.9_b20.999_thr2_target1 | 2.229253 | 2.155535 | 0.3370 | 2.0 | 6.0 | 0.0 | 0.416 | 132176 | 264352 | 0 |
| sklearn_digits_spike | spike | tiny_mlp | spike_norm_reset | spike_norm_reset_lr0.003_wd0_schedconstant_b10.9_b20.999_thr2_target1 | 2.246181 | 2.199446 | 0.2841 | 2.0 | 6.0 | 6.0 | 0.433 | 132176 | 264352 | 0 |
| sklearn_digits_spike | spike | tiny_mlp | spike_random_reset | spike_random_reset_lr0.003_wd0_schedconstant_b10.9_b20.999_thr2_target1 | 2.262914 | 2.254260 | 0.1616 | 2.0 | 2.0 | 2.0 | 1.000 | 132176 | 264352 | 0 |
| sklearn_digits_spike | spike | tiny_mlp | spike_reset_only | spike_reset_only_lr0.003_wd0_schedconstant_b10.9_b20.999_thr2_target1 | 2.262914 | 2.254260 | 0.1616 | 2.0 | 2.0 | 2.0 | 1.000 | 132176 | 264352 | 0 |

## Paired Seed Signs Vs Tuned AdamW

Signs use `-` as better for final loss and early AUC, `+` as better for accuracy.

| task | arch | family | loss signs | acc signs | early AUC signs |
|---|---|---|---:|---:|---:|
| sklearn_digits_clean | tiny_mlp | adamw_agc | - | + | - |
| sklearn_digits_clean | tiny_mlp | adamw_global_clip | 0 | 0 | 0 |
| sklearn_digits_clean | tiny_mlp | cautious_adamw | - | + | - |
| sklearn_digits_clean | tiny_mlp | spike_norm_only | + | - | + |
| sklearn_digits_clean | tiny_mlp | spike_norm_reset | + | - | + |
| sklearn_digits_clean | tiny_mlp | spike_random_reset | 0 | 0 | 0 |
| sklearn_digits_clean | tiny_mlp | spike_reset_only | + | - | + |
| sklearn_digits_spike | tiny_mlp | adamw_agc | - | + | - |
| sklearn_digits_spike | tiny_mlp | adamw_global_clip | - | + | - |
| sklearn_digits_spike | tiny_mlp | cautious_adamw | - | + | - |
| sklearn_digits_spike | tiny_mlp | spike_norm_only | - | + | - |
| sklearn_digits_spike | tiny_mlp | spike_norm_reset | - | + | - |
| sklearn_digits_spike | tiny_mlp | spike_random_reset | + | + | + |
| sklearn_digits_spike | tiny_mlp | spike_reset_only | + | + | + |

## Artifacts

- `seed_results`: `/workspace/research/cycle-spike-norm-control/artifacts/C55_smoke_clean_spike_20260501T053000Z/seed_results.csv`
- `eval_curves`: `/workspace/research/cycle-spike-norm-control/artifacts/C55_smoke_clean_spike_20260501T053000Z/eval_curves.csv`
- `aggregate`: `/workspace/research/cycle-spike-norm-control/artifacts/C55_smoke_clean_spike_20260501T053000Z/aggregate.csv`
- `gate`: `/workspace/research/cycle-spike-norm-control/artifacts/C55_smoke_clean_spike_20260501T053000Z/gate.csv`
- `seed_pairs`: `/workspace/research/cycle-spike-norm-control/artifacts/C55_smoke_clean_spike_20260501T053000Z/seed_pairs.csv`
- `normalized_methodology`: `/workspace/research/cycle-spike-norm-control/artifacts/C55_smoke_clean_spike_20260501T053000Z/normalized_methodology.csv`
- `normalized_all_controls`: `/workspace/research/cycle-spike-norm-control/artifacts/C55_smoke_clean_spike_20260501T053000Z/normalized_all_controls.csv`
- `summary`: `/workspace/research/cycle-spike-norm-control/artifacts/C55_smoke_clean_spike_20260501T053000Z/summary.json`
- `events`: `/workspace/research/cycle-spike-norm-control/artifacts/C55_smoke_clean_spike_20260501T053000Z/events.jsonl`
- `report`: `/workspace/research/cycle-spike-norm-control/C55_smoke.md`

## Limitations

- This is a local proxy for GradientStabilizer/SPAM-like spike/norm control, not a pinned official implementation.
- The spike stress is synthetic gradient contamination; it does not prove value on naturally spiky large-scale training.
- The LR/WD/schedule grid is compact and matched across AdamW-family rows.
- Transient memory is an upper-bound accounting field, not a fused-kernel peak-memory profile.
- Single-process deterministic runs do not establish large-model throughput or distributed behavior.
