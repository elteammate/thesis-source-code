# C61 VRAdam Velocity Damping

## Summary

Decision: **stop_no_stable_lr_band_expansion**.
This fast-lane probe used a local VRAdam-style proxy: AdamW computes its normal adaptive update, then the parameter delta is damped when update RMS exceeds the configured velocity target. No external VRAdam source code was used.

## Proxy Boundary And Exclusions

- `vradam_damping` is a local update-velocity damping proxy, not a faithful reproduction of an external package.
- Damping is applied to the optimizer update/delta after AdamW m/v computation; gradients are not clipped.
- Weight decay remains decoupled AdamW weight decay; no C57-style weight-decay scaling is used.
- Exact C-AdamW follows the C37/C40/C43 convention: mask AdamW update coordinates where `(update * grad) > 0`, rescale kept coordinates by `numel / kept`, and use the same m/v state.
- Matched update-RMS clipping and post-update norm cap are controls, not candidate methods.
- This lane excludes AGC, RMS update clipping as candidate, global gradient clipping, spike reset, Orthogonal-AdamW, Muon, MARS, and Oja-state optimizers.

## Commands

- Run ID: `C61_vradam_velocity_damping_smoke_compile`
- Main command: `uv run python /workspace/research/cycle-vradam-velocity-damping/vradam_velocity_damping_probe.py --smoke --device cpu --output-dir /workspace/research/cycle-vradam-velocity-damping/artifacts/C61_vradam_velocity_damping_smoke_compile --run-id C61_vradam_velocity_damping_smoke_compile --report-path /workspace/research/cycle-vradam-velocity-damping/C61_smoke.md`
- Methodology command: `uv run python /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py --normalized-csv /workspace/research/cycle-vradam-velocity-damping/artifacts/C61_vradam_velocity_damping_smoke_compile/normalized_methodology.csv --seed-csv /workspace/research/cycle-vradam-velocity-damping/artifacts/C61_vradam_velocity_damping_smoke_compile/seed_pairs.csv --source C61 --out-dir /workspace/research/cycle-vradam-velocity-damping/artifacts/C61_vradam_velocity_damping_smoke_compile/methodology_gate`
- Device: `cpu`; torch threads: `2`; runtime: 0.79 sec
- Tasks: `sklearn_digits`; seeds: `0`
- LR grid: `0.003,0.1`; WD grid: `0.0`

## Digits Gate Table

| task | method | best lr | largest stable lr | vs AdamW band | early AUC gap | final loss gap | acc gap pp | eff LR mult | damp coeff | active frac | wall ratio | stable expand |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sklearn_digits | adamw | 0.003 | 0.1 | 1.000 | 0.00% | 0.00% | 0.000 | 1.000 | nan | 0.000 | 1.000 | no |
| sklearn_digits | adamw_post_update_norm_cap | 0.1 | 0.1 | 1.000 | -14.25% | -49.16% | 27.298 | 0.753 | nan | 0.000 | 0.313 | no |
| sklearn_digits | adamw_update_rms_clip | 0.1 | 0.1 | 1.000 | -3.98% | -48.84% | 28.134 | 0.735 | nan | 0.000 | 0.314 | no |
| sklearn_digits | cautious_adamw | 0.003 | 0.003 | 0.030 | -3.64% | -10.83% | 18.384 | 1.000 | nan | 0.000 | 0.381 | no |
| sklearn_digits | vradam_damping | 0.1 | 0.1 | 1.000 | -3.98% | -48.84% | 28.134 | 0.735 | 0.735 | 0.750 | 0.325 | no |
| sklearn_digits | vradam_damping_disabled | 0.003 | 0.1 | 1.000 | 0.00% | 0.00% | 0.000 | 1.000 | 1.000 | 0.000 | 0.326 | no |

## Best Config Metrics

| task | method | config | stable seeds | div | nonfinite | early AUC | final loss | final acc | delta RMS pre/post | persistent | transient upper |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sklearn_digits | adamw | `adamw_lr0.003_wd0_b10.9_b20.999` | 1/1 | 0 | 0 | 2.204284 | 2.075315 | 0.4067 | 0.0019/0.0019 | 132176 | 198264 |
| sklearn_digits | adamw_post_update_norm_cap | `adamw_post_update_norm_cap_lr0.1_wd0_b10.9_b20.999_normcap4` | 1/1 | 0 | 0 | 1.890260 | 1.055063 | 0.6797 | 0.0456/0.0302 | 132176 | 264352 |
| sklearn_digits | adamw_update_rms_clip | `adamw_update_rms_clip_lr0.1_wd0_b10.9_b20.999_rmscap0.03` | 1/1 | 0 | 0 | 2.116488 | 1.061762 | 0.6880 | 0.0457/0.0295 | 132176 | 264352 |
| sklearn_digits | cautious_adamw | `cautious_adamw_lr0.003_wd0_b10.9_b20.999` | 1/1 | 0 | 0 | 2.124096 | 1.850660 | 0.5905 | 0.0019/0.0019 | 132176 | 280874 |
| sklearn_digits | vradam_damping | `vradam_damping_lr0.1_wd0_b10.9_b20.999_dampon_target0.03_strength1` | 1/1 | 0 | 0 | 2.116488 | 1.061762 | 0.6880 | 0.0457/0.0295 | 132184 | 264360 |
| sklearn_digits | vradam_damping_disabled | `vradam_damping_disabled_lr0.003_wd0_b10.9_b20.999_dampoff_target0.03_strength1` | 1/1 | 0 | 0 | 2.204284 | 2.075315 | 0.4067 | 0.0019/0.0019 | 132184 | 264360 |

## Seed Signs

Signs are candidate minus tuned AdamW: `-` is better for final loss and early AUC, `+` is better for accuracy.

| task | method | loss signs | acc signs | early AUC signs |
|---|---|---:|---:|---:|
| sklearn_digits | adamw_post_update_norm_cap | - | + | - |
| sklearn_digits | adamw_update_rms_clip | - | + | - |
| sklearn_digits | cautious_adamw | - | + | - |
| sklearn_digits | vradam_damping | - | + | - |
| sklearn_digits | vradam_damping_disabled | 0 | 0 | 0 |

## Methodology Gate

- Summary path: `/workspace/research/cycle-vradam-velocity-damping/artifacts/C61_vradam_velocity_damping_smoke_compile/methodology_gate/summary.json`
- Return code: `0`
- Decision: `draft`; caught flags: `4`; clear checks: `4`

## Image Smoke Decision

Image smoke admitted: **no**.
No <=2GB image smoke was launched because the CPU digits gate did not justify expansion under the requested stop criteria.

## Artifacts

- `seed_results`: `/workspace/research/cycle-vradam-velocity-damping/artifacts/C61_vradam_velocity_damping_smoke_compile/seed_results.csv`
- `eval_curves`: `/workspace/research/cycle-vradam-velocity-damping/artifacts/C61_vradam_velocity_damping_smoke_compile/eval_curves.csv`
- `aggregate`: `/workspace/research/cycle-vradam-velocity-damping/artifacts/C61_vradam_velocity_damping_smoke_compile/aggregate.csv`
- `stability_gate`: `/workspace/research/cycle-vradam-velocity-damping/artifacts/C61_vradam_velocity_damping_smoke_compile/stability_gate.csv`
- `seed_pairs`: `/workspace/research/cycle-vradam-velocity-damping/artifacts/C61_vradam_velocity_damping_smoke_compile/seed_pairs.csv`
- `normalized_methodology`: `/workspace/research/cycle-vradam-velocity-damping/artifacts/C61_vradam_velocity_damping_smoke_compile/normalized_methodology.csv`
- `summary`: `/workspace/research/cycle-vradam-velocity-damping/artifacts/C61_vradam_velocity_damping_smoke_compile/summary.json`
- `events`: `/workspace/research/cycle-vradam-velocity-damping/artifacts/C61_vradam_velocity_damping_smoke_compile/events.jsonl`
- `report`: `/workspace/research/cycle-vradam-velocity-damping/C61_smoke.md`
- `methodology_gate`: `/workspace/research/cycle-vradam-velocity-damping/artifacts/C61_vradam_velocity_damping_smoke_compile/methodology_gate/summary.json`

## Recommendation

Stop at digits: VRAdam-style damping did not expand the non-divergent LR band versus widened-grid tuned AdamW.

## Limitations

- CPU sklearn digits is a fast-lane stress probe, not convergence evidence for larger image or language models.
- The stability rule combines nonfinite checks with final-loss and final-accuracy thresholds; it is intentionally conservative for high-LR stress.
- The damping target is hand-set for the proxy; a faithful VRAdam source could make different choices.
- Single-machine CPU timing does not establish GPU or fused-kernel wall ratios.
- Transient memory is an upper-bound accounting field, not a measured fused optimizer workspace.

## Changed Files

- `/workspace/research/cycle-vradam-velocity-damping/vradam_velocity_damping_probe.py`
- `/workspace/research/cycle-vradam-velocity-damping/C61_smoke.md`
