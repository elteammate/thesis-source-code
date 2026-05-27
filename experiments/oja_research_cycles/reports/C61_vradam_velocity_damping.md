# C61 VRAdam Velocity Damping

## Summary

Decision: **stop_update_clipping_control_matches**.
This fast-lane probe used a local VRAdam-style proxy: AdamW computes its normal adaptive update, then the parameter delta is damped when update RMS exceeds the configured velocity target. No external VRAdam source code was used.

## Proxy Boundary And Exclusions

- `vradam_damping` is a local update-velocity damping proxy, not a faithful reproduction of an external package.
- Damping is applied to the optimizer update/delta after AdamW m/v computation; gradients are not clipped.
- Weight decay remains decoupled AdamW weight decay; no C57-style weight-decay scaling is used.
- Exact C-AdamW follows the C37/C40/C43 convention: mask AdamW update coordinates where `(update * grad) > 0`, rescale kept coordinates by `numel / kept`, and use the same m/v state.
- Matched update-RMS clipping and post-update norm cap are controls, not candidate methods.
- This lane excludes AGC, RMS update clipping as candidate, global gradient clipping, spike reset, Orthogonal-AdamW, Muon, MARS, and Oja-state optimizers.

## Commands

- Run ID: `C61_vradam_velocity_damping_20260501T054600Z_digits`
- Py compile: `uv run python -m py_compile /workspace/research/cycle-vradam-velocity-damping/vradam_velocity_damping_probe.py` passed.
- Smoke: `uv run python /workspace/research/cycle-vradam-velocity-damping/vradam_velocity_damping_probe.py --smoke --device cpu --output-dir /workspace/research/cycle-vradam-velocity-damping/artifacts/C61_vradam_velocity_damping_smoke_compile --run-id C61_vradam_velocity_damping_smoke_compile --report-path /workspace/research/cycle-vradam-velocity-damping/C61_smoke.md` passed and wrote `/workspace/research/cycle-vradam-velocity-damping/artifacts/C61_vradam_velocity_damping_smoke_compile/summary.json`.
- Main command: `uv run python /workspace/research/cycle-vradam-velocity-damping/vradam_velocity_damping_probe.py --device cpu --tasks sklearn_digits --seeds 0,1,2 --example-budget 4096 --eval-every-examples 512 --lrs 0.003,0.01,0.03,0.1,0.3,1,3,10 --weight-decays 0,0.01 --clean-lr 0.003 --output-dir /workspace/research/cycle-vradam-velocity-damping/artifacts/C61_vradam_velocity_damping_20260501T054600Z_digits --run-id C61_vradam_velocity_damping_20260501T054600Z_digits --report-path /workspace/reports/C61_vradam_velocity_damping.md`
- Methodology command: `uv run python /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py --normalized-csv /workspace/research/cycle-vradam-velocity-damping/artifacts/C61_vradam_velocity_damping_20260501T054600Z_digits/normalized_methodology.csv --seed-csv /workspace/research/cycle-vradam-velocity-damping/artifacts/C61_vradam_velocity_damping_20260501T054600Z_digits/seed_pairs.csv --source C61 --out-dir /workspace/research/cycle-vradam-velocity-damping/artifacts/C61_vradam_velocity_damping_20260501T054600Z_digits/methodology_gate`
- Device: `cpu`; torch threads: `2`; runtime: 9.76 sec
- Tasks: `sklearn_digits`; seeds: `0,1,2`
- LR grid: `0.003,0.01,0.03,0.1,0.3,1.0,3.0,10.0`; WD grid: `0.0,0.01`

## Digits Gate Table

| task | method | best lr | largest stable lr | vs AdamW band | early AUC gap | clean AUC gap | final loss gap | acc gap pp | eff LR mult at band | damp coeff | active frac | wall ratio | stable expand |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sklearn_digits | adamw | 0.03 | 0.1 | 1.000 | 0.00% | 0.00% | 0.00% | 0.000 | 1.000 | nan | 0.000 | 1.000 | no |
| sklearn_digits | adamw_post_update_norm_cap | 0.03 | 0.3 | 3.000 | 0.00% | 0.00% | 0.00% | 0.000 | 0.840 | nan | 0.000 | 0.990 | yes |
| sklearn_digits | adamw_update_rms_clip | 0.03 | 3 | 30.000 | 0.00% | 0.00% | 0.00% | 0.000 | 0.128 | nan | 0.000 | 0.985 | yes |
| sklearn_digits | cautious_adamw | 0.01 | 0.01 | 0.100 | -6.37% | -24.10% | -7.34% | -0.093 | 1.000 | nan | 0.000 | 1.288 | no |
| sklearn_digits | vradam_damping | 0.03 | 0.3 | 3.000 | 0.00% | 0.00% | 0.00% | 0.000 | 0.831 | 0.831 | 0.391 | 1.031 | yes |
| sklearn_digits | vradam_damping_disabled | 0.03 | 0.1 | 1.000 | 0.00% | 0.00% | 0.00% | 0.000 | 1.000 | 1.000 | 0.000 | 1.029 | no |

Diagnostics in the gate table are taken from each method's largest fully stable LR, while early/final metric gaps use the best tuned row against tuned AdamW.

## Divergence By LR

Compact view for `weight_decay=0`; full LR/WD grid is in `aggregate.csv`.

| method | lr | stable seeds | divergence | nonfinite | final loss | final acc | eff LR mult | delta RMS pre/post |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| adamw | 0.003 | 3/3 | 0 | 0 | 0.2737 | 0.9192 | 1.000 | 0.0013/0.0013 |
| adamw | 0.01 | 3/3 | 0 | 0 | 0.2106 | 0.9331 | 1.000 | 0.0026/0.0026 |
| adamw | 0.03 | 3/3 | 0 | 0 | 0.1677 | 0.9508 | 1.000 | 0.0054/0.0054 |
| adamw | 0.1 | 3/3 | 0 | 0 | 0.5081 | 0.8282 | 1.000 | 0.0118/0.0118 |
| adamw | 0.3 | 2/3 | 1 | 0 | 2.1948 | 0.1597 | 1.000 | 0.0293/0.0293 |
| adamw | 1 | 0/3 | 3 | 0 | 2.3515 | 0.1003 | 1.000 | 0.0962/0.0962 |
| adamw | 3 | 0/3 | 3 | 0 | 2.4542 | 0.1003 | 1.000 | 0.2915/0.2915 |
| adamw | 10 | 0/3 | 3 | 0 | 4.3781 | 0.0994 | 1.000 | 0.9710/0.9710 |
| adamw_post_update_norm_cap | 0.003 | 3/3 | 0 | 0 | 0.2737 | 0.9192 | 1.000 | 0.0013/0.0013 |
| adamw_post_update_norm_cap | 0.01 | 3/3 | 0 | 0 | 0.2106 | 0.9331 | 1.000 | 0.0026/0.0026 |
| adamw_post_update_norm_cap | 0.03 | 3/3 | 0 | 0 | 0.1677 | 0.9508 | 1.000 | 0.0054/0.0054 |
| adamw_post_update_norm_cap | 0.1 | 3/3 | 0 | 0 | 0.4354 | 0.8923 | 0.968 | 0.0140/0.0121 |
| adamw_post_update_norm_cap | 0.3 | 3/3 | 0 | 0 | 1.4625 | 0.5497 | 0.840 | 0.0391/0.0222 |
| adamw_post_update_norm_cap | 1 | 2/3 | 1 | 0 | 2.2363 | 0.1922 | 0.436 | 0.1317/0.0306 |
| adamw_post_update_norm_cap | 3 | 1/3 | 2 | 0 | 2.2732 | 0.1968 | 0.157 | 0.3947/0.0311 |
| adamw_post_update_norm_cap | 10 | 1/3 | 2 | 0 | 2.2732 | 0.1968 | 0.047 | 1.3158/0.0311 |
| adamw_update_rms_clip | 0.003 | 3/3 | 0 | 0 | 0.2737 | 0.9192 | 1.000 | 0.0013/0.0013 |
| adamw_update_rms_clip | 0.01 | 3/3 | 0 | 0 | 0.2106 | 0.9331 | 1.000 | 0.0026/0.0026 |
| adamw_update_rms_clip | 0.03 | 3/3 | 0 | 0 | 0.1677 | 0.9508 | 1.000 | 0.0054/0.0054 |
| adamw_update_rms_clip | 0.1 | 3/3 | 0 | 0 | 0.4191 | 0.8802 | 0.966 | 0.0139/0.0118 |
| adamw_update_rms_clip | 0.3 | 3/3 | 0 | 0 | 1.4936 | 0.5775 | 0.835 | 0.0391/0.0218 |
| adamw_update_rms_clip | 1 | 2/3 | 1 | 0 | 2.3092 | 0.1857 | 0.451 | 0.1295/0.0291 |
| adamw_update_rms_clip | 3 | 2/3 | 1 | 0 | 2.3427 | 0.1829 | 0.156 | 0.3901/0.0300 |
| adamw_update_rms_clip | 10 | 2/3 | 1 | 0 | 2.3427 | 0.1829 | 0.047 | 1.3004/0.0300 |
| cautious_adamw | 0.003 | 3/3 | 0 | 0 | 0.2023 | 0.9434 | 1.000 | 0.0011/0.0011 |
| cautious_adamw | 0.01 | 3/3 | 0 | 0 | 0.1554 | 0.9499 | 1.000 | 0.0021/0.0021 |
| cautious_adamw | 0.03 | 2/3 | 1 | 0 | 1.1050 | 0.5989 | 1.000 | 0.0038/0.0038 |
| cautious_adamw | 0.1 | 0/3 | 3 | 0 | 2.3091 | 0.1003 | 1.000 | 0.0100/0.0100 |
| cautious_adamw | 0.3 | 0/3 | 3 | 0 | 2.3157 | 0.1003 | 1.000 | 0.0283/0.0283 |
| cautious_adamw | 1 | 0/3 | 3 | 0 | 2.3190 | 0.1077 | 1.000 | 0.0915/0.0915 |
| cautious_adamw | 3 | 0/3 | 3 | 0 | 2.6578 | 0.1012 | 1.000 | 0.2777/0.2777 |
| cautious_adamw | 10 | 0/3 | 3 | 0 | 93.0366 | 0.1003 | 1.000 | 0.9281/0.9281 |
| vradam_damping | 0.003 | 3/3 | 0 | 0 | 0.2737 | 0.9192 | 1.000 | 0.0013/0.0013 |
| vradam_damping | 0.01 | 3/3 | 0 | 0 | 0.2106 | 0.9331 | 1.000 | 0.0026/0.0026 |
| vradam_damping | 0.03 | 3/3 | 0 | 0 | 0.1677 | 0.9508 | 1.000 | 0.0054/0.0054 |
| vradam_damping | 0.1 | 3/3 | 0 | 0 | 0.4191 | 0.8802 | 0.966 | 0.0139/0.0118 |
| vradam_damping | 0.3 | 3/3 | 0 | 0 | 1.4936 | 0.5775 | 0.835 | 0.0391/0.0218 |
| vradam_damping | 1 | 2/3 | 1 | 0 | 2.2155 | 0.1746 | 0.500 | 0.1220/0.0287 |
| vradam_damping | 3 | 0/3 | 3 | 0 | 2.6508 | 0.1012 | 0.432 | 0.2950/0.0330 |
| vradam_damping | 10 | 0/3 | 3 | 0 | 2.6747 | 0.1151 | 0.252 | 0.9543/0.0614 |
| vradam_damping_disabled | 0.003 | 3/3 | 0 | 0 | 0.2737 | 0.9192 | 1.000 | 0.0013/0.0013 |
| vradam_damping_disabled | 0.01 | 3/3 | 0 | 0 | 0.2106 | 0.9331 | 1.000 | 0.0026/0.0026 |
| vradam_damping_disabled | 0.03 | 3/3 | 0 | 0 | 0.1677 | 0.9508 | 1.000 | 0.0054/0.0054 |
| vradam_damping_disabled | 0.1 | 3/3 | 0 | 0 | 0.5081 | 0.8282 | 1.000 | 0.0118/0.0118 |
| vradam_damping_disabled | 0.3 | 2/3 | 1 | 0 | 2.1948 | 0.1597 | 1.000 | 0.0293/0.0293 |
| vradam_damping_disabled | 1 | 0/3 | 3 | 0 | 2.3515 | 0.1003 | 1.000 | 0.0962/0.0962 |
| vradam_damping_disabled | 3 | 0/3 | 3 | 0 | 2.4542 | 0.1003 | 1.000 | 0.2915/0.2915 |
| vradam_damping_disabled | 10 | 0/3 | 3 | 0 | 4.3781 | 0.0994 | 1.000 | 0.9710/0.9710 |

## Best Config Metrics

| task | method | config | stable seeds | div | nonfinite | early AUC | final loss | final acc | delta RMS pre/post | persistent | transient upper |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sklearn_digits | adamw | `adamw_lr0.03_wd0_b10.9_b20.999` | 3/3 | 0 | 0 | 0.481425 | 0.167734 | 0.9508 | 0.0054/0.0054 | 132176 | 198264 |
| sklearn_digits | adamw_post_update_norm_cap | `adamw_post_update_norm_cap_lr0.03_wd0_b10.9_b20.999_normcap4` | 3/3 | 0 | 0 | 0.481425 | 0.167734 | 0.9508 | 0.0054/0.0054 | 132176 | 264352 |
| sklearn_digits | adamw_update_rms_clip | `adamw_update_rms_clip_lr0.03_wd0_b10.9_b20.999_rmscap0.03` | 3/3 | 0 | 0 | 0.481425 | 0.167734 | 0.9508 | 0.0054/0.0054 | 132176 | 264352 |
| sklearn_digits | cautious_adamw | `cautious_adamw_lr0.01_wd0_b10.9_b20.999` | 3/3 | 0 | 0 | 0.450736 | 0.155428 | 0.9499 | 0.0021/0.0021 | 132176 | 280874 |
| sklearn_digits | vradam_damping | `vradam_damping_lr0.03_wd0_b10.9_b20.999_dampon_target0.03_strength1` | 3/3 | 0 | 0 | 0.481425 | 0.167734 | 0.9508 | 0.0054/0.0054 | 132184 | 264360 |
| sklearn_digits | vradam_damping_disabled | `vradam_damping_disabled_lr0.03_wd0_b10.9_b20.999_dampoff_target0.03_strength1` | 3/3 | 0 | 0 | 0.481425 | 0.167734 | 0.9508 | 0.0054/0.0054 | 132184 | 264360 |

## Seed Signs

Signs are candidate minus tuned AdamW: `-` is better for final loss and early AUC, `+` is better for accuracy.

| task | method | loss signs | acc signs | early AUC signs |
|---|---|---:|---:|---:|
| sklearn_digits | adamw_post_update_norm_cap | 000 | 000 | 000 |
| sklearn_digits | adamw_update_rms_clip | 000 | 000 | 000 |
| sklearn_digits | cautious_adamw | -+- | -+0 | --- |
| sklearn_digits | vradam_damping | 000 | 000 | 000 |
| sklearn_digits | vradam_damping_disabled | 000 | 000 | 000 |

## Methodology Gate

- Summary path: `/workspace/research/cycle-vradam-velocity-damping/artifacts/C61_vradam_velocity_damping_20260501T054600Z_digits/methodology_gate/summary.json`
- Return code: `0`
- Decision: `draft`; caught flags: `5`; clear checks: `3`

## Image Smoke Decision

Image smoke admitted: **no**.
No <=2GB image smoke was launched because the CPU digits gate did not justify expansion under the requested stop criteria.

## Artifacts

- `seed_results`: `/workspace/research/cycle-vradam-velocity-damping/artifacts/C61_vradam_velocity_damping_20260501T054600Z_digits/seed_results.csv`
- `eval_curves`: `/workspace/research/cycle-vradam-velocity-damping/artifacts/C61_vradam_velocity_damping_20260501T054600Z_digits/eval_curves.csv`
- `aggregate`: `/workspace/research/cycle-vradam-velocity-damping/artifacts/C61_vradam_velocity_damping_20260501T054600Z_digits/aggregate.csv`
- `stability_gate`: `/workspace/research/cycle-vradam-velocity-damping/artifacts/C61_vradam_velocity_damping_20260501T054600Z_digits/stability_gate.csv`
- `seed_pairs`: `/workspace/research/cycle-vradam-velocity-damping/artifacts/C61_vradam_velocity_damping_20260501T054600Z_digits/seed_pairs.csv`
- `normalized_methodology`: `/workspace/research/cycle-vradam-velocity-damping/artifacts/C61_vradam_velocity_damping_20260501T054600Z_digits/normalized_methodology.csv`
- `summary`: `/workspace/research/cycle-vradam-velocity-damping/artifacts/C61_vradam_velocity_damping_20260501T054600Z_digits/summary.json`
- `events`: `/workspace/research/cycle-vradam-velocity-damping/artifacts/C61_vradam_velocity_damping_20260501T054600Z_digits/events.jsonl`
- `report`: `/workspace/reports/C61_vradam_velocity_damping.md`
- `methodology_gate`: `/workspace/research/cycle-vradam-velocity-damping/artifacts/C61_vradam_velocity_damping_20260501T054600Z_digits/methodology_gate/summary.json`

## Recommendation

Stop this proxy: update-space clipping/norm-cap controls match or dominate the stability gain, so the result does not isolate VRAdam-style velocity damping.

## Limitations

- CPU sklearn digits is a fast-lane stress probe, not convergence evidence for larger image or language models.
- The stability rule combines nonfinite checks with final-loss and final-accuracy thresholds; it is intentionally conservative for high-LR stress.
- The damping target is hand-set for the proxy; a faithful VRAdam source could make different choices.
- Single-machine CPU timing does not establish GPU or fused-kernel wall ratios.
- Transient memory is an upper-bound accounting field, not a measured fused optimizer workspace.

## Changed Files

- `/workspace/research/cycle-vradam-velocity-damping/vradam_velocity_damping_probe.py`
- `/workspace/reports/C61_vradam_velocity_damping.md`
