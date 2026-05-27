# C56 MARS-AdamW Correction

## Summary

Decision: **stop_archive_mars_adamw_proxy**. This is MARS-AdamW only and the local implementation is labelled `mars_adamw_proxy` because it uses the official approximate previous-gradient form rather than a second same-batch backward pass.

## Source-Faithfulness Notes

- Primary sources: MARS arXiv `2411.10438`, ICML 2025 OpenReview `NrcKQ3ASLZ`, and official `AGI-Arena/MARS` code.
- Source form tested: `c_t = grad + gamma * beta1/(1-beta1) * (grad - last_grad)`, optional norm clip to 1, AdamW-style preconditioning on the corrected tensor, and `last_grad = grad` in approximate mode.
- Equation checks: `uv run python /workspace/research/cycle-mars-adamw-correction/mars_equation_tests.py`.

## Method

- Run ID: `C56_mars_adamw_correction_smoke_20260501T000000Z`
- Command: `uv run python /workspace/research/cycle-mars-adamw-correction/mars_adamw_correction_probe.py --smoke --device cuda --run-id C56_mars_adamw_correction_smoke_20260501T000000Z --output-dir /workspace/research/cycle-mars-adamw-correction/artifacts/C56_mars_adamw_correction_smoke_20260501T000000Z --report-path /workspace/research/cycle-mars-adamw-correction/C56_smoke.md`
- Device: `cuda`; runtime: 0.87 sec
- Tasks: sklearn_digits; seeds: 0
- Controls: tuned AdamW, exact C-AdamW, `mars_adamw_proxy`, `mars_gamma0`, matched `adamw_ct_clip`, and `mars_no_prev_buffer`.

## Gate

| task | config | early gap | loss gap | acc gap pp | gamma0 edge | clip edge | no-prev edge | wall ratio | pass |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sklearn_digits | mars_adamw_proxy_lr0.003_wd0_schedconstant_b10.95_b20.99_g0.025_clip1 | 1.35% | 4.93% | -1.671 | 1.35% | 1.35% | 1.35% | 0.25 | no |

Pass count: `0` / 1.

## Best Config Metrics

| task | family | config | early AUC | final loss | final acc | clip frac | corr norm | corr cos | wall | state | prev-grad bytes | nonfinite |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sklearn_digits | adamw | adamw_lr0.003_wd0_schedconstant_b10.95_b20.99 | 2.044222 | 1.667123 | 0.6964 | nan | nan | nan | 0.173 | 132176 | 0 | 0 |
| sklearn_digits | adamw_ct_clip | adamw_ct_clip_lr0.003_wd0_schedconstant_b10.95_b20.99_g0_clip1 | 2.044222 | 1.667123 | 0.6964 | 0.000 | 0.156 | 1.000 | 0.023 | 132176 | 0 | 0 |
| sklearn_digits | cautious_adamw | cautious_adamw_lr0.003_wd0_schedconstant_b10.95_b20.99 | 1.809192 | 1.146258 | 0.7799 | nan | nan | nan | 0.022 | 132176 | 0 | 0 |
| sklearn_digits | mars_adamw_proxy | mars_adamw_proxy_lr0.003_wd0_schedconstant_b10.95_b20.99_g0.025_clip1 | 2.071839 | 1.749312 | 0.6797 | 0.000 | 0.199 | 0.960 | 0.043 | 198264 | 66088 | 0 |
| sklearn_digits | mars_gamma0 | mars_gamma0_lr0.003_wd0_schedconstant_b10.95_b20.99_g0_clip1 | 2.044222 | 1.667123 | 0.6964 | 0.000 | 0.156 | 1.000 | 0.024 | 132176 | 0 | 0 |
| sklearn_digits | mars_no_prev_buffer | mars_no_prev_buffer_lr0.003_wd0_schedconstant_b10.95_b20.99_g0.025_clip1 | 2.044220 | 1.667117 | 0.6964 | 0.000 | 0.230 | 1.000 | 0.022 | 198264 | 66088 | 0 |

## Seed Signs Vs Tuned AdamW

Signs use `-` as better for final loss and early AUC, `+` as better for accuracy.

| task | family | loss signs | acc signs | early AUC signs |
|---|---|---:|---:|---:|
| sklearn_digits | cautious_adamw | - | + | - |
| sklearn_digits | mars_adamw_proxy | + | - | + |
| sklearn_digits | mars_gamma0 | 0 | 0 | 0 |
| sklearn_digits | adamw_ct_clip | 0 | 0 | 0 |
| sklearn_digits | mars_no_prev_buffer | - | 0 | - |

## Artifacts

- `seed_results`: `/workspace/research/cycle-mars-adamw-correction/artifacts/C56_mars_adamw_correction_smoke_20260501T000000Z/seed_results.csv`
- `eval_curves`: `/workspace/research/cycle-mars-adamw-correction/artifacts/C56_mars_adamw_correction_smoke_20260501T000000Z/eval_curves.csv`
- `aggregate`: `/workspace/research/cycle-mars-adamw-correction/artifacts/C56_mars_adamw_correction_smoke_20260501T000000Z/aggregate.csv`
- `gate`: `/workspace/research/cycle-mars-adamw-correction/artifacts/C56_mars_adamw_correction_smoke_20260501T000000Z/gate.csv`
- `seed_pairs`: `/workspace/research/cycle-mars-adamw-correction/artifacts/C56_mars_adamw_correction_smoke_20260501T000000Z/seed_pairs.csv`
- `normalized_methodology`: `/workspace/research/cycle-mars-adamw-correction/artifacts/C56_mars_adamw_correction_smoke_20260501T000000Z/normalized_methodology.csv`
- `summary`: `/workspace/research/cycle-mars-adamw-correction/artifacts/C56_mars_adamw_correction_smoke_20260501T000000Z/summary.json`
- `events`: `/workspace/research/cycle-mars-adamw-correction/artifacts/C56_mars_adamw_correction_smoke_20260501T000000Z/events.jsonl`
- `report`: `/workspace/research/cycle-mars-adamw-correction/C56_smoke.md`

## Methodology Gate

C42 methodology output is added after running the external CLI.

## Limitations

- `mars_adamw_proxy` is approximate MARS and carries an extra previous-gradient buffer; it is not a memory-efficient claim.
- The run excludes MARS-Lion, MARS-Shampoo, Muon/RACS, and memory-efficient variants.
- Small cached tasks can falsify this local control but cannot validate GPT-scale claims.
