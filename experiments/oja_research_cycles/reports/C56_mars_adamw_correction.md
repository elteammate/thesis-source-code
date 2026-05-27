# C56 MARS-AdamW Correction

## Summary

Decision: **stop_archive_mars_adamw_proxy**. This is MARS-AdamW only and the local implementation is labelled `mars_adamw_proxy` because it uses the official approximate previous-gradient form rather than a second same-batch backward pass.

## Source-Faithfulness Notes

- Primary sources: MARS arXiv `2411.10438`, ICML 2025 OpenReview `NrcKQ3ASLZ`, and official `AGI-Arena/MARS` code.
- Source form tested: `c_t = grad + gamma * beta1/(1-beta1) * (grad - last_grad)`, optional norm clip to 1, AdamW-style preconditioning on the corrected tensor, and `last_grad = grad` in approximate mode.
- Equation checks: `uv run python /workspace/research/cycle-mars-adamw-correction/mars_equation_tests.py`.

## Method

- Run ID: `C56_mars_adamw_correction_20260501T000001Z_pilot`
- Command: `uv run python /workspace/research/cycle-mars-adamw-correction/mars_adamw_correction_probe.py --tasks sklearn_digits,mnist,fashion_mnist --seeds 0,1,2 --example-budget 4096 --eval-every-examples 512 --batch-size 64 --digits-train-size 1200 --digits-eval-size 360 --image-train-size 4096 --image-eval-size 1024 --lrs 0.001,0.003 --weight-decays 0,0.01 --schedules constant --gammas 0.025 --device cuda --run-id C56_mars_adamw_correction_20260501T000001Z_pilot --output-dir /workspace/research/cycle-mars-adamw-correction/artifacts/C56_mars_adamw_correction_20260501T000001Z_pilot --report-path /workspace/reports/C56_mars_adamw_correction.md`
- Device: `cuda`; runtime: 45.53 sec
- Tasks: sklearn_digits, mnist, fashion_mnist; seeds: 0, 1, 2
- Controls: tuned AdamW, exact C-AdamW, `mars_adamw_proxy`, `mars_gamma0`, matched `adamw_ct_clip`, and `mars_no_prev_buffer`.

## Gate

| task | config | early gap | loss gap | acc gap pp | gamma0 edge | clip edge | no-prev edge | wall ratio | pass |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fashion_mnist | mars_adamw_proxy_lr0.003_wd0_schedconstant_b10.95_b20.99_g0.025_clip1 | 1.98% | 3.00% | -1.204 | 1.59% | 1.59% | 1.47% | 1.62 | no |
| mnist | mars_adamw_proxy_lr0.003_wd0_schedconstant_b10.95_b20.99_g0.025_clip1 | 4.37% | 2.58% | -0.326 | 4.19% | 4.19% | 4.10% | 1.45 | no |
| sklearn_digits | mars_adamw_proxy_lr0.003_wd0_schedconstant_b10.95_b20.99_g0.025_clip1 | 8.22% | 16.07% | -0.650 | 8.21% | 8.21% | 8.30% | 1.78 | no |

Pass count: `0` / 3.

## Best Config Metrics

| task | family | config | early AUC | final loss | final acc | clip frac | corr norm | corr cos | wall | state | prev-grad bytes | nonfinite |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fashion_mnist | adamw | adamw_lr0.003_wd0_schedconstant_b10.95_b20.99 | 1.396599 | 0.898267 | 0.6846 | nan | nan | nan | 0.066 | 30544 | 0 | 0 |
| fashion_mnist | adamw_ct_clip | adamw_ct_clip_lr0.003_wd0_schedconstant_b10.95_b20.99_g0_clip1 | 1.402046 | 0.929352 | 0.6699 | 0.114 | 0.528 | 1.000 | 0.104 | 30544 | 0 | 0 |
| fashion_mnist | cautious_adamw | cautious_adamw_lr0.003_wd0_schedconstant_b10.95_b20.99 | 1.283227 | 0.846236 | 0.7008 | nan | nan | nan | 0.084 | 30544 | 0 | 0 |
| fashion_mnist | mars_adamw_proxy | mars_adamw_proxy_lr0.003_wd0_schedconstant_b10.95_b20.99_g0.025_clip1 | 1.424274 | 0.925184 | 0.6725 | 0.132 | 0.663 | 0.945 | 0.106 | 45816 | 15272 | 0 |
| fashion_mnist | mars_gamma0 | mars_gamma0_lr0.003_wd0_schedconstant_b10.95_b20.99_g0_clip1 | 1.402046 | 0.929352 | 0.6699 | 0.114 | 0.528 | 1.000 | 0.104 | 30544 | 0 | 0 |
| fashion_mnist | mars_no_prev_buffer | mars_no_prev_buffer_lr0.003_wd0_schedconstant_b10.95_b20.99_g0.025_clip1 | 1.403581 | 0.931028 | 0.6751 | 0.147 | 0.772 | 1.000 | 0.106 | 45816 | 15272 | 0 |
| mnist | adamw | adamw_lr0.003_wd0_schedconstant_b10.95_b20.99 | 1.525442 | 0.692064 | 0.7692 | nan | nan | nan | 0.258 | 30544 | 0 | 0 |
| mnist | adamw_ct_clip | adamw_ct_clip_lr0.003_wd0_schedconstant_b10.95_b20.99_g0_clip1 | 1.528103 | 0.671754 | 0.7786 | 0.093 | 0.411 | 1.000 | 0.351 | 30544 | 0 | 0 |
| mnist | cautious_adamw | cautious_adamw_lr0.003_wd0_schedconstant_b10.95_b20.99 | 1.297318 | 0.556031 | 0.8271 | nan | nan | nan | 0.384 | 30544 | 0 | 0 |
| mnist | mars_adamw_proxy | mars_adamw_proxy_lr0.003_wd0_schedconstant_b10.95_b20.99_g0.025_clip1 | 1.592156 | 0.709943 | 0.7660 | 0.102 | 0.489 | 0.952 | 0.373 | 45816 | 15272 | 0 |
| mnist | mars_gamma0 | mars_gamma0_lr0.003_wd0_schedconstant_b10.95_b20.99_g0_clip1 | 1.528103 | 0.671754 | 0.7786 | 0.093 | 0.411 | 1.000 | 0.338 | 30544 | 0 | 0 |
| mnist | mars_no_prev_buffer | mars_no_prev_buffer_lr0.003_wd0_schedconstant_b10.95_b20.99_g0.025_clip1 | 1.529451 | 0.678831 | 0.7786 | 0.111 | 0.604 | 1.000 | 0.346 | 45816 | 15272 | 0 |
| sklearn_digits | adamw | adamw_lr0.003_wd0_schedconstant_b10.95_b20.99 | 1.047009 | 0.297414 | 0.9118 | nan | nan | nan | 0.051 | 132176 | 0 | 0 |
| sklearn_digits | adamw_ct_clip | adamw_ct_clip_lr0.003_wd0_schedconstant_b10.95_b20.99_g0_clip1 | 1.047032 | 0.296989 | 0.9136 | 0.030 | 0.281 | 1.000 | 0.088 | 132176 | 0 | 0 |
| sklearn_digits | cautious_adamw | cautious_adamw_lr0.003_wd0_schedconstant_b10.95_b20.99 | 0.771557 | 0.203545 | 0.9369 | nan | nan | nan | 0.069 | 132176 | 0 | 0 |
| sklearn_digits | mars_adamw_proxy | mars_adamw_proxy_lr0.003_wd0_schedconstant_b10.95_b20.99_g0.025_clip1 | 1.133033 | 0.345210 | 0.9053 | 0.073 | 0.363 | 0.944 | 0.090 | 198264 | 66088 | 0 |
| sklearn_digits | mars_gamma0 | mars_gamma0_lr0.003_wd0_schedconstant_b10.95_b20.99_g0_clip1 | 1.047032 | 0.296989 | 0.9136 | 0.030 | 0.281 | 1.000 | 0.087 | 132176 | 0 | 0 |
| sklearn_digits | mars_no_prev_buffer | mars_no_prev_buffer_lr0.003_wd0_schedconstant_b10.95_b20.99_g0.025_clip1 | 1.046159 | 0.294988 | 0.9127 | 0.094 | 0.414 | 1.000 | 0.091 | 198264 | 66088 | 0 |

## Seed Signs Vs Tuned AdamW

Signs use `-` as better for final loss and early AUC, `+` as better for accuracy.

| task | family | loss signs | acc signs | early AUC signs |
|---|---|---:|---:|---:|
| fashion_mnist | cautious_adamw | --- | +++ | --- |
| fashion_mnist | mars_adamw_proxy | +++ | -+- | +++ |
| fashion_mnist | mars_gamma0 | +++ | +-- | +++ |
| fashion_mnist | adamw_ct_clip | +++ | +-- | +++ |
| fashion_mnist | mars_no_prev_buffer | +++ | -+- | +++ |
| mnist | cautious_adamw | --- | +++ | --- |
| mnist | mars_adamw_proxy | -++ | +-- | +++ |
| mnist | mars_gamma0 | --+ | +-- | +++ |
| mnist | adamw_ct_clip | --+ | +-- | +++ |
| mnist | mars_no_prev_buffer | --+ | ++- | -++ |
| sklearn_digits | cautious_adamw | --- | +++ | --- |
| sklearn_digits | mars_adamw_proxy | +++ | +0- | +++ |
| sklearn_digits | mars_gamma0 | --- | +00 | -+- |
| sklearn_digits | adamw_ct_clip | --- | +00 | -+- |
| sklearn_digits | mars_no_prev_buffer | --- | +-- | --- |

## Artifacts

- `seed_results`: `/workspace/research/cycle-mars-adamw-correction/artifacts/C56_mars_adamw_correction_20260501T000001Z_pilot/seed_results.csv`
- `eval_curves`: `/workspace/research/cycle-mars-adamw-correction/artifacts/C56_mars_adamw_correction_20260501T000001Z_pilot/eval_curves.csv`
- `aggregate`: `/workspace/research/cycle-mars-adamw-correction/artifacts/C56_mars_adamw_correction_20260501T000001Z_pilot/aggregate.csv`
- `gate`: `/workspace/research/cycle-mars-adamw-correction/artifacts/C56_mars_adamw_correction_20260501T000001Z_pilot/gate.csv`
- `seed_pairs`: `/workspace/research/cycle-mars-adamw-correction/artifacts/C56_mars_adamw_correction_20260501T000001Z_pilot/seed_pairs.csv`
- `normalized_methodology`: `/workspace/research/cycle-mars-adamw-correction/artifacts/C56_mars_adamw_correction_20260501T000001Z_pilot/normalized_methodology.csv`
- `summary`: `/workspace/research/cycle-mars-adamw-correction/artifacts/C56_mars_adamw_correction_20260501T000001Z_pilot/summary.json`
- `events`: `/workspace/research/cycle-mars-adamw-correction/artifacts/C56_mars_adamw_correction_20260501T000001Z_pilot/events.jsonl`
- `report`: `/workspace/reports/C56_mars_adamw_correction.md`

## Methodology Gate

C42 methodology gate command:

```bash
uv run python /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py --normalized-csv /workspace/research/cycle-mars-adamw-correction/artifacts/C56_mars_adamw_correction_20260501T000001Z_pilot/normalized_methodology.csv --seed-csv /workspace/research/cycle-mars-adamw-correction/artifacts/C56_mars_adamw_correction_20260501T000001Z_pilot/seed_pairs.csv --source C56 --out-dir /workspace/research/cycle-mars-adamw-correction/artifacts/C56_mars_adamw_correction_20260501T000001Z_pilot/methodology_gate
```

Output path: `/workspace/research/cycle-mars-adamw-correction/artifacts/C56_mars_adamw_correction_20260501T000001Z_pilot/methodology_gate`

Decision: `draft`; caught flags: `8`; clear checks: `1`; not-available checks: `1`; normalized rows: `18`; seed rows: `60`.

Flags that matter for C56:

- `final loss+accuracy AND gate`: `mars_adamw_proxy` had final loss harm on all three tasks and accuracy harm on Fashion-MNIST and sklearn digits.
- `early-AUC harm`: `mars_adamw_proxy` was worse than tuned AdamW by `+4.37%` on MNIST and `+8.22%` on sklearn digits.
- `same-or-lower-byte dominance`: MARS rows were dominated by exact `cautious_adamw` in the normalized loss/accuracy/state view.
- `proxy labels`: expected; the tested MARS identity is explicitly `mars_adamw_proxy`, and `mars_no_prev_buffer` is an ablation proxy.
- `persistent/transient memory fields`: expected caveat; `mars_adamw_proxy` carries a previous-gradient buffer, increasing persistent state from AdamW-sized `2P` to `3P`.

The methodology gate reinforces the stop/archive decision. It does not identify a MARS-AdamW correction advantage hidden by the C56 gate.

## Limitations

- `mars_adamw_proxy` is approximate MARS and carries an extra previous-gradient buffer; it is not a memory-efficient claim.
- The run excludes MARS-Lion, MARS-Shampoo, Muon/RACS, and memory-efficient variants.
- Small cached tasks can falsify this local control but cannot validate GPT-scale claims.
