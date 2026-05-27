# C53 C-AdamW Mask Cadence

## Summary

Decision: **stop_archive_no_cheap_mask_approximation**. This bounded proxy tests whether periodic or blockwise C-AdamW masks retain exact C-AdamW early-AUC gains with <=25% wall-time overhead over tuned AdamW and no extra persistent optimizer state.

## Method

- Run ID: `C53_cadamw_mask_cadence_20260501T000001Z_pilot`
- Command: `uv run python /workspace/research/cycle-cadamw-mask-cadence/cadamw_mask_cadence_probe.py --tasks mnist,fashion_mnist --seeds 0,1,2 --example-budget 4096 --eval-every-examples 512 --batch-size 64 --image-train-size 4096 --image-eval-size 1024 --lrs 0.001,0.003 --weight-decays 0,0.01 --schedules constant --device cuda --run-id C53_cadamw_mask_cadence_20260501T000001Z_pilot --output-dir /workspace/research/cycle-cadamw-mask-cadence/artifacts/C53_cadamw_mask_cadence_20260501T000001Z_pilot --report-path /workspace/reports/C53_cadamw_mask_cadence.md`
- Device: `cuda`; torch threads: `2`; runtime: 29.23 sec
- Tasks: mnist, fashion_mnist; seeds: 0, 1, 2
- Budget: 4096 train examples/config, batch 64, eval every 512 examples.
- Baselines: tuned AdamW and exact coordinate C-AdamW.
- Approximations: periodic mask reuse N=2/4/8, tensor-block sign gate, and dim0 unitwise sign gate.
- Periodic variants cache boolean masks between refreshes; this is reported as `mask_cache_bytes` and transient/cache overhead, not hidden in Adam moment state.

## Gate

| task | family | retained exact gain | wall overhead | loss gap | acc gap pp | state ok | cache bytes | task pass |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| fashion_mnist | cadamw_periodic2 | 83.43% | 33.98% | -3.87% | 1.953 | yes | 3818 | no |
| fashion_mnist | cadamw_periodic4 | 37.26% | 33.82% | 2.05% | -0.195 | yes | 3818 | no |
| fashion_mnist | cadamw_periodic8 | 43.42% | 48.58% | -2.92% | 1.432 | yes | 3818 | no |
| fashion_mnist | cadamw_tensor_gate | 0.82% | 57.98% | -0.14% | -0.358 | yes | 0 | no |
| fashion_mnist | cadamw_unitwise_gate | 33.69% | 193.19% | -2.94% | 1.009 | yes | 0 | no |
| mnist | cadamw_periodic2 | 86.78% | 32.85% | -8.09% | 1.107 | yes | 3818 | no |
| mnist | cadamw_periodic4 | 65.71% | 33.13% | -0.96% | -0.944 | yes | 3818 | no |
| mnist | cadamw_periodic8 | 50.63% | 25.99% | -4.49% | 0.326 | yes | 3818 | no |
| mnist | cadamw_tensor_gate | -0.25% | 20.64% | 0.20% | 0.000 | yes | 0 | no |
| mnist | cadamw_unitwise_gate | 27.60% | 34.19% | -2.24% | 0.260 | yes | 0 | no |

Pass counts: `{"cadamw_periodic2": 0, "cadamw_periodic4": 0, "cadamw_periodic8": 0, "cadamw_tensor_gate": 0, "cadamw_unitwise_gate": 0}`; promoted: `[]`; exact C-AdamW gain tasks: `2/2`.

## Best Config Metrics

| task | family | config | early AUC | final loss | final acc | mask keep | refresh frac | wall sec | persistent | cache | transient upper | nonfinite |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fashion_mnist | adamw | adamw_lr0.003_wd0_schedconstant | 1.352866 | 0.869667 | 0.6891 | nan | nan | 0.061 | 30544 | 0 | 45816 | 0 |
| fashion_mnist | cadamw_periodic2 | cadamw_periodic2_lr0.003_wd0_schedconstant | 1.266411 | 0.836038 | 0.7087 | 0.662 | 0.500 | 0.081 | 30544 | 3818 | 64906 | 0 |
| fashion_mnist | cadamw_periodic4 | cadamw_periodic4_lr0.003_wd0_schedconstant | 1.314257 | 0.887453 | 0.6872 | 0.679 | 0.250 | 0.081 | 30544 | 3818 | 64906 | 0 |
| fashion_mnist | cadamw_periodic8 | cadamw_periodic8_lr0.003_wd0_schedconstant | 1.307874 | 0.844290 | 0.7035 | 0.669 | 0.125 | 0.090 | 30544 | 3818 | 64906 | 0 |
| fashion_mnist | cadamw_tensor_gate | cadamw_tensor_gate_lr0.003_wd0_schedconstant | 1.352011 | 0.868455 | 0.6855 | 0.909 | nan | 0.096 | 30544 | 0 | 46054 | 0 |
| fashion_mnist | cadamw_unitwise_gate | cadamw_unitwise_gate_lr0.003_wd0.01_schedconstant | 1.317958 | 0.844065 | 0.6992 | 0.841 | nan | 0.178 | 30544 | 0 | 46054 | 0 |
| fashion_mnist | cautious_adamw | cautious_adamw_lr0.003_wd0_schedconstant | 1.249238 | 0.825571 | 0.7041 | 0.667 | nan | 0.079 | 30544 | 0 | 61088 | 0 |
| mnist | adamw | adamw_lr0.003_wd0_schedconstant | 1.425260 | 0.603247 | 0.8148 | nan | nan | 0.133 | 30544 | 0 | 45816 | 0 |
| mnist | cadamw_periodic2 | cadamw_periodic2_lr0.003_wd0_schedconstant | 1.258687 | 0.554443 | 0.8258 | 0.661 | 0.500 | 0.176 | 30544 | 3818 | 64906 | 0 |
| mnist | cadamw_periodic4 | cadamw_periodic4_lr0.003_wd0_schedconstant | 1.299139 | 0.597472 | 0.8053 | 0.671 | 0.250 | 0.177 | 30544 | 3818 | 64906 | 0 |
| mnist | cadamw_periodic8 | cadamw_periodic8_lr0.003_wd0_schedconstant | 1.328087 | 0.576180 | 0.8180 | 0.686 | 0.125 | 0.167 | 30544 | 3818 | 64906 | 0 |
| mnist | cadamw_tensor_gate | cadamw_tensor_gate_lr0.003_wd0_schedconstant | 1.425746 | 0.604453 | 0.8148 | 0.936 | nan | 0.160 | 30544 | 0 | 46054 | 0 |
| mnist | cadamw_unitwise_gate | cadamw_unitwise_gate_lr0.003_wd0_schedconstant | 1.372287 | 0.589755 | 0.8174 | 0.878 | nan | 0.178 | 30544 | 0 | 46054 | 0 |
| mnist | cautious_adamw | cautious_adamw_lr0.003_wd0.01_schedconstant | 1.233320 | 0.541949 | 0.8353 | 0.653 | nan | 0.168 | 30544 | 0 | 61088 | 0 |

## Seed Signs Vs Tuned AdamW

Signs use `-` as better for final loss and early AUC, `+` as better for accuracy.

| task | family | loss signs | acc signs | early AUC signs |
|---|---|---:|---:|---:|
| fashion_mnist | cautious_adamw | --- | +++ | --- |
| fashion_mnist | cadamw_periodic2 | --- | +++ | --- |
| fashion_mnist | cadamw_periodic4 | -++ | +-- | --- |
| fashion_mnist | cadamw_periodic8 | --+ | +++ | --- |
| fashion_mnist | cadamw_tensor_gate | -++ | --- | +-+ |
| fashion_mnist | cadamw_unitwise_gate | --- | -++ | --- |
| mnist | cautious_adamw | --- | +++ | --- |
| mnist | cadamw_periodic2 | -+- | +-+ | --- |
| mnist | cadamw_periodic4 | --+ | -+- | --- |
| mnist | cadamw_periodic8 | -+- | +-0 | --- |
| mnist | cadamw_tensor_gate | +++ | +-+ | +++ |
| mnist | cadamw_unitwise_gate | -+- | -++ | --- |

## Artifacts

- `seed_results`: `/workspace/research/cycle-cadamw-mask-cadence/artifacts/C53_cadamw_mask_cadence_20260501T000001Z_pilot/seed_results.csv`
- `eval_curves`: `/workspace/research/cycle-cadamw-mask-cadence/artifacts/C53_cadamw_mask_cadence_20260501T000001Z_pilot/eval_curves.csv`
- `aggregate`: `/workspace/research/cycle-cadamw-mask-cadence/artifacts/C53_cadamw_mask_cadence_20260501T000001Z_pilot/aggregate.csv`
- `gate`: `/workspace/research/cycle-cadamw-mask-cadence/artifacts/C53_cadamw_mask_cadence_20260501T000001Z_pilot/gate.csv`
- `seed_pairs`: `/workspace/research/cycle-cadamw-mask-cadence/artifacts/C53_cadamw_mask_cadence_20260501T000001Z_pilot/seed_pairs.csv`
- `normalized_methodology`: `/workspace/research/cycle-cadamw-mask-cadence/artifacts/C53_cadamw_mask_cadence_20260501T000001Z_pilot/normalized_methodology.csv`
- `summary`: `/workspace/research/cycle-cadamw-mask-cadence/artifacts/C53_cadamw_mask_cadence_20260501T000001Z_pilot/summary.json`
- `events`: `/workspace/research/cycle-cadamw-mask-cadence/artifacts/C53_cadamw_mask_cadence_20260501T000001Z_pilot/events.jsonl`
- `report`: `/workspace/reports/C53_cadamw_mask_cadence.md`

## Methodology Gate

C42 methodology gate command:

```bash
uv run python /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py --normalized-csv /workspace/research/cycle-cadamw-mask-cadence/artifacts/C53_cadamw_mask_cadence_20260501T000001Z_pilot/normalized_methodology.csv --seed-csv /workspace/research/cycle-cadamw-mask-cadence/artifacts/C53_cadamw_mask_cadence_20260501T000001Z_pilot/seed_pairs.csv --source C53 --out-dir /workspace/research/cycle-cadamw-mask-cadence/artifacts/C53_cadamw_mask_cadence_20260501T000001Z_pilot/methodology_gate
```

Output path: `/workspace/research/cycle-cadamw-mask-cadence/artifacts/C53_cadamw_mask_cadence_20260501T000001Z_pilot/methodology_gate`

Decision: `draft`; caught flags: `7`; clear checks: `2`; not-available checks: `1`; normalized rows: `14`; seed rows: `48`.

Flags that matter for interpretation:

- `same-or-lower-byte dominance`: most approximation rows were dominated by exact `cautious_adamw` on the normalized loss/accuracy/state view.
- `loss+accuracy AND gate` and `final loss+accuracy AND gate`: some rows looked acceptable on one final metric but not both.
- `seed sign consistency`: several approximation rows had mixed final-loss seed signs despite consistent early-AUC signs for periodic variants.
- `persistent/transient memory fields`: expected caveat. All rows have AdamW-sized persistent state, but exact C-AdamW and approximations carry transient/mask overhead; periodic variants also report `3818` cached mask bytes.

The methodology gate reinforces the stop/archive decision. It does not identify a cadence/blockwise approximation that passes C53's stricter retain-gain plus overhead gate.

## Limitations

- This is an unfused Python/PyTorch tiny-CNN probe; wall-time overhead may differ with fused kernels.
- Periodic mask reuse requires cached boolean masks. The report treats those bytes as cache/transient overhead, not Adam moment persistent state; a stricter deployment memory policy may reject periodic variants.
- The gate is conditional on exact C-AdamW showing early-AUC gain in the chosen cell; if that fails, the cell should be revised before larger compute.
