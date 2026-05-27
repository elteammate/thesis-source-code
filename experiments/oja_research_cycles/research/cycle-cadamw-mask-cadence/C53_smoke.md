# C53 C-AdamW Mask Cadence

## Summary

Decision: **stop_archive_no_cheap_mask_approximation**. This bounded proxy tests whether periodic or blockwise C-AdamW masks retain exact C-AdamW early-AUC gains with <=25% wall-time overhead over tuned AdamW and no extra persistent optimizer state.

## Method

- Run ID: `C53_cadamw_mask_cadence_smoke_20260501T000000Z`
- Command: `uv run python /workspace/research/cycle-cadamw-mask-cadence/cadamw_mask_cadence_probe.py --smoke --device cuda --run-id C53_cadamw_mask_cadence_smoke_20260501T000000Z --output-dir /workspace/research/cycle-cadamw-mask-cadence/artifacts/C53_cadamw_mask_cadence_smoke_20260501T000000Z --report-path /workspace/research/cycle-cadamw-mask-cadence/C53_smoke.md`
- Device: `cuda`; torch threads: `2`; runtime: 2.65 sec
- Tasks: mnist; seeds: 0
- Budget: 1024 train examples/config, batch 64, eval every 256 examples.
- Baselines: tuned AdamW and exact coordinate C-AdamW.
- Approximations: periodic mask reuse N=2/4/8, tensor-block sign gate, and dim0 unitwise sign gate.
- Periodic variants cache boolean masks between refreshes; this is reported as `mask_cache_bytes` and transient/cache overhead, not hidden in Adam moment state.

## Gate

| task | family | retained exact gain | wall overhead | loss gap | acc gap pp | state ok | cache bytes | task pass |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| mnist | cadamw_periodic2 | 83.95% | -66.68% | -8.92% | 19.141 | yes | 3818 | yes |
| mnist | cadamw_periodic4 | 74.60% | -73.32% | -8.00% | 2.441 | yes | 3818 | no |
| mnist | cadamw_periodic8 | 55.36% | -73.22% | -6.48% | 1.758 | yes | 3818 | no |
| mnist | cadamw_tensor_gate | 0.00% | -73.21% | 0.00% | 0.000 | yes | 0 | no |
| mnist | cadamw_unitwise_gate | 18.85% | -70.09% | -2.10% | 4.688 | yes | 0 | no |

Pass counts: `{"cadamw_periodic2": 1, "cadamw_periodic4": 0, "cadamw_periodic8": 0, "cadamw_tensor_gate": 0, "cadamw_unitwise_gate": 0}`; promoted: `[]`; exact C-AdamW gain tasks: `1/1`.

## Best Config Metrics

| task | family | config | early AUC | final loss | final acc | mask keep | refresh frac | wall sec | persistent | cache | transient upper | nonfinite |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mnist | adamw | adamw_lr0.003_wd0_schedconstant | 2.234329 | 2.111935 | 0.3691 | nan | nan | 0.361 | 30544 | 0 | 45816 | 0 |
| mnist | cadamw_periodic2 | cadamw_periodic2_lr0.003_wd0_schedconstant | 2.181784 | 1.923495 | 0.5605 | 0.715 | 0.500 | 0.120 | 30544 | 3818 | 64906 | 0 |
| mnist | cadamw_periodic4 | cadamw_periodic4_lr0.003_wd0_schedconstant | 2.187634 | 1.942897 | 0.3936 | 0.711 | 0.250 | 0.096 | 30544 | 3818 | 64906 | 0 |
| mnist | cadamw_periodic8 | cadamw_periodic8_lr0.003_wd0_schedconstant | 2.199680 | 1.975062 | 0.3867 | 0.748 | 0.125 | 0.097 | 30544 | 3818 | 64906 | 0 |
| mnist | cadamw_tensor_gate | cadamw_tensor_gate_lr0.003_wd0_schedconstant | 2.234329 | 2.111935 | 0.3691 | 1.000 | nan | 0.097 | 30544 | 0 | 46054 | 0 |
| mnist | cadamw_unitwise_gate | cadamw_unitwise_gate_lr0.003_wd0_schedconstant | 2.222531 | 2.067532 | 0.4160 | 0.946 | nan | 0.108 | 30544 | 0 | 46054 | 0 |
| mnist | cautious_adamw | cautious_adamw_lr0.003_wd0_schedconstant | 2.171738 | 1.900543 | 0.5938 | 0.717 | nan | 0.113 | 30544 | 0 | 61088 | 0 |

## Seed Signs Vs Tuned AdamW

Signs use `-` as better for final loss and early AUC, `+` as better for accuracy.

| task | family | loss signs | acc signs | early AUC signs |
|---|---|---:|---:|---:|
| mnist | cautious_adamw | - | + | - |
| mnist | cadamw_periodic2 | - | + | - |
| mnist | cadamw_periodic4 | - | + | - |
| mnist | cadamw_periodic8 | - | + | - |
| mnist | cadamw_tensor_gate | 0 | 0 | 0 |
| mnist | cadamw_unitwise_gate | - | + | - |

## Artifacts

- `seed_results`: `/workspace/research/cycle-cadamw-mask-cadence/artifacts/C53_cadamw_mask_cadence_smoke_20260501T000000Z/seed_results.csv`
- `eval_curves`: `/workspace/research/cycle-cadamw-mask-cadence/artifacts/C53_cadamw_mask_cadence_smoke_20260501T000000Z/eval_curves.csv`
- `aggregate`: `/workspace/research/cycle-cadamw-mask-cadence/artifacts/C53_cadamw_mask_cadence_smoke_20260501T000000Z/aggregate.csv`
- `gate`: `/workspace/research/cycle-cadamw-mask-cadence/artifacts/C53_cadamw_mask_cadence_smoke_20260501T000000Z/gate.csv`
- `seed_pairs`: `/workspace/research/cycle-cadamw-mask-cadence/artifacts/C53_cadamw_mask_cadence_smoke_20260501T000000Z/seed_pairs.csv`
- `normalized_methodology`: `/workspace/research/cycle-cadamw-mask-cadence/artifacts/C53_cadamw_mask_cadence_smoke_20260501T000000Z/normalized_methodology.csv`
- `summary`: `/workspace/research/cycle-cadamw-mask-cadence/artifacts/C53_cadamw_mask_cadence_smoke_20260501T000000Z/summary.json`
- `events`: `/workspace/research/cycle-cadamw-mask-cadence/artifacts/C53_cadamw_mask_cadence_smoke_20260501T000000Z/events.jsonl`
- `report`: `/workspace/research/cycle-cadamw-mask-cadence/C53_smoke.md`

## Methodology Gate

C42 methodology gate output is added after running the external CLI.

## Limitations

- This is an unfused Python/PyTorch tiny-CNN probe; wall-time overhead may differ with fused kernels.
- Periodic mask reuse requires cached boolean masks. The report treats those bytes as cache/transient overhead, not Adam moment persistent state; a stricter deployment memory policy may reject periodic variants.
- The gate is conditional on exact C-AdamW showing early-AUC gain in the chosen cell; if that fails, the cell should be revised before larger compute.
