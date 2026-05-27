# C39 Cautious AdamW Fair-LR Stress

## Summary

Decision: **downgrade_optional_or_match_wider_cadamw**.
This bounded stress retested C35's promoted Fashion-MNIST and MNIST tasks with the same tiny MLP, 8192 examples/config, batch 64, eval every 512 examples, and seeds 0-4 unless overridden.
Closure rule: widened AdamW closes a task only if an AdamW-family challenger leaves C-AdamW with <3% early-loss-AUC advantage and has <=1% final-loss harm plus at most 0.5 pp final-accuracy drop versus best C-AdamW.

## Method

- Manager: McClintock; stage: C39 fair-LR stress.
- Run ID: `C39_cautious_adamw_fairlr_stress_20260501T045000Z_pilot`
- Command: `uv run python /workspace/research/cycle-cautious-adamw-fairlr-stress/cautious_adamw_fairlr_stress.py --device cpu --output-dir /workspace/research/cycle-cautious-adamw-fairlr-stress/artifacts/C39_cautious_adamw_fairlr_stress_20260501T045000Z_pilot --run-id C39_cautious_adamw_fairlr_stress_20260501T045000Z_pilot`
- Device: `cpu`; torch threads: `2`
- Runtime: 45.18 sec
- Tasks: fashion_mnist, mnist; seeds: 0, 1, 2, 3, 4
- Budget: 8192 train examples/config, batch 64, eval every 512 examples.
- C-AdamW grid: LR [0.0003, 0.001, 0.003, 0.01], WD [0.0, 0.01].
- Wider AdamW grid: LR [0.0003, 0.001, 0.003, 0.006, 0.01, 0.02, 0.03], WD [0.0, 0.01].
- Schedule control: `adamw_cosine`, cosine decay to zero over the same 128 optimizer steps, LR [0.0003, 0.001, 0.003, 0.006, 0.01, 0.02, 0.03], WD [0.0, 0.01].
- Matched controls: for each task/seed, all configs share the same initialization, train/eval subset, and sampled batch indices.

## Tuning Budget

| method family | configs |
|---|---:|
| adamw | 14 |
| adamw_cosine | 14 |
| cautious_adamw | 8 |

## Gate

| task | winner | C-AdamW config | AdamW challenger | C early advantage | AdamW loss harm | AdamW acc delta pp | closed no harm |
|---|---|---|---|---:|---:|---:|---:|
| fashion_mnist | cautious_adamw | cautious_adamw_lr0.003_wd0_b10.9_b20.999 | adamw_cosine: adamw_cosine_lr0.01_wd0_b10.9_b20.999 | 2.83% | -1.36% | -1.348 | no |
| mnist | widened_adamw | cautious_adamw_lr0.003_wd0_b10.9_b20.999 | adamw_cosine: adamw_cosine_lr0.01_wd0_b10.9_b20.999 | -3.44% | -17.66% | 1.680 | yes |

Closed tasks: `mnist`. Gate recommendation: downgrade C-AdamW to optional or require matched wider C-AdamW tuning.

## Best Config Metrics

| task | family | config | early loss AUC | final loss | final acc | state bytes | nonfinite | wall sec/config |
|---|---|---|---:|---:|---:|---:|---:|---:|
| fashion_mnist | adamw | adamw_lr0.01_wd0_b10.9_b20.999 | 0.795961 | 0.631485 | 0.7846 | 946256 | 0 | 0.10 |
| fashion_mnist | adamw_cosine | adamw_cosine_lr0.01_wd0_b10.9_b20.999 | 0.765655 | 0.569541 | 0.7945 | 946256 | 0 | 0.10 |
| fashion_mnist | cautious_adamw | cautious_adamw_lr0.003_wd0_b10.9_b20.999 | 0.743995 | 0.577406 | 0.8080 | 946256 | 0 | 0.13 |
| mnist | adamw | adamw_lr0.006_wd0_b10.9_b20.999 | 0.550090 | 0.374738 | 0.9029 | 946256 | 0 | 0.11 |
| mnist | adamw_cosine | adamw_cosine_lr0.01_wd0_b10.9_b20.999 | 0.508169 | 0.318265 | 0.9129 | 946256 | 0 | 0.11 |
| mnist | cautious_adamw | cautious_adamw_lr0.003_wd0_b10.9_b20.999 | 0.525645 | 0.386521 | 0.8961 | 946256 | 0 | 0.13 |

## Seed Signs Vs Best C-AdamW

Signs are AdamW challenger minus C-AdamW: lower final loss and early AUC use `-` as better for AdamW; higher accuracy uses `+` as better for AdamW.

| task | AdamW family | AdamW config | loss signs | acc signs | early AUC signs |
|---|---|---|---:|---:|---:|
| fashion_mnist | adamw_cosine | adamw_cosine_lr0.01_wd0_b10.9_b20.999 | +---+ | ----- | +++++ |
| mnist | adamw_cosine | adamw_cosine_lr0.01_wd0_b10.9_b20.999 | ----- | +++++ | ----- |

## Artifacts

- `seed_results`: `/workspace/research/cycle-cautious-adamw-fairlr-stress/artifacts/C39_cautious_adamw_fairlr_stress_20260501T045000Z_pilot/seed_results.csv`
- `eval_curves`: `/workspace/research/cycle-cautious-adamw-fairlr-stress/artifacts/C39_cautious_adamw_fairlr_stress_20260501T045000Z_pilot/eval_curves.csv`
- `aggregate`: `/workspace/research/cycle-cautious-adamw-fairlr-stress/artifacts/C39_cautious_adamw_fairlr_stress_20260501T045000Z_pilot/aggregate.csv`
- `gate`: `/workspace/research/cycle-cautious-adamw-fairlr-stress/artifacts/C39_cautious_adamw_fairlr_stress_20260501T045000Z_pilot/gate.csv`
- `seed_pairs`: `/workspace/research/cycle-cautious-adamw-fairlr-stress/artifacts/C39_cautious_adamw_fairlr_stress_20260501T045000Z_pilot/seed_pairs.csv`
- `summary`: `/workspace/research/cycle-cautious-adamw-fairlr-stress/artifacts/C39_cautious_adamw_fairlr_stress_20260501T045000Z_pilot/summary.json`
- `events`: `/workspace/research/cycle-cautious-adamw-fairlr-stress/artifacts/C39_cautious_adamw_fairlr_stress_20260501T045000Z_pilot/events.jsonl`
- `report`: `/workspace/reports/C39_cautious_adamw_fairlr_stress.md`

## Limitations

- This is a bounded cached-task tiny-MLP stress, not a large-model optimizer result.
- The AdamW schedule sidecar is one simple cosine decay control; it does not exhaust warmup, plateau, or longer-horizon scheduler choices.
- Final no-harm thresholds are inherited as stress-gate tolerances, not statistical equivalence tests.
- Persistent optimizer state is counted directly; transient elementwise mask workspace is only an upper-bound field and is not profiled.
- Single-process CPU/GPU behavior does not establish distributed or fused-kernel behavior.
