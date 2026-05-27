# C41 Cautious Weight Decay Sidecar

## Summary

Decision: **stop_archive_optional_tuning_sensitive**.
CWD did not count as a new optimizer here; it was tested only as a local sidecar/control on the C35 cached tiny-MLP gate.
The gate compares AdamW+CWD vs AdamW and C-AdamW+CWD vs C-AdamW over equal LR/WD/schedule budgets, selecting by best early-loss AUC and applying final no-harm checks.
Selected CWD candidates used `wd=0` in 5/6 cells; those selections are diagnostic no-op CWD choices, not active weight-decay sidecar wins.

## Primary-Source Boundary

- arXiv: `https://arxiv.org/abs/2510.12402`. The arXiv page lists v2 as last revised 2026-02-24 and describes CWD as applying weight decay only where parameter signs align with the optimizer update.
- OpenReview: `https://openreview.net/forum?id=Gwe6gbGng5`. The page lists ICLR 2026 Poster status, published 2026-01-26 and last modified 2026-04-11.
- Source claim treated as background only: drop-in use for AdamW/Lion/Muon without new hyperparameters. This C41 run is not a novelty claim and not a full reproduction.

## Method

- Manager: McClintock; stage: C41 cautious weight-decay sidecar.
- Run ID: `C41_cautious_weight_decay_sidecar_20260501T050000Z_pilot`
- Command: `uv run python /workspace/research/cycle-cautious-weight-decay-sidecar/cautious_weight_decay_sidecar.py --device cuda --output-dir /workspace/research/cycle-cautious-weight-decay-sidecar/artifacts/C41_cautious_weight_decay_sidecar_20260501T050000Z_pilot --run-id C41_cautious_weight_decay_sidecar_20260501T050000Z_pilot`
- Device: `cuda`; torch threads: `2`
- Runtime: 270.73 sec
- Tasks: sklearn_digits, mnist, fashion_mnist; seeds: 0, 1, 2, 3, 4
- Budget: 8192 train examples/config, batch 64, eval every 512 examples.
- LR grid: [0.0003, 0.001, 0.003, 0.006, 0.01, 0.02]; WD grid: [0.0, 0.01]; schedules: ['constant', 'cosine'].
- AdamW update direction is the tensor subtracted from parameters. C-AdamW masks `update * grad > 0` and rescales by total/kept coordinates.
- CWD masks decoupled weight decay by `parameter * actual_update > 0`. For C-AdamW+CWD, `actual_update` is the cautious update after masking and kept-fraction scaling.
- When `wd=0`, the script logs the diagnostic CWD mask fraction but applies no decay.
- CWD adds no persistent optimizer state. The transient upper bound includes gradients plus one boolean mask over trainable parameters.
- Guard: `adamw_cwd_random_mask` on LR [0.003], WD [0.01], schedules ['constant'].

## Tuning Budget

| method family | configs |
|---|---:|
| adamw | 24 |
| adamw_cwd | 24 |
| adamw_cwd_random_mask | 1 |
| cautious_adamw | 24 |
| cautious_adamw_cwd | 24 |

## Gate

| task | comparison | candidate config | baseline early config | early gap | loss gap | acc gap pp | CWD keep | pass |
|---|---|---|---|---:|---:|---:|---:|---:|
| fashion_mnist | adamw_cwd vs adamw | adamw_cwd_cosine_lr0.01_wd0_b10.9_b20.999 | adamw_cosine_lr0.01_wd0_b10.9_b20.999 | 0.00% | 0.00% | -0.039 | 0.292 | no |
| fashion_mnist | cautious_adamw_cwd vs cautious_adamw | cautious_adamw_cwd_cosine_lr0.006_wd0_b10.9_b20.999 | cautious_adamw_cosine_lr0.006_wd0.01_b10.9_b20.999 | 0.09% | 0.00% | -0.273 | 0.183 | no |
| mnist | adamw_cwd vs adamw | adamw_cwd_cosine_lr0.01_wd0_b10.9_b20.999 | adamw_cosine_lr0.01_wd0_b10.9_b20.999 | 0.00% | 0.11% | 0.000 | 0.349 | no |
| mnist | cautious_adamw_cwd vs cautious_adamw | cautious_adamw_cwd_cosine_lr0.006_wd0_b10.9_b20.999 | cautious_adamw_cosine_lr0.006_wd0.01_b10.9_b20.999 | 0.18% | 0.17% | -0.293 | 0.224 | no |
| sklearn_digits | adamw_cwd vs adamw | adamw_cwd_cosine_lr0.02_wd0_b10.9_b20.999 | adamw_cosine_lr0.02_wd0_b10.9_b20.999 | 0.00% | 0.00% | 0.000 | 0.336 | no |
| sklearn_digits | cautious_adamw_cwd vs cautious_adamw | cautious_adamw_cwd_cosine_lr0.02_wd0.01_b10.9_b20.999 | cautious_adamw_cosine_lr0.02_wd0_b10.9_b20.999 | -0.88% | -6.14% | 0.111 | 0.188 | no |

## Selected Metrics

| task | family | config | early AUC | final loss | final acc | persistent state | transient upper | nonfinite |
|---|---|---|---:|---:|---:|---:|---:|---:|
| fashion_mnist | adamw | adamw_cosine_lr0.01_wd0.01_b10.9_b20.999 | 0.766703 | 0.570045 | 0.7949 | 946256 | 1537666 | 0 |
| fashion_mnist | adamw | adamw_cosine_lr0.01_wd0_b10.9_b20.999 | 0.765654 | 0.569517 | 0.7945 | 946256 | 1537666 | 0 |
| fashion_mnist | adamw_cwd | adamw_cwd_cosine_lr0.01_wd0_b10.9_b20.999 | 0.765654 | 0.569517 | 0.7945 | 946256 | 1537666 | 0 |
| fashion_mnist | cautious_adamw | cautious_adamw_cosine_lr0.006_wd0.01_b10.9_b20.999 | 0.729737 | 0.557729 | 0.8029 | 946256 | 1537666 | 0 |
| fashion_mnist | cautious_adamw | cautious_adamw_cosine_lr0.006_wd0_b10.9_b20.999 | 0.730380 | 0.557704 | 0.8053 | 946256 | 1537666 | 0 |
| fashion_mnist | cautious_adamw | cautious_adamw_lr0.003_wd0.01_b10.9_b20.999 | 0.745555 | 0.576125 | 0.8080 | 946256 | 1537666 | 0 |
| fashion_mnist | cautious_adamw_cwd | cautious_adamw_cwd_cosine_lr0.006_wd0_b10.9_b20.999 | 0.730380 | 0.557704 | 0.8053 | 946256 | 1537666 | 0 |
| mnist | adamw | adamw_cosine_lr0.01_wd0.01_b10.9_b20.999 | 0.509091 | 0.317917 | 0.9121 | 946256 | 1537666 | 0 |
| mnist | adamw | adamw_cosine_lr0.01_wd0_b10.9_b20.999 | 0.508169 | 0.318265 | 0.9129 | 946256 | 1537666 | 0 |
| mnist | adamw_cwd | adamw_cwd_cosine_lr0.01_wd0_b10.9_b20.999 | 0.508169 | 0.318265 | 0.9129 | 946256 | 1537666 | 0 |
| mnist | cautious_adamw | cautious_adamw_cosine_lr0.006_wd0.01_b10.9_b20.999 | 0.475021 | 0.324166 | 0.9123 | 946256 | 1537666 | 0 |
| mnist | cautious_adamw | cautious_adamw_cosine_lr0.006_wd0_b10.9_b20.999 | 0.475853 | 0.324719 | 0.9125 | 946256 | 1537666 | 0 |
| mnist | cautious_adamw | cautious_adamw_cosine_lr0.01_wd0.01_b10.9_b20.999 | 0.523450 | 0.365793 | 0.9154 | 946256 | 1537666 | 0 |
| mnist | cautious_adamw_cwd | cautious_adamw_cwd_cosine_lr0.006_wd0_b10.9_b20.999 | 0.475853 | 0.324719 | 0.9125 | 946256 | 1537666 | 0 |
| sklearn_digits | adamw | adamw_cosine_lr0.02_wd0_b10.9_b20.999 | 0.323067 | 0.132077 | 0.9632 | 132176 | 214786 | 0 |
| sklearn_digits | adamw_cwd | adamw_cwd_cosine_lr0.02_wd0_b10.9_b20.999 | 0.323067 | 0.132077 | 0.9632 | 132176 | 214786 | 0 |
| sklearn_digits | cautious_adamw | cautious_adamw_cosine_lr0.02_wd0.01_b10.9_b20.999 | 0.292277 | 0.125713 | 0.9682 | 132176 | 214786 | 0 |
| sklearn_digits | cautious_adamw | cautious_adamw_cosine_lr0.02_wd0_b10.9_b20.999 | 0.292250 | 0.133118 | 0.9688 | 132176 | 214786 | 0 |
| sklearn_digits | cautious_adamw_cwd | cautious_adamw_cwd_cosine_lr0.02_wd0.01_b10.9_b20.999 | 0.289679 | 0.117995 | 0.9699 | 132176 | 214786 | 0 |

## Seed Signs

Signs are candidate minus baseline. Lower final loss and early AUC use `-` as better for CWD; higher accuracy uses `+` as better for CWD.

| task | comparison | loss signs | acc signs | early AUC signs |
|---|---|---:|---:|---:|
| fashion_mnist | adamw_cwd vs adamw | 00000 | 00000 | 00000 |
| fashion_mnist | cautious_adamw_cwd vs cautious_adamw | ++--- | +-+++ | +---+ |
| mnist | adamw_cwd vs adamw | 00000 | 00000 | 00000 |
| mnist | cautious_adamw_cwd vs cautious_adamw | +---+ | -+++- | +---+ |
| sklearn_digits | adamw_cwd vs adamw | 00000 | 00000 | 00000 |
| sklearn_digits | cautious_adamw_cwd vs cautious_adamw | ---+- | ++0-0 | --++- |

## Methodology Gate

C41 was normalized for the C42 methodology gate without rerunning training. The adapter script derived `normalized_methodology.csv` and `normalized_seed_pairs.csv` from the completed pilot `gate.csv`, `aggregate.csv`, and `seed_pairs.csv`.

Command:

```bash
uv run python /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py \
  --normalized-csv /workspace/research/cycle-cautious-weight-decay-sidecar/artifacts/C41_cautious_weight_decay_sidecar_20260501T050000Z_pilot/normalized_methodology.csv \
  --seed-csv /workspace/research/cycle-cautious-weight-decay-sidecar/artifacts/C41_cautious_weight_decay_sidecar_20260501T050000Z_pilot/normalized_seed_pairs.csv \
  --source C41 \
  --out-dir /workspace/research/cycle-cautious-weight-decay-sidecar/artifacts/C41_cautious_weight_decay_sidecar_20260501T050000Z_pilot/methodology_gate
```

Result: `decision=draft`, `caught_flag_count=5`, `clear_check_count=3`, `not_available_check_count=1`, `normalized_rows=12`, and `seed_rows=36`.

Caught flags relevant to interpreting CWD:

- `same-or-lower-byte dominance`: some selected CWD rows are dominated by same-byte baselines or another same-byte cautious row, matching the stop/archive decision.
- `seed sign consistency` and `early-AUC seed sign consistency`: C-AdamW+CWD signs are mixed across seeds, so there is no stable seed-level sidecar benefit.
- `stable method identity`: the normalized table contains both AdamW+CWD and C-AdamW+CWD candidate identities; neither supports a broad single-method promotion.
- `persistent/transient memory fields`: persistent state is unchanged, but transient upper bounds include the CWD mask; do not make a persistent-only memory claim without the caveat.

Clear flags: loss+accuracy AND gate and early-AUC harm. The gate does not change the scientific conclusion: CWD remains `stop_archive_optional_tuning_sensitive`.

## Artifacts

- `seed_results`: `/workspace/research/cycle-cautious-weight-decay-sidecar/artifacts/C41_cautious_weight_decay_sidecar_20260501T050000Z_pilot/seed_results.csv`
- `eval_curves`: `/workspace/research/cycle-cautious-weight-decay-sidecar/artifacts/C41_cautious_weight_decay_sidecar_20260501T050000Z_pilot/eval_curves.csv`
- `aggregate`: `/workspace/research/cycle-cautious-weight-decay-sidecar/artifacts/C41_cautious_weight_decay_sidecar_20260501T050000Z_pilot/aggregate.csv`
- `gate`: `/workspace/research/cycle-cautious-weight-decay-sidecar/artifacts/C41_cautious_weight_decay_sidecar_20260501T050000Z_pilot/gate.csv`
- `cell_table`: `/workspace/research/cycle-cautious-weight-decay-sidecar/artifacts/C41_cautious_weight_decay_sidecar_20260501T050000Z_pilot/cell_table.csv`
- `seed_pairs`: `/workspace/research/cycle-cautious-weight-decay-sidecar/artifacts/C41_cautious_weight_decay_sidecar_20260501T050000Z_pilot/seed_pairs.csv`
- `seed_signs`: `/workspace/research/cycle-cautious-weight-decay-sidecar/artifacts/C41_cautious_weight_decay_sidecar_20260501T050000Z_pilot/seed_signs.csv`
- `normalized_methodology`: `/workspace/research/cycle-cautious-weight-decay-sidecar/artifacts/C41_cautious_weight_decay_sidecar_20260501T050000Z_pilot/normalized_methodology.csv`
- `normalized_seed_pairs`: `/workspace/research/cycle-cautious-weight-decay-sidecar/artifacts/C41_cautious_weight_decay_sidecar_20260501T050000Z_pilot/normalized_seed_pairs.csv`
- `methodology_gate`: `/workspace/research/cycle-cautious-weight-decay-sidecar/artifacts/C41_cautious_weight_decay_sidecar_20260501T050000Z_pilot/methodology_gate/summary.json`
- `summary`: `/workspace/research/cycle-cautious-weight-decay-sidecar/artifacts/C41_cautious_weight_decay_sidecar_20260501T050000Z_pilot/summary.json`
- `events`: `/workspace/research/cycle-cautious-weight-decay-sidecar/artifacts/C41_cautious_weight_decay_sidecar_20260501T050000Z_pilot/events.jsonl`
- `report`: `/workspace/reports/C41_cautious_weight_decay_sidecar.md`

## Limitations

- This is a cached tiny-MLP gate, not a large-model CWD reproduction.
- The budget covers constant and cosine schedules but not warmup, plateau, longer horizons, or larger architectures.
- The final no-harm thresholds are gate tolerances, not a statistical equivalence proof.
- Transient mask memory is counted as an upper bound, not profiled fused-kernel memory.
- Single-process CPU/GPU behavior does not establish distributed or fused optimizer behavior.
