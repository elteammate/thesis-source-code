# C71 C-AdamW Boundary Grid

## Summary

Decision: **stop_archive_boundary_grid**.
Policy recommendation: `include_cadamw_as_historical_control_for_mask_or_denominator_claims_not_as_unconditional_winner`.
This compact grid tests whether exact C-AdamW remains ahead of widened/scheduled AdamW under matched LR, WD, schedule, batch, seed, and model budgets.

## Method

- Run ID: `C71_cadamw_boundary_grid_20260501T091500Z_pilot`
- Command: `uv run python /workspace/research/cycle-cadamw-boundary-grid/cadamw_boundary_grid_probe.py --device cuda --cells sklearn_digits:64:tiny_mlp,sklearn_digits:256:tiny_mlp,mnist:64:tiny_cnn --seeds 0,1,2 --example-budget 1024 --eval-every-examples 256 --digits-train-size 1200 --digits-eval-size 360 --image-train-size 2048 --image-eval-size 1024 --lrs 0.003,0.006,0.01,0.03 --weight-decays 0,0.01 --schedules constant,cosine --torch-threads 2 --run-id C71_cadamw_boundary_grid_20260501T091500Z_pilot --output-dir /workspace/research/cycle-cadamw-boundary-grid/artifacts/C71_cadamw_boundary_grid_20260501T091500Z_pilot --report-path /workspace/reports/C71_cadamw_boundary_grid.md`
- Device: `cuda`; runtime: 10.50 sec
- Peak PyTorch allocation: 76.23 MB; max process RSS: 1741.11 MB. Pre-run `nvidia-smi` showed 1689 MB already used on the GPU.
- Cells: sklearn_digits_b64_tiny_mlp, sklearn_digits_b256_tiny_mlp, mnist_b64_tiny_cnn
- Seeds: 0, 1, 2
- LR grid: 0.003, 0.006, 0.01, 0.03; WD grid: 0.0, 0.01; schedules: constant, cosine
- Example budget/config: 1024; eval every: 256.

## Validation Commands

```bash
uv run python -m py_compile /workspace/research/cycle-cadamw-boundary-grid/cadamw_boundary_grid_probe.py

uv run python /workspace/research/cycle-cadamw-boundary-grid/cadamw_boundary_grid_probe.py --smoke --device cpu --run-id C71_cadamw_boundary_grid_20260501T090000Z_smoke --output-dir /workspace/research/cycle-cadamw-boundary-grid/artifacts/C71_cadamw_boundary_grid_20260501T090000Z_smoke --report-path /workspace/reports/C71_cadamw_boundary_grid.md

uv run python /workspace/research/cycle-cadamw-boundary-grid/cadamw_boundary_grid_probe.py --device cuda --cells sklearn_digits:64:tiny_mlp,sklearn_digits:256:tiny_mlp,mnist:64:tiny_cnn --seeds 0,1,2 --example-budget 1024 --eval-every-examples 256 --digits-train-size 1200 --digits-eval-size 360 --image-train-size 2048 --image-eval-size 1024 --lrs 0.003,0.006,0.01,0.03 --weight-decays 0,0.01 --schedules constant,cosine --torch-threads 2 --run-id C71_cadamw_boundary_grid_20260501T091500Z_pilot --output-dir /workspace/research/cycle-cadamw-boundary-grid/artifacts/C71_cadamw_boundary_grid_20260501T091500Z_pilot --report-path /workspace/reports/C71_cadamw_boundary_grid.md
```

The CUDA run emitted PyTorch's deterministic-warning for `adaptive_avg_pool2d_backward_cuda` under `warn_only=True`; the run completed normally with zero nonfinite counts.

## Gate

| cell | AdamW best | C-AdamW best | early gap | loss gap | acc gap pp | wall ratio | mask keep | pass |
|---|---|---|---:|---:|---:|---:|---:|---:|
| mnist_b64_tiny_cnn | adamw_constant_lr0.03_wd0.01_b64_b10.9_b20.999 | cautious_adamw_constant_lr0.01_wd0.01_b64_b10.9_b20.999 | -1.64% | -4.42% | -0.13 | 1.18 | 0.652 | True |
| sklearn_digits_b256_tiny_mlp | adamw_constant_lr0.03_wd0_b256_b10.9_b20.999 | cautious_adamw_constant_lr0.01_wd0_b256_b10.9_b20.999 | 4.94% | 18.19% | 10.77 | 1.20 | 0.719 | False |
| sklearn_digits_b64_tiny_mlp | adamw_constant_lr0.03_wd0.01_b64_b10.9_b20.999 | cautious_adamw_constant_lr0.01_wd0_b64_b10.9_b20.999 | 1.16% | 1.94% | 0.65 | 1.19 | 0.575 | False |

Gate metadata: `{"decision": "stop_archive_boundary_grid", "erased_or_near_tie_cells": ["sklearn_digits_b64_tiny_mlp"], "gate_rule": "continue only if C-AdamW keeps >=3% early-AUC or >=2% final-loss advantage with no accuracy harm on at least 2/3 compact cells under matched LR/WD/schedule tuning and acceptable wall overhead", "pass_cells": ["mnist_b64_tiny_cnn"], "policy": "include_cadamw_as_historical_control_for_mask_or_denominator_claims_not_as_unconditional_winner", "unstable_or_harm_cells": ["sklearn_digits_b256_tiny_mlp"]}`

Interpretation: C-AdamW passed only the MNIST CNN cell, and that pass was final-loss driven rather than a >=3% early-AUC win. The two digits batch cells do not support unconditional dominance: batch 64 was effectively erased by widened AdamW, while batch 256 had C-AdamW early-AUC and final-loss harm despite higher final accuracy.

## Seed Signs

Signs compare the best C-AdamW row against the best matched-budget AdamW row. Lower loss and early AUC use `-` as better for C-AdamW; higher accuracy uses `+`.

| cell | final loss signs | accuracy signs | early AUC signs |
|---|---:|---:|---:|
| mnist_b64_tiny_cnn | --+ | ++- | --+ |
| sklearn_digits_b256_tiny_mlp | +++ | +++ | +++ |
| sklearn_digits_b64_tiny_mlp | +-- | -+0 | ++- |

## Best Rows

| cell | family | config | early AUC | final loss | final acc | mask keep | wall sec | state | transient | peak MB | nonfinite |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mnist_b64_tiny_cnn | adamw | adamw_constant_lr0.03_wd0.01_b64_b10.9_b20.999 | 1.930780 | 1.195934 | 0.6084 | 1.000 | 0.0205 | 30544 | 45816 | 76.23 | 0 |
| mnist_b64_tiny_cnn | cautious_adamw | cautious_adamw_constant_lr0.01_wd0.01_b64_b10.9_b20.999 | 1.899068 | 1.143027 | 0.6071 | 0.652 | 0.0242 | 30544 | 61088 | 76.23 | 0 |
| sklearn_digits_b256_tiny_mlp | adamw | adamw_constant_lr0.03_wd0_b256_b10.9_b20.999 | 1.906273 | 1.273319 | 0.5673 | 1.000 | 0.0199 | 132176 | 198264 | 18.34 | 0 |
| sklearn_digits_b256_tiny_mlp | cautious_adamw | cautious_adamw_constant_lr0.01_wd0_b256_b10.9_b20.999 | 2.000476 | 1.504980 | 0.6750 | 0.719 | 0.0240 | 132176 | 264352 | 18.34 | 0 |
| sklearn_digits_b64_tiny_mlp | adamw | adamw_constant_lr0.03_wd0.01_b64_b10.9_b20.999 | 1.137341 | 0.410520 | 0.8719 | 1.000 | 0.0336 | 132176 | 198264 | 18.23 | 0 |
| sklearn_digits_b64_tiny_mlp | cautious_adamw | cautious_adamw_constant_lr0.01_wd0_b64_b10.9_b20.999 | 1.150484 | 0.418471 | 0.8784 | 0.575 | 0.0399 | 132176 | 264352 | 18.23 | 0 |

## Methodology Gate

- Decision: `draft`
- Counts: caught=7, clear=2, not_available=1
- Decision-relevant caught flags: final loss+accuracy AND gate, early-AUC harm, seed sign consistency, early-AUC seed sign consistency, stable method identity, persistent/transient memory fields
- Clear flags: same/lower-byte dominance and proxy labels
- Output: `/workspace/research/cycle-cadamw-boundary-grid/artifacts/C71_cadamw_boundary_grid_20260501T091500Z_pilot/methodology_gate/summary.json`

## Artifacts

- `seed_results`: `/workspace/research/cycle-cadamw-boundary-grid/artifacts/C71_cadamw_boundary_grid_20260501T091500Z_pilot/seed_results.csv`
- `eval_curves`: `/workspace/research/cycle-cadamw-boundary-grid/artifacts/C71_cadamw_boundary_grid_20260501T091500Z_pilot/eval_curves.csv`
- `aggregate`: `/workspace/research/cycle-cadamw-boundary-grid/artifacts/C71_cadamw_boundary_grid_20260501T091500Z_pilot/aggregate.csv`
- `gate`: `/workspace/research/cycle-cadamw-boundary-grid/artifacts/C71_cadamw_boundary_grid_20260501T091500Z_pilot/gate.csv`
- `seed_pairs`: `/workspace/research/cycle-cadamw-boundary-grid/artifacts/C71_cadamw_boundary_grid_20260501T091500Z_pilot/seed_pairs.csv`
- `normalized_methodology`: `/workspace/research/cycle-cadamw-boundary-grid/artifacts/C71_cadamw_boundary_grid_20260501T091500Z_pilot/normalized_methodology.csv`
- `methodology_gate`: `/workspace/research/cycle-cadamw-boundary-grid/artifacts/C71_cadamw_boundary_grid_20260501T091500Z_pilot/methodology_gate/summary.json`
- `summary`: `/workspace/research/cycle-cadamw-boundary-grid/artifacts/C71_cadamw_boundary_grid_20260501T091500Z_pilot/summary.json`
- `events`: `/workspace/research/cycle-cadamw-boundary-grid/artifacts/C71_cadamw_boundary_grid_20260501T091500Z_pilot/events.jsonl`
- `report`: `/workspace/reports/C71_cadamw_boundary_grid.md`

## Recommendation

Archive this as a boundary calibration: C-AdamW should remain a historical/control row for mask or denominator claims, but these cells do not justify treating it as an unconditional small-task winner.

Future policy: include exact C-AdamW as a required matched-budget control when a new method uses update/gradient agreement, denominator changes, masking, clipping, or small cached-task AdamW-family claims. For generic optimizer direction changes, require a widened AdamW grid first; C-AdamW becomes mandatory only when the claim beats widened AdamW on at least one compact cell without final accuracy harm and without mixed seed signs.

## Limitations

- Compact cached-task probe, not a broad optimizer benchmark.
- Exact C-AdamW is local C37/C40 semantics: AdamW update masked by current-gradient agreement and rescaled by kept fraction.
- Transient bytes are upper-bound accounting; GPU memory is peak allocated as reported by PyTorch.
- Small grids can falsify unconditional dominance but cannot prove absence of C-AdamW value in longer or larger regimes.

## Changed Files

- `/workspace/research/cycle-cadamw-boundary-grid/cadamw_boundary_grid_probe.py`
- `/workspace/research/cycle-cadamw-boundary-grid/C71_status.md`
- `/workspace/reports/C71_cadamw_boundary_grid.md`
- Generated artifacts under the C71 output directory.
