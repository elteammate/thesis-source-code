# C10 Layerwise State-Budget Curriculum Probe

## Summary
Cheap CPU sklearn-digits probe of an early exact-SVD/noise calibration window followed by a frozen top-1 full-Adam layer allocation. Recommendation: **stop**. The frozen policy cut persistent optimizer state by 26.22%, with mean final loss gap vs Adam -12.27% and max per-seed loss gap -8.79%.

## Changed Paths

- `/workspace/research/cycle-layerwise-budget-curriculum/layerwise_budget_curriculum_probe.py`
- `/workspace/reports/C10_layerwise_budget_curriculum.md`
- `/workspace/research/cycle-layerwise-budget-curriculum/results/C10_layerwise_budget_curriculum_20260501T032516Z`

## Commands Run

```bash
uv run --with torch --with scikit-learn --with numpy python -m py_compile /workspace/research/cycle-layerwise-budget-curriculum/layerwise_budget_curriculum_probe.py
uv run --with torch --with scikit-learn --with numpy python /workspace/research/cycle-layerwise-budget-curriculum/layerwise_budget_curriculum_probe.py --seeds 0 --calib-steps 2 --train-steps 2 --early-auc-steps 1 --run-id C10_smoke --output-dir /workspace/research/cycle-layerwise-budget-curriculum/results --report-path /workspace/research/cycle-layerwise-budget-curriculum/C10_smoke.md
uv run --with torch --with scikit-learn --with numpy python /workspace/research/cycle-layerwise-budget-curriculum/layerwise_budget_curriculum_probe.py --seeds 0,1,2,3,4 --output-dir /workspace/research/cycle-layerwise-budget-curriculum/results --report-path /workspace/reports/C10_layerwise_budget_curriculum.md
```

The first full run exposed that the original random control was not same-budget when it selected the small output layer. I fixed that control and reran the compile and full command above; the reported run is `C10_layerwise_budget_curriculum_20260501T032516Z`.

## Method

- Dataset/model: local `sklearn_digits`, `TinyMLP(64,128,64,10)`, CPU, seeds `0,1,2,3,4`.
- Calibration: `16` Adam steps from initialization; exact SVD over stacked per-step matrix gradients.
- Frozen rule: normalize effective-rank ratio, noise-to-signal, Adam update norm, and log layer size across matrix layers; score `0.40*rank + 0.30*noise + 0.20*update + 0.10*size`; keep full Adam only for the top-scoring matrix layer, use no-first-moment Adam (`vonly`) elsewhere.
- Baselines: full Adam, all no-first-moment Adam, all SGD+momentum, all SGD, random same-budget, and size-only same-budget.
- All compared variants start from the same post-calibration checkpoint; `all_momentum` stores one momentum buffer initialized from the calibration Adam first moment.

## Aggregate Results

| Variant | State elems | State bytes | Reduction | Early AUC | Final loss | Final acc | Final loss gap vs Adam |
|---|---:|---:|---:|---:|---:|---:|---:|
| `adam_full` | 34452 | 137808 | 0.00% | 2.0190 +/- 0.0135 | 0.5296 +/- 0.0299 | 0.8910 +/- 0.0093 | 0.00% |
| `frozen_calib_top1` | 25418 | 101672 | 26.22% | 1.9693 +/- 0.0158 | 0.4646 +/- 0.0290 | 0.9030 +/- 0.0070 | -12.27% |
| `size_only_same_budget` | 25418 | 101672 | 26.22% | 1.9636 +/- 0.0153 | 0.4670 +/- 0.0326 | 0.9045 +/- 0.0048 | -11.84% |
| `random_same_budget` | 25418 | 101672 | 26.22% | 1.9667 +/- 0.0133 | 0.4673 +/- 0.0323 | 0.9040 +/- 0.0056 | -11.79% |
| `all_vonly` | 17226 | 68904 | 50.00% | 1.9242 +/- 0.0182 | 0.4566 +/- 0.0285 | 0.9040 +/- 0.0049 | -13.76% |
| `all_momentum` | 17226 | 68904 | 50.00% | 1.9716 +/- 0.0182 | 0.2553 +/- 0.0397 | 0.9220 +/- 0.0137 | -51.41% |
| `all_sgd` | 0 | 0 | 100.00% | 2.1453 +/- 0.0095 | 1.7542 +/- 0.0296 | 0.7315 +/- 0.0475 | 232.03% |

## Allocation Summary

- Frozen full-Adam layer counts: `{'net.2.weight': 5}`.
- Allocation seed-brittle flag: `False`.
- Exact same sequence as size-only same-budget: `False`.

| Seed | Variant | Full Adam matrix layer(s) | State reduction | Early AUC | Final loss | Final acc |
|---:|---|---|---:|---:|---:|---:|
| 0 | `frozen_calib_top1` | `net.2.weight` | 26.22% | 1.9690 | 0.4414 | 0.8975 |
| 0 | `size_only_same_budget` | `net.0.weight` | 26.22% | 1.9609 | 0.4408 | 0.9025 |
| 0 | `random_same_budget` | `net.2.weight` | 26.22% | 1.9690 | 0.4414 | 0.8975 |
| 1 | `frozen_calib_top1` | `net.2.weight` | 26.22% | 1.9499 | 0.4274 | 0.9050 |
| 1 | `size_only_same_budget` | `net.0.weight` | 26.22% | 1.9425 | 0.4267 | 0.9025 |
| 1 | `random_same_budget` | `net.2.weight` | 26.22% | 1.9499 | 0.4274 | 0.9050 |
| 2 | `frozen_calib_top1` | `net.2.weight` | 26.22% | 1.9693 | 0.4589 | 0.9100 |
| 2 | `size_only_same_budget` | `net.0.weight` | 26.22% | 1.9697 | 0.4576 | 0.9100 |
| 2 | `random_same_budget` | `net.0.weight` | 26.22% | 1.9697 | 0.4576 | 0.9100 |
| 3 | `frozen_calib_top1` | `net.2.weight` | 26.22% | 1.9976 | 0.5027 | 0.9100 |
| 3 | `size_only_same_budget` | `net.0.weight` | 26.22% | 1.9886 | 0.5082 | 0.9100 |
| 3 | `random_same_budget` | `net.0.weight` | 26.22% | 1.9886 | 0.5082 | 0.9100 |
| 4 | `frozen_calib_top1` | `net.2.weight` | 26.22% | 1.9604 | 0.4928 | 0.8925 |
| 4 | `size_only_same_budget` | `net.0.weight` | 26.22% | 1.9564 | 0.5017 | 0.8975 |
| 4 | `random_same_budget` | `net.0.weight` | 26.22% | 1.9564 | 0.5017 | 0.8975 |

## Gate

- State reduction >=25%: `True`.
- Final loss harm <=1% per seed vs Adam: `True`.
- Early AUC no worse than Adam/simple baselines: `False`.
- Control matched or better: `True`.
- Recommendation: **stop**.

## Negative And Null Findings

- The calibrated frozen allocation did not clear the early-AUC gate because `all_vonly` had lower early loss AUC while using fewer persistent state elements.
- Same-budget controls were competitive: size-only and random same-budget variants had the same state count and very similar final loss/accuracy.
- The allocation was stable across seeds, but stability did not imply novelty: all five seeds selected `net.2.weight`, one of the two equal-size hidden matrices.

## Runtime And Artifacts

- Runtime: `1.85` sec on `cpu`.
- Peak RSS: `783.5` MB; CUDA was not used.
- Nonfinite count: `0`.
- JSONL log: `/workspace/research/cycle-layerwise-budget-curriculum/results/C10_layerwise_budget_curriculum_20260501T032516Z/C10_layerwise_budget_curriculum_20260501T032516Z.jsonl`.
- Summary JSON: `/workspace/research/cycle-layerwise-budget-curriculum/results/C10_layerwise_budget_curriculum_20260501T032516Z/C10_layerwise_budget_curriculum_20260501T032516Z_summary.json`.
- Seed metrics CSV: `/workspace/research/cycle-layerwise-budget-curriculum/results/C10_layerwise_budget_curriculum_20260501T032516Z/C10_layerwise_budget_curriculum_20260501T032516Z_seed_metrics.csv`.
- Feature CSV: `/workspace/research/cycle-layerwise-budget-curriculum/results/C10_layerwise_budget_curriculum_20260501T032516Z/C10_layerwise_budget_curriculum_20260501T032516Z_layer_features.csv`.
- Allocation CSV: `/workspace/research/cycle-layerwise-budget-curriculum/results/C10_layerwise_budget_curriculum_20260501T032516Z/C10_layerwise_budget_curriculum_20260501T032516Z_allocations.csv`.

## Limitations

- This is a cheap sklearn-digits CPU probe, not Fashion-MNIST or a larger CNN.
- The top-1 budget is predeclared and intentionally crude; no tuning over budget size, learning rates, or layer scores was performed.
- Persistent state counts exclude transient calibration gradients/SVD workspace and count fp32 elements only.
