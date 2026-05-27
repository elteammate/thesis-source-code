# C10 Layerwise State-Budget Curriculum Probe

## Summary
Cheap CPU sklearn-digits probe of an early exact-SVD/noise calibration window followed by a frozen top-1 full-Adam layer allocation. Recommendation: **stop**. The frozen policy cut persistent optimizer state by 26.22%, with mean final loss gap vs Adam -0.03% and max per-seed loss gap -0.03%.

## Changed Paths

- `/workspace/research/cycle-layerwise-budget-curriculum/layerwise_budget_curriculum_probe.py`
- `/workspace/research/cycle-layerwise-budget-curriculum/C10_smoke.md`
- `/workspace/research/cycle-layerwise-budget-curriculum/results/C10_smoke`

## Commands Run

```bash
uv run --with torch --with scikit-learn --with numpy python -m py_compile /workspace/research/cycle-layerwise-budget-curriculum/layerwise_budget_curriculum_probe.py
uv run --with torch --with scikit-learn --with numpy python /workspace/research/cycle-layerwise-budget-curriculum/layerwise_budget_curriculum_probe.py --seeds 0 --output-dir /workspace/research/cycle-layerwise-budget-curriculum/results --report-path /workspace/research/cycle-layerwise-budget-curriculum/C10_smoke.md
```

## Method

- Dataset/model: local `sklearn_digits`, `TinyMLP(64,128,64,10)`, CPU, seeds `0`.
- Calibration: `2` Adam steps from initialization; exact SVD over stacked per-step matrix gradients.
- Frozen rule: normalize effective-rank ratio, noise-to-signal, Adam update norm, and log layer size across matrix layers; score `0.40*rank + 0.30*noise + 0.20*update + 0.10*size`; keep full Adam only for the top-scoring matrix layer, use no-first-moment Adam (`vonly`) elsewhere.
- Baselines: full Adam, all no-first-moment Adam, all SGD+momentum, all SGD, random top-1 same-budget, and size-only top-1 same-budget.

## Aggregate Results

| Variant | State elems | State bytes | Reduction | Early AUC | Final loss | Final acc | Final loss gap vs Adam |
|---|---:|---:|---:|---:|---:|---:|---:|
| `adam_full` | 34452 | 137808 | 0.00% | 2.2948 +/- 0.0000 | 2.2842 +/- 0.0000 | 0.2425 +/- 0.0000 | 0.00% |
| `frozen_calib_top1` | 25418 | 101672 | 26.22% | 2.2945 +/- 0.0000 | 2.2836 +/- 0.0000 | 0.1775 +/- 0.0000 | -0.03% |
| `size_only_top1` | 25418 | 101672 | 26.22% | 2.2945 +/- 0.0000 | 2.2836 +/- 0.0000 | 0.1775 +/- 0.0000 | -0.03% |
| `random_top1` | 25418 | 101672 | 26.22% | 2.2945 +/- 0.0000 | 2.2836 +/- 0.0000 | 0.1775 +/- 0.0000 | -0.03% |
| `all_vonly` | 17226 | 68904 | 50.00% | 2.2944 +/- 0.0000 | 2.2833 +/- 0.0000 | 0.1525 +/- 0.0000 | -0.04% |
| `all_momentum` | 17226 | 68904 | 50.00% | 2.2977 +/- 0.0000 | 2.2945 +/- 0.0000 | 0.1200 +/- 0.0000 | 0.45% |
| `all_sgd` | 0 | 0 | 100.00% | 2.2978 +/- 0.0000 | 2.2960 +/- 0.0000 | 0.0925 +/- 0.0000 | 0.51% |

## Allocation Summary

- Frozen full-Adam layer counts: `{'net.2.weight': 1}`.
- Allocation seed-brittle flag: `False`.
- Exact same sequence as size-only top-1: `True`.

| Seed | Variant | Full Adam matrix layer(s) | State reduction | Early AUC | Final loss | Final acc |
|---:|---|---|---:|---:|---:|---:|
| 0 | `frozen_calib_top1` | `net.2.weight` | 26.22% | 2.2945 | 2.2836 | 0.1775 |
| 0 | `size_only_top1` | `net.2.weight` | 26.22% | 2.2945 | 2.2836 | 0.1775 |
| 0 | `random_top1` | `net.2.weight` | 26.22% | 2.2945 | 2.2836 | 0.1775 |

## Gate

- State reduction >=25%: `True`.
- Final loss harm <=1% per seed vs Adam: `True`.
- Early AUC no worse than Adam/simple baselines: `False`.
- Control matched or better: `True`.
- Recommendation: **stop**.

## Runtime And Artifacts

- Runtime: `0.49` sec on `cpu`.
- Peak RSS: `777.8` MB; CUDA was not used.
- Nonfinite count: `0`.
- JSONL log: `/workspace/research/cycle-layerwise-budget-curriculum/results/C10_smoke/C10_smoke.jsonl`.
- Summary JSON: `/workspace/research/cycle-layerwise-budget-curriculum/results/C10_smoke/C10_smoke_summary.json`.
- Seed metrics CSV: `/workspace/research/cycle-layerwise-budget-curriculum/results/C10_smoke/C10_smoke_seed_metrics.csv`.
- Feature CSV: `/workspace/research/cycle-layerwise-budget-curriculum/results/C10_smoke/C10_smoke_layer_features.csv`.
- Allocation CSV: `/workspace/research/cycle-layerwise-budget-curriculum/results/C10_smoke/C10_smoke_allocations.csv`.

## Limitations

- This is a cheap sklearn-digits CPU probe, not Fashion-MNIST or a larger CNN.
- The top-1 budget is predeclared and intentionally crude; no tuning over budget size, learning rates, or layer scores was performed.
- Persistent state counts exclude transient calibration gradients/SVD workspace and count fp32 elements only.

