# C36 Slow-Gradient Filter Probe

## Summary

Decision: **archive_negative_or_neutral**. On a tiny modular `add` delayed-generalization probe, the best Grokfast-style EMA gradient filter had a `0.556x` mean penalized threshold-step ratio versus the best AdamW/SGD control. The gate required at least `2x` faster threshold crossing with no worse final validation loss/generalization, so this run is archived as negative/neutral unless the decision is `promote_for_review`.

## Method

- Run ID: `C36_slow_gradient_filter_probe_20260501T050000Z`
- Command: `uv run --with torch --with numpy python /workspace/research/cycle-slow-gradient-filter-probe/slow_gradient_filter_probe.py --device cuda --torch-threads 2 --run-id C36_slow_gradient_filter_probe_20260501T050000Z --report-path /workspace/reports/C36_slow_gradient_filter_probe.md`
- Device: `cuda`; torch threads: `2`
- Runtime: `687.72` sec
- Task: modular `add` mod `41` with train fraction `0.4`; seeds `0, 1`
- Model: tiny transformer, `d_model=64`, `depth=2`, `heads=4`, `dropout=0.0`
- Budget: `5000` optimizer steps, eval every `100` steps, batch `full_train`
- Threshold: validation accuracy >= `0.9`; train memorization marker: train accuracy >= `0.99`
- Slow-gradient filter: per-parameter EMA `m_slow = alpha*m_slow + (1-alpha)*grad`; after warmup, optimizer sees `grad + lambda*m_slow`.
- Gate: slow-gradient filter must reach validation/generalization threshold at least 2x sooner than best AdamW/SGD control without worse final loss/generalization.

## Gate Components

- Best control: `adamw_lr0.003_wd1`; mean penalized threshold `1250.0`; final val loss `0.1537`; final val acc `1.0000`.
- Best filter: `grokfast_ema_baseadamw_lr0.003_wd1_a0.98_l2_warm100`; mean penalized threshold `2250.0`; final val loss `0.6846`; final val acc `0.7671`.
- Checks: speed_ok=`False`, final_loss_ok=`False`, final_acc_ok=`False`, reach_ok=`True`.

## Aggregate Results

| family | config | reach | mean penalized threshold | final val loss | final val acc | nonfinite | state bytes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| grokfast_ema | grokfast_ema_baseadamw_lr0.003_wd1_a0.98_l2_warm100 | 2/2 | 2250.0 | 0.6846 | 0.7671 | 0 | 1266276 |
| grokfast_ema | grokfast_ema_baseadamw_lr0.001_wd0.1_a0.98_l2_warm100 | 0/2 | 5100.0 | 4.8108 | 0.4078 | 0 | 1266276 |
| grokfast_ema | grokfast_ema_baseadamw_lr0.001_wd1_a0.98_l2_warm100 | 0/2 | 5100.0 | 2.6520 | 0.5367 | 0 | 1266276 |
| grokfast_ema | grokfast_ema_baseadamw_lr0.003_wd0.1_a0.98_l2_warm100 | 0/2 | 5100.0 | 8.4117 | 0.4073 | 0 | 1266276 |
| adamw | adamw_lr0.003_wd1 | 2/2 | 1250.0 | 0.1537 | 1.0000 | 0 | 844224 |
| adamw | adamw_lr0.001_wd1 | 2/2 | 3400.0 | 0.0568 | 1.0000 | 0 | 844224 |
| adamw | adamw_lr0.001_wd0.1 | 0/2 | 5100.0 | 4.7988 | 0.4054 | 0 | 844224 |
| adamw | adamw_lr0.003_wd0.1 | 0/2 | 5100.0 | 8.5050 | 0.4044 | 0 | 844224 |
| sgd | sgd_lr0.1_wd0.001_mom0 | 0/2 | 5100.0 | 4.7066 | 0.4049 | 0 | 0 |
| sgd | sgd_lr0.1_wd0_mom0 | 0/2 | 5100.0 | 6.3408 | 0.4054 | 0 | 0 |
| sgd | sgd_lr0.3_wd0.001_mom0 | 0/2 | 5100.0 | 4.5683 | 0.4088 | 0 | 0 |
| sgd | sgd_lr0.3_wd0_mom0 | 0/2 | 5100.0 | 6.6392 | 0.4044 | 0 | 0 |

## Per-Seed Metrics

| seed | family | config | threshold | train mem | final train acc | final val acc | val loss |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | adamw | adamw_lr0.001_wd0.1 | not_reached | 100 | 1.0000 | 0.3954 | 4.8925 |
| 0 | adamw | adamw_lr0.001_wd1 | 3300 | 100 | 1.0000 | 1.0000 | 0.0529 |
| 0 | adamw | adamw_lr0.003_wd0.1 | not_reached | 100 | 1.0000 | 0.3984 | 7.5281 |
| 0 | adamw | adamw_lr0.003_wd1 | 1200 | 100 | 1.0000 | 1.0000 | 0.1698 |
| 1 | adamw | adamw_lr0.001_wd0.1 | not_reached | 100 | 1.0000 | 0.4153 | 4.7051 |
| 1 | adamw | adamw_lr0.001_wd1 | 3500 | 100 | 1.0000 | 1.0000 | 0.0607 |
| 1 | adamw | adamw_lr0.003_wd0.1 | not_reached | 100 | 1.0000 | 0.4103 | 9.4819 |
| 1 | adamw | adamw_lr0.003_wd1 | 1300 | 100 | 1.0000 | 1.0000 | 0.1377 |
| 0 | grokfast_ema | grokfast_ema_baseadamw_lr0.001_wd0.1_a0.98_l2_warm100 | not_reached | 100 | 1.0000 | 0.4004 | 4.9216 |
| 0 | grokfast_ema | grokfast_ema_baseadamw_lr0.001_wd1_a0.98_l2_warm100 | not_reached | 100 | 0.9985 | 0.5867 | 1.7639 |
| 0 | grokfast_ema | grokfast_ema_baseadamw_lr0.003_wd0.1_a0.98_l2_warm100 | not_reached | 100 | 1.0000 | 0.4004 | 7.7494 |
| 0 | grokfast_ema | grokfast_ema_baseadamw_lr0.003_wd1_a0.98_l2_warm100 | 1700 | 100 | 1.0000 | 0.9663 | 0.2071 |
| 1 | grokfast_ema | grokfast_ema_baseadamw_lr0.001_wd0.1_a0.98_l2_warm100 | not_reached | 100 | 1.0000 | 0.4153 | 4.6999 |
| 1 | grokfast_ema | grokfast_ema_baseadamw_lr0.001_wd1_a0.98_l2_warm100 | not_reached | 100 | 1.0000 | 0.4866 | 3.5400 |
| 1 | grokfast_ema | grokfast_ema_baseadamw_lr0.003_wd0.1_a0.98_l2_warm100 | not_reached | 100 | 1.0000 | 0.4143 | 9.0740 |
| 1 | grokfast_ema | grokfast_ema_baseadamw_lr0.003_wd1_a0.98_l2_warm100 | 2800 | 100 | 0.7842 | 0.5679 | 1.1622 |
| 0 | sgd | sgd_lr0.1_wd0.001_mom0 | not_reached | 500 | 1.0000 | 0.3964 | 4.9696 |
| 0 | sgd | sgd_lr0.1_wd0_mom0 | not_reached | 400 | 1.0000 | 0.3974 | 6.6789 |
| 0 | sgd | sgd_lr0.3_wd0.001_mom0 | not_reached | 200 | 1.0000 | 0.4024 | 4.7010 |
| 0 | sgd | sgd_lr0.3_wd0_mom0 | not_reached | 200 | 1.0000 | 0.3954 | 6.9924 |
| 1 | sgd | sgd_lr0.1_wd0.001_mom0 | not_reached | 500 | 1.0000 | 0.4133 | 4.4437 |
| 1 | sgd | sgd_lr0.1_wd0_mom0 | not_reached | 400 | 1.0000 | 0.4133 | 6.0027 |
| 1 | sgd | sgd_lr0.3_wd0.001_mom0 | not_reached | 200 | 1.0000 | 0.4153 | 4.4355 |
| 1 | sgd | sgd_lr0.3_wd0_mom0 | not_reached | 200 | 1.0000 | 0.4133 | 6.2860 |

## Runtime And Memory

- Full run executed `24` trajectories with `0` nonfinite terminations.
- Max observed CUDA allocation was `74.82` MB against the `<= 2048` MB cap; max RSS was `1350.04` MB.
- Artifact directory: `/workspace/research/cycle-slow-gradient-filter-probe/artifacts/C36_slow_gradient_filter_probe_20260501T050000Z`.

## Validation Commands

```bash
uv run --with torch --with numpy python -m py_compile /workspace/research/cycle-slow-gradient-filter-probe/slow_gradient_filter_probe.py
uv run --with torch --with numpy python /workspace/research/cycle-slow-gradient-filter-probe/slow_gradient_filter_probe.py --smoke --device cuda --torch-threads 2 --report-path /workspace/research/cycle-slow-gradient-filter-probe/C36_smoke.md --run-id C36_slow_filter_smoke_20260501T000000Z
uv run --with torch --with numpy python /workspace/research/cycle-slow-gradient-filter-probe/slow_gradient_filter_probe.py --device cuda --torch-threads 2 --run-id C36_slow_gradient_filter_probe_20260501T050000Z --report-path /workspace/reports/C36_slow_gradient_filter_probe.md
```

## Negative And Null Findings

- The default run is a tiny modular arithmetic probe, not a broad cached-vision early-AUC claim.
- Any filter row that does not pass the gate should be interpreted as regime-specific negative/neutral evidence for this setup, not as a disproof of Grokfast-style filtering in larger grokking regimes.

## Recommendation

Archive this C36 run as a regime-specific negative/neutral probe. The filtered AdamW row can trigger delayed generalization in this task, but it did not beat the tuned AdamW control on threshold step and had worse final validation loss/accuracy. A follow-up should only be promoted if it tests a broader Grokfast hyperparameter schedule or a task where AdamW does not already cross the threshold quickly.

## Review Notes

- Self-review found no blocking tensor-shape, dtype, device, leakage, or nonfinite-handling issue in the local probe implementation.
- Residual risk: the filter was only tested as `grad + lambda*EMA(grad)` on top of AdamW, not as a moving-average replacement or SGD-filter variant.

## Artifacts

- `config_results_csv`: `/workspace/research/cycle-slow-gradient-filter-probe/artifacts/C36_slow_gradient_filter_probe_20260501T050000Z/config_results.csv` (5458 bytes)
- `aggregate_csv`: `/workspace/research/cycle-slow-gradient-filter-probe/artifacts/C36_slow_gradient_filter_probe_20260501T050000Z/aggregate.csv` (2039 bytes)
- `eval_curves_csv`: `/workspace/research/cycle-slow-gradient-filter-probe/artifacts/C36_slow_gradient_filter_probe_20260501T050000Z/eval_curves.csv` (142347 bytes)
- `summary_json`: `/workspace/research/cycle-slow-gradient-filter-probe/artifacts/C36_slow_gradient_filter_probe_20260501T050000Z/summary.json` (29834 bytes)
- `events_jsonl`: `/workspace/research/cycle-slow-gradient-filter-probe/artifacts/C36_slow_gradient_filter_probe_20260501T050000Z/events.jsonl` (629120 bytes)

## Limitations

- This is a cheap local probe with a small transformer and two seeds by default; seed variance remains material.
- The task may be only a delayed-generalization proxy if validation threshold is not reached after train memorization within the budget.
- Hyperparameter grids are compact and can miss stronger AdamW, SGD, or filter settings.
- Only single-GPU/CPU execution was validated; no distributed, mixed precision, or full grokking benchmark coverage is claimed.
