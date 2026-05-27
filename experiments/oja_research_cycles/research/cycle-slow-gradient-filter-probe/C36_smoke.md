# C36 Slow-Gradient Filter Probe

## Summary

Decision: **archive_negative_or_neutral**. On a tiny modular `add` delayed-generalization probe, the best Grokfast-style EMA gradient filter had a `1.000x` mean penalized threshold-step ratio versus the best AdamW/SGD control. The gate required at least `2x` faster threshold crossing with no worse final validation loss/generalization, so this run is archived as negative/neutral unless the decision is `promote_for_review`.

## Method

- Run ID: `C36_slow_filter_smoke_20260501T000000Z`
- Command: `uv run --with torch --with numpy python /workspace/research/cycle-slow-gradient-filter-probe/slow_gradient_filter_probe.py --smoke --device cuda --torch-threads 2 --report-path /workspace/research/cycle-slow-gradient-filter-probe/C36_smoke.md --run-id C36_slow_filter_smoke_20260501T000000Z`
- Device: `cuda`; torch threads: `2`
- Runtime: `2.42` sec
- Task: modular `add` mod `41` with train fraction `0.4`; seeds `0`
- Model: tiny transformer, `d_model=64`, `depth=2`, `heads=4`, `dropout=0.0`
- Budget: `30` optimizer steps, eval every `10` steps, batch `full_train`
- Threshold: validation accuracy >= `0.9`; train memorization marker: train accuracy >= `0.99`
- Slow-gradient filter: per-parameter EMA `m_slow = alpha*m_slow + (1-alpha)*grad`; after warmup, optimizer sees `grad + lambda*m_slow`.
- Gate: slow-gradient filter must reach validation/generalization threshold at least 2x sooner than best AdamW/SGD control without worse final loss/generalization.

## Gate Components

- Best control: `adamw_lr0.003_wd0.1`; mean penalized threshold `40.0`; final val loss `3.9515`; final val acc `0.3786`.
- Best filter: `grokfast_ema_baseadamw_lr0.003_wd0.1_a0.98_l2_warm100`; mean penalized threshold `40.0`; final val loss `3.9515`; final val acc `0.3786`.
- Checks: speed_ok=`False`, final_loss_ok=`True`, final_acc_ok=`True`, reach_ok=`True`.

## Aggregate Results

| family | config | reach | mean penalized threshold | final val loss | final val acc | nonfinite | state bytes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| grokfast_ema | grokfast_ema_baseadamw_lr0.001_wd0.1_a0.98_l2_warm100 | 0/1 | 40.0 | 4.3735 | 0.0268 | 0 | 1266276 |
| grokfast_ema | grokfast_ema_baseadamw_lr0.001_wd1_a0.98_l2_warm100 | 0/1 | 40.0 | 4.3487 | 0.0198 | 0 | 1266276 |
| grokfast_ema | grokfast_ema_baseadamw_lr0.003_wd0.1_a0.98_l2_warm100 | 0/1 | 40.0 | 3.9515 | 0.3786 | 0 | 1266276 |
| grokfast_ema | grokfast_ema_baseadamw_lr0.003_wd1_a0.98_l2_warm100 | 0/1 | 40.0 | 3.8895 | 0.3568 | 0 | 1266276 |
| adamw | adamw_lr0.001_wd0.1 | 0/1 | 40.0 | 4.3735 | 0.0268 | 0 | 844224 |
| adamw | adamw_lr0.001_wd1 | 0/1 | 40.0 | 4.3487 | 0.0198 | 0 | 844224 |
| adamw | adamw_lr0.003_wd0.1 | 0/1 | 40.0 | 3.9515 | 0.3786 | 0 | 844224 |
| adamw | adamw_lr0.003_wd1 | 0/1 | 40.0 | 3.8895 | 0.3568 | 0 | 844224 |
| sgd | sgd_lr0.1_wd0.001_mom0 | 0/1 | 40.0 | 3.9477 | 0.0139 | 0 | 0 |
| sgd | sgd_lr0.1_wd0_mom0 | 0/1 | 40.0 | 3.9495 | 0.0129 | 0 | 0 |
| sgd | sgd_lr0.3_wd0.001_mom0 | 0/1 | 40.0 | 4.1878 | 0.0109 | 0 | 0 |
| sgd | sgd_lr0.3_wd0_mom0 | 0/1 | 40.0 | 4.1969 | 0.0109 | 0 | 0 |

## Per-Seed Metrics

| seed | family | config | threshold | train mem | final train acc | final val acc | val loss |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | adamw | adamw_lr0.001_wd0.1 | not_reached | not_reached | 0.3586 | 0.0268 | 4.3735 |
| 0 | adamw | adamw_lr0.001_wd1 | not_reached | not_reached | 0.3423 | 0.0198 | 4.3487 |
| 0 | adamw | adamw_lr0.003_wd0.1 | not_reached | not_reached | 0.9762 | 0.3786 | 3.9515 |
| 0 | adamw | adamw_lr0.003_wd1 | not_reached | not_reached | 0.9420 | 0.3568 | 3.8895 |
| 0 | grokfast_ema | grokfast_ema_baseadamw_lr0.001_wd0.1_a0.98_l2_warm100 | not_reached | not_reached | 0.3586 | 0.0268 | 4.3735 |
| 0 | grokfast_ema | grokfast_ema_baseadamw_lr0.001_wd1_a0.98_l2_warm100 | not_reached | not_reached | 0.3423 | 0.0198 | 4.3487 |
| 0 | grokfast_ema | grokfast_ema_baseadamw_lr0.003_wd0.1_a0.98_l2_warm100 | not_reached | not_reached | 0.9762 | 0.3786 | 3.9515 |
| 0 | grokfast_ema | grokfast_ema_baseadamw_lr0.003_wd1_a0.98_l2_warm100 | not_reached | not_reached | 0.9420 | 0.3568 | 3.8895 |
| 0 | sgd | sgd_lr0.1_wd0.001_mom0 | not_reached | not_reached | 0.0551 | 0.0139 | 3.9477 |
| 0 | sgd | sgd_lr0.1_wd0_mom0 | not_reached | not_reached | 0.0551 | 0.0129 | 3.9495 |
| 0 | sgd | sgd_lr0.3_wd0.001_mom0 | not_reached | not_reached | 0.1503 | 0.0109 | 4.1878 |
| 0 | sgd | sgd_lr0.3_wd0_mom0 | not_reached | not_reached | 0.1518 | 0.0109 | 4.1969 |

## Runtime And Memory

- Full run executed `12` trajectories with `0` nonfinite terminations.
- Max observed CUDA allocation was `74.82` MB against the `<= 2048` MB cap; max RSS was `1349.58` MB.
- Artifact directory: `/workspace/research/cycle-slow-gradient-filter-probe/artifacts/C36_slow_filter_smoke_20260501T000000Z`.

## Validation Commands

```bash
uv run --with torch --with numpy python -m py_compile /workspace/research/cycle-slow-gradient-filter-probe/slow_gradient_filter_probe.py
uv run --with torch --with numpy python /workspace/research/cycle-slow-gradient-filter-probe/slow_gradient_filter_probe.py --smoke --device cuda --torch-threads 2 --report-path /workspace/research/cycle-slow-gradient-filter-probe/C36_smoke.md --run-id C36_slow_filter_smoke_20260501T000000Z
uv run --with torch --with numpy python /workspace/research/cycle-slow-gradient-filter-probe/slow_gradient_filter_probe.py --smoke --device cuda --torch-threads 2 --report-path /workspace/research/cycle-slow-gradient-filter-probe/C36_smoke.md --run-id C36_slow_filter_smoke_20260501T000000Z
```

## Negative And Null Findings

- The default run is a tiny modular arithmetic probe, not a broad cached-vision early-AUC claim.
- Any filter row that does not pass the gate should be interpreted as regime-specific negative/neutral evidence for this setup, not as a disproof of Grokfast-style filtering in larger grokking regimes.

## Artifacts

- `config_results_csv`: `/workspace/research/cycle-slow-gradient-filter-probe/artifacts/C36_slow_filter_smoke_20260501T000000Z/config_results.csv` (3051 bytes)
- `aggregate_csv`: `/workspace/research/cycle-slow-gradient-filter-probe/artifacts/C36_slow_filter_smoke_20260501T000000Z/aggregate.csv` (2221 bytes)
- `eval_curves_csv`: `/workspace/research/cycle-slow-gradient-filter-probe/artifacts/C36_slow_filter_smoke_20260501T000000Z/eval_curves.csv` (6213 bytes)
- `summary_json`: `/workspace/research/cycle-slow-gradient-filter-probe/artifacts/C36_slow_filter_smoke_20260501T000000Z/summary.json` (19864 bytes)
- `events_jsonl`: `/workspace/research/cycle-slow-gradient-filter-probe/artifacts/C36_slow_filter_smoke_20260501T000000Z/events.jsonl` (33730 bytes)

## Limitations

- This is a cheap local probe with a small transformer and two seeds by default; seed variance remains material.
- The task may be only a delayed-generalization proxy if validation threshold is not reached after train memorization within the budget.
- Hyperparameter grids are compact and can miss stronger AdamW, SGD, or filter settings.
- Only single-GPU/CPU execution was validated; no distributed, mixed precision, or full grokking benchmark coverage is claimed.
