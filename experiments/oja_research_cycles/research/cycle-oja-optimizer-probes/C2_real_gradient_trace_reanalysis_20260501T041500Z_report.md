# C2 Real-Gradient Trace Offline Reanalysis: C2_real_gradient_trace_reanalysis_20260501T041500Z

## Scope

No new training, dataset access, or GPU work was performed. This reanalysis reads the saved C2 real-gradient trace metrics only.

## Thresholds

- C3 defaults: energy threshold `0.85`, residual threshold `0.4`, kmax `8`, rho `0.04`, beta `0.95`.
- Prior raw threshold comparison: energy threshold `0.8`.

## Aggregate Metrics

| Run | Oja lr | Scale | Original agreement | C3 bal. acc. | C3 false-use | C3 false-skip | Lazy distance bal. acc. | Lazy change-proxy bal. acc. | Lazy false-use | Lazy false-skip | Oja wall (s) | SVD wall (s) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C2_real_gradient_oja_trace_20260501T031500Z | 0.2000 | None | 0.5000 | 0.6000 | 0/20 | 12/20 | 0.1500 | 0.5657 | 0/20 | 17/20 | 0.2377 | 0.2597 |
| C2_real_gradient_oja_trace_oja_lr1_20260501T032000Z | 1.0000 | None | 0.7500 | 0.6667 | 1/20 | 7/20 | 0.4500 | 0.4583 | 0/20 | 11/20 | 0.1874 | 0.2191 |
| C2_real_gradient_oja_trace_raw_20260501T033000Z | 0.2000 | none | 0.5500 | 0.6333 | 0/20 | 11/20 | 0.2000 | 0.5202 | 0/20 | 16/20 | 0.1712 | 0.1852 |

## Per-Layer Diagnostics

| Run | Tensor | C3 bal. acc. | Prior80 bal. acc. | Lazy distance bal. acc. | Lazy change-proxy bal. acc. | Spectrum cosine | Rank MAE | Captured-energy diff | Oja state bytes | SVD window bytes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C2_real_gradient_oja_trace_20260501T031500Z | fc1.weight | 0.5000 | 1.0000 | 0.0000 | 0.5000 | 0.8636 | 7.3000 | 0.5217 | 1605668 | 8028192 |
| C2_real_gradient_oja_trace_20260501T031500Z | fc2.weight | 0.3000 | 0.0000 | 0.3000 | 0.3750 | 0.7734 | 2.4000 | 0.5222 | 20516 | 102432 |
| C2_real_gradient_oja_trace_oja_lr1_20260501T032000Z | fc1.weight | 0.4000 | 1.0000 | 0.1000 | 0.5833 | 0.8211 | 7.3000 | 0.3331 | 1605668 | 8028192 |
| C2_real_gradient_oja_trace_oja_lr1_20260501T032000Z | fc2.weight | 0.8000 | 0.5000 | 0.8000 | 0.3333 | 0.8550 | 2.4000 | 0.1725 | 20516 | 102432 |
| C2_real_gradient_oja_trace_raw_20260501T033000Z | fc1.weight | 0.5000 | 1.0000 | 0.0000 | 0.5000 | 0.7639 | 7.3000 | 0.5078 | 1605668 | 8028192 |
| C2_real_gradient_oja_trace_raw_20260501T033000Z | fc2.weight | 0.4000 | 0.1000 | 0.4000 | 0.1250 | 0.8714 | 2.4000 | 0.3623 | 20516 | 102432 |

## Lazy-SVD Label Limitation

Artifacts contain Oja-vs-current-SVD overlap/distance scalars, but not SVD bases; snapshot-to-snapshot projector change is therefore reported only as a scalar-overlap proxy.

## Decision

- Gate pass: `False`.
- Best run: `C2_real_gradient_oja_trace_oja_lr1_20260501T032000Z`.
- fc2 miss fixed: `True`.
- Recommendation: `stop_real_gradient_diagnostic_or_collect_broader_traces`.
- Reasons:
  - best C3 balanced accuracy 0.6666666666666667 is below 0.80
  - best lazy-SVD oracle-distance balanced accuracy 0.45 is below 0.80

## Continuity

Cycle C2 remains owned by manager M2. The projected/residual, direct-vector, eigen-tail, event-triggered, and current real-gradient diagnostic branches remain stopped unless the team lead explicitly admits broader trace collection.
