# C2 Broader Static Real-Gradient Trace: `C2_broader_static_real_gradient_trace_20260501T043000Z`

## Summary

This CPU-only diagnostic trained a small CNN/MLP only to collect real gradient traces. Adam/SGD was used only as the gradient source; no Oja optimizer training or convergence comparison is claimed.

Broader-trace gate pass: **False**. overall definite-label balanced accuracy 0.34579439252336447 < 0.80; lazy-SVD mandatory-refresh balanced accuracy 0.29365079365079366 < 0.80

## Method

- Dataset: `/data/vision/fashion_mnist` train split, read-only under `/data`.
- Model: four convolution weights plus three linear weights, giving seven eligible matrix tensors.
- Trace optimizer: `adam`, lr `0.001`; optimizer is logging-only gradient source.
- Device: `cpu`; steps `180` / `180`; batch size `64`.
- C3 defaults/config: energy `0.85`, residual `0.4`, kmax `8`, rho `0.04`, beta `0.95`.
- SVD windows: rolling window `32`, period `20`, rank `8`.
- Modes: raw flattened gradients and row-normalized gradients for each eligible matrix tensor.
- Log: `/workspace/logs/C2_C2_broader_static_real_gradient_trace_20260501T043000Z.jsonl`
- Metrics JSON: `/workspace/research/cycle-oja-optimizer-probes/C2_broader_static_real_gradient_trace_20260501T043000Z_metrics.json`
- Factor artifact: `/workspace/research/cycle-oja-optimizer-probes/C2_broader_static_real_gradient_trace_20260501T043000Z_factors.pt`

## Aggregate Metrics

| Scope | Snapshots | Definite-label bal. acc. | False-use | False-skip | Rank MAE | Energy err. | Spearman r90 | Lazy bal. acc. | Lazy false-use | Lazy false-skip | Mandatory refresh |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 126 | 0.3458 | 0 | 47 | 3.476 | 0.5033 | 0.224 | 0.2937 | 0 | 89 | 126 |
| raw | 63 | 0.381 | 0 | 28 | 3.937 | 0.4713 | 0.2094 | 0.381 | 0 | 39 | 63 |
| row_norm | 63 | 0.2955 | 0 | 19 | 3.016 | 0.5353 | n/a | 0.2063 | 0 | 50 | 63 |

## Per Tensor And Mode

| Tensor | Mode | Snapshots | Definite-label bal. acc. | False-use | False-skip | Rank MAE | Energy err. | Spearman r90 | Lazy bal. acc. | Mandatory refresh | Oja/SVD dist. | Oja wall (s) | SVD wall (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| conv1.weight | raw | 9 | 0.7778 | 0 | 0 | 3.778 | 0.1694 | 0.3015 | 0.7778 | 9 | 0.7629 | 0.02225 | 0.003088 |
| conv1.weight | row_norm | 9 | 0.6667 | 0 | 1 | 4.889 | 0.332 | n/a | 0.6667 | 9 | 0.8053 | 0.00925 | 0.002376 |
| conv2.weight | raw | 9 | 0.6667 | 0 | 2 | 3.889 | 0.2944 | n/a | 0.6667 | 9 | 0.8773 | 0.01013 | 0.002588 |
| conv2.weight | row_norm | 9 | 0.2222 | 0 | 3 | 3.778 | 0.4254 | n/a | 0.2222 | 9 | 0.8752 | 0.009626 | 0.002547 |
| conv3.weight | raw | 9 | 0.5556 | 0 | 3 | 5.222 | 0.3887 | n/a | 0.5556 | 9 | 0.8883 | 0.01196 | 0.002964 |
| conv3.weight | row_norm | 9 | 0.2222 | 0 | 4 | 2 | 0.5011 | n/a | 0.2222 | 9 | 0.8806 | 0.01145 | 0.002927 |
| conv4.weight | raw | 9 | 0.5556 | 0 | 2 | 4.111 | 0.3412 | n/a | 0.5556 | 9 | 0.8358 | 0.007667 | 0.002262 |
| conv4.weight | row_norm | 9 | 0.3333 | 0 | 3 | 1.889 | 0.4658 | n/a | 0.3333 | 9 | 0.8416 | 0.007481 | 0.002244 |
| fc1.weight | raw | 9 | 0 | 0 | 8 | 3.444 | 0.774 | n/a | 0 | 9 | 0.9456 | 0.1049 | 0.02012 |
| fc1.weight | row_norm | 9 | n/a | 0 | 0 | 4.556 | 0.7064 | n/a | 0 | 9 | 0.9786 | 0.1053 | 0.02142 |
| fc2.weight | raw | 9 | 0 | 0 | 7 | 3.556 | 0.7143 | n/a | 0 | 9 | 0.9048 | 0.01475 | 0.003329 |
| fc2.weight | row_norm | 9 | 0 | 0 | 2 | 3.444 | 0.6675 | n/a | 0 | 9 | 0.9331 | 0.01248 | 0.003186 |
| fc3.weight | raw | 9 | 0.1111 | 0 | 6 | 3.556 | 0.6173 | n/a | 0.1111 | 9 | 0.8202 | 0.007946 | 0.002399 |
| fc3.weight | row_norm | 9 | 0 | 0 | 6 | 0.5556 | 0.6486 | n/a | 0 | 9 | 0.86 | 0.007674 | 0.002331 |

## Lazy-SVD Exactness

The factor artifact stores top-k SVD and Oja bases/eigenvalues per snapshot, not raw gradient windows. Adjacent and reference SVD projector similarities in the JSON are computed exactly from those SVD bases.

## Baselines

- Overall always-skip lazy balanced accuracy: `0`.
- Overall always-use lazy balanced accuracy: `1`.
- Overall random same-rate lazy balanced accuracy: `0.3175`.

## Runtime And Artifact Size

- Wall time: `2.181` sec; stopped for budget: `False`.
- Peak RSS: `930.2` MB.
- Metrics JSON size: `287075` bytes.
- Factor artifact size: `64077153` bytes.
- Eligible tensor minimum met: `True` (7 / 6).

## Next Gate Recommendation

**stop_or_revise_static_trace_diagnostic**: overall definite-label balanced accuracy 0.34579439252336447 < 0.80; lazy-SVD mandatory-refresh balanced accuracy 0.29365079365079366 < 0.80
