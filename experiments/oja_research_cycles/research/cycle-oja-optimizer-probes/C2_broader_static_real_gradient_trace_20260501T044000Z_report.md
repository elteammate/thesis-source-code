# C2 Broader Static Real-Gradient Trace: `C2_broader_static_real_gradient_trace_20260501T044000Z`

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
- Log: `/workspace/research/cycle-oja-optimizer-probes/logs/C2_C2_broader_static_real_gradient_trace_20260501T044000Z.jsonl`
- Metrics JSON: `/workspace/research/cycle-oja-optimizer-probes/C2_broader_static_real_gradient_trace_20260501T044000Z_metrics.json`
- Factor artifact: `/workspace/research/cycle-oja-optimizer-probes/C2_broader_static_real_gradient_trace_20260501T044000Z_factors.pt`

## Aggregate Metrics

| Scope | Snapshots | Definite-label bal. acc. | False-use | False-skip | Rank MAE | Energy err. | Spearman r90 | Lazy bal. acc. | Lazy false-use | Lazy false-skip | Mandatory refresh |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 126 | 0.3458 | 0 | 47 | 3.476 | 0.5033 | 0.224 | 0.2937 | 0 | 89 | 126 |
| raw | 63 | 0.381 | 0 | 28 | 3.937 | 0.4713 | 0.2094 | 0.381 | 0 | 39 | 63 |
| row_norm | 63 | 0.2955 | 0 | 19 | 3.016 | 0.5353 | n/a | 0.2063 | 0 | 50 | 63 |

## Per Tensor And Mode

| Tensor | Mode | Snapshots | Definite-label bal. acc. | False-use | False-skip | Rank MAE | Energy err. | Spearman r90 | Lazy bal. acc. | Mandatory refresh | Oja/SVD dist. | Oja wall (s) | SVD wall (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| conv1.weight | raw | 9 | 0.7778 | 0 | 0 | 3.778 | 0.1694 | 0.3015 | 0.7778 | 9 | 0.7629 | 0.02082 | 0.00316 |
| conv1.weight | row_norm | 9 | 0.6667 | 0 | 1 | 4.889 | 0.332 | n/a | 0.6667 | 9 | 0.8053 | 0.008798 | 0.002283 |
| conv2.weight | raw | 9 | 0.6667 | 0 | 2 | 3.889 | 0.2944 | n/a | 0.6667 | 9 | 0.8773 | 0.009941 | 0.0025 |
| conv2.weight | row_norm | 9 | 0.2222 | 0 | 3 | 3.778 | 0.4254 | n/a | 0.2222 | 9 | 0.8752 | 0.009265 | 0.002543 |
| conv3.weight | raw | 9 | 0.5556 | 0 | 3 | 5.222 | 0.3887 | n/a | 0.5556 | 9 | 0.8883 | 0.01151 | 0.0029 |
| conv3.weight | row_norm | 9 | 0.2222 | 0 | 4 | 2 | 0.5011 | n/a | 0.2222 | 9 | 0.8806 | 0.01111 | 0.002875 |
| conv4.weight | raw | 9 | 0.5556 | 0 | 2 | 4.111 | 0.3412 | n/a | 0.5556 | 9 | 0.8358 | 0.007303 | 0.002196 |
| conv4.weight | row_norm | 9 | 0.3333 | 0 | 3 | 1.889 | 0.4658 | n/a | 0.3333 | 9 | 0.8416 | 0.007181 | 0.002206 |
| fc1.weight | raw | 9 | 0 | 0 | 8 | 3.444 | 0.774 | n/a | 0 | 9 | 0.9456 | 0.1006 | 0.02 |
| fc1.weight | row_norm | 9 | n/a | 0 | 0 | 4.556 | 0.7064 | n/a | 0 | 9 | 0.9786 | 0.1011 | 0.02305 |
| fc2.weight | raw | 9 | 0 | 0 | 7 | 3.556 | 0.7143 | n/a | 0 | 9 | 0.9048 | 0.0141 | 0.00348 |
| fc2.weight | row_norm | 9 | 0 | 0 | 2 | 3.444 | 0.6675 | n/a | 0 | 9 | 0.9331 | 0.01204 | 0.003158 |
| fc3.weight | raw | 9 | 0.1111 | 0 | 6 | 3.556 | 0.6173 | n/a | 0.1111 | 9 | 0.8202 | 0.007584 | 0.002341 |
| fc3.weight | row_norm | 9 | 0 | 0 | 6 | 0.5556 | 0.6486 | n/a | 0 | 9 | 0.86 | 0.007318 | 0.002283 |

## Lazy-SVD Exactness

The factor artifact stores top-k SVD and Oja bases/eigenvalues per snapshot, not raw gradient windows. Adjacent and reference SVD projector similarities in the JSON are computed exactly from those SVD bases.

## Baselines

- Overall always-skip lazy balanced accuracy: `0`.
- Overall always-use lazy balanced accuracy: `1`.
- Overall random same-rate lazy balanced accuracy: `0.3175`.

## Runtime And Artifact Size

- Wall time: `2.09` sec; stopped for budget: `False`.
- Peak RSS: `932.8` MB.
- Metrics JSON size: `287119` bytes.
- Factor artifact size: `64077153` bytes.
- Eligible tensor minimum met: `True` (7 / 6).

## Next Gate Recommendation

**stop_or_revise_static_trace_diagnostic**: overall definite-label balanced accuracy 0.34579439252336447 < 0.80; lazy-SVD mandatory-refresh balanced accuracy 0.29365079365079366 < 0.80
