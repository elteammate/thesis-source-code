# C46 Orthogonal-Gradient Order Stress

## Source / Proxy Warning

This is a proxy stress cycle inspired by Orthogonal Gradients for Streaming Video. It is not a CVPR streaming-video reproduction and does not test the paper's video models, data stream, augmentations, or full training recipe.

Run ID: `C46_orthogonal_gradient_order_stress_20260501T051100Z`

## Commands

```bash
uv run python -m py_compile /workspace/research/cycle-orthogonal-gradient-order-stress/orthogonal_gradient_order_stress_probe.py
uv run python /workspace/research/cycle-orthogonal-gradient-order-stress/orthogonal_gradient_order_stress_probe.py run --smoke --tasks mnist,fashion_mnist --order-modes shuffled_iid,sorted_label --seeds 0,1,2 --device auto --output-dir /workspace/research/cycle-orthogonal-gradient-order-stress/artifacts/C46_smoke_compile
uv run python /workspace/research/cycle-orthogonal-gradient-order-stress/orthogonal_gradient_order_stress_probe.py run --run-id C46_orthogonal_gradient_order_stress_20260501T051100Z --tasks mnist,fashion_mnist --order-modes shuffled_iid,sorted_label --seeds 0,1,2 --device auto --example-budget 4096 --eval-every-examples 512 --batch-size 64 --output-dir /workspace/research/cycle-orthogonal-gradient-order-stress/artifacts/C46_orthogonal_gradient_order_stress_20260501T051100Z
uv run python /workspace/research/cycle-orthogonal-gradient-order-stress/orthogonal_gradient_order_stress_probe.py methodology-gate --output-dir /workspace/research/cycle-orthogonal-gradient-order-stress/artifacts/C46_orthogonal_gradient_order_stress_20260501T051100Z --gate-out-dir /workspace/research/cycle-orthogonal-gradient-order-stress/artifacts/C46_orthogonal_gradient_order_stress_20260501T051100Z/methodology_gate
uv run python /workspace/research/cycle-orthogonal-gradient-order-stress/orthogonal_gradient_order_stress_probe.py run --run-id C46_sklearn_digits_sanity_20260501T051400Z --tasks sklearn_digits --order-modes shuffled_iid,sorted_label --seeds 0,1,2 --device auto --example-budget 2048 --eval-every-examples 256 --batch-size 64 --output-dir /workspace/research/cycle-orthogonal-gradient-order-stress/artifacts/C46_sklearn_digits_sanity_20260501T051400Z
uv run python /workspace/research/cycle-orthogonal-gradient-order-stress/orthogonal_gradient_order_stress_probe.py methodology-gate --output-dir /workspace/research/cycle-orthogonal-gradient-order-stress/artifacts/C46_sklearn_digits_sanity_20260501T051400Z --gate-out-dir /workspace/research/cycle-orthogonal-gradient-order-stress/artifacts/C46_sklearn_digits_sanity_20260501T051400Z/methodology_gate
uv run python /workspace/research/cycle-orthogonal-gradient-order-stress/orthogonal_gradient_order_stress_probe.py report --output-dir /workspace/research/cycle-orthogonal-gradient-order-stress/artifacts/C46_orthogonal_gradient_order_stress_20260501T051100Z --methodology-dir /workspace/research/cycle-orthogonal-gradient-order-stress/artifacts/C46_orthogonal_gradient_order_stress_20260501T051100Z/methodology_gate --report-path /workspace/reports/C46_orthogonal_gradient_order_stress.md
```

## Implementation

- AdamW and C-AdamW use local AdamW m/v buffers with identical LR, WD, beta, schedule-free budget.
- C-AdamW follows the C37/C40/C43 convention: `mask = (update * grad) > 0`, rescale by `numel / kept`, zero update if no coordinates are kept, and no extra persistent state beyond AdamW m/v.
- Orthogonal-AdamW stores one full previous flattened raw gradient buffer. At each step it uses `g_proj = g - g_prev * dot(g, g_prev) / ||g_prev||^2` for AdamW m/v; the first step is unprojected. This is full flattened projection, not per-parameter projection.
- AdamW LR-multiplier control uses a task/order measured mean projection norm ratio from cheap initial gradients, then runs AdamW with `lr * ratio`.

## Gate Table

| task | order | orth AUC gain vs AdamW | orth AUC gain vs C-AdamW | loss gap vs AdamW | acc gap pp | pass |
| --- | --- | --- | --- | --- | --- | --- |
| fashion_mnist | shuffled_iid | -7.68% | -14.47% | 30.03% | -2.995 | regression=True |
| fashion_mnist | sorted_label | 0.25% | 0.39% | -0.50% | 2.018 | False |
| mnist | shuffled_iid | -1.36% | -4.59% | 7.94% | -6.413 | regression=True |
| mnist | sorted_label | 0.05% | 0.14% | -0.02% | 2.995 | False |

## Aggregate Metrics

| task | order | optimizer | early AUC | final loss | final acc | grad cos | prev bytes | persistent | transient upper | wall s | nonfinite |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fashion_mnist | shuffled_iid | adamw | 1.91925 | 1.22112 | 0.5801 | 0.4836 | 0 | 30544 | 30544 | 0.061 | 0 |
| fashion_mnist | shuffled_iid | adamw_lr_mult | 1.94379 | 1.26160 | 0.5765 | 0.4881 | 0 | 30544 | 30544 | 0.061 | 0 |
| fashion_mnist | shuffled_iid | cautious_adamw | 1.80550 | 1.07744 | 0.6217 | 0.4414 | 0 | 30544 | 45816 | 0.078 | 0 |
| fashion_mnist | shuffled_iid | orthogonal_adamw | 2.06672 | 1.58781 | 0.5501 | 0.4981 | 15272 | 45816 | 76360 | 0.067 | 0 |
| fashion_mnist | sorted_label | adamw | 2.30124 | 2.29625 | 0.1025 | 0.7576 | 0 | 30544 | 30544 | 0.060 | 0 |
| fashion_mnist | sorted_label | adamw_lr_mult | 2.29724 | 2.29188 | 0.1647 | 0.7412 | 0 | 30544 | 30544 | 0.062 | 0 |
| fashion_mnist | sorted_label | cautious_adamw | 2.30452 | 2.29575 | 0.1120 | 0.7680 | 0 | 30544 | 45816 | 0.076 | 0 |
| fashion_mnist | sorted_label | orthogonal_adamw | 2.29559 | 2.28474 | 0.1227 | 0.7427 | 15272 | 45816 | 76360 | 0.067 | 0 |
| mnist | shuffled_iid | adamw | 2.18539 | 1.85745 | 0.5368 | 0.2743 | 0 | 30544 | 30544 | 0.081 | 0 |
| mnist | shuffled_iid | adamw_lr_mult | 2.20215 | 1.92584 | 0.5173 | 0.2672 | 0 | 30544 | 30544 | 0.065 | 0 |
| mnist | shuffled_iid | cautious_adamw | 2.11774 | 1.63149 | 0.5781 | 0.2890 | 0 | 30544 | 45816 | 0.080 | 0 |
| mnist | shuffled_iid | orthogonal_adamw | 2.21505 | 2.00500 | 0.4727 | 0.2600 | 15272 | 45816 | 76360 | 0.068 | 0 |
| mnist | sorted_label | adamw | 2.30247 | 2.29973 | 0.1143 | 0.7416 | 0 | 30544 | 30544 | 0.064 | 0 |
| mnist | sorted_label | adamw_lr_mult | 2.30065 | 2.29921 | 0.1143 | 0.7222 | 0 | 30544 | 30544 | 0.062 | 0 |
| mnist | sorted_label | cautious_adamw | 2.30452 | 2.29994 | 0.1117 | 0.7501 | 0 | 30544 | 45816 | 0.079 | 0 |
| mnist | sorted_label | orthogonal_adamw | 2.30130 | 2.29917 | 0.1442 | 0.7288 | 15272 | 45816 | 76360 | 0.069 | 0 |

## sklearn_digits Sanity Sidecar

This optional sanity cell was run after the main MNIST/Fashion gate and was not used to change the main decision.

| task | order | orth AUC gain vs AdamW | orth AUC gain vs C-AdamW | loss gap vs AdamW | acc gap pp | pass |
| --- | --- | --- | --- | --- | --- | --- |
| sklearn_digits | shuffled_iid | -2.27% | -9.99% | 8.35% | -5.200 | regression=True |
| sklearn_digits | sorted_label | -0.26% | -0.58% | 0.89% | -0.836 | False |

Sidecar artifacts: `/workspace/research/cycle-orthogonal-gradient-order-stress/artifacts/C46_sklearn_digits_sanity_20260501T051400Z`.
Sidecar methodology-gate output: `/workspace/research/cycle-orthogonal-gradient-order-stress/artifacts/C46_sklearn_digits_sanity_20260501T051400Z/methodology_gate/summary.json`.

## Seed Signs

Signs are candidate minus AdamW. For final loss and early AUC, `-` is better; for accuracy, `+` is better.

| task | order | optimizer | loss signs | acc signs | early AUC signs |
| --- | --- | --- | --- | --- | --- |
| fashion_mnist | shuffled_iid | orthogonal_adamw | +++ | --- | +++ |
| fashion_mnist | sorted_label | orthogonal_adamw | --- | +-+ | --- |
| mnist | shuffled_iid | orthogonal_adamw | +++ | --- | +++ |
| mnist | sorted_label | orthogonal_adamw | --- | +-- | --+ |

## Methodology Gate

Methodology-gate output path: `/workspace/research/cycle-orthogonal-gradient-order-stress/artifacts/C46_orthogonal_gradient_order_stress_20260501T051100Z/methodology_gate/summary.json`
Command capture: `/workspace/research/cycle-orthogonal-gradient-order-stress/artifacts/C46_orthogonal_gradient_order_stress_20260501T051100Z/methodology_gate/methodology_gate_command.json`

## Changed Files

- `/workspace/research/cycle-orthogonal-gradient-order-stress/orthogonal_gradient_order_stress_probe.py`
- `/workspace/reports/C46_orthogonal_gradient_order_stress.md`

## Recommendation

Recommend stop/archive or revise narrowly; this proxy did not satisfy the required C46 follow-up gate.

## Limitations

- Cached MNIST/Fashion-MNIST tiny CNNs are only a local stress proxy, not streaming video.
- The run uses a compact fixed LR/WD budget and three seeds; it can expose order sensitivity but cannot establish broad optimizer quality.
- Transient memory is a proxy upper bound from tensor sizes, not an allocator peak profile.
- The methodology gate is generic optimizer-probe tooling; C46's decisive gate is the stricter correlated-order no-harm rule above.
- CUDA smoke/full image runs used fixed seeds with `torch.use_deterministic_algorithms(..., warn_only=True)` because `adaptive_avg_pool2d_backward_cuda` lacks a deterministic implementation in this environment.
