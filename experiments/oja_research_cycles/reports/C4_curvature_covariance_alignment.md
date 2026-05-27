# C4 Curvature-Covariance Alignment Audit

## Summary

This cheap diagnostic tests whether gradient-covariance top modes align with exact block-Hessian top modes in a tiny Fashion-MNIST CNN. It is a CPU single-seed audit for direction quality, not an optimizer or convergence claim.

Recommendation: **stop**. no tensor had stable overlap >=0.7 across phases with covariance-projected steps beating raw and diagonal baselines

## Method

- Run ID: `C4_curvature_covariance_audit_20260501T031500Z`.
- Command: `uv run python /workspace/research/cycle-curvature-covariance-alignment/curvature_covariance_audit.py --run-id C4_curvature_covariance_audit_20260501T031500Z --dataset-limit 4096 --train-steps 70 --phase-steps 10,70 --grad-window 14 --lanczos-steps 10 --topk 3 --hessian-batch-size 64 --eval-batch-size 128 --selected-tensors conv4.weight,fc2.weight,fc3.weight --torch-num-threads 4`.
- Dataset: `/data/vision/fashion_mnist` train split, local `/data` copy.
- Model: tiny CNN/MLP hybrid with selected tensors `conv4.weight`, `fc2.weight`, `fc3.weight`.
- Phases: checkpoints at optimizer steps `10, 70`.
- Gradient covariance: uncentered SVD of `14` minibatch gradients, top-k `3`.
- Curvature: exact selected-block Hessian-vector products on one `64`-example batch, Lanczos steps `10`.
- Step probe: same-norm perturbations with norm `0.001 * max(||param||, 1)` on a held-out audit batch.
- Device: `cpu`; CPU-only: `True`.

## Aggregate Results

| Scope | Rows | Mean overlap | Min overlap | Cov Rayleigh | Curv Rayleigh | Cov step dL | Curv step dL | Raw dL | Diag dL | Random mean dL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 6 | 0.6466 | 0.2153 | 48.25 | 57.3 | -0.002944 | -0.002519 | -0.003525 | -0.002697 | -0.0002762 |

## Per Tensor Summary

| Tensor | Phases | Mean overlap | Min overlap | Stable >=0.7 | Cov dL | Curv dL | Raw dL | Diag dL | Cov beats raw+diag |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| conv4.weight | 2 | 0.8525 | 0.7547 | True | -0.000114 | -0.0001347 | -0.0001978 | -0.0001465 | False |
| fc2.weight | 2 | 0.663 | 0.6422 | False | -0.004642 | -0.004695 | -0.005361 | -0.004319 | False |
| fc3.weight | 2 | 0.4242 | 0.2153 | False | -0.004075 | -0.002726 | -0.005018 | -0.003625 | False |

## Per Phase And Layer

| Phase | Step | Tensor | Dim | Overlap | Cov Rayleigh | Curv Rayleigh | Ratio | Cov dL | Curv dL | Raw dL | Diag dL | Random mean dL |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| step_10 | 10 | conv4.weight | 100 | 0.7547 | 9.499e-05 | 0.0001044 | 0.9099 | -7.868e-06 | -7.868e-06 | -7.868e-06 | -4.768e-06 | -1.192e-06 |
| step_10 | 10 | fc2.weight | 1152 | 0.6422 | 0.01615 | 0.02124 | 0.7603 | -7.129e-05 | -7.415e-05 | -8.535e-05 | -6.866e-05 | -3.04e-06 |
| step_10 | 10 | fc3.weight | 240 | 0.2153 | 0.01169 | 0.01353 | 0.8641 | -3.886e-05 | -8.345e-06 | -5.507e-05 | -4.101e-05 | -4.649e-06 |
| step_70 | 70 | conv4.weight | 100 | 0.9504 | 1.071 | 1.126 | 0.9516 | -0.0002202 | -0.0002616 | -0.0003877 | -0.0002882 | -6.88e-05 |
| step_70 | 70 | fc2.weight | 1152 | 0.6839 | 125 | 147.6 | 0.8471 | -0.009212 | -0.009316 | -0.01064 | -0.008569 | -0.0005296 |
| step_70 | 70 | fc3.weight | 240 | 0.6331 | 163.4 | 195.1 | 0.8377 | -0.008112 | -0.005444 | -0.00998 | -0.007208 | -0.00105 |

## Negative And Null Findings

- Low or unstable overlap is sufficient to reject the C4 go rule even when a single projected step happens to reduce loss.
- Loss-step probes are local finite perturbations on one audit batch. They diagnose directional usefulness at each checkpoint only.

## Runtime And Artifacts

- Wall time: `1.695` sec.
- Peak RSS: `850.5` MB.
- GPU peak memory: `0` MB (`0` means no CUDA allocation was used).
- Metrics JSON: `/workspace/research/cycle-curvature-covariance-alignment/C4_curvature_covariance_audit_20260501T031500Z_metrics.json`.
- JSONL log: `/workspace/research/cycle-curvature-covariance-alignment/logs/C4_curvature_covariance_audit_20260501T031500Z.jsonl`.
- Report copy: `/workspace/research/cycle-curvature-covariance-alignment/C4_curvature_covariance_audit_20260501T031500Z_report.md`.
- Main report: `/workspace/reports/C4_curvature_covariance_alignment.md`.

## Limitations

- Single seed, tiny Fashion-MNIST model, two phases, and selected tensors only.
- Curvature is the exact block Hessian for the selected tensor on one minibatch, not the full-model Hessian and not a multi-batch GGN average.
- The Hessian may include negative-curvature effects from the network; Lanczos uses the largest algebraic eigenvectors.
- The audit does not validate Oja optimizer convergence, GPU behavior, or distributed behavior.
