# C5 Adam Momentum Compression Probe

## Summary

This fast-lane probe tested Adam first-moment compression, not Oja. The result is **stop for the naive variants tested**: all compressed variants missed the user gate of matrix-layer update cosine `>=0.98`, final loss within `1%` of Adam, and at least `30%` optimizer-state reduction. The most informative outcome is that rank-16 SVD preserved the first-moment tensor itself almost exactly (`0.9999` mean first-moment cosine) but still failed update cosine (`0.1174`) because small reconstruction components were amplified by Adam's elementwise second-moment denominator.

## Plan Summary

- Train a tiny MLP from identical initialization for full Adam and compressed first-moment variants.
- Use deterministic CPU execution and identical mini-batch order per variant.
- Retain Adam's dense second moment in all compressed variants; compress only matrix-layer first moments.
- Compare each compressed variant's parameter update to a shadow full-Adam update computed from the same gradients and second-moment state.
- Report per-matrix-layer update cosines, final loss/accuracy/AUC, optimizer-state accounting, wall time, and nonfinite status.

## Changed Paths

- `/workspace/research/cycle-adam-momentum-compression/adam_momentum_compression_probe.py`
- `/workspace/reports/C5_adam_momentum_compression.md`

## Commands Run

```bash
uv run python /workspace/research/cycle-adam-momentum-compression/adam_momentum_compression_probe.py --output-dir /workspace/research/cycle-adam-momentum-compression/logs
```

Stopped after ~44 seconds because MNIST download was too slow for the fast-lane budget. The final run used the local sklearn handwritten-digits fallback:

```bash
uv run python /workspace/research/cycle-adam-momentum-compression/adam_momentum_compression_probe.py --output-dir /workspace/research/cycle-adam-momentum-compression/logs --dataset sklearn_digits
uv run python -m py_compile /workspace/research/cycle-adam-momentum-compression/adam_momentum_compression_probe.py
```

## Artifacts

- Final run ID: `C5_adam_momentum_compression_20260501T024757Z`
- JSONL log: `/workspace/research/cycle-adam-momentum-compression/logs/C5_adam_momentum_compression_20260501T024757Z/C5_adam_momentum_compression_20260501T024757Z.jsonl`
- Results JSON: `/workspace/research/cycle-adam-momentum-compression/logs/C5_adam_momentum_compression_20260501T024757Z/C5_adam_momentum_compression_20260501T024757Z_results.json`
- Aborted slow-download log: `/workspace/research/cycle-adam-momentum-compression/logs/C5_adam_momentum_compression_20260501T024501Z/C5_adam_momentum_compression_20260501T024501Z.jsonl`

## Setup

- Dataset: `SklearnDigits8x8Upsampled`, local fallback after MNIST download was too slow.
- Actual split: 1,438 train examples and 359 eval examples, deterministic random split from 1,797 total examples.
- Model: MLP, `784 -> 128 -> 10`.
- Device: CPU.
- Seed: `12345`.
- Training: 2 epochs, batch size 128, Adam hyperparameters `lr=1e-3`, `beta1=0.9`, `beta2=0.999`, `eps=1e-8`.
- Matrix layers tracked: `fc1.weight`, `fc2.weight`.
- State accounting: full Adam stores dense first and second moments; compressed variants retain dense second moment and compress only matrix-layer first moments. Bias first moments remain dense.

## Results

| Variant | Eval Loss | Eval Acc | Eval AUC | Mean Update Cosine | fc1 Update Cos | fc2 Update Cos | First-Moment Cos | State Reduction | Wall Time | Nonfinite |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `adam_full` | 0.9005 | 0.8357 | 0.9840 | n/a | n/a | n/a | n/a | 0.0% | 0.035s | false |
| `svd_rank16` | 1.6044 | 0.5989 | 0.8630 | 0.1174 | 0.0034 | 0.2314 | 0.9999 | 42.1% | 0.098s | false |
| `random_sketch_rank16` | 2.04e17 | 0.0446 | 0.4709 | -0.0000 | 0.0000 | -0.0000 | 0.1899 | 42.1% | 0.031s | false |
| `factorized_row_col` | 572059.2981 | 0.0947 | 0.4918 | -0.0000 | -0.0000 | -0.0000 | 0.4486 | 49.4% | 0.032s | false |

State elements:

| Variant | Optimizer State Elements | fp32 Bytes | Reduction vs Full Adam |
|---|---:|---:|---:|
| `adam_full` | 203,540 | 814,160 | 0.0% |
| `svd_rank16` | 117,906 | 471,624 | 42.1% |
| `random_sketch_rank16` | 117,880 | 471,520 | 42.1% |
| `factorized_row_col` | 102,960 | 411,840 | 49.4% |

## Gate Assessment

Decision: **stop** for these naive compression rules.

- `svd_rank16`: state reduction passed at `42.1%`, but mean update cosine was `0.1174` and eval loss was `78.2%` worse than Adam.
- `random_sketch_rank16`: state reduction passed at `42.1%`, but update cosine was effectively zero and training/eval loss exploded without producing nonfinite tensors.
- `factorized_row_col`: state reduction passed at `49.4%`, but update cosine was effectively zero and loss was far beyond the Adam baseline.

## Negative And Null Findings

- Direct MNIST download was not viable inside the fast-lane window; the local sklearn digits fallback was used instead.
- Naively reconstructing compressed first moments and then dividing by Adam's dense second-moment denominator did not preserve update directions.
- SVD rank-16 is not ruled out as a first-moment representation: it preserved first-moment cosine in this tiny probe. It is ruled out here as a drop-in Adam update replacement under the tested denominator interaction.
- Random sketch and row/column factorization were poor first-moment approximations in this setup and also produced unusable update directions.

## Analysis

The key failure mode is not simply that all first-moment compression loses the momentum tensor. For `svd_rank16`, the compressed first moment had mean cosine `0.9999` against the shadow dense Adam first moment, including `0.9998` for `fc1.weight` and approximately `1.0` for `fc2.weight`. Despite that, update cosine collapsed because Adam applies the first moment after elementwise division by `sqrt(v_hat) + eps`. Small reconstructed components in coordinates with tiny second moment can dominate the update. This makes update-space fidelity much stricter than first-moment-space fidelity.

This suggests the useful next question is not "can Adam first moments be low-rank?" but "can compressed first moments be coupled to a denominator/mask/floor that prevents off-support amplification while preserving Adam-like behavior?"

## Limitations

- Single seed only; this is a fast-lane engineering probe, not a benchmark.
- Dataset was sklearn digits upsampled to 28x28, not MNIST/Fashion-MNIST, because MNIST download was too slow.
- The model is a tiny MLP, not a CNN or larger training workload.
- SVD compression reconstructs dense momentum transiently for the update; memory accounting reports persistent optimizer state, not peak temporary memory or compute overhead.
- The shadow dense first moment used for cosine diagnostics is not counted in compressed-state memory because it is measurement-only.
- CPU only; no GPU throughput or kernel behavior was validated.

## Suggested Next Step

Revise only if C5 wants to test a denominator-aware variant: for example, apply a second-moment floor, mask reconstructed first-moment components to coordinates with sufficient recent gradient energy, or compress a preconditioned update-like quantity instead of the raw first moment. A larger run is not justified for the three naive variants tested here.

## Denominator-Aware Follow-Up - 2026-05-01

### Summary

This follow-up tested small variants aimed specifically at the Adam denominator interaction. The result is **revise, not go**: denominator-aware handling substantially repaired the naive SVD failure, but no variant crossed the strict gate of update cosine `>=0.98`, final loss within `1%` of Adam, and `>=30%` persistent optimizer-state reduction.

Best state-reducing result: `svd_rank16_denom_floor_q20` reached mean matrix-layer update cosine `0.9774`, eval loss `0.9029` vs Adam `0.9005` (`+0.26%`), eval accuracy `0.8329` vs `0.8357`, and `42.1%` persistent state reduction. It narrowly missed the update-cosine threshold. The exact preconditioned-tensor control crossed the cosine and loss thresholds, but only by keeping dense `m`, so its persistent state was `7.9%` larger than full Adam.

### Changed Paths

- `/workspace/research/cycle-adam-momentum-compression/adam_momentum_compression_probe.py`
- `/workspace/reports/C5_adam_momentum_compression.md`

### Commands Run

```bash
uv run python -m py_compile /workspace/research/cycle-adam-momentum-compression/adam_momentum_compression_probe.py
uv run python /workspace/research/cycle-adam-momentum-compression/adam_momentum_compression_probe.py --output-dir /workspace/research/cycle-adam-momentum-compression/logs --dataset sklearn_digits
uv run python -m py_compile /workspace/research/cycle-adam-momentum-compression/adam_momentum_compression_probe.py
uv run python /workspace/research/cycle-adam-momentum-compression/adam_momentum_compression_probe.py --output-dir /workspace/research/cycle-adam-momentum-compression/logs --dataset sklearn_digits
uv run python -m py_compile /workspace/research/cycle-adam-momentum-compression/adam_momentum_compression_probe.py
uv run python /workspace/research/cycle-adam-momentum-compression/adam_momentum_compression_probe.py --output-dir /workspace/research/cycle-adam-momentum-compression/logs --dataset sklearn_digits
```

### Artifacts

- Final run ID: `C5_adam_momentum_compression_20260501T025732Z`
- JSONL log: `/workspace/research/cycle-adam-momentum-compression/logs/C5_adam_momentum_compression_20260501T025732Z/C5_adam_momentum_compression_20260501T025732Z.jsonl`
- Results JSON: `/workspace/research/cycle-adam-momentum-compression/logs/C5_adam_momentum_compression_20260501T025732Z/C5_adam_momentum_compression_20260501T025732Z_results.json`
- Earlier q10/q15/q20 follow-up run: `/workspace/research/cycle-adam-momentum-compression/logs/C5_adam_momentum_compression_20260501T025512Z/C5_adam_momentum_compression_20260501T025512Z_results.json`
- Earlier q20-only follow-up run: `/workspace/research/cycle-adam-momentum-compression/logs/C5_adam_momentum_compression_20260501T025445Z/C5_adam_momentum_compression_20260501T025445Z_results.json`

### Setup

- Dataset: `SklearnDigits8x8Upsampled`.
- Split: 1,438 train examples and 359 eval examples from deterministic sklearn digits split.
- Model: MLP, `784 -> 128 -> 10`.
- Device: deterministic CPU.
- Seed: `12345`.
- Training: 2 epochs, batch size 128, Adam hyperparameters `lr=1e-3`, `beta1=0.9`, `beta2=0.999`, `eps=1e-8`.
- Matrix layers tracked: `fc1.weight`, `fc2.weight`.
- Memory accounting: dense `v` is persistent for all compressed variants; SVD factors are persistent for matrix-layer compressed state. Dynamic quantile floors and masks are recomputed from dense `v` each step and are not stored. Dense `m_ref` is measurement-only shadow state and is excluded from compressed memory accounting.

### Results

| Variant | Eval Loss | Eval Acc | Eval AUC | Mean Update Cos | fc1 Update Cos | fc2 Update Cos | State Tensor Cos | State Reduction | Wall Time | Nonfinite |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `adam_full` | 0.9005 | 0.8357 | 0.9840 | n/a | n/a | n/a | n/a | 0.0% | 0.036s | false |
| `svd_rank16` | 1.6044 | 0.5989 | 0.8630 | 0.1174 | 0.0034 | 0.2314 | 0.9999 | 42.1% | 0.106s | false |
| `svd_rank16_denom_floor_q10` | 1.5174 | 0.5933 | 0.8760 | 0.6790 | 0.3604 | 0.9977 | 0.9999 | 42.1% | 0.214s | false |
| `svd_rank16_denom_floor_q15` | 1.4451 | 0.6156 | 0.8900 | 0.9041 | 0.8131 | 0.9950 | 0.9999 | 42.1% | 0.216s | false |
| `svd_rank16_denom_floor_q20` | 0.9029 | 0.8329 | 0.9837 | 0.9774 | 0.9626 | 0.9923 | 0.9999 | 42.1% | 0.213s | false |
| `svd_rank16_denom_floor_q50` | 0.9533 | 0.8329 | 0.9830 | 0.9385 | 0.9188 | 0.9583 | 0.9999 | 42.1% | 0.213s | false |
| `svd_rank16_vmask_q10` | 1.5241 | 0.5989 | 0.8750 | 0.8382 | 0.6840 | 0.9924 | 0.9999 | 42.1% | 0.213s | false |
| `svd_rank16_vmask_q15` | 1.4386 | 0.6156 | 0.8914 | 0.9344 | 0.8794 | 0.9894 | 0.9999 | 42.1% | 0.212s | false |
| `svd_rank16_vmask_q20` | 0.8996 | 0.8329 | 0.9836 | 0.9725 | 0.9617 | 0.9834 | 0.9999 | 42.1% | 0.212s | false |
| `precond_svd_rank16` | 0.8434 | 0.8301 | 0.9836 | 0.9653 | 0.9587 | 0.9720 | 0.9653 | 42.1% | 0.114s | false |
| `precond_svd_rank16_denom_floor_q20` | 0.8446 | 0.8245 | 0.9836 | 0.9611 | 0.9516 | 0.9706 | 0.9611 | 42.1% | 0.218s | false |
| `precond_exact_svd_rank16_count_dense_m` | 0.8937 | 0.8301 | 0.9834 | 0.9879 | 0.9758 | 1.0000 | 0.9879 | -7.9% | 0.117s | false |

State elements:

| Variant Class | Optimizer State Elements | fp32 Bytes | Reduction vs Full Adam |
|---|---:|---:|---:|
| `adam_full` | 203,540 | 814,160 | 0.0% |
| rank-16 SVD compressed matrix state variants | 117,906 | 471,624 | 42.1% |
| exact preconditioned SVD with dense `m` counted | 219,538 | 878,152 | -7.9% |

### Gate Assessment

Decision: **revise**.

- No denominator-aware variant met all go thresholds.
- `svd_rank16_denom_floor_q20` was close: update cosine missed by `0.0026`, eval loss was within `1%`, and state reduction passed.
- `svd_rank16_vmask_q20` also preserved loss and state reduction, but update cosine was lower at `0.9725`.
- The preconditioned update-like SVD variants had strong eval loss but lower update cosine (`0.9653` and `0.9611`), so they do not satisfy the Adam-update-preservation criterion.
- The exact `m_hat / denom` compression control reached update cosine `0.9879` and eval loss within `1%`, but it had to keep dense `m` and therefore failed the memory gate with `-7.9%` reduction.
- Lower q10/q15 floors or masks left `fc1.weight` vulnerable to low-denominator amplification; q50 over-suppressed the update and hurt loss.

### Interpretation

The denominator interaction is a real failure mode and a denominator-aware correction can largely repair it in this toy setting. The exact preconditioned tensor is much easier to compress than raw momentum after Adam's denominator, but exact construction requires dense first-moment state and loses the memory advantage. The sharp behavior around q20 is also a warning: this is not yet a robust optimizer recipe. The best state-reducing variant depends on a quantile floor that was chosen after seeing the failure mode, and it has only single-seed sklearn-digits evidence.

### Recommendation

Do **not** promote directly to a larger Fashion-MNIST run under the current go gate. The result is close enough to justify a small revise step if C5 stays active: test q20-style denominator floors across a few seeds, ranks, or a tiny Fashion-MNIST subset first. If that still fails to cross `0.98` update cosine robustly, stop C5 rather than spend larger benchmark budget.

## Robustness Sweep - 2026-05-01

### Summary

This robustness sweep tested q20-style denominator-aware SVD compression across seeds `0-4`, ranks `8/16/32`, and quantiles `q15/q20/q25` on the same sklearn-digits fallback. The result is **stop C5** under the requested gate: no state-reducing variant robustly reached mean update cosine `>=0.98`, final eval loss within `1%` of the per-seed Adam baseline, and `>=30%` state reduction.

Best aggregate variant: `svd_rank32_denom_floor_q25` reached mean update cosine `0.9834`, mean worst-layer update cosine `0.9791`, mean eval-loss gap `+0.42%`, and `34.9%` state reduction, but passed only `3/5` seeds. Seed `0` missed the loss threshold (`+1.36%`), and seed `4` missed the update-cosine threshold (`0.9782` mean update cosine, `0.9729` worst-layer cosine).

### Changed Paths

- `/workspace/research/cycle-adam-momentum-compression/adam_momentum_compression_sweep.py`
- `/workspace/reports/C5_adam_momentum_compression.md`

### Commands Run

```bash
uv run python -m py_compile /workspace/research/cycle-adam-momentum-compression/adam_momentum_compression_probe.py /workspace/research/cycle-adam-momentum-compression/adam_momentum_compression_sweep.py
uv run python /workspace/research/cycle-adam-momentum-compression/adam_momentum_compression_sweep.py --output-dir /workspace/research/cycle-adam-momentum-compression/logs --dataset sklearn_digits --seeds 0,1,2,3,4 --ranks 8,16,32 --quantiles 15,20,25
```

### Artifacts

- Sweep run ID: `C5_adam_momentum_compression_sweep_20260501T030145Z`
- JSONL log: `/workspace/research/cycle-adam-momentum-compression/logs/C5_adam_momentum_compression_sweep_20260501T030145Z/C5_adam_momentum_compression_sweep_20260501T030145Z.jsonl`
- Results JSON: `/workspace/research/cycle-adam-momentum-compression/logs/C5_adam_momentum_compression_sweep_20260501T030145Z/C5_adam_momentum_compression_sweep_20260501T030145Z_results.json`

### Setup

- Dataset: `SklearnDigits8x8Upsampled`.
- Seeds: `0, 1, 2, 3, 4`; each seed used its own deterministic split, initialization, loader order, and Adam baseline.
- Model/training: same tiny MLP and 2-epoch CPU training as prior sections.
- Variants: `svd_rank{8,16,32}_denom_floor_q{15,20,25}` and `svd_rank{8,16,32}_vmask_q{15,20,25}`.
- Gate per seed: nonfinite false, mean matrix-layer update cosine `>=0.98`, eval-loss gap vs same-seed Adam `<=1%`, and state reduction `>=30%`.

Adam baselines:

| Seed | Adam Eval Loss | Adam Eval Acc |
|---:|---:|---:|
| 0 | 0.8021 | 0.8914 |
| 1 | 0.7720 | 0.8997 |
| 2 | 0.9349 | 0.8691 |
| 3 | 0.8201 | 0.8914 |
| 4 | 0.8042 | 0.8802 |

### Aggregate Results

| Mode | Rank | Quantile | Passes | Mean Update Cos | Min Mean Cos | Mean Worst-Layer Cos | Min Worst-Layer Cos | Mean Loss Gap | Max Loss Gap | Mean Eval Acc | State Reduction | Nonfinite |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| floor | 8 | q15 | 0/5 | 0.5736 | 0.2913 | 0.4691 | 0.2252 | +124.36% | +189.37% | 0.5031 | 45.8% | 0 |
| floor | 8 | q20 | 0/5 | 0.8051 | 0.6752 | 0.7579 | 0.6115 | +79.26% | +157.66% | 0.6362 | 45.8% | 0 |
| floor | 8 | q25 | 0/5 | 0.9102 | 0.8899 | 0.8600 | 0.8246 | +8.43% | +9.48% | 0.8518 | 45.8% | 0 |
| floor | 16 | q15 | 0/5 | 0.8690 | 0.7890 | 0.7424 | 0.5813 | +89.69% | +252.64% | 0.6212 | 42.1% | 0 |
| floor | 16 | q20 | 0/5 | 0.9608 | 0.9473 | 0.9291 | 0.8988 | +77.49% | +260.63% | 0.6696 | 42.1% | 0 |
| floor | 16 | q25 | 0/5 | 0.9774 | 0.9752 | 0.9668 | 0.9640 | +0.55% | +1.22% | 0.8825 | 42.1% | 0 |
| floor | 32 | q15 | 0/5 | 0.9324 | 0.8994 | 0.8700 | 0.8037 | +0.52% | +12.70% | 0.8635 | 34.9% | 0 |
| floor | 32 | q20 | 2/5 | 0.9740 | 0.9660 | 0.9571 | 0.9402 | +2.33% | +19.52% | 0.8696 | 34.9% | 0 |
| floor | 32 | q25 | 3/5 | 0.9834 | 0.9782 | 0.9791 | 0.9729 | +0.42% | +1.36% | 0.8847 | 34.9% | 0 |
| vmask | 8 | q15 | 0/5 | 0.7267 | 0.5574 | 0.6596 | 0.4124 | +124.47% | +187.72% | 0.5064 | 45.8% | 0 |
| vmask | 8 | q20 | 0/5 | 0.8721 | 0.8080 | 0.8453 | 0.7940 | +79.29% | +157.45% | 0.6379 | 45.8% | 0 |
| vmask | 8 | q25 | 0/5 | 0.9102 | 0.9034 | 0.8662 | 0.8536 | +8.46% | +10.20% | 0.8529 | 45.8% | 0 |
| vmask | 16 | q15 | 0/5 | 0.9223 | 0.8757 | 0.8537 | 0.7577 | +90.45% | +252.18% | 0.6184 | 42.1% | 0 |
| vmask | 16 | q20 | 0/5 | 0.9623 | 0.9527 | 0.9405 | 0.9228 | +77.85% | +261.05% | 0.6702 | 42.1% | 0 |
| vmask | 16 | q25 | 0/5 | 0.9656 | 0.9560 | 0.9556 | 0.9452 | +1.18% | +1.83% | 0.8841 | 42.1% | 0 |
| vmask | 32 | q15 | 1/5 | 0.9469 | 0.9224 | 0.9044 | 0.8557 | +0.75% | +12.84% | 0.8635 | 34.9% | 0 |
| vmask | 32 | q20 | 0/5 | 0.9637 | 0.9542 | 0.9482 | 0.9333 | +2.65% | +19.72% | 0.8685 | 34.9% | 0 |
| vmask | 32 | q25 | 0/5 | 0.9695 | 0.9588 | 0.9627 | 0.9495 | +1.02% | +2.12% | 0.8852 | 34.9% | 0 |

Best variant per-seed detail:

| Seed | Gate Pass | Mean Update Cos | Worst-Layer Cos | Eval Loss Gap | Eval Acc | State Reduction |
|---:|---|---:|---:|---:|---:|---:|
| 0 | false | 0.9813 | 0.9769 | +1.36% | 0.8914 | 34.9% |
| 1 | true | 0.9858 | 0.9811 | +0.14% | 0.8997 | 34.9% |
| 2 | true | 0.9869 | 0.9829 | -0.22% | 0.8691 | 34.9% |
| 3 | true | 0.9847 | 0.9815 | +0.31% | 0.8886 | 34.9% |
| 4 | false | 0.9782 | 0.9729 | +0.50% | 0.8747 | 34.9% |

### Gate Assessment

Decision: **stop**.

- No denominator floor or mask had `5/5` seed-level passes.
- The prior near-miss `rank16/q20` was not robust: `0/5` passes, mean update cosine `0.9608`, worst-layer mean cosine `0.9291`, and mean eval-loss gap `+77.49%`.
- Increasing to rank 32 improved the best floor variant, but the remaining margin was still not robust: rank32/q25 failed one seed on loss and one seed on update cosine.
- All runs completed with `nonfinite=false`; the failure is not numerical blow-up, but sensitivity to seed, rank, and quantile.

### Recommendation

Stop C5. The denominator-aware correction repairs the original update-cosine collapse in favorable settings, but the robust gate was not met even on the cheap sklearn-digits sweep. A larger benchmark is not justified under the current decision rule.
