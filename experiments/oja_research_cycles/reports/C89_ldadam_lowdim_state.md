# C89 LDAdam Low-Dimensional State Diagnostic

## Summary

Decision: **stop_do_not_promote_to_training**.

The no-training CPU replay does not justify an optimizer smoke run. The LDAdam-like proxy beat same-rank naive, periodic-SVD, and random projected Adam controls on all six sklearn digits MLP matrix-layer cells, but absolute AdamW update geometry was weak: selected rank-4 cosines were only `0.662` to `0.759`, relative update-norm errors were `0.662` to `0.848`, and generalized error-feedback residual energy grew by about `20x` to `28x`. The gate required passing at least `4/6` layer cells; observed pass count was `0/6`.

## Source

- Source trigger: LDAdam: Adaptive Optimization from Low-Dimensional Gradient Statistics.
- OpenReview URL: `https://openreview.net/forum?id=Zkp1GuHerF`.
- Version/date: ICLR 2025 poster; published `2025-01-22`; modified `2025-03-01`; accessed `2026-05-01`.
- Local source artifacts: `/workspace/research/cycle-ldadam_lowdim_state/artifacts/source/ldadam_openreview_Zkp1GuHerF.pdf` and extracted text at `/workspace/research/cycle-ldadam_lowdim_state/artifacts/source/ldadam_openreview_Zkp1GuHerF.txt`.
- Proxy-faithfulness label: `source_equation_proxy_no_training_not_official_optimizer`.

## Proxy Equation

The LDAdam-like method is labeled `is_proxy=true`, `proxy_target=LDAdam`. It implements the source Algorithm 1 structure as a no-training update-geometry replay, not as an official optimizer:

- Accumulator: `A_t = g_t + xi_t`.
- Projection basis: `B_t = rho * U_{t-1} @ mhat_{t-1} + (1-rho) * A_t`, with `rho=beta1=0.9`; `U_t` is initialized by SVD and then updated by one block-power/QR step.
- Projected gradient: `a_t = U_t.T @ A_t`.
- First-moment state transition: `m_half = U_t.T @ U_{t-1} @ m_{t-1}`.
- Second-moment state transition: LDAdam-style squared change-of-basis approximation with clipping through absolute value before the Adam update.
- Adam update in low coordinates: `m_t = beta1*m_half + (1-beta1)*a_t`, `v_t = beta2*v_half + (1-beta2)*a_t^2`, then back-project `U_t @ (mhat_t / (sqrt(vhat_t)+eps))`.
- Generalized error feedback: `xi_{t+1} = (A_t - U_t @ a_t) + beta1/(1-beta1) * (U_{t-1}@m_{t-1} - U_t@m_half)`.

Persistent optimizer-state bytes for LDAdam-like and projected controls use `n*r + 2*r*m` float32 values. The full AdamW reference is accounted separately as `2*n*m` float32 values. The LDAdam-like residual is reported as `ef_residual_reused_grad_bytes`, following the paper's claim that this buffer can reuse gradient-accumulation storage; it is not counted as optimizer state in the equal-state comparison.

## Method

- Experiment tier: bounded no-training gradient replay/update-geometry diagnostic.
- Hardware/scope: CPU only; no optimizer training; `parameter_updates=0`.
- Data/model cells: sklearn digits, fixed no-update `TinyMLP` widths `16`, `32`, and `64`; matrix layers `fc1.weight` and `fc2.weight`.
- Seeds/batches: init seeds `8901,8902,8903`; batch-order seeds offset by `+1000`; `32` minibatches per seed; batch size `64`.
- Adam constants: `beta1=0.9`, `beta2=0.99`, `eps=1e-8`; weight decay term excluded so the metric isolates adaptive update geometry.
- Compared methods: full AdamW reference, naive current-SVD projected Adam, periodic-SVD projected Adam with refresh interval `4`, fixed random-subspace projected Adam, LDAdam-like projection-aware state/error-feedback proxy, and a cheap row/column factored Adam control.

## Commands

```bash
uv run python -m py_compile /workspace/research/cycle-ldadam_lowdim_state/run_c89_ldadam_lowdim_state.py
uv run python /workspace/research/cycle-ldadam_lowdim_state/run_c89_ldadam_lowdim_state.py --out-dir /workspace/research/cycle-ldadam_lowdim_state/artifacts/C89_ldadam_lowdim_state_20260501T063000Z --batch-count 32 --batch-size 64 --seeds 8901,8902,8903 --hidden-dims 16,32,64 --max-rank 4 --refresh-interval 4 --beta1 0.9 --beta2 0.99
```

Both commands passed. Nonfinite update count was `0`.

## Gate Results

| Cell | rank | cosine | rel. norm error | transition error | EF energy | EF growth | state bytes | full bytes | beats same-rank controls | pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `sklearn_digits/mlp_h16/fc1.weight` | 4 | 0.726 | 0.719 | 0.088 | 7.96 | 21.8x | 2,304 | 8,192 | true | false |
| `sklearn_digits/mlp_h16/fc2.weight` | 4 | 0.759 | 0.662 | 0.097 | 7.96 | 27.9x | 672 | 1,280 | true | false |
| `sklearn_digits/mlp_h32/fc1.weight` | 4 | 0.697 | 0.787 | 0.100 | 9.59 | 20.3x | 2,560 | 16,384 | true | false |
| `sklearn_digits/mlp_h32/fc2.weight` | 4 | 0.716 | 0.707 | 0.120 | 8.92 | 23.4x | 1,184 | 2,560 | true | false |
| `sklearn_digits/mlp_h64/fc1.weight` | 4 | 0.662 | 0.848 | 0.113 | 10.26 | 22.4x | 3,072 | 32,768 | true | false |
| `sklearn_digits/mlp_h64/fc2.weight` | 4 | 0.708 | 0.711 | 0.118 | 9.49 | 25.8x | 2,208 | 5,120 | true | false |

Gate summary: `0/6` cells passed; required `4/6`. Stop reasons: `passed_0_of_6_cells_required_4`, `error_feedback_energy_growth`.

## Equal-Rank Geometry Snapshot

Values are `update_cosine / relative_update_norm_error` at rank `4`.

| Cell | LDAdam proxy | naive | periodic SVD | random |
|---|---:|---:|---:|---:|
| `sklearn_digits/mlp_h16/fc1.weight` | 0.726 / 0.719 | 0.579 / 0.870 | 0.574 / 0.843 | 0.417 / 0.911 |
| `sklearn_digits/mlp_h16/fc2.weight` | 0.759 / 0.662 | 0.270 / 0.958 | 0.629 / 0.794 | 0.518 / 0.856 |
| `sklearn_digits/mlp_h32/fc1.weight` | 0.697 / 0.787 | 0.397 / 0.936 | 0.602 / 0.858 | 0.310 / 0.951 |
| `sklearn_digits/mlp_h32/fc2.weight` | 0.716 / 0.707 | 0.319 / 0.945 | 0.546 / 0.848 | 0.571 / 0.821 |
| `sklearn_digits/mlp_h64/fc1.weight` | 0.662 / 0.848 | 0.317 / 0.962 | 0.561 / 0.905 | 0.183 / 0.984 |
| `sklearn_digits/mlp_h64/fc2.weight` | 0.708 / 0.711 | 0.410 / 0.916 | 0.562 / 0.837 | 0.553 / 0.834 |

## Artifacts

- Script: `/workspace/research/cycle-ldadam_lowdim_state/run_c89_ldadam_lowdim_state.py`
- Run directory: `/workspace/research/cycle-ldadam_lowdim_state/artifacts/C89_ldadam_lowdim_state_20260501T063000Z`
- Summary: `/workspace/research/cycle-ldadam_lowdim_state/artifacts/C89_ldadam_lowdim_state_20260501T063000Z/summary.json`
- Diagnostic rows: `/workspace/research/cycle-ldadam_lowdim_state/artifacts/C89_ldadam_lowdim_state_20260501T063000Z/diagnostic_rows.csv`
- Aggregate rows: `/workspace/research/cycle-ldadam_lowdim_state/artifacts/C89_ldadam_lowdim_state_20260501T063000Z/aggregate.csv`
- Gate rows: `/workspace/research/cycle-ldadam_lowdim_state/artifacts/C89_ldadam_lowdim_state_20260501T063000Z/gate.csv`
- Normalized rows: `/workspace/research/cycle-ldadam_lowdim_state/artifacts/C89_ldadam_lowdim_state_20260501T063000Z/normalized_methodology.csv`
- Seed sidecar: `/workspace/research/cycle-ldadam_lowdim_state/artifacts/C89_ldadam_lowdim_state_20260501T063000Z/seed_sidecar.csv`
- Commands run: `/workspace/research/cycle-ldadam_lowdim_state/artifacts/C89_ldadam_lowdim_state_20260501T063000Z/commands_run.txt`

## Negative And Null Findings

- The LDAdam-like proxy improved over naive, periodic-SVD, and random projected controls at the same rank, but not enough to preserve AdamW geometry.
- Error feedback did not look stabilizing in this replay: residual energy grew sharply in every selected cell.
- The result is not explained by random-basis matching or periodic-SVD dominance at the selected rank; instead, the blocker is poor absolute update geometry and residual growth.
- The cheap row/column factored control was not competitive and did not affect the gate.

## Limitations

- This is a source-equation proxy, not the official LDAdam implementation and not an optimizer-training run.
- The replay uses tiny sklearn digits MLP gradients only; it does not cover transformer layers, language-model pretraining, GPU kernels, or real parameter trajectories.
- Basis selection uses one block-power/QR step after SVD initialization, but the diagnostic still simplifies implementation details such as fused gradient accumulation and optimizer integration.
- The full AdamW reference excludes decoupled weight decay to isolate adaptive update geometry.
- The residual buffer is tracked explicitly for measurement; persistent optimizer-state comparisons follow the paper's gradient-buffer reuse assumption.

## Recommendation

Stop C89 at the no-training gate. Do not propose a tiny optimizer smoke run from this artifact. A follow-up would need either a more faithful official-code implementation or a variant that keeps residual/error-feedback energy bounded while reaching at least `0.90` update cosine and `<=10%` relative norm error on nontrivial matrix layers.

## Changed Files

- `/workspace/research/cycle-ldadam_lowdim_state/run_c89_ldadam_lowdim_state.py`
- `/workspace/research/cycle-ldadam_lowdim_state/C89_status.md`
- `/workspace/reports/C89_ldadam_lowdim_state.md`
- Generated artifacts under `/workspace/research/cycle-ldadam_lowdim_state/artifacts/`
