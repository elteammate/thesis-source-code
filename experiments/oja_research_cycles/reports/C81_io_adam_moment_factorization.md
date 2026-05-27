# C81 IO-Adam Moment-Factorization Diagnostic

## Status

Decision: **stop_do_not_promote_to_training**.

The first no-training diagnostic does not justify IO-Adam optimizer training.
On sklearn digits tiny MLP matrix layers, the best IO-Adam-like proxy
(`io_v_only_proxy_v_mean_scaled_b4`) passed only `1/6` layer cells; the gate
required `4/6`. It reached update cosine near or above `0.90` on several rows,
but relative update-norm error stayed too high on most layers and equal-byte
controls dominated the larger matrix layers.

## Cycle

- Cycle ID: C81 IO-Adam moment-factorization diagnostic
- Manager: Planck
- Workspace: `/workspace/research/cycle-io-adam-moment-factorization`
- Run/artifact prefix: `C81_io_adam_moment_factorization`
- Stage: fast-lane stage 2 no-training diagnostic

## Source

- IO-Adam: Rethinking Memory-Efficient Adaptive Optimizers from Gradient Computation
- OpenReview: `https://openreview.net/forum?id=iCT5xdOlJH`
- Version/date: submitted September 18, 2025; modified February 11, 2026; accessed May 1, 2026
- Source-bound claim: IO-Adam tracks layer input and output-gradient statistics to estimate Adam moments, with reported memory reduction up to `30%` while preserving performance.

## Method

The diagnostic used sklearn digits only, with tiny MLPs `mlp_h16`, `mlp_h32`,
and `mlp_h64`. It collected `48` no-update minibatches at batch size `64`,
saved linear-layer inputs and output gradients, and replayed AdamW moment
updates with `beta1=0.9`, `beta2=0.999`, `eps=1e-8`. No optimizer training and
no parameter updates were performed.

Command:

```bash
uv run python /workspace/research/cycle-io-adam-moment-factorization/run_c81_io_adam_moment_factorization.py --out-dir /workspace/research/cycle-io-adam-moment-factorization/artifacts/C81_io_adam_moment_factorization_20260501T062800Z --batch-count 48 --batch-size 64
```

Validation commands:

```bash
uv run python -m py_compile /workspace/research/cycle-io-adam-moment-factorization/run_c81_io_adam_moment_factorization.py
uv run python /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py --normalized-csv /workspace/research/cycle-io-adam-moment-factorization/artifacts/C81_io_adam_moment_factorization_20260501T062800Z/normalized_methodology.csv --seed-sidecar /workspace/research/cycle-io-adam-moment-factorization/artifacts/C81_io_adam_moment_factorization_20260501T062800Z/seed_sidecar.csv --source C81 --out-dir /workspace/research/cycle-io-adam-moment-factorization/artifacts/C81_io_adam_moment_factorization_20260501T062800Z/methodology_gate
```

Both validation commands passed. Methodology gate decision was `draft` with `2`
caught flags; the CLI ingested C81 rows, but no-update geometry rows
intentionally leave optimizer loss/accuracy fields blank.

## Proxy Definitions

- `full_adamw_m_v_reference`: full AdamW first and second moments, reference update.
- `io_v_only_proxy_v_mean_scaled_b4`: IO-Adam-like second-moment proxy using buffered input/output-gradient squared statistics and full AdamW first moment; `is_proxy=true`, `proxy_target=IO-Adam`, proxy-faithfulness `medium_low_oracle_v_mean_scaled_source_alg2_v_proxy`.
- `io_v_only_proxy_b4`: same source-style v proxy without mean scaling; full first moment.
- `io_m_v_proxy_b4`: weak mean-outer first-moment approximation plus IO-style v proxy; proxy-faithfulness `weak_mean_outer_first_moment_proxy_not_source_alg2`.
- Controls: `scalar_v_control`, `rowcol_factored_v_control`, `random_low_rank_update_control`, and `periodic_svd_update_control`.

Approximation note: the source page makes clear that weight gradients factor
through layer inputs and output gradients. The local implementation treats the
IO-Adam v reconstruction as a source-bound proxy. It does not claim a faithful
full optimizer implementation; the weak m/v proxy is explicitly not a faithful
Algorithm 2 first-moment implementation.

## Gate Results

Gate rule: continue only if the IO-Adam-like proxy reaches update cosine
`>=0.90` and relative update-norm error `<=10%` on at least `2/3` cells while
beating equal-byte controls. For this sklearn-only first diagnostic, the gate
was evaluated over six matrix-layer cells.

| task/model/layer | update cosine | norm error | persistent bytes | saving vs full AdamW | dominated by equal/lower-byte control | pass |
|---|---:|---:|---:|---:|---|---:|
| `sklearn_digits/mlp_h16/fc1.weight` | `0.9039` | `20.29%` | `5,376` | `34.38%` | `rowcol_factored_v_control` | no |
| `sklearn_digits/mlp_h16/fc2.weight` | `0.8860` | `14.32%` | `1,056` | `17.50%` | `rowcol_factored_v_control` | no |
| `sklearn_digits/mlp_h32/fc1.weight` | `0.9091` | `20.24%` | `9,728` | `40.62%` | `periodic_svd_update_control; rowcol_factored_v_control` | no |
| `sklearn_digits/mlp_h32/fc2.weight` | `0.8945` | `7.36%` | `1,952` | `23.75%` | none | no |
| `sklearn_digits/mlp_h64/fc1.weight` | `0.9140` | `20.69%` | `18,432` | `43.75%` | `periodic_svd_update_control; rowcol_factored_v_control` | no |
| `sklearn_digits/mlp_h64/fc2.weight` | `0.9093` | `6.79%` | `3,744` | `26.88%` | none | yes |

Overall: `1/6` layer cells passed; required `4/6`. The only pass was a small
classifier layer, so the result also trips the "only tiny layers pass" concern.

## Negative And Null Findings

- The weak `io_m_v_proxy_b4` failed badly: aggregate update cosine was roughly
  `0.10` to `0.24` depending on model width, with nearly full relative norm
  error. This does not support a local first-moment factorization claim.
- The unscaled IO-v proxy had update cosine around `0.895` to `0.912`, but
  relative update-norm error was about `1.02x` to `1.12x`; geometry direction
  alone was not enough.
- Mean-scaled IO-v reduced norm error to about `0.14x` to `0.17x` at model
  aggregate level, but still failed layer-level error and equal-byte dominance.
- Row/column factored-v controls were strong equal/lower-byte competitors on
  larger layers, blocking a source-specific IO-Adam proxy claim.

## Artifacts

- `summary.json`: `/workspace/research/cycle-io-adam-moment-factorization/artifacts/C81_io_adam_moment_factorization_20260501T062800Z/summary.json`
- `diagnostic_rows.csv`: `/workspace/research/cycle-io-adam-moment-factorization/artifacts/C81_io_adam_moment_factorization_20260501T062800Z/diagnostic_rows.csv`
- `aggregate.csv`: `/workspace/research/cycle-io-adam-moment-factorization/artifacts/C81_io_adam_moment_factorization_20260501T062800Z/aggregate.csv`
- `gate.csv`: `/workspace/research/cycle-io-adam-moment-factorization/artifacts/C81_io_adam_moment_factorization_20260501T062800Z/gate.csv`
- `normalized_methodology.csv`: `/workspace/research/cycle-io-adam-moment-factorization/artifacts/C81_io_adam_moment_factorization_20260501T062800Z/normalized_methodology.csv`
- `seed_sidecar.csv`: `/workspace/research/cycle-io-adam-moment-factorization/artifacts/C81_io_adam_moment_factorization_20260501T062800Z/seed_sidecar.csv`
- `methodology_gate`: `/workspace/research/cycle-io-adam-moment-factorization/artifacts/C81_io_adam_moment_factorization_20260501T062800Z/methodology_gate`

## Limitations

- Sklearn digits only; MNIST/Fashion were not run in this first artifact.
- CPU-only no-training diagnostic; no optimizer trajectory, no GPU throughput,
  and no validation-loss claim.
- Memory accounting covers matrix-weight optimizer state and transient
  reconstruction buffers, not full model/runtime allocator behavior.
- IO-Adam source equations were approximated from the source-bound claim and
  OpenReview page context; this is not an official implementation check.

## Changed Files

- `/workspace/research/cycle-io-adam-moment-factorization/run_c81_io_adam_moment_factorization.py`
- `/workspace/research/cycle-io-adam-moment-factorization/C81_status.md`
- `/workspace/reports/C81_io_adam_moment_factorization.md`
- Generated artifacts under `/workspace/research/cycle-io-adam-moment-factorization/artifacts/C81_io_adam_moment_factorization_20260501T062800Z/`

## Recommendation

Stop C81 at this no-training gate. Do not promote to optimizer training unless
a more faithful IO-Adam implementation or a broader diagnostic shows the proxy
beating row/column and SVD-style controls with `>=0.90` update cosine and
`<=10%` norm error on non-tiny matrix layers.
