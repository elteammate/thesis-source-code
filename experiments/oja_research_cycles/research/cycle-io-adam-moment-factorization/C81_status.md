# C81 IO-Adam Moment-Factorization Status

- Cycle ID: C81 IO-Adam moment-factorization diagnostic
- Manager: Planck
- Workspace: `/workspace/research/cycle-io-adam-moment-factorization`
- Report: `/workspace/reports/C81_io_adam_moment_factorization.md`
- Run/artifact prefix: `C81_io_adam_moment_factorization`
- Current stage: stopped after fast-lane stage 2 no-training diagnostic
- Budget: source-bounded no-training diagnostic; CPU preferred; no `>2GB` GPU

## Source Bound

- Source: IO-Adam, OpenReview ICLR 2026 submission `iCT5xdOlJH`, `https://openreview.net/forum?id=iCT5xdOlJH`
- Version/date: submitted September 18, 2025; modified February 11, 2026; accessed May 1, 2026
- Relevant source claim: gradients of weight matrices factor as input times output-gradient; tracking input and output-gradient statistics may reduce Adam moment memory by up to `30%` while preserving performance.

## Diagnostic Completed

- Run ID: `C81_io_adam_moment_factorization_20260501T062800Z`
- Artifact directory: `/workspace/research/cycle-io-adam-moment-factorization/artifacts/C81_io_adam_moment_factorization_20260501T062800Z`
- Task/cells: sklearn digits MLP widths `h16`, `h32`, `h64`
- Batch stream: `48` no-update minibatches, batch size `64`
- Reference: AdamW `m/v`, `beta1=0.9`, `beta2=0.999`, `eps=1e-8`
- Optimizer training: none
- Parameter updates: `0`
- Max RSS: `694.36 MiB`

Command:

```bash
uv run python /workspace/research/cycle-io-adam-moment-factorization/run_c81_io_adam_moment_factorization.py --out-dir /workspace/research/cycle-io-adam-moment-factorization/artifacts/C81_io_adam_moment_factorization_20260501T062800Z --batch-count 48 --batch-size 64
```

Validation:

- `uv run python -m py_compile /workspace/research/cycle-io-adam-moment-factorization/run_c81_io_adam_moment_factorization.py` passed.
- Methodology gate ingested normalized rows; decision `draft`, `2` caught flags.

## Gate Result

Decision: **stop_do_not_promote_to_training**.

The main IO-Adam-like candidate was `io_v_only_proxy_v_mean_scaled_b4`.
It passed only `1/6` layer cells; the gate required `4/6`.

| cell | cosine | norm error | persistent bytes | pass |
|---|---:|---:|---:|---:|
| `mlp_h16/fc1.weight` | `0.9039` | `20.29%` | `5,376` | no |
| `mlp_h16/fc2.weight` | `0.8860` | `14.32%` | `1,056` | no |
| `mlp_h32/fc1.weight` | `0.9091` | `20.24%` | `9,728` | no |
| `mlp_h32/fc2.weight` | `0.8945` | `7.36%` | `1,952` | no |
| `mlp_h64/fc1.weight` | `0.9140` | `20.69%` | `18,432` | no |
| `mlp_h64/fc2.weight` | `0.9093` | `6.79%` | `3,744` | yes |

The only passing row was a small classifier layer. Larger layers were dominated
by equal/lower-byte row/column or periodic-SVD controls.

## Approximation Note

The main proxy uses IO-style input/output-gradient squared statistics to
reconstruct a v estimate and keeps full AdamW first moment. A weak m/v proxy
using mean input/output-gradient outer products was also evaluated and failed.
This is not an official IO-Adam implementation check.

## Artifacts

- `/workspace/research/cycle-io-adam-moment-factorization/run_c81_io_adam_moment_factorization.py`
- `/workspace/research/cycle-io-adam-moment-factorization/artifacts/C81_io_adam_moment_factorization_20260501T062800Z/diagnostic_rows.csv`
- `/workspace/research/cycle-io-adam-moment-factorization/artifacts/C81_io_adam_moment_factorization_20260501T062800Z/aggregate.csv`
- `/workspace/research/cycle-io-adam-moment-factorization/artifacts/C81_io_adam_moment_factorization_20260501T062800Z/gate.csv`
- `/workspace/research/cycle-io-adam-moment-factorization/artifacts/C81_io_adam_moment_factorization_20260501T062800Z/normalized_methodology.csv`
- `/workspace/research/cycle-io-adam-moment-factorization/artifacts/C81_io_adam_moment_factorization_20260501T062800Z/seed_sidecar.csv`
- `/workspace/research/cycle-io-adam-moment-factorization/artifacts/C81_io_adam_moment_factorization_20260501T062800Z/summary.json`
- `/workspace/research/cycle-io-adam-moment-factorization/artifacts/C81_io_adam_moment_factorization_20260501T062800Z/methodology_gate/`

## Current Decision

Stop C81. Do not start optimizer training from this proxy evidence.
