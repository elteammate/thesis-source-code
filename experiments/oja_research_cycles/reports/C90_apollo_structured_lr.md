# C90 APOLLO Structured-LR Memory Diagnostic

## Summary

Decision: **stop_do_not_promote_to_training**.

The APOLLO-like structured learning-rate proxy did not pass the no-training gate. It had stable seed geometry in all `5/5` aggregate cells, but passed `0/5` cells against equal/lower-byte controls. The gate required `4/5` cells. In most cells the APOLLO-like row was dominated or matched by row/column scaling or same-byte periodic SVD; the only cell where APOLLO beat the best equal/lower-byte control on score still failed the absolute geometry thresholds.

## Source Boundary

- Source: `APOLLO: SGD-like Memory, AdamW-level Performance`.
- OpenReview: `https://openreview.net/forum?id=mJrPkdcZDj`.
- Published: `2025-02-11`; modified: `2025-05-13`; accessed: `2026-05-01`.
- Checked boundary: APOLLO approximates channel-wise learning-rate scaling with a low-rank auxiliary state using random projection; APOLLO-MINI uses tensor-wise scaling/rank-1 auxiliary subspace.
- Local proxy label: `apollo_like_random_projection_structured_scaling_proxy`.
- Proxy warning: official equations/code were not inspected; APOLLO-family rows are source-boundary proxies, not faithful optimizer implementations.

## Commands

```bash
uv run python -m py_compile /workspace/research/cycle-apollo_structured_lr/run_c90_apollo_structured_lr_diagnostic.py
uv run python /workspace/research/cycle-apollo_structured_lr/run_c90_apollo_structured_lr_diagnostic.py --out-dir /workspace/research/cycle-apollo_structured_lr/artifacts/C90_apollo_structured_lr_20260501T_local_cpu_proxy_rerun --seeds 9001,9002,9003 --batch-count 24 --batch-size 64 --analytic-steps 24
```

Implementation note: the first local run exposed a grouping bug in same-byte dominance bookkeeping; the script was patched to group by `cell_seed` rather than method-specific random projection seed before the successful rerun.

## Run

- Run ID: `C90_apollo_structured_lr_20260501T_local_cpu_proxy_rerun`.
- Stage: fast-lane CPU no-training proxy.
- Seeds: `9001,9002,9003`.
- Cells: sklearn digits fixed-gradient MLP layers plus analytic matrix streams.
- No optimizer training; `parameter_updates=0`.
- Methodology gate CLI: compatible, return code `0`; used as schema/risk audit only.
- Max RSS: `676.3 MB`.

## Gate Results

| cell | APOLLO cos | norm err | decrease err | score | best equal/lower-byte control | best score | pass |
|---|---:|---:|---:|---:|---|---:|---|
| `analytic_low_rank_stable/matrix` | 0.895 | 0.236 | 0.349 | 0.690 | periodic SVD | 0.114 | false |
| `analytic_regime_shift/matrix` | 0.944 | 0.133 | 0.183 | 0.372 | periodic SVD | 0.197 | false |
| `analytic_row_channel_drift/matrix` | 0.984 | 0.040 | 0.055 | 0.111 | row-wise v | 0.103 | false |
| `sklearn_digits/fc1.weight` | 0.913 | 0.235 | 0.322 | 0.644 | column-wise v | 0.503 | false |
| `sklearn_digits/fc2.weight` | 0.898 | 0.068 | 0.146 | 0.316 | column-wise v | 0.379 | false |

Gate summary:

- Stable cells: `5/5`.
- Pass cells: `0/5`.
- Required pass cells: `4/5`.
- Recommendation: `stop_do_not_promote_to_training`.
- Primary stop reason: APOLLO-like proxy did not beat equal/lower-byte controls in at least `2/3` cells with stable geometry.

## Artifacts

- Script: `/workspace/research/cycle-apollo_structured_lr/run_c90_apollo_structured_lr_diagnostic.py`
- Summary: `/workspace/research/cycle-apollo_structured_lr/artifacts/C90_apollo_structured_lr_20260501T_local_cpu_proxy_rerun/summary.json`
- Diagnostic rows: `/workspace/research/cycle-apollo_structured_lr/artifacts/C90_apollo_structured_lr_20260501T_local_cpu_proxy_rerun/diagnostic_rows.csv`
- Aggregate rows: `/workspace/research/cycle-apollo_structured_lr/artifacts/C90_apollo_structured_lr_20260501T_local_cpu_proxy_rerun/aggregate.csv`
- Gate rows: `/workspace/research/cycle-apollo_structured_lr/artifacts/C90_apollo_structured_lr_20260501T_local_cpu_proxy_rerun/gate.csv`
- Normalized methodology rows: `/workspace/research/cycle-apollo_structured_lr/artifacts/C90_apollo_structured_lr_20260501T_local_cpu_proxy_rerun/normalized_methodology.csv`
- Seed sidecar: `/workspace/research/cycle-apollo_structured_lr/artifacts/C90_apollo_structured_lr_20260501T_local_cpu_proxy_rerun/seed_sidecar.csv`
- Methodology gate output: `/workspace/research/cycle-apollo_structured_lr/artifacts/C90_apollo_structured_lr_20260501T_local_cpu_proxy_rerun/methodology_gate`
- Failed pre-patch run directory: `/workspace/research/cycle-apollo_structured_lr/artifacts/C90_apollo_structured_lr_20260501T_local_cpu_proxy`

## Limitations

- APOLLO and APOLLO-MINI rows are source-boundary proxies, not official-code matches.
- All non-reference denominator controls reuse the full AdamW first-moment numerator to isolate LR-scaling geometry.
- No optimizer training, parameter updates, validation accuracy, GPU behavior, or convergence was tested.
- Periodic SVD is an oracle no-training geometry control with transient full-matrix access.

## Recommendation

Stop C90 at the diagnostic. Do not admit APOLLO training smoke from this proxy. A future APOLLO lane would need official-code faithfulness or a task/layer regime where random-projection channel-wise scaling beats row/column, scalar/tensor, random, and periodic-SVD equal-byte controls while meeting absolute update-geometry thresholds.

## Changed Files

- `/workspace/research/cycle-apollo_structured_lr/run_c90_apollo_structured_lr_diagnostic.py`
- `/workspace/research/cycle-apollo_structured_lr/C90_status.md`
- `/workspace/reports/C90_apollo_structured_lr.md`
- Generated artifacts under `/workspace/research/cycle-apollo_structured_lr/artifacts/`
