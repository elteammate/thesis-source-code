# C80 Adaptive Memory Momentum diagnostic

## Summary

Decision: `stop_archive`.

The source-derived first-order AM-MGD beta rule did not satisfy the continuation gate. It won 0 nonstationary cells under the rule requiring it to beat fixed/scheduled/oracle-simple controls, with 2 stationary regressions versus the best non-dynamic control.

## Source Boundary

- Source: `Adaptive Memory Momentum via a Model-Based Framework for Deep Learning Optimization`.
- Version: `2510.04988v2`, last revised `2025-10-09`.
- URL: https://arxiv.org/abs/2510.04988
- PDF: https://arxiv.org/pdf/2510.04988
- Implemented label: `adaptive_memory_momentum_first_order_beta_proxy`.
- Faithfulness: Implements the paper Algorithm 1 practical first-order beta replacement for AM-MGD. Does not implement full preconditioned AM-AdamW Equation 14.

The implemented rule follows the paper's practical first-order replacement for the loss-difference term in Algorithm 1: beta is computed from the current gradient and previous momentum direction, then clipped to `[0, beta_max]`. The full AM-AdamW preconditioned update was not implemented.

## Commands

```bash
uv run python -m py_compile /workspace/research/cycle-adaptive-memory-momentum/adaptive_memory_momentum_diag.py
uv run python /workspace/research/cycle-adaptive-memory-momentum/adaptive_memory_momentum_diag.py --out-dir /workspace/research/cycle-adaptive-memory-momentum/artifacts/C80_adaptive_memory_momentum_20260501T062300Z --run-id C80_adaptive_memory_momentum_20260501T062300Z --report-path /workspace/reports/C80_adaptive_memory_momentum.md --steps 160 --seed 123
```

## Artifacts

- Raw rows: `/workspace/research/cycle-adaptive-memory-momentum/artifacts/C80_adaptive_memory_momentum_20260501T062300Z/diagnostic_rows.csv`
- Scenario summary: `/workspace/research/cycle-adaptive-memory-momentum/artifacts/C80_adaptive_memory_momentum_20260501T062300Z/scenario_summary.csv`
- Summary JSON: `/workspace/research/cycle-adaptive-memory-momentum/artifacts/C80_adaptive_memory_momentum_20260501T062300Z/summary.json`
- Report: `/workspace/reports/C80_adaptive_memory_momentum.md`

## Results

| Scenario | Best method | Best dynamic | Dynamic gap vs best control | Dynamic gap vs best fixed | Dynamic gap vs oracle | Gate win |
|---|---:|---:|---:|---:|---:|---:|
| `ill_conditioned_quadratic` | `oracle_one_step_beta_grid` | `am_mgd_lambda0` | 0.064 | -0.035 | 0.064 | `False` |
| `nonstationary_center_jump` | `oracle_one_step_beta_grid` | `am_mgd_lambda0` | 0.637 | 0.239 | 0.637 | `False` |
| `nonstationary_curvature_flip` | `oracle_one_step_beta_grid` | `am_mgd_lambda1` | 0.123 | -0.117 | 0.123 | `False` |
| `scalar_stationary` | `oracle_one_step_beta_grid` | `am_mgd_lambda1` | 0.062 | -0.110 | 0.062 | `False` |

Interpretation: the AM rule can behave like an automatic soft-restart mechanism, but on these bounded quadratics the same effect is matched or beaten by fixed beta, known-change reset schedules, AdamW-style normalization, or the one-step beta oracle. That makes this a control result, not an admission signal.

## Limitations

- This is a CPU toy diagnostic, not a neural-network optimizer benchmark.
- The AM-AdamW Equation 14 preconditioned beta was not implemented; AdamW appears only as a simple control.
- The one-step oracle has access to the current toy objective and is intentionally stronger than a deployable schedule.
- No cached-gradient no-update replay was run; the minimum scalar and quadratic diagnostics were enough to decide the gate.

## Recommendation

Stop/archive C80 at diagnostic stage. Do not admit an optimizer smoke unless a future implementation of exact AM-AdamW shows a source-specific signal that beats simple reset/schedule and oracle-beta controls on the same nonstationary toy cells without stationary regression.

## Changed Files

- `/workspace/research/cycle-adaptive-memory-momentum/adaptive_memory_momentum_diag.py`
- `/workspace/research/cycle-adaptive-memory-momentum/artifacts/C80_adaptive_memory_momentum_20260501T062300Z/diagnostic_rows.csv`
- `/workspace/research/cycle-adaptive-memory-momentum/artifacts/C80_adaptive_memory_momentum_20260501T062300Z/scenario_summary.csv`
- `/workspace/research/cycle-adaptive-memory-momentum/artifacts/C80_adaptive_memory_momentum_20260501T062300Z/summary.json`
- `/workspace/reports/C80_adaptive_memory_momentum.md`
