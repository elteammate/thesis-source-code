# C2 Optimizer Probe Diagnostics

## Summary
This CPU diagnostic pass reused the existing synthetic quadratic defaults and Oja optimizer variants. It compares each Oja variant's actual parameter displacement against same-trajectory baseline descent directions: SGD `-grad`, Adam `-(m_hat / (sqrt(v_hat) + eps))`, and normalized momentum `-m / ||m||` where `m = 0.9*m + 0.1*grad`. Recommendation: **revise**, not promote. The projected-tail update is more SGD-aligned than pure projection (`0.8445` vs `0.5131`) because it includes an explicit residual step; it still leaves high mean residual energy outside the Oja subspace (`0.6413`). Previous tail wall time was `7.59x` to `9.21x` Adam, above the `<=1.5x` promotion path.

## Method
- Run ID: `C2_optimizer_diagnostics_20260501T013000Z`
- Script: `/workspace/research/cycle-oja-optimizer-probes/oja_quadratic_diagnostics.py`
- Metrics artifact: `/workspace/research/cycle-oja-optimizer-probes/C2_optimizer_diagnostics_20260501T013000Z_metrics.json`
- JSONL log: `/workspace/logs/C2_C2_optimizer_diagnostics_20260501T013000Z.jsonl`
- Device and dtype: `cpu`, `float32`
- Problem: vector dimension `64`, Oja rank `4`, `800` steps, batch size `128`, seeds `0,1,2,3,4`
- Total wall time: `8.743` seconds
- Peak resident memory from `resource.getrusage`: `660.0` MB

Command run:

```bash
uv run --with torch python /workspace/research/cycle-oja-optimizer-probes/oja_quadratic_diagnostics.py --run-id C2_optimizer_diagnostics_20260501T013000Z --write-report
```

The Adam and normalized-momentum baselines are diagnostic states evaluated on each Oja variant's own gradient stream. This isolates update-rule direction at the same parameter point; it is not a separate Adam trajectory comparison.

## Direction And Residual Diagnostics
| Oja variant | Cos vs SGD update | Cos vs Adam update | Cos vs normalized momentum | Residual energy mean | Residual energy max |
| --- | ---: | ---: | ---: | ---: | ---: |
| oja_eigen_precond | 0.8208 | 0.4332 | 0.5588 | 0.0784 | 0.9881 |
| oja_eigen_precond_sgd_tail | 0.8405 | 0.4859 | 0.6216 | 0.0598 | 0.9805 |
| oja_projected | 0.5131 | 0.0693 | 0.0910 | 0.6959 | 0.9985 |
| oja_projected_sgd_tail | 0.8445 | 0.2349 | 0.3287 | 0.6413 | 0.9966 |

Residual energy is `||grad - P grad||^2 / ||grad||^2` after the Oja state update for that step, matching the state used by the variant's actual update.

## Eigen And Preconditioning Diagnostics
| Oja eigen variant | Corrected eigenvalue min/median/max | Scale min/median/max | Median |coeff| -> |coeff/sqrt(lambda)| | Log-log slope |
| --- | ---: | ---: | ---: | ---: |
| oja_eigen_precond | 0.0003434 / 0.8038 / 2.147e+05 | 0.002158 / 1.115 / 53.97 | 0.1506 -> 0.2057 | 0.6831 |
| oja_eigen_precond_sgd_tail | 0.0002759 / 0.8382 / 2.147e+05 | 0.002158 / 1.092 / 60.2 | 0.157 -> 0.2334 | 0.6684 |

The log-log slope fits `log(|coeff / sqrt(lambda)|)` against `log(|coeff|)` across rank components and steps. It is a rough diagnostic only: the fitted relation mixes time-varying Oja vectors, changing corrected eigenvalues, and coefficients from a nonstationary optimizer trajectory.

## Projector Timing Diagnostics
| Oja variant | Mean projector delta | Changed >1e-6 | Changed >1e-3 | Mean wall time (s/seed) |
| --- | ---: | ---: | ---: | ---: |
| oja_eigen_precond | 0.025689 | 1.000 | 0.896 | 0.4607 |
| oja_eigen_precond_sgd_tail | 0.025389 | 1.000 | 0.891 | 0.4663 |
| oja_projected | 0.002512 | 1.000 | 0.081 | 0.3720 |
| oja_projected_sgd_tail | 0.002097 | 1.000 | 0.039 | 0.4150 |

C2 maintains a continuous online projector: every Oja variant calls `OjaState.update` on every optimizer step, updates `V <- qr(V + eta * g * (V^T g)^T)`, and then uses the post-update projector in the same step. The measured projector deltas show the state changes on essentially every step at the `1e-6` threshold. This differs mechanically from periodic SVD or recomputed projector baselines such as GaLore-like timing, but it is still a projected-gradient method until diagnostics show useful behavior beyond known projector-plus-residual baselines. No novelty claim follows from this run.

## Analysis
- `oja_projected_sgd_tail` is much more aligned with SGD than pure projection because its actual update includes an explicit residual-gradient term, but residual energy remains high. This supports treating the useful tail result as a projected-gradient plus SGD residual baseline unless a later diagnostic separates the Oja component's contribution.
- Pure `oja_projected` keeps substantial residual energy outside the tracked rank-`4` subspace, which explains why the prior tail fallback helped loss on this quadratic.
- Eigen variants use corrected eigenvalues and per-component `1/sqrt(lambda)` scales. The simple slope should not be read as a rigorous exponent; it is a quick degeneracy check for whether preconditioning is behaving like a qualitatively different transformation.
- Prior C2 wall-time evidence remains binding: tail variants were `7.59x` to `9.21x` Adam on this CPU probe, far from the requested plausible path to `<=1.5x` Adam.

## Limitations
- This is a toy CPU vector-parameter diagnostic, not neural training.
- Baseline directions are evaluated on Oja trajectories, so they answer local update similarity, not end-to-end optimizer trajectory equivalence.
- Learning rates and Oja rank are inherited from the previous probe rather than retuned.
- Projector timing is measured by subspace delta, not by profiler attribution or optimized fused kernels.

## Next Gate Recommendation
**Revise.** Do not promote neural projected-gradient training from C2 yet. The next useful revision would either isolate the Oja low-rank component against an explicit projected-gradient plus SGD-residual baseline at equal wall time, or produce an implementation sketch showing how continuous Oja updates could plausibly approach `<=1.5x` Adam wall time. Without that, the current evidence is compatible with a known projector/residual baseline plus expensive per-step QR.
