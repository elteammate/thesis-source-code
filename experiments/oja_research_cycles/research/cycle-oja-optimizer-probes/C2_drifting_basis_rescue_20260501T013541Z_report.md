# C2 Drifting-Basis Quadratic Rescue Probe

## Summary
This CPU toy probe tests only whether continuous `oja_projected_sgd_tail` has a nonstationary adaptation advantage after the quadratic's top covariance and target subspace switch. Recommendation: **revise**. continuous Oja clears adaptation deltas against the required baselines, but wall time is 8.73x Adam and needs a credible <=1.5x implementation path before promotion.

## Method
- Run ID: `C2_drifting_basis_rescue_20260501T013541Z`
- Script: `/workspace/research/cycle-oja-optimizer-probes/oja_drifting_basis_rescue_probe.py`
- Metrics artifact: `/workspace/research/cycle-oja-optimizer-probes/C2_drifting_basis_rescue_20260501T013541Z_metrics.json`
- JSONL log: `/workspace/logs/C2_C2_drifting_basis_rescue_20260501T013541Z.jsonl`
- Device and dtype: `cpu`, `float32`
- Synthetic problem: dimension `64`, rank `4`, steps `800`, shift step `400`, batch size `128`, seeds `0,1,2,3,4`
- Drift: at step `401`, the true top-`4` covariance/target subspace switches to an orthogonal rank-`4` block from the same basis.
- Projector-tail scales: low-rank LR `0.012`, residual tail LR `0.003`; references use inherited SGD LR `0.015` and Adam LR `0.08`.
- Periodic SVD projector: recent-gradient window `64`, recompute period `50`.
- Rolling SVD projector: recent-gradient window `16`, recompute every step after rank support.
- Total wall time: `11.831` seconds; peak resident memory: `588.1` MB.

Command run:

```bash
uv run --with torch python /workspace/research/cycle-oja-optimizer-probes/oja_drifting_basis_rescue_probe.py --run-id C2_drifting_basis_rescue_20260501T013541Z --write-report
```

Metrics definitions:
- `Post AUC/step` is raw post-shift population loss summed over steps `401` through `800`, divided by the number of completed post-shift steps. Lower is better.
- `Lag median` is the median number of post-shift steps needed to recover to population loss `<= 0.001`. Missing lags mean the threshold was not hit.
- `Post hits` counts seeds that hit that threshold after the shift.
- `Cos to Oja post` is update cosine versus a shadow continuous-Oja tail update on the same gradient stream and trajectory for explicit projector baselines; Oja is `1.0` by definition.
- `Align pre/post/final` is `||V^T U_true||_F^2 / k` against the current true top-`k` subspace. Adam and SGD have no projector.

## Results
| Optimizer | Final loss | Post AUC/step | Lag median | Post hits | Wall/seed (s) | Wall/Adam | Wall/Oja | Cos to Oja post | Align pre | Align post | Align final |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| adam | 0.000203439 | 0.767389 | 262 | 5/5 | 0.0339 | 1.00x | 0.11x | n/a | n/a | n/a | n/a |
| sgd | 0.0195543 | 0.113765 | n/a | 0/5 | 0.0217 | 0.64x | 0.07x | n/a | n/a | n/a | n/a |
| oja_projected_sgd_tail | 0.0708328 | 0.154939 | n/a | 0/5 | 0.2960 | 8.73x | 1.00x | 1.0000 | 0.4772 | 0.5896 | 0.6998 |
| frozen_projector_sgd_tail | 0.135405 | 0.464018 | n/a | 0/5 | 0.1058 | 3.12x | 0.36x | 0.7966 | 0.0782 | 0.0658 | 0.0658 |
| stale_oracle_projector_sgd_tail | 0.031188 | 0.418241 | n/a | 0/5 | 0.1077 | 3.18x | 0.36x | 0.7764 | 1.0000 | 0.0000 | 0.0000 |
| periodic_svd_projector_sgd_tail | 0.056827 | 0.449351 | n/a | 0/5 | 0.1223 | 3.61x | 0.41x | 0.9025 | 0.7819 | 0.7148 | 0.7944 |
| rolling_svd_projector_sgd_tail | 0.0339085 | 0.129267 | n/a | 0/5 | 0.4386 | 12.94x | 1.48x | 0.9163 | 0.7394 | 0.7432 | 0.7260 |
| fresh_oracle_projector_sgd_tail | 0.138574 | 0.20288 | n/a | 0/5 | 0.1168 | 3.45x | 0.39x | 0.9074 | 1.0000 | 1.0000 | 1.0000 |

## Decision Rule
Promote or revise only if continuous Oja beats frozen, stale-oracle, and periodic projectors by `>=20%` on post-shift adaptation metrics while wall time is plausibly improvable toward `<=1.5x` Adam. The optional fresh oracle/current projector is included as an upper-bound reference and is not allowed to dominate the decision rule.

Decision: **revise**. continuous Oja clears adaptation deltas against the required baselines, but wall time is 8.73x Adam and needs a credible <=1.5x implementation path before promotion.

## Negative And Null Findings
- This does not reopen the stopped stationary projected-tail optimizer line. It is only a nonstationary rescue check.
- Rolling SVD and fresh oracle are context references, not promotion gates.
- Single toy quadratic evidence does not validate neural training behavior, layerwise scaling, mixed precision, distributed behavior, or optimizer novelty.

## Analysis
- Continuous Oja is valuable here only if its online state adapts faster than stale or scheduled projectors after the subspace switch. The table reports both loss adaptation (`Post AUC/step`, `Lag median`) and direct subspace tracking (`Align post`, `Align final`).
- Wall ratios are from this dense CPU implementation. Shadow-Oja diagnostic time is subtracted from explicit projector baseline wall time; SVD refresh time remains charged to SVD baselines.
- If Oja loses to stale or periodic projectors on adaptation, the likely pivot is away from continuous projector memory and toward event-triggered resets, cheap rolling projectors, or a different nonstationary signal.

## Limitations
- The drift is an abrupt orthogonal switch, not a gradual neural training phase transition.
- Learning rates are inherited from earlier C2 probes and were not swept equally per variant.
- The stochastic gradients are generated from synthetic linear regression with known population loss.
- Results are preliminary five-seed CPU toy evidence for the next C2 gate, not a benchmark conclusion.

## Next Gate Recommendation
**Revise**. continuous Oja clears adaptation deltas against the required baselines, but wall time is 8.73x Adam and needs a credible <=1.5x implementation path before promotion.
