# C2 Optimizer Probes: Tiny Oja Quadratic Probe

## Summary
This fast-lane continuation added residual-tail fallback variants to the C2 Oja quadratic probe. The new variants keep the online rank-`4` Oja state, use the same low-rank projected or eigen-preconditioned direction as the previous C2 run, and add a small SGD step on the residual gradient outside the tracked subspace.

Decision: **revise**. oja_eigen_precond_sgd_tail: mean final loss 0.019866 is >10% above Adam 0.000147843, wall time 9.21x Adam; oja_projected_sgd_tail: wall time 7.59x Adam

Cross-cycle update: the C2 tail run was already complete when the C1/C3 constraints arrived, so the requested diagnostics were not included in this run and the completed run was not restarted.

Cross-cycle interpretation constraint: broad online projection novelty is crowded by OSD/Ori-style work. C2 must not propose neural training for projected-gradient rule 1 as a novel method from this result alone; any projected-gradient interpretation first needs diagnostics against OSD/Ori/GaLore-like behavior.

## Method
- Run ID: `C2_optimizer_probe_tail_20260501T011900Z`
- Previous comparison run: `C2_optimizer_probe_20260501T000200Z`
- Script: `/workspace/research/cycle-oja-optimizer-probes/oja_quadratic_probe.py`
- Metrics artifact: `/workspace/research/cycle-oja-optimizer-probes/C2_optimizer_probe_tail_20260501T011900Z_metrics.json`
- JSONL log: `/workspace/logs/C2_C2_optimizer_probe_tail_20260501T011900Z.jsonl`
- Device and dtype: `cpu`, `float32`
- Problem: vector dimension `64`, Oja rank `4`, `800` steps, batch size `128`, seeds `0,1,2,3,4`
- Objective metric: exact population quadratic loss, not minibatch training loss
- Threshold: population loss <= `0.001`
- Tail fallback learning rate: `0.003` for both tail variants, chosen conservatively below the SGD baseline learning rate `0.015`
- Total wall time: `6.610` seconds
- Peak resident memory from `resource.getrusage`: `655.9` MB

Command run:

```bash
uv run --with torch python /workspace/research/cycle-oja-optimizer-probes/oja_quadratic_probe.py --run-id C2_optimizer_probe_tail_20260501T011900Z --write-report
```

## Results
| Optimizer | Final loss mean | Final loss std | Threshold hits | Median steps to threshold | Mean wall time (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| adam | 0.000147843 | 4.56e-05 | 5/5 | 208 | 0.0361 |
| oja_eigen_precond | 0.030665 | 0.0278 | 3/5 | 313 | 0.3147 |
| oja_eigen_precond_sgd_tail | 0.019866 | 0.0209 | 4/5 | 214 | 0.3322 |
| oja_projected | 0.00198456 | 0.000894 | 1/5 | 43 | 0.2991 |
| oja_projected_sgd_tail | 0.000102076 | 1.92e-05 | 5/5 | 109 | 0.2738 |
| sgd | 1.96589e-05 | 9.69e-06 | 5/5 | 41 | 0.0340 |

## Comparison To Previous C2 Run
| Optimizer | Previous final loss mean | New final loss mean | New threshold hits | New/Adam wall time | Gate status |
| --- | ---: | ---: | ---: | ---: | --- |
| adam | 0.000147843 | 0.000147843 | 5/5 | 1.00x | reference |
| oja_eigen_precond | 0.030665 | 0.030665 | 3/5 | 8.72x | reference |
| oja_eigen_precond_sgd_tail | n/a | 0.019866 | 4/5 | 9.21x | fail |
| oja_projected | 0.00198456 | 0.00198456 | 1/5 | 8.29x | reference |
| oja_projected_sgd_tail | n/a | 0.000102076 | 5/5 | 7.59x | fail |
| sgd | 1.96589e-05 | 1.96589e-05 | 5/5 | 0.94x | reference |

Tail performance gate: a tail variant only clears the local performance screen if it reaches population loss <= `1e-3` on at least `4/5` seeds, is within `10%` of Adam final loss, and stays under `1.5x` Adam wall time. Passing this local screen is not enough for neural promotion until the C1/C3 diagnostic gate below is complete.

## Negative And Null Findings
- The tail variants test whether a small residual-gradient fallback fixes the known blind spot where pure low-rank Oja ignores target components outside the tracked subspace.
- Any gate failure here is narrow evidence about this CPU quadratic probe only. The probe still does not test neural nonstationarity, layerwise scaling, mixed precision, or large parameter tensors.
- C1 found that broad online projection novelty is crowded by OSD/Ori-style work. Do not propose neural training for the projected-gradient rule as a novel method from this result alone; require explicit diagnostics against OSD/Ori/GaLore-like behavior first.

## Analysis
The run preserves the same synthetic problem, seeds, steps, batch size, and baseline learning rates as the previous C2 result. The only added optimizer behavior is the residual-tail SGD term. This makes the tail comparison directly attributable to adding `grad - P grad` updates, subject to the light hand tuning noted above.

## Limitations
- This is a toy CPU vector-parameter experiment, not a neural network optimizer benchmark.
- Learning rates were hand-tuned lightly, not searched equally across optimizers. The tail learning rate was not swept.
- The stochastic gradients come from synthetic linear regression; real training nonstationarity, warmup, and layerwise scaling are untested.
- The Oja variants still pay per-step QR orthonormalization overhead in Python/PyTorch, which is visible in wall-clock comparisons at this small dimension.
- Results are preliminary five-seed evidence for deciding the next probe, not a benchmark conclusion.

## Recommendation
Revise: oja_eigen_precond_sgd_tail: mean final loss 0.019866 is >10% above Adam 0.000147843, wall time 9.21x Adam; oja_projected_sgd_tail: wall time 7.59x Adam

This remains a revise/not-promote decision because wall time fails the gate even though `oja_projected_sgd_tail` passes the loss criterion.

## Next CPU Diagnostic Gate
Before interpreting the C2 tail follow-up, proposing neural training, or making broad novelty claims, run a CPU-only diagnostic pass on the same quadratic setup and report:

- Oja update direction versus normalized-momentum/update cosine, per optimizer and seed.
- Residual gradient energy outside the tracked Oja subspace/factors, `||grad - P grad||^2 / ||grad||^2`, with seed-level and step-averaged summaries.
- Effective eigen scaling coefficient or exponent for eigen-preconditioned/matrix-style rules, so `oja_eigen_precond` and `oja_eigen_precond_sgd_tail` can be checked for degenerate normalized-momentum, Shampoo-like, or GaLore-like behavior.
- OSD/Ori/GaLore-like comparison notes for projected-gradient variants before any novelty claim or neural probe proposal.

This diagnostic gate should reuse CPU defaults where possible, stay under the same 10-minute budget, and avoid GPU use unless a later team lead decision admits it.

## Diagnostic Pass Update
- Diagnostic report `/workspace/research/cycle-oja-optimizer-probes/C2_optimizer_diagnostics_20260501T013000Z_report.md` from run `C2_optimizer_diagnostics_20260501T013000Z`.
- Gate recommendation after diagnostics: revise; do not promote neural training yet.

## Projector-Residual Comparator Update
- Comparator report `/workspace/research/cycle-oja-optimizer-probes/C2_projector_residual_comparator_20260501T013100Z_report.md` from run `C2_projector_residual_comparator_20260501T013100Z`.
- Gate recommendation after comparator: **revise**. explicit baselines are competitive but did not satisfy the strict lower-wall match rule in this run:
- Superseded by corrected wall-accounting run `C2_projector_residual_comparator_20260501T013300Z`; the earlier comparator charged explicit baselines for diagnostic-only shadow Oja cosine computation.

## Projector-Residual Comparator Update
- Comparator report `/workspace/research/cycle-oja-optimizer-probes/C2_projector_residual_comparator_20260501T013300Z_report.md` from run `C2_projector_residual_comparator_20260501T013300Z`.
- Gate recommendation after comparator: **stop/reposition**. explicit projector+residual baselines match Oja within 10% loss at lower wall time: oracle_topk_projector_sgd_tail loss=2.37208e-05, wall=0.33x Oja
- Superseded by final corrected wall-accounting run `C2_projector_residual_comparator_20260501T013500Z`, which also subtracts diagnostic-only cosine computation time from explicit-baseline wall measurements.

## Projector-Residual Comparator Update
- Comparator report `/workspace/research/cycle-oja-optimizer-probes/C2_projector_residual_comparator_20260501T013500Z_report.md` from run `C2_projector_residual_comparator_20260501T013500Z`.
- Gate recommendation after comparator: **stop/reposition**. explicit projector+residual baselines match Oja within 10% loss at lower wall time: oracle_topk_projector_sgd_tail loss=2.37208e-05, wall=0.27x Oja

## Drifting-Basis Rescue Probe Update
- Drifting-basis rescue report `/workspace/research/cycle-oja-optimizer-probes/C2_drifting_basis_rescue_20260501T013541Z_report.md` from run `C2_drifting_basis_rescue_20260501T013541Z`.
- Gate recommendation after drifting-basis rescue probe: **revise**. continuous Oja clears adaptation deltas against the required baselines, but wall time is 8.73x Adam and needs a credible <=1.5x implementation path before promotion.

## Drifting-Basis Rescue Probe Update
- Drifting-basis rescue report `/workspace/research/cycle-oja-optimizer-probes/C2_drifting_basis_rescue_20260501T013621Z_report.md` from run `C2_drifting_basis_rescue_20260501T013621Z`.
- Gate recommendation after drifting-basis rescue probe: **stop/pivot**. continuous Oja does not beat frozen/stale/periodic projectors by >=20% on the defined post-shift adaptation metrics: stale_oracle_projector_sgd_tail: AUC gain 63.0%, lag gain -25.2%

## Drifting-Basis Rescue Probe Update
- Drifting-basis rescue report `/workspace/research/cycle-oja-optimizer-probes/C2_drifting_basis_rescue_20260501T013700Z_report.md` from run `C2_drifting_basis_rescue_20260501T013700Z`.
- Gate recommendation after drifting-basis rescue probe: **stop/pivot**. continuous Oja does not beat frozen/stale/periodic projectors by >=20% on the defined post-shift adaptation metrics: stale_oracle_projector_sgd_tail: AUC gain 63.0%, lag gain -25.2%



## Direct-Leading-Vector Probe Update
- Direct-vector report `/workspace/research/cycle-oja-optimizer-probes/C2_direct_vector_20260501T014030Z_report.md` from run `C2_direct_vector_20260501T014030Z`.
- Gate recommendation after direct-vector probe: **stop/pivot**. direct Oja does not win the mismatch task: loss 0.0735587 vs best simple baseline 0.0041888.

## Damped Eigen-Tail Probe Update
- Eigen-tail report `/workspace/research/cycle-oja-optimizer-probes/C2_oja_eigen_tail_20260501T020300Z_report.md` from run `C2_oja_eigen_tail_20260501T020300Z`.
- Gate recommendation after damped eigen-tail probe: **stop/revise**. ill_conditioned_low_rank_tail: best Oja oja_eigen_tail_alpha_0p5 loss 0.0152918 is matched by low-rank oracle loss 0.00609804, periodic SVD loss 0.00163647, diagonal loss 0.00292494; ill_conditioned_low_rank_tail: best Oja loss 0.0152918 is >1.5x Adam 0.00808941; covariance_curvature_mismatch: best Oja oja_eigen_tail_alpha_0p5 loss 0.71339 is matched by periodic SVD loss 0.0607575; covariance_curvature_mismatch: best Oja wall 1.76x Adam

## Damped Eigen-Tail Probe Update
- Eigen-tail report `/workspace/research/cycle-oja-optimizer-probes/C2_oja_eigen_tail_corrected_20260501T020900Z_report.md` from run `C2_oja_eigen_tail_corrected_20260501T020900Z`.
- Gate recommendation after damped eigen-tail probe: **stop/revise**. ill_conditioned_low_rank_tail: best Oja oja_eigen_tail_alpha_0p5 loss 0.0152918 is matched by low-rank oracle loss 0.00609804, periodic SVD loss 0.00163647, diagonal loss 0.00292494; ill_conditioned_low_rank_tail: best Oja loss 0.0152918 is >1.5x Adam 0.00808941; ill_conditioned_low_rank_tail: best Oja wall 1.68x Adam; covariance_curvature_mismatch: best Oja oja_eigen_tail_alpha_0p5 loss 0.71339 is matched by periodic SVD loss 0.0607575; covariance_curvature_mismatch: best Oja wall 1.78x Adam
- Note: this corrected run supersedes `C2_oja_eigen_tail_20260501T020300Z`; the earlier generated artifact used the same headline decision but had a low-rank curvature-oracle eigenvalue ordering bug in the mismatch control.

## Event-Burst Oja Projector Maintenance Update
- Event-burst projector-maintenance report `/workspace/research/cycle-oja-optimizer-probes/C2_event_burst_oja_projector_20260501T020116Z_report.md` from run `C2_event_burst_oja_projector_20260501T020116Z`.
- Gate recommendation after event-burst state-maintenance probe: **revise/promote-control-signal**. event-burst Oja matched continuous-Oja adaptation within the local lag/distance rule using <=50% of continuous Oja updates and beat frozen/fixed schedules on captured energy.

## Event-Burst Oja Projector Maintenance Update
- Event-burst projector-maintenance report `/workspace/research/cycle-oja-optimizer-probes/C2_event_burst_oja_projector_corrected_20260501T020221Z_report.md` from run `C2_event_burst_oja_projector_corrected_20260501T020221Z`.
- Gate recommendation after event-burst state-maintenance probe: **stop**. event wall time 0.96x continuous is not <=0.75x; event post-switch captured energy is not >=90% of continuous Oja; event drift captured energy is not >=90% of continuous Oja; event detector has 8.4 false triggers/seed on average
- Note: this corrected decision gate supersedes `C2_event_burst_oja_projector_20260501T020116Z`, which used a too-loose promotion rule that did not require wall-time reduction or captured-energy closeness to continuous Oja.


## Real-Gradient Oja Trace Diagnostic Update
- Real-gradient trace report `/workspace/research/cycle-oja-optimizer-probes/C2_real_gradient_oja_trace_20260501T030000Z_report.md` from run `C2_real_gradient_oja_trace_20260501T030000Z`.
- Gate recommendation: **stop/revise**. Oja/SVD skip-use agreement 0.5 < 0.80

## Real-Gradient Oja Trace Diagnostic Update
- Real-gradient trace report `/workspace/research/cycle-oja-optimizer-probes/C2_real_gradient_oja_trace_20260501T031500Z_report.md` from run `C2_real_gradient_oja_trace_20260501T031500Z`.
- Gate recommendation: **stop/revise**. Oja/SVD skip-use agreement 0.5 < 0.80

## Real-Gradient Oja Trace Sensitivity Update
- Supplementary sensitivity report `/workspace/research/cycle-oja-optimizer-probes/C2_real_gradient_oja_trace_oja_lr1_20260501T032000Z_report.md` from run `C2_real_gradient_oja_trace_oja_lr1_20260501T032000Z`.
- Gate recommendation remains **stop/revise**. Raising scaled Oja lr from `0.2` to `1.0` improved Oja/SVD skip-use agreement from `0.50` to `0.75`, but it still missed the `>=0.80` gate; false low-rank positives stayed at `0/20`.

## Real-Gradient Oja Trace Diagnostic Update
- Real-gradient trace report `/workspace/research/cycle-oja-optimizer-probes/C2_real_gradient_oja_trace_raw_20260501T033000Z_report.md` from run `C2_real_gradient_oja_trace_raw_20260501T033000Z`.
- Gate recommendation: **stop/revise**. Oja/SVD skip-use agreement 0.55 < 0.80


## C2 Real-Gradient Trace Offline Reanalysis: C2_real_gradient_trace_reanalysis_20260501T041500Z

- Report: `/workspace/research/cycle-oja-optimizer-probes/C2_real_gradient_trace_reanalysis_20260501T041500Z_report.md`
- Metrics: `/workspace/research/cycle-oja-optimizer-probes/C2_real_gradient_trace_reanalysis_20260501T041500Z_metrics.json`
- Best run: `C2_real_gradient_oja_trace_oja_lr1_20260501T032000Z`
- Gate pass: `False`; fc2 miss fixed: `True`
- Recommendation: `stop_real_gradient_diagnostic_or_collect_broader_traces`
- Reasons: best C3 balanced accuracy 0.6666666666666667 is below 0.80; best lazy-SVD oracle-distance balanced accuracy 0.45 is below 0.80


## C2 Broader Static Real-Gradient Trace Update: C2_broader_static_real_gradient_trace_20260501T043000Z

- Superseded by `C2_broader_static_real_gradient_trace_20260501T044000Z`, which keeps the JSONL log inside the C2 workspace artifact tree.
- Report: `/workspace/research/cycle-oja-optimizer-probes/C2_broader_static_real_gradient_trace_20260501T043000Z_report.md`
- Metrics: `/workspace/research/cycle-oja-optimizer-probes/C2_broader_static_real_gradient_trace_20260501T043000Z_metrics.json`
- Factors: `/workspace/research/cycle-oja-optimizer-probes/C2_broader_static_real_gradient_trace_20260501T043000Z_factors.pt`
- Gate pass: `False`; recommendation: `stop_or_revise_static_trace_diagnostic`
- Key result: overall definite-label balanced accuracy 0.34579439252336447 < 0.80; lazy-SVD mandatory-refresh balanced accuracy 0.29365079365079366 < 0.80
- Eligible tensors: `7` / `6`; CPU-only: `True`; wall time: `2.181` sec.


## C2 Broader Static Real-Gradient Trace Update: C2_broader_static_real_gradient_trace_20260501T044000Z

- Report: `/workspace/research/cycle-oja-optimizer-probes/C2_broader_static_real_gradient_trace_20260501T044000Z_report.md`
- Metrics: `/workspace/research/cycle-oja-optimizer-probes/C2_broader_static_real_gradient_trace_20260501T044000Z_metrics.json`
- Factors: `/workspace/research/cycle-oja-optimizer-probes/C2_broader_static_real_gradient_trace_20260501T044000Z_factors.pt`
- Gate pass: `False`; recommendation: `stop_or_revise_static_trace_diagnostic`
- Key result: overall definite-label balanced accuracy 0.34579439252336447 < 0.80; lazy-SVD mandatory-refresh balanced accuracy 0.29365079365079366 < 0.80
- Eligible tensors: `7` / `6`; CPU-only: `True`; wall time: `2.09` sec.


## C2 Broader Trace Calibration Sweep Update: C2_broader_trace_calibration_sweep_20260501T023408Z

- Report: `/workspace/research/cycle-oja-optimizer-probes/C2_broader_trace_calibration_sweep_20260501T023408Z_report.md`
- Metrics: `/workspace/research/cycle-oja-optimizer-probes/C2_broader_trace_calibration_sweep_20260501T023408Z_metrics.json`
- Decision: `structural_stop_for_oja_diagnostics_on_this_trace`; calibration-rescuable: `False`
- Best config: rank `4`, oja_lr `0.3`, rho `0.01`, scope `row_norm`, use threshold `0.75`, residual threshold `0.3`; balanced accuracy `0.8095`, false-use `0`, false-skip `0.381`.
- Runtime: `105.6` sec for `48` trace runs and `2304` scored configs; factor storage disabled.
