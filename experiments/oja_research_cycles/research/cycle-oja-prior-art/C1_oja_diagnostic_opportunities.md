# C1 Ranked Opportunities: Oja As Diagnostic And Control Signal

Manager: M1 Rawls  
Cycle: C1 `prior-art-bounds`  
Access date: 2026-05-01  
Basis: `/workspace/research/cycle-oja-prior-art/C1_oja_diagnostic_opportunities_notes.md`  
Compute: no GPU, no training

## Summary

Projected/residual, direct-vector, and damped eigen-tail update rules all failed cheap gates. The viable pivot is not "Oja replaces Adam"; it is Oja/streaming PCA as instrumentation for low-rank optimizer decisions: rank allocation, projector refresh scheduling, phase-change detection, low-rankness measurement, gradient-noise subspace monitoring, and eventually optimizer switching if diagnostics prove predictive.

Novelty-safe wording:

- "Oja/GHA state is used as a diagnostic or control signal for low-rank optimizer maintenance."
- "The probes test whether cheap streaming subspace statistics predict when GaLore-style projection, refresh, or fallback is appropriate."
- "This is a diagnostic/control ablation, not a new optimizer or a new streaming PCA method."

## Ranked Opportunities

| Rank | Opportunity | Status | Prior-art threats | Why keep or defer |
| ---: | --- | --- | --- | --- |
| 1 | Event-triggered or burst projector maintenance | Novelty-crowded but useful ablation | Q-GaLore adaptive SVD cadence; OSD/Ori online projector updates; PCA process monitoring | Highest value: directly addresses SVD cost and C3 shift-lag failures without claiming Oja is the optimizer. |
| 2 | Layerwise rank allocation diagnostics | Novelty-safe as internal diagnostic; crowded as adaptive rank method | GaLore/Q-GaLore, LoRA/PEFT rank allocation, low-rank gradient papers | Good C3/C2 bridge: Oja spectra can say where low-rank assumptions hold or fail. |
| 3 | Phase-change detection | Novelty-crowded but useful ablation | Sequential subspace change detection, PCA `T^2`/SPE monitoring, CUSUM/Shewhart | Useful as logging/control, not as calibrated detection science. |
| 4 | Gradient-noise subspace safety flag | Novelty-safe as warning diagnostic; crowded as SGD-noise science | Gradient noise scale, anisotropic SGD noise, curvature/noise alignment literature | Can prevent bad Oja/low-rank update claims when covariance top direction is noise-dominated. |
| 5 | Stable/effective-rank measurement harness | Novelty-safe but infrastructure | Standard stable/effective rank metrics, gradient compression literature | Useful to standardize decisions and avoid false promotion. |
| 6 | Optimizer switching from subspace diagnostics | Defer | Adaptive schedules, Q-GaLore, gradient-noise-scale control | Too many degrees of freedom until probes 1/2/4 show predictive diagnostics. |

## Prior-Art Anchors

- GaLore: periodic SVD low-rank projection; any refresh work must compare to GaLore-style periodic SVD.
- Q-GaLore: already adapts projection updates based on layerwise subspace convergence and SVD cost.
- OSD/Ori: already occupy online PCA/Oja-family projector maintenance.
- Subspace change detection and PCA process monitoring: residual/score/CUSUM-style triggers are not novel.
- Gradient Descent Happens in a Tiny Subspace: supports measuring subspace stability and rank demand.
- Gradient noise scale and anisotropic SGD-noise work: scalar/noise baselines for any noise-subspace monitor.

## Five CPU Probes

### 1. Existing-Artifact Diagnostic Sufficiency Audit

Hypothesis: current C2/C3 artifacts contain scalar diagnostics that predict which Oja branches failed, beyond wall time alone.

Input: existing C2/C3 JSON metrics and reports under `/workspace/research/cycle-oja-optimizer-probes`, `/workspace/research/cycle-oja-degeneracy`, and `/workspace/reports`.

Probe shape:

```bash
uv run python /workspace/research/cycle-oja-prior-art/probe_artifact_diagnostic_audit.py \
  --c2-dir /workspace/research/cycle-oja-optimizer-probes \
  --c3-dir /workspace/research/cycle-oja-degeneracy \
  --out /workspace/research/cycle-oja-prior-art/C1_artifact_diagnostic_audit.json
```

Baseline: wall-time-only predictor and `always stop`.

Metric/decision: pass if at least two non-wall-time diagnostics improve leave-one-family-out stop/revise prediction by `>=0.15` absolute accuracy or identify the local reheat near-miss as distinct. Failure mode: logs are not uniform enough; then output a logging-gap report.

### 2. Oja-Local Adaptive Refresh Scheduler

Hypothesis: Oja-local residual/score/stress signals can reduce SVD refreshes while preserving adaptation on abrupt/rotating streams.

Probe shape:

```bash
uv run --with torch python /workspace/research/cycle-oja-prior-art/probe_oja_adaptive_refresh.py \
  --d 16 --rank 2 --steps 600 --burn-in 100 --seeds 0 1 2 \
  --streams stationary abrupt_switch rotating equal_eigs tail_energy \
  --refresh-budget 8 16 32 \
  --out /workspace/research/cycle-oja-prior-art/C1_oja_adaptive_refresh_results.json
```

Baselines: fixed periodic SVD, plain Oja/QR, random same-budget refresh, oracle event refresh.

Metric/decision: pass if abrupt-switch lag is within `1.25x` fixed-period SVD, refreshes are `<=50%` of fixed SVD on stationary/rotating streams, and equal/tail false refreshes are below half of fixed-period refresh count. Failure mode: detector tracks tail/norm rather than subspace change.

### 3. Budgeted Rank Allocation From Oja Spectrum

Hypothesis: Oja eigenvalue/residual proxies allocate fixed rank budget better than uniform rank on layer-like spectra.

Probe shape:

```bash
uv run --with torch python /workspace/research/cycle-oja-prior-art/probe_oja_rank_allocator.py \
  --layers 24 --total-rank 96 --steps 400 --seeds 0 1 2 3 4 \
  --spectra steep flat mixed drifting tail_heavy \
  --out /workspace/research/cycle-oja-prior-art/C1_oja_rank_allocator_results.json
```

Baselines: uniform rank, parameter-count-proportional rank, random same-budget rank, oracle rank from true spectra.

Metric/decision: pass if residual tail mass drops by `>=20%` versus uniform on at least 4/5 seeds and oracle regret is within `20%` on stationary spectra. Failure mode: rank churn or lag under drift; flat spectra make allocation arbitrary.

### 4. Mean-Gradient Versus Noise-Subspace Guard

Hypothesis: Oja covariance diagnostics identify when low-rank covariance modes are noise-dominated and unsafe, beyond scalar gradient-noise scale.

Probe shape:

```bash
uv run --with torch python /workspace/research/cycle-oja-prior-art/probe_noise_subspace_guard.py \
  --d 64 --rank 4 --steps 1000 --batch-sizes 8 32 128 \
  --mean-cov-angles 0 45 90 --spike-strengths 0.5 2 8 \
  --out /workspace/research/cycle-oja-prior-art/C1_noise_subspace_guard_results.json
```

Baselines: scalar gradient-noise scale, EMA momentum direction, random subspace, oracle mean/covariance angle.

Metric/decision: pass if Oja guard AUROC exceeds scalar noise-scale AUROC by `>=0.10` for unsafe covariance-top cases and false block rate is `<10%` when mean and covariance align. Failure mode: without curvature, the guard can only flag mismatch, not whether a noisy mode helps escape.

### 5. Switch/Schedule Replay Guard

Hypothesis: subspace diagnostics would have routed failed Oja branches to simple baselines early enough to reduce regret or compute.

Probe shape:

```bash
uv run --with torch python /workspace/research/cycle-oja-prior-art/probe_oja_switch_replay.py \
  --logs /workspace/logs \
  --c2-dir /workspace/research/cycle-oja-optimizer-probes \
  --c3-dir /workspace/research/cycle-oja-degeneracy \
  --policies always_oja always_adam always_periodic_svd residual_guard rank_guard noise_guard \
  --out /workspace/research/cycle-oja-prior-art/C1_oja_switch_replay_results.json
```

Baselines: always Oja, best simple baseline from original reports, fixed periodic SVD, oracle best branch.

Metric/decision: pass if a predeclared guard avoids at least 3/4 known failed Oja promotions, gives up no more than `10%` on the near-miss detector case, and reduces expected compute by `>=25%` versus running every branch to completion. Failure mode: replay overfits tiny synthetic failures or becomes equivalent to "never run Oja."

## Next Gate Recommendation

C2 should run Probe 2 first: event-triggered/burst projector maintenance against fixed periodic SVD, random same-budget refresh, and oracle event refresh. C3 should run Probe 3 and optionally Probe 1 to standardize rank/signal diagnostics. Keep GPU and neural training closed until a CPU diagnostic/control probe passes, the claim is limited to diagnostics/control, and a skeptic review confirms the result is not just Q-GaLore/OSD/Ori under another name.

