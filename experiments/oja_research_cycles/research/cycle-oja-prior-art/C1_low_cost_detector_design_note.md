# C1 Design Note: Low-Cost Oja/GHA Change Detectors

Manager: M1 Rawls  
Cycle: C1 `prior-art-bounds`  
Access date: 2026-05-01  
Basis: `/workspace/research/cycle-oja-prior-art/C1_low_cost_detectors_notes.md`  
Compute: no GPU, no training

## Summary

C3 found SVD-triggered resets reduce Oja lag after covariance shifts but fail the cost story. The next rescue path should use only signals already available from streaming Oja/GHA state and gradients: residual energy, projected coefficients, eigenvalue/eigengap drift, Oja update stress, orthogonality drift, gradient norm spikes, and sign/cosine changes. CUSUM, Shewhart, EWMA, PCA residual monitoring, and subspace-change literature are useful inspiration, but calibrated change-point claims should not be imported into stochastic optimizer gradients.

The state claim remains honest only if detector state is inventoried separately and kept to scalars or small `O(k)` diagnostics. Window covariance, SVD buffers, PAST/RLS state, Adam moments, or gradient EMAs used as update directions break the Oja/GHA-only claim.

## Source Anchors

| Source | Relevance |
| --- | --- |
| [Oja 1982](https://www.cs.cmu.edu/afs/cs/user/bhiksha/WWW/courses/deeplearning/Fall.2016/pdfs/OJA.pca.pdf), [Sanger 1989](https://hasler.ece.gatech.edu/Courses/MachineLearning/FoundationalPapers/Sanger1989.pdf) | Core Oja/GHA state and projected coefficients. |
| [AdaOja](https://arxiv.org/abs/1905.12115) | Oja learning-rate stress and adaptive-step inspiration. |
| [onlinePCA forgetting docs](https://stat.ethz.ch/CRAN/web/packages/onlinePCA/refman/onlinePCA.html) | Forgetting factors for nonstationary online PCA. |
| PCA monitoring sources using score/residual statistics | Residual energy and score-space statistics as monitoring signals. |
| [NIST EWMA/control charts](https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc324.htm), [CUSUM/EWMA overview](https://www.jmp.com/en/statistics-knowledge-portal/quality-and-reliability-methods/control-charts/cusum-and-ewma-control-charts) | EWMA/CUSUM/Shewhart as detector templates only. |
| [Sequential subspace change detection](https://arxiv.org/abs/1811.03936) | Change detection for covariance/subspace shifts; baseline inspiration, not state-compatible main method. |
| [Grassmann geometry](https://math.mit.edu/~edelman/publications/geometry_of_algorithms.pdf) | Projector/principal-angle drift interpretation. |

## Detector 1: Residual EWMA/CUSUM

Statistic:

```text
y_t = Q_t^T g_t
r_t = ||g_t - Q_t y_t||_2^2 / (||g_t||_2^2 + eps)
z_r = (r_t - mu_r) / (sqrt(v_r) + eps)
s_r = max(0, rho s_r + z_r - kappa)
```

State: scalar `mu_r`, `v_r`, `s_r`, high-count, cooldown; optional scalar gradient-norm EWMA to label norm-only shocks.

Trigger: after warmup, fire if `z_r > tau` for `m` consecutive steps or `s_r > h`. Calibrate on stationary toy streams; do not use normal-control-chart thresholds as guarantees.

Action: first fire reheats Oja/GHA (`eta_high`, shorter eigenvalue memory); persistent high residual triggers partial reset of low-energy columns.

Cost: `O(dk)` using `Q^Tg` and `Qy`, both already natural for Oja/projected updates.

False positives:

- Equal eigenvalues: usually low if `k` covers the equal-eigen block, high if `k` cuts through it.
- Tail energy: persistent tail raises baseline; raw residual thresholds overfire, so use standardized change from baseline.
- Noisy gradients: heavy-tailed batches cause spikes; require persistence and cooldown.

State claim: still Oja/GHA-only with scalar detector state if used only for reset/reheat. Becomes near-Oja if residual continuously controls step size. Breaks claim if residual windows or covariance buffers are stored.

## Detector 2: Score-Shape And Eigengap Drift

Statistic:

```text
y_t = Q_t^T g_t
p_i = y_i^2 / (sum_j y_j^2 + eps)
H_t = -sum_i p_i log(p_i + eps) / log(k)
c_t = max_i p_i
gap_t = min_i (lambda_i - lambda_{i+1}) / (lambda_1 + eps)
cos_y = <y_t, y_ema> / (||y_t|| ||y_ema|| + eps)
```

State: scalar EWMAs for entropy/concentration/gap, optional `O(k)` `y_ema` for diagnostics only, top-index switch counter.

Trigger: fire on persistent standardized entropy/concentration shift or low `cos_y`, but suppress reset if eigengap is small. If residual is normal, treat it as within-subspace drift.

Action: reheat, reorder columns by `lambda`, or temporarily avoid direct-leading-vector updates. Escalate to partial reset only if residual also rises.

Cost: `O(k)` after `Q^Tg`.

False positives:

- Equal eigenvalues: high; top index and coefficient shape can churn without useful subspace change. Gate on eigengap.
- Tail energy: may miss changes outside `Q`; pair with residual detector.
- Noisy gradients: coefficient entropy is noisy when projected energy is small; ignore below a projected-energy floor.

State claim: scalar and `O(k)` diagnostics are acceptable if not used as optimizer memory. A full gradient EMA or coefficient window breaks the safe claim.

## Detector 3: Oja Stress And Orthogonality Drift

Statistic for GHA-style update:

```text
y_t = Q_t^T g_t
U_t = eta_t * (g_t y_t^T - Q_t tril(y_t y_t^T))
Q_raw = Q_t + U_t
stress_t = ||U_t||_F / (||Q_t||_F + eps)
ortho_t = ||Q_raw^T Q_raw - I||_F / sqrt(k)
lambda_innov_t = mean_i |y_i^2 - lambda_i| / (lambda_i + eps)
```

State: scalar EWMAs/variances for stress, orthogonality, lambda innovation, optional log-gradient-norm EWMA, counters/cooldown.

Trigger: fire only when stress or orthogonality is high and lambda innovation agrees. A norm spike alone should clip/re-QR, not reset.

Action: capped reheat, force QR every step for `H`, shorten eigenvalue memory. If stress persists with residual rise, partial reset columns with largest normalized `|y_i^2-lambda_i|`.

Cost: mostly reused from the Oja/GHA update. `ortho_t` can add `O(dk^2)` if naive; log stress and lambda innovation first for strict low-cost tests.

False positives:

- Equal eigenvalues: stress can rise from harmless rotations; suppress reset when residual is normal and gap is small.
- Tail energy: persistent tail can keep stress high; use change from baseline.
- Noisy gradients: norm spikes dominate; label and clip before reset.

State claim: strongest Oja-native detector if only scalar statistics are stored. Exact projector drift with stored `Q_prev` weakens to near-Oja; rolling projectors/covariances break the claim.

## State-Inventory Rule

Allowed for `Oja/GHA-only` runs:

- Core: `Q`, optional `lambda`.
- Detector scalar state: EWMA means/variances, CUSUM accumulators, counters, cooldowns, action flags.
- Small diagnostics: `O(k)` coefficient EWMAs or per-column trigger counters, clearly labeled `detector_ok`.

Near-Oja, claim weakened:

- Decayed AdaOja accumulators, continuous detector-controlled `eta/beta`, exact stored `Q_prev`, multi-state per-layer policies.

Breaks the claim:

- Adam/RMSProp `m/v`, projected Adam moments, full gradient EMA used for updates, PAST/RLS inverse-correlation state, windowed gradients/covariance, periodic SVD/eigendecomposition, Frequent Directions/Sketchy buffers, or diagonal second-moment tails presented as the main optimizer.

C3 should print a per-parameter-group state table with tensor name, shape, dtype, bytes, and category: `core_oja`, `detector_scalar`, `detector_ok`, `near_oja`, or `breaks_claim`.

## C3 Implementation Order

1. Implement `residual_ewma_cusum` as the active detector/action.
2. Log `oja_stress` and `lambda_innov`; enable capped reheat/forced-QR only if they align with true shifts.
3. Add `score_shape_gap` only for missed within-subspace changes; treat it as reheat/reorder, not reset.

Metrics: detection delay, recovery time to principal-angle or explained-variance threshold, regret area versus periodic window-SVD, false fires per 1000 stationary samples, stationary jitter, detector-state bytes, and wall-time overhead versus plain Oja/GHA.

## Next Gate Recommendation

Do not send C2 back to optimizer promotion unless at least one O(dk) detector-action pair recovers within `2x` of periodic window-SVD on abrupt covariance shifts, cuts no-action Oja/GHA regret area by at least `30%`, and keeps false fires at or below `1/1000` stationary samples on equal-eigenvalue, tail-energy, and noisy-gradient toy streams. If the winning detector needs SVD/window covariance/PAST/RLS/Adam-like state, stop the Oja/GHA-only rescue path and report it as a negative boundary.
