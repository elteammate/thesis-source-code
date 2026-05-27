# C1 Low-Cost Detector Notes: Oja/GHA Nonstationarity Rescue

Manager: M1 Rawls  
Cycle: C1 `prior-art-bounds`  
Stage: paper-research handoff for C3/C2  
Access date: 2026-05-01  
Workspace: `/workspace/research/cycle-oja-prior-art`  
Compute: no GPU, no training  
Scope: bounded source-backed design notes for cheap toy-stream probes. This is not an exhaustive survey and does not establish novelty.

## Research Question

C3 found that plain Oja/QR lags periodic SVD after abrupt covariance shifts, and that SVD-triggered resets reduce lag but fail the cost story. The question here is narrower:

Can C3 build low-cost change detectors from streaming Oja/GHA state and current gradients, with `O(dk)` compute and tiny scalar or `O(k)` detector state, so a reset/reheat policy can respond to covariance/subspace changes without window covariance, SVD, PAST/RLS state, or Adam EMA buffers?

The safe project claim remains: adaptive optimizer memory is limited to Oja/GHA eigenvectors and optional eigenvalue estimates; any extra detector state must be explicitly inventoried and must not become a hidden optimizer such as momentum, Adam, PAST, or window covariance.

## Source-Backed Mechanisms And Prior Art

| Mechanism | Source | What it supports | Use here |
| --- | --- | --- | --- |
| Oja rule / QR Oja | Oja 1982, "A Simplified Neuron Model as a Principal Component Analyzer": https://www.cs.cmu.edu/afs/cs/user/bhiksha/WWW/courses/deeplearning/Fall.2016/pdfs/OJA.pca.pdf | Online PCA update with stationary covariance assumptions and step-size sensitivity. | Core state, not a detector. Detector must help when stationarity fails. |
| GHA / Sanger rule | Sanger 1989, "Optimal unsupervised learning in a single-layer linear feedforward neural network": https://hasler.ece.gatech.edu/Courses/MachineLearning/FoundationalPapers/Sanger1989.pdf | Ordered multi-vector PCA rule using projected coefficients. | Core multi-vector state. Coefficients `y=Q^T g` are available for free after the GHA update. |
| Adaptive Oja learning rate | Henriksen & Ward 2019, AdaOja: https://arxiv.org/abs/1905.12115 | Oja has no standard universally good learning rate; AdaOja uses an AdaGrad-like accumulator. | Inspiration for reheat/step control. Cumulative AdaOja state can freeze after shifts; decayed or reset variants are a synthesis, not directly sourced. |
| Exponential forgetting in online PCA | `onlinePCA` docs summarize forgetting factor `f` as inverse effective memory and say larger `f` gives more weight to new data for nonstationary processes: https://stat.ethz.ch/CRAN/web/packages/onlinePCA/refman/onlinePCA.html | Forgetting factor is standard for nonstationary PCA. | Source support for reheat/short-memory schedules. Full recursive PCA/SVD is a baseline, not allowed in the main method. |
| PAST / PASTd | Yang 1996 convergence analysis page: https://www.sciencedirect.com/science/article/pii/0165168496000084 | Projection approximation subspace trackers are classic adaptive subspace methods. | Baseline/inspiration only. PAST-style inverse-correlation state is extra optimizer memory. |
| OPAST/FAPI/Householder trackers | 2009 row-Householder tracker page: https://www.sciencedirect.com/science/article/abs/pii/S0165168409001728 | Fast subspace trackers address orthonormality and inverse-matrix-update tradeoffs. | Inspiration for monitoring orthogonality and update stress; not a state-compatible replacement unless separately scoped. |
| PCA process monitoring | Example source page notes PCA monitoring uses score-space Hotelling `T^2` and residual `Q`/SPE statistics; `Q` measures variation not captured by the PCA model: https://www.sciencedirect.com/science/article/pii/S0098135401006834 | Residual energy and score-space statistics are standard monitoring signals. | Direct inspiration for residual EWMA and coefficient-shape detectors. Threshold formulas do not transfer cleanly to stochastic gradients. |
| Shewhart/EWMA/CUSUM charts | NIST EWMA page: https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc324.htm; NIST control chart overview: https://www.itl.nist.gov/div898/software/dataplot/refman1/auxillar/contchar.htm; JMP CUSUM/EWMA overview: https://www.jmp.com/en/statistics-knowledge-portal/quality-and-reliability-methods/control-charts/cusum-and-ewma-control-charts | Shewhart reacts to current outliers; EWMA uses exponentially decayed history; CUSUM accumulates small shifts. | Inspiration/baseline only. Their normal/independence/control-limit assumptions are fragile for training gradients. |
| Sequential subspace change detection | Xie, Xie, Moustakides 2020: https://arxiv.org/abs/1811.03936; first-order optimal version: https://arxiv.org/abs/1806.10760 | Covariance/subspace changes can be detected with largest-eigenvalue Shewhart and Subspace-CUSUM procedures. | Source-backed motivation for eigenvalue/residual detectors. Full Subspace-CUSUM needs more detector machinery than the Oja-only story should carry. |
| Principal-angle/projector distance | Edelman, Arias, Smith 1998, Grassmann geometry: https://math.mit.edu/~edelman/publications/geometry_of_algorithms.pdf | Projection matrix Frobenius/2-norm distances correspond to principal-angle functions. | Source support for using projector drift as a subspace-change proxy. Avoid storing a full previous projector. |

Negative searches/checks in this slice:

- Searched for "continuous Oja optimizer gradient covariance", "Oja/GHA gradient covariance optimizer", "online PCA nonstationary covariance Oja forgetting factor", "subspace change detection projection residual energy", and "PAST residual change detection".
- Found strong subspace-tracking and process-monitoring prior art, but did not find a primary source that exactly matches "Oja/GHA-only optimizer memory plus tiny scalar drift detector and reset/reheat policy for stochastic gradients."
- Did not exhaust IEEE signal-processing variants, missing-data subspace tracking, adaptive CUSUM theory, or recent optimizer-code reset policies.

## Detector Design 1: Residual-Energy EWMA/CUSUM

**Mechanism.** Treat the current Oja/GHA subspace as a PCA model and monitor the residual `Q`/SPE analogue:

```text
y_t = Q_t^T g_t
r_t = ||g_t - Q_t y_t||_2^2 / (||g_t||_2^2 + eps)
```

This is the cleanest detector for new energy outside the tracked top-`k` subspace.

**Scalar state.**

- `mu_r`: slow EWMA baseline of `r_t`.
- `v_r`: slow EWMA variance of `r_t` or robust absolute deviation.
- `s_r`: one-sided CUSUM-like positive accumulator.
- `n_high`: consecutive high-residual counter.
- `cooldown`: scalar cooldown after firing.

Optional but still scalar: `mu_norm`, `v_norm` for `||g_t||` so pure gradient-norm shocks can be labeled.

**Trigger rule.**

Use a warmup floor `t >= t_min`, then compute:

```text
z_r = (r_t - mu_r) / (sqrt(v_r) + eps)
s_r = max(0, rho_cusum * s_r + z_r - kappa)
fire = cooldown == 0 and ((z_r > tau_shewhart and n_high >= m) or s_r > h)
```

Suggested toy defaults: `alpha=0.01` for baseline EWMA, `rho_cusum=0.95`, `tau_shewhart in {3, 4, 5}`, `kappa=0.5`, `h in {5, 8, 12}`, `m in {2, 3, 5}`. Calibrate false triggers on stationary streams, not by importing normal-control-chart tables.

**Reset/reheat action.**

- First fire: reheat only. Set `eta <- eta_high` for `H` steps and shorten eigenvalue memory via `beta_lambda <- beta_fast`.
- If residual remains high after `H`: partial reset bottom-energy columns only; do not full reset unless C3 is comparing against a full-reset baseline.
- Always log action level: `none`, `reheat`, `partial_reset`, `full_reset_baseline`.

**Cost.**

`Q^T g` and `Q y` are `O(dk)` and mostly reuse quantities already needed by projected update/GHA. Detector updates are scalar.

**Expected false positives.**

- **Equal eigenvalues:** if the top subspace is not identifiable, residual may be stable while basis orientation churns. Residual detector should not fire much if `k` captures the whole equal-eigenvalue block; it may fire if the chosen `k` slices through an equal block and energy spills across the arbitrary boundary.
- **Tail energy:** persistent large tail energy raises the residual baseline. This detector catches changes in tail mass, not absolute high tail. A fixed Shewhart threshold on raw `r_t` will overfire; use baseline-normalized `z_r`.
- **Noisy/heavy-tailed gradients:** single-batch outliers and warmup bursts cause false alarms. Require persistence, cooldown, and optionally a norm-spike label so a norm-only event is not interpreted as covariance rotation.

**State-claim effect.**

Preserves the Oja/GHA-only optimizer-memory claim if `mu_r`, `v_r`, `s_r`, counters, and cooldown are declared detector state and are used only to select reset/reheat schedules. It becomes "near-Oja" if the residual baseline controls a continuous adaptive step size every iteration. It is no longer Oja-only if a residual buffer/window or covariance matrix is stored.

## Detector Design 2: Score-Shape And Eigengap Drift

**Mechanism.** Monitor the distribution of projected coefficients inside the tracked subspace. This is the score-space analogue of PCA monitoring. It is intended to catch within-subspace regime shifts, eigenvalue reordering, or top-component concentration changes that residual energy may miss.

```text
y_t = Q_t^T g_t
a_t[i] = y_t[i]^2
p_t[i] = a_t[i] / (sum_j a_t[j] + eps)
H_t = -sum_i p_t[i] log(p_t[i] + eps) / log(k)          # 0..1
c_t = max_i p_t[i]                                      # concentration
top_t = argmax_i p_t[i]
gap_t[i] = (lambda_t[i] - lambda_t[i+1]) / (lambda_t[1] + eps)
```

For sign/cosine stability, use coefficient space only:

```text
cos_y = <y_t, y_ema> / ((||y_t|| ||y_ema||) + eps)
```

`y_ema` is `O(k)`, not `O(d)`. It must not become an update direction.

**Scalar / tiny state.**

- `mu_H`, `v_H`, `mu_c`, `v_c`: scalar EWMAs.
- `gap_min_ema`: scalar EWMA of minimum relevant eigengap.
- `top_switch_count`: scalar count over an EWMA-like decayed counter.
- Optional `y_ema in R^k` for cosine diagnostics only.

**Trigger rule.**

Fire only on persistent shape change and only if the residual detector is not already explaining the event:

```text
z_H = |H_t - mu_H| / (sqrt(v_H) + eps)
z_c = |c_t - mu_c| / (sqrt(v_c) + eps)
top_switch_count = rho * top_switch_count + 1[top_t != top_{t-1}]
gap_small = min_gap_t < gamma_gap
shape_fire = cooldown == 0 and (
    (z_H > tau_H or z_c > tau_c or cos_y < tau_cos)
    and n_shape_high >= m
)
```

Interpretation:

- If `shape_fire` and residual is also high: covariance mass probably moved outside `Q`; use detector 1 action.
- If `shape_fire` but residual is normal: likely within-subspace eigenvalue/order drift; prefer reheat/reordering, not reset.
- If `gap_small` is true for a long time: suppress reset triggers based only on top-index switching, because equal/near-equal eigenvalues make basis identity arbitrary.

Suggested toy defaults: `tau_H,tau_c in {3,4}`, `tau_cos in {0.0, 0.25, 0.5}`, `gamma_gap in {0.02, 0.05, 0.1}`, `m in {3,5}`.

**Reset/reheat action.**

- Within-subspace shape fire: temporarily increase `eta`, relax eigenvalue ordering assumptions, and re-sort columns by `lambda` after QR/GHA if the implementation already supports sorting.
- If `gap_small`: do not reset; reduce reliance on direct leading-vector update and use projected-gradient/eigenvalue-preconditioned variants for the interval.
- If repeated shape fires plus residual rise: escalate to detector 1 partial reset.

**Cost.**

`O(k)` after `y=Q^Tg`; no `O(dk)` work beyond the normal update.

**Expected false positives.**

- **Equal eigenvalues:** very high. Coefficient concentration, top index, and sign can churn even when the tracked subspace is fine. Gate top-switch alarms on eigengap; under small gap, log but do not reset.
- **Tail energy:** if most energy is outside `Q`, `p_t` inside `Q` can look stable while the subspace is wrong. Pair this detector with residual energy.
- **Noisy gradients:** entropy and cosine are batch-noisy, especially at small `k` or low projected norm. Ignore events when `||y_t||^2 / ||g_t||^2` is below a floor.

**State-claim effect.**

Mostly preserves the claim if the state is limited to scalar EWMAs and optional `O(k)` score diagnostics and is not used as optimizer memory. It weakens the claim to "near-Oja" if `y_ema` becomes a momentum-like direction or if score EWMAs continuously precondition updates. It breaks the Oja-only claim if a full gradient EMA in `R^d`, Adam `m/v`, or a window of coefficient vectors is stored.

## Detector Design 3: Oja-Update Stress And Orthogonality Drift

**Mechanism.** Monitor whether the Oja/GHA update itself is under stress before QR. Abrupt covariance changes should increase the raw update norm, pre-QR orthogonality error, and eigenvalue innovation. This avoids storing a previous projector or window covariance.

For GHA-style update:

```text
y_t = Q_t^T g_t
U_t = eta_t * (g_t y_t^T - Q_t tril(y_t y_t^T))
Q_raw = Q_t + U_t
stress_t = ||U_t||_F / (||Q_t||_F + eps)
ortho_t = ||Q_raw^T Q_raw - I||_F / sqrt(k)
lambda_innov_t = mean_i |y_t[i]^2 - lambda_t[i]| / (lambda_t[i] + eps)
norm_z_t = standardized log(||g_t|| + eps)
```

If using QR Oja instead of GHA, use `U_t = eta_t * g_t (g_t^T Q_t)` as the update proxy before QR.

**Scalar state.**

- `mu_stress`, `v_stress`
- `mu_ortho`, `v_ortho`
- `mu_laminnov`, `v_laminnov`
- Optional `mu_lognorm`, `v_lognorm`
- `n_stress_high`, `cooldown`

Do not store `Q_{t-1}` just to compute exact projector drift. Exact projector drift doubles `Q` storage unless C3 explicitly marks it as detector state; the raw-update proxy is cheaper and more honest.

**Trigger rule.**

```text
z_stress = (stress_t - mu_stress) / (sqrt(v_stress) + eps)
z_ortho = (ortho_t - mu_ortho) / (sqrt(v_ortho) + eps)
z_lam = (lambda_innov_t - mu_laminnov) / (sqrt(v_laminnov) + eps)

stress_fire = cooldown == 0 and n_stress_high >= m and (
    (z_stress > tau_stress and z_lam > tau_lam)
    or (z_ortho > tau_ortho and z_lam > tau_lam)
)
```

Require `lambda_innov` or residual agreement so a mere large learning rate or bad QR cadence is not misclassified as covariance drift.

Suggested toy defaults: `tau_* in {3,4,5}`, `m in {2,3}`, cooldown at least `H`.

**Reset/reheat action.**

- If `stress_fire` with norm spike only: clip Oja update and re-QR; do not reset.
- If `stress_fire` with residual or lambda innovation: reheat with a capped `eta_high`, force QR every step for `H`, and shorten eigenvalue EWMA memory.
- If stress remains high after reheat: partial reset the columns with largest normalized `|y_i^2-lambda_i|`.

**Cost.**

`U_t` is already computed by GHA. `Q_raw^T Q_raw` is `O(dk^2)` if formed naively, but for small `k` this may be acceptable; C3 can make it `O(k^2)` extra plus reused inner products:

```text
Q_raw^T Q_raw = I + Q^T U + U^T Q + U^T U
```

The dominant new cost is at most the existing update/QR scale. If C3 wants strict `O(dk)` with small constants, log `stress_t` and `lambda_innov_t` first and add `ortho_t` only in debug runs.

**Expected false positives.**

- **Equal eigenvalues:** Oja/GHA may rotate within the degenerate subspace without objective harm, increasing stress/orthogonality proxies. Suppress reset when residual is normal and eigengap is small.
- **Tail energy:** persistent tail energy can keep update stress high forever; baseline-normalize and require change, not level.
- **Noisy gradients:** heavy-tailed gradient norms can raise `stress_t`. Norm-spike labeling and update clipping should be action level 0, not reset.

**State-claim effect.**

This is the most Oja-native detector because it uses quantities already computed by the update. It preserves the Oja/GHA-only claim if the added state is scalar diagnostics and schedule counters. It weakens the claim if exact projector drift stores `Q_prev`. It breaks the claim if a rolling projector/covariance history is kept.

## State-Inventory Boundary

Allowed in "Oja/GHA-only optimizer state" runs, if reported separately:

- Core optimizer state: `Q` and optional `lambda`.
- Scalar detector state: EWMA means/variances, CUSUM accumulators, trigger counters, cooldown, action level, warmup count.
- `O(k)` detector state: per-column coefficient-energy EWMA, optional `y_ema` for diagnostics, per-column trigger counters, per-column lambda innovation. This should be called "Oja/GHA with tiny detector state" rather than pure equation-level Oja.
- Random seed or fixed random vectors used only at the moment of reset, not stored as an alternate subspace bank.

Near-Oja, claim weakened but possibly still worth testing:

- Decayed AdaOja accumulators `b_i` in `O(k)` or per-column step-size schedules.
- Continuous residual-controlled `eta_t`, `beta_t`, or reset fraction.
- Exact `Q_prev` storage for projector-drift diagnostics.
- Per-layer detector policies with several schedule states.

No longer Oja/GHA-only for the safe claim:

- Adam/RMSProp momentum or second-moment buffers in `R^d` or projected space.
- Any EMA of gradients used as an update direction or preconditioner.
- PAST/RLS inverse-correlation matrices, PETRELS-style state, or Kalman-filter covariance.
- Windowed gradients, windowed covariance, periodic SVD/eigendecomposition, or cached covariance sketches beyond `Q/lambda`.
- Frequent Directions/Sketchy buffers, escaped-mass tail state that functions as AdaGrad, or diagonal second-moment tails unless the run is renamed as a baseline/ablation.
- Full Subspace-CUSUM implementation with sample covariance windows if presented as the main optimizer state.

Practical inventory rule for C3: print a per-parameter-group state table with tensor name, shape, dtype, bytes, and category: `core_oja`, `detector_scalar`, `detector_ok`, `near_oja`, or `breaks_claim`.

## Recommended C3 Probe Order

1. Implement detector 1 first because residual energy is already a C3 target signal, is source-backed by PCA residual monitoring, and directly addresses new covariance mass outside `Q`.
2. Add detector 3 stress logging without actions. If stress spikes align with residual shifts and SVD-lag events, enable reheat/forced-QR action.
3. Add detector 2 only after residual/stress logs show missed within-subspace events. Treat score-shape triggers as reheat/reordering signals, not reset signals.

Minimal C3 decision metrics:

- Shift detection delay in samples versus known toy-stream shift time.
- Recovery time to principal-angle or explained-variance threshold versus periodic window-SVD baseline.
- False fires per 1000 stationary samples.
- Regret area versus window-SVD after shift.
- Stationary jitter before shift.
- Optimizer-state bytes and detector-state bytes.
- Wall-time overhead over plain Oja/GHA and over Adam-like toy baseline.

Suggested gate:

- Continue to C2 only if at least one detector-action pair recovers within `2x` of periodic window-SVD on abrupt shifts, cuts no-action Oja/GHA regret area by at least `30%`, and has false fires no worse than `1/1000` stationary samples on the tested toy streams.
- If the best detector needs window covariance, SVD, PAST/RLS, or Adam-like state, stop the Oja/GHA-only rescue path and reframe the result as a negative prior-art boundary.
- If residual detector works only on clean synthetic shifts but overfires on noisy/tail-heavy streams, keep it as a diagnostic for C2 but do not make it an automatic reset policy.

## CUSUM/Shewhart/Change-Point Use Boundary

Use as inspiration or baselines:

- Shewhart: one-sample large-jump baseline for `r_t`, `stress_t`, or `lambda_innov_t`.
- EWMA: baseline smoothing for detector statistics.
- CUSUM: small persistent drift baseline on standardized residual or stress.
- Subspace-CUSUM / largest-eigenvalue Shewhart: conceptual baseline showing covariance/subspace changes are a real sequential-detection target.

Do not import as-is:

- Normal-theory thresholds without stationary calibration.
- Window covariance or largest-eigenvalue sample covariance detectors in the main Oja-only method.
- Claims of calibrated average run length or optimal detection delay for stochastic training gradients.

## Skeptic Objections And Literature Gaps

Objections:

- These detectors may only detect obvious synthetic shifts. Training nonstationarity includes warmup, curriculum/data order, augmentation, loss-scale changes, and optimizer feedback; residual spikes may not correspond to useful reset moments.
- Equal or near-equal eigenvalues make basis identity arbitrary. Score entropy, top-index switches, sign flips, and projector drift can look alarming even when the subspace estimate is adequate.
- Tail energy is a major confounder. If the tracked rank is too small, high residual is normal, and a residual detector becomes a tail-mass detector rather than a shift detector.
- Gradient heavy tails and norm spikes can dominate all proposed statistics. A detector that fires on every large batch is worse than no detector.
- Reheat and reset actions add hyperparameters. A positive toy result may be a tuned schedule result, not evidence that Oja/GHA state is robust.
- Detector state can quietly become optimizer memory. In particular, `y_ema`, decayed AdaOja accumulators, and residual-controlled step sizes must be audited.
- PAST/OPAST/FAPI-style trackers may solve the tracking problem better. If so, the honest conclusion may be that Oja/GHA-only is the wrong constraint.

Unresolved literature gaps:

- Full-text check of older adaptive-filtering work on Oja/GHA with explicit change detectors or variable forgetting under abrupt covariance shifts.
- Nonstationary Oja tracking-error bounds with constant/reheated step sizes and finite eigengap, especially false-alarm-aware reset policies.
- Streaming PCA papers that combine residual monitoring with restart policies while preserving `O(dk)` state.
- Optimizer-specific work on low-rank projector reset/reheat policies in GaLore/Ori/OSD code or appendices.
- Robust detector variants for heavy-tailed stochastic gradients that keep scalar state and do not become Adam/RMSProp.

## Stage-2 Handoff

C3 should implement these as toy-stream detector probes only, not training:

1. `residual_ewma_cusum`: active detector/action.
2. `oja_stress`: logging first, then capped reheat/forced-QR if aligned with real shifts.
3. `score_shape_gap`: logging first, then within-subspace reheat/reorder action only.

Each run should emit the state inventory categories above. No result should be promoted to an optimizer claim unless C2 separately confirms the run has no Adam EMA buffers, no window covariance/SVD, no PAST/RLS state, and update-cosine diagnostics still differ from OSD/Ori/GaLore/Sketchy/SON/Muon baselines.

No delegated skeptic review was run for this note; the recommended next step is a cheap no-GPU detector probe, and the claims are intentionally local. Any broader claim about optimizer performance, novelty, or benchmark-level robustness needs retroactive skeptic review.
