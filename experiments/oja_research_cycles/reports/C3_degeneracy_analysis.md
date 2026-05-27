# C3 Degeneracy Analysis

Manager: M3 Ohm  
Cycle: C3 `degeneracy-analysis`  
Scope: CPU-only toy probes under `/workspace/research/cycle-oja-degeneracy`

## Claim Tested

For `k=1`, Oja-memory updates are exactly equivalent to normalized momentum,
Shampoo/SOAP, or GaLore only under restrictive collinearity/separability plus
matched sign and scaling choices. Outside those conditions, the methods should
differ measurably in direction cosine or update norm.

The minimum falsification criterion was a toy stream violating the stated
conditions where the Oja update direction stayed at cosine `> 0.999` and
relative norm error `< 1e-6` against the claimed baseline for all tested steps.
No implemented violating stream met that criterion.

## Derivations And Conditions

### Vector `k=1`: Oja vs normalized momentum

The rank-1 Oja state evolves as

```text
y_t = g_t^T v_t
v_{t+1} = normalize(v_t + rho y_t (g_t - y_t v_t)).
```

In expectation, this is stochastic power iteration on `E[gg^T]`, so the stable
direction is the top eigenvector of the gradient second moment, not the mean
gradient. Normalized momentum instead uses

```text
m_t = beta m_{t-1} + (1 - beta) g_t
direction_t = m_t / ||m_t||.
```

Exact equivalence requires at least:

- all gradients are collinear with the same covariance top vector;
- Oja has converged or is initialized on that line;
- the sign convention is matched, for example using `sign(g_t^T v_t) v_t`;
- signs are fixed, or the momentum sign source is matched to the same current
  sign source.

If the covariance top direction differs from the mean direction, Oja tracks the
high-energy subspace while momentum tracks the signed EMA. If signs fluctuate,
Oja preserves the subspace but normalized momentum retains sign history, so a
current-gradient sign convention is insufficient for exact equivalence.

### Matrix rank-1 scaling

For tracked unit factors `u, v`, write `c = u^T G v`. The projected Oja rule is

```text
Delta_projected = c u v^T.
```

It equals the current gradient only when `G = c u v^T`, i.e. the matrix gradient
is rank-1 and aligned with the tracked factors. A rotated rank-1 gradient or a
mixed-mode gradient leaves residual energy outside `u v^T`.

With left/right eigenvalue estimates `lambda_L, lambda_R`, the implemented
eigen-preconditioned coefficient

```text
c / sqrt(lambda_L lambda_R)
```

matches a rank-truncated SOAP-like `-1/2` exponent applied on both sides:
`lambda_L^-1/2 G lambda_R^-1/2`. Original Shampoo uses `-1/4` per side, giving
coefficient `c (lambda_L lambda_R)^-1/4`. These are equal only under matching
exponent/scalar conventions, such as `lambda_L lambda_R = 1` or an explicit
rescaling that compensates for the exponent change.

The pure Oja direction rule

```text
||G||_F sign(c) u v^T
```

shares the aligned rank-1 direction but not the coefficient unless
`|c| = ||G||_F`, which again requires all gradient energy to lie on `u v^T`.

### GaLore equivalence

GaLore equivalence requires more than a low-rank subspace. It additionally
requires matching the SVD subspace, refresh timing, projected optimizer-state
dynamics, sign/scaling convention, and any residual/tail handling. An Oja-only
memory state does not by itself reproduce GaLore's periodic SVD projection plus
optimizer-state update path.

## Probe Results

### 1. Vector `k=1` Oja vs normalized momentum

Command:

```bash
uv run --with torch python /workspace/research/cycle-oja-degeneracy/probes/probe_vector_k1.py
```

Artifacts:

- `/workspace/research/cycle-oja-degeneracy/probe_vector_k1_results.json`
- `/workspace/research/cycle-oja-degeneracy/probe_vector_k1_summary.md`

Key metrics, `1200` steps, burn-in `300`, CPU `float64`:

| Case | Final oriented cosine | Mean oriented cosine post burn-in | Min oriented cosine all steps | Raw sign failure post burn-in |
| --- | ---: | ---: | ---: | ---: |
| `collinear_positive` | `1.000000` | `1.000000` | `0.846884` | `0.000` |
| `collinear_random_sign` | `1.000000` | `0.342222` | `-1.000000` | `0.313` |
| `covariance_top_differs_from_mean` | `0.409779` | `0.409779` | `0.409779` | `0.500` |

Interpretation: the positive collinear stream matches after convergence but
fails the all-step criterion because Oja starts off-subspace. Random signs break
the sign-source match. The non-collinear stream shows the intended split:
Oja tracks the covariance top direction while normalized momentum tracks the
mean/EMA direction.

### 2. Matrix rank-1 scaling

Command:

```bash
uv run --with torch python /workspace/research/cycle-oja-degeneracy/probes/probe_matrix_rank1_scaling.py
```

Artifacts:

- `/workspace/research/cycle-oja-degeneracy/probe_matrix_rank1_scaling_results.json`
- `/workspace/research/cycle-oja-degeneracy/probe_matrix_rank1_scaling_summary.md`

Key metrics:

| Case | `c=uTGv` | Projected coeff | Shampoo `-1/4` coeff | SOAP-like `-1/2` coeff | SOAP-vs-Shampoo rel err | Projected-vs-G rel err |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `aligned_rank1_s3` | `3.000000` | `3.000000` | `1.000000` | `0.333333` | `0.666667` | `0.000000` |
| `aligned_rank1_negative_s2` | `-2.000000` | `-2.000000` | `-1.000000` | `-0.500000` | `0.500000` | `0.000000` |
| `misaligned_rank1_rotated_factors` | `2.002096` | `2.002096` | `0.800838` | `0.320335` | `0.600000` | `0.598881` |
| `mixed_two_mode_not_rank1` | `3.000000` | `3.000000` | `1.000000` | `0.333333` | `0.666667` | `0.447214` |

All rule coefficients matched their closed forms up to floating-point error.
The aligned rank-1 cases show projected and pure-direction updates can collapse
to the gradient when signs and scaling match, while SOAP-like `-1/2` scaling is
not original Shampoo `-1/4` when eigenvalues are not `1`. Misaligned and mixed
cases show nonzero residual error against the current gradient.

### 3. Kronecker marginal mismatch

Command:

```bash
uv run --with torch python /workspace/research/cycle-oja-degeneracy/probes/probe_kronecker_marginal_mismatch.py
```

Artifacts:

- `/workspace/research/cycle-oja-degeneracy/probe_kronecker_marginal_mismatch_results.json`
- `/workspace/research/cycle-oja-degeneracy/probe_kronecker_marginal_mismatch_summary.md`

Energy table over `(u_i, v_j)`:

| | `v0` | `v1` |
| --- | ---: | ---: |
| `u0` | `5` | `6` |
| `u1` | `5` | `0` |

Left marginal is `[11, 5]`; right marginal is `[10, 6]`. Independent marginal
argmax selects `(u0, v0)` with energy `5`, while the full vectorized covariance
argmax is `(u0, v1)` with energy `6`. Thus Kronecker marginal top factors do
not generally identify the top joint vectorized mode.

## C2 Implementation Implications

1. Do not present `k=1` Oja memory as normalized momentum except behind an
   explicit degenerate-mode check: collinearity, convergence, and sign-source
   matching are all required.
2. Name the matrix preconditioned rule by its actual exponent convention. The
   current `c / sqrt(lambda_L lambda_R)` form is SOAP-like `-1/2`, not original
   Shampoo `-1/4`, unless the implementation adds a compensating scalar policy.
3. For matrix-shaped parameters, log residual energy outside tracked factors
   and avoid assuming that independent left/right Oja factors recover the best
   joint rank-1 vectorized mode.

## Limitations And Risks

- These are deterministic toy probes, not training runs or convergence evidence.
- Oja learning rate, momentum beta, and initialization are fixed rather than
  swept.
- Matrix eigenvalues are supplied from closed-form toy cases; no noisy online
  eigenvalue estimator was tested here.
- GaLore was analyzed by condition matching only; this cycle did not implement
  a GaLore state-dynamics simulator.

## Next Step Proposal For C2

Add a lightweight degeneracy diagnostic to the C2 optimizer probe: per layer,
track cosine between Oja update and normalized momentum, residual energy outside
the Oja subspace, and the effective exponent/scaling used by matrix
preconditioning. Promote an Oja-vs-Adam comparison only when diagnostics show
the method is not merely operating in a degenerate collinear or scalar-rescaled
baseline regime.

## Follow-Up: Projector State-Dynamics Equivalence

Team lead follow-up requested a toy state machine comparing periodic-SVD
GaLore projection, online PCA/OSD-style projection, Ori/Oja++-style buffered
projection, plain Oja/QR, GHA/Sanger, and an Oja residual-tail fallback.

New artifacts:

- `/workspace/research/cycle-oja-degeneracy/probes/probe_projector_state_machine.py`
- `/workspace/research/cycle-oja-degeneracy/probe_projector_state_machine_results.json`
- `/workspace/research/cycle-oja-degeneracy/probe_projector_state_machine_summary.md`

Command:

```bash
uv run --with torch python /workspace/research/cycle-oja-degeneracy/probes/probe_projector_state_machine.py \
  --d 16 --rank 2 --steps 600 --burn-in 100 --seeds 0 1 2 \
  --streams stationary rotating abrupt_switch equal_eigs tail_energy \
  --methods galore_svd osd_sgd ori_oja_pp oja_qr gha oja_qr_tail \
  --svd-window 8 --refresh-period 20 --tail-scale 0.1
```

The state is vector-gradient only: orthonormal `Q`, projector `P=QQ^T`, a
transported compressed momentum diagnostic `m in R^k`, rolling gradient buffer
for periodic methods, and optional residual tail. Primary updates are identity
projected SGD, `Q Q^T g`, except `oja_qr_tail`, which uses
`Q Q^T g + tau (I - Q Q^T) g`. Projector updates occur by periodic buffer SVD
for `galore_svd`, normalized online variance ascent for `osd_sgd`, buffered
multi-pass normalized Oja for `ori_oja_pp`, per-step Oja/QR for `oja_qr`, and
GHA/Sanger with QR cleanup for `gha`.

Key aggregate results over three seeds:

| Stream | Pair | Update cosine mean | Relative update error mean | Projector distance mean |
| --- | --- | ---: | ---: | ---: |
| stationary | `galore_svd` vs `oja_qr` | `0.9824` | `0.1728` | `0.2511` |
| stationary | `osd_sgd` vs `oja_qr` | `0.9895` | `0.0930` | `0.1337` |
| stationary | `oja_qr` vs `gha` | `0.9996` | `0.0259` | `0.0367` |
| rotating | `galore_svd` vs `oja_qr` | `0.9824` | `0.1693` | `0.2368` |
| abrupt_switch | `galore_svd` vs `oja_qr` | `0.9280` | `0.4800` | `0.3294` |
| abrupt_switch | `osd_sgd` vs `oja_qr` | `0.7686` | `0.4354` | `0.5178` |
| equal_eigs | `galore_svd` vs `oja_qr` | `0.5118` | `1.1960` | `0.9065` |
| tail_energy | `galore_svd` vs `oja_qr` | `0.6651` | `0.9316` | `0.7472` |
| tail_energy | `oja_qr` vs `oja_qr_tail` | `0.9820` | `0.1334` | `0.0000` |

Adaptation-lag metric was first step after the stream event where captured
energy reached `0.90`. For `abrupt_switch`, mean lags were `20.0` steps for
periodic SVD, `81.0` for Oja/QR, `73.7` for GHA, `202.0` for normalized OSD
style, and not reached by the buffered Ori/Oja++ abstraction. For the smooth
rotating stream, mean lags were `20.0` for periodic SVD, `35.7` for Oja/QR,
`34.3` for GHA, `84.0` for OSD-style, and `200.0` for buffered Ori/Oja++.

The residual-tail diagnostic matched the algebraic expectation: with identity
projected SGD, `tail_scale=1` reconstructs `g` as
`P g + (I-P)g`. Maximum relative reconstruction error was at floating-point
scale: at most `1.4e-16` for `oja_qr_tail` across the reported streams. With
the requested `tail_scale=0.1`, the tail variant keeps the same projector as
`oja_qr` but changes the update direction. Its mean relative update error
against plain Oja/QR was `0.0500` on stationary, `0.0870` on abrupt switch,
`0.1528` on equal eigs, and `0.1334` on tail-energy streams.

Interpretation:

1. Oja/QR and GHA nearly replicate each other only in the tested stationary and
   smooth nonstationary regimes with the same learning-rate scale and QR
   cleanup. They diverge more under equal-eigenvalue degeneracy and tail-energy
   streams because column ordering and Sanger triangular correction choose
   different bases inside a weakly identified or contaminated subspace.
2. Oja/QR can approximate GaLore's periodic-SVD projector when the covariance
   subspace is stable and the refresh window is recent enough. It does not
   replicate GaLore state dynamics under abrupt switches, equal eigenvalues, or
   high tail energy, because periodic SVD, continuous Oja updates, and low-rank
   optimizer-state transport follow different paths even when their final
   captured energy can be high.
3. OSD-style normalized online updates are close to Oja/QR in stationary and
   rotating streams, but they lagged badly after an abrupt switch in this toy
   setup. This supports treating normalization and step-size policy as
   behaviorally material rather than an implementation detail.
4. Buffered Ori/Oja++-style updates are not equivalent to per-step Oja unless
   the buffer cadence, passes, normalization, and learning-rate schedule make
   the block update approximate the same stochastic power iteration. In this
   probe the buffered abstraction lagged and sometimes failed the switch
   threshold.
5. Equal eigenvalues are a genuine degeneracy: methods can all capture high
   top-subspace energy while their rank-`k` projectors and updates remain far
   apart. Captured energy alone is therefore insufficient as an equivalence
   diagnostic.

Concrete C2 diagnostics to add before promoting a training comparison:

- Per layer and parameter group, log update cosine and relative update error
  between Oja, GHA-style, periodic-SVD projected SGD/GaLore, and any residual
  tail variant under the same raw gradient.
- Log projector distance or subspace overlap between current Oja `Q` and a
  periodic top-`k` SVD snapshot from a short rolling gradient buffer.
- Log residual fraction `||(I-P)g|| / ||g||`, plus tail contribution norm
  `||tau(I-P)g|| / ||update||`; `tail_scale=1` should be labeled full-gradient
  collapse for identity projected updates.
- Track captured-energy proxies and adaptation lag around warmup boundaries,
  LR drops, and detected gradient covariance changes, not just stationary
  averages.
- In near-degenerate spectra, report eigengap or top-eigenvalue ratio so high
  captured energy is not mistaken for projector equivalence.

Limitations:

- This is a CPU-only toy state machine over synthetic vector gradients, not a
  training run and not convergence evidence.
- `osd_sgd` and `ori_oja_pp` are abstract update rules, not exact production
  implementations of OSD, Ori, or Oja++.
- Hyperparameters were fixed (`rank=2`, `svd_window=8`, `refresh_period=20`,
  default Oja/GHA/OSD/Ori learning rates); no sensitivity sweep was run.
- Compressed momentum was included only as a transported diagnostic. Adam
  second-moment dynamics, sign conventions, quantization, mixed precision, and
  distributed effects were not tested.
- The rotating-stream lag metric uses threshold crossing from the start of a
  smooth drift, so it is a rough adaptation proxy rather than a precise phase
  delay estimate.

Next gate recommendation: do not claim Oja state is equivalent to GaLore, OSD,
Ori/Oja++, or GHA as a general optimizer memory. The supported claim is
narrower: Oja/QR and GHA can be near-equivalent under well-separated,
stationary covariance with matched step/QR conventions; Oja can approximate
periodic SVD only when refresh timing and covariance stationarity make their
projectors close. For C2, add the diagnostics above and require non-degenerate
evidence before running a larger Oja-vs-Adam optimizer comparison.

## Follow-Up: Reset, Forgetting, And Adaptive Schedules

Team lead follow-up requested reset/forgetting/adaptive schedules for the
abrupt-switch lag problem observed above. A new focused probe was added rather
than modifying the previous projector state-machine artifact.

New artifacts:

- `/workspace/research/cycle-oja-degeneracy/probes/probe_oja_reset_schedules.py`
- `/workspace/research/cycle-oja-degeneracy/probe_oja_reset_schedules_results.json`
- `/workspace/research/cycle-oja-degeneracy/probe_oja_reset_schedules_summary.md`

Validation commands:

```bash
uv run --with torch python -m py_compile /workspace/research/cycle-oja-degeneracy/probes/probe_oja_reset_schedules.py

uv run --with torch python /workspace/research/cycle-oja-degeneracy/probes/probe_oja_reset_schedules.py \
  --steps 80 --burn-in 20 --seeds 0 \
  --streams stationary abrupt_switch equal_eigs tail_energy

uv run --with torch python /workspace/research/cycle-oja-degeneracy/probes/probe_oja_reset_schedules.py \
  --d 16 --rank 2 --steps 600 --burn-in 100 --seeds 0 1 2 \
  --streams stationary abrupt_switch equal_eigs tail_energy rotating \
  --methods galore_svd oja_qr gha cov_decay_power oja_adaptive_svd_spike \
    oja_periodic_reset oja_eigengap_reset oja_qr_every5 \
  --svd-window 8 --refresh-period 20 --reset-period 40 \
  --eigcheck-period 20 --qr-cadence 5
```

Setup:

- CPU-only `float64` vector-gradient toy probe, `d=16`, `rank=2`, `600`
  steps, three seeds, burn-in `100`.
- Streams: `stationary`, `abrupt_switch`, `equal_eigs`, `tail_energy`, plus a
  cheap `rotating` stream.
- Baselines: `galore_svd`, `oja_qr`, and `gha`.
- `cov_decay_power` is the forgetting/eigen-decay variant. It intentionally
  does not scale `Q` before QR, because that scale would be removed by QR.
  Instead it maintains a decayed full covariance sketch and takes a power step,
  so it is a diagnostic `O(d^2)` memory/update method, not an `O(dk)` Oja
  optimizer state.
- `oja_adaptive_svd_spike` boosts Oja LR from `0.025` to `0.12` for `25` steps
  when projector distance to the rolling-SVD reference is at least `0.55`.
- `oja_periodic_reset` mixes fully to rolling-SVD top vectors every `40` steps.
- `oja_eigengap_reset` checks every `20` steps and resets only when rolling
  covariance evidence shows a dominant changed subspace: eigengap at least
  `0.15`, rolling-SVD projector drift at least `0.35`, and current distance at
  least `0.50`.
- `oja_qr_every5` is the reduced-QR approximation, with QR cleanup every `5`
  steps.

Primary results:

| Method | Abrupt lag to captured energy >= 0.90 | Stationary captured energy | Equal/tail stable | Total method runtime vs periodic SVD | Decision |
| --- | ---: | ---: | --- | ---: | --- |
| `galore_svd` | `26.7` | `0.9628` | yes | `0.0197s` | baseline |
| `oja_qr` | `56.3` | `0.9923` | yes | `0.0733s` | baseline |
| `gha` | `52.0` | `0.9897` | yes | `0.1115s` | baseline |
| `cov_decay_power` | `29.7` | `0.9924` | yes | `0.0715s` | fail: lag cut < 2x and cost > SVD |
| `oja_adaptive_svd_spike` | `20.0` | `0.9909` | yes | `0.2529s` | fail: cost > SVD |
| `oja_periodic_reset` | `20.0` | `0.9853` | yes | `0.0628s` | fail: cost > SVD |
| `oja_eigengap_reset` | `20.0` | `0.9908` | yes | `0.0698s` | fail: cost > SVD |
| `oja_qr_every5` | `56.3` | `0.9923` | no | `0.0319s` | fail: no lag cut, unstable orthogonality |

Decision rule applied: recommend a schedule to C2 only if it cuts abrupt-switch
lag by at least `2x` versus plain Oja/QR, does not reduce stationary captured
energy by more than `0.02` absolute, remains finite/non-explosive with
orthogonality error at most `1e-2` on `equal_eigs` and `tail_energy`, and does
not exceed measured toy runtime of periodic SVD. No tested schedule passed the
full rule.

Supporting observations:

- Adaptive SVD-spike, periodic reset, and eigengap reset all reduced abrupt
  lag to `20.0` steps, beating the `2x` threshold against Oja/QR's `56.3`
  steps in this run. They failed only on measured toy cost versus periodic SVD.
- `cov_decay_power` improved lag from `56.3` to `29.7` steps and preserved
  stationary energy, but it missed the strict `2x` threshold and is `O(d^2)`.
- Reduced QR cadence preserved span-level captured energy because metrics
  evaluate `canonical_qr(Q)`, but its actual update became badly scaled:
  residual fraction was `0.9691` on `abrupt_switch`, and max
  `||Q^TQ-I||` reached `27.27` on `abrupt_switch`, `6.57` on `equal_eigs`,
  and `9.86` on `tail_energy`. It should not be treated as a stable drop-in
  replacement for per-step QR in this toy.
- SVD-triggered schedules churned in degenerate spectra: adaptive SVD-spike had
  mean projector drift `0.3035` on `equal_eigs` and `0.2971` on `tail_energy`,
  compared with Oja/QR drift `0.1050` and `0.1038`. Captured energy alone would
  miss this instability of basis choice inside weakly identified subspaces.
- The eigengap-reset trigger avoided purely every-step resetting, but with the
  noisy rolling covariance it still triggered often on `equal_eigs` and
  `tail_energy` (`24.7` mean triggers), so the current trigger is not yet a
  reliable degeneracy filter.

Limitations:

- Runtime is Python CPU wall time for tiny `d=16` method-local update work. It
  is useful for this toy cost comparison but not a production kernel benchmark.
- The rolling-SVD reference used for metrics is diagnostic and not charged to
  every method. Methods that explicitly use rolling SVD or eigengap checks do
  pay their own method-local eig/SVD cost.
- These are synthetic vector-gradient streams, not training runs. They test
  state adaptation and update geometry only.
- Hyperparameters were not swept; the result rules out only the tested
  schedules and thresholds.

Next gate recommendation: do not promote a reset/forgetting schedule to C2 yet.
The narrowest useful next gate is to design an `O(dk)` or low-constant
change-detection signal that can reproduce the `20`-step lag of SVD-based
resets without paying rolling-SVD/eigengap cost or adding churn under
`equal_eigs` and `tail_energy`. If C2 still wants an immediate diagnostic, use
periodic or eigengap SVD reset only as an oracle baseline, not as the proposed
Oja optimizer mechanism.

## Follow-Up: Oja-Local Change Detectors

Team lead follow-up requested Oja-local change detectors for reset/reheat that
do not use rolling SVD, eigengaps, or eigenvalues in their trigger. A new
standalone CPU toy probe was added.

New artifacts:

- `/workspace/research/cycle-oja-degeneracy/probes/probe_oja_local_change_detector.py`
- `/workspace/research/cycle-oja-degeneracy/probe_oja_local_change_detector_results.json`
- `/workspace/research/cycle-oja-degeneracy/probe_oja_local_change_detector_summary.md`

Validation commands:

```bash
uv run --with torch python -m py_compile /workspace/research/cycle-oja-degeneracy/probes/probe_oja_local_change_detector.py

uv run --with torch python /workspace/research/cycle-oja-degeneracy/probes/probe_oja_local_change_detector.py \
  --steps 160 --burn-in 40 --seeds 0 \
  --streams stationary abrupt_switch equal_eigs tail_energy

uv run --with torch python /workspace/research/cycle-oja-degeneracy/probes/probe_oja_local_change_detector.py \
  --d 16 --rank 2 --steps 600 --burn-in 100 --seeds 0 1 2 \
  --streams stationary abrupt_switch equal_eigs tail_energy rotating
```

Setup:

- CPU-only `float64` vector-gradient toy probe, `d=16`, `rank=2`, `600`
  steps, seeds `0 1 2`, burn-in `100`.
- Streams: `stationary`, `abrupt_switch`, `equal_eigs`, `tail_energy`, and
  `rotating`.
- Baselines/comparators: `oja_qr`, `galore_svd`, and the previous
  `oja_adaptive_svd_spike`.
- Local trigger inputs only: current `Q`, current gradient `g`, residual
  fraction, projected/coefficient cosine and drop ratios, Oja update-norm
  proxy, previous local projected/coefficient vectors, and EWMA local scalars.
  Rolling SVD is used only for `galore_svd`, `oja_adaptive_svd_spike`, and
  diagnostic distance-to-rolling-SVD metrics.
- Tested local variants: residual-spike LR reheat, projected cosine/drop LR
  reheat, Oja-delta LR reheat, combined EWMA/vote LR reheat, and residual-spike
  partial residual-direction mix/reset.

Primary results:

| Method | Abrupt lag to captured energy >= 0.90 | Stationary captured energy | Equal/tail triggers | Stable equal/tail | Total runtime vs periodic SVD | Decision |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| `galore_svd` | `26.7` | `0.9628` | n/a | yes | `0.0221s` | baseline |
| `oja_qr` | `56.3` | `0.9923` | `0.0` | yes | `0.0838s` | baseline |
| `oja_adaptive_svd_spike` | `20.0` | `0.9909` | `23.7` | yes | `0.2774s` | comparator |
| `local_residual_reheat` | `15.7` | `0.9780` | `5.5` | yes | `0.2106s` | fail: cost > SVD |
| `local_cosine_reheat` | `16.0` | `0.9843` | `14.3` | yes | `0.1933s` | fail: churn and cost |
| `local_oja_delta_reheat` | `36.3` | `0.9923` | `14.8` | yes | `0.1900s` | fail: lag, churn, cost |
| `local_combined_reheat` | `16.0` | `0.9843` | `3.3` | yes | `0.1883s` | fail: cost > SVD |
| `local_residual_mix_reset` | `18.3` | `0.8045` | `0.0` | yes | `0.1898s` | fail: stationary drop and cost |

Decision rule applied: pass only if a detector cuts abrupt-switch lag by at
least `2x` versus plain Oja/QR, keeps stationary captured-energy drop
`<= 0.02` absolute, remains finite/non-explosive with orthogonality error at
most `1e-2` on `equal_eigs` and `tail_energy`, has equal/tail trigger churn
materially below the previous SVD-triggered reset comparator, and total
method-local runtime is not above periodic SVD in the toy. No local detector
passed the full rule.

Supporting observations:

- `local_combined_reheat` is the closest failure: it cut abrupt lag from
  `56.3` to `16.0`, kept stationary drop to `0.0080`, reduced equal/tail churn
  from `23.7` to `3.3`, and remained orthogonally stable. It failed only the
  measured tiny-toy runtime rule (`0.1883s` total versus `0.0221s` for
  periodic SVD).
- `local_residual_reheat` gave the best abrupt lag (`15.7`) and acceptable
  churn (`5.5`) but had larger stationary degradation (`0.0143`) and higher
  total runtime (`0.2106s`).
- `local_cosine_reheat` and `local_oja_delta_reheat` were too sensitive in
  degenerate or tail-energy streams. Their equal/tail trigger means (`14.3`
  and `14.8`) were lower than SVD-spike's `23.7` but not materially low under
  the stricter churn gate used here.
- `local_residual_mix_reset` shows why cheap residual-direction replacement is
  risky: it had zero equal/tail churn and cut abrupt lag to `18.3`, but it also
  fired under stationary noise and reduced stationary captured energy by
  `0.1879`.
- All local detectors kept `||Q^T Q - I||` near floating-point scale on
  `equal_eigs` and `tail_energy`; no nonfinite or explosion counts occurred.

Limitations:

- Runtime is Python CPU wall time for tiny `d=16` method-local update paths.
  It is a harsh toy comparison because per-step QR dominates local methods
  while periodic SVD refreshes only every `20` steps.
- Detector-only time was also reported, but the pass/fail cost gate used total
  method-local runtime as requested.
- These are synthetic vector-gradient streams, not optimizer training runs.
  They test state adaptation and update geometry only.
- Hyperparameters were lightly tuned only to suppress initialization-triggered
  residual resets; no broad threshold or LR sweep was run.

Next gate recommendation: do not promote an Oja-local reset/reheat mechanism
to C2 as a passing method. The best next gate is a focused implementation-cost
probe for `local_combined_reheat`: separate detector overhead from QR/Oja
maintenance, test whether cheaper orthonormalization or batched layer-level
updates can make the local detector competitive with periodic SVD without
reintroducing the reduced-QR instability already observed.

## Follow-Up: Direct-Leading-Vector Update Rule

Team-lead pivot requested targeted degeneracy probes for using the Oja state
itself as the update direction. The reset/detector branch remains parked after
the cost failures above.

New artifacts:

- `/workspace/research/cycle-oja-degeneracy/probes/probe_direct_leading_vector.py`
- `/workspace/research/cycle-oja-degeneracy/probe_direct_leading_vector_results.json`
- `/workspace/research/cycle-oja-degeneracy/probe_direct_leading_vector_summary.md`

Validation commands:

```bash
uv run --with torch python -m py_compile /workspace/research/cycle-oja-degeneracy/probes/probe_direct_leading_vector.py

uv run --with torch python /workspace/research/cycle-oja-degeneracy/probes/probe_direct_leading_vector.py \
  --steps 80 --burn-in 20 --seeds 0

uv run --with torch python /workspace/research/cycle-oja-degeneracy/probes/probe_direct_leading_vector.py \
  --steps 600 --burn-in 100 --seeds 0 1 2
```

Setup:

- CPU-only `float64` synthetic geometry probe, no datasets or training.
- Vector Oja state `Q in R^{d x k}` uses
  `Q <- qr(Q + rho g (Q^T g)^T)`, then the current update is measured.
- `k=1` signed direct update is `u = sign(g^T q1) q1`. The raw unsigned
  `q1` is included only as a sign-failure diagnostic.
- `k>1` direct forms are `normalize(Q sign(Q^T g))` and
  `normalize(Q Q^T g)`.
- Vector baselines are SNGM `g / ||g||`, normalized EMA momentum, and
  projected normalized momentum `normalize(Q Q^T m)`.
- Matrix factors `U,V` track `E[G G^T]` and `E[G^T G]` by Oja/QR.
  Direct matrix updates include signed `u1 v1^T`, `normalize(U V^T)`,
  `normalize(U sign(U^T G V) V^T)`, and
  `normalize(U (U^T G V) V^T)`.
- Matrix baselines are Frobenius-normalized gradient, Frobenius-normalized
  EMA matrix momentum, and Muon-like `polar(M)` by SVD. Because full polar of
  a rank-deficient rectangular momentum includes null-space completion, the
  rank-1 direct update has cosine and Frobenius norm ratio about `1/sqrt(3)`
  against the full `4 x 3` polar factor even when its nonzero mode matches.

Primary vector results, averaged over seeds `0 1 2`, post burn-in:

| Case | k | Update | Cos vs SNGM | Cos vs norm momentum | Uphill | Regret vs SNGM | Mean-direction alignment |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `positive_collinear` | 1 | signed direct | `1.0000` | `1.0000` | `0.0000` | `0.0002` | `499.9998` |
| `positive_collinear` | 1 | raw unsigned | `-0.3333` | `-0.3333` | `0.6667` | `669.5438` | `-166.6665` |
| `random_sign_collinear` | 1 | signed direct | `1.0000` | `0.3613` | `0.0000` | `0.0000` | `0.0000` |
| `covariance_top_not_mean` | 1 | signed direct | `0.9928` | `0.3755` | `0.0000` | `7.9894` | `8.6579` |
| `isotropic_equal_eigs` | 1 | signed direct | `0.3897` | `0.1714` | `0.0000` | `830.8660` | `0.0000` |
| `k2_ambiguous_top_subspace` | 2 | signed `q1` | `0.6581` | `0.2492` | `0.0000` | `171.3717` | `0.0000` |
| `k2_ambiguous_top_subspace` | 2 | coefficient sign | `0.8940` | `0.3335` | `0.0000` | `52.9109` | `0.0000` |
| `k2_ambiguous_top_subspace` | 2 | projected | `0.9942` | `0.3809` | `0.0000` | `2.8701` | `0.0000` |

Primary matrix results, averaged over seeds `0 1 2`, post burn-in:

| Case | k | Update | Cos vs SNGM | Cos vs norm momentum | Cos vs polar | Uphill | Regret vs SNGM | Mean-direction alignment |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `rank1_aligned_positive` | 1 | signed direct | `1.0000` | `1.0000` | `0.5773` | `0.0000` | `0.0026` | `499.9981` |
| `rank1_aligned_positive` | 1 | raw/`U V^T` | `0.3333` | `0.3333` | `0.1924` | `0.3333` | `466.6125` | `166.6651` |
| `rank1_random_sign` | 1 | signed direct | `1.0000` | `0.3587` | `0.2071` | `0.0000` | `0.0017` | `0.0000` |
| `covariance_top_not_mean_polar` | 1 | signed direct | `0.9895` | `0.3395` | `0.5774` | `0.0000` | `12.6933` | `0.0000` |
| `equal_singular_values_basis_ambiguity` | 2 | signed `u1v1^T` | `0.4558` | `0.1816` | `0.1482` | `0.0000` | `385.3272` | `0.0000` |
| `equal_singular_values_basis_ambiguity` | 2 | coefficient sign | `0.9013` | `0.3575` | `0.2916` | `0.0000` | `69.8629` | `0.0000` |
| `equal_singular_values_basis_ambiguity` | 2 | projected | `0.9991` | `0.4024` | `0.3283` | `0.0000` | `0.6359` | `0.0000` |
| `rank2_stable_singular_subspace` | 2 | signed `u1v1^T` | `0.8296` | `0.8317` | `0.5773` | `0.0000` | `185.5363` | `416.0092` |
| `rank2_stable_singular_subspace` | 2 | coefficient sign | `0.7018` | `0.6934` | `0.5776` | `0.0000` | `324.6621` | `346.5821` |
| `rank2_stable_singular_subspace` | 2 | projected | `0.9993` | `0.9985` | `0.7988` | `0.0000` | `0.7572` | `498.8331` |

Interpretation:

1. The only clean direct-leading-vector success is the degenerate aligned
   rank-1 case with explicit sign correction. There it collapses to SNGM or
   normalized momentum up to convergence and scaling.
2. Raw unsigned leading vectors are not descent-safe. They had uphill rates of
   roughly `0.50` under random signs/isotropic streams and `0.67` in one
   positive-collinear vector seed aggregate because the Oja eigenvector sign is
   arbitrary.
3. Random-sign collinear streams let signed direct match the current gradient,
   but this is not a useful optimizer advantage: the mean direction is zero,
   and normalized momentum intentionally averages the sign noise.
4. In covariance-top-not-mean cases, direct Oja follows the high-variance
   covariance mode. It gets high current-gradient alignment (`0.9928` vector,
   `0.9895` matrix) but nearly zero persistent mean-direction alignment in the
   matrix case and only `8.6579` over `500` vector post-burn steps. This is the
   core instability risk: covariance energy is not necessarily objective
   descent signal.
5. For `k>1`, `normalize(Q Q^T g)` behaves like projected SNGM when the
   gradient lies in the tracked subspace. The coefficient-sign and direct
   `U V^T` forms lose information and are basis-dependent. On stable rank-2
   matrix gradients, projected had cosine `0.9993` vs SNGM while coefficient
   sign fell to `0.7018` and `U V^T` was actually uphill one third of the
   time.
6. Equal eigenvalues/singular values remain a real degeneracy. Direct
   coefficient-sign updates can look acceptable on current-gradient alignment
   but have no stable mean/objective direction in the toy, and their behavior
   depends on the arbitrary basis chosen inside the equal-energy subspace.

Conditions for exact equivalence:

- Vector signed direct equals SNGM/normalized momentum only when gradients are
  collinear with the tracked Oja vector, the Oja state has converged or is
  initialized on that line, update norms are matched, and the sign source is
  explicitly `sign(g^T q1)` or otherwise matched to the baseline.
- Matrix signed `u1 v1^T` equals Frobenius-normalized gradient only when the
  current matrix gradient is rank-1 and aligned with the tracked left/right
  factors, with a matched sign and norm scale.
- `normalize(U (U^T G V) V^T)` is a projected-gradient/SNGM variant, not a
  direct-leading-vector rule in the strong sense; when the subspace captures
  the gradient it collapses toward projected normalized gradient rather than
  providing a distinct update.
- Full Muon-like polar momentum is not exactly rank-1 direct Oja even in
  aligned rank-1 streams, because the full polar factor has orthogonal
  completion and different Frobenius norm. A rank-truncated polar comparison
  would be a different baseline and should be named explicitly.

Decision for C2: do not promote the direct-leading-vector rule as a serious
optimizer candidate. The signed rank-1 rule is either SNGM/normalized-momentum
like in collinear cases or follows covariance energy that can be unrelated to
the persistent descent direction. The `k>1` coefficient-sign and `U V^T` forms
are basis/sign fragile; the projected form is the only robust one here, but it
is a projected normalized-gradient baseline rather than a new direct Oja
optimizer. Keep direct-leading-vector updates only as diagnostics or negative
controls unless a future non-degenerate synthetic task shows better cumulative
objective/mean alignment than SNGM and normalized or polar momentum without
uphill failures.

Limitations:

- These are small synthetic geometry probes, not training runs or convergence
  evidence.
- Online linear regret uses current synthetic gradients; mean-direction
  alignment is reported separately because high-variance current-gradient
  alignment can be misleading.
- Hyperparameters were fixed (`steps=600`, burn-in `100`, `beta=0.9`,
  vector `rho=0.06`, matrix `rho=0.035`) and not swept.
- Matrix polar comparison uses the full SVD polar factor for a `4 x 3` matrix;
  rank-deficient polar behavior is non-unique in the null space.

## Follow-Up: Low-Rank Tail Eigen-Preconditioner

Team-lead assignment requested a focused CPU probe for damped low-rank Oja
eigen-preconditioning with scalar/diagonal tails and matrix Kronecker factors.

New artifacts:

- `/workspace/research/cycle-oja-degeneracy/probes/probe_lowrank_tail_preconditioner.py`
- `/workspace/research/cycle-oja-degeneracy/probe_lowrank_tail_preconditioner_results.json`
- `/workspace/research/cycle-oja-degeneracy/probe_lowrank_tail_preconditioner_summary.md`

Validation commands:

```bash
uv run --with torch python -m py_compile /workspace/research/cycle-oja-degeneracy/probes/probe_lowrank_tail_preconditioner.py

uv run --with torch python /workspace/research/cycle-oja-degeneracy/probes/probe_lowrank_tail_preconditioner.py \
  --online-steps 60 --online-burn-in 20 --seeds 0 \
  --alphas 0.25 0.5 1.0 --eps 0 1e-8 1e-4

uv run --with torch python /workspace/research/cycle-oja-degeneracy/probes/probe_lowrank_tail_preconditioner.py \
  --alphas 0.25 0.5 1.0 --eps 0 1e-8 1e-4 --seeds 0 1 2
```

Setup:

- CPU-only `float64` closed-form synthetic covariances, no datasets or GPU.
- Vector update:
  `Q diag((lambda_i+eps)^(-alpha)) Q^T g + (tau+eps)^(-alpha)(I-QQ^T)g`.
- Diagonal-tail variant applies coordinate residual variances to
  `(I-QQ^T)g`; this is exact in the coordinate-aligned case tested here and
  should not be treated as generally exact after arbitrary rotations.
- Matrix update:
  `L_eps^(-alpha) G R_eps^(-alpha)` with low-rank-plus-scalar-tail left/right
  factors. Component scaling is reported as
  `c_ij (Lambda_i+eps)^(-alpha) (Sigma_j+eps)^(-alpha)`.
- Online case samples vector gradients from a known covariance, updates Oja/QR
  plus EWMA `lambda/tau`, and compares the online update with the true oracle
  over `1000` steps, burn-in `200`, seeds `0 1 2`.

Primary metrics at `alpha=0.5`, `eps=1e-8`:

| Case | Rule | Cos vs full oracle | Norm ratio | Rel update error | Tail fraction | Progress ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `vector_lowrank_isotropic_tail` | scalar tail | `1.000000` | `1.000000` | `0.000000` | `0.944117` | `1.000000` |
| `vector_diagonal_anisotropic_tail` | scalar tail | `0.810770` | `0.797817` | `0.585508` | `0.959980` | `0.984647` |
| `vector_diagonal_anisotropic_tail` | diagonal tail | `1.000000` | `1.000000` | `0.000000` | `0.974717` | `1.000000` |
| `matrix_separable_rank1` | Kronecker scalar tails | `1.000000` | `1.000000` | `0.000000` | n/a | n/a |
| `matrix_separable_rank2` | Kronecker scalar tails | `1.000000` | `1.000000` | `0.000000` | n/a | n/a |
| `matrix_nonseparable_marginal_mismatch` | marginal Kronecker | `0.993795` | `0.283756` | `0.718698` | n/a | n/a |

Near-zero damping results:

| alpha | eps | Any nonfinite | Any norm explosion | Max abs finite coefficient |
| ---: | ---: | --- | --- | ---: |
| `0.25` | `0` | true | false | `3.162e3` |
| `0.25` | `1e-8` | false | false | `1.000e2` |
| `0.25` | `1e-4` | false | false | `1.000e1` |
| `0.50` | `0` | true | false | `1.000e7` |
| `0.50` | `1e-8` | false | false | `1.000e4` |
| `0.50` | `1e-4` | false | false | `1.000e2` |
| `1.00` | `0` | true | true | `1.000e14` |
| `1.00` | `1e-8` | false | false | `1.000e8` |
| `1.00` | `1e-4` | false | false | `1.000e4` |

Online Oja vs true oracle, averaged over seeds `0 1 2` at `eps=1e-8`:

| alpha | Mean cosine | Mean norm ratio | Mean rel error | Mean tail fraction | Progress ratio |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `0.25` | `0.982435` | `1.019303` | `0.204612` | `0.653101` | `1.019346` |
| `0.50` | `0.893295` | `0.994606` | `0.492994` | `0.824300` | `1.046495` |
| `1.00` | `0.549857` | `0.629967` | `0.885603` | `0.974666` | `1.032108` |

Interpretation:

1. The scalar-tail algebra is correct in the isotropic omitted-tail case:
   the low-rank-plus-scalar-tail update matched the full oracle to numerical
   precision.
2. With anisotropic omitted coordinates, scalar tail is materially different
   from the full oracle (`0.585508` relative update error at `alpha=0.5`),
   while the coordinate-aligned diagonal tail collapses to the diagonal oracle.
   That is a baseline, not an Oja-only novelty.
3. Zero or tiny damping is unsafe. At `eps=0`, zero eigenvalues produce
   nonfinite updates, and `alpha=1` produced a norm explosion. Even with
   `eps=1e-8`, `alpha=1` reached coefficient scale `1e8`.
4. Separable matrix cases matched the full Kronecker oracle exactly, as
   expected. The correct naming depends on exponent: `alpha=0.25` is
   Shampoo-style per side, `alpha=0.5` is SOAP-like/factor RMS, and
   `alpha=1.0` is Oja-SON/sketched-Newton-like inverse/factored inverse.
5. In the nonseparable marginal-mismatch case, left/right marginals selected
   `(0,0)` while the full vectorized top mode was `(0,1)`. The observed error
   showed up mostly as scale (`0.283756` norm ratio, `0.718698` relative
   error), not direction, because the toy used a shared coordinate product
   basis.
6. The online Oja estimator did not match the true oracle closely enough to
   justify a distinct C2 optimizer path. `alpha=0.5` had decent norm ratio but
   only `0.893295` mean cosine and `0.492994` mean relative update error; the
   local quadratic progress proxy above `1.0` should be interpreted narrowly,
   not as convergence evidence.

Known-baseline mapping for C2:

- `projected_only` is an OSD/Ori/GaLore projection ablation.
- `scalar_tail alpha=1/2` is Sketchy/S-AdaGrad-like low-rank plus escaped-mass
  preconditioning if the state semantics match.
- `diagonal_tail alpha=1/2` is a diagonal RMS/AdaGrad tail baseline.
- `matrix alpha=1/4` is low-rank Shampoo/S-Shampoo.
- Eigenbasis Adam/RMS with `M,V` is SOAP-family, not Oja-only.
- `alpha=1` is Oja-SON/sketched Newton-like inverse.
- `k=1 alpha=1/2` aligned with `g` is normalized gradient.

Decision for C2: do not promote damped low-rank tail eigen-preconditioning as
a new Oja-only optimizer variant from this evidence. The exact cases collapse
to known low-rank/diagonal/Kronecker baselines; the online Oja case remains
geometrically far from the true oracle; and the near-zero damping sweep shows
that finite damping is mandatory. Worth testing only if a future candidate has
finite damping, avoids these baseline equivalences, and beats projected-only
plus diagonal/RMS tails on a toy quadratic progress gate without relying on an
oracle-aligned coordinate tail.

Limitations:

- These are closed-form toy probes, not training runs or convergence evidence.
- The diagonal-tail success is coordinate-aligned by construction; rotated
  residual covariance was not made exact.
- The online Oja estimator used fixed `rho=0.015`, EWMA `0.02`, rank `2`, and
  `1000` steps; no sensitivity sweep was run.
- The quadratic progress ratio is a cheap local proxy under a chosen quadratic,
  not proof of optimizer superiority.

## Follow-Up: Oja Rank Diagnostic For Projection Skip/Refresh

Team-lead fast-lane assignment requested a CPU-only toy diagnostic probe for
using streaming Oja/GHA eigenvalue and residual-energy estimates as a
GaLore/OSD-style low-rank projection gate.

New artifacts:

- `/workspace/research/cycle-oja-degeneracy/probes/probe_oja_rank_diagnostic.py`
- `/workspace/research/cycle-oja-degeneracy/probe_oja_rank_diagnostic_results.json`
- `/workspace/research/cycle-oja-degeneracy/probe_oja_rank_diagnostic_summary.md`

Validation commands:

```bash
uv run --with torch python -m py_compile /workspace/research/cycle-oja-degeneracy/probes/probe_oja_rank_diagnostic.py

uv run --with torch python /workspace/research/cycle-oja-degeneracy/probes/probe_oja_rank_diagnostic.py \
  --steps 80 --burn-in 20 --window 16 --seeds 0 \
  --cases stable_low_rank high_tail_full_ish abrupt_switch equal_eigs_isotropic

uv run --with torch python /workspace/research/cycle-oja-degeneracy/probes/probe_oja_rank_diagnostic.py \
  --seeds 0 1 2 --steps 600 --window 64 --kmax 8
```

Setup:

- CPU `float64`, `d=64`, `kmax=8`, seeds `0 1 2`, rolling SVD window `64`.
- Streams: `stable_low_rank`, `high_tail_full_ish`, `abrupt_switch`, and
  `equal_eigs_isotropic`.
- Oja/GHA state tracks a rank-`kmax` subspace plus EWMA residual energy and a
  small coefficient-covariance EWMA. Rank is estimated from the eigenvalues of
  that `k x k` coefficient covariance plus residual energy, making the rank
  diagnostic invariant to rotations inside the tracked Oja subspace.
- Rolling-window SVD is used only as a toy oracle label for useful rank,
  projection skip decisions, and stale-subspace refresh labels.

Aggregate results:

| Case | Oja rank err vs oracle | False low-rank positive | Oja residual | Oja captured | Random captured | Oja use rate | Oracle use rate | Skip acc vs SVD | Refresh recall | Event lag |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `stable_low_rank` | `0.6199` | `0.0000` | `0.0863` | `0.8481` | `0.1197` | `0.9109` | `1.0000` | `0.9109` | `0.7917` | n/a |
| `high_tail_full_ish` | `0.0000` | `0.0000` | `0.7983` | `0.2003` | `0.1236` | `0.0000` | `0.0000` | `1.0000` | `0.0000` | n/a |
| `abrupt_switch` | `2.4449` | `0.0000` | `0.1251` | `0.8025` | `0.1136` | `0.5955` | `1.0000` | `0.5955` | `0.1068` | `0.0000` |
| `equal_eigs_isotropic` | `0.0000` | `0.0000` | `0.8754` | `0.1252` | `0.1246` | `0.0000` | `0.0000` | `1.0000` | `0.0000` | n/a |

Timing averaged `140.62` microseconds/step for the Oja diagnostic path versus
`260.57` microseconds/step for rolling SVD in this Python CPU toy on manager
rerun. The original engineer run reported `157.66` versus `285.54`
microseconds/step, so the ordering was stable while Python wall time varied.

Interpretation:

1. The skip diagnostic passed the intended false-positive tests: high-tail and
   isotropic/equal-eigen streams had high residual fractions and zero Oja
   low-rank use rate.
2. On stable low-rank streams, Oja roughly matched rolling-SVD rank and used
   low-rank projection on `91.09%` of warm steps, with captured energy far above
   a random rank-8 subspace.
3. Nonstationarity detection fired immediately at the abrupt switch event, but
   rank estimation during adaptation remained poor and refresh recall versus
   the rolling-SVD stale-subspace label was only `0.1068`. This supports a
   spike/reset trigger, not a reliable sustained refresh scheduler by itself.
4. The useful implementation detail is diagnostic, not optimizer update logic:
   use Oja residual fraction, coefficient-covariance eigenspectrum, and
   current-gradient captured energy to decide whether a low-rank projector is
   worth using or should be skipped/refreshed.

Decision for C2: narrow use only. The skip gate passed on stable low-rank,
high-tail, and equal-eigen toy cases, and the abrupt-switch spike fired with
zero-step event lag. However, abrupt-switch rank error stayed high and refresh
recall versus the rolling-SVD stale-subspace label was only `0.1068`, so this
does not justify replacing a rolling-SVD/OSD refresh policy without a stronger
scheduler. Treat the result as a candidate skip/reset diagnostic, not optimizer
or projector-refresh evidence.

Limitations:

- Synthetic coordinate-aligned Gaussian streams only; no neural-network
  gradients, losses, or convergence evidence.
- Fixed `rho=0.02`, EWMA beta `0.97`, threshold `0.90`, residual threshold
  `0.25`, and `kmax=8`; no sensitivity sweep.
- Equal-eigen behavior remains degenerate: skip behavior is sensible, but the
  tracked basis itself is arbitrary.
- Timing is Python-level CPU wall time and only supports a relative toy-cost
  comparison.

## Follow-Up: Oja Rank Diagnostic Threshold Sweep

Team-lead Stage 2 fast-lane assignment requested a CPU-only threshold and
sensitivity calibration for the Oja rank diagnostic, using rolling-window SVD
only as an oracle label and not as an online input.

New artifacts:

- `/workspace/research/cycle-oja-degeneracy/probes/probe_oja_rank_diagnostic_sweep.py`
- `/workspace/research/cycle-oja-degeneracy/probe_oja_rank_diagnostic_sweep_results.json`
- `/workspace/research/cycle-oja-degeneracy/probe_oja_rank_diagnostic_sweep_summary.md`
- Smoke artifacts:
  `/workspace/research/cycle-oja-degeneracy/probe_oja_rank_diagnostic_sweep_smoke_results.json`
  and
  `/workspace/research/cycle-oja-degeneracy/probe_oja_rank_diagnostic_sweep_smoke_summary.md`

Validation commands:

```bash
uv run --with torch python -m py_compile /workspace/research/cycle-oja-degeneracy/probes/probe_oja_rank_diagnostic_sweep.py

uv run --with torch python /workspace/research/cycle-oja-degeneracy/probes/probe_oja_rank_diagnostic_sweep.py \
  --mode smoke --stage-steps 80 --final-steps 100 --burn-in 20 \
  --stage-seeds 0 --final-seeds 0 --top-n-base 2 --top-n-final 2 \
  --results /workspace/research/cycle-oja-degeneracy/probe_oja_rank_diagnostic_sweep_smoke_results.json \
  --summary /workspace/research/cycle-oja-degeneracy/probe_oja_rank_diagnostic_sweep_smoke_summary.md

uv run --with torch python /workspace/research/cycle-oja-degeneracy/probes/probe_oja_rank_diagnostic_sweep.py \
  --mode main --stage-steps 240 --final-steps 600 --burn-in 80 \
  --stage-seeds 0 --final-seeds 0 1 2 --top-n-base 4 --top-n-final 8
```

Sweep strategy:

- Avoided a full Cartesian grid to stay inside CPU-only fast-lane budget.
- Stage 1 swept captured-energy threshold, residual threshold, `kmax`, Oja
  `rho`, EWMA beta, and rolling-label window on seed `0`.
- Stage 2 expanded the best base families over refresh current-residual
  threshold, residual-spike threshold, Oja projector-drift threshold, and
  stale-label capture-gap definition.
- Final reran the top expanded candidates on seeds `0 1 2`.

Best threshold family:

- Captured-energy threshold `0.85`
- Residual threshold `0.40`
- `kmax=8`
- Oja `rho=0.04`
- EWMA beta `0.95`
- Rolling-label window `64`
- Refresh current residual threshold `0.30`
- Refresh spike threshold `1.2`
- Refresh q-delta threshold `0.08`
- Stale-label capture gap `0.10`

Aggregate decision metrics for the best final candidate:

| Case | Skip acc | False low-rank positive | Refresh recall | Refresh FPR | Event lag | Rank err vs oracle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `stable_low_rank` | `0.9994` | `0.0000` | `1.0000` | `0.4444` | n/a | `0.2763` |
| `high_tail_full_ish` | `1.0000` | `0.0000` | `0.0000` | `0.0000` | n/a | `0.0000` |
| `abrupt_switch` | `0.8590` | `0.0000` | `0.9931` | `0.4818` | `0.0000` | `1.0468` |
| `equal_eigs_isotropic` | `1.0000` | `0.0000` | `0.0000` | `0.0000` | n/a | `0.0000` |

Decision rule result: pass. Abrupt-switch refresh recall improved from the
prior `0.1068` to `0.9931`, stable/high-tail/equal skip accuracy stayed above
`0.8` with minimum `0.9994`, and high-tail/equal false low-rank positives
remained `0.0000`, below the `0.05` limit. Under the requested rule, this
threshold family can be proposed to C2 as a toy-calibrated diagnostic default.

Cost: the Oja diagnostic path averaged `124.51` microseconds/step versus
`235.75` microseconds/step for cached rolling-SVD oracle construction in this
Python CPU rerun. The full main calibration wall time was `64.21` seconds.

Interpretation:

1. Lowering captured-energy strictness to `0.85`, increasing Oja adaptation to
   `rho=0.04`, and using beta `0.95` made the Oja diagnostic responsive enough
   to recover abrupt-switch stale labels without admitting low-rank use on the
   high-tail/equal-eigen false-positive cases.
2. The improvement comes from separating skip/use decisions from a refresh
   trigger based on current-gradient residual, Oja update drift, and recent
   low-rank confidence. This remains an online Oja-policy signal; rolling SVD
   is only the evaluator.
3. The important caveat is over-refresh: refresh false-positive rate was
   `0.4444` on stable low rank and `0.4818` on abrupt switch outside oracle
   refresh labels. The requested decision rule did not constrain refresh FPR,
   but C2 should treat this as an aggressive reset/refresh diagnostic, not a
   cheap scheduler ready for optimizer integration.

Recommendation for C2: promote only as a diagnostic default for the next
projector-refresh probe, paired with an explicit refresh-budget or cooldown
ablation. Do not treat this as optimizer evidence or as proof that continuous
Oja state can replace SVD refresh without additional control on refresh rate.

Limitations:

- Synthetic coordinate-aligned Gaussian streams only; no neural-network
  gradients, objectives, or convergence metrics.
- Calibration target is a rolling-SVD toy oracle, so stale-label definitions
  materially affect recall and false-positive rates.
- The online policy includes a recent low-rank-confidence memory equal to the
  label window; this is still online but should be ablated before production use.
- Timing is Python CPU wall time, not a fused optimizer benchmark.

## Follow-Up: Oja Rank Diagnostic Refresh Cooldown/Budget Sweep

Team-lead Stage 2 fast-lane assignment requested a CPU-only ablation of
refresh-budget and cooldown gates for the previous best rank-diagnostic
threshold family. The online policy used only Oja/current-gradient signals and
its own trigger/refresh history; rolling SVD remained evaluation-only.

New artifacts:

- `/workspace/research/cycle-oja-degeneracy/probes/probe_oja_rank_diagnostic_cooldown.py`
- `/workspace/research/cycle-oja-degeneracy/probe_oja_rank_diagnostic_cooldown_results.json`
- `/workspace/research/cycle-oja-degeneracy/probe_oja_rank_diagnostic_cooldown_summary.md`
- Smoke artifacts:
  `/workspace/research/cycle-oja-degeneracy/probe_oja_rank_diagnostic_cooldown_smoke_results.json`
  and
  `/workspace/research/cycle-oja-degeneracy/probe_oja_rank_diagnostic_cooldown_smoke_summary.md`

Validation commands:

```bash
uv run --with torch python -m py_compile /workspace/research/cycle-oja-degeneracy/probes/probe_oja_rank_diagnostic_cooldown.py

uv run --with torch python /workspace/research/cycle-oja-degeneracy/probes/probe_oja_rank_diagnostic_cooldown.py \
  --mode smoke --stage-steps 80 --final-steps 100 --burn-in 20 \
  --stage-seeds 0 --final-seeds 0 --top-n-final 2 \
  --results /workspace/research/cycle-oja-degeneracy/probe_oja_rank_diagnostic_cooldown_smoke_results.json \
  --summary /workspace/research/cycle-oja-degeneracy/probe_oja_rank_diagnostic_cooldown_smoke_summary.md

uv run --with torch python /workspace/research/cycle-oja-degeneracy/probes/probe_oja_rank_diagnostic_cooldown.py \
  --mode main --stage-steps 240 --final-steps 600 --burn-in 80 \
  --stage-seeds 0 --final-seeds 0 1 2 --top-n-final 16
```

Decision rule result: no pass. No evaluated refresh gate achieved refresh FPR
`<=0.15` while keeping abrupt recall `>=0.8`, stable/high-tail/equal skip
accuracy `>=0.8`, and high-tail/equal false low-rank positives `<=0.05`.

Least-bad policy family:

- Base threshold family fixed at energy `0.85`, residual `0.40`, `kmax=8`,
  Oja `rho=0.04`, EWMA beta `0.95`, window `64`, current residual `0.30`,
  spike `1.2`, q-delta `0.08`, stale capture gap `0.10`.
- Refresh gate: cooldown `0`, max refreshes per 100 steps `100`, consecutive
  votes `1`, residual+qdelta conjunction `false`, stable suppression window
  `8`, suppression residual `0.18`, suppression min-good count `6`.

Aggregate metrics for the least-bad final policy on seeds `0 1 2`:

| Case | Skip acc | False low-rank positive | Refresh recall | Refresh FPR | Event lag | Refresh rate | Rank err vs oracle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `stable_low_rank` | `0.9994` | `0.0000` | `1.0000` | `0.2184` | n/a | `0.2545` | `0.2763` |
| `high_tail_full_ish` | `1.0000` | `0.0000` | `0.0000` | `0.0000` | n/a | `0.0000` | `0.0000` |
| `abrupt_switch` | `0.8590` | `0.0000` | `0.9931` | `0.2651` | `0.0000` | `0.3295` | `1.0468` |
| `equal_eigs_isotropic` | `1.0000` | `0.0000` | `0.0000` | `0.0000` | n/a | `0.0000` | `0.0000` |

Cost: the Oja policy averaged `125.90` microseconds/step versus `239.73`
microseconds/step for cached rolling-SVD oracle construction. Full cooldown
calibration wall time was `100.20` seconds.

Interpretation:

1. Stable-good-capture suppression reduced the previous worst refresh FPR from
   `0.4818` to `0.2651` while preserving abrupt recall `0.9931`, but this is
   still above the requested `0.15` cap.
2. Policies satisfying the FPR cap did so by requiring two votes or
   residual+q-delta conjunction; the best low-FPR final alternatives had max
   FPR around `0.13` but abrupt recall only about `0.59`, or max FPR below
   `0.01` with abrupt recall around `0.18`.
3. Skip accuracy and false low-rank positives stayed strong across the
   evaluated policy family, so the blocker is specifically refresh calibration,
   not the skip/use diagnostic.

Recommendation: do not propose a refresh default to C2 from this fast-lane
gate. Keep the previous threshold family only as a skip/use diagnostic default
and promote refresh scheduling to a separate event-level design, likely with a
stateful refresh/reset simulation rather than per-step trigger matching.

Limitations:

- Synthetic coordinate-aligned Gaussian streams only; no neural-network
  gradients, objectives, or convergence metrics.
- Refresh FPR/recall are per-step against a rolling-SVD toy oracle; event-level
  usefulness may differ from per-step label matching.
- The policy does not simulate downstream basis refresh or reset effects after
  a trigger.
- Timing is Python CPU wall time, not fused optimizer overhead.


## Stage 2 Fast-Lane Follow-Up: Event Refresh Labels

Added `/workspace/research/cycle-oja-degeneracy/probes/probe_oja_rank_diagnostic_event_refresh.py` to re-score the cooldown-sweep refresh triggers as events. The primary scoring window is `32` steps: the abrupt switch is a hit if any online trigger lands in `[steps//2, steps//2 + window)`, while false triggers on stable/high-tail/equal traces are collapsed to one event per local window and divided by eligible negative windows.

Best normal policy `cd0_b100_v2_any_sup32x24`: abrupt event recall `1.0000` with lag `0.6667`, but max negative event FPR `0.3725` and max false events/100 `1.2179`. Per-step baseline remains comparable to the cooldown failure: stable per-step refresh FPR `0.0612`, abrupt per-step recall `0.5264`. Skip/use diagnostics remain intact with min skip accuracy `0.9994` and max false low-rank positives `0.0000`. Oracle reset changed stable false events/100 from `1.2179` to `2.6282`, so repeated false fires were not eliminated by a perfect post-trigger alignment.

Decision: event-collapsing does not meet the requested `event FPR <= 0.15` with abrupt event recall `>= 0.8`. C2 should interpret refresh labels only as coarse state-change annotations for offline analysis, not as per-step deployment targets or optimizer refresh defaults. Stop refresh scheduling for this cycle and retain the skip/use diagnostic as the accepted positive.

## Stage 2 Fast-Lane Follow-Up: Streaming Tracker Alternatives

Added `/workspace/research/cycle-oja-degeneracy/probes/probe_streaming_tracker_alternatives.py` to compare Oja/GHA against PAST and a simple decayed SVD row sketch on the same synthetic diagnostic cases. Rolling-window SVD remained an evaluation oracle only; tracker policies used their own streaming state and the current gradient.

Artifacts:

- `/workspace/research/cycle-oja-degeneracy/probe_streaming_tracker_alternatives_results.json`
- `/workspace/research/cycle-oja-degeneracy/probe_streaming_tracker_alternatives_summary.md`

Aggregate metrics on seeds `0 1 2`, `d=64`, `kmax=8`, `steps=600`, `window=64`:

| Tracker | BAcc vs oracle | Rank MAE | Captured error | False low-rank neg cases | us/step | State floats |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| decayed_svd_sketch | 1.0000 | 0.1462 | 0.1421 | 0.0000 | 186.75 | 1025 |
| oja_gha | 0.9646 | 0.3308 | 0.1567 | 0.0000 | 190.72 | 578 |
| past | 0.5000 | 3.9526 | 0.1485 | 1.0000 | 178.93 | 641 |

Decision: no pivot. Neither non-Oja comparator materially improved skip/use balanced accuracy or rank error at similar state/cost, so this gate stops broad streaming-tracker diagnostics for C3.

Limitations: this remains a synthetic diagnostic gate, not production optimizer evidence; the sketch comparator is a simple decayed SVD sketch and the alternative thresholds were lightly matched rather than exhaustively calibrated.
