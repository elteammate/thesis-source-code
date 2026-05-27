# C1 Design Note: Nonstationary Oja/GHA Tracking

Manager: M1 Rawls  
Cycle: C1 `prior-art-bounds`  
Access date: 2026-05-01  
Basis: `/workspace/research/cycle-oja-prior-art/C1_nonstationary_oja_notes.md`  
Compute: no GPU, no training

## Summary

C3 found plain Oja/QR lags periodic SVD badly after abrupt covariance shifts. The source-backed path is not a new subspace-tracking claim. It is an engineering gate: test whether a narrow Oja/GHA-only optimizer state can track nonstationary gradient covariance when equipped with finite-memory decay, adaptive or reheated step sizes, and conservative resets. PAST/RLS and moving-window SVD are strong baselines, but using their extra state would weaken the Oja/GHA-only memory claim.

## Source-Backed Mechanisms

| Mechanism | Source | Mechanism | Novelty status for this project |
| --- | --- | --- | --- |
| Plain Oja / QR Oja | [Oja 1982](https://www.cs.cmu.edu/afs/cs/user/bhiksha/WWW/courses/deeplearning/Fall.2016/pdfs/OJA.pca.pdf) | `q <- q + eta (x x^T q - (q^T x x^T q)q)` or `Q <- QR((I + eta x x^T)Q)`; classic analysis uses stationary input and decreasing gain. | Baseline only; expected to lag after shifts. |
| GHA / Sanger rule | [Sanger 1989](https://hasler.ece.gatech.edu/Courses/MachineLearning/FoundationalPapers/Sanger1989.pdf) | Multi-vector ordered PCA update `Delta C = eta (y x^T - LT(yy^T)C)`. | State-compatible, but not itself a nonstationary fix. |
| Exponential covariance forgetting | [Chatterjee 2005](https://www.sciencedirect.com/science/article/abs/pii/S0893608004002308), [Li et al. 2000](https://www.sciencedirect.com/science/article/pii/S0959152400000226) | Track finite-window covariance, conceptually `A_t = beta A_{t-1} + (1-beta) x_t x_t^T`. | Prior-art crowded, but safe as engineering if implemented through Oja/GHA state and scalar decay. |
| PAST / PASTd | Yang 1995, DOI `10.1109/78.365290`; Yang 1996 | Exponentially weighted reconstruction-error minimization with RLS-style `P` state; standard recursion uses `y=W^Tx`, `g=P y/(beta+y^T P y)`, `W <- W + (x-Wy)g^T`. | Strong tracker and baseline, but novelty-eroding because `P` is extra inverse-correlation memory. |
| Variable-forgetting PASTd | [Lim, Song, Sung 2000](https://sejong.elsevierpure.com/en/publications/variable-forgetting-factor-pastd-algorithm-for-time-varying-subsp) | Adapts forgetting factor for time-varying subspaces and abrupt changes. | Supports adaptive forgetting; crowded, not a contribution. |
| CCIPCA amnesic averaging | [Weng, Zhang, Hwang 2003](https://abcdocz.com/doc/742916/candid-covariance-free-incremental-pca) | Incremental PCA with amnesic coefficient increasing recent-sample weight. | Lightweight forgetting analogue; source-safe baseline/inspiration. |
| Adaptive Oja learning rate | [AdaOja, Henriksen and Ward 2019](https://arxiv.org/abs/1905.12115) | Columnwise AdaGrad-like normalization for Oja updates, followed by QR. | Helps tuning, but cumulative accumulator may freeze after shifts unless decayed/reset. Decayed version is a synthesis, not directly sourced. |
| Oja++ | [Allen-Zhu and Li 2017](https://arxiv.org/abs/1607.07837) | Faster stationary streaming k-PCA with staged/gradual random-column initialization. | Useful restart inspiration; Oja++ projector novelty is crowded by Ori/OSD. |
| Subspace-change tests | [Xie, Xie, Moustakides 2020](https://arxiv.org/abs/1811.03936) | Largest-eigenvalue Shewhart and Subspace-CUSUM procedures for covariance-change detection. | Supports residual/eigengap triggers; calibrated detectors add state and hyperparameters. |

## Novelty-Safe Boundary

Safe to test:

- Exponential Oja/GHA forgetting with state limited to `Q`, optional `lambda`, and scalar counters.
- Decayed or reset adaptive Oja step sizes if described as an engineering schedule, not as a new streaming PCA method.
- Conservative reheat or partial random-column restart triggered by residual/eigengap proxies.

Crowded or novelty-eroding:

- Claiming novelty for forgetting, adaptive PCA, Oja++, PAST, or change detection.
- Replacing Oja/GHA with PAST/RLS, moving-window SVD, or full recursive covariance PCA as the proposed optimizer memory.
- Adding enough detector or inverse-correlation state that the method is no longer "Oja/GHA-only."

## C3 Candidate Schedules

### 1. Fixed-Window Exponential GHA

Hypothesis: finite-memory GHA recovers from abrupt shifts faster than decreasing-gain Oja/QR while staying closer to the Oja/GHA-only memory claim than window-SVD.

Update:

```text
Y_t = Q_t^T x_t
Q_raw = Q_t + eta * (x_t Y_t^T - Q_t tril(Y_t Y_t^T))
Q_{t+1} = QR(Q_raw)
lambda_{t+1} = beta_lambda lambda_t + (1-beta_lambda) diag(Y_t Y_t^T)
```

Test grid: `eta in {0.02, 0.05, 0.1}`, effective window `W in {50, 200, 1000}` with `beta_lambda=1-1/W`.

Baselines: C3 decreasing-gain Oja/QR, periodic window-SVD with matching window, oracle post-shift SVD if available.

Decision rule: keep only if median post-shift recovery time is at least 2x faster than decreasing-gain Oja/QR and within 2x of periodic window-SVD over 5 seeds, with pre-shift jitter not worse by more than `+0.05` in `sin^2(theta)`.

Expected failure: constant `eta` jitters under small eigengap/noise; too-small `eta` still lags.

### 2. Decayed AdaOja With Reheat

Hypothesis: AdaOja-style normalization controls large steps, but decayed accumulators or reheat are needed because cumulative AdaOja freezes after a shift.

Update:

```text
G_t = x_t x_t^T Q_t
b_t[i]^2 = beta_b b_{t-1}[i]^2 + ||G_t[:, i]||_2^2
eta_t[i] = eta_scale / (sqrt(b_t[i]^2) + eps)
Q_raw[:, i] = Q_t[:, i] + eta_t[i] G_t[:, i]
Q_{t+1} = QR(Q_raw)

If EWMA(residual_t) spikes for m steps:
    b_t <- rho_b b_t
    eta_scale <- eta_reheat for H steps
```

Baselines: cumulative AdaOja, fixed-window GHA, periodic window-SVD.

Metrics: recovery time, maximum projector jump, false reheat count before shift.

Decision rule: keep if recovery is at least 3x faster than cumulative AdaOja and false reheats are at most 1 per 1000 stationary samples at the tested noise level.

Expected failure: residual spikes confound high noise/eigengap collapse with true drift; columnwise rates disrupt ordering.

### 3. Partial Restart / Random-Column Injection

Hypothesis: after an abrupt shift, retaining every old vector slows adaptation; replacing low-energy or high-residual columns can reduce regret while preserving part of the state.

Update:

```text
Run fixed-window GHA.
Track residual_t = ||x_t - QQ^T x_t||^2 / ||x_t||^2 and lambda/tail proxies.
If residual spike persists:
    keep strongest columns by EWMA(|q_i^T x_t|^2)
    replace p in {ceil(k/4), ceil(k/2)} columns with random orthogonal vectors
    eta <- eta_high for H steps, then eta_base
```

Baselines: no reset, full reset, periodic window-SVD, fresh Oja++-style restart at shift.

Metrics: recovery time, regret area versus window-SVD, catastrophic reset rate.

Decision rule: keep if partial restart reduces regret area by at least 30% versus no reset and 15% versus full reset over 10 seeds, with fewer catastrophic failures than full reset.

Expected failure: false positives destroy useful memory; small eigengap makes random columns slow to align.

## Optimizer Risks

- Gradient spikes and warmup transitions may trigger false resets or reheats.
- Constant/reheated Oja steps can rotate too aggressively unless QR, norm clipping, and eigenvalue clipping are applied.
- Hyperparameter burden is nontrivial: `eta`, window, trigger threshold, reheat length, reset fraction, clipping, and per-layer choices.
- Tail handling matters. Zero tail may fail useful optimization; SGD/diagonal/escaped-mass tails may erase distinction from AdaGrad/Sketchy-style methods.
- PAST/RLS or calibrated change detectors may track better, but their extra state undercuts the Oja/GHA-only optimizer-memory claim.
- All nonstationary mechanisms are prior-art crowded; any positive C3 result supports only an engineering path, not a novelty claim.

## Next Gate Recommendation

C3 should run no-GPU toy covariance-shift probes in this order: fixed-window exponential GHA, decayed AdaOja/reheat, then partial restart only if residual/eigengap logs show a clean shift signal. Do not send C2 back to optimizer training unless a schedule recovers within 2x of periodic window-SVD on abrupt shifts, avoids materially worse stationary jitter, and preserves the Oja/GHA-only state inventory.
