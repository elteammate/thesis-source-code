# C1 Nonstationary Oja/GHA Notes

Manager: M1 Rawls  
Cycle: C1 `prior-art-bounds`  
Access date: 2026-05-01  
Scope: bounded source-backed notes for C3 covariance-shift toy streams. No GPU or training. This is not an exhaustive survey.

## Research Summary

C3 found plain Oja/QR lags periodic SVD badly after abrupt covariance shifts. The question here is whether source-backed nonstationary subspace-tracking mechanisms can make an Oja/GHA-only optimizer memory useful without reviving unsafe novelty claims.

Bottom line: the mechanisms exist, but they are prior-art crowded. The most plausible engineering path is not "new streaming PCA"; it is a narrow optimizer-memory story: keep only Oja/GHA eigenvectors plus optional eigenvalue estimates, add a time-decay or reset policy, and test whether that state is useful when Adam-style moments are removed. If the method adopts PAST/RLS inverse-correlation state, periodic SVD, projected Adam moments, or elaborate change detectors, it erodes the Oja/GHA-only claim.

## Prior Art Map

| Mechanism | Source and location | Equation or rule | Optimizer-memory implication |
| --- | --- | --- | --- |
| Plain Oja update | Oja 1982, J. Math. Biology, PDF lines/equations around Eq. (6)-(8), pp. 269-270: https://www.cs.cmu.edu/afs/cs/user/bhiksha/WWW/courses/deeplearning/Fall.2016/pdfs/OJA.pca.pdf | For sample `x_t`, `q <- q + eta (x_t x_t^T q - (q^T x_t x_t^T q) q)`, or QR form `Q <- QR((I + eta x_t x_t^T) Q)`. Oja's analysis assumes a stationary input process and decreasing gain such as `eta_t proportional 1/t`. | Baseline only. Stationary/decreasing-gain Oja is expected to be slow after a shift. Constant or reset learning rates are needed for tracking. |
| GHA / Sanger rule | Sanger 1989, Neural Networks, Sec. 1 Eq. (1)-(2), proof pages 3-4: https://hasler.ece.gatech.edu/Courses/MachineLearning/FoundationalPapers/Sanger1989.pdf | With `y=Cx`, `Delta C = eta (y x^T - LT(y y^T) C)`, where `LT` keeps the lower-triangular part. Rows converge to ordered eigenvectors under stationary assumptions. | Natural multi-vector Oja state. GHA itself is not a nonstationary fix; schedules around `eta`, decay, and resets matter. |
| Exponential covariance forgetting | Chatterjee 2005, Neural Networks, Sec. 1 lines 105-107 in ScienceDirect preview: https://www.sciencedirect.com/science/article/abs/pii/S0893608004002308 | Maintain `A_t = beta A_{t-1} + (1-beta) x_t x_t^T`; effective window about `1/(1-beta)`. Choose `beta close to 1` for slow drift, smaller for fast drift. | Most direct schedule for gradient covariance drift. Novelty-crowded as adaptive PCA, but compatible with Oja/GHA-only if implemented as decay in eigenvalue/Oja update, not full covariance storage. |
| Recursive PCA / adaptive process monitoring | Li, Yue, Valle-Cervantes, Qin 2000, Journal of Process Control 10:471-486, abstract/source page: https://www.sciencedirect.com/science/article/pii/S0959152400000226 | Recursive correlation/covariance updates and PCA-model confidence limits for slow normal process changes. Related thesis excerpt gives `R_k = mu(R_{k-n}+Delta b^T Delta b) + (1-mu) Xhat_k^T Xhat_k`, where `mu` is a forgetting factor. | Crowded for "adaptive PCA under nonstationarity." Useful evidence that decay is standard, not novel. |
| PAST / PASTd | Yang 1995, IEEE TSP 43(1):95-107, DOI 10.1109/78.365290; convergence paper Yang 1996: https://www.sciencedirect.com/science/article/pii/0165168496000084 | Standard PAST minimizes exponentially weighted reconstruction error `sum_i beta^{t-i} ||x_i - W_t y_i||^2`, using `y_i approx W_{i-1}^T x_i`. RLS recursion: `y=W^T x`, `h=P y`, `g=h/(beta+y^T h)`, `e=x-Wy`, `W <- W + e g^T`, `P <- (P-g h^T)/beta`. | Strong prior-art crowding. PAST may track shifts better than Oja, but `P` is extra inverse-correlation state, so it is no longer Oja/GHA-only optimizer memory. |
| Variable forgetting factor PASTd | Lim, Song, Sung 2000, Electronics Letters 36(16):1434-1435, abstract lines 25-27: https://sejong.elsevierpure.com/en/publications/variable-forgetting-factor-pastd-algorithm-for-time-varying-subsp | Adapt `beta_t` to time-varying subspace environments; simulations include abrupt DOA changes and outperform fixed PASTd in nonstationary and stationary cases. | Supports adaptive forgetting schedules. Novelty-crowded; using VFF as a guard is safer than claiming it as a contribution. |
| CCIPCA amnesic averaging | Weng, Zhang, Hwang 2003, IEEE TPAMI 25(8):1034-1040, Eq. (4), Eq. (8), lines 276-307 and 520-525 in accessible text: https://abcdocz.com/doc/742916/candid-covariance-free-incremental-pca | Base update: `v_n = ((n-1)/n) v_{n-1} + (1/n) u_n u_n^T v_{n-1}/||v_{n-1}||`. Amnesic update: `v_n = ((n-1-l)/n) v_{n-1} + ((1+l)/n) u_n u_n^T v_{n-1}/||v_{n-1}||`; typical `l` is 2-4. | A lightweight forgetting analogue for Oja. Crowded as incremental PCA; maybe useful if C3 wants no new matrix state. |
| Adaptive Oja learning rate | Henriksen & Ward 2019, AdaOja, arXiv v2 abstract and Algorithms 1-2: https://arxiv.org/abs/1905.12115 | `G_t = X_t^T X_t Q_{t-1}/B`; column `i`: `b_t[i]=sqrt(b_{t-1}[i]^2 + ||G_t[:,i]||^2)`, `Q[:,i] <- Q[:,i] + G_t[:,i]/b_t[i]`, then QR. | Helps avoid hand-tuned Oja `eta`, but source assumes streaming PCA over a fixed distribution. For abrupt shifts, accumulating `b_t` can freeze learning unless reset/decay is added. |
| Oja++ gradual initialization | Allen-Zhu & Li 2017, arXiv v4 abstract and Algorithm 2/page 58: https://arxiv.org/abs/1607.07837 | Oja++ adds random columns in epochs: start with fewer random columns, append more later, and use the same QR Oja rule. Source goal is faster stationary streaming k-PCA, global/gap-free rates. | Restart/gradual reinit inspiration, but not a nonstationary tracking method by itself. Directly crowded by Ori for low-rank optimizer projectors. |
| Subspace change tests | Xie, Xie, Moustakides 2020, Sequential Analysis / arXiv, abstract lines 37-39: https://arxiv.org/abs/1811.03936 | Detect covariance changes from identity to unknown spiked covariance via largest-eigenvalue Shewhart and Subspace-CUSUM procedures. | Supports residual/eigenvalue triggers for restarts. Too much detector state/hyperparameterization can swamp the optimizer-memory story. |

## Mechanisms and Novelty Safety

Novelty-safe only as optimizer engineering:

- Exponential Oja/GHA forgetting: use `eta_t` and eigenvalue updates that target a finite effective window. Safe if state remains `Q`, optional `lambda`, and a few scalar counters. Not safe as a novelty claim.
- Decayed AdaOja-style step control: replace unbounded `b_t^2 += ||G_t||^2` with `b_t^2 = beta_b b_{t-1}^2 + ||G_t||^2`. This is an inference from AdaOja plus forgetting-factor literature, not a directly sourced algorithm.
- Conservative restart/reheat: on a drift signal, temporarily increase `eta`, lower `beta`, or randomize a fraction of columns. Safe as a toy-stream guard, but not as a contribution.

Prior-art crowded or novelty-eroding:

- PAST/PASTd/VFF-PASTd: likely stronger trackers, but the RLS inverse-correlation matrix `P` is extra optimizer state and changes the story from Oja/GHA-only memory.
- Full recursive covariance PCA or moving-window SVD: useful baselines, not compatible with the continuous `O(dk)` Oja-only claim.
- Oja++ as "continuous SVD replacement": already crowded by OSD/Ori from earlier C1 notes; use only as baseline/inspiration.
- Subspace-CUSUM/largest-eigenvalue detectors: source-backed but detector thresholds add state and hyperparameters; use minimal proxy statistics first.

## Candidate C3 Schedules

### 1. Fixed-window exponential Oja/GHA

Hypothesis: A finite-memory Oja/GHA state with constant `eta` and decayed eigenvalues will recover from abrupt covariance shifts faster than decreasing-gain Oja/QR while remaining cheaper and more continuous than periodic SVD.

Update:

```text
Given gradient/sample x_t and Q_t in R^{d x k}:
Y_t = Q_t^T x_t
Q_raw = Q_t + eta * (x_t Y_t^T - Q_t tril(Y_t Y_t^T))   # GHA form
Q_{t+1} = QR(Q_raw)
lambda_{t+1} = beta_lambda * lambda_t + (1-beta_lambda) * diag(Y_t Y_t^T)
```

Test grid: `eta in {0.02, 0.05, 0.1}`, effective windows `W in {50, 200, 1000}` via `beta_lambda=1-1/W`. Keep `eta` constant within a run.

Baseline: decreasing-gain Oja/QR from C3, periodic window-SVD with same effective window, and oracle SVD on the true post-shift covariance if available.

Metric: post-shift recovery time to principal-angle error `sin^2 theta <= 0.1` or explained-variance ratio at least 95% of window-SVD; steady-state jitter before shift.

Decision rule: keep only if median recovery time is at least 2x faster than decreasing-gain Oja/QR and within 2x of periodic window-SVD over 5 seeds, with pre-shift jitter not worse than +0.05 `sin^2 theta`.

Expected failure mode: constant `eta` jitters under small eigengap/noisy streams, or QR/GHA ordering swaps columns; too-small `eta` still lags.

### 2. Decayed AdaOja with post-shift learning-rate reheat

Hypothesis: AdaOja-style gradient-norm scaling prevents unstable large Oja steps, but a decayed accumulator or explicit reheat is required after a covariance shift because the original cumulative `b_t` freezes adaptation.

Update:

```text
G_t = x_t x_t^T Q_t              # or minibatch covariance times Q
b_t[i]^2 = beta_b * b_{t-1}[i]^2 + ||G_t[:, i]||_2^2
eta_t[i] = eta_scale / (sqrt(b_t[i]^2) + eps)
Q_raw[:, i] = Q_t[:, i] + eta_t[i] * G_t[:, i]
Q_{t+1} = QR(Q_raw)

If drift_score_t > tau:
    b_t <- rho_b * b_t, with rho_b in {0.05, 0.2}
    eta_scale <- eta_reheat for H steps
```

Use a cheap drift score: `r_t = ||x_t - Q_t Q_t^T x_t||^2 / ||x_t||^2`; trigger when EWMA(`r_t`) exceeds its previous EWMA by `tau` for `m` consecutive steps.

Baseline: original AdaOja cumulative `b_t`, fixed-window exponential Oja/GHA, periodic window-SVD.

Metric: recovery time, maximum one-step subspace jump `||Q_t Q_t^T - Q_{t-1} Q_{t-1}^T||_F`, and fraction of false reheats before the shift.

Decision rule: keep if decayed/reheated AdaOja beats cumulative AdaOja recovery by at least 3x and does not trigger more than one false reheat per 1000 stationary samples at the tested noise level.

Expected failure mode: residual EWMA confuses high noise or eigengap collapse with real drift; columnwise `b_t` may make components learn at inconsistent rates and lose eigenvalue ordering.

### 3. Partial restart / random-column injection

Hypothesis: After abrupt shifts, carrying the entire old subspace is harmful. Randomly replacing low-energy or high-residual columns after a detected shift can emulate Oja++ warm-start benefits for nonstationary streams while preserving most of the old state.

Update:

```text
Run fixed-window exponential GHA.
Track residual EWMA r_t and eigengap proxy gap_t = (lambda_k - lambda_{k+1_proxy}) / (lambda_1 + eps)
If r_t spike persists for m steps:
    keep columns with top post-shift |q_i^T x_t|^2 EWMA
    replace p columns (p in {ceil(k/4), ceil(k/2)}) with random orthogonal vectors
    eta <- eta_high for H steps, then eta_base
    lambda_replaced <- median(lambda_kept)
```

If no `lambda_{k+1}` proxy exists, use residual energy as tail proxy: `lambda_tail_ewma = EWMA(||x_t - QQ^T x_t||^2)`.

Baseline: full reset, no reset fixed-window Oja/GHA, periodic window-SVD, and Oja++-style fresh run from random initialization at the shift point.

Metric: recovery time, catastrophic reset rate, and "regret area" `sum_{t=t_shift}^{t_shift+T} (EVR_svd_window(t)-EVR_method(t))`.

Decision rule: keep if partial restart reduces regret area by at least 30% versus no reset and by at least 15% versus full reset, while producing fewer catastrophic failures than full reset over 10 seeds.

Expected failure mode: false positives destroy a good subspace; random columns need too many samples to align when the eigengap is small; the trigger adds enough policy state to weaken the clean optimizer story.

## Optimizer-Use Risks

- Instability: constant or reheated Oja steps can explode or rotate rapidly under gradient spikes unless QR, norm clipping, and eigenvalue clipping are in place.
- Catastrophic resets: restart policies may erase useful curvature memory during transient gradient bursts, warmup, or data-order noise.
- Nonstationarity mismatch: toy abrupt covariance shifts are cleaner than training phase changes; optimizer gradients mix loss curvature, stochastic noise, augmentation, schedule changes, and batch composition.
- Extra state: `Q + lambda` is still narrow. Adding `b_t`, residual EWMA, trigger counters, and per-column restart metadata is probably acceptable as scalar/small state; adding PAST `P`, covariance matrices, or detector matrices erodes the Oja/GHA-only claim.
- Hyperparameter burden: `eta`, effective window, trigger threshold, reheat length, reset fraction, eigenvalue clipping, and per-layer choices may exceed AdamW/GaLore tuning burden.
- Cost: frequent QR/GHA orthonormalization and residual checks may erase Adam memory savings unless `k` is small and updates are batched.
- Novelty erosion: every nonstationary mechanism is known in subspace tracking. The surviving claim must stay at optimizer-state semantics: Oja/GHA eigenpair memory replacing Adam moments, not new adaptive PCA.

## Literature Gaps Worth Checking Next

- Primary full text for Yang 1995 PAST and Lim et al. 2000 VFF-PASTd equations, not just abstracts/standard recursions.
- Fast orthonormal PAST, sliding-window OPAST/PAST variants, and whether any have `O(dk)` state without an RLS matrix that could be compared fairly.
- "Forgetting Oja" or constant-step Oja tracking-error theory for explicitly time-varying covariance, especially bounds scaling with drift speed and eigengap.
- Recent nonstationary streaming PCA papers that combine change detection and restarts, especially with abrupt subspace-change benchmarks.
- Whether Ori or OSD includes drift/reinitialization schedules in code or appendices beyond the equation-level notes already checked.
- Optimizer-specific analogues: adaptive forgetting or reset policies for Shampoo/SOAP/GaLore/Muon under training phase shifts.

## Skeptic Review

Fast-lane note: no delegated skeptic review was run because the proposed next step is a cheap no-GPU toy-stream probe. Results must not be promoted to broader optimizer or novelty claims without retroactive skeptic review.

Weak or speculative points:

- The best-supported mechanisms are from signal processing/process monitoring, not deep-learning optimizer memory. Transfer to stochastic gradients is plausible but unproven.
- Decayed AdaOja and reheat are a synthesis of AdaOja plus forgetting-factor sources; I did not find a primary source that proposes exactly this combination for Oja under abrupt covariance shifts.
- Residual-trigger and eigengap-trigger restarts are source-inspired by subspace change detection, but the simple C3 trigger is not itself a validated detector with calibrated false-alarm guarantees.
- PAST/VFF-PASTd may be the better subspace tracker, but using it would likely invalidate the Oja/GHA-only memory claim because of RLS state.
- Source coverage is bounded. I did not exhaust IEEE signal-processing variants, missing-data subspace tracking, or all Oja tracking-error theory.

## Stage-2 Handoff

C3 should implement only toy-stream probes, not training. Start with schedule 1 as the cleanest Oja/GHA-only test; add schedule 2 if fixed windows are unstable; add schedule 3 only after residual/eigengap logs show clear shift signals. Log principal angles, explained variance ratio versus window-SVD, recovery time, regret area, false trigger count, QR/update wall time, and state bytes. Stop if no schedule recovers within 2x of periodic window-SVD on abrupt shifts without much worse stationary jitter.
