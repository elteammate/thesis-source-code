# C1 Streaming Tracker Pivot Scan

Manager: M1 Rawls  
Cycle: C1 `prior-art-bounds`  
Date: 2026-05-01  
Scope: primary-source scan for non-Oja streaming low-rankness diagnostics; no GPU, no code, no git

## Decision

There is no prior-art-safe method pivot from Oja/GHA to a broad "streaming low-rankness diagnostic" claim. The general territory is already covered by classic streaming PCA/subspace tracking, deterministic sketching, online Newton sketching, and recent low-rank deep-learning optimizers that track or refresh gradient subspaces.

The defensible pivot is narrower: run a comparative diagnostic benchmark of existing tracker families on the same C2/C3 trace labels. A non-Oja tracker beating Oja would justify replacing Oja as the logging baseline, but it would not create a new optimizer, refresh scheduler, rank allocator, or low-rank training method.

## Primary Sources Checked

| Family | Primary source | What it covers | Boundary for C1 |
| --- | --- | --- | --- |
| PAST | Bin Yang, "Projection Approximation Subspace Tracking," IEEE TSP 1995, DOI [`10.1109/78.365290`](https://doi.org/10.1109/78.365290) / [IEEE](https://ieeexplore.ieee.org/document/365290) | Recursive subspace tracking by minimizing a projection-approximation criterion with forgetting. | Makes PAST-style streaming subspace diagnostics old prior art; safe only as comparator. |
| OPAST | Abed-Meraim, Chkeif, Hua, "Fast orthonormal PAST algorithm," IEEE Signal Processing Letters 2000, DOI [`10.1109/97.823526`](https://doi.org/10.1109/97.823526) | Orthonormal PAST variant for principal subspace tracking. | Plausible CPU comparator when Oja orthogonality/drift is a failure mode. |
| Krasulina | T. P. Krasulina, "A method of stochastic approximation for the determination of the least eigenvalue of a symmetric matrix," 1969, DOI [`10.1016/0041-5553(69)90135-9`](https://doi.org/10.1016/0041-5553(69)90135-9), [MathNet](https://www.mathnet.ru/eng/zvmmf7061) | Classic stochastic approximation for eigenvectors. | Not a novelty pivot; useful as a simpler stochastic-PCA baseline. |
| Matrix Krasulina | Cheng Tang, "Exponentially convergent stochastic k-PCA without variance reduction," arXiv [`1904.01750`](https://arxiv.org/abs/1904.01750) | Matrix Krasulina for online k-PCA; adapts to data low-rankness under assumptions. | Stronger non-Oja online k-PCA comparator for synthetic C3 streams. |
| Frequent Directions | Ghashami, Liberty, Phillips, Woodruff, "Frequent Directions: Simple and Deterministic Matrix Sketching," SIAM J. Comput. 2016 / arXiv [`1501.01711`](https://arxiv.org/abs/1501.01711), DOI [`10.1137/15M1009718`](https://doi.org/10.1137/15M1009718) | Deterministic row-stream sketch with spectral/low-rank approximation guarantees. | Crowds any generic streaming covariance/low-rankness diagnostic; good robust comparator but may cost more than Oja per update. |
| Sketched Online Newton | Luo, Agarwal, Cesa-Bianchi, Langford, "Efficient Second Order Online Learning by Sketching," arXiv [`1602.02202`](https://arxiv.org/abs/1602.02202) | Online Newton with sketches, including Oja-style sparse sketching. | Blocks second-order/sketched optimizer framing; comparator only. |
| Sketchy | Feinberg et al., "Sketchy: Memory-efficient Adaptive Regularization with Frequent Directions," NeurIPS 2023, [OpenReview/PDF](https://openreview.net/pdf?id=DeZst6dKyi) | FD sketches for gradient covariance/preconditioning in deep learning; concentrated but changing spectra. | Direct threat to FD-as-diagnostic novelty in optimizers. |
| GaLore | Zhao et al., "GaLore: Memory-Efficient LLM Training by Gradient Low-Rank Projection," ICML 2024 / arXiv [`2403.03507`](https://arxiv.org/abs/2403.03507) | Periodic SVD low-rank gradient projection and projected optimizer state. | Mandatory low-rank optimizer context; diagnostic cannot be called a GaLore replacement. |
| Q-GaLore | Zhang et al., "Q-GaLore," arXiv [`2407.08296`](https://arxiv.org/abs/2407.08296) | Layer-adaptive low-rank gradients and reduced SVD operations using subspace convergence statistics. | Any skip/refresh diagnostic must compare against lazy-SVD/Q-GaLore-style labels. |
| Online Subspace Descent | Liang et al., "Memory-Efficient LLM Training with Online Subspace Descent," arXiv [`2408.12857`](https://arxiv.org/abs/2408.12857) | SVD-free low-rank optimizer using online PCA to update the projection matrix. | Makes online-PCA projector maintenance non-novel. |
| Ori | Luo et al., "Ori: Capturing Gradient Subspace Drift via Streaming k-PCA for Very Low-Rank LLM Training," [OpenReview](https://openreview.net/forum?id=jKLvOzsMH7) | Streaming k-PCA/Oja++ low-rank optimizer for gradient subspace drift. | Direct Oja-family threat; C1 must avoid optimizer/control claims. |
| InGaLore | Meng et al., "Memory-efficient neural network training via gradient compression through continuous basis tracking," Neurocomputing 2026, DOI [`10.1016/j.neucom.2026.133278`](https://doi.org/10.1016/j.neucom.2026.133278) / [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S0925231226006752) | Truncated incremental SVD to continuously update GaLore-style gradient projection bases. | Newly strengthens the boundary: continuous basis tracking for low-rank training is already claimed outside Oja. |
| SubTrack-Grad | Rajabi, Rambhatla, "SubTrack your Grad," [OpenReview](https://openreview.net/forum?id=nR0n4R1Ck2) | Grassmannian gradient-subspace tracking for memory-efficient LLM training/fine-tuning. | Additional direct threat to "streaming tracker for low-rank training" claims. |
| Flora | Hao, Cao, Mou, "Flora: Low-Rank Adapters Are Secretly Gradient Compressors," arXiv [`2402.03293`](https://arxiv.org/abs/2402.03293) | Random projection/resampling view of low-rank adapters as gradient compressors. | Useful non-adaptive baseline; not a subspace tracker. |

## Prior-Art-Safe Pivot Assessment

- **Not safe:** "We propose a streaming low-rankness diagnostic for gradients." Classic subspace tracking and FD already cover streaming low-rank approximation; Sketchy, OSD, Ori, SubTrack-Grad, Q-GaLore, and InGaLore cover the deep-learning gradient/training neighborhood.
- **Conditionally safe:** "We evaluate existing streaming trackers as logging-only diagnostics on our real-gradient trace labels after Oja failed." This is an empirical benchmark/harness claim, not method novelty.
- **Safe if a tracker wins:** "On this trace suite and label definition, tracker `X` had lower false-safe rate, lower false-skip rate, or lower energy/rank error than Oja at comparable CPU/state budget." The claim must include architecture, layers, window sizes, ranks, thresholds, and cost.
- **Still unsafe after a win:** optimizer improvement, online refresh default, rank-allocation default, projector replacement, training efficiency, or novelty over GaLore/Q-GaLore/OSD/Ori/Sketchy/Oja-SON.

## Plausible C3/C2 Comparators Under Small CPU/Memory Budgets

| Priority | Tracker | State/cost shape | Why compare | Main risk |
| --- | --- | --- | --- | --- |
| 1 | PAST/OPAST with forgetting | `O(dk + k^2)` state; `O(dk + k^2)` update, implementation-dependent | Designed for nonstationary subspace tracking; OPAST enforces orthonormality better than naive Oja. | RLS-style inverse/state may be numerically fragile and less honest under "tiny state" constraints. |
| 2 | Frequent Directions with small sketch `ell` | `O(d ell)` state; row update plus periodic/compress SVD on `ell x d` sketch | Deterministic covariance sketch with strong approximation guarantees; good reference for false-safe rates. | Compression SVD may dominate CPU; less purely streaming per step than Oja/PAST. |
| 3 | Matrix Krasulina | `O(dk)` state; SGD-like update | Natural non-Oja stochastic k-PCA comparator with low memory. | Similar stationarity/eigengap issues as Oja; may not fix real-trace false-skips. |
| 4 | Incremental SVD / Brand-style / InGaLore-style truncated update | `O(dk)` to `O(dk + k^2)` plus small SVD | Most directly comparable to continuous basis tracking for low-rank training. | Prior-art crowded and may require reset logic, so use as comparator only. |
| 5 | Random projection / Flora-style resampling | seed/state only plus projection budget | Cheap negative control: asks whether learned tracking beats randomized compression. | Not a low-rankness estimator; can only baseline cost and false-label behavior. |

PAST/OPAST and FD are the most useful next comparators. If they fail the same trace labels as Oja, close the broader diagnostic line. If one succeeds, keep it as logging instrumentation only.

## Recommended C3/C2 Gate

C3 should run a CPU synthetic and trace-replay comparison with fixed rank/sketch budgets:

- Same labels as the failed C2 broader exact-lazy-SVD trace: definite low-rank labels and exact lazy-SVD refresh labels.
- Same budgets across trackers: comparable `d*k` or `d*ell` state, wall time excluding trace I/O, and no GPU.
- Required metrics: false-safe low-rank, false-safe skip-refresh, false-skip, balanced accuracy, energy error, rank error, event recall/FPR, update time, and state bytes.
- Required baselines: Oja/GHA, PAST or OPAST, FD, Matrix Krasulina, random projection, periodic SVD, and exact lazy SVD.

Pass for logging-only continuation:

- A non-Oja tracker has false-safe low-rank `<= 0.05`, false-safe skip-refresh `<= 0.05`, balanced accuracy `>= 0.70`, and beats Oja by `>= 0.10` balanced accuracy or `>= 25%` state/time at matched false-safe rates.

Stop:

- No tracker beats Oja and the simple baselines under those thresholds.
- The best tracker only wins by tuning on evaluation windows, excluding hard layers, or changing labels after seeing failures.
- The best tracker is FD/incremental SVD but costs within noise of exact periodic/lazy SVD; then use exact SVD labels offline and drop streaming diagnostics.

## Decision Recommendation

Proceed only if C3 can run the comparator cheaply on existing synthetic streams and C2 trace artifacts. Do not collect new training traces for this pivot until at least one non-Oja tracker beats Oja on replayed artifacts. The likely useful output is a negative/benchmark result: "Oja was not the right streaming diagnostic; among existing trackers, `X` is the least bad under the same labels." That remains valuable, but it is not a publication-level novelty claim.

## Search Bounds

Browsed primary or near-primary pages for PAST, OPAST, Krasulina, Matrix Krasulina, Frequent Directions, Sketched Online Newton, Sketchy, GaLore, Q-GaLore, OSD, Ori, InGaLore, SubTrack-Grad, and Flora. Did not do a full citation-tree survey of all subspace trackers such as GROUSE, PETRELS, FAPI, YAST, or every 2025/2026 low-rank optimizer; those are likely relevant only if C3's first comparator sweep finds a positive signal.
