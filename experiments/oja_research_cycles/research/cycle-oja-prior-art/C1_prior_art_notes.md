# C1 Prior-Art Bounds: Continuous Oja/GHA Optimizer State

Access date: 2026-05-01. Scope: bounded primary-source scan of deep-learning optimizers and online-learning/sketching work relevant to using continuous Oja/GHA state over gradient covariance as optimizer memory. This is not an exhaustive survey.

## Bottom Line

The broad novelty claim does not survive. Continuous/online low-rank subspace tracking as a replacement for periodic SVD in low-rank LLM optimizers is already covered by Online Subspace Descent (OSD, NeurIPS 2024) and even more directly by Ori (OpenReview ICLR 2026 desk-rejected submission), which uses streaming k-PCA/Oja++ for gradient-subspace drift.

Surviving novelty, if any, is narrow: exact Oja/GHA covariance eigenpair state used as the only optimizer memory, replacing EMA first/second moments, especially for eigenvalue-preconditioned or direct-leading-vector update rules. This must be checked against OSD, Ori, GaLore, Sketchy/FD, SON/Oja-SON, SOAP/Shampoo, MoFaSGD, normalized momentum, and Muon before GPU training.

## Key Sources

| Source | Link | Relevance |
| --- | --- | --- |
| Oja (1982), "A Simplified Neuron Model as a Principal Component Analyzer" | https://www.cs.cmu.edu/afs/cs/user/bhiksha/WWW/courses/deeplearning/Fall.2016/pdfs/OJA.pca.pdf | Foundational online PCA rule; stationary covariance assumption. |
| Shampoo, Gupta et al. ICML 2018 | https://proceedings.mlr.press/v80/gupta18a.html | Tensor-axis second-moment preconditioners; not Oja/GHA or low-rank online subspace state. |
| CASPR, Duvvuri et al. ICLR 2024 | https://openreview.net/forum?id=8j9hz8DVi8 | Kronecker-sum axis preconditioners; Shampoo special case; not Oja/GHA. |
| Sketchy, Feinberg et al. NeurIPS 2023 | https://openreview.net/forum?id=DeZst6dKyi | Low-rank FD sketches of gradient covariance/preconditioners with O(dk) memory; major prior-art threat. |
| Sketched Online Newton, Luo et al. arXiv:1602.02202 | https://arxiv.org/abs/1602.02202 | OCO second-order method using sketches including Oja; Oja-SON threat. |
| GaLore, Zhao et al. ICML 2024 | https://arxiv.org/abs/2403.03507 | Periodic-SVD low-rank gradient projection and projected optimizer states. |
| Online Subspace Descent, Liang et al. NeurIPS 2024 | https://arxiv.org/abs/2408.12857 | Low-rank optimizer without SVD; projection matrix updated by online PCA. Direct threat. |
| SOAP, Vyas et al. arXiv:2409.11321v2 | https://arxiv.org/abs/2409.11321 | Adam/Adafactor in Shampoo eigenbasis; threat to eigenbasis-Adam framing. |
| Natural GaLore, Das 2024 | https://arxiv.org/abs/2410.16029 | Low-rank gradients with inverse empirical Fisher via Woodbury. |
| Q-GaLore, Zhang et al. 2024 | https://arxiv.org/abs/2407.08296 | Reduces/adapts GaLore SVD updates; threat to SVD-overhead motivation. |
| MoFaSGD, Mahdavinia & Mahdavi TMLR 2025 | https://openreview.net/forum?id=W3D3TVo9a3 | Dynamically updated low-rank SVD momentum state; threat to low-rank momentum memory claim. |
| Muon, Jordan 2024; Liu et al. 2025 | https://kellerjordan.github.io/posts/muon/ and https://arxiv.org/abs/2502.16982 | Orthogonalized momentum via Newton-Schulz; threat to direct-vector/normalized update variants. |
| Ori, Luo et al. OpenReview 2025/2026 | https://openreview.net/forum?id=jKLvOzsMH7 | Streaming k-PCA/Oja++ low-rank optimizer tracking gradient subspace drift. Direct Oja-family threat. |

## Central Claims Checked

- Shampoo: covers full/Kronecker second-moment preconditioning, not continuous Oja/GHA optimizer memory.
- CASPR: covers Kronecker-sum approximation to full-matrix Adagrad, not Oja/GHA.
- Sketchy: covers online low-rank gradient covariance/preconditioner sketches and sublinear memory; uses FD, not Oja as the main DL method.
- SON/Oja-SON: covers Oja sketches in online Newton/OCO; not modern DL optimizer replacing Adam, but a strong theoretical prior.
- GaLore: covers projected gradient optimizer state with periodic SVD; not continuous Oja/GHA.
- OSD: covers low-rank LLM optimizer state without SVD using online PCA projection updates; directly overlaps candidate rule 1.
- Ori: covers Oja++/streaming k-PCA projector updates for low-rank LLM optimization; directly overlaps candidate rule 1.
- SOAP: covers eigenbasis Adam/Adafactor over Shampoo preconditioners; not Oja, but threatens eigenbasis-preconditioning claims.
- Muon: covers momentum orthogonalization, not covariance tracking; threatens direct-vector update rules if they collapse to spectral/normalized momentum.

## Negative Searches

Queries/themes checked:
- "continuous Oja optimizer gradient covariance"
- "GHA gradient covariance optimizer deep learning"
- "Oja GaLore optimizer"
- "Oja Shampoo optimizer"
- "Oja optimizer gradient covariance deep learning"
- "Oja Online Newton Step optimizer"

Found OSD and Ori for online/streaming PCA projection optimizers. Did not find a primary source that clearly uses plain GHA/Oja covariance eigenpairs as the only optimizer memory replacing both first- and second-moment EMA buffers, nor a source using leading Oja vectors directly as the update direction in modern deep learning. This absence is bounded by the queries above.

## Ranked Prior-Art Threats

1. OSD and Ori: make "continuous online PCA/Oja-like subspace tracking instead of periodic SVD" non-novel for projected low-rank LLM optimization.
2. Sketchy and SON/Oja-SON: make "low-rank online covariance tracking/sketching as optimizer preconditioner" non-novel in OCO/adaptive-regularization framing.
3. GaLore/Q-GaLore/Natural GaLore: make low-rank projected optimizer-state memory and SVD-overhead mitigation crowded.
4. SOAP/Shampoo/CASPR: make eigenbasis preconditioning and second-moment covariance preconditioners crowded.
5. MoFaSGD/Subspace-Momentum: make low-rank momentum-memory compression crowded.
6. Muon/spectral descent: may absorb direct-vector update variants if they become normalized or orthogonalized momentum.

## Hypotheses And Gates

1. Mandatory equivalence gate: derive exact update equations and run synthetic-gradient cosine/update-norm checks against OSD, Ori/Oja++, GaLore, Sketchy/FD, SON/Oja-SON, SOAP/Shampoo, normalized momentum, and Muon. Stop or reposition as replication/ablation if candidate rule 1 is only projected gradients in online-tracked subspace.
2. Oja eigenvalue-preconditioning hypothesis: Oja/GHA eigenpairs used as the only adaptive state can improve an ill-conditioned synthetic quadratic and a tiny NN over projected-only updates. Baselines: full covariance oracle, diagonal Adam/RMSProp, Sketchy/FD, SOAP/Shampoo-style eigenbasis, Oja-SON conceptual baseline. Escalate only if stable across at least 3 seeds and not equivalent to known methods.
3. Direct-leading-vector hypothesis: using leading Oja vectors directly may provide useful denoised/spectral directions. Baselines: normalized momentum, Muon, rank-1 GaLore/OSD/Ori, random/frozen subspace. Stop if update cosine similarity exceeds 0.99 under common scalings or if loss becomes unstable in toy tests.

## Skeptic Review

Verdict: revise, close to stop for candidate rule 1. Remove broad novelty claims around continuous online PCA/Oja-like projection replacing periodic SVD. Keep only a narrow claim about exact optimizer-state semantics if the method truly removes EMA states and differs from OSD/Ori/GaLore/Sketchy/SON/Muon. No GPU training until the equivalence gate produces a surviving variant.

## Gate Recommendation

C2/C3 should first do a no-GPU theory/CPU equivalence report. Do not spend GPU on projected-gradient rule 1 unless it is explicitly repositioned as an OSD/Ori replication or ablation. Only consider later small training if a precise Oja/GHA-only state rule survives the equivalence checks and has a predeclared baseline/metric.
