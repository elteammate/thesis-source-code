# C1 Source Boundary For C4/C5

Manager: M1 Rawls  
Cycle: C1 `prior-art-bounds` support  
Date: 2026-05-01  
Scope: primary-source boundary scan for admitted adjacent directions C4 and C5; no GPU, no training, no git

## Summary

The Oja optimizer/control portfolio remains stopped. C4 and C5 are admissible only because they no longer claim that Oja covariance state replaces Adam or controls low-rank projectors.

- **C4 curvature-covariance alignment audit:** safe as a measurement study of whether gradient covariance, empirical Fisher/noise covariance, Hessian, and GGN top subspaces align in the tested models/layers, and whether projected-step loss effects match that alignment.
- **C5 Adam-momentum compression:** safe as an optimizer-state compression experiment that preserves Adam/AdamW semantics as the reference and tests compression of the first moment. It is crowded by low-rank momentum, projected optimizer-state, factorized-moment, and quantized-state work.

## C4: Curvature-Covariance Alignment Boundary

| Source | Primary link | Boundary relevance |
| --- | --- | --- |
| Gur-Ari, Roberts, Dyer, "Gradient Descent Happens in a Tiny Subspace" | arXiv [`1812.04754`](https://arxiv.org/abs/1812.04754) | Reports gradients converging to a small subspace spanned by top Hessian eigenvectors. C4 must treat Hessian-gradient/covariance alignment as known phenomenon to audit, not a new discovery. |
| Sagun et al., "Empirical Analysis of the Hessian of Over-Parametrized Neural Networks" | arXiv [`1706.04454`](https://arxiv.org/abs/1706.04454) | Links Hessian outliers and data-dependent structure to covariance-like quantities. Supports auditing covariance-curvature relation, but crowds broad novelty. |
| Martens, "New insights and perspectives on the natural gradient method" | arXiv [`1412.1193`](https://arxiv.org/abs/1412.1193) | Fisher can act as a Hessian substitute in important cases and relates to GGN; also critiques empirical Fisher. C4 must distinguish true Fisher/GGN/empirical Fisher/gradient covariance. |
| Kunstner, Balles, Hennig, "Limitations of the Empirical Fisher Approximation for Natural Gradient Descent" | arXiv [`1905.12558`](https://arxiv.org/abs/1905.12558), NeurIPS 2019 | Shows empirical Fisher generally does not capture second-order information and approaches Fisher/Hessian only under restrictive conditions. C4 must not assume covariance equals curvature. |
| Botev, Ritter, Barber, "Practical Gauss-Newton Optimisation for Deep Learning" | PMLR [`v70/botev17a`](https://proceedings.mlr.press/v70/botev17a.html), arXiv [`1706.03662`](https://arxiv.org/abs/1706.03662) | GGN/Kronecker approximations are established preconditioning baselines. C4 should compare against GGN/HVP-based directions where feasible. |
| Wu, Wang, Su, "The alignment property of SGD noise and how it helps select flat minima" | NeurIPS 2022 [PDF](https://papers.nips.cc/paper_files/paper/2022/file/1e55c38dd7d465c2526ae29d7ec85861-Paper-Conference.pdf) | Studies SGD-noise covariance alignment with Fisher/local curvature and its stability implications. C4 should measure alignment rather than assume it. |
| Zhang, Yang, Tu, "On the Superlinear Relationship between SGD Noise Covariance and Loss Landscape Curvature" | arXiv [`2602.05600`](https://arxiv.org/abs/2602.05600) | Recent warning that covariance proportionality to Hessian holds only under restrictive conditions; supports C4 as a falsification audit. |

### Safe C4 Claims

- "On these models/layers/checkpoints, we measured overlap between top eigenspaces of gradient covariance, empirical Fisher or SGD-noise covariance, Hessian, and GGN."
- "We tested whether directions selected from one matrix predict projected-step loss effects under a fixed step-size grid."
- "The audit supports or rejects using gradient-covariance diagnostics as a curvature proxy in this setting."

### Unsafe C4 Claims

- "Gradient covariance top directions are Hessian/GGN directions" without direct eigenspace/HVP evidence.
- "Empirical Fisher is a Hessian approximation" as a blanket statement.
- "Projected covariance directions define a new preconditioner" or "curvature optimizer" without separate optimizer gates.
- "Loss decrease in projected steps proves training improvement."

### C4 Minimum Comparators

Use full or sampled versions depending on size:

- Hessian-vector/Lanczos top eigenspace.
- GGN/Fisher-vector top eigenspace for cross-entropy or likelihood models.
- Empirical Fisher/per-sample gradient covariance.
- Mini-batch gradient covariance/noise covariance after subtracting the mean gradient.
- Random subspace, diagonal/Adam-preconditioned direction, full gradient, and top-Hessian projected gradient.

## C5: Adam-Momentum Compression Boundary

| Source | Primary link | Boundary relevance |
| --- | --- | --- |
| Kingma, Ba, "Adam: A Method for Stochastic Optimization" | arXiv [`1412.6980`](https://arxiv.org/abs/1412.6980) | Defines first- and second-moment EMA reference semantics. C5 should preserve full AdamW as the control. |
| Loshchilov, Hutter, "Decoupled Weight Decay Regularization" | arXiv [`1711.05101`](https://arxiv.org/abs/1711.05101) | AdamW baseline; weight decay must remain decoupled when comparing compressed first-moment variants. |
| Shazeer, Stern, "Adafactor" | PMLR [`v80/shazeer18a`](https://proceedings.mlr.press/v80/shazeer18a.html), arXiv [`1804.04235`](https://arxiv.org/abs/1804.04235) | Factorized second-moment memory reduction; direct baseline for factorized optimizer-state savings. |
| Dettmers et al., "8-bit Optimizers via Block-wise Quantization" | arXiv [`2110.02861`](https://arxiv.org/abs/2110.02861), ICLR 2022 | Quantized optimizer-state compression; mandatory memory baseline if C5 claims practical memory savings. |
| GaLore | ICML 2024 / arXiv [`2403.03507`](https://arxiv.org/abs/2403.03507) | Projects gradients and keeps optimizer states in low-rank subspace; crowds projected Adam-state compression. |
| Q-GaLore | arXiv [`2407.08296`](https://arxiv.org/abs/2407.08296) | Combines quantization, low-rank projection, and layer-adaptive subspace updates; direct efficient low-rank training baseline. |
| LDAdam | arXiv [`2410.16103`](https://arxiv.org/abs/2410.16103) | Low-dimensional adaptive optimizer with projection-aware state updates and error feedback for gradient/state compression. |
| H-Fac | arXiv [`2406.09958`](https://arxiv.org/abs/2406.09958) | Rank-1 factorization for momentum and scaling estimators; direct factorized-moment threat. |
| MoFaSGD | OpenReview [`W3D3TVo9a3`](https://openreview.net/forum?id=W3D3TVo9a3), arXiv [`2507.08091`](https://arxiv.org/abs/2507.08091) | Maintains a dynamically updated low-rank SVD representation of first-order momentum. Directly crowds "low-rank momentum" claims. |
| MLorc | OpenReview [`sw7gHBmXls`](https://openreview.net/forum?id=sw7gHBmXls), arXiv [`2506.01897`](https://arxiv.org/abs/2506.01897) | Directly compresses and reconstructs momentum rather than gradients. Direct prior-art threat to C5. |
| LoRA-Pre / "Taming Momentum" | arXiv [`2602.24283`](https://arxiv.org/abs/2602.24283) | Low-rank momentum decomposition for Adam/Muon-style optimizer states; very direct 2026 threat. |
| Adam-mini | arXiv [`2406.16793`](https://arxiv.org/abs/2406.16793) | Reduces Adam memory by reducing learning-rate/second-moment resources; not first-moment compression, but relevant memory-efficient Adam baseline. |

### Safe C5 Claims

- "We test whether a compressed representation of AdamW's first moment can match full AdamW under fixed rank/byte budgets on specified tasks."
- "The method is an Adam-momentum compression variant, not an Oja covariance optimizer."
- "We compare against full AdamW, quantized Adam, Adafactor/factorized moments, GaLore/Q-GaLore-style projected optimizer state, LDAdam, H-Fac, MoFaSGD, MLorc, and simple low-rank/SVD momentum baselines where implementation cost permits."
- "If positive, the contribution is an empirical operating point or implementation tradeoff in a crowded optimizer-state compression space."

### Unsafe C5 Claims

- "Novel low-rank momentum compression" without distinguishing from MoFaSGD, MLorc, LoRA-Pre, H-Fac, and LDAdam.
- "Replaces Adam memory" if the second moment remains full, factorized, quantized, or omitted without an explicit inventory.
- "Oja covariance memory compresses Adam" or any covariance-subspace framing inherited from stopped C1 branches.
- "General memory-efficient Adam replacement" from toy or single-model evidence.

### C5 Minimum Comparators

- Full AdamW with identical schedule, precision, clipping, and decoupled weight decay.
- AdamW with first moment ablated or recomputed proxy, to price the value of `m_t`.
- 8-bit Adam/optimizer-state quantization.
- Adafactor or CAME-style factorized second-moment baseline if matrix tensors dominate.
- GaLore/Q-GaLore projected optimizer-state baseline.
- MoFaSGD and MLorc-style low-rank first-moment reconstruction, at least as equation/comparator if not fully implemented.
- LDAdam/H-Fac if claiming projection-aware or factorized adaptive state.

## Joint Boundary

C4 and C5 should stay separate. C4 can say whether covariance directions are useful diagnostic proxies for curvature; C5 can say whether Adam first moment can be compressed while preserving AdamW behavior. Neither direction should revive Oja optimizer/control claims or imply that covariance eigenvectors are a sufficient optimizer state.

## Search Bounds

Browsed primary arXiv, PMLR, NeurIPS/OpenReview, ACL/PMLR-like pages where available. The scan is concise rather than exhaustive; it prioritized sources that directly bound C4 curvature-covariance claims and C5 optimizer-state/momentum compression claims. No code, GPU, or training was run.
