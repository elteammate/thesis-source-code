# C67 Post-C58 Source Scout Source Index

Run ID prefix: `C67_post_c58_source_scout`

Access date for all sources: 2026-05-01.

This is a bounded current-source refresh for M2 Boole after C58 and later
stops. It is not an exhaustive optimizer survey and it makes no benchmark
claims. Sources were restricted to primary paper pages, arXiv/OpenReview pages,
and official repositories/docs where found.

## Included Direction Sources

| Source | URL | Status checked | Mechanism used in C67 |
| --- | --- | --- | --- |
| FZOO: Fast Zeroth-Order Optimizer for Fine-Tuning Large Language Models towards Adam-Scale Speed | https://openreview.net/forum?id=NMlF3YjS8E | ICLR 2026 poster; last modified 2026-04-11 | Batched one-sided zeroth-order estimates with Rademacher perturbations and loss-std adaptive step sizing; diagnostic gate on estimator quality. |
| FZOO official repository | https://github.com/DKmiyan/FZOO | Public MIT repo with scripts; no local execution | Implementation source for method identity; local small-task probes must still be labelled proxy unless equation-checked. |
| Taming Momentum: Rethinking Optimizer States Through Low-Rank Approximation | https://openreview.net/forum?id=9Q0dNBYeEY | ICLR 2026 oral; last modified 2026-04-11 | LoRA-Pre reframes EMA momentum as online linear regression and compresses momentum state with low-rank factors. |
| LoRA-Pre official repository | https://github.com/mrflogs/LoRA-Pre | Public repo; README says code release is being prepared | Source continuity only; any local LoRA-Pre implementation is a proxy until official code/equations are checked. |
| On the Width Scaling of Neural Optimizers Under Matrix Operator Norms I: Row/Column Normalization and Hyperparameter Transfer | https://arxiv.org/abs/2603.09952 | arXiv v1, 2026-03-10 | MOGA row/column-wise normalization and width-aware LR transfer under mean-normalized matrix operator norms. |
| HomM: Homogeneous Momentum Optimizer with Finite-Time Convergence | https://openreview.net/forum?id=fHYzKTywr8 | ICLR 2026 submission, modified 2026-02-11 | Homogeneous scaling plus momentum with semi-implicit discretization. |
| Optimizer Selection Based On Function-Proxy Proximity | https://openreview.net/forum?id=D3KVFHuety | ICLR 2026 submission, modified 2026-02-11 | Diagnostic/meta-selection using curvature-shift and optimizer proxy proximity rather than a new optimizer. |
| DES-LOC: Desynced Low Communication Adaptive Optimizers for Foundation Models | https://openreview.net/forum?id=6N2qFixxYZ | ICLR 2026 poster; last modified 2026-04-11 | Decoupled synchronization periods for parameters and adaptive states in local adaptive optimizers. |
| DNT: a Deeply Normalized Transformer that can be trained by Momentum SGD | https://openreview.net/forum?id=62pn18XmAg | ICLR 2026 poster; last modified 2026-04-11 | Architecture/gradient-tail control source: normalization makes momentum SGDW viable by concentrating gradients. |

## Considered But Not Admitted

| Source | URL | Reason not admitted as C67 direction |
| --- | --- | --- |
| Fantastic Pretraining Optimizers and Where to Find Them | https://openreview.net/forum?id=2J51qUZ0iG | Used as methodology warning: fair tuning, final-budget evaluation, and scale-aware claims. Not a new direction. |
| DP-AdamW: Investigating Decoupled Weight Decay and Bias Correction in Private Deep Learning | https://arxiv.org/abs/2511.07843 | DP-specific clipped/noised-gradient setting is outside current cached-task objective; retain only as future DP/noise source. |
| AdaMuon | https://openreview.net/forum?id=OpxVAHFmkL | Excluded because Muon/orthogonalized momentum is already a stopped/control-adjacent branch unless future source gives a narrower non-Muon falsifier. |
| NorMuon | https://openreview.net/forum?id=7TeJXgr7L6 | Excluded as Muon-family normalization, too close to stopped Muon and active trust-ratio/normalization controls. |
| COSMOS | https://openreview.net/forum?id=j2QTOOtM8R | Excluded as hybrid Muon/SOAP/eigensubspace preconditioning, too close to covariance/Oja/SOAP/Muon branches for this scout. |
| Conda: Column-Normalized Adam | https://openreview.net/forum?id=cDa6TmaImD | Withdrawn ICLR 2026 submission; retained only as supporting context for row/column normalization, not as an admitted method. |
| SRON: State-free LLM Training via Row-wise Gradient Normalization | https://openreview.net/forum?id=BtQLBWr6zI | Withdrawn ICLR 2026 submission; retained only as supporting context for row-wise normalization diagnostics. |
| VRAdam | https://openreview.net/forum?id=6BhduwrCp3 | Explicitly excluded by user as stopped proxy/line. |
| Cautious Optimizers | https://openreview.net/forum?id=zBPZeRjfgu | Explicitly excluded by user through C-AdamW mask variants. |

## Negative Searches And Bounds

- Searched current optimizer terms around ICLR 2026/OpenReview/arXiv:
  `AdamW optimizer ICLR 2026`, `zeroth-order optimizer Adam-scale`,
  `row column normalized optimizer`, `low-rank momentum optimizer`,
  `distributed adaptive optimizer`, and `homogeneous momentum optimizer`.
- Did not perform citation-tree expansion, full PDF extraction for every paper,
  or implementation-level equation audits.
- Did not inspect or modify other agents' artifacts, except reading published
  reports needed for methodology continuity.
- No GPU, training, or git commands were used.

