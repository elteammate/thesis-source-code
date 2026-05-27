# C1 Source Boundary For C7/C8

Manager: team-lead continuation for C1/Ampere  
Date: 2026-05-01  
Scope: primary-source boundary memo for C7 loss-validated update selection and C8 mean-covariance mismatch routing; no GPU, no training, no git

## Decision Summary

- **C7 is admissible as a loss-validated local update selector, not as an Oja/covariance proxy.** A held-out microbatch shadow step can rank candidate updates at the current parameter point, but this sits in crowded line-search, trust-region, hypergradient, Lookahead, learned-optimizer, and optimizer-selection territory. Its value is practical candidate triage under fixed extra-forward/backward budget, not method novelty.
- **C8 is admissible as a diagnostic/routing feature, not a covariance update rule.** Disagreement between covariance-top directions and the mean or EMA gradient can warn that a low-rank/noise direction is not the descent signal. It should route to conservative baselines or logging, not claim to repair Oja tracking.
- **Minimum positive claim:** "On these tasks, this selector/router chose among known candidate updates in a way that improved held-out loss/recovery/stability versus fixed candidate and simple routing baselines at matched compute." Do not claim new line search, trust region, learned optimizer, gradient-conflict method, or optimizer family.

## Source List

| Source | Primary link | Boundary relevance |
| --- | --- | --- |
| Probabilistic Line Searches, Mahsereci and Hennig 2015 | arXiv `1502.02846`, https://arxiv.org/abs/1502.02846; NeurIPS, https://papers.nips.cc/paper/5753-probabilistic-line-searches-for-stochastic-optimization | Stochastic loss/gradient evaluations for step acceptance; C7 must not present microbatch validation as new line-search logic. |
| Painless Stochastic Gradient / SLS, Vaswani et al. 2019 | arXiv `1905.09997`, https://arxiv.org/abs/1905.09997 | Armijo-style stochastic line search for neural nets; direct comparator if C7 mostly chooses step size or accepts/rejects an update. |
| L4, Rolinek and Martius 2018 | arXiv `1802.05074`, https://arxiv.org/abs/1802.05074; NeurIPS PDF, https://papers.neurips.cc/paper/7879-l4-practical-loss-based-stepsize-adaptation-for-deep-learning.pdf | Loss-based step-size adaptation layered on Adam/Momentum; crowds C7 loss-validated scalar selection. |
| Trust Region Policy Optimization, Schulman et al. 2015 | arXiv `1502.05477`, https://arxiv.org/abs/1502.05477; PMLR, https://proceedings.mlr.press/v37/schulman15.html | Trust-region update acceptance/improvement framing; C7 should not claim trust-region guarantees from one microbatch. |
| K-FAC, Martens and Grosse 2015 | arXiv `1503.05671`, https://arxiv.org/abs/1503.05671; PMLR PDF, https://proceedings.mlr.press/v37/martens15.pdf | Curvature/natural-gradient candidate baseline if C7 includes diagonal/curvature-like updates. |
| Online Hypergradient Descent, Baydin et al. 2017/2018 | arXiv `1703.04782`, https://arxiv.org/abs/1703.04782; OpenReview, https://openreview.net/forum?id=BkrsAzWAb | Online adaptation of optimizer hyperparameters; comparator if C7 learns weights over candidates or step scales. |
| Gradient Descent: The Ultimate Optimizer, Chandra et al. 2019 | arXiv `1909.13371`, https://arxiv.org/abs/1909.13371 | Hypergradient optimization of optimizer parameters; boundary for differentiable candidate-weight tuning. |
| Lookahead, Zhang et al. 2019 | arXiv `1907.08610`, https://arxiv.org/abs/1907.08610; OpenReview, https://openreview.net/forum?id=BklyySSlIS | Uses lookahead/fast-weight trajectories with a base optimizer; comparator if C7 performs shadow candidate steps. |
| SAM, Foret et al. 2020/2021 | arXiv `2010.01412`, https://arxiv.org/abs/2010.01412 | Extra loss/gradient evaluation around a candidate point to improve generalization; compare if C7's validation step is sold as generalization-aware. |
| Learning to Learn by Gradient Descent, Andrychowicz et al. 2016 | arXiv `1606.04474`, https://arxiv.org/abs/1606.04474; NeurIPS, https://papers.nips.cc/paper/6461-learning-to-learn-by-gradient-descent-by-gradient-descent | Learned optimizers output updates from gradients/history; C7 must frame hand-built candidate selection as a simple non-learned selector unless it meta-trains. |
| Learned Optimizers that Scale and Generalize, Wichrowska et al. 2017 | arXiv `1703.04813`, https://arxiv.org/abs/1703.04813; PMLR, https://proceedings.mlr.press/v70/wichrowska17a.html | Learned optimizers with scaling/generalization mechanisms; boundary for learned selector claims. |
| VeLO, Metz et al. 2022 | arXiv `2211.09760`, https://arxiv.org/abs/2211.09760 | Large-scale learned optimizer benchmark/source; comparator for broad learned-optimizer framing. |
| Narrowing the Focus, Kristiansen et al. 2024/2025 | arXiv `2408.09310`, https://arxiv.org/abs/2408.09310; OpenReview, https://openreview.net/forum?id=DKZjYuB6gc | Learns layer-specific linear combinations of base optimizer update directions; direct boundary for C7/C8 layerwise candidate routing. |
| Crowded Valley optimizer benchmark, Schmidt et al. 2021 | arXiv `2007.01547`, https://arxiv.org/abs/2007.01547; PMLR, https://proceedings.mlr.press/v139/schmidt21a.html | Shows optimizer performance varies by task and multiple defaults can rival tuning; supports C7 only as empirical selection, not universal optimizer. |
| Holdout/model-selection overfitting, Cawley and Talbot 2010 | JMLR, https://jmlr.csail.mit.edu/papers/v11/cawley10a.html | Reusing a finite validation criterion for model/optimizer choice can overfit; C7 microbatch selection must audit holdout reuse. |
| Adaptive holdout reuse, Dwork et al. 2015 | arXiv `1506.02629`, https://arxiv.org/abs/1506.02629 | Adaptive queries to a holdout can overfit; source for rotating/limiting C7 microbatch validation queries. |
| Adam, Kingma and Ba 2014 | arXiv `1412.6980`, https://arxiv.org/abs/1412.6980 | Mandatory fixed candidate/control. |
| AdaGrad, Duchi et al. 2011 | JMLR, https://jmlr.org/papers/v12/duchi11a.html | Diagonal adaptive baseline for C7's "diagonal" candidate. |
| GaLore, Zhao et al. 2024 | arXiv `2403.03507`, https://arxiv.org/abs/2403.03507; PMLR, https://proceedings.mlr.press/v235/zhao24s.html | Low-rank projected update/state candidate; C7 selection over low-rank candidates must compare to GaLore-style projection. |
| Intrinsic Dimension / random subspace training, Li et al. 2018 | arXiv `1804.08838`, https://arxiv.org/abs/1804.08838; OpenReview, https://openreview.net/forum?id=ryup8-WCW | Random-subspace training baseline; prevents novelty claims around random subspace candidates. |
| signSGD, Bernstein et al. 2018 | arXiv `1810.05291`, https://arxiv.org/abs/1810.05291; OpenReview, https://openreview.net/forum?id=BJxhijAcY7 | Sign update candidate/comparator. |
| Lion, Chen et al. 2023 | arXiv `2302.06675`, https://arxiv.org/abs/2302.06675; OpenReview, https://openreview.net/forum?id=ne6zeqLFCZ | Sign-momentum candidate/comparator. |
| Muon / Scalable Muon, Liu et al. 2025 | arXiv `2502.16982`, https://arxiv.org/abs/2502.16982 | Orthogonalized momentum candidate if cheap enough; do not rebrand Muon-like update selection. |
| SWATS, Keskar and Socher 2017 | arXiv `1712.07628`, https://arxiv.org/abs/1712.07628 | Switches from Adam to SGD using a projection-based trigger; direct C8 routing/switching baseline. |
| Deconstructing Optimizers for LMs, Zhao et al. 2024 | arXiv `2407.07972`, https://arxiv.org/abs/2407.07972 | Studies optimizer components and layerwise Adam-like behavior; boundary for layerwise routing claims. |
| PCGrad, Yu et al. 2020 | arXiv `2001.06782`, https://arxiv.org/abs/2001.06782 | Gradient conflict via cosine disagreement; C8 must distinguish mean/covariance mismatch from task-gradient surgery. |
| GradDrop, Chen et al. 2020 | arXiv `2010.06808`, https://arxiv.org/abs/2010.06808; NeurIPS PDF, https://proceedings.neurips.cc/paper/2020/file/16002f7a455a94aa4e91cc34ebdb9f2d-Paper.pdf | Gradient-sign consistency/masking under multiple losses; comparator if C8 routes by sign/agreement. |
| CAGrad, Liu et al. 2021 | arXiv `2110.14048`, https://arxiv.org/abs/2110.14048; OpenReview, https://openreview.net/forum?id=_61Qh8tULj_ | Conflict-averse gradient update with guarantees in multi-task settings; boundary for routing from disagreement. |
| Gradient Vaccine, Wang et al. 2020 | arXiv `2010.05874`, https://arxiv.org/abs/2010.05874 | Uses gradient similarity along training trajectory as an optimization signal; C8 must avoid broad novelty claims about gradient similarity diagnostics. |
| Gradient noise scale, McCandlish et al. 2018 | arXiv `1812.06162`, https://arxiv.org/abs/1812.06162 | Mean/noise ratio diagnostic; mandatory C8 comparator for "covariance versus mean" warning value. |
| Gradient diversity, Yin et al. 2018 | arXiv `1706.05699`, https://arxiv.org/abs/1706.05699; PMLR PDF, https://proceedings.mlr.press/v84/yin18a/yin18a.pdf | Diversity/alignment of per-sample gradients; comparator for mean-covariance mismatch summaries. |
| SGD-noise alignment, Wu et al. 2022 | arXiv `2207.02628`, https://arxiv.org/abs/2207.02628; OpenReview, https://openreview.net/forum?id=rUc8peDIM45 | Studies covariance/noise alignment with curvature; C8 should measure mismatch instead of assuming covariance-top directions are useful updates. |
| Gradient Descent Happens in a Tiny Subspace, Gur-Ari et al. 2018 | arXiv `1812.04754`, https://arxiv.org/abs/1812.04754 | Mean gradient/top-subspace alignment phenomenon is known; C8 cannot claim discovery of alignment/misalignment. |
| Cautious Optimizers, 2024/2026 | arXiv `2411.16085`, https://arxiv.org/abs/2411.16085; OpenReview, https://openreview.net/forum?id=zBPZeRjfgu | Momentum-gradient disagreement masking; direct threat if C8 gates updates by mean/EMA agreement. |

## C7: Loss-Validated Update Selection

### Safe framing

- "C7 ranks a small menu of known candidate updates by held-out microbatch shadow-step loss at the current parameters."
- "It is an empirical local selector over Adam, diagonal/adaptive, low-rank projection, random subspace, sign/normalized, and optionally Muon-like candidates."
- "It may be useful if validation-selected updates reduce loss or instability at matched extra compute versus fixed candidates and simple stochastic line-search baselines."
- "The held-out microbatch is a noisy validation oracle. Rotate or resample it, log query count, and keep a final untouched evaluation split."

### Unsafe framing

- "New line search," "trust region," or "monotonic improvement" from a single held-out microbatch loss.
- "General optimizer selection" unless compared to learned optimizer and optimizer-benchmark baselines over multiple task families.
- "Generalization-aware update" unless compared to SAM/ESAM-like extra-evaluation methods and audited on a true holdout.
- "Oja/covariance threshold replacement." C7 should not infer that covariance-top, SVD, random, or sign candidates are good unless the shadow loss selects them under matched conditions.
- "Selector learned a policy" if the rule is hand-coded ranking without meta-training or held-out-policy validation.

### Minimum comparators before any positive C7 claim

- Fixed candidate baselines: AdamW, SGD/momentum, diagonal AdaGrad/RMSProp/Adam-style update, full gradient/normalized gradient, signSGD/Lion, low-rank SVD/GaLore-style projection, random subspace, and Muon-like update only if cheap and applicable to 2D parameters.
- Selection baselines: uniform random candidate, always-best-on-training-microbatch, previous-step winner, exponential-weights/bandit over candidates, stochastic Armijo/SLS, L4, hypergradient LR adaptation, Lookahead with AdamW/SGD, and SAM if extra gradient/loss evaluation budget is comparable.
- Validation controls: fresh microbatch versus reused microbatch, train-batch loss versus held-out microbatch loss, microbatch size sweep, number-of-candidates sweep, and final untouched evaluation split.
- Metrics: selected candidate frequency, shadow-loss margin, true next-batch loss, train/eval loss, task metric, update cosine/norm, rejection/flip rate, extra forward/backward cost, wall time, and at least 3 seeds before any positive direction claim.
- Decision rule: promote only if C7 beats the strongest fixed candidate and the strongest cheap selection baseline at matched compute, and if the selected-update advantage survives fresh held-out batches rather than only the reused selector batch.

## C8: Mean-Covariance Mismatch Routing

### Safe framing

- "C8 logs disagreement between covariance-top directions and mean/EMA gradient direction as a warning feature."
- "Routing actions should be conservative: prefer Adam/diagonal/full-gradient update, skip low-rank projection, request C7 validation, or increase logging when mismatch is high."
- "The contribution can be a task-specific diagnostic that predicts when covariance/subspace candidates underperform fixed baselines."
- "C8 is allowed to route among existing update choices; it is not allowed to update or maintain the covariance estimator as an optimizer state claim."

### Unsafe framing

- "Gradient conflict method" or "gradient surgery" novelty without comparing PCGrad, GradDrop, CAGrad, and Gradient Vaccine.
- "Noise diagnostic" novelty without comparing gradient noise scale, gradient diversity, and per-sample gradient cosine/SNR baselines.
- "Covariance-top directions should be ignored/used globally" without layerwise, phasewise, and optimizer-specific validation.
- "Layerwise optimizer selection is new" without SWATS, Deconstructing Optimizers for LMs, and learned layer-specific optimizer-combination comparisons.
- "Oja routing" if the feature is used to revive Oja projector maintenance, rank allocation, refresh scheduling, or covariance-update claims.

### Minimum comparators before any positive C8 claim

- Diagnostic baselines: mean-gradient norm, EMA-gradient norm, mean/EMA cosine, covariance top-eigenvalue ratio, projected mean energy, residual energy outside top subspace, gradient noise scale, gradient diversity, per-sample gradient cosine distribution, and random-subspace alignment.
- Routing baselines: no routing, random routing at matched frequency, threshold on gradient norm/SNR only, SWATS-style Adam-to-SGD trigger, Cautious-style momentum-gradient agreement mask, and C7 loss-validated routing when feasible.
- Update baselines under routed decisions: AdamW, SGD/momentum, diagonal adaptive, GaLore/SVD projection, sign/Lion, normalized gradient, random subspace, and Muon-like update where applicable.
- Conflict baselines for multi-loss or per-example variants: PCGrad, GradDrop, CAGrad, and Gradient Vaccine-style gradient similarity if the task structure supplies distinct losses/tasks/examples.
- Metrics: mismatch score calibration, false-positive route rate, false-negative rate before low-rank/projection failures, downstream loss after routed step, layerwise route distribution, phase/warmup sensitivity, added overhead, and at least 3 seeds across stationary and shifted phases.
- Decision rule: promote only if mismatch predicts low-rank/projection underperformance better than simple norm/SNR/alignment baselines and routing improves loss/stability at matched compute.

## Search Bounds

Searched primary arXiv, PMLR, JMLR, NeurIPS/OpenReview, and existing C1 artifacts. This is a bounded boundary scan, not an exhaustive optimizer-selection or gradient-conflict survey. I did not inspect every PDF equation in full, did not run code/training, and did not validate current implementation quality. The highest unresolved risks are C7 microbatch overfitting under repeated adaptive queries and C8 degenerating into previously failed Oja/subspace-control framing.
