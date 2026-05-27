# C67 Post-C58 Source Scout

Manager: M2 Boole

Run ID prefix: `C67_post_c58_source_scout`

Access date for all external sources: 2026-05-01.

## Research Summary

This is a no-training source refresh after the C58 backlog and subsequent
optimizer/control stops. Scope was current primary optimizer sources only:
OpenReview, arXiv, conference pages, and official repositories where available.
The goal is not to restart Oja, AdamW mask, clipping, trust-ratio, SAM, or
curvature-proxy lines. The useful next backlog should be falsifiable on cached
small tasks or by artifact diagnostics before any GPU training.

The source slice is bounded, not exhaustive. It supports seven possible
directions, four of which are diagnostic-only at the first gate. All positive
results must be treated as local proxy evidence unless the next manager performs
equation checks against the named source or official implementation.

Skeptic review was not run because this artifact is a source-scout/backlog
refresh, not a full engineering-ready stage-1 plan. Any admitted manager cycle
should still run the normal skeptic path before claim-bearing training.

## Compact Warning And Continuity Note

- C23/C42 remain binding. Every admitted probe needs normalized aggregate rows,
  seed sidecars, proxy labels, fair LR/budget controls, final loss plus accuracy
  no-harm gates, early-AUC signs, and persistent/transient memory fields.
- Local implementations of MOGA, HomM, LoRA-Pre, and FZOO diagnostics are proxies
  until equation-level tests or official code checks exist. LoRA-Pre's public
  repo currently functions mainly as a paper/continuity page, not a complete
  implementation source.
- For M2 Boole: prefer diagnostic gates that can stop a direction before another
  optimizer training cycle. The strongest next admissions are row/column
  normalization diagnostics and zeroth-order estimator diagnostics.

## Prior Art Map

| Source | URL | Status | Mechanism | C67 use |
| --- | --- | --- | --- | --- |
| MOGA row/column normalization | https://arxiv.org/abs/2603.09952 | arXiv v1, 2026-03-10 | Mean-normalized matrix operator norms induce row/column-normalized optimizers and width-aware LR transfer. | Direction 1. |
| FZOO | https://openreview.net/forum?id=NMlF3YjS8E and https://github.com/DKmiyan/FZOO | ICLR 2026 poster; official repo | Batched one-sided ZO estimates, Rademacher perturbations, loss-std adaptive step sizing, normalized-SGD equivalence. | Direction 2. |
| LoRA-Pre | https://openreview.net/forum?id=9Q0dNBYeEY and https://github.com/mrflogs/LoRA-Pre | ICLR 2026 oral; repo says code release pending | EMA momentum as online linear regression, compressed with low-rank factors. | Direction 3. |
| HomM | https://openreview.net/forum?id=fHYzKTywr8 | ICLR 2026 submission | Homogeneous scaling plus momentum with semi-implicit discretization. | Direction 4. |
| Function-proxy optimizer selection | https://openreview.net/forum?id=D3KVFHuety | ICLR 2026 submission | Uses curvature-shift/proxy proximity to select among optimizers. | Direction 5. |
| DES-LOC | https://openreview.net/forum?id=6N2qFixxYZ | ICLR 2026 poster | Desynchronizes parameter, first-moment, and second-moment sync periods for local adaptive training. | Direction 6. |
| DNT | https://openreview.net/forum?id=62pn18XmAg | ICLR 2026 poster | Deep normalization concentrates gradients so momentum SGDW can match AdamW-like training. | Direction 7. |
| Fantastic Pretraining Optimizers | https://openreview.net/forum?id=2J51qUZ0iG | ICLR 2026 poster | Fair optimizer comparison warning: unequal tuning and intermediate checkpoints inflate speedup claims. | Methodology warning only. |

## Explicit Exclusions

| Excluded line | C67 handling |
| --- | --- |
| Oja/covariance | Excluded. COSMOS/SOAP/eigensubspace sources were not admitted. |
| v-only/no-first-moment repeats | Excluded. No direction removes first momentum as the core claim. |
| C-AdamW mask variants | Excluded. Cautious sources are controls only. |
| update clipping/AGC/spike reset | Excluded. AdaGC/VRAdam-style clipping or spike remedies are not directions. |
| AdamO-lite | Excluded. Radial/tangential AdamO variants are not admitted. |
| ADOPTW | Excluded. No delayed denominator/order variant. |
| MARS | Excluded. No previous-gradient correction direction. |
| LR2 WD | Excluded. Weight-decay schedule/scale variants are not directions. |
| Adam-mini blockwise-v | Excluded. Blockwise second-moment memory variants are not directions. |
| centered variance floor-dependent C60 | Excluded. No centered-variance or denominator-floor direction. |
| VRAdam proxy | Excluded. Velocity damping source retained only as negative prior-art context. |
| Sophia-G proxy | Excluded. No curvature-denominator proxy direction. |
| gradient/moment centralization | Excluded. Row/column normalization is admitted only as norm-geometry, not mean-centering. |
| Lookahead | Excluded. Slow-weight wrappers and EMA/SWA are controls only. |
| periodic SAM active C65 | Excluded. No sharpness-aware direction. |
| trust-ratio active C66 | Excluded. Trust-ratio rows may be historical controls only after C66 closes. |

## Ranked Directions

### 1. Row/Column Matrix-Normalized Optimizer Diagnostic

- **Sources:** MOGA arXiv `2603.09952`, https://arxiv.org/abs/2603.09952, accessed 2026-05-01. Supporting but not primary: withdrawn Conda and SRON OpenReview pages.
- **Exact mechanism:** Treat matrix parameters under mean-normalized operator-norm geometry. Normalize update geometry by row and/or column structure, with width-aware LR transfer rules, instead of per-coordinate AdamW variance, layerwise trust ratios, or gradient mean-centering.
- **Distinct from stopped/active branches:** Not Oja/covariance because no streaming eigenspace is tracked. Not gradient centralization because it normalizes norms, not means. Not trust-ratio because scaling is row/column matrix geometry rather than layerwise update-to-weight ratio. Not Adam-mini/blockwise-v because it is not a second-moment block memory scheme.
- **Required controls:** Tuned AdamW with fair LR grid, C-AdamW historical/control row if available, row-only, column-only, row+column, scalar normalized gradient, and same LR-transfer rule disabled. Do not use active C66 trust-ratio rows except as historical comparison after C66 closure.
- **Cheapest falsifiable gate:** No-training first gate: on cached model/batch artifacts or freshly sampled no-update minibatches, compute row/column gradient-norm coefficient of variation, width-transfer predicted LR multipliers, and update cosine against AdamW for at least two widths of the same toy MLP/CNN. Stop before training if row/column dispersion is low or predicted LR transfer is indistinguishable from scalar normalization. If diagnostic passes, allow CPU cached-task smoke only.
- **C23/C42 fields needed:** `method_identity`, `is_proxy=true`, `proxy_target=MOGA`, `normalization_axis`, `width`, `width_lr_rule`, normalized aggregate rows, seed sidecar if any training occurs, fair LR/budget IDs, final loss+accuracy no-harm, early-AUC signs, row/column norm percentiles, update cosine to AdamW, persistent bytes, transient workspace bytes.
- **Failure/stop criteria:** Stop if row/column-normalized updates are cosine `>0.98` with scalar normalized gradient or tuned AdamW on all cached cells, if required LR transfer is task-specific rather than width-specific, or if any CPU smoke shows `>3%` early-AUC harm without final no-harm.

### 2. FZOO-Style Zeroth-Order Estimator Quality Diagnostic

- **Sources:** FZOO OpenReview `NMlF3YjS8E`, https://openreview.net/forum?id=NMlF3YjS8E, and official repo https://github.com/DKmiyan/FZOO, accessed 2026-05-01.
- **Exact mechanism:** Estimate an update direction from batched one-sided finite differences using Rademacher perturbations, then adapt step size using the standard deviation of batch losses. The source frames this as Adam-scale zeroth-order fine-tuning and shows a normalized-SGD equivalence.
- **Distinct from stopped/active branches:** Not v-only/no-first-moment because it is forward-only ZO estimation, not an Adam state variant. Not clipping/spike reset because it does not bound backprop gradients. Not memory-efficient Adam proxy because the key falsifier is estimator SNR/cosine before any optimizer state claim.
- **Required controls:** Exact backprop gradient on the same cached batch, MeZO-style two-point or one-point estimator, random Rademacher direction, normalized SGD using true gradient, tuned AdamW only if later training occurs, equal forward-pass budget accounting.
- **Cheapest falsifiable gate:** Diagnostic-only: for small cached batches, compare FZOO estimates with exact gradients at `forward_n in {2,4,8,16}`. Continue only if `forward_n<=8` reaches median gradient cosine `>=0.25`, predicted one-step loss decrease is positive in at least `2/3` tasks, and loss-std step adaptation improves over fixed-step ZO. No training required.
- **C23/C42 fields needed:** `method_identity`, `is_proxy`, `proxy_target=FZOO`, `forward_n`, `epsilon`, `rademacher_seed`, exact-gradient cosine, sign agreement, predicted loss decrease, forward-pass multiplier, wall time, normalized aggregate diagnostic rows, seed sidecar by perturbation seed, persistent/transient memory fields.
- **Failure/stop criteria:** Stop if estimator cosine is near random, if useful estimates require `forward_n>16`, if exact normalized SGD explains all predicted progress, or if forward-pass wall time exceeds AdamW backward time without a clear memory-constrained use case.

### 3. LoRA-Pre Low-Rank EMA Compressibility Diagnostic

- **Sources:** LoRA-Pre OpenReview `9Q0dNBYeEY`, https://openreview.net/forum?id=9Q0dNBYeEY, and official repo https://github.com/mrflogs/LoRA-Pre, accessed 2026-05-01.
- **Exact mechanism:** Reinterpret Adam/Muon EMA momentum as an online linear-regression state and represent the momentum matrix with low-rank factors. The cheap question is whether local gradient streams have enough rank structure for this to be plausible before optimizer training.
- **Distinct from stopped/active branches:** Not Oja/covariance or GaLore because it does not track top covariance eigenspaces or periodically SVD gradients. Not Adam-mini blockwise-v because it compresses momentum/EMA structure, not blockwise variance. Distinct from older C5 momentum-compression only if the gate tests online-regression low-rank reconstruction against source-specific controls.
- **Required controls:** Full AdamW first-moment EMA, random fixed low-rank basis, periodic SVD low-rank reconstruction as a control only, diagonal/factored memory proxy, rank sweep, and exact same persistent-byte accounting.
- **Cheapest falsifiable gate:** Diagnostic-only: replay recorded or no-update gradient sequences through full EMA and rank-`r` LoRA-Pre-like reconstructions for matrix parameters. Continue only if rank `r<=min(m,n)/8` gives momentum cosine `>=0.90` and update-norm error `<=10%` on `2/3` task/model cells while beating random-basis and periodic-SVD controls under the same state budget.
- **C23/C42 fields needed:** `method_identity`, `is_proxy=true`, `proxy_target=LoRA-Pre`, `rank`, `matrix_shape`, full-EMA reference ID, reconstruction cosine, update-norm error, same-or-lower-byte dominance, persistent bytes, transient bytes, proxy-faithfulness label, normalized diagnostic rows, seed sidecar by batch-order/init seed if collected.
- **Failure/stop criteria:** Stop if useful rank exceeds `min(m,n)/4`, if random/fixed basis matches the result, if reconstruction is good only for tiny layers, or if official code/equation checks reveal the local proxy is not source-faithful.

### 4. Homogeneous Momentum Semi-Implicit Dynamics Probe

- **Sources:** HomM OpenReview `fHYzKTywr8`, https://openreview.net/forum?id=fHYzKTywr8, accessed 2026-05-01.
- **Exact mechanism:** Combine momentum with homogeneous scaling from a continuous-time dynamical-system derivation, then use a semi-implicit discretization intended to improve finite-time convergence behavior.
- **Distinct from stopped/active branches:** Not v-only/no-first-moment because it is a momentum dynamics rule rather than an Adam state deletion. Not update clipping because scaling is built into the homogeneous discretization, not a norm cap. Must prove it is not just normalized momentum under local hyperparameters.
- **Required controls:** SGD momentum, Nesterov, normalized momentum, AdamW with fair LR grid, Lion/sign as historical negative control only, homogeneous scaling disabled, semi-implicit step disabled.
- **Cheapest falsifiable gate:** No-training/math-plus-replay gate: run scalar quadratic, ill-conditioned quadratic, and C6-style nonstationary scalar objective replays. Continue to cached CPU training only if HomM has a wider stable LR interval than SGDM/Nesterov and its update sequence is not algebraically/cosine-equivalent to normalized momentum.
- **C23/C42 fields needed:** `method_identity`, `is_proxy`, `homogeneity_exponent`, `semi_implicit_enabled`, stable LR interval, divergence/nonfinite counts, update cosine to normalized momentum, normalized aggregate rows, seed sidecar if CPU training occurs, fair LR/budget controls, final loss+accuracy no-harm, early-AUC signs, state bytes.
- **Failure/stop criteria:** Stop if it degenerates to normalized momentum after LR rescaling, if scalar nonstationarity is worse than Nesterov, or if cached CPU smoke needs task-specific hyperparameter search larger than AdamW's fair budget.

### 5. Function-Proxy Optimizer Selection Diagnostic

- **Sources:** Optimizer Selection Based On Function-Proxy Proximity OpenReview `D3KVFHuety`, https://openreview.net/forum?id=D3KVFHuety, accessed 2026-05-01.
- **Exact mechanism:** Estimate whether an optimizer's local proxy model matches the current loss geometry, especially curvature-shift behavior, and use that score to select or reject optimizer families.
- **Distinct from stopped/active branches:** Not a new optimizer. It is an admission filter to avoid recycling stopped branches when local curvature/proxy evidence says the source mechanism is mismatched. It does not change AdamW moments, clipping, SAM, trust ratios, or covariance state.
- **Required controls:** Random selector, always-AdamW selector, historical C23/C42 labels from stopped/positive cycles, finite-difference or HVP curvature-shift estimate, and held-out task labels not used to tune the selector.
- **Cheapest falsifiable gate:** Diagnostic-only: compute proxy scores on existing normalized artifacts plus no-update minibatch gradients/HVPs where available. Continue only if the selector would have rejected at least two known stopped lines while preserving at least one historical promoted/control-positive line under a predeclared rule.
- **C23/C42 fields needed:** `source_artifact`, `method_identity`, `is_proxy`, proxy score, curvature-shift estimate, selector decision, historical outcome label, false-accept/false-reject flags, normalized diagnostic rows, no training metrics unless a later cycle trains.
- **Failure/stop criteria:** Stop if scores cannot separate historical stops from promoted controls, if HVP/finite-difference cost exceeds a small CPU diagnostic, or if the rule is tuned post hoc to the same artifacts it claims to classify.

### 6. DES-LOC Adaptive-State Desynchronization Replay

- **Sources:** DES-LOC OpenReview `6N2qFixxYZ`, https://openreview.net/forum?id=6N2qFixxYZ, accessed 2026-05-01.
- **Exact mechanism:** Assign independent synchronization periods to parameters and Adam-like moment states in local adaptive distributed training, with the source emphasizing that second-moment synchronization affects stable step sizes.
- **Distinct from stopped/active branches:** Not a single-GPU optimizer improvement and not momentum/mask/clipping. It is a distributed-control direction about state synchronization frequency. It should not consume GPU training unless the team starts distributed experiments.
- **Required controls:** DDP-equivalent sync-every-step replay, Local Adam uniform sync, parameter-only sync, first-moment-only sync, second-moment-only sync, and no-sync failure control.
- **Cheapest falsifiable gate:** Diagnostic-only: simulate multiple workers by splitting cached gradient streams and replaying Adam states with different sync periods. Continue only if infrequent second-moment sync keeps update cosine to DDP `>=0.95` while reducing simulated communication by at least `4x`; otherwise stop before any distributed work.
- **C23/C42 fields needed:** `worker_count_simulated`, `param_sync_period`, `m_sync_period`, `v_sync_period`, communication bytes, update cosine to DDP, v-state divergence, stable LR proxy, normalized diagnostic rows, proxy labels, no training metrics unless distributed training is later admitted.
- **Failure/stop criteria:** Stop if second-moment desync grows monotonically, if stable settings require near-DDP communication, if worker splits are not representative, or if no distributed resource plan exists.

### 7. Heavy-Tail Gradient Diagnostic For SGDW-Viable Architectures

- **Sources:** DNT OpenReview `62pn18XmAg`, https://openreview.net/forum?id=62pn18XmAg, accessed 2026-05-01.
- **Exact mechanism:** Treat AdamW dependence as partly caused by heavy-tailed transformer gradients; use deeper normalization to concentrate gradient distributions so momentum SGDW becomes viable.
- **Distinct from stopped/active branches:** Not an optimizer variant and not gradient centralization. It is a diagnostic/control direction: before adding another AdamW modification, measure whether the cached task even has the heavy-tail pathology that would make AdamW adaptivity necessary.
- **Required controls:** AdamW and momentum SGDW only as later training baselines, no-normalization architecture, existing normalization architecture, per-layer gradient-tail metrics, and architecture parameter-count controls.
- **Cheapest falsifiable gate:** Diagnostic-only: on no-update minibatches from any cached transformer-like model, compute per-layer gradient kurtosis, tail index proxy, norm concentration, and AdamW-vs-SGD update anisotropy. Continue only if heavy-tail metrics are high and normalization changes reduce tail metrics without changing parameter count materially.
- **C23/C42 fields needed:** `architecture_id`, `normalization_variant`, `method_identity`, `is_proxy`, per-layer tail metrics, update anisotropy, parameter count, normalized diagnostic rows, proxy labels, and if later training occurs, fair LR/budget controls, final loss+accuracy no-harm, early-AUC signs, memory fields.
- **Failure/stop criteria:** Stop if no cached transformer-like small task exists, if gradients are not heavy-tailed, if normalization diagnostics are confounded by parameter count/depth, or if the proposal becomes a broad architecture project rather than an optimizer-control falsifier.

## C23/C42 Field Checklist By Direction

| Direction | Required fields beyond standard metrics |
| --- | --- |
| Row/column normalization | `normalization_axis`, `width`, `width_lr_rule`, row/column norm p50/p95, update cosine to AdamW/scalar-normalized control, proxy label, persistent/transient bytes. |
| FZOO estimator | `forward_n`, `epsilon`, `rademacher_seed`, exact-gradient cosine, sign agreement, predicted loss decrease, forward-pass multiplier, wall time, perturbation seed sidecar. |
| LoRA-Pre compressibility | `rank`, `matrix_shape`, full-EMA reference, reconstruction cosine, update-norm error, same-or-lower-byte dominance, proxy-faithfulness label. |
| HomM | `homogeneity_exponent`, `semi_implicit_enabled`, stable LR interval, normalized-momentum cosine, divergence count, fair LR budget if trained. |
| Function-proxy selector | `source_artifact`, curvature-shift estimate, proxy score, selector decision, historical label, false-accept/false-reject flags. |
| DES-LOC replay | simulated worker count, parameter/m/v sync periods, communication bytes, DDP update cosine, v-state divergence, stable LR proxy. |
| Heavy-tail diagnostic | architecture ID, normalization variant, per-layer tail metrics, update anisotropy, parameter count, proxy label. |

All training-capable directions also need the standard C23/C42 set: normalized
aggregate rows, paired seed sidecar, stable `method_identity`, `is_proxy` and
`proxy_target`, fair LR/WD/schedule/budget controls, final loss and accuracy
AND gates, early-loss AUC signs, persistent and transient memory accounting,
nonfinite counts, wall time, and same-or-lower-byte dominance where memory is
part of the claim.

## Ranked Next Admission

1. **Admit row/column matrix-normalization diagnostic next.** It is the best
   fit for the portfolio: current source, distinct from the excluded branches,
   no-training first gate, and a plausible CPU smoke only after the diagnostic
   shows row/column structure that scalar controls do not explain.
2. **Admit FZOO estimator-quality diagnostic second.** It has an ICLR 2026
   source plus an official repo, can be falsified without training, and answers
   a different question from AdamW-state variants: whether forward-only update
   estimates are locally informative enough to justify any memory-constrained
   fine-tuning work.

LoRA-Pre is a close third but should wait for either official code detail or a
clear need for another memory-state direction, because the portfolio already
has many memory-efficient optimizer stops and proxy-faithfulness risk is high.

## Recommendation

Do not admit another AdamW-family tweak from the stopped list. The next cycle
should be a diagnostic admission, not a training admission:

- primary: C67 follow-up row/column normalization diagnostic;
- secondary: FZOO zeroth-order estimator diagnostic;
- keep LoRA-Pre as a no-training compressibility scout if memory-state work
  becomes strategically important again.

## Limitations And Open Source Risks

- This scan is bounded and may miss optimizer papers outside arXiv/OpenReview
  search results or papers without obvious optimizer keywords.
- Several sources are ICLR 2026 submissions or withdrawn submissions, not all
  peer-reviewed accepted work. C67 uses them only to define cheap falsifiers.
- FZOO's official code targets LLM fine-tuning; local cached-task diagnostics
  are proxy evidence only.
- LoRA-Pre's repository is currently not enough for faithful implementation.
- MOGA is arXiv-only in this scan; any implementation should be labelled proxy
  until equations are tested.
- DES-LOC is distributed-training work and has low immediate value on the
  current single-GPU setup.
- DNT is an architecture/control diagnostic, not a pure optimizer method.

## Changed Files

- `/workspace/research/cycle-post-c58-source-scout/source_index.md`
- `/workspace/reports/C67_post_c58_source_scout.md`

