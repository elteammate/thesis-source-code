# C52 Post-AGC Optimizer Source Scout

## 1. Source/Proxy Warning And Continuity

This is a no-training, source-bounded scout for M2 Boole after C50/C51. It is not a benchmark, not an implementation plan ready for claims, and not a completeness claim over 2024-2026 optimizer literature. The useful output is a ranked set of cheap falsifiable probes, each scoped to local cached-task feedback only.

Continuity constraints are binding: do not reopen stopped Oja, v-only/no-first-moment AdamW, Lion/sign-only, Muon, CWD, GAF, Orthogonal-AdamW, RMS/global update clipping, or AGC-style unitwise clipping branches. C50 is already testing AdamO-lite, so C52 should not admit another radial/tangential AdamO cycle. C23/C42 methodology requirements remain mandatory: normalized aggregate rows, paired seed sidecars, proxy labels, fair AdamW/C-AdamW tuning, final loss+accuracy no-harm, early-AUC seed signs, and persistent/transient memory fields.

No skeptic-reviewed full plan is included. These are scout-level fast-lane candidates; any larger or claim-bearing cycle should be reviewed before engineering.

## 2. Source Evidence Table

Access date for online sources: 2026-05-01.

| Source | URL | What it can support | What it cannot support here |
| --- | --- | --- | --- |
| ADOPT, NeurIPS 2024 / arXiv | https://arxiv.org/abs/2411.02853 | Modified Adam that removes the current gradient from the second-moment estimate and changes momentum/normalization order; claims broad experiments and optimal-rate theory. | Does not prove cached MNIST/Fashion early-AUC gains or superiority over tuned AdamW/C-AdamW. |
| ADOPT official code | https://github.com/iShohei220/adopt | Drop-in PyTorch implementation; README notes clipped ADOPT was added for early-stage stability and recommends `decouple=True` for AdamW replacement. | Code availability does not validate local performance; clipping can confound the ADOPT mechanism. |
| MARS paper / OpenReview | https://arxiv.org/abs/2411.10438 ; https://openreview.net/forum?id=NrcKQ3ASLZ | Variance-reduced optimizer framework with MARS-AdamW/Lion/Shampoo instances and GPT-2 claims. | Does not justify MARS-Lion/MARS-Shampoo in this portfolio; Lion/Muon/Shampoo-like cost branches are not C52 targets. |
| MARS official code | https://github.com/AGI-Arena/MARS | Source-backed scaled gradient-correction form and MARS-AdamW implementation boundary. | A cheap approximation may be non-faithful if it avoids the intended gradient-correction semantics. |
| SPAM, ICLR 2025 | https://arxiv.org/abs/2501.06842 ; https://openreview.net/forum?id=L9eBxTCpQG | Spike-aware Adam with momentum reset and spike-aware gradient clipping; source supports gradient-spike/stability mechanisms. | LLM spike claims do not transfer to clean cached vision tasks; AGC failure means clipping proxies need stricter controls. |
| SPAM code | https://github.com/TianjinYellow/SPAM-Optimizer | Pre-release implementation reference. | Small repository/code maturity risk; no local source audit was done. |
| GradientStabilizer / Stable-SPAM lineage | https://arxiv.org/abs/2502.17055 ; https://openreview.net/forum?id=BuJ2C6iZRG | Direction-preserving norm stabilization and historical Stable-SPAM controls: adaptive spike thresholds, matrix norm statistics, momentum reset. | Source naming/version is unstable: arXiv v3 is `GradientStabilizer`, while Stable-SPAM OpenReview was withdrawn. Treat as proxy unless implementation is pinned. |
| StableSPAM code | https://github.com/TianjinYellow/StableSPAM | Pre-release code and README equations/usage for StableSPAM-style optimizer. | README still lists release TODOs; not enough for a faithful reproduction claim. |
| Correction of Decoupled Weight Decay | https://arxiv.org/abs/2512.08217 ; https://openreview.net/forum?id=XHXe1pGwzA | Recent LR-squared decoupled weight-decay/norm-control hypothesis for AdamW and Scion-like optimizers. | ICLR 2026 submission, not a settled result; not the same as sign-selective CWD and not a broad optimizer replacement. |
| APOLLO | https://arxiv.org/abs/2412.05270 ; https://github.com/zhuhanqing/APOLLO | Recent memory-efficient random-projection/structured scaling boundary. | Not proposed because it overlaps stopped memory-efficient and low-rank proxy lanes unless a separate memory cycle is explicitly reopened. |
| Adam-mini | https://arxiv.org/abs/2406.16793 ; https://openreview.net/forum?id=TOnkMNfx9d ; https://github.com/zyushun/Adam-mini | Recent blockwise learning-rate/state-reduction boundary with official code. | Not proposed for C52 because memory-efficient Adam variants already have negative local gates and need a separate faithful baseline campaign. |
| AdamHD / Huber decay | https://arxiv.org/abs/2511.14721 | Possible smooth bounded-decay variant for norm/outlier control. | Lower source confidence and less direct than LR-squared WD; not ranked for next cycles. |
| REG | https://arxiv.org/abs/2510.03691 | Recent RACS/Muon-adjacent matrix update regularization source. | Excluded by the no-Muon-repeat constraint. |

## 3. Explicit Exclusions

- **Oja / covariance / low-rank learned subspace:** stopped across C2/C3/C29 and crowded by newer low-rank optimizer sources; not reopened.
- **v-only / no-first-moment / one-state AdamW:** stopped in C12/C15/C16/C18b; ADOPT is allowed only because it changes update ordering, not because it removes momentum.
- **Lion/sign-only:** stopped in C19 and excluded; MARS-Lion is not a proposed C52 variant.
- **Muon / matrix orthogonalization / RACS / REG:** stopped in C9/C34 and explicitly excluded; REG is source-boundary only.
- **CWD sign-selective decay:** stopped in C41; LR-squared WD is distinct but must be labeled a norm-control sidecar, not CWD revival.
- **GAF:** stopped in C49 with worse early-AUC, clean regression, 8x backward compute, and random-filter dominance.
- **Orthogonal-AdamW:** stopped in C46 with correlated-order non-pass, shuffled-IID regressions, final harms, and extra previous-gradient state.
- **AGC-style unitwise clipping / RMS update clipping / global clipping:** C45/C51 archived these as unsupported or proxy-only; spike/norm-stat proposals must beat them as controls, not repeat them.
- **Schedule-free / DoG / D-Adaptation:** C26 already covered local proxies; not proposed unless used as a historical baseline note.
- **AdamO/radial-tangential:** C50 is active; do not duplicate it.

## 4. Cheap Falsifiable Probe Proposals

### Probe A: ADOPTW Early-Stability Control

- **Hypothesis:** ADOPTW's delayed second-moment normalization and normalize-before-momentum order improves early-loss AUC or high-LR stability versus tuned AdamW without relying on C-AdamW-style update masking.
- **Expected budget:** cached `sklearn_digits`, MNIST, Fashion-MNIST; tiny MLP/CNN continuity; 3 seeds first, 5 seeds only if at least 2/3 cells are positive; CPU or <=1 GPU, target under 45 minutes.
- **Baselines/controls:** tuned AdamW with matched LR/WD/schedule/beta2 budget, exact C-AdamW, ADOPTW with default clipping, ADOPTW with clipping disabled or matched AdamW clipping if stable, AMSGrad/RAdam-style delayed-v guard only if already available cheaply.
- **Novelty/equivalence risks:** ADOPT gains may be clipping gains, beta2-grid gains, or delayed-denominator gains rather than a new useful optimizer identity. Official code recommends clipped ADOPT for stability, so clip controls are mandatory.
- **C23/C42 sidecar needs:** `method_identity=adoptw_clipped` / `adoptw_unclipped`, `is_proxy=false` only if official implementation or equation tests are used, `clip_lambda`, beta2, denominator lag mode, normalized aggregate rows, seed signs, nonfinite counts, wall time, persistent/transient bytes.
- **Stop criteria:** stop if ADOPTW fails to beat tuned AdamW by >=3% early-AUC on at least 2/3 tasks with final loss within 1% and accuracy within 0.5 pp, or if every positive cell disappears under matched clipping/beta2 controls.

### Probe B: GradientStabilizer / SPAM Spike-Norm Control

- **Hypothesis:** After AGC failed as a unitwise clipping proxy, a direction-preserving gradient-norm stabilizer plus explicit momentum reset may still help in rare-spike regimes by preventing optimizer-state contamination rather than merely shrinking unitwise gradients.
- **Expected budget:** two-condition fast lane: clean IID and injected spike/noise stress on `sklearn_digits` plus one MNIST/Fashion cell if smoke passes; 3 seeds; CPU or <=1 GPU; target under 45 minutes.
- **Baselines/controls:** tuned AdamW, exact C-AdamW, AGC-style AdamW from C51, global gradient clipping, random reset with the same reset count, norm-stat transform without reset, reset without norm-stat transform.
- **Novelty/equivalence risks:** Stable-SPAM source has version/name instability and is LLM/4-bit motivated. A local spike-injection task is only a mechanism proxy. If it wins only against an artificial spike not observed in normal cached traces, it should not become a general optimizer candidate.
- **C23/C42 sidecar needs:** spike detector thresholds, observed spike counts, reset count, norm-stat window/EMA, stabilized magnitude, proxy labels (`gradientstabilizer_local_proxy` or pinned official implementation), clean/stress condition labels, seed signs, transient buffers, nonfinite counts.
- **Stop criteria:** continue only if the same method identity beats AdamW, C-AdamW, AGC, and random-reset controls by >=3% early-AUC in spike stress with final no-harm and has <=1% clean-IID early-AUC regression. Stop if it only matches global/AGC clipping or if clean IID degrades.

### Probe C: MARS-AdamW Variance-Reduced Momentum Correction

- **Hypothesis:** MARS-AdamW's scaled gradient-correction term reduces stochastic update variance enough to improve early-AUC on small cached tasks without requiring C-AdamW masking or extra matrix preconditioning.
- **Expected budget:** source-faithfulness first: implement/port only MARS-AdamW, not MARS-Lion/Shampoo; one task smoke, then 3 seeds on the three cached tasks; <=1 GPU, target under one hour if no extra backward is required.
- **Baselines/controls:** tuned AdamW, exact C-AdamW, MARS with `gamma=0` or equivalent AdamW-reduction control, matched clipping control, previous-gradient-buffer ablation, optional C30 two-EMA historical comparison as context only.
- **Novelty/equivalence risks:** MARS is close to older gradient-difference/variance-reduction ideas and may require careful same-sample correction for faithfulness. A previous-batch approximation should be labeled `mars_adamw_proxy`, not as MARS.
- **C23/C42 sidecar needs:** gamma schedule, correction norm, correction cosine to gradient, extra backward count if any, previous-gradient state bytes, clip rule, official/proxy flag, seed signs, wall time, nonfinite counts.
- **Stop criteria:** stop if gains are not >=3% early-AUC on at least 2/3 tasks, if gamma=0 or matched clipping explains the result, if wall time exceeds 2x AdamW without >5% early-AUC gain, or if implementation faithfulness remains unresolved.

### Probe D: LR-Squared Decoupled Weight-Decay Norm Control

- **Hypothesis:** Some C39/C50-style schedule sensitivity may be norm-control rather than optimizer-geometry: decoupled weight decay scaled with `lr^2` should stabilize parameter/gradient norms across schedules with no extra state.
- **Expected budget:** smallest sidecar; reuse C39-like AdamW/C-AdamW grid on MNIST/Fashion and optional digits; 3 seeds; CPU/GPU under 30 minutes.
- **Baselines/controls:** tuned AdamW with standard decoupled WD, AdamW with `wd=0`, AdamW with LR-squared WD, exact C-AdamW with standard WD, optional C-AdamW with LR-squared WD; do not include stopped sign-selective CWD except as historical note.
- **Novelty/equivalence risks:** source is an ICLR 2026 submission; effect may reduce to selecting a lower effective WD or `wd=0`. It is a norm-control sidecar, not an optimizer replacement.
- **C23/C42 sidecar needs:** effective per-step decay, LR schedule, cumulative shrink factor, parameter/gradient norm trajectories, stable method identity, seed signs, persistent/transient bytes, no-proxy or submission-source label.
- **Stop criteria:** stop if selected configs collapse to `wd=0`, if no >=1.5% early-AUC or final no-harm advantage appears over standard WD on at least 2/3 cells, or if norm stabilization does not correlate with metric improvement.

## 5. Ranked Next Cycles

1. **Admit ADOPTW early-stability control first.** It is the cleanest cheap drop-in, has an official implementation, is not a stopped branch, and directly tests optimizer-state/update-ordering rather than another clipping or masking variant. It should be run with clipping and beta2 controls so a positive result is interpretable.
2. **Admit GradientStabilizer/SPAM spike-norm control second.** It is the most directly post-AGC direction: C51 says AGC-style clipping is not enough, while these sources target spike magnitude, norm statistics, and state reset. It should be stress-gated and clean-regression-gated from the start.

Hold **MARS-AdamW** until a manager is willing to pay the source-faithfulness cost; it is promising but easier to accidentally turn into an unfaithful previous-gradient proxy. Bundle **LR-squared WD** as a sidecar to either ADOPTW or a future schedule/norm-control run if implementation space is available; it is too small to deserve a full slot unless M2 wants a pure C39 schedule explanation.

## 6. Limitations And Open Source Risks

- This was a bounded evidence slice, not an exhaustive 2024-2026 optimizer survey.
- I relied on abstracts, OpenReview pages, official README pages, and local reports; I did not inspect full PDFs end-to-end or audit code paths.
- Stable-SPAM has the largest source drift: arXiv `2502.17055` now appears as GradientStabilizer, while the Stable-SPAM OpenReview submission is withdrawn and the GitHub README is pre-release/TODO-heavy.
- MARS faithfulness is unresolved without code inspection; cheap approximations can easily become a different algorithm.
- APOLLO/Adam-mini are real recent sources, but C52 should not use them to reopen memory-efficient optimizer claims without a separate faithful-baseline cycle.
- Small cached tasks can falsify local controls and reveal method identity problems; they cannot validate LLM, 4-bit, ImageNet, or distributed throughput claims.

## Changed Files

- `/workspace/research/cycle-post-agc-source-scout/source_index.md`
- `/workspace/reports/C52_post_agc_optimizer_source_scout.md`
