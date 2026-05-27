# C1 Oja Diagnostic Opportunities Notes

Manager: M1 Rawls  
Cycle: C1 `prior-art-bounds`  
Access date: 2026-05-01  
Writable scope used: `/workspace/research/cycle-oja-prior-art`  
Compute scope: no GPU, no training  

## Research Summary

Question: after projected/residual, direct-leading-vector, and damped eigen-tail Oja update rules failed cheap gates, can Oja/GHA or streaming PCA still produce useful optimizer knowledge as a diagnostic or control signal without claiming it replaces Adam?

Scope searched: bounded source-backed slice around GaLore-family low-rank optimizers, OSD/Ori streaming projector maintenance, layerwise SVD cadence, rank allocation, subspace/process change detection, gradient low-rankness, stable/effective rank, gradient-noise anisotropy, and existing C2/C3 artifacts.

Not searched exhaustively: all LoRA rank-allocation variants, IEEE subspace tracking beyond the earlier C1 notes, full GaLore implementation repositories, all 2026 low-rank optimizer preprints, or neural-training logs with real layerwise gradients. This note is a useful evidence slice, not a novelty survey.

Fast-lane skeptic note: no formal skeptic subagent review was run because the proposed next steps are CPU-only probes intended to affect only the next local gate. Probe results must not be promoted to novelty, benchmark, or neural-training claims without retroactive full skeptic review.

## Source Map

| Source | Status | Relevant claim checked | Opportunity implication |
| --- | --- | --- | --- |
| GaLore, arXiv:2403.03507v2, ICML 2024 oral, https://arxiv.org/abs/2403.03507 | Primary | Low-rank gradient projection reduces optimizer-state memory; projection subspace is found by periodic SVD. | Any projector-refresh work must compare to GaLore-style periodic SVD, not Adam alone. |
| Q-GaLore, CPAL 2025, https://openreview.net/forum?id=KTAPk6c2hl and arXiv:2407.08296 | Primary | GaLore SVD is costly; layers have diverse subspace convergence; Q-GaLore adaptively updates projection subspaces from convergence statistics and cuts SVD operations. | Strong threat to adaptive SVD cadence novelty. Oja can only be a cheaper or different diagnostic ablation. |
| GaLore 2, arXiv:2504.20437, https://arxiv.org/abs/2504.20437 | Primary | Lists remaining GaLore challenges including SVD overhead and large-scale integration. | Supports refresh-cost motivation, but not novelty by itself. |
| OSD, arXiv:2408.12857, https://arxiv.org/abs/2408.12857 | Primary | Online Subspace Descent updates projection matrices with online PCA and avoids SVD for low-rank LLM training. | Directly crowds "streaming PCA instead of SVD" optimizer claims. |
| Ori, OpenReview ICLR 2026 desk-rejected submission, https://openreview.net/forum?id=jKLvOzsMH7 | Primary | Uses streaming k-PCA/Oja++ for gradient subspace drift in low-rank LLM training. | Directly crowds Oja as optimizer projector maintenance, but motivates drift diagnostics. |
| Natural GaLore, OpenReview ICLR 2025 withdrawn, https://openreview.net/forum?id=e0bTcdF29g | Primary | Applies inverse empirical Fisher to low-rank gradients using Woodbury. | Crowds second-order and Fisher framing; diagnostic opportunities should avoid "natural gradient" claims. |
| Sequential subspace change-point detection, arXiv:1811.03936v2, Sequential Analysis 2020, https://arxiv.org/abs/1811.03936 | Primary | Detects covariance changes with largest-eigenvalue Shewhart and Subspace-CUSUM procedures. | Strong prior for phase-change detection; our simple Oja-local detectors are engineering ablations. |
| First-order optimal sequential subspace change-point detection, arXiv:1806.10760, https://arxiv.org/abs/1806.10760 | Primary | Subspace-CUSUM can detect unknown changing covariance subspaces. | Detection idea is not novel; useful question is low-state proxy quality on optimizer streams. |
| PCA process monitoring notes from earlier C1, including T2/SPE/Q-statistic sources | Primary/secondary slice | PCA monitoring uses score-space and residual-space statistics. | Oja residual and score diagnostics are prior-art crowded but appropriate controls. |
| Gradient Descent Happens in a Tiny Subspace, arXiv:1812.04754, https://arxiv.org/abs/1812.04754 | Primary | Gradients can converge to a small, preserved subspace during training. | Supports measuring subspace stability and rank demand, not assuming it is constant. |
| Q-GaLore and low-rank gradient papers | Primary/bounded | Gradient subspace behavior differs by layer. | Supports layerwise rank/cadence diagnostics. |
| An Empirical Model of Large-Batch Training, arXiv:1812.06162, https://arxiv.org/abs/1812.06162 | Primary | Gradient noise scale predicts largest useful batch size and changes over training. | Oja noise-subspace metrics should be compared to scalar noise-scale diagnostics. |
| Anisotropic Noise in SGD, OpenReview ICLR 2019, https://openreview.net/forum?id=H1M7soActX | Primary | Alignment of noise covariance and curvature affects escape from minima. | Monitoring gradient-noise subspace is scientifically relevant, but curvature alignment is a missing piece without Hessian/Fisher data. |
| C2 optimizer probes, `/workspace/reports/C2_optimizer_probes.md` | Local artifact | All three Oja update-rule branches failed or were stopped/repositioned; projected-tail was matched by explicit projector baselines at lower wall time. | Do not reopen Oja optimizer branches. Use artifacts only for diagnostics/control probes. |
| C3 degeneracy analysis, `/workspace/reports/C3_degeneracy_analysis.md` | Local artifact | Oja/QR lags periodic SVD on abrupt shifts; local combined reheat was a near miss but failed toy cost; equivalences are narrow. | Best adjacent path is event-triggered maintenance and rank/signal diagnostics. |

## Ranked Opportunities

### 1. Oja-local signal for event-triggered or burst projector maintenance

Label: novelty-crowded but useful ablation.

Pitch: use Oja/GHA state only as a cheap sensor that decides when a GaLore-style projector should be refreshed, reheated, or briefly updated, rather than using Oja as the optimizer memory every step.

Prior-art basis: Q-GaLore already uses layerwise subspace convergence statistics to reduce SVD frequency; OSD and Ori already use online PCA/Oja-family projector updates. C3 found local Oja signals can cut abrupt-switch lag from `56.3` to about `16.0` steps, but failed tiny-toy runtime versus periodic SVD.

Prior-art threats:
- Q-GaLore owns "adaptive lazy SVD updates from convergence statistics" in GaLore-like training.
- OSD/Ori own "online PCA/Oja-like projector maintenance" for low-rank LLM optimizers.
- PCA process monitoring and subspace CUSUM own residual/score/change-detection framing.

Safe contribution shape: "A CPU ablation testing whether Oja-local residual, score-cosine, and update-stress signals can approximate expensive projector-change diagnostics and schedule refreshes." Not a new optimizer and not a new change detector.

Decision: highest-value next gate for C2, because it directly follows the failed cost/adaptation gates.

### 2. Oja eigenspectrum as a layerwise rank allocation diagnostic

Label: novelty-safe as an internal diagnostic; novelty-crowded if claimed as adaptive rank allocation.

Pitch: use streaming Oja eigenvalue sketches to estimate per-layer effective rank, stable-rank proxy, tail energy, and rank saturation. Allocate a fixed low-rank optimizer budget across layers or choose which layers should be excluded from low-rank projection.

Prior-art basis: GaLore depends on low-rank gradient structure; Q-GaLore reports layerwise diversity in subspace convergence; "Gradient Descent Happens in a Tiny Subspace" motivates subspace measurement. Effective/stable-rank metrics are standard dimensionality summaries.

Prior-art threats:
- PEFT/LoRA rank allocation is crowded.
- Q-GaLore already exploits layerwise subspace behavior.
- A true optimizer-rank allocation claim would need neural training and comparison to uniform GaLore, Q-GaLore, and LoRA rank methods.

Safe contribution shape: "A diagnostic budget allocator for later GaLore-style ablations." It is useful even if it only tells the team which layers or synthetic streams are not low-rank enough for Oja-style methods.

Decision: best next gate for C3, especially because it can reuse state-machine spectra and existing JSON artifacts before any GPU work.

### 3. Phase-change detector for warmup, LR drops, and subspace regime shifts

Label: novelty-crowded but useful ablation.

Pitch: track Oja residual fraction, score entropy/concentration, coefficient-cosine drops, and Oja-update stress as phase-change signals. Use them only to annotate logs or trigger a conservative schedule change.

Prior-art basis: sequential subspace change detection treats covariance-subspace shifts as online monitoring; PCA process monitoring uses score-space and residual-space statistics. C1 low-cost detector notes already mapped residual EWMA/CUSUM, score-shape drift, and Oja-stress diagnostics.

Prior-art threats:
- Subspace change detection is an established statistics/signal-processing area.
- Real training phase changes are confounded by LR schedules, augmentation, batch composition, and loss-scale changes.
- C3 found local detectors still have cost/churn concerns in small Python CPU tests.

Safe contribution shape: "A logging and control-signal ablation for optimizer schedules." Do not claim calibrated change-point detection.

Decision: worth pairing with opportunity 1; not worth a standalone novelty claim.

### 4. Gradient-noise subspace monitor and low-rank optimizer safety flag

Label: novelty-safe as a safety diagnostic; novelty-crowded as SGD-noise science.

Pitch: split batch-gradient mean direction from covariance/noise top directions. If Oja top modes align with noise but not mean descent, flag low-rank covariance-based updates as unsafe or require an Adam/diagonal fallback.

Prior-art basis: gradient noise scale is already used as a scalar training diagnostic; anisotropic SGD-noise work studies noise covariance and curvature alignment. C2 direct-vector failure showed covariance-top can be a bad descent direction when mean and covariance separate.

Prior-art threats:
- Without Hessian/Fisher or loss curvature, "noise subspace is helpful" is underidentified.
- The scalar gradient-noise-scale baseline may explain most useful schedule decisions.
- Per-sample gradients are expensive in real models; CPU probes should use synthetic streams or existing batch-gradient artifacts only.

Safe contribution shape: "A red-flag diagnostic for low-rank optimizer assumptions." This is useful negative evidence even if it never becomes a method.

Decision: worthwhile as a synthetic CPU probe and later logging spec, not as a training proposal.

### 5. Stable-rank/effective-rank measurement harness for existing artifacts

Label: novelty-safe but mostly measurement infrastructure.

Pitch: standardize rank diagnostics: captured energy at budget `k`, effective rank from eigenvalue entropy, stable-rank proxy from Oja eigenvalues, residual tail fraction, eigengap, and projector drift. Apply uniformly to C2/C3 artifacts and future probes.

Prior-art basis: stable/effective rank are standard matrix-spectrum summaries; low-rank gradient papers and PowerSGD-style compression work rely on gradient low-rankness arguments.

Prior-art threats:
- Measurement itself is not novel.
- Oja-estimated spectra may be biased under nonstationarity or degenerate eigengaps.
- Existing C2/C3 artifacts are synthetic and not layerwise neural gradients.

Safe contribution shape: a reproducibility and decision-quality artifact. It can prevent false promotion by showing when rank `k` is too small, tails dominate, or spectra are degenerate.

Decision: do this if C3 needs a common metric layer for rank allocation; otherwise fold into probes 1 and 2.

### 6. Optimizer switching or schedule control from subspace diagnostics

Label: not worth pursuing as a training method yet.

Pitch: switch between Adam/diagonal, GaLore-style low-rank, SGD residual tail, and Oja-burst maintenance based on subspace diagnostics.

Prior-art basis: gradient noise scale and LR/batch-size schedules already motivate schedule control; Q-GaLore adapts low-rank subspace update cadence.

Prior-art threats:
- This becomes a complex controller with many degrees of freedom and high overfitting risk.
- CPU-only synthetic evidence cannot validate neural training switching.
- It would require full skeptic review and GPU admission before any claim-bearing run.

Safe contribution shape: only a replay/synthetic "would the guard have avoided known failures?" probe.

Decision: defer until opportunities 1, 2, and 4 produce predictive diagnostics.

## Five Falsifiable CPU Probes

### Probe 1: Existing-artifact diagnostic sufficiency audit

Hypothesis: Existing C2/C3 artifacts contain enough scalar signals to predict which Oja branches failed without rerunning training or GPU work.

Input/artifact needed:
- `/workspace/reports/C2_optimizer_probes.md`
- `/workspace/reports/C3_degeneracy_analysis.md`
- JSON metrics under `/workspace/research/cycle-oja-optimizer-probes/*_metrics.json`
- JSON metrics under `/workspace/research/cycle-oja-degeneracy/*_results.json`

Command/probe shape:
```bash
uv run python /workspace/research/cycle-oja-prior-art/probe_artifact_diagnostic_audit.py \
  --c2-dir /workspace/research/cycle-oja-optimizer-probes \
  --c3-dir /workspace/research/cycle-oja-degeneracy \
  --out /workspace/research/cycle-oja-prior-art/C1_artifact_diagnostic_audit.json
```
The script should parse existing JSON only, extract residual fraction, captured energy, lag, runtime, update cosine, projector distance, triggers, and final gate decisions, then produce a small feature table. If the script does not exist, C2/C3 can implement it without touching training code.

Baseline: human-coded constant predictor (`always stop`) and a one-feature predictor using wall-time ratio only.

Metric: leave-one-family-out accuracy for predicting `stop/pivot` versus `revise/near-miss`, plus Spearman correlation between each diagnostic and final loss/lag.

Decision rule: pass if at least two non-wall-time diagnostics improve leave-one-family-out prediction over wall-time-only by `>=0.15` absolute accuracy or identify a near-miss family (`local_combined_reheat`) as distinct from dead branches. Fail if all predictive power is wall time or hand-coded branch identity.

Failure mode: artifacts were not logged uniformly; synthetic probe labels are too few for meaningful prediction. In that case the output is still useful as a logging-gap report.

### Probe 2: Oja-local adaptive refresh scheduler on synthetic streams

Hypothesis: Oja-local residual/score/stress signals can schedule fewer expensive projector refreshes than fixed-period SVD while preserving most adaptation benefit on abrupt and rotating streams.

Input/artifact needed:
- C3 local detector code as reference: `/workspace/research/cycle-oja-degeneracy/probes/probe_oja_local_change_detector.py`
- Synthetic vector streams only: stationary, abrupt switch, rotating, equal eigs, tail energy.

Command/probe shape:
```bash
uv run --with torch python /workspace/research/cycle-oja-prior-art/probe_oja_adaptive_refresh.py \
  --d 16 --rank 2 --steps 600 --burn-in 100 --seeds 0 1 2 \
  --streams stationary abrupt_switch rotating equal_eigs tail_energy \
  --refresh-budget 8 16 32 \
  --out /workspace/research/cycle-oja-prior-art/C1_oja_adaptive_refresh_results.json
```
The probe should not use GPU or train a model. It should simulate refresh decisions and charge a proxy cost: `O(dk)` for Oja signal, `O(w d^2)` or measured local eig/SVD for refresh.

Baseline: fixed periodic SVD refresh every 20 steps, plain Oja/QR, random refresh with same refresh count, and oracle event refresh that knows the synthetic change point.

Metric: adaptation lag to captured energy `>=0.90`, stationary captured-energy drop, equal/tail false refreshes, refresh count, and cost proxy versus fixed periodic SVD.

Decision rule: pass only if adaptive refresh reaches abrupt-switch lag within `1.25x` of fixed-period SVD, uses `<=50%` of SVD refreshes on stationary/rotating streams, and has equal/tail false-refresh count below half of fixed-period refresh count. Fail if it merely reimplements fixed periodic refresh or overfires in degenerate spectra.

Failure mode: local signals correlate with gradient norm/tail energy rather than true subspace change; degenerate eigenspaces cause churn while captured energy remains high.

### Probe 3: Budgeted rank allocation from Oja eigenspectrum proxies

Hypothesis: Streaming Oja eigenvalue and residual-tail proxies allocate a fixed rank budget better than uniform rank on layer-like synthetic spectra and on any available layer-tagged artifacts.

Input/artifact needed:
- Synthetic per-layer spectra generators: steep, flat, two-block, drifting, tail-heavy.
- Optional future artifact: per-layer gradient snapshot spectra or Oja `lambda` logs. Existing C2/C3 artifacts are acceptable only for a toy dry run because they are not real layers.

Command/probe shape:
```bash
uv run --with torch python /workspace/research/cycle-oja-prior-art/probe_oja_rank_allocator.py \
  --layers 24 --total-rank 96 --steps 400 --seeds 0 1 2 3 4 \
  --spectra steep flat mixed drifting tail_heavy \
  --out /workspace/research/cycle-oja-prior-art/C1_oja_rank_allocator_results.json
```
The allocator can use estimated explained energy, entropy effective rank, stable-rank proxy, and residual tail. It must not train or update parameters.

Baseline: uniform rank, parameter-count-proportional rank, random budget with same total rank, and oracle rank allocation from true full spectra.

Metric: budgeted explained variance, residual tail mass, rank churn between checkpoints, and regret versus oracle allocation.

Decision rule: pass if Oja-proxy allocation reduces residual tail mass by `>=20%` versus uniform under the same total rank on at least 4/5 seeds and stays within `20%` oracle regret on stationary spectra. Fail if it overallocates to noisy/tail-heavy layers or rank churn exceeds `25%` of total budget per checkpoint.

Failure mode: Oja eigenvalues under nonstationarity lag enough that rank moves after the need has passed; flat spectra make allocation arbitrary.

### Probe 4: Mean-gradient versus noise-subspace separation

Hypothesis: Oja covariance diagnostics can identify when low-rank covariance modes are noise-dominated and unsafe as update directions, beyond scalar gradient-noise-scale information.

Input/artifact needed: synthetic per-sample gradient streams with known mean direction, covariance spike direction, tail noise, batch size, and optional curvature axis.

Command/probe shape:
```bash
uv run --with torch python /workspace/research/cycle-oja-prior-art/probe_noise_subspace_guard.py \
  --d 64 --rank 4 --steps 1000 --batch-sizes 8 32 128 \
  --mean-cov-angles 0 45 90 --spike-strengths 0.5 2 8 \
  --out /workspace/research/cycle-oja-prior-art/C1_noise_subspace_guard_results.json
```
Compute batch means, covariance Oja vectors, scalar gradient noise scale estimate, mean/covariance principal angles, and a guard score such as projected mean energy divided by projected total energy.

Baseline: scalar gradient noise scale, EMA momentum direction, random subspace, and oracle known mean/covariance angle.

Metric: AUROC for detecting unsafe cases where covariance-top direction has negative or near-zero expected descent against the true mean; calibration error of guard score; false block rate when mean and covariance align.

Decision rule: pass if Oja guard AUROC exceeds scalar noise-scale AUROC by `>=0.10` and false block rate is `<10%` in aligned cases. Fail if scalar noise scale is equally predictive or if the guard mainly tracks gradient norm.

Failure mode: without curvature information, a high-variance direction can be either harmful noise or useful escape direction; the guard must be framed as "unsafe for covariance-as-descent" only.

### Probe 5: Switch/schedule replay guard on failed Oja branches

Hypothesis: A subspace diagnostic guard would have routed the failed C2/C3 branches to simpler baselines early enough to reduce loss/regret or compute in synthetic replay.

Input/artifact needed:
- Existing C2/C3 JSON metrics and, if available, JSONL logs with step-level metrics.
- If step-level logs are insufficient, rerun only the existing CPU synthetic scripts with logging enabled; no GPU/training.

Command/probe shape:
```bash
uv run --with torch python /workspace/research/cycle-oja-prior-art/probe_oja_switch_replay.py \
  --logs /workspace/logs \
  --c2-dir /workspace/research/cycle-oja-optimizer-probes \
  --c3-dir /workspace/research/cycle-oja-degeneracy \
  --policies always_oja always_adam always_periodic_svd residual_guard rank_guard noise_guard \
  --out /workspace/research/cycle-oja-prior-art/C1_oja_switch_replay_results.json
```
The policy should be a replay/controller over existing synthetic choices, not a learned optimizer. It can switch to Adam/diagonal/periodic SVD only when predeclared diagnostics cross thresholds.

Baseline: always Oja branch, always best simple baseline from the original report, fixed periodic SVD, and oracle best branch chosen after seeing final loss.

Metric: regret versus oracle best branch, time-to-stop, false promotion count, and wall/cost proxy.

Decision rule: pass if a predeclared guard avoids at least 3/4 known failed Oja promotions while giving up no more than `10%` on the near-miss local detector case and reducing expected compute by `>=25%` versus "run every branch to completion." Fail if the policy is equivalent to "never run Oja" or needs branch identity labels.

Failure mode: existing artifacts may not contain step-level diagnostics; replay can overfit to a tiny set of synthetic failures. Treat a pass only as permission to design a better CPU controller, not neural training.

## Recommended Next Gate

C2: run Probe 2 first as an event-triggered/burst projector-maintenance gate. The C2 question should be: "Can Oja-local signals reduce expensive projector refreshes or burst updates relative to fixed periodic SVD on synthetic streams?" It should not be: "Can Oja replace Adam?" Pass requires explicit comparison to fixed periodic SVD, random same-budget refresh, and oracle event refresh.

C3: run Probe 3 and fold Probe 5 metrics into a rank/signal diagnostics report. The C3 question should be: "Can Oja eigenspectrum and residual-tail proxies identify where low-rank projection is appropriate, and where a simple diagonal/Adam/SGD fallback should be mandatory?"

Team lead: keep GPU/training closed for now. Admit only CPU diagnostic/control probes under the existing three-cycle cap. A later GPU gate should require: a CPU pass on Probe 2 or 3, a concrete layerwise logging spec, a novelty-safe claim limited to diagnostics/control, and formal skeptic review.

## Skeptic Objections And Literature Gaps

1. Q-GaLore may already cover the most practical adaptive refresh idea. Any Oja-local refresh result must be framed as a control-signal ablation against Q-GaLore-like convergence statistics, not a new method.
2. OSD and Ori already occupy streaming PCA/Oja-family low-rank optimizer maintenance. Oja as a sensor is safer than Oja as an optimizer, but the implementation boundary must stay explicit.
3. PCA process monitoring and subspace change detection are mature fields. Residual, score, and CUSUM-style triggers are not novel; our value is whether cheap Oja-local proxies work on optimizer-like streams.
4. Synthetic streams are underidentified. A detector that works on abrupt covariance switches may fail on real warmup, augmentation, data-ordering, LR drops, or mixed-precision artifacts.
5. Gradient-noise subspace monitoring lacks curvature alignment unless Hessian/Fisher approximations are added. Without that, it can flag covariance modes as different from mean descent, but cannot say whether they are useful for escape/generalization.
6. Existing C2/C3 logs are not real layerwise neural gradients. Rank allocation remains an instrumentation hypothesis until a real gradient snapshot or admitted small training log exists.
7. Cost conclusions from tiny Python CPU probes are noisy. Keep them as relative gate signals only; production kernel viability would need a separate engineering benchmark.

## Novelty-Safe Wording

Safe:
- "Oja/GHA state is used as a diagnostic or control signal for low-rank optimizer maintenance."
- "The proposed probes test whether cheap streaming subspace statistics predict when GaLore-style projection, periodic refresh, or diagonal fallback is appropriate."
- "This is a novelty-safe ablation direction; it does not claim Oja replaces Adam or invents streaming PCA."

Unsafe:
- "Oja is a new low-rank optimizer replacing Adam."
- "Streaming PCA instead of SVD is novel for GaLore-like optimizers."
- "Oja residual/CUSUM is a new change detector."
- "CPU synthetic diagnostics establish neural-training performance."

