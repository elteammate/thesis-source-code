# C22 Next-Direction Scout

Date: 2026-05-01  
Scope: read-only direction scout for the optimizer research portfolio  
Owned workspace: `/workspace/research/cycle-next-direction-scout/`  
Output: `/workspace/reports/C22_next_direction_scout.md`  
Compute used: none. No GPU, no training, no git.

## Summary

The Oja-rule optimizer portfolio should stay stopped as an optimizer/control program. The next useful work is not another AdamW versus `vonly` sweep. The strongest next direction is a benchmark-methodology lane that turns the portfolio failures into a reusable falsification harness: family-specific tuning budgets, same-or-lower-byte dominance, time-to-target, seed uncertainty, and schedule-free/self-tuning controls. The second-best direction is a gradient-noise-conditioned batch/LR schedule probe, because it changes the intervention from optimizer state replacement to noise-aware training dynamics while retaining a clear cheap gate. The third-best direction is a stricter layerwise LR/state allocation oracle probe, but only if it first proves that layer heterogeneity has real oracle value beyond size/random/uniform controls.

## Evidence Inspected

Local artifacts inspected:

- `reports/TEAM_PORTFOLIO.md`
- `research/next_directions_after_oja_stop.md`
- `reports/C1_prior_art_bounds.md` through `reports/C20_memory_efficient_optimizer_boundary.md`
- C18 and C21 artifacts in `research/cycle-memory-efficient-state-pareto/` and `research/cycle-memory-efficient-frontier-audit/`

Bounded literature spot check, not a literature review:

- AdaScale: variance-conditioned LR/batch behavior for large-batch SGD, PMLR 2020, https://proceedings.mlr.press/v119/johnson20a.html
- DeepOBS and optimizer tuning cautions: https://arxiv.org/abs/1903.05499 and https://arxiv.org/abs/1910.11758
- Crowded Valley optimizer benchmark: https://arxiv.org/abs/2007.01547
- Fast Optimizer Benchmark: https://arxiv.org/abs/2406.18701
- MLCommons AlgoPerf methodology: https://github.com/mlcommons/algorithmic-efficiency
- Schedule-Free optimizers: https://arxiv.org/abs/2405.15682
- DoG and D-Adaptation: https://arxiv.org/abs/2302.12022 and https://arxiv.org/abs/2301.07733
- Adam-mini and AdEMAMix: https://arxiv.org/abs/2406.16793 and https://arxiv.org/abs/2409.03137

## Directions Already Answered Or Rejected

- Do not reopen projected/eigen/direct Oja optimizer rules. C2/C3 stopped them on cost, baselines, and prior-art/equivalence boundaries.
- Do not reopen Oja refresh scheduling, rank allocation, or optimizer control. Broader real-gradient traces failed with high false-skip/FPR behavior; C1 limits Oja to conservative logging.
- Do not rerun curvature-covariance alignment as the next step. C4 found no stable projected-step advantage over raw/diagonal controls.
- Do not reopen Adam momentum compression, scalar reset, mean-covariance routing, or loss-validated routing without a new mechanism. C5-C8 each failed their follow-up gates.
- Do not treat C10 as evidence for simple layerwise state allocation. C16 showed the result was an under-tuned-Adam artifact, and C15/C17 closed first-moment utility prediction under the tested diagnostics.
- Do not launch another plain AdamW versus `vonly`/sign/Lion sweep. C12, C16, C18, C19, C20, and active C18b/C21 already cover that lane.
- Do not claim C18 is a stable optimizer result. It is a task-dependent local proxy frontier: Nesterov on Fashion-MNIST, `vonly_adamw` on MNIST, and Adafactor-like proxy on digits.

## Candidate Directions

### 1. Optimizer Benchmark Methodology And Falsification Harness

Question: Can the portfolio produce a stricter, reusable cheap benchmark protocol that would have caught C10/C12/C18-style artifacts earlier?

Novelty and prior-art risk: Low method novelty, high portfolio value. DeepOBS, Crowded Valley, FOB, and AlgoPerf already cover optimizer benchmarking broadly. The local contribution is a compact falsification harness for this portfolio, not a new benchmark paper.

Cheap probe:

- Reanalyze existing C13/C16/C18/C19/C21 tables without new training.
- Compute rank flips under LR/WD budget changes, best-family regret, same-or-lower-byte dominance, seed sign consistency, early-AUC versus final-metric disagreement, and persistent-state versus transient-memory frontiers.
- Add a "claim allowed" rubric: local proxy, faithful baseline, cited-only threat, or stop.

Baselines and controls:

- Tuned AdamW/Adam at `weight_decay=0`, SGD/momentum/Nesterov, sign/Lion-like, `vonly_adamw`, factored/grouped/quantized proxies, plus schedule-free/self-tuning controls as cited requirements.

Metric:

- Artifact-catch rate: whether the protocol downgrades known false positives C10, C12, C18 manager gate, and C19.
- Rank stability across seed/task/LR budget.
- Time-to-target or eval-loss AUC under equal tuning budgets.

Stop gate:

- Stop if the audit only restates existing C21 tables and does not change any future gate.

Promote gate:

- Promote if it would have downgraded at least 3 historical false positives or near-positives before follow-up compute, and it yields a concrete C18b/C23 gate.

Expected runtime:

- 30-90 minutes CPU, no GPU, mostly CSV/JSON analysis.

### 2. Gradient-Noise-Conditioned Batch/LR Schedules

Question: Are task-dependent optimizer winners partly explained by gradient noise scale, and can a cheap online noise estimate choose batch size or LR multiplier better than fixed schedules?

Novelty and prior-art risk: High prior-art risk. AdaScale and gradient-noise-scale work already cover variance-conditioned scaling. Treat this as an applied diagnostic and small-scope schedule probe, not a novel optimizer.

Cheap probe:

- On cached MNIST, Fashion-MNIST, and sklearn digits, estimate gradient noise from two or four microbatches during the first 20-40 steps.
- Use the estimate to choose one of three predeclared policies: small batch/high update count, larger batch/lower-noise, or LR multiplier decay/reheat.
- Run only top few optimizers from C18b candidate set: AdamW, Nesterov, `vonly_adamw`, Adafactor-like proxy.

Baselines and controls:

- Fixed small batch, fixed large batch with linear LR scaling, warmup+cosine, scheduled batch doubling, AdaScale-style formula if easy, and random/noise-shuffled routing.

Metric:

- Validation loss AUC per processed example, final validation loss/accuracy, wall-clock proxy, and nonfinite count.

Stop gate:

- Stop if the noise-conditioned policy fails to beat the best fixed batch/LR schedule by at least 3% loss AUC on 2/3 tasks, or if a simple scheduled batch increase matches it.

Promote gate:

- Promote if it improves example-normalized AUC by >=3% on 2/3 tasks with no final metric harm and the decision is not equivalent to a fixed task label.

Expected runtime:

- 30-90 minutes CPU for short cached-task runs; optional <2GB GPU later only after CPU signal.

### 3. Layerwise LR/State Allocation With Oracle Controls

Question: Is there any real layerwise heterogeneity worth exploiting after size/random/uniform controls, or did C10 exhaust the idea?

Novelty and prior-art risk: High. LARS/LAMB, Adam-mini, Adafactor/SM3, and C10/C15/C16 are strong threats. This direction is admissible only as an oracle-bound test of whether a layerwise signal exists.

Cheap probe:

- On one tiny MLP and one tiny CNN, exhaustively or greedily search layerwise choices over `full AdamW`, `vonly`, `momentum/Nesterov`, and row/grouped-v proxy under fixed byte budgets.
- Separate oracle value from predictor value: first measure the best possible static layer assignment, then test whether first-20-step diagnostics predict it.

Baselines and controls:

- Uniform AdamW, uniform Nesterov, uniform `vonly`, size-only allocation, random same-byte allocation, LARS/LAMB-style trust ratio, grouped-v/Adam-mini-style row grouping.

Metric:

- Oracle gap over best uniform same-byte baseline, predictor regret versus oracle, final loss/accuracy, state bytes, and transient workspace.

Stop gate:

- Stop if oracle static layer allocation improves the best uniform same-byte baseline by <1% final loss and <0.5 pp accuracy, or if predictor regret matches random/size-only.

Promote gate:

- Promote only if oracle gain is >=3% final loss on 2/2 tasks and a frozen predeclared predictor recovers at least half the oracle gain while beating same-byte controls.

Expected runtime:

- 1-3 hours CPU if search is limited to small models and a small candidate set.

### 4. Oja/Covariance As Logging-Only Regime Taxonomy

Question: Can covariance/Oja features explain optimizer-regime differences without controlling training?

Novelty and prior-art risk: Medium to high. Low-rank gradient diagnostics are crowded by GaLore/Q-GaLore, InGaLore/SubTrack-style work, and the local C1-C3 failures. The safe claim is "logging taxonomy," not optimizer selection.

Cheap probe:

- Collect or reuse early gradient traces and compute covariance effective rank, residual energy, eigengap, mean-covariance angle, and drift rate.
- Test whether these features explain why C18 frontier methods differ by task.

Baselines and controls:

- C15 cheap statistics, early loss slope, task identity, parameter count/size, random labels, and no-covariance norm/SNR features.

Metric:

- Leave-one-task or leave-one-seed prediction of frontier family, plus calibration plots. Secondary: correlation with early-AUC/final-metric disagreement.

Stop gate:

- Stop if covariance features do not beat early loss slope or task identity, or if prediction collapses under leave-one-task.

Promote gate:

- Promote as logging only if covariance features improve ROC-AUC or macro-F1 by >=0.10 over C15-style cheap features and identify at least one actionable benchmark stressor.

Expected runtime:

- 30-60 minutes CPU if traces are newly collected on small cached tasks; less if existing gradients suffice.

### 5. Replayable Optimizer Stress Tests From Real Gradient Statistics

Question: Can the project cheaply falsify optimizer ideas on replayable nonstationary gradient streams before real training?

Novelty and prior-art risk: Medium. Synthetic benchmarks are common, but the local value is converting failed Oja/C18 evidence into stress tests that catch lag, noise, and tuning brittleness.

Cheap probe:

- Fit simple mean/covariance/noise/drift summaries from short real-gradient windows.
- Generate replayable quadratic or linearized streams with matched mean-covariance mismatch, rank drift, eigengap collapse, and noise-scale changes.
- Run optimizer update rules against these streams and compare rankings to tiny real-task rankings.

Baselines and controls:

- Stationary quadratic, abrupt-switch stream, pure mean-gradient stream, pure noise stream, AdamW, SGD/Nesterov, sign/Lion, `vonly`, factored/grouped-v proxies.

Metric:

- Rank correlation with small real-task optimizer rankings, failure-mode coverage, and wall-time per candidate.

Stop gate:

- Stop if replay ranking correlation with real-task ranking is <0.5 or if all failures are already caught by a stationary quadratic.

Promote gate:

- Promote if the stress suite predicts at least two known failures from C2-C19 and one C18b gate decision without running training.

Expected runtime:

- 1-2 hours CPU for generator fitting and optimizer replay.

### 6. Schedule-Free And Parameter-Free Controls As A Mandatory Baseline Lane

Question: Are apparent optimizer-state wins actually schedule/tuning-budget wins?

Novelty and prior-art risk: Very high. Schedule-Free AdamW, D-Adaptation, and DoG are direct prior work. This is a control lane, not a novelty lane.

Cheap probe:

- Add Schedule-Free AdamW/SGD, DoG, and D-Adaptation-style controls to the cached-task harness with tightly capped tuning.
- Compare against tuned AdamW, C18b candidates, and fixed cosine/warmup schedules.

Baselines and controls:

- AdamW with family-specific LR/WD grid, cosine, constant LR, warmup, Nesterov, `vonly`, Adafactor-like proxy.

Metric:

- Best validation loss under equal tuning budget, time-to-target, and robustness to horizon misspecification.

Stop gate:

- Stop as a research direction if schedule-free controls simply match AdamW but do not change interpretation of C18/C22 probes.

Promote gate:

- Promote as mandatory baseline if they erase a candidate advantage or reduce tuning budget by >=50% while matching tuned AdamW on 2/3 tasks.

Expected runtime:

- 1-2 hours CPU for cached-task small models after implementation/unit checks.

### 7. Multi-Timescale Momentum Positive Control

Question: After failed state-reduction attempts, is the stronger signal that more or older momentum helps on some tasks?

Novelty and prior-art risk: Very high. AdEMAMix directly studies multiple gradient EMAs and is recent, strong prior art. Use only as a positive control for "memory matters," not as a portfolio novelty claim.

Cheap probe:

- Compare AdamW, Schedule-Free AdamW, AdEMAMix-like two-EMA AdamW, Nesterov, and `vonly` on the cached small tasks.
- Include state-byte adjusted reporting because AdEMAMix adds memory rather than saving it.

Baselines and controls:

- AdamW retuned, Nesterov, sign/Lion, `vonly`, Schedule-Free AdamW, and possibly AdamW with longer beta1 only.

Metric:

- Early loss AUC, final loss/accuracy, state bytes, and whether gains survive a same-memory or lower-memory control.

Stop gate:

- Stop if two-EMA momentum does not beat tuned AdamW/Schedule-Free AdamW by >=3% AUC on 2/3 tasks.

Promote gate:

- Promote only as a baseline/control if it consistently wins and changes the interpretation of memory-efficient state reduction.

Expected runtime:

- 30-90 minutes CPU after a small optimizer implementation.

## Top 3 Ranking For This Project

1. **Admit optimizer benchmark methodology first.** It is the highest expected value because it can consume existing artifacts, costs no training, directly supports C18b/C21, and prevents future false positives from LR grid, task dependence, and byte-accounting artifacts.
2. **Admit gradient-noise-conditioned batch/LR schedules second.** It is a genuinely different intervention from optimizer state replacement and remains connected to the original gradient-statistics theme. The prior-art risk is high, so the claim must be "local schedule diagnostic/probe."
3. **Admit layerwise LR/state oracle controls third, only after the methodology audit.** This is worth testing only if framed as "is there exploitable layer heterogeneity at all?" and gated by oracle value plus same-byte controls. Do not run a learned or heuristic allocator first.

Close but not top 3:

- Oja/covariance logging is cheap and thematically aligned, but the local Oja diagnostic failures make it a support diagnostic rather than a primary cycle.
- Schedule-free/parameter-free controls are important enough to become mandatory baselines, but they are better folded into the methodology lane unless a manager specifically owns baseline expansion.
- Multi-timescale momentum is a useful positive control, but AdEMAMix makes it too prior-art-heavy to be a fresh portfolio direction.

## Decisive Recommendations

- Start C22a as a no-training benchmark-methodology audit over C13/C16/C18/C19/C21 artifacts.
- Start C22b only after one slot opens: gradient-noise-conditioned batch/LR schedules with fixed small/large/scheduled/AdaScale-style controls.
- Keep C18b/C21 focused on confirming or downgrading the memory-efficient proxy frontier; do not let C22 duplicate it.
- Reject any proposal whose first probe is another AdamW versus `vonly`/sign/Lion grid, another Oja threshold sweep, or a layerwise allocator without oracle and same-byte controls.

## Limitations

This scout used local reports plus a bounded primary-source spot check. It did not inspect full raw C18 step CSVs beyond C21 summaries, did not run code, and did not perform an exhaustive optimizer literature review. The candidate runtimes are estimates based on prior local CPU probes, not measured for new scripts.
