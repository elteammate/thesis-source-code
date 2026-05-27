# C7 Loss-Validated Update Selection Probe

Run ID: `C7_fixed_baseline_smoke_norm016`

## Setup

- Task: test whether held-out microbatch shadow loss ranks same-norm update families well enough to select useful updates.
- Dataset/model: local `sklearn_digits`, tiny 2-hidden-layer MLP, seeds `0`.
- Device: `cpu`; step norm `0.16`; steps per seed `2`; batch `64`; shadow batch `64`.
- Candidates: `adam, diag_adam, full_grad, lowrank_svd, random_subspace, sign, momentum, polar_momentum`.
- Policies: `shadow_selected, always_adam, always_full_grad, always_momentum, fixed_mix_full_momentum, random_selector`.
- Fixed mixture baseline: `fixed_mix_full_momentum` selects `full_grad` every fifth step and `momentum` otherwise.
- Method: compute candidate directions from one train batch, evaluate same-norm apply/revert deltas on a shadow held-out microbatch for the selector, compare the selector ranking to apply/revert actual held-out and next-train microbatches, then train selected, fixed-baseline, mixture, and random-selector trajectories.

## Metrics

- Shadow vs actual held-out Kendall tau: `0.1071` +/- `0.1071`.
- Shadow vs actual held-out Spearman rho: `0.0701` +/- `0.2156`.
- Shadow vs next-train Kendall tau: `1.0000` +/- `0.0000`.
- Selected eval-loss AUC: `2.2889`; best fixed baseline `always_momentum` AUC: `2.2889`.
- Fixed AUCs: always-Adam `2.2907`, always-full-gradient `2.2899`, always-momentum `2.2889`, fixed mixture `2.2889`.
- Random-selector AUC: `2.2922`.
- Selected vs best fixed AUC improvement: `-0.00%`.
- Selected vs Adam AUC improvement: `0.08%`.
- Selected final eval loss / acc: `2.2758` / `0.1281`.
- Best fixed final eval loss / acc: `2.2758` / `0.1281`.
- No-final-harm checks vs best fixed: loss `False`, accuracy `True`.

## Shadow Selection Frequencies

- `adam`: `0.0%`
- `diag_adam`: `0.0%`
- `full_grad`: `50.0%`
- `lowrank_svd`: `0.0%`
- `random_subspace`: `0.0%`
- `sign`: `0.0%`
- `momentum`: `50.0%`
- `polar_momentum`: `0.0%`

## Decision

- Decision rule: continue only if selected update beats the best fixed baseline by >= 3% eval-loss AUC, has no final loss/accuracy harm, and the gain is not just choosing one fixed policy.
- Result: `FAIL`.
- Recommendation: `stop` under the strict fixed-baseline gate.

## Runtime And Artifacts

- Wall time: `0.55` sec.
- Peak RSS: `789.8` MB. CUDA was not used.
- Nonfinite/instability count: `0`.
- Selector extra cost: `8` shadow apply/revert evals per step; ranking audit adds `16` evals per step; selector plus audit total `48` evals.
- Summary JSON: `/workspace/research/cycle-loss-validated-updates/results/fixed_baseline_smoke/C7_fixed_baseline_smoke_norm016_summary.json`.
- Ranking CSV: `/workspace/research/cycle-loss-validated-updates/results/fixed_baseline_smoke/C7_fixed_baseline_smoke_norm016_ranking.csv`.
- Policy CSV: `/workspace/research/cycle-loss-validated-updates/results/fixed_baseline_smoke/C7_fixed_baseline_smoke_norm016_policy.csv`.
- JSONL log: `/workspace/research/cycle-loss-validated-updates/results/logs/C7_fixed_baseline_smoke_norm016.jsonl`.

## Seed Summaries

- seed `0`: selected AUC `2.2889`, best fixed `always_momentum` AUC `2.2889`, random-selector AUC `2.2922`, selected final acc `0.1281`.

## Limitations

- This is a cheap CPU digits probe, not a Fashion-MNIST or GPU benchmark.
- All candidates are normalized to the same parameter update norm, so this tests update direction selection rather than each optimizer's native learning-rate schedule.
- The one-step ranking comparison uses microbatches; it is decision-relevant for the local probe but not enough to claim robust generalization.
