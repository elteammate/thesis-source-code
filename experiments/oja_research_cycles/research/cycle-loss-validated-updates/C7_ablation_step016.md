# C7 Loss-Validated Update Selection Probe

Run ID: `C7_loss_validated_digits_step016`

## Setup

- Task: test whether held-out microbatch shadow loss ranks same-norm update families well enough to select useful updates.
- Dataset/model: local `sklearn_digits`, tiny 2-hidden-layer MLP, seeds `0,1,2`.
- Device: `cpu`; step norm `0.16`; steps per seed `30`; batch `64`; shadow batch `64`.
- Candidates: `adam, diag_adam, full_grad, lowrank_svd, random_subspace, sign, momentum, polar_momentum`.
- Method: compute candidate directions from one train batch, evaluate same-norm apply/revert deltas on a shadow held-out microbatch, compare the ranking to apply/revert actual held-out and next-train microbatches, then train shadow-selected / always-Adam / random trajectories.

## Metrics

- Shadow vs actual held-out Kendall tau: `0.6360` +/- `0.3163`.
- Shadow vs actual held-out Spearman rho: `0.7040` +/- `0.3327`.
- Shadow vs next-train Kendall tau: `0.6659` +/- `0.3303`.
- Selected eval-loss AUC: `1.7536`; always-Adam AUC: `1.8626`; random AUC: `1.9930`.
- Selected vs Adam AUC improvement: `5.85%`.
- Selected final eval loss / acc: `0.9296` / `0.7716`.
- Always-Adam final eval loss / acc: `1.1605` / `0.7521`.

## Shadow Selection Frequencies

- `adam`: `4.4%`
- `diag_adam`: `0.0%`
- `full_grad`: `18.9%`
- `lowrank_svd`: `0.0%`
- `random_subspace`: `0.0%`
- `sign`: `0.0%`
- `momentum`: `76.7%`
- `polar_momentum`: `0.0%`

## Decision

- Decision rule: Kendall tau >= 0.5 and selected update improves early-loss AUC by >= 3% vs always-Adam.
- Result: `PASS`.
- Recommendation: `stop` for this exact selector if the rule fails; revise only if a larger held-out microbatch or cheaper candidate pruning is desired.

## Runtime And Artifacts

- Wall time: `1.55` sec.
- Peak RSS: `786.8` MB. CUDA was not used.
- Nonfinite/instability count: `0`.
- Summary JSON: `/workspace/research/cycle-loss-validated-updates/results/ablation_step016/C7_loss_validated_digits_step016_summary.json`.
- Ranking CSV: `/workspace/research/cycle-loss-validated-updates/results/ablation_step016/C7_loss_validated_digits_step016_ranking.csv`.
- Policy CSV: `/workspace/research/cycle-loss-validated-updates/results/ablation_step016/C7_loss_validated_digits_step016_policy.csv`.
- JSONL log: `/workspace/research/cycle-loss-validated-updates/results/logs/C7_loss_validated_digits_step016.jsonl`.

## Seed Summaries

- seed `0`: selected AUC `1.7719`, Adam AUC `1.8703`, random AUC `2.0640`, selected final acc `0.7883`.
- seed `1`: selected AUC `1.7474`, Adam AUC `1.8573`, random AUC `1.9918`, selected final acc `0.7409`.
- seed `2`: selected AUC `1.7416`, Adam AUC `1.8601`, random AUC `1.9233`, selected final acc `0.7855`.

## Limitations

- This is a cheap CPU digits probe, not a Fashion-MNIST or GPU benchmark.
- All candidates are normalized to the same parameter update norm, so this tests update direction selection rather than each optimizer's native learning-rate schedule.
- The one-step ranking comparison uses microbatches; it is decision-relevant for the local probe but not enough to claim robust generalization.
