# C7 Loss-Validated Update Selection Probe

Run ID: `C7_loss_validated_digits_step004`

## Setup

- Task: test whether held-out microbatch shadow loss ranks same-norm update families well enough to select useful updates.
- Dataset/model: local `sklearn_digits`, tiny 2-hidden-layer MLP, seeds `0,1,2`.
- Device: `cpu`; step norm `0.04`; steps per seed `30`; batch `64`; shadow batch `64`.
- Candidates: `adam, diag_adam, full_grad, lowrank_svd, random_subspace, sign, momentum, polar_momentum`.
- Method: compute candidate directions from one train batch, evaluate same-norm apply/revert deltas on a shadow held-out microbatch, compare the ranking to apply/revert actual held-out and next-train microbatches, then train shadow-selected / always-Adam / random trajectories.

## Metrics

- Shadow vs actual held-out Kendall tau: `0.6354` +/- `0.3091`.
- Shadow vs actual held-out Spearman rho: `0.7012` +/- `0.3423`.
- Shadow vs next-train Kendall tau: `0.6519` +/- `0.3158`.
- Selected eval-loss AUC: `2.2244`; always-Adam AUC: `2.2403`; random AUC: `2.2557`.
- Selected vs Adam AUC improvement: `0.71%`.
- Selected final eval loss / acc: `2.1130` / `0.5023`.
- Always-Adam final eval loss / acc: `2.1567` / `0.3928`.

## Shadow Selection Frequencies

- `adam`: `4.4%`
- `diag_adam`: `0.0%`
- `full_grad`: `16.7%`
- `lowrank_svd`: `0.0%`
- `random_subspace`: `0.0%`
- `sign`: `0.0%`
- `momentum`: `78.9%`
- `polar_momentum`: `0.0%`

## Decision

- Decision rule: Kendall tau >= 0.5 and selected update improves early-loss AUC by >= 3% vs always-Adam.
- Result: `FAIL`.
- Recommendation: `stop` for this exact selector if the rule fails; revise only if a larger held-out microbatch or cheaper candidate pruning is desired.

## Runtime And Artifacts

- Wall time: `1.66` sec.
- Peak RSS: `786.7` MB. CUDA was not used.
- Nonfinite/instability count: `0`.
- Summary JSON: `/workspace/research/cycle-loss-validated-updates/results/ablation_step004/C7_loss_validated_digits_step004_summary.json`.
- Ranking CSV: `/workspace/research/cycle-loss-validated-updates/results/ablation_step004/C7_loss_validated_digits_step004_ranking.csv`.
- Policy CSV: `/workspace/research/cycle-loss-validated-updates/results/ablation_step004/C7_loss_validated_digits_step004_policy.csv`.
- JSONL log: `/workspace/research/cycle-loss-validated-updates/results/logs/C7_loss_validated_digits_step004.jsonl`.

## Seed Summaries

- seed `0`: selected AUC `2.2253`, Adam AUC `2.2420`, random AUC `2.2633`, selected final acc `0.4540`.
- seed `1`: selected AUC `2.2247`, Adam AUC `2.2397`, random AUC `2.2573`, selected final acc `0.5348`.
- seed `2`: selected AUC `2.2232`, Adam AUC `2.2391`, random AUC `2.2465`, selected final acc `0.5181`.

## Limitations

- This is a cheap CPU digits probe, not a Fashion-MNIST or GPU benchmark.
- All candidates are normalized to the same parameter update norm, so this tests update direction selection rather than each optimizer's native learning-rate schedule.
- The one-step ranking comparison uses microbatches; it is decision-relevant for the local probe but not enough to claim robust generalization.
