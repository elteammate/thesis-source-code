# C7 Loss-Validated Update Selection Probe

Run ID: `C7_loss_validated_digits_shadow128`

## Setup

- Task: test whether held-out microbatch shadow loss ranks same-norm update families well enough to select useful updates.
- Dataset/model: local `sklearn_digits`, tiny 2-hidden-layer MLP, seeds `0,1,2`.
- Device: `cpu`; step norm `0.08`; steps per seed `30`; batch `64`; shadow batch `128`.
- Candidates: `adam, diag_adam, full_grad, lowrank_svd, random_subspace, sign, momentum, polar_momentum`.
- Method: compute candidate directions from one train batch, evaluate same-norm apply/revert deltas on a shadow held-out microbatch, compare the ranking to apply/revert actual held-out and next-train microbatches, then train shadow-selected / always-Adam / random trajectories.

## Metrics

- Shadow vs actual held-out Kendall tau: `0.6957` +/- `0.2664`.
- Shadow vs actual held-out Spearman rho: `0.7742` +/- `0.2659`.
- Shadow vs next-train Kendall tau: `0.7452` +/- `0.2454`.
- Selected eval-loss AUC: `2.0972`; always-Adam AUC: `2.1448`; random AUC: `2.1892`.
- Selected vs Adam AUC improvement: `2.22%`.
- Selected final eval loss / acc: `1.7613` / `0.6323`.
- Always-Adam final eval loss / acc: `1.8985` / `0.6695`.

## Shadow Selection Frequencies

- `adam`: `1.1%`
- `diag_adam`: `0.0%`
- `full_grad`: `21.1%`
- `lowrank_svd`: `0.0%`
- `random_subspace`: `0.0%`
- `sign`: `0.0%`
- `momentum`: `77.8%`
- `polar_momentum`: `0.0%`

## Decision

- Decision rule: Kendall tau >= 0.5 and selected update improves early-loss AUC by >= 3% vs always-Adam.
- Result: `FAIL`.
- Recommendation: `stop` for this exact selector if the rule fails; revise only if a larger held-out microbatch or cheaper candidate pruning is desired.

## Runtime And Artifacts

- Wall time: `1.58` sec.
- Peak RSS: `785.4` MB. CUDA was not used.
- Nonfinite/instability count: `0`.
- Summary JSON: `/workspace/research/cycle-loss-validated-updates/results/ablation_shadow128/C7_loss_validated_digits_shadow128_summary.json`.
- Ranking CSV: `/workspace/research/cycle-loss-validated-updates/results/ablation_shadow128/C7_loss_validated_digits_shadow128_ranking.csv`.
- Policy CSV: `/workspace/research/cycle-loss-validated-updates/results/ablation_shadow128/C7_loss_validated_digits_shadow128_policy.csv`.
- JSONL log: `/workspace/research/cycle-loss-validated-updates/results/logs/C7_loss_validated_digits_shadow128.jsonl`.

## Seed Summaries

- seed `0`: selected AUC `2.1035`, Adam AUC `2.1502`, random AUC `2.2141`, selected final acc `0.6240`.
- seed `1`: selected AUC `2.0998`, Adam AUC `2.1404`, random AUC `2.1879`, selected final acc `0.6546`.
- seed `2`: selected AUC `2.0881`, Adam AUC `2.1440`, random AUC `2.1658`, selected final acc `0.6184`.

## Limitations

- This is a cheap CPU digits probe, not a Fashion-MNIST or GPU benchmark.
- All candidates are normalized to the same parameter update norm, so this tests update direction selection rather than each optimizer's native learning-rate schedule.
- The one-step ranking comparison uses microbatches; it is decision-relevant for the local probe but not enough to claim robust generalization.
