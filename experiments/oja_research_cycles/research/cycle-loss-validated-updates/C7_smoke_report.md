# C7 Loss-Validated Update Selection Probe

Run ID: `C7_loss_validated_smoke`

## Setup

- Task: test whether held-out microbatch shadow loss ranks same-norm update families well enough to select useful updates.
- Dataset/model: local `sklearn_digits`, tiny 2-hidden-layer MLP, seeds `0`.
- Device: `cpu`; step norm `0.08`; steps per seed `2`; batch `64`; shadow batch `64`.
- Candidates: `adam, diag_adam, full_grad, lowrank_svd, random_subspace, sign, momentum, polar_momentum`.
- Method: compute candidate directions from one train batch, evaluate same-norm apply/revert deltas on a shadow held-out microbatch, compare the ranking to apply/revert actual held-out and next-train microbatches, then train shadow-selected / always-Adam / random trajectories.

## Metrics

- Shadow vs actual held-out Kendall tau: `0.0385` +/- `0.0385`.
- Shadow vs actual held-out Spearman rho: `0.0235` +/- `0.0479`.
- Shadow vs next-train Kendall tau: `1.0000` +/- `0.0000`.
- Selected eval-loss AUC: `2.2942`; always-Adam AUC: `2.2955`; random AUC: `2.2973`.
- Selected vs Adam AUC improvement: `0.06%`.
- Selected final eval loss / acc: `2.2871` / `0.2033`.
- Always-Adam final eval loss / acc: `2.2902` / `0.1421`.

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

- Decision rule: Kendall tau >= 0.5 and selected update improves early-loss AUC by >= 3% vs always-Adam.
- Result: `FAIL`.
- Recommendation: `stop` for this exact selector if the rule fails; revise only if a larger held-out microbatch or cheaper candidate pruning is desired.

## Runtime And Artifacts

- Wall time: `0.62` sec.
- Peak RSS: `784.1` MB. CUDA was not used.
- Nonfinite/instability count: `0`.
- Summary JSON: `/workspace/research/cycle-loss-validated-updates/results/smoke/C7_loss_validated_smoke_summary.json`.
- Ranking CSV: `/workspace/research/cycle-loss-validated-updates/results/smoke/C7_loss_validated_smoke_ranking.csv`.
- Policy CSV: `/workspace/research/cycle-loss-validated-updates/results/smoke/C7_loss_validated_smoke_policy.csv`.
- JSONL log: `/workspace/research/cycle-loss-validated-updates/results/logs/C7_loss_validated_smoke.jsonl`.

## Seed Summaries

- seed `0`: selected AUC `2.2942`, Adam AUC `2.2955`, random AUC `2.2973`, selected final acc `0.2033`.

## Limitations

- This is a cheap CPU digits probe, not a Fashion-MNIST or GPU benchmark.
- All candidates are normalized to the same parameter update norm, so this tests update direction selection rather than each optimizer's native learning-rate schedule.
- The one-step ranking comparison uses microbatches; it is decision-relevant for the local probe but not enough to claim robust generalization.
