# C7 Loss-Validated Update Selection Probe

Run ID: `C7_fixed_baseline_norm016_10seed`

## Summary

Fixed-baseline confirmation was run with the gate norm predeclared at `0.16` and seeds `0-9`. The selector retained ranking signal and still beat always-Adam by `+5.07%` eval-loss AUC, but it did not beat the best simple fixed baseline. Always-momentum had lower eval-loss AUC (`1.7516`) than shadow-selected (`1.7853`), so selected-vs-best-fixed AUC was `-1.93%`, below the required `+3%` margin. Final loss also harmed vs always-momentum (`1.0094` vs `0.9548`), although final accuracy was slightly higher (`0.7699` vs `0.7624`).

Recommendation: `stop C7` under the strict fixed-baseline rule. The result supports the critic's concern that the apparent norm `0.16` gain is mostly recoverable by a simple fixed momentum direction, not by loss-validated selection.

## Changed Paths

- `/workspace/research/cycle-loss-validated-updates/loss_validated_update_probe.py`
- `/workspace/research/cycle-loss-validated-updates/results/fixed_baseline_smoke/`
- `/workspace/research/cycle-loss-validated-updates/results/fixed_baseline_norm016_10seed/`
- `/workspace/research/cycle-loss-validated-updates/results/logs/C7_fixed_baseline_smoke_norm016.jsonl`
- `/workspace/research/cycle-loss-validated-updates/results/logs/C7_fixed_baseline_norm016_10seed.jsonl`
- `/workspace/research/cycle-loss-validated-updates/C7_fixed_baseline_smoke.md`
- `/workspace/reports/C7_loss_validated_updates.md`

No git operations were run. `/workspace/QUEUE.md` and portfolio files were not edited.

## Commands Run

```bash
uv run --with torch --with scikit-learn --with numpy python -m py_compile /workspace/research/cycle-loss-validated-updates/loss_validated_update_probe.py

uv run --with torch --with scikit-learn --with numpy python /workspace/research/cycle-loss-validated-updates/loss_validated_update_probe.py --seeds 0 --steps 2 --step-norm 0.16 --output-dir /workspace/research/cycle-loss-validated-updates/results/fixed_baseline_smoke --run-id C7_fixed_baseline_smoke_norm016 --report-path /workspace/research/cycle-loss-validated-updates/C7_fixed_baseline_smoke.md

uv run --with torch --with scikit-learn --with numpy python /workspace/research/cycle-loss-validated-updates/loss_validated_update_probe.py --seeds 0,1,2,3,4,5,6,7,8,9 --steps 30 --step-norm 0.16 --output-dir /workspace/research/cycle-loss-validated-updates/results/fixed_baseline_norm016_10seed --run-id C7_fixed_baseline_norm016_10seed --report-path /workspace/reports/C7_loss_validated_updates.md
```

Seeds `0-9` completed. The full confirmation took `5.59` seconds on CPU, so no seed reduction was needed.

## Setup

- Task: test whether held-out microbatch shadow loss ranks same-norm update families well enough to select useful updates.
- Dataset/model: local `sklearn_digits`, tiny 2-hidden-layer MLP, seeds `0,1,2,3,4,5,6,7,8,9`.
- Device: `cpu`; step norm `0.16`; steps per seed `30`; batch `64`; shadow batch `64`.
- Candidates: `adam, diag_adam, full_grad, lowrank_svd, random_subspace, sign, momentum, polar_momentum`.
- Policies: `shadow_selected, always_adam, always_full_grad, always_momentum, fixed_mix_full_momentum, random_selector`.
- Fixed mixture baseline: `fixed_mix_full_momentum` selects `full_grad` every fifth step and `momentum` otherwise.
- Method: compute candidate directions from one train batch, evaluate same-norm apply/revert deltas on a shadow held-out microbatch for the selector, compare the selector ranking to apply/revert actual held-out and next-train microbatches, then train selected, fixed-baseline, mixture, and random-selector trajectories.

## Metrics

- Shadow vs actual held-out Kendall tau: `0.6037` +/- `0.3309`.
- Shadow vs actual held-out Spearman rho: `0.6760` +/- `0.3487`.
- Shadow vs next-train Kendall tau: `0.6439` +/- `0.3080`.
- Selected eval-loss AUC: `1.7853`; best fixed baseline `always_momentum` AUC: `1.7516`.
- Fixed AUCs: always-Adam `1.8807`, always-full-gradient `1.9170`, always-momentum `1.7516`, fixed mixture `1.7825`.
- Random-selector AUC: `2.0189`.
- Selected vs best fixed AUC improvement: `-1.93%`.
- Selected vs Adam AUC improvement: `5.07%`.
- Selected final eval loss / acc: `1.0094` / `0.7699`.
- Best fixed final eval loss / acc: `0.9548` / `0.7624`.
- No-final-harm checks vs best fixed: loss `False`, accuracy `True`.

## Shadow Selection Frequencies

- `adam`: `4.0%`
- `diag_adam`: `0.3%`
- `full_grad`: `24.0%`
- `lowrank_svd`: `0.3%`
- `random_subspace`: `0.0%`
- `sign`: `0.3%`
- `momentum`: `71.0%`
- `polar_momentum`: `0.0%`

## Decision

- Decision rule: continue only if selected update beats the best fixed baseline by >= 3% eval-loss AUC, has no final loss/accuracy harm, and the gain is not just choosing one fixed policy.
- Result: `FAIL`.
- Recommendation: `stop` under the strict fixed-baseline gate.

## Runtime And Artifacts

- Wall time: `5.59` sec.
- Peak RSS: `792.7` MB. CUDA was not used.
- Nonfinite/instability count: `0`.
- Selector extra cost: `8` shadow apply/revert evals per step; ranking audit adds `16` evals per step; selector plus audit total `7200` evals.
- Summary JSON: `/workspace/research/cycle-loss-validated-updates/results/fixed_baseline_norm016_10seed/C7_fixed_baseline_norm016_10seed_summary.json`.
- Ranking CSV: `/workspace/research/cycle-loss-validated-updates/results/fixed_baseline_norm016_10seed/C7_fixed_baseline_norm016_10seed_ranking.csv`.
- Policy CSV: `/workspace/research/cycle-loss-validated-updates/results/fixed_baseline_norm016_10seed/C7_fixed_baseline_norm016_10seed_policy.csv`.
- JSONL log: `/workspace/research/cycle-loss-validated-updates/results/logs/C7_fixed_baseline_norm016_10seed.jsonl`.

## Seed Summaries

- seed `0`: selected AUC `1.7719`, best fixed `always_momentum` AUC `1.7385`, random-selector AUC `2.0403`, selected final acc `0.7883`.
- seed `1`: selected AUC `1.7474`, best fixed `always_momentum` AUC `1.7300`, random-selector AUC `2.0068`, selected final acc `0.7409`.
- seed `2`: selected AUC `1.7416`, best fixed `always_momentum` AUC `1.7145`, random-selector AUC `2.0380`, selected final acc `0.7855`.
- seed `3`: selected AUC `1.8649`, best fixed `always_momentum` AUC `1.8111`, random-selector AUC `2.0801`, selected final acc `0.6657`.
- seed `4`: selected AUC `1.7931`, best fixed `always_momentum` AUC `1.7628`, random-selector AUC `2.0303`, selected final acc `0.7772`.
- seed `5`: selected AUC `1.8035`, best fixed `always_momentum` AUC `1.7633`, random-selector AUC `2.0421`, selected final acc `0.7855`.
- seed `6`: selected AUC `1.7379`, best fixed `always_momentum` AUC `1.6921`, random-selector AUC `1.9305`, selected final acc `0.8050`.
- seed `7`: selected AUC `1.8015`, best fixed `always_momentum` AUC `1.7687`, random-selector AUC `2.0354`, selected final acc `0.8078`.
- seed `8`: selected AUC `1.7532`, best fixed `always_momentum` AUC `1.7185`, random-selector AUC `1.9708`, selected final acc `0.7799`.
- seed `9`: selected AUC `1.8384`, best fixed `always_momentum` AUC `1.8161`, random-selector AUC `2.0145`, selected final acc `0.7632`.

## Limitations

- This is a cheap CPU digits probe, not a Fashion-MNIST or GPU benchmark.
- All candidates are normalized to the same parameter update norm, so this tests update direction selection rather than each optimizer's native learning-rate schedule.
- The one-step ranking comparison uses microbatches; it is decision-relevant for the local probe but not enough to claim robust generalization.
