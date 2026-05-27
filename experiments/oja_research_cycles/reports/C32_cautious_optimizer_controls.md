# C32 Cautious Optimizer Controls

## Summary

Decision: **promote_cautious_control**. This cached-task probe tested Cautious Optimizers-style current-gradient/update-alignment masking as a prior-art control, not a novelty claim.
The candidate gate requires >=3% lower early-loss AUC than tuned AdamW on at least 2/3 tasks, no final loss/accuracy harm, no extra persistent state bytes, and no methodology promotion flags. C-AdamW passed on all 3/3 tasks; C-Lion failed on all 3/3 tasks. The C31 methodology audit of the promoted C-AdamW claim emitted **0 caught flags**.

## Method

- Run ID: `C32_cautious_optimizer_controls_20260501T043200Z_pilot`
- Command: `uv run python /workspace/research/cycle-cautious-optimizer-controls/cautious_optimizer_controls_probe.py --device cpu --output-dir /workspace/research/cycle-cautious-optimizer-controls/artifacts/C32_cautious_optimizer_controls_20260501T043200Z_pilot --run-id C32_cautious_optimizer_controls_20260501T043200Z_pilot`
- Device: `cpu`; torch threads: `2`
- Runtime: 17.06 sec
- Tasks: sklearn_digits, mnist, fashion_mnist; seeds: 0, 1, 2
- Budget: 4096 train examples per config, batch 64, eval every 512 examples.
- Model: tiny two-hidden-layer MLP with matched initialization and batch order per task/seed.
- Cautious mask: keep coordinates where proposed update direction and current gradient have positive product; scale kept coordinates by `numel / kept`.
- AdamW and C-AdamW use the same LR/WD grid; Lion and C-Lion use the same Lion grid.
- Prior-art source boundary: Cautious Optimizers arXiv `2411.16085v4` and ICLR 2026 OpenReview `zBPZeRjfgu`; this run treats C-AdamW/C-Lion as required controls, not new methods.

## Commands

```bash
uv run python -m py_compile /workspace/research/cycle-cautious-optimizer-controls/cautious_optimizer_controls_probe.py
```

```bash
uv run python /workspace/research/cycle-cautious-optimizer-controls/cautious_optimizer_controls_probe.py \
  --smoke \
  --device cpu \
  --output-dir /workspace/research/cycle-cautious-optimizer-controls/artifacts/C32_smoke_compile
```

```bash
uv run python /workspace/research/cycle-cautious-optimizer-controls/cautious_optimizer_controls_probe.py \
  --device cpu \
  --output-dir /workspace/research/cycle-cautious-optimizer-controls/artifacts/C32_cautious_optimizer_controls_20260501T043200Z_pilot \
  --run-id C32_cautious_optimizer_controls_20260501T043200Z_pilot
```

```bash
uv run python /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py \
  --normalized-csv /workspace/research/cycle-cautious-optimizer-controls/artifacts/C32_cautious_optimizer_controls_20260501T043200Z_pilot/normalized_methodology.csv \
  --source C32 \
  --out-dir /workspace/research/cycle-cautious-optimizer-controls/artifacts/C32_cautious_optimizer_controls_20260501T043200Z_pilot/methodology_gate
```

```bash
uv run python /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py \
  --normalized-csv /workspace/research/cycle-cautious-optimizer-controls/artifacts/C32_cautious_optimizer_controls_20260501T043200Z_pilot/normalized_all_controls.csv \
  --source C32 \
  --out-dir /workspace/research/cycle-cautious-optimizer-controls/artifacts/C32_cautious_optimizer_controls_20260501T043200Z_pilot/methodology_gate_all_controls
```

## Tuning Budget

| method family | configs |
|---|---:|
| adamw | 8 |
| cautious_adamw | 8 |
| cautious_lion | 8 |
| lion | 8 |
| nesterov | 3 |

## Gate Components

| task | family | best early config | loss gap | acc gap pp | early AUC gap | state ok | mask kept | task pass |
|---|---|---|---:|---:|---:|---:|---:|---:|
| fashion_mnist | cautious_adamw | cautious_adamw_lr0.003_wd0_b10.9_b20.999 | -0.93% | 0.065 | -6.01% | yes | 0.526 | yes |
| mnist | cautious_adamw | cautious_adamw_lr0.003_wd0.01_b10.9_b20.999 | -0.41% | -0.260 | -5.19% | yes | 0.526 | yes |
| sklearn_digits | cautious_adamw | cautious_adamw_lr0.01_wd0_b10.9_b20.999 | -25.43% | 1.486 | -22.03% | yes | 0.515 | yes |
| fashion_mnist | cautious_lion | cautious_lion_lr0.001_wd0.01_b10.9_b20.99 | 17.89% | -3.841 | 17.19% | yes | 0.728 | no |
| mnist | cautious_lion | cautious_lion_lr0.003_wd0_b10.9_b20.99 | 55.03% | -2.018 | 21.73% | yes | 0.684 | no |
| sklearn_digits | cautious_lion | cautious_lion_lr0.003_wd0.01_b10.9_b20.99 | 48.47% | -1.857 | 43.16% | yes | 0.729 | no |

Pass counts: `{"cautious_adamw": 3, "cautious_lion": 0}`. Early-AUC win counts: `{"cautious_adamw": 3, "cautious_lion": 0}`. No-extra-state counts: `{"cautious_adamw": 3, "cautious_lion": 3}`.

## Methodology Gate

The primary C31 gate run used `normalized_methodology.csv`, which contains the promoted claim only: C-AdamW vs tuned AdamW, plus AdamW reference rows. It returned `caught_flag_count=0`, `clear_check_count=6`, `not_available_check_count=2`, and `decision=draft` because the C31 CLI's support-tooling promotion rule is historical-adapter-specific rather than a C32 optimizer-promotion rule.

The broader `normalized_all_controls.csv` keeps C-Lion, Lion, and Nesterov comparator rows for audit. Running C31 on that full comparator table caught four expected flags: final loss+accuracy gate failure, early-AUC harm, same-or-lower-byte dominance, and persistent/transient memory-field caution. These flags are driven by non-promoted controls and do not support a C-Lion/sign-control claim.

## Best Config Metrics

| task | family | optimizer | config | early loss AUC | final loss | final acc | state bytes | mask kept | nonfinite | wall sec |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| fashion_mnist | adamw | adamw | adamw_lr0.01_wd0_b10.9_b20.999 | 0.950620 | 0.666355 | 0.7656 | 946256 | nan | 0 | 0.05 |
| fashion_mnist | cautious_adamw | cautious_adamw | cautious_adamw_lr0.003_wd0_b10.9_b20.999 | 0.893504 | 0.629576 | 0.7767 | 946256 | 0.526 | 0 | 0.06 |
| fashion_mnist | cautious_lion | cautious_lion | cautious_lion_lr0.001_wd0.01_b10.9_b20.99 | 1.114042 | 0.749213 | 0.7376 | 473128 | 0.728 | 0 | 0.06 |
| fashion_mnist | lion | lion | lion_lr0.003_wd0.01_b10.9_b20.99 | 1.008087 | 0.685326 | 0.7575 | 473128 | nan | 0 | 0.04 |
| fashion_mnist | nesterov | nesterov | nesterov_lr0.1_wd0_mom0.9 | 1.219100 | 0.718178 | 0.7327 | 473128 | nan | 0 | 0.04 |
| mnist | adamw | adamw | adamw_lr0.01_wd0.01_b10.9_b20.999 | 0.695229 | 0.371417 | 0.9017 | 946256 | nan | 0 | 0.05 |
| mnist | cautious_adamw | cautious_adamw | cautious_adamw_lr0.003_wd0.01_b10.9_b20.999 | 0.659163 | 0.369897 | 0.8991 | 946256 | 0.526 | 0 | 0.07 |
| mnist | cautious_lion | cautious_lion | cautious_lion_lr0.003_wd0_b10.9_b20.99 | 0.846311 | 0.575791 | 0.8815 | 473128 | 0.684 | 0 | 0.06 |
| mnist | lion | lion | lion_lr0.003_wd0.01_b10.9_b20.99 | 0.812742 | 0.478736 | 0.8857 | 473128 | nan | 0 | 0.04 |
| mnist | nesterov | nesterov | nesterov_lr0.1_wd0_mom0.9 | 1.080199 | 0.443648 | 0.8743 | 473128 | nan | 0 | 0.04 |
| sklearn_digits | adamw | adamw | adamw_lr0.01_wd0.01_b10.9_b20.999 | 0.578106 | 0.208446 | 0.9350 | 132176 | nan | 0 | 0.02 |
| sklearn_digits | cautious_adamw | cautious_adamw | cautious_adamw_lr0.01_wd0_b10.9_b20.999 | 0.450736 | 0.155428 | 0.9499 | 132176 | 0.515 | 0 | 0.03 |
| sklearn_digits | cautious_lion | cautious_lion | cautious_lion_lr0.003_wd0.01_b10.9_b20.99 | 0.827610 | 0.309471 | 0.9164 | 66088 | 0.729 | 0 | 0.03 |
| sklearn_digits | lion | lion | lion_lr0.003_wd0_b10.9_b20.99 | 0.898239 | 0.297130 | 0.9174 | 66088 | nan | 0 | 0.02 |
| sklearn_digits | nesterov | nesterov | nesterov_lr0.1_wd0_mom0.9 | 1.016239 | 0.252202 | 0.9146 | 66088 | nan | 0 | 0.02 |

## Paired Seed Signs Vs Tuned AdamW

Signs use `-` as better for final loss and early AUC, `+` as better for accuracy.

| task | family | loss signs | acc signs | early AUC signs |
|---|---|---:|---:|---:|
| fashion_mnist | cautious_adamw | --+ | ++- | --- |
| fashion_mnist | cautious_lion | +++ | --- | +++ |
| fashion_mnist | lion | -++ | +-- | +++ |
| fashion_mnist | nesterov | ++- | --- | +++ |
| mnist | cautious_adamw | --+ | -+- | --- |
| mnist | cautious_lion | +++ | -+- | +++ |
| mnist | lion | +++ | --- | +++ |
| mnist | nesterov | +++ | --- | +++ |
| sklearn_digits | cautious_adamw | --- | +++ | --- |
| sklearn_digits | cautious_lion | +++ | -0- | +++ |
| sklearn_digits | lion | +++ | -+- | +++ |
| sklearn_digits | nesterov | +-+ | -0- | +++ |

## Artifacts

- `seed_results`: `/workspace/research/cycle-cautious-optimizer-controls/artifacts/C32_cautious_optimizer_controls_20260501T043200Z_pilot/seed_results.csv`
- `eval_curves`: `/workspace/research/cycle-cautious-optimizer-controls/artifacts/C32_cautious_optimizer_controls_20260501T043200Z_pilot/eval_curves.csv`
- `aggregate`: `/workspace/research/cycle-cautious-optimizer-controls/artifacts/C32_cautious_optimizer_controls_20260501T043200Z_pilot/aggregate.csv`
- `gate`: `/workspace/research/cycle-cautious-optimizer-controls/artifacts/C32_cautious_optimizer_controls_20260501T043200Z_pilot/gate.csv`
- `seed_pairs`: `/workspace/research/cycle-cautious-optimizer-controls/artifacts/C32_cautious_optimizer_controls_20260501T043200Z_pilot/seed_pairs.csv`
- `normalized_methodology`: `/workspace/research/cycle-cautious-optimizer-controls/artifacts/C32_cautious_optimizer_controls_20260501T043200Z_pilot/normalized_methodology.csv`
- `normalized_all_controls`: `/workspace/research/cycle-cautious-optimizer-controls/artifacts/C32_cautious_optimizer_controls_20260501T043200Z_pilot/normalized_all_controls.csv`
- `methodology_gate`: `/workspace/research/cycle-cautious-optimizer-controls/artifacts/C32_cautious_optimizer_controls_20260501T043200Z_pilot/methodology_gate/summary.json`
- `methodology_gate_all_controls`: `/workspace/research/cycle-cautious-optimizer-controls/artifacts/C32_cautious_optimizer_controls_20260501T043200Z_pilot/methodology_gate_all_controls/summary.json`
- `summary`: `/workspace/research/cycle-cautious-optimizer-controls/artifacts/C32_cautious_optimizer_controls_20260501T043200Z_pilot/summary.json`
- `events`: `/workspace/research/cycle-cautious-optimizer-controls/artifacts/C32_cautious_optimizer_controls_20260501T043200Z_pilot/events.jsonl`
- `report`: `/workspace/reports/C32_cautious_optimizer_controls.md`

## Negative And Null Findings

- C-Lion did not pass any task. Its early-loss AUC was worse than tuned AdamW by 17.19% on Fashion-MNIST, 21.73% on MNIST, and 43.16% on sklearn digits.
- The sign/Lion and Nesterov controls were useful as guards but did not beat tuned AdamW on the C32 gate.
- C-AdamW final-loss seed signs were mixed on Fashion-MNIST and MNIST (`--+`), even though mean final loss passed and early-AUC signs were consistently favorable (`---`) on all three tasks.

## Limitations

- This is a small cached-task MLP probe, not a reproduction of the paper's LLM/MAE settings.
- The C-Lion implementation is a compact LionW-style local control matching the sign-update structure, not a full external package run.
- AdamW is tuned over a compact fixed grid; wider LR/WD grids could change the early-AUC reference.
- The mask implementation adds no persistent tensors, but this script does not profile extra transient elementwise workspace beyond an upper-bound field.
- Single-process deterministic runs do not establish large-model throughput or distributed behavior.
- The C31 methodology CLI does not ingest C32 seed-pair sidecars through `--normalized-csv`; seed signs are reported in `seed_pairs.csv` and this report instead.
