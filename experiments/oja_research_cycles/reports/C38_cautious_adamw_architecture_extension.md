# C38 Cautious AdamW Architecture Extension

## Summary

Decision: **confirm_cautious_adamw_architecture_extension**. This cached-task probe retested C-AdamW beyond the C32/C35 MLP setting using tiny CNNs on MNIST and Fashion-MNIST plus sklearn digits MLP continuity.
The architecture-extension gate requires >=3% lower early-loss AUC than tuned AdamW on at least 2/3 evaluated cells, no final loss/accuracy harm, no extra persistent state bytes, stable seed signs or a bounded exception, and clean C31 methodology flags on the promoted claim. C-AdamW passed all 3/3 evaluated cells, including both non-MLP CNN cells, with stable seed signs and `caught_flag_count=0` on the promoted-claim C31 audit.

## Changed Files

- `/workspace/research/cycle-cautious-adamw-architecture-extension/cautious_adamw_architecture_extension_probe.py`
- `/workspace/reports/C38_cautious_adamw_architecture_extension.md`
- `/workspace/research/cycle-cautious-adamw-architecture-extension/artifacts/C38_smoke_compile/`
- `/workspace/research/cycle-cautious-adamw-architecture-extension/artifacts/C38_cautious_adamw_architecture_extension_20260501T044200Z_pilot/`

## Method

- Run ID: `C38_cautious_adamw_architecture_extension_20260501T044200Z_pilot`
- Command: `uv run python /workspace/research/cycle-cautious-adamw-architecture-extension/cautious_adamw_architecture_extension_probe.py --device cpu --output-dir /workspace/research/cycle-cautious-adamw-architecture-extension/artifacts/C38_cautious_adamw_architecture_extension_20260501T044200Z_pilot --run-id C38_cautious_adamw_architecture_extension_20260501T044200Z_pilot`
- Device: `cpu`; torch threads: `2`
- Runtime: 141.73 sec
- Tasks: sklearn_digits, mnist, fashion_mnist; seeds: 0, 1, 2, 3, 4
- Budget: 4096 train examples per config, batch 64, eval every 512 examples.
- Conservative extension: tiny CNN for cached MNIST and Fashion-MNIST; sklearn digits keeps the tiny MLP continuity cell.
- Models use matched initialization and batch order per task/seed.
- Cautious mask: keep coordinates where proposed update direction and current gradient have positive product; scale kept coordinates by `numel / kept`.
- AdamW and C-AdamW use the same LR/WD grid; Lion and C-Lion use the same Lion grid; Nesterov is included as a momentum guard.
- Prior-art source boundary: Cautious Optimizers arXiv `2411.16085v4` and ICLR 2026 OpenReview `zBPZeRjfgu`; this run treats C-AdamW as a prior-art control, not a novelty claim.

## Commands

```bash
uv run python -m py_compile /workspace/research/cycle-cautious-adamw-architecture-extension/cautious_adamw_architecture_extension_probe.py
```

```bash
uv run python /workspace/research/cycle-cautious-adamw-architecture-extension/cautious_adamw_architecture_extension_probe.py \
  --smoke \
  --device cpu \
  --output-dir /workspace/research/cycle-cautious-adamw-architecture-extension/artifacts/C38_smoke_compile
```

```bash
uv run python /workspace/research/cycle-cautious-adamw-architecture-extension/cautious_adamw_architecture_extension_probe.py \
  --device cpu \
  --output-dir /workspace/research/cycle-cautious-adamw-architecture-extension/artifacts/C38_cautious_adamw_architecture_extension_20260501T044200Z_pilot \
  --run-id C38_cautious_adamw_architecture_extension_20260501T044200Z_pilot
```

```bash
uv run python /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py \
  --normalized-csv /workspace/research/cycle-cautious-adamw-architecture-extension/artifacts/C38_cautious_adamw_architecture_extension_20260501T044200Z_pilot/normalized_methodology.csv \
  --source C38 \
  --out-dir /workspace/research/cycle-cautious-adamw-architecture-extension/artifacts/C38_cautious_adamw_architecture_extension_20260501T044200Z_pilot/methodology_gate
```

```bash
uv run python /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py \
  --normalized-csv /workspace/research/cycle-cautious-adamw-architecture-extension/artifacts/C38_cautious_adamw_architecture_extension_20260501T044200Z_pilot/normalized_all_controls.csv \
  --source C38 \
  --out-dir /workspace/research/cycle-cautious-adamw-architecture-extension/artifacts/C38_cautious_adamw_architecture_extension_20260501T044200Z_pilot/methodology_gate_all_controls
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

| task | arch | family | best early config | loss gap | acc gap pp | early AUC gap | state ok | mask kept | task pass |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| fashion_mnist | tiny_cnn | cautious_adamw | cautious_adamw_lr0.01_wd0_b10.9_b20.999 | -4.87% | 1.465 | -9.33% | yes | 0.622 | yes |
| mnist | tiny_cnn | cautious_adamw | cautious_adamw_lr0.01_wd0_b10.9_b20.999 | -26.99% | 4.922 | -16.89% | yes | 0.613 | yes |
| sklearn_digits | tiny_mlp | cautious_adamw | cautious_adamw_lr0.01_wd0_b10.9_b20.999 | -21.08% | 1.727 | -22.27% | yes | 0.526 | yes |
| fashion_mnist | tiny_cnn | cautious_lion | cautious_lion_lr0.003_wd0.01_b10.9_b20.99 | 14.70% | -5.039 | 19.62% | yes | 0.827 | no |
| mnist | tiny_cnn | cautious_lion | cautious_lion_lr0.003_wd0_b10.9_b20.99 | 75.14% | -12.344 | 39.55% | yes | 0.837 | no |
| sklearn_digits | tiny_mlp | cautious_lion | cautious_lion_lr0.003_wd0.01_b10.9_b20.99 | 34.82% | -0.947 | 41.95% | yes | 0.734 | no |

Pass counts: `{"cautious_adamw": 3, "cautious_lion": 0}`. Early-AUC win counts: `{"cautious_adamw": 3, "cautious_lion": 0}`. No-extra-state counts: `{"cautious_adamw": 3, "cautious_lion": 3}`.

## Methodology Gate

The primary C31 run used `normalized_methodology.csv`, which contains the promoted C-AdamW claim rows and AdamW references. It returned `caught_flag_count=0`, `clear_check_count=6`, `not_available_check_count=2`, and `normalized_rows=6`. The C31 `decision=draft` is expected because that CLI's promotion rule is for support-tooling historical adapters, not C38 optimizer promotion.

The broader `normalized_all_controls.csv` keeps C-Lion, Lion, and Nesterov rows for audit. Running C31 on that full table caught four expected flags: `final loss+accuracy AND gate`, `same-or-lower-byte dominance`, `early-AUC harm`, and `persistent/transient memory fields`. These are driven by failed guard controls and the generic transient-memory caution, not by the promoted C-AdamW claim.

## Best Config Metrics

| task | arch | family | optimizer | config | early loss AUC | final loss | final acc | state bytes | mask kept | nonfinite | wall sec |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| fashion_mnist | tiny_cnn | adamw | adamw | adamw_lr0.01_wd0.01_b10.9_b20.999 | 1.142330 | 0.792641 | 0.7057 | 30544 | nan | 0 | 0.38 |
| fashion_mnist | tiny_cnn | cautious_adamw | cautious_adamw | cautious_adamw_lr0.01_wd0_b10.9_b20.999 | 1.035806 | 0.753287 | 0.7219 | 30544 | 0.622 | 0 | 0.39 |
| fashion_mnist | tiny_cnn | cautious_lion | cautious_lion | cautious_lion_lr0.003_wd0.01_b10.9_b20.99 | 1.366435 | 0.908199 | 0.6568 | 15272 | 0.827 | 0 | 0.39 |
| fashion_mnist | tiny_cnn | lion | lion | lion_lr0.003_wd0_b10.9_b20.99 | 1.372693 | 0.973449 | 0.6258 | 15272 | nan | 0 | 0.38 |
| fashion_mnist | tiny_cnn | nesterov | nesterov | nesterov_lr0.1_wd0_mom0.9 | 1.494103 | 0.886664 | 0.6545 | 15272 | nan | 0 | 0.36 |
| mnist | tiny_cnn | adamw | adamw | adamw_lr0.01_wd0_b10.9_b20.999 | 1.102551 | 0.483656 | 0.8486 | 30544 | nan | 0 | 0.36 |
| mnist | tiny_cnn | cautious_adamw | cautious_adamw | cautious_adamw_lr0.01_wd0_b10.9_b20.999 | 0.916323 | 0.353102 | 0.8979 | 30544 | 0.613 | 0 | 0.37 |
| mnist | tiny_cnn | cautious_lion | cautious_lion | cautious_lion_lr0.003_wd0_b10.9_b20.99 | 1.538617 | 0.847072 | 0.7252 | 15272 | 0.837 | 0 | 0.37 |
| mnist | tiny_cnn | lion | lion | lion_lr0.003_wd0_b10.9_b20.99 | 1.532727 | 0.872865 | 0.7346 | 15272 | nan | 0 | 0.36 |
| mnist | tiny_cnn | nesterov | nesterov | nesterov_lr0.1_wd0_mom0.9 | 1.829805 | 0.874311 | 0.7316 | 15272 | nan | 0 | 0.35 |
| sklearn_digits | tiny_mlp | adamw | adamw | adamw_lr0.01_wd0_b10.9_b20.999 | 0.593177 | 0.223499 | 0.9298 | 132176 | nan | 0 | 0.02 |
| sklearn_digits | tiny_mlp | cautious_adamw | cautious_adamw | cautious_adamw_lr0.01_wd0_b10.9_b20.999 | 0.461051 | 0.176376 | 0.9471 | 132176 | 0.526 | 0 | 0.03 |
| sklearn_digits | tiny_mlp | cautious_lion | cautious_lion | cautious_lion_lr0.003_wd0.01_b10.9_b20.99 | 0.841995 | 0.301318 | 0.9203 | 66088 | 0.734 | 0 | 0.03 |
| sklearn_digits | tiny_mlp | lion | lion | lion_lr0.003_wd0_b10.9_b20.99 | 0.914108 | 0.315458 | 0.9159 | 66088 | nan | 0 | 0.02 |
| sklearn_digits | tiny_mlp | nesterov | nesterov | nesterov_lr0.1_wd0_mom0.9 | 1.051349 | 0.250296 | 0.9170 | 66088 | nan | 0 | 0.02 |

## Paired Seed Signs Vs Tuned AdamW

Signs use `-` as better for final loss and early AUC, `+` as better for accuracy.

| task | arch | family | loss signs | acc signs | early AUC signs |
|---|---|---|---:|---:|---:|
| fashion_mnist | tiny_cnn | cautious_adamw | ----- | +++++ | ----- |
| fashion_mnist | tiny_cnn | cautious_lion | +++++ | ----- | +++++ |
| fashion_mnist | tiny_cnn | lion | +++++ | ----- | +++++ |
| fashion_mnist | tiny_cnn | nesterov | +++++ | ----- | +++++ |
| mnist | tiny_cnn | cautious_adamw | ----- | +++++ | ----- |
| mnist | tiny_cnn | cautious_lion | +++++ | ----- | +++++ |
| mnist | tiny_cnn | lion | +++++ | ----- | +++++ |
| mnist | tiny_cnn | nesterov | +++++ | ---+- | +++++ |
| sklearn_digits | tiny_mlp | cautious_adamw | ----- | +++++ | ----- |
| sklearn_digits | tiny_mlp | cautious_lion | ++++- | -+--+ | +++++ |
| sklearn_digits | tiny_mlp | lion | +++++ | -+--0 | +++++ |
| sklearn_digits | tiny_mlp | nesterov | +-++- | -+--+ | +++++ |

## Artifacts

- `seed_results`: `/workspace/research/cycle-cautious-adamw-architecture-extension/artifacts/C38_cautious_adamw_architecture_extension_20260501T044200Z_pilot/seed_results.csv`
- `eval_curves`: `/workspace/research/cycle-cautious-adamw-architecture-extension/artifacts/C38_cautious_adamw_architecture_extension_20260501T044200Z_pilot/eval_curves.csv`
- `aggregate`: `/workspace/research/cycle-cautious-adamw-architecture-extension/artifacts/C38_cautious_adamw_architecture_extension_20260501T044200Z_pilot/aggregate.csv`
- `gate`: `/workspace/research/cycle-cautious-adamw-architecture-extension/artifacts/C38_cautious_adamw_architecture_extension_20260501T044200Z_pilot/gate.csv`
- `seed_pairs`: `/workspace/research/cycle-cautious-adamw-architecture-extension/artifacts/C38_cautious_adamw_architecture_extension_20260501T044200Z_pilot/seed_pairs.csv`
- `normalized_methodology`: `/workspace/research/cycle-cautious-adamw-architecture-extension/artifacts/C38_cautious_adamw_architecture_extension_20260501T044200Z_pilot/normalized_methodology.csv`
- `normalized_all_controls`: `/workspace/research/cycle-cautious-adamw-architecture-extension/artifacts/C38_cautious_adamw_architecture_extension_20260501T044200Z_pilot/normalized_all_controls.csv`
- `methodology_gate`: `/workspace/research/cycle-cautious-adamw-architecture-extension/artifacts/C38_cautious_adamw_architecture_extension_20260501T044200Z_pilot/methodology_gate/summary.json`
- `methodology_gate_all_controls`: `/workspace/research/cycle-cautious-adamw-architecture-extension/artifacts/C38_cautious_adamw_architecture_extension_20260501T044200Z_pilot/methodology_gate_all_controls/summary.json`
- `summary`: `/workspace/research/cycle-cautious-adamw-architecture-extension/artifacts/C38_cautious_adamw_architecture_extension_20260501T044200Z_pilot/summary.json`
- `events`: `/workspace/research/cycle-cautious-adamw-architecture-extension/artifacts/C38_cautious_adamw_architecture_extension_20260501T044200Z_pilot/events.jsonl`
- `report`: `/workspace/reports/C38_cautious_adamw_architecture_extension.md`

## Negative And Null Findings

- C-Lion failed all 3/3 cells. Its early-loss AUC was worse than tuned AdamW by 19.62% on Fashion-MNIST CNN, 39.55% on MNIST CNN, and 41.95% on sklearn digits MLP.
- Lion and Nesterov guards did not beat tuned AdamW and are the main sources of full-table C31 warnings.
- No bounded exception was needed for C-AdamW in C38: final loss, final accuracy, early AUC, persistent state, and seed signs all passed on the promoted cells.

## Limitations

- This is a small cached-task probe, not a reproduction of the paper's LLM/MAE settings.
- The C-Lion implementation is a compact LionW-style local control matching the sign-update structure, not a full external package run.
- AdamW is tuned over a compact fixed grid; wider LR/WD grids could change the early-AUC reference.
- The mask implementation adds no persistent tensors, but this script does not profile extra transient elementwise workspace beyond an upper-bound field.
- Single-process deterministic runs do not establish large-model throughput or distributed behavior.
- The non-MLP extension covers small CNNs on cached image datasets only; it still does not establish behavior for transformers, larger CNNs, larger datasets, or long training schedules.
