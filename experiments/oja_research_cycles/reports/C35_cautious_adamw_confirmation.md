# C35 Cautious AdamW Confirmation

## Summary

Decision: **confirm_cautious_adamw_control**. This cached-task confirmation retested C-AdamW after the C32 pilot using a broader 8192-example, 5-seed budget.
The confirmation gate requires >=3% lower early-loss AUC than tuned AdamW on at least 2/3 tasks, no final loss/accuracy harm, no extra persistent state bytes, stable seed signs or a bounded exception, and clean C31 methodology flags on the promoted claim. C-AdamW passed Fashion-MNIST and MNIST, kept an early-AUC win on sklearn digits but missed the final-loss no-harm threshold there, and the promoted 2-task C31 methodology audit emitted **0 caught flags**.

## Changed Files

- `/workspace/research/cycle-cautious-adamw-confirmation/cautious_adamw_confirmation_probe.py`
- `/workspace/reports/C35_cautious_adamw_confirmation.md`
- `/workspace/research/cycle-cautious-adamw-confirmation/artifacts/C35_smoke_compile/`
- `/workspace/research/cycle-cautious-adamw-confirmation/artifacts/C35_cautious_adamw_confirmation_20260501T043600Z_pilot/`

## Method

- Run ID: `C35_cautious_adamw_confirmation_20260501T043600Z_pilot`
- Command: `uv run python /workspace/research/cycle-cautious-adamw-confirmation/cautious_adamw_confirmation_probe.py --device cpu --output-dir /workspace/research/cycle-cautious-adamw-confirmation/artifacts/C35_cautious_adamw_confirmation_20260501T043600Z_pilot --run-id C35_cautious_adamw_confirmation_20260501T043600Z_pilot`
- Device: `cpu`; torch threads: `2`
- Runtime: 51.90 sec
- Tasks: sklearn_digits, mnist, fashion_mnist; seeds: 0, 1, 2, 3, 4
- Budget: 8192 train examples per config, batch 64, eval every 512 examples.
- Conservative extension: same tiny two-hidden-layer MLP as C32, but doubled train-example budget and increased seeds from 3 to 5.
- Model: tiny two-hidden-layer MLP with matched initialization and batch order per task/seed.
- Cautious mask: keep coordinates where proposed update direction and current gradient have positive product; scale kept coordinates by `numel / kept`.
- AdamW and C-AdamW use the same LR/WD grid; Lion and C-Lion use the same Lion grid; Nesterov is included as a momentum guard.
- Prior-art source boundary: Cautious Optimizers arXiv `2411.16085v4` and ICLR 2026 OpenReview `zBPZeRjfgu`; this run treats C-AdamW as a prior-art control, not a novelty claim.

## Commands

```bash
uv run python -m py_compile /workspace/research/cycle-cautious-adamw-confirmation/cautious_adamw_confirmation_probe.py
```

```bash
uv run python /workspace/research/cycle-cautious-adamw-confirmation/cautious_adamw_confirmation_probe.py \
  --smoke \
  --device cpu \
  --output-dir /workspace/research/cycle-cautious-adamw-confirmation/artifacts/C35_smoke_compile
```

```bash
uv run python /workspace/research/cycle-cautious-adamw-confirmation/cautious_adamw_confirmation_probe.py \
  --device cpu \
  --output-dir /workspace/research/cycle-cautious-adamw-confirmation/artifacts/C35_cautious_adamw_confirmation_20260501T043600Z_pilot \
  --run-id C35_cautious_adamw_confirmation_20260501T043600Z_pilot
```

```bash
uv run python /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py \
  --normalized-csv /workspace/research/cycle-cautious-adamw-confirmation/artifacts/C35_cautious_adamw_confirmation_20260501T043600Z_pilot/normalized_methodology.csv \
  --source C35 \
  --out-dir /workspace/research/cycle-cautious-adamw-confirmation/artifacts/C35_cautious_adamw_confirmation_20260501T043600Z_pilot/methodology_gate
```

```bash
uv run python /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py \
  --normalized-csv /workspace/research/cycle-cautious-adamw-confirmation/artifacts/C35_cautious_adamw_confirmation_20260501T043600Z_pilot/normalized_all_controls.csv \
  --source C35 \
  --out-dir /workspace/research/cycle-cautious-adamw-confirmation/artifacts/C35_cautious_adamw_confirmation_20260501T043600Z_pilot/methodology_gate_all_controls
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
| fashion_mnist | cautious_adamw | cautious_adamw_lr0.003_wd0_b10.9_b20.999 | -5.39% | 2.070 | -6.53% | yes | 0.527 | yes |
| mnist | cautious_adamw | cautious_adamw_lr0.003_wd0_b10.9_b20.999 | 0.57% | 0.586 | -5.06% | yes | 0.533 | yes |
| sklearn_digits | cautious_adamw | cautious_adamw_lr0.01_wd0_b10.9_b20.999 | 7.07% | 0.056 | -19.51% | yes | 0.507 | no |
| fashion_mnist | cautious_lion | cautious_lion_lr0.001_wd0.01_b10.9_b20.99 | 5.03% | -0.781 | 13.88% | yes | 0.703 | no |
| mnist | cautious_lion | cautious_lion_lr0.001_wd0.01_b10.9_b20.99 | 46.53% | -0.801 | 35.62% | yes | 0.693 | no |
| sklearn_digits | cautious_lion | cautious_lion_lr0.003_wd0.01_b10.9_b20.99 | 169.50% | -1.170 | 50.79% | yes | 0.688 | no |

Pass counts: `{"cautious_adamw": 2, "cautious_lion": 0}`. Early-AUC win counts: `{"cautious_adamw": 3, "cautious_lion": 0}`. No-extra-state counts: `{"cautious_adamw": 3, "cautious_lion": 3}`.

## Methodology Gate

The primary C31 run used `normalized_methodology.csv`, which contains the promoted C-AdamW passing-task claim only: Fashion-MNIST and MNIST C-AdamW rows plus their AdamW reference rows. It returned `caught_flag_count=0`, `clear_check_count=6`, `not_available_check_count=2`, and `normalized_rows=4`. The C31 `decision=draft` is expected because that CLI's promotion rule is for support-tooling historical adapters, not for C35 optimizer confirmation.

The broader `normalized_all_controls.csv` keeps C-AdamW on sklearn digits and all guard controls for audit. Running C31 on that full table caught five flags: `loss+accuracy AND gate`, `final loss+accuracy AND gate`, `same-or-lower-byte dominance`, `early-AUC harm`, and `persistent/transient memory fields`. These are expected full-table warnings driven by non-promoted guard controls and the sklearn final-loss exception, not by the two-task promoted C-AdamW claim.

## Best Config Metrics

| task | family | optimizer | config | early loss AUC | final loss | final acc | state bytes | mask kept | nonfinite | wall sec |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| fashion_mnist | adamw | adamw | adamw_lr0.01_wd0_b10.9_b20.999 | 0.795961 | 0.631485 | 0.7846 | 946256 | nan | 0 | 0.10 |
| fashion_mnist | cautious_adamw | cautious_adamw | cautious_adamw_lr0.003_wd0_b10.9_b20.999 | 0.743995 | 0.577406 | 0.8080 | 946256 | 0.527 | 0 | 0.13 |
| fashion_mnist | cautious_lion | cautious_lion | cautious_lion_lr0.001_wd0.01_b10.9_b20.99 | 0.906433 | 0.640980 | 0.7795 | 473128 | 0.703 | 0 | 0.12 |
| fashion_mnist | lion | lion | lion_lr0.003_wd0.01_b10.9_b20.99 | 0.835844 | 0.680193 | 0.7961 | 473128 | nan | 0 | 0.09 |
| fashion_mnist | nesterov | nesterov | nesterov_lr0.1_wd0_mom0.9 | 0.930292 | 0.603676 | 0.7836 | 473128 | nan | 0 | 0.08 |
| mnist | adamw | adamw | adamw_lr0.01_wd0.01_b10.9_b20.999 | 0.553680 | 0.422797 | 0.8863 | 946256 | nan | 0 | 0.11 |
| mnist | cautious_adamw | cautious_adamw | cautious_adamw_lr0.003_wd0_b10.9_b20.999 | 0.525645 | 0.386521 | 0.8961 | 946256 | 0.533 | 0 | 0.13 |
| mnist | cautious_lion | cautious_lion | cautious_lion_lr0.001_wd0.01_b10.9_b20.99 | 0.750927 | 0.563121 | 0.8822 | 473128 | 0.693 | 0 | 0.12 |
| mnist | lion | lion | lion_lr0.003_wd0.01_b10.9_b20.99 | 0.693691 | 0.663735 | 0.8891 | 473128 | nan | 0 | 0.09 |
| mnist | nesterov | nesterov | nesterov_lr0.1_wd0_mom0.9 | 0.736273 | 0.383089 | 0.8910 | 473128 | nan | 0 | 0.08 |
| sklearn_digits | adamw | adamw | adamw_lr0.01_wd0_b10.9_b20.999 | 0.381439 | 0.148827 | 0.9565 | 132176 | nan | 0 | 0.05 |
| sklearn_digits | cautious_adamw | cautious_adamw | cautious_adamw_lr0.01_wd0_b10.9_b20.999 | 0.307028 | 0.155215 | 0.9582 | 132176 | 0.507 | 0 | 0.07 |
| sklearn_digits | cautious_lion | cautious_lion | cautious_lion_lr0.003_wd0.01_b10.9_b20.99 | 0.575188 | 0.390709 | 0.9460 | 66088 | 0.688 | 0 | 0.06 |
| sklearn_digits | lion | lion | lion_lr0.003_wd0.01_b10.9_b20.99 | 0.640345 | 0.428444 | 0.9409 | 66088 | nan | 0 | 0.04 |
| sklearn_digits | nesterov | nesterov | nesterov_lr0.1_wd0_mom0.9 | 0.620805 | 0.168270 | 0.9499 | 66088 | nan | 0 | 0.04 |

## Paired Seed Signs Vs Tuned AdamW

Signs use `-` as better for final loss and early AUC, `+` as better for accuracy.

| task | family | loss signs | acc signs | early AUC signs |
|---|---|---:|---:|---:|
| fashion_mnist | cautious_adamw | ----- | ++0++ | ----- |
| fashion_mnist | cautious_lion | +++-+ | +--++ | +++++ |
| fashion_mnist | lion | +++++ | 0-+++ | +++++ |
| fashion_mnist | nesterov | +---+ | -++-+ | +++++ |
| mnist | cautious_adamw | ----- | +++++ | ----- |
| mnist | cautious_lion | +++++ | ----+ | +++++ |
| mnist | lion | +++++ | ++--+ | +++++ |
| mnist | nesterov | ---+- | -++-+ | +++++ |
| sklearn_digits | cautious_adamw | -++-+ | +0-++ | ----- |
| sklearn_digits | cautious_lion | +++++ | ---+- | +++++ |
| sklearn_digits | lion | +++++ | ---+- | +++++ |
| sklearn_digits | nesterov | +++-+ | ---+- | +++++ |

## Artifacts

- `seed_results`: `/workspace/research/cycle-cautious-adamw-confirmation/artifacts/C35_cautious_adamw_confirmation_20260501T043600Z_pilot/seed_results.csv`
- `eval_curves`: `/workspace/research/cycle-cautious-adamw-confirmation/artifacts/C35_cautious_adamw_confirmation_20260501T043600Z_pilot/eval_curves.csv`
- `aggregate`: `/workspace/research/cycle-cautious-adamw-confirmation/artifacts/C35_cautious_adamw_confirmation_20260501T043600Z_pilot/aggregate.csv`
- `gate`: `/workspace/research/cycle-cautious-adamw-confirmation/artifacts/C35_cautious_adamw_confirmation_20260501T043600Z_pilot/gate.csv`
- `seed_pairs`: `/workspace/research/cycle-cautious-adamw-confirmation/artifacts/C35_cautious_adamw_confirmation_20260501T043600Z_pilot/seed_pairs.csv`
- `normalized_methodology`: `/workspace/research/cycle-cautious-adamw-confirmation/artifacts/C35_cautious_adamw_confirmation_20260501T043600Z_pilot/normalized_methodology.csv`
- `normalized_all_controls`: `/workspace/research/cycle-cautious-adamw-confirmation/artifacts/C35_cautious_adamw_confirmation_20260501T043600Z_pilot/normalized_all_controls.csv`
- `methodology_gate`: `/workspace/research/cycle-cautious-adamw-confirmation/artifacts/C35_cautious_adamw_confirmation_20260501T043600Z_pilot/methodology_gate/summary.json`
- `methodology_gate_all_controls`: `/workspace/research/cycle-cautious-adamw-confirmation/artifacts/C35_cautious_adamw_confirmation_20260501T043600Z_pilot/methodology_gate_all_controls/summary.json`
- `summary`: `/workspace/research/cycle-cautious-adamw-confirmation/artifacts/C35_cautious_adamw_confirmation_20260501T043600Z_pilot/summary.json`
- `events`: `/workspace/research/cycle-cautious-adamw-confirmation/artifacts/C35_cautious_adamw_confirmation_20260501T043600Z_pilot/events.jsonl`
- `report`: `/workspace/reports/C35_cautious_adamw_confirmation.md`

## Negative And Null Findings

- C-AdamW did not meet final-loss no-harm on sklearn digits: final loss was 7.07% worse than the tuned AdamW final-loss reference, despite 19.51% better early-loss AUC and +0.056 pp final accuracy.
- C-Lion failed all three tasks: early-loss AUC was worse than tuned AdamW by 13.88% on Fashion-MNIST, 35.62% on MNIST, and 50.79% on sklearn digits.
- Lion and Nesterov guards did not challenge the C-AdamW passing-task claim. Their full-table C31 flags are retained in `methodology_gate_all_controls`.
- C-AdamW seed signs are stable for the promoted tasks: Fashion-MNIST loss `-----`, accuracy `++0++`, early AUC `-----`; MNIST loss `-----`, accuracy `+++++`, early AUC `-----`. The sklearn exception has stable early-AUC signs `-----` but mixed final-loss signs `-++-+`.

## Limitations

- This is a small cached-task MLP probe, not a reproduction of the paper's LLM/MAE settings.
- The C-Lion implementation is a compact LionW-style local control matching the sign-update structure, not a full external package run.
- AdamW is tuned over a compact fixed grid; wider LR/WD grids could change the early-AUC reference.
- The mask implementation adds no persistent tensors, but this script does not profile extra transient elementwise workspace beyond an upper-bound field.
- Single-process deterministic runs do not establish large-model throughput or distributed behavior.
- Confirmation used a broader budget and more seeds but kept the C32 MLP architecture. It does not yet establish behavior for CNNs, transformers, or larger datasets.
- The clean methodology gate is scoped to the promoted 2-task C-AdamW claim; the full-control audit intentionally preserves the sklearn exception and failed guard controls.
