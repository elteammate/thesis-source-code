# C31 Methodology Gate Adapter Expansion

## Summary

The C28 methodology gate CLI now includes adapters for C13, C16, C24, C25, C26, and C27 while preserving the original C18/C18b/C19 paths. The expanded historical run promotes as support tooling: it emitted 52 caught flags across 149 normalized rows and reproduced more than four additional historical risk classes, including fair-LR reversal and proxy/replay limitations. No training, GPU work, or git commands were used.

## Changed Files

- `/workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py`
- `/workspace/research/cycle-methodology-gate-cli/outputs/C31_backward_compat_smoke/`
- `/workspace/research/cycle-methodology-gate-cli/outputs/C31_methodology_gate_adapter_expansion/`
- `/workspace/research/cycle-methodology-gate-cli/outputs/C31_new_adapter_smoke/`
- `/workspace/reports/C31_methodology_gate_adapter_expansion.md`

## Method

The CLI changes add built-in adapters for:

- `c13`: AdamW discrepancy attribution, including fair-LR reversal sidecar evidence.
- `c16`: fair-LR replay of C10-style claims, including winner/config CSVs.
- `c24`: gradient-noise schedule probe, including selector collapse/control-baseline checks.
- `c25`: layerwise oracle controls, including oracle-gain and predictor-regret checks.
- `c26`: schedule-free/parameter-free controls, including proxy labels and proxy limitation checks.
- `c27`: replayable optimizer stress, including rank-correlation and historical-failure coverage checks.

The original `--example-historical` behavior remains C18/C18b/C19 only. A new `--example-expanded` path runs C13/C16/C18/C18b/C19/C24/C25/C26/C27. Explicit `--adapter name:path` invocations also work for the new adapter names.

## Commands

```bash
uv run python -m py_compile /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py
```

```bash
uv run python /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py \
  --example-historical \
  --out-dir /workspace/research/cycle-methodology-gate-cli/outputs/C31_backward_compat_smoke
```

```bash
uv run python /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py \
  --example-expanded \
  --out-dir /workspace/research/cycle-methodology-gate-cli/outputs/C31_methodology_gate_adapter_expansion
```

```bash
uv run python /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py \
  --adapter c13:/workspace/research/cycle-adamw-discrepancy-audit/artifacts/C13_adamw_discrepancy_audit_20260501T000000Z \
  --adapter c16:/workspace/research/cycle-fair-lr-c10-replay/artifacts/C16_fair_lr_c10_replay_20260501T000000Z \
  --adapter c24:/workspace/research/cycle-gradient-noise-schedule-probe/C24_gradient_noise_20260501T_online_exact_budget \
  --adapter c25:/workspace/research/cycle-layerwise-oracle-controls/results/C25_layerwise_oracle_controls_20260501T041000Z \
  --adapter c26:/workspace/research/cycle-schedule-free-controls/artifacts/C26_schedule_free_controls_20260501T002000Z \
  --adapter c27:/workspace/research/cycle-replayable-optimizer-stress/artifacts/C27_replayable_optimizer_stress_20260501T000000Z \
  --out-dir /workspace/research/cycle-methodology-gate-cli/outputs/C31_new_adapter_smoke
```

## Emitted Artifacts

Each smoke directory contains:

- `normalized_rows.csv`
- `risk_flags.csv`
- `summary.json`
- `methodology_gate_checklist.md`
- `normalized_optimizer_probe_schema.csv`
- `normalized_optimizer_probe_schema.json`

Main expanded output:

- `/workspace/research/cycle-methodology-gate-cli/outputs/C31_methodology_gate_adapter_expansion/summary.json`
- `/workspace/research/cycle-methodology-gate-cli/outputs/C31_methodology_gate_adapter_expansion/risk_flags.csv`

## Results

| Run | Sources | Decision | Caught flags | Normalized rows | Seed rows |
| --- | --- | --- | ---: | ---: | ---: |
| Backward compatibility | C18, C18b, C19 | `promote_support_tooling` | 22 | 87 | 882 |
| Expanded historical | C13, C16, C18, C18b, C19, C24, C25, C26, C27 | `promote_support_tooling` | 52 | 149 | 918 |
| New adapters only | C13, C16, C24, C25, C26, C27 | `promote_support_tooling` | 30 | 62 | 36 |

Expanded caught-check counts:

```json
{
  "composite gate failure": 1,
  "control beats selector": 1,
  "early-AUC harm": 5,
  "fair-LR baseline reversal": 2,
  "final loss+accuracy AND gate": 7,
  "historical failure catch": 1,
  "loss+accuracy AND gate": 5,
  "missed historical failure": 1,
  "oracle control failure": 1,
  "persistent/transient memory fields": 5,
  "predictor regret": 1,
  "proxy labels": 7,
  "proxy limitations": 1,
  "proxy/replay limitation": 1,
  "same-or-lower-byte dominance": 6,
  "seed sign consistency": 1,
  "selector collapse": 1,
  "stable method identity": 5
}
```

Additional historical risk classes reproduced by the C31 adapters:

- C13 fair-LR baseline reversal: `lr_grid max flip_rate=1.0000; simple_to_full_adam flips=109`.
- C16 fair-LR baseline reversal: full Adam won early-AUC on `10/10` replay comparisons and final loss on `4/10`.
- C24 selector collapse/control failure: the selected policy collapsed to `scheduled_batch` and failed the 3% AUC/no-final-harm gate on all three tasks.
- C25 oracle control failure: oracle gain over best same-budget control stayed below 3% on sklearn digits, MNIST, and Fashion-MNIST; first-window predictor recovered less than half of oracle gain.
- C26 proxy limitations: schedule-free and parameter-free baselines are local proxies, specifically `dog_sgd_proxy` and `schedule_free_adamw_proxy`.
- C27 proxy/replay limitation: pooled replay rank correlation was `-0.3765`; replay missed the noise-schedule selector-collapse failure while still catching proxy-frontier task dependence, sign/Lion early-AUC harm, and v-only failure.

## Limitations

- C13 is mostly sidecar attribution evidence, so the adapter emits limited normalized optimizer rows and intentionally flags missing memory fields.
- C16 is a replay/audit adapter; it does not provide paired seed rows.
- C24 does not expose optimizer-state memory accounting, so memory-field checks remain conservative.
- C25 oracle rows do not include complete same-control accuracy and early-AUC references for every normalized field; the adapter focuses on oracle gain, same-budget dominance, and predictor regret.
- C26 proxy-faithfulness is label- and artifact-based; the tool does not validate the proxy implementations against upstream Schedule-Free, DoG, or D-Adaptation code.
- C27 replay rows are stress-proxy artifacts, not real training outcomes; the adapter therefore flags replay limits instead of certifying optimizer rankings.

## Recommendation

Promote C31 as support tooling. The expanded CLI preserves the C28 workflow, adds reusable adapters for six more historical cycles, emits schema/checklist artifacts, and reproduces the required additional risk classes including fair-LR reversal and proxy/replay limitations.
