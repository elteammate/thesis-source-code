# C45 Update-Clipping AdamW/C-AdamW Control

## Summary

Full-run decision from `summary.json`: **`follow_up_update_clipping_control`**. Interpretation: **do not promote a clean update-clipping replacement for C-AdamW; keep AGC-style clipping as a proxy follow-up branch only if a manager wants to isolate unitwise clipping.** The full run changed the smoke impression: the one-seed smoke showed no support, but the full 5-seed/3-task run found `adamw_agc` passing the raw C45 early-AUC/no-harm gate on 2/3 tasks. That does not satisfy a clean promotion standard because C42 methodology flags the promoted rows for proxy labeling, mixed final-loss seed signs, same-or-lower-byte dominance by C-AdamW on MNIST/sklearn_digits, and unstable method identity. Exact C-AdamW still passed 3/3 tasks; RMS update clipping and global gradient clipping passed 0/3.

## Commands

Smoke compile/run:

```bash
uv run python -m py_compile /workspace/research/cycle-update-clipping-control/update_clipping_control_probe.py
uv run python /workspace/research/cycle-update-clipping-control/update_clipping_control_probe.py --smoke --device cpu --output-dir /workspace/research/cycle-update-clipping-control/artifacts/C45_smoke_compile --run-id C45_smoke_compile
```

Full run:

```bash
uv run python /workspace/research/cycle-update-clipping-control/update_clipping_control_probe.py --device cpu --output-dir /workspace/research/cycle-update-clipping-control/artifacts/C45_update_clipping_control_20260501T000000Z_pilot --run-id C45_update_clipping_control_20260501T000000Z_pilot
```

Methodology gates:

```bash
uv run python /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py --normalized-csv /workspace/research/cycle-update-clipping-control/artifacts/C45_update_clipping_control_20260501T000000Z_pilot/normalized_methodology.csv --seed-csv /workspace/research/cycle-update-clipping-control/artifacts/C45_update_clipping_control_20260501T000000Z_pilot/seed_pairs.csv --source C45 --out-dir /workspace/research/cycle-update-clipping-control/artifacts/C45_update_clipping_control_20260501T000000Z_pilot/methodology_gate
uv run python /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py --normalized-csv /workspace/research/cycle-update-clipping-control/artifacts/C45_update_clipping_control_20260501T000000Z_pilot/normalized_all_controls.csv --seed-csv /workspace/research/cycle-update-clipping-control/artifacts/C45_update_clipping_control_20260501T000000Z_pilot/seed_pairs.csv --source C45_all --out-dir /workspace/research/cycle-update-clipping-control/artifacts/C45_update_clipping_control_20260501T000000Z_pilot/methodology_gate_all_controls
```

## Budget And Semantics

- Run ID: `C45_update_clipping_control_20260501T000000Z_pilot`
- Device: CPU; runtime: 326.79 sec; no GPU used.
- Tasks: `sklearn_digits`, `mnist`, `fashion_mnist`; seeds: `0,1,2,3,4`.
- Budget: 4096 train examples per config, batch 64, eval every 512 examples.
- Models: tiny MLP for sklearn digits; tiny CNN for MNIST/Fashion-MNIST.
- Matched AdamW-family grid: LR `0.0003,0.001,0.003,0.01`; WD `0,0.01`; schedules `constant,cosine`; 16 configs per family.
- Optimizers: tuned AdamW, exact C-AdamW, AdamW+global grad clipping at norm 1.0, AdamW+RMS update clipping at threshold 1.0, AdamW+AGC-style unitwise clipping at ratio 0.01.
- Source/proxy boundary: C-AdamW is prior-art control from Cautious Optimizers; RMS update clipping is an Adafactor-style local control; `adamw_agc` is labeled `is_proxy=true` with target `NFNet AGC-style unitwise clipping local proxy`; no AdamWClip package claim is made.

## Full Gate Table

| task | family | early gap vs tuned AdamW | final loss gap | acc gap pp | nonfinite | transient extra bytes | pass |
|---|---|---:|---:|---:|---:|---:|---:|
| fashion_mnist | cautious_adamw | -9.26% | -4.87% | 1.465 | 0 | 15272 | yes |
| fashion_mnist | adamw_grad_clip | 0.98% | 7.23% | -1.172 | 0 | 0 | no |
| fashion_mnist | adamw_update_clip_rms | 0.00% | 7.10% | -0.508 | 0 | 15272 | no |
| fashion_mnist | adamw_agc | -2.36% | -4.47% | 0.801 | 0 | 15272 | no |
| mnist | cautious_adamw | -16.89% | -26.99% | 4.922 | 0 | 15272 | yes |
| mnist | adamw_grad_clip | 1.47% | 8.61% | -1.113 | 0 | 0 | no |
| mnist | adamw_update_clip_rms | 0.00% | 0.00% | 0.000 | 0 | 15272 | no |
| mnist | adamw_agc | -8.70% | -18.09% | 2.793 | 0 | 15272 | yes |
| sklearn_digits | cautious_adamw | -22.27% | -21.08% | 1.337 | 0 | 66088 | yes |
| sklearn_digits | adamw_grad_clip | 1.54% | -11.53% | 0.557 | 0 | 0 | no |
| sklearn_digits | adamw_update_clip_rms | 0.00% | 0.00% | -0.390 | 0 | 66088 | no |
| sklearn_digits | adamw_agc | -6.63% | -11.82% | 0.836 | 0 | 66088 | yes |

Pass counts: `cautious_adamw=3/3`, `adamw_agc=2/3`, `adamw_grad_clip=0/3`, `adamw_update_clip_rms=0/3`.

## Seed Signs

Signs are candidate minus tuned AdamW: `-` is better for loss/AUC, `+` is better for accuracy.

| task | family | loss signs | acc signs | early-AUC signs |
|---|---|---:|---:|---:|
| fashion_mnist | cautious_adamw | `-----` | `+-+++` | `-----` |
| fashion_mnist | adamw_grad_clip | `+++--` | `----+` | `+++--` |
| fashion_mnist | adamw_update_clip_rms | `00000` | `00000` | `00000` |
| fashion_mnist | adamw_agc | `+----` | `--+++` | `--+--` |
| mnist | cautious_adamw | `-----` | `+++++` | `-----` |
| mnist | adamw_grad_clip | `+++-+` | `--+--` | `+++-+` |
| mnist | adamw_update_clip_rms | `00000` | `00000` | `00000` |
| mnist | adamw_agc | `----+` | `++++-` | `-----` |
| sklearn_digits | cautious_adamw | `-----` | `+++++` | `-----` |
| sklearn_digits | adamw_grad_clip | `---++` | `++00+` | `+-++-` |
| sklearn_digits | adamw_update_clip_rms | `00000` | `00000` | `00000` |
| sklearn_digits | adamw_agc | `+-++-` | `+++-+` | `-----` |

## Methodology Gate

Promoted-row gate path: `/workspace/research/cycle-update-clipping-control/artifacts/C45_update_clipping_control_20260501T000000Z_pilot/methodology_gate/summary.json`

- `decision=draft`, `caught_flag_count=4`, `clear_check_count=4`, `not_available_check_count=1`.
- Caught: proxy labels for `adamw_agc`; same-or-lower-byte dominance by C-AdamW on MNIST and sklearn_digits; mixed final-loss seed signs for `adamw_agc`; stable method identity because both C-AdamW and AGC pass on different cells.
- Clear: final loss+accuracy AND gate, early-AUC harm, early-AUC seed sign consistency, persistent/transient memory fields.

All-controls gate path: `/workspace/research/cycle-update-clipping-control/artifacts/C45_update_clipping_control_20260501T000000Z_pilot/methodology_gate_all_controls/summary.json`

- `caught_flag_count=8`, `clear_check_count=1`, `decision=draft`.
- Additional full-table catches are expected for failed controls: final metric failures, early-AUC seed-sign inconsistency, and persistent/transient memory field differences.

## Artifacts

- `seed_results`: `/workspace/research/cycle-update-clipping-control/artifacts/C45_update_clipping_control_20260501T000000Z_pilot/seed_results.csv`
- `eval_curves`: `/workspace/research/cycle-update-clipping-control/artifacts/C45_update_clipping_control_20260501T000000Z_pilot/eval_curves.csv`
- `aggregate`: `/workspace/research/cycle-update-clipping-control/artifacts/C45_update_clipping_control_20260501T000000Z_pilot/aggregate.csv`
- `gate`: `/workspace/research/cycle-update-clipping-control/artifacts/C45_update_clipping_control_20260501T000000Z_pilot/gate.csv`
- `seed_pairs`: `/workspace/research/cycle-update-clipping-control/artifacts/C45_update_clipping_control_20260501T000000Z_pilot/seed_pairs.csv`
- `normalized_methodology`: `/workspace/research/cycle-update-clipping-control/artifacts/C45_update_clipping_control_20260501T000000Z_pilot/normalized_methodology.csv`
- `normalized_all_controls`: `/workspace/research/cycle-update-clipping-control/artifacts/C45_update_clipping_control_20260501T000000Z_pilot/normalized_all_controls.csv`
- `summary`: `/workspace/research/cycle-update-clipping-control/artifacts/C45_update_clipping_control_20260501T000000Z_pilot/summary.json`
- `events`: `/workspace/research/cycle-update-clipping-control/artifacts/C45_update_clipping_control_20260501T000000Z_pilot/events.jsonl`
- `smoke`: `/workspace/research/cycle-update-clipping-control/artifacts/C45_smoke_compile/`

## Recommendation

Archive global gradient clipping and RMS update clipping as unsupported in this setting. Keep AGC-style clipping as a **proxy-only follow-up candidate**, not as a promoted optimizer control: it passed the raw threshold on MNIST and sklearn_digits, but failed Fashion-MNIST, had mixed final-loss signs on the passing cells, carried extra transient memory upper bounds, was dominated by exact C-AdamW on the passing cells, and triggered C42 proxy/method-identity flags. The full run therefore weakens the smoke conclusion but does not overturn C-AdamW as the cleaner required matched-budget control.

## Changed Files

- `/workspace/research/cycle-update-clipping-control/update_clipping_control_probe.py`
- `/workspace/reports/C45_update_clipping_control.md`

## Limitations

- This is a cached tiny-model probe, not an Adafactor, NFNet, or AdamWClip reproduction.
- `adamw_agc` is intentionally a local proxy; any stronger claim needs a faithful primary-source AGC boundary and likely a non-tiny architecture.
- Transient memory is counted as an upper bound, not measured fused-kernel peak memory.
- The schedule grid is compact. Wider schedule/free-LR stress could still shift AdamW references.
