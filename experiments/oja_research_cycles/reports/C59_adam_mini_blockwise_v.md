# C59 Adam-mini Blockwise V

## Summary

Decision: **stop_or_hold_blockwise_v_smoke**.
This is a local proxy probe for Adam-mini-style per-block second-moment sharing. Adam-mini, CAME, and SM3 remain prior-art boundaries; only AdamW and C-AdamW are exact local controls.

The CUDA equation smoke passed, and the cached sklearn_digits smoke produced finite metrics and normalized C42-compatible artifacts. The empirical smoke does **not** justify image-cell expansion: blockwise-v looked good versus AdamW on the single smoke cell, but scalar-v matched/explained it with slightly lower persistent state, so the source-motivated block partition did not show partition-specific value.

No Fashion-MNIST image cell was run because the stop criterion fired after sklearn_digits.

## Method

- Run ID: `C59_adam_mini_blockwise_v_20260501T060000Z_smoke`
- Command: `uv run python /workspace/research/cycle-adam-mini-blockwise-v/adam_mini_blockwise_v_probe.py --smoke --device cuda --output-dir /workspace/research/cycle-adam-mini-blockwise-v/artifacts/C59_adam_mini_blockwise_v_20260501T060000Z_smoke --run-id C59_adam_mini_blockwise_v_20260501T060000Z_smoke`
- Device: `cuda`; runtime: 1.14 sec
- Tasks: sklearn_digits; seeds: 0
- Budget: 512 examples/config, batch 64, eval every 128.
- Controls: tuned AdamW, exact C-AdamW, v-only AdamW, scalar-v, rowwise-v, source-motivated blockwise-v, random-block same-byte.

Validation before training:

```bash
uv run python -m py_compile /workspace/research/cycle-adam-mini-blockwise-v/adam_mini_blockwise_v_probe.py
uv run python /workspace/research/cycle-adam-mini-blockwise-v/adam_mini_blockwise_v_probe.py --equation-smoke --device cuda
```

Equation smoke status: `ok`. Toy state-byte checks confirmed finite updates and lower persistent state for scalar/blockwise/rowwise variants: AdamW 96 bytes, blockwise-v 56 bytes, rowwise-v 60 bytes, scalar-v 52 bytes on the toy tensor.

## Gate

| task | candidate | best control | early gap vs AdamW | loss gap vs AdamW | early gap vs best | state bytes | AdamW bytes | v ratio | pass | unexplained |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sklearn_digits | blockwise_v_adamw_lr0.003_wd0_schedconstant_b10.9_b20.999_block16 | scalar_v_adamw | -3.66% | -10.18% | -0.00% | 66948 | 132176 | 0.013 | True | False |

Gate metadata: `{"decision": "stop_or_hold_blockwise_v_smoke", "explained_tasks": ["sklearn_digits"], "gate_rule": "continue only if blockwise-v gives same/lower-state dominance on at least 2/3 cells with <=1% early-AUC/final-loss harm or clear early-AUC win, and partition controls do not explain it", "pass_tasks": ["sklearn_digits"]}`

Interpretation: blockwise-v had lower persistent state than AdamW and better early/final smoke metrics, but the best control was `scalar_v_adamw` with nearly identical early AUC and lower persistent state (`66112` vs `66948` bytes). That makes the smoke result a scalar/shared-v effect rather than evidence for an Adam-mini-style source partition.

## Best Rows

| task | family | config | early AUC | final loss | final acc | state bytes | v ratio | nonfinite |
|---|---|---|---:|---:|---:|---:|---:|---:|
| sklearn_digits | adamw | adamw_lr0.003_wd0_schedconstant_b10.9_b20.999 | 2.204284 | 2.075315 | 0.4067 | 132176 | 1.000 | 0 |
| sklearn_digits | blockwise_v_adamw | blockwise_v_adamw_lr0.003_wd0_schedconstant_b10.9_b20.999_block16 | 2.123628 | 1.864088 | 0.4429 | 66948 | 0.013 | 0 |
| sklearn_digits | cautious_adamw | cautious_adamw_lr0.003_wd0_schedconstant_b10.9_b20.999 | 2.124096 | 1.850660 | 0.5905 | 132176 | 1.000 | 0 |
| sklearn_digits | random_block_v_adamw | random_block_v_adamw_lr0.003_wd0_schedconstant_b10.9_b20.999_block16 | 2.126449 | 1.871745 | 0.4429 | 66948 | 0.013 | 0 |
| sklearn_digits | rowwise_v_adamw | rowwise_v_adamw_lr0.003_wd0_schedconstant_b10.9_b20.999 | 2.154000 | 1.949299 | 0.3788 | 67704 | 0.024 | 0 |
| sklearn_digits | scalar_v_adamw | scalar_v_adamw_lr0.003_wd0_schedconstant_b10.9_b20.999 | 2.123723 | 1.863180 | 0.4485 | 66112 | 0.000 | 0 |
| sklearn_digits | v_only_adamw | v_only_adamw_lr0.003_wd0_schedconstant_b10.9_b20.999 | 2.162399 | 1.924629 | 0.4373 | 66088 | 1.000 | 0 |

## Methodology Gate

C42 methodology gate was run on the emitted normalized CSV and seed sidecar:

```bash
uv run python /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py --normalized-csv /workspace/research/cycle-adam-mini-blockwise-v/artifacts/C59_adam_mini_blockwise_v_20260501T060000Z_smoke/normalized_methodology.csv --seed-csv /workspace/research/cycle-adam-mini-blockwise-v/artifacts/C59_adam_mini_blockwise_v_20260501T060000Z_smoke/seed_pairs.csv --source C59 --out-dir /workspace/research/cycle-adam-mini-blockwise-v/artifacts/C59_adam_mini_blockwise_v_20260501T060000Z_smoke/methodology_gate
```

- Decision: `draft`
- Counts: 6 caught, 3 clear, 1 not_available
- Decision-relevant caught flags: same-or-lower-byte dominance, proxy labels, persistent/transient memory fields
- Same/lower-byte dominance specifically caught `sklearn_digits:blockwise_v_adamw by scalar_v_adamw`
- Not available: fair-LR baseline reversal sidecar

## Artifacts

- `seed_results`: `/workspace/research/cycle-adam-mini-blockwise-v/artifacts/C59_adam_mini_blockwise_v_20260501T060000Z_smoke/seed_results.csv`
- `eval_curves`: `/workspace/research/cycle-adam-mini-blockwise-v/artifacts/C59_adam_mini_blockwise_v_20260501T060000Z_smoke/eval_curves.csv`
- `aggregate`: `/workspace/research/cycle-adam-mini-blockwise-v/artifacts/C59_adam_mini_blockwise_v_20260501T060000Z_smoke/aggregate.csv`
- `gate`: `/workspace/research/cycle-adam-mini-blockwise-v/artifacts/C59_adam_mini_blockwise_v_20260501T060000Z_smoke/gate.csv`
- `seed_pairs`: `/workspace/research/cycle-adam-mini-blockwise-v/artifacts/C59_adam_mini_blockwise_v_20260501T060000Z_smoke/seed_pairs.csv`
- `normalized_methodology`: `/workspace/research/cycle-adam-mini-blockwise-v/artifacts/C59_adam_mini_blockwise_v_20260501T060000Z_smoke/normalized_methodology.csv`
- `summary`: `/workspace/research/cycle-adam-mini-blockwise-v/artifacts/C59_adam_mini_blockwise_v_20260501T060000Z_smoke/summary.json`
- `events`: `/workspace/research/cycle-adam-mini-blockwise-v/artifacts/C59_adam_mini_blockwise_v_20260501T060000Z_smoke/events.jsonl`
- `methodology_gate`: `/workspace/research/cycle-adam-mini-blockwise-v/artifacts/C59_adam_mini_blockwise_v_20260501T060000Z_smoke/methodology_gate/summary.json`
- `report`: `/workspace/reports/C59_adam_mini_blockwise_v.md`

## Changed Files

- `/workspace/research/cycle-adam-mini-blockwise-v/adam_mini_blockwise_v_probe.py`
- `/workspace/reports/C59_adam_mini_blockwise_v.md`
- Generated artifacts under `/workspace/research/cycle-adam-mini-blockwise-v/artifacts/C59_adam_mini_blockwise_v_20260501T060000Z_smoke/`

## Recommendation

Stop C59 at sklearn_digits smoke. Do not spend the image-cell budget unless a revised block partition can first beat scalar-v and random-block controls in a cheap equation/synthetic or digits-only rerun. Current evidence supports a generic shared-v compression effect, not an Adam-mini-style partition-specific effect.

## Limitations

- This is a local approximation, not exact Adam-mini/CAME/SM3 code.
- Small cached tasks do not validate transformer block semantics or large-model memory behavior.
- Transient memory is upper-bound accounting, not profiler peak.
- If only smoke tasks are present, the result is a stop/continue scout, not a promotion.
