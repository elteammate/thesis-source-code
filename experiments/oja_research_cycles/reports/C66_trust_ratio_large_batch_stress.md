# C66 Trust-Ratio Large-Batch Stress

## Summary

Decision: **stop_trust_ratio_large_batch_smoke**.
This smoke tested whether LAMB/LARS-style trust ratios help large-batch/high-LR stress beyond tuned AdamW, C-AdamW, AGC, global clipping, and lower-LR AdamW controls.

Lead-requested first target was CPU `sklearn_digits`; no cached image cell was run. Trust-ratio AdamW failed both parts of the gate: it regressed the normal-batch clean cell and worsened large-batch/high-LR early AUC, final loss, and accuracy versus the best AdamW/C-AdamW reference.

## Method

- Run ID: `C66_trust_ratio_large_batch_stress_20260501T080000Z_cpu_digits_smoke`
- Command: `uv run python /workspace/research/cycle-trust-ratio-large-batch-stress/trust_ratio_large_batch_stress_probe.py --tasks sklearn_digits --smoke --device cpu --output-dir /workspace/research/cycle-trust-ratio-large-batch-stress/artifacts/C66_trust_ratio_large_batch_stress_20260501T080000Z_cpu_digits_smoke --run-id C66_trust_ratio_large_batch_stress_20260501T080000Z_cpu_digits_smoke`
- Device: `cpu`; runtime: 0.52 sec
- Tasks: sklearn_digits; seeds: 0
- Normal batch: 64; large batch: 256; example budget: 512.

## Gate

| task | regime | candidate | ref | early gap | loss gap | acc gap pp | trust min | trust med | trust p95 | update/weight med | pass |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sklearn_digits | large_highlr | trust_ratio_adamw_large_x4_lr0.012_wd0_b256 | cautious_adamw | 4.80% | 13.34% | -19.50 | 0.063 | 0.073 | 0.085 | 1.000 | False |

Gate metadata: `{"clean_regressions": ["sklearn_digits"], "decision": "stop_trust_ratio_large_batch_smoke", "gate_rule": "continue only if trust-ratio AdamW reduces large-batch early-AUC harm by >=3% versus tuned AdamW/C-AdamW with final no-harm and <=1% normal-batch regression", "pass_tasks": []}`

Trust-ratio diagnostics show very small layerwise trust values (`median=0.073`, `p95=0.085`) and update/weight norm ratio near `1.0`, meaning the proxy heavily scaled AdamW updates but still harmed optimization in this stress.

## Best Rows

| task | regime | family | config | early AUC | final loss | final acc | trust med | state | transient | nonfinite |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| sklearn_digits | large_highlr | adamw | adamw_large_x4_lr0.012_wd0_b256 | 2.217689 | 2.116979 | 0.2786 | nan | 132176 | 198264 | 0 |
| sklearn_digits | large_highlr | adamw_agc | adamw_agc_large_x4_lr0.012_wd0_b256 | 2.217863 | 2.117682 | 0.2646 | nan | 132176 | 264352 | 0 |
| sklearn_digits | large_highlr | adamw_global_clip | adamw_global_clip_large_x4_lr0.012_wd0_b256 | 2.217689 | 2.116979 | 0.2786 | nan | 132176 | 264352 | 0 |
| sklearn_digits | large_highlr | cautious_adamw | cautious_adamw_large_x4_lr0.012_wd0_b256 | 2.188284 | 2.016732 | 0.3064 | nan | 132176 | 264352 | 0 |
| sklearn_digits | large_highlr | trust_ratio_adamw | trust_ratio_adamw_large_x4_lr0.012_wd0_b256 | 2.293262 | 2.285733 | 0.1114 | 0.073 | 132176 | 264352 | 0 |
| sklearn_digits | large_highlr | trust_ratio_adamw_exclude_wd | trust_ratio_adamw_exclude_wd_large_x4_lr0.012_wd0_b256 | 2.293262 | 2.285733 | 0.1114 | 0.073 | 132176 | 264352 | 0 |
| sklearn_digits | large_lowerlr | adamw_same_batch_lower_lr | adamw_same_batch_lower_lr_large_lower_x0.5_lr0.003_wd0_b256 | 2.276965 | 2.254314 | 0.1337 | nan | 132176 | 264352 | 0 |
| sklearn_digits | normal | adamw | adamw_normal_lr0.003_wd0_b64 | 2.204284 | 2.075315 | 0.4067 | nan | 132176 | 198264 | 0 |
| sklearn_digits | normal | adamw_agc | adamw_agc_normal_lr0.003_wd0_b64 | 2.203172 | 2.073602 | 0.4290 | nan | 132176 | 264352 | 0 |
| sklearn_digits | normal | adamw_global_clip | adamw_global_clip_normal_lr0.003_wd0_b64 | 2.204284 | 2.075315 | 0.4067 | nan | 132176 | 264352 | 0 |
| sklearn_digits | normal | cautious_adamw | cautious_adamw_normal_lr0.003_wd0_b64 | 2.124096 | 1.850660 | 0.5905 | nan | 132176 | 264352 | 0 |
| sklearn_digits | normal | trust_ratio_adamw | trust_ratio_adamw_normal_lr0.003_wd0_b64 | 2.292669 | 2.284267 | 0.1253 | 0.095 | 132176 | 264352 | 0 |
| sklearn_digits | normal | trust_ratio_adamw_exclude_wd | trust_ratio_adamw_exclude_wd_normal_lr0.003_wd0_b64 | 2.292669 | 2.284267 | 0.1253 | 0.095 | 132176 | 264352 | 0 |

## Methodology Gate

C42 methodology gate was run on the normalized aggregate and seed sidecar:

```bash
uv run python /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py --normalized-csv /workspace/research/cycle-trust-ratio-large-batch-stress/artifacts/C66_trust_ratio_large_batch_stress_20260501T080000Z_cpu_digits_smoke/normalized_methodology.csv --seed-csv /workspace/research/cycle-trust-ratio-large-batch-stress/artifacts/C66_trust_ratio_large_batch_stress_20260501T080000Z_cpu_digits_smoke/seed_pairs.csv --source C66 --out-dir /workspace/research/cycle-trust-ratio-large-batch-stress/artifacts/C66_trust_ratio_large_batch_stress_20260501T080000Z_cpu_digits_smoke/methodology_gate
```

- Decision: `draft`
- Counts: 7 caught, 2 clear, 1 not_available
- Decision-relevant caught flags: final loss+accuracy AND gate, same/lower-byte dominance, early-AUC harm, stable method identity, proxy labels, persistent/transient memory fields
- Same/lower-byte dominance reports trust-ratio rows dominated by C-AdamW in both normal and large-high-LR regimes.

## Artifacts

- `seed_results`: `/workspace/research/cycle-trust-ratio-large-batch-stress/artifacts/C66_trust_ratio_large_batch_stress_20260501T080000Z_cpu_digits_smoke/seed_results.csv`
- `eval_curves`: `/workspace/research/cycle-trust-ratio-large-batch-stress/artifacts/C66_trust_ratio_large_batch_stress_20260501T080000Z_cpu_digits_smoke/eval_curves.csv`
- `aggregate`: `/workspace/research/cycle-trust-ratio-large-batch-stress/artifacts/C66_trust_ratio_large_batch_stress_20260501T080000Z_cpu_digits_smoke/aggregate.csv`
- `gate`: `/workspace/research/cycle-trust-ratio-large-batch-stress/artifacts/C66_trust_ratio_large_batch_stress_20260501T080000Z_cpu_digits_smoke/gate.csv`
- `seed_pairs`: `/workspace/research/cycle-trust-ratio-large-batch-stress/artifacts/C66_trust_ratio_large_batch_stress_20260501T080000Z_cpu_digits_smoke/seed_pairs.csv`
- `normalized_methodology`: `/workspace/research/cycle-trust-ratio-large-batch-stress/artifacts/C66_trust_ratio_large_batch_stress_20260501T080000Z_cpu_digits_smoke/normalized_methodology.csv`
- `summary`: `/workspace/research/cycle-trust-ratio-large-batch-stress/artifacts/C66_trust_ratio_large_batch_stress_20260501T080000Z_cpu_digits_smoke/summary.json`
- `events`: `/workspace/research/cycle-trust-ratio-large-batch-stress/artifacts/C66_trust_ratio_large_batch_stress_20260501T080000Z_cpu_digits_smoke/events.jsonl`
- `methodology_gate`: `/workspace/research/cycle-trust-ratio-large-batch-stress/artifacts/C66_trust_ratio_large_batch_stress_20260501T080000Z_cpu_digits_smoke/methodology_gate/summary.json`
- `report`: `/workspace/reports/C66_trust_ratio_large_batch_stress.md`

## Changed Files

- `/workspace/research/cycle-trust-ratio-large-batch-stress/trust_ratio_large_batch_stress_probe.py`
- `/workspace/reports/C66_trust_ratio_large_batch_stress.md`
- Generated artifacts under `/workspace/research/cycle-trust-ratio-large-batch-stress/artifacts/C66_trust_ratio_large_batch_stress_20260501T080000Z_cpu_digits_smoke/`

## Recommendation

Stop C66 at this smoke. Trust-ratio AdamW did not clear the large-batch stress gate against tuned AdamW/C-AdamW controls.

Do not run image expansion without a new trust-ratio-specific signal that avoids normal-batch regression and beats C-AdamW in the CPU digits stress first.

## Limitations

- Tiny CPU sklearn_digits stress, not a cached-image or large-batch foundation-model result.
- Local LAMB/LARS-style trust-ratio proxy; not an external optimizer implementation.
- AGC/global clipping are historical controls, not candidates for this cycle.
- Single-process timing and upper-bound transient state bytes.
