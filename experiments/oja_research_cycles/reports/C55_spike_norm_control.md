# C55 Spike Norm Control

## Summary

Decision: **stop at smoke; do not expand to the image cell**.

The C55 clean/stress smoke compiled and ran on CUDA with unique artifacts, but the `spike_norm_reset` proxy failed the required gate. On clean IID sklearn digits it regressed early-loss AUC by **+1.10% vs AdamW**, above the allowed <=1% clean regression, and it was worse than the best clean control by **+4.91% early AUC**. On injected spike stress it was **+1.04% worse than the best control** and had final metric harm, so it did not beat AdamW/C-AdamW/AGC/global clipping/random reset controls by the required >=3% early-AUC margin.

The main smoke blocker is methodological: the low-threshold norm detector fired **6 resets on clean IID with 0 injected spikes**, so this proxy contaminates the clean regime rather than isolating rare spikes.

## Commands

```bash
uv run python -m py_compile /workspace/research/cycle-spike-norm-control/spike_norm_control_probe.py

uv run python /workspace/research/cycle-spike-norm-control/spike_norm_control_probe.py \
  --smoke \
  --device cuda \
  --output-dir /workspace/research/cycle-spike-norm-control/artifacts/C55_smoke_clean_spike_20260501T053000Z \
  --run-id C55_smoke_clean_spike_20260501T053000Z \
  --report-path /workspace/research/cycle-spike-norm-control/C55_smoke.md
```

## Smoke Setup

- Run ID: `C55_smoke_clean_spike_20260501T053000Z`
- Runtime: 1.07 sec
- Device: CUDA, <=2GB VRAM observed; peak allocated around 18.23 MB in smoke rows
- Tasks: `sklearn_digits_clean`, `sklearn_digits_spike`
- Seed: `0`
- Budget: 512 examples/config, batch 64, eval every 128 examples
- Spike stress: injected steps `2,5`, spike scale `25`, spike noise `1`
- Controls: AdamW, exact C-AdamW, AGC-style AdamW, global clipping, random reset, norm-stat transform only, reset only
- Proxy label: `spike_norm_reset` is a local GradientStabilizer/SPAM-like proxy, not a pinned official implementation

## Gate Results

| task | result | best control | early gap vs best | early gap vs AdamW | final loss gap vs best | acc gap pp | injected | detected | resets |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `sklearn_digits_clean` | fail clean regression | `cautious_adamw` | +4.91% | +1.10% | +16.67% | -23.40 | 0.0 | 6.0 | 6.0 |
| `sklearn_digits_spike` | fail stress gate | `cautious_adamw` | +1.04% | -0.73% | +2.75% | -5.29 | 2.0 | 6.0 | 6.0 |

Gate decision from `summary.json`: `stop_clean_iid_regression`.

## Negative Findings

- `spike_norm_reset` did not separate from C-AdamW: C-AdamW was the best control for both clean and spike smoke gates.
- Norm-stat transform alone was not sufficient: `spike_norm_only` improved over `spike_norm_reset` on stress but still did not beat the best control.
- Reset-only and same-count random reset did not rescue the spike stress.
- The clean detector is too aggressive in this proxy: false positives on clean data caused reset/state disturbance before any image-task expansion was justified.

## Artifacts

- Smoke report: `/workspace/research/cycle-spike-norm-control/C55_smoke.md`
- Summary: `/workspace/research/cycle-spike-norm-control/artifacts/C55_smoke_clean_spike_20260501T053000Z/summary.json`
- Gate CSV: `/workspace/research/cycle-spike-norm-control/artifacts/C55_smoke_clean_spike_20260501T053000Z/gate.csv`
- Aggregate CSV: `/workspace/research/cycle-spike-norm-control/artifacts/C55_smoke_clean_spike_20260501T053000Z/aggregate.csv`
- Seed sidecar: `/workspace/research/cycle-spike-norm-control/artifacts/C55_smoke_clean_spike_20260501T053000Z/seed_pairs.csv`
- Normalized CSV: `/workspace/research/cycle-spike-norm-control/artifacts/C55_smoke_clean_spike_20260501T053000Z/normalized_methodology.csv`
- Events: `/workspace/research/cycle-spike-norm-control/artifacts/C55_smoke_clean_spike_20260501T053000Z/events.jsonl`

## Changed Files

- `/workspace/research/cycle-spike-norm-control/spike_norm_control_probe.py`
- `/workspace/research/cycle-spike-norm-control/C55_smoke.md`
- `/workspace/reports/C55_spike_norm_control.md`
- Generated smoke artifacts under `/workspace/research/cycle-spike-norm-control/artifacts/C55_smoke_clean_spike_20260501T053000Z/`

## Recommendation

Do not admit the image cell or a full C55 run from this proxy. Archive the current spike-norm-reset implementation as smoke-negative. A revised cycle would need a stricter spike detector or externally specified spike/reset oracle before training expansion, and it should first prove zero or near-zero clean false positives.

## Limitations

- This was a one-seed smoke, intentionally stopped before image expansion.
- The proxy is not a pinned official GradientStabilizer/SPAM implementation.
- The spike stress is synthetic gradient contamination and may not represent natural large-model spikes.
- Methodology gate was not run because the smoke failed the expansion gate; normalized CSV and seed sidecar were still emitted for audit.
