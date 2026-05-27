# C90 APOLLO Structured-LR Memory Diagnostic Status

- Cycle ID: C90 APOLLO structured-LR memory diagnostic
- Manager: Planck, inherited by M2 Boole after Planck/runtime specialist limits; final local fast-lane execution by team lead because specialist slots were unavailable
- Workspace: `/workspace/research/cycle-apollo_structured_lr`
- Report: `/workspace/reports/C90_apollo_structured_lr.md`
- Run/artifact prefix: `C90_apollo_structured_lr`
- Current stage: fast-lane stage 2 diagnostic complete
- Decision: `stop_do_not_promote_to_training`
- Budget: CPU no-training diagnostic; no >2GB GPU

## Source Boundary

- Source: `APOLLO: SGD-like Memory, AdamW-level Performance`
- OpenReview: `https://openreview.net/forum?id=mJrPkdcZDj`
- Published: 2025-02-11
- Last modified: 2025-05-13
- Accessed: 2026-05-01
- Checked boundary: APOLLO approximates channel-wise learning-rate scaling with a low-rank auxiliary state using random projection; APOLLO-MINI uses tensor-wise scaling/rank-1 auxiliary subspace.
- Implementation label: proxy; official code/equations were not inspected.

## Completed Diagnostic

- Run ID: `C90_apollo_structured_lr_20260501T_local_cpu_proxy_rerun`
- Gate: `0/5` pass cells, required `4/5`
- Stable geometry cells: `5/5`
- Methodology gate: compatible, return code `0`
- Max RSS: `676.3 MB`

Best equal/lower-byte controls beat or matched APOLLO-like scaling in all cells. Dominant controls were same-byte periodic SVD on low-rank/regime-shift analytic streams and row/column v-scaling on channel-drift and sklearn digits layers.

## Commands

```bash
uv run python -m py_compile /workspace/research/cycle-apollo_structured_lr/run_c90_apollo_structured_lr_diagnostic.py
uv run python /workspace/research/cycle-apollo_structured_lr/run_c90_apollo_structured_lr_diagnostic.py --out-dir /workspace/research/cycle-apollo_structured_lr/artifacts/C90_apollo_structured_lr_20260501T_local_cpu_proxy_rerun --seeds 9001,9002,9003 --batch-count 24 --batch-size 64 --analytic-steps 24
```

## Artifact Paths

- `/workspace/research/cycle-apollo_structured_lr/artifacts/C90_apollo_structured_lr_20260501T_local_cpu_proxy_rerun/summary.json`
- `/workspace/research/cycle-apollo_structured_lr/artifacts/C90_apollo_structured_lr_20260501T_local_cpu_proxy_rerun/diagnostic_rows.csv`
- `/workspace/research/cycle-apollo_structured_lr/artifacts/C90_apollo_structured_lr_20260501T_local_cpu_proxy_rerun/aggregate.csv`
- `/workspace/research/cycle-apollo_structured_lr/artifacts/C90_apollo_structured_lr_20260501T_local_cpu_proxy_rerun/gate.csv`
- `/workspace/research/cycle-apollo_structured_lr/artifacts/C90_apollo_structured_lr_20260501T_local_cpu_proxy_rerun/normalized_methodology.csv`
- `/workspace/research/cycle-apollo_structured_lr/artifacts/C90_apollo_structured_lr_20260501T_local_cpu_proxy_rerun/seed_sidecar.csv`
- `/workspace/research/cycle-apollo_structured_lr/artifacts/C90_apollo_structured_lr_20260501T_local_cpu_proxy_rerun/methodology_gate`

## Current Decision

Stop. Do not promote APOLLO-like structured LR scaling to optimizer training from this source-boundary proxy.
