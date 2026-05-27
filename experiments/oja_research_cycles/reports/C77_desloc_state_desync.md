# C77 DES-LOC Adaptive-State Desynchronization Replay

## Status

Decision: **stop_no_distributed_promotion**.

This is a deterministic local proxy/replay diagnostic only. It is not a real
distributed run and does not support external DES-LOC superiority claims.

## Cycle

- Cycle ID: C77 DES-LOC adaptive-state desynchronization replay
- Manager: Planck
- Workspace: `/workspace/research/cycle-desloc-state-desync`
- Run/artifact prefix: `C77_desloc_state_desync`
- Stage: fast-lane stage 2 diagnostic

## Method

The diagnostic collected fixed-parameter per-worker gradients from a sklearn
digits MLP and replayed optimizer-state rules over identical cached gradient
streams. The synchronized AdamW reference averages worker gradients every step
and updates shared AdamW state. Local/desynchronized variants update worker-local
`m`/`v`, optionally synchronize state periodically, or delay all-reduced update
application. Predicted one-step loss decrease is `dot(current_avg_gradient,
descent_direction)`, so larger positive values are better.

All rows are marked proxy with target
`distributed_adaptive_optimizer_state_desynchronization`.

## Key Metrics

- Best observed local/desync variant: `stale_m_sync1_v_sync4` with mean cosine `0.752447` and predicted-decrease gap `0.336673` versus synchronized AdamW.
- Worst delayed-allreduce cosine: `delayed_allreduce_k4` at `0.966760`.
- Best periodic state-sync control: `periodic_state_sync_k8` with mean cosine `0.991387` and predicted-decrease gap `-0.153039`.
- Scalar-v control predicted-decrease gap: `0.727483`.
- Max nonfinite count: `0`.
- Max RSS: `820.92 MB`.

## Gate

Recommendation: **stop_no_distributed_promotion**.

The replay did not find a desync-aware rule that improves or protects against a
measurable failure unmatched by periodic state sync or simple controls. Local
and delayed state mainly changed the AdamW reference direction, while cheap
controls were sufficient to explain or match the narrow proxy behavior.

## Artifacts

- Diagnostic rows: `/workspace/research/cycle-desloc-state-desync/artifacts/C77_desloc_state_desync_20260501T000000Z/diagnostic_rows.csv`
- Aggregate rows: `/workspace/research/cycle-desloc-state-desync/artifacts/C77_desloc_state_desync_20260501T000000Z/aggregate.csv`
- Gate rows: `/workspace/research/cycle-desloc-state-desync/artifacts/C77_desloc_state_desync_20260501T000000Z/gate.csv`
- Normalized methodology rows: `/workspace/research/cycle-desloc-state-desync/artifacts/C77_desloc_state_desync_20260501T000000Z/normalized_methodology.csv`
- Seed sidecar: `/workspace/research/cycle-desloc-state-desync/artifacts/C77_desloc_state_desync_20260501T000000Z/seed_sidecar.csv`
- Summary: `/workspace/research/cycle-desloc-state-desync/artifacts/C77_desloc_state_desync_20260501T000000Z/summary.json`
- JSONL log: `/workspace/research/cycle-desloc-state-desync/artifacts/C77_desloc_state_desync_20260501T000000Z/run.jsonl`
- Methodology gate output: `/workspace/research/cycle-desloc-state-desync/artifacts/C77_desloc_state_desync_20260501T000000Z/methodology_gate`

## Commands

```text
uv run --with torch --with scikit-learn --with numpy /workspace/research/cycle-desloc-state-desync/desloc_state_desync_replay.py --output-dir /workspace/research/cycle-desloc-state-desync/artifacts/C77_desloc_state_desync_20260501T000000Z --seeds 0,1,2 --worker-counts 2,4 --steps 96 --batch-size 32 --torch-threads 1
uv run /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py --normalized-csv /workspace/research/cycle-desloc-state-desync/artifacts/C77_desloc_state_desync_20260501T000000Z/normalized_methodology.csv --seed-csv /workspace/research/cycle-desloc-state-desync/artifacts/C77_desloc_state_desync_20260501T000000Z/seed_sidecar.csv --source C77_desloc_state_desync --out-dir /workspace/research/cycle-desloc-state-desync/artifacts/C77_desloc_state_desync_20260501T000000Z/methodology_gate
uv run python -m py_compile /workspace/research/cycle-desloc-state-desync/desloc_state_desync_replay.py
```

## Limitations

- Fixed-parameter replay removes model-trajectory feedback and cannot prove real
  multi-node optimizer behavior.
- Communication bytes are float32 payload estimates, not network-topology wall
  time measurements.
- Only sklearn digits tiny MLP CPU traces were used; no MNIST/Fashion-MNIST or
  GPU run was launched under the fast-lane budget.
- C-AdamW is included only as a local cautious-mask control, not as a tuned
  external optimizer baseline.
