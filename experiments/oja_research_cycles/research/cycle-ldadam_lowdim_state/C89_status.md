# C89 Status: LDAdam Low-Dimensional State Diagnostic

Manager: M2 Boole.

Decision: **stop_do_not_promote_to_training**. No smoke run is proposed.

Run: `/workspace/research/cycle-ldadam_lowdim_state/artifacts/C89_ldadam_lowdim_state_20260501T063000Z`.

Commands passed:

```bash
uv run python -m py_compile /workspace/research/cycle-ldadam_lowdim_state/run_c89_ldadam_lowdim_state.py
uv run python /workspace/research/cycle-ldadam_lowdim_state/run_c89_ldadam_lowdim_state.py --out-dir /workspace/research/cycle-ldadam_lowdim_state/artifacts/C89_ldadam_lowdim_state_20260501T063000Z --batch-count 32 --batch-size 64 --seeds 8901,8902,8903 --hidden-dims 16,32,64 --max-rank 4 --refresh-interval 4 --beta1 0.9 --beta2 0.99
```

Key result: LDAdam-like projection-aware state/error-feedback proxy beat same-rank naive, periodic-SVD, and random projected controls on all six sklearn digits MLP layer cells, but failed absolute AdamW update geometry with selected-rank cosines `0.662` to `0.759`, relative update-norm errors `0.662` to `0.848`, and residual energy growth around `20x` to `28x`.

Gate: `0/6` cells passed; required `4/6`. Stop reasons: `passed_0_of_6_cells_required_4`, `error_feedback_energy_growth`.

Artifacts:

- Report: `/workspace/reports/C89_ldadam_lowdim_state.md`
- Summary JSON: `/workspace/research/cycle-ldadam_lowdim_state/artifacts/C89_ldadam_lowdim_state_20260501T063000Z/summary.json`
- Diagnostic CSV: `/workspace/research/cycle-ldadam_lowdim_state/artifacts/C89_ldadam_lowdim_state_20260501T063000Z/diagnostic_rows.csv`
- Aggregate CSV: `/workspace/research/cycle-ldadam_lowdim_state/artifacts/C89_ldadam_lowdim_state_20260501T063000Z/aggregate.csv`
- Gate CSV: `/workspace/research/cycle-ldadam_lowdim_state/artifacts/C89_ldadam_lowdim_state_20260501T063000Z/gate.csv`
- Seed sidecar: `/workspace/research/cycle-ldadam_lowdim_state/artifacts/C89_ldadam_lowdim_state_20260501T063000Z/seed_sidecar.csv`
- Source PDF/text: `/workspace/research/cycle-ldadam_lowdim_state/artifacts/source/`

Recommendation: return stop decision to M2 Boole. A larger optimizer-training run is not warranted unless exact official LDAdam code or a corrected proxy first demonstrates bounded residual energy and AdamW geometry near the gate thresholds.
