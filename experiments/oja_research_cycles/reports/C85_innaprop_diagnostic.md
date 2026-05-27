# C85 INNAprop Diagnostic

## Status

Decision: **stop_no_training**.

This is a fast-lane Stage 2 diagnostic only. It is source-bounded local proxy evidence, not a training run and not an INNAprop superiority claim.

## Cycle

- Cycle ID: C85 INNAprop diagnostic
- Manager: Planck
- Workspace: `/workspace/research/cycle-innaprop_diagnostic`
- Run ID: `C85_innaprop_diagnostic_20260501T_stage2_cpu_proxy`
- Run/artifact prefix: `C85_innaprop_diagnostic`
- Stage: fast-lane stage 2 diagnostic

## Source

- Source: `A second-order-like optimizer with adaptive gradient scaling for deep learning`
- OpenReview: https://openreview.net/forum?id=3khtiJDXQW
- PDF: https://openreview.net/pdf?id=3khtiJDXQW
- Venue/status/date: accepted TMLR; published 2025-12-03; accessed 2026-05-01
- Source trigger: INNAprop combines INNA dynamics with RMSprop adaptive gradient scaling while keeping AdamW/SGD-like memory/compute and improving some LLM settings.

Equation used for the INNAprop-like rows: Algorithm 1 recurrence with RMSprop EMA `v`, phase variable `psi`, decoupled weight decay, bias-corrected RMSprop denominator, and the well-posedness condition `lr < beta`. Rows remain `is_proxy=true` because the recurrence is applied to synthetic deterministic objectives and fixed-gradient geometry, not the source training setup.

## Commands

```bash
uv run --with numpy --with scikit-learn python -m py_compile /workspace/research/cycle-innaprop_diagnostic/innaprop_diagnostic.py
uv run --with numpy --with scikit-learn python /workspace/research/cycle-innaprop_diagnostic/innaprop_diagnostic.py --run-id C85_innaprop_diagnostic_20260501T_stage2_cpu_proxy --output-dir /workspace/research/cycle-innaprop_diagnostic/artifacts/C85_innaprop_diagnostic_20260501T_stage2_cpu_proxy --report-path /workspace/reports/C85_innaprop_diagnostic.md --status-path /workspace/research/cycle-innaprop_diagnostic/C85_status.md --py-compile-status pass --py-compile-command 'uv run --with numpy --with scikit-learn python -m py_compile /workspace/research/cycle-innaprop_diagnostic/innaprop_diagnostic.py'
uv run python /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py --normalized-csv /workspace/research/cycle-innaprop_diagnostic/artifacts/C85_innaprop_diagnostic_20260501T_stage2_cpu_proxy/normalized_methodology.csv --source C85 --out-dir /workspace/research/cycle-innaprop_diagnostic/artifacts/C85_innaprop_diagnostic_20260501T_stage2_cpu_proxy/methodology_gate
```

- `py_compile`: `pass`
- Diagnostic wall time: `10.232` seconds
- Methodology gate status: `pass`
- Digits no-update geometry: `completed`

## Artifacts

- `dynamics_rows`: `/workspace/research/cycle-innaprop_diagnostic/artifacts/C85_innaprop_diagnostic_20260501T_stage2_cpu_proxy/dynamics_rows.csv`
- `per_config`: `/workspace/research/cycle-innaprop_diagnostic/artifacts/C85_innaprop_diagnostic_20260501T_stage2_cpu_proxy/per_config.csv`
- `aggregate`: `/workspace/research/cycle-innaprop_diagnostic/artifacts/C85_innaprop_diagnostic_20260501T_stage2_cpu_proxy/aggregate.csv`
- `gate`: `/workspace/research/cycle-innaprop_diagnostic/artifacts/C85_innaprop_diagnostic_20260501T_stage2_cpu_proxy/gate.csv`
- `normalized_methodology`: `/workspace/research/cycle-innaprop_diagnostic/artifacts/C85_innaprop_diagnostic_20260501T_stage2_cpu_proxy/normalized_methodology.csv`
- `trajectory_sidecar`: `/workspace/research/cycle-innaprop_diagnostic/artifacts/C85_innaprop_diagnostic_20260501T_stage2_cpu_proxy/trajectory_sidecar.csv`
- `digits_geometry`: `/workspace/research/cycle-innaprop_diagnostic/artifacts/C85_innaprop_diagnostic_20260501T_stage2_cpu_proxy/digits_geometry_rows.csv`
- `summary`: `/workspace/research/cycle-innaprop_diagnostic/artifacts/C85_innaprop_diagnostic_20260501T_stage2_cpu_proxy/summary.json`
- `methodology_gate`: `/workspace/research/cycle-innaprop_diagnostic/artifacts/C85_innaprop_diagnostic_20260501T_stage2_cpu_proxy/methodology_gate`
- `report`: `/workspace/reports/C85_innaprop_diagnostic.md`
- `status`: `/workspace/research/cycle-innaprop_diagnostic/C85_status.md`

## Gate Verdict

- Recommendation: `stop_no_training`
- Continue candidates: `0`
- Explained by C82 controls: `5`
- Too close to control update geometry: `0`
- Worse on nonstationary replay: `0`
- Best proxy row: `scalar_quadratic` / `innaprop_proxy_a0p5_b1` / wd `0.01`
- Proxy max stable LR vs best control: `0.8` vs `1.2`
- Cosines to RMSprop / AdamW beta1=0 / momentum-or-Nesterov: `0.9259630899760669`, `0.9259630899760669`, `0.202485813817842`

Gate interpretation: stop unless a proxy row shows a stability/conditioning region not explained by RMSprop, AdamW, momentum/Nesterov, or C82 schedule/reset/clipping/epsilon-floor controls.

## Proxy Identity

- `method_identity`: INNAprop-like rows use `innaprop_proxy_*` identities.
- `is_proxy`: `true` for all INNAprop-like rows.
- `proxy_target`: `INNAprop`.
- `proxy_faithfulness`: `medium`, source Algorithm 1 recurrence on synthetic objectives; low for external performance claims.

## Stability And Geometry

| objective | method | wd | max stable LR | best final objective | regret | state bytes | cos RMSprop | cos AdamW b1=0 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| scalar_quadratic | innaprop_proxy_a0p5_b1 | 0.01 | 0.8 | 3.80154e-242 | 15.8286 | 16 | 0.9259630899760669 | 0.9259630899760669 |
| scalar_quadratic | innaprop_proxy_a0p5_b1 | 0.0 | 0.8 | 1.56207e-248 | 16.8344 | 16 | 0.9236205441314629 | 0.9236205441314629 |
| scalar_quadratic | innaprop_proxy_a1_b1_adamw_b1zero_degeneracy | 0.01 | 0.8 | 6.33753e-319 | 23.5331 | 16 | 1.0 | 1.0 |
| scalar_quadratic | innaprop_proxy_a1_b1_adamw_b1zero_degeneracy | 0.0 | 0.8 | 0 | 24.9036 | 16 | 1.0 | 1.0 |
| nonstationary_scalar | innaprop_proxy_a0p5_b1 | 0.01 | nan | 0.00149644 | 51.2517 | 16 | 0.9785302753927022 | 0.9785302753927022 |
| nonstationary_scalar | innaprop_proxy_a0p5_b1 | 0.0 | 0.8 | 2.2432e-19 | 52.1457 | 16 | 0.9784253550603552 | 0.9784253550603552 |

C82 fields are emitted in `dynamics_rows.csv` and `aggregate.csv`: `classification`, `tail_range`, `tail_drift`, `oscillation_score`, `update_norm_p95`, LR/beta/WD/epsilon tags, schedule/reset/clipping flags, and state-byte fields.

## Methodology Gate

- Status: `pass`
- Output dir: `/workspace/research/cycle-innaprop_diagnostic/artifacts/C85_innaprop_diagnostic_20260501T_stage2_cpu_proxy/methodology_gate`
- Return code: `0`

## Limitations

- CPU deterministic scalar/2D/fixed-gradient proxy only; no training and no convergence claim.
- The INNAprop recurrence is source-bounded, but implementation details from the public codebase were not treated as authoritative for this diagnostic.
- Synthetic losses can expose stability and geometry degeneracy, not real LLM/CV performance.
- Single deterministic replay has no seed variance estimate except the optional fixed-gradient sidecar.
- The methodology gate is a historical optimizer-probe audit; for C85 it is used as a schema/risk check, not as a promotion rule.

## Recommendation

Stop. Do not promote a larger/training run from this proxy unless Planck asks for a different, source-faithful implementation or a new hypothesis; the observed proxy behavior is either control-explained, geometry-close to RMSprop/AdamW beta1=0/momentum controls, or worse on nonstationary replay.

## Changed Files

- `/workspace/research/cycle-innaprop_diagnostic/innaprop_diagnostic.py`
- `/workspace/research/cycle-innaprop_diagnostic/C85_status.md`
- `/workspace/reports/C85_innaprop_diagnostic.md`
- `/workspace/research/cycle-innaprop_diagnostic/artifacts/C85_innaprop_diagnostic_20260501T_stage2_cpu_proxy/dynamics_rows.csv`
- `/workspace/research/cycle-innaprop_diagnostic/artifacts/C85_innaprop_diagnostic_20260501T_stage2_cpu_proxy/per_config.csv`
- `/workspace/research/cycle-innaprop_diagnostic/artifacts/C85_innaprop_diagnostic_20260501T_stage2_cpu_proxy/aggregate.csv`
- `/workspace/research/cycle-innaprop_diagnostic/artifacts/C85_innaprop_diagnostic_20260501T_stage2_cpu_proxy/gate.csv`
- `/workspace/research/cycle-innaprop_diagnostic/artifacts/C85_innaprop_diagnostic_20260501T_stage2_cpu_proxy/normalized_methodology.csv`
- `/workspace/research/cycle-innaprop_diagnostic/artifacts/C85_innaprop_diagnostic_20260501T_stage2_cpu_proxy/trajectory_sidecar.csv`
- `/workspace/research/cycle-innaprop_diagnostic/artifacts/C85_innaprop_diagnostic_20260501T_stage2_cpu_proxy/digits_geometry_rows.csv`
- `/workspace/research/cycle-innaprop_diagnostic/artifacts/C85_innaprop_diagnostic_20260501T_stage2_cpu_proxy/summary.json`
- `/workspace/research/cycle-innaprop_diagnostic/artifacts/C85_innaprop_diagnostic_20260501T_stage2_cpu_proxy/methodology_gate`
- `/workspace/reports/C85_innaprop_diagnostic.md`
- `/workspace/research/cycle-innaprop_diagnostic/C85_status.md`
