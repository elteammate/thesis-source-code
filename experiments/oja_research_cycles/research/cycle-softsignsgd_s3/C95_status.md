# C95 SoftSignSGD/S3 Dynamics Diagnostic Status

- Cycle ID: C95 SoftSignSGD/S3 dynamics diagnostic
- Owner: team lead local lane
- Workspace: `/workspace/research/cycle-softsignsgd_s3`
- Report: `/workspace/reports/C95_softsignsgd_s3.md`
- Source: `https://arxiv.org/abs/2507.06464`
- Decision: `stop_archive`
- Run ID: `C95_softsignsgd_s3_20260501T_local_proxy`

## Result

The S3-like abstract-level p-denominator/bounded-update proxy failed the fast-lane gate.

- Spike/nonstationary passes: `1/2`
- Required passes: `2/2`
- Stationary regression: `true`
- Best narrow positive: `s3_proxy_p4_nag` on `spiky_quadratic`, regret `149.771` vs AdamW `161.809`
- Main blockers: nonstationary curvature lost to AdamW, stationary replay lost to Nesterov

## Commands

```bash
uv run python -m py_compile research/cycle-softsignsgd_s3/softsignsgd_s3_diag.py
uv run python research/cycle-softsignsgd_s3/softsignsgd_s3_diag.py --out-dir /workspace/research/cycle-softsignsgd_s3/artifacts/C95_softsignsgd_s3_20260501T_local_proxy --steps 180 --seed 9501
```

## Artifacts

- `/workspace/research/cycle-softsignsgd_s3/artifacts/C95_softsignsgd_s3_20260501T_local_proxy/summary.json`
- `/workspace/research/cycle-softsignsgd_s3/artifacts/C95_softsignsgd_s3_20260501T_local_proxy/dynamics_rows.csv`
- `/workspace/research/cycle-softsignsgd_s3/artifacts/C95_softsignsgd_s3_20260501T_local_proxy/gate.csv`

## Current Decision

Stop. Do not promote S3-like bounded p-denominator dynamics to training from this proxy.
