# C95 SoftSignSGD/S3 Dynamics Diagnostic

## Summary

Decision: **stop_archive**.

The S3-like abstract-level proxy showed a narrow spike-stream advantage but failed the full gate. It passed `1/2` required spike/nonstationary scenarios and had stationary regret versus Nesterov. The gate required both spike and nonstationary passes with no stationary regression.

## Source Boundary

- Source: `SoftSignSGD(S3): An Enhanced Optimizer for Practical DNN Training and Loss Spikes Minimization Beyond Adam`.
- arXiv: `https://arxiv.org/abs/2507.06464`.
- Version/date: arXiv:2507.06464v1; submitted `2025-07-09`; accessed `2026-05-01`.
- Checked source boundary: the abstract claims a flexible `p`-th order denominator, unified EMA coefficients that bound updates to `[-1, 1]`, and an equivalent Nesterov accelerated-gradient module.
- Proxy warning: local rows are abstract-level p-denominator/bounded-update proxies, not official equations or code.

## Commands

```bash
uv run python -m py_compile research/cycle-softsignsgd_s3/softsignsgd_s3_diag.py
uv run python research/cycle-softsignsgd_s3/softsignsgd_s3_diag.py --out-dir /workspace/research/cycle-softsignsgd_s3/artifacts/C95_softsignsgd_s3_20260501T_local_proxy --steps 180 --seed 9501
```

## Gate Results

| scenario | best S3 | S3 LR | S3 regret | best control | control regret | pass |
|---|---|---:|---:|---|---:|---|
| `spiky_quadratic` | `s3_proxy_p4_nag` | 0.3 | 149.771 | `adamw` | 161.809 | true |
| `nonstationary_curvature` | `s3_proxy_p4_nag` | 1.0 | 33.092 | `adamw` | 30.375 | false |
| `stationary_quadratic` | `s3_proxy_p4_nag` | 1.0 | 67.131 | `nesterov` | 31.997 | stationary regression |

Gate rule: continue only if S3 proxy beats best-control regret by at least `5%` without worse spike counts in both spike/nonstationary scenarios and has no stationary regression.

Observed:

- Spike/nonstationary passes: `1`.
- Required passes: `2`.
- Stationary regression: `true`.
- Decision: `stop_archive`.

## Artifacts

- Script: `/workspace/research/cycle-softsignsgd_s3/softsignsgd_s3_diag.py`
- Summary: `/workspace/research/cycle-softsignsgd_s3/artifacts/C95_softsignsgd_s3_20260501T_local_proxy/summary.json`
- Dynamics rows: `/workspace/research/cycle-softsignsgd_s3/artifacts/C95_softsignsgd_s3_20260501T_local_proxy/dynamics_rows.csv`
- Gate rows: `/workspace/research/cycle-softsignsgd_s3/artifacts/C95_softsignsgd_s3_20260501T_local_proxy/gate.csv`
- Status: `/workspace/research/cycle-softsignsgd_s3/C95_status.md`

## Interpretation

The p=4/NAG proxy is worth noting as a spike-control shape: it beat AdamW on the synthetic spiky quadratic at equal spike count. But the same proxy failed to beat AdamW in the nonstationary curvature replay and was much worse than tuned Nesterov on the stationary replay. This is not enough to justify optimizer training from a proxy implementation.

## Limitations

- The local S3 rows are abstract-level proxies, not official equations/code.
- Only deterministic scalar/2D dynamics were tested.
- Spike count and cumulative regret are proxy metrics, not neural training loss or validation accuracy.

## Recommendation

Stop C95. Keep S3 as a possible spike-control source label, but do not admit training unless official equations/code show a mechanism that beats AdamW/RMSprop/sign/clipping/Nesterov controls on both spike and nonstationary dynamics without stationary regret.
