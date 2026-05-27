# C83 AdaMuon Geometry Diagnostic Status

Decision: `stop`.

This is a no-training update-geometry diagnostic for an AdaMuon-like proxy. It
does not claim official implementation faithfulness or optimizer quality.

## Source

- Source: OpenReview ICLR 2026 submission, `AdaMuon: Adaptive Muon Optimizer`
- URL: https://openreview.net/forum?id=OpxVAHFmkL
- Modified date used: `2026-02-11`
- Proxy label: `is_proxy=true`, `proxy_target=AdaMuon`

## Commands

```bash
uv run python -m py_compile research/cycle-adamuon_geometry_diagnostic/adamuon_geometry_diagnostic.py
uv run python research/cycle-adamuon_geometry_diagnostic/adamuon_geometry_diagnostic.py --output-dir /workspace/research/cycle-adamuon_geometry_diagnostic --report-path /workspace/reports/C83_adamuon_geometry_diagnostic.md --run-id C83_adamuon_geometry_20260501T062000Z --tasks sklearn_digits --seeds 0,1,2 --batches 12 --batch-size 64 --digits-train-size 1200 --digits-eval-size 360 --hidden 96 --polar svd --ns-steps 5 --torch-threads 1 --beta 0.95 --adam-beta1 0.9 --adam-beta2 0.95 --eps 1e-8 --rms-target 0.2 --device cpu
```

## Metrics

- Task/model: sklearn digits tiny MLP, matrix gradients only
- Seeds: `0,1,2`
- Batches per seed: `12`
- Normalized diagnostic rows: `972`
- Nonfinite count: `0`
- Median AdaMuon max-control cosine: `0.8817`
- AdaMuon max-control cosine by matrix: `0.8619`, `0.8817`, `0.9724`
- AdaMuon polar residual by matrix: `1.05`, `0.8876`, `0.4154`
- Muon/sign-Muon polar residuals: near `1e-6`
- AdaMuon persistent state: `2x` Muon proxy state

## Interpretation

The AdaMuon proxy is directionally distinct from raw Muon on hidden matrices,
but mostly tracks sign-Muon and loses the clean orthogonal conditioning signal.
The diagnostic does not show a clear no-training stability or conditioning
advantage over stopped Muon/sign/RMS controls.

## Artifacts

- `/workspace/research/cycle-adamuon_geometry_diagnostic/adamuon_geometry_diagnostic.py`
- `/workspace/research/cycle-adamuon_geometry_diagnostic/normalized_diagnostic_rows.csv`
- `/workspace/research/cycle-adamuon_geometry_diagnostic/aggregate_metrics.csv`
- `/workspace/research/cycle-adamuon_geometry_diagnostic/summary.json`
- `/workspace/research/cycle-adamuon_geometry_diagnostic/openreview_adamuon_2026-02-11.pdf`
- `/workspace/research/cycle-adamuon_geometry_diagnostic/openreview_adamuon_2026-02-11.txt`
- `/workspace/reports/C83_adamuon_geometry_diagnostic.md`

## Recommendation

Do not run a training smoke for C83. Archive this AdaMuon proxy lane unless a
future lead-approved source-faithful implementation shows a different geometry
from this proxy.

## Changed Files

- `/workspace/research/cycle-adamuon_geometry_diagnostic/adamuon_geometry_diagnostic.py`
- `/workspace/research/cycle-adamuon_geometry_diagnostic/C83_status.md`
- `/workspace/reports/C83_adamuon_geometry_diagnostic.md`
