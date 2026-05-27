# C83 AdaMuon Update-Geometry Diagnostic

## Source and Proxy Boundary

- Source: [AdaMuon: Adaptive Muon Optimizer](https://openreview.net/forum?id=OpxVAHFmkL).
- OpenReview modified date used for this diagnostic: 2026-02-11.
- Local PDF artifact: `/workspace/research/cycle-adamuon_geometry_diagnostic/openreview_adamuon_2026-02-11.pdf`.
- Proxy warning: Local AdaMuon is_proxy=true: this diagnostic follows the public OpenReview algorithm text at a proxy level, but does not verify author code or exact implementation details.
- No official AdaMuon code was verified. The proxy is not evidence of implementation faithfulness.

## Proxy Equation

- Gradient stream: fixed tiny MLP on sklearn digits; no parameter updates are applied.
- AdamW proxy: `m_t=0.9 m_(t-1)+(1-0.9) g_t`, `v_t=0.95 v_(t-1)+(1-0.95) g_t^2`, then bias-corrected `m_hat/(sqrt(v_hat)+eps)`.
- Muon proxy: `M_t=0.95 M_(t-1)+g_t`, then `polar(M_t)`.
- sign-Muon: `polar(sign(M_t))`, using +1 for zero entries.
- AdaMuon proxy: `M_t=0.95 M_(t-1)+g_t`; `O_t=polar(sign(M_t))`; `V_t=0.95 V_(t-1)+(1-0.95) O_t^2`; `O_hat=O_t/(sqrt(V_t)+eps)`; update is RMS-scaled to `0.2`.
- Polar method for this run: `svd`. SVD uses `U @ Vh`; Newton-Schulz uses the Muon zeropower coefficients with `5` steps when selected.
- C-AdamW local control: AdamW proxy masked where `adamw_update * grad <= 0`, with surviving entries divided by keep fraction.
- `polar_residual` is scale-invariant, so scalar RMS rescaling of an orthogonal matrix still has residual near zero.

## Commands

```bash
uv run python -m py_compile research/cycle-adamuon_geometry_diagnostic/adamuon_geometry_diagnostic.py
uv run python research/cycle-adamuon_geometry_diagnostic/adamuon_geometry_diagnostic.py --output-dir /workspace/research/cycle-adamuon_geometry_diagnostic --report-path /workspace/reports/C83_adamuon_geometry_diagnostic.md --run-id C83_adamuon_geometry_20260501T062000Z --tasks sklearn_digits --seeds 0,1,2 --batches 12 --batch-size 64 --digits-train-size 1200 --digits-eval-size 360 --hidden 96 --polar svd --ns-steps 5 --torch-threads 1 --beta 0.95 --adam-beta1 0.9 --adam-beta2 0.95 --eps 1e-08 --rms-target 0.2 --device cpu
```

## Run

- Run ID: `C83_adamuon_geometry_20260501T062000Z`.
- Device: `cpu`; torch threads: 1; elapsed: 0.76 sec.
- Tasks: sklearn_digits; seeds: 0, 1, 2; batches per seed: 12; batch size: 64.
- Normalized rows: 972.

## AdaMuon Proxy Aggregate

| matrix | shape | max control cosine | cos AdamW | cos Muon | cos sign-Muon | cos RMS-Muon | RMS/AdamW | polar residual | state bytes | transient bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| net.0.weight | 96x64 | 0.8619 | 0.4858 | 0.1647 | 0.8619 | 0.1647 | 0.3355 | 1.05 | 49152 | 237824 |
| net.2.weight | 96x96 | 0.8817 | 0.4486 | 0.1129 | 0.8817 | 0.1129 | 0.3272 | 0.8876 | 73728 | 369024 |
| net.4.weight | 10x96 | 0.9724 | 0.8746 | 0.5654 | 0.9724 | 0.5654 | 0.2884 | 0.4154 | 7680 | 35000 |

## Main Control Table

| matrix | method | cos AdamW | cos Muon | cos sign-Muon | RMS/AdamW | polar residual | norm err vs AdamW | nonfinite |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| net.0.weight | adamuon_proxy | 0.4858 | 0.1647 | 0.8619 | 0.3355 | 1.05 | 0.6645 | 0 |
| net.0.weight | adamw_proxy | 1 | 0.3233 | 0.4712 | 1 | 3.501 | 0 | 0 |
| net.0.weight | c_adamw_local | 0.941 | 0.3162 | 0.3864 | 1.65 | 3.509 | 0.6502 | 0 |
| net.0.weight | muon_proxy | 0.3233 | 1 | 0.1922 | 0.1712 | 1.02e-06 | 0.8288 | 0 |
| net.0.weight | rms_rescaled_muon | 0.3233 | 1 | 0.1922 | 0.3355 | 1.022e-06 | 0.6645 | 0 |
| net.0.weight | scalar_rms_grad_to_adamw | 0.6291 | 0.3052 | 0.1909 | 1 | 4.911 | 1.693e-07 | 0 |
| net.0.weight | sign_muon | 0.4712 | 0.1922 | 1 | 0.1712 | 1.112e-06 | 0.8288 | 0 |
| net.2.weight | adamuon_proxy | 0.4486 | 0.1129 | 0.8817 | 0.3272 | 0.8876 | 0.6728 | 0 |
| net.2.weight | adamw_proxy | 1 | 0.2628 | 0.4605 | 1 | 3.49 | 0 | 0 |
| net.2.weight | c_adamw_local | 0.9389 | 0.2551 | 0.375 | 1.562 | 3.517 | 0.5616 | 0 |
| net.2.weight | muon_proxy | 0.2628 | 1 | 0.1325 | 0.167 | 1.111e-06 | 0.833 | 0 |
| net.2.weight | rms_rescaled_muon | 0.2628 | 1 | 0.1325 | 0.3272 | 1.112e-06 | 0.6728 | 0 |
| net.2.weight | scalar_rms_grad_to_adamw | 0.5487 | 0.239 | 0.1498 | 1 | 6.135 | 1.767e-07 | 0 |
| net.2.weight | sign_muon | 0.4605 | 0.1325 | 1 | 0.167 | 1.246e-06 | 0.833 | 0 |
| net.4.weight | adamuon_proxy | 0.8746 | 0.5654 | 0.9724 | 0.2884 | 0.4154 | 0.7116 | 0 |
| net.4.weight | adamw_proxy | 1 | 0.631 | 0.8495 | 1 | 0.6781 | 0 | 0 |
| net.4.weight | c_adamw_local | 0.9572 | 0.6106 | 0.7714 | 1.271 | 0.7093 | 0.2715 | 0 |
| net.4.weight | muon_proxy | 0.631 | 1 | 0.5861 | 0.1472 | 5.683e-07 | 0.8528 | 0 |
| net.4.weight | rms_rescaled_muon | 0.631 | 1 | 0.5861 | 0.2884 | 5.703e-07 | 0.7116 | 0 |
| net.4.weight | scalar_rms_grad_to_adamw | 0.5335 | 0.6162 | 0.438 | 1 | 1.695 | 4.849e-08 | 0 |
| net.4.weight | sign_muon | 0.8495 | 0.5861 | 1 | 0.1472 | 6.073e-07 | 0.8528 | 0 |

## Gate Decision

- Decision: **stop**.
- Reason: AdaMuon proxy is directionally distinct, but its scale-invariant polar residual is worse than a Muon-like orthogonal update.
- Median AdaMuon max-control cosine: 0.8817.
- Median AdaMuon scale-invariant polar residual: 0.8876.
- Persistent state ratio vs Muon proxy: 2x.
- Smoke proposed: **no**.

## Artifacts

- `normalized_rows`: `/workspace/research/cycle-adamuon_geometry_diagnostic/normalized_diagnostic_rows.csv`
- `aggregate_metrics`: `/workspace/research/cycle-adamuon_geometry_diagnostic/aggregate_metrics.csv`
- `summary`: `/workspace/research/cycle-adamuon_geometry_diagnostic/summary.json`
- `source_pdf`: `/workspace/research/cycle-adamuon_geometry_diagnostic/openreview_adamuon_2026-02-11.pdf`
- `source_text`: `/workspace/research/cycle-adamuon_geometry_diagnostic/openreview_adamuon_2026-02-11.txt`

## Changed Files

- `research/cycle-adamuon_geometry_diagnostic/adamuon_geometry_diagnostic.py`
- `reports/C83_adamuon_geometry_diagnostic.md`

## Limitations

- No parameter updates or training were run, so this only tests pre-training update geometry under fixed-model gradient streams.
- The task is sklearn digits with a tiny MLP; no large-model, bf16, distributed, or GPU behavior is validated.
- The AdaMuon row is a proxy derived from paper text/PDF extraction, not verified against official code.
- SVD polar was used by default for a cheap exact local polar factor; Newton-Schulz approximation quality is not the default gate signal unless rerun with `--polar newton_schulz`.

## Recommendation

Stop C83 at this diagnostic. The proxy does not show a clean no-training conditioning advantage over the stopped Muon/sign/RMS control family sufficient to justify a training smoke.
