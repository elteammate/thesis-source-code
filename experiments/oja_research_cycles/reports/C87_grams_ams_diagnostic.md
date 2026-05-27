# C87 Grams/AMS diagnostic

## Summary

Decision: `stop_archive`.

The Grams/AMS local proxy is source-backed but does not pass the continuation gate on sklearn digits update geometry. Its direction is current-gradient sign, and its magnitude is largely AdamW-style adaptive magnitude, so the observed behavior is explained by sign-like direction plus Adam denominator scaling rather than a distinct small-task mechanism.

## Source Boundary

- Source: `Decoupling Sign and Magnitude in Optimization with Adaptive Momentum Scaling`.
- URL: https://openreview.net/forum?id=RPly1hhiUG
- PDF: https://openreview.net/pdf?id=RPly1hhiUG
- Status/date: `ICLR 2026 submission, under review`, modified `2026-02-11`.
- Claim used: AMS unifies Adam/Cautious Adam; Grams uses current-gradient direction while momentum controls adaptive magnitude.
- Local label: `grams_ams_exact_local_geometry_proxy`.
- Proxy-faithfulness: Implements the paper Definition 5.1 / Corollary 5.2 local update geometry: u=m_hat/(sqrt(v_hat)+eps), update=sign(g_t)*abs(u). No parameter training is run.

## Commands

```bash
uv run python -m py_compile /workspace/research/cycle-grams_ams_diagnostic/grams_ams_diagnostic.py
uv run python /workspace/research/cycle-grams_ams_diagnostic/grams_ams_diagnostic.py --out-dir /workspace/research/cycle-grams_ams_diagnostic/artifacts/C87_grams_ams_diagnostic_20260501T064000Z --run-id C87_grams_ams_diagnostic_20260501T064000Z --report-path /workspace/reports/C87_grams_ams_diagnostic.md --seed 123 --batches 24 --batch-size 64
```

## Artifacts

- Update geometry rows: `/workspace/research/cycle-grams_ams_diagnostic/artifacts/C87_grams_ams_diagnostic_20260501T064000Z/update_geometry.csv`
- State bytes: `/workspace/research/cycle-grams_ams_diagnostic/artifacts/C87_grams_ams_diagnostic_20260501T064000Z/state_bytes.csv`
- Summary JSON: `/workspace/research/cycle-grams_ams_diagnostic/artifacts/C87_grams_ams_diagnostic_20260501T064000Z/summary.json`
- Report: `/workspace/reports/C87_grams_ams_diagnostic.md`

## Metrics

| Metric | Value |
|---|---:|
| `mean_cos_grams_adamw` | `0.849058` |
| `mean_cos_grams_cadamw` | `0.966087` |
| `mean_cos_grams_sign_lion` | `0.695626` |
| `mean_direction_match_grad_grams` | `1` |
| `mean_magnitude_corr_grams_adamw` | `0.948585` |
| `mean_pred_decrease_adamw` | `8.40661` |
| `mean_pred_decrease_cadamw` | `14.4221` |
| `mean_pred_decrease_sign_lion` | `10.3024` |
| `mean_pred_decrease_grams` | `9.04987` |
| `mean_denom_floor_frac` | `0.173449` |
| `mean_denom_collapse_frac` | `0.242646` |

Gate blockers:
- `sign_like_blocker=True` because Grams uses current-gradient sign by construction.
- `magnitude_explained_by_adamw_denominator=True` because `abs(Grams update)` is inherited from `abs(AdamW adaptive update)` except on exactly zero current-gradient coordinates.
- `denominator_floor_or_collapse_blocker=True` on this run.
- `distinct_from_cadamw_and_sign=False`.
- `plausible_predicted_decrease_signal=False`.

## Recommendation

Stop/archive at diagnostic stage. Grams/AMS should remain a source-backed control label for future sign/magnitude proposals, but should not be admitted to training smoke without evidence beyond current-gradient sign plus AdamW denominator magnitude and without C73 sign-like/floor blockers.

## Limitations

- No parameter training was run; this is a no-update geometry probe over sklearn digits MLP gradients.
- The proxy implements the local Grams update geometry, not a full optimizer integration with weight decay and learning-rate tuning.
- Predicted decrease is first-order `dot(g, update)` and does not certify actual finite-step loss change.
- AdaBelief appears only as a denominator-control diagnostic.

## Changed Files

- `/workspace/research/cycle-grams_ams_diagnostic/grams_ams_diagnostic.py`
- `/workspace/research/cycle-grams_ams_diagnostic/artifacts/C87_grams_ams_diagnostic_20260501T064000Z/update_geometry.csv`
- `/workspace/research/cycle-grams_ams_diagnostic/artifacts/C87_grams_ams_diagnostic_20260501T064000Z/state_bytes.csv`
- `/workspace/research/cycle-grams_ams_diagnostic/artifacts/C87_grams_ams_diagnostic_20260501T064000Z/summary.json`
- `/workspace/reports/C87_grams_ams_diagnostic.md`
