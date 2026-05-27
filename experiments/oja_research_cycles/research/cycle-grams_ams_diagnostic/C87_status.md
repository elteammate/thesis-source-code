# C87 status

Status: complete.

Decision: `stop_archive`.

Final run ID: `C87_grams_ams_diagnostic_20260501T064000Z`.

Owned paths:

- Workspace: `/workspace/research/cycle-grams_ams_diagnostic`
- Report: `/workspace/reports/C87_grams_ams_diagnostic.md`

Source boundary:

- Source: OpenReview ICLR 2026 submission `Decoupling Sign and Magnitude in Optimization with Adaptive Momentum Scaling`
- URL: `https://openreview.net/forum?id=RPly1hhiUG`
- PDF: `https://openreview.net/pdf?id=RPly1hhiUG`
- Modified: `2026-02-11`
- Local label: `grams_ams_exact_local_geometry_proxy`

Commands run:

```bash
uv run python -m py_compile /workspace/research/cycle-grams_ams_diagnostic/grams_ams_diagnostic.py
uv run python /workspace/research/cycle-grams_ams_diagnostic/grams_ams_diagnostic.py --out-dir /workspace/research/cycle-grams_ams_diagnostic/artifacts/C87_grams_ams_diagnostic_20260501T064000Z --run-id C87_grams_ams_diagnostic_20260501T064000Z --report-path /workspace/reports/C87_grams_ams_diagnostic.md --seed 123 --batches 24 --batch-size 64
```

Artifact paths:

- `/workspace/research/cycle-grams_ams_diagnostic/artifacts/C87_grams_ams_diagnostic_20260501T064000Z/update_geometry.csv`
- `/workspace/research/cycle-grams_ams_diagnostic/artifacts/C87_grams_ams_diagnostic_20260501T064000Z/state_bytes.csv`
- `/workspace/research/cycle-grams_ams_diagnostic/artifacts/C87_grams_ams_diagnostic_20260501T064000Z/summary.json`
- `/workspace/reports/C87_grams_ams_diagnostic.md`

Result: Grams/AMS proxy did not pass the continuation gate. It matched current-gradient sign by construction (`mean_direction_match_grad_grams=1.0`), was close to C-AdamW direction (`mean_cos_grams_cadamw=0.9661`), inherited AdamW-style magnitude (`mean_magnitude_corr_grams_adamw=0.9486`), and hit C73-style denominator floor/collapse flags (`mean_denom_floor_frac=0.1734`, `mean_denom_collapse_frac=0.2426`). Predicted decrease did not beat controls: Grams `9.05`, C-AdamW `14.42`, scalar/RMS `14.86`.

Recommendation: archive at diagnostic stage. Keep Grams/AMS as a source-backed sign/magnitude control label, but do not admit a training smoke without evidence beyond sign-like direction plus AdamW denominator scaling and without C73 floor/sign-like blockers.
