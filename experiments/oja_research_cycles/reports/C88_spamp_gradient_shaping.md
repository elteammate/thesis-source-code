# C88 SPAMP gradient-shaping diagnostic

## Summary

Decision: `stop_archive`.

The smooth per-layer shaping proxy did not pass the continuation gate. On the sklearn digits no-training replay it fires on clean/no-op streams and its shaped updates remain nearly collinear with clipping/C-AdamW controls, so the behavior is explained by existing update-scale controls rather than a distinct stress-only benefit.

## Source Boundary

- Source: `Gradient Shaping Beyond Clipping: A Functional Perspective on Update Magnitude Control`.
- arXiv: `2510.01578v1`, submitted `2025-10-02`.
- URL: https://arxiv.org/abs/2510.01578
- HTML: https://arxiv.org/html/2510.01578
- Venue status: Accepted as a conference paper at ACM Multimedia Asia 2025.
- Local label: `spamp_smooth_per_layer_shaping_proxy`.
- Proxy-faithfulness: Implements local no-training replay of Algorithm 1 concepts: per-layer EMA norm target, power shaping, and smooth rescaling. It is not a full training reproduction.

## Commands

```bash
uv run python -m py_compile /workspace/research/cycle-spamp_gradient_shaping/spamp_gradient_shaping_diag.py
uv run python /workspace/research/cycle-spamp_gradient_shaping/spamp_gradient_shaping_diag.py --out-dir /workspace/research/cycle-spamp_gradient_shaping/artifacts/C88_spamp_gradient_shaping_20260501T064700Z --run-id C88_spamp_gradient_shaping_20260501T064700Z --report-path /workspace/reports/C88_spamp_gradient_shaping.md --seed 123 --batches 18 --batch-size 64
```

## Artifacts

- Replay rows: `/workspace/research/cycle-spamp_gradient_shaping/artifacts/C88_spamp_gradient_shaping_20260501T064700Z/stress_replay_update_geometry.csv`
- Stream summary: `/workspace/research/cycle-spamp_gradient_shaping/artifacts/C88_spamp_gradient_shaping_20260501T064700Z/stream_summary.csv`
- Summary JSON: `/workspace/research/cycle-spamp_gradient_shaping/artifacts/C88_spamp_gradient_shaping_20260501T064700Z/summary.json`
- Report: `/workspace/reports/C88_spamp_gradient_shaping.md`

## Stream Metrics

| Stream | Family | SPAMP active | Clip active | AGC active | cos SPAMP/clip | cos SPAMP/C-AdamW | SPAMP gap vs best control |
|---|---|---:|---:|---:|---:|---:|---:|
| `clean` | `clean_cached_task` | 0.528 | 0.000 | 0.000 | 0.997 | 0.997 | -0.008689 |
| `gradient_spike` | `gradient_spike` | 0.306 | 0.111 | 0.111 | 0.978 | 0.978 | -1.626 |
| `label_noise_outlier` | `label_noise_batch_outlier` | 0.444 | 0.000 | 0.000 | 0.997 | 0.997 | -0.008906 |
| `order_correlation` | `order_correlation` | 0.444 | 1.000 | 0.000 | 0.999 | 0.999 | -0.1398 |
| `random_noop` | `random_or_noop_stress_label` | 0.528 | 0.000 | 0.000 | 0.997 | 0.997 | -0.008689 |

Gate blockers:
- `stress_benefit_vs_controls=False`.
- `matched_by_clipping_or_cadamw_controls=True`.
- `clean_noop_false_positive=True`.
- `clean_noop_pred_decrease_regression_frac=0`.

## Recommendation

Stop/archive at diagnostic stage. Keep SPAMP as a source-backed smooth-shaping control label for future update-scale proposals, but do not admit training smoke unless a proxy shows stress-only benefit not matched by clipping/AGC/C-AdamW and passes clean/no-op guards.

## Limitations

- No parameter training was run; this is a no-update sklearn digits replay.
- The proxy implements local Algorithm 1 concepts, not the paper's full experimental setup.
- Predicted decrease is first-order `dot(g, update)` and does not guarantee finite-step loss improvement.
- Layer targets use parameter-tensor groups in a tiny MLP; large transformer layer statistics may differ.

## Changed Files

- `/workspace/research/cycle-spamp_gradient_shaping/spamp_gradient_shaping_diag.py`
- `/workspace/research/cycle-spamp_gradient_shaping/artifacts/C88_spamp_gradient_shaping_20260501T064700Z/stress_replay_update_geometry.csv`
- `/workspace/research/cycle-spamp_gradient_shaping/artifacts/C88_spamp_gradient_shaping_20260501T064700Z/stream_summary.csv`
- `/workspace/research/cycle-spamp_gradient_shaping/artifacts/C88_spamp_gradient_shaping_20260501T064700Z/summary.json`
- `/workspace/reports/C88_spamp_gradient_shaping.md`
