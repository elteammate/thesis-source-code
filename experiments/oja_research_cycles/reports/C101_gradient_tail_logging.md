# C101 Gradient-Tail Logging Support

Decision: **completed/promoted support**.

Purpose: provide a tiny reusable script for future optimizer probes to report gradient tail metrics (`p99/p50` tail ratio and excess kurtosis) alongside optimizer comparisons.

## Commands

```bash
uv run python -m py_compile research/cycle-gradient_tail_logging/gradient_tail_metrics.py
uv run python research/cycle-gradient_tail_logging/gradient_tail_metrics.py --out-csv /workspace/research/cycle-gradient_tail_logging/artifacts/C101_gradient_tail_metrics_synthetic.csv --summary-json /workspace/research/cycle-gradient_tail_logging/artifacts/C101_gradient_tail_metrics_summary.json --seed 101
```

## Smoke Output

| stream | tail ratio p99/p50 | excess kurtosis |
|---|---:|---:|
| `gaussian` | 3.770 | -0.028 |
| `student_t_df3` | 7.470 | 27.418 |
| `spike_mixture` | 20.299 | 107.316 |
| `concentrated` | 3.705 | -0.085 |

## Artifacts

- Script: `/workspace/research/cycle-gradient_tail_logging/gradient_tail_metrics.py`
- Synthetic metrics CSV: `/workspace/research/cycle-gradient_tail_logging/artifacts/C101_gradient_tail_metrics_synthetic.csv`
- Summary JSON: `/workspace/research/cycle-gradient_tail_logging/artifacts/C101_gradient_tail_metrics_summary.json`

## Recommendation

Future optimizer probes that make AdamW-vs-SGD, sign, denominator, or heavy-tail claims should log `mean_abs`, `p95_abs`, `p99_abs`, `tail_ratio_99_50`, and `excess_kurtosis` per layer or replay stream.
