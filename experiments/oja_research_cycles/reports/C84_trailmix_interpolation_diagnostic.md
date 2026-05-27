# C84 TrailMix optimizer-interpolation diagnostic

## Summary

Decision: `promote_support_tooling`.

The diagnostic supports TrailMix-style interpolation as an audit/control lens, not as an optimizer candidate admission. Historical aggregate rows show that apparent mixed-regime gains are explained by best-single optimizer selection, C76 kill-sheet/function-proxy decisions, C79 equal-compute accounting, or oracle per-cell leakage risk.

## Source Boundary

- Source: `Trail Mix: Adaptive Interpolation of Optimizers with Convergence Guarantees`.
- URL: https://openreview.net/forum?id=USy8iyZnjK
- PDF: https://openreview.net/pdf?id=USy8iyZnjK
- Status/date: `ICLR 2026 submission, under review`, modified `2026-02-11`.
- Claim used: Adaptive convex interpolation can behave like an ensemble when optimizers are complementary and concentrate weight when one dominates.
- Local label: `trailmix_like_proxy`.
- Proxy-faithfulness: uses normalized historical metrics and a toy 1D replay with multiplicative weights; it does not implement shadow optimizer states, fairness normalization, trust-region clipping, or curvature reward from the paper.

## Commands

```bash
uv run python -m py_compile /workspace/research/cycle-trailmix_interpolation_diagnostic/trailmix_interpolation_diag.py
uv run python /workspace/research/cycle-trailmix_interpolation_diagnostic/trailmix_interpolation_diag.py --out-dir /workspace/research/cycle-trailmix_interpolation_diagnostic/artifacts/C84_trailmix_interpolation_diagnostic_20260501T063200Z --run-id C84_trailmix_interpolation_diagnostic_20260501T063200Z --report-path /workspace/reports/C84_trailmix_interpolation_diagnostic.md
```

## Artifacts

- Historical cases: `/workspace/research/cycle-trailmix_interpolation_diagnostic/artifacts/C84_trailmix_interpolation_diagnostic_20260501T063200Z/historical_interpolation_cases.csv`
- Historical row details: `/workspace/research/cycle-trailmix_interpolation_diagnostic/artifacts/C84_trailmix_interpolation_diagnostic_20260501T063200Z/historical_row_scores.csv`
- Toy replay: `/workspace/research/cycle-trailmix_interpolation_diagnostic/artifacts/C84_trailmix_interpolation_diagnostic_20260501T063200Z/toy_replay.csv`
- Summary JSON: `/workspace/research/cycle-trailmix_interpolation_diagnostic/artifacts/C84_trailmix_interpolation_diagnostic_20260501T063200Z/summary.json`
- Report: `/workspace/reports/C84_trailmix_interpolation_diagnostic.md`

## Historical Cases

| Source | Mixed | Best single | TrailMix-like proxy | Oracle minus best | Oracle leakage risk | Explanation |
|---|---:|---|---:|---:|---:|---|
| `C38` | `False` | `cautious_adamw` | 0.2921 | 0.0000 | `False` | control_positive_preserved |
| `C45` | `False` | `cautious_adamw` | 0.2683 | 0.0000 | `False` | best_single_cadamw_dominates_update_clipping |
| `C65` | `False` | `adamw` | -1.4341 | 0.0000 | `False` | equal_compute_C79_and_C76_reject_extra_compute |
| `C71` | `True` | `adamw` | -0.1880 | 0.0227 | `True` | C76_rejects_unstable_cadamw_boundary_or_oracle_leakage |

## Toy Replay

| Scenario | Best single | TrailMix-like regret | Uniform regret | Gap vs best | Interpretation |
|---|---|---:|---:|---:|---|
| `complementary_shift` | `fast` | 25.7382 | 33.8258 | 0.6888 | adaptive_weights_help_against_uniform_but_must_compare_best_single |
| `single_dominates` | `fast` | 25.7398 | 33.9509 | 0.6890 | should_concentrate_or_match_best_single |
| `unstable_fast` | `medium` | 25.7382 | 33.8258 | -0.4452 | tests_whether_mixture_avoids_bad_component_without_oracle_leakage |

## Gate Assessment

- Historical mixed/stopped cases explained: `3`.
- Control-positive cases preserved: `1`.
- Oracle leakage risk cases flagged and rejected as evidence: `1`.
- Oracle leakage cases accepted as evidence: `0`.
- C76 integration: historical row details include any available selector decisions/features.
- C79 integration: `available_promoted_support_tooling`.

## Recommendation

Promote as support tooling only. Future optimizer-interpolation proposals should first report best-single, uniform mixture, causal no-leakage mixture, oracle per-cell upper bound, C76 decision, and C79 equal-compute fields. Do not treat oracle per-cell improvement as evidence for a train-time optimizer unless the causal mixture also beats best-single under equal compute.

## Limitations

- Historical artifacts are aggregate rows, so true convex update interpolation cannot be reconstructed.
- The local `trailmix_like_proxy` omits paper-specific shadow optimizer states, fairness normalization, trust-region clipping, and curvature rewards.
- The toy replay is analytic and deterministic; it validates leakage/control logic, not deep-learning performance.
- C76/C79 support fields are only available for some historical cycles.

## Changed Files

- `/workspace/research/cycle-trailmix_interpolation_diagnostic/trailmix_interpolation_diag.py`
- `/workspace/research/cycle-trailmix_interpolation_diagnostic/artifacts/C84_trailmix_interpolation_diagnostic_20260501T063200Z/historical_interpolation_cases.csv`
- `/workspace/research/cycle-trailmix_interpolation_diagnostic/artifacts/C84_trailmix_interpolation_diagnostic_20260501T063200Z/historical_row_scores.csv`
- `/workspace/research/cycle-trailmix_interpolation_diagnostic/artifacts/C84_trailmix_interpolation_diagnostic_20260501T063200Z/toy_replay.csv`
- `/workspace/research/cycle-trailmix_interpolation_diagnostic/artifacts/C84_trailmix_interpolation_diagnostic_20260501T063200Z/summary.json`
- `/workspace/reports/C84_trailmix_interpolation_diagnostic.md`
