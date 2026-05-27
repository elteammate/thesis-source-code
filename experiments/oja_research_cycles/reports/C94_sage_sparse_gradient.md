# C94 SAGE Sparse-Gradient Diagnostic

## Summary

Decision: **stop_archive**.

The SAGE-like source-boundary proxy did not pass the sparse-gradient gate. It strongly damped outlier rows, but did not keep enough predicted decrease versus controls and had a dense-regime regression under the predeclared rule. Sparse pass count was `0/2`, required `2/2`.

## Source Boundary

- Source: `SAGE: Sign-Adaptive Gradient for Memory-Efficient LLM Optimization`.
- OpenReview: `https://openreview.net/forum?id=CKOJlBPqyU`.
- Version/date: ACL ARR 2026 January submission; dated `2026-01-02`; modified `2026-03-20`; accessed `2026-05-01`.
- Checked source boundary: the abstract claims SAGE combines a Lion-style direction with a new memory-efficient `O(d)` adaptive scale bounded by `1.0`, targeting sparse high-variance embedding gradients.
- Local proxy label: `sage_like_bounded_sign_adaptive_proxy`.
- Proxy warning: this is an abstract-level mechanism proxy, not official equations or code.

## Commands

```bash
uv run python -m py_compile research/cycle-sage_sparse_gradient/sage_sparse_gradient_diag.py
uv run python research/cycle-sage_sparse_gradient/sage_sparse_gradient_diag.py --out-dir /workspace/research/cycle-sage_sparse_gradient/artifacts/C94_sage_sparse_gradient_20260501T_local_proxy --seeds 9401,9402,9403 --steps 96 --rows 256 --dim 32
```

## Gate Results

| scenario | SAGE outlier ratio | best control ratio | best ratio control | SAGE predicted decrease | best predicted decrease | pass |
|---|---:|---:|---|---:|---:|---|
| `bursty_sparse_embedding` | 0.110 | 1.000 | `sign_grad` | 15.732 | 41.903 | false |
| `zipf_sparse_embedding` | 0.128 | 1.000 | `sign_grad` | 18.381 | 39.315 | false |
| `dense_control` | 0.000 | 0.000 | `adamw_reference` | 221.531 | 523.448 | dense regression |

Gate rule: continue only if the SAGE-like proxy matches the best overshoot control within `5%`, keeps at least `80%` of best predicted decrease on at least `2/3` sparse scenarios, and has no dense-regime regression.

Observed:

- Sparse pass count: `0`.
- Sparse required: `2`.
- Dense regression: `true`.
- Decision: `stop_archive`.

## Interpretation

The local proxy does express the intended damping behavior: outlier-to-normal update ratios were around `0.11-0.13`, much smaller than sign/Lion and AdamW-family controls. But this came with substantially lower first-order predicted decrease than sign-gradient/Lion-style controls on the sparse streams, and lower dense-control performance under the gate. Under this proxy, the mechanism looks like conservative damping rather than a distinct sparse-embedding optimizer advantage.

## Artifacts

- Script: `/workspace/research/cycle-sage_sparse_gradient/sage_sparse_gradient_diag.py`
- Summary: `/workspace/research/cycle-sage_sparse_gradient/artifacts/C94_sage_sparse_gradient_20260501T_local_proxy/summary.json`
- Diagnostic rows: `/workspace/research/cycle-sage_sparse_gradient/artifacts/C94_sage_sparse_gradient_20260501T_local_proxy/diagnostic_rows.csv`
- Gate rows: `/workspace/research/cycle-sage_sparse_gradient/artifacts/C94_sage_sparse_gradient_20260501T_local_proxy/gate.csv`
- Status: `/workspace/research/cycle-sage_sparse_gradient/C94_status.md`

## Limitations

- The SAGE row is a source-boundary proxy from the abstract, not official equations/code.
- Synthetic sparse embedding streams test only the claimed high-variance damping mechanism; no neural training, language modeling, or embedding-table update trajectory was run.
- First-order predicted decrease is not a finite-step loss guarantee, especially for sign-gradient controls.

## Recommendation

Stop C94. Keep SAGE as a sparse-gradient source label for future memory-efficient optimizer comparisons, but do not admit training without official equations or a stronger sparse stress where bounded sign-adaptive scaling beats sign/Lion, clipping, C-AdamW/Grams-like, scalar-v, and AdamW controls without dense-regime regression.
