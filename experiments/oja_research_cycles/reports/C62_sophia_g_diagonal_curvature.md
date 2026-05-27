# C62 Sophia-G Diagonal Curvature Diagnostic

## Summary

Decision: **stop after tiny optimizer smoke**.

The required no-training/tiny-batch diagnostic passed on cached `sklearn_digits`, and the optional `fashion_mnist` image subset also passed the pre-training stability gate. Curvature denominators were finite, had moderate across-minibatch CV, were not dominated by Sophia ratio clipping, and stale-curvature cadence drift was bounded. No optimizer training was run.

Important caveat: the curvature denominator is highly correlated with AdamW RMS on both tasks (`0.980` digits, `0.958` Fashion-MNIST). That weakens the case that Sophia-style curvature will outperform AdamW for a reason distinct from Adam-like scaling. Any next step must retain tuned AdamW, exact C-AdamW, and a ratio-clipping-only no-curvature control.

Lead-requested tiny optimizer smoke was then run on `sklearn_digits` only. It stopped the Sophia proxy: fresh Sophia-G proxy and stale-cadence Sophia proxy did not beat tuned AdamW on early AUC, while C-AdamW and the ratio-clipping-only no-curvature control were stronger. This supports stopping C62 rather than expanding to a larger optimizer run.

## Commands

```bash
uv run python -m py_compile /workspace/research/cycle-sophia-g-diagonal-curvature/sophia_g_diagonal_curvature_diagnostic.py

uv run python /workspace/research/cycle-sophia-g-diagonal-curvature/sophia_g_diagonal_curvature_diagnostic.py \
  --tasks sklearn_digits \
  --device cuda \
  --output-dir /workspace/research/cycle-sophia-g-diagonal-curvature/artifacts/C62_sophia_g_diagonal_curvature_20260501T063000Z_diagnostic \
  --run-id C62_sophia_g_diagonal_curvature_20260501T063000Z_diagnostic

uv run python /workspace/research/cycle-sophia-g-diagonal-curvature/sophia_g_diagonal_curvature_diagnostic.py \
  --tasks fashion_mnist \
  --device cuda \
  --num-batches 6 \
  --image-train-size 1024 \
  --output-dir /workspace/research/cycle-sophia-g-diagonal-curvature/artifacts/C62_sophia_g_diagonal_curvature_20260501T063500Z_image_diagnostic \
  --run-id C62_sophia_g_diagonal_curvature_20260501T063500Z_image_diagnostic

uv run python -m py_compile /workspace/research/cycle-sophia-g-diagonal-curvature/sophia_g_optimizer_smoke.py

uv run python /workspace/research/cycle-sophia-g-diagonal-curvature/sophia_g_optimizer_smoke.py \
  --device cuda \
  --output-dir /workspace/research/cycle-sophia-g-diagonal-curvature/artifacts/C62_sophia_g_diagonal_curvature_20260501T071000Z_optimizer_smoke \
  --run-id C62_sophia_g_diagonal_curvature_20260501T071000Z_optimizer_smoke

uv run python /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py \
  --normalized-csv /workspace/research/cycle-sophia-g-diagonal-curvature/artifacts/C62_sophia_g_diagonal_curvature_20260501T071000Z_optimizer_smoke/normalized_methodology.csv \
  --source C62_optimizer_smoke \
  --out-dir /workspace/research/cycle-sophia-g-diagonal-curvature/artifacts/C62_sophia_g_diagonal_curvature_20260501T071000Z_optimizer_smoke/methodology_gate
```

The Fashion-MNIST CUDA run emitted PyTorch's deterministic-warning for `adaptive_avg_pool2d_backward_cuda` under `warn_only=True`; it completed normally.

## Diagnostic Setup

- No optimizer training.
- Model: tiny MLP for sklearn digits; tiny CNN for Fashion-MNIST.
- Curvature proxy: one-sample Hutchinson diagonal Hessian estimate, absolute-clamped into a Sophia-style curvature EMA.
- AdamW denominator control: EMA of gradient squares with RMS denominator.
- Ratio clipping: measured Sophia-style update-ratio activation with `rho=0.04`.
- Ratio-clipping-only control: same activation calculation using AdamW RMS denominator, no curvature.
- Stale curvature: cadence-2 and cadence-4 held-curvature drift against fresh curvature EMA.
- Equal-backward accounting: wall-time ratio of curvature HVP diagnostic path versus gradient-only backward path.
- Proxy labels: Sophia-G/Sophia-H behavior is local proxy only; exact Sophia code semantics were not reproduced.

## Results

| task | decision | curv CV median | curv CV p90 | Adam CV median | log corr | ratio clip | ratio-only clip | stale c2 | stale c4 | cost x | neg hdiag | peak MB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sklearn_digits` | continue diagnostic gate | 0.240 | 0.580 | 0.215 | 0.980 | 0.288 | 0.788 | 0.083 | 0.289 | 3.04 | 0.369 | 19.44 |
| `fashion_mnist` | continue diagnostic gate | 0.222 | 0.445 | 0.206 | 0.958 | 0.262 | 0.849 | 0.114 | 0.289 | 2.57 | 0.422 | 31.67 |

Gate interpretation:

- Stable enough: yes for both tasks. Curvature denominator median CV stayed near AdamW RMS CV.
- Not ratio-clipping dominated: yes by the configured threshold. Sophia curvature ratio clipping activated on 26-29% of coordinates, while no-curvature ratio clipping activated on 79-85%.
- Stale curvature: cadence-2 drift was low; cadence-4 drift was moderate but below the diagnostic stop threshold.
- Equal-backward cost: curvature diagnostic was 2.6-3.0x gradient-only wall time in this tiny setting, so any optimizer smoke needs equal-backward or equal-wall accounting.
- Distinctness caveat: high log-denominator correlation with AdamW RMS means this is not yet evidence for a curvature-specific optimizer advantage.

## State And Transient Bytes

| task | AdamW state | C-AdamW state | Sophia proxy state | ratio-clip-only state | HVP transient |
|---|---:|---:|---:|---:|---:|
| `sklearn_digits` | 132176 | 132176 | 132176 | 66088 | 66088 |
| `fashion_mnist` | 30544 | 30544 | 30544 | 15272 | 15272 |

## Optimizer Smoke

Run ID: `C62_sophia_g_diagonal_curvature_20260501T071000Z_optimizer_smoke`.

Scope: tiny `sklearn_digits` optimizer smoke, seed `0`, 512 examples/config, LR grid `0.001,0.003`, no weight decay. This was intentionally not expanded to image training.

| method | best config | early AUC gap vs AdamW | final loss gap vs AdamW | acc gap pp | backward units | wall sec | ratio clip | H updates | state | transient |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C-AdamW | `cautious_adamw_lr0.003_wd0_rho0.04` | -3.89% | -11.70% | +12.17 | 8 | 0.0046 | n/a | 0 | 132176 | 198264 |
| Sophia-G proxy | `sophia_g_proxy_lr0.003_wd0_rho0.04_hcad1` | +0.05% | -0.30% | +0.58 | 16 | 0.0125 | 0.309 | 8 | 132176 | 264352 |
| Sophia-G stale cadence 4 | `sophia_g_proxy_stale4_lr0.003_wd0_rho0.04_hcad4` | +0.02% | -0.41% | +0.08 | 10 | 0.0067 | 0.345 | 2 | 132176 | 264352 |
| Ratio-clip-only no curvature | `ratio_clip_only_no_curvature_lr0.003_wd0_rho0.04` | -0.91% | -3.14% | +3.08 | 8 | 0.0048 | 0.795 | 0 | 132176 | 198264 |

Optimizer-smoke decision from `summary.json`: `stop_sophia_proxy_smoke`.

Interpretation:

- Fresh Sophia proxy spent 2x AdamW backward units and about 3.1x AdamW wall time in this tiny run, but slightly worsened early AUC versus AdamW.
- Stale Sophia cadence reduced backward units to 10 but still slightly worsened early AUC.
- Ratio-clipping-only no-curvature beat AdamW early/final metrics more than Sophia did, despite using no curvature HVP.
- Exact C-AdamW dominated all optimizer-smoke rows on early AUC, final loss, and accuracy.

C42 methodology gate on the optimizer smoke returned `decision=draft` with 4 caught, 2 clear, and 3 not_available checks. Decision-relevant caught flags were same-or-lower-byte dominance, proxy labels, stable method identity, and persistent/transient memory fields. The same/lower-byte dominance flag specifically reported the Sophia proxy rows dominated by `cautious_adamw`.

## Artifacts

Digits diagnostic:

- Summary JSON: `/workspace/research/cycle-sophia-g-diagonal-curvature/artifacts/C62_sophia_g_diagonal_curvature_20260501T063000Z_diagnostic/summary.json`
- Summary CSV: `/workspace/research/cycle-sophia-g-diagonal-curvature/artifacts/C62_sophia_g_diagonal_curvature_20260501T063000Z_diagnostic/curvature_summary.csv`
- Batch diagnostics: `/workspace/research/cycle-sophia-g-diagonal-curvature/artifacts/C62_sophia_g_diagonal_curvature_20260501T063000Z_diagnostic/batch_diagnostics.csv`
- Events: `/workspace/research/cycle-sophia-g-diagonal-curvature/artifacts/C62_sophia_g_diagonal_curvature_20260501T063000Z_diagnostic/events.jsonl`

Image diagnostic:

- Summary JSON: `/workspace/research/cycle-sophia-g-diagonal-curvature/artifacts/C62_sophia_g_diagonal_curvature_20260501T063500Z_image_diagnostic/summary.json`
- Summary CSV: `/workspace/research/cycle-sophia-g-diagonal-curvature/artifacts/C62_sophia_g_diagonal_curvature_20260501T063500Z_image_diagnostic/curvature_summary.csv`
- Batch diagnostics: `/workspace/research/cycle-sophia-g-diagonal-curvature/artifacts/C62_sophia_g_diagonal_curvature_20260501T063500Z_image_diagnostic/batch_diagnostics.csv`
- Events: `/workspace/research/cycle-sophia-g-diagonal-curvature/artifacts/C62_sophia_g_diagonal_curvature_20260501T063500Z_image_diagnostic/events.jsonl`

Optimizer smoke:

- Summary JSON: `/workspace/research/cycle-sophia-g-diagonal-curvature/artifacts/C62_sophia_g_diagonal_curvature_20260501T071000Z_optimizer_smoke/summary.json`
- Aggregate CSV: `/workspace/research/cycle-sophia-g-diagonal-curvature/artifacts/C62_sophia_g_diagonal_curvature_20260501T071000Z_optimizer_smoke/aggregate.csv`
- Gate CSV: `/workspace/research/cycle-sophia-g-diagonal-curvature/artifacts/C62_sophia_g_diagonal_curvature_20260501T071000Z_optimizer_smoke/gate.csv`
- Normalized CSV: `/workspace/research/cycle-sophia-g-diagonal-curvature/artifacts/C62_sophia_g_diagonal_curvature_20260501T071000Z_optimizer_smoke/normalized_methodology.csv`
- Methodology gate: `/workspace/research/cycle-sophia-g-diagonal-curvature/artifacts/C62_sophia_g_diagonal_curvature_20260501T071000Z_optimizer_smoke/methodology_gate/summary.json`
- Events: `/workspace/research/cycle-sophia-g-diagonal-curvature/artifacts/C62_sophia_g_diagonal_curvature_20260501T071000Z_optimizer_smoke/events.jsonl`

## Changed Files

- `/workspace/research/cycle-sophia-g-diagonal-curvature/sophia_g_diagonal_curvature_diagnostic.py`
- `/workspace/research/cycle-sophia-g-diagonal-curvature/sophia_g_optimizer_smoke.py`
- `/workspace/reports/C62_sophia_g_diagonal_curvature.md`
- Generated artifacts under `/workspace/research/cycle-sophia-g-diagonal-curvature/artifacts/`

## Recommendation

Stop C62 after the tiny optimizer smoke. The diagnostic justified a cheap test, but the optimizer smoke did not show curvature-specific value: Sophia proxy did not beat AdamW on early AUC, lost to ratio-clipping-only no-curvature, and was dominated by C-AdamW under the methodology gate.

Do not expand Sophia-G/H proxy training without a new source of curvature-specific signal that beats ratio clipping and C-AdamW under equal-backward or equal-wall accounting.

## Limitations

- Only a tiny single-seed optimizer smoke was run after the diagnostic.
- Hutchinson diagonal Hessian is a local proxy and can have negative raw diagonal estimates; the run used absolute-value clamping for a nonnegative denominator.
- Tiny randomly initialized models and cached small tasks may not represent transformer curvature regimes.
- Equal-backward cost is process wall time, not profiler FLOPs.
- The optimizer-smoke normalized CSV had no seed sidecar because only one seed was run; C42 seed-sign checks were therefore not available.
