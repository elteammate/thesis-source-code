# C91 Anon/HVAdam adaptivity diagnostic

## Summary

Decision: `stop_archive`.

The Anon/IDU source proxy did not expose a distinct noisy or nonstationary stability region after controls. Best Anon rows were matched or beaten by exponent-only, delayed-denominator-only, AMSGrad, clipping, epsilon-floor, or lower-LR controls, and the source boundary remains weaker than usual because the arXiv body and abstract disagree.

## Source Boundary

- arXiv: `2511.20277v2`, submitted `2025-11-25`, revised `2025-12-22`.
- arXiv URL: https://arxiv.org/abs/2511.20277
- OpenReview Anon source used: https://openreview.net/forum?id=DHqbT1xbL7
- Local PDF/text: `/workspace/research/cycle-anon_hvadam_adaptivity/sources/openreview_anon.pdf`, `/workspace/research/cycle-anon_hvadam_adaptivity/sources/openreview_anon.txt`.
- Partial arXiv e-print tar: `/workspace/research/cycle-anon_hvadam_adaptivity/sources/arxiv_2511_20277_source.tar` exists but is incomplete/unverified and was not used.
- Local label: `anon_idu_source_proxy`.
- Proxy-faithfulness: Uses OpenReview Anon Algorithm 2/3 equations: tunable exponent gamma on EMA(g^2)+eps and IDU denominator updates at powers of two. The arXiv e-print tar is partial/unverified, and arXiv HTML did not expose the Anon/IDU body, so this is a source-bounded proxy.

Extracted equation boundary: the diagnostic implements tunable denominator exponent `gamma` as `denom=(EMA(g^2)+eps)^(gamma/2)` for exponent-only controls, and an IDU-style denominator state updated at powers of two from block EMA second moments for `anon_idu_source_proxy`.

## Commands

```bash
uv run python -m py_compile /workspace/research/cycle-anon_hvadam_adaptivity/anon_hvadam_adaptivity_diag.py
uv run python /workspace/research/cycle-anon_hvadam_adaptivity/anon_hvadam_adaptivity_diag.py --out-dir /workspace/research/cycle-anon_hvadam_adaptivity/artifacts/C91_anon_hvadam_adaptivity_20260501T064900Z --run-id C91_anon_hvadam_adaptivity_20260501T064900Z --report-path /workspace/reports/C91_anon_hvadam_adaptivity.md --steps 220 --seed 123
```

## Artifacts

- Dynamics grid: `/workspace/research/cycle-anon_hvadam_adaptivity/artifacts/C91_anon_hvadam_adaptivity_20260501T064900Z/dynamics_grid.csv`
- Stable/case summary: `/workspace/research/cycle-anon_hvadam_adaptivity/artifacts/C91_anon_hvadam_adaptivity_20260501T064900Z/stability_summary.csv`
- State bytes: `/workspace/research/cycle-anon_hvadam_adaptivity/artifacts/C91_anon_hvadam_adaptivity_20260501T064900Z/state_bytes.csv`
- Summary JSON: `/workspace/research/cycle-anon_hvadam_adaptivity/artifacts/C91_anon_hvadam_adaptivity_20260501T064900Z/summary.json`
- Report: `/workspace/reports/C91_anon_hvadam_adaptivity.md`

## Case Summary

| Scenario | Best Anon | Best control | Anon gap vs control | Explained by | Floor | Collapse |
|---|---|---|---:|---|---:|---:|
| `ill_conditioned_2d` | `anon_idu_gamma0.5` lr `0.1` | `sgd` lr `0.03` | 3.6692 | `exponent_only` | 0.0000 | 0.0000 |
| `noisy_scalar` | `anon_idu_gamma-0.5` lr `0.3` | `sgd` lr `0.3` | 0.0008 | `sgd` | 0.0000 | 0.0000 |
| `nonstationary_scalar` | `anon_idu_gamma0.5` lr `1.0` | `sgd` lr `1.0` | 56.7727 | `exponent_only` | 0.0000 | 0.0000 |
| `stationary_scalar` | `anon_idu_gamma-0.5` lr `0.3` | `sgd` lr `1.0` | 6039493840280.0332 | `sgd` | 0.0000 | 0.0000 |

Gate metrics:
- `nonstationary_anon_wins_vs_all_controls=0`.
- `unmatched_nonstationary_anon_wins=0`.
- `stationary_regressions_vs_best_control=1`.

## Recommendation

Stop/archive at fast-lane diagnostic stage. Do not admit training smoke unless a verified arXiv/source implementation shows an Anon/HVAdam region that survives exponent-only, IDU-only, AMSGrad, epsilon/floor, clipping, and lower-effective-step controls without stationary regression.

## Limitations

- This is scalar/2D deterministic dynamics, not a neural-network training benchmark.
- IDU is implemented from extracted PDF equations; OCR ambiguity remains in Algorithm 2, and Algorithm 3 was used as the clearer reference.
- The arXiv e-print tar is partial and unverified, and arXiv HTML did not expose the Anon equations.
- Equal-effective-step control is approximated by sweeping AdamW/control learning rates and comparing mean update norms/cosines, not by exact trajectory matching.

## Changed Files

- `/workspace/research/cycle-anon_hvadam_adaptivity/anon_hvadam_adaptivity_diag.py`
- `/workspace/research/cycle-anon_hvadam_adaptivity/C91_status.md`
- `/workspace/research/cycle-anon_hvadam_adaptivity/artifacts/C91_anon_hvadam_adaptivity_20260501T064900Z/dynamics_grid.csv`
- `/workspace/research/cycle-anon_hvadam_adaptivity/artifacts/C91_anon_hvadam_adaptivity_20260501T064900Z/stability_summary.csv`
- `/workspace/research/cycle-anon_hvadam_adaptivity/artifacts/C91_anon_hvadam_adaptivity_20260501T064900Z/state_bytes.csv`
- `/workspace/research/cycle-anon_hvadam_adaptivity/artifacts/C91_anon_hvadam_adaptivity_20260501T064900Z/summary.json`
- `/workspace/reports/C91_anon_hvadam_adaptivity.md`
