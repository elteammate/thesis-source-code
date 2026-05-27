# C91 status

Status: complete.

Decision: `stop_archive`.

Final run ID: `C91_anon_hvadam_adaptivity_20260501T064900Z`.

Owned paths:

- Workspace: `/workspace/research/cycle-anon_hvadam_adaptivity`
- Report: `/workspace/reports/C91_anon_hvadam_adaptivity.md`

Source boundary:

- arXiv: `2511.20277v2`
- arXiv URL: `https://arxiv.org/abs/2511.20277`
- Submitted: `2025-11-25`
- Revised: `2025-12-22`
- OpenReview Anon PDF checked from `https://openreview.net/forum?id=DHqbT1xbL7`.

Source-faithfulness note: the arXiv abstract describes Anon/IDU, while arXiv HTML renders an older/different HVAdam hidden-vector body. The local proxy uses equations extracted from the OpenReview Anon PDF, especially Algorithm 2/3 and the IDU section, and is labeled `anon_idu_source_proxy`. The partial arXiv e-print tar at `/workspace/research/cycle-anon_hvadam_adaptivity/sources/arxiv_2511_20277_source.tar` is incomplete/unverified and was not used.

Commands run:

```bash
uv run python -m py_compile /workspace/research/cycle-anon_hvadam_adaptivity/anon_hvadam_adaptivity_diag.py
uv run python /workspace/research/cycle-anon_hvadam_adaptivity/anon_hvadam_adaptivity_diag.py --out-dir /workspace/research/cycle-anon_hvadam_adaptivity/artifacts/C91_anon_hvadam_adaptivity_20260501T064900Z --run-id C91_anon_hvadam_adaptivity_20260501T064900Z --report-path /workspace/reports/C91_anon_hvadam_adaptivity.md --steps 220 --seed 123
```

Artifact paths:

- `/workspace/research/cycle-anon_hvadam_adaptivity/artifacts/C91_anon_hvadam_adaptivity_20260501T064900Z/dynamics_grid.csv`
- `/workspace/research/cycle-anon_hvadam_adaptivity/artifacts/C91_anon_hvadam_adaptivity_20260501T064900Z/stability_summary.csv`
- `/workspace/research/cycle-anon_hvadam_adaptivity/artifacts/C91_anon_hvadam_adaptivity_20260501T064900Z/state_bytes.csv`
- `/workspace/research/cycle-anon_hvadam_adaptivity/artifacts/C91_anon_hvadam_adaptivity_20260501T064900Z/summary.json`
- `/workspace/reports/C91_anon_hvadam_adaptivity.md`

Result: the Anon/IDU proxy did not expose a distinct noisy or nonstationary stability region. It had `0` nonstationary wins versus all controls, `0` unmatched nonstationary wins, and `1` stationary regression versus best control. Apparent behavior was matched or beaten by SGD/lower LR, exponent-only, AMSGrad, delayed-denominator, epsilon/floor, or clipping controls.

Recommendation: archive at fast-lane diagnostic stage. Do not admit training smoke unless a verified arXiv/source implementation shows a distinct Anon/HVAdam region that survives exponent-only, IDU-only, AMSGrad, epsilon/floor, clipping, and lower-effective-step controls without stationary regression.
