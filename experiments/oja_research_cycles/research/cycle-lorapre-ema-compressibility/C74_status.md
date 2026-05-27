# C74 LoRA-Pre EMA Compressibility Status

- Cycle ID: C74 LoRA-Pre low-rank EMA compressibility diagnostic
- Manager: Planck
- Workspace: `/workspace/research/cycle-lorapre-ema-compressibility`
- Report: `/workspace/reports/C74_lorapre_ema_compressibility.md`
- Run/artifact prefix: `C74_lorapre_ema_compressibility`
- Current stage: fast-lane stage 2 diagnostic complete
- Budget: no optimizer training; CPU no-update gradient collection preferred; no GPU unless a tiny no-update image-gradient collection is clearly useful and below 2GB

## Research Question

Before any LoRA-Pre optimizer claim, do local gradient streams have enough low-rank first-moment/EMA structure for LoRA-Pre-like momentum compression to be plausible?

## Required First Gate

No optimizer training. Collect or replay short no-update gradient sequences on small cells, at minimum sklearn digits MLP and, if cheap, one tiny image MLP/CNN. For matrix parameters, compare full AdamW first-moment EMA against low-rank LoRA-Pre-like reconstructions across a rank sweep.

Required controls:

- Full AdamW first-moment EMA reference.
- Random/fixed low-rank basis.
- Periodic-SVD reconstruction under the same persistent-byte budget.
- Scalar/factored memory proxy if cheap.

## Continue Rule

Continue only if rank `r <= min(m,n)/8` gives momentum cosine `>= 0.90` and update-norm error `<= 10%` on at least `2/3` task/model cells while beating random-basis and periodic-SVD controls under the same persistent-byte budget.

Stop if useful rank exceeds `min(m,n)/4`, if random/fixed basis matches, if only tiny layers pass, or if proxy-faithfulness to LoRA-Pre is too weak.

## Required Artifact Fields

`method_identity`, `is_proxy=true`, `proxy_target=LoRA-Pre`, rank, matrix shape, full-EMA reference, reconstruction cosine, update-norm error, same/lower-byte dominance, persistent/transient bytes, proxy-faithfulness label, normalized diagnostic rows, seed sidecar by batch-order/init seed, exact commands, artifacts, and exact stop/continue recommendation.

## Diagnostic Completed

- Run ID: `C74_lorapre_ema_compressibility_20260501T120000Z`
- Artifact directory: `/workspace/research/cycle-lorapre-ema-compressibility/artifacts/C74_lorapre_ema_compressibility_20260501T120000Z`
- Cells: `sklearn_digits/mlp_h32`, `mnist/mlp_h32`, `fashion_mnist/mlp_h32`
- Gradient stream: 32 no-update minibatches per cell, batch size 64
- Seeds: init seed `7401`; batch-order seeds `7411`, `7412`, `7413`
- EMA reference: full AdamW first moment with `beta1=0.9`
- Optimizer training: none
- Parameter updates: 0
- Nonfinite counts: 0
- Max RSS: 814.93 MiB

## Artifacts

- `/workspace/research/cycle-lorapre-ema-compressibility/run_c74_lorapre_ema_diagnostic.py`
- `/workspace/research/cycle-lorapre-ema-compressibility/artifacts/C74_lorapre_ema_compressibility_20260501T120000Z/diagnostic_rows.csv`
- `/workspace/research/cycle-lorapre-ema-compressibility/artifacts/C74_lorapre_ema_compressibility_20260501T120000Z/aggregate.csv`
- `/workspace/research/cycle-lorapre-ema-compressibility/artifacts/C74_lorapre_ema_compressibility_20260501T120000Z/seed_sidecar.csv`
- `/workspace/research/cycle-lorapre-ema-compressibility/artifacts/C74_lorapre_ema_compressibility_20260501T120000Z/normalized_methodology.csv`
- `/workspace/research/cycle-lorapre-ema-compressibility/artifacts/C74_lorapre_ema_compressibility_20260501T120000Z/gate.csv`
- `/workspace/research/cycle-lorapre-ema-compressibility/artifacts/C74_lorapre_ema_compressibility_20260501T120000Z/summary.json`
- `/workspace/research/cycle-lorapre-ema-compressibility/artifacts/C74_lorapre_ema_compressibility_20260501T120000Z/commands_run.txt`
- `/workspace/research/cycle-lorapre-ema-compressibility/artifacts/C74_lorapre_ema_compressibility_20260501T120000Z/methodology_gate/`

## Gate Result

Decision: `stop_do_not_promote_lorapre_optimizer_claim`.

The low-rank gate failed on 0/3 cells. Rank 1 was the only cell-level `r <= min(m,n)/8` gate rank because `fc2.weight` has min dimension 10. Candidate cell-level metrics:

| Cell | Rank | Cosine | Update-norm error | Beats random | Beats periodic SVD | Pass |
|---|---:|---:|---:|---:|---:|---:|
| `sklearn_digits/mlp_h32` | 1 | 0.5979 | 0.8024 | true | false | false |
| `mnist/mlp_h32` | 1 | 0.5163 | 0.8620 | true | false | false |
| `fashion_mnist/mlp_h32` | 1 | 0.7359 | 0.6788 | true | false | false |

The LoRA-Pre-like proxy beat the random/fixed basis control but did not meet the reconstruction thresholds and did not beat the same-budget periodic-SVD control.

## Current Decision

Stop at the diagnostic gate. Do not start optimizer training and do not request a larger team-lead compute run from this evidence.
