# C74 LoRA-Pre Low-Rank EMA Compressibility Diagnostic

## Status

Decision: **stop_do_not_promote_lorapre_optimizer_claim**.

The fast-lane Stage 2 diagnostic completed on three no-update CPU cells. The LoRA-Pre-like online low-rank EMA proxy did not pass the first gate: rank-1 cell aggregates failed the 0.90 cosine / 10% update-error thresholds on 0/3 cells and did not beat the periodic-SVD control under the same persistent-byte budget.

## Cycle

- Cycle ID: C74 LoRA-Pre low-rank EMA compressibility diagnostic
- Manager: Planck
- Workspace: `/workspace/research/cycle-lorapre-ema-compressibility`
- Run/artifact prefix: `C74_lorapre_ema_compressibility`
- Stage: fast-lane stage 2 diagnostic

## Research Question

Before any LoRA-Pre optimizer claim, do local gradient streams have enough low-rank first-moment/EMA structure for LoRA-Pre-like momentum compression to be plausible?

## Gate

Continue only if rank `r <= min(m,n)/8` gives momentum cosine `>= 0.90` and update-norm error `<= 10%` on at least `2/3` task/model cells while beating random-basis and periodic-SVD controls under the same persistent-byte budget.

Stop if useful rank exceeds `min(m,n)/4`, if random/fixed basis matches, if only tiny layers pass, or if proxy-faithfulness to LoRA-Pre is too weak.

## Required Diagnostic

- No optimizer training and no parameter updates.
- Collect or replay short no-update gradient sequences on small cells.
- For matrix parameters, compare full AdamW first-moment EMA against low-rank LoRA-Pre-like reconstructions across a rank sweep.
- Include random/fixed low-rank basis, periodic-SVD reconstruction under the same persistent-byte budget, scalar/factored memory proxy if cheap, and full EMA reference.
- Emit C23/C42-style normalized diagnostic rows and seed sidecar by batch-order/init seed where feasible.

## Diagnostic Run

- Run ID: `C74_lorapre_ema_compressibility_20260501T120000Z`
- Artifact directory: `/workspace/research/cycle-lorapre-ema-compressibility/artifacts/C74_lorapre_ema_compressibility_20260501T120000Z`
- Cells: `sklearn_digits/mlp_h32`, `mnist/mlp_h32`, `fashion_mnist/mlp_h32`
- Data: sklearn digits plus local `/data/vision/mnist` and `/data/vision/fashion_mnist`
- Batch stream: 32 minibatches x batch size 64, fixed init seed `7401`, batch-order seeds `7411`, `7412`, `7413`
- EMA: AdamW first moment replay only, `beta1=0.9`
- Optimizer training: none
- Parameter updates: 0
- Max RSS: 814.93 MiB

## Methods

- `full_ema_reference`: exact AdamW first-moment EMA for each matrix parameter.
- `lorapre_low_rank_proxy`: online left-subspace Oja compressed-EMA proxy, labeled `is_proxy=true`, `proxy_target=LoRA-Pre`, proxy faithfulness `medium_proxy_online_left_oja_subspace_compressed_ema_no_parameter_update`.
- `random_fixed_basis_control`: same-rank fixed random left-basis compressed EMA.
- `periodic_svd_control`: same persistent-byte rank budget, exact left singular subspace refresh every 4 no-update gradient batches.
- `scalar_factored_memory_proxy`: row/column mean reconstruction at rank-1-equivalent memory scale.

## Gate Results

| Cell | Gate rank | Candidate cosine | Candidate update error | Beats random | Beats periodic SVD | Cell pass |
|---|---:|---:|---:|---:|---:|---:|
| `sklearn_digits/mlp_h32` | 1 | 0.5979 | 0.8024 | true | false | false |
| `mnist/mlp_h32` | 1 | 0.5163 | 0.8620 | true | false | false |
| `fashion_mnist/mlp_h32` | 1 | 0.7359 | 0.6788 | true | false | false |

Required pass count was at least 2/3 cells. Observed pass count was 0/3.

At rank 1, the candidate beat the fixed random-basis control in all three cells, but that was not enough: reconstruction quality was far below the gate threshold and the periodic-SVD control was slightly better at equal persistent bytes in all three cells. Higher rank helped but remained outside the low-rank gate and still left large relative update errors; for example, the best first-layer candidate cosines at rank 8 were 0.9278 on digits and 0.9493 on Fashion-MNIST, but their relative update errors remained 0.3750 and 0.3154, respectively.

## Artifacts

- Diagnostic rows: `/workspace/research/cycle-lorapre-ema-compressibility/artifacts/C74_lorapre_ema_compressibility_20260501T120000Z/diagnostic_rows.csv`
- Aggregate rows: `/workspace/research/cycle-lorapre-ema-compressibility/artifacts/C74_lorapre_ema_compressibility_20260501T120000Z/aggregate.csv`
- Seed sidecar: `/workspace/research/cycle-lorapre-ema-compressibility/artifacts/C74_lorapre_ema_compressibility_20260501T120000Z/seed_sidecar.csv`
- Normalized methodology rows: `/workspace/research/cycle-lorapre-ema-compressibility/artifacts/C74_lorapre_ema_compressibility_20260501T120000Z/normalized_methodology.csv`
- Gate CSV: `/workspace/research/cycle-lorapre-ema-compressibility/artifacts/C74_lorapre_ema_compressibility_20260501T120000Z/gate.csv`
- Summary JSON: `/workspace/research/cycle-lorapre-ema-compressibility/artifacts/C74_lorapre_ema_compressibility_20260501T120000Z/summary.json`
- Commands run: `/workspace/research/cycle-lorapre-ema-compressibility/artifacts/C74_lorapre_ema_compressibility_20260501T120000Z/commands_run.txt`
- Methodology gate output: `/workspace/research/cycle-lorapre-ema-compressibility/artifacts/C74_lorapre_ema_compressibility_20260501T120000Z/methodology_gate/`

The methodology gate CLI ingested the normalized rows and emitted schema/checklist/risk outputs. Its decision is `draft`; optimizer loss/accuracy seed checks are not available because this C74 artifact is a no-update reconstruction diagnostic, not a training run.

## Commands

```bash
uv run python -m py_compile /workspace/research/cycle-lorapre-ema-compressibility/run_c74_lorapre_ema_diagnostic.py
uv run python /workspace/research/cycle-lorapre-ema-compressibility/run_c74_lorapre_ema_diagnostic.py --out-dir /workspace/research/cycle-lorapre-ema-compressibility/artifacts/C74_lorapre_ema_compressibility_20260501T120000Z --run-methodology-gate
```

Both commands passed. Nonfinite counts were zero.

## Limitations

- This is a local proxy diagnostic only. It does not implement or validate a LoRA-Pre optimizer and makes no external LoRA-Pre superiority claim.
- The candidate proxy uses an online left-subspace Oja update plus compressed EMA coefficients; this is only a LoRA-Pre-like momentum-compression proxy.
- Only tiny MLP matrix parameters were tested. Bias vectors and convolution kernels were excluded by design; `fc2.weight` layers have min dimension 10, so the cell-level gate only admits rank 1.
- Results are single init/batch-order seeds per cell. They are sufficient for this stop gate because all cells fail by a large margin, but they are not a variance estimate.

## Recommendation

Stop C74 at the first gate. Do not promote to optimizer training or a team-lead compute proposal. A larger run is not warranted from this evidence because the proxy fails both the reconstruction threshold and the required dominance over periodic-SVD controls under the same persistent-byte budget.

## Continuity

Resume or message Planck with the engineer outputs above. Preserve the C74 workspace, report path, run/artifact prefix, and stop recommendation.
