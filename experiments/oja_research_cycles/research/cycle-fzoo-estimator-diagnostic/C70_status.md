# C70 FZOO Estimator Diagnostic Status

- Cycle ID: C70 FZOO zeroth-order estimator diagnostic
- Manager: Planck
- Workspace: `/workspace/research/cycle-fzoo-estimator-diagnostic`
- Report: `/workspace/reports/C70_fzoo_estimator_diagnostic.md`
- Run/artifact prefix: `C70_fzoo_estimator_diagnostic`
- Current stage: stopped after fast-lane stage 2 diagnostic
- Budget: no training; small cached/no-update batches only

## Research Question

Before any zeroth-order optimizer claim, do FZOO-style batched one-sided Rademacher finite-difference estimates have enough local gradient signal on small cached tasks to justify training work?

## Required First Gate

No training. Compare FZOO-style one-sided batched finite-difference estimates with exact backprop gradients on no-update batches at `forward_n in {2,4,8,16}`.

Required controls:

- MeZO-style one/two-point control if cheap.
- Random direction baseline.
- True-gradient normalized SGD reference for predicted one-step loss decrease.
- Equal forward-pass and wall accounting.
- Loss-std adaptive step sizing versus fixed-step ZO.

## Continue Rule

Continue only if:

- `forward_n <= 8` reaches median gradient cosine `>= 0.25`;
- predicted one-step loss decrease is positive in at least `2/3` task/model cells;
- loss-std adaptation improves over fixed-step ZO.

Stop if estimator cosine is near random, useful estimates require `forward_n > 16`, exact normalized SGD explains all progress, or wall cost exceeds an AdamW backward without a memory-constrained use case.

## Required Artifact Fields

`method_identity`, `is_proxy=true`, `proxy_target=FZOO`, `forward_n`, `epsilon`, `rademacher_seed`, exact-gradient cosine, sign agreement, predicted loss decrease, forward-pass multiplier, wall time, normalized diagnostic rows, seed sidecar by perturbation seed, persistent/transient memory, and exact stop/continue recommendation.

## Current Decision

Decision: **stop_no_training**.

The stage-2 diagnostic found insufficient local gradient signal for FZOO-style
one-sided batched Rademacher finite-difference estimates on the required small
cached no-update tasks. Do not start a larger/training run for C70 from this
evidence.

## Engineer Diagnostic Result

- Run ID: `C70_fzoo_estimator_diagnostic_20260501T_stage2_cpu_proxy`
- Artifact directory: `/workspace/research/cycle-fzoo-estimator-diagnostic/artifacts/C70_fzoo_estimator_diagnostic_20260501T_stage2_cpu_proxy`
- Command: `uv run python /workspace/research/cycle-fzoo-estimator-diagnostic/fzoo_estimator_diagnostic.py --tasks sklearn_digits,mnist,fashion_mnist --rademacher-seeds 101,202,303 --forward-ns 2,4,8,16 --output-dir /workspace/research/cycle-fzoo-estimator-diagnostic/artifacts/C70_fzoo_estimator_diagnostic_20260501T_stage2_cpu_proxy`
- Tasks: `sklearn_digits/tiny_mlp_h16`, `mnist/tiny_mlp_h16`, `fashion_mnist/tiny_mlp_h16`
- Device: CPU, `torch_threads=1`
- No training and no parameter updates were performed.

Gate components:

- FZOO best median cosine at `forward_n<=8`: `0.023563` at `forward_n=8`; fail against `>=0.25`.
- Positive predicted decrease cells: `3/3`; pass, but magnitudes were much smaller than exact normalized-SGD reference.
- Loss-std adaptation improvement: `0.0` median adaptive-minus-fixed predicted decrease; fail.
- Median wall ratio versus exact backward over `forward_n<=8`: `1.278222`; fail without memory-constrained use case. This value is from `summary.json`/`gate.csv`.

Key artifacts:

- `diagnostic_rows.csv`
- `aggregate.csv`
- `seed_sidecar.csv`
- `normalized_methodology.csv`
- `gate.csv`
- `summary.json`
- `methodology_gate/summary.json`

Validation:

- `uv run python -m py_compile /workspace/research/cycle-fzoo-estimator-diagnostic/fzoo_estimator_diagnostic.py` passed.
- Smoke diagnostic on sklearn digits passed.
- Full three-cell diagnostic passed and emitted 216 diagnostic rows, 72 normalized methodology rows, and 216 seed-sidecar rows.

Methodology gate:

- The existing C23/C42 CLI ingested the normalized diagnostic rows and seed sidecar.
- CLI decision was `draft` with `5` caught flags; this is expected because the CLI is optimizer-outcome oriented while C70 maps predicted decrease to negative `final_loss` and gradient cosine to `final_acc` for compatibility.

Final recommendation:

- Stop C70. Do not start zeroth-order training from this evidence.
