# C70 FZOO Zeroth-Order Estimator Diagnostic

## Status

Decision: **stop_no_training**.

The completed no-training diagnostic does not justify zeroth-order optimizer
training work. The best FZOO-style one-sided estimator at `forward_n<=8` reached
median cosine `0.023563`, far below the `0.25` continue threshold, and
loss-std adaptation did not improve fixed-step ZO.

## Cycle

- Cycle ID: C70 FZOO zeroth-order estimator diagnostic
- Manager: Planck
- Workspace: `/workspace/research/cycle-fzoo-estimator-diagnostic`
- Run/artifact prefix: `C70_fzoo_estimator_diagnostic`
- Stage: fast-lane stage 2 diagnostic complete

## Research Question

Before any zeroth-order optimizer claim, do FZOO-style batched one-sided Rademacher finite-difference estimates have enough local gradient signal on small cached tasks to justify training work?

## Gate

Continue only if `forward_n <= 8` reaches median gradient cosine `>= 0.25`, predicted one-step loss decrease is positive in at least `2/3` task/model cells, and loss-std adaptation improves over fixed-step ZO.

Stop if estimator cosine is near random, useful estimates require `forward_n > 16`, exact normalized SGD explains all progress, or wall cost exceeds an AdamW backward without a memory-constrained use case.

## Required Diagnostic

- No training and no parameter updates.
- Compare FZOO-style one-sided batched Rademacher finite-difference estimates with exact backprop gradients at `forward_n in {2,4,8,16}`.
- Include MeZO-style one/two-point control if cheap, random direction baseline, true-gradient normalized SGD reference for predicted one-step loss decrease, equal forward-pass/wall accounting, and loss-std adaptive step sizing versus fixed step.
- Emit C23/C42-style normalized diagnostic rows and perturbation-seed sidecar where feasible.

## Current Evidence

Stage-2 CPU proxy diagnostic completed on three no-update task/model cells:
`sklearn_digits/tiny_mlp_h16`, `mnist/tiny_mlp_h16`, and
`fashion_mnist/tiny_mlp_h16`.

FZOO-style one-sided Rademacher estimates were run at `forward_n={2,4,8,16}`
with perturbation seeds `101,202,303`, `epsilon=1e-4`, no optimizer step, and no
parameter update. The best median FZOO cosine at `forward_n<=8` was `0.023563`
at `forward_n=8`, far below the `0.25` continue threshold. Median sign
agreement was near random (`0.508219` at `forward_n=8`). The predicted one-step
decrease was positive in `3/3` cells, but it was almost entirely explained by
the exact-gradient normalized-SGD reference: FZOO predicted decreases at
`forward_n=8` were only `1.59e-05` to `2.94e-05` versus exact reference
decreases of `4.45e-04` to `1.17e-03`.

Loss-std adaptation used
`adaptive_step_norm = fixed_step_norm / max(1, std(finite_difference_slopes))`
on the same normalized estimator direction. It did not improve over fixed-step
ZO: median adaptive-minus-fixed predicted decrease was `0.0`. Median FZOO wall
ratio over `forward_n<=8` was `1.278222` versus exact backward timing, without a
memory-constrained use case.

Gate verdict: **stop_no_training**. Do not promote C70 to a training run.

## Engineer Diagnostic Result

- Run ID: `C70_fzoo_estimator_diagnostic_20260501T_stage2_cpu_proxy`
- Command: `uv run python /workspace/research/cycle-fzoo-estimator-diagnostic/fzoo_estimator_diagnostic.py --tasks sklearn_digits,mnist,fashion_mnist --rademacher-seeds 101,202,303 --forward-ns 2,4,8,16 --output-dir /workspace/research/cycle-fzoo-estimator-diagnostic/artifacts/C70_fzoo_estimator_diagnostic_20260501T_stage2_cpu_proxy`
- Device: CPU, `torch_threads=1`; total wall `~1.2s`
- Tasks/cells: `sklearn_digits/tiny_mlp_h16`, `mnist/tiny_mlp_h16`, `fashion_mnist/tiny_mlp_h16`
- Scope: no training and no parameter updates.
- Methodology note: the C23/C42 CLI is optimizer-outcome oriented. It ingested C70 compatibility rows where negative predicted decrease maps to `final_loss` and gradient cosine maps to `final_acc`; output decision was `draft` with `5` caught flags.

| Gate component | Observed | Pass |
|---|---:|---:|
| FZOO median cosine at `forward_n<=8` | `0.023563` | `False` |
| Positive predicted decrease cells | `3/3` | `True` |
| Loss-std adaptation improves fixed ZO | `0.0` median delta | `False` |
| Median wall ratio vs exact backward over `forward_n<=8` | `1.278222` | `False` |

Note: the stage-2 `summary.json` and `gate.csv` record
`median_wall_ratio_vs_exact_backward_le_8=1.2782216000855615`. A `1.05121`
wall-ratio value was not present in the source-of-truth C70 artifacts.

FZOO median cosine by forward budget:

| `forward_n` | median cosine | median sign agreement | median predicted decrease | median wall ratio |
|---:|---:|---:|---:|---:|
| 2 | `0.008131` | `0.502097` | `7.11e-06` | `1.122408` |
| 4 | `0.016196` | `0.504811` | `1.38e-05` | `1.585750` |
| 8 | `0.023563` | `0.508219` | `2.54e-05` | `1.985961` |
| 16 | `0.041217` | `0.513447` | `3.73e-05` | `1.496811` |

At `forward_n=8`, the MeZO-style two-point control also stayed weak:
`0.053746` cosine on sklearn digits, `0.013173` on MNIST, and `0.013637` on
Fashion-MNIST. The random direction baseline was near zero or negative:
`-0.004113`, `-0.001452`, and `0.001162` on the same cells.

Artifacts:

- `diagnostic_rows.csv`: `/workspace/research/cycle-fzoo-estimator-diagnostic/artifacts/C70_fzoo_estimator_diagnostic_20260501T_stage2_cpu_proxy/diagnostic_rows.csv`
- `aggregate.csv`: `/workspace/research/cycle-fzoo-estimator-diagnostic/artifacts/C70_fzoo_estimator_diagnostic_20260501T_stage2_cpu_proxy/aggregate.csv`
- `gate.csv`: `/workspace/research/cycle-fzoo-estimator-diagnostic/artifacts/C70_fzoo_estimator_diagnostic_20260501T_stage2_cpu_proxy/gate.csv`
- `normalized_methodology.csv`: `/workspace/research/cycle-fzoo-estimator-diagnostic/artifacts/C70_fzoo_estimator_diagnostic_20260501T_stage2_cpu_proxy/normalized_methodology.csv`
- `seed_sidecar.csv`: `/workspace/research/cycle-fzoo-estimator-diagnostic/artifacts/C70_fzoo_estimator_diagnostic_20260501T_stage2_cpu_proxy/seed_sidecar.csv`
- `methodology_gate`: `/workspace/research/cycle-fzoo-estimator-diagnostic/artifacts/C70_fzoo_estimator_diagnostic_20260501T_stage2_cpu_proxy/methodology_gate`
- `summary.json`: `/workspace/research/cycle-fzoo-estimator-diagnostic/artifacts/C70_fzoo_estimator_diagnostic_20260501T_stage2_cpu_proxy/summary.json`

Validation:

- `uv run python -m py_compile /workspace/research/cycle-fzoo-estimator-diagnostic/fzoo_estimator_diagnostic.py` passed.
- One-cell smoke run passed and emitted finite rows.
- Full three-cell diagnostic passed and emitted 216 diagnostic rows, 72 normalized methodology rows, and 216 seed-sidecar rows.

Limitations:

- This is a local proxy diagnostic only (`is_proxy=true`, `proxy_target=FZOO`
  for FZOO rows), not a FZOO superiority claim.
- No training trajectory, optimizer state evolution, GPU throughput, or larger
  model behavior was tested.
- CPU wall ratios are small-run timing measurements and are noisy, but the
  signal-quality failure is large enough that timing noise does not affect the
  stop recommendation.

Changed files:

- `/workspace/research/cycle-fzoo-estimator-diagnostic/fzoo_estimator_diagnostic.py`
- `/workspace/research/cycle-fzoo-estimator-diagnostic/C70_status.md`
- `/workspace/reports/C70_fzoo_estimator_diagnostic.md`
- Generated artifacts under `/workspace/research/cycle-fzoo-estimator-diagnostic/artifacts/C70_fzoo_estimator_diagnostic_20260501T_stage2_cpu_proxy/`

## Continuity

C70 is stopped at the no-training diagnostic gate. Reuse Planck only if the
team lead explicitly reopens the FZOO estimator question with a new diagnostic
reason; otherwise do not promote this cycle to training.
