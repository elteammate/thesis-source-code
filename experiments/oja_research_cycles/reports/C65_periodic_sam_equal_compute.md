# C65 Periodic SAM Equal-Compute Wrapper

## Status

Decision: **pending_fast_lane_smoke**.

The C65 workspace and report have been scaffolded. The active stage-2 engineer is preparing the first CPU digits or `<=2GB` tiny image smoke with equal-backward and equal-wall controls.

## Cycle

- Cycle ID: C65 periodic SAM equal-compute wrapper
- Manager: C65 manager
- Workspace: `/workspace/research/cycle-periodic-sam-equal-compute`
- Run ID prefix: `C65_periodic_sam_equal_compute`
- Stage: fast-lane stage 2
- Active specialist: `ml-pytorch-engineer-subagent` Goodall (`019de213-98bb-7ca3-8bbd-d05d86d74b0b`)

## Hypothesis

Periodic sharpness-aware perturbation may improve final validation/generalization where early-loss optimizers saturate, but only if it survives equal-backward and equal-wall controls.

## Required Smoke

- `py_compile` status.
- CPU sklearn digits or `<=2GB` tiny image smoke.
- Tuned AdamW, exact/local C-AdamW, equal-backward AdamW, equal-wall AdamW, SAM-AdamW every step, periodic SAM-AdamW every `k` steps, and radius/cadence sweeps.
- Backward multiplier, wall ratio, wall-normalized early-loss AUC, persistent/transient state bytes, proxy labels, final validation loss+accuracy AND checks, and paired seed signs where feasible.

## Gate

Promote only if periodic SAM improves final validation loss by `>=2%` or accuracy by `>=0.5` pp on `2/3` cells after equal-backward/equal-wall accounting, with wall-normalized early-loss AUC regression `<=1%`.

Stop if extra compute explains the result, if only training loss improves, if radius tuning dominates, or if C-AdamW/equal-compute AdamW catches up.

## Current Evidence

No smoke metrics yet. This report is a scaffold/status artifact created before first results.

## Continuity

Resume or message this same C65 manager with Goodall's outputs. Preserve the workspace path, report path, run ID prefix, active specialist handle, and the fast-lane gate above.

<!-- C65_ENGINEER_SMOKE_RESULTS_START -->
## Engineer Smoke Results

Decision: **stop_tuned_adamw_not_beaten**. periodic SAM did not beat tuned AdamW on >=2/3 paired seed cells

## Method

- Run ID: `C65_periodic_sam_equal_compute_20260501T055220Z_cpu_digits_smoke`
- Command: `uv run python /workspace/research/cycle-periodic-sam-equal-compute/periodic_sam_equal_compute_probe.py --smoke --seeds 0,1,2 --base-steps 24 --eval-every-steps 6 --lrs 0.003,0.01 --weight-decays 0,0.01 --rhos 0.01,0.05,0.1 --cadences 2,4`
- Device: `cpu`; torch threads: `2`; runtime 2.97 sec.
- CPU sklearn digits tiny MLP; seeds `0,1,2`; base steps 24; batch 64.
- SAM steps use two backwards: base gradient, rho-scaled perturbation by global grad norm, neighborhood-loss backward, restore, then AdamW step.
- Equal-backward AdamW controls run ordinary AdamW for the same backward-call count as each periodic SAM config.
- Equal-wall AdamW controls approximate the measured SAM wall by extra ordinary AdamW steps from per-seed baseline wall/step; this is labeled approximate in artifacts.
- Local exact C-AdamW uses the established mask convention `update * gradient > 0`, scaled by `numel / kept`.

## Best Rows

| family | config | loss | acc | wall-norm AUC | bwd mult | wall ratio | rho | k | state | transient upper | sharp delta |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| adamw | `adamw_lr0.01_wd0.01` | 0.447139 | 0.8514 | 1.094799 | 1.000 | 1.000 | 0 | 0 | 132176 | 198264 | nan |
| cautious_adamw | `cautious_adamw_lr0.01_wd0.01` | 0.299216 | 0.9099 | 1.126861 | 1.000 | 1.287 | 0 | 0 | 132176 | 264352 | nan |
| sam_adamw_every_step | `sam_adamw_every_step_every_rho0.01_lr0.01_wd0` | 0.451226 | 0.8524 | 1.714980 | 2.000 | 1.560 | 0.01 | 1 | 132176 | 264352 | 0.013046 |
| periodic_sam_adamw | `periodic_sam_adamw_k2_rho0.01_lr0.01_wd0.01` | 0.448065 | 0.8514 | 1.426086 | 1.500 | 1.298 | 0.01 | 2 | 132176 | 264352 | 0.012643 |
| equal_backward_adamw | `equal_backward_adamw_of_periodic_sam_adamw_k2_rho0.01_lr0.01_wd0.01_lr0.01_wd0.01` | 0.291555 | 0.9099 | 1.268811 | 1.000 | 1.475 | 0 | 0 | 132176 | 198264 | nan |
| equal_wall_adamw | `equal_wall_adamw_of_periodic_sam_adamw_k2_rho0.01_lr0.01_wd0.01_lr0.01_wd0.01` | 0.355615 | 0.8923 | 1.207130 | 1.000 | 1.295 | 0 | 0 | 132176 | 198264 | nan |

## Gate

| ref | passing seed cells | loss improvement | acc improvement pp | wall-AUC regression | pass |
|---|---:|---:|---:|---:|---:|
| adamw | 1/3 | -0.21% | 0.000 | 30.26% | no |
| cautious_adamw | 0/3 | -49.75% | -5.850 | 26.55% | no |
| equal_backward_adamw | 0/3 | -53.68% | -5.850 | 12.40% | no |
| equal_wall_adamw | 0/3 | -26.00% | -4.085 | 18.14% | no |

## Artifacts

- `seed_results`: `/workspace/research/cycle-periodic-sam-equal-compute/artifacts/C65_periodic_sam_equal_compute_20260501T055220Z_cpu_digits_smoke/seed_results.csv`
- `eval_curves`: `/workspace/research/cycle-periodic-sam-equal-compute/artifacts/C65_periodic_sam_equal_compute_20260501T055220Z_cpu_digits_smoke/eval_curves.csv`
- `aggregate`: `/workspace/research/cycle-periodic-sam-equal-compute/artifacts/C65_periodic_sam_equal_compute_20260501T055220Z_cpu_digits_smoke/aggregate.csv`
- `gate`: `/workspace/research/cycle-periodic-sam-equal-compute/artifacts/C65_periodic_sam_equal_compute_20260501T055220Z_cpu_digits_smoke/gate.csv`
- `normalized_methodology`: `/workspace/research/cycle-periodic-sam-equal-compute/artifacts/C65_periodic_sam_equal_compute_20260501T055220Z_cpu_digits_smoke/normalized_methodology.csv`
- `seed_pairs`: `/workspace/research/cycle-periodic-sam-equal-compute/artifacts/C65_periodic_sam_equal_compute_20260501T055220Z_cpu_digits_smoke/seed_pairs.csv`
- `summary`: `/workspace/research/cycle-periodic-sam-equal-compute/artifacts/C65_periodic_sam_equal_compute_20260501T055220Z_cpu_digits_smoke/summary.json`
- `events`: `/workspace/research/cycle-periodic-sam-equal-compute/artifacts/C65_periodic_sam_equal_compute_20260501T055220Z_cpu_digits_smoke/events.jsonl`
- `methodology_gate`: `/workspace/research/cycle-periodic-sam-equal-compute/artifacts/C65_periodic_sam_equal_compute_20260501T055220Z_cpu_digits_smoke/methodology_gate`
- `report`: `/workspace/reports/C65_periodic_sam_equal_compute.md`
- C42 methodology CLI decision: `draft` with 4 caught flags.

## Limitations

- This is one CPU digits smoke cell with three paired seeds; it cannot promote by itself even if the local gate passes.
- Equal-wall is an approximate local control from measured per-seed AdamW wall/step, not a scheduler-enforced wall-clock stop.
- Radius and cadence are smoke-scale sweeps; a wider grid could change the best periodic config, which is itself a risk because radius tuning may dominate.
- No GPU, tiny-image, distributed, or large-model behavior was validated.
<!-- C65_ENGINEER_SMOKE_RESULTS_END -->
