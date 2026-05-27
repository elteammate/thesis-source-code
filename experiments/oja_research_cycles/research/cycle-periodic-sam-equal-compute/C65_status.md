# C65 Periodic SAM Equal-Compute Status

- Cycle ID: C65 periodic SAM equal-compute wrapper
- Manager: C65 manager
- Workspace: `/workspace/research/cycle-periodic-sam-equal-compute`
- Report: `/workspace/reports/C65_periodic_sam_equal_compute.md`
- Run ID prefix: `C65_periodic_sam_equal_compute`
- Current stage: fast-lane stage 2 scaffold; engineer active
- Active specialist: `ml-pytorch-engineer-subagent` Goodall (`019de213-98bb-7ca3-8bbd-d05d86d74b0b`)
- Budget: CPU digits or `<=2GB` tiny image smoke only; no shared `>2GB` run without proposal

## Hypothesis

Periodic sharpness-aware perturbation may improve final validation/generalization where early-loss optimizers saturate, but only if it survives equal-backward and equal-wall controls.

## Required First Delivery

- `py_compile` status for the C65 probe script.
- CPU sklearn digits or `<=2GB` tiny image smoke.
- Controls: tuned AdamW, exact/local C-AdamW, equal-backward AdamW, equal-wall AdamW, SAM-AdamW every step, periodic SAM-AdamW cadence/radius sweep.
- Artifacts: `seed_results.csv`, `aggregate.csv`, `gate.csv`, `normalized_methodology.csv`, `seed_pairs.csv` if feasible, `summary.json`, and methodology gate output if feasible.

## Gate

Promote only if periodic SAM improves final validation loss by `>=2%` or accuracy by `>=0.5` pp on `2/3` cells after equal-backward/equal-wall accounting, with wall-normalized early-loss AUC regression `<=1%`.

Stop if extra compute explains the result, if only training loss improves, if radius tuning dominates, or if C-AdamW/equal-compute AdamW catches up.

## Current Decision

Pending engineer smoke. This scaffold is a status artifact only and does not claim evidence.

<!-- C65_ENGINEER_SMOKE_RESULTS_START -->
## Engineer Smoke Results

- Updated: `2026-05-01T05:52:23Z`
- Run ID: `C65_periodic_sam_equal_compute_20260501T055220Z_cpu_digits_smoke`
- Decision: **stop_tuned_adamw_not_beaten**
- Reason: periodic SAM did not beat tuned AdamW on >=2/3 paired seed cells
- Probe command: `uv run python /workspace/research/cycle-periodic-sam-equal-compute/periodic_sam_equal_compute_probe.py --smoke --seeds 0,1,2 --base-steps 24 --eval-every-steps 6 --lrs 0.003,0.01 --weight-decays 0,0.01 --rhos 0.01,0.05,0.1 --cadences 2,4`
- Artifacts: `/workspace/research/cycle-periodic-sam-equal-compute/artifacts/C65_periodic_sam_equal_compute_20260501T055220Z_cpu_digits_smoke/summary.json`
- Best periodic SAM: `periodic_sam_adamw_k2_rho0.01_lr0.01_wd0.01` loss `0.448065`, acc `0.8514`.
- Tuned AdamW: `adamw_lr0.01_wd0.01` loss `0.447139`, acc `0.8514`.
<!-- C65_ENGINEER_SMOKE_RESULTS_END -->
