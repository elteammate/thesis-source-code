# C57 LR-Squared Weight Decay Sidecar

## Summary

Decision: **stop_archive_or_narrow_revision**.
This is a norm/schedule sidecar probe, not a sign-selective CWD revival. It changes only the decoupled weight-decay shrink schedule and adds no optimizer state.
LR-squared WD uses `p *= (1 - wd_lr2 * lr_t^2)` with `wd_lr2 = weight_decay / base_lr`, so constant-LR cumulative shrink matches standard AdamW at the same LR while cosine schedules apply weaker late shrink.
Gate rule: Continue only if active LR2 WD gives >=1.5% early-AUC improvement or a final loss/accuracy advantage with no-harm tolerances over both standard WD and wd=0 on >=2/3 cells, does not collapse to wd=0, has zero nonfinite, matched tuning budget, and positive norm-stabilization/metric-improvement correlation. Norm-stabilization/metric-improvement correlation was `-0.2339`.

## Source and Proxy Boundary

- Source/proxy warning: this is a small cached-task proxy for AdamW/C-AdamW schedule sensitivity, not a paper reproduction, not a large-model optimizer claim, and not a CWD or sign-selective decay claim.
- Exact C-AdamW follows the C37/C40/C43 convention: same persistent AdamW `m/v`, adaptive update masked by `(update * grad) > 0`, rescaled by kept fraction, then subtracted from parameters. Decoupled WD is applied before the adaptive update.

## Method

- Manager: M2 Boole; cycle: C57 lr2 weight decay sidecar.
- Run ID: `C57_lr2_weight_decay_sidecar_20260501T055800Z_pilot`
- Smoke command: `uv run python -m py_compile /workspace/research/cycle-lr2-weight-decay-sidecar/lr2_weight_decay_sidecar.py` then `uv run python /workspace/research/cycle-lr2-weight-decay-sidecar/lr2_weight_decay_sidecar.py --smoke --device cpu --run-id C57_lr2_weight_decay_sidecar_smoke_20260501T000000Z --output-dir /workspace/research/cycle-lr2-weight-decay-sidecar/artifacts/C57_lr2_weight_decay_sidecar_smoke_20260501T000000Z --report-path /workspace/reports/C57_lr2_weight_decay_sidecar.md`
- Full command: `uv run python /workspace/research/cycle-lr2-weight-decay-sidecar/lr2_weight_decay_sidecar.py --tasks sklearn_digits,mnist,fashion_mnist --seeds 0,1,2 --example-budget 4096 --eval-every-examples 512 --batch-size 64 --digits-train-size 1200 --digits-eval-size 360 --image-train-size 2048 --image-eval-size 1024 --lrs 0.003,0.006 --weight-decays 0,0.01 --schedules constant,cosine --device cuda --torch-threads 2 --run-id C57_lr2_weight_decay_sidecar_20260501T055800Z_pilot --output-dir /workspace/research/cycle-lr2-weight-decay-sidecar/artifacts/C57_lr2_weight_decay_sidecar_20260501T055800Z_pilot --report-path /workspace/reports/C57_lr2_weight_decay_sidecar.md`
- Methodology command: `uv run python /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py --normalized-csv /workspace/research/cycle-lr2-weight-decay-sidecar/artifacts/C57_lr2_weight_decay_sidecar_20260501T055800Z_pilot/normalized_methodology.csv --seed-csv /workspace/research/cycle-lr2-weight-decay-sidecar/artifacts/C57_lr2_weight_decay_sidecar_20260501T055800Z_pilot/normalized_seed_pairs.csv --source C57 --out-dir /workspace/research/cycle-lr2-weight-decay-sidecar/artifacts/C57_lr2_weight_decay_sidecar_20260501T055800Z_pilot/methodology_gate`
- Methodology output: `/workspace/research/cycle-lr2-weight-decay-sidecar/artifacts/C57_lr2_weight_decay_sidecar_20260501T055800Z_pilot/methodology_gate/summary.json`; methodology decision `draft`, 7 caught flags, 24 normalized rows, 48 seed rows.
- Device: `cuda`; torch threads: `2`
- Runtime: 32.24 sec
- Tasks: sklearn_digits, mnist, fashion_mnist; seeds: 0, 1, 2
- Budget: 4096 train examples/config, batch 64, eval every 512 examples.
- LR grid: [0.003, 0.006]; WD grid: [0.0, 0.01]; schedules: ['constant', 'cosine'].
- Controls: AdamW standard decoupled WD, AdamW `wd=0`, AdamW LR-squared WD, exact C-AdamW standard WD, and optional C-AdamW LR-squared WD.
- Standard WD per-step shrink is `1 - lr_t * weight_decay`; LR2 per-step shrink is `1 - (weight_decay / base_lr) * lr_t^2`.
- `wd=0` rows are retained only as controls; LR2 gate candidates must use active nonzero decay.
- Persistent and transient sidecar bytes are unchanged versus AdamW/C-AdamW in this implementation.

## Tuning Budget

| method family | configs |
|---|---:|
| adamw | 8 |
| adamw_lr2_wd | 8 |
| cautious_adamw | 8 |
| cautious_adamw_lr2_wd | 8 |

## Gate

| task | comparison | candidate config | std config | zero config | early vs std | early vs zero | loss vs std | loss vs zero | acc std pp | acc zero pp | shrink | norm stab | pass |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fashion_mnist | adamw_lr2_wd vs adamw | adamw_lr2_wd_cosine_lr0.006_wd0.01_b10.9_b20.999 | adamw_cosine_lr0.006_wd0.01_b10.9_b20.999 | adamw_cosine_lr0.006_wd0_b10.9_b20.999 | -0.00% | -0.12% | -0.03% | 0.10% | -0.065 | -0.228 | 0.998554 | -0.000119 | no |
| fashion_mnist | cautious_adamw_lr2_wd vs cautious_adamw | cautious_adamw_lr2_wd_cosine_lr0.006_wd0.01_b10.9_b20.999 | cautious_adamw_cosine_lr0.006_wd0.01_b10.9_b20.999 | cautious_adamw_cosine_lr0.006_wd0_b10.9_b20.999 | 0.01% | 0.63% | -0.06% | 1.54% | -0.195 | -0.391 | 0.998554 | -0.000415 | no |
| mnist | adamw_lr2_wd vs adamw | adamw_lr2_wd_cosine_lr0.006_wd0.01_b10.9_b20.999 | adamw_cosine_lr0.006_wd0.01_b10.9_b20.999 | adamw_cosine_lr0.006_wd0_b10.9_b20.999 | -0.00% | 0.02% | 11.04% | 12.99% | -1.595 | -1.986 | 0.998554 | -0.000110 | no |
| mnist | cautious_adamw_lr2_wd vs cautious_adamw | cautious_adamw_lr2_wd_cosine_lr0.006_wd0.01_b10.9_b20.999 | cautious_adamw_cosine_lr0.006_wd0.01_b10.9_b20.999 | cautious_adamw_cosine_lr0.006_wd0_b10.9_b20.999 | -0.02% | -0.40% | -0.10% | -0.95% | 0.163 | 0.260 | 0.998554 | -0.000319 | yes |
| sklearn_digits | adamw_lr2_wd vs adamw | adamw_lr2_wd_lr0.006_wd0.01_b10.9_b20.999 | adamw_lr0.006_wd0.01_b10.9_b20.999 | adamw_lr0.006_wd0_b10.9_b20.999 | 0.00% | 0.05% | 0.00% | 0.04% | 0.000 | 0.093 | 0.996167 | 0.000000 | no |
| sklearn_digits | cautious_adamw_lr2_wd vs cautious_adamw | cautious_adamw_lr2_wd_lr0.006_wd0.01_b10.9_b20.999 | cautious_adamw_lr0.006_wd0.01_b10.9_b20.999 | cautious_adamw_lr0.006_wd0_b10.9_b20.999 | 0.00% | -0.01% | 0.00% | -0.52% | 0.000 | -0.093 | 0.996167 | 0.000000 | no |

## Selected Metrics

| task | family | config | early AUC | final loss | final acc | eff decay | cum shrink | param norm cv | grad norm | persistent | transient | nonfinite |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fashion_mnist | adamw | adamw_cosine_lr0.006_wd0.01_b10.9_b20.999 | 0.941155 | 0.684087 | 0.7490 | 0.00003000 | 0.998082 | 0.182599 | 2.279465 | 946256 | 1419384 | 0 |
| fashion_mnist | adamw | adamw_cosine_lr0.006_wd0_b10.9_b20.999 | 0.942212 | 0.683233 | 0.7520 | 0.00000000 | 1.000000 | 0.183076 | 2.269579 | 946256 | 1419384 | 0 |
| fashion_mnist | adamw | adamw_lr0.003_wd0.01_b10.9_b20.999 | 0.998267 | 0.702056 | 0.7503 | 0.00003000 | 0.998082 | 0.150127 | 2.678064 | 946256 | 1419384 | 0 |
| fashion_mnist | adamw_lr2_wd | adamw_lr2_wd_cosine_lr0.006_wd0.01_b10.9_b20.999 | 0.941125 | 0.683901 | 0.7497 | 0.00002262 | 0.998554 | 0.182719 | 2.279322 | 946256 | 1419384 | 0 |
| fashion_mnist | cautious_adamw | cautious_adamw_cosine_lr0.006_wd0.01_b10.9_b20.999 | 0.861149 | 0.619648 | 0.7809 | 0.00003000 | 0.998082 | 0.244758 | 2.060341 | 946256 | 1419384 | 0 |
| fashion_mnist | cautious_adamw | cautious_adamw_cosine_lr0.006_wd0_b10.9_b20.999 | 0.855910 | 0.609902 | 0.7829 | 0.00000000 | 1.000000 | 0.244337 | 2.080302 | 946256 | 1419384 | 0 |
| fashion_mnist | cautious_adamw_lr2_wd | cautious_adamw_lr2_wd_cosine_lr0.006_wd0.01_b10.9_b20.999 | 0.861278 | 0.619273 | 0.7790 | 0.00002262 | 0.998554 | 0.244752 | 2.049684 | 946256 | 1419384 | 0 |
| mnist | adamw | adamw_cosine_lr0.006_wd0.01_b10.9_b20.999 | 0.703487 | 0.417430 | 0.8796 | 0.00003000 | 0.998082 | 0.184326 | 1.630523 | 946256 | 1419384 | 0 |
| mnist | adamw | adamw_cosine_lr0.006_wd0_b10.9_b20.999 | 0.703331 | 0.417691 | 0.8789 | 0.00000000 | 1.000000 | 0.184715 | 1.631984 | 946256 | 1419384 | 0 |
| mnist | adamw | adamw_lr0.006_wd0.01_b10.9_b20.999 | 0.720424 | 0.375945 | 0.8955 | 0.00006000 | 0.996167 | 0.239181 | 1.662862 | 946256 | 1419384 | 0 |
| mnist | adamw | adamw_lr0.006_wd0_b10.9_b20.999 | 0.718764 | 0.369447 | 0.8994 | 0.00000000 | 1.000000 | 0.239978 | 1.657346 | 946256 | 1419384 | 0 |
| mnist | adamw_lr2_wd | adamw_lr2_wd_cosine_lr0.006_wd0.01_b10.9_b20.999 | 0.703482 | 0.417453 | 0.8796 | 0.00002262 | 0.998554 | 0.184436 | 1.631111 | 946256 | 1419384 | 0 |
| mnist | cautious_adamw | cautious_adamw_cosine_lr0.006_wd0.01_b10.9_b20.999 | 0.599153 | 0.343144 | 0.9001 | 0.00003000 | 0.998082 | 0.269439 | 1.429014 | 946256 | 1419384 | 0 |
| mnist | cautious_adamw | cautious_adamw_cosine_lr0.006_wd0_b10.9_b20.999 | 0.601440 | 0.346103 | 0.8971 | 0.00000000 | 1.000000 | 0.269243 | 1.448654 | 946256 | 1419384 | 0 |
| mnist | cautious_adamw | cautious_adamw_lr0.006_wd0_b10.9_b20.999 | 0.624847 | 0.403567 | 0.8991 | 0.00000000 | 1.000000 | 0.331580 | 1.474566 | 946256 | 1419384 | 0 |
| mnist | cautious_adamw_lr2_wd | cautious_adamw_lr2_wd_cosine_lr0.006_wd0.01_b10.9_b20.999 | 0.599051 | 0.342811 | 0.9017 | 0.00002262 | 0.998554 | 0.269562 | 1.427980 | 946256 | 1419384 | 0 |
| sklearn_digits | adamw | adamw_lr0.006_wd0.01_b10.9_b20.999 | 0.699028 | 0.215292 | 0.9341 | 0.00006000 | 0.996167 | 0.193645 | 1.088917 | 132176 | 198264 | 0 |
| sklearn_digits | adamw | adamw_lr0.006_wd0_b10.9_b20.999 | 0.698656 | 0.215202 | 0.9331 | 0.00000000 | 1.000000 | 0.194279 | 1.089954 | 132176 | 198264 | 0 |
| sklearn_digits | adamw_lr2_wd | adamw_lr2_wd_lr0.006_wd0.01_b10.9_b20.999 | 0.699028 | 0.215292 | 0.9341 | 0.00006000 | 0.996167 | 0.193645 | 1.088917 | 132176 | 198264 | 0 |
| sklearn_digits | cautious_adamw | cautious_adamw_lr0.006_wd0.01_b10.9_b20.999 | 0.528774 | 0.165906 | 0.9452 | 0.00006000 | 0.996167 | 0.216455 | 1.069335 | 132176 | 198264 | 0 |
| sklearn_digits | cautious_adamw | cautious_adamw_lr0.006_wd0_b10.9_b20.999 | 0.528812 | 0.166782 | 0.9461 | 0.00000000 | 1.000000 | 0.217399 | 1.069649 | 132176 | 198264 | 0 |
| sklearn_digits | cautious_adamw_lr2_wd | cautious_adamw_lr2_wd_lr0.006_wd0.01_b10.9_b20.999 | 0.528774 | 0.165906 | 0.9452 | 0.00006000 | 0.996167 | 0.216455 | 1.069335 | 132176 | 198264 | 0 |

## Seed Signs

Signs are candidate minus baseline. Lower final loss and early AUC use `-` as better for LR2 WD; higher accuracy uses `+` as better for LR2 WD.

| task | comparison | loss signs | acc signs | early AUC signs |
|---|---|---:|---:|---:|
| fashion_mnist | adamw_lr2_wd vs adamw_standard_wd | --+ | +0+ | --+ |
| fashion_mnist | adamw_lr2_wd vs adamw_zero_wd | ++- | +-+ | -+- |
| fashion_mnist | cautious_adamw_lr2_wd vs cautious_adamw_standard_wd | +-- | +-- | ++- |
| fashion_mnist | cautious_adamw_lr2_wd vs cautious_adamw_zero_wd | +++ | +-- | +++ |
| mnist | adamw_lr2_wd vs adamw_standard_wd | +++ | 000 | +-+ |
| mnist | adamw_lr2_wd vs adamw_zero_wd | +-- | ++0 | +-+ |
| mnist | cautious_adamw_lr2_wd vs cautious_adamw_standard_wd | -++ | +0+ | -+- |
| mnist | cautious_adamw_lr2_wd vs cautious_adamw_zero_wd | --- | +0+ | --- |
| sklearn_digits | adamw_lr2_wd vs adamw_standard_wd | 000 | 000 | 000 |
| sklearn_digits | adamw_lr2_wd vs adamw_zero_wd | +-- | -++ | +++ |
| sklearn_digits | cautious_adamw_lr2_wd vs cautious_adamw_standard_wd | 000 | 000 | 000 |
| sklearn_digits | cautious_adamw_lr2_wd vs cautious_adamw_zero_wd | -+- | -00 | ++- |

## Decay and Norm Summary

- Cumulative shrink and effective decay are logged per row in `aggregate.csv`; selected rows above show that LR2 active candidates did not silently collapse to exact `wd=0` unless their cumulative shrink is 1.0.
- Norm stabilization correlation with the metric-improvement proxy: `-0.233852`; positive correlation required for continue.

## Artifacts

- `seed_results`: `/workspace/research/cycle-lr2-weight-decay-sidecar/artifacts/C57_lr2_weight_decay_sidecar_20260501T055800Z_pilot/seed_results.csv`
- `eval_curves`: `/workspace/research/cycle-lr2-weight-decay-sidecar/artifacts/C57_lr2_weight_decay_sidecar_20260501T055800Z_pilot/eval_curves.csv`
- `aggregate`: `/workspace/research/cycle-lr2-weight-decay-sidecar/artifacts/C57_lr2_weight_decay_sidecar_20260501T055800Z_pilot/aggregate.csv`
- `gate`: `/workspace/research/cycle-lr2-weight-decay-sidecar/artifacts/C57_lr2_weight_decay_sidecar_20260501T055800Z_pilot/gate.csv`
- `cell_table`: `/workspace/research/cycle-lr2-weight-decay-sidecar/artifacts/C57_lr2_weight_decay_sidecar_20260501T055800Z_pilot/cell_table.csv`
- `seed_pairs`: `/workspace/research/cycle-lr2-weight-decay-sidecar/artifacts/C57_lr2_weight_decay_sidecar_20260501T055800Z_pilot/seed_pairs.csv`
- `seed_signs`: `/workspace/research/cycle-lr2-weight-decay-sidecar/artifacts/C57_lr2_weight_decay_sidecar_20260501T055800Z_pilot/seed_signs.csv`
- `normalized_methodology`: `/workspace/research/cycle-lr2-weight-decay-sidecar/artifacts/C57_lr2_weight_decay_sidecar_20260501T055800Z_pilot/normalized_methodology.csv`
- `normalized_seed_pairs`: `/workspace/research/cycle-lr2-weight-decay-sidecar/artifacts/C57_lr2_weight_decay_sidecar_20260501T055800Z_pilot/normalized_seed_pairs.csv`
- `methodology_gate`: `/workspace/research/cycle-lr2-weight-decay-sidecar/artifacts/C57_lr2_weight_decay_sidecar_20260501T055800Z_pilot/methodology_gate`
- `summary`: `/workspace/research/cycle-lr2-weight-decay-sidecar/artifacts/C57_lr2_weight_decay_sidecar_20260501T055800Z_pilot/summary.json`
- `events`: `/workspace/research/cycle-lr2-weight-decay-sidecar/artifacts/C57_lr2_weight_decay_sidecar_20260501T055800Z_pilot/events.jsonl`
- `report`: `/workspace/reports/C57_lr2_weight_decay_sidecar.md`

## Changed Files

- `/workspace/research/cycle-lr2-weight-decay-sidecar/lr2_weight_decay_sidecar.py`
- `/workspace/reports/C57_lr2_weight_decay_sidecar.md`

## Limitations

- This is a cached tiny-MLP/CNN-sized proxy, not evidence for large transformers, long schedules, distributed training, or fused optimizer behavior.
- The budget covers constant and cosine schedules but not warmup, plateau, longer horizons, larger architectures, or broader WD calibration rules.
- The final no-harm thresholds are gate tolerances, not a statistical equivalence proof.
- Norm stabilization is summarized by parameter-norm CV/drift and gradient-norm summaries, not full trajectory modeling.
