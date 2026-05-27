# C64 Lookahead Slow-Weight Wrapper

## Summary

Decision: **stop_after_digits**. Image expansion admitted: **false**.
The digits proxy did not alter AdamW moment semantics for Lookahead; the slow weights are a separate outer-loop state. EMA and SWA rows are evaluation-only/checkpoint-averaging controls.

## Proxy / Source Boundary and Exclusions

- Source: `sklearn.datasets.load_digits`, stratified train/eval splits by seed.
- Proxy tasks: three digits-only model variants (`digits_mlp64`, `digits_mlp128`, `digits_linear`) used to exercise the 2/3 fast-lane gate without image datasets.
- Exclusions: no MNIST/Fashion/image expansion was run unless the digits gate admitted it; no GPU was used by default.
- Not C6/C55/C26/v-only/C-AdamW cadence: Lookahead wraps normal AdamW inner updates, while exact C-AdamW is included only as a required comparison/control.

## Run

- Run ID: `C64_lookahead_slow_weight_wrapper_digits`
- Command: `uv run python /workspace/research/cycle-lookahead-slow-weight-wrapper/lookahead_slow_weight_wrapper_probe.py --include-lookahead-cadamw --output-dir /workspace/research/cycle-lookahead-slow-weight-wrapper/artifacts/C64_lookahead_slow_weight_wrapper_digits --run-id C64_lookahead_slow_weight_wrapper_digits --methodology-output-dir /workspace/research/cycle-lookahead-slow-weight-wrapper/artifacts/C64_lookahead_slow_weight_wrapper_digits_methodology`
- Device: `cpu`; torch threads: `2`
- Runtime: 5.75 sec
- Tasks: digits_mlp64, digits_mlp128, digits_linear; seeds: 0, 1, 2
- Budget: 4096 train examples/config, batch 64, eval every 512 examples.
- Methodology output path: `/workspace/research/cycle-lookahead-slow-weight-wrapper/artifacts/C64_lookahead_slow_weight_wrapper_digits_methodology`

## Commands

```bash
uv run python -m py_compile /workspace/research/cycle-lookahead-slow-weight-wrapper/lookahead_slow_weight_wrapper_probe.py
uv run python /workspace/research/cycle-lookahead-slow-weight-wrapper/lookahead_slow_weight_wrapper_probe.py --smoke --output-dir /workspace/research/cycle-lookahead-slow-weight-wrapper/artifacts/C64_lookahead_slow_weight_wrapper_smoke --run-id C64_lookahead_slow_weight_wrapper_smoke --methodology-output-dir /workspace/research/cycle-lookahead-slow-weight-wrapper/artifacts/C64_lookahead_slow_weight_wrapper_smoke_methodology
uv run python /workspace/research/cycle-lookahead-slow-weight-wrapper/lookahead_slow_weight_wrapper_probe.py --include-lookahead-cadamw --output-dir /workspace/research/cycle-lookahead-slow-weight-wrapper/artifacts/C64_lookahead_slow_weight_wrapper_digits --run-id C64_lookahead_slow_weight_wrapper_digits --methodology-output-dir /workspace/research/cycle-lookahead-slow-weight-wrapper/artifacts/C64_lookahead_slow_weight_wrapper_digits_methodology
uv run python /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py --normalized-csv /workspace/research/cycle-lookahead-slow-weight-wrapper/artifacts/C64_lookahead_slow_weight_wrapper_digits/normalized_methodology.csv --seed-csv /workspace/research/cycle-lookahead-slow-weight-wrapper/artifacts/C64_lookahead_slow_weight_wrapper_digits/seed_sidecar.csv --source C64 --out-dir /workspace/research/cycle-lookahead-slow-weight-wrapper/artifacts/C64_lookahead_slow_weight_wrapper_digits_methodology
```

Validation status: `py_compile` passed; CPU digits smoke passed with zero nonfinite events; full CPU digits gate passed execution health with zero nonfinite events. Methodology gate output was written to the path above.

## Digits Gate

| task | lookahead config | loss improve vs tuned | acc improve pp | early AUC regress vs matched | EMA/SWA explains | slow bytes | distance mean | pass |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| digits_mlp64 | lookahead_adamw_lr0.01_wd0_b10.9_b20.999_k5_alpha0.5 | -31.80% | -2.136 | 32.85% | true | 35880 | 0.080904 | false |
| digits_mlp128 | lookahead_adamw_lr0.01_wd0_b10.9_b20.999_k5_alpha0.5 | -2.32% | -0.093 | 28.75% | true | 104488 | 0.078034 | false |
| digits_linear | lookahead_adamw_lr0.01_wd0_b10.9_b20.999_k5_alpha0.5 | -63.60% | -3.064 | 28.91% | true | 2600 | 0.112920 | false |

Gate rule: Lookahead+AdamW must improve final loss >=2% or accuracy >=0.5 pp on 2/3 digits proxy tasks, early-loss AUC regression <=1% versus matched AdamW inner config, and EMA/SWA-only controls must not explain the result.

## Methodology Gate

Methodology CLI decision: `draft`. It read 18 normalized rows and 60 seed-sidecar rows. Caught flags were expected for this negative standalone probe: final metric failures, same-or-lower-byte dominance, early-AUC harm, mixed seed signs, and persistent/transient memory fields. No methodology flag contradicts the stop decision.

## Best Config Metrics

| task | family | config | early AUC | final loss | final acc | state bytes | slow/EMA/SWA bytes | nonfinite | wall sec |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| digits_linear | adamw | adamw_lr0.01_wd0_b10.9_b20.999 | 1.217892 | 0.640438 | 0.9071 | 5200 | 0 | 0 | 0.01 |
| digits_linear | adamw_ema_eval | adamw_ema_eval_lr0.01_wd0_b10.9_b20.999_ema0.98 | 1.850243 | 1.227772 | 0.8821 | 7800 | 2600 | 0 | 0.01 |
| digits_linear | adamw_swa_eval | adamw_swa_eval_lr0.01_wd0_b10.9_b20.999_swa0.5 | 1.269727 | 0.801341 | 0.9044 | 7800 | 2600 | 0 | 0.01 |
| digits_linear | cautious_adamw | cautious_adamw_lr0.01_wd0_b10.9_b20.999 | 1.047513 | 0.497190 | 0.9248 | 5200 | 0 | 0 | 0.01 |
| digits_linear | lookahead_adamw | lookahead_adamw_lr0.01_wd0_b10.9_b20.999_k5_alpha0.5 | 1.570027 | 1.047788 | 0.8765 | 7800 | 2600 | 0 | 0.01 |
| digits_linear | lookahead_cautious_adamw | lookahead_cautious_adamw_lr0.01_wd0_b10.9_b20.999_k5_alpha0.5 | 1.406355 | 0.845279 | 0.8997 | 7800 | 2600 | 0 | 0.01 |
| digits_mlp128 | adamw | adamw_lr0.01_wd0_b10.9_b20.999 | 0.498019 | 0.218466 | 0.9387 | 208976 | 0 | 0 | 0.03 |
| digits_mlp128 | adamw_ema_eval | adamw_ema_eval_lr0.01_wd0_b10.9_b20.999_ema0.98 | 1.379017 | 0.365281 | 0.9461 | 313464 | 104488 | 0 | 0.03 |
| digits_mlp128 | adamw_swa_eval | adamw_swa_eval_lr0.01_wd0_b10.9_b20.999_swa0.5 | 0.480916 | 0.158142 | 0.9536 | 313464 | 104488 | 0 | 0.03 |
| digits_mlp128 | cautious_adamw | cautious_adamw_lr0.01_wd0_b10.9_b20.999 | 0.404542 | 0.172638 | 0.9554 | 208976 | 0 | 0 | 0.04 |
| digits_mlp128 | lookahead_adamw | lookahead_adamw_lr0.01_wd0_b10.9_b20.999_k5_alpha0.5 | 0.641201 | 0.223541 | 0.9378 | 313464 | 104488 | 0 | 0.03 |
| digits_mlp128 | lookahead_cautious_adamw | lookahead_cautious_adamw_lr0.01_wd0_b10.9_b20.999_k10_alpha0.5 | 0.449006 | 0.186581 | 0.9443 | 313464 | 104488 | 0 | 0.04 |
| digits_mlp64 | adamw | adamw_lr0.01_wd0_b10.9_b20.999 | 0.661147 | 0.198269 | 0.9461 | 71760 | 0 | 0 | 0.02 |
| digits_mlp64 | adamw_ema_eval | adamw_ema_eval_lr0.01_wd0_b10.9_b20.999_ema0.98 | 1.576754 | 0.538971 | 0.9341 | 107640 | 35880 | 0 | 0.02 |
| digits_mlp64 | adamw_swa_eval | adamw_swa_eval_lr0.01_wd0_b10.9_b20.999_swa0.5 | 0.654078 | 0.209977 | 0.9461 | 107640 | 35880 | 0 | 0.02 |
| digits_mlp64 | cautious_adamw | cautious_adamw_lr0.01_wd0_b10.9_b20.999 | 0.510013 | 0.177531 | 0.9480 | 71760 | 0 | 0 | 0.03 |
| digits_mlp64 | lookahead_adamw | lookahead_adamw_lr0.01_wd0_b10.9_b20.999_k5_alpha0.5 | 0.878318 | 0.261324 | 0.9248 | 107640 | 35880 | 0 | 0.03 |
| digits_mlp64 | lookahead_cautious_adamw | lookahead_cautious_adamw_lr0.01_wd0_b10.9_b20.999_k10_alpha0.5 | 0.604513 | 0.199946 | 0.9424 | 107640 | 35880 | 0 | 0.03 |

## Artifacts

- `summary_csv`: `/workspace/research/cycle-lookahead-slow-weight-wrapper/artifacts/C64_lookahead_slow_weight_wrapper_digits/seed_metrics.csv`
- `curves_csv`: `/workspace/research/cycle-lookahead-slow-weight-wrapper/artifacts/C64_lookahead_slow_weight_wrapper_digits/eval_curves.csv`
- `aggregate_csv`: `/workspace/research/cycle-lookahead-slow-weight-wrapper/artifacts/C64_lookahead_slow_weight_wrapper_digits/aggregate_metrics.csv`
- `best_csv`: `/workspace/research/cycle-lookahead-slow-weight-wrapper/artifacts/C64_lookahead_slow_weight_wrapper_digits/best_by_family.csv`
- `gate_csv`: `/workspace/research/cycle-lookahead-slow-weight-wrapper/artifacts/C64_lookahead_slow_weight_wrapper_digits/digits_gate.csv`
- `gate_json`: `/workspace/research/cycle-lookahead-slow-weight-wrapper/artifacts/C64_lookahead_slow_weight_wrapper_digits/gate.json`
- `normalized_csv`: `/workspace/research/cycle-lookahead-slow-weight-wrapper/artifacts/C64_lookahead_slow_weight_wrapper_digits/normalized_methodology.csv`
- `seed_sidecar_csv`: `/workspace/research/cycle-lookahead-slow-weight-wrapper/artifacts/C64_lookahead_slow_weight_wrapper_digits/seed_sidecar.csv`
- `events_jsonl`: `/workspace/research/cycle-lookahead-slow-weight-wrapper/artifacts/C64_lookahead_slow_weight_wrapper_digits/events.jsonl`
- `report_md`: `/workspace/reports/C64_lookahead_slow_weight_wrapper.md`

## Recommendation and Limitations

- Recommendation: stop after digits for C64; Lookahead+AdamW did not satisfy the fast-lane gate after EMA/SWA controls.
- The result is a CPU digits proxy only; it does not establish image, large-model, GPU, or distributed behavior.
- EMA/SWA controls are evaluation-only averages and are not equivalent to Lookahead because they never overwrite fast training weights.
- The C-AdamW comparison uses exact coordinate masking `(update * grad) > 0` with `numel / kept` rescaling and the same AdamW `m/v` state.
