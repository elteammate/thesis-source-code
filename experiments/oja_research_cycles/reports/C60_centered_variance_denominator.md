# C60 Centered-Variance/SNR Denominator AdamW

Run ID: `C60_centered_variance_denominator_20260501T0544Z_mnist_image_smoke`
Created: `2026-05-01T05:43:57Z`

## Scope

Cheap cached-image follow-up smoke. This tests one tiny MLP image cell with the same denominator semantics and stricter floor/AdaBelief stop rules.

Prior digits gate: `C60_centered_variance_denominator_20260501T0543Z_cpu_smoke` was positive on 3/3 sklearn-digits proxy tasks, but best centered rows used nontrivial floor/collapse behavior: floor fractions `0.197`, `0.423`, `0.387`; collapse fractions `0.103`, `0.180`, `0.133`. This image follow-up is a stricter continuation check, not a benchmark.

## Commands

```bash
uv run python -m py_compile /workspace/research/cycle-centered-variance-denominator/centered_variance_denominator_probe.py
uv run python /workspace/research/cycle-centered-variance-denominator/centered_variance_denominator_probe.py --equation-smoke-only --run-id C60_centered_variance_denominator_image_equation_20260501T_followup --output-dir /workspace/research/cycle-centered-variance-denominator/artifacts/C60_centered_variance_denominator_image_equation_20260501T_followup
uv run python /workspace/research/cycle-centered-variance-denominator/centered_variance_denominator_probe.py --equation-smoke-only --output-dir /workspace/research/cycle-centered-variance-denominator/artifacts/C60_centered_variance_denominator_20260501T0544Z_mnist_image_smoke --run-id C60_centered_variance_denominator_20260501T0544Z_mnist_image_smoke
uv run python /workspace/research/cycle-centered-variance-denominator/centered_variance_denominator_probe.py --output-dir /workspace/research/cycle-centered-variance-denominator/artifacts/C60_centered_variance_denominator_20260501T0544Z_mnist_image_smoke --report-path /workspace/reports/C60_centered_variance_denominator.md --run-id C60_centered_variance_denominator_20260501T0544Z_mnist_image_smoke --tasks mnist_mlp --seeds 101,202,303 --example-budget 768 --eval-every-examples 128 --batch-size 64 --digits-train-size 1200 --digits-eval-size 360 --image-train-size 1536 --image-eval-size 512 --lrs 0.001,0.003 --beta2s 0.99,0.999 --epsilons 1e-08,1e-06 --floors 0,1e-08,1e-06 --weight-decay 0.01 --beta1 0.9 --device cpu --torch-threads 1
```

## Equation Smoke

Status: `pass`. Covered raw AdamW denominator, centered variance clamp/floor, AdaBelief residual denominator, exact C-AdamW coordinate mask path, state byte accounting, and nonfinite gradient handling.

## Gate Decision

Decision: `stop_archive_or_narrow_revision`
Image cell used: `mnist_mlp`
Passed tasks: `none`

| task | centered early gain vs AdamW | centered gain vs AdaBelief | loss harm vs AdamW | acc delta pp | denom min | denom median | denom p95 | floor frac | collapse frac | high floor/collapse | task pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mnist_mlp | 0.0684 | 0.0231 | -0.2018 | 3.060 | 0.00376356 | 0.00820149 | 0.0170646 | 0.378 | 0.140 | True | False |

Gate rule: continue only if centered denominator beats tuned AdamW by >=3% early-loss AUC, keeps final loss within 1% and accuracy within 0.5 pp, and is not explained by AdaBelief/residual variance or epsilon/floor tuning. For the single cached-image follow-up, AdaBelief match/beat or high floor/collapse forces stop.

## Methodology Notes

Tasks: `mnist_mlp`; seeds: `101,202,303`; example budget: `768`; eval every `128` examples; CPU threads: `1`.
Tuning budgets: `{"adabelief_residual": 24, "adamw": 8, "cautious_adamw": 8, "centered_variance": 24}`.
AdamW and exact C-AdamW use the same LR/beta2/epsilon grid. Centered variance and AdaBelief residual add the same denominator-floor sweep for floor ablations.
Rows include normalized aggregate metrics, paired seed sidecars, final loss + accuracy gates, state bytes, wall time, and denominator diagnostics.

## State And Runtime

| task | method | persistent bytes | transient upper bytes | wall sec mean | nonfinite count |
|---|---|---:|---:|---:|---:|
| mnist_mlp | adamw | 685136 | 1027704 | 0.0864 | 0 |
| mnist_mlp | cautious_adamw | 685136 | 1370272 | 0.0892 | 0 |
| mnist_mlp | adabelief_residual | 685136 | 1370272 | 0.0915 | 0 |
| mnist_mlp | centered_variance | 685136 | 1370272 | 0.0616 | 0 |

## Artifacts

- `seed_results`: `/workspace/research/cycle-centered-variance-denominator/artifacts/C60_centered_variance_denominator_20260501T0544Z_mnist_image_smoke/seed_results.csv`
- `eval_curves`: `/workspace/research/cycle-centered-variance-denominator/artifacts/C60_centered_variance_denominator_20260501T0544Z_mnist_image_smoke/eval_curves.csv`
- `aggregate`: `/workspace/research/cycle-centered-variance-denominator/artifacts/C60_centered_variance_denominator_20260501T0544Z_mnist_image_smoke/aggregate.csv`
- `gate`: `/workspace/research/cycle-centered-variance-denominator/artifacts/C60_centered_variance_denominator_20260501T0544Z_mnist_image_smoke/gate.csv`
- `normalized_aggregate`: `/workspace/research/cycle-centered-variance-denominator/artifacts/C60_centered_variance_denominator_20260501T0544Z_mnist_image_smoke/normalized_aggregate.csv`
- `normalized_seed_sidecar`: `/workspace/research/cycle-centered-variance-denominator/artifacts/C60_centered_variance_denominator_20260501T0544Z_mnist_image_smoke/normalized_seed_sidecar.csv`
- `seed_sidecar_all_controls`: `/workspace/research/cycle-centered-variance-denominator/artifacts/C60_centered_variance_denominator_20260501T0544Z_mnist_image_smoke/seed_sidecar_all_controls.csv`
- `denominator_diagnostics_csv`: `/workspace/research/cycle-centered-variance-denominator/artifacts/C60_centered_variance_denominator_20260501T0544Z_mnist_image_smoke/denominator_diagnostics.csv`
- `denominator_diagnostics_json`: `/workspace/research/cycle-centered-variance-denominator/artifacts/C60_centered_variance_denominator_20260501T0544Z_mnist_image_smoke/denominator_diagnostics.json`
- `metrics_json`: `/workspace/research/cycle-centered-variance-denominator/artifacts/C60_centered_variance_denominator_20260501T0544Z_mnist_image_smoke/metrics.json`
- `experiment_log`: `/workspace/research/cycle-centered-variance-denominator/artifacts/C60_centered_variance_denominator_20260501T0544Z_mnist_image_smoke/experiment_log.jsonl`
- `run_report`: `/workspace/research/cycle-centered-variance-denominator/artifacts/C60_centered_variance_denominator_20260501T0544Z_mnist_image_smoke/run_report.md`
- `required_report`: `/workspace/reports/C60_centered_variance_denominator.md`
- `equation_smoke_json`: `/workspace/research/cycle-centered-variance-denominator/artifacts/C60_centered_variance_denominator_20260501T0544Z_mnist_image_smoke/equation_smoke.json`

## Methodology Gate Review

```bash
uv run python /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py --normalized-csv /workspace/research/cycle-centered-variance-denominator/artifacts/C60_centered_variance_denominator_20260501T0544Z_mnist_image_smoke/normalized_aggregate.csv --seed-csv /workspace/research/cycle-centered-variance-denominator/artifacts/C60_centered_variance_denominator_20260501T0544Z_mnist_image_smoke/normalized_seed_sidecar.csv --source C60 --out-dir /workspace/research/cycle-centered-variance-denominator/artifacts/C60_centered_variance_denominator_20260501T0544Z_mnist_image_smoke/methodology_gate
```

C42 adapter status: `draft`; normalized rows: `4`; seed rows: `4`; caught flags: `3` (`persistent/transient memory fields`, `proxy labels`, `same-or-lower-byte dominance`). This supports treating the MNIST cell as a bounded proxy review only, not a promotion-quality optimizer result.

Methodology gate artifacts:

- `methodology_gate_summary`: `/workspace/research/cycle-centered-variance-denominator/artifacts/C60_centered_variance_denominator_20260501T0544Z_mnist_image_smoke/methodology_gate/summary.json`
- `methodology_gate_risk_flags`: `/workspace/research/cycle-centered-variance-denominator/artifacts/C60_centered_variance_denominator_20260501T0544Z_mnist_image_smoke/methodology_gate/risk_flags.csv`

## Limitations

- Digits and cached-image tasks are proxies with tiny models and short budgets; they can only decide whether a cheap follow-up is warranted.
- Tuning is intentionally small. A null or negative result here does not rule out larger data, longer schedules, or different floor parameterizations.
- CPU-only run; no CUDA kernel, mixed precision, or distributed behavior was validated.
- Total wall time for this script invocation: `17.35` seconds.

## Recommendation

Follow the gate decision above. Do not promote to broad benchmarks unless the centered denominator clears the proxy gate without floor/collapse or AdaBelief explanation.
