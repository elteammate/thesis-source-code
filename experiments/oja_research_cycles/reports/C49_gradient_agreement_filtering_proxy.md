# C49 Gradient Agreement Filtering Proxy

## Proxy/source warning

This is a sklearn-digits fast-lane proxy/falsification probe for a possible C-AdamW mechanism. It is not a reproduction and does not establish external optimizer superiority. GAF changes microbatch aggregation before AdamW rather than only changing the optimizer update.

## Run

- Run ID: `C49_gradient_agreement_filtering_proxy_20260501T051642Z`
- Output dir: `/workspace/research/cycle-gradient-agreement-filtering-proxy/artifacts/C49_gradient_agreement_filtering_proxy_20260501T051642Z`
- Methodology output path: `/workspace/research/cycle-gradient-agreement-filtering-proxy/artifacts/C49_gradient_agreement_filtering_proxy_20260501T051642Z/methodology_gate`
- Methodology command capture: `/workspace/research/cycle-gradient-agreement-filtering-proxy/artifacts/C49_gradient_agreement_filtering_proxy_20260501T051642Z/methodology_gate/methodology_gate_command.json`
- Stress choice: 40% training-label noise, chosen because it directly creates conflicting microbatch gradients while preserving the same macro examples per update.
- Macro batch: 64 examples; microbatch count: 8 x 8 examples.
- Compute multiplier: AdamW/C-AdamW use 1 backward per macro update; GAF/random-filter use one backward per microbatch.

## Commands

```bash
uv run python /workspace/research/cycle-gradient-agreement-filtering-proxy/gradient_agreement_filtering_proxy.py run --smoke --device cpu --seeds 0,1,2
uv run python /workspace/research/cycle-gradient-agreement-filtering-proxy/gradient_agreement_filtering_proxy.py run --device cpu --seeds 0,1,2 --conditions clean_iid,label_noise_40pct --example-budget 4096 --batch-size 64 --microbatch-size 8 --eval-every-examples 512 --run-id C49_gradient_agreement_filtering_proxy_20260501T051642Z
uv run python /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py --normalized-csv /workspace/research/cycle-gradient-agreement-filtering-proxy/artifacts/C49_gradient_agreement_filtering_proxy_20260501T051642Z/normalized_methodology.csv --seed-csv /workspace/research/cycle-gradient-agreement-filtering-proxy/artifacts/C49_gradient_agreement_filtering_proxy_20260501T051642Z/seed_pairs.csv --source C49 --out-dir /workspace/research/cycle-gradient-agreement-filtering-proxy/artifacts/C49_gradient_agreement_filtering_proxy_20260501T051642Z/methodology_gate
uv run python /workspace/research/cycle-gradient-agreement-filtering-proxy/gradient_agreement_filtering_proxy.py report --output-dir /workspace/research/cycle-gradient-agreement-filtering-proxy/artifacts/C49_gradient_agreement_filtering_proxy_20260501T051642Z
```

## Metrics

| task | optimizer | early_auc | final_loss | final_acc | keep | random_keep | compute_x | wall_s | persistent | transient | nonfinite |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sklearn_digits__clean_iid | adamw | 1.2154 | 0.3549 | 0.8970 | 1.0000 | nan | 1.00 | 0.03 | 71760 | 143520 | 0 |
| sklearn_digits__clean_iid | cautious_adamw | 0.9157 | 0.2428 | 0.9274 | 0.5643 | nan | 1.00 | 0.03 | 71760 | 224250 | 0 |
| sklearn_digits__clean_iid | gaf_adamw | 1.2423 | 0.3801 | 0.8956 | 0.9629 | nan | 8.00 | 0.09 | 71760 | 466440 | 0 |
| sklearn_digits__clean_iid | random_filter_adamw | 1.2243 | 0.3667 | 0.8963 | 0.9629 | 0.9629 | 8.00 | 0.09 | 71760 | 466440 | 0 |
| sklearn_digits__label_noise_40pct | adamw | 1.6827 | 1.0639 | 0.8289 | 1.0000 | nan | 1.00 | 0.03 | 71760 | 143520 | 0 |
| sklearn_digits__label_noise_40pct | cautious_adamw | 1.4492 | 0.9166 | 0.8867 | 0.5385 | nan | 1.00 | 0.03 | 71760 | 224250 | 0 |
| sklearn_digits__label_noise_40pct | gaf_adamw | 1.7308 | 1.1164 | 0.8067 | 0.9570 | nan | 8.00 | 0.10 | 71760 | 466440 | 0 |
| sklearn_digits__label_noise_40pct | random_filter_adamw | 1.6956 | 1.0872 | 0.8200 | 0.9570 | 0.9570 | 8.00 | 0.09 | 71760 | 466440 | 0 |

## Gate Table

| task | gaf_gain_adamw | gaf_gain_random | pass | clean_reg |
| --- | --- | --- | --- | --- |
| sklearn_digits__clean_iid | -2.22% | -1.47% | False | True |
| sklearn_digits__label_noise_40pct | -2.85% | -2.08% | False | False |

## Seed Signs

Signs are candidate minus AdamW: final loss and early AUC prefer `-`; final accuracy prefers `+`.

| task | optimizer | loss | acc | early_auc |
| --- | --- | --- | --- | --- |
| sklearn_digits__clean_iid | cautious_adamw | --- | +++ | --- |
| sklearn_digits__clean_iid | gaf_adamw | +++ | -+- | +++ |
| sklearn_digits__clean_iid | random_filter_adamw | +++ | -+- | -++ |
| sklearn_digits__label_noise_40pct | cautious_adamw | --- | +++ | --- |
| sklearn_digits__label_noise_40pct | gaf_adamw | +++ | --- | +++ |
| sklearn_digits__label_noise_40pct | random_filter_adamw | +++ | --+ | +++ |

## Methodology Gate

- Methodology decision: `draft`
- Caught flags: `6`

| check | status | severity | evidence |
| --- | --- | --- | --- |
| fair-LR baseline reversal | not_available | medium | No LR-budget reversal sidecar was provided for this artifact. |
| loss+accuracy AND gate | caught | high | sklearn_digits__clean_iid:gaf_adamw loss_ok=false acc_ok=true; sklearn_digits__clean_iid:random_filter_adamw loss_ok=false acc_ok=true |
| final loss+accuracy AND gate | caught | high | sklearn_digits__clean_iid:gaf_adamw loss_gap=0.0709 acc_gap=-0.0015; sklearn_digits__clean_iid:random_filter_adamw loss_gap=0.0331 acc_gap=-0.0007; sklearn_digi |
| same-or-lower-byte dominance | caught | high | sklearn_digits__clean_iid:gaf_adamw by random_filter_adamw; sklearn_digits__clean_iid:random_filter_adamw by cautious_adamw@task=sklearn_digits__clean_iid; skle |
| early-AUC harm | clear | low | No candidate exceeded the early-AUC harm threshold. |
| seed sign consistency | clear | low | Seed-pair signs available for 6 task-method rows; no mixed loss signs. sklearn_digits__clean_iid:cautious_adamw loss --- early ---; sklearn_digits__clean_iid:ga |
| early-AUC seed sign consistency | caught | medium | sklearn_digits__clean_iid:random_filter_adamw early signs -++ |
| stable method identity | clear | low | Method identities: {'exact_cautious_adamw': ['sklearn_digits__clean_iid', 'sklearn_digits__label_noise_40pct']} |
| proxy labels | caught | medium | Proxy/local methods present: ['gaf_adamw', 'random_filter_adamw'] |
| persistent/transient memory fields | caught | high | sklearn_digits__clean_iid:cautious_adamw persistent=71760 transient=224250; sklearn_digits__clean_iid:gaf_adamw persistent=71760 transient=466440; sklearn_digit |

## Recommendation

Stop/archive or narrow revision. GAF did not satisfy the predeclared follow-up criterion. Gate summary: `{"clean_regression": true, "decision": "stop_archive_or_narrow_revision", "stressed_pass": false}`.

## Changed Files

- `/workspace/research/cycle-gradient-agreement-filtering-proxy/gradient_agreement_filtering_proxy.py`
- `/workspace/reports/C49_gradient_agreement_filtering_proxy.md`

## Limitations

- sklearn digits only; MNIST/Fashion was not included to keep the fast-lane probe bounded.
- GAF uses a simple predeclared rule: keep microbatches with positive dot product against the all-microbatch mean gradient; random filter uses the same per-step keep count without agreement.
- Transient bytes are analytic upper estimates for optimizer/microbatch workspace, not profiler peak allocations.
- Three seeds are enough for proxy falsification but not for a broad optimizer-quality claim.
