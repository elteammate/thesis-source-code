# C51 AGC-Style AdamW Proxy Confirmation

## Summary

Decision: **archive_c_adamw_dominated_proxy**. This cached-task probe tests whether AGC-style unitwise clipping deserves any proxy follow-up role after C45.
The C51 gate follows up only if AGC passes at least 2/3 tasks including Fashion-MNIST, or beats exact C-AdamW by >=1.5% early-AUC on at least one task with final no-harm and no same/lower-byte dominance.

Full-run result: AGC passed the raw AdamW gate on MNIST and sklearn_digits, missed Fashion-MNIST, and did not beat exact C-AdamW by >=1.5% early-loss AUC on any task. Exact C-AdamW passed 3/3 tasks and the C42 methodology gate caught C-AdamW dominance over AGC on MNIST and sklearn_digits, so AGC should be archived as a C-AdamW-dominated local proxy rather than admitted as a new optimizer branch.

This decision uses the completed full run `C51_agc_adamw_proxy_confirmation_20260501T010000Z_pilot`, not the smoke runs and not the partial `C51_agc_adamw_proxy_confirmation_20260501T000000Z_pilot` event stream.

## C45 Comparison

C45 found global gradient clipping and RMS update clipping passed 0/3 tasks, while AGC-style AdamW passed the raw gate on 2/3 tasks and exact C-AdamW passed 3/3. C51 reproduces the same qualitative split for AGC under a 5-seed clip-grid confirmation: AGC again passes MNIST and sklearn_digits, again misses Fashion-MNIST, and remains below exact C-AdamW on the promoted comparison.

## Method

- Run ID: `C51_agc_adamw_proxy_confirmation_20260501T010000Z_pilot`
- Command: `uv run python /workspace/research/cycle-agc-adamw-proxy-confirmation/agc_adamw_proxy_confirmation_probe.py --device cuda --output-dir /workspace/research/cycle-agc-adamw-proxy-confirmation/artifacts/C51_agc_adamw_proxy_confirmation_20260501T010000Z_pilot --run-id C51_agc_adamw_proxy_confirmation_20260501T010000Z_pilot`
- Device: `cuda`; torch threads: `2`
- Runtime: 248.77 sec
- Tasks: sklearn_digits, mnist, fashion_mnist; seeds: 0, 1, 2, 3, 4
- Budget: 4096 train examples per config, batch 64, eval every 512 examples.
- Architecture: tiny CNN for cached MNIST and Fashion-MNIST; sklearn digits uses tiny MLP continuity.
- Models use matched initialization and batch order per task/seed.
- Cautious mask: keep coordinates where proposed update direction and current gradient have positive product; scale kept coordinates by `numel / kept`.
- AdamW-family rows all use the same LR/WD/schedule grid: AdamW, exact C-AdamW, AGC-style AdamW, and same-transient randomized unitwise clipping.
- Source/proxy boundary: AGC is labeled as a local proxy for NFNet AGC-style unitwise clipping; the randomized unitwise control is a same-transient proxy control; no AdamWClip package claim is made.

Additional validation commands:

```bash
uv run python -m py_compile /workspace/research/cycle-agc-adamw-proxy-confirmation/agc_adamw_proxy_confirmation_probe.py
uv run python /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py --normalized-csv /workspace/research/cycle-agc-adamw-proxy-confirmation/artifacts/C51_agc_adamw_proxy_confirmation_20260501T010000Z_pilot/normalized_methodology.csv --seed-csv /workspace/research/cycle-agc-adamw-proxy-confirmation/artifacts/C51_agc_adamw_proxy_confirmation_20260501T010000Z_pilot/seed_pairs.csv --source C51 --out-dir /workspace/research/cycle-agc-adamw-proxy-confirmation/artifacts/C51_agc_adamw_proxy_confirmation_20260501T010000Z_pilot/methodology_gate
```

## Tuning Budget

| method family | configs |
|---|---:|
| adamw | 16 |
| adamw_agc | 48 |
| adamw_random_unit_clip | 48 |
| cautious_adamw | 16 |

## Gate Components

| task | arch | family | best early config | loss gap | acc gap pp | early AUC gap | state ok | transient extra | clip/mask metric | task pass |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| fashion_mnist | tiny_cnn | adamw_agc | adamw_agc_lr0.01_wd0_schedcosine_b10.9_b20.999_agc0.005 | 1.71% | 0.859 | -2.75% | yes | 15272 | 0.974 | no |
| mnist | tiny_cnn | adamw_agc | adamw_agc_lr0.01_wd0.01_schedconstant_b10.9_b20.999_agc0.005 | -16.85% | 2.910 | -8.85% | yes | 15272 | 0.961 | yes |
| sklearn_digits | tiny_mlp | adamw_agc | adamw_agc_lr0.01_wd0_schedcosine_b10.9_b20.999_agc0.005 | -12.45% | 0.836 | -7.00% | yes | 66088 | 0.923 | yes |
| fashion_mnist | tiny_cnn | adamw_random_unit_clip | adamw_random_unit_clip_lr0.01_wd0.01_schedcosine_b10.9_b20.999_agc0.02 | 12.59% | -2.734 | 5.83% | yes | 15272 | 0.926 | no |
| mnist | tiny_cnn | adamw_random_unit_clip | adamw_random_unit_clip_lr0.01_wd0_schedconstant_b10.9_b20.999_agc0.02 | 31.08% | -5.449 | 12.03% | yes | 15272 | 0.899 | no |
| sklearn_digits | tiny_mlp | adamw_random_unit_clip | adamw_random_unit_clip_lr0.01_wd0.01_schedconstant_b10.9_b20.999_agc0.02 | 5.84% | -0.613 | 5.71% | yes | 66088 | 0.872 | no |
| fashion_mnist | tiny_cnn | cautious_adamw | cautious_adamw_lr0.01_wd0_schedconstant_b10.9_b20.999 | -4.75% | 1.504 | -9.23% | yes | 15272 | 0.621 | yes |
| mnist | tiny_cnn | cautious_adamw | cautious_adamw_lr0.01_wd0_schedconstant_b10.9_b20.999 | -26.77% | 4.922 | -16.96% | yes | 15272 | 0.615 | yes |
| sklearn_digits | tiny_mlp | cautious_adamw | cautious_adamw_lr0.01_wd0_schedconstant_b10.9_b20.999 | -22.14% | 1.393 | -22.32% | yes | 66088 | 0.528 | yes |

Pass counts: `{"adamw_agc": 2, "adamw_random_unit_clip": 0, "cautious_adamw": 3}`. Early-AUC win counts: `{"adamw_agc": 2, "adamw_random_unit_clip": 0, "cautious_adamw": 3}`. No-extra-state counts: `{"adamw_agc": 3, "adamw_random_unit_clip": 3, "cautious_adamw": 3}`.

## Methodology Gate

The C42 methodology gate was run on the full normalized C51 promoted-claim CSV with the seed sidecar:

- Decision: `draft`
- Counts: 4 caught, 4 clear, 1 not_available
- Caught flags: same-or-lower-byte dominance, seed sign consistency, stable method identity, proxy labels
- Clear checks: loss+accuracy AND gate, early-AUC harm, early-AUC seed sign consistency, persistent/transient memory fields
- Not available: fair-LR baseline reversal sidecar
- Output path: `/workspace/research/cycle-agc-adamw-proxy-confirmation/artifacts/C51_agc_adamw_proxy_confirmation_20260501T010000Z_pilot/methodology_gate/summary.json`

Decision-relevant caught evidence: same/lower-byte dominance reports `mnist:adamw_agc by cautious_adamw` and `sklearn_digits:adamw_agc by cautious_adamw`; stable method identity reports exact C-AdamW passing Fashion-MNIST, MNIST, and sklearn_digits while AGC passes only MNIST and sklearn_digits; proxy labels correctly mark `adamw_agc` as a proxy/local method.

## Best Config Metrics

| task | arch | family | optimizer | config | early loss AUC | final loss | final acc | persistent state | transient upper | clip/mask metric | nonfinite | wall sec |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fashion_mnist | tiny_cnn | adamw | adamw | adamw_lr0.01_wd0_schedcosine_b10.9_b20.999 | 1.141446 | 0.847847 | 0.7020 | 30544 | 45816 | nan | 0 | 0.15 |
| fashion_mnist | tiny_cnn | adamw_agc | adamw_agc | adamw_agc_lr0.01_wd0_schedcosine_b10.9_b20.999_agc0.005 | 1.110001 | 0.805559 | 0.7150 | 30544 | 61088 | 0.974 | 0 | 0.18 |
| fashion_mnist | tiny_cnn | adamw_random_unit_clip | adamw_random_unit_clip | adamw_random_unit_clip_lr0.01_wd0.01_schedcosine_b10.9_b20.999_agc0.02 | 1.208040 | 0.891795 | 0.6791 | 30544 | 61088 | 0.926 | 0 | 0.11 |
| fashion_mnist | tiny_cnn | cautious_adamw | cautious_adamw | cautious_adamw_lr0.01_wd0_schedconstant_b10.9_b20.999 | 1.036138 | 0.754416 | 0.7215 | 30544 | 61088 | 0.621 | 0 | 0.20 |
| mnist | tiny_cnn | adamw | adamw | adamw_lr0.01_wd0_schedconstant_b10.9_b20.999 | 1.102726 | 0.483652 | 0.8492 | 30544 | 45816 | nan | 0 | 0.07 |
| mnist | tiny_cnn | adamw_agc | adamw_agc | adamw_agc_lr0.01_wd0.01_schedconstant_b10.9_b20.999_agc0.005 | 1.005172 | 0.402166 | 0.8783 | 30544 | 61088 | 0.961 | 0 | 0.10 |
| mnist | tiny_cnn | adamw_random_unit_clip | adamw_random_unit_clip | adamw_random_unit_clip_lr0.01_wd0_schedconstant_b10.9_b20.999_agc0.02 | 1.235359 | 0.633979 | 0.7947 | 30544 | 61088 | 0.899 | 0 | 0.11 |
| mnist | tiny_cnn | cautious_adamw | cautious_adamw | cautious_adamw_lr0.01_wd0_schedconstant_b10.9_b20.999 | 0.915703 | 0.354195 | 0.8984 | 30544 | 61088 | 0.615 | 0 | 0.09 |
| sklearn_digits | tiny_mlp | adamw | adamw | adamw_lr0.01_wd0_schedconstant_b10.9_b20.999 | 0.593177 | 0.223499 | 0.9298 | 132176 | 198264 | nan | 0 | 0.05 |
| sklearn_digits | tiny_mlp | adamw_agc | adamw_agc | adamw_agc_lr0.01_wd0_schedcosine_b10.9_b20.999_agc0.005 | 0.551679 | 0.195678 | 0.9421 | 132176 | 264352 | 0.923 | 0 | 0.08 |
| sklearn_digits | tiny_mlp | adamw_random_unit_clip | adamw_random_unit_clip | adamw_random_unit_clip_lr0.01_wd0.01_schedconstant_b10.9_b20.999_agc0.02 | 0.627058 | 0.236546 | 0.9276 | 132176 | 264352 | 0.872 | 0 | 0.10 |
| sklearn_digits | tiny_mlp | cautious_adamw | cautious_adamw | cautious_adamw_lr0.01_wd0_schedconstant_b10.9_b20.999 | 0.460778 | 0.174016 | 0.9476 | 132176 | 264352 | 0.528 | 0 | 0.07 |

## Paired Seed Signs Vs Tuned AdamW

Signs use `-` as better for final loss and early AUC, `+` as better for accuracy.

| task | arch | family | loss signs | acc signs | early AUC signs |
|---|---|---|---:|---:|---:|
| fashion_mnist | tiny_cnn | adamw_agc | ----- | -++++ | --+-- |
| fashion_mnist | tiny_cnn | adamw_random_unit_clip | +++++ | ---+- | +++++ |
| fashion_mnist | tiny_cnn | cautious_adamw | ----- | +-+++ | ----- |
| mnist | tiny_cnn | adamw_agc | ----- | +++++ | ----- |
| mnist | tiny_cnn | adamw_random_unit_clip | ++-++ | --+-- | +++++ |
| mnist | tiny_cnn | cautious_adamw | ----- | +++++ | ----- |
| sklearn_digits | tiny_mlp | adamw_agc | +-++- | +++-+ | ----- |
| sklearn_digits | tiny_mlp | adamw_random_unit_clip | +--++ | -++-- | +++++ |
| sklearn_digits | tiny_mlp | cautious_adamw | ----- | +++++ | ----- |

## Smoke And Partial Run Notes

- `C51_smoke_compile`: one-seed CUDA smoke on sklearn_digits completed and produced the expected CSV/JSON artifacts. It is retained as a smoke artifact only.
- `C51_smoke_cuda_warn`: post-patch CUDA smoke completed after switching deterministic CUDA handling to `torch.use_deterministic_algorithms(True, warn_only=True)`.
- `C51_agc_adamw_proxy_confirmation_20260501T000000Z_pilot`: partial CUDA full-run attempt produced 641 event rows, covering sklearn_digits only, then stopped before summary/gate/report because CUDA `adaptive_avg_pool2d_backward` lacks a hard deterministic implementation. It is not used for the final decision.
- `C51_agc_adamw_proxy_confirmation_20260501T010000Z_pilot`: completed all three tasks directly, so no stitched sklearn/image synthesis was needed.

## Artifacts

- `seed_results`: `/workspace/research/cycle-agc-adamw-proxy-confirmation/artifacts/C51_agc_adamw_proxy_confirmation_20260501T010000Z_pilot/seed_results.csv`
- `eval_curves`: `/workspace/research/cycle-agc-adamw-proxy-confirmation/artifacts/C51_agc_adamw_proxy_confirmation_20260501T010000Z_pilot/eval_curves.csv`
- `aggregate`: `/workspace/research/cycle-agc-adamw-proxy-confirmation/artifacts/C51_agc_adamw_proxy_confirmation_20260501T010000Z_pilot/aggregate.csv`
- `gate`: `/workspace/research/cycle-agc-adamw-proxy-confirmation/artifacts/C51_agc_adamw_proxy_confirmation_20260501T010000Z_pilot/gate.csv`
- `seed_pairs`: `/workspace/research/cycle-agc-adamw-proxy-confirmation/artifacts/C51_agc_adamw_proxy_confirmation_20260501T010000Z_pilot/seed_pairs.csv`
- `normalized_methodology`: `/workspace/research/cycle-agc-adamw-proxy-confirmation/artifacts/C51_agc_adamw_proxy_confirmation_20260501T010000Z_pilot/normalized_methodology.csv`
- `normalized_all_controls`: `/workspace/research/cycle-agc-adamw-proxy-confirmation/artifacts/C51_agc_adamw_proxy_confirmation_20260501T010000Z_pilot/normalized_all_controls.csv`
- `summary`: `/workspace/research/cycle-agc-adamw-proxy-confirmation/artifacts/C51_agc_adamw_proxy_confirmation_20260501T010000Z_pilot/summary.json`
- `events`: `/workspace/research/cycle-agc-adamw-proxy-confirmation/artifacts/C51_agc_adamw_proxy_confirmation_20260501T010000Z_pilot/events.jsonl`
- `methodology_gate`: `/workspace/research/cycle-agc-adamw-proxy-confirmation/artifacts/C51_agc_adamw_proxy_confirmation_20260501T010000Z_pilot/methodology_gate/summary.json`
- `report`: `/workspace/reports/C51_agc_adamw_proxy_confirmation.md`

## Changed Files

- `/workspace/research/cycle-agc-adamw-proxy-confirmation/agc_adamw_proxy_confirmation_probe.py`
- `/workspace/reports/C51_agc_adamw_proxy_confirmation.md`
- Generated artifacts under `/workspace/research/cycle-agc-adamw-proxy-confirmation/artifacts/`

## Limitations

- This is a small cached-task proxy confirmation, not a reproduction of NFNet or AdamWClip.
- AGC-style unitwise clipping is marked as a proxy/local control.
- AdamW-family rows share a compact LR/WD/schedule grid; broader schedule stress can still change rankings.
- Transient memory is an upper-bound accounting field, not a fused-kernel peak-memory profile.
- Single-process deterministic runs do not establish large-model throughput or distributed behavior.

## Recommendation

Stop the AGC-style AdamW proxy branch as currently scoped. It is useful as a falsification/control result for C-AdamW, but it does not close the Fashion-MNIST miss and does not beat exact C-AdamW on any task by the C51 margin. Future small cached optimizer probes should keep exact C-AdamW as the required prior-art control; AGC can remain an optional local proxy/control only when unitwise clipping is specifically under test.
