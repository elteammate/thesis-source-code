# C40 Cautious AdamW Synthesis Package

## Summary

C-AdamW should be packaged as `cautious_adamw_prior_art_control`: a prior-art control for future small cached optimizer probes on tiny MLP/CNN classification tasks. After C39, it should be **required only when AdamW and C-AdamW receive matched LR/WD/schedule tuning budgets**; otherwise it is optional or must be accompanied by a matched wider C-AdamW sidecar. The evidence supports keeping it as a comparator, not treating it as a broad optimizer winner, memory-efficient method, throughput result, or novelty claim.

## Deliverables

- `/workspace/research/cycle-cautious-adamw-synthesis-package/cautious_adamw_prior_art_control_checklist.md`
- `/workspace/research/cycle-cautious-adamw-synthesis-package/normalized_cautious_adamw_control_schema.json`
- `/workspace/research/cycle-cautious-adamw-synthesis-package/normalized_cautious_adamw_control_template.csv`
- `/workspace/reports/C40_cautious_adamw_synthesis_package.md`

## Evidence Ledger

| cycle | status for synthesis | usable conclusion |
|---|---|---|
| C32 pilot | included | C-AdamW passed 3/3 small MLP cells; C-Lion failed; promoted-claim C31 audit had 0 caught flags. |
| C35 confirmation | included | C-AdamW confirmed 2/3 MLP tasks at 8192 examples and 5 seeds; sklearn digits kept early-AUC/accuracy gains but missed final-loss no-harm. |
| C37 boundary audit | included | Source/implementation boundary accepted for C-AdamW; caveats remain: fair-LR/schedule sidecar, C31 seed-row ingestion, transient memory profiling. |
| C38 architecture extension | included | C-AdamW passed tiny CNN Fashion-MNIST and MNIST plus digits continuity, with stable signs and 0 C31 caught flags. |
| C39 fair-LR stress | included | Widened/scheduled AdamW erased the C-AdamW advantage on MNIST and reduced the Fashion-MNIST C-AdamW early-AUC margin below the original 3% gate; downgrade unconditional requirement. |

## Required Method Label

Use exactly:

```text
cautious_adamw_prior_art_control
```

Recommended row fields:

- `optimizer`: `cautious_adamw`
- `method_identity`: `cautious_adamw`
- `method_label`: `cautious_adamw_prior_art_control`
- `is_proxy`: `false`
- `proxy_target`: empty

This label means a prior-art Cautious Optimizers-style AdamW control, not a new optimizer.

## Implementation Contract

C-AdamW must be AdamW plus elementwise current-gradient/update-alignment masking:

1. Maintain the same persistent AdamW state: `m` and `v`.
2. Apply the same decoupled AdamW weight decay as the tuned AdamW baseline.
3. Compute the AdamW adaptive update with the same beta, epsilon, bias correction, LR, WD, schedule, dtype, model initialization, and batch order.
4. For each parameter tensor, compute `mask = (update * grad) > 0`.
5. If `kept > 0`, apply `update = update * mask * (numel / kept)`; otherwise use a zero update for that tensor.
6. Apply `param -= lr * update`.
7. Record `mask_keep_frac_mean`.
8. Allocate no extra persistent tensors versus AdamW.

Do not use the control to claim memory savings. The current evidence accounts for persistent optimizer state; transient and peak workspace profiling remains a caveat.

## Required Comparators

Minimum future-probe comparator set:

- Tuned AdamW.
- `cautious_adamw_prior_art_control`.
- At least one guard from `nesterov`, `lion`, or `cautious_lion`.

Budget rule after C39:

- AdamW and C-AdamW must receive the same LR/WD/schedule budget.
- If AdamW gets a widened LR grid, warmup, cosine schedule, schedule-free sidecar, or any fair-LR/schedule extension, C-AdamW must get a matched budget or be downgraded to optional until matched.
- Do not claim C-AdamW superiority from C32/C35-style compact grids when the comparator has not passed a C39-style fair-LR/schedule sidecar.

Compact default grid:

- AdamW/C-AdamW LR: `0.0003,0.001,0.003,0.01`
- AdamW/C-AdamW WD: `0,0.01`
- Lion/C-Lion LR: `0.0001,0.0003,0.001,0.003`
- Lion/C-Lion WD: `0,0.01`
- Nesterov LR: `0.03,0.1,0.3`

## Promotion Gate

Within the small cached-task scope, C-AdamW can be treated as a required control only if:

- AdamW and C-AdamW have matched LR/WD/schedule budgets, or the report explicitly scopes C-AdamW as an optional sidecar.
- It beats tuned AdamW by at least 3% early-loss AUC on at least 2/3 evaluated cells.
- Promoted cells have no final-loss harm above 1%.
- Promoted cells have no final-accuracy harm below -0.5 percentage points.
- Persistent optimizer-state bytes are equal to AdamW.
- Seed signs are stable, or any exception is explicitly bounded and excluded from the promoted claim.
- The C31 methodology gate on promoted normalized rows has `caught_flag_count=0`.

## Normalized Schema

Use the template and schema in this package:

- `normalized_cautious_adamw_control_schema.json`
- `normalized_cautious_adamw_control_template.csv`

Required fields include task/architecture identity, optimizer identity, C-AdamW method label, LR/WD/schedule, final loss/accuracy, early-loss AUC, AdamW references, persistent/transient state fields, mask keep fraction, computed gaps, gate booleans, and `gate_pass`.

Keep sidecars:

- `seed_results.csv`
- `seed_pairs.csv`
- `aggregate.csv`
- `gate.csv`
- `normalized_all_controls.csv`
- `methodology_gate/summary.json`

## Claim Boundaries

Allowed claim:

- “C-AdamW is a prior-art control for small cached optimizer probes using tiny MLP/CNN classifiers; require it when AdamW/C-AdamW have matched tuning budgets, otherwise treat it as optional or run a matched C-AdamW sidecar.”

Disallowed claims:

- C-AdamW is a broad optimizer winner.
- C-AdamW is a memory-efficient optimizer.
- C-AdamW improves throughput.
- C-AdamW is validated for transformers, large models, long schedules, or non-cached tasks.
- C-Lion is promoted. It failed in C32, C35, and C38 guard roles.

## Downgrade Conditions

Downgrade C-AdamW from required to optional if:

- A matched fair-LR/schedule sidecar shows widened AdamW closes the >=3% early-AUC advantage on promoted cells without final loss/accuracy harm. C39 already demonstrated this on MNIST.
- AdamW receives a wider tuning budget than C-AdamW.
- C31 catches final metric, dominance, early-AUC, proxy-label, or memory-field flags on the promoted claim.
- Persistent state exceeds AdamW.
- Seed signs are mixed on promoted cells without a bounded exception.
- The task/model is outside cached tiny MLP/CNN classification probes.

Stop using it as a required control if:

- A faithful implementation audit finds the mask/scaling semantics are wrong.
- A matched fair-LR/schedule stress erases C-AdamW’s early-AUC advantage on at least 2/3 cells.
- The intended claim depends on memory efficiency and transient/peak profiling shows material overhead.

## Recommendation

Future small cached optimizer probes should include `cautious_adamw_prior_art_control` when the AdamW tuning budget is matched for C-AdamW. If a probe gives AdamW a wider LR/WD/schedule budget, it must either give C-AdamW the same budget or mark C-AdamW optional. Managers should keep its scope narrow and should not use it to change broader optimizer direction without matched fair-LR/schedule evidence.
