# Cautious AdamW Prior-Art Control Checklist

Use label: `cautious_adamw_prior_art_control`.

## When Required

Include this control in small cached optimizer probes that use AdamW-family baselines on:

- sklearn digits, MNIST, Fashion-MNIST, or similarly small cached classification tasks.
- Tiny MLPs or tiny CNNs.
- Early-loss-AUC, final-loss, and final-accuracy claims.

After C39, this control is required only when AdamW and C-AdamW receive matched LR/WD/schedule tuning budgets. If AdamW receives a wider LR grid, warmup/decay/cosine schedule, schedule-free sidecar, or any other fair-LR/schedule expansion, then C-AdamW must receive the same class of expansion or be marked optional.

Do not use this checklist to support large-model, transformer, long-schedule, throughput, or memory-efficiency claims.

## Implementation Semantics

Implement C-AdamW as AdamW plus current-gradient/update-alignment masking:

1. Maintain the same persistent AdamW state as AdamW: first moment `m` and second moment `v`.
2. Apply decoupled weight decay exactly as in the AdamW baseline.
3. Compute the AdamW adaptive update with the same beta, epsilon, bias-correction, LR, weight decay, dtype, model, batch order, and schedule as the matched AdamW row.
4. For each parameter tensor, compute `mask = (update * grad) > 0`.
5. If any coordinates are kept, use `update = update * mask * (numel / kept)`. If none are kept, use zero update for that tensor.
6. Apply `param -= lr * update`.
7. Record `mask_keep_frac_mean`.
8. Allocate no extra persistent tensors versus AdamW.

Do not call this a new optimizer, a memory-saving optimizer, or a full Cautious Optimizers reproduction. It is a prior-art control.

## Required Comparators

Minimum comparator set:

- Tuned AdamW with the same LR/WD/schedule budget as C-AdamW.
- `cautious_adamw_prior_art_control` with the same LR/WD/schedule budget as AdamW.
- At least one guard from `nesterov`, `lion`, or `cautious_lion`.

Recommended default compact grid:

- AdamW and C-AdamW LR: `0.0003,0.001,0.003,0.01`.
- AdamW and C-AdamW WD: `0,0.01`.
- Lion/C-Lion LR: `0.0001,0.0003,0.001,0.003`.
- Lion/C-Lion WD: `0,0.01`.
- Nesterov LR: `0.03,0.1,0.3`.

If AdamW receives a widened LR grid, schedule grid, warmup, cosine, or other fair-LR sidecar, C-AdamW must receive a matched budget or the control must be downgraded to optional until matched. C39 showed that widened/scheduled AdamW can erase C-AdamW's advantage on MNIST.

## Promotion Gate

Promote within the small cached-task scope only if:

- AdamW and C-AdamW have matched LR/WD/schedule budgets, or the report explicitly marks C-AdamW as optional.
- C-AdamW beats tuned AdamW by at least 3% early-loss AUC on at least 2/3 evaluated cells.
- No final-loss harm above 1% on promoted cells.
- No final-accuracy harm below -0.5 percentage points on promoted cells.
- Persistent optimizer-state bytes are identical to AdamW.
- Seed signs are stable on promoted cells, or any exception is explicitly bounded and excluded from the promoted claim.
- C31 methodology gate on the promoted normalized rows has `caught_flag_count=0`.

## Required Normalized Fields

Each promoted row must include:

- `source`
- `task`
- `architecture`
- `optimizer`
- `method_identity`
- `method_label`
- `is_proxy`
- `proxy_target`
- `lr`
- `weight_decay`
- `schedule`
- `final_loss`
- `final_acc`
- `early_loss_auc`
- `ref_optimizer`
- `ref_final_loss`
- `ref_final_acc`
- `ref_early_loss_auc`
- `state_bytes_persistent`
- `state_bytes_transient_upper`
- `mask_keep_frac_mean`
- `loss_gap_vs_ref`
- `acc_gap_vs_ref_pp`
- `early_auc_gap_vs_ref_frac`
- `loss_ok`
- `acc_ok`
- `early_ok`
- `state_ok`
- `gate_pass`

Also keep sidecars for per-seed deltas/signs and full comparator rows.

## Downgrade Or Stop Conditions

Downgrade to optional if:

- A fair-LR or schedule sidecar closes the early-AUC gain on the promoted cells without final loss/accuracy harm.
- AdamW receives a wider tuning budget than C-AdamW.
- C31 catches final metric, dominance, early-AUC, proxy-label, or memory-field flags on the promoted claim.
- Persistent state exceeds AdamW.
- Seed signs are mixed on the promoted cells and the exception is not bounded.
- The task/model is outside cached tiny MLP/CNN classification probes.

Stop using as a required control if:

- A matched fair-LR/schedule stress shows tuned AdamW erases the >=3% early-AUC advantage on at least 2/3 cells without final harm.
- A faithful implementation audit finds the mask/scaling semantics are wrong.
- Transient/peak-memory profiling shows material overhead and the claim depends on memory efficiency.
