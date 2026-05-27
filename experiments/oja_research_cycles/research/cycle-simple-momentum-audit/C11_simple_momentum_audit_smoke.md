# C11 Simple Momentum/Normalization Audit

## Summary
Run ID: `C11_simple_momentum_audit_smoke`. The compact CPU audit ran `18` optimizer/config/seed trajectories on sklearn digits; Fashion-MNIST was skipped unless already local. Gate recommendation: `stop`. The decision is based on whether simple baselines beat AdamW by >=3% early-loss AUC or +0.02 final accuracy on at least two settings/seeds without brittle tuning.

## Method
- Dataset: sklearn digits, stratified split per seed, train cap `1400`, eval cap `360`.
- Seeds: `0`; steps `2`; early AUC through step `2`; batch `128`; eval every `1` steps.
- Optimizers: AdamW, SGD+momentum, Nesterov, normalized momentum, fixed-norm full-gradient, sign momentum.
- Device: `cpu`; torch threads `2`; wall time `0.53` sec; max RSS `774.8` MB.
- Geometry: `update_norm` and `update_cos_to_grad` use the actual global parameter delta `before - after`; matrix geometry is the same restricted to 2D weights.

Commands:
```bash
uv run --with torch --with scikit-learn --with numpy python -m py_compile /workspace/research/cycle-simple-momentum-audit/simple_momentum_audit.py
uv run --with torch --with scikit-learn --with numpy python /workspace/research/cycle-simple-momentum-audit/simple_momentum_audit.py --run-id C11_simple_momentum_audit_smoke
```

Artifacts:
- Results JSON: `/workspace/research/cycle-simple-momentum-audit/artifacts/smoke/C11_simple_momentum_audit_smoke_results.json`
- Summary CSV: `/workspace/research/cycle-simple-momentum-audit/artifacts/smoke/C11_simple_momentum_audit_smoke_summary.csv`
- Step CSV: `/workspace/research/cycle-simple-momentum-audit/artifacts/smoke/C11_simple_momentum_audit_smoke_steps.csv`
- JSONL log: `/workspace/research/cycle-simple-momentum-audit/artifacts/smoke/C11_simple_momentum_audit_smoke.jsonl`
- Report: `/workspace/research/cycle-simple-momentum-audit/C11_simple_momentum_audit_smoke.md`

## Prior C7/C9 Context
- C7 fixed-baseline best simple policy was always-momentum: eval-loss AUC 1.7516, final loss/acc 0.9548/0.7624 over seeds 0-9 on sklearn digits.
- C9 best AdamW on sklearn digits had early-loss AUC 0.7012 and final acc 0.9545; normalized momentum best AUC was 0.8965; Muon-like SVD stopped.

## Best Per Optimizer
| task | optimizer | best_auc_lr_or_norm | early_loss_auc | best_acc_lr_or_norm | final_acc | update_norm | cos_to_grad | wall_sec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sklearn_digits | adamw | 0.0100 | 2.2335 | 0.0100 | 0.4624 | 1.0007 | 0.5295 | 0.0019 |
| sklearn_digits | normalized_momentum | 0.3000 | 2.2712 | 0.1000 | 0.2006 | 0.3000 | 0.9305 | 0.0015 |
| sklearn_digits | fixed_norm_full_gradient | 0.3000 | 2.2725 | 0.3000 | 0.3621 | 0.3000 | 1.0000 | 0.0028 |
| sklearn_digits | sign_momentum | 0.0030 | 2.2775 | 0.0030 | 0.2786 | 0.3447 | 0.5123 | 0.0051 |
| sklearn_digits | nesterov | 0.3000 | 2.2887 | 0.3000 | 0.2284 | 0.1120 | 0.9805 | 0.0018 |
| sklearn_digits | sgd_momentum | 0.3000 | 2.2929 | 0.3000 | 0.2535 | 0.0684 | 0.9467 | 0.0019 |

## Grid Means
| task | optimizer | lr_or_norm | n | early_loss_auc | final_loss | final_acc | upd_norm | cos_grad | wall_sec | nonfinite |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sklearn_digits | adamw | 0.0010 | 1 | 2.2919 | 2.2848 | 0.1894 | 0.1046 | 0.5411 | 0.0132 | 0 |
| sklearn_digits | adamw | 0.0030 | 1 | 2.2780 | 2.2570 | 0.2758 | 0.3105 | 0.5378 | 0.0019 | 0 |
| sklearn_digits | adamw | 0.0100 | 1 | 2.2335 | 2.1576 | 0.4624 | 1.0007 | 0.5295 | 0.0019 | 0 |
| sklearn_digits | fixed_norm_full_gradient | 0.0500 | 1 | 2.2941 | 2.2893 | 0.2284 | 0.0500 | 1.0000 | 0.0015 | 0 |
| sklearn_digits | fixed_norm_full_gradient | 0.1600 | 1 | 2.2839 | 2.2693 | 0.2423 | 0.1600 | 1.0000 | 0.0020 | 0 |
| sklearn_digits | fixed_norm_full_gradient | 0.3000 | 1 | 2.2725 | 2.2458 | 0.3621 | 0.3000 | 1.0000 | 0.0028 | 0 |
| sklearn_digits | nesterov | 0.0300 | 1 | 2.2980 | 2.2967 | 0.1086 | 0.0113 | 0.9824 | 0.0016 | 0 |
| sklearn_digits | nesterov | 0.1000 | 1 | 2.2955 | 2.2911 | 0.1950 | 0.0376 | 0.9820 | 0.0016 | 0 |
| sklearn_digits | nesterov | 0.3000 | 1 | 2.2887 | 2.2764 | 0.2284 | 0.1120 | 0.9805 | 0.0018 | 0 |
| sklearn_digits | normalized_momentum | 0.0300 | 1 | 2.2960 | 2.2926 | 0.1588 | 0.0300 | 0.9488 | 0.0016 | 0 |
| sklearn_digits | normalized_momentum | 0.1000 | 1 | 2.2889 | 2.2784 | 0.2006 | 0.1000 | 0.9431 | 0.0015 | 0 |
| sklearn_digits | normalized_momentum | 0.3000 | 1 | 2.2712 | 2.2403 | 0.1755 | 0.3000 | 0.9305 | 0.0015 | 0 |
| sklearn_digits | sgd_momentum | 0.0300 | 1 | 2.2985 | 2.2976 | 0.1058 | 0.0069 | 0.9502 | 0.0016 | 0 |
| sklearn_digits | sgd_momentum | 0.1000 | 1 | 2.2970 | 2.2941 | 0.1393 | 0.0230 | 0.9495 | 0.0016 | 0 |
| sklearn_digits | sgd_momentum | 0.3000 | 1 | 2.2929 | 2.2845 | 0.2535 | 0.0684 | 0.9467 | 0.0019 | 0 |
| sklearn_digits | sign_momentum | 0.0003 | 1 | 2.2969 | 2.2946 | 0.1086 | 0.0344 | 0.5192 | 0.0039 | 0 |
| sklearn_digits | sign_momentum | 0.0010 | 1 | 2.2917 | 2.2841 | 0.1978 | 0.1148 | 0.5179 | 0.0051 | 0 |
| sklearn_digits | sign_momentum | 0.0030 | 1 | 2.2775 | 2.2548 | 0.2786 | 0.3447 | 0.5123 | 0.0051 | 0 |

## Per Seed Metrics
| task | optimizer | lr_or_norm | seed | early_loss_auc | final_loss | final_acc | upd_norm | cos_grad | wall_sec | nonfinite |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sklearn_digits | adamw | 0.0010 | 0 | 2.2919 | 2.2848 | 0.1894 | 0.1046 | 0.5411 | 0.0132 | False |
| sklearn_digits | adamw | 0.0030 | 0 | 2.2780 | 2.2570 | 0.2758 | 0.3105 | 0.5378 | 0.0019 | False |
| sklearn_digits | adamw | 0.0100 | 0 | 2.2335 | 2.1576 | 0.4624 | 1.0007 | 0.5295 | 0.0019 | False |
| sklearn_digits | fixed_norm_full_gradient | 0.0500 | 0 | 2.2941 | 2.2893 | 0.2284 | 0.0500 | 1.0000 | 0.0015 | False |
| sklearn_digits | fixed_norm_full_gradient | 0.1600 | 0 | 2.2839 | 2.2693 | 0.2423 | 0.1600 | 1.0000 | 0.0020 | False |
| sklearn_digits | fixed_norm_full_gradient | 0.3000 | 0 | 2.2725 | 2.2458 | 0.3621 | 0.3000 | 1.0000 | 0.0028 | False |
| sklearn_digits | nesterov | 0.0300 | 0 | 2.2980 | 2.2967 | 0.1086 | 0.0113 | 0.9824 | 0.0016 | False |
| sklearn_digits | nesterov | 0.1000 | 0 | 2.2955 | 2.2911 | 0.1950 | 0.0376 | 0.9820 | 0.0016 | False |
| sklearn_digits | nesterov | 0.3000 | 0 | 2.2887 | 2.2764 | 0.2284 | 0.1120 | 0.9805 | 0.0018 | False |
| sklearn_digits | normalized_momentum | 0.0300 | 0 | 2.2960 | 2.2926 | 0.1588 | 0.0300 | 0.9488 | 0.0016 | False |
| sklearn_digits | normalized_momentum | 0.1000 | 0 | 2.2889 | 2.2784 | 0.2006 | 0.1000 | 0.9431 | 0.0015 | False |
| sklearn_digits | normalized_momentum | 0.3000 | 0 | 2.2712 | 2.2403 | 0.1755 | 0.3000 | 0.9305 | 0.0015 | False |
| sklearn_digits | sgd_momentum | 0.0300 | 0 | 2.2985 | 2.2976 | 0.1058 | 0.0069 | 0.9502 | 0.0016 | False |
| sklearn_digits | sgd_momentum | 0.1000 | 0 | 2.2970 | 2.2941 | 0.1393 | 0.0230 | 0.9495 | 0.0016 | False |
| sklearn_digits | sgd_momentum | 0.3000 | 0 | 2.2929 | 2.2845 | 0.2535 | 0.0684 | 0.9467 | 0.0019 | False |
| sklearn_digits | sign_momentum | 0.0003 | 0 | 2.2969 | 2.2946 | 0.1086 | 0.0344 | 0.5192 | 0.0039 | False |
| sklearn_digits | sign_momentum | 0.0010 | 0 | 2.2917 | 2.2841 | 0.1978 | 0.1148 | 0.5179 | 0.0051 | False |
| sklearn_digits | sign_momentum | 0.0030 | 0 | 2.2775 | 2.2548 | 0.2786 | 0.3447 | 0.5123 | 0.0051 | False |

## Gate Assessment
```json
{
  "reason": "requires >=2 settings/tasks/seeds; single-task pass is revise, no pass is stop",
  "recommendation": "stop",
  "task_assessments": [
    {
      "acc_seed_hits_ge_0p02": 0,
      "auc_gain_vs_adamw": -0.016836234330280003,
      "auc_seed_hits_ge_3pct": 0,
      "best_simple_acc_lr_or_norm": 0.3,
      "best_simple_acc_optimizer": "fixed_norm_full_gradient",
      "best_simple_auc_lr_or_norm": 0.3,
      "best_simple_auc_optimizer": "normalized_momentum",
      "final_acc_gain_vs_adamw": -0.10027855634689331,
      "recommendation": "stop",
      "seed_count": 1,
      "task": "sklearn_digits"
    }
  ]
}
```

## Negative And Null Findings
- Fashion-MNIST subset was not run because no local no-download copy was found or torchvision was unavailable.
- This audit did not rerun C7/C9; it uses report-level cross-reference for their comparable digits numbers.

## Limitations
- This is a small CPU audit, not a large convergence benchmark.
- The grid is intentionally compact; a positive single-task result should be promoted only to a larger baseline check, not treated as final.
- Geometry metrics are trajectory-local; they compare update character but do not force all optimizers to share identical parameter states after step 1.

## Skipped Optional Tasks

## Recommended Next Step
Stop as a baseline audit unless a manager wants a larger two-task confirmation with a local Fashion-MNIST or cached torchvision setup. If promoted later, rerun AdamW, SGD/Nesterov, normalized momentum, and fixed-norm full-gradient on a second cached task with predeclared small grids.
