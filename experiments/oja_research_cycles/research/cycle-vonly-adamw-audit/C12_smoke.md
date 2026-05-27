# C12 v-only AdamW audit

## Summary
Run ID: `C12_vonly_adamw_audit_smoke_20260501T033300Z`. Recommendation: **promote**. Pass count `3` / `2` tasks.

Smoke-only note: this two-step run is wiring validation, not decision evidence for C12.

## Method
- Tasks: cached `/data/vision/mnist`, cached `/data/vision/fashion_mnist`, then sklearn digits; cached vision tasks were loaded via `datasets.load_from_disk` using `image`/`label`.
- Seeds: `0`; steps `2`; early AUC through step `1`; eval every `1`; batch `32`.
- Optimizers: AdamW, coupled Adam, no-first-moment AdamW, momentum-only AdamW, SGD+momentum, Nesterov, Lion-like sign momentum.
- State accounting: persistent fp32 optimizer tensor buffers only; parameters and scalar step counters are excluded.
- Device: `cpu`; torch threads `2`; wall time `0.99` sec; max RSS `860.3` MB.

## Commands
```bash
uv run --with torch --with scikit-learn --with numpy --with datasets python /workspace/research/cycle-vonly-adamw-audit/vonly_adamw_audit.py --seeds 0 --steps 2 --early-steps 1 --eval-every 1 --batch-size 32 --image-train-size 64 --image-eval-size 32 --digits-train-size 64 --digits-eval-size 32 --run-id C12_vonly_adamw_audit_smoke_20260501T033300Z --output-dir /workspace/research/cycle-vonly-adamw-audit/artifacts --report-path /workspace/research/cycle-vonly-adamw-audit/C12_smoke.md
```

## Artifacts
- summary_json: `/workspace/research/cycle-vonly-adamw-audit/artifacts/C12_vonly_adamw_audit_smoke_20260501T033300Z/C12_vonly_adamw_audit_smoke_20260501T033300Z_summary.json` (3773 bytes)
- best_csv: `/workspace/research/cycle-vonly-adamw-audit/artifacts/C12_vonly_adamw_audit_smoke_20260501T033300Z/C12_vonly_adamw_audit_smoke_20260501T033300Z_best.csv` (5862 bytes)
- config_csv: `/workspace/research/cycle-vonly-adamw-audit/artifacts/C12_vonly_adamw_audit_smoke_20260501T033300Z/C12_vonly_adamw_audit_smoke_20260501T033300Z_config.csv` (12325 bytes)
- seed_csv: `/workspace/research/cycle-vonly-adamw-audit/artifacts/C12_vonly_adamw_audit_smoke_20260501T033300Z/C12_vonly_adamw_audit_smoke_20260501T033300Z_seed.csv` (16370 bytes)
- steps_csv: `/workspace/research/cycle-vonly-adamw-audit/artifacts/C12_vonly_adamw_audit_smoke_20260501T033300Z/C12_vonly_adamw_audit_smoke_20260501T033300Z_steps.csv` (20872 bytes)
- jsonl_log: `/workspace/research/cycle-vonly-adamw-audit/artifacts/C12_vonly_adamw_audit_smoke_20260501T033300Z/C12_vonly_adamw_audit_smoke_20260501T033300Z.jsonl` (29743 bytes)

## Best By Task And Optimizer
| task | optimizer | loss lr | early AUC | final loss | acc lr | best acc | state elems | state bytes | state saving vs AdamW | update norm | cos-to-grad | nonfinite |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fashion_mnist | adam_coupled | 0.0030 | 2.3014 | 2.1649 | 0.0010 | 0.3125 | 236564 | 946256 | 0.0000 | 0.9165 | 0.4293 | 0 |
| fashion_mnist | adamw | 0.0030 | 2.3003 | 2.1500 | 0.0030 | 0.3125 | 236564 | 946256 | 0.0000 | 0.8069 | 0.4985 | 0 |
| fashion_mnist | lion_sign | 0.0030 | 2.3003 | 2.1373 | 0.0010 | 0.2812 | 118282 | 473128 | 0.5000 | 0.9409 | 0.5105 | 0 |
| fashion_mnist | momentum_only_adamw | 0.0300 | 2.3193 | 2.3136 | 0.0300 | 0.1250 | 118282 | 473128 | 0.5000 | 0.0205 | 0.9135 | 0 |
| fashion_mnist | nesterov | 0.3000 | 2.3120 | 2.1916 | 0.1000 | 0.2188 | 118282 | 473128 | 0.5000 | 0.4800 | 0.9609 | 0 |
| fashion_mnist | no_first_moment_adamw | 0.0030 | 2.3003 | 2.1213 | 0.0010 | 0.2188 | 118282 | 473128 | 0.5000 | 0.9246 | 0.5740 | 0 |
| fashion_mnist | sgd_momentum | 0.3000 | 2.3128 | 2.2376 | 0.3000 | 0.1562 | 118282 | 473128 | 0.5000 | 0.2790 | 0.8901 | 0 |
| mnist | adam_coupled | 0.0010 | 2.3053 | 2.2923 | 0.0030 | 0.1875 | 236564 | 946256 | 0.0000 | 0.3231 | 0.3769 | 0 |
| mnist | adamw | 0.0010 | 2.3050 | 2.2911 | 0.0030 | 0.1875 | 236564 | 946256 | 0.0000 | 0.2268 | 0.5593 | 0 |
| mnist | lion_sign | 0.0030 | 2.3037 | 2.2773 | 0.0030 | 0.2500 | 118282 | 473128 | 0.5000 | 0.7730 | 0.5457 | 0 |
| mnist | momentum_only_adamw | 0.0300 | 2.3094 | 2.3090 | 0.0300 | 0.1250 | 118282 | 473128 | 0.5000 | 0.0134 | 0.9189 | 0 |
| mnist | nesterov | 0.1000 | 2.3093 | 2.3074 | 0.1000 | 0.1250 | 118282 | 473128 | 0.5000 | 0.1008 | 0.9522 | 0 |
| mnist | no_first_moment_adamw | 0.0030 | 2.3037 | 2.2781 | 0.0030 | 0.2188 | 118282 | 473128 | 0.5000 | 0.7660 | 0.6009 | 0 |
| mnist | sgd_momentum | 0.1000 | 2.3093 | 2.3077 | 0.3000 | 0.1562 | 118282 | 473128 | 0.5000 | 0.0627 | 0.9137 | 0 |
| sklearn_digits | adam_coupled | 0.0100 | 2.2803 | 2.2437 | 0.0010 | 0.3125 | 33044 | 132176 | 0.0000 | 1.1749 | 0.3246 | 0 |
| sklearn_digits | adamw | 0.0100 | 2.2782 | 2.2309 | 0.0010 | 0.3750 | 33044 | 132176 | 0.0000 | 0.9144 | 0.4534 | 0 |
| sklearn_digits | lion_sign | 0.0030 | 2.2843 | 2.2610 | 0.0030 | 0.3438 | 16522 | 66088 | 0.5000 | 0.3211 | 0.5033 | 0 |
| sklearn_digits | momentum_only_adamw | 0.0300 | 2.2895 | 2.2888 | 0.0300 | 0.1250 | 16522 | 66088 | 0.5000 | 0.0093 | 0.8527 | 0 |
| sklearn_digits | nesterov | 0.3000 | 2.2880 | 2.2772 | 0.0300 | 0.2812 | 16522 | 66088 | 0.5000 | 0.1953 | 0.8979 | 0 |
| sklearn_digits | no_first_moment_adamw | 0.0100 | 2.2782 | 2.2080 | 0.0030 | 0.4062 | 16522 | 66088 | 0.5000 | 0.9796 | 0.5582 | 0 |
| sklearn_digits | sgd_momentum | 0.3000 | 2.2883 | 2.2814 | 0.1000 | 0.3438 | 16522 | 66088 | 0.5000 | 0.1239 | 0.8283 | 0 |

## Gate Assessment
```json
{
  "pass_count": 3,
  "recommendation": "promote",
  "required_pass_count": 2,
  "rule": "promote only if no-first-moment AdamW matches AdamW within 1% final loss or 0.5 pp accuracy, saves >=40% state, and does not lose to simple momentum/sign controls on at least two tasks",
  "task_assessments": [
    {
      "acc_gap_vs_adamw": -0.09375,
      "acc_gap_vs_best_simple_control": -0.0625,
      "adamw_acc_lr": 0.003,
      "adamw_loss_lr": 0.003,
      "adamw_match": true,
      "best_simple_control_acc": 0.28125,
      "best_simple_control_loss": 2.1373391151428223,
      "control_match": true,
      "loss_gap_vs_adamw": -0.013376956221273786,
      "loss_gap_vs_best_simple_control": -0.007516857880675765,
      "pass": true,
      "state_ok": true,
      "state_saving_vs_adamw": 0.5,
      "task": "fashion_mnist",
      "vonly_acc_lr": 0.001,
      "vonly_loss_lr": 0.003
    },
    {
      "acc_gap_vs_adamw": 0.03125,
      "acc_gap_vs_best_simple_control": -0.03125,
      "adamw_acc_lr": 0.003,
      "adamw_loss_lr": 0.001,
      "adamw_match": true,
      "best_simple_control_acc": 0.25,
      "best_simple_control_loss": 2.277285099029541,
      "control_match": true,
      "loss_gap_vs_adamw": -0.005662185702957686,
      "loss_gap_vs_best_simple_control": 0.0003667438402634274,
      "pass": true,
      "state_ok": true,
      "state_saving_vs_adamw": 0.5,
      "task": "mnist",
      "vonly_acc_lr": 0.003,
      "vonly_loss_lr": 0.003
    },
    {
      "acc_gap_vs_adamw": 0.03125,
      "acc_gap_vs_best_simple_control": 0.0625,
      "adamw_acc_lr": 0.001,
      "adamw_loss_lr": 0.01,
      "adamw_match": true,
      "best_simple_control_acc": 0.34375,
      "best_simple_control_loss": 2.261043071746826,
      "control_match": true,
      "loss_gap_vs_adamw": -0.010247965080675379,
      "loss_gap_vs_best_simple_control": -0.023462746145885772,
      "pass": true,
      "state_ok": true,
      "state_saving_vs_adamw": 0.5,
      "task": "sklearn_digits",
      "vonly_acc_lr": 0.003,
      "vonly_loss_lr": 0.01
    }
  ]
}
```

## Config Means
| task | optimizer | lr | n | early AUC | final loss | final acc | wall sec | upd norm | cos grad | nonfinite |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fashion_mnist | adam_coupled | 0.0010 | 1 | 2.3110 | 2.2636 | 0.3125 | 0.0023 | 0.3119 | 0.4573 | 0 |
| fashion_mnist | adam_coupled | 0.0030 | 1 | 2.3014 | 2.1649 | 0.2812 | 0.0024 | 0.9165 | 0.4293 | 0 |
| fashion_mnist | adam_coupled | 0.0100 | 1 | 2.4783 | 2.1854 | 0.2188 | 0.0024 | 2.9525 | 0.3703 | 0 |
| fashion_mnist | adamw | 0.0010 | 1 | 2.3106 | 2.2611 | 0.3125 | 0.0024 | 0.2734 | 0.5353 | 0 |
| fashion_mnist | adamw | 0.0030 | 1 | 2.3003 | 2.1500 | 0.3125 | 0.0024 | 0.8069 | 0.4985 | 0 |
| fashion_mnist | adamw | 0.0100 | 1 | 2.5325 | 2.2358 | 0.2188 | 0.0024 | 2.6430 | 0.4232 | 0 |
| fashion_mnist | lion_sign | 0.0003 | 1 | 2.3168 | 2.2969 | 0.1250 | 0.0022 | 0.0937 | 0.5677 | 0 |
| fashion_mnist | lion_sign | 0.0010 | 1 | 2.3106 | 2.2504 | 0.2812 | 0.0022 | 0.3131 | 0.5520 | 0 |
| fashion_mnist | lion_sign | 0.0030 | 1 | 2.3003 | 2.1373 | 0.2500 | 0.0021 | 0.9409 | 0.5105 | 0 |
| fashion_mnist | momentum_only_adamw | 0.0030 | 1 | 2.3203 | 2.3197 | 0.0625 | 0.0021 | 0.0021 | 0.9175 | 0 |
| fashion_mnist | momentum_only_adamw | 0.0100 | 1 | 2.3200 | 2.3182 | 0.0938 | 0.0021 | 0.0069 | 0.9162 | 0 |
| fashion_mnist | momentum_only_adamw | 0.0300 | 1 | 2.3193 | 2.3136 | 0.1250 | 0.0021 | 0.0205 | 0.9135 | 0 |
| fashion_mnist | nesterov | 0.0300 | 1 | 2.3182 | 2.3027 | 0.1250 | 0.0021 | 0.0459 | 0.9587 | 0 |
| fashion_mnist | nesterov | 0.1000 | 1 | 2.3147 | 2.2671 | 0.2188 | 0.0021 | 0.1514 | 0.9547 | 0 |
| fashion_mnist | nesterov | 0.3000 | 1 | 2.3120 | 2.1916 | 0.1562 | 0.0021 | 0.4800 | 0.9609 | 0 |
| fashion_mnist | no_first_moment_adamw | 0.0010 | 1 | 2.3106 | 2.2448 | 0.2188 | 0.0023 | 0.3103 | 0.5952 | 0 |
| fashion_mnist | no_first_moment_adamw | 0.0030 | 1 | 2.3003 | 2.1213 | 0.1562 | 0.0023 | 0.9246 | 0.5740 | 0 |
| fashion_mnist | no_first_moment_adamw | 0.0100 | 1 | 2.5325 | 2.4314 | 0.2188 | 0.0023 | 3.1421 | 0.4770 | 0 |
| fashion_mnist | sgd_momentum | 0.0300 | 1 | 2.3193 | 2.3096 | 0.1250 | 0.0020 | 0.0287 | 0.9134 | 0 |
| fashion_mnist | sgd_momentum | 0.1000 | 1 | 2.3167 | 2.2888 | 0.1250 | 0.0020 | 0.0941 | 0.9021 | 0 |
| fashion_mnist | sgd_momentum | 0.3000 | 1 | 2.3128 | 2.2376 | 0.1562 | 0.0020 | 0.2790 | 0.8901 | 0 |
| mnist | adam_coupled | 0.0010 | 1 | 2.3053 | 2.2923 | 0.1562 | 0.0032 | 0.3231 | 0.3769 | 0 |
| mnist | adam_coupled | 0.0030 | 1 | 2.3042 | 2.2978 | 0.1875 | 0.0032 | 0.9515 | 0.3640 | 0 |
| mnist | adam_coupled | 0.0100 | 1 | 2.3673 | 2.4584 | 0.1250 | 0.0024 | 3.0343 | 0.3315 | 0 |
| mnist | adamw | 0.0010 | 1 | 2.3050 | 2.2911 | 0.1562 | 0.0141 | 0.2268 | 0.5593 | 0 |
| mnist | adamw | 0.0030 | 1 | 2.3037 | 2.2943 | 0.1875 | 0.0034 | 0.6689 | 0.5370 | 0 |
| mnist | adamw | 0.0100 | 1 | 2.3760 | 2.4205 | 0.1562 | 0.0034 | 2.1955 | 0.4683 | 0 |
| mnist | lion_sign | 0.0003 | 1 | 2.3081 | 2.3024 | 0.0938 | 0.0017 | 0.0771 | 0.5697 | 0 |
| mnist | lion_sign | 0.0010 | 1 | 2.3050 | 2.2884 | 0.1250 | 0.0017 | 0.2572 | 0.5638 | 0 |
| mnist | lion_sign | 0.0030 | 1 | 2.3037 | 2.2773 | 0.2500 | 0.0017 | 0.7730 | 0.5457 | 0 |
| mnist | momentum_only_adamw | 0.0030 | 1 | 2.3094 | 2.3094 | 0.1250 | 0.0016 | 0.0013 | 0.9198 | 0 |
| mnist | momentum_only_adamw | 0.0100 | 1 | 2.3094 | 2.3093 | 0.1250 | 0.0017 | 0.0045 | 0.9197 | 0 |
| mnist | momentum_only_adamw | 0.0300 | 1 | 2.3094 | 2.3090 | 0.1250 | 0.0016 | 0.0134 | 0.9189 | 0 |
| mnist | nesterov | 0.0300 | 1 | 2.3094 | 2.3082 | 0.0938 | 0.0016 | 0.0306 | 0.9552 | 0 |
| mnist | nesterov | 0.1000 | 1 | 2.3093 | 2.3074 | 0.1250 | 0.0016 | 0.1008 | 0.9522 | 0 |
| mnist | nesterov | 0.3000 | 1 | 2.3119 | 2.3297 | 0.1250 | 0.0016 | 0.2970 | 0.9459 | 0 |
| mnist | no_first_moment_adamw | 0.0010 | 1 | 2.3050 | 2.2882 | 0.0938 | 0.0023 | 0.2562 | 0.6013 | 0 |
| mnist | no_first_moment_adamw | 0.0030 | 1 | 2.3037 | 2.2781 | 0.2188 | 0.0019 | 0.7660 | 0.6009 | 0 |
| mnist | no_first_moment_adamw | 0.0100 | 1 | 2.3760 | 2.3135 | 0.1875 | 0.0020 | 2.5193 | 0.5479 | 0 |
| mnist | sgd_momentum | 0.0300 | 1 | 2.3094 | 2.3087 | 0.0938 | 0.0016 | 0.0190 | 0.9189 | 0 |
| mnist | sgd_momentum | 0.1000 | 1 | 2.3093 | 2.3077 | 0.1250 | 0.0016 | 0.0627 | 0.9137 | 0 |
| mnist | sgd_momentum | 0.3000 | 1 | 2.3096 | 2.3141 | 0.1562 | 0.0016 | 0.1851 | 0.9037 | 0 |
| sklearn_digits | adam_coupled | 0.0010 | 1 | 2.2879 | 2.2820 | 0.3125 | 0.0012 | 0.1217 | 0.3643 | 0 |
| sklearn_digits | adam_coupled | 0.0030 | 1 | 2.2850 | 2.2690 | 0.2188 | 0.0012 | 0.3616 | 0.3539 | 0 |
| sklearn_digits | adam_coupled | 0.0100 | 1 | 2.2803 | 2.2437 | 0.0938 | 0.0012 | 1.1749 | 0.3246 | 0 |
| sklearn_digits | adamw | 0.0010 | 1 | 2.2876 | 2.2809 | 0.3750 | 0.0012 | 0.0958 | 0.4996 | 0 |
| sklearn_digits | adamw | 0.0030 | 1 | 2.2843 | 2.2659 | 0.2500 | 0.0012 | 0.2825 | 0.4883 | 0 |
| sklearn_digits | adamw | 0.0100 | 1 | 2.2782 | 2.2309 | 0.1562 | 0.0012 | 0.9144 | 0.4534 | 0 |
| sklearn_digits | lion_sign | 0.0003 | 1 | 2.2891 | 2.2866 | 0.1562 | 0.0011 | 0.0321 | 0.5128 | 0 |
| sklearn_digits | lion_sign | 0.0010 | 1 | 2.2876 | 2.2797 | 0.3125 | 0.0011 | 0.1071 | 0.5116 | 0 |
| sklearn_digits | lion_sign | 0.0030 | 1 | 2.2843 | 2.2610 | 0.3438 | 0.0011 | 0.3211 | 0.5033 | 0 |
| sklearn_digits | momentum_only_adamw | 0.0030 | 1 | 2.2897 | 2.2896 | 0.1250 | 0.0010 | 0.0009 | 0.8527 | 0 |
| sklearn_digits | momentum_only_adamw | 0.0100 | 1 | 2.2897 | 2.2894 | 0.1250 | 0.0010 | 0.0031 | 0.8531 | 0 |
| sklearn_digits | momentum_only_adamw | 0.0300 | 1 | 2.2895 | 2.2888 | 0.1250 | 0.0010 | 0.0093 | 0.8527 | 0 |
| sklearn_digits | nesterov | 0.0300 | 1 | 2.2894 | 2.2876 | 0.2812 | 0.0010 | 0.0204 | 0.9155 | 0 |
| sklearn_digits | nesterov | 0.1000 | 1 | 2.2887 | 2.2837 | 0.2500 | 0.0010 | 0.0670 | 0.9099 | 0 |
| sklearn_digits | nesterov | 0.3000 | 1 | 2.2880 | 2.2772 | 0.0938 | 0.0010 | 0.1953 | 0.8979 | 0 |
| sklearn_digits | no_first_moment_adamw | 0.0010 | 1 | 2.2876 | 2.2800 | 0.3125 | 0.0011 | 0.1033 | 0.5410 | 0 |
| sklearn_digits | no_first_moment_adamw | 0.0030 | 1 | 2.2843 | 2.2618 | 0.4062 | 0.0011 | 0.3033 | 0.5450 | 0 |
| sklearn_digits | no_first_moment_adamw | 0.0100 | 1 | 2.2782 | 2.2080 | 0.3125 | 0.0011 | 0.9796 | 0.5582 | 0 |
| sklearn_digits | sgd_momentum | 0.0300 | 1 | 2.2895 | 2.2884 | 0.1875 | 0.0010 | 0.0128 | 0.8526 | 0 |
| sklearn_digits | sgd_momentum | 0.1000 | 1 | 2.2891 | 2.2859 | 0.3438 | 0.0010 | 0.0421 | 0.8436 | 0 |
| sklearn_digits | sgd_momentum | 0.3000 | 1 | 2.2883 | 2.2814 | 0.0938 | 0.0010 | 0.1239 | 0.8283 | 0 |

## Skipped Or Failed Tasks
- None.

## Recommendation And Limitations
Promote only to a larger confirmation run with more seeds and stronger models; this probe is still a small CPU audit.
- Learning-rate grids are compact and not equally exhaustive across optimizer families.
- Results are few-step small-model evidence, not convergence evidence or large-scale optimizer validation.
- CUDA was not required; GPU memory is reported as zero when CPU is used.
