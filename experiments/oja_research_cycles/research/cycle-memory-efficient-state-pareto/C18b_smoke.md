# C18b Stricter Memory-Efficient State Pareto Confirmation

## Summary
Run ID: `C18b_smoke_20260501T000000Z`. Recommendation: **task_conditional_frontier_note**. Best same-method pass count `1` / `2` tasks; task pass count `1` / `3`.

## Method
- Tasks: cached sklearn digits, `/data/vision/mnist`, `/data/vision/fashion_mnist`.
- MNIST/Fashion-MNIST were loaded with `datasets.load_from_disk` and `image`/`label` columns.
- Seeds: `0`; steps `2`; early loss AUC through step `1`; eval every `1`; batch `32`.
- Candidate set: `adamw`, `vonly_adamw`, `adafactor_factored_v_proxy`, `quantized_v_proxy`, `nesterov`, `sgd_momentum`, `lion_sign_proxy`.
- Compact LR grids: adaptive/proxy `0.001,0.003,0.01`; SGD/Nesterov `0.03,0.1,0.3`; Lion-like `0.0003,0.001,0.003`; weight decay fixed at `0.01`.
- Proxies are labeled: `adafactor_factored_v_proxy`, `quantized_v_proxy`, and `lion_sign_proxy` are local proxies, not faithful library reproductions.
- Tightened gate: final loss must be within 1% and final accuracy within 0.5 percentage point of tuned AdamW, persistent state saving must be at least 50%, and the method/config must not be dominated by a same-or-lower-persistent-byte method on both loss and accuracy.
- State accounting excludes parameters and scalar step counters. Persistent state bytes and transient workspace upper bounds are reported separately.
- Device: `cpu`; torch threads `2`; elapsed `1.13` sec; max RSS `862.8` MB; max CUDA `0.0000` GB.

## Commands
```bash
uv run --with torch --with scikit-learn --with numpy --with datasets python /workspace/research/cycle-memory-efficient-state-pareto/memory_efficient_state_pareto.py --seeds 0 --steps 2 --early-steps 1 --eval-every 1 --batch-size 32 --image-train-size 64 --image-eval-size 32 --digits-train-size 64 --digits-eval-size 32 --run-id C18b_smoke_20260501T000000Z --report-path /workspace/research/cycle-memory-efficient-state-pareto/C18b_smoke.md
```

## Artifacts
- summary_json: `/workspace/research/cycle-memory-efficient-state-pareto/artifacts/C18b_smoke_20260501T000000Z/C18b_smoke_20260501T000000Z_summary.json` (47651 bytes)
- best_csv: `/workspace/research/cycle-memory-efficient-state-pareto/artifacts/C18b_smoke_20260501T000000Z/C18b_smoke_20260501T000000Z_best.csv` (5373 bytes)
- config_csv: `/workspace/research/cycle-memory-efficient-state-pareto/artifacts/C18b_smoke_20260501T000000Z/C18b_smoke_20260501T000000Z_config.csv` (11139 bytes)
- gate_csv: `/workspace/research/cycle-memory-efficient-state-pareto/artifacts/C18b_smoke_20260501T000000Z/C18b_smoke_20260501T000000Z_gate.csv` (12055 bytes)
- frontier_csv: `/workspace/research/cycle-memory-efficient-state-pareto/artifacts/C18b_smoke_20260501T000000Z/C18b_smoke_20260501T000000Z_frontier.csv` (1956 bytes)
- seed_csv: `/workspace/research/cycle-memory-efficient-state-pareto/artifacts/C18b_smoke_20260501T000000Z/C18b_smoke_20260501T000000Z_seed.csv` (16337 bytes)
- steps_csv: `/workspace/research/cycle-memory-efficient-state-pareto/artifacts/C18b_smoke_20260501T000000Z/C18b_smoke_20260501T000000Z_steps.csv` (20982 bytes)
- jsonl_log: `/workspace/research/cycle-memory-efficient-state-pareto/artifacts/C18b_smoke_20260501T000000Z/C18b_smoke_20260501T000000Z.jsonl` (31188 bytes)

## Best By Task And Optimizer
| task | optimizer | loss lr | early AUC | final loss | final acc | acc lr | best acc | persistent bytes | transient upper | saving vs AdamW | wall sec | nonfinite |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fashion_mnist | adafactor_factored_v_proxy | 0.0030 | 2.2942 | 2.1161 | 0.2188 | 0.0010 | 0.2500 | 6288 | 946256 | 0.9934 | 0.0026 | 0 |
| fashion_mnist | adamw | 0.0030 | 2.3003 | 2.1500 | 0.3125 | 0.0030 | 0.3125 | 946256 | 946256 | 0.0000 | 0.0024 | 0 |
| fashion_mnist | lion_sign_proxy | 0.0030 | 2.3003 | 2.1373 | 0.2500 | 0.0010 | 0.2812 | 473128 | 473128 | 0.5000 | 0.0021 | 0 |
| fashion_mnist | nesterov | 0.3000 | 2.3121 | 2.1914 | 0.1562 | 0.1000 | 0.2188 | 473128 | 473128 | 0.5000 | 0.0020 | 0 |
| fashion_mnist | quantized_v_proxy | 0.0030 | 2.3003 | 2.1202 | 0.1562 | 0.0010 | 0.2188 | 118770 | 946256 | 0.8745 | 0.0057 | 0 |
| fashion_mnist | sgd_momentum | 0.3000 | 2.3128 | 2.2375 | 0.1562 | 0.3000 | 0.1562 | 473128 | 473128 | 0.5000 | 0.0020 | 0 |
| fashion_mnist | vonly_adamw | 0.0030 | 2.3003 | 2.1213 | 0.1562 | 0.0010 | 0.2188 | 473128 | 473128 | 0.5000 | 0.0022 | 0 |
| mnist | adafactor_factored_v_proxy | 0.0030 | 2.3000 | 2.2440 | 0.3125 | 0.0030 | 0.3125 | 6288 | 946256 | 0.9934 | 0.0027 | 0 |
| mnist | adamw | 0.0010 | 2.3050 | 2.2911 | 0.1562 | 0.0030 | 0.1875 | 946256 | 946256 | 0.0000 | 0.0139 | 0 |
| mnist | lion_sign_proxy | 0.0030 | 2.3037 | 2.2773 | 0.2500 | 0.0030 | 0.2500 | 473128 | 473128 | 0.5000 | 0.0017 | 0 |
| mnist | nesterov | 0.1000 | 2.3094 | 2.3074 | 0.1250 | 0.1000 | 0.1250 | 473128 | 473128 | 0.5000 | 0.0016 | 0 |
| mnist | quantized_v_proxy | 0.0030 | 2.3037 | 2.2781 | 0.2188 | 0.0030 | 0.2188 | 118770 | 946256 | 0.8745 | 0.0055 | 0 |
| mnist | sgd_momentum | 0.1000 | 2.3093 | 2.3077 | 0.1250 | 0.3000 | 0.1562 | 473128 | 473128 | 0.5000 | 0.0016 | 0 |
| mnist | vonly_adamw | 0.0030 | 2.3037 | 2.2781 | 0.2188 | 0.0030 | 0.2188 | 473128 | 473128 | 0.5000 | 0.0019 | 0 |
| sklearn_digits | adafactor_factored_v_proxy | 0.0100 | 2.2738 | 2.1730 | 0.3438 | 0.0030 | 0.3750 | 2640 | 132176 | 0.9800 | 0.0013 | 0 |
| sklearn_digits | adamw | 0.0100 | 2.2782 | 2.2309 | 0.1562 | 0.0010 | 0.3750 | 132176 | 132176 | 0.0000 | 0.0012 | 0 |
| sklearn_digits | lion_sign_proxy | 0.0030 | 2.2843 | 2.2610 | 0.3438 | 0.0030 | 0.3438 | 66088 | 66088 | 0.5000 | 0.0010 | 0 |
| sklearn_digits | nesterov | 0.3000 | 2.2880 | 2.2765 | 0.0938 | 0.0300 | 0.2812 | 66088 | 66088 | 0.5000 | 0.0010 | 0 |
| sklearn_digits | quantized_v_proxy | 0.0100 | 2.2782 | 2.2078 | 0.3125 | 0.0030 | 0.3750 | 16618 | 132176 | 0.8743 | 0.0020 | 0 |
| sklearn_digits | sgd_momentum | 0.3000 | 2.2883 | 2.2813 | 0.0938 | 0.1000 | 0.3438 | 66088 | 66088 | 0.5000 | 0.0009 | 0 |
| sklearn_digits | vonly_adamw | 0.0100 | 2.2782 | 2.2080 | 0.3125 | 0.0030 | 0.4062 | 66088 | 66088 | 0.5000 | 0.0011 | 0 |

## Pareto Frontier
| task | optimizer | frontier loss | frontier acc | final loss | best acc | persistent bytes | transient upper |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fashion_mnist | adafactor_factored_v_proxy | True | True | 2.1161 | 0.2500 | 6288 | 946256 |
| fashion_mnist | lion_sign_proxy | False | True | 2.1373 | 0.2812 | 473128 | 473128 |
| fashion_mnist | adamw | False | True | 2.1500 | 0.3125 | 946256 | 946256 |
| mnist | adafactor_factored_v_proxy | True | True | 2.2440 | 0.3125 | 6288 | 946256 |
| sklearn_digits | adafactor_factored_v_proxy | True | True | 2.1730 | 0.3750 | 2640 | 132176 |
| sklearn_digits | vonly_adamw | False | True | 2.2080 | 0.4062 | 66088 | 66088 |

## Gate Assessment
```json
{
  "method_assessments": [
    {
      "optimizer": "adafactor_factored_v_proxy",
      "pass": false,
      "pass_count": 1,
      "tasks": [
        "mnist"
      ]
    }
  ],
  "pass_count": 1,
  "promoted_methods": [],
  "recommendation": "task_conditional_frontier_note",
  "required_pass_count": 2,
  "rule": "promote only if the same non-AdamW method passes on at least 2/3 tasks; each method/task pass requires final loss within 1%, accuracy within 0.5 percentage point, >=50% persistent-byte saving, and no domination by any same-or-lower-persistent-byte method on both loss and accuracy",
  "task_assessments": [
    {
      "adamw_early_loss_auc": 2.3002679347991943,
      "adamw_early_loss_auc_lr": 0.003,
      "adamw_final_acc": 0.3125,
      "adamw_final_acc_lr": 0.003,
      "adamw_final_loss": 2.150033950805664,
      "adamw_final_loss_lr": 0.003,
      "adamw_state_bytes": 946256,
      "best_candidate": {
        "acc_gap_vs_adamw": -0.09375,
        "acc_ok": false,
        "dominated_by": "",
        "early_auc_gap_vs_adamw": -0.002635980449051583,
        "early_auc_harm_gt_3pct": false,
        "early_loss_auc": 2.2942044734954834,
        "final_acc": 0.21875,
        "final_loss": 2.1160695552825928,
        "loss_gap_vs_adamw": -0.015797143812703095,
        "loss_ok": true,
        "lr": 0.003,
        "n": 1,
        "not_dominated": true,
        "optimizer": "adafactor_factored_v_proxy",
        "pass": false,
        "quality_ok": false,
        "state_bytes_persistent": 6288,
        "state_bytes_transient_upper": 946256,
        "state_ok": true,
        "state_saving_vs_adamw": 0.993354863800071,
        "task": "fashion_mnist"
      },
      "pass": false,
      "passing_optimizers": [],
      "task": "fashion_mnist"
    },
    {
      "adamw_early_loss_auc": 2.3036998510360718,
      "adamw_early_loss_auc_lr": 0.003,
      "adamw_final_acc": 0.1875,
      "adamw_final_acc_lr": 0.003,
      "adamw_final_loss": 2.291092872619629,
      "adamw_final_loss_lr": 0.001,
      "adamw_state_bytes": 946256,
      "best_candidate": {
        "acc_gap_vs_adamw": 0.125,
        "acc_ok": true,
        "dominated_by": "",
        "early_auc_gap_vs_adamw": -0.0015992374579136123,
        "early_auc_harm_gt_3pct": false,
        "early_loss_auc": 2.300015687942505,
        "final_acc": 0.3125,
        "final_loss": 2.244013547897339,
        "loss_gap_vs_adamw": -0.02054885041323518,
        "loss_ok": true,
        "lr": 0.003,
        "n": 1,
        "not_dominated": true,
        "optimizer": "adafactor_factored_v_proxy",
        "pass": true,
        "quality_ok": true,
        "state_bytes_persistent": 6288,
        "state_bytes_transient_upper": 946256,
        "state_ok": true,
        "state_saving_vs_adamw": 0.993354863800071,
        "task": "mnist"
      },
      "pass": true,
      "passing_optimizers": [
        "adafactor_factored_v_proxy"
      ],
      "task": "mnist"
    },
    {
      "adamw_early_loss_auc": 2.2781883478164673,
      "adamw_early_loss_auc_lr": 0.01,
      "adamw_final_acc": 0.375,
      "adamw_final_acc_lr": 0.001,
      "adamw_final_loss": 2.2308545112609863,
      "adamw_final_loss_lr": 0.01,
      "adamw_state_bytes": 132176,
      "best_candidate": {
        "acc_gap_vs_adamw": -0.03125,
        "acc_ok": false,
        "dominated_by": "",
        "early_auc_gap_vs_adamw": -0.0019356041540636462,
        "early_auc_harm_gt_3pct": false,
        "early_loss_auc": 2.2737786769866943,
        "final_acc": 0.34375,
        "final_loss": 2.1729726791381836,
        "loss_gap_vs_adamw": -0.025946036297134024,
        "loss_ok": true,
        "lr": 0.01,
        "n": 1,
        "not_dominated": true,
        "optimizer": "adafactor_factored_v_proxy",
        "pass": false,
        "quality_ok": false,
        "state_bytes_persistent": 2640,
        "state_bytes_transient_upper": 132176,
        "state_ok": true,
        "state_saving_vs_adamw": 0.9800266311584553,
        "task": "sklearn_digits"
      },
      "pass": false,
      "passing_optimizers": [],
      "task": "sklearn_digits"
    }
  ],
  "task_pass_count": 1
}
```

## Tightened Gate Table
| task | optimizer | lr | loss | acc | early AUC | loss gap | acc gap | early AUC gap | bytes | saving | dominated by | pass |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| fashion_mnist | adafactor_factored_v_proxy | 0.0010 | 2.2383 | 0.2500 | 2.3083 | 0.0410 | -0.0625 | 0.0035 | 6288 | 0.9934 |  | False |
| fashion_mnist | adafactor_factored_v_proxy | 0.0030 | 2.1161 | 0.2188 | 2.2942 | -0.0158 | -0.0938 | -0.0026 | 6288 | 0.9934 |  | False |
| fashion_mnist | adafactor_factored_v_proxy | 0.0100 | 2.6605 | 0.2188 | 2.5270 | 0.2374 | -0.0938 | 0.0986 | 6288 | 0.9934 |  | False |
| fashion_mnist | lion_sign_proxy | 0.0003 | 2.2969 | 0.1250 | 2.3168 | 0.0683 | -0.1875 | 0.0072 | 473128 | 0.5000 | adafactor_factored_v_proxy@lr0.001 | False |
| fashion_mnist | lion_sign_proxy | 0.0010 | 2.2504 | 0.2812 | 2.3106 | 0.0467 | -0.0312 | 0.0045 | 473128 | 0.5000 |  | False |
| fashion_mnist | lion_sign_proxy | 0.0030 | 2.1373 | 0.2500 | 2.3003 | -0.0059 | -0.0625 | 0.0000 | 473128 | 0.5000 |  | False |
| fashion_mnist | nesterov | 0.0300 | 2.3027 | 0.1250 | 2.3182 | 0.0710 | -0.1875 | 0.0078 | 473128 | 0.5000 | adafactor_factored_v_proxy@lr0.001 | False |
| fashion_mnist | nesterov | 0.1000 | 2.2669 | 0.2188 | 2.3147 | 0.0544 | -0.0938 | 0.0063 | 473128 | 0.5000 | adafactor_factored_v_proxy@lr0.001 | False |
| fashion_mnist | nesterov | 0.3000 | 2.1914 | 0.1562 | 2.3121 | 0.0192 | -0.1562 | 0.0051 | 473128 | 0.5000 | adafactor_factored_v_proxy@lr0.003 | False |
| fashion_mnist | quantized_v_proxy | 0.0010 | 2.2444 | 0.2188 | 2.3106 | 0.0439 | -0.0938 | 0.0045 | 118770 | 0.8745 | adafactor_factored_v_proxy@lr0.001 | False |
| fashion_mnist | quantized_v_proxy | 0.0030 | 2.1202 | 0.1562 | 2.3003 | -0.0139 | -0.1562 | 0.0000 | 118770 | 0.8745 | adafactor_factored_v_proxy@lr0.003 | False |
| fashion_mnist | quantized_v_proxy | 0.0100 | 2.4346 | 0.2188 | 2.5325 | 0.1323 | -0.0938 | 0.1010 | 118770 | 0.8745 | adafactor_factored_v_proxy@lr0.001 | False |
| fashion_mnist | sgd_momentum | 0.0300 | 2.3097 | 0.1250 | 2.3193 | 0.0742 | -0.1875 | 0.0083 | 473128 | 0.5000 | adafactor_factored_v_proxy@lr0.001 | False |
| fashion_mnist | sgd_momentum | 0.1000 | 2.2888 | 0.1250 | 2.3167 | 0.0645 | -0.1875 | 0.0071 | 473128 | 0.5000 | adafactor_factored_v_proxy@lr0.001 | False |
| fashion_mnist | sgd_momentum | 0.3000 | 2.2375 | 0.1562 | 2.3128 | 0.0407 | -0.1562 | 0.0054 | 473128 | 0.5000 | adafactor_factored_v_proxy@lr0.003 | False |
| fashion_mnist | vonly_adamw | 0.0010 | 2.2448 | 0.2188 | 2.3106 | 0.0441 | -0.0938 | 0.0045 | 473128 | 0.5000 | adafactor_factored_v_proxy@lr0.001 | False |
| fashion_mnist | vonly_adamw | 0.0030 | 2.1213 | 0.1562 | 2.3003 | -0.0134 | -0.1562 | 0.0000 | 473128 | 0.5000 | adafactor_factored_v_proxy@lr0.003 | False |
| fashion_mnist | vonly_adamw | 0.0100 | 2.4314 | 0.2188 | 2.5325 | 0.1309 | -0.0938 | 0.1010 | 473128 | 0.5000 | adafactor_factored_v_proxy@lr0.001 | False |
| mnist | adafactor_factored_v_proxy | 0.0010 | 2.2808 | 0.2188 | 2.3029 | -0.0045 | 0.0312 | -0.0004 | 6288 | 0.9934 |  | True |
| mnist | adafactor_factored_v_proxy | 0.0030 | 2.2440 | 0.3125 | 2.3000 | -0.0205 | 0.1250 | -0.0016 | 6288 | 0.9934 |  | True |
| mnist | adafactor_factored_v_proxy | 0.0100 | 2.2833 | 0.2188 | 2.3585 | -0.0034 | 0.0312 | 0.0238 | 6288 | 0.9934 |  | True |
| mnist | lion_sign_proxy | 0.0003 | 2.3024 | 0.0938 | 2.3081 | 0.0049 | -0.0938 | 0.0019 | 473128 | 0.5000 | adafactor_factored_v_proxy@lr0.001 | False |
| mnist | lion_sign_proxy | 0.0010 | 2.2884 | 0.1250 | 2.3050 | -0.0012 | -0.0625 | 0.0006 | 473128 | 0.5000 | adafactor_factored_v_proxy@lr0.001 | False |
| mnist | lion_sign_proxy | 0.0030 | 2.2773 | 0.2500 | 2.3037 | -0.0060 | 0.0625 | 0.0000 | 473128 | 0.5000 | adafactor_factored_v_proxy@lr0.003 | False |
| mnist | nesterov | 0.0300 | 2.3082 | 0.0938 | 2.3094 | 0.0075 | -0.0938 | 0.0025 | 473128 | 0.5000 | adafactor_factored_v_proxy@lr0.001 | False |
| mnist | nesterov | 0.1000 | 2.3074 | 0.1250 | 2.3094 | 0.0071 | -0.0625 | 0.0025 | 473128 | 0.5000 | adafactor_factored_v_proxy@lr0.001 | False |
| mnist | nesterov | 0.3000 | 2.3300 | 0.1250 | 2.3120 | 0.0170 | -0.0625 | 0.0036 | 473128 | 0.5000 | adafactor_factored_v_proxy@lr0.001 | False |
| mnist | quantized_v_proxy | 0.0010 | 2.2881 | 0.0938 | 2.3050 | -0.0013 | -0.0938 | 0.0006 | 118770 | 0.8745 | adafactor_factored_v_proxy@lr0.001 | False |
| mnist | quantized_v_proxy | 0.0030 | 2.2781 | 0.2188 | 2.3037 | -0.0057 | 0.0312 | 0.0000 | 118770 | 0.8745 | adafactor_factored_v_proxy@lr0.003 | False |
| mnist | quantized_v_proxy | 0.0100 | 2.3129 | 0.1875 | 2.3760 | 0.0095 | 0.0000 | 0.0314 | 118770 | 0.8745 | adafactor_factored_v_proxy@lr0.001 | False |
| mnist | sgd_momentum | 0.0300 | 2.3087 | 0.0938 | 2.3094 | 0.0077 | -0.0938 | 0.0025 | 473128 | 0.5000 | adafactor_factored_v_proxy@lr0.001 | False |
| mnist | sgd_momentum | 0.1000 | 2.3077 | 0.1250 | 2.3093 | 0.0072 | -0.0625 | 0.0024 | 473128 | 0.5000 | adafactor_factored_v_proxy@lr0.001 | False |
| mnist | sgd_momentum | 0.3000 | 2.3141 | 0.1562 | 2.3096 | 0.0100 | -0.0312 | 0.0026 | 473128 | 0.5000 | adafactor_factored_v_proxy@lr0.001 | False |
| mnist | vonly_adamw | 0.0010 | 2.2882 | 0.0938 | 2.3050 | -0.0013 | -0.0938 | 0.0006 | 473128 | 0.5000 | adafactor_factored_v_proxy@lr0.001 | False |
| mnist | vonly_adamw | 0.0030 | 2.2781 | 0.2188 | 2.3037 | -0.0057 | 0.0312 | 0.0000 | 473128 | 0.5000 | adafactor_factored_v_proxy@lr0.003 | False |
| mnist | vonly_adamw | 0.0100 | 2.3135 | 0.1875 | 2.3760 | 0.0098 | 0.0000 | 0.0314 | 473128 | 0.5000 | adafactor_factored_v_proxy@lr0.001 | False |
| sklearn_digits | adafactor_factored_v_proxy | 0.0010 | 2.2779 | 0.3125 | 2.2870 | 0.0211 | -0.0625 | 0.0039 | 2640 | 0.9800 |  | False |
| sklearn_digits | adafactor_factored_v_proxy | 0.0030 | 2.2551 | 0.3750 | 2.2824 | 0.0109 | 0.0000 | 0.0019 | 2640 | 0.9800 |  | False |
| sklearn_digits | adafactor_factored_v_proxy | 0.0100 | 2.1730 | 0.3438 | 2.2738 | -0.0259 | -0.0312 | -0.0019 | 2640 | 0.9800 |  | False |
| sklearn_digits | lion_sign_proxy | 0.0003 | 2.2866 | 0.1562 | 2.2891 | 0.0250 | -0.2188 | 0.0048 | 66088 | 0.5000 | adafactor_factored_v_proxy@lr0.001 | False |
| sklearn_digits | lion_sign_proxy | 0.0010 | 2.2797 | 0.3125 | 2.2876 | 0.0219 | -0.0625 | 0.0041 | 66088 | 0.5000 | adafactor_factored_v_proxy@lr0.001 | False |
| sklearn_digits | lion_sign_proxy | 0.0030 | 2.2610 | 0.3438 | 2.2843 | 0.0135 | -0.0312 | 0.0027 | 66088 | 0.5000 | adafactor_factored_v_proxy@lr0.003 | False |
| sklearn_digits | nesterov | 0.0300 | 2.2876 | 0.2812 | 2.2894 | 0.0254 | -0.0938 | 0.0049 | 66088 | 0.5000 | adafactor_factored_v_proxy@lr0.001 | False |
| sklearn_digits | nesterov | 0.1000 | 2.2836 | 0.2500 | 2.2887 | 0.0236 | -0.1250 | 0.0046 | 66088 | 0.5000 | adafactor_factored_v_proxy@lr0.001 | False |
| sklearn_digits | nesterov | 0.3000 | 2.2765 | 0.0938 | 2.2880 | 0.0204 | -0.2812 | 0.0043 | 66088 | 0.5000 | adafactor_factored_v_proxy@lr0.003 | False |
| sklearn_digits | quantized_v_proxy | 0.0010 | 2.2799 | 0.3125 | 2.2876 | 0.0220 | -0.0625 | 0.0041 | 16618 | 0.8743 | adafactor_factored_v_proxy@lr0.001 | False |
| sklearn_digits | quantized_v_proxy | 0.0030 | 2.2615 | 0.3750 | 2.2843 | 0.0137 | 0.0000 | 0.0027 | 16618 | 0.8743 | adafactor_factored_v_proxy@lr0.003 | False |
| sklearn_digits | quantized_v_proxy | 0.0100 | 2.2078 | 0.3125 | 2.2782 | -0.0103 | -0.0625 | 0.0000 | 16618 | 0.8743 | adafactor_factored_v_proxy@lr0.01 | False |
| sklearn_digits | sgd_momentum | 0.0300 | 2.2884 | 0.1875 | 2.2895 | 0.0258 | -0.1875 | 0.0050 | 66088 | 0.5000 | adafactor_factored_v_proxy@lr0.001 | False |
| sklearn_digits | sgd_momentum | 0.1000 | 2.2858 | 0.3438 | 2.2891 | 0.0246 | -0.0312 | 0.0048 | 66088 | 0.5000 | adafactor_factored_v_proxy@lr0.003 | False |
| sklearn_digits | sgd_momentum | 0.3000 | 2.2813 | 0.0938 | 2.2883 | 0.0226 | -0.2812 | 0.0045 | 66088 | 0.5000 | adafactor_factored_v_proxy@lr0.001 | False |
| sklearn_digits | vonly_adamw | 0.0010 | 2.2800 | 0.3125 | 2.2876 | 0.0220 | -0.0625 | 0.0041 | 66088 | 0.5000 | adafactor_factored_v_proxy@lr0.001 | False |
| sklearn_digits | vonly_adamw | 0.0030 | 2.2618 | 0.4062 | 2.2843 | 0.0139 | 0.0312 | 0.0027 | 66088 | 0.5000 |  | False |
| sklearn_digits | vonly_adamw | 0.0100 | 2.2080 | 0.3125 | 2.2782 | -0.0102 | -0.0625 | 0.0000 | 66088 | 0.5000 | adafactor_factored_v_proxy@lr0.01 | False |

## Early AUC Flags
- `fashion_mnist` `adafactor_factored_v_proxy` lr `0.0100` early AUC harm `9.86%` versus AdamW.
- `fashion_mnist` `quantized_v_proxy` lr `0.0100` early AUC harm `10.10%` versus AdamW.
- `fashion_mnist` `vonly_adamw` lr `0.0100` early AUC harm `10.10%` versus AdamW.
- `mnist` `quantized_v_proxy` lr `0.0100` early AUC harm `3.14%` versus AdamW.
- `mnist` `vonly_adamw` lr `0.0100` early AUC harm `3.14%` versus AdamW.

## Config Means
| task | optimizer | lr | n | early AUC | final loss | final acc | persistent bytes | transient upper | update norm | cos grad | nonfinite |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fashion_mnist | adafactor_factored_v_proxy | 0.0010 | 1 | 2.3083 | 2.2383 | 0.2500 | 6288 | 946256 | 0.3439 | 0.5911 | 0 |
| fashion_mnist | adafactor_factored_v_proxy | 0.0030 | 1 | 2.2942 | 2.1161 | 0.2188 | 6288 | 946256 | 1.0315 | 0.5702 | 0 |
| fashion_mnist | adafactor_factored_v_proxy | 0.0100 | 1 | 2.5270 | 2.6605 | 0.2188 | 6288 | 946256 | 3.4389 | 0.4537 | 0 |
| fashion_mnist | adamw | 0.0010 | 1 | 2.3106 | 2.2611 | 0.3125 | 946256 | 946256 | 0.2734 | 0.5353 | 0 |
| fashion_mnist | adamw | 0.0030 | 1 | 2.3003 | 2.1500 | 0.3125 | 946256 | 946256 | 0.8069 | 0.4985 | 0 |
| fashion_mnist | adamw | 0.0100 | 1 | 2.5325 | 2.2358 | 0.2188 | 946256 | 946256 | 2.6430 | 0.4232 | 0 |
| fashion_mnist | lion_sign_proxy | 0.0003 | 1 | 2.3168 | 2.2969 | 0.1250 | 473128 | 473128 | 0.0937 | 0.5677 | 0 |
| fashion_mnist | lion_sign_proxy | 0.0010 | 1 | 2.3106 | 2.2504 | 0.2812 | 473128 | 473128 | 0.3131 | 0.5520 | 0 |
| fashion_mnist | lion_sign_proxy | 0.0030 | 1 | 2.3003 | 2.1373 | 0.2500 | 473128 | 473128 | 0.9409 | 0.5105 | 0 |
| fashion_mnist | nesterov | 0.0300 | 1 | 2.3182 | 2.3027 | 0.1250 | 473128 | 473128 | 0.0455 | 0.9664 | 0 |
| fashion_mnist | nesterov | 0.1000 | 1 | 2.3147 | 2.2669 | 0.2188 | 473128 | 473128 | 0.1503 | 0.9627 | 0 |
| fashion_mnist | nesterov | 0.3000 | 1 | 2.3121 | 2.1914 | 0.1562 | 473128 | 473128 | 0.4777 | 0.9679 | 0 |
| fashion_mnist | quantized_v_proxy | 0.0010 | 1 | 2.3106 | 2.2444 | 0.2188 | 118770 | 946256 | 0.3180 | 0.5819 | 0 |
| fashion_mnist | quantized_v_proxy | 0.0030 | 1 | 2.3003 | 2.1202 | 0.1562 | 118770 | 946256 | 0.9392 | 0.5657 | 0 |
| fashion_mnist | quantized_v_proxy | 0.0100 | 1 | 2.5325 | 2.4346 | 0.2188 | 118770 | 946256 | 3.1713 | 0.4736 | 0 |
| fashion_mnist | sgd_momentum | 0.0300 | 1 | 2.3193 | 2.3097 | 0.1250 | 473128 | 473128 | 0.0286 | 0.9170 | 0 |
| fashion_mnist | sgd_momentum | 0.1000 | 1 | 2.3167 | 2.2888 | 0.1250 | 473128 | 473128 | 0.0936 | 0.9058 | 0 |
| fashion_mnist | sgd_momentum | 0.3000 | 1 | 2.3128 | 2.2375 | 0.1562 | 473128 | 473128 | 0.2775 | 0.8940 | 0 |
| fashion_mnist | vonly_adamw | 0.0010 | 1 | 2.3106 | 2.2448 | 0.2188 | 473128 | 473128 | 0.3103 | 0.5952 | 0 |
| fashion_mnist | vonly_adamw | 0.0030 | 1 | 2.3003 | 2.1213 | 0.1562 | 473128 | 473128 | 0.9246 | 0.5740 | 0 |
| fashion_mnist | vonly_adamw | 0.0100 | 1 | 2.5325 | 2.4314 | 0.2188 | 473128 | 473128 | 3.1421 | 0.4770 | 0 |
| mnist | adafactor_factored_v_proxy | 0.0010 | 1 | 2.3029 | 2.2808 | 0.2188 | 6288 | 946256 | 0.2875 | 0.6362 | 0 |
| mnist | adafactor_factored_v_proxy | 0.0030 | 1 | 2.3000 | 2.2440 | 0.3125 | 6288 | 946256 | 0.8574 | 0.6415 | 0 |
| mnist | adafactor_factored_v_proxy | 0.0100 | 1 | 2.3585 | 2.2833 | 0.2188 | 6288 | 946256 | 2.8623 | 0.5700 | 0 |
| mnist | adamw | 0.0010 | 1 | 2.3050 | 2.2911 | 0.1562 | 946256 | 946256 | 0.2268 | 0.5593 | 0 |
| mnist | adamw | 0.0030 | 1 | 2.3037 | 2.2943 | 0.1875 | 946256 | 946256 | 0.6689 | 0.5370 | 0 |
| mnist | adamw | 0.0100 | 1 | 2.3760 | 2.4205 | 0.1562 | 946256 | 946256 | 2.1955 | 0.4683 | 0 |
| mnist | lion_sign_proxy | 0.0003 | 1 | 2.3081 | 2.3024 | 0.0938 | 473128 | 473128 | 0.0771 | 0.5697 | 0 |
| mnist | lion_sign_proxy | 0.0010 | 1 | 2.3050 | 2.2884 | 0.1250 | 473128 | 473128 | 0.2572 | 0.5638 | 0 |
| mnist | lion_sign_proxy | 0.0030 | 1 | 2.3037 | 2.2773 | 0.2500 | 473128 | 473128 | 0.7730 | 0.5457 | 0 |
| mnist | nesterov | 0.0300 | 1 | 2.3094 | 2.3082 | 0.0938 | 473128 | 473128 | 0.0301 | 0.9728 | 0 |
| mnist | nesterov | 0.1000 | 1 | 2.3094 | 2.3074 | 0.1250 | 473128 | 473128 | 0.0991 | 0.9704 | 0 |
| mnist | nesterov | 0.3000 | 1 | 2.3120 | 2.3300 | 0.1250 | 473128 | 473128 | 0.2924 | 0.9647 | 0 |
| mnist | quantized_v_proxy | 0.0010 | 1 | 2.3050 | 2.2881 | 0.0938 | 118770 | 946256 | 0.2616 | 0.5899 | 0 |
| mnist | quantized_v_proxy | 0.0030 | 1 | 2.3037 | 2.2781 | 0.2188 | 118770 | 946256 | 0.7794 | 0.5912 | 0 |
| mnist | quantized_v_proxy | 0.0100 | 1 | 2.3760 | 2.3129 | 0.1875 | 118770 | 946256 | 2.5436 | 0.5431 | 0 |
| mnist | sgd_momentum | 0.0300 | 1 | 2.3094 | 2.3087 | 0.0938 | 473128 | 473128 | 0.0188 | 0.9272 | 0 |
| mnist | sgd_momentum | 0.1000 | 1 | 2.3093 | 2.3077 | 0.1250 | 473128 | 473128 | 0.0620 | 0.9223 | 0 |
| mnist | sgd_momentum | 0.3000 | 1 | 2.3096 | 2.3141 | 0.1562 | 473128 | 473128 | 0.1830 | 0.9127 | 0 |
| mnist | vonly_adamw | 0.0010 | 1 | 2.3050 | 2.2882 | 0.0938 | 473128 | 473128 | 0.2562 | 0.6013 | 0 |
| mnist | vonly_adamw | 0.0030 | 1 | 2.3037 | 2.2781 | 0.2188 | 473128 | 473128 | 0.7660 | 0.6009 | 0 |
| mnist | vonly_adamw | 0.0100 | 1 | 2.3760 | 2.3135 | 0.1875 | 473128 | 473128 | 2.5193 | 0.5479 | 0 |
| sklearn_digits | adafactor_factored_v_proxy | 0.0010 | 1 | 2.2870 | 2.2779 | 0.3125 | 2640 | 132176 | 0.1134 | 0.5636 | 0 |
| sklearn_digits | adafactor_factored_v_proxy | 0.0030 | 1 | 2.2824 | 2.2551 | 0.3750 | 2640 | 132176 | 0.3358 | 0.5658 | 0 |
| sklearn_digits | adafactor_factored_v_proxy | 0.0100 | 1 | 2.2738 | 2.1730 | 0.3438 | 2640 | 132176 | 1.1146 | 0.5824 | 0 |
| sklearn_digits | adamw | 0.0010 | 1 | 2.2876 | 2.2809 | 0.3750 | 132176 | 132176 | 0.0958 | 0.4996 | 0 |
| sklearn_digits | adamw | 0.0030 | 1 | 2.2843 | 2.2659 | 0.2500 | 132176 | 132176 | 0.2825 | 0.4883 | 0 |
| sklearn_digits | adamw | 0.0100 | 1 | 2.2782 | 2.2309 | 0.1562 | 132176 | 132176 | 0.9144 | 0.4534 | 0 |
| sklearn_digits | lion_sign_proxy | 0.0003 | 1 | 2.2891 | 2.2866 | 0.1562 | 66088 | 66088 | 0.0321 | 0.5128 | 0 |
| sklearn_digits | lion_sign_proxy | 0.0010 | 1 | 2.2876 | 2.2797 | 0.3125 | 66088 | 66088 | 0.1071 | 0.5116 | 0 |
| sklearn_digits | lion_sign_proxy | 0.0030 | 1 | 2.2843 | 2.2610 | 0.3438 | 66088 | 66088 | 0.3211 | 0.5033 | 0 |
| sklearn_digits | nesterov | 0.0300 | 1 | 2.2894 | 2.2876 | 0.2812 | 66088 | 66088 | 0.0197 | 0.9471 | 0 |
| sklearn_digits | nesterov | 0.1000 | 1 | 2.2887 | 2.2836 | 0.2500 | 66088 | 66088 | 0.0648 | 0.9426 | 0 |
| sklearn_digits | nesterov | 0.3000 | 1 | 2.2880 | 2.2765 | 0.0938 | 66088 | 66088 | 0.1892 | 0.9336 | 0 |
| sklearn_digits | quantized_v_proxy | 0.0010 | 1 | 2.2876 | 2.2799 | 0.3125 | 16618 | 132176 | 0.1097 | 0.5119 | 0 |
| sklearn_digits | quantized_v_proxy | 0.0030 | 1 | 2.2843 | 2.2615 | 0.3750 | 16618 | 132176 | 0.3214 | 0.5155 | 0 |
| sklearn_digits | quantized_v_proxy | 0.0100 | 1 | 2.2782 | 2.2078 | 0.3125 | 16618 | 132176 | 1.0135 | 0.5385 | 0 |
| sklearn_digits | sgd_momentum | 0.0300 | 1 | 2.2895 | 2.2884 | 0.1875 | 66088 | 66088 | 0.0125 | 0.8673 | 0 |
| sklearn_digits | sgd_momentum | 0.1000 | 1 | 2.2891 | 2.2858 | 0.3438 | 66088 | 66088 | 0.0411 | 0.8586 | 0 |
| sklearn_digits | sgd_momentum | 0.3000 | 1 | 2.2883 | 2.2813 | 0.0938 | 66088 | 66088 | 0.1211 | 0.8440 | 0 |
| sklearn_digits | vonly_adamw | 0.0010 | 1 | 2.2876 | 2.2800 | 0.3125 | 66088 | 66088 | 0.1033 | 0.5410 | 0 |
| sklearn_digits | vonly_adamw | 0.0030 | 1 | 2.2843 | 2.2618 | 0.4062 | 66088 | 66088 | 0.3033 | 0.5450 | 0 |
| sklearn_digits | vonly_adamw | 0.0100 | 1 | 2.2782 | 2.2080 | 0.3125 | 66088 | 66088 | 0.9796 | 0.5582 | 0 |

## Skipped Or Failed Tasks
- None.

## Recommendation And Limitations
Do not promote a single method. Report a task-conditional local proxy Pareto frontier note.
- Same-byte control handling is local to this proxy set; it is not a claim against faithful Adafactor, SM3, bitsandbytes 8-bit optimizers, Adam-mini, or Lion.
- The model is a small MLP and the run is early-step CPU evidence, not convergence evidence.
- LR grids are compact and independently tuned only over three learning rates per family with fixed weight decay.
- CUDA and distributed behavior were not validated unless `--device cuda` was explicitly used.

