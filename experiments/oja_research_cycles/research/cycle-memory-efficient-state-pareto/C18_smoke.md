# C18 Memory-Efficient State Pareto Probe

## Summary
Run ID: `C18_smoke_gate_fix_20260501T000000Z`. Recommendation: **promote**. Gate pass count `3` / `2` tasks.

## Method
- Tasks: cached sklearn digits, `/data/vision/mnist`, `/data/vision/fashion_mnist`.
- MNIST/Fashion-MNIST were loaded with `datasets.load_from_disk` and `image`/`label` columns.
- Seeds: `0`; steps `2`; early loss AUC through step `1`; eval every `1`; batch `32`.
- Compact LR grids: adaptive/proxy `0.001,0.003,0.01`; SGD/Nesterov `0.03,0.1,0.3`; Lion-like `0.0003,0.001,0.003`; weight decay fixed at `0.01`.
- Proxies are labeled: `adafactor_factored_v_proxy`, `sm3_lite_sketch_proxy`, `quantized_v_proxy`, and `lion_sign_proxy` are not faithful library reproductions.
- State accounting excludes parameters and scalar step counters. Persistent state bytes and transient workspace upper bounds are reported separately.
- Device: `cpu`; torch threads `2`; elapsed `1.10` sec; max RSS `862.0` MB; max CUDA `0.0000` GB.

## Commands
```bash
uv run --with torch --with scikit-learn --with numpy --with datasets python /workspace/research/cycle-memory-efficient-state-pareto/memory_efficient_state_pareto.py --seeds 0 --steps 2 --early-steps 1 --eval-every 1 --batch-size 32 --image-train-size 64 --image-eval-size 32 --digits-train-size 64 --digits-eval-size 32 --run-id C18_smoke_gate_fix_20260501T000000Z --report-path /workspace/research/cycle-memory-efficient-state-pareto/C18_smoke.md
```

## Artifacts
- summary_json: `/workspace/research/cycle-memory-efficient-state-pareto/artifacts/C18_smoke_gate_fix_20260501T000000Z/C18_smoke_gate_fix_20260501T000000Z_summary.json` (6756 bytes)
- best_csv: `/workspace/research/cycle-memory-efficient-state-pareto/artifacts/C18_smoke_gate_fix_20260501T000000Z/C18_smoke_gate_fix_20260501T000000Z_best.csv` (7657 bytes)
- config_csv: `/workspace/research/cycle-memory-efficient-state-pareto/artifacts/C18_smoke_gate_fix_20260501T000000Z/C18_smoke_gate_fix_20260501T000000Z_config.csv` (15919 bytes)
- frontier_csv: `/workspace/research/cycle-memory-efficient-state-pareto/artifacts/C18_smoke_gate_fix_20260501T000000Z/C18_smoke_gate_fix_20260501T000000Z_frontier.csv` (3554 bytes)
- seed_csv: `/workspace/research/cycle-memory-efficient-state-pareto/artifacts/C18_smoke_gate_fix_20260501T000000Z/C18_smoke_gate_fix_20260501T000000Z_seed.csv` (23504 bytes)
- steps_csv: `/workspace/research/cycle-memory-efficient-state-pareto/artifacts/C18_smoke_gate_fix_20260501T000000Z/C18_smoke_gate_fix_20260501T000000Z_steps.csv` (30267 bytes)
- jsonl_log: `/workspace/research/cycle-memory-efficient-state-pareto/artifacts/C18_smoke_gate_fix_20260501T000000Z/C18_smoke_gate_fix_20260501T000000Z.jsonl` (45249 bytes)

## Best By Task And Optimizer
| task | optimizer | loss lr | early AUC | final loss | final acc | acc lr | best acc | persistent bytes | transient upper | saving vs AdamW | wall sec | nonfinite |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fashion_mnist | adafactor_factored_v_proxy | 0.0030 | 2.2942 | 2.1161 | 0.2188 | 0.0010 | 0.2500 | 6288 | 946256 | 0.9934 | 0.0026 | 0 |
| fashion_mnist | adamw | 0.0030 | 2.3003 | 2.1500 | 0.3125 | 0.0030 | 0.3125 | 946256 | 946256 | 0.0000 | 0.0024 | 0 |
| fashion_mnist | grouped_v_row_channel | 0.0030 | 2.3055 | 2.1147 | 0.1562 | 0.0010 | 0.2188 | 1076 | 946256 | 0.9989 | 0.0018 | 0 |
| fashion_mnist | grouped_v_tensor | 0.0030 | 2.3228 | 2.1520 | 0.1562 | 0.0100 | 0.1875 | 24 | 946256 | 1.0000 | 0.0018 | 0 |
| fashion_mnist | lion_sign_proxy | 0.0030 | 2.3003 | 2.1373 | 0.2500 | 0.0010 | 0.2812 | 473128 | 473128 | 0.5000 | 0.0022 | 0 |
| fashion_mnist | nesterov | 0.3000 | 2.3121 | 2.1914 | 0.1562 | 0.1000 | 0.2188 | 473128 | 473128 | 0.5000 | 0.0021 | 0 |
| fashion_mnist | quantized_v_proxy | 0.0030 | 2.3003 | 2.1202 | 0.1562 | 0.0010 | 0.2188 | 118770 | 946256 | 0.8745 | 0.0056 | 0 |
| fashion_mnist | sgd_momentum | 0.3000 | 2.3128 | 2.2375 | 0.1562 | 0.3000 | 0.1562 | 473128 | 473128 | 0.5000 | 0.0020 | 0 |
| fashion_mnist | sm3_lite_sketch_proxy | 0.0100 | 2.3218 | 2.1170 | 0.1562 | 0.0030 | 0.2500 | 6288 | 946256 | 0.9934 | 0.0023 | 0 |
| fashion_mnist | vonly_adamw | 0.0030 | 2.3003 | 2.1213 | 0.1562 | 0.0010 | 0.2188 | 473128 | 473128 | 0.5000 | 0.0023 | 0 |
| mnist | adafactor_factored_v_proxy | 0.0030 | 2.3000 | 2.2440 | 0.3125 | 0.0030 | 0.3125 | 6288 | 946256 | 0.9934 | 0.0028 | 0 |
| mnist | adamw | 0.0010 | 2.3050 | 2.2911 | 0.1562 | 0.0030 | 0.1875 | 946256 | 946256 | 0.0000 | 0.0137 | 0 |
| mnist | grouped_v_row_channel | 0.0010 | 2.3034 | 2.2830 | 0.2188 | 0.0010 | 0.2188 | 1076 | 946256 | 0.9989 | 0.0018 | 0 |
| mnist | grouped_v_tensor | 0.0010 | 2.3056 | 2.2865 | 0.1562 | 0.0010 | 0.1562 | 24 | 946256 | 1.0000 | 0.0018 | 0 |
| mnist | lion_sign_proxy | 0.0030 | 2.3037 | 2.2773 | 0.2500 | 0.0030 | 0.2500 | 473128 | 473128 | 0.5000 | 0.0016 | 0 |
| mnist | nesterov | 0.1000 | 2.3094 | 2.3074 | 0.1250 | 0.1000 | 0.1250 | 473128 | 473128 | 0.5000 | 0.0016 | 0 |
| mnist | quantized_v_proxy | 0.0030 | 2.3037 | 2.2781 | 0.2188 | 0.0030 | 0.2188 | 118770 | 946256 | 0.8745 | 0.0052 | 0 |
| mnist | sgd_momentum | 0.1000 | 2.3093 | 2.3077 | 0.1250 | 0.3000 | 0.1562 | 473128 | 473128 | 0.5000 | 0.0016 | 0 |
| mnist | sm3_lite_sketch_proxy | 0.0030 | 2.3036 | 2.2859 | 0.1562 | 0.0100 | 0.2188 | 6288 | 946256 | 0.9934 | 0.0020 | 0 |
| mnist | vonly_adamw | 0.0030 | 2.3037 | 2.2781 | 0.2188 | 0.0030 | 0.2188 | 473128 | 473128 | 0.5000 | 0.0026 | 0 |
| sklearn_digits | adafactor_factored_v_proxy | 0.0100 | 2.2738 | 2.1730 | 0.3438 | 0.0030 | 0.3750 | 2640 | 132176 | 0.9800 | 0.0014 | 0 |
| sklearn_digits | adamw | 0.0100 | 2.2782 | 2.2309 | 0.1562 | 0.0010 | 0.3750 | 132176 | 132176 | 0.0000 | 0.0012 | 0 |
| sklearn_digits | grouped_v_row_channel | 0.0100 | 2.2780 | 2.1743 | 0.3125 | 0.0010 | 0.3438 | 820 | 132176 | 0.9938 | 0.0012 | 0 |
| sklearn_digits | grouped_v_tensor | 0.0100 | 2.2863 | 2.2128 | 0.0938 | 0.0010 | 0.4375 | 24 | 132176 | 0.9998 | 0.0011 | 0 |
| sklearn_digits | lion_sign_proxy | 0.0030 | 2.2843 | 2.2610 | 0.3438 | 0.0030 | 0.3438 | 66088 | 66088 | 0.5000 | 0.0010 | 0 |
| sklearn_digits | nesterov | 0.3000 | 2.2880 | 2.2765 | 0.0938 | 0.0300 | 0.2812 | 66088 | 66088 | 0.5000 | 0.0010 | 0 |
| sklearn_digits | quantized_v_proxy | 0.0100 | 2.2782 | 2.2078 | 0.3125 | 0.0030 | 0.3750 | 16618 | 132176 | 0.8743 | 0.0020 | 0 |
| sklearn_digits | sgd_momentum | 0.3000 | 2.2883 | 2.2813 | 0.0938 | 0.1000 | 0.3438 | 66088 | 66088 | 0.5000 | 0.0010 | 0 |
| sklearn_digits | sm3_lite_sketch_proxy | 0.0100 | 2.2807 | 2.2431 | 0.3125 | 0.0030 | 0.4062 | 2640 | 132176 | 0.9800 | 0.0012 | 0 |
| sklearn_digits | vonly_adamw | 0.0100 | 2.2782 | 2.2080 | 0.3125 | 0.0030 | 0.4062 | 66088 | 66088 | 0.5000 | 0.0011 | 0 |

## Pareto Frontier
| task | optimizer | frontier loss | frontier acc | final loss | best acc | persistent bytes | transient upper |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fashion_mnist | grouped_v_tensor | True | True | 2.1520 | 0.1875 | 24 | 946256 |
| fashion_mnist | grouped_v_row_channel | True | True | 2.1147 | 0.2188 | 1076 | 946256 |
| fashion_mnist | adafactor_factored_v_proxy | False | True | 2.1161 | 0.2500 | 6288 | 946256 |
| fashion_mnist | sm3_lite_sketch_proxy | False | True | 2.1170 | 0.2500 | 6288 | 946256 |
| fashion_mnist | lion_sign_proxy | False | True | 2.1373 | 0.2812 | 473128 | 473128 |
| fashion_mnist | adamw | False | True | 2.1500 | 0.3125 | 946256 | 946256 |
| mnist | grouped_v_tensor | True | True | 2.2865 | 0.1562 | 24 | 946256 |
| mnist | grouped_v_row_channel | True | True | 2.2830 | 0.2188 | 1076 | 946256 |
| mnist | adafactor_factored_v_proxy | True | True | 2.2440 | 0.3125 | 6288 | 946256 |
| sklearn_digits | grouped_v_tensor | True | True | 2.2128 | 0.4375 | 24 | 132176 |
| sklearn_digits | grouped_v_row_channel | True | False | 2.1743 | 0.3438 | 820 | 132176 |
| sklearn_digits | adafactor_factored_v_proxy | True | False | 2.1730 | 0.3750 | 2640 | 132176 |

## Gate Assessment
```json
{
  "method_assessments": [
    {
      "optimizer": "adafactor_factored_v_proxy",
      "pass": true,
      "pass_count": 3,
      "tasks": [
        "fashion_mnist",
        "mnist",
        "sklearn_digits"
      ]
    },
    {
      "optimizer": "grouped_v_row_channel",
      "pass": true,
      "pass_count": 3,
      "tasks": [
        "fashion_mnist",
        "mnist",
        "sklearn_digits"
      ]
    },
    {
      "optimizer": "grouped_v_tensor",
      "pass": true,
      "pass_count": 3,
      "tasks": [
        "fashion_mnist",
        "mnist",
        "sklearn_digits"
      ]
    },
    {
      "optimizer": "lion_sign_proxy",
      "pass": true,
      "pass_count": 2,
      "tasks": [
        "fashion_mnist",
        "mnist"
      ]
    },
    {
      "optimizer": "quantized_v_proxy",
      "pass": true,
      "pass_count": 3,
      "tasks": [
        "fashion_mnist",
        "mnist",
        "sklearn_digits"
      ]
    },
    {
      "optimizer": "sm3_lite_sketch_proxy",
      "pass": true,
      "pass_count": 2,
      "tasks": [
        "fashion_mnist",
        "sklearn_digits"
      ]
    },
    {
      "optimizer": "vonly_adamw",
      "pass": true,
      "pass_count": 3,
      "tasks": [
        "fashion_mnist",
        "mnist",
        "sklearn_digits"
      ]
    }
  ],
  "pass_count": 3,
  "promoted_methods": [
    "adafactor_factored_v_proxy",
    "grouped_v_row_channel",
    "grouped_v_tensor",
    "lion_sign_proxy",
    "quantized_v_proxy",
    "sm3_lite_sketch_proxy",
    "vonly_adamw"
  ],
  "recommendation": "promote",
  "required_pass_count": 2,
  "rule": "promote only if a non-AdamW method is within 1% final loss or 0.5 pp accuracy of tuned AdamW on at least 2/3 tasks while saving >=50% persistent state and beating same-byte controls",
  "task_assessments": [
    {
      "adamw_final_acc": 0.3125,
      "adamw_final_loss": 2.150033950805664,
      "adamw_state_bytes": 946256,
      "best_candidate": {
        "acc_gap_vs_adamw": -0.09375,
        "beats_same_byte_controls": true,
        "best_same_byte_control_acc": NaN,
        "best_same_byte_control_loss": NaN,
        "final_acc": 0.21875,
        "final_loss": 2.114654302597046,
        "loss_gap_vs_adamw": -0.016455390481327353,
        "optimizer": "grouped_v_row_channel",
        "pass": true,
        "quality_ok": true,
        "state_bytes_persistent": 1076,
        "state_ok": true,
        "state_saving_vs_adamw": 0.9988628869988672
      },
      "pass": true,
      "passing_optimizers": [
        "adafactor_factored_v_proxy",
        "grouped_v_row_channel",
        "grouped_v_tensor",
        "lion_sign_proxy",
        "quantized_v_proxy",
        "sm3_lite_sketch_proxy",
        "vonly_adamw"
      ],
      "task": "fashion_mnist"
    },
    {
      "adamw_final_acc": 0.1875,
      "adamw_final_loss": 2.291092872619629,
      "adamw_state_bytes": 946256,
      "best_candidate": {
        "acc_gap_vs_adamw": 0.125,
        "beats_same_byte_controls": true,
        "best_same_byte_control_acc": 0.21875,
        "best_same_byte_control_loss": 2.2858963012695312,
        "final_acc": 0.3125,
        "final_loss": 2.244013547897339,
        "loss_gap_vs_adamw": -0.02054885041323518,
        "optimizer": "adafactor_factored_v_proxy",
        "pass": true,
        "quality_ok": true,
        "state_bytes_persistent": 6288,
        "state_ok": true,
        "state_saving_vs_adamw": 0.993354863800071
      },
      "pass": true,
      "passing_optimizers": [
        "adafactor_factored_v_proxy",
        "grouped_v_row_channel",
        "grouped_v_tensor",
        "lion_sign_proxy",
        "quantized_v_proxy",
        "vonly_adamw"
      ],
      "task": "mnist"
    },
    {
      "adamw_final_acc": 0.375,
      "adamw_final_loss": 2.2308545112609863,
      "adamw_state_bytes": 132176,
      "best_candidate": {
        "acc_gap_vs_adamw": 0.0,
        "beats_same_byte_controls": true,
        "best_same_byte_control_acc": 0.40625,
        "best_same_byte_control_loss": 2.243108034133911,
        "final_acc": 0.375,
        "final_loss": 2.1729726791381836,
        "loss_gap_vs_adamw": -0.025946036297134024,
        "optimizer": "adafactor_factored_v_proxy",
        "pass": true,
        "quality_ok": true,
        "state_bytes_persistent": 2640,
        "state_ok": true,
        "state_saving_vs_adamw": 0.9800266311584553
      },
      "pass": true,
      "passing_optimizers": [
        "adafactor_factored_v_proxy",
        "grouped_v_row_channel",
        "grouped_v_tensor",
        "quantized_v_proxy",
        "sm3_lite_sketch_proxy",
        "vonly_adamw"
      ],
      "task": "sklearn_digits"
    }
  ]
}
```

## Config Means
| task | optimizer | lr | n | early AUC | final loss | final acc | persistent bytes | transient upper | update norm | cos grad | nonfinite |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fashion_mnist | adafactor_factored_v_proxy | 0.0010 | 1 | 2.3083 | 2.2383 | 0.2500 | 6288 | 946256 | 0.3439 | 0.5911 | 0 |
| fashion_mnist | adafactor_factored_v_proxy | 0.0030 | 1 | 2.2942 | 2.1161 | 0.2188 | 6288 | 946256 | 1.0315 | 0.5702 | 0 |
| fashion_mnist | adafactor_factored_v_proxy | 0.0100 | 1 | 2.5270 | 2.6605 | 0.2188 | 6288 | 946256 | 3.4389 | 0.4537 | 0 |
| fashion_mnist | adamw | 0.0010 | 1 | 2.3106 | 2.2611 | 0.3125 | 946256 | 946256 | 0.2734 | 0.5353 | 0 |
| fashion_mnist | adamw | 0.0030 | 1 | 2.3003 | 2.1500 | 0.3125 | 946256 | 946256 | 0.8069 | 0.4985 | 0 |
| fashion_mnist | adamw | 0.0100 | 1 | 2.5325 | 2.2358 | 0.2188 | 946256 | 946256 | 2.6430 | 0.4232 | 0 |
| fashion_mnist | grouped_v_row_channel | 0.0010 | 1 | 2.3086 | 2.2286 | 0.2188 | 1076 | 946256 | 0.3260 | 0.7398 | 0 |
| fashion_mnist | grouped_v_row_channel | 0.0030 | 1 | 2.3055 | 2.1147 | 0.1562 | 1076 | 946256 | 0.9931 | 0.6991 | 0 |
| fashion_mnist | grouped_v_row_channel | 0.0100 | 1 | 2.7703 | 2.7487 | 0.2188 | 1076 | 946256 | 3.4762 | 0.5879 | 0 |
| fashion_mnist | grouped_v_tensor | 0.0010 | 1 | 2.3090 | 2.2279 | 0.1562 | 24 | 946256 | 0.3472 | 0.8672 | 0 |
| fashion_mnist | grouped_v_tensor | 0.0030 | 1 | 2.3228 | 2.1520 | 0.1562 | 24 | 946256 | 1.0894 | 0.7913 | 0 |
| fashion_mnist | grouped_v_tensor | 0.0100 | 1 | 3.2617 | 2.3171 | 0.1875 | 24 | 946256 | 4.0902 | 0.6579 | 0 |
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
| fashion_mnist | sm3_lite_sketch_proxy | 0.0010 | 1 | 2.3142 | 2.2800 | 0.2500 | 6288 | 946256 | 0.1298 | 0.7545 | 0 |
| fashion_mnist | sm3_lite_sketch_proxy | 0.0030 | 1 | 2.3060 | 2.2153 | 0.2500 | 6288 | 946256 | 0.3845 | 0.7534 | 0 |
| fashion_mnist | sm3_lite_sketch_proxy | 0.0100 | 1 | 2.3218 | 2.1170 | 0.1562 | 6288 | 946256 | 1.3040 | 0.6670 | 0 |
| fashion_mnist | vonly_adamw | 0.0010 | 1 | 2.3106 | 2.2448 | 0.2188 | 473128 | 473128 | 0.3103 | 0.5952 | 0 |
| fashion_mnist | vonly_adamw | 0.0030 | 1 | 2.3003 | 2.1213 | 0.1562 | 473128 | 473128 | 0.9246 | 0.5740 | 0 |
| fashion_mnist | vonly_adamw | 0.0100 | 1 | 2.5325 | 2.4314 | 0.2188 | 473128 | 473128 | 3.1421 | 0.4770 | 0 |
| mnist | adafactor_factored_v_proxy | 0.0010 | 1 | 2.3029 | 2.2808 | 0.2188 | 6288 | 946256 | 0.2875 | 0.6362 | 0 |
| mnist | adafactor_factored_v_proxy | 0.0030 | 1 | 2.3000 | 2.2440 | 0.3125 | 6288 | 946256 | 0.8574 | 0.6415 | 0 |
| mnist | adafactor_factored_v_proxy | 0.0100 | 1 | 2.3585 | 2.2833 | 0.2188 | 6288 | 946256 | 2.8623 | 0.5700 | 0 |
| mnist | adamw | 0.0010 | 1 | 2.3050 | 2.2911 | 0.1562 | 946256 | 946256 | 0.2268 | 0.5593 | 0 |
| mnist | adamw | 0.0030 | 1 | 2.3037 | 2.2943 | 0.1875 | 946256 | 946256 | 0.6689 | 0.5370 | 0 |
| mnist | adamw | 0.0100 | 1 | 2.3760 | 2.4205 | 0.1562 | 946256 | 946256 | 2.1955 | 0.4683 | 0 |
| mnist | grouped_v_row_channel | 0.0010 | 1 | 2.3034 | 2.2830 | 0.2188 | 1076 | 946256 | 0.3336 | 0.7593 | 0 |
| mnist | grouped_v_row_channel | 0.0030 | 1 | 2.3105 | 2.3170 | 0.2188 | 1076 | 946256 | 1.0097 | 0.7488 | 0 |
| mnist | grouped_v_row_channel | 0.0100 | 1 | 2.5292 | 2.3024 | 0.0938 | 1076 | 946256 | 3.4439 | 0.6190 | 0 |
| mnist | grouped_v_tensor | 0.0010 | 1 | 2.3056 | 2.2865 | 0.1562 | 24 | 946256 | 0.3464 | 0.8484 | 0 |
| mnist | grouped_v_tensor | 0.0030 | 1 | 2.3252 | 2.4354 | 0.0625 | 24 | 946256 | 1.0669 | 0.8170 | 0 |
| mnist | grouped_v_tensor | 0.0100 | 1 | 2.9756 | 2.3053 | 0.1562 | 24 | 946256 | 4.0949 | 0.6566 | 0 |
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
| mnist | sm3_lite_sketch_proxy | 0.0010 | 1 | 2.3070 | 2.2983 | 0.0625 | 6288 | 946256 | 0.0973 | 0.7738 | 0 |
| mnist | sm3_lite_sketch_proxy | 0.0030 | 1 | 2.3036 | 2.2859 | 0.1562 | 6288 | 946256 | 0.2905 | 0.7708 | 0 |
| mnist | sm3_lite_sketch_proxy | 0.0100 | 1 | 2.3145 | 2.2914 | 0.2188 | 6288 | 946256 | 0.9637 | 0.7610 | 0 |
| mnist | vonly_adamw | 0.0010 | 1 | 2.3050 | 2.2882 | 0.0938 | 473128 | 473128 | 0.2562 | 0.6013 | 0 |
| mnist | vonly_adamw | 0.0030 | 1 | 2.3037 | 2.2781 | 0.2188 | 473128 | 473128 | 0.7660 | 0.6009 | 0 |
| mnist | vonly_adamw | 0.0100 | 1 | 2.3760 | 2.3135 | 0.1875 | 473128 | 473128 | 2.5193 | 0.5479 | 0 |
| sklearn_digits | adafactor_factored_v_proxy | 0.0010 | 1 | 2.2870 | 2.2779 | 0.3125 | 2640 | 132176 | 0.1134 | 0.5636 | 0 |
| sklearn_digits | adafactor_factored_v_proxy | 0.0030 | 1 | 2.2824 | 2.2551 | 0.3750 | 2640 | 132176 | 0.3358 | 0.5658 | 0 |
| sklearn_digits | adafactor_factored_v_proxy | 0.0100 | 1 | 2.2738 | 2.1730 | 0.3438 | 2640 | 132176 | 1.1146 | 0.5824 | 0 |
| sklearn_digits | adamw | 0.0010 | 1 | 2.2876 | 2.2809 | 0.3750 | 132176 | 132176 | 0.0958 | 0.4996 | 0 |
| sklearn_digits | adamw | 0.0030 | 1 | 2.2843 | 2.2659 | 0.2500 | 132176 | 132176 | 0.2825 | 0.4883 | 0 |
| sklearn_digits | adamw | 0.0100 | 1 | 2.2782 | 2.2309 | 0.1562 | 132176 | 132176 | 0.9144 | 0.4534 | 0 |
| sklearn_digits | grouped_v_row_channel | 0.0010 | 1 | 2.2867 | 2.2757 | 0.3438 | 820 | 132176 | 0.1143 | 0.7104 | 0 |
| sklearn_digits | grouped_v_row_channel | 0.0030 | 1 | 2.2822 | 2.2507 | 0.3125 | 820 | 132176 | 0.3378 | 0.7100 | 0 |
| sklearn_digits | grouped_v_row_channel | 0.0100 | 1 | 2.2780 | 2.1743 | 0.3125 | 820 | 132176 | 1.1567 | 0.7081 | 0 |
| sklearn_digits | grouped_v_tensor | 0.0010 | 1 | 2.2867 | 2.2746 | 0.4375 | 24 | 132176 | 0.1211 | 0.7926 | 0 |
| sklearn_digits | grouped_v_tensor | 0.0030 | 1 | 2.2833 | 2.2527 | 0.2188 | 24 | 132176 | 0.3627 | 0.7911 | 0 |
| sklearn_digits | grouped_v_tensor | 0.0100 | 1 | 2.2863 | 2.2128 | 0.0938 | 24 | 132176 | 1.2829 | 0.7670 | 0 |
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
| sklearn_digits | sm3_lite_sketch_proxy | 0.0010 | 1 | 2.2884 | 2.2841 | 0.2500 | 2640 | 132176 | 0.0462 | 0.7024 | 0 |
| sklearn_digits | sm3_lite_sketch_proxy | 0.0030 | 1 | 2.2861 | 2.2738 | 0.4062 | 2640 | 132176 | 0.1357 | 0.7085 | 0 |
| sklearn_digits | sm3_lite_sketch_proxy | 0.0100 | 1 | 2.2807 | 2.2431 | 0.3125 | 2640 | 132176 | 0.4407 | 0.7140 | 0 |
| sklearn_digits | vonly_adamw | 0.0010 | 1 | 2.2876 | 2.2800 | 0.3125 | 66088 | 66088 | 0.1033 | 0.5410 | 0 |
| sklearn_digits | vonly_adamw | 0.0030 | 1 | 2.2843 | 2.2618 | 0.4062 | 66088 | 66088 | 0.3033 | 0.5450 | 0 |
| sklearn_digits | vonly_adamw | 0.0100 | 1 | 2.2782 | 2.2080 | 0.3125 | 66088 | 66088 | 0.9796 | 0.5582 | 0 |

## Skipped Or Failed Tasks
- None.

## Recommendation And Limitations
Promote only to a larger confirmation run; this is short-horizon small-model evidence.
- Same-byte control handling is local to this proxy set; it is not a claim against faithful Adafactor, SM3, bitsandbytes 8-bit optimizers, Adam-mini, or Lion.
- The model is a small MLP and the run is early-step CPU evidence, not convergence evidence.
- LR grids are compact and independently tuned only over three learning rates per family with fixed weight decay.
- CUDA and distributed behavior were not validated unless `--device cuda` was explicitly used.

