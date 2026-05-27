# C18 Memory-Efficient State Pareto Probe

## Summary
Run ID: `C18_memory_efficient_state_pareto_20260501T035400Z`. Manager-encoded gate recommendation: **promote**. Team-lead decision: **revise/confirm before promotion**. Gate pass count `2` / `2` tasks, but the passing evidence is task-dependent and not a single stable optimizer claim.

Team-lead note: the useful finding is a local proxy Pareto frontier, not "v-only wins" or "beats Adafactor/SM3/Adam-mini." The best low-state method differs by task: Nesterov on Fashion-MNIST, v-only AdamW on MNIST, and Adafactor-like proxy on sklearn digits. The sklearn v-only pass is brittle because its accuracy is worse than AdamW by about `0.65` pp and lower-byte proxy methods dominate or match it on that task. The next gate should tighten same-or-lower-byte dominance and run a C18b confirmation over the small candidate set.

## Changed Paths
- `/workspace/research/cycle-memory-efficient-state-pareto/memory_efficient_state_pareto.py`
- `/workspace/research/cycle-memory-efficient-state-pareto/C18_smoke.md`
- `/workspace/research/cycle-memory-efficient-state-pareto/artifacts/C18_memory_efficient_state_pareto_20260501T035400Z/`
- `/workspace/reports/C18_memory_efficient_state_pareto.md`

## Method
- Tasks: cached sklearn digits, `/data/vision/mnist`, `/data/vision/fashion_mnist`.
- MNIST/Fashion-MNIST were loaded with `datasets.load_from_disk` and `image`/`label` columns.
- Seeds: `0,1,2`; steps `80`; early loss AUC through step `30`; eval every `10`; batch `128`.
- Compact LR grids: adaptive/proxy `0.001,0.003,0.01`; SGD/Nesterov `0.03,0.1,0.3`; Lion-like `0.0003,0.001,0.003`; weight decay fixed at `0.01`.
- Proxies are labeled: `adafactor_factored_v_proxy`, `sm3_lite_sketch_proxy`, `quantized_v_proxy`, and `lion_sign_proxy` are not faithful library reproductions.
- State accounting excludes parameters and scalar step counters. Persistent state bytes and transient workspace upper bounds are reported separately.
- Device: `cpu`; torch threads `2`; elapsed `21.74` sec; max RSS `890.1` MB; max CUDA `0.0000` GB.

## Commands
```bash
uv run --with torch --with scikit-learn --with numpy --with datasets python -m py_compile /workspace/research/cycle-memory-efficient-state-pareto/memory_efficient_state_pareto.py
uv run --with torch --with scikit-learn --with numpy --with datasets python /workspace/research/cycle-memory-efficient-state-pareto/memory_efficient_state_pareto.py --seeds 0 --steps 2 --early-steps 1 --eval-every 1 --batch-size 32 --image-train-size 64 --image-eval-size 32 --digits-train-size 64 --digits-eval-size 32 --run-id C18_smoke_gate_fix_20260501T000000Z --report-path /workspace/research/cycle-memory-efficient-state-pareto/C18_smoke.md
uv run --with torch --with scikit-learn --with numpy --with datasets python /workspace/research/cycle-memory-efficient-state-pareto/memory_efficient_state_pareto.py --seeds 0,1,2 --steps 80 --early-steps 30 --eval-every 10 --batch-size 128 --image-train-size 2048 --image-eval-size 512 --digits-train-size 1400 --digits-eval-size 360 --run-id C18_memory_efficient_state_pareto_20260501T035400Z --report-path /workspace/reports/C18_memory_efficient_state_pareto.md
```

## Artifacts
- summary_json: `/workspace/research/cycle-memory-efficient-state-pareto/artifacts/C18_memory_efficient_state_pareto_20260501T035400Z/C18_memory_efficient_state_pareto_20260501T035400Z_summary.json` (5879 bytes)
- best_csv: `/workspace/research/cycle-memory-efficient-state-pareto/artifacts/C18_memory_efficient_state_pareto_20260501T035400Z/C18_memory_efficient_state_pareto_20260501T035400Z_best.csv` (8792 bytes)
- config_csv: `/workspace/research/cycle-memory-efficient-state-pareto/artifacts/C18_memory_efficient_state_pareto_20260501T035400Z/C18_memory_efficient_state_pareto_20260501T035400Z_config.csv` (21256 bytes)
- frontier_csv: `/workspace/research/cycle-memory-efficient-state-pareto/artifacts/C18_memory_efficient_state_pareto_20260501T035400Z/C18_memory_efficient_state_pareto_20260501T035400Z_frontier.csv` (4559 bytes)
- seed_csv: `/workspace/research/cycle-memory-efficient-state-pareto/artifacts/C18_memory_efficient_state_pareto_20260501T035400Z/C18_memory_efficient_state_pareto_20260501T035400Z_seed.csv` (73335 bytes)
- steps_csv: `/workspace/research/cycle-memory-efficient-state-pareto/artifacts/C18_memory_efficient_state_pareto_20260501T035400Z/C18_memory_efficient_state_pareto_20260501T035400Z_steps.csv` (3770102 bytes)
- jsonl_log: `/workspace/research/cycle-memory-efficient-state-pareto/artifacts/C18_memory_efficient_state_pareto_20260501T035400Z/C18_memory_efficient_state_pareto_20260501T035400Z.jsonl` (140371 bytes)

## Best By Task And Optimizer
| task | optimizer | loss lr | early AUC | final loss | final acc | acc lr | best acc | persistent bytes | transient upper | saving vs AdamW | wall sec | nonfinite |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fashion_mnist | adafactor_factored_v_proxy | 0.0030 | 1.3151 | 0.6924 | 0.7454 | 0.0030 | 0.7454 | 6288 | 946256 | 0.9934 | 0.0842 | 0 |
| fashion_mnist | adamw | 0.0100 | 1.1444 | 0.6264 | 0.7734 | 0.0100 | 0.7734 | 946256 | 946256 | 0.0000 | 0.0758 | 0 |
| fashion_mnist | grouped_v_row_channel | 0.0030 | 1.5663 | 0.7373 | 0.7174 | 0.0010 | 0.7240 | 1076 | 946256 | 0.9989 | 0.0706 | 0 |
| fashion_mnist | grouped_v_tensor | 0.0030 | 1.6071 | 0.7708 | 0.7070 | 0.0030 | 0.7070 | 24 | 946256 | 1.0000 | 0.0688 | 0 |
| fashion_mnist | lion_sign_proxy | 0.0030 | 1.2716 | 0.6703 | 0.7799 | 0.0030 | 0.7799 | 473128 | 473128 | 0.5000 | 0.0673 | 0 |
| fashion_mnist | nesterov | 0.1000 | 1.4803 | 0.6222 | 0.7852 | 0.1000 | 0.7852 | 473128 | 473128 | 0.5000 | 0.0640 | 0 |
| fashion_mnist | quantized_v_proxy | 0.0010 | 1.4286 | 0.6963 | 0.7572 | 0.0010 | 0.7572 | 118770 | 946256 | 0.8745 | 0.2016 | 0 |
| fashion_mnist | sgd_momentum | 0.1000 | 1.5963 | 0.6684 | 0.7572 | 0.1000 | 0.7572 | 473128 | 473128 | 0.5000 | 0.0631 | 0 |
| fashion_mnist | sm3_lite_sketch_proxy | 0.0100 | 1.3616 | 0.7059 | 0.7409 | 0.0100 | 0.7409 | 6288 | 946256 | 0.9934 | 0.0747 | 0 |
| fashion_mnist | vonly_adamw | 0.0030 | 1.3618 | 0.7013 | 0.7474 | 0.0030 | 0.7474 | 473128 | 473128 | 0.5000 | 0.0708 | 0 |
| mnist | adafactor_factored_v_proxy | 0.0100 | 1.0928 | 0.4158 | 0.8704 | 0.0030 | 0.8724 | 6288 | 946256 | 0.9934 | 0.0875 | 0 |
| mnist | adamw | 0.0030 | 1.0753 | 0.3624 | 0.8848 | 0.0100 | 0.8971 | 946256 | 946256 | 0.0000 | 0.0783 | 0 |
| mnist | grouped_v_row_channel | 0.0030 | 1.2091 | 0.4476 | 0.8587 | 0.0030 | 0.8587 | 1076 | 946256 | 0.9989 | 0.0708 | 0 |
| mnist | grouped_v_tensor | 0.0010 | 1.3998 | 0.5182 | 0.8464 | 0.0010 | 0.8464 | 24 | 946256 | 1.0000 | 0.0696 | 0 |
| mnist | lion_sign_proxy | 0.0030 | 1.0714 | 0.5097 | 0.8919 | 0.0030 | 0.8919 | 473128 | 473128 | 0.5000 | 0.0671 | 0 |
| mnist | nesterov | 0.1000 | 1.5219 | 0.3727 | 0.8822 | 0.1000 | 0.8822 | 473128 | 473128 | 0.5000 | 0.0644 | 0 |
| mnist | quantized_v_proxy | 0.0010 | 1.4749 | 0.4521 | 0.8639 | 0.0010 | 0.8639 | 118770 | 946256 | 0.8745 | 0.2069 | 0 |
| mnist | sgd_momentum | 0.1000 | 1.6696 | 0.4134 | 0.8698 | 0.3000 | 0.8750 | 473128 | 473128 | 0.5000 | 0.0629 | 0 |
| mnist | sm3_lite_sketch_proxy | 0.0100 | 1.1483 | 0.4342 | 0.8665 | 0.0100 | 0.8665 | 6288 | 946256 | 0.9934 | 0.0781 | 0 |
| mnist | vonly_adamw | 0.0100 | 1.3436 | 0.3152 | 0.8958 | 0.0100 | 0.8958 | 473128 | 473128 | 0.5000 | 0.0751 | 0 |
| sklearn_digits | adafactor_factored_v_proxy | 0.0100 | 1.0528 | 0.1460 | 0.9508 | 0.0100 | 0.9508 | 2640 | 132176 | 0.9800 | 0.0446 | 0 |
| sklearn_digits | adamw | 0.0100 | 0.8367 | 0.1680 | 0.9489 | 0.0100 | 0.9489 | 132176 | 132176 | 0.0000 | 0.0372 | 0 |
| sklearn_digits | grouped_v_row_channel | 0.0100 | 1.2044 | 0.2012 | 0.9304 | 0.0100 | 0.9304 | 820 | 132176 | 0.9938 | 0.0362 | 0 |
| sklearn_digits | grouped_v_tensor | 0.0030 | 1.4388 | 0.2767 | 0.9155 | 0.0030 | 0.9155 | 24 | 132176 | 0.9998 | 0.0346 | 0 |
| sklearn_digits | lion_sign_proxy | 0.0030 | 1.4131 | 0.3041 | 0.9285 | 0.0030 | 0.9285 | 66088 | 66088 | 0.5000 | 0.0329 | 0 |
| sklearn_digits | nesterov | 0.1000 | 1.7761 | 0.1810 | 0.9396 | 0.1000 | 0.9396 | 66088 | 66088 | 0.5000 | 0.0309 | 0 |
| sklearn_digits | quantized_v_proxy | 0.0100 | 1.2002 | 0.1780 | 0.9526 | 0.0100 | 0.9526 | 16618 | 132176 | 0.8743 | 0.0694 | 0 |
| sklearn_digits | sgd_momentum | 0.1000 | 1.8576 | 0.1884 | 0.9452 | 0.1000 | 0.9452 | 66088 | 66088 | 0.5000 | 0.0299 | 0 |
| sklearn_digits | sm3_lite_sketch_proxy | 0.0100 | 1.3009 | 0.2441 | 0.9331 | 0.0100 | 0.9331 | 2640 | 132176 | 0.9800 | 0.0383 | 0 |
| sklearn_digits | vonly_adamw | 0.0100 | 1.1935 | 0.1641 | 0.9424 | 0.0100 | 0.9424 | 66088 | 66088 | 0.5000 | 0.0342 | 0 |

## Pareto Frontier
| task | optimizer | frontier loss | frontier acc | final loss | best acc | persistent bytes | transient upper |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fashion_mnist | grouped_v_tensor | True | True | 0.7708 | 0.7070 | 24 | 946256 |
| fashion_mnist | grouped_v_row_channel | True | True | 0.7373 | 0.7240 | 1076 | 946256 |
| fashion_mnist | adafactor_factored_v_proxy | True | True | 0.6924 | 0.7454 | 6288 | 946256 |
| fashion_mnist | quantized_v_proxy | False | True | 0.6963 | 0.7572 | 118770 | 946256 |
| fashion_mnist | nesterov | True | True | 0.6222 | 0.7852 | 473128 | 473128 |
| mnist | grouped_v_tensor | True | True | 0.5182 | 0.8464 | 24 | 946256 |
| mnist | grouped_v_row_channel | True | True | 0.4476 | 0.8587 | 1076 | 946256 |
| mnist | adafactor_factored_v_proxy | True | True | 0.4158 | 0.8724 | 6288 | 946256 |
| mnist | vonly_adamw | True | True | 0.3152 | 0.8958 | 473128 | 473128 |
| mnist | adamw | False | True | 0.3624 | 0.8971 | 946256 | 946256 |
| sklearn_digits | grouped_v_tensor | True | True | 0.2767 | 0.9155 | 24 | 132176 |
| sklearn_digits | grouped_v_row_channel | True | True | 0.2012 | 0.9304 | 820 | 132176 |
| sklearn_digits | adafactor_factored_v_proxy | True | True | 0.1460 | 0.9508 | 2640 | 132176 |
| sklearn_digits | quantized_v_proxy | False | True | 0.1780 | 0.9526 | 16618 | 132176 |

## Gate Assessment
```json
{
  "method_assessments": [
    {
      "optimizer": "adafactor_factored_v_proxy",
      "pass": false,
      "pass_count": 1,
      "tasks": [
        "sklearn_digits"
      ]
    },
    {
      "optimizer": "nesterov",
      "pass": false,
      "pass_count": 1,
      "tasks": [
        "fashion_mnist"
      ]
    },
    {
      "optimizer": "quantized_v_proxy",
      "pass": false,
      "pass_count": 1,
      "tasks": [
        "sklearn_digits"
      ]
    },
    {
      "optimizer": "sgd_momentum",
      "pass": false,
      "pass_count": 1,
      "tasks": [
        "sklearn_digits"
      ]
    },
    {
      "optimizer": "vonly_adamw",
      "pass": true,
      "pass_count": 2,
      "tasks": [
        "mnist",
        "sklearn_digits"
      ]
    }
  ],
  "pass_count": 2,
  "promoted_methods": [
    "vonly_adamw"
  ],
  "recommendation": "promote",
  "required_pass_count": 2,
  "rule": "promote only if a non-AdamW method is within 1% final loss or 0.5 pp accuracy of tuned AdamW on at least 2/3 tasks while saving >=50% persistent state and beating same-byte controls",
  "task_assessments": [
    {
      "adamw_final_acc": 0.7734375,
      "adamw_final_loss": 0.6263809204101562,
      "adamw_state_bytes": 946256,
      "best_candidate": {
        "acc_gap_vs_adamw": 0.01171875,
        "beats_same_byte_controls": true,
        "best_same_byte_control_acc": 0.7799479166666666,
        "best_same_byte_control_loss": 0.6683794458707174,
        "final_acc": 0.78515625,
        "final_loss": 0.6222025553385416,
        "loss_gap_vs_adamw": -0.006670645505738926,
        "optimizer": "nesterov",
        "pass": true,
        "quality_ok": true,
        "state_bytes_persistent": 473128,
        "state_ok": true,
        "state_saving_vs_adamw": 0.5
      },
      "pass": true,
      "passing_optimizers": [
        "nesterov"
      ],
      "task": "fashion_mnist"
    },
    {
      "adamw_final_acc": 0.8971354166666666,
      "adamw_final_loss": 0.36238304773966473,
      "adamw_state_bytes": 946256,
      "best_candidate": {
        "acc_gap_vs_adamw": -0.0013020833333332593,
        "beats_same_byte_controls": true,
        "best_same_byte_control_acc": 0.8919270833333334,
        "best_same_byte_control_loss": 0.3726547062397003,
        "final_acc": 0.8958333333333334,
        "final_loss": 0.31519079208374023,
        "loss_gap_vs_adamw": -0.13022754775722103,
        "optimizer": "vonly_adamw",
        "pass": true,
        "quality_ok": true,
        "state_bytes_persistent": 473128,
        "state_ok": true,
        "state_saving_vs_adamw": 0.5
      },
      "pass": true,
      "passing_optimizers": [
        "vonly_adamw"
      ],
      "task": "mnist"
    },
    {
      "adamw_final_acc": 0.9489322191272053,
      "adamw_final_loss": 0.16796117727692303,
      "adamw_state_bytes": 132176,
      "best_candidate": {
        "acc_gap_vs_adamw": 0.0018570102135561095,
        "beats_same_byte_controls": true,
        "best_same_byte_control_acc": 0.9331476323119778,
        "best_same_byte_control_loss": 0.24409720049816475,
        "final_acc": 0.9507892293407614,
        "final_loss": 0.14604522081692128,
        "loss_gap_vs_adamw": -0.1304822746262858,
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
        "quantized_v_proxy",
        "sgd_momentum",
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
| fashion_mnist | adafactor_factored_v_proxy | 0.0010 | 3 | 1.4207 | 0.7405 | 0.7370 | 6288 | 946256 | 0.3286 | 0.4598 | 0 |
| fashion_mnist | adafactor_factored_v_proxy | 0.0030 | 3 | 1.3151 | 0.6924 | 0.7454 | 6288 | 946256 | 0.8511 | 0.4230 | 0 |
| fashion_mnist | adafactor_factored_v_proxy | 0.0100 | 3 | 1.7606 | 0.7669 | 0.7096 | 6288 | 946256 | 1.7741 | 0.3905 | 0 |
| fashion_mnist | adamw | 0.0010 | 3 | 1.5146 | 0.6861 | 0.7487 | 946256 | 946256 | 0.1307 | 0.2123 | 0 |
| fashion_mnist | adamw | 0.0030 | 3 | 1.2057 | 0.6532 | 0.7676 | 946256 | 946256 | 0.2637 | 0.1429 | 0 |
| fashion_mnist | adamw | 0.0100 | 3 | 1.1444 | 0.6264 | 0.7734 | 946256 | 946256 | 0.6261 | 0.1330 | 0 |
| fashion_mnist | grouped_v_row_channel | 0.0010 | 3 | 1.4282 | 0.7719 | 0.7240 | 1076 | 946256 | 0.3445 | 0.5343 | 0 |
| fashion_mnist | grouped_v_row_channel | 0.0030 | 3 | 1.5663 | 0.7373 | 0.7174 | 1076 | 946256 | 0.8097 | 0.5182 | 0 |
| fashion_mnist | grouped_v_row_channel | 0.0100 | 3 | 1.8374 | 1.0273 | 0.5951 | 1076 | 946256 | 1.4976 | 0.5138 | 0 |
| fashion_mnist | grouped_v_tensor | 0.0010 | 3 | 1.4797 | 0.8069 | 0.7057 | 24 | 946256 | 0.3424 | 0.5422 | 0 |
| fashion_mnist | grouped_v_tensor | 0.0030 | 3 | 1.6071 | 0.7708 | 0.7070 | 24 | 946256 | 0.8515 | 0.5177 | 0 |
| fashion_mnist | grouped_v_tensor | 0.0100 | 3 | 2.0581 | 1.6281 | 0.3503 | 24 | 946256 | 1.9731 | 0.4642 | 0 |
| fashion_mnist | lion_sign_proxy | 0.0003 | 3 | 2.0024 | 0.8475 | 0.6680 | 473128 | 473128 | 0.1018 | 0.3375 | 0 |
| fashion_mnist | lion_sign_proxy | 0.0010 | 3 | 1.4276 | 0.7438 | 0.7493 | 473128 | 473128 | 0.3384 | 0.2550 | 0 |
| fashion_mnist | lion_sign_proxy | 0.0030 | 3 | 1.2716 | 0.6703 | 0.7799 | 473128 | 473128 | 1.0131 | 0.2099 | 0 |
| fashion_mnist | nesterov | 0.0300 | 3 | 1.9289 | 0.7218 | 0.7428 | 473128 | 473128 | 0.1001 | 0.8053 | 0 |
| fashion_mnist | nesterov | 0.1000 | 3 | 1.4803 | 0.6222 | 0.7852 | 473128 | 473128 | 0.2493 | 0.8102 | 0 |
| fashion_mnist | nesterov | 0.3000 | 3 | 2.1931 | 1.3107 | 0.5189 | 473128 | 473128 | 1.2136 | 0.6504 | 0 |
| fashion_mnist | quantized_v_proxy | 0.0010 | 3 | 1.4286 | 0.6963 | 0.7572 | 118770 | 946256 | 0.6426 | 0.3049 | 0 |
| fashion_mnist | quantized_v_proxy | 0.0030 | 3 | 1.3376 | 0.7202 | 0.7565 | 118770 | 946256 | 1.6372 | 0.2911 | 0 |
| fashion_mnist | quantized_v_proxy | 0.0100 | 3 | 1.7516 | 4.3142 | 0.4987 | 118770 | 946256 | 3.1634 | 0.2843 | 0 |
| fashion_mnist | sgd_momentum | 0.0300 | 3 | 1.9863 | 0.7637 | 0.7135 | 473128 | 473128 | 0.0905 | 0.5554 | 0 |
| fashion_mnist | sgd_momentum | 0.1000 | 3 | 1.5963 | 0.6684 | 0.7572 | 473128 | 473128 | 0.2192 | 0.4968 | 0 |
| fashion_mnist | sgd_momentum | 0.3000 | 3 | 1.8902 | 0.9682 | 0.6471 | 473128 | 473128 | 0.8474 | 0.4525 | 0 |
| fashion_mnist | sm3_lite_sketch_proxy | 0.0010 | 3 | 1.8883 | 0.9252 | 0.6725 | 6288 | 946256 | 0.0873 | 0.6081 | 0 |
| fashion_mnist | sm3_lite_sketch_proxy | 0.0030 | 3 | 1.4293 | 0.7582 | 0.7331 | 6288 | 946256 | 0.2480 | 0.5027 | 0 |
| fashion_mnist | sm3_lite_sketch_proxy | 0.0100 | 3 | 1.3616 | 0.7059 | 0.7409 | 6288 | 946256 | 0.5492 | 0.4384 | 0 |
| fashion_mnist | vonly_adamw | 0.0010 | 3 | 1.4368 | 0.7254 | 0.7454 | 473128 | 473128 | 0.3546 | 0.4736 | 0 |
| fashion_mnist | vonly_adamw | 0.0030 | 3 | 1.3618 | 0.7013 | 0.7474 | 473128 | 473128 | 0.8383 | 0.4281 | 0 |
| fashion_mnist | vonly_adamw | 0.0100 | 3 | 1.6256 | 0.7753 | 0.7168 | 473128 | 473128 | 1.5476 | 0.4163 | 0 |
| mnist | adafactor_factored_v_proxy | 0.0010 | 3 | 1.4800 | 0.4481 | 0.8665 | 6288 | 946256 | 0.3188 | 0.5017 | 0 |
| mnist | adafactor_factored_v_proxy | 0.0030 | 3 | 1.0978 | 0.4326 | 0.8724 | 6288 | 946256 | 0.8653 | 0.4800 | 0 |
| mnist | adafactor_factored_v_proxy | 0.0100 | 3 | 1.0928 | 0.4158 | 0.8704 | 6288 | 946256 | 2.3967 | 0.4511 | 0 |
| mnist | adamw | 0.0010 | 3 | 1.6878 | 0.4214 | 0.8659 | 946256 | 946256 | 0.1376 | 0.3007 | 0 |
| mnist | adamw | 0.0030 | 3 | 1.0753 | 0.3624 | 0.8848 | 946256 | 946256 | 0.2822 | 0.1966 | 0 |
| mnist | adamw | 0.0100 | 3 | 0.9209 | 0.3693 | 0.8971 | 946256 | 946256 | 0.6514 | 0.1778 | 0 |
| mnist | grouped_v_row_channel | 0.0010 | 3 | 1.3266 | 0.4983 | 0.8542 | 1076 | 946256 | 0.3526 | 0.5680 | 0 |
| mnist | grouped_v_row_channel | 0.0030 | 3 | 1.2091 | 0.4476 | 0.8587 | 1076 | 946256 | 0.8928 | 0.5641 | 0 |
| mnist | grouped_v_row_channel | 0.0100 | 3 | 1.7017 | 0.5933 | 0.8281 | 1076 | 946256 | 1.9099 | 0.5289 | 0 |
| mnist | grouped_v_tensor | 0.0010 | 3 | 1.3998 | 0.5182 | 0.8464 | 24 | 946256 | 0.3535 | 0.5918 | 0 |
| mnist | grouped_v_tensor | 0.0030 | 3 | 1.3211 | 0.5366 | 0.8405 | 24 | 946256 | 0.9160 | 0.5785 | 0 |
| mnist | grouped_v_tensor | 0.0100 | 3 | 2.1614 | 1.6970 | 0.3815 | 24 | 946256 | 2.6211 | 0.5314 | 0 |
| mnist | lion_sign_proxy | 0.0003 | 3 | 2.1469 | 0.8655 | 0.7910 | 473128 | 473128 | 0.0914 | 0.4057 | 0 |
| mnist | lion_sign_proxy | 0.0010 | 3 | 1.5597 | 0.5179 | 0.8757 | 473128 | 473128 | 0.3048 | 0.3107 | 0 |
| mnist | lion_sign_proxy | 0.0030 | 3 | 1.0714 | 0.5097 | 0.8919 | 473128 | 473128 | 0.9081 | 0.2839 | 0 |
| mnist | nesterov | 0.0300 | 3 | 2.1561 | 0.4998 | 0.8464 | 473128 | 473128 | 0.0884 | 0.7656 | 0 |
| mnist | nesterov | 0.1000 | 3 | 1.5219 | 0.3727 | 0.8822 | 473128 | 473128 | 0.2231 | 0.7676 | 0 |
| mnist | nesterov | 0.3000 | 3 | 2.2648 | 0.4617 | 0.8724 | 473128 | 473128 | 0.7720 | 0.7297 | 0 |
| mnist | quantized_v_proxy | 0.0010 | 3 | 1.4749 | 0.4521 | 0.8639 | 118770 | 946256 | 0.6462 | 0.3176 | 0 |
| mnist | quantized_v_proxy | 0.0030 | 3 | 1.1083 | 0.5236 | 0.8490 | 118770 | 946256 | 1.7308 | 0.2811 | 0 |
| mnist | quantized_v_proxy | 0.0100 | 3 | 1.3992 | 0.8835 | 0.8060 | 118770 | 946256 | 4.2169 | 0.3404 | 0 |
| mnist | sgd_momentum | 0.0300 | 3 | 2.1817 | 0.5213 | 0.8438 | 473128 | 473128 | 0.0860 | 0.6119 | 0 |
| mnist | sgd_momentum | 0.1000 | 3 | 1.6696 | 0.4134 | 0.8698 | 473128 | 473128 | 0.2216 | 0.5113 | 0 |
| mnist | sgd_momentum | 0.3000 | 3 | 1.4418 | 0.4379 | 0.8750 | 473128 | 473128 | 0.6375 | 0.4673 | 0 |
| mnist | sm3_lite_sketch_proxy | 0.0010 | 3 | 2.0848 | 0.9151 | 0.8079 | 6288 | 946256 | 0.0745 | 0.7278 | 0 |
| mnist | sm3_lite_sketch_proxy | 0.0030 | 3 | 1.4999 | 0.4897 | 0.8613 | 6288 | 946256 | 0.2055 | 0.6503 | 0 |
| mnist | sm3_lite_sketch_proxy | 0.0100 | 3 | 1.1483 | 0.4342 | 0.8665 | 6288 | 946256 | 0.5308 | 0.5954 | 0 |
| mnist | vonly_adamw | 0.0010 | 3 | 1.5000 | 0.4725 | 0.8594 | 473128 | 473128 | 0.3384 | 0.5437 | 0 |
| mnist | vonly_adamw | 0.0030 | 3 | 1.1355 | 0.3806 | 0.8828 | 473128 | 473128 | 0.8191 | 0.5159 | 0 |
| mnist | vonly_adamw | 0.0100 | 3 | 1.3436 | 0.3152 | 0.8958 | 473128 | 473128 | 1.8821 | 0.5288 | 0 |
| sklearn_digits | adafactor_factored_v_proxy | 0.0010 | 3 | 2.0356 | 0.4926 | 0.8969 | 2640 | 132176 | 0.1275 | 0.6697 | 0 |
| sklearn_digits | adafactor_factored_v_proxy | 0.0030 | 3 | 1.3611 | 0.2282 | 0.9331 | 2640 | 132176 | 0.3450 | 0.6860 | 0 |
| sklearn_digits | adafactor_factored_v_proxy | 0.0100 | 3 | 1.0528 | 0.1460 | 0.9508 | 2640 | 132176 | 0.8673 | 0.6600 | 0 |
| sklearn_digits | adamw | 0.0010 | 3 | 2.1253 | 0.5335 | 0.8793 | 132176 | 132176 | 0.0892 | 0.5291 | 0 |
| sklearn_digits | adamw | 0.0030 | 3 | 1.5374 | 0.1911 | 0.9406 | 132176 | 132176 | 0.1585 | 0.3526 | 0 |
| sklearn_digits | adamw | 0.0100 | 3 | 0.8367 | 0.1680 | 0.9489 | 132176 | 132176 | 0.2904 | 0.2750 | 0 |
| sklearn_digits | grouped_v_row_channel | 0.0010 | 3 | 1.8844 | 0.4026 | 0.9006 | 820 | 132176 | 0.1514 | 0.7678 | 0 |
| sklearn_digits | grouped_v_row_channel | 0.0030 | 3 | 1.3347 | 0.2429 | 0.9276 | 820 | 132176 | 0.3778 | 0.7580 | 0 |
| sklearn_digits | grouped_v_row_channel | 0.0100 | 3 | 1.2044 | 0.2012 | 0.9304 | 820 | 132176 | 0.9363 | 0.7237 | 0 |
| sklearn_digits | grouped_v_tensor | 0.0010 | 3 | 1.8397 | 0.4301 | 0.8914 | 24 | 132176 | 0.1563 | 0.8014 | 0 |
| sklearn_digits | grouped_v_tensor | 0.0030 | 3 | 1.4388 | 0.2767 | 0.9155 | 24 | 132176 | 0.3955 | 0.8103 | 0 |
| sklearn_digits | grouped_v_tensor | 0.0100 | 3 | 1.7752 | 0.3657 | 0.8849 | 24 | 132176 | 1.0400 | 0.8175 | 0 |
| sklearn_digits | lion_sign_proxy | 0.0003 | 3 | 2.2600 | 1.9084 | 0.6815 | 66088 | 66088 | 0.0363 | 0.4991 | 0 |
| sklearn_digits | lion_sign_proxy | 0.0010 | 3 | 2.0907 | 0.4900 | 0.8709 | 66088 | 66088 | 0.1211 | 0.4628 | 0 |
| sklearn_digits | lion_sign_proxy | 0.0030 | 3 | 1.4131 | 0.3041 | 0.9285 | 66088 | 66088 | 0.3617 | 0.4207 | 0 |
| sklearn_digits | nesterov | 0.0300 | 3 | 2.2330 | 0.4789 | 0.8774 | 66088 | 66088 | 0.0766 | 0.7994 | 0 |
| sklearn_digits | nesterov | 0.1000 | 3 | 1.7761 | 0.1810 | 0.9396 | 66088 | 66088 | 0.1855 | 0.7803 | 0 |
| sklearn_digits | nesterov | 0.3000 | 3 | 1.6328 | 0.2020 | 0.9396 | 66088 | 66088 | 0.6512 | 0.7154 | 0 |
| sklearn_digits | quantized_v_proxy | 0.0010 | 3 | 1.9487 | 0.4312 | 0.9090 | 16618 | 132176 | 0.2504 | 0.4353 | 0 |
| sklearn_digits | quantized_v_proxy | 0.0030 | 3 | 1.3675 | 0.2283 | 0.9406 | 16618 | 132176 | 0.6500 | 0.4090 | 0 |
| sklearn_digits | quantized_v_proxy | 0.0100 | 3 | 1.2002 | 0.1780 | 0.9526 | 16618 | 132176 | 1.9570 | 0.3331 | 0 |
| sklearn_digits | sgd_momentum | 0.0300 | 3 | 2.2407 | 0.5121 | 0.8654 | 66088 | 66088 | 0.0745 | 0.7231 | 0 |
| sklearn_digits | sgd_momentum | 0.1000 | 3 | 1.8576 | 0.1884 | 0.9452 | 66088 | 66088 | 0.1753 | 0.5363 | 0 |
| sklearn_digits | sgd_momentum | 0.3000 | 3 | 1.4814 | 0.2117 | 0.9322 | 66088 | 66088 | 0.4787 | 0.4855 | 0 |
| sklearn_digits | sm3_lite_sketch_proxy | 0.0010 | 3 | 2.2386 | 1.7331 | 0.7140 | 2640 | 132176 | 0.0369 | 0.7984 | 0 |
| sklearn_digits | sm3_lite_sketch_proxy | 0.0030 | 3 | 1.9767 | 0.5612 | 0.8830 | 2640 | 132176 | 0.1064 | 0.7785 | 0 |
| sklearn_digits | sm3_lite_sketch_proxy | 0.0100 | 3 | 1.3009 | 0.2441 | 0.9331 | 2640 | 132176 | 0.3028 | 0.7737 | 0 |
| sklearn_digits | vonly_adamw | 0.0010 | 3 | 1.9866 | 0.4429 | 0.9044 | 66088 | 66088 | 0.1629 | 0.6588 | 0 |
| sklearn_digits | vonly_adamw | 0.0030 | 3 | 1.3800 | 0.2248 | 0.9369 | 66088 | 66088 | 0.3833 | 0.6715 | 0 |
| sklearn_digits | vonly_adamw | 0.0100 | 3 | 1.1935 | 0.1641 | 0.9424 | 66088 | 66088 | 0.8712 | 0.6419 | 0 |

## Skipped Or Failed Tasks
- None.

## Negative And Null Findings
- No factored/sketch/grouped proxy cleared the 2/3-task promotion rule as a single method. `adafactor_factored_v_proxy`, `quantized_v_proxy`, `sgd_momentum`, and `nesterov` each passed only one task under the encoded gate.
- `sm3_lite_sketch_proxy`, `grouped_v_row_channel`, `grouped_v_tensor`, and `lion_sign_proxy` did not pass the gate on any task, though some remain on task-specific byte/quality frontiers.
- Fashion-MNIST did not support the promoted `vonly_adamw` method: AdamW loss `0.6264`/accuracy `0.7734`; v-only loss `0.7013`/accuracy `0.7474`.

## Recommendation And Limitations
Promote only to a larger confirmation run; this is short-horizon small-model evidence.
- Same-byte control handling is local to this proxy set; it is not a claim against faithful Adafactor, SM3, bitsandbytes 8-bit optimizers, Adam-mini, or Lion.
- The model is a small MLP and the run is early-step CPU evidence, not convergence evidence.
- LR grids are compact and independently tuned only over three learning rates per family with fixed weight decay.
- CUDA and distributed behavior were not validated unless `--device cuda` was explicitly used.
