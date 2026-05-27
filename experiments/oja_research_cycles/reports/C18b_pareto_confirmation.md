# C18b Stricter Memory-Efficient State Pareto Confirmation

## Summary
Run ID: `C18b_pareto_confirmation_20260501T000000Z`. Recommendation: **stop**. Best same-method pass count `0` / `2` tasks; task pass count `0` / `3`.

## Changed Paths
- `/workspace/research/cycle-memory-efficient-state-pareto/memory_efficient_state_pareto.py`
- `/workspace/research/cycle-memory-efficient-state-pareto/C18b_smoke.md`
- `/workspace/research/cycle-memory-efficient-state-pareto/artifacts/C18b_smoke_20260501T000000Z/`
- `/workspace/research/cycle-memory-efficient-state-pareto/artifacts/C18b_pareto_confirmation_20260501T000000Z/`
- `/workspace/reports/C18b_pareto_confirmation.md`

## Method
- Tasks: cached sklearn digits, `/data/vision/mnist`, `/data/vision/fashion_mnist`.
- MNIST/Fashion-MNIST were loaded with `datasets.load_from_disk` and `image`/`label` columns.
- Seeds: `0,1,2,3,4,5,6,7,8,9`; steps `80`; early loss AUC through step `30`; eval every `10`; batch `128`.
- Candidate set: `adamw`, `vonly_adamw`, `adafactor_factored_v_proxy`, `quantized_v_proxy`, `nesterov`, `sgd_momentum`, `lion_sign_proxy`.
- Compact LR grids: adaptive/proxy `0.001,0.003,0.01`; SGD/Nesterov `0.03,0.1,0.3`; Lion-like `0.0003,0.001,0.003`; weight decay fixed at `0.01`.
- Proxies are labeled: `adafactor_factored_v_proxy`, `quantized_v_proxy`, and `lion_sign_proxy` are local proxies, not faithful library reproductions.
- Tightened gate: final loss must be within 1% and final accuracy within 0.5 percentage point of tuned AdamW, persistent state saving must be at least 50%, and the method/config must not be dominated by a same-or-lower-persistent-byte method on both loss and accuracy.
- State accounting excludes parameters and scalar step counters. Persistent state bytes and transient workspace upper bounds are reported separately.
- Device: `cpu`; torch threads `2`; elapsed `55.40` sec; max RSS `910.0` MB; max CUDA `0.0000` GB.

## Commands
```bash
uv run --with torch --with scikit-learn --with numpy --with datasets python -m py_compile /workspace/research/cycle-memory-efficient-state-pareto/memory_efficient_state_pareto.py
uv run --with torch --with scikit-learn --with numpy --with datasets python /workspace/research/cycle-memory-efficient-state-pareto/memory_efficient_state_pareto.py --seeds 0 --steps 2 --early-steps 1 --eval-every 1 --batch-size 32 --image-train-size 64 --image-eval-size 32 --digits-train-size 64 --digits-eval-size 32 --run-id C18b_smoke_20260501T000000Z --report-path /workspace/research/cycle-memory-efficient-state-pareto/C18b_smoke.md
uv run --with torch --with scikit-learn --with numpy --with datasets python /workspace/research/cycle-memory-efficient-state-pareto/memory_efficient_state_pareto.py --seeds 0,1,2,3,4,5,6,7,8,9 --steps 80 --early-steps 30 --eval-every 10 --batch-size 128 --image-train-size 2048 --image-eval-size 512 --digits-train-size 1400 --digits-eval-size 360 --run-id C18b_pareto_confirmation_20260501T000000Z --report-path /workspace/reports/C18b_pareto_confirmation.md
```

## Artifacts
- summary_json: `/workspace/research/cycle-memory-efficient-state-pareto/artifacts/C18b_pareto_confirmation_20260501T000000Z/C18b_pareto_confirmation_20260501T000000Z_summary.json` (48471 bytes)
- best_csv: `/workspace/research/cycle-memory-efficient-state-pareto/artifacts/C18b_pareto_confirmation_20260501T000000Z/C18b_pareto_confirmation_20260501T000000Z_best.csv` (6029 bytes)
- config_csv: `/workspace/research/cycle-memory-efficient-state-pareto/artifacts/C18b_pareto_confirmation_20260501T000000Z/C18b_pareto_confirmation_20260501T000000Z_config.csv` (14663 bytes)
- gate_csv: `/workspace/research/cycle-memory-efficient-state-pareto/artifacts/C18b_pareto_confirmation_20260501T000000Z/C18b_pareto_confirmation_20260501T000000Z_gate.csv` (12823 bytes)
- frontier_csv: `/workspace/research/cycle-memory-efficient-state-pareto/artifacts/C18b_pareto_confirmation_20260501T000000Z/C18b_pareto_confirmation_20260501T000000Z_frontier.csv` (4052 bytes)
- seed_csv: `/workspace/research/cycle-memory-efficient-state-pareto/artifacts/C18b_pareto_confirmation_20260501T000000Z/C18b_pareto_confirmation_20260501T000000Z_seed.csv` (170523 bytes)
- steps_csv: `/workspace/research/cycle-memory-efficient-state-pareto/artifacts/C18b_pareto_confirmation_20260501T000000Z/C18b_pareto_confirmation_20260501T000000Z_steps.csv` (8709646 bytes)
- jsonl_log: `/workspace/research/cycle-memory-efficient-state-pareto/artifacts/C18b_pareto_confirmation_20260501T000000Z/C18b_pareto_confirmation_20260501T000000Z.jsonl` (320179 bytes)

## Best By Task And Optimizer
| task | optimizer | loss lr | early AUC | final loss | final acc | acc lr | best acc | persistent bytes | transient upper | saving vs AdamW | wall sec | nonfinite |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fashion_mnist | adafactor_factored_v_proxy | 0.0030 | 1.3269 | 0.7309 | 0.7219 | 0.0030 | 0.7219 | 6288 | 946256 | 0.9934 | 0.0855 | 0 |
| fashion_mnist | adamw | 0.0100 | 1.1487 | 0.6152 | 0.7775 | 0.0100 | 0.7775 | 946256 | 946256 | 0.0000 | 0.0778 | 0 |
| fashion_mnist | lion_sign_proxy | 0.0030 | 1.2644 | 0.6535 | 0.7752 | 0.0030 | 0.7752 | 473128 | 473128 | 0.5000 | 0.0684 | 0 |
| fashion_mnist | nesterov | 0.1000 | 1.5001 | 0.6339 | 0.7689 | 0.1000 | 0.7689 | 473128 | 473128 | 0.5000 | 0.0651 | 0 |
| fashion_mnist | quantized_v_proxy | 0.0010 | 1.4468 | 0.7193 | 0.7307 | 0.0010 | 0.7307 | 118770 | 946256 | 0.8745 | 0.2085 | 0 |
| fashion_mnist | sgd_momentum | 0.1000 | 1.5992 | 0.6735 | 0.7508 | 0.1000 | 0.7508 | 473128 | 473128 | 0.5000 | 0.0638 | 0 |
| fashion_mnist | vonly_adamw | 0.0030 | 1.3762 | 0.7338 | 0.7244 | 0.0030 | 0.7244 | 473128 | 473128 | 0.5000 | 0.0718 | 0 |
| mnist | adafactor_factored_v_proxy | 0.0030 | 1.0868 | 0.3984 | 0.8818 | 0.0030 | 0.8818 | 6288 | 946256 | 0.9934 | 0.0880 | 0 |
| mnist | adamw | 0.0100 | 0.8927 | 0.3679 | 0.9012 | 0.0100 | 0.9012 | 946256 | 946256 | 0.0000 | 0.0796 | 0 |
| mnist | lion_sign_proxy | 0.0030 | 1.0569 | 0.5217 | 0.8945 | 0.0030 | 0.8945 | 473128 | 473128 | 0.5000 | 0.0683 | 0 |
| mnist | nesterov | 0.1000 | 1.5176 | 0.3773 | 0.8893 | 0.1000 | 0.8893 | 473128 | 473128 | 0.5000 | 0.0650 | 0 |
| mnist | quantized_v_proxy | 0.0010 | 1.4452 | 0.4389 | 0.8727 | 0.0010 | 0.8727 | 118770 | 946256 | 0.8745 | 0.2101 | 0 |
| mnist | sgd_momentum | 0.1000 | 1.6396 | 0.4331 | 0.8637 | 0.1000 | 0.8637 | 473128 | 473128 | 0.5000 | 0.0642 | 0 |
| mnist | vonly_adamw | 0.0100 | 1.3450 | 0.4159 | 0.8766 | 0.0100 | 0.8766 | 473128 | 473128 | 0.5000 | 0.0752 | 0 |
| sklearn_digits | adafactor_factored_v_proxy | 0.0100 | 1.0531 | 0.1780 | 0.9407 | 0.0100 | 0.9407 | 2640 | 132176 | 0.9800 | 0.0467 | 0 |
| sklearn_digits | adamw | 0.0100 | 0.8399 | 0.1521 | 0.9529 | 0.0100 | 0.9529 | 132176 | 132176 | 0.0000 | 0.0384 | 0 |
| sklearn_digits | lion_sign_proxy | 0.0030 | 1.4164 | 0.2781 | 0.9359 | 0.0030 | 0.9359 | 66088 | 66088 | 0.5000 | 0.0332 | 0 |
| sklearn_digits | nesterov | 0.1000 | 1.7959 | 0.1759 | 0.9476 | 0.1000 | 0.9476 | 66088 | 66088 | 0.5000 | 0.0311 | 0 |
| sklearn_digits | quantized_v_proxy | 0.0030 | 1.3517 | 0.2250 | 0.9384 | 0.0030 | 0.9384 | 16618 | 132176 | 0.8743 | 0.0726 | 0 |
| sklearn_digits | sgd_momentum | 0.1000 | 1.8764 | 0.2017 | 0.9412 | 0.1000 | 0.9412 | 66088 | 66088 | 0.5000 | 0.0302 | 0 |
| sklearn_digits | vonly_adamw | 0.0100 | 1.2407 | 0.1654 | 0.9451 | 0.0100 | 0.9451 | 66088 | 66088 | 0.5000 | 0.0355 | 0 |

## Pareto Frontier
| task | optimizer | frontier loss | frontier acc | final loss | best acc | persistent bytes | transient upper |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fashion_mnist | adafactor_factored_v_proxy | True | True | 0.7309 | 0.7219 | 6288 | 946256 |
| fashion_mnist | quantized_v_proxy | True | True | 0.7193 | 0.7307 | 118770 | 946256 |
| fashion_mnist | nesterov | True | False | 0.6339 | 0.7689 | 473128 | 473128 |
| fashion_mnist | lion_sign_proxy | False | True | 0.6535 | 0.7752 | 473128 | 473128 |
| fashion_mnist | adamw | True | True | 0.6152 | 0.7775 | 946256 | 946256 |
| mnist | adafactor_factored_v_proxy | True | True | 0.3984 | 0.8818 | 6288 | 946256 |
| mnist | nesterov | True | False | 0.3773 | 0.8893 | 473128 | 473128 |
| mnist | lion_sign_proxy | False | True | 0.5217 | 0.8945 | 473128 | 473128 |
| mnist | adamw | True | True | 0.3679 | 0.9012 | 946256 | 946256 |
| sklearn_digits | adafactor_factored_v_proxy | True | True | 0.1780 | 0.9407 | 2640 | 132176 |
| sklearn_digits | vonly_adamw | True | False | 0.1654 | 0.9451 | 66088 | 66088 |
| sklearn_digits | nesterov | False | True | 0.1759 | 0.9476 | 66088 | 66088 |
| sklearn_digits | adamw | True | True | 0.1521 | 0.9529 | 132176 | 132176 |

## Gate Assessment
```json
{
  "method_assessments": [],
  "pass_count": 0,
  "promoted_methods": [],
  "recommendation": "stop",
  "required_pass_count": 2,
  "rule": "promote only if the same non-AdamW method passes on at least 2/3 tasks; each method/task pass requires final loss within 1%, accuracy within 0.5 percentage point, >=50% persistent-byte saving, and no domination by any same-or-lower-persistent-byte method on both loss and accuracy",
  "task_assessments": [
    {
      "adamw_early_loss_auc": 1.1487302482128143,
      "adamw_early_loss_auc_lr": 0.01,
      "adamw_final_acc": 0.7775390625,
      "adamw_final_acc_lr": 0.01,
      "adamw_final_loss": 0.6152446091175079,
      "adamw_final_loss_lr": 0.01,
      "adamw_state_bytes": 946256,
      "best_candidate": {
        "acc_gap_vs_adamw": -0.008593750000000067,
        "acc_ok": false,
        "dominated_by": "",
        "early_auc_gap_vs_adamw": 0.30583640037689974,
        "early_auc_harm_gt_3pct": true,
        "early_loss_auc": 1.500053772330284,
        "final_acc": 0.7689453125,
        "final_loss": 0.6338871240615844,
        "loss_gap_vs_adamw": 0.03030098056578978,
        "loss_ok": false,
        "lr": 0.1,
        "n": 10,
        "not_dominated": true,
        "optimizer": "nesterov",
        "pass": false,
        "quality_ok": false,
        "state_bytes_persistent": 473128,
        "state_bytes_transient_upper": 473128,
        "state_ok": true,
        "state_saving_vs_adamw": 0.5,
        "task": "fashion_mnist"
      },
      "pass": false,
      "passing_optimizers": [],
      "task": "fashion_mnist"
    },
    {
      "adamw_early_loss_auc": 0.8927278851469357,
      "adamw_early_loss_auc_lr": 0.01,
      "adamw_final_acc": 0.901171875,
      "adamw_final_acc_lr": 0.01,
      "adamw_final_loss": 0.36785980463027956,
      "adamw_final_loss_lr": 0.01,
      "adamw_state_bytes": 946256,
      "best_candidate": {
        "acc_gap_vs_adamw": -0.011914062499999933,
        "acc_ok": false,
        "dominated_by": "",
        "early_auc_gap_vs_adamw": 0.6999735525864842,
        "early_auc_harm_gt_3pct": true,
        "early_loss_auc": 1.517613794406255,
        "final_acc": 0.8892578125,
        "final_loss": 0.37727909684181216,
        "loss_gap_vs_adamw": 0.025605657625462852,
        "loss_ok": false,
        "lr": 0.1,
        "n": 10,
        "not_dominated": true,
        "optimizer": "nesterov",
        "pass": false,
        "quality_ok": false,
        "state_bytes_persistent": 473128,
        "state_bytes_transient_upper": 473128,
        "state_ok": true,
        "state_saving_vs_adamw": 0.5,
        "task": "mnist"
      },
      "pass": false,
      "passing_optimizers": [],
      "task": "mnist"
    },
    {
      "adamw_early_loss_auc": 0.8398681785845602,
      "adamw_early_loss_auc_lr": 0.01,
      "adamw_final_acc": 0.9529247910863511,
      "adamw_final_acc_lr": 0.01,
      "adamw_final_loss": 0.1520602882406506,
      "adamw_final_loss_lr": 0.01,
      "adamw_state_bytes": 132176,
      "best_candidate": {
        "acc_gap_vs_adamw": -0.007799442896936015,
        "acc_ok": false,
        "dominated_by": "",
        "early_auc_gap_vs_adamw": 0.47722888713706757,
        "early_auc_harm_gt_3pct": true,
        "early_loss_auc": 1.2406775347923058,
        "final_acc": 0.9451253481894151,
        "final_loss": 0.16539127275472232,
        "loss_gap_vs_adamw": 0.08766907302565483,
        "loss_ok": false,
        "lr": 0.01,
        "n": 10,
        "not_dominated": true,
        "optimizer": "vonly_adamw",
        "pass": false,
        "quality_ok": false,
        "state_bytes_persistent": 66088,
        "state_bytes_transient_upper": 66088,
        "state_ok": true,
        "state_saving_vs_adamw": 0.5,
        "task": "sklearn_digits"
      },
      "pass": false,
      "passing_optimizers": [],
      "task": "sklearn_digits"
    }
  ],
  "task_pass_count": 0
}
```

## Tightened Gate Table
| task | optimizer | lr | loss | acc | early AUC | loss gap | acc gap | early AUC gap | bytes | saving | dominated by | pass |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| fashion_mnist | adafactor_factored_v_proxy | 0.0010 | 0.7509 | 0.7205 | 1.4358 | 0.2205 | -0.0570 | 0.2499 | 6288 | 0.9934 |  | False |
| fashion_mnist | adafactor_factored_v_proxy | 0.0030 | 0.7309 | 0.7219 | 1.3269 | 0.1880 | -0.0557 | 0.1551 | 6288 | 0.9934 |  | False |
| fashion_mnist | adafactor_factored_v_proxy | 0.0100 | 0.8551 | 0.6830 | 1.6448 | 0.3899 | -0.0945 | 0.4319 | 6288 | 0.9934 |  | False |
| fashion_mnist | lion_sign_proxy | 0.0003 | 0.8668 | 0.6641 | 2.0004 | 0.4088 | -0.1135 | 0.7414 | 473128 | 0.5000 | adafactor_factored_v_proxy@lr0.001 | False |
| fashion_mnist | lion_sign_proxy | 0.0010 | 0.7379 | 0.7408 | 1.4455 | 0.1993 | -0.0367 | 0.2583 | 473128 | 0.5000 | nesterov@lr0.1 | False |
| fashion_mnist | lion_sign_proxy | 0.0030 | 0.6535 | 0.7752 | 1.2644 | 0.0622 | -0.0023 | 0.1007 | 473128 | 0.5000 |  | False |
| fashion_mnist | nesterov | 0.0300 | 0.7362 | 0.7299 | 1.9104 | 0.1966 | -0.0477 | 0.6630 | 473128 | 0.5000 | lion_sign_proxy@lr0.003 | False |
| fashion_mnist | nesterov | 0.1000 | 0.6339 | 0.7689 | 1.5001 | 0.0303 | -0.0086 | 0.3058 | 473128 | 0.5000 |  | False |
| fashion_mnist | nesterov | 0.3000 | 1.6022 | 0.4391 | 2.2562 | 1.6042 | -0.3385 | 0.9641 | 473128 | 0.5000 | adafactor_factored_v_proxy@lr0.001 | False |
| fashion_mnist | quantized_v_proxy | 0.0010 | 0.7193 | 0.7307 | 1.4468 | 0.1691 | -0.0469 | 0.2595 | 118770 | 0.8745 |  | False |
| fashion_mnist | quantized_v_proxy | 0.0030 | 0.7828 | 0.7135 | 1.3608 | 0.2724 | -0.0641 | 0.1846 | 118770 | 0.8745 | adafactor_factored_v_proxy@lr0.001 | False |
| fashion_mnist | quantized_v_proxy | 0.0100 | 2.6823 | 0.5500 | 1.8705 | 3.3596 | -0.2275 | 0.6284 | 118770 | 0.8745 | adafactor_factored_v_proxy@lr0.001 | False |
| fashion_mnist | sgd_momentum | 0.0300 | 0.7856 | 0.7006 | 1.9684 | 0.2769 | -0.0770 | 0.7136 | 473128 | 0.5000 | adafactor_factored_v_proxy@lr0.001 | False |
| fashion_mnist | sgd_momentum | 0.1000 | 0.6735 | 0.7508 | 1.5992 | 0.0947 | -0.0268 | 0.3922 | 473128 | 0.5000 | lion_sign_proxy@lr0.003 | False |
| fashion_mnist | sgd_momentum | 0.3000 | 1.0753 | 0.6055 | 1.8273 | 0.7477 | -0.1721 | 0.5907 | 473128 | 0.5000 | adafactor_factored_v_proxy@lr0.001 | False |
| fashion_mnist | vonly_adamw | 0.0010 | 0.7425 | 0.7229 | 1.4589 | 0.2069 | -0.0547 | 0.2700 | 473128 | 0.5000 | lion_sign_proxy@lr0.001 | False |
| fashion_mnist | vonly_adamw | 0.0030 | 0.7338 | 0.7244 | 1.3762 | 0.1926 | -0.0531 | 0.1980 | 473128 | 0.5000 | lion_sign_proxy@lr0.003 | False |
| fashion_mnist | vonly_adamw | 0.0100 | 0.9402 | 0.6805 | 1.5365 | 0.5282 | -0.0971 | 0.3375 | 473128 | 0.5000 | adafactor_factored_v_proxy@lr0.001 | False |
| mnist | adafactor_factored_v_proxy | 0.0010 | 0.4348 | 0.8738 | 1.4473 | 0.1819 | -0.0273 | 0.6212 | 6288 | 0.9934 |  | False |
| mnist | adafactor_factored_v_proxy | 0.0030 | 0.3984 | 0.8818 | 1.0868 | 0.0829 | -0.0193 | 0.2174 | 6288 | 0.9934 |  | False |
| mnist | adafactor_factored_v_proxy | 0.0100 | 0.5069 | 0.8625 | 1.1846 | 0.3779 | -0.0387 | 0.3269 | 6288 | 0.9934 |  | False |
| mnist | lion_sign_proxy | 0.0003 | 0.8282 | 0.8043 | 2.1380 | 1.2514 | -0.0969 | 1.3949 | 473128 | 0.5000 | adafactor_factored_v_proxy@lr0.001 | False |
| mnist | lion_sign_proxy | 0.0010 | 0.5319 | 0.8760 | 1.5342 | 0.4459 | -0.0252 | 0.7186 | 473128 | 0.5000 | adafactor_factored_v_proxy@lr0.003 | False |
| mnist | lion_sign_proxy | 0.0030 | 0.5217 | 0.8945 | 1.0569 | 0.4181 | -0.0066 | 0.1839 | 473128 | 0.5000 |  | False |
| mnist | nesterov | 0.0300 | 0.4814 | 0.8527 | 2.1561 | 0.3086 | -0.0484 | 1.4151 | 473128 | 0.5000 | adafactor_factored_v_proxy@lr0.001 | False |
| mnist | nesterov | 0.1000 | 0.3773 | 0.8893 | 1.5176 | 0.0256 | -0.0119 | 0.7000 | 473128 | 0.5000 |  | False |
| mnist | nesterov | 0.3000 | 0.4251 | 0.8811 | 1.9022 | 0.1556 | -0.0201 | 1.1308 | 473128 | 0.5000 | adafactor_factored_v_proxy@lr0.003 | False |
| mnist | quantized_v_proxy | 0.0010 | 0.4389 | 0.8727 | 1.4452 | 0.1931 | -0.0285 | 0.6189 | 118770 | 0.8745 | adafactor_factored_v_proxy@lr0.001 | False |
| mnist | quantized_v_proxy | 0.0030 | 0.4941 | 0.8596 | 1.1221 | 0.3432 | -0.0416 | 0.2569 | 118770 | 0.8745 | adafactor_factored_v_proxy@lr0.001 | False |
| mnist | quantized_v_proxy | 0.0100 | 1.1338 | 0.8070 | 1.4257 | 2.0821 | -0.0941 | 0.5970 | 118770 | 0.8745 | adafactor_factored_v_proxy@lr0.001 | False |
| mnist | sgd_momentum | 0.0300 | 0.5172 | 0.8375 | 2.1813 | 0.4060 | -0.0637 | 1.4434 | 473128 | 0.5000 | adafactor_factored_v_proxy@lr0.001 | False |
| mnist | sgd_momentum | 0.1000 | 0.4331 | 0.8637 | 1.6396 | 0.1774 | -0.0375 | 0.8366 | 473128 | 0.5000 | adafactor_factored_v_proxy@lr0.003 | False |
| mnist | sgd_momentum | 0.3000 | 0.5255 | 0.8547 | 1.4212 | 0.4285 | -0.0465 | 0.5920 | 473128 | 0.5000 | adafactor_factored_v_proxy@lr0.001 | False |
| mnist | vonly_adamw | 0.0010 | 0.4497 | 0.8705 | 1.4641 | 0.2224 | -0.0307 | 0.6401 | 473128 | 0.5000 | adafactor_factored_v_proxy@lr0.001 | False |
| mnist | vonly_adamw | 0.0030 | 0.4223 | 0.8725 | 1.1403 | 0.1481 | -0.0287 | 0.2773 | 473128 | 0.5000 | adafactor_factored_v_proxy@lr0.003 | False |
| mnist | vonly_adamw | 0.0100 | 0.4159 | 0.8766 | 1.3450 | 0.1306 | -0.0246 | 0.5066 | 473128 | 0.5000 | adafactor_factored_v_proxy@lr0.003 | False |
| sklearn_digits | adafactor_factored_v_proxy | 0.0010 | 0.4957 | 0.9031 | 2.0364 | 2.2599 | -0.0499 | 1.4246 | 2640 | 0.9800 |  | False |
| sklearn_digits | adafactor_factored_v_proxy | 0.0030 | 0.2224 | 0.9343 | 1.3541 | 0.4629 | -0.0187 | 0.6123 | 2640 | 0.9800 |  | False |
| sklearn_digits | adafactor_factored_v_proxy | 0.0100 | 0.1780 | 0.9407 | 1.0531 | 0.1703 | -0.0123 | 0.2538 | 2640 | 0.9800 |  | False |
| sklearn_digits | lion_sign_proxy | 0.0003 | 1.9176 | 0.6897 | 2.2620 | 11.6106 | -0.2632 | 1.6932 | 66088 | 0.5000 | adafactor_factored_v_proxy@lr0.001 | False |
| sklearn_digits | lion_sign_proxy | 0.0010 | 0.4803 | 0.8866 | 2.0961 | 2.1584 | -0.0663 | 1.4957 | 66088 | 0.5000 | adafactor_factored_v_proxy@lr0.003 | False |
| sklearn_digits | lion_sign_proxy | 0.0030 | 0.2781 | 0.9359 | 1.4164 | 0.8289 | -0.0170 | 0.6865 | 66088 | 0.5000 | adafactor_factored_v_proxy@lr0.01 | False |
| sklearn_digits | nesterov | 0.0300 | 0.5112 | 0.8738 | 2.2355 | 2.3621 | -0.0791 | 1.6618 | 66088 | 0.5000 | adafactor_factored_v_proxy@lr0.001 | False |
| sklearn_digits | nesterov | 0.1000 | 0.1759 | 0.9476 | 1.7959 | 0.1568 | -0.0053 | 1.1383 | 66088 | 0.5000 |  | False |
| sklearn_digits | nesterov | 0.3000 | 0.2052 | 0.9443 | 1.6390 | 0.3492 | -0.0086 | 0.9515 | 66088 | 0.5000 | vonly_adamw@lr0.01 | False |
| sklearn_digits | quantized_v_proxy | 0.0010 | 0.4287 | 0.9095 | 1.9598 | 1.8191 | -0.0435 | 1.3335 | 16618 | 0.8743 | adafactor_factored_v_proxy@lr0.003 | False |
| sklearn_digits | quantized_v_proxy | 0.0030 | 0.2250 | 0.9384 | 1.3517 | 0.4795 | -0.0145 | 0.6094 | 16618 | 0.8743 | adafactor_factored_v_proxy@lr0.01 | False |
| sklearn_digits | quantized_v_proxy | 0.0100 | 0.3014 | 0.9142 | 1.2578 | 0.9823 | -0.0387 | 0.4977 | 16618 | 0.8743 | adafactor_factored_v_proxy@lr0.003 | False |
| sklearn_digits | sgd_momentum | 0.0300 | 0.5508 | 0.8613 | 2.2431 | 2.6223 | -0.0916 | 1.6708 | 66088 | 0.5000 | adafactor_factored_v_proxy@lr0.001 | False |
| sklearn_digits | sgd_momentum | 0.1000 | 0.2017 | 0.9412 | 1.8764 | 0.3266 | -0.0117 | 1.2342 | 66088 | 0.5000 | nesterov@lr0.1 | False |
| sklearn_digits | sgd_momentum | 0.3000 | 0.2213 | 0.9323 | 1.5099 | 0.4556 | -0.0206 | 0.7978 | 66088 | 0.5000 | adafactor_factored_v_proxy@lr0.01 | False |
| sklearn_digits | vonly_adamw | 0.0010 | 0.4481 | 0.9067 | 1.9978 | 1.9470 | -0.0462 | 1.3787 | 66088 | 0.5000 | adafactor_factored_v_proxy@lr0.003 | False |
| sklearn_digits | vonly_adamw | 0.0030 | 0.2235 | 0.9354 | 1.3699 | 0.4701 | -0.0175 | 0.6311 | 66088 | 0.5000 | adafactor_factored_v_proxy@lr0.01 | False |
| sklearn_digits | vonly_adamw | 0.0100 | 0.1654 | 0.9451 | 1.2407 | 0.0877 | -0.0078 | 0.4772 | 66088 | 0.5000 |  | False |

## Early AUC Flags
- `fashion_mnist` `adafactor_factored_v_proxy` lr `0.0010` early AUC harm `24.99%` versus AdamW.
- `fashion_mnist` `adafactor_factored_v_proxy` lr `0.0030` early AUC harm `15.51%` versus AdamW.
- `fashion_mnist` `adafactor_factored_v_proxy` lr `0.0100` early AUC harm `43.19%` versus AdamW.
- `fashion_mnist` `lion_sign_proxy` lr `0.0003` early AUC harm `74.14%` versus AdamW.
- `fashion_mnist` `lion_sign_proxy` lr `0.0010` early AUC harm `25.83%` versus AdamW.
- `fashion_mnist` `lion_sign_proxy` lr `0.0030` early AUC harm `10.07%` versus AdamW.
- `fashion_mnist` `nesterov` lr `0.0300` early AUC harm `66.30%` versus AdamW.
- `fashion_mnist` `nesterov` lr `0.1000` early AUC harm `30.58%` versus AdamW.
- `fashion_mnist` `nesterov` lr `0.3000` early AUC harm `96.41%` versus AdamW.
- `fashion_mnist` `quantized_v_proxy` lr `0.0010` early AUC harm `25.95%` versus AdamW.
- `fashion_mnist` `quantized_v_proxy` lr `0.0030` early AUC harm `18.46%` versus AdamW.
- `fashion_mnist` `quantized_v_proxy` lr `0.0100` early AUC harm `62.84%` versus AdamW.
- `fashion_mnist` `sgd_momentum` lr `0.0300` early AUC harm `71.36%` versus AdamW.
- `fashion_mnist` `sgd_momentum` lr `0.1000` early AUC harm `39.22%` versus AdamW.
- `fashion_mnist` `sgd_momentum` lr `0.3000` early AUC harm `59.07%` versus AdamW.
- `fashion_mnist` `vonly_adamw` lr `0.0010` early AUC harm `27.00%` versus AdamW.
- `fashion_mnist` `vonly_adamw` lr `0.0030` early AUC harm `19.80%` versus AdamW.
- `fashion_mnist` `vonly_adamw` lr `0.0100` early AUC harm `33.75%` versus AdamW.
- `mnist` `adafactor_factored_v_proxy` lr `0.0010` early AUC harm `62.12%` versus AdamW.
- `mnist` `adafactor_factored_v_proxy` lr `0.0030` early AUC harm `21.74%` versus AdamW.
- `mnist` `adafactor_factored_v_proxy` lr `0.0100` early AUC harm `32.69%` versus AdamW.
- `mnist` `lion_sign_proxy` lr `0.0003` early AUC harm `139.49%` versus AdamW.
- `mnist` `lion_sign_proxy` lr `0.0010` early AUC harm `71.86%` versus AdamW.
- `mnist` `lion_sign_proxy` lr `0.0030` early AUC harm `18.39%` versus AdamW.
- `mnist` `nesterov` lr `0.0300` early AUC harm `141.51%` versus AdamW.
- `mnist` `nesterov` lr `0.1000` early AUC harm `70.00%` versus AdamW.
- `mnist` `nesterov` lr `0.3000` early AUC harm `113.08%` versus AdamW.
- `mnist` `quantized_v_proxy` lr `0.0010` early AUC harm `61.89%` versus AdamW.
- `mnist` `quantized_v_proxy` lr `0.0030` early AUC harm `25.69%` versus AdamW.
- `mnist` `quantized_v_proxy` lr `0.0100` early AUC harm `59.70%` versus AdamW.
- `mnist` `sgd_momentum` lr `0.0300` early AUC harm `144.34%` versus AdamW.
- `mnist` `sgd_momentum` lr `0.1000` early AUC harm `83.66%` versus AdamW.
- `mnist` `sgd_momentum` lr `0.3000` early AUC harm `59.20%` versus AdamW.
- `mnist` `vonly_adamw` lr `0.0010` early AUC harm `64.01%` versus AdamW.
- `mnist` `vonly_adamw` lr `0.0030` early AUC harm `27.73%` versus AdamW.
- `mnist` `vonly_adamw` lr `0.0100` early AUC harm `50.66%` versus AdamW.
- `sklearn_digits` `adafactor_factored_v_proxy` lr `0.0010` early AUC harm `142.46%` versus AdamW.
- `sklearn_digits` `adafactor_factored_v_proxy` lr `0.0030` early AUC harm `61.23%` versus AdamW.
- `sklearn_digits` `adafactor_factored_v_proxy` lr `0.0100` early AUC harm `25.38%` versus AdamW.
- `sklearn_digits` `lion_sign_proxy` lr `0.0003` early AUC harm `169.32%` versus AdamW.
- `sklearn_digits` `lion_sign_proxy` lr `0.0010` early AUC harm `149.57%` versus AdamW.
- `sklearn_digits` `lion_sign_proxy` lr `0.0030` early AUC harm `68.65%` versus AdamW.
- `sklearn_digits` `nesterov` lr `0.0300` early AUC harm `166.18%` versus AdamW.
- `sklearn_digits` `nesterov` lr `0.1000` early AUC harm `113.83%` versus AdamW.
- `sklearn_digits` `nesterov` lr `0.3000` early AUC harm `95.15%` versus AdamW.
- `sklearn_digits` `quantized_v_proxy` lr `0.0010` early AUC harm `133.35%` versus AdamW.
- `sklearn_digits` `quantized_v_proxy` lr `0.0030` early AUC harm `60.94%` versus AdamW.
- `sklearn_digits` `quantized_v_proxy` lr `0.0100` early AUC harm `49.77%` versus AdamW.
- `sklearn_digits` `sgd_momentum` lr `0.0300` early AUC harm `167.08%` versus AdamW.
- `sklearn_digits` `sgd_momentum` lr `0.1000` early AUC harm `123.42%` versus AdamW.
- `sklearn_digits` `sgd_momentum` lr `0.3000` early AUC harm `79.78%` versus AdamW.
- `sklearn_digits` `vonly_adamw` lr `0.0010` early AUC harm `137.87%` versus AdamW.
- `sklearn_digits` `vonly_adamw` lr `0.0030` early AUC harm `63.11%` versus AdamW.
- `sklearn_digits` `vonly_adamw` lr `0.0100` early AUC harm `47.72%` versus AdamW.

## Config Means
| task | optimizer | lr | n | early AUC | final loss | final acc | persistent bytes | transient upper | update norm | cos grad | nonfinite |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fashion_mnist | adafactor_factored_v_proxy | 0.0010 | 10 | 1.4358 | 0.7509 | 0.7205 | 6288 | 946256 | 0.3276 | 0.4523 | 0 |
| fashion_mnist | adafactor_factored_v_proxy | 0.0030 | 10 | 1.3269 | 0.7309 | 0.7219 | 6288 | 946256 | 0.8529 | 0.4196 | 0 |
| fashion_mnist | adafactor_factored_v_proxy | 0.0100 | 10 | 1.6448 | 0.8551 | 0.6830 | 6288 | 946256 | 1.7676 | 0.3913 | 0 |
| fashion_mnist | adamw | 0.0010 | 10 | 1.5357 | 0.6999 | 0.7453 | 946256 | 946256 | 0.1302 | 0.2118 | 0 |
| fashion_mnist | adamw | 0.0030 | 10 | 1.2173 | 0.6438 | 0.7652 | 946256 | 946256 | 0.2633 | 0.1421 | 0 |
| fashion_mnist | adamw | 0.0100 | 10 | 1.1487 | 0.6152 | 0.7775 | 946256 | 946256 | 0.6243 | 0.1291 | 0 |
| fashion_mnist | lion_sign_proxy | 0.0003 | 10 | 2.0004 | 0.8668 | 0.6641 | 473128 | 473128 | 0.1017 | 0.3328 | 0 |
| fashion_mnist | lion_sign_proxy | 0.0010 | 10 | 1.4455 | 0.7379 | 0.7408 | 473128 | 473128 | 0.3382 | 0.2474 | 0 |
| fashion_mnist | lion_sign_proxy | 0.0030 | 10 | 1.2644 | 0.6535 | 0.7752 | 473128 | 473128 | 1.0106 | 0.2058 | 0 |
| fashion_mnist | nesterov | 0.0300 | 10 | 1.9104 | 0.7362 | 0.7299 | 473128 | 473128 | 0.1004 | 0.8072 | 0 |
| fashion_mnist | nesterov | 0.1000 | 10 | 1.5001 | 0.6339 | 0.7689 | 473128 | 473128 | 0.2522 | 0.8042 | 0 |
| fashion_mnist | nesterov | 0.3000 | 10 | 2.2562 | 1.6022 | 0.4391 | 473128 | 473128 | 1.5426 | 0.6238 | 0 |
| fashion_mnist | quantized_v_proxy | 0.0010 | 10 | 1.4468 | 0.7193 | 0.7307 | 118770 | 946256 | 0.6371 | 0.3040 | 0 |
| fashion_mnist | quantized_v_proxy | 0.0030 | 10 | 1.3608 | 0.7828 | 0.7135 | 118770 | 946256 | 1.6167 | 0.2900 | 0 |
| fashion_mnist | quantized_v_proxy | 0.0100 | 10 | 1.8705 | 2.6823 | 0.5500 | 118770 | 946256 | 3.1248 | 0.2780 | 0 |
| fashion_mnist | sgd_momentum | 0.0300 | 10 | 1.9684 | 0.7856 | 0.7006 | 473128 | 473128 | 0.0931 | 0.5531 | 0 |
| fashion_mnist | sgd_momentum | 0.1000 | 10 | 1.5992 | 0.6735 | 0.7508 | 473128 | 473128 | 0.2272 | 0.4971 | 0 |
| fashion_mnist | sgd_momentum | 0.3000 | 10 | 1.8273 | 1.0753 | 0.6055 | 473128 | 473128 | 0.9571 | 0.4494 | 0 |
| fashion_mnist | vonly_adamw | 0.0010 | 10 | 1.4589 | 0.7425 | 0.7229 | 473128 | 473128 | 0.3509 | 0.4689 | 0 |
| fashion_mnist | vonly_adamw | 0.0030 | 10 | 1.3762 | 0.7338 | 0.7244 | 473128 | 473128 | 0.8261 | 0.4235 | 0 |
| fashion_mnist | vonly_adamw | 0.0100 | 10 | 1.5365 | 0.9402 | 0.6805 | 473128 | 473128 | 1.5802 | 0.4124 | 0 |
| mnist | adafactor_factored_v_proxy | 0.0010 | 10 | 1.4473 | 0.4348 | 0.8738 | 6288 | 946256 | 0.3178 | 0.5078 | 0 |
| mnist | adafactor_factored_v_proxy | 0.0030 | 10 | 1.0868 | 0.3984 | 0.8818 | 6288 | 946256 | 0.8669 | 0.4740 | 0 |
| mnist | adafactor_factored_v_proxy | 0.0100 | 10 | 1.1846 | 0.5069 | 0.8625 | 6288 | 946256 | 2.3088 | 0.4476 | 0 |
| mnist | adamw | 0.0010 | 10 | 1.6587 | 0.4201 | 0.8719 | 946256 | 946256 | 0.1390 | 0.3014 | 0 |
| mnist | adamw | 0.0030 | 10 | 1.0421 | 0.3767 | 0.8863 | 946256 | 946256 | 0.2823 | 0.1975 | 0 |
| mnist | adamw | 0.0100 | 10 | 0.8927 | 0.3679 | 0.9012 | 946256 | 946256 | 0.6548 | 0.1780 | 0 |
| mnist | lion_sign_proxy | 0.0003 | 10 | 2.1380 | 0.8282 | 0.8043 | 473128 | 473128 | 0.0919 | 0.4091 | 0 |
| mnist | lion_sign_proxy | 0.0010 | 10 | 1.5342 | 0.5319 | 0.8760 | 473128 | 473128 | 0.3065 | 0.3112 | 0 |
| mnist | lion_sign_proxy | 0.0030 | 10 | 1.0569 | 0.5217 | 0.8945 | 473128 | 473128 | 0.9151 | 0.2870 | 0 |
| mnist | nesterov | 0.0300 | 10 | 2.1561 | 0.4814 | 0.8527 | 473128 | 473128 | 0.0875 | 0.7661 | 0 |
| mnist | nesterov | 0.1000 | 10 | 1.5176 | 0.3773 | 0.8893 | 473128 | 473128 | 0.2230 | 0.7731 | 0 |
| mnist | nesterov | 0.3000 | 10 | 1.9022 | 0.4251 | 0.8811 | 473128 | 473128 | 0.7450 | 0.7379 | 0 |
| mnist | quantized_v_proxy | 0.0010 | 10 | 1.4452 | 0.4389 | 0.8727 | 118770 | 946256 | 0.6396 | 0.3211 | 0 |
| mnist | quantized_v_proxy | 0.0030 | 10 | 1.1221 | 0.4941 | 0.8596 | 118770 | 946256 | 1.7116 | 0.2808 | 0 |
| mnist | quantized_v_proxy | 0.0100 | 10 | 1.4257 | 1.1338 | 0.8070 | 118770 | 946256 | 4.2169 | 0.3441 | 0 |
| mnist | sgd_momentum | 0.0300 | 10 | 2.1813 | 0.5172 | 0.8375 | 473128 | 473128 | 0.0853 | 0.6149 | 0 |
| mnist | sgd_momentum | 0.1000 | 10 | 1.6396 | 0.4331 | 0.8637 | 473128 | 473128 | 0.2222 | 0.5116 | 0 |
| mnist | sgd_momentum | 0.3000 | 10 | 1.4212 | 0.5255 | 0.8547 | 473128 | 473128 | 0.6662 | 0.4660 | 0 |
| mnist | vonly_adamw | 0.0010 | 10 | 1.4641 | 0.4497 | 0.8705 | 473128 | 473128 | 0.3378 | 0.5439 | 0 |
| mnist | vonly_adamw | 0.0030 | 10 | 1.1403 | 0.4223 | 0.8725 | 473128 | 473128 | 0.8258 | 0.5068 | 0 |
| mnist | vonly_adamw | 0.0100 | 10 | 1.3450 | 0.4159 | 0.8766 | 473128 | 473128 | 1.9042 | 0.5034 | 0 |
| sklearn_digits | adafactor_factored_v_proxy | 0.0010 | 10 | 2.0364 | 0.4957 | 0.9031 | 2640 | 132176 | 0.1275 | 0.6738 | 0 |
| sklearn_digits | adafactor_factored_v_proxy | 0.0030 | 10 | 1.3541 | 0.2224 | 0.9343 | 2640 | 132176 | 0.3464 | 0.6814 | 0 |
| sklearn_digits | adafactor_factored_v_proxy | 0.0100 | 10 | 1.0531 | 0.1780 | 0.9407 | 2640 | 132176 | 0.8818 | 0.6504 | 0 |
| sklearn_digits | adamw | 0.0010 | 10 | 2.1315 | 0.5356 | 0.8886 | 132176 | 132176 | 0.0890 | 0.5298 | 0 |
| sklearn_digits | adamw | 0.0030 | 10 | 1.5472 | 0.1875 | 0.9423 | 132176 | 132176 | 0.1601 | 0.3539 | 0 |
| sklearn_digits | adamw | 0.0100 | 10 | 0.8399 | 0.1521 | 0.9529 | 132176 | 132176 | 0.2934 | 0.2717 | 0 |
| sklearn_digits | lion_sign_proxy | 0.0003 | 10 | 2.2620 | 1.9176 | 0.6897 | 66088 | 66088 | 0.0361 | 0.4984 | 0 |
| sklearn_digits | lion_sign_proxy | 0.0010 | 10 | 2.0961 | 0.4803 | 0.8866 | 66088 | 66088 | 0.1207 | 0.4658 | 0 |
| sklearn_digits | lion_sign_proxy | 0.0030 | 10 | 1.4164 | 0.2781 | 0.9359 | 66088 | 66088 | 0.3620 | 0.4162 | 0 |
| sklearn_digits | nesterov | 0.0300 | 10 | 2.2355 | 0.5112 | 0.8738 | 66088 | 66088 | 0.0759 | 0.8011 | 0 |
| sklearn_digits | nesterov | 0.1000 | 10 | 1.7959 | 0.1759 | 0.9476 | 66088 | 66088 | 0.1862 | 0.7809 | 0 |
| sklearn_digits | nesterov | 0.3000 | 10 | 1.6390 | 0.2052 | 0.9443 | 66088 | 66088 | 0.7217 | 0.7011 | 0 |
| sklearn_digits | quantized_v_proxy | 0.0010 | 10 | 1.9598 | 0.4287 | 0.9095 | 16618 | 132176 | 0.2529 | 0.4401 | 0 |
| sklearn_digits | quantized_v_proxy | 0.0030 | 10 | 1.3517 | 0.2250 | 0.9384 | 16618 | 132176 | 0.6567 | 0.4056 | 0 |
| sklearn_digits | quantized_v_proxy | 0.0100 | 10 | 1.2578 | 0.3014 | 0.9142 | 16618 | 132176 | 2.0812 | 0.3361 | 0 |
| sklearn_digits | sgd_momentum | 0.0300 | 10 | 2.2431 | 0.5508 | 0.8613 | 66088 | 66088 | 0.0735 | 0.7229 | 0 |
| sklearn_digits | sgd_momentum | 0.1000 | 10 | 1.8764 | 0.2017 | 0.9412 | 66088 | 66088 | 0.1820 | 0.5372 | 0 |
| sklearn_digits | sgd_momentum | 0.3000 | 10 | 1.5099 | 0.2213 | 0.9323 | 66088 | 66088 | 0.5118 | 0.4773 | 0 |
| sklearn_digits | vonly_adamw | 0.0010 | 10 | 1.9978 | 0.4481 | 0.9067 | 66088 | 66088 | 0.1628 | 0.6662 | 0 |
| sklearn_digits | vonly_adamw | 0.0030 | 10 | 1.3699 | 0.2235 | 0.9354 | 66088 | 66088 | 0.3819 | 0.6683 | 0 |
| sklearn_digits | vonly_adamw | 0.0100 | 10 | 1.2407 | 0.1654 | 0.9451 | 66088 | 66088 | 0.8910 | 0.6375 | 0 |

## Skipped Or Failed Tasks
- None.

## Recommendation And Limitations
Stop under the requested gate and report this as a negative frontier for the tested harness.
- Same-byte control handling is local to this proxy set; it is not a claim against faithful Adafactor, SM3, bitsandbytes 8-bit optimizers, Adam-mini, or Lion.
- The model is a small MLP and the run is early-step CPU evidence, not convergence evidence.
- LR grids are compact and independently tuned only over three learning rates per family with fixed weight decay.
- CUDA and distributed behavior were not validated unless `--device cuda` was explicitly used.
