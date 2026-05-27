# C12 v-only AdamW audit

## Summary
Run ID: `C12_vonly_adamw_audit_20260501T033500Z`. Recommendation: **stop**. Pass count `1` / `3` tasks; required pass count `2`.

## Changed Paths
- `/workspace/research/cycle-vonly-adamw-audit/vonly_adamw_audit.py`
- `/workspace/research/cycle-vonly-adamw-audit/C12_smoke.md`
- `/workspace/research/cycle-vonly-adamw-audit/artifacts/C12_vonly_adamw_audit_20260501T033500Z/`
- `/workspace/research/cycle-vonly-adamw-audit/artifacts/C12_vonly_adamw_audit_smoke_20260501T000000Z/`
- `/workspace/research/cycle-vonly-adamw-audit/artifacts/C12_vonly_adamw_audit_smoke_20260501T033300Z/`
- `/workspace/reports/C12_vonly_adamw_audit.md`

## Method
- Tasks: cached `/data/vision/mnist`, cached `/data/vision/fashion_mnist`, then sklearn digits; cached vision tasks were loaded via `datasets.load_from_disk` using `image`/`label`.
- Seeds: `0,1`; steps `80`; early AUC through step `30`; eval every `10`; batch `128`.
- Optimizers: AdamW, coupled Adam, no-first-moment AdamW, momentum-only AdamW, SGD+momentum, Nesterov, Lion-like sign momentum.
- State accounting: persistent fp32 optimizer tensor buffers only; parameters and scalar step counters are excluded.
- Device: `cpu`; torch threads `2`; wall time `9.42` sec; max RSS `881.5` MB.

## Commands
```bash
uv run --with torch --with scikit-learn --with numpy --with datasets python -m py_compile /workspace/research/cycle-vonly-adamw-audit/vonly_adamw_audit.py
uv run --with torch --with scikit-learn --with numpy --with datasets python /workspace/research/cycle-vonly-adamw-audit/vonly_adamw_audit.py --seeds 0 --steps 2 --early-steps 1 --eval-every 1 --batch-size 32 --image-train-size 64 --image-eval-size 32 --digits-train-size 64 --digits-eval-size 32 --run-id C12_vonly_adamw_audit_smoke_20260501T000000Z --output-dir /workspace/research/cycle-vonly-adamw-audit/artifacts --report-path /workspace/research/cycle-vonly-adamw-audit/C12_smoke.md
uv run --with torch --with scikit-learn --with numpy --with datasets python /workspace/research/cycle-vonly-adamw-audit/vonly_adamw_audit.py --seeds 0 --steps 2 --early-steps 1 --eval-every 1 --batch-size 32 --image-train-size 64 --image-eval-size 32 --digits-train-size 64 --digits-eval-size 32 --run-id C12_vonly_adamw_audit_smoke_20260501T033300Z --output-dir /workspace/research/cycle-vonly-adamw-audit/artifacts --report-path /workspace/research/cycle-vonly-adamw-audit/C12_smoke.md
uv run --with torch --with scikit-learn --with numpy --with datasets python /workspace/research/cycle-vonly-adamw-audit/vonly_adamw_audit.py --seeds 0,1 --steps 80 --early-steps 30 --eval-every 10 --batch-size 128 --image-train-size 2048 --image-eval-size 512 --digits-train-size 1400 --digits-eval-size 360 --run-id C12_vonly_adamw_audit_20260501T033500Z --output-dir /workspace/research/cycle-vonly-adamw-audit/artifacts --report-path /workspace/reports/C12_vonly_adamw_audit.md
uv run --with torch --with scikit-learn --with numpy --with datasets python -m py_compile /workspace/research/cycle-vonly-adamw-audit/vonly_adamw_audit.py
```

## Artifacts
- summary_json: `/workspace/research/cycle-vonly-adamw-audit/artifacts/C12_vonly_adamw_audit_20260501T033500Z/C12_vonly_adamw_audit_20260501T033500Z_summary.json` (3754 bytes)
- best_csv: `/workspace/research/cycle-vonly-adamw-audit/artifacts/C12_vonly_adamw_audit_20260501T033500Z/C12_vonly_adamw_audit_20260501T033500Z_best.csv` (6647 bytes)
- config_csv: `/workspace/research/cycle-vonly-adamw-audit/artifacts/C12_vonly_adamw_audit_20260501T033500Z/C12_vonly_adamw_audit_20260501T033500Z_config.csv` (15501 bytes)
- seed_csv: `/workspace/research/cycle-vonly-adamw-audit/artifacts/C12_vonly_adamw_audit_20260501T033500Z/C12_vonly_adamw_audit_20260501T033500Z_seed.csv` (34277 bytes)
- steps_csv: `/workspace/research/cycle-vonly-adamw-audit/artifacts/C12_vonly_adamw_audit_20260501T033500Z/C12_vonly_adamw_audit_20260501T033500Z_steps.csv` (1734973 bytes)
- jsonl_log: `/workspace/research/cycle-vonly-adamw-audit/artifacts/C12_vonly_adamw_audit_20260501T033500Z/C12_vonly_adamw_audit_20260501T033500Z.jsonl` (60510 bytes)

## Best By Task And Optimizer
| task | optimizer | loss lr | early AUC | final loss | acc lr | best acc | state elems | state bytes | state saving vs AdamW | update norm | cos-to-grad | nonfinite |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fashion_mnist | adam_coupled | 0.0030 | 1.2246 | 0.6771 | 0.0100 | 0.7637 | 236564 | 946256 | 0.0000 | 0.2943 | 0.1480 | 0 |
| fashion_mnist | adamw | 0.0100 | 1.1153 | 0.6367 | 0.0100 | 0.7744 | 236564 | 946256 | 0.0000 | 0.6122 | 0.1384 | 0 |
| fashion_mnist | lion_sign | 0.0030 | 1.2463 | 0.6637 | 0.0030 | 0.7764 | 118282 | 473128 | 0.5000 | 1.0149 | 0.2140 | 0 |
| fashion_mnist | momentum_only_adamw | 0.0300 | 2.2712 | 2.0036 | 0.0300 | 0.5146 | 118282 | 473128 | 0.5000 | 0.0107 | 0.7980 | 0 |
| fashion_mnist | nesterov | 0.1000 | 1.4894 | 0.6447 | 0.1000 | 0.7812 | 118282 | 473128 | 0.5000 | 0.2504 | 0.7878 | 0 |
| fashion_mnist | no_first_moment_adamw | 0.0030 | 1.3499 | 0.7117 | 0.0010 | 0.7354 | 118282 | 473128 | 0.5000 | 0.8368 | 0.4390 | 0 |
| fashion_mnist | sgd_momentum | 0.1000 | 1.5687 | 0.7065 | 0.1000 | 0.7461 | 118282 | 473128 | 0.5000 | 0.2246 | 0.4832 | 0 |
| mnist | adam_coupled | 0.0100 | 1.0213 | 0.4583 | 0.0100 | 0.8643 | 236564 | 946256 | 0.0000 | 0.7611 | 0.1824 | 0 |
| mnist | adamw | 0.0030 | 1.1047 | 0.3964 | 0.0100 | 0.8857 | 236564 | 946256 | 0.0000 | 0.2781 | 0.1974 | 0 |
| mnist | lion_sign | 0.0010 | 1.5717 | 0.5692 | 0.0030 | 0.8799 | 118282 | 473128 | 0.5000 | 0.3059 | 0.3066 | 0 |
| mnist | momentum_only_adamw | 0.0300 | 2.2927 | 2.2191 | 0.0300 | 0.3711 | 118282 | 473128 | 0.5000 | 0.0068 | 0.7148 | 0 |
| mnist | nesterov | 0.1000 | 1.5686 | 0.4544 | 0.1000 | 0.8584 | 118282 | 473128 | 0.5000 | 0.2228 | 0.7556 | 0 |
| mnist | no_first_moment_adamw | 0.0100 | 1.3652 | 0.3346 | 0.0100 | 0.8877 | 118282 | 473128 | 0.5000 | 1.8733 | 0.5355 | 0 |
| mnist | sgd_momentum | 0.3000 | 1.4438 | 0.5000 | 0.1000 | 0.8457 | 118282 | 473128 | 0.5000 | 0.6671 | 0.4555 | 0 |
| sklearn_digits | adam_coupled | 0.0100 | 0.9906 | 0.2359 | 0.0100 | 0.9331 | 33044 | 132176 | 0.0000 | 0.3490 | 0.2512 | 0 |
| sklearn_digits | adamw | 0.0100 | 0.8447 | 0.1509 | 0.0100 | 0.9554 | 33044 | 132176 | 0.0000 | 0.2855 | 0.2709 | 0 |
| sklearn_digits | lion_sign | 0.0030 | 1.4088 | 0.3276 | 0.0030 | 0.9206 | 16522 | 66088 | 0.5000 | 0.3616 | 0.4201 | 0 |
| sklearn_digits | momentum_only_adamw | 0.0300 | 2.2930 | 2.2550 | 0.0300 | 0.2117 | 16522 | 66088 | 0.5000 | 0.0050 | 0.6753 | 0 |
| sklearn_digits | nesterov | 0.1000 | 1.8633 | 0.2379 | 0.1000 | 0.9401 | 16522 | 66088 | 0.5000 | 0.1797 | 0.7566 | 0 |
| sklearn_digits | no_first_moment_adamw | 0.0100 | 1.2499 | 0.1729 | 0.0100 | 0.9387 | 16522 | 66088 | 0.5000 | 0.8793 | 0.6519 | 0 |
| sklearn_digits | sgd_momentum | 0.3000 | 1.5243 | 0.2182 | 0.3000 | 0.9457 | 16522 | 66088 | 0.5000 | 0.5131 | 0.4599 | 0 |

## Gate Assessment
```json
{
  "pass_count": 1,
  "recommendation": "stop",
  "required_pass_count": 2,
  "rule": "promote only if no-first-moment AdamW matches AdamW within 1% final loss or 0.5 pp accuracy, saves >=40% state, and does not lose to simple momentum/sign controls on at least two tasks",
  "task_assessments": [
    {
      "acc_gap_vs_adamw": -0.0390625,
      "acc_gap_vs_best_simple_control": -0.0458984375,
      "adamw_acc_lr": 0.01,
      "adamw_loss_lr": 0.01,
      "adamw_match": false,
      "best_simple_control_acc": 0.78125,
      "best_simple_control_loss": 0.6447007060050964,
      "control_match": false,
      "loss_gap_vs_adamw": 0.11776340461128326,
      "loss_gap_vs_best_simple_control": 0.10392844750826138,
      "pass": false,
      "state_ok": true,
      "state_saving_vs_adamw": 0.5,
      "task": "fashion_mnist",
      "vonly_acc_lr": 0.001,
      "vonly_loss_lr": 0.003
    },
    {
      "acc_gap_vs_adamw": 0.001953125,
      "acc_gap_vs_best_simple_control": 0.0078125,
      "adamw_acc_lr": 0.01,
      "adamw_loss_lr": 0.003,
      "adamw_match": true,
      "best_simple_control_acc": 0.8798828125,
      "best_simple_control_loss": 0.4543615132570267,
      "control_match": true,
      "loss_gap_vs_adamw": -0.1558928894340969,
      "loss_gap_vs_best_simple_control": -0.2636429242923112,
      "pass": true,
      "state_ok": true,
      "state_saving_vs_adamw": 0.5,
      "task": "mnist",
      "vonly_acc_lr": 0.01,
      "vonly_loss_lr": 0.01
    },
    {
      "acc_gap_vs_adamw": -0.01671309192200554,
      "acc_gap_vs_best_simple_control": -0.0069637883008355494,
      "adamw_acc_lr": 0.01,
      "adamw_loss_lr": 0.01,
      "adamw_match": false,
      "best_simple_control_acc": 0.9456824512534818,
      "best_simple_control_loss": 0.21822047964112007,
      "control_match": true,
      "loss_gap_vs_adamw": 0.14580588380742016,
      "loss_gap_vs_best_simple_control": -0.2077620156692447,
      "pass": false,
      "state_ok": true,
      "state_saving_vs_adamw": 0.5,
      "task": "sklearn_digits",
      "vonly_acc_lr": 0.01,
      "vonly_loss_lr": 0.01
    }
  ]
}
```

## Config Means
| task | optimizer | lr | n | early AUC | final loss | final acc | wall sec | upd norm | cos grad | nonfinite |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fashion_mnist | adam_coupled | 0.0010 | 2 | 1.5683 | 0.7325 | 0.7256 | 0.0726 | 0.1424 | 0.1893 | 0 |
| fashion_mnist | adam_coupled | 0.0030 | 2 | 1.2246 | 0.6771 | 0.7422 | 0.0725 | 0.2943 | 0.1480 | 0 |
| fashion_mnist | adam_coupled | 0.0100 | 2 | 1.1630 | 0.6849 | 0.7637 | 0.0744 | 0.7790 | 0.1479 | 0 |
| fashion_mnist | adamw | 0.0010 | 2 | 1.5049 | 0.6693 | 0.7441 | 0.0745 | 0.1298 | 0.2112 | 0 |
| fashion_mnist | adamw | 0.0030 | 2 | 1.1834 | 0.6594 | 0.7549 | 0.0738 | 0.2635 | 0.1430 | 0 |
| fashion_mnist | adamw | 0.0100 | 2 | 1.1153 | 0.6367 | 0.7744 | 0.0738 | 0.6122 | 0.1384 | 0 |
| fashion_mnist | lion_sign | 0.0003 | 2 | 1.9898 | 0.8318 | 0.6592 | 0.0665 | 0.1020 | 0.3363 | 0 |
| fashion_mnist | lion_sign | 0.0010 | 2 | 1.4127 | 0.7011 | 0.7383 | 0.0666 | 0.3390 | 0.2536 | 0 |
| fashion_mnist | lion_sign | 0.0030 | 2 | 1.2463 | 0.6637 | 0.7764 | 0.0665 | 1.0149 | 0.2140 | 0 |
| fashion_mnist | momentum_only_adamw | 0.0030 | 2 | 2.3030 | 2.2863 | 0.2412 | 0.0644 | 0.0010 | 0.7922 | 0 |
| fashion_mnist | momentum_only_adamw | 0.0100 | 2 | 2.2941 | 2.2400 | 0.3740 | 0.0646 | 0.0031 | 0.7830 | 0 |
| fashion_mnist | momentum_only_adamw | 0.0300 | 2 | 2.2712 | 2.0036 | 0.5146 | 0.0649 | 0.0107 | 0.7980 | 0 |
| fashion_mnist | nesterov | 0.0300 | 2 | 1.9167 | 0.7407 | 0.7227 | 0.0639 | 0.0983 | 0.7873 | 0 |
| fashion_mnist | nesterov | 0.1000 | 2 | 1.4894 | 0.6447 | 0.7812 | 0.0640 | 0.2504 | 0.7878 | 0 |
| fashion_mnist | nesterov | 0.3000 | 2 | 2.0048 | 1.3702 | 0.4062 | 0.0641 | 1.2180 | 0.6156 | 0 |
| fashion_mnist | no_first_moment_adamw | 0.0010 | 2 | 1.4280 | 0.7229 | 0.7354 | 0.0743 | 0.3522 | 0.4761 | 0 |
| fashion_mnist | no_first_moment_adamw | 0.0030 | 2 | 1.3499 | 0.7117 | 0.7314 | 0.0703 | 0.8368 | 0.4390 | 0 |
| fashion_mnist | no_first_moment_adamw | 0.0100 | 2 | 1.7149 | 0.7409 | 0.7188 | 0.0708 | 1.5404 | 0.4204 | 0 |
| fashion_mnist | sgd_momentum | 0.0300 | 2 | 1.9750 | 0.7849 | 0.6855 | 0.0626 | 0.0914 | 0.5350 | 0 |
| fashion_mnist | sgd_momentum | 0.1000 | 2 | 1.5687 | 0.7065 | 0.7461 | 0.0627 | 0.2246 | 0.4832 | 0 |
| fashion_mnist | sgd_momentum | 0.3000 | 2 | 2.1936 | 1.2492 | 0.5742 | 0.0623 | 0.9384 | 0.4204 | 0 |
| mnist | adam_coupled | 0.0010 | 2 | 1.7908 | 0.5054 | 0.8428 | 0.0732 | 0.1564 | 0.2631 | 0 |
| mnist | adam_coupled | 0.0030 | 2 | 1.2004 | 0.4642 | 0.8555 | 0.0743 | 0.3068 | 0.1941 | 0 |
| mnist | adam_coupled | 0.0100 | 2 | 1.0213 | 0.4583 | 0.8643 | 0.0736 | 0.7611 | 0.1824 | 0 |
| mnist | adamw | 0.0010 | 2 | 1.6997 | 0.4400 | 0.8604 | 0.1118 | 0.1371 | 0.2993 | 0 |
| mnist | adamw | 0.0030 | 2 | 1.1047 | 0.3964 | 0.8750 | 0.0861 | 0.2781 | 0.1974 | 0 |
| mnist | adamw | 0.0100 | 2 | 0.9715 | 0.4125 | 0.8857 | 0.0777 | 0.6524 | 0.1775 | 0 |
| mnist | lion_sign | 0.0003 | 2 | 2.1492 | 0.8890 | 0.7812 | 0.0670 | 0.0918 | 0.4034 | 0 |
| mnist | lion_sign | 0.0010 | 2 | 1.5717 | 0.5692 | 0.8730 | 0.0716 | 0.3059 | 0.3066 | 0 |
| mnist | lion_sign | 0.0030 | 2 | 1.1070 | 0.5948 | 0.8799 | 0.0684 | 0.9102 | 0.2845 | 0 |
| mnist | momentum_only_adamw | 0.0030 | 2 | 2.3050 | 2.2987 | 0.1455 | 0.0658 | 0.0007 | 0.7077 | 0 |
| mnist | momentum_only_adamw | 0.0100 | 2 | 2.3016 | 2.2817 | 0.1963 | 0.0646 | 0.0022 | 0.6997 | 0 |
| mnist | momentum_only_adamw | 0.0300 | 2 | 2.2927 | 2.2191 | 0.3711 | 0.0644 | 0.0068 | 0.7148 | 0 |
| mnist | nesterov | 0.0300 | 2 | 2.1673 | 0.5482 | 0.8330 | 0.0644 | 0.0874 | 0.7416 | 0 |
| mnist | nesterov | 0.1000 | 2 | 1.5686 | 0.4544 | 0.8584 | 0.0637 | 0.2228 | 0.7556 | 0 |
| mnist | nesterov | 0.3000 | 2 | 1.9312 | 0.6032 | 0.8164 | 0.0643 | 0.6575 | 0.7691 | 0 |
| mnist | no_first_moment_adamw | 0.0010 | 2 | 1.5111 | 0.5122 | 0.8477 | 0.0720 | 0.3372 | 0.5451 | 0 |
| mnist | no_first_moment_adamw | 0.0030 | 2 | 1.1629 | 0.4184 | 0.8701 | 0.0727 | 0.8049 | 0.5194 | 0 |
| mnist | no_first_moment_adamw | 0.0100 | 2 | 1.3652 | 0.3346 | 0.8877 | 0.0733 | 1.8733 | 0.5355 | 0 |
| mnist | sgd_momentum | 0.0300 | 2 | 2.1907 | 0.5778 | 0.8330 | 0.0625 | 0.0850 | 0.5924 | 0 |
| mnist | sgd_momentum | 0.1000 | 2 | 1.6956 | 0.5173 | 0.8457 | 0.0624 | 0.2212 | 0.4987 | 0 |
| mnist | sgd_momentum | 0.3000 | 2 | 1.4438 | 0.5000 | 0.8330 | 0.0629 | 0.6671 | 0.4555 | 0 |
| sklearn_digits | adam_coupled | 0.0010 | 2 | 2.1736 | 0.7174 | 0.8579 | 0.0356 | 0.0978 | 0.4606 | 0 |
| sklearn_digits | adam_coupled | 0.0030 | 2 | 1.7084 | 0.2853 | 0.9290 | 0.0357 | 0.1761 | 0.3258 | 0 |
| sklearn_digits | adam_coupled | 0.0100 | 2 | 0.9906 | 0.2359 | 0.9331 | 0.0356 | 0.3490 | 0.2512 | 0 |
| sklearn_digits | adamw | 0.0010 | 2 | 2.1246 | 0.5178 | 0.8969 | 0.0365 | 0.0881 | 0.5350 | 0 |
| sklearn_digits | adamw | 0.0030 | 2 | 1.5441 | 0.1855 | 0.9457 | 0.0363 | 0.1570 | 0.3558 | 0 |
| sklearn_digits | adamw | 0.0100 | 2 | 0.8447 | 0.1509 | 0.9554 | 0.0366 | 0.2855 | 0.2709 | 0 |
| sklearn_digits | lion_sign | 0.0003 | 2 | 2.2597 | 1.9104 | 0.6978 | 0.0313 | 0.0363 | 0.4983 | 0 |
| sklearn_digits | lion_sign | 0.0010 | 2 | 2.0907 | 0.4747 | 0.8844 | 0.0313 | 0.1210 | 0.4623 | 0 |
| sklearn_digits | lion_sign | 0.0030 | 2 | 1.4088 | 0.3276 | 0.9206 | 0.0314 | 0.3616 | 0.4201 | 0 |
| sklearn_digits | momentum_only_adamw | 0.0030 | 2 | 2.3011 | 2.2972 | 0.1086 | 0.0302 | 0.0005 | 0.6825 | 0 |
| sklearn_digits | momentum_only_adamw | 0.0100 | 2 | 2.2989 | 2.2864 | 0.1532 | 0.0303 | 0.0017 | 0.6766 | 0 |
| sklearn_digits | momentum_only_adamw | 0.0300 | 2 | 2.2930 | 2.2550 | 0.2117 | 0.0301 | 0.0050 | 0.6753 | 0 |
| sklearn_digits | nesterov | 0.0300 | 2 | 2.2421 | 0.6144 | 0.8677 | 0.0293 | 0.0724 | 0.7698 | 0 |
| sklearn_digits | nesterov | 0.1000 | 2 | 1.8633 | 0.2379 | 0.9401 | 0.0295 | 0.1797 | 0.7566 | 0 |
| sklearn_digits | nesterov | 0.3000 | 2 | 1.6160 | 0.5343 | 0.8774 | 0.0296 | 0.6348 | 0.7242 | 0 |
| sklearn_digits | no_first_moment_adamw | 0.0010 | 2 | 1.9875 | 0.4278 | 0.9081 | 0.0334 | 0.1657 | 0.6558 | 0 |
| sklearn_digits | no_first_moment_adamw | 0.0030 | 2 | 1.3722 | 0.2139 | 0.9387 | 0.0339 | 0.3857 | 0.6700 | 0 |
| sklearn_digits | no_first_moment_adamw | 0.0100 | 2 | 1.2499 | 0.1729 | 0.9387 | 0.0337 | 0.8793 | 0.6519 | 0 |
| sklearn_digits | sgd_momentum | 0.0300 | 2 | 2.2482 | 0.6659 | 0.8357 | 0.0286 | 0.0699 | 0.6990 | 0 |
| sklearn_digits | sgd_momentum | 0.1000 | 2 | 1.9364 | 0.2594 | 0.9192 | 0.0286 | 0.1738 | 0.5195 | 0 |
| sklearn_digits | sgd_momentum | 0.3000 | 2 | 1.5243 | 0.2182 | 0.9457 | 0.0286 | 0.5131 | 0.4599 | 0 |

## Skipped Or Failed Tasks
- None.

## Recommendation And Limitations
Stop under the requested gate unless a manager wants a separate hyperparameter search; the result did not satisfy the two-task promotion rule.
- Learning-rate grids are compact and not equally exhaustive across optimizer families.
- Results are few-step small-model evidence, not convergence evidence or large-scale optimizer validation.
- CUDA was not required; GPU memory is reported as zero when CPU is used.
