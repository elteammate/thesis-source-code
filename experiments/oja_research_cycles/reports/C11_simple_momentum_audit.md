# C11 Simple Momentum/Normalization Audit

## Summary
Run ID: `C11_simple_momentum_audit_20260501T042000Z`. The compact CPU audit ran `90` optimizer/config/seed trajectories on sklearn digits; Fashion-MNIST was skipped unless already local. Gate recommendation: `stop`. The decision is based on whether simple baselines beat AdamW by >=3% early-loss AUC or +0.02 final accuracy on at least two settings/seeds without brittle tuning.

## Method
- Dataset: sklearn digits, stratified split per seed, train cap `1400`, eval cap `360`.
- Seeds: `0,1,2,3,4`; steps `120`; early AUC through step `40`; batch `128`; eval every `10` steps.
- Optimizers: AdamW, SGD+momentum, Nesterov, normalized momentum, fixed-norm full-gradient, sign momentum.
- Device: `cpu`; torch threads `2`; wall time `6.17` sec; max RSS `799.6` MB.
- Geometry: `update_norm` and `update_cos_to_grad` use the actual global parameter delta `before - after`; matrix geometry is the same restricted to 2D weights.

Commands:
```bash
uv run --with torch --with scikit-learn --with numpy python -m py_compile /workspace/research/cycle-simple-momentum-audit/simple_momentum_audit.py
uv run --with torch --with scikit-learn --with numpy python /workspace/research/cycle-simple-momentum-audit/simple_momentum_audit.py --run-id C11_simple_momentum_audit_20260501T042000Z
```

Artifacts:
- Results JSON: `/workspace/research/cycle-simple-momentum-audit/artifacts/C11_simple_momentum_audit_20260501T042000Z_results.json`
- Summary CSV: `/workspace/research/cycle-simple-momentum-audit/artifacts/C11_simple_momentum_audit_20260501T042000Z_summary.csv`
- Step CSV: `/workspace/research/cycle-simple-momentum-audit/artifacts/C11_simple_momentum_audit_20260501T042000Z_steps.csv`
- JSONL log: `/workspace/research/cycle-simple-momentum-audit/artifacts/C11_simple_momentum_audit_20260501T042000Z.jsonl`
- Report: `/workspace/reports/C11_simple_momentum_audit.md`

## Prior C7/C9 Context
- C7 fixed-baseline best simple policy was always-momentum: eval-loss AUC 1.7516, final loss/acc 0.9548/0.7624 over seeds 0-9 on sklearn digits.
- C9 best AdamW on sklearn digits had early-loss AUC 0.7012 and final acc 0.9545; normalized momentum best AUC was 0.8965; Muon-like SVD stopped.

## Best Per Optimizer
| task | optimizer | best_auc_lr_or_norm | early_loss_auc | best_acc_lr_or_norm | final_acc | update_norm | cos_to_grad | wall_sec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sklearn_digits | adamw | 0.0100 | 0.6881 | 0.0100 | 0.9632 | 0.2391 | 0.2600 | 0.0745 |
| sklearn_digits | normalized_momentum | 0.3000 | 0.9910 | 0.3000 | 0.9499 | 0.3000 | 0.4625 | 0.0560 |
| sklearn_digits | sign_momentum | 0.0030 | 1.1530 | 0.0030 | 0.9610 | 0.3635 | 0.2373 | 0.0540 |
| sklearn_digits | fixed_norm_full_gradient | 0.3000 | 1.3103 | 0.1600 | 0.9198 | 0.3000 | 1.0000 | 0.0530 |
| sklearn_digits | nesterov | 0.1000 | 1.4617 | 0.3000 | 0.9588 | 0.1590 | 0.7758 | 0.0614 |
| sklearn_digits | sgd_momentum | 0.3000 | 1.4740 | 0.1000 | 0.9532 | 0.4780 | 0.4441 | 0.0603 |

## Grid Means
| task | optimizer | lr_or_norm | n | early_loss_auc | final_loss | final_acc | upd_norm | cos_grad | wall_sec | nonfinite |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sklearn_digits | adamw | 0.0010 | 5 | 2.0202 | 0.2940 | 0.9281 | 0.0769 | 0.4513 | 0.0767 | 0 |
| sklearn_digits | adamw | 0.0030 | 5 | 1.2856 | 0.1474 | 0.9560 | 0.1308 | 0.3142 | 0.0743 | 0 |
| sklearn_digits | adamw | 0.0100 | 5 | 0.6881 | 0.1223 | 0.9632 | 0.2391 | 0.2600 | 0.0745 | 0 |
| sklearn_digits | fixed_norm_full_gradient | 0.0500 | 5 | 2.1590 | 0.7931 | 0.8518 | 0.0500 | 1.0000 | 0.0529 | 0 |
| sklearn_digits | fixed_norm_full_gradient | 0.1600 | 5 | 1.6119 | 0.2758 | 0.9198 | 0.1600 | 1.0000 | 0.0531 | 0 |
| sklearn_digits | fixed_norm_full_gradient | 0.3000 | 5 | 1.3103 | 0.2519 | 0.9181 | 0.3000 | 1.0000 | 0.0530 | 0 |
| sklearn_digits | nesterov | 0.0300 | 5 | 2.1771 | 0.2477 | 0.9214 | 0.0712 | 0.7545 | 0.0618 | 0 |
| sklearn_digits | nesterov | 0.1000 | 5 | 1.4617 | 0.1369 | 0.9538 | 0.1590 | 0.7758 | 0.0614 | 0 |
| sklearn_digits | nesterov | 0.3000 | 5 | 1.5165 | 0.1419 | 0.9588 | 0.5421 | 0.6976 | 0.0615 | 0 |
| sklearn_digits | normalized_momentum | 0.0300 | 5 | 2.2120 | 1.1483 | 0.7877 | 0.0300 | 0.8064 | 0.0561 | 0 |
| sklearn_digits | normalized_momentum | 0.1000 | 5 | 1.8009 | 0.1967 | 0.9315 | 0.1000 | 0.5547 | 0.0561 | 0 |
| sklearn_digits | normalized_momentum | 0.3000 | 5 | 0.9910 | 0.1668 | 0.9499 | 0.3000 | 0.4625 | 0.0560 | 0 |
| sklearn_digits | sgd_momentum | 0.0300 | 5 | 2.1921 | 0.2651 | 0.9170 | 0.0709 | 0.6178 | 0.0603 | 0 |
| sklearn_digits | sgd_momentum | 0.1000 | 5 | 1.5544 | 0.1529 | 0.9532 | 0.1560 | 0.4933 | 0.0604 | 0 |
| sklearn_digits | sgd_momentum | 0.3000 | 5 | 1.4740 | 0.1740 | 0.9482 | 0.4780 | 0.4441 | 0.0603 | 0 |
| sklearn_digits | sign_momentum | 0.0003 | 5 | 2.2415 | 1.5003 | 0.7760 | 0.0364 | 0.4739 | 0.0542 | 0 |
| sklearn_digits | sign_momentum | 0.0010 | 5 | 1.9709 | 0.2143 | 0.9337 | 0.1213 | 0.3357 | 0.0541 | 0 |
| sklearn_digits | sign_momentum | 0.0030 | 5 | 1.1530 | 0.1432 | 0.9610 | 0.3635 | 0.2373 | 0.0540 | 0 |

## Per Seed Metrics
| task | optimizer | lr_or_norm | seed | early_loss_auc | final_loss | final_acc | upd_norm | cos_grad | wall_sec | nonfinite |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sklearn_digits | adamw | 0.0010 | 0 | 2.0248 | 0.2832 | 0.9331 | 0.0761 | 0.4528 | 0.0856 | False |
| sklearn_digits | adamw | 0.0010 | 1 | 1.9984 | 0.2824 | 0.9304 | 0.0768 | 0.4530 | 0.0742 | False |
| sklearn_digits | adamw | 0.0010 | 2 | 2.0211 | 0.3219 | 0.9109 | 0.0777 | 0.4406 | 0.0746 | False |
| sklearn_digits | adamw | 0.0010 | 3 | 2.0378 | 0.3118 | 0.9331 | 0.0785 | 0.4468 | 0.0743 | False |
| sklearn_digits | adamw | 0.0010 | 4 | 2.0193 | 0.2705 | 0.9331 | 0.0750 | 0.4632 | 0.0746 | False |
| sklearn_digits | adamw | 0.0030 | 0 | 1.2712 | 0.1449 | 0.9582 | 0.1265 | 0.3184 | 0.0744 | False |
| sklearn_digits | adamw | 0.0030 | 1 | 1.2528 | 0.1402 | 0.9610 | 0.1320 | 0.3156 | 0.0743 | False |
| sklearn_digits | adamw | 0.0030 | 2 | 1.3107 | 0.1520 | 0.9499 | 0.1312 | 0.3134 | 0.0742 | False |
| sklearn_digits | adamw | 0.0030 | 3 | 1.3062 | 0.1682 | 0.9499 | 0.1360 | 0.3090 | 0.0743 | False |
| sklearn_digits | adamw | 0.0030 | 4 | 1.2870 | 0.1320 | 0.9610 | 0.1282 | 0.3148 | 0.0743 | False |
| sklearn_digits | adamw | 0.0100 | 0 | 0.6534 | 0.1059 | 0.9582 | 0.2302 | 0.2659 | 0.0745 | False |
| sklearn_digits | adamw | 0.0100 | 1 | 0.6926 | 0.1069 | 0.9610 | 0.2426 | 0.2701 | 0.0745 | False |
| sklearn_digits | adamw | 0.0100 | 2 | 0.7439 | 0.1324 | 0.9638 | 0.2378 | 0.2506 | 0.0746 | False |
| sklearn_digits | adamw | 0.0100 | 3 | 0.6895 | 0.1671 | 0.9582 | 0.2434 | 0.2555 | 0.0748 | False |
| sklearn_digits | adamw | 0.0100 | 4 | 0.6612 | 0.0991 | 0.9749 | 0.2417 | 0.2576 | 0.0742 | False |
| sklearn_digits | fixed_norm_full_gradient | 0.0500 | 0 | 2.1585 | 0.7713 | 0.8802 | 0.0500 | 1.0000 | 0.0526 | False |
| sklearn_digits | fixed_norm_full_gradient | 0.0500 | 1 | 2.1477 | 0.7943 | 0.8357 | 0.0500 | 1.0000 | 0.0529 | False |
| sklearn_digits | fixed_norm_full_gradient | 0.0500 | 2 | 2.1583 | 0.7850 | 0.8134 | 0.0500 | 1.0000 | 0.0532 | False |
| sklearn_digits | fixed_norm_full_gradient | 0.0500 | 3 | 2.1662 | 0.8585 | 0.8412 | 0.0500 | 1.0000 | 0.0528 | False |
| sklearn_digits | fixed_norm_full_gradient | 0.0500 | 4 | 2.1642 | 0.7565 | 0.8886 | 0.0500 | 1.0000 | 0.0532 | False |
| sklearn_digits | fixed_norm_full_gradient | 0.1600 | 0 | 1.6007 | 0.2642 | 0.9331 | 0.1600 | 1.0000 | 0.0530 | False |
| sklearn_digits | fixed_norm_full_gradient | 0.1600 | 1 | 1.5884 | 0.2875 | 0.9164 | 0.1600 | 1.0000 | 0.0529 | False |
| sklearn_digits | fixed_norm_full_gradient | 0.1600 | 2 | 1.6146 | 0.3040 | 0.8886 | 0.1600 | 1.0000 | 0.0532 | False |
| sklearn_digits | fixed_norm_full_gradient | 0.1600 | 3 | 1.6425 | 0.2834 | 0.9248 | 0.1600 | 1.0000 | 0.0531 | False |
| sklearn_digits | fixed_norm_full_gradient | 0.1600 | 4 | 1.6135 | 0.2398 | 0.9359 | 0.1600 | 1.0000 | 0.0532 | False |
| sklearn_digits | fixed_norm_full_gradient | 0.3000 | 0 | 1.2953 | 0.2383 | 0.9304 | 0.3000 | 1.0000 | 0.0526 | False |
| sklearn_digits | fixed_norm_full_gradient | 0.3000 | 1 | 1.2870 | 0.2644 | 0.9081 | 0.3000 | 1.0000 | 0.0530 | False |
| sklearn_digits | fixed_norm_full_gradient | 0.3000 | 2 | 1.3420 | 0.2881 | 0.8969 | 0.3000 | 1.0000 | 0.0532 | False |
| sklearn_digits | fixed_norm_full_gradient | 0.3000 | 3 | 1.3431 | 0.2623 | 0.9136 | 0.3000 | 1.0000 | 0.0529 | False |
| sklearn_digits | fixed_norm_full_gradient | 0.3000 | 4 | 1.2842 | 0.2067 | 0.9415 | 0.3000 | 1.0000 | 0.0533 | False |
| sklearn_digits | nesterov | 0.0300 | 0 | 2.1852 | 0.2276 | 0.9387 | 0.0706 | 0.7569 | 0.0614 | False |
| sklearn_digits | nesterov | 0.0300 | 1 | 2.1726 | 0.2671 | 0.9136 | 0.0707 | 0.7547 | 0.0630 | False |
| sklearn_digits | nesterov | 0.0300 | 2 | 2.1545 | 0.2589 | 0.9025 | 0.0717 | 0.7496 | 0.0618 | False |
| sklearn_digits | nesterov | 0.0300 | 3 | 2.1939 | 0.2592 | 0.9276 | 0.0722 | 0.7560 | 0.0613 | False |
| sklearn_digits | nesterov | 0.0300 | 4 | 2.1795 | 0.2255 | 0.9248 | 0.0706 | 0.7551 | 0.0615 | False |
| sklearn_digits | nesterov | 0.1000 | 0 | 1.4650 | 0.1312 | 0.9582 | 0.1627 | 0.7785 | 0.0612 | False |
| sklearn_digits | nesterov | 0.1000 | 1 | 1.4424 | 0.1205 | 0.9471 | 0.1644 | 0.7802 | 0.0610 | False |
| sklearn_digits | nesterov | 0.1000 | 2 | 1.4254 | 0.1500 | 0.9471 | 0.1569 | 0.7678 | 0.0617 | False |
| sklearn_digits | nesterov | 0.1000 | 3 | 1.5189 | 0.1762 | 0.9554 | 0.1583 | 0.7710 | 0.0612 | False |
| sklearn_digits | nesterov | 0.1000 | 4 | 1.4566 | 0.1064 | 0.9610 | 0.1528 | 0.7816 | 0.0619 | False |
| sklearn_digits | nesterov | 0.3000 | 0 | 1.4120 | 0.0935 | 0.9638 | 0.4818 | 0.6923 | 0.0611 | False |
| sklearn_digits | nesterov | 0.3000 | 1 | 1.5828 | 0.1453 | 0.9471 | 0.5024 | 0.7068 | 0.0613 | False |
| sklearn_digits | nesterov | 0.3000 | 2 | 1.3731 | 0.1876 | 0.9499 | 0.5217 | 0.6992 | 0.0620 | False |
| sklearn_digits | nesterov | 0.3000 | 3 | 1.5478 | 0.1740 | 0.9666 | 0.5851 | 0.6867 | 0.0615 | False |
| sklearn_digits | nesterov | 0.3000 | 4 | 1.6666 | 0.1090 | 0.9666 | 0.6197 | 0.7029 | 0.0614 | False |
| sklearn_digits | normalized_momentum | 0.0300 | 0 | 2.2091 | 1.1259 | 0.7911 | 0.0300 | 0.8032 | 0.0559 | False |
| sklearn_digits | normalized_momentum | 0.0300 | 1 | 2.2082 | 1.1299 | 0.8078 | 0.0300 | 0.8071 | 0.0560 | False |
| sklearn_digits | normalized_momentum | 0.0300 | 2 | 2.2124 | 1.1351 | 0.7270 | 0.0300 | 0.8168 | 0.0562 | False |
| sklearn_digits | normalized_momentum | 0.0300 | 3 | 2.2168 | 1.2126 | 0.7883 | 0.0300 | 0.7995 | 0.0562 | False |
| sklearn_digits | normalized_momentum | 0.0300 | 4 | 2.2135 | 1.1377 | 0.8245 | 0.0300 | 0.8052 | 0.0563 | False |
| sklearn_digits | normalized_momentum | 0.1000 | 0 | 1.7812 | 0.1867 | 0.9387 | 0.1000 | 0.5570 | 0.0560 | False |
| sklearn_digits | normalized_momentum | 0.1000 | 1 | 1.7789 | 0.2085 | 0.9220 | 0.1000 | 0.5598 | 0.0558 | False |
| sklearn_digits | normalized_momentum | 0.1000 | 2 | 1.8097 | 0.1818 | 0.9387 | 0.1000 | 0.5501 | 0.0562 | False |
| sklearn_digits | normalized_momentum | 0.1000 | 3 | 1.8319 | 0.2191 | 0.9304 | 0.1000 | 0.5527 | 0.0558 | False |
| sklearn_digits | normalized_momentum | 0.1000 | 4 | 1.8027 | 0.1872 | 0.9276 | 0.1000 | 0.5541 | 0.0569 | False |
| sklearn_digits | normalized_momentum | 0.3000 | 0 | 0.9806 | 0.1060 | 0.9638 | 0.3000 | 0.4576 | 0.0561 | False |
| sklearn_digits | normalized_momentum | 0.3000 | 1 | 0.9734 | 0.1040 | 0.9582 | 0.3000 | 0.4714 | 0.0557 | False |
| sklearn_digits | normalized_momentum | 0.3000 | 2 | 1.0095 | 0.1624 | 0.9499 | 0.3000 | 0.4512 | 0.0562 | False |
| sklearn_digits | normalized_momentum | 0.3000 | 3 | 1.0261 | 0.2877 | 0.9387 | 0.3000 | 0.4737 | 0.0557 | False |
| sklearn_digits | normalized_momentum | 0.3000 | 4 | 0.9654 | 0.1737 | 0.9387 | 0.3000 | 0.4589 | 0.0561 | False |
| sklearn_digits | sgd_momentum | 0.0300 | 0 | 2.1984 | 0.2459 | 0.9248 | 0.0712 | 0.6226 | 0.0601 | False |
| sklearn_digits | sgd_momentum | 0.0300 | 1 | 2.1888 | 0.2771 | 0.9164 | 0.0698 | 0.6164 | 0.0604 | False |
| sklearn_digits | sgd_momentum | 0.0300 | 2 | 2.1730 | 0.2866 | 0.8997 | 0.0719 | 0.6068 | 0.0605 | False |
| sklearn_digits | sgd_momentum | 0.0300 | 3 | 2.2064 | 0.2803 | 0.9192 | 0.0725 | 0.6276 | 0.0601 | False |
| sklearn_digits | sgd_momentum | 0.0300 | 4 | 2.1941 | 0.2359 | 0.9248 | 0.0693 | 0.6157 | 0.0605 | False |
| sklearn_digits | sgd_momentum | 0.1000 | 0 | 1.5560 | 0.1512 | 0.9582 | 0.1627 | 0.4925 | 0.0604 | False |
| sklearn_digits | sgd_momentum | 0.1000 | 1 | 1.5334 | 0.1297 | 0.9526 | 0.1567 | 0.5014 | 0.0603 | False |
| sklearn_digits | sgd_momentum | 0.1000 | 2 | 1.5221 | 0.1586 | 0.9499 | 0.1564 | 0.4868 | 0.0606 | False |
| sklearn_digits | sgd_momentum | 0.1000 | 3 | 1.6218 | 0.1968 | 0.9499 | 0.1590 | 0.5030 | 0.0602 | False |
| sklearn_digits | sgd_momentum | 0.1000 | 4 | 1.5385 | 0.1285 | 0.9554 | 0.1452 | 0.4828 | 0.0604 | False |
| sklearn_digits | sgd_momentum | 0.3000 | 0 | 1.8435 | 0.2079 | 0.9331 | 0.6274 | 0.4432 | 0.0600 | False |
| sklearn_digits | sgd_momentum | 0.3000 | 1 | 1.1325 | 0.1495 | 0.9387 | 0.3986 | 0.4546 | 0.0601 | False |
| sklearn_digits | sgd_momentum | 0.3000 | 2 | 1.1031 | 0.2045 | 0.9443 | 0.3805 | 0.4387 | 0.0604 | False |
| sklearn_digits | sgd_momentum | 0.3000 | 3 | 1.7356 | 0.1931 | 0.9610 | 0.5221 | 0.4399 | 0.0602 | False |
| sklearn_digits | sgd_momentum | 0.3000 | 4 | 1.5553 | 0.1148 | 0.9638 | 0.4611 | 0.4440 | 0.0605 | False |
| sklearn_digits | sign_momentum | 0.0003 | 0 | 2.2414 | 1.5133 | 0.7688 | 0.0363 | 0.4706 | 0.0538 | False |
| sklearn_digits | sign_momentum | 0.0003 | 1 | 2.2384 | 1.4723 | 0.8245 | 0.0365 | 0.4795 | 0.0540 | False |
| sklearn_digits | sign_momentum | 0.0003 | 2 | 2.2414 | 1.4899 | 0.7298 | 0.0364 | 0.4809 | 0.0543 | False |
| sklearn_digits | sign_momentum | 0.0003 | 3 | 2.2470 | 1.5486 | 0.7688 | 0.0361 | 0.4622 | 0.0541 | False |
| sklearn_digits | sign_momentum | 0.0003 | 4 | 2.2393 | 1.4776 | 0.7883 | 0.0367 | 0.4761 | 0.0547 | False |
| sklearn_digits | sign_momentum | 0.0010 | 0 | 1.9775 | 0.2124 | 0.9387 | 0.1210 | 0.3353 | 0.0538 | False |
| sklearn_digits | sign_momentum | 0.0010 | 1 | 1.9498 | 0.2166 | 0.9248 | 0.1219 | 0.3392 | 0.0540 | False |
| sklearn_digits | sign_momentum | 0.0010 | 2 | 1.9736 | 0.2155 | 0.9304 | 0.1209 | 0.3362 | 0.0543 | False |
| sklearn_digits | sign_momentum | 0.0010 | 3 | 1.9921 | 0.2399 | 0.9276 | 0.1204 | 0.3332 | 0.0538 | False |
| sklearn_digits | sign_momentum | 0.0010 | 4 | 1.9614 | 0.1873 | 0.9471 | 0.1226 | 0.3346 | 0.0543 | False |
| sklearn_digits | sign_momentum | 0.0030 | 0 | 1.1463 | 0.1278 | 0.9554 | 0.3621 | 0.2307 | 0.0538 | False |
| sklearn_digits | sign_momentum | 0.0030 | 1 | 1.1184 | 0.1075 | 0.9694 | 0.3655 | 0.2439 | 0.0538 | False |
| sklearn_digits | sign_momentum | 0.0030 | 2 | 1.1806 | 0.1729 | 0.9610 | 0.3634 | 0.2390 | 0.0540 | False |
| sklearn_digits | sign_momentum | 0.0030 | 3 | 1.1838 | 0.1847 | 0.9582 | 0.3594 | 0.2382 | 0.0541 | False |
| sklearn_digits | sign_momentum | 0.0030 | 4 | 1.1361 | 0.1232 | 0.9610 | 0.3672 | 0.2347 | 0.0542 | False |

## Gate Assessment
```json
{
  "reason": "promote only if a simple method clears the AdamW margin on at least two settings/seeds; no C11 setting cleared it",
  "recommendation": "stop",
  "task_assessments": [
    {
      "acc_seed_hits_ge_0p02": 0,
      "auc_gain_vs_adamw": -0.44018785307269903,
      "auc_seed_hits_ge_3pct": 0,
      "best_simple_acc_lr_or_norm": 0.003,
      "best_simple_acc_optimizer": "sign_momentum",
      "best_simple_auc_lr_or_norm": 0.3,
      "best_simple_auc_optimizer": "normalized_momentum",
      "final_acc_gain_vs_adamw": -0.002228415012359708,
      "recommendation": "stop",
      "seed_count": 5,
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
- fashion_mnist_subset: /home/agent/.cache: RuntimeError: Dataset not found. You can use download=True to download it

## Recommended Next Step
Stop as a baseline audit unless a manager wants a larger two-task confirmation with a local Fashion-MNIST or cached torchvision setup. If promoted later, rerun AdamW, SGD/Nesterov, normalized momentum, and fixed-norm full-gradient on a second cached task with predeclared small grids.
