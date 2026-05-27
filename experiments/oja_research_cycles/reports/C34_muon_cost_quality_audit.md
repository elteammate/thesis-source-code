# C34 Muon Cost-Quality Audit

## Summary

Decision: `stop`. no lower-cost Muon variant matched both full Muon and tuned AdamW on quality while showing a clear cost benefit

This is a bounded local cost/quality audit of Muon-like orthogonalized matrix momentum, not a novelty claim and not a faithful distributed Muon implementation. Matrix parameters use momentum followed by Newton-Schulz or exact-SVD polar updates; vector and bias parameters use momentum updates.

## Method

- Run ID: `C34_muon_cost_quality_audit_20260501T000100Z`
- Tasks: `sklearn_digits, mnist`
- Seeds: `0,1,2`
- Steps: `120` minibatch steps, eval every `5`, early-loss AUC through step `40`.
- Batch size: `128`.
- Device: `cpu`; torch threads: `2`.
- Stop criterion: complete the configured sweep within the 30 minute cap and stop immediately on nonfinite loss for a config.
- Gate: lower-cost Muon must be <=1% worse than best AdamW/full-Muon final loss, >= within 0.5 pp final accuracy, <=3% worse early-loss AUC, and >=5% wall or >=20% op-proxy cheaper than full Muon.
- Approximations: Muon rows are local proxies. Newton-Schulz matmul counts are operation-count proxies; exact SVD control uses a coarse proxy and is present only because matrices are tiny.

Commands:

```bash
uv run python -m py_compile /workspace/research/cycle-muon-cost-quality-audit/muon_cost_quality_audit.py
uv run --with torch --with scikit-learn --with numpy --with datasets python /workspace/research/cycle-muon-cost-quality-audit/muon_cost_quality_audit.py --run-id C34_smoke_20260501T000000Z --tasks sklearn_digits --seeds 0 --steps 5 --early-steps 5 --eval-every 5 --skip-exact-polar
uv run --with torch --with scikit-learn --with numpy --with datasets python /workspace/research/cycle-muon-cost-quality-audit/muon_cost_quality_audit.py --run-id C34_muon_cost_quality_audit_20260501T000100Z
uv run --with torch python - <<'PY'
import importlib.util
import sys
from pathlib import Path
import torch
p = Path('/workspace/research/cycle-muon-cost-quality-audit/muon_cost_quality_audit.py')
spec = importlib.util.spec_from_file_location('c34', p)
mod = importlib.util.module_from_spec(spec)
sys.modules['c34'] = mod
spec.loader.exec_module(mod)
for shape in [(8, 4), (4, 8), (6, 6)]:
    x = torch.randn(*shape)
    q = mod.zeropower_newton_schulz(x, 5)
    assert q.shape == x.shape
    assert torch.isfinite(q).all()
print('newton_schulz_shape_finite_ok')
PY
```

Artifacts:

- Artifact directory: `/workspace/research/cycle-muon-cost-quality-audit/artifacts/C34_muon_cost_quality_audit_20260501T000100Z`
- Seed results: `/workspace/research/cycle-muon-cost-quality-audit/artifacts/C34_muon_cost_quality_audit_20260501T000100Z/seed_results.csv`
- Config means: `/workspace/research/cycle-muon-cost-quality-audit/artifacts/C34_muon_cost_quality_audit_20260501T000100Z/config_means.csv`
- Best by optimizer: `/workspace/research/cycle-muon-cost-quality-audit/artifacts/C34_muon_cost_quality_audit_20260501T000100Z/best_by_optimizer.csv`
- Gate JSON: `/workspace/research/cycle-muon-cost-quality-audit/artifacts/C34_muon_cost_quality_audit_20260501T000100Z/gate.json`
- JSONL log: `/workspace/research/cycle-muon-cost-quality-audit/artifacts/C34_muon_cost_quality_audit_20260501T000100Z/events.jsonl`

## Gate Results

| task | candidate | config | pass | loss_ok | acc_ok | early_ok | wall_benefit | op_benefit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mnist | muon_ns3 | muon_ns3_lr0.03_wd0.01_ns3_cad1 | False | True | True | False | True | True |
| sklearn_digits | muon_ns3 | muon_ns3_lr0.03_wd0.01_ns3_cad1 | False | True | True | False | True | True |

## Best Per Optimizer

| task | optimizer | best_auc_config | early_auc | final_loss | final_acc | wall_sec | ns_steps | op_proxy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mnist | adamw | adamw_lr0.01_wd0.01 | 0.7224 | 0.3987 | 0.9121 | 0.105 | 0.0 | 0 |
| mnist | muon_ns1 | muon_ns1_lr0.03_wd0.01_ns1_cad1 | 1.4281 | 0.3995 | 0.8936 | 0.153 | 360.0 | 4092638400 |
| mnist | muon_ns3 | muon_ns3_lr0.03_wd0.01_ns3_cad1 | 1.3190 | 0.3331 | 0.9258 | 0.227 | 1080.0 | 12277915200 |
| mnist | muon_ns5 | muon_ns5_lr0.03_wd0.01_ns5_cad1 | 1.3072 | 0.3485 | 0.9215 | 0.299 | 1800.0 | 20463192000 |
| mnist | muon_ns5_cadence4 | muon_ns5_cadence4_lr0.03_wd0.01_ns5_cad4 | 1.3857 | 0.3611 | 0.9062 | 0.156 | 450.0 | 5115798000 |
| mnist | muon_svd_exact | muon_svd_exact_lr0.03_wd0.01_ns0_cad1 | 1.2334 | 0.3957 | 0.9121 | 0.547 | 0.0 | 11205895680 |
| mnist | nesterov | nesterov_lr0.1_wd0.01 | 1.3072 | 0.3551 | 0.9056 | 0.085 | 0.0 | 0 |
| mnist | sgd_momentum | sgd_momentum_lr0.1_wd0.01 | 1.3886 | 0.3459 | 0.9049 | 0.084 | 0.0 | 0 |
| sklearn_digits | adamw | adamw_lr0.01_wd0.01 | 0.6921 | 0.1202 | 0.9619 | 0.044 | 0.0 | 0 |
| sklearn_digits | muon_ns1 | muon_ns1_lr0.03_wd0.01_ns1_cad1 | 1.5705 | 0.1395 | 0.9601 | 0.058 | 360.0 | 446758080 |
| sklearn_digits | muon_ns3 | muon_ns3_lr0.03_wd0.01_ns3_cad1 | 1.5313 | 0.0873 | 0.9740 | 0.077 | 1080.0 | 1340274240 |
| sklearn_digits | muon_ns5 | muon_ns5_lr0.03_wd0.01_ns5_cad1 | 1.5138 | 0.0990 | 0.9731 | 0.097 | 1800.0 | 2233790400 |
| sklearn_digits | muon_ns5_cadence4 | muon_ns5_cadence4_lr0.03_wd0.01_ns5_cad4 | 1.5632 | 0.1042 | 0.9675 | 0.056 | 450.0 | 558447600 |
| sklearn_digits | muon_svd_exact | muon_svd_exact_lr0.03_wd0.01_ns0_cad1 | 1.4081 | 0.0851 | 0.9749 | 0.138 | 0.0 | 1719989760 |
| sklearn_digits | nesterov | nesterov_lr0.3_wd0.01 | 1.3704 | 0.1004 | 0.9694 | 0.033 | 0.0 | 0 |
| sklearn_digits | sgd_momentum | sgd_momentum_lr0.3_wd0.01 | 1.1928 | 0.1273 | 0.9629 | 0.032 | 0.0 | 0 |

## Config Means

| task | optimizer | config | n | early_auc | final_loss | final_acc | wall_sec | ns_steps | polar_calls | op_proxy | state_bytes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mnist | adamw | adamw_lr0.001_wd0.01 | 3 | 1.4465 | 0.3797 | 0.8939 | 0.106 | 0.0 | 0.0 | 0 | 946256 |
| mnist | adamw | adamw_lr0.003_wd0.01 | 3 | 0.9161 | 0.3534 | 0.9082 | 0.105 | 0.0 | 0.0 | 0 | 946256 |
| mnist | adamw | adamw_lr0.01_wd0.01 | 3 | 0.7224 | 0.3987 | 0.9121 | 0.105 | 0.0 | 0.0 | 0 | 946256 |
| mnist | muon_ns1 | muon_ns1_lr0.003_wd0.01_ns1_cad1 | 3 | 2.2628 | 1.8281 | 0.6126 | 0.154 | 360.0 | 360.0 | 4092638400 | 945192 |
| mnist | muon_ns1 | muon_ns1_lr0.01_wd0.01_ns1_cad1 | 3 | 2.1033 | 0.5361 | 0.8516 | 0.153 | 360.0 | 360.0 | 4092638400 | 945192 |
| mnist | muon_ns1 | muon_ns1_lr0.03_wd0.01_ns1_cad1 | 3 | 1.4281 | 0.3995 | 0.8936 | 0.153 | 360.0 | 360.0 | 4092638400 | 945192 |
| mnist | muon_ns3 | muon_ns3_lr0.003_wd0.01_ns3_cad1 | 3 | 2.2580 | 1.7922 | 0.7493 | 0.227 | 1080.0 | 360.0 | 12277915200 | 945192 |
| mnist | muon_ns3 | muon_ns3_lr0.01_wd0.01_ns3_cad1 | 3 | 2.0827 | 0.3680 | 0.9017 | 0.229 | 1080.0 | 360.0 | 12277915200 | 945192 |
| mnist | muon_ns3 | muon_ns3_lr0.03_wd0.01_ns3_cad1 | 3 | 1.3190 | 0.3331 | 0.9258 | 0.227 | 1080.0 | 360.0 | 12277915200 | 945192 |
| mnist | muon_ns5 | muon_ns5_lr0.003_wd0.01_ns5_cad1 | 3 | 2.2575 | 1.7822 | 0.7591 | 0.299 | 1800.0 | 360.0 | 20463192000 | 945192 |
| mnist | muon_ns5 | muon_ns5_lr0.01_wd0.01_ns5_cad1 | 3 | 2.0797 | 0.3481 | 0.9079 | 0.298 | 1800.0 | 360.0 | 20463192000 | 945192 |
| mnist | muon_ns5 | muon_ns5_lr0.03_wd0.01_ns5_cad1 | 3 | 1.3072 | 0.3485 | 0.9215 | 0.299 | 1800.0 | 360.0 | 20463192000 | 945192 |
| mnist | muon_ns5_cadence4 | muon_ns5_cadence4_lr0.003_wd0.01_ns5_cad4 | 3 | 2.2593 | 1.7919 | 0.7536 | 0.156 | 450.0 | 90.0 | 5115798000 | 945192 |
| mnist | muon_ns5_cadence4 | muon_ns5_cadence4_lr0.01_wd0.01_ns5_cad4 | 3 | 2.0962 | 0.3705 | 0.9001 | 0.156 | 450.0 | 90.0 | 5115798000 | 945192 |
| mnist | muon_ns5_cadence4 | muon_ns5_cadence4_lr0.03_wd0.01_ns5_cad4 | 3 | 1.3857 | 0.3611 | 0.9062 | 0.156 | 450.0 | 90.0 | 5115798000 | 945192 |
| mnist | muon_svd_exact | muon_svd_exact_lr0.003_wd0.01_ns0_cad1 | 3 | 2.2521 | 1.7008 | 0.7865 | 0.549 | 0.0 | 360.0 | 11205895680 | 945192 |
| mnist | muon_svd_exact | muon_svd_exact_lr0.01_wd0.01_ns0_cad1 | 3 | 2.0477 | 0.3101 | 0.9154 | 0.550 | 0.0 | 360.0 | 11205895680 | 945192 |
| mnist | muon_svd_exact | muon_svd_exact_lr0.03_wd0.01_ns0_cad1 | 3 | 1.2334 | 0.3957 | 0.9121 | 0.547 | 0.0 | 360.0 | 11205895680 | 945192 |
| mnist | nesterov | nesterov_lr0.03_wd0.01 | 3 | 1.9962 | 0.4042 | 0.8903 | 0.085 | 0.0 | 0.0 | 0 | 473128 |
| mnist | nesterov | nesterov_lr0.1_wd0.01 | 3 | 1.3072 | 0.3551 | 0.9056 | 0.085 | 0.0 | 0.0 | 0 | 473128 |
| mnist | nesterov | nesterov_lr0.3_wd0.01 | 3 | 1.6719 | 0.4592 | 0.8919 | 0.085 | 0.0 | 0.0 | 0 | 473128 |
| mnist | sgd_momentum | sgd_momentum_lr0.03_wd0.01 | 3 | 2.0438 | 0.4237 | 0.8828 | 0.083 | 0.0 | 0.0 | 0 | 473128 |
| mnist | sgd_momentum | sgd_momentum_lr0.1_wd0.01 | 3 | 1.3886 | 0.3459 | 0.9049 | 0.084 | 0.0 | 0.0 | 0 | 473128 |
| mnist | sgd_momentum | sgd_momentum_lr0.3_wd0.01 | 3 | 1.4404 | 0.4904 | 0.8747 | 0.084 | 0.0 | 0.0 | 0 | 473128 |
| sklearn_digits | adamw | adamw_lr0.001_wd0.01 | 3 | 2.0235 | 0.2913 | 0.9276 | 0.048 | 0.0 | 0.0 | 0 | 132176 |
| sklearn_digits | adamw | adamw_lr0.003_wd0.01 | 3 | 1.2805 | 0.1471 | 0.9564 | 0.044 | 0.0 | 0.0 | 0 | 132176 |
| sklearn_digits | adamw | adamw_lr0.01_wd0.01 | 3 | 0.6921 | 0.1202 | 0.9619 | 0.044 | 0.0 | 0.0 | 0 | 132176 |
| sklearn_digits | muon_ns1 | muon_ns1_lr0.003_wd0.01_ns1_cad1 | 3 | 2.2671 | 1.9642 | 0.7391 | 0.058 | 360.0 | 360.0 | 446758080 | 131368 |
| sklearn_digits | muon_ns1 | muon_ns1_lr0.01_wd0.01_ns1_cad1 | 3 | 2.1505 | 0.5487 | 0.8867 | 0.058 | 360.0 | 360.0 | 446758080 | 131368 |
| sklearn_digits | muon_ns1 | muon_ns1_lr0.03_wd0.01_ns1_cad1 | 3 | 1.5705 | 0.1395 | 0.9601 | 0.058 | 360.0 | 360.0 | 446758080 | 131368 |
| sklearn_digits | muon_ns3 | muon_ns3_lr0.003_wd0.01_ns3_cad1 | 3 | 2.2654 | 1.9696 | 0.8152 | 0.077 | 1080.0 | 360.0 | 1340274240 | 131368 |
| sklearn_digits | muon_ns3 | muon_ns3_lr0.01_wd0.01_ns3_cad1 | 3 | 2.1473 | 0.4680 | 0.9109 | 0.077 | 1080.0 | 360.0 | 1340274240 | 131368 |
| sklearn_digits | muon_ns3 | muon_ns3_lr0.03_wd0.01_ns3_cad1 | 3 | 1.5313 | 0.0873 | 0.9740 | 0.077 | 1080.0 | 360.0 | 1340274240 | 131368 |
| sklearn_digits | muon_ns5 | muon_ns5_lr0.003_wd0.01_ns5_cad1 | 3 | 2.2643 | 1.9613 | 0.8208 | 0.096 | 1800.0 | 360.0 | 2233790400 | 131368 |
| sklearn_digits | muon_ns5 | muon_ns5_lr0.01_wd0.01_ns5_cad1 | 3 | 2.1426 | 0.4413 | 0.9201 | 0.096 | 1800.0 | 360.0 | 2233790400 | 131368 |
| sklearn_digits | muon_ns5 | muon_ns5_lr0.03_wd0.01_ns5_cad1 | 3 | 1.5138 | 0.0990 | 0.9731 | 0.097 | 1800.0 | 360.0 | 2233790400 | 131368 |
| sklearn_digits | muon_ns5_cadence4 | muon_ns5_cadence4_lr0.003_wd0.01_ns5_cad4 | 3 | 2.2649 | 1.9651 | 0.8152 | 0.056 | 450.0 | 90.0 | 558447600 | 131368 |
| sklearn_digits | muon_ns5_cadence4 | muon_ns5_cadence4_lr0.01_wd0.01_ns5_cad4 | 3 | 2.1491 | 0.4583 | 0.9164 | 0.056 | 450.0 | 90.0 | 558447600 | 131368 |
| sklearn_digits | muon_ns5_cadence4 | muon_ns5_cadence4_lr0.03_wd0.01_ns5_cad4 | 3 | 1.5632 | 0.1042 | 0.9675 | 0.056 | 450.0 | 90.0 | 558447600 | 131368 |
| sklearn_digits | muon_svd_exact | muon_svd_exact_lr0.003_wd0.01_ns0_cad1 | 3 | 2.2611 | 1.9049 | 0.8468 | 0.138 | 0.0 | 360.0 | 1719989760 | 131368 |
| sklearn_digits | muon_svd_exact | muon_svd_exact_lr0.01_wd0.01_ns0_cad1 | 3 | 2.1219 | 0.3125 | 0.9396 | 0.138 | 0.0 | 360.0 | 1719989760 | 131368 |
| sklearn_digits | muon_svd_exact | muon_svd_exact_lr0.03_wd0.01_ns0_cad1 | 3 | 1.4081 | 0.0851 | 0.9749 | 0.138 | 0.0 | 360.0 | 1719989760 | 131368 |
| sklearn_digits | nesterov | nesterov_lr0.03_wd0.01 | 3 | 2.1783 | 0.2567 | 0.9220 | 0.033 | 0.0 | 0.0 | 0 | 66088 |
| sklearn_digits | nesterov | nesterov_lr0.1_wd0.01 | 3 | 1.4599 | 0.1350 | 0.9591 | 0.033 | 0.0 | 0.0 | 0 | 66088 |
| sklearn_digits | nesterov | nesterov_lr0.3_wd0.01 | 3 | 1.3704 | 0.1004 | 0.9694 | 0.033 | 0.0 | 0.0 | 0 | 66088 |
| sklearn_digits | sgd_momentum | sgd_momentum_lr0.03_wd0.01 | 3 | 2.1931 | 0.2850 | 0.9099 | 0.032 | 0.0 | 0.0 | 0 | 66088 |
| sklearn_digits | sgd_momentum | sgd_momentum_lr0.1_wd0.01 | 3 | 1.5455 | 0.1460 | 0.9526 | 0.032 | 0.0 | 0.0 | 0 | 66088 |
| sklearn_digits | sgd_momentum | sgd_momentum_lr0.3_wd0.01 | 3 | 1.1928 | 0.1273 | 0.9629 | 0.032 | 0.0 | 0.0 | 0 | 66088 |

## Paired Seed Signs Versus Tuned AdamW

Signs are good-direction signs relative to the tuned AdamW early-AUC config for each optimizer: `+` means candidate better on that seed, `-` means worse, `0` means tied.

| task | optimizer | config | n | loss | acc | early_auc |
| --- | --- | --- | --- | --- | --- | --- |
| mnist | muon_ns1 | muon_ns1_lr0.03_wd0.01_ns1_cad1 | 3 | -+- | --- | --- |
| mnist | muon_ns3 | muon_ns3_lr0.03_wd0.01_ns3_cad1 | 3 | ++- | ++- | --- |
| mnist | muon_ns5 | muon_ns5_lr0.03_wd0.01_ns5_cad1 | 3 | ++- | ++- | --- |
| mnist | muon_ns5_cadence4 | muon_ns5_cadence4_lr0.03_wd0.01_ns5_cad4 | 3 | ++- | 00- | --- |
| mnist | muon_svd_exact | muon_svd_exact_lr0.03_wd0.01_ns0_cad1 | 3 | ++- | +0- | --- |
| mnist | nesterov | nesterov_lr0.1_wd0.01 | 3 | +++ | --- | --- |
| mnist | sgd_momentum | sgd_momentum_lr0.1_wd0.01 | 3 | +++ | --- | --- |
| sklearn_digits | muon_ns1 | muon_ns1_lr0.03_wd0.01_ns1_cad1 | 3 | +-- | +-0 | --- |
| sklearn_digits | muon_ns3 | muon_ns3_lr0.03_wd0.01_ns3_cad1 | 3 | +++ | +++ | --- |
| sklearn_digits | muon_ns5 | muon_ns5_lr0.03_wd0.01_ns5_cad1 | 3 | +++ | +++ | --- |
| sklearn_digits | muon_ns5_cadence4 | muon_ns5_cadence4_lr0.03_wd0.01_ns5_cad4 | 3 | +++ | +0+ | --- |
| sklearn_digits | muon_svd_exact | muon_svd_exact_lr0.03_wd0.01_ns0_cad1 | 3 | +++ | +++ | --- |
| sklearn_digits | nesterov | nesterov_lr0.3_wd0.01 | 3 | +++ | +-+ | --- |
| sklearn_digits | sgd_momentum | sgd_momentum_lr0.3_wd0.01 | 3 | +-+ | +-+ | --- |

## Runtime And Memory

The run used unique artifact paths under `/workspace/research/cycle-muon-cost-quality-audit/artifacts/C34_muon_cost_quality_audit_20260501T000100Z`. Peak CUDA memory is recorded per seed/config and is `0` for CPU runs. Persistent state bytes count optimizer tensors only; total-memory lower bound is parameters plus gradients plus persistent optimizer state.

- Full audit elapsed time: `21.71` seconds on CPU.
- Full audit artifact size: `768K`.
- Max recorded peak RSS in config means: `860.95 MB`.
- Peak CUDA memory: `0.0 GB`; no GPU job was launched.
- Nonfinite configs: `0`.
- Toy Newton-Schulz shape/finite validation passed for `(8,4)`, `(4,8)`, and `(6,6)` matrices.

## Recommendation

Archive as `stop` for this local proxy audit. A promotion would require the same lower-cost Muon identity to pass the C23-style final-loss, final-accuracy, early-AUC, seed-sign, and cost checks on the audited task set; otherwise this remains a cost-only or negative-control result.

## Limitations

- Small MLP tasks only; no transformer, convolutional, distributed, mixed-precision, or large-batch validation.
- Local Muon proxy uses SGD-style momentum for non-matrix parameters.
- LR grids are intentionally small but include tuned AdamW and momentum controls.
- Single run of this harness gives preliminary evidence; seed signs are reported instead of treating means as conclusive.
