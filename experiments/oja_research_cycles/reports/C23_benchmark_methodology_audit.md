# C23 Benchmark Methodology Audit

## Summary

C23 promotes the benchmark-methodology lane. The reusable falsification harness downgraded more than the required three historical false positives or near-positives and produced concrete gates for future optimizer probes. The strongest measured catches are LR-budget flips in C13/C16, C18's permissive OR gate and same-byte-only dominance, C18/C19 early-AUC harm, mixed seed signs, task-local method identity, and persistent-only memory accounting. This is a methodology result over existing artifacts only; it is not a new optimizer benchmark.

Artifacts produced:

- Script: `/workspace/research/cycle-benchmark-methodology-audit/c23_claim_risk_flags.py`
- Recomputed flags: `/workspace/research/cycle-benchmark-methodology-audit/claim_risk_flags.csv`
- Recomputed summary: `/workspace/research/cycle-benchmark-methodology-audit/claim_risk_flags.json`

## Evidence Reviewed

Reports reviewed:

- `/workspace/reports/C10_layerwise_budget_curriculum.md`
- `/workspace/reports/C12_vonly_adamw_audit.md`
- `/workspace/reports/C13_adamw_discrepancy_audit.md`
- `/workspace/reports/C16_fair_lr_c10_replay.md`
- `/workspace/reports/C18_memory_efficient_state_pareto.md`
- `/workspace/reports/C18b_pareto_confirmation.md`
- `/workspace/reports/C19_sign_lion_one_state_audit.md`
- `/workspace/reports/C21_memory_frontier_audit.md`
- `/workspace/reports/C22_next_direction_scout.md`

Machine artifacts sampled or recomputed:

- C13 attribution/config/seed/step CSVs under `/workspace/research/cycle-adamw-discrepancy-audit/artifacts/C13_adamw_discrepancy_audit_20260501T000000Z/`
- C16 winners/config/seed/step CSVs under `/workspace/research/cycle-fair-lr-c10-replay/artifacts/C16_fair_lr_c10_replay_20260501T000000Z/`
- C18 best/config/seed/frontier/summary artifacts under `/workspace/research/cycle-memory-efficient-state-pareto/artifacts/C18_memory_efficient_state_pareto_20260501T035400Z/`
- C18b gate/config/seed/frontier/summary artifacts under `/workspace/research/cycle-memory-efficient-state-pareto/artifacts/C18b_pareto_confirmation_20260501T000000Z/`
- C19 `gate.json`, by-config/by-optimizer/winner/trajectory CSVs under `/workspace/research/cycle-sign-lion-one-state-audit/artifacts/C19_sign_lion_full_20260501T035800Z/`
- C21 recomputation outputs under `/workspace/research/cycle-memory-efficient-frontier-audit/`

Commands run:

```bash
uv run python /workspace/research/cycle-benchmark-methodology-audit/c23_claim_risk_flags.py
uv run python -m py_compile /workspace/research/cycle-benchmark-methodology-audit/c23_claim_risk_flags.py
```

No training, GPU, or git was used.

## Historical Catch Table

| Historical claim or near-positive | Stricter gate | Measured or inferred evidence | C23 judgment |
| --- | --- | --- | --- |
| C10 all-vonly/momentum and layerwise allocation looked favorable versus under-tuned Adam. | LR budget flips; fair family LR grid. | Measured: C13 `lr_grid` caused winner-family flips on `32/32` matched pairs for early-AUC and final-loss metrics; C16 fair replay gave full-Adam `10/10` early-AUC wins at WD=0. | Caught. Future probes must give Adam/AdamW family-specific LR budget before claiming a simple method win. |
| C18 manager gate promoted `vonly_adamw` on `2/3` tasks. | Loss+accuracy AND gate. | Measured: C18 `vonly_adamw` OR-passed `mnist,sklearn_digits`, but AND-passed only `mnist`. | Caught. OR gates may label metric tradeoffs as wins. |
| C18 same-byte controls missed lower-byte competitors. | Same-or-lower-byte dominance. | Measured: C18 `sklearn_digits:vonly_adamw` and `sgd_momentum` were dominated by lower-byte `adafactor_factored_v_proxy`; `fashion_mnist:lion_sign_proxy` was dominated by `nesterov`. | Caught. Dominance must scan all tested methods at equal or lower bytes, not a narrow same-byte band. |
| C18 low-state methods looked viable on final metrics. | Early-AUC harm guardrail. | Measured: C18 OR-pass examples had early-AUC harm vs AdamW: `mnist:vonly_adamw` `+24.95%`, `sklearn_digits:vonly_adamw` `+42.64%`, `fashion_mnist:nesterov` `+29.35%`. | Caught. Final-only positives are downgraded unless early training speed is explicitly irrelevant. |
| C19 sign/Lion had task-level near-positives. | Early-AUC harm plus controls. | Measured: C19 `early_ok=false` on all three tasks; Fashion and sklearn still matched AdamW/control conditions on final metrics. | Caught. Sign/Lion is a useful control, not a promoted method. |
| C18 broad memory-efficient frontier claim. | Stable method identity across tasks. | Measured/inferred: C18 winners were task-specific: Fashion favored `nesterov`, MNIST favored `vonly_adamw`, sklearn favored Adafactor-like/quantized proxies. C21 flagged OR-gate-only or task-local methods. | Caught. Report as local proxy frontier, not a stable optimizer result. |
| C18 few-seed rankings looked stronger than supported. | Seed sign consistency. | Measured: examples had mixed per-seed loss signs vs AdamW, including `fashion_mnist:lion_sign_proxy +,-,+`, `fashion_mnist:nesterov -,-,+`, `mnist:adafactor_factored_v_proxy +,+,-`. | Caught as uncertainty. Mixed signs require more seeds or narrower language. |
| C18 persistent-byte wins looked like memory wins. | Persistent vs transient/total-memory accounting. | Measured: some low-persistent-byte proxies had AdamW-sized transient upper bounds; C21 also showed transient views remove or downgrade parts of the frontier. | Caught. Future memory claims must report persistent, transient workspace, and total-training-memory lower bound. |
| C18 proxy methods looked comparable to named optimizers. | Proxy faithfulness labels and tests. | Inferred from reports/code labels: Adafactor/SM3/quantized/grouped/Lion rows were explicitly local proxies or Lion-like variants, not faithful library implementations. | Caught as claim-scope restriction. Proxy rows may falsify local ideas but cannot establish external optimizer superiority. |
| C18 manager promotion. | C18b stricter composite gate. | Measured: C18b had candidate passes `0`, task passes `0/3`, and early-AUC harm on `54/54` gate rows. | Caught. The stricter methodology changed the decision. |

## Falsification Rubric

Use this checklist before any optimizer probe can be treated as progress:

1. **Task identity and claim identity**
   - Declare whether the claim is about one task/config, a method family, a faithful external optimizer, or a local proxy.
   - Promotion needs the same method identity on the required number of tasks. A different winner per task is a frontier observation, not a method win.

2. **Budget and tuning fairness**
   - Predeclare comparable LR/WD/schedule budgets per optimizer family.
   - Include tuned AdamW/Adam, SGD+momentum/Nesterov, sign/Lion-like, and the nearest same-state controls.
   - Run an LR-budget flip check: if adding a fair baseline LR grid reverses the ranking, downgrade the old result.

3. **Metric gates**
   - Default quality gate is final loss within `1%` of tuned AdamW **and** final accuracy within `0.5` pp.
   - OR gates may be reported only as exploratory diagnostics.
   - Early-loss AUC harm above `3%` versus tuned AdamW is a downgrade unless time-to-quality is declared irrelevant before the run.

4. **Memory gates**
   - State savings are not enough. Candidate must be undominated by any equal-or-lower-persistent-byte method on required metrics.
   - Report persistent optimizer state, transient optimizer workspace, and total-training-memory lower bound: parameters + gradients + persistent state + transient workspace.
   - Separate fp32 element counts, quantized payload bytes, metadata bytes, scalar counters, master weights, and per-parameter buffers.

5. **Seed and variance gates**
   - Report paired seed deltas versus tuned AdamW for loss, accuracy, and early AUC.
   - A single-seed or mixed-sign result can justify a rerun, not a promoted optimizer decision.
   - Promotion beyond local probe should require at least `5` seeds or a stated variance argument.

6. **Proxy faithfulness**
   - Name local approximations with `_proxy` or `-like`.
   - Proxy rows can be used for falsification and control pressure, but external optimizer claims require unit tests against the intended update equations or an official implementation.

7. **Decision labels**
   - `promote`: passes the predeclared gates and survives dominance, early-AUC, seed, and memory checks.
   - `revise`: promising but blocked by one concrete missing artifact or stricter rerun.
   - `stop`: fails the relevant gate or is explained by simpler controls.
   - `local proxy only`: useful for stress-testing, not a method claim.

## Recommended Table Schema

Future reports should emit one row per `{run_id, task, model, split, seed, optimizer, method_family, config_id}` plus derived aggregate tables. Required fields:

| Field | Purpose |
| --- | --- |
| `run_id`, `cycle_id`, `artifact_version`, `created_utc` | Reproducible join keys across reports and recomputation scripts. |
| `task`, `dataset_path`, `dataset_fingerprint`, `split_id`, `train_n`, `eval_n`, `model_id`, `model_param_count` | Prevent task/split identity leakage and allow cross-task grouping. |
| `seed`, `data_seed`, `init_seed`, `batch_order_seed` | Paired seed comparisons and sign consistency. |
| `optimizer`, `method_family`, `method_identity`, `is_proxy`, `proxy_target`, `implementation_path` | Stable method identity and proxy faithfulness. |
| `lr`, `weight_decay`, `schedule_id`, `warmup_steps`, `batch_size`, `steps`, `eval_every`, `early_auc_steps` | Tuning-budget and horizon comparability. |
| `config_id`, `tuning_budget_id`, `baseline_group`, `is_primary_metric_config` | Prevent hidden cherry-picking across metric-specific LRs. |
| `initial_loss`, `initial_acc`, `early_loss_auc`, `full_loss_auc`, `final_loss`, `final_acc`, `time_to_target_loss`, `time_to_target_acc` | Recompute final, AUC, and speed gates. |
| `adamw_ref_config_id`, `adamw_ref_loss`, `adamw_ref_acc`, `adamw_ref_early_auc` | Direct paired gate recomputation. |
| `state_bytes_persistent`, `state_bytes_transient_upper`, `param_bytes`, `grad_bytes`, `master_weight_bytes`, `metadata_bytes`, `total_memory_lower_bound_bytes`, `peak_rss_mb`, `peak_cuda_gb` | Persistent-vs-transient/total accounting. |
| `nonfinite`, `steps_completed`, `wall_time_sec`, `update_norm_mean`, `update_cos_to_grad_mean`, `grad_norm_mean` | Sanity and failure-mode checks. |
| `loss_gap_vs_ref`, `acc_gap_vs_ref_pp`, `early_auc_gap_vs_ref_frac`, `state_saving_vs_ref`, `dominated_by`, `loss_ok`, `acc_ok`, `early_ok`, `state_ok`, `not_dominated`, `gate_pass` | Derived fields for transparent report gates. |

Recommended sidecar tables:

- `config_means.csv`: grouped by task/method/config with mean/std/n.
- `seed_pairs.csv`: paired deltas and sign strings vs AdamW and nearest control.
- `dominance.csv`: persistent, transient, and total-memory dominance by loss, accuracy, and both.
- `gate.csv`: one row per candidate/config with all boolean gate components.
- `claim_risk_flags.csv`: one row per failed or downgraded claim risk.

## C23 Gate Assessment

C23 methodology gate: **promote**.

Measured script output:

```json
{
  "decision": "promote",
  "caught_flag_count": 10,
  "caught_gate_counts": {
    "LR budget flips": 2,
    "loss+accuracy AND gates": 1,
    "same-or-lower-byte dominance": 1,
    "early-AUC harm": 2,
    "persistent-vs-transient/total-memory accounting": 1,
    "seed sign consistency": 1,
    "stricter composite gate": 1,
    "task identity / no stable method identity": 1
  }
}
```

The promote decision is for the methodology harness, not for any optimizer. The practical next gate is: future optimizer probes must emit the recommended tables and pass LR-budget, AND-metric, same-or-lower-byte dominance, early-AUC, seed-sign, method-identity, proxy-faithfulness, and memory-accounting checks before promotion.

## Limitations

- The script is intentionally lightweight and does not parse every historical artifact format. It covers decision-relevant C13, C16, C18, C18b, C19, and C21 artifacts.
- C10 and C12 are used mainly through reports and downstream C13/C16 evidence; C23 did not rerun their original probes.
- Proxy-faithfulness conclusions are inferred from report labels and described implementation scope, not from new equation-level unit tests.
- Total-memory accounting is still a lower-bound recommendation; historical artifacts do not consistently include parameter, gradient, master-weight, and allocator peak details.
- The harness is calibrated to this portfolio's small CPU probes. Larger benchmarks should keep these gates but may need task-specific tolerances.

## Next Use

Use `c23_claim_risk_flags.py` as the first post-processing step for new optimizer-probe artifacts. A future run should be blocked from promotion unless it emits the schema above and the gate table shows:

- no fair-LR baseline reversal,
- final loss and final accuracy both within tolerance,
- early-AUC harm within the predeclared bound,
- no same-or-lower-byte dominator,
- stable method identity across the required tasks,
- acceptable paired seed signs,
- explicit proxy or faithful-implementation status,
- persistent, transient, and total-memory views.
