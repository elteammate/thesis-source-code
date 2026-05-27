# Stage 3 Result Critique

## Verdict
Revise before any promotion. C18 does not currently support a promoted `vonly_adamw` result or a broad memory-efficient optimizer-state frontier claim. The defensible finding is narrower: C18 found a local proxy Pareto surface on three tiny CPU tasks, with task-specific winners and fragile metric/accounting choices.

## Claimed Or Decision-Relevant Result
C18 run `C18_memory_efficient_state_pareto_20260501T035400Z` reported a manager-encoded `promote` because `vonly_adamw` passed `2/3` tasks under an OR quality gate: within `1%` AdamW final loss or within `0.5` percentage points AdamW accuracy, with at least `50%` persistent optimizer-state saving and a same-byte-control check.

The decisive promoted rows were:

| task | candidate | persistent bytes | final loss vs AdamW | final acc vs AdamW | C18 gate reason |
| --- | ---: | ---: | ---: | ---: | --- |
| `mnist` | `vonly_adamw` | `473128` vs `946256` | `0.3152` vs `0.3624` | `89.58%` vs `89.71%` | passes loss and accuracy tolerance |
| `sklearn_digits` | `vonly_adamw` | `66088` vs `132176` | `0.1641` vs `0.1680` | `94.24%` vs `94.89%` | passes loss only; fails accuracy tolerance by `0.65` pp |

C18 itself also reported task-specific best low-state methods: `nesterov` on Fashion-MNIST, `vonly_adamw` on MNIST, and `adafactor_factored_v_proxy` on sklearn digits.

## Evidence Reviewed
- C18 report: `/workspace/reports/C18_memory_efficient_state_pareto.md`.
- C20 boundary memo: `/workspace/reports/C20_memory_efficient_optimizer_boundary.md`.
- C18 artifacts under `/workspace/research/cycle-memory-efficient-state-pareto/artifacts/C18_memory_efficient_state_pareto_20260501T035400Z/`: summary JSON, config CSV, best CSV, frontier CSV, seed CSV, and steps CSV.
- C18 implementation read-only for accounting/proxy checks: `/workspace/research/cycle-memory-efficient-state-pareto/memory_efficient_state_pareto.py`.
- C21 recomputation script: `/workspace/research/cycle-memory-efficient-frontier-audit/c21_recompute_c18.py`.
- C21 derived artifacts: `c21_c18_dominance.csv`, `c21_c18_gate_variants.csv`, `c21_c18_early_auc.csv`, `c21_c18_seed_uncertainty.csv`, `c21_c18_method_gate_summary.csv`, and `c21_c18_recompute_summary.json`.

Recompute command:

```bash
uv run --with pandas python /workspace/research/cycle-memory-efficient-frontier-audit/c21_recompute_c18.py
```

## Validity Checks
- Same-or-lower-byte dominance, persistent state: `vonly_adamw` does not survive as a 2-task promoted method. It is undominated on MNIST, but on sklearn digits it is dominated on both loss and accuracy by `adafactor_factored_v_proxy`, which uses `2640` persistent bytes versus `66088` for `vonly_adamw`, has lower loss (`0.1460` vs `0.1641`), and higher accuracy (`95.08%` vs `94.24%`). Severity: high.
- C18 same-byte-control check is too weak for the stated decision. The code checks controls within about `10%` of the candidate's persistent bytes, not all same-or-lower-byte competitors. That lets sklearn `vonly_adamw` pass even though a much lower-byte proxy dominates it. Severity: high.
- Metric brittleness: `vonly_adamw` passes loss-only on MNIST and sklearn digits, but passes accuracy-only only on MNIST. Under an AND gate requiring both loss and accuracy tolerance, `vonly_adamw` passes only `1/3` tasks. Severity: high.
- OR-gate artifacts: sklearn `quantized_v_proxy` and `sgd_momentum` pass only through accuracy tolerance while failing loss tolerance; sklearn `vonly_adamw` passes only through loss tolerance while failing accuracy tolerance. Fashion `lion_sign_proxy` passes only through accuracy tolerance and is dominated by `nesterov` at equal persistent bytes. Severity: medium.
- Early-AUC harm: C18's promotion gate ignored meaningful early optimization harm. At the best-loss LR, `vonly_adamw` early-loss AUC is worse than AdamW by `24.95%` on MNIST and `42.64%` on sklearn digits. `nesterov` is worse by `29.35%` on Fashion-MNIST; sklearn `adafactor_factored_v_proxy` is worse by `25.83%`. If early training efficiency matters, these should not be silent passes. Severity: medium-high.
- Seed uncertainty: all C18 task/config means use only `3` seeds. The strongest positive `vonly_adamw` MNIST loss result has consistent per-seed lower loss (`-,-,-`) but mixed accuracy signs (`+,-,+`) and consistent early-AUC harm (`+,+,+`). sklearn `vonly_adamw` has mixed loss signs (`+,+,-`), mixed accuracy signs (`-,-,+`), and consistent early-AUC harm (`+,+,+`). Severity: medium.
- Task identity drives the apparent frontier. No non-AdamW method is a stable winner across tasks under the stricter view: Fashion favors `nesterov`, MNIST favors `vonly_adamw`, and sklearn digits favors `adafactor_factored_v_proxy` for loss/both or `quantized_v_proxy` for accuracy. Severity: high for broad claims, medium for local probe planning.
- Proxy faithfulness per C20: C18 labels several methods as proxies, and the code confirms local approximations rather than faithful comparators. `adafactor_factored_v_proxy` has factored row/column second moments and clipping, but lacks relative/parameter-scale update controls. `sm3_lite_sketch_proxy` uses per-axis max/min sketch behavior but has no equation/unit-test evidence here. `grouped_v_*` is not Adam-mini. `quantized_v_proxy` uses blockwise `uint8` state plus scale/zero, but no update-cosine/norm toy check versus fp32 v-only is reported. `lion_sign_proxy` is a Lion-like one-buffer sign baseline, not a complete signSGD/Signum comparator set. Severity: high for any faithful-optimizer or state-frontier claim.
- Persistent versus transient/total memory: the persistent-state byte savings are real in C18's accounting. However, C18's own `state_bytes_transient_upper` removes or downgrades many apparent wins: `adafactor_factored_v_proxy`, `sm3_lite_sketch_proxy`, `grouped_v_*`, and `quantized_v_proxy` have the same transient upper bound as AdamW on the image tasks (`946256`) and sklearn digits (`132176`). `vonly_adamw`, momentum, Nesterov, and Lion-like retain lower transient upper bounds, but the saving is not a full `50%` once parameters, gradients, and workspaces are counted. Severity: high for total-memory claims.
- Implementation/accounting coverage: C18 excludes parameters and scalar step counters by design and reports transient upper bounds separately, but it does not report parameter bytes, gradient bytes, master-weight bytes, peak per-optimizer RSS/VRAM, or unit tests for vector/matrix/conv state accounting. Severity: medium-high.

## Alternative Explanations
- The apparent C18 promotion is explained by the permissive OR gate plus a same-byte-only check, not by a robust `v-only wins` pattern.
- sklearn digits is small enough that task noise and proxy idiosyncrasies can dominate method identity. The sklearn `vonly_adamw` pass is especially suspect because it loses accuracy to AdamW beyond the stated tolerance and is dominated by a lower-persistent-byte proxy.
- Early convergence harm may mean low-state methods are trading early optimization speed for final-step luck at an 80-step horizon. C18 did not predeclare final-only quality as the sole decision metric.
- Persistent optimizer-state accounting alone makes low-state methods look much better than total training memory. Under transient or total views, several low-persistent adaptive proxies require AdamW-sized fp32 workspaces in this implementation.

## Required Questions Or Follow-Ups
- Stop promotion of C18 as-is. Treat it as a local proxy artifact and use it only to design C18b.
- C18b must replace same-byte-control logic with same-or-lower-persistent-byte dominance. A candidate should fail if any tested method at equal or lower persistent bytes is no worse on the required metrics and strictly better on at least one of bytes/loss/accuracy.
- C18b must predeclare metric gates separately: loss-only, accuracy-only, and both. Promotion should require the BOTH gate unless the manager explicitly states that only one metric is decision-relevant.
- C18b must include an early-AUC guardrail, for example no more than `5-10%` early-loss-AUC harm versus tuned AdamW unless final quality improvement is large enough to justify the tradeoff.
- C18b should use the candidate set `adamw`, `vonly_adamw`, `nesterov`, `sgd_momentum`, `lion_sign_proxy`, `adafactor_factored_v_proxy`, `quantized_v_proxy`, `grouped_v_row_channel`, and `sm3_lite_sketch_proxy`. Keep names explicitly marked as proxies unless C20 faithfulness checks are implemented.
- Mandatory unit/accounting checks before C18b can promote anything: vector, matrix, and conv tensor persistent-byte tests; transient workspace accounting tests; quantized block metadata byte tests; Adafactor reconstruction toy check; SM3 sketch toy check; grouped-v row/tensor state-count tests; and a finite-update smoke test for every comparator.
- Mandatory reporting before C18b promotion: persistent optimizer-state frontier, transient/workspace frontier, and a total-training-memory lower-bound table including parameter bytes, gradient bytes, persistent optimizer state, and transient workspace. Broad memory frontier language should remain blocked without faithful comparators and direct-threat downgrades from C20.
- Seed plan: keep `3` seeds only for a fast local gate, but require `5` seeds or a clearly justified variance argument before promotion beyond "worth rerunning." Report paired seed signs versus AdamW for loss, accuracy, and early AUC.

## Final Assessment
C18 should be revised, not promoted. The current result can inform C18b as a cheap local proxy screen, but it should not steer the research program as evidence that `vonly_adamw` wins or that C18 established a memory-efficient optimizer-state frontier. The narrow next step is a C18b confirmation with stricter same-or-lower-byte dominance, BOTH-metric gating, early-AUC guardrails, proxy-faithfulness/unit checks, and persistent plus transient/total memory views.
