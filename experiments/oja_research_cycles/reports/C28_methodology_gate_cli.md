# C28 Methodology Gate CLI

## Summary

C28 promotes the methodology gate as support tooling. The CLI converts C23's rubric into a reusable local post-processing script, emits a normalized schema/checklist, accepts normalized CSV input, and includes adapters for C18, C18b, and C19 artifacts. On the historical C18/C18b/C19 run it produced `22` caught flags across `87` normalized aggregate rows and `882` paired seed rows, including the C23 key flags: OR-vs-AND metric gates, same-or-lower-byte dominance, early-AUC harm, seed sign inconsistency, task-local method identity, proxy scope restrictions, and persistent/transient memory accounting.

## Changed Paths

- `/workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py`
- `/workspace/research/cycle-methodology-gate-cli/outputs/C28_methodology_gate_cli_historical/`
- `/workspace/research/cycle-methodology-gate-cli/outputs/C28_schema_template_smoke/`
- `/workspace/reports/C28_methodology_gate_cli.md`

## Commands

```bash
uv run python -m py_compile /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py
uv run python /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py --example-historical --out-dir /workspace/research/cycle-methodology-gate-cli/outputs/C28_methodology_gate_cli_historical
uv run python /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py --normalized-csv /workspace/research/cycle-methodology-gate-cli/outputs/C28_methodology_gate_cli_historical/normalized_optimizer_probe_schema.csv --source schema_template_smoke --out-dir /workspace/research/cycle-methodology-gate-cli/outputs/C28_schema_template_smoke
```

No training, GPU, or git was used.

## Tooling

The CLI supports three ingestion paths:

- `--example-historical`: built-in adapters for the canonical C18, C18b, and C19 artifact directories.
- `--adapter c18:/path`, `--adapter c18b:/path`, or `--adapter c19:/path`: explicit adapter runs for future rechecks.
- `--normalized-csv /path/to/file.csv`: direct normalized aggregate CSV ingestion.

Outputs from the historical run:

- Risk flags: `/workspace/research/cycle-methodology-gate-cli/outputs/C28_methodology_gate_cli_historical/risk_flags.csv`
- Normalized rows: `/workspace/research/cycle-methodology-gate-cli/outputs/C28_methodology_gate_cli_historical/normalized_rows.csv`
- Summary JSON: `/workspace/research/cycle-methodology-gate-cli/outputs/C28_methodology_gate_cli_historical/summary.json`
- Checklist: `/workspace/research/cycle-methodology-gate-cli/outputs/C28_methodology_gate_cli_historical/methodology_gate_checklist.md`
- Schema CSV: `/workspace/research/cycle-methodology-gate-cli/outputs/C28_methodology_gate_cli_historical/normalized_optimizer_probe_schema.csv`
- Schema JSON: `/workspace/research/cycle-methodology-gate-cli/outputs/C28_methodology_gate_cli_historical/normalized_optimizer_probe_schema.json`

## Historical Reproduction

The historical adapter run returned:

```json
{
  "decision": "promote_support_tooling",
  "caught_flag_count": 22,
  "normalized_rows": 87,
  "seed_rows": 882,
  "sources": ["C18", "C18b", "C19"]
}
```

Caught check counts:

| check | count |
| --- | ---: |
| `early-AUC harm` | 3 |
| `final loss+accuracy AND gate` | 3 |
| `loss+accuracy AND gate` | 3 |
| `same-or-lower-byte dominance` | 3 |
| `proxy labels` | 3 |
| `stable method identity` | 3 |
| `persistent/transient memory fields` | 2 |
| `seed sign consistency` | 1 |
| `composite gate failure` | 1 |

Key C23 reproductions:

| source | reproduced flag | evidence |
| --- | --- | --- |
| C18 | OR-vs-AND gate | `vonly_adamw` and other OR-style rows split final loss and accuracy conditions; C18's broad final-metric story is downgraded. |
| C18 | same-or-lower-byte dominance | Examples include `fashion_mnist:lion_sign_proxy` dominated by `nesterov`, and multiple sklearn rows dominated by lower-byte proxy/control rows. |
| C18 | early-AUC harm | Many low-state/proxy rows exceed the 3% AUC-harm guardrail; examples include C23-aligned harms for Nesterov, v-only, and proxy rows. |
| C18 | seed signs | Mixed loss signs versus AdamW were found for examples including `fashion_mnist:lion_sign_proxy`, `fashion_mnist:nesterov`, and `mnist:adafactor_factored_v_proxy`. |
| C18 | method identity/proxy/memory | The tool flags task-local optimizer identities, proxy-labelled methods, and persistent-only claims where transient workspace is AdamW-sized. |
| C18b | stricter gate | No non-reference candidate passed; the CLI emits `composite gate failure` and early-AUC/final-quality failures. |
| C19 | early-AUC harm | All three task rows exceeded the 3% early-AUC harm threshold for the sign/Lion one-state near-positive. |

Fair-LR baseline reversal is emitted as `not_available` for C18/C18b/C19 because those artifacts do not carry the C13/C16 LR-budget sidecar. The CLI can carry this check for future normalized inputs, but this C28 task only required C18/C18b/C19 adapters.

## Schema

The schema template requires enough fields to recompute the C23 gates without reading report prose:

- Identity: `source`, `task`, `optimizer`, `method_identity`, `is_proxy`, `proxy_target`.
- Metrics: `final_loss`, `final_acc`, `early_loss_auc`, plus AdamW reference metrics or precomputed gaps.
- Memory: `state_bytes_persistent`, `state_bytes_transient_upper`, and optional `state_saving_vs_ref`.
- Gate sidecars: optional `loss_ok`, `acc_ok`, `early_ok`, `state_ok`, `not_dominated`, `dominated_by`, `gate_pass`.
- Seed sidecar rows: `source`, `task`, `seed`, `optimizer`, `lr`, `final_loss`, `final_acc`, `early_loss_auc`.

The normalized CSV smoke run completed against the generated template, confirming the direct ingestion path works.

## Recommendation

Promote C28 as support tooling, not as a new optimizer result. Future optimizer probes should emit the normalized schema or add a small adapter, then run this CLI before any promotion decision.

## Limitations

- The adapters are intentionally local and cover C18, C18b, and C19 only. C13/C16 fair-LR reversal can be represented in the schema, but a dedicated adapter for those sidecars was not part of this task.
- Historical artifacts use different aggregation semantics, so C28 reproduces C23's risk classes rather than byte-for-byte C23 flag rows.
- The normalized CSV smoke uses a one-row schema template; it validates parsing and output plumbing, not a full claim audit.
- Proxy faithfulness is checked from labels and names, not from equation-level implementation tests.
- Total memory is still limited to reported persistent and transient optimizer state fields; parameter, gradient, allocator peak, and master-weight fields remain recommended schema extensions when available.
