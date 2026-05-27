# C37 Cautious Control Boundary Audit

## Summary

Recommendation: **accept C-AdamW as a required small-task prior-art control**, using the C35 two-task confirmation scope, but do **not** promote it as a broad optimizer winner or memory-efficient method. C32's implementation matches the primary-source cautious mask and scaling boundary for AdamW, and C35 makes the pilot less likely to be a pure 4096-example artifact. The remaining blockers are scope, not code: no fair-LR reversal sidecar, no seed rows ingested by C31, no real transient-memory profiling, and no architecture coverage beyond the tiny MLP cached probes.

## Sources Checked

- arXiv v4: `https://arxiv.org/abs/2411.16085`, last revised 2026-02-15. The arXiv HTML gives the PyTorch sketch `m = (u * g > 0)` and `p.add_(u * m/(m.mean()+eps), alpha=-lr)`, and describes the change as masking coordinates where update and gradient signs disagree.
- OpenReview: `https://openreview.net/forum?id=zBPZeRjfgu`, listed as ICLR 2026 Poster, last modified 2026-04-11.

Primary-source boundary: C32 can claim a **Cautious Optimizers-style C-AdamW control** for the elementwise sign-agreement mask with kept-fraction rescaling. It should not claim a full paper reproduction, large-model speedup, scheduler robustness, or a memory-saving optimizer.

## Commands Checked

```bash
rg -n "normalized|state_bytes|transient|adamw_lrs|cautious_adamw|methodology|mask_keep|configs|lr|weight_decay|cautious" research/cycle-cautious-optimizer-controls/cautious_optimizer_controls_probe.py
nl -ba research/cycle-cautious-optimizer-controls/cautious_optimizer_controls_probe.py | sed -n '156,265p'
nl -ba research/cycle-cautious-optimizer-controls/cautious_optimizer_controls_probe.py | sed -n '420,565p'
nl -ba research/cycle-cautious-optimizer-controls/cautious_optimizer_controls_probe.py | sed -n '750,910p'
nl -ba research/cycle-cautious-optimizer-controls/cautious_optimizer_controls_probe.py | sed -n '930,1178p'
sed -n '1,40p' research/cycle-cautious-optimizer-controls/artifacts/C32_cautious_optimizer_controls_20260501T043200Z_pilot/gate.csv
sed -n '1,40p' research/cycle-cautious-optimizer-controls/artifacts/C32_cautious_optimizer_controls_20260501T043200Z_pilot/seed_pairs.csv
sed -n '1,40p' research/cycle-cautious-adamw-confirmation/artifacts/C35_cautious_adamw_confirmation_20260501T043600Z_pilot/gate.csv
sed -n '1,120p' research/cycle-cautious-adamw-confirmation/artifacts/C35_cautious_adamw_confirmation_20260501T043600Z_pilot/seed_pairs.csv
uv run python - <<'PY'
# read C32/C35 gate, seed-pair, and methodology JSON/CSV artifacts;
# wrote research/cycle-cautious-control-boundary-audit/C37_artifact_digest.json
PY
```

No training or git commands were run.

## Implementation Audit

- Sign convention is correct for the paper's PyTorch sketch. C32 constructs the AdamW update that is later subtracted from parameters, then keeps coordinates with `update.mul(grad).gt(0)` and rescales by `numel / keep` in `research/cycle-cautious-optimizer-controls/cautious_optimizer_controls_probe.py:178`.
- C-AdamW applies bias correction before masking: `m / b1_corr` and `v / b2_corr` are used to form the update in `research/cycle-cautious-optimizer-controls/cautious_optimizer_controls_probe.py:204` and `research/cycle-cautious-optimizer-controls/cautious_optimizer_controls_probe.py:219`.
- Decoupled AdamW weight decay is shared by AdamW and C-AdamW before the adaptive update in `research/cycle-cautious-optimizer-controls/cautious_optimizer_controls_probe.py:213`.
- Persistent state accounting is honest for optimizer state: AdamW and C-AdamW allocate the same `m` and `v` tensors in `research/cycle-cautious-optimizer-controls/cautious_optimizer_controls_probe.py:164`, and `state_bytes()` counts those tensors at `research/cycle-cautious-optimizer-controls/cautious_optimizer_controls_probe.py:174`.
- LR/WD budgets are fair between AdamW and C-AdamW: `make_specs` appends both methods for every Adam-family LR/WD pair in `research/cycle-cautious-optimizer-controls/cautious_optimizer_controls_probe.py:423`, with defaults `lr={0.0003,0.001,0.003,0.01}` and `wd={0,0.01}` in `research/cycle-cautious-optimizer-controls/cautious_optimizer_controls_probe.py:1132`.

One caveat: the code records a transient upper-bound field, but the primary normalized C31 rows set `state_bytes_transient_upper` equal to persistent state via `methodology_transient_as_state=True` at `research/cycle-cautious-optimizer-controls/cautious_optimizer_controls_probe.py:1072`. This is acceptable for a persistent-state control, but not for a total-memory claim.

## Methodology Findings

| Artifact | Finding |
|---|---|
| C32 pilot | C-AdamW passed 3/3 tasks: Fashion-MNIST loss gap -0.93%, acc +0.065 pp, early AUC -6.01%; MNIST loss -0.41%, acc -0.260 pp, early AUC -5.19%; sklearn digits loss -25.43%, acc +1.486 pp, early AUC -22.03%. State bytes equaled AdamW. |
| C32 seed signs | Early AUC signs were stable `---` on all three tasks. Final loss was mixed on Fashion-MNIST and MNIST (`--+`) and stable on digits (`---`). |
| C32 C31 check | `caught_flag_count=0`, `clear_check_count=6`, `not_available_check_count=2`, `decision=draft`. The `draft` decision is a C31 support-tooling status, not an optimizer rejection or promotion. Seed-sign and LR-reversal checks were `not_available`. |
| C35 confirmation | C-AdamW passed Fashion-MNIST and MNIST with 5 seeds and 8192 examples/config, but failed sklearn digits final-loss no-harm: +7.07% loss gap despite -19.51% early AUC. This revises C32 from a 3-task positive to a 2/3 small-task control. |
| C35 seed signs | Promoted tasks were stable: Fashion loss `-----`, acc `++0++`, early `-----`; MNIST loss `-----`, acc `+++++`, early `-----`. Digits was mixed on final loss `-++-+`. |

The under-tuned AdamW concern is **bounded but not closed**. C32 and C35 use equal AdamW/C-AdamW LR/WD grids, so the comparison is not internally unfair. However, neither artifact includes a reversal sidecar with wider AdamW LR/WD or scheduler budget, and C23/C26/C30 showed this portfolio is sensitive to tuning artifacts. This prevents a broad superiority claim, but does not prevent requiring C-AdamW as a small-task prior-art control with equal tuning budget.

## Decision

Accept C32/C35 as evidence that future small cached optimizer probes should include **C-AdamW** when AdamW is a primary baseline. The required baseline should be labeled:

`cautious_adamw_prior_art_control`: faithful elementwise cautious mask on AdamW, same persistent state as AdamW, equal LR/WD tuning budget, not a proxy, not a low-state method.

Do not require C-Lion yet. C32 and C35 both show C-Lion underperforming on these cached probes.

I do not recommend blocking C35 for revisions before using C-AdamW as a control. I do recommend carrying these boundary notes into any C35/C32 synthesis: C35 confirms 2/3 tasks, sklearn digits is an exception, and total transient memory was not profiled.

## Evidence That Would Change The Decision

- Reject or park C-AdamW as mandatory if a fair AdamW sidecar with a wider LR/WD/schedule budget removes the C-AdamW early-AUC advantage on both Fashion-MNIST and MNIST.
- Downgrade to optional if 10-seed or alternate-split runs lose stable early-AUC signs, or if final loss/accuracy harm appears on one of the two promoted tasks.
- Upgrade from small-task control to stronger prior-art baseline only after a second architecture class, such as a tiny CNN, passes the same loss+accuracy and early-AUC gates.
- Add a total-memory caveat or fused-kernel requirement if transient profiling shows meaningful extra activation/workspace pressure from the mask and scaling operations.

## Continuity

Cycle: C37 cautious control boundary audit. Manager: McClintock. Stage: no-training audit complete. Owned artifacts written:

- `research/cycle-cautious-control-boundary-audit/C37_artifact_digest.json`
- `reports/C37_cautious_control_boundary_audit.md`

Next decision: team lead can treat C-AdamW as a required small-task prior-art control in future cached optimizer probes, with the boundary and caveats above.
