# C68 Post-C52 Failure Taxonomy

## Summary

The C52-C66 sequence mostly stopped because candidate mechanisms did not survive already-known controls: exact C-AdamW, widened/tuned AdamW, same-byte or same-state baselines, update-clipping equivalents, AdaBelief/floor/collapse ablations, equal-backward/equal-wall accounting, and proxy/source-faithfulness checks. The reusable lesson is to admit fewer optimizer variants as candidates and require each new probe to prove mechanism-specific value before image expansion or multi-seed spend.

No GPU or training was run for C68. This report synthesizes local reports `C52` through `C66`; `C65` remains pending and no `C67` report was present under `/workspace/reports` during this synthesis.

## Cycle Table

| cycle | mechanism | gate | result | primary failure explanation | reusable control |
|---|---|---|---|---|---|
| C52 | Post-AGC source scout | Produce source-bounded cheap probes with C23/C42 controls | Scout only; admitted ADOPTW and spike/norm first | Main value was exclusion discipline after AGC/update clipping failures | Require proxy labels, fair AdamW/C-AdamW tuning, seed sidecars, memory fields before any candidate claim |
| C53 | Cheap C-AdamW mask cadence/block approximation | Retain exact C-AdamW gain with <=25% wall overhead and no extra persistent state | Stop/archive | Periodic approximations retained some gain but exceeded wall overhead; tensor/unitwise gates were weak; many rows C-AdamW-dominated | Exact C-AdamW as required comparator; wall overhead and mask-cache bytes as first-class metrics |
| C54 | ADOPTW delayed denominator/order | Clipped ADOPTW must beat tuned AdamW and survive unclipped/C-AdamW controls | Stop/archive | Clipped ADOPTW worsened digits early AUC and final metrics; delayed-denominator guard was only a proxy | Matched beta/LR/WD grid; clipped vs unclipped source semantics; delayed-denominator guard |
| C55 | Spike/norm reset control | Win spike stress by >=3% while clean IID regression <=1% | Stop at smoke | Spike detector fired on clean IID, creating clean false positives and early-AUC regression; C-AdamW remained best | Clean/stress paired cells; detected spike count, reset count, random-reset same-count control |
| C56 | MARS-AdamW previous-gradient correction proxy | Win >=3% early AUC on 2/3 and survive gamma0/clip/no-prev ablations | Stop/archive | MARS proxy harmed early/final metrics, carried extra previous-gradient state, and was dominated by C-AdamW | Gamma0, matched correction clipping, no-prev-buffer ablation, previous-gradient bytes |
| C57 | LR-squared decoupled WD sidecar | Active LR2 WD must beat standard WD and `wd=0` on >=2/3 with norm-improvement correlation | Stop/archive | Effects were tiny, one isolated C-AdamW row passed, and norm stabilization correlation was negative | Standard WD, zero WD, effective shrink/cumulative shrink, norm-stability correlation |
| C58 | Introspection/source direction scout | Rank fresh lanes and methodology needs | Scout only | Correctly predicted most later failure risks: clipping equivalence, floor/collapse, equal-compute, C-AdamW dominance | Use mechanism-specific diagnostics before training admission |
| C59 | Adam-mini-style blockwise-v proxy | Lower-state blockwise-v must beat scalar/rowwise/random-block controls | Stop at smoke | Blockwise-v improved vs AdamW, but scalar-v matched it with lower state; no partition-specific value | Scalar-v, rowwise/factored-v, random-block same-byte controls, v-state ratio |
| C60 | Centered variance/SNR denominator | Beat AdamW and AdaBelief without floor/collapse dependence | Stop/archive | Digits positivity depended on floor/collapse; MNIST image cell had high floor/collapse and AdaBelief/residual explanation | AdaBelief residual, epsilon/floor sweep, denominator min/median/p95, collapse fraction |
| C61 | VRAdam-style velocity damping | Expand stable LR region and beat tuned AdamW without clipping explanation | Stop | Damping matched update-RMS clipping/post-update norm cap and did not improve best tuned metrics | Update-RMS clip, post-update norm cap, disabled damping, stable-LR band accounting |
| C62 | Sophia-G diagonal curvature proxy | Diagnostic first; optimizer smoke must beat AdamW and ratio-clip-only under equal-backward accounting | Stop after tiny smoke | Curvature was stable enough diagnostically, but Sophia worsened early AUC, lost to ratio-clip-only, used extra backward units, and was C-AdamW-dominated | Ratio-clip-only no-curvature, stale cadence, equal-backward/equal-wall, curvature-vs-AdamW correlation |
| C63 | Gradient/moment centralization AdamW | Win image cells by >=3% early AUC with no state increase and no dominance flags | Stop | MNIST signal was below gate and C-AdamW-dominated; Fashion-MNIST harmed early/final metrics; moment centralization was destructive | Before/after moment placement, include/exclude 1D groups, removed-gradient-norm stats |
| C64 | Lookahead slow-weight wrapper | Improve final metrics on 2/3 digits proxies with <=1% early-AUC regression and not explained by EMA/SWA | Stop after digits | Lookahead had large early-AUC regressions and EMA/SWA controls explained final effects | EMA eval-only, SWA eval-only, slow-weight bytes, slow/fast distance |
| C65 | Periodic SAM equal-compute wrapper | Pending: final validation gain after equal-backward/equal-wall with wall-normalized early-AUC no-harm | Pending scaffold | No smoke metrics yet in local report | Equal-backward AdamW/C-AdamW, equal-wall AdamW/C-AdamW, radius/cadence sweeps |
| C66 | Trust-ratio AdamW large-batch stress | Reduce large-batch harm by >=3% with <=1% normal-batch regression | Stop at CPU digits smoke | Trust ratios regressed normal-batch clean and worsened large-batch/high-LR early AUC, final loss, and accuracy versus C-AdamW | Normal-batch clean cell, same-batch lower-LR AdamW, AGC/global clipping controls, trust-ratio histograms |

## Failure Taxonomy

| failure class | recurring symptom | cycles | admission filter |
|---|---|---|---|
| C-AdamW dominance | Candidate improves over weak AdamW but loses to exact C-AdamW on early AUC/final metrics at same state | C53, C55, C56, C57, C60, C62, C63, C64, C66 | Exact C-AdamW must be in the first smoke unless mechanism is explicitly incompatible; promotion blocked by same/lower-byte C-AdamW dominance |
| Tuned AdamW/fair-LR reversal | Candidate effect disappears when AdamW gets comparable LR/WD/beta/schedule or lower-LR stress row | C54, C57, C61, C66; earlier C39 is the standing warning | Every candidate gets matched LR/WD/schedule/beta grid; include lower-LR/same-batch AdamW for stress settings |
| Update-clipping equivalence | Candidate stabilizes high LR or updates but matched clipping/norm cap explains it | C45/C51 context, C56, C61, C62, C66 | Include global grad clip, RMS update clip/post-update norm cap, AGC where relevant, and ratio-clip-only for Sophia-like methods |
| AdaBelief/floor/collapse dependence | Denominator variant wins by floor, epsilon, residual variance, or near-sign normalization rather than intended denominator | C54, C60 | Log denominator distribution, floor fraction, collapse fraction; require AdaBelief/residual and epsilon/floor controls |
| Extra-backward/equal-wall deficit | Candidate uses extra backward/HVP/SAM work and loses under equal compute or has no wall-normalized edge | C62; C65 pending | Emit backward units, wall ratio, equal-backward/equal-wall baselines, wall-normalized early AUC |
| Proxy/source-faithfulness risk | Local implementation is not official semantics or omits source-costly pieces | C55, C56, C59, C61, C62, C63, C66 | `is_proxy`, `proxy_target`, source mode, equation smoke, and source-faithfulness limitations required in normalized rows |
| State-byte dominance | Candidate adds state or cache and is beaten by same/lower-byte comparator | C53, C56, C59, C62, C64 | Persistent bytes, transient upper bytes, cache/slow/prev-gradient bytes, same-byte random/scalar controls |
| Clean-regime regression | Stress method helps little or not at all but harms IID/normal-batch clean behavior | C55, C61, C63, C66 | Paired clean/stress cell with explicit clean-regression threshold before expansion |
| Stable method identity failure | Best row changes method semantics through clip/floor/cadence/proxy switches, so the claimed identity is not stable | C53, C56, C57, C60, C62 | Claim identity must pass on same method label across tasks/seeds; ablation beating candidate stops promotion |

## Control Matrix

| mechanism family | required comparators | required ablations/controls | required diagnostics |
|---|---|---|---|
| Gradient/update alignment or masks | Tuned AdamW, exact C-AdamW | Random/sign mask, periodic/cadence variant only as ablation, wall-overhead comparator | Mask keep fraction, mask refresh fraction, transient/cache bytes, C-AdamW retained-gain ratio |
| Denominator semantics | Tuned AdamW, exact C-AdamW, AdaBelief/residual | Epsilon/floor sweep, denominator floor disabled, sign-normalization collapse guard | Denominator min/median/p95, floor fraction, collapse fraction, denominator-to-AdamW correlation |
| Memory/state compression | Tuned AdamW, exact C-AdamW, v-only | Scalar-v, rowwise/factored-v, random same-byte block, size-only same-byte | Persistent bytes by state tensor, v-state ratio, same/lower-byte dominance row |
| Update magnitude, clipping, damping, trust ratio | Tuned AdamW across LR grid, exact C-AdamW | Global grad clip, RMS update clip/post-update norm cap, AGC/unitwise where relevant, lower-LR same-batch AdamW | Clip/damp active fraction, effective LR multiplier, update RMS pre/post, trust or norm ratios by layer |
| Spike/reset/stress methods | Tuned AdamW, exact C-AdamW, AGC/global clipping | Random reset same-count, reset-only, norm-stat-only, clean IID control | Injected spike count, detected spike count, reset count, false-positive rate, clean-regression flag |
| Previous-gradient/correction methods | Tuned AdamW, exact C-AdamW | Gamma0/no-correction, no-prev-buffer, matched correction clipping | Correction norm, correction cosine, previous-gradient state bytes, wall ratio |
| Curvature/second-order or sharpness wrappers | Tuned AdamW, exact C-AdamW | Ratio-clip-only/no-curvature, stale cadence, equal-backward AdamW/C-AdamW, equal-wall AdamW/C-AdamW | Backward units, wall-normalized early AUC, curvature stability/correlation, ratio-clip activation |
| Outer-loop averaging/wrappers | Matched inner AdamW, exact C-AdamW | EMA eval-only, SWA eval-only, wrapper disabled | Slow/fast distance, sync period, slow/EMA/SWA bytes, final-vs-early tradeoff |
| Weight decay/schedule/norm sidecars | AdamW standard WD, AdamW `wd=0`, exact C-AdamW | Schedule-matched WD, LR2/sidecar disabled, fair schedule grid | Effective decay, cumulative shrink, parameter norm drift/CV, metric-vs-norm-stability correlation |

## Reusable Diagnostics And Fields

Add these fields to future scripts by default where applicable:

1. `claim_method_identity`, `source_semantics`, `is_proxy`, `proxy_target`, and `source_faithfulness_notes`.
2. `baseline_grid_id`, `candidate_grid_id`, `fair_lr_reversal_available`, and best AdamW/C-AdamW config rows.
3. `persistent_state_bytes`, `transient_upper_bytes`, plus component fields such as `mask_cache_bytes`, `prev_grad_bytes`, `slow_weight_bytes`, or `extra_buffer_bytes`.
4. `same_lower_byte_dominator`, `dominated_by_method`, and `dominance_reason` computed in the run artifact, not only by prose.
5. `seed_pair_id`, paired early-AUC/final-loss/accuracy signs, and stable method identity across seeds/tasks.
6. Mechanism activation fields: `clip_active_frac`, `mask_keep_frac`, `reset_count`, `trust_ratio_min_med_p95`, `floor_frac`, `collapse_frac`, `ratio_clip_frac`.
7. Compute accounting fields: `backward_units`, `wall_sec`, `wall_ratio_vs_adamw`, `wall_normalized_early_auc`, and `equal_wall_baseline_id`.
8. Clean/stress tags: `condition`, `stress_type`, `stress_intensity`, `clean_regression_pct`, and `stress_win_pct`.

## Cheap Follow-Up Directions

These are diagnostic or control-harness directions, not new source-scout optimizer proposals, and they avoid duplicating C67's expected remit.

1. **C-AdamW boundary grid.** Map where exact C-AdamW remains dominant versus tuned AdamW under LR, schedule, batch size, and architecture shifts. Stop if C39-style fair-LR reversal explains most cells. This would turn C-AdamW from an ad hoc control into a calibrated required baseline.
2. **Denominator collapse atlas.** Run no-training or tiny-step denominator diagnostics across AdamW, AdaBelief, centered variance, ADOPT-like delayed denominators, and scalar-v controls. Stop any future denominator candidate when floor/collapse or AdaBelief residual predicts the win.
3. **Stress-generator calibration.** Build a synthetic stress harness that separately injects gradient spikes, label noise, batch outliers, and high-LR oscillation while logging natural false-positive rates. Use it to prevent C55-style clean contamination before optimizer training.
4. **Equal-compute wrapper harness.** Generalize C62/C65 accounting into reusable equal-backward/equal-wall baselines for SAM, Sophia, extra-gradient, and HVP candidates. The deliverable is normalized artifacts, not a candidate optimizer.
5. **Dominance-first report generator.** Extend normalized methodology outputs to produce a per-candidate kill sheet: best same-byte dominator, best tuned AdamW/C-AdamW row, seed sign consistency, proxy labels, and clean-regression status.

## Ranked Recommendation

If C65 and C67 do not produce a strong candidate, admit the next work in this order:

1. **Dominance-first methodology/control harness.** This has the best expected value because most C52-C66 failures were caught by the same few controls. It reduces repeated engineering spend and directly improves future candidate admission.
2. **C-AdamW boundary grid.** C-AdamW is the most common dominator, but C39 showed fair-LR/schedule stress can downgrade its claim. A compact boundary map would clarify when it is a required control versus a true local winner.
3. **Denominator collapse atlas.** This directly addresses C54/C60-style false positives and can be mostly diagnostic before optimizer training.
4. **Stress-generator calibration.** Admit only after the above if the team still wants spike/reset/norm candidates; C55 showed clean false positives can invalidate the whole family.
5. **Equal-compute wrapper harness.** Keep this ready if C65 produces ambiguous positives; otherwise it is lower priority than dominance and denominator tooling.

## Limitations

- This is a synthesis of local reports, not a rerun or independent statistical audit.
- Several cycles were smoke-only or single-task stops; their negative results are admission-filter evidence, not broad optimizer impossibility claims.
- C65 was still pending in the local report, and no C67 report was available under `/workspace/reports`.
- Some historical context, especially C39/C45/C51, is referenced only as continuity from the C52-C66 reports and user-provided assignment context.

## Changed Files

- `/workspace/research/cycle-post-c52-failure-taxonomy/C68_status.md`
- `/workspace/reports/C68_post_c52_failure_taxonomy.md`
