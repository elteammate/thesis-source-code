# C47 AdamO / Radial-Tangential Boundary Scout

## Summary

Recommendation: **admit one later cheap AdamO-lite proxy**, but only as a mechanism/control probe after C45/C46 GPU contention is clear. Do not treat it as a memory-efficient candidate, a faithful AdamO reproduction, or a replacement for AdamW/C-AdamW controls. The source boundary is distinct enough from C41 CWD and C46 orthogonal-gradient stress to justify a small probe: AdamO decomposes each parameter block into radial and tangential components, confines Adam preconditioning to the tangential component, and handles norm control with a separate radial update. The local risk is cost and proxy faithfulness: a literal implementation adds more state than AdamW and naive projections are likely to add material wall-time overhead.

## Evidence Table

| Source / artifact | Evidence | Boundary for C47 |
|---|---|---|
| AdamO / Decoupled Orthogonal Dynamics, arXiv `2602.05136`, submitted 2026-02-04; OpenReview Sci4DL 2026 | The paper frames AdamW's issue as radial norm growth versus weight-decay shrinkage, then proposes AdamO: SGD-style radial norm control plus Adam-style tangential preconditioning. OpenReview lists it as Sci4DL 2026, not main-track ICLR. Sources: https://arxiv.org/abs/2602.05136 and https://openreview.net/forum?id=gQCstM1Cjj | Supports a radial/tangential optimizer-control proxy. It does not support a small cached-task performance claim without new data. |
| AdamO method details | The paper defines radial and tangential projections relative to the current parameter vector, reprojects radial/tangential moment states each step, uses pure radial weight decay, a curvature proxy from gradient changes for the radial LR, and low-dimensional / scale-invariant special cases. | A faithful proxy must include radial/tangential state separation. A mere orthogonal-gradient AdamW or sign-selective decay variant is not AdamO. |
| AdamO experiments | CIFAR-100 with ResNet-18/BatchNorm, 300 epochs, 3 repeats, common scheduler; reported AdamO `79.74 ± 0.09` vs AdamW `74.75 ± 0.15`; ablations show curvature/rules matter. Grokking appendix reports small final gains but later grokking epoch. | The claimed gains are on long, architecture-sensitive settings. Cached MNIST/Fashion probes can only falsify a cheap local proxy. |
| AdamW, arXiv `1711.05101` | Decoupled weight decay separates decay from adaptive gradient steps and improves Adam generalization in the original source. | AdamW remains the mandatory matched-budget baseline. AdamO should be compared to tuned AdamW, not just default AdamW. |
| Weight Norm Control, arXiv `2311.11446` | Frames decoupled WD as target-norm control with target norm zero; suggests nonzero norm targets as a broader control family. | A radial-norm target control is a key baseline, because AdamO's radial branch may be just better norm scheduling. |
| AdamP, arXiv `2006.08217` | Projects out radial/norm-increasing components for scale-invariant weights and reports broad benchmark gains. | AdamO's scale-invariant projection overlaps with AdamP. Include AdamP-style tangential-only guard if cheap, especially on CNN/BatchNorm cells. |
| C41 CWD | CWD stopped as `stop_archive_optional_tuning_sensitive`; selected CWD rows often used `wd=0`, and C42 methodology flags reinforced the negative result. | CWD does not close this branch. AdamO is not sign-selective decay, but it must beat the same matched-budget discipline. |
| C43 C-AdamW overhead | C-AdamW had material wall overhead on tiny CNN cells: `79.1%` Fashion-MNIST and `72.9%` MNIST, with same persistent state but extra mask work. | Any AdamO proxy needs wall-time and transient-byte accounting. Naive projection work could be worse than C-AdamW. |
| C45 update clipping | Only a smoke-sized local update-clipping control was available; it did not show support, and update clipping is not a radial/tangential decomposition. | Use update clipping only as a guard if C45 later promotes it. Do not conflate clipping with AdamO. |
| C46 orthogonal-gradient order stress | No report or files were present in `research/cycle-orthogonal-gradient-order-stress` at scout time. User context says it is distinct and may be live. | Hold any claim that AdamO beats/duplicates C46 until C46 artifacts exist. Mechanistically, C46 is previous-gradient/order orthogonalization; AdamO is parameter-radial/tangential. |
| C34 Muon cost-quality audit | Local Muon proxies failed early-AUC/cost-quality gates despite some final-loss wins; matrix polar updates were costly. | AdamO has no polar solve, but it is another orthogonal-control family. Require cost gates and compare to simple momentum/AdamW. |
| Oja degeneracy / C29 | Oja/covariance logging and optimizer directions repeatedly failed to beat simple controls; C29 stopped Oja/covariance regime logging as non-actionable. | AdamO should not revive Oja. Its subspace is parameter-defined and deterministic, not gradient-covariance learned. |

## Local Proxy Boundary

A reasonable local proxy would test:

- Whether radial/tangential decomposition changes early-loss AUC, final loss/accuracy, norm oscillation, radial gradient variance, and update geometry on cached tiny tasks.
- Whether pure radial decay or radial norm target control explains any benefit without full AdamO state separation.
- Whether CNN/BatchNorm cells are more favorable than MLP cells, consistent with AdamO's scale-invariant-layer motivation.
- Whether the extra projection/state cost is tolerable under C43-style profiling.

It would not test:

- The paper's long-horizon CIFAR-100 or grokking claims.
- The full architecture-aware rule set unless implemented exactly.
- Large-model language behavior, distributed fused kernels, or production optimizer throughput.
- Novelty. AdamO itself is the prior-art method; our code would be a local proxy/control.

## Novelty And Equivalence Risks

- **AdamP equivalence risk:** a tangential-only update on scale-invariant layers may collapse to an AdamP-like guard. Probe must include an AdamP-style projection baseline or explicitly label the missing comparison.
- **Weight-norm-control equivalence risk:** if a radial target schedule matches AdamO, the useful mechanism is norm control, not full radial/tangential Adam.
- **CWD distinction:** CWD masks weight decay by parameter/update sign; AdamO decomposes updates by parameter radial/tangential subspaces and changes optimizer state dynamics. They are adjacent but not equivalent.
- **C46 distinction:** orthogonal-gradient order stress likely projects against previous gradients or correlated-batch directions. AdamO projects relative to current parameters. A C47 proxy should not claim to cover non-IID gradient-correlation methods.
- **Muon distinction:** Muon/polar momentum orthogonalizes matrix momentum; AdamO vectorizes blocks and separates parameter norm/direction. Both are orthogonal-control families, but their update geometry and costs differ.
- **Oja distinction:** Oja learned covariance subspaces failed locally. AdamO uses a fixed instantaneous radial/tangent split, so an AdamO probe should avoid covariance/Oja framing.

## State And Transient Overhead

Expected persistent state, relative to one parameter tensor of size `P`:

- AdamW: `m` and `v` = about `2P` fp32 state.
- Literal AdamO from the pseudocode: tangential `m_theta`, tangential `v_theta`, radial `m_rho`, previous gradient for curvature, plus scalar/block curvature state = about `4P` plus small scalars if stored naively.
- AdamO-lite without curvature-adaptive radial LR: about `3P` if it keeps separate `m_theta`, `v_theta`, and `m_rho`.
- A more optimized radial branch could store scalar radial momentum per block, but that is a design deviation from the pseudocode and must be labeled.

Transient cost is likely material in Python/PyTorch: dot products, parameter norms, projection temporaries, reprojected states, post-preconditioner tangential projection, and optional scale-invariant handling. C43 already showed elementwise masking alone can add large wall overhead on tiny CNNs, so AdamO proxy reports must include wall time, peak CUDA/RSS if using GPU, static transient upper bounds, and persistent-vs-transient state fields.

## Proposed Probe 1: AdamO-Lite Geometry Falsification

- **Hypothesis:** If radial/tangential decoupling is useful in our cached portfolio, AdamO-lite should beat tuned AdamW and C-AdamW on tiny CNN cells by improving early-loss AUC without final harm, while reducing radial norm oscillation versus AdamW.
- **Setting:** C38-style tiny CNN on MNIST and Fashion-MNIST plus optional sklearn-digits MLP continuity. 3 seeds first; 5 seeds only if runtime is under 20 minutes. CPU is acceptable; <=2GB GPU only after C45/C46 are clear.
- **Implementation boundary:** Local proxy. Include radial/tangential projection, pure radial decay, tangential Adam preconditioning, low-dimensional fallback. Start without curvature-adaptive radial LR only if labeled `adamo_lite_no_curvature`.
- **Baselines/controls:** tuned AdamW, AdamW cosine from C39, C-AdamW, C-AdamW with matched wider tuning if included, AdamP-style tangential projection guard, radial-norm-target AdamW/AdamWN-lite if simple, Nesterov/SGD momentum guard if cheap.
- **Primary metric:** early eval-loss AUC. Secondary: final loss, final accuracy, radial norm oscillation std, radial update fraction, tangential update cosine to AdamW, wall time/config, persistent and transient bytes, nonfinite.
- **Decision rule:** admit a larger AdamO proxy only if the same AdamO identity beats tuned AdamW by `>=3%` early-loss AUC on at least 2/3 evaluated cells with final loss within `1%`, final accuracy no worse than `0.5 pp`, zero nonfinite, and no C23/C42 promotion-blocking flags. It must also avoid >2x AdamW wall time on the small cells unless the quality gain is >5% early AUC on both image cells.
- **Minimum meaningful effect:** `>=3%` early-AUC improvement and either improved final loss or accuracy on at least two cells; radial norm oscillation reduced by `>=10%` vs AdamW is supportive but not sufficient.
- **C23/C42 artifacts:** `normalized_methodology.csv`, `seed_pairs.csv`, method identity (`adamo_lite_no_curvature` vs `adamo_lite_curvature`), `is_proxy=true`, `proxy_target=AdamO radial/tangential local proxy`, schedule/LR/radial-LR fields, persistent/transient bytes, wall-time fields, seed signs, and methodology gate output.
- **Stop criteria:** stop if AdamO-lite fails the early-AUC gate, is dominated by AdamW/C-AdamW/AdamP at same-or-lower persistent bytes, has mixed seed signs on all cells, or exceeds 2x wall time without a decisive quality gain.

## Proposed Probe 2: Radial Branch Ablation Before Full AdamO

- **Hypothesis:** Any apparent AdamO benefit on small tasks is more likely explained by radial norm control than by full tangential Adam state separation. A cheap ablation can decide whether full AdamO engineering is worth it.
- **Setting:** no new architecture needed; reuse the fastest C35/C39 MLP setup on MNIST and Fashion-MNIST, seeds 0-4, 4096 or 8192 examples depending on runtime.
- **Variants:** AdamW, AdamW cosine, C-AdamW, pure radial decay AdamW (decay only scales parameter norm before a standard AdamW-like step), AdamWN-lite target-norm schedule, tangential-only AdamP-style projection, and full-ish AdamO-lite if implementation is already available.
- **Primary metric:** early eval-loss AUC vs tuned AdamW and vs C-AdamW. Secondary: final loss/accuracy, norm trajectory error to target, radial/tangential update energy ratio, state bytes, wall time, nonfinite.
- **Decision rule:** proceed to full AdamO-lite only if a radial/tangential or radial-control variant beats AdamW by `>=3%` early AUC on both image tasks without final harm and beats simpler radial-target / AdamP guards by at least `1.5%` early AUC or a clear final metric gain.
- **Minimum meaningful effect:** full-ish AdamO-lite must improve over the best simpler radial or projection guard, not merely over AdamW.
- **C23/C42 artifacts:** same normalized aggregate and seed sidecar requirements as Probe 1, plus ablation fields (`radial_lr`, `target_norm_mode`, `projection_scope`, `curvature_proxy`).
- **Stop criteria:** stop if a simpler radial-target or AdamP guard matches AdamO-lite, if best configs use degenerate `wd=0`/no-op radial controls, or if gains appear only under an unfair radial-LR grid not given to controls.

## Recommendation

**Admit** a future empirical AdamO proxy, but only with strict labels and gates:

- Admit **Probe 2 first** if implementation time is scarce, because it can falsify the likely equivalence to radial norm control or AdamP-style projection before building full AdamO.
- Admit **Probe 1** if the team wants a closer AdamO boundary test and can tolerate likely extra state and wall-time overhead.
- Hold any full AdamO reproduction or larger Fashion/CIFAR-style run until a proxy beats tuned AdamW, C-AdamW, AdamP-style projection, and radial norm controls under C23/C42 methodology.

Do not promote AdamO as mandatory baseline yet. Current evidence supports only a scoped scout: AdamO is relevant and mechanistically distinct, but the expected state/transient overhead and high equivalence risk mean it should earn a slot with a cheap falsifiable proxy first.

## Commands And Artifacts

Commands checked:

```bash
find reports research -maxdepth 4 \( -iname '*C45*' -o -iname '*C46*' -o -iname '*update*clip*' -o -iname '*orthogonal*gradient*' -o -iname '*transient*' -o -iname '*muon*' \)
sed -n '1,220p' reports/C41_cautious_weight_decay_sidecar.md
sed -n '1,220p' reports/C43_cautious_adamw_transient_profiling.md
sed -n '1,240p' reports/C45_update_clipping_control.md
sed -n '1,240p' reports/C44_post_cautious_optimizer_source_scout.md
sed -n '1,220p' reports/C34_muon_cost_quality_audit.md
sed -n '1,220p' reports/C29_oja_covariance_regime_taxonomy.md
```

Artifacts:

- Source index: `/workspace/research/cycle-adamo-radial-boundary-scout/source_index.md`
- Report: `/workspace/reports/C47_adamo_radial_boundary_scout.md`

## Limitations

- No training, GPU, implementation audit, or official-code reproduction was performed.
- I found no official AdamO code in the primary source pages or a quick code search; a future probe will likely be a local proxy.
- C46 artifacts were absent at scout time, so C46 comparisons are mechanism-level only.
- AdamO's source experiments are longer and architecture-sensitive; cached small tasks may fail to express the claimed mechanism.
