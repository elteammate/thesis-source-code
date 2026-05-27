# C52 Post-AGC Optimizer Source Scout - Source Index

Access date for online sources: 2026-05-01.

## Search Bounds

- Searched recent optimizer/control sources around AdamW replacements, state dynamics, spike/norm controls, variance-reduced momentum, weight-decay/norm control, and memory-efficient Adam-family variants.
- Preferred arXiv, OpenReview, official GitHub repositories, and local completed cycle reports.
- Did not run training, clone repositories, audit full source code, extract all PDFs, or perform exhaustive citation chasing.
- Negative/rejected lanes from local continuity: Oja, v-only/no-first-moment AdamW, Lion/sign-only, Muon/RACS-like matrix regularization, CWD sign-selective decay, GAF, Orthogonal-AdamW, generic schedule-free/parameter-free controls, and AGC-style unitwise clipping.

## Online Sources Considered

| Source | URL | Use in C52 |
| --- | --- | --- |
| ADOPT: Modified Adam Can Converge with Any beta2 with the Optimal Rate | https://arxiv.org/abs/2411.02853 | Candidate cheap AdamW-family control: previous-second-moment normalization and changed momentum/normalization order. |
| ADOPT official implementation | https://github.com/iShohei220/adopt | Implementation boundary; README notes clipped ADOPT stability update and `decouple=True` AdamW replacement mode. |
| MARS: Unleashing the Power of Variance Reduction for Training Large Models | https://arxiv.org/abs/2411.10438 ; https://openreview.net/forum?id=NrcKQ3ASLZ | Candidate variance-reduced momentum correction direction. |
| MARS official implementation | https://github.com/AGI-Arena/MARS | Source for the scaled gradient-correction form and MARS-AdamW/MARS-Lion/MARS-Shampoo instances. |
| SPAM: Spike-Aware Adam with Momentum Reset | https://arxiv.org/abs/2501.06842 ; https://openreview.net/forum?id=L9eBxTCpQG | Candidate spike-aware momentum reset and clipping direction; ICLR 2025 source. |
| SPAM official/pre-release implementation | https://github.com/TianjinYellow/SPAM-Optimizer | Implementation boundary; code is small/pre-release. |
| GradientStabilizer / Stable-SPAM lineage | https://arxiv.org/abs/2502.17055 ; https://openreview.net/forum?id=BuJ2C6iZRG | Candidate norm-stat gradient magnitude stabilization; source risk because arXiv v3 renamed the work and OpenReview Stable-SPAM was withdrawn. |
| StableSPAM official/pre-release implementation | https://github.com/TianjinYellow/StableSPAM | Implementation boundary; README still describes Stable-SPAM and has TODO release notes. |
| Correction of Decoupled Weight Decay | https://arxiv.org/abs/2512.08217 ; https://openreview.net/forum?id=XHXe1pGwzA | Candidate norm-control sidecar: decoupled WD proportional to LR squared. |
| APOLLO: SGD-like Memory, AdamW-level Performance | https://arxiv.org/abs/2412.05270 ; https://github.com/zhuhanqing/APOLLO | Considered but not proposed because it overlaps stopped memory-efficient/low-rank proxy lanes. |
| Adam-mini: Use Fewer Learning Rates To Gain More | https://arxiv.org/abs/2406.16793 ; https://openreview.net/forum?id=TOnkMNfx9d ; https://github.com/zyushun/Adam-mini | Considered but not proposed as a C52 cycle; useful as memory-efficient source boundary. |
| AdamHD / AdamHuberDecay | https://arxiv.org/abs/2511.14721 | Considered as a weight-decay variant; lower priority than LR-squared WD because source/replication evidence is thinner. |
| REG optimizer | https://arxiv.org/abs/2510.03691 | Considered but excluded because it is explicitly Muon/RACS-like matrix update regularization. |
| Signal-to-noise Adam+ | https://openreview.net/forum?id=ll6bxOyKf0 | Considered but not proposed; ICLR 2026 submission source only, no official code found in this bounded pass. |

## Local Continuity Sources

- `/workspace/reports/C45_update_clipping_control.md`: AGC-style proxy was mixed and exact C-AdamW dominated cleaner cells; RMS/global clipping stopped.
- `/workspace/reports/C51_agc_adamw_proxy_confirmation.md`: AGC proxy archived/not supported after follow-up smoke.
- `/workspace/reports/C50` context from portfolio: AdamO-lite is active; do not duplicate radial/tangential work.
- `/workspace/reports/C49_gradient_agreement_filtering_proxy.md`: GAF stopped; do not propose gradient-agreement filtering again.
- `/workspace/reports/C46_orthogonal_gradient_order_stress.md`: Orthogonal-AdamW stopped; do not propose previous-gradient projection again.
- `/workspace/reports/C41_cautious_weight_decay_sidecar.md`: sign-selective CWD stopped; distinguish LR-squared WD from CWD if used.
- `/workspace/reports/C30_multitimescale_momentum_controls.md`: simplified AdEMAMix stopped; MARS must be treated as a distinct variance-reduction source, not another two-EMA repeat.
- `/workspace/reports/C23_benchmark_methodology_audit.md` and `/workspace/reports/C42_seed_row_methodology_adapter.md`: future probes need normalized aggregate rows and seed sidecars.
