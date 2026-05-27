# C58 Source And Direction Index

Primary report: `/workspace/reports/C58_introspection_next_directions.md`

Cycle-local purpose: preserve the no-training scout output for the next manager slot. C58 recommends admitting centered-variance AdamW / SNR-denominator control first, with VRAdam second and Sophia-G diagnostic third.

Spot-checked sources, accessed 2026-05-01:

- Adam+/SNR-guided centered variance: https://openreview.net/forum?id=ll6bxOyKf0
- VRAdam: https://openreview.net/forum?id=6BhduwrCp3 and https://arxiv.org/abs/2505.13196
- Sophia: https://openreview.net/forum?id=WAujq2apRW and https://arxiv.org/abs/2305.14342
- Lookahead: https://openreview.net/forum?id=BklyySSlIS
- SAM: https://arxiv.org/abs/2010.01412
- Gradient Centralization: https://arxiv.org/abs/2004.01461
- LAMB: https://paperswithcode.com/method/lamb
- Optimizer benchmarking caution: https://openreview.net/forum?id=2J51qUZ0iG

Explicitly not reopened: Oja optimizer/control/diagnostic, v-only/no-first-moment AdamW, Lion/sign, Muon, cautious weight decay, update clipping/AGC as candidate methods, Orthogonal-AdamW, GAF, AdamO-lite, C-AdamW mask cadence, ADOPTW, MARS-AdamW, and the active C55/C57 lines.
