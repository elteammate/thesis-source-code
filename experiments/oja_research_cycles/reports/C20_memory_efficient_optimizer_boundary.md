# C20 Memory-Efficient Optimizer Boundary

Date: 2026-05-01  
Owner: C20/Ampere continuation  
Scope: faithfulness and claim-boundary memo for C18/C19 memory-efficient optimizer proxies  
Workspace: `research/cycle-memory-efficient-boundary/`  
Compute: no GPU, no training, no git

## Decision Summary

C18/C19 can make local proxy-comparator claims, but not state-frontier claims, unless the comparator implementations are faithful enough and the tuning/state-byte accounting is symmetric. The safest claim target is: "under this small PyTorch probe, method X remained on the local state-byte/quality Pareto frontier against explicitly named proxies." Claims against Adafactor, SM3, Adam-mini, 8-bit/4-bit optimizers, CAME, GaLore/Q-GaLore, MicroAdam/LDAdam, LOMO/AdaLOMO, or FlashOptim require faithful implementations or must remain cited-only.

## Source Anchors

| Source | Link | Boundary relevance |
| --- | --- | --- |
| Adafactor, Shazeer and Stern 2018 | https://arxiv.org/abs/1804.04235; https://proceedings.mlr.press/v80/shazeer18a.html | Factored second moments, update clipping, relative/parameter-scale updates, dropped momentum in Transformer setting. |
| SM3, Anil et al. 2019 | https://arxiv.org/abs/1901.11150; https://openreview.net/forum?id=SylMyBHg8S | Memory-efficient adaptive optimization via accumulator sketches; a loose sketch is not a faithful SM3 baseline. |
| CAME, Luo et al. 2023 | https://aclanthology.org/2023.acl-long.243/; https://arxiv.org/abs/2307.02047 | Confidence-guided memory-efficient optimizer; should be cited-only unless implemented from paper/library. |
| 8-bit optimizers, Dettmers et al. 2021/2022 | https://arxiv.org/abs/2110.02861; https://openreview.net/forum?id=shpkpVXzo3h | Block-wise dynamic quantization plus stability details; simple uint8 state is only a proxy. |
| 4-bit optimizer states, Li et al. 2023 | https://arxiv.org/abs/2309.01507; https://openreview.net/forum?id=nN8TnHB5nw | Directly threatens any 8-bit-only state frontier; uses specialized row/column quantization and second-moment zero-point handling. |
| Adam-mini, Zhang et al. 2024 | https://arxiv.org/abs/2406.16793; https://openreview.net/forum?id=iBExhaU3Lc | Block/structure-aware reduction of Adam learning-rate resources; grouped-v proxy is not a reproduction. |
| GaLore / Q-GaLore | https://arxiv.org/abs/2403.03507; https://arxiv.org/abs/2407.08296 | Low-rank/quantized gradient projection reduces optimizer-state memory; direct state-frontier threat. |
| MicroAdam / LDAdam | https://arxiv.org/abs/2405.15593; https://arxiv.org/abs/2410.16103 | Low-space Adam variants with compression/error feedback and low-dimensional statistics; must be cited as direct threats. |
| LOMO / AdaLOMO | https://arxiv.org/abs/2306.09782; https://arxiv.org/abs/2310.10195 | Full-parameter finetuning with low/no optimizer-state memory and adaptive low-memory variant. |
| HMAdam/HMAdamW | https://openreview.net/forum?id=xRxh48OAAM | Direct no-first-moment/half-memory Adam prior; desk rejected but still a novelty and framing threat. |
| FlashOptim, Gonzalez Ortiz et al. 2026 | https://arxiv.org/abs/2602.23349 | Recent total-training-memory optimizer suite; threatens broad memory-efficiency frontier language. |
| signSGD / Lion | https://proceedings.mlr.press/v80/bernstein18a.html; https://arxiv.org/abs/2302.06675 | One-state/low-state sign baselines; mandatory for claims that adaptivity is needed. |

## Faithfulness Boundaries

### Adafactor-like factored-v

Faithful enough for a local baseline:

- Matrix tensors use row/column second-moment factored estimates with the Adafactor reconstruction formula.
- Vector tensors either use full second moment or are reported separately.
- Includes update clipping and a parameter-scale or relative-step option, or explicitly labels their absence.
- Uses the same decoupled/coupled weight decay convention and LR schedule controls as AdamW/v-only.

Cited-only or downgraded:

- No clipping, no vector fallback, fixed AdamW LR only, or conv flattening not reported.
- Any implementation that is only "row mean times column mean" but omits the normalization term.

Unsafe positive claim:

- "Beats Adafactor" unless a faithful Adafactor or official/library implementation is used. Safe wording is "beats the local factored-v proxy."

### SM3-lite

Faithful enough for a local baseline:

- Stores per-axis accumulators with clear coordinate reconstruction, and uses the intended max/min sketch behavior rather than arbitrary scalar grouping.
- Reports dense, vector, matrix, and conv tensor handling separately.
- Uses stable epsilon/clipping choices and identical LR/WD sweeps to the tested method.

Cited-only or downgraded:

- Any `sm3_lite_sketch` that uses simplified per-axis maxima but has not been matched against SM3 update equations on toy tensors.
- Any implementation that materializes full `v` persistently.

Unsafe positive claim:

- "Beats SM3" or "covers memory-efficient adaptive optimization." Safe wording is "beats an SM3-style per-axis sketch proxy."

### Grouped-v / Adam-mini-style

Faithful enough for a local baseline:

- Labels itself as `grouped_v_row`, `grouped_v_tensor`, or `grouped_v_module`, not Adam-mini.
- Uses predeclared parameter groups, reports bytes per group, and does not tune groups after seeing outcomes.
- Includes at least row/channel grouping for matrices/conv weights, not only one scalar per tensor.

Cited-only or downgraded:

- Any proxy that does not follow Adam-mini's Hessian/structure-motivated partitioning.
- Any model where module names do not map cleanly to Adam-mini-style blocks.

Unsafe positive claim:

- "Beats Adam-mini" or "Adam-mini is unnecessary." Safe wording is "beats coarse grouped-v proxies; Adam-mini remains a cited prior-art threat."

### Quantized-v proxy

Faithful enough for a local baseline:

- Uses blockwise dynamic quantization of the persistent second-moment state, with explicit block size, scale/zero accounting, and dequant/requant every step.
- Reports persistent state bytes and transient fp32 workspace separately.
- Has toy checks showing dequantized update cosine/norm versus fp32 v-only AdamW.

Cited-only or downgraded:

- Global-tensor min/max quantization, no per-block metadata accounting, no stable embedding handling for NLP, or no percentile/dynamic quantization behavior.
- Any 8-bit proxy used to stand in for 4-bit optimizers, QLoRA paged optimizers, or FlashOptim.

Unsafe positive claim:

- "Beats 8-bit AdamW" or "new quantized optimizer frontier." Safe wording is "beats this local quantized-v proxy."

### Sign / Lion-like

Faithful enough for a local baseline:

- Lion-like baseline stores one momentum buffer and uses sign update with the two beta coefficients and decoupled weight decay convention from the Lion paper.
- signSGD/Signum baseline distinguishes stateless sign from sign-momentum.
- LR grid is separately tuned because sign methods use different LR scales than AdamW.

Cited-only or downgraded:

- A sign update with AdamW LR grid only.
- A single beta setting with no signSGD/stateless control.

Unsafe positive claim:

- "Adaptive second moments are needed" or "sign methods fail" unless Lion/signSGD/Signum are independently tuned.

## Mandatory Comparator Set For State-Byte Pareto Claims

Minimum implemented comparators:

- Full AdamW and Adam with `weight_decay=0` sanity check plus coupled/decoupled decay controls.
- v-only AdamW / `beta1=0` AdamW anchor.
- Adafactor-like factored-v proxy with clipping and vector fallback.
- SM3-style sketch proxy, labeled as proxy unless faithful.
- Grouped-v row/channel and grouped-v tensor proxies.
- Quantized-v proxy with blockwise metadata accounting.
- SGD, momentum, Nesterov, normalized/SNGM, signSGD/Signum, and Lion-like sign momentum.

Minimum cited-only threats if not implemented:

- Adafactor, SM3, CAME, Adam-mini, 8-bit optimizers, 4-bit optimizers, GaLore/Q-GaLore, MicroAdam, LDAdam, LOMO/AdaLOMO, HMAdam/HMAdamW, FlashOptim, QLoRA/paged optimizers when discussing total memory.

Tuning and accounting controls:

- Independent LR/WD sweeps per optimizer family; do not reuse AdamW's best LR for sign, Adafactor-like, or grouped-v proxies.
- Same warmup, clipping, batch order, seeds, model init, eval horizon, and metric selection.
- Report persistent optimizer-state bytes, transient workspace upper bound, parameter/master-weight bytes, gradient bytes, and peak RSS/VRAM separately.
- Pareto plots must use both quality-vs-persistent-state and quality-vs-total-training-memory views.
- At least 3 seeds before "on frontier" language; 5 seeds preferred for stop/promote.

## Red Flags For C18/C19

- Stop or downgrade if a proxy has not passed finite-update and state-accounting unit tests on vector, matrix, and conv tensors.
- Stop state-frontier language if any winning method was tuned with a larger LR/WD budget than AdamW or the memory-efficient comparators.
- Downgrade to "proxy result" if Adafactor-like lacks clipping/relative-step accounting, SM3-lite is not equation-checked, grouped-v is not Adam-mini-like, or quantized-v lacks blockwise metadata.
- Stop if Adam and AdamW differ at `weight_decay=0`; that indicates implementation or checkpoint-state mismatch.
- Stop if the winner only wins early AUC but loses final loss/accuracy, unless early AUC was predeclared as the sole gate metric.
- Stop if state savings disappear when transient workspace, gradients, master weights, or quantization metadata are counted.
- Downgrade if vector/bias/LayerNorm tensors dominate the small probe's state bytes; the result may not transfer to matrix-heavy LLM layers.
- Downgrade if a sign/Lion baseline with its own LR grid matches the winner at equal or lower state bytes.
- Stop broad claims if GaLore/Q-GaLore, 4-bit states, MicroAdam/LDAdam, LOMO/AdaLOMO, or FlashOptim are not implemented and the result is framed as a general memory-efficient optimizer frontier.

## Overlooked Direct Threats

- 4-bit optimizer states are a direct threat to any "8-bit proxy is near the state frontier" framing.
- FlashOptim is a direct threat to broad total-memory claims because it targets optimizer state, gradients, and master weights together.
- LOMO/AdaLOMO are direct threats for full-parameter finetuning memory, especially if C18/C19 report total training memory rather than only optimizer-state bytes.
- MicroAdam and LDAdam are direct threats to low-space Adam framing because they reduce Adam-like state through compression/error feedback or low-dimensional statistics.
- GaLore/Q-GaLore are direct threats when C18/C19 claim memory-efficient training rather than only elementwise second-moment compression.
- HMAdam/HMAdamW directly threatens no-first-moment/half-memory Adam novelty even if its OpenReview status is desk rejected.
- QLoRA/paged optimizers are not direct optimizer-state algorithm comparators for full training, but they threaten any user-facing "fits under memory budget" claim.

## Gate Changes For C18/C19

- Rename proxy methods in reports: `adafactor_factored_v_proxy`, `sm3_lite_proxy`, `grouped_v_row_proxy`, `quantized_v_proxy`, `lion_like_proxy` unless implementation fidelity is verified.
- Add a required "Faithfulness" column to result tables: `faithful`, `proxy`, or `cited_only`.
- Add a required "Claim Allowed" column: `local proxy Pareto`, `faithful baseline Pareto`, or `cited-only threat remains`.
- Require two Pareto gates: persistent optimizer-state bytes and total training memory. Passing only one supports only that one claim.
- Require a downgrade rule: if any cited-only direct threat is plausibly below the claimed state byte point, the conclusion must say "not a state-frontier claim."
- C18/C19 should promote only if the winner survives tuned AdamW, v-only AdamW, Adafactor-like, SM3-lite, grouped-v, quantized-v, sign/Lion, and simple momentum controls across seeds, and the report does not rely on beating cited-only methods.

## Safe Claim Language

- Safe: "In this small cached-task probe, method X is on the local Pareto frontier against implemented proxy comparators under persistent optimizer-state accounting."
- Safe: "Method X remains competitive after controlling for tuned AdamW, v-only AdamW, factored-v, grouped-v, quantized-v, and sign/momentum proxies."
- Unsafe: "New state frontier," "beats Adafactor/SM3/Adam-mini/8-bit optimizers," "memory-efficient optimizer SOTA," or "general full-training memory reduction" unless faithful implementations and total-memory accounting are present.

## Search Bounds

Searched primary arXiv, PMLR, ACL Anthology, OpenReview, official/local C14 notes, and current local reports for memory-efficient optimizer baselines and state-frontier threats. No C18/C19 result artifacts were present in the workspace at scan time. No training or GPU work was run.
