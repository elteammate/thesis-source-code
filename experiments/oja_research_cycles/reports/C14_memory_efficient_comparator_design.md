# C14 Memory-Efficient Comparator Design

Date: 2026-05-01  
Owner: C14/Ampere continuation  
Scope: implementable comparator specs if C12 no-first-moment AdamW shows a signal  
Write scope: `research/cycle-memory-efficient-comparator-design/`, this report  
Compute: design only; no GPU, no training, no git

## Decision

If C12 promotes beyond the current smoke, the next gate should add **cheap local implementations** of Adafactor-like factored variance, SM3-like accumulator sketches, Adam-mini-style grouped variance, and an 8-bit/quantized-state proxy. CAME should be treated as optional or cited-only unless the gate allows a first-moment buffer, because faithful CAME is not a no-first-moment optimizer.

The implementation target should be a single local PyTorch optimizer class with per-parameter-mode dispatch, explicit state-byte accounting, and identical training-loop controls to the existing C12 harness.

## Comparator Specs

Notation: parameter tensor `p`, gradient `g`, AdamW-style decoupled weight decay `p *= 1 - lr * wd`, step `t`, second-moment decay `b2`, epsilon `eps`, update clipping threshold `clip_rms`.

### 1. Baseline no-first-moment AdamW

Use the existing C12 implementation as the anchor.

```python
v = b2 * v + (1 - b2) * g.square()
vhat = v / (1 - b2 ** t)
u = g / (sqrt(vhat) + eps)
p *= (1 - lr * wd)
p -= lr * u
```

State: one fp32 tensor `v` with `N = p.numel()` elements.

### 2. Adafactor-like factored second moment

For tensors with at least two non-singleton dimensions, flatten to matrix `G` with shape `(R, C)`. For linear weights, `R=out`, `C=in`; for conv weights, `R=out_channels`, `C=in_channels * kH * kW`. Bias/vector tensors fall back to full `v`.

```python
S = G.square()
row = b2 * row + (1 - b2) * mean(S, dim=1)   # [R]
col = b2 * col + (1 - b2) * mean(S, dim=0)   # [C]
row_hat = row / (1 - b2 ** t)
col_hat = col / (1 - b2 ** t)
scale = outer(row_hat, col_hat) / mean(row_hat).clamp_min(eps)
U = G / (sqrt(scale) + eps)
U = clip_by_rms(U, clip_rms)                 # optional but recommended
P *= (1 - lr * wd)
P -= lr * reshape(U)
```

Feasible in <1 day. This is not a full Adafactor reproduction unless it also matches relative step-size, parameter-scale update, factored decay schedule, and exact clipping defaults. For C12, the cheap comparator is enough to test whether factored second moment explains the signal.

### 3. SM3-like accumulator sketch

Implement an "SM3-lite" sketch, not a faithful paper reproduction. For each tensor dimension `d`, store one fp32 accumulator vector `a_d` with length `shape[d]`. The effective accumulator for each coordinate is the elementwise minimum over broadcasted per-dimension accumulators. Update each sketch with slice maxima to preserve an upper-bound flavor.

```python
S = g.square()
for d in range(g.ndim):
    reduce_dims = tuple(i for i in range(g.ndim) if i != d)
    slice_stat = S.amax(dim=reduce_dims) if reduce_dims else S
    a[d] = maximum(b2 * a[d], slice_stat)     # cheap conservative sketch

V = broadcast_min([a[d].view(shape with dim d) for d in dims])
u = g / (sqrt(V) + eps)
p *= (1 - lr * wd)
p -= lr * u
```

Feasible in <1 day for dense tensors. Red flag: because this is not exact SM3, a positive C12 claim cannot say "beats SM3" unless a faithful implementation or library implementation is added. Label as `sm3_lite_sketch`.

### 4. CAME-style confidence correction

Faithful CAME is risky for this gate because it is memory-efficient Adam-like, not no-first-moment-only. It uses confidence/instability correction on top of factored adaptive state and generally retains first-moment-style smoothing. Recommended handling:

```python
# Optional CAME-lite only; do not use for novelty claims.
U_factored = adafactor_like_update(g)
V_full_or_diag = ema_square(g)               # only for small tensors or sampled check
U_ref = g / (sqrt(V_full_or_diag_hat) + eps)
conf = clamp(rms(U_ref) / (rms(U_factored) + eps), cmin, cmax)
u = conf * U_factored
p *= (1 - lr * wd)
p -= lr * u
```

Implementation recommendation: keep CAME **cited-only** for the first <1-day C14 probe unless a local library implementation exists. If implemented as `came_lite_confidence`, count any full reference variance or momentum state honestly and forbid claims against CAME proper.

### 5. Adam-mini-style parameter grouping approximation

Implement grouped variance, not full Adam-mini. Partition parameters into groups by module/tensor role, then assign either one scalar variance per group or per-output-channel variance for matrix/conv weights.

```python
# group can be tensor-level, row-level, or named module bucket
s_group = b2 * s_group + (1 - b2) * mean(g.square(), over group)
s_hat = s_group / (1 - b2 ** t)
u = g / (sqrt(broadcast(s_hat)) + eps)
p *= (1 - lr * wd)
p -= lr * u
```

Suggested modes:

- `grouped_v_tensor`: one scalar per parameter tensor.
- `grouped_v_row`: one scalar per output row/channel for matrix/conv weights; vector fallback one scalar.
- `grouped_v_module`: one scalar for attention/MLP/head buckets only if model naming supports it.

Feasible in <1 day. Red flag: do not call this Adam-mini reproduction. It is an Adam-mini-style approximation that tests whether coarse variance grouping explains the C12 signal.

### 6. 8-bit / quantized-state proxy

Use blockwise dynamic quantization for the persistent second-moment state. Store `q` as `uint8` plus fp32 `scale` and `zero` or use symmetric int8 with fp32 `absmax`. Dequantize for update, update in fp32 transient workspace, then requantize.

```python
v = dequant(q, scale, zero)                  # transient fp32
v = b2 * v + (1 - b2) * g.square()
vhat = v / (1 - b2 ** t)
u = g / (sqrt(vhat) + eps)
q, scale, zero = quantize_blockwise(v, block_size=2048)
p *= (1 - lr * wd)
p -= lr * u
```

Feasible in <1 day as `quantized_v_proxy`. It is not a faithful bitsandbytes 8-bit optimizer unless it matches blockwise dynamic quantization, percentile clipping, stable embeddings, and implementation details. Positive claims must say "8-bit proxy", not "8-bit Adam".

## Persistent State Accounting

Assume fp32 state is 4 bytes/element, uint8 state is 1 byte/element, block size `B=2048`, matrix shape `(R, C)`, conv shape `(O, I, kH, kW)`, flattened conv columns `K = I*kH*kW`, and total elements `N`.

| Optimizer state | Vector `N` | Matrix `R*C` | Conv `O*I*kH*kW` | Notes |
| --- | ---: | ---: | ---: | --- |
| AdamW | `2N` elems = `8N` bytes | `8RC` bytes | `8OK` bytes | `m` + `v`. |
| C12 v-only AdamW | `N` = `4N` bytes | `4RC` bytes | `4OK` bytes | Current no-first-moment anchor. |
| Momentum/Nesterov | `N` = `4N` bytes | `4RC` bytes | `4OK` bytes | First moment only. |
| Lion/sign momentum | `N` = `4N` bytes | `4RC` bytes | `4OK` bytes | One momentum buffer in local proxy. |
| Adafactor-like | `N` = `4N` bytes | `4(R+C)` bytes | `4(O+K)` bytes | Vector fallback full variance. |
| SM3-lite per-axis | `N` = `4N` bytes | `4(R+C)` bytes | `4(O+I+kH+kW)` bytes | Uses per-axis sketches; flattened variant is `4(O+K)`. |
| Grouped-v tensor | `1` = `4` bytes | `4` bytes | `4` bytes | Extremely coarse; likely underfits. |
| Grouped-v row/channel | `1` = `4` bytes | `4R` bytes | `4O` bytes | Better Adam-mini-style local approximation. |
| Quantized v-only proxy | `N + 8*ceil(N/B)` bytes | `RC + 8*ceil(RC/B)` bytes | `OK + 8*ceil(OK/B)` bytes | `uint8 q` plus fp32 `scale,zero` per block. |
| CAME-lite confidence | at least `4(R+C)`; often `4N + 4(R+C)` or more | `>= 4(R+C)` bytes | `>= 4(O+K)` bytes | Count full momentum/reference variance if used. |

Transient workspace is separate from persistent state:

- Adafactor-like: reconstructed `scale` and update `U`, up to `N` or `2N` fp32 elements if not streamed.
- SM3-lite: broadcasted accumulator view can be lazy; materialized `V` and update are up to `2N` fp32 elements.
- Quantized proxy: dequantized fp32 `v` plus update, up to `2N` fp32 transient elements.
- CAME-lite: if using a full reference variance for confidence, transient plus persistent costs may approach v-only AdamW and should be reported.

## Feasibility In A <1-Day PyTorch Probe

Implement first:

- `adafactor_factored_v`: matrix/conv flattened factored variance; vector fallback full `v`.
- `sm3_lite_sketch`: per-axis max sketch with broadcast-min preconditioner.
- `grouped_v_row` and `grouped_v_tensor`: Adam-mini-style coarse variance.
- `quantized_v_proxy`: blockwise uint8 second-moment state with fp32 dequant/requant each step.
- Existing controls: AdamW, Adam coupled, `beta1=0`/v-only AdamW, SGD/momentum/Nesterov, Lion/sign, normalized/SNGM if already available.

Cited-only or optional:

- Faithful CAME: too easy to implement incorrectly and not no-first-moment unless the gate broadens to memory-efficient Adam-family comparators.
- Faithful Adam-mini: requires paper-specific parameter partitioning and optimizer details; use grouped-v approximation for the cheap gate.
- Faithful 8-bit optimizer: use proxy first; add bitsandbytes only in a later GPU/runtime-specific gate.
- MicroAdam/LDAdam/HMAdam: cite as prior-art threats unless an existing implementation is already local.

## Minimal Benchmark Ladder

Primary hypothesis after C12 passes: "No-first-moment adaptive updates remain competitive after adding cheap memory-efficient second-moment comparators, under matched byte accounting and independently tuned LR/WD."

Stage 0: optimizer unit checks, CPU only.

- Random vector, matrix, and conv tensors with fixed gradients.
- Assert finite updates, deterministic state bytes, no in-place autograd breakage, and expected state reductions.
- Compare first-step update cosine/norm against v-only AdamW, Adafactor-like, grouped-v, and quantized proxy.
- Stop if any comparator produces nonfinite updates or state accounting disagrees with formula by >1%.

Stage 1: current C12 harness extension, CPU.

- Datasets: `sklearn_digits`, cached MNIST, cached Fashion-MNIST only; skip downloads.
- Model: existing TinyMLP for parity with C12.
- Seeds: `0,1,2,3,4`.
- Steps: use at least the current C12 smoke length plus a real short run, e.g. `120` steps, early AUC through `40`, eval every `10`.
- LR grid: Adam-like/factored/grouped/quantized `{1e-3, 3e-3, 1e-2}`; SGD/Nesterov `{3e-2, 1e-1, 3e-1}`; Lion/sign `{3e-4, 1e-3, 3e-3}`; normalized/SNGM norm `{0.03, 0.1, 0.3}`.
- WD grid: `{0, 1e-4, 1e-2}` for Adam/AdamW/v-only/factored/grouped/quantized; `{0, 1e-4}` for simple baselines if runtime needs trimming.
- Metrics: early loss AUC, final validation loss, final accuracy/AUC, state bytes, peak RSS, wall time, update norm, update cosine to gradient and to v-only AdamW, nonfinite count.

Stage 2: slightly harder confirmation only if Stage 1 passes.

- Add a small CNN on cached MNIST/Fashion-MNIST or a second small tabular/image task already local.
- Seeds: at least `0,1,2`; reuse the top 2 LR/WD settings per optimizer family from Stage 1 plus AdamW retuned.
- Promote only if the C12-family method beats or matches every feasible memory comparator on the predeclared primary metric.

## Stop And Promote Gates

Stage 1 stop:

- Stop C12 if Adafactor-like, SM3-lite, grouped-v row, or quantized-v proxy matches v-only AdamW within `1%` final loss and `0.5` pp accuracy while using fewer or equal persistent bytes.
- Stop if full AdamW wins early loss AUC by >`3%` and final metric by >`0.5` pp after independent LR/WD tuning.
- Stop if simple baselines from C11, especially Lion/sign or Nesterov, match the best C12-family result within the same metric tolerance at fewer or equal bytes.
- Stop if C13 controls show Adam-vs-AdamW disagreement at `weight_decay=0`; fix implementation before interpreting C12.

Stage 1 promote:

- Promote only if the best no-first-moment method improves persistent optimizer state by at least `40%` vs full AdamW, is within `1%` final validation loss or within `0.5` pp final accuracy/AUC of tuned AdamW on at least `2/3` tasks, and beats all feasible same-byte comparators on early AUC or final metric across at least `3/5` seeds.
- Promotion language: "candidate for larger memory-efficient optimizer comparison," not "new optimizer."

## Red Flags

- Adafactor-like without update clipping or vector fallback can be too weak; a C12 win over that implementation is not a win over Adafactor.
- SM3-lite is only a sketch proxy. It cannot support claims against SM3 proper.
- CAME-lite with no first moment is not faithful CAME; CAME with a full first moment is not a C12 no-first-moment comparator. Keep the claim boundary explicit.
- Grouped-v tensor can be too coarse and may behave like normalized gradient. Track update cosine to normalized/SNGM.
- Quantized-v proxy may have higher transient memory than reported persistent memory. Report both, and do not compare it to production 8-bit optimizers unless using a faithful implementation.
- Conv flattening choices change memory and behavior. Report whether conv weights use `(O, I*kH*kW)`, per-axis SM3, or per-output-channel grouping.
- Bias and LayerNorm/vector tensors dominate some small models poorly; report tensor-type state bytes separately.
- Retuning only C12 but not AdamW/factored/grouped baselines invalidates a positive claim.

## C12/C13 Gate Changes

- C12 should not promote beyond smoke until it beats `adafactor_factored_v`, `sm3_lite_sketch`, `grouped_v_row`, and `quantized_v_proxy` or explains why an implementation is cited-only.
- C12 state accounting must include persistent state by tensor type and transient workspace upper bounds.
- C12 claim language should change from "v-only AdamW signal" to "v-only AdamW remains competitive after memory-efficient comparator controls" only if the Stage 1 promote gate passes.
- C13 should be run before or alongside Stage 1 with `weight_decay=0`, coupled decay, decoupled decay, independent LR/WD sweeps, and fresh-vs-loaded optimizer state controls; otherwise Adam-vs-AdamW discrepancies can contaminate the comparator ranking.

## Engineering Handoff

Implement in `research/cycle-memory-efficient-comparator-design/` as a standalone extension script or a copied C12 harness to avoid mutating prior artifacts. Prefer a single `MemoryEfficientProbeOptimizer` with modes:

- `adamw`, `adam_coupled`, `vonly_adamw`
- `adafactor_factored_v`
- `sm3_lite_sketch`
- `grouped_v_tensor`, `grouped_v_row`
- `quantized_v_proxy`
- existing simple controls if copied from C12/C11

Log one row per optimizer/config/seed with `optimizer`, `state_bytes_persistent`, `state_bytes_transient_upper`, `vector_state_bytes`, `matrix_state_bytes`, `conv_state_bytes`, `early_loss_auc`, `final_loss`, `final_acc`, `wall_sec`, `peak_rss`, `nonfinite`, `update_norm`, and `cos_to_vonly`.
