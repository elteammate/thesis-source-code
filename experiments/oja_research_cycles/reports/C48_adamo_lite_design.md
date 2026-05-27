# C48 AdamO-Lite Implementation Spec And Geometry Tests

## Summary

C48 converts the C47 AdamO/radial-tangential boundary into an implementation-ready local proxy spec. No training, GPU, or shared-code edits were performed. The recommended future empirical identity is `adamo_lite_no_curvature`: per-parameter-block tangential Adam moments plus a scalar radial controller. It is deliberately a proxy, not a faithful AdamO reproduction, because it omits AdamO's curvature-adaptive radial step and architecture-specific rules. The first empirical handoff should also include `radial_norm_ablation`, a smaller control that tests whether any benefit is just radial norm control rather than tangential Adam dynamics.

## Scope And Labels

Owned C48 artifacts:

- Design report: `/workspace/reports/C48_adamo_lite_design.md`
- Standalone geometry skeleton: `/workspace/research/cycle-adamo-lite-design/geometry_test_skeleton.py`

Proxy labels for future C23/C42 normalized outputs:

| Field | `adamo_lite_no_curvature` value | `radial_norm_ablation` value |
|---|---|---|
| `method_family` | `adamo_lite` | `radial_norm_control` |
| `method_id` | `adamo_lite_no_curvature` | `radial_norm_ablation` |
| `is_proxy` | `true` | `true` |
| `proxy_target` | `AdamO radial/tangential local proxy` | `radial norm-control ablation for AdamO boundary` |
| `curvature_proxy` | `none` | `none` |
| `projection_scope` | `tensor_block_full_flatten` | `none` |
| `radial_state_mode` | `scalar_per_block` | `scalar_per_block` |
| `tangent_state_mode` | `full_tensor_m_v` | `full_adam_m_v_no_tangent_projection` |
| `weight_decay_semantics` | `pure_radial_decay_term` | `radial_norm_control_term` |
| `fallback_mode` | `adam_like_low_norm_or_ineligible` | `adam_like_low_norm_or_ineligible` |

## Parameter-Block Handling

Default block rule:

- Eligible blocks are trainable weight tensors with `numel >= min_block_numel`, default `min_block_numel=16`.
- Treat each eligible tensor as one flattened block for dot products and norms. Do not split rows/channels in the first proxy unless a later report explicitly labels a new `projection_scope`.
- Biases, scalar parameters, normalization affine parameters, embeddings with sparse gradients, and tensors with `norm <= radial_eps` use the fallback optimizer for that step.
- Conv kernels are one block per tensor, flattened across all dimensions.
- The radial unit vector is `u = p / ||p||_2` for the current parameter tensor before applying the step.

Low-norm fallback:

- If `||p||_2 <= radial_eps` or `not isfinite(||p||_2)`, skip radial/tangential decomposition for that tensor and run the fallback Adam-like update.
- Record `fallback_blocks`, `fallback_param_count`, and `fallback_reason=low_norm_or_ineligible`.
- Default `radial_eps=1e-12` in fp32. Use a larger value only if normalized methodology records it.

## Projection Formulas

For a parameter block `p` and any tensor `x` with the same shape:

```text
r = ||p||_2
u = p / r
dot_x = <x, u>
x_rad = dot_x * u
x_tan = x - x_rad
```

Required numerical checks:

- `abs(<x_tan, u>) <= projection_tol * max(1, ||x||_2)` with default `projection_tol=1e-6` for fp32 tests.
- Project the preconditioned Adam-like update again after dividing by `sqrt(v_hat)+eps`, because elementwise preconditioning can reintroduce a radial component.
- Reproject stored tangential momentum at each step before mixing in the new tangential gradient, because the tangent space changes when `p` changes.

## `adamo_lite_no_curvature` Pseudocode

State per eligible tensor block:

- `m_tan`: fp32 tensor, same shape as `p`.
- `v_tan`: fp32 tensor, same shape as `p`.
- `m_rad`: fp32 scalar tensor for the radial controller.
- `step`: integer.

Hyperparameters:

- `lr`: tangential learning rate.
- `radial_lr`: radial learning rate. Default `radial_lr=lr`; must be logged separately.
- `betas=(beta1, beta2)` for tangential Adam moments.
- `beta_rad` for scalar radial momentum. Default `beta_rad=beta1`.
- `weight_decay`: radial decay coefficient.
- `eps`: Adam denominator epsilon.
- `radial_eps`: low-norm fallback threshold.

Update, in descent convention:

```text
step += 1

if ineligible(p) or ||p|| <= radial_eps:
    run fallback Adam-like update on raw gradient g
    label fallback for this block
    continue

r = ||p||_2
u = p / r

g_rad_scalar = <g, u>
g_tan = g - g_rad_scalar * u

# Tangent-space state follows the current parameter direction.
m_tan = m_tan - <m_tan, u> * u

m_tan = beta1 * m_tan + (1 - beta1) * g_tan
v_tan = beta2 * v_tan + (1 - beta2) * (g_tan * g_tan)

m_hat = m_tan / (1 - beta1**step)
v_hat = v_tan / (1 - beta2**step)

q = m_hat / (sqrt(v_hat) + eps)
q_tan = q - <q, u> * u

# Pure radial branch. Positive radial_grad shrinks the norm under descent.
radial_grad = g_rad_scalar + weight_decay * r
m_rad = beta_rad * m_rad + (1 - beta_rad) * radial_grad
m_rad_hat = m_rad / (1 - beta_rad**step)

p = p - lr * q_tan - radial_lr * m_rad_hat * u
```

Weight decay semantics:

- Do not add `weight_decay * p` into `g` before Adam preconditioning.
- Do not apply ordinary decoupled AdamW shrink on the tangential branch.
- `weight_decay * r` is a scalar radial derivative. With zero loss gradient, positive `weight_decay` shrinks the norm by moving along `-u`.
- If future work adds target-norm control, it must use a new method id such as `adamo_lite_target_norm` and log `target_norm_mode`.

Persistent state bytes:

```text
eligible tensor with P elements, fp32 state:
m_tan: 4P bytes
v_tan: 4P bytes
m_rad: 4 bytes
step: implementation integer, count separately if material
total lower bound: 8P + 4 bytes
```

This scalar-radial proxy has essentially AdamW-sized persistent tensor state plus one scalar per eligible block. It is not a faithful literal AdamO memory accounting if the source implementation stores full radial tensor state or previous-gradient curvature state. Future reports must label this explicitly.

Transient upper-bound fields to log or statically estimate:

- `transient_projection_bytes_upper = 4P * N_projection_temporaries`
- `N_projection_temporaries` lower bound: `u`, `g_tan`, `q`, `q_tan`, and optionally `m_tan_reprojected`; use `5` for a conservative Python/PyTorch implementation if not measured.
- `transient_scalar_count`: norms and dot products, usually small.
- `wall_time_s`, `examples_per_s`, and if GPU is later used, `cuda_peak_allocated_bytes` and `cuda_peak_reserved_bytes`.

## `radial_norm_ablation` Pseudocode

Purpose: isolate radial norm control from tangential AdamO semantics. This is a guard against falsely attributing a radial-norm schedule or Weight-Norm-Control-like behavior to AdamO.

State per eligible tensor block:

- `m`: fp32 tensor, same shape as `p`.
- `v`: fp32 tensor, same shape as `p`.
- `m_rad`: fp32 scalar tensor.
- `step`: integer.

Update:

```text
step += 1

m = beta1 * m + (1 - beta1) * g
v = beta2 * v + (1 - beta2) * (g * g)
m_hat = m / (1 - beta1**step)
v_hat = v / (1 - beta2**step)
adam_update = m_hat / (sqrt(v_hat) + eps)

if ineligible(p) or ||p|| <= radial_eps:
    p = p - lr * adam_update
    label fallback
    continue

r = ||p||_2
u = p / r

if target_norm is None:
    radial_signal = weight_decay * r
else:
    radial_signal = (r - target_norm) + weight_decay * r

m_rad = beta_rad * m_rad + (1 - beta_rad) * radial_signal
m_rad_hat = m_rad / (1 - beta_rad**step)

p = p - lr * adam_update - radial_lr * m_rad_hat * u
```

Key non-equivalence:

- This ablation does not project `g`, `m`, or the preconditioned update into the tangent space.
- It can improve or hurt by norm control alone. If it matches `adamo_lite_no_curvature`, the empirical result should be interpreted as a radial-control result, not AdamO-style tangential preconditioning.

Persistent state bytes:

```text
m: 4P bytes
v: 4P bytes
m_rad: 4 bytes
total lower bound: 8P + 4 bytes
```

## Deterministic Geometry Tests

The standalone skeleton at `/workspace/research/cycle-adamo-lite-design/geometry_test_skeleton.py` implements these CPU checks. A later engineer should port equivalent tests into the experiment workspace before any training.

| Test | Required assertion | Failure meaning |
|---|---|---|
| Tangential projection dot product | For fixed nonzero `p` and arbitrary `x`, `abs(<project_tangent(x,p), p/||p||>) < 1e-6`. | Projection formula or flattening convention is wrong. |
| Radial branch norm direction | With `g=0`, `weight_decay>0`, `lr=0`, and `radial_lr>0`, one step reduces `||p||`. With negative radial loss gradient and `weight_decay=0`, one step increases `||p||`. | Sign convention for radial descent is wrong. |
| Low-norm fallback | For `p=0`, step is finite, does not divide by zero, and returns/logs fallback. | Near-zero blocks can produce NaNs or unlabeled behavior. |
| State reprojection sanity | Stale `m_tan` with radial component is reprojected so updated `m_tan` and final `update` are tangent to current `p` when `radial_lr=0`. | Tangent state leaks radial updates; AdamP equivalence guard becomes ambiguous. |
| AdamP equivalence boundary | With `radial_lr=0`, output update is tangential like an AdamP-style projection guard; with nonzero radial branch and decay, the parameter step differs. | The proxy cannot distinguish tangent-only projection from radial/tangential AdamO-lite. |

Skeleton command:

```bash
uv run python /workspace/research/cycle-adamo-lite-design/geometry_test_skeleton.py
```

Expected output:

```text
C48 geometry skeleton checks passed
```

## Normalized Methodology Additions For C49

Add these columns to the C23/C42-compatible aggregate or store them as extra normalized fields if the CLI accepts passthrough columns:

| Column | Meaning |
|---|---|
| `method_family` | `adamo_lite`, `radial_norm_control`, `adamw`, `c_adamw`, `adamp_guard`, etc. |
| `method_id` | Exact optimizer identity, not just family. |
| `is_proxy` | Boolean string; all C49 AdamO variants should be `true`. |
| `proxy_target` | Human-readable target, e.g. `AdamO radial/tangential local proxy`. |
| `projection_scope` | `tensor_block_full_flatten`, `none`, or later explicit scope. |
| `radial_state_mode` | `scalar_per_block`, `none`, or later explicit mode. |
| `curvature_proxy` | `none` for C48 design; do not leave blank. |
| `radial_lr` | Numeric radial LR used. |
| `radial_lr_ratio` | `radial_lr / lr` when defined. |
| `beta_rad` | Scalar radial momentum beta. |
| `target_norm_mode` | `none`, `initial_norm`, `fixed_value`, or `scheduled`. |
| `weight_decay_semantics` | `pure_radial_decay_term`, `radial_norm_control_term`, or baseline semantics. |
| `fallback_block_count` | Number of blocks using fallback at least once. |
| `fallback_param_fraction` | Parameter fraction that used fallback at least once. |
| `persistent_state_bytes_lower_bound` | Static lower-bound persistent optimizer state bytes. |
| `transient_state_bytes_upper_bound` | Conservative per-step transient estimate or measured peak. |
| `wall_time_s` | End-to-end time for config. |
| `nonfinite_count` | Count of nonfinite loss/update/state events. |

Seed sidecar requirements:

- Pair every candidate row with the matched tuned AdamW row by `task`, `model`, `seed`, `split_id`, `schedule_id`, and comparable tuning budget.
- Include per-seed signs for early AUC delta, final loss delta, and final accuracy delta.
- Preserve `fallback_param_fraction` per seed so low-norm fallback does not hide no-op behavior.

## Empirical Handoff For C49

Recommended C49 task: implement only the optimizer proxy and deterministic tests first; run training only after tests pass.

Implementation order:

1. Implement projection helpers and CPU tests from the C48 skeleton in the C49 owned workspace.
2. Implement `radial_norm_ablation` and `adamo_lite_no_curvature` as local optimizers or update functions, not shared library code.
3. Run deterministic geometry tests before importing datasets.
4. Run the smaller radial branch ablation first on the fastest cached image setting if C45/C46 GPU contention is cleared.

Minimum baseline controls:

- Tuned AdamW with the same LR/WD/schedule budget.
- C-AdamW if available from the same task harness.
- AdamP-style tangential projection guard.
- `radial_norm_ablation`.
- Nesterov/SGD momentum only if it is already cheap in the harness.

Primary metric:

- Early eval-loss AUC, normalized to the matched AdamW baseline.

Secondary metrics:

- Final eval loss, final accuracy, seed sign consistency, norm oscillation, radial update energy fraction, tangent update cosine to AdamW, wall time, persistent state bytes, transient upper-bound bytes, fallback fraction, and nonfinite count.

Decision rule:

- Continue only if the same `adamo_lite_no_curvature` identity beats tuned AdamW by `>=3%` early eval-loss AUC on at least 2/3 evaluated cells, with final loss within `1%`, final accuracy no worse than `0.5 pp`, zero nonfinite, no same-or-lower-byte dominance failure versus simpler controls, and no C23/C42 promotion-blocking flags.
- It must also beat `radial_norm_ablation` and the AdamP-style guard by at least `1.5%` early AUC or show a clear final loss/accuracy advantage. Otherwise interpret the result as norm-control/projection equivalence and stop.

Stop criteria:

- Geometry tests fail or require changing signs/formulas after training starts.
- Candidate is dominated by AdamW, C-AdamW, AdamP guard, or radial ablation at same-or-lower persistent bytes.
- Gains require unfair radial-LR or target-norm search not given to controls.
- `fallback_param_fraction` is large enough that the method identity mostly becomes Adam-like fallback.
- Wall time exceeds `2x` tuned AdamW without `>5%` early-AUC gain on both image tasks.

## Risk Register

| Risk | Why it matters | Mitigation |
|---|---|---|
| Proxy faithfulness | C48 omits curvature-adaptive radial LR and architecture-aware AdamO rules. | Label `is_proxy=true`, `curvature_proxy=none`, and avoid source reproduction claims. |
| AdamP equivalence | Tangent-only updates may duplicate AdamP-style projection. | Include AdamP guard and require AdamO-lite to beat it. |
| Radial norm-control equivalence | Improvements may come from target norm or radial decay, not tangent Adam. | Include `radial_norm_ablation` and require separation. |
| State accounting ambiguity | Scalar radial state is lower-state than a literal full radial tensor implementation. | Report lower-bound bytes and proxy state mode explicitly. |
| Transient overhead | Projection temporaries and dot/norm ops can dominate tiny CNN wall time. | Log wall time and transient upper-bound fields; apply C43-style overhead caution. |
| Low-norm fallback hides behavior | Many biases or near-zero tensors could use Adam fallback. | Restrict eligible blocks and log fallback counts/fractions. |
| Weight decay semantics drift | Adding WD into gradients would collapse the boundary back toward Adam/L2 behavior. | Unit test radial direction and record `weight_decay_semantics`. |
| Denominator radial leakage | Elementwise Adam denominator can reintroduce radial components. | Project the preconditioned update `q` again and test update dot product. |

## Commands

No training or GPU commands are part of C48. Validation command:

```bash
uv run python /workspace/research/cycle-adamo-lite-design/geometry_test_skeleton.py
```

## Limitations

- This is a design and deterministic geometry-test cycle only.
- The formulas are a local AdamO-lite proxy derived from the C47 boundary, not official AdamO code.
- The persistent byte accounting is a lower bound for this proxy and should not be used to claim AdamO is memory-efficient.
- C49 still needs a code-level implementation audit before any training result can influence the optimizer portfolio.
