# Meta-Learned Optimizer — Proof of Concept Report

**Date:** 2026-03-13
**Model:** SimpleCNN (6-layer CNN, ~2M params)
**Hardware:** RTX 5070 Ti (16 GB)

---

## 1. What Was Built

A meta-learned optimizer that maintains a low-dimensional subspace of the gradient history using Oja's rule and feeds projection features into a small causal transformer that outputs step-size corrections on top of a momentum baseline.

### Key design points

| Component | Choice |
|---|---|
| Subspace | k=4 Oja basis vectors per group, re-orthogonalized every 50 steps |
| History | 64-step circular buffer → (n, 64, 10) transformer input |
| Transformer | 2-layer GRU-gated decoder-only, hidden=64, 4 heads |
| Groups | 11 gradient groups per SimpleCNN (3 conv, 6 BN, 2 linear); one transformer per kind (3 total) |
| Warmup | First 100 steps: plain SGD with momentum, Oja + history still updated |
| Update | `s = b_momentum + delta_transformer`, reconstructed in param space; per-vector norm clip at 0.1 |
| Meta-training | Truncated BPTT: params detached each step, backward flushed every 20 steps |

---

## 2. Meta-Training (CIFAR-10, 500 episodes)

| Metric | Value |
|---|---|
| Episodes | 500 |
| Inner steps per episode | 500 |
| NaN episodes | 0 / 500 |
| Wall time | 3.55 h (~25.6 s/episode) |
| Meta-loss, episode 0 | 466 |
| Meta-loss, first-third avg | 432 |
| Meta-loss, last-third avg | 379 |
| Meta-loss, last-10 avg | 381 |
| Reduction | −18% |

The meta-loss dropped steadily with no instability after fixing two early issues:
(a) zero-initializing the transformer's output projection to prevent explosion at the warmup→transformer transition, and
(b) chunked backward (every 20 steps) to avoid accumulating 500 computation graphs (~12 GB peak without chunking).

---

## 3. CIFAR-100 Evaluation (out-of-distribution)

Baselines tuned with Optuna (10 trials, 50 epochs each on a 10% val split). Final evaluation: 100 epochs on the full training set.

### Optuna-tuned hyperparameters

| Method | Best params | Val acc (50 ep) |
|---|---|---|
| Adam  | lr=5.7e-4, β=(0.9, 0.999) | 54.7% |
| AdamW | lr=6.9e-4, wd=9.0e-4, β=(0.9, 0.999) | 54.9% |
| Muon  | lr=3.7e-3, momentum=0.9, ns_iters=10 | 57.9% |

### Final results (100 epochs)

| Method | Best acc | Final acc | Time to 50% | Total time |
|---|---|---|---|---|
| Adam    | 59.27% | 59.16% | ~26 s (ep 14) | 200 s |
| AdamW   | 59.73% | 59.67% | ~29 s (ep 14) | 205 s |
| **Muon**    | **60.27%** | **60.15%** | 17 s (ep 5)  | 333 s |
| MetaOpt | 11.68% (**FAIL**) | 1.00% | — | 1324 s |

MetaOpt peaks at 11.68% by epoch 7, then diverges: loss becomes NaN at epoch ~41 and the model collapses to 1% (random chance for 100 classes). The optimizer fails on CIFAR-100.

### Failure diagnosis

1. **Trajectory length mismatch (dominant cause).** Meta-training used N=500 inner steps ≈ 1.3 CIFAR-10 epochs. Evaluation ran for 100 epochs ≈ 39,000 steps — 78× beyond the training horizon. After step 500 the transformer reads a history it was never trained for and generates increasingly harmful updates.

2. **Task shift.** CIFAR-10 → CIFAR-100 changes `classifier.3` from 10 to 100 output neurons, altering gradient group dimensions and statistics. The initial loss scale doubles (ln(10)≈2.3 → ln(100)≈4.6) and gradient norms scale accordingly — inputs the transformer was not trained on.

3. **Slow inference.** MetaOpt takes 7.6 s/epoch vs 2 s for Adam (3.8×), entirely from 11 sequential transformer forward passes per mini-batch.

---

## 4. CIFAR-10 Evaluation (in-distribution)

All methods run for 4000 optimizer steps (≈10.3 epochs) on CIFAR-10. Baselines tuned with Optuna (5 trials, 20 epochs). MetaOpt uses the frozen checkpoint, num_classes=10 (same as meta-training).

### Optuna-tuned hyperparameters

| Method | Best params | Val acc (20 ep) |
|---|---|---|
| Adam  | lr=9.9e-4, β=(0.95, 0.99) | 83.3% |
| AdamW | lr=6.2e-3, wd=0.084, β=(0.95, 0.999) | 83.8% |
| Muon  | lr=3.6e-2, momentum=0.9, ns_iters=10 | **87.2%** |

### Step-level test accuracy

| Method | Step 390 (1 ep) | Step 780 (2 ep) | Step 1560 (4 ep) | Step 4000 (10 ep) | s / epoch |
|---|---|---|---|---|---|
| Adam    | 60.3% | 65.8% | 73.3% | 80.1% | 1.7 s |
| AdamW   | 42.8% | 58.4% | 64.4% | 80.2% | 1.8 s |
| **Muon**    | **68.5%** | **72.2%** | **78.8%** | **85.4%** | 2.9 s |
| MetaOpt | 47.1% | 50.3% | 53.7% | 60.4% | 7.7 s |

MetaOpt converges cleanly with no NaN and no divergence, confirming the optimizer is learning. However it lags the baselines at every step count and is 4.5× slower per epoch than Adam.

### Observations

- **Early gap.** The 100-step warmup phase (plain SGD, no transformer) consumes 26% of the first epoch. During that window baselines can already reach 60–68%.
- **Slow plateau.** After the training horizon (step 500) the optimizer continues to improve but slows — from 53.7% at step 1560 to 60.4% at step 4000. The transformer's learned policy was never trained on trajectories this long even for the same task.
- **No catastrophic failure.** Unlike CIFAR-100, the optimizer does not diverge. This isolates the earlier failure as a horizon + domain shift problem, not a fundamental flaw in the update rule.
- **Wall-clock gap.** By wall-clock time MetaOpt's 60.4% at 124 s corresponds to Adam's 73.3% at 8 s — a 15× wall-clock deficit.

---

## 5. Go / No-Go Verdict

**No-go in current form.** The optimizer learns on its training task (CIFAR-10) but is not competitive:

- 25 percentage points behind Muon at equal step counts
- 4–15× slower depending on how you count
- Does not generalize to longer horizons on the same task
- Catastrophically fails on a shifted task (CIFAR-100)

The idea is not fundamentally broken — the convergence and steady improvement on CIFAR-10 show the transformer is learning a useful signal. But the implementation has enough structural limitations that a full-scale study would not be informative until those are addressed.

---

## 6. Ideas for Next Steps

The issues form a natural priority order. Each item is roughly independent and addresses one specific failure mode.

### 6.1 Fix the horizon mismatch first (highest priority)

The training horizon N=500 was chosen to keep iteration time short. This was the right call for debugging, but it means the transformer has never seen what "long-run convergence" looks like. Before anything else:

- **Increase N progressively.** Start with N=2000, then 5000, then 10000. Each doubling roughly doubles meta-training wall time but directly extends the optimizer's useful range. The 4000-step CIFAR-10 evaluation only goes out-of-distribution by 8×; with N=5000 it would stay in-distribution for the whole run.
- **Curriculum.** Start episodes at N=200 and ramp to N=2000 over the first 200 episodes. This stabilizes early training (the transformer hasn't seen much history yet) and exposes it to longer horizons as it matures.

### 6.2 Fix the inference bottleneck

At 7.7 s/epoch vs 1.7 s for Adam, the overhead is prohibitive even if accuracy were competitive. The hot path is 11 transformer forward passes per mini-batch, called sequentially inside the training loop. Three concrete fixes:

- **Batch transformer calls across mini-batches.** Buffer K=8–16 consecutive gradient snapshots and call the transformer once per K steps instead of every step. The transformer input already has a 64-step history window, so the output changes slowly — once-per-K-steps is a good approximation.
- **Asynchronous update.** Run the transformer on a background thread/stream. The current step uses the previous step's update while the new update is being computed. This essentially eliminates the transformer latency.
- **Reduce the call count.** Merge the 6 BN groups (all have n=1) into a single norm transformer call with a group-type embedding. This cuts from 11 to 6 calls per step.

### 6.3 Scale-invariant features

The transformer inputs are raw gradient projections, whose scale depends on the loss magnitude, learning rate, and task. When the task changes from CIFAR-10 to CIFAR-100 the gradient norms roughly double (larger loss → larger gradient), shifting the input distribution. Fix by normalizing the projection history before feeding the transformer:

```python
# Replace raw projections with sign + log-magnitude
proj_mag   = proj.abs().log1p() * proj.sign()   # (n, 5)
step_mag   = s_hist.abs().log1p() * s_hist.sign()  # (n, 5)
X = cat([proj_mag, step_mag], dim=-1)           # (n, 64, 10)
```

This makes the features invariant to gradient scale, which is the dominant distribution shift between tasks.

### 6.4 Better meta-loss for convergence

The current meta-loss `L = Σ (t/N) * loss_t` incentivizes reducing loss at every step, weighted toward the end. But it does not explicitly reward the optimizer for converging to a low-loss region. Two alternatives worth trying:

- **Terminal loss.** `L = Σ_{t=N-K}^{N} loss_t` with K=50. Only penalizes the last 50 steps. Forces the transformer to learn policies that converge, not just decrease loss quickly early on.
- **Relative improvement.** `L = loss_N / loss_1`. Rewards total loss reduction regardless of scale. More robust across tasks.

### 6.5 In-distribution generalization before cross-task transfer

The CIFAR-100 experiment jumped from "trained on 500 CIFAR-10 steps" to "evaluated on 39,000 CIFAR-100 steps" — two simultaneous distribution shifts. Isolate them:

1. **Same task, same horizon:** CIFAR-10, 500 steps — already done, works.
2. **Same task, longer horizon:** CIFAR-10, 5000 steps — tests horizon generalization alone.
3. **Similar task, same horizon:** CIFAR-10 with label noise or color jitter — tests mild task shift.
4. **Different task, same horizon:** CIFAR-100, 500 steps — tests task transfer without horizon shift.
5. **Different task, longer horizon:** CIFAR-100, 5000 steps — only attempt this once 2–4 are solved.

### 6.6 Stabilize the warmup → transformer transition

The first few steps after warmup ends (step 101) consistently produce a loss spike (2× to 4× the pre-transition loss) even with update-norm clipping. This is because the momentum buffer `Mom` has accumulated 100 steps of gradients and the baseline `b` is already large at transition time. Options:

- **Soft switch.** Instead of a hard cutoff at step 100, interpolate: `α(t) = sigmoid((t - 100) / 20)`, `s = (1-α)*b_sgd + α*(b_momentum + delta)`. This smooths the transition over ~40 steps.
- **Reset Mom at warmup end.** Zero or scale down `Mom` to a small value just before the transformer takes over, so the baseline `b` starts small and grows gradually.
- **Shorter warmup.** Reduce WARMUP_STEPS from 100 to 20–30. Most of the useful history builds up in the first 20–30 steps anyway.

### 6.7 Architecture improvements (lower priority, post-convergence)

These should only be explored once the optimizer reliably converges across tasks and horizons:

- **Learnable warmup.** Replace fixed SGD warmup with a warmup transformer that is also meta-trained. This eliminates the hard transition.
- **Larger subspace.** Increase k from 4 to 8 or 16. The Oja subspace captures only the top-k directions of gradient variance; more dimensions give richer context.
- **Longer history.** Extend the circular buffer from 64 to 128 or 256 steps to give the transformer more context for long-horizon behavior.
- **Shared transformer across groups.** Instead of separate transformers per group kind, use a single transformer with a kind embedding. This pools data across groups, reduces parameter count, and may improve generalization.
