# Reconstructed Experiment Catalog

This document describes the experiments recovered from `/work` and `/hdd`.
It is written so that a reader can understand and reproduce the experiments
without first reading the source code. Generated artifacts and checkpoints were
not copied into this repository; artifact paths below refer to the recovered
source locations that were inspected.

The repository groups the work into six experiment families:

1. Filtering gradients before an optimizer uses them.
2. Summarizing recent gradients with online PCA and feeding those summaries to
   a learned optimizer.
3. Comparing optimizer geometries on synthetic random-label memorization.
4. Comparing the same optimizer geometries on MNIST, including shuffled labels.
5. Comparing matrix-norm optimizers on tabular PMLB datasets.
6. Fine-tuning small Qwen models on Shakespeare sonnets while checking behavior
   on unrelated prompts.

## Common Optimizer Ideas

Several experiments compare update rules that all start with the same object:
the gradient of the current loss with respect to the model parameters. They
differ in how that gradient is converted into a parameter update.

For a parameter tensor `w`, gradient `g`, learning rate `lr`, and optional
momentum buffer `m`, the shared momentum step is:

```text
m <- beta * m + g
use m in place of g for the update
```

When `beta = 0`, this is just the raw gradient.

The main update rules are:

| name in code | plain description | update direction |
| --- | --- | --- |
| `sgd` | Ordinary gradient descent. | `-g` |
| `adam` | PyTorch Adam with running first and second moments. | Adam's normalized adaptive step |
| `l2` | Take a step with fixed Euclidean length in the gradient direction. | `-g / ||g||_2` over all parameters |
| `sign` | Move every scalar parameter by the same amount, using only the sign of its gradient. | `-sign(g)` |
| `nuclear` | For each weight matrix, replace the gradient matrix by its polar factor, a full-rank matrix direction with singular values near 1. | approximately `-U V^T` if `g = U S V^T` |
| `spectral` | For each weight matrix, keep only the strongest rank-1 direction of the gradient. | approximately `-u_1 v_1^T` |
| `muon` | PyTorch Muon for 2D tensors, with AdamW for vectors/biases. | Muon matrix update |

The `nuclear` implementation computes the approximate polar factor with
Newton-Schulz iteration:

```text
X <- g / ||g||_F
repeat ns_steps times:
    X <- 0.5 * X * (3I - X^T X)
update <- -lr * X
```

If the tensor is not a matrix, the custom matrix optimizers fall back to the
global `l2` rule.

The `spectral` implementation estimates the leading singular vectors with
power iteration:

```text
start with a vector v
repeat power_steps times:
    u <- normalize(g v)
    v <- normalize(g^T u)
update <- -lr * outer(u, v)
```

## 1. Gradient Filtering Before Optimization

**Code:** `experiments/gradient_filtering/`

**Question:** If the raw gradient is noisy or oscillatory, can a simple signal
filter make Adam or related optimizers behave better?

**Method:** Each training step computes the usual gradient, reshapes or flattens
it, filters it, and then gives the filtered gradient to an optimizer. The
filter is intended to suppress selected frequency components before the
optimizer updates the parameters.

The implemented filtered Adam variants are:

| optimizer | algorithm |
| --- | --- |
| `Adam` | Standard Adam baseline. |
| `Momentum` | Gradient descent with a momentum buffer. |
| `RMSProp` | Gradient descent scaled by a running average of squared gradients. |
| `FourierAdam` | Transform the gradient with a Fourier transform, keep or weight frequency components, transform back, then apply Adam-style normalization. |
| `DCTAdam` | Same idea, using a discrete cosine transform instead of a Fourier transform. |
| `HadamardAdam` | Same idea, using a Hadamard basis. |

The basic filtered-step algorithm is:

```text
for each training batch:
    compute loss
    compute gradient g
    z <- transform(g)                  # Fourier, DCT, or Hadamard
    z_filtered <- apply_filter(z)      # keep or rescale selected coefficients
    g_filtered <- inverse_transform(z_filtered)
    update Adam's first/second moments using g_filtered
    update parameters
```

The fixed filter settings in the recovered source are:

| optimizer | history/window size | retained coefficients | discarded coefficients |
| --- | ---: | ---: | ---: |
| `FourierAdam` | 32 gradients per parameter tensor | 9 of 17 real-FFT bins | highest 8 nonnegative-frequency bins |
| `DCTAdam` | 32 gradients per parameter tensor | 16 of 32 DCT coefficients | highest 16 DCT coefficients |
| `HadamardAdam` | 32 gradients per parameter tensor | 16 of 32 sequency-sorted Hadamard coefficients | highest 16 Hadamard coefficients |

Each parameter tensor has its own rolling 32-step gradient history. On the first
optimizer step, the whole history is filled with the first gradient so the
filter has a full window immediately.

**Benchmark harness:** `benchmarker.py` runs Optuna learning-rate and optimizer
hyperparameter searches. The recovered configuration used up to 300 Optuna
trials for each `(problem, model, optimizer)` combination and wrote
`results/benchmark_trace.json` and `results/benchmark_results.json`.

The Optuna search spaces were:

| optimizer family | searched values |
| --- | --- |
| Adam and filtered Adam | `lr` log-uniform `1e-6..1e-1`; stored `beta1_raw`, `beta2_raw` log-uniform `1e-6..0.5`; actual betas are `1 - raw` |
| Momentum | `lr` log-uniform `1e-6..1e-1`; stored `beta_raw` log-uniform `1e-6..0.5`; actual momentum is `1 - beta_raw` |
| RMSProp | `lr` log-uniform `1e-6..1e-1`, `alpha` uniform `0.8..0.99`, `momentum` uniform `0..0.9` |

The original `/work/optim/results/benchmark_results.json` stores Optuna's raw
trial parameters. For Adam-like optimizers and Momentum, convert stored beta
values with `actual = 1 - stored`. The trace file stores the already converted
hyperparameters.

**Problems and models:**

| problem family | dataset/task | model variants recovered |
| --- | --- | --- |
| simple regression | Synthetic linear regression | linear, overfit, dropout, batch-norm style variants |
| ill-conditioned regression | Synthetic regression with badly scaled directions | same model family |
| XOR | Small nonlinear classification | small MLPs |
| image classification | MNIST and CIFAR-10 | convolutional and MLP variants |
| text | Shakespeare character/language-model toy task | small language-model style problem |

**Benchmark task sizes recovered from source and artifacts:**

| task | training batch | evaluation batch or set | step budget used by `ModelBenchmark` |
| --- | ---: | --- | ---: |
| simple and ill-conditioned regression | 32 synthetic samples | 1024 synthetic samples | 128 yielded batches |
| XOR | 64 synthetic samples | 1024 synthetic samples | 1000 yielded batches |
| MNIST | 64 images | full test set, batch 1000 | 100 yielded batches |
| CIFAR-10 | 64 images | full test set, batch 1000 | 5 yielded batches |
| Shakespeare language model | 32 sequences, sequence length 32 | one sequence from final 1000 characters | 1000 yielded batches |

The original benchmark artifacts contain 372 completed task summaries and
111,600 trace rows, consistent with 300 trials per task. The coverage is wider
than a simple linear-regression-only run: it includes regression dimensions
2, 16, and 1024, XOR dimensions 2 and 8, MNIST model variants, CIFAR-10
ResNet variants, and RNN/Transformer language-model variants.

One reproducibility caveat matters: the `ModelTarget` branch in the benchmark
harness is commented out. Those entries appear to test initialized models
without running the intended target-loss loop. Treat the `ModelBenchmark`
entries as the reliable benchmark family unless the target entries are rerun.

**Oscillation demo:** `oscillate.py` is a separate toy optimizer demo. It stores
a short history of recent gradients, finds the two strongest directions in
that history with an SVD-like calculation, projects the history into those two
directions, and applies a non-uniform FFT. `visualize_oscillate.py` runs this
on simple 2D landscapes: a bowl, a saddle, noisy versions of both, and a
negative Gaussian. The generated artifacts are interactive 3D trajectories.
The recovered visualizer uses 50 steps, learning rate 0.1, history size 10,
start position `[1.5, 1.5]`, and noise standard deviation 0.5 for noisy cases.
The optional RMSProp-style normalization inside `Oscillate` uses `alpha=0.99`
and `eps=1e-8`.

**Learned metafilter branch:** `metafilters/` trains a small differentiable
filter instead of using a fixed Fourier/DCT/Hadamard rule. The recovered
filter has history size 64, random-projection subspace size 10, GRU hidden
size 32, and crop ratio 0.8, so it feeds the top 8 singular directions to the
GRU. The recovered meta-training settings were MNIST by default, optional
CIFAR-10, unroll length 20, 50 meta-epochs, batch size 256, AdamW
meta-optimizer at `5e-4`, AdamW weight decay `1e-4`, inner and meta gradient
clipping at 1.0, and up to 10 saved filter checkpoints. A recovered log showed
SVD nonconvergence caused by nonfinite gradient-history values, so this branch
is experimental and should be rerun with extra numerical checks before trusting
results.

## 2. Oja Gradient PCA Metaoptimizer

**Code:** `experiments/oja_metaoptimizer/`

**Question:** Can a learned optimizer improve training by looking at a compact
summary of recent gradient directions instead of seeing the whole gradient
history?

**Background without jargon:** PCA finds the main directions along which a
collection of vectors varies. Oja's rule is an online way to approximate PCA:
it updates the estimated directions one gradient at a time instead of storing
all past gradients.

**Inner model being optimized:** A CIFAR classifier named `SimpleCNN`. The
exact architecture is:

```text
Conv2d(3, 32, kernel=3, padding=1)
BatchNorm2d(32)
ReLU
MaxPool2d(2)
Conv2d(32, 64, kernel=3, padding=1)
BatchNorm2d(64)
ReLU
MaxPool2d(2)
Conv2d(64, 128, kernel=3, padding=1)
BatchNorm2d(128)
ReLU
MaxPool2d(2)
Flatten
Linear(2048, 256)
ReLU
Linear(256, num_classes)
```

Its parameters are split into 11 groups: 3 convolution groups, 2 linear groups,
and 6 BatchNorm groups because BatchNorm weights and biases are handled as
separate groups. Linear groups are vectorized per output row, with bias
appended when present. Convolution groups are vectorized per output channel,
with bias appended when present. Normalization groups are one vector per
BatchNorm weight or bias tensor.

**State stored for each parameter group:**

| state | purpose |
| --- | --- |
| running mean gradient | Long-term average direction. |
| momentum buffer | Recent smoothed gradient. |
| `k=4` Oja directions | Four online PCA directions for centered gradients. |
| 64-step gradient history | Recent coefficients of gradients in the summary directions. |
| 64-step update history | Recent coefficients that the learned optimizer chose. |

Running mean and momentum start at zero. The four Oja basis vectors start as
random orthonormal columns from a QR decomposition. The two 64-step histories
start as zero-filled circular buffers.

**Oja update used to track gradient directions:** The implementation updates a
matrix `V` of four basis vectors from a batch of centered gradient vectors
`G`. With Oja learning rate `eta = 0.01`:

```text
P <- G V
outer <- G^T P / number_of_vectors
small_cov <- P^T P / number_of_vectors
V <- V + eta * (outer - V small_cov)
```

The basis is re-orthogonalized with QR every 50 steps. The running mean update
is `mean <- 0.99 * mean + 0.01 * G`; the momentum update is
`momentum <- 0.9 * momentum + G`.

**Features given to the learned optimizer:** For each parameter vector inside a
group:

```text
mean_coeff <- dot(gradient, running_mean_direction)
pca_coeffs <- [dot(centered_gradient, oja_direction_i) for i in 1..4]
previous_step_coeffs <- same five coefficients for the last chosen update
feature at one time step <- 10 numbers
input sequence <- last 64 time steps of those 10-number features
```

The current step-history slot is masked to zero before calling the transformer,
so the sequence model cannot directly read the update it is about to predict.

**Learned optimizer architecture:** There is one small sequence model for each
group type (`conv`, `norm`, `linear`). Each model reads the 64-step feature
sequence and predicts five coefficients: one coefficient for the mean-gradient
direction and four for the Oja directions. The recovered architecture used
input dimension 10, output dimension 5, hidden size 64, four attention heads,
two transformer layers, feed-forward width `4 * hidden`, GELU activations,
LayerNorm, causal attention, a GRU-style gating component, and a zero-initialized
output projection. The final parameter update is:

```text
baseline_update <- momentum-style update
learned_delta <- sum(predicted_coeff_i * direction_i)
raw_update <- baseline_update + learned_delta
clip raw_update norm to at most 0.1 per vector
apply raw_update to parameters
```

The first 100 inner steps use a warmup update `0.01 * momentum`, clipped to norm
at most 1.0. After warmup, the transformer output coefficients are clamped to
`[-3, 3]`; the reconstructed per-vector update is clipped to norm at most 0.1.
Exploration noise starts at 0.1 and is scaled by the mean absolute coefficient
size for each vector.

**Meta-training setup:** The learned optimizer was trained on CIFAR-10 by
unrolling training of `SimpleCNN`.

| setting | value |
| --- | --- |
| episodes | 500 |
| inner optimization steps per episode | 500 |
| batch size | 128 |
| learned-optimizer training optimizer | Adam |
| learned-optimizer learning rate | `3e-4` |
| schedule | cosine meta-scheduler with `T_max = num_episodes` |
| warmup | 100 steps of SGD/momentum before learned updates |
| truncated backpropagation | every 20 inner steps |
| exploration noise | starts at `0.1` |
| meta gradient clipping | max norm 1.0 |
| checkpointing | every 100 episodes plus final |
| meta-loss | same-batch post-update loss weighted by `t / N`; finite losses only |

The CIFAR-10 training loader uses random crop with padding 4, random horizontal
flip, `ToTensor`, and normalization mean `(0.4914, 0.4822, 0.4465)`, standard
deviation `(0.247, 0.243, 0.261)`. The evaluation transform omits augmentation.
CIFAR-100 uses normalization mean `(0.5071, 0.4867, 0.4408)`, standard
deviation `(0.267, 0.256, 0.276)`, and a default 0.1 validation split with
split seed 42.

**Evaluation setup:** CIFAR-10 evaluation used batch size 128, 4000 optimizer
steps, and evaluation every 390 steps. The tuned Adam/AdamW/Muon baselines used
5 Optuna trials by default, 20 epochs per trial, and cosine schedules stepped
at epoch boundaries. CIFAR-100 evaluation used batch size 128, final evaluation
on the full train split for 100 epochs by default, and tuning with 10 Optuna
trials of 50 epochs on a 0.1 validation split.

**Recovered results:** Meta-loss decreased by about 18% over 500 episodes with
no NaN episodes. On CIFAR-10 evaluation over 4000 optimizer steps, the learned
optimizer reached about 60.4% test accuracy. Tuned Adam/AdamW reached about
80%, and Muon reached about 85%. On CIFAR-100, the learned optimizer peaked
near 11.7%, later diverged to NaN, and ended near chance accuracy. The likely
failure mode is that the optimizer was trained for shorter CIFAR-10 horizons
and did not transfer robustly to CIFAR-100.

**Related research-cycle material:** `experiments/oja_research_cycles/`
contains reports and source probes for follow-up ideas: Oja degeneracy checks,
covariance-regime taxonomy, Adam momentum compression, layerwise memory-budget
curricula, memory-efficient state comparisons, gradient agreement filtering,
adaptive memory momentum, and optimizer scouting notes. These are research
notes and probes, not one uniform benchmark.

## 3. Synthetic Random-Label Memorization

**Code:** `experiments/steepest_random_data/scripts/run_synthetic_steepest_norms.py`
and `experiments/steepest_random_data/steepest_norms/`

**Question:** If the labels are random and there is no real pattern to learn,
which optimizer update rule lets a neural network memorize the dataset fastest?

**Dataset:** A fixed binary classification dataset with 1024 examples. Each
input is a 16-dimensional vector sampled from a standard normal distribution,
and each label is an independent fair coin flip. Because the labels are random,
generalization is not the goal; the experiment measures training memorization.

**Primary model:** A fully connected MLP:

```text
input dimension 16
Linear(16, 64)
ReLU
Linear(64, 64)
ReLU
Linear(64, 1)
BCEWithLogitsLoss
```

Most runs use full-batch training.

**Optimizer comparison:** `l2`, `sign`, `nuclear`, `spectral`, `adam`, `sgd`,
and `muon`, as described in the common optimizer section. The custom steepest
optimizers use raw-gradient momentum 0.9. Plain `sgd` is forced to momentum 0.
`muon` uses PyTorch Muon for matrix parameters and AdamW for non-matrix
parameters. The nuclear optimizer uses 20 Newton-Schulz iterations by default;
the spectral optimizer uses 8 power-iteration steps.

**Hyperparameter protocol:**

| stage | recovered setting |
| --- | --- |
| tuning | 80 Optuna trials per optimizer in the recovered main run |
| tuning objective | first step reaching 80% training accuracy, with loss as supporting metric |
| default tuning budget | 1200 full-batch steps |
| Optuna startup trials | 20 |
| Optuna seed | `20260518` |
| tuning seed base | `1000000` |
| validation | top 8 candidates checked on 3 fresh validation seeds, seed base `2000000` |
| final evaluation | 30 paired runs per optimizer |
| final budget | 300 full-batch steps |
| logging | update-rank metrics every 10 steps |
| checkpoints | first crossing of 25%, 50%, 80%, 90%, 95% training accuracy, plus final |

Each full-batch step sees all 1024 synthetic examples once. The learning-rate
schedule is cosine decay from the selected initial learning rate to zero over
the step budget.

The selected learning rates in the recovered main ReLU run were:

| optimizer | selected initial LR |
| --- | ---: |
| `l2` | 0.472623 |
| `sign` | 0.00975507 |
| `nuclear` | 0.178849 |
| `spectral` | 0.17009 |
| `adam` | 0.0190014 |
| `sgd` | 2.02535 |
| `muon` | 0.125477 |

**Main recovered result:** On the ReLU MLP, nuclear, Muon, Adam, L2, and sign
all reached 100% training accuracy in all 30 runs. Nuclear was fastest, with
mean step to 100% accuracy near 29. Muon followed near 37, Adam near 60, L2
near 80, and sign near 85. Spectral and SGD did not reach 100% within 300
steps.

**Variant: linear network.** Same `16 -> 64 -> 64 -> 1` dimensions, but ReLU
activations were removed. No optimizer memorized the random labels; final
accuracy stayed near `0.547-0.548` and loss near `0.689`.

**Variant: only the middle ReLU weight matrix trainable.** The model kept ReLU
activations, but only `net.2.weight`, the middle `64 x 64` matrix, was trained.
The input layer, output layer, and all biases stayed fixed at initialization.
Nuclear reached 100% in 28 of 30 runs. Muon approached 100% but did not fully
cross it within 300 steps. Other optimizers were slower or weaker.

**Variant: LeakyReLU plus MSE, only the middle weight matrix trainable.** Labels
were encoded as `-1` or `+1`, the loss was MSE, activations were PyTorch's
default `LeakyReLU` with negative slope 0.01, and only the middle `64 x 64`
matrix was trained. Nuclear and Muon both reached 100% in all 30 runs. Nuclear
crossed 100% in about 57 steps on average; Muon in about 101.

**Variant: deeper LeakyReLU MSE network with hidden matrices trainable.** The
network was:

```text
16 -> 64 -> 64 -> 64 -> 64 -> 64 -> 1
```

Only the four hidden `64 x 64` matrices were trainable; the input layer, output
layer, and all biases were fixed. Nuclear, Muon, Adam, and L2 reached 100% in
all 30 runs. Sign reached 100% in 25 of 30 runs. SGD and spectral did not fully
memorize within the 300-step budget.

**Generated artifacts:** Each full run writes tuning tables, per-run summaries,
loss curves, update-rank curves, checkpoint files, plots, and a final Markdown
report under the selected artifact directory.

## 4. MNIST And Shuffled-Label MNIST Optimizer Experiments

**Code:** `experiments/steepest_random_data/scripts/run_steepest_norms.py` and
`experiments/steepest_random_data/steepest_norms/`

These experiments were copied into the consolidated repo. They were easy to
miss because the source lives in the same `steepest_random_data` package as the
synthetic random-label work. The entry point is `scripts/run_steepest_norms.py`
and the CLI implementation is `steepest_norms/cli.py`.

**Question:** Do optimizers that work well on synthetic random labels also
memorize shuffled MNIST labels, and how do they compare on normal MNIST?

**Dataset:**

| condition | definition |
| --- | --- |
| normal MNIST | Standard MNIST training images and labels loaded from `/data/vision/mnist` as a Hugging Face `DatasetDict`. |
| shuffled-label MNIST | The same training images, but labels are permuted once with a fixed label-seed. Images are unchanged. Test accuracy is not the target metric. |

The shuffled-label condition tests memorization because the images no longer
contain information about their assigned labels.

Preprocessing converts grayscale images to `uint8`, scales pixels to `[0, 1]`,
and flattens each image to 784 features. The shuffled-label condition uses
`label_seed=12345`. The training DataLoader shuffles with generator seed
`data_seed + run_seed`, where `data_seed=54321`; it uses `drop_last=True` and
`num_workers=0`.

**Model architecture:**

```text
input image: 28 x 28 grayscale
flatten to 784
Linear(784, 512)
LeakyReLU
Linear(512, 512)
LeakyReLU
Linear(512, 10)
loss: cross-entropy
```

**Training loop:**

```text
for step in 1..budget:
    sample a minibatch
    compute cross-entropy loss
    backpropagate
    apply selected optimizer update
    advance cosine learning-rate schedule to zero
```

Recovered default batch size is 512. There is no dropout, no batch norm, no
weight decay, and no warmup. The decision metric is training loss, not test
accuracy.

**Budgets and tuning:**

| stage | normal MNIST | shuffled-label MNIST |
| --- | ---: | ---: |
| Optuna tuning budget | 160 steps | 10,000 steps |
| final evaluation budget | 260 steps | 10,000 steps |
| final seeds | 10 per optimizer-condition | 10 per optimizer-condition |
| primary metric | `late_avg_loss = mean(losses[100:])` | same |

The shuffled-label budget is much larger because memorizing all MNIST labels
after permutation takes far more updates than fitting ordinary MNIST.

Recovered no-momentum tuning choices:

| condition | optimizer | selected initial LR | tuning trials | tuning steps |
| --- | --- | ---: | ---: | ---: |
| normal | `l2` | 0.19902 | 100 | 160 |
| normal | `nuclear` | 0.189144 | 100 | 160 |
| normal | `sign` | 0.00475499 | 100 | 160 |
| normal | `spectral` | 0.7085 | 30 | 160 |
| shuffled | `l2` | 0.826555 | 30 | 10,000 |
| shuffled | `nuclear` | 0.0813802 | 30 | 10,000 |
| shuffled | `sign` | 0.00184629 | 30 | 10,000 |

Recovered fixed-momentum tuning choices:

| condition | optimizer | selected initial LR | tuning trials | tuning steps |
| --- | --- | ---: | ---: | ---: |
| normal | `adam` | 0.00864515 | 100 | 160 |
| normal | `l2` | 0.198846 | 100 | 160 |
| normal | `muon` | 0.0773738 | 100 | 160 |
| normal | `nuclear` | 0.0641879 | 100 | 160 |
| normal | `sign` | 0.0028432 | 100 | 160 |
| shuffled | `adam` | 0.00132235 | 30 | 10,000 |
| shuffled | `l2` | 0.105057 | 30 | 10,000 |
| shuffled | `muon` | 0.0175323 | 30 | 10,000 |
| shuffled | `nuclear` | 0.0159636 | 30 | 10,000 |
| shuffled | `sign` | 0.000507687 | 30 | 10,000 |

**No-momentum optimizer run:** The recovered no-momentum-style artifact
compared L2, sign, nuclear, and spectral on normal MNIST; L2, sign, and nuclear
on shuffled-label MNIST; and SGD as an additional baseline in the no-momentum
portfolio. Learning rates were tuned independently for each optimizer and
condition.

Recovered final results from `/work/bits/artifacts/steepest_norms/final_report.md`:

| condition | optimizer | steps | mean late training loss | final-window loss | runs |
| --- | --- | ---: | ---: | ---: | ---: |
| normal | nuclear | 260 | 0.0491 | 0.0261 | 10 |
| normal | sign | 260 | 0.1571 | 0.0895 | 10 |
| normal | l2 | 260 | 0.3349 | 0.3055 | 10 |
| normal | spectral | 260 | 0.8989 | 0.6725 | 10 |
| shuffled | nuclear | 10,000 | 0.2029 | 0.0004 | 10 |
| shuffled | sign | 10,000 | 1.1025 | 0.3506 | 10 |
| shuffled | l2 | 10,000 | 1.2376 | 0.4351 | 10 |

**Fixed-momentum run:** A second recovered run added fixed momentum `0.9` to the
custom optimizers and included Adam and PyTorch Muon baselines. With momentum,
each custom optimizer first builds the momentum buffer and then computes the
norm-specific update direction from that buffer.

Recovered final results from
`/work/bits/artifacts/steepest_norms_momentum/final_report.md`:

| condition | optimizer | steps | mean late training loss | final-window loss | runs |
| --- | --- | ---: | ---: | ---: | ---: |
| normal | nuclear | 260 | 0.0402 | 0.0061 | 10 |
| normal | muon | 260 | 0.0404 | 0.0065 | 10 |
| normal | adam | 260 | 0.0717 | 0.0429 | 10 |
| normal | sign | 260 | 0.0768 | 0.0374 | 10 |
| normal | l2 | 260 | 0.1448 | 0.1088 | 10 |
| shuffled | nuclear | 10,000 | 0.1897 | 0.0000 | 10 |
| shuffled | muon | 10,000 | 0.2408 | 0.0000 | 10 |
| shuffled | sign | 10,000 | 0.7930 | 0.1071 | 10 |
| shuffled | adam | 10,000 | 0.8928 | 0.2093 | 10 |
| shuffled | l2 | 10,000 | 1.6097 | 1.0785 | 10 |

**What the MNIST results mean:** On normal MNIST, nuclear and Muon-style matrix
updates reached the lowest training losses among the compared optimizers. On
shuffled-label MNIST, nuclear and Muon-style optimizers memorized the random
label assignment much better than sign, Adam, L2, or SGD under the recovered
settings. This is a training memorization result, not a claim about test
generalization.

**Negative and partial findings:**

- Spectral rank-1 updates were weak on normal MNIST and were not carried
  through every shuffled-label comparison.
- Momentum helped L2, sign, and nuclear on normal MNIST and helped sign and
  nuclear on shuffled labels, but hurt L2 on shuffled labels in the combined
  comparison.
- Normal MNIST and shuffled-label MNIST use different step budgets, so compare
  optimizers within a condition rather than comparing raw losses across the two
  conditions.

**Artifacts generated by these runs:** `experiment_summaries.csv`,
`loss_curves.csv`, `tuning_results.csv`, `optuna_trials.csv`, Optuna sqlite
databases, JSONL run logs, statistical test CSV/JSON files, and Plotly HTML
plots. A combined momentum comparison script is included at
`experiments/steepest_random_data/scripts/write_momentum_comparison.py`.

## 5. Tabular Matrix-Norm Optimizer Benchmark

**Code:** `experiments/steepest_tabular_norms/`

**Question:** Across many small tabular datasets, which matrix update rule works
best for MLP weights?

**Benchmark scope:** The recovered report covers 49 complete PMLB datasets from
a curated classification/regression list. It compared 7 update rules with 3
seeds each, for an intended total of 1029 training runs. Dataset sizes ranged
from roughly 500 to 48,842 samples, with 4 to 216 features. The source comment
says 55 datasets, the literal default list contains 60 names, and the recovered
complete-result report covers 49 datasets; use the recovered report as the
evidence for reported conclusions.

**Preprocessing:** The code infers classification when the target has at most
20 unique values; otherwise it treats the task as regression. Features are
one-hot encoded when categorical columns are present, then standardized from the
training split. The train/test split uses `test_size=0.2` and split seed 42.
Classification labels are mapped from the training labels; any unseen test
label is mapped to class 0. Regression targets are standardized for training
and de-standardized for reported test MSE.

**Model architecture:** A universal MLP for every dataset:

```text
input dimension = dataset feature count
Linear(input, 256)
LayerNorm
ReLU
Linear(256, 256)
LayerNorm
ReLU
Linear(256, 256)
LayerNorm
ReLU
Linear(256, output)
```

Biases are represented as `(N x 1)` matrices so that the same matrix-norm
update machinery can handle them. LayerNorm modules are present in the model,
but their trainable scale/bias parameters are not passed to the custom
optimizer; only linear weights and explicit bias matrices are optimized.

**Training:** 100 epochs, Nesterov momentum with beta `0.9`, gradient evaluated
at the lookahead parameters, per-parameter Frobenius gradient clipping at 1.0,
and exponential learning-rate decay from `1e-2` to `1e-6`. The nominal training
batch size is 256, but the effective batch is `min(256, max(256, n_train //
100))`, which simplifies to 256 for small/medium datasets and can increase only
when that expression is changed in future code; the test loader uses batch 512.

**Compared update rules:**

| condition | plain description |
| --- | --- |
| sign / L-infinity | coordinatewise sign updates |
| row L2-infinity | normalize rows as the constrained object |
| Frobenius | ordinary matrix L2 normalization |
| Schatten-4/3 | matrix singular-value geometry between Frobenius and nuclear |
| Muon / spectral-dual | polar-factor matrix update |
| nuclear / rank-1 | top singular-vector update |
| coordinate descent L1 | update sparse coordinates |

**Evaluation:** Classification datasets use final test accuracy. Regression
datasets use de-standardized test MSE. To aggregate across datasets with very
different scales, each dataset is z-scored across optimizer conditions before
computing broad summaries.

**Recovered conclusions:** No optimizer dominated overall. The recovered
Friedman test had p-value about `0.159` and Kendall W about `0.032`, indicating
weak evidence for a consistent global ranking. Coordinate descent and Muon led
by mean z-score, but no pairwise Wilcoxon comparison survived Bonferroni
correction. Classification tended to favor row-norm and Muon; regression tended
to favor sign, coordinate descent, and nuclear.

One recovered raw JSONL artifact has a duplicate completed row for
`hypothyroid/schatten43/seed=0` with different metrics. The published report
still summarizes 49 complete datasets and 1029 intended runs; reruns should
deduplicate or overwrite that key explicitly.

## 6. Qwen Sonnet Memorization And Preservation

**Code:** `experiments/qwen_sonnets/`

**Question:** During small-language-model fine-tuning, which optimizer best
memorizes Shakespeare sonnets while preserving behavior on unrelated prompts?

**Model resolution:** Scripts requested `Qwen/Qwen3.5-0.8B`. The inspected
full Qwen sonnet runs resolved that exact model with no fallback. Fallback
candidates in the code are `Qwen/Qwen3-0.6B`, `Qwen/Qwen2.5-0.5B`, and
`Qwen/Qwen2.5-0.5B-Instruct`.

**Memorization dataset:** Project Gutenberg file 1041 is parsed into the 154
Shakespeare sonnets. Each example asks the assistant to recite one sonnet.
Later runs rotate among 10 natural-language prompt templates during training
and evaluate on a canonical prompt.

**Preservation data:** The native mixed supervised-fine-tuning branch mixes 154
sonnet examples per epoch with 154 unrelated instruction-following examples
from `databricks/databricks-dolly-15k`, or fallback preservation
prompt/response pairs when Dolly is unavailable. The recovered full native
mixed run used a Dolly pool of 2500 examples, filtered to at most 1600
characters; fallback was not used. Preservation prompts are formatted as:

```text
User: {prompt}
Assistant:
```

**Training configuration recovered from scripts and `/hdd` artifacts:**

| setting | value |
| --- | --- |
| epochs | 50 |
| max sequence length | 1024 |
| precision | bf16 on CUDA, otherwise fp32 |
| weight decay | 0 |
| schedule | linear warmup followed by cosine decay |
| warmup | ratio about 0.1, minimum 20 steps |
| minimum LR ratio | 0.1 |
| evaluation subset | 24 sonnets |
| checkpoint epochs | 10, 20, 30, 40, 50 in full lower-LR runs |

Initial runs used batch size 1 with gradient accumulation 4. Later lower-LR
rotating-prompt runs used batch size 8, gradient accumulation 4, and effective
batch size 32. The native mixed SFT run used selected batch size 4, gradient
accumulation 8, and effective batch size 32. Optimizer-memorization uses eager
attention; native mixed SFT uses `attn_implementation="sdpa"`.

**Compared optimizers:** Adam, nuclear product steepest step, sign steepest
step, SGD, and Muon. Adam uses betas `(0.9, 0.999)` and weight decay 0. The
custom nuclear/sign optimizers use momentum 0; nuclear uses 20 Newton-Schulz
iterations. SGD uses momentum 0 and weight decay 0. Muon uses momentum 0.9 with
Nesterov, PyTorch Muon for 2D tensors, and AdamW for non-2D tensors.

Recovered optimizer-memorization peak learning rates:

| run family | adam | nuclear | sign | sgd | muon |
| --- | ---: | ---: | ---: | ---: | ---: |
| initial run | 0.00189144 | 0.00189144 | 0.00189144 | 0.00867097 | 0.000773738 |
| rotating prompts, LR scale 1/15 | 0.000126096 | 0.000126096 | 0.000126096 | 0.0005780647 | 0.0000515825 |
| rotating prompts, LR scale 1/4 | 0.00047286 | 0.00047286 | 0.00047286 | 0.0021677425 | 0.0001934345 |

Recovered native mixed SFT peak learning rates:

| optimizer | peak LR |
| --- | ---: |
| Adam | 0.00002 |
| nuclear product steepest step | 0.001 |
| sign steepest step | 0.00001 |
| SGD | 0.00058 |
| Muon | 0.00005 |

The scheduler computes warmup steps as
`max(1, min_warmup_steps, round(total_steps * warmup_ratio))`, then applies
cosine decay to `min_lr_ratio` of the peak LR. Optimizer-memorization uses
warmup ratio 0.1, minimum 20 warmup steps, and minimum LR ratio 0.1. Native
mixed SFT uses warmup ratio 0.06.

**Measurements:**

| metric | what it measures |
| --- | --- |
| sonnet token log probability / perplexity | how likely the fine-tuned model makes the target sonnet text |
| exact generation match | whether generated text exactly matches the sonnet |
| prefix match length | how many initial tokens match before first divergence |
| normalized edit distance | text-level closeness of generation to the target |
| preservation log probability | likelihood of unrelated preservation responses |
| preservation delta from base model | how much unrelated behavior changed |
| token overlap | rough content similarity on preservation prompts |
| train loss, grad norm, update norm | training dynamics |
| parameter drift and effective LR | how far the model moved and at what effective step size |
| instability count | nonfinite or unstable events |

Exact metric definitions recovered from code:

```text
sonnet_mean_token_logprob = mean log probability of target completion tokens
perplexity = exp(-sonnet_mean_token_logprob)
exact match = generated completion string equals target after normalization
prefix match = number of matching initial characters or tokens before divergence
normalized edit distance = Levenshtein distance divided by target length
preservation delta = preservation logprob after fine-tuning minus base-model logprob
token overlap = overlap between generated and reference preservation tokens
parameter drift = sampled parameter-distance diagnostic from the initial model
```

**Recovered artifact map:** `/hdd/bits/qwen_sonnet_*` contained prepared
datasets, model-resolution JSON, token estimates, batch calibration, base-model
generations, aggregate `metrics.csv`, `pareto_frontier.csv`, prompt-variant
metadata, and preservation provenance. Full checkpoints and generated logs were
not copied into the repository.

**Interpretation of recovered results:** The Qwen artifacts support comparing
optimizer tradeoffs between sonnet memorization and preservation probes under
the specific prompts, learning rates, and batch sizes above. They should not be
read as a broad language-model benchmark, because the model is small, the task
is narrow, and preservation is measured with a limited prompt set.

## Known Gaps To Fill Manually

These details were not recoverable from the copied source, inspected logs, or
available artifacts. They should be filled in manually if exact reproduction is
required.

**Gradient filtering:**

- RNG seeds were not set for Python, Torch, CUDA, Optuna samplers, DataLoader
  shuffles, synthetic coefficients, model initialization, dropout, or random
  train/test batches.
- Original hardware and exact CUDA/PyTorch runtime were not pinned. The
  original `/work/optim` config forced CUDA; the consolidated repo falls back
  to CPU when CUDA is unavailable.
- Dataset download versions/checksums are not recorded for MNIST, CIFAR-10, or
  the Shakespeare source.
- Optuna sampler/pruner seeds and failed-trial details are not recorded beyond
  the JSON trace.
- Learned-metafilter logs show SVD nonconvergence, but the exact command,
  dataset choice, seed, and checkpoint-to-log mapping are not recorded.

**Oja metaoptimizer:**

- No explicit RNG seed is set for meta-training/evaluation; DataLoader
  shuffling, augmentation, random QR basis initialization, Optuna sampling, and
  CUDA kernels are not exactly replayable. `cudnn.benchmark=True` is enabled.
- The exact shell commands for the reported meta-training and CIFAR evaluations
  are not preserved. Defaults imply likely commands, but flags and working
  directory cannot be proven.
- Optuna study databases or full trial lists for the reported CIFAR baselines
  are not present in the consolidated repo.
- Package versions, CUDA/cuDNN versions, PyTorch build, torchvision version,
  driver, and exact hardware are not fully recorded.
- Reported result artifacts and checkpoints remain in `/work/oja-meta`; they
  were intentionally not copied into `/work/finale`.
- CIFAR dataset checksums/archive versions are not documented.
- The exact parameter count for `SimpleCNN` is not written in the source docs.

**Synthetic and MNIST steepest-descent experiments:**

- Exact MNIST tuning invocations are not fully reconstructable. Some recovered
  no-momentum best learning rates exceed the current CLI default upper bound,
  so either per-optimizer bounds were passed or the source differed when the
  original run was launched.
- Deterministic CUDA settings were not enabled by default. Seeds are set in
  parts of the steepest code, but backend nondeterminism may remain.

**Tabular matrix-norm benchmark:**

- The exact list of skipped or failed PMLB datasets is not recorded in
  `EXPERIMENTS.md`; the recovered conclusions are based on the 49 complete
  datasets present in `/work/norms/results`.
- PMLB dataset versions/checksums are not pinned.
- Tabular training only calls `torch.manual_seed(seed)`; full deterministic
  backend settings are not enforced.

**Qwen sonnet experiments:**

- Exact Hugging Face model and tokenizer revisions are not recorded, only model
  IDs.
- Full environment details are missing for completed `/hdd` runs: Python,
  PyTorch, CUDA, driver, exact GPU model, package lockfile, and source commit.
  Some checkpoint configs expose a Transformers version, but that is not a
  complete environment record.
- Exact shell command and environment for each completed `/hdd` run are mostly
  absent. One report mentions `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`,
  but this is not complete provenance for all runs.
- Dolly dataset revision and streaming/order provenance are not pinned.
- Random determinism is partial: seeds are present, but deterministic CUDA/cuDNN
  settings are not enforced, and TF32 is enabled in the optimizer-memorization
  script.
- Some full checkpoints and generated logs were not copied into `/work/finale`;
  exact auditing still depends on `/hdd/bits/qwen_sonnet_*` remaining available.
