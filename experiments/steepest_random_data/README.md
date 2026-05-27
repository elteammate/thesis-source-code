# Workspace Experiment Index

This workspace contains optimizer memorization experiments centered on
steepest-step updates under different parameter-space norms. The main code is
in `steepest_norms/` and `scripts/`; experiment outputs are under `artifacts/`
and `experiments/`.

## Current Main Result: Synthetic Steepest Norms

The most recent experiment is a small synthetic random-label memorization
benchmark:

- Dataset: fixed synthetic binary dataset with 1024 points, `x ~ N(0, I_16)`,
  and coinflip labels.
- Model: `16 -> 64 -> 64 -> 1` MLP with ReLU activations and
  `BCEWithLogitsLoss`.
- Optimizers: `l2`, `sign`, `nuclear`, `spectral`, `adam`, `sgd`, and `muon`,
  using the optimizer implementations from `steepest_norms.optimizers`.
- Tuning: 80 Optuna trials per optimizer, then validation of the top candidates
  on fresh seeds. Tuning/validation/final evaluation seeds are disjoint.
- Final evaluation: 30 paired seeds per optimizer, seeds `1000..1029` for every
  optimizer, 300 full-batch steps.
- Update metrics: aggregate stable rank and participation ratio of weight
  updates every 10 steps, plus step 1 and final step.
- Checkpoints: saved at first crossing of 25%, 50%, 80%, 90%, 95% training
  accuracy, plus a final checkpoint for every run.

Start here:

- Report: `artifacts/synthetic_steepest_norms/final_report.md`
- Speed table: `artifacts/synthetic_steepest_norms/speed_comparison.csv`
- Per-run summaries: `artifacts/synthetic_steepest_norms/experiment_summaries.csv`
- Loss curves: `artifacts/synthetic_steepest_norms/loss_curves.csv`
- Update-rank curves: `artifacts/synthetic_steepest_norms/update_rank_curves.csv`
- Tuning results: `artifacts/synthetic_steepest_norms/best_lrs.csv`,
  `artifacts/synthetic_steepest_norms/tuning_results.csv`,
  `artifacts/synthetic_steepest_norms/tuning_validation_results.csv`
- Plots: `artifacts/synthetic_steepest_norms/plots/`
- Checkpoints: `artifacts/synthetic_steepest_norms/runs/checkpoints/`

Current 300-step result:

| optimizer | 100% runs | mean step to 100% | mean final accuracy |
| --- | ---: | ---: | ---: |
| nuclear | 30/30 | 29.1 | 1.000 |
| muon | 30/30 | 36.7 | 1.000 |
| adam | 30/30 | 59.6 | 1.000 |
| l2 | 30/30 | 80.1 | 1.000 |
| sign | 30/30 | 85.3 | 1.000 |
| spectral | 0/30 | n/a | 0.988 |
| sgd | 0/30 | n/a | 0.938 |

Checkpoint coverage from the final run:

| checkpoint | count |
| --- | ---: |
| 25% | 210/210 |
| 50% | 210/210 |
| 80% | 210/210 |
| 90% | 210/210 |
| 95% | 182/210 |
| final | 210/210 |

## Linearized Synthetic Steepest Norms Copy

A copy of the synthetic experiment was run with the same `16 -> 64 -> 64 -> 1`
parameterization, but with the ReLU activations removed. This makes the network
a deep linear factorization trained with the same BCE loss, fixed synthetic
dataset, tuning protocol, paired final seeds, and update-rank logging.

- Report: `artifacts/synthetic_steepest_norms_linear/final_report.md`
- Speed table: `artifacts/synthetic_steepest_norms_linear/speed_comparison.csv`
- Per-run summaries: `artifacts/synthetic_steepest_norms_linear/experiment_summaries.csv`
- Loss curves: `artifacts/synthetic_steepest_norms_linear/loss_curves.csv`
- Update-rank curves: `artifacts/synthetic_steepest_norms_linear/update_rank_curves.csv`
- Plots: `artifacts/synthetic_steepest_norms_linear/plots/`

Linearized 300-step result:

| optimizer | 100% runs | mean final accuracy | mean final loss |
| --- | ---: | ---: | ---: |
| nuclear | 0/30 | 0.548 | 0.6893 |
| adam | 0/30 | 0.547 | 0.6893 |
| l2 | 0/30 | 0.547 | 0.6893 |
| muon | 0/30 | 0.547 | 0.6893 |
| sgd | 0/30 | 0.547 | 0.6893 |
| sign | 0/30 | 0.547 | 0.6893 |
| spectral | 0/30 | 0.547 | 0.6893 |

Rerun commands:

```bash
# Tune learning rates only.
python scripts/run_synthetic_steepest_norms.py \
  --artifact-dir artifacts/synthetic_steepest_norms tune

# Run final evaluation only, using existing best_lrs.csv.
python scripts/run_synthetic_steepest_norms.py \
  --artifact-dir artifacts/synthetic_steepest_norms \
  --steps 300 --runs 30 --rank-every 10 --clean-eval experiment

# Regenerate plots and report from existing CSVs.
python scripts/run_synthetic_steepest_norms.py \
  --artifact-dir artifacts/synthetic_steepest_norms analyze

# Run the linearized copy.
python scripts/run_synthetic_steepest_norms.py \
  --artifact-dir artifacts/synthetic_steepest_norms_linear \
  --activation linear --steps 300 --runs 30 --rank-every 10 --clean all
```

## ReLU Synthetic Steepest Norms With Only The Middle Weight Trainable

A second copy keeps the ReLU `16 -> 64 -> 64 -> 1` architecture but freezes
every parameter except the middle `64x64` matrix, `net.2.weight`. The input
layer, output layer, and all biases are frozen at initialization. Learning
rates were retuned from scratch under this constraint, with the same fixed
dataset, Optuna protocol, 30 paired final seeds, 300 full-batch steps, and
update-rank logging. Rank metrics are computed only on the trainable middle
matrix.

- Report: `artifacts/synthetic_steepest_norms_middle_weight_only/final_report.md`
- Speed table: `artifacts/synthetic_steepest_norms_middle_weight_only/speed_comparison.csv`
- Per-run summaries: `artifacts/synthetic_steepest_norms_middle_weight_only/experiment_summaries.csv`
- Loss curves: `artifacts/synthetic_steepest_norms_middle_weight_only/loss_curves.csv`
- Update-rank curves: `artifacts/synthetic_steepest_norms_middle_weight_only/update_rank_curves.csv`
- Plots: `artifacts/synthetic_steepest_norms_middle_weight_only/plots/`

Frozen-middle 300-step result:

| optimizer | 100% runs | mean final accuracy | mean final loss |
| --- | ---: | ---: | ---: |
| nuclear | 28/30 | 1.000 | 0.0534 |
| muon | 0/30 | 0.989 | 0.1743 |
| l2 | 0/30 | 0.911 | 0.3224 |
| adam | 0/30 | 0.842 | 0.4437 |
| sign | 0/30 | 0.841 | 0.4470 |
| spectral | 0/30 | 0.696 | 0.5851 |
| sgd | 0/30 | 0.652 | 0.6491 |

Rerun command:

```bash
python scripts/run_synthetic_steepest_norms.py \
  --artifact-dir artifacts/synthetic_steepest_norms_middle_weight_only \
  --activation relu --trainable-params middle-weight-only \
  --steps 300 --runs 30 --rank-every 10 --clean all
```

## LeakyReLU MSE Synthetic Steepest Norms With Only The Middle Weight Trainable

This copy uses the same frozen-middle setup, but replaces ReLU with LeakyReLU
and trains raw scalar outputs with `MSELoss` against coinflip labels encoded as
`-1/+1`. Only `net.2.weight`, the middle `64x64` matrix, is trainable. Learning
rates were retuned from scratch, and the final middle-weight singular values
were computed from all 210 final checkpoints.

- Report: `artifacts/synthetic_steepest_norms_leaky_mse_middle_weight_only/final_report.md`
- Speed table: `artifacts/synthetic_steepest_norms_leaky_mse_middle_weight_only/speed_comparison.csv`
- Singular-value summary: `artifacts/synthetic_steepest_norms_leaky_mse_middle_weight_only/final_middle_weight_singular_values_summary.md`
- Per-run singular values: `artifacts/synthetic_steepest_norms_leaky_mse_middle_weight_only/final_middle_weight_singular_values_wide.csv`
- Mean spectrum: `artifacts/synthetic_steepest_norms_leaky_mse_middle_weight_only/final_middle_weight_mean_spectrum_by_optimizer.csv`

LeakyReLU MSE frozen-middle 300-step result:

| optimizer | 100% runs | mean step to 100% | mean final accuracy | mean final loss |
| --- | ---: | ---: | ---: | ---: |
| nuclear | 30/30 | 57.4 | 1.000 | 0.000031 |
| muon | 30/30 | 101.1 | 1.000 | 0.00234 |
| l2 | 0/30 | n/a | 0.958 | 0.263 |
| sign | 0/30 | n/a | 0.928 | 0.361 |
| adam | 0/30 | n/a | 0.856 | 0.538 |
| sgd | 0/30 | n/a | 0.738 | 0.790 |
| spectral | 0/30 | n/a | 0.706 | 0.793 |

Rerun command:

```bash
python scripts/run_synthetic_steepest_norms.py \
  --artifact-dir artifacts/synthetic_steepest_norms_leaky_mse_middle_weight_only \
  --activation leaky_relu --loss mse --trainable-params middle-weight-only \
  --steps 300 --runs 30 --rank-every 10 --clean all
```

## Deep LeakyReLU MSE Synthetic Steepest Norms With Hidden 64x64 Weights Trainable

This deeper copy uses architecture `16 -> 64 -> 64 -> 64 -> 64 -> 64 -> 1`,
LeakyReLU activations, and `MSELoss` against coinflip labels encoded as
`-1/+1`. The input, output, and all bias parameters are frozen; only the four
hidden `64x64` weights (`net.2.weight`, `net.4.weight`, `net.6.weight`, and
`net.8.weight`) are trainable. Learning rates were retuned from scratch.

- Report: `artifacts/synthetic_steepest_norms_deep_leaky_mse_hidden_64x64_weights_only/final_report.md`
- Speed table: `artifacts/synthetic_steepest_norms_deep_leaky_mse_hidden_64x64_weights_only/speed_comparison.csv`
- Singular-value summary: `artifacts/synthetic_steepest_norms_deep_leaky_mse_hidden_64x64_weights_only/final_hidden_64x64_singular_values_summary.md`
- Per-matrix singular values: `artifacts/synthetic_steepest_norms_deep_leaky_mse_hidden_64x64_weights_only/final_hidden_64x64_singular_values_wide.csv`
- Per-layer singular-value summary: `artifacts/synthetic_steepest_norms_deep_leaky_mse_hidden_64x64_weights_only/final_hidden_64x64_singular_values_by_layer.csv`
- Mean spectrum: `artifacts/synthetic_steepest_norms_deep_leaky_mse_hidden_64x64_weights_only/final_hidden_64x64_mean_spectrum_by_optimizer.csv`

Deep LeakyReLU MSE hidden-64x64 300-step result:

| optimizer | 100% runs | mean step to 100% | mean final accuracy | mean final loss |
| --- | ---: | ---: | ---: | ---: |
| nuclear | 30/30 | 35.7 | 1.000 | 0.000000472 |
| muon | 30/30 | 43.9 | 1.000 | 0.00000000496 |
| adam | 30/30 | 82.7 | 1.000 | 0.000152 |
| sign | 25/30 | 86.4 | 1.000 | 0.000722 |
| l2 | 30/30 | 113.3 | 1.000 | 0.000122 |
| sgd | 0/30 | n/a | 0.871 | 0.453 |
| spectral | 0/30 | n/a | 0.919 | 0.324 |

Compared with the shallow LeakyReLU MSE frozen-middle run, SGD improved from
mean final accuracy `0.738` to `0.871`, but still did not reach 100% training
accuracy in any of the 30 final runs within 300 steps.

Rerun command:

```bash
python scripts/run_synthetic_steepest_norms.py \
  --artifact-dir artifacts/synthetic_steepest_norms_deep_leaky_mse_hidden_64x64_weights_only \
  --activation leaky_relu --loss mse \
  --trainable-params hidden-64x64-weights-only --hidden-layers 5 \
  --steps 300 --runs 30 --rank-every 10 --clean all
```

The script requires an explicit subcommand (`tune`, `experiment`, `analyze`, or
`all`) to avoid accidentally launching a full run.

## MNIST Steepest-Norm Experiments

The original MNIST experiments compare steepest-step optimizers on normal MNIST
and shuffled-label MNIST. They use a `784 -> 512 -> 512 -> 10` MLP with
cross-entropy, cosine decay, tuned learning rates, and per-seed loss curves.

Main code:

- Entry point: `scripts/run_steepest_norms.py`
- CLI: `steepest_norms/cli.py`
- Training loop: `steepest_norms/train.py`
- Optimizers: `steepest_norms/optimizers.py`
- MNIST data loading: `steepest_norms/data.py`
- Model: `steepest_norms/model.py`
- Analysis/report helpers: `steepest_norms/analysis.py`, `steepest_norms/report.py`

Important artifact directories:

| directory | contents |
| --- | --- |
| `artifacts/steepest_norms/` | Original no-momentum style report and artifacts. |
| `artifacts/steepest_norms_no_momentum/` | No-momentum portfolio including SGD and spectral artifacts. |
| `artifacts/steepest_norms_momentum/` | Momentum `0.9` rerun including Adam and Muon baselines. |
| `artifacts/steepest_norms_momentum_comparison/` | Combined momentum vs no-momentum analysis. |

Start with these reports:

- `artifacts/steepest_norms/final_report.md`
- `artifacts/steepest_norms_no_momentum/final_report.md`
- `artifacts/steepest_norms_momentum/final_report.md`
- `artifacts/steepest_norms_momentum_comparison/momentum_comparison_report.md`

Common files inside each MNIST artifact directory:

- `experiment_summaries.csv`: one row per run.
- `loss_curves.csv`: raw training loss curves.
- `tuning_results.csv`: selected learning rates.
- `optuna_trials.csv` and `optuna/*.db`: tuning details.
- `statistical_tests.csv` / `statistical_tests.json`: Welch tests.
- `plots/`: interactive HTML plots.
- `runs/*.jsonl`, `smoke/*.jsonl`, `tuning_runs/*.jsonl`: JSONL monitor logs.

High-level findings from the existing reports:

- Normal MNIST: nuclear/Muon-like matrix updates are among the strongest
  steepest-norm variants by late average training loss.
- Shuffled-label MNIST: nuclear and Muon-style optimizers memorize much better
  than sign or L2 in the long 10,000-step setting.
- Momentum `0.9` improves several optimizers on normal MNIST and improves sign
  and nuclear on shuffled labels, but hurts L2 on shuffled labels in the
  combined comparison.
- Spectral updates were weak in the available MNIST artifacts and were not
  carried through every shuffled-label comparison.

## Qwen Sonnet Optimizer Memorization

The `experiments/qwen_sonnet_optimizer_memorization/` tree contains a separate
language-model memorization experiment comparing optimizer behavior on sonnet
memorization versus preservation probes.

Start here:

- Main script: `experiments/qwen_sonnet_optimizer_memorization/run_experiment.py`
- Main summary: `experiments/qwen_sonnet_optimizer_memorization/aggregate/summary.md`
- Metrics: `experiments/qwen_sonnet_optimizer_memorization/aggregate/metrics.csv`
- Pareto frontier: `experiments/qwen_sonnet_optimizer_memorization/aggregate/pareto_frontier.csv`
- Plots: `experiments/qwen_sonnet_optimizer_memorization/aggregate/*.png`
- Raw data: `experiments/qwen_sonnet_optimizer_memorization/raw/gutenberg_1041.txt`
- Cleaned sonnets: `experiments/qwen_sonnet_optimizer_memorization/sonnets_clean.jsonl`
- Config and provenance: `config.json`, `dataset_provenance.json`,
  `model_resolution.json`, `token_estimates.json`

Existing variants:

- `experiments/qwen_sonnet_optimizer_memorization/`: main run comparing
  `nuclear_product_steepest_step`, `adam`, and `sign_steepest_step`.
- `experiments/qwen_sonnet_optimizer_memorization/smoke_scheduler_adam/`:
  Adam scheduler smoke run.
- `experiments/qwen_sonnet_optimizer_memorization/smoke_scheduler_adam_minwarmup/`:
  Adam scheduler smoke run with shorter/minimal warmup.

The main aggregate summary reports that `nuclear_product_steepest_step` achieved
substantially better sonnet log-probability and preservation log-probability
than the Adam and sign runs in that fixed-LR setting. Interpret those results
as narrow optimizer-dependent tradeoffs on fixed probes, not as a broad language
modeling benchmark.

## Dataset Notes

Local dataset documentation is in `DATASETS.md`. The MNIST experiments use
`/data/vision/mnist`, loaded via Hugging Face `load_from_disk`.

The synthetic experiment does not use `/data`; it generates a fixed random
dataset from `data_seed=20260518`.

## Scratch And Smoke Artifacts

The following directories are intermediate smoke or interrupted development
runs. They are useful for debugging script evolution but should not be treated
as final evidence:

- `artifacts/synthetic_steepest_norms_smoke/`
- `artifacts/synthetic_steepest_norms_optuna_smoke/`
- `artifacts/synthetic_steepest_norms_metrics_smoke/`

## Practical Notes

- There is no git repository initialized at `/workspace`; treat artifact paths
  as the durable record.
- Final experiment conclusions should cite report paths and CSVs, not console
  output.
- For paired optimizer trajectory comparisons in the synthetic experiment, join
  curves or checkpoints by `seed`, since each optimizer used the same seed range
  `1000..1029`.
- For large checkpoint work, check disk usage first:

```bash
du -sh artifacts/synthetic_steepest_norms
```
