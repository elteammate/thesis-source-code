# Running The Experiments

Run commands from the repository root unless a command explicitly changes into
an experiment directory.

Install the relevant optional dependency group first, for example
`uv sync --extra steepest` or `uv sync --extra qwen`. Use
`uv sync --all-extras` for a complete environment.

## Steepest Random-Data Memorization

Smoke:

```bash
uv run python experiments/steepest_random_data/scripts/run_synthetic_steepest_norms.py \
  --device cpu --artifact-dir artifacts/smoke/synthetic \
  --optimizers l2 sign --runs 1 --steps 2 --trials 1 --tune-steps 2 \
  --validate-seeds 1 --validate-top-k 1 all
```

Full ReLU random-label run:

```bash
uv run python experiments/steepest_random_data/scripts/run_synthetic_steepest_norms.py \
  --artifact-dir artifacts/synthetic_steepest_norms \
  --steps 300 --runs 30 --rank-every 10 --clean all
```

Outputs include `best_lrs.csv`, `tuning_results.csv`,
`experiment_summaries.csv`, `loss_curves.csv`, update-rank curves, checkpoint
subdirectories, HTML plots, and `final_report.md`.

## MNIST And Shuffled-Label MNIST

These experiments live in the same package as the synthetic random-label work,
but use the `run_steepest_norms.py` entry point.

Quick CPU smoke on normal MNIST only:

```bash
uv run python experiments/steepest_random_data/scripts/run_steepest_norms.py smoke \
  --device cpu --artifact-dir artifacts/smoke/mnist_steepest \
  --conditions normal --optimizers l2 sign --steps 2
```

Quick CPU smoke on shuffled-label MNIST only:

```bash
uv run python experiments/steepest_random_data/scripts/run_steepest_norms.py smoke \
  --device cpu --artifact-dir artifacts/smoke/mnist_shuffled \
  --conditions shuffled --optimizers nuclear sign \
  --steps 2 --shuffled-steps 2 --shuffled-threshold 10 \
  --mem-steps 2 --mem-threshold 10
```

Full normal and shuffled-label MNIST run, with the recovered step budgets made
explicit:

```bash
uv run python experiments/steepest_random_data/scripts/run_steepest_norms.py tune \
  --artifact-dir artifacts/steepest_norms \
  --conditions normal --optimizers l2 sign nuclear spectral \
  --steps 160 --trials 100

uv run python experiments/steepest_random_data/scripts/run_steepest_norms.py tune \
  --artifact-dir artifacts/steepest_norms --append \
  --conditions shuffled --optimizers l2 sign nuclear \
  --steps 10000 --trials 30

uv run python experiments/steepest_random_data/scripts/run_steepest_norms.py experiment \
  --artifact-dir artifacts/steepest_norms \
  --conditions normal shuffled --optimizers l2 sign nuclear \
  --normal-steps 260 --shuffled-steps 10000 --seeds 10

uv run python experiments/steepest_random_data/scripts/run_steepest_norms.py experiment \
  --artifact-dir artifacts/steepest_norms --append \
  --conditions normal --optimizers spectral \
  --normal-steps 260 --seeds 10

uv run python experiments/steepest_random_data/scripts/run_steepest_norms.py analyze \
  --artifact-dir artifacts/steepest_norms
```

The recovered fixed-momentum portfolio additionally includes Adam and Muon and
uses different selected learning rates; see `EXPERIMENTS.md` for the recovered
LR table. Outputs include `tuning_results.csv`, `optuna_trials.csv`,
`experiment_summaries.csv`, `loss_curves.csv`, JSONL monitor logs, statistical
test files, Plotly HTML plots, and `final_report.md`.

## Tabular Matrix-Norm Benchmark

Smoke:

```bash
cd experiments/steepest_tabular_norms
uv run python main.py --mode run --datasets wdbc --norms frobenius --no-layer-stats
```

Full benchmark:

```bash
cd experiments/steepest_tabular_norms
uv run python main.py --mode all
```

Outputs are written under `results/`: `raw_results.jsonl`,
`raw_results.parquet`, per-layer statistics JSON files when enabled, and
`report.md`.

## Oja Metaoptimizer

Smoke:

```bash
cd experiments/oja_metaoptimizer
uv run python train_meta.py --device cpu --num-episodes 1 --N 2
```

Full meta-training:

```bash
cd experiments/oja_metaoptimizer
uv run python train_meta.py --num-episodes 500 --N 500 --device cuda
```

Evaluation:

```bash
cd experiments/oja_metaoptimizer
uv run python evaluate_cifar10.py --total-steps 4000 --checkpoint checkpoints/meta_optimizer_final.pt
uv run python evaluate.py --num-epochs 100 --checkpoint checkpoints/meta_optimizer_final.pt
```

Outputs include `logs/meta_training.jsonl`, checkpoints, result JSON files, and
Plotly HTML curves.

## Gradient Filtering And Metafilters

Toy optimizer visualization:

```bash
cd experiments/gradient_filtering
uv run python visualize_oscillate.py
```

Main benchmark:

```bash
cd experiments/gradient_filtering
uv run python benchmarker.py
```

Train a learned filter:

```bash
cd experiments/gradient_filtering
uv run python -m metafilters.experiments.meta_train \
  --dataset mnist --unroll-steps 20 --meta-epochs 50 --device cuda
```

Generated outputs are `results/`, `models/`, plots, and traces.

## Qwen Sonnet Memorization

Prepare-only smoke:

```bash
uv run python experiments/qwen_sonnets/qwen_sonnet_optimizer_memorization/run_experiment.py \
  --prepare-only --output-dir artifacts/smoke/qwen_memorization
```

Full optimizer comparison:

```bash
uv run python experiments/qwen_sonnets/qwen_sonnet_optimizer_memorization/run_experiment.py \
  --output-dir artifacts/qwen_sonnet_optimizer_memorization \
  --optimizers adam nuclear_product_steepest_step sign_steepest_step sgd muon
```

Native mixed SFT variant:

```bash
uv run python experiments/qwen_sonnets/qwen_sonnet_native_mixed_sft/run_experiment.py \
  --output-dir artifacts/qwen_sonnet_native_mixed_sft
```

These runs download Project Gutenberg Sonnet text and Hugging Face models when
not already cached. Outputs include prepared sonnet JSONL, preservation pools,
batch calibration JSON, model resolution JSON, per-optimizer event logs,
aggregate metrics, Pareto frontiers, generated samples, and checkpoints.
