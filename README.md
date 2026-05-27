# Optimizer Experiment Finale

This repository consolidates the optimizer experiments that were spread across
a bunch or repositiries into one cloneable source tree. The code is grouped by
research direction under `experiments/`, and generated outputs are ignored by
git.

## Layout

- `experiments/gradient_filtering/`: Adam-style optimizers with Fourier, DCT,
  Hadamard, trainable, and NUFFT/PCA-inspired filtering experiments.
- `experiments/oja_metaoptimizer/`: Oja online-PCA gradient features feeding a
  small learned metaoptimizer.
- `experiments/oja_research_cycles/`: source probes and reports from the broader
  Oja/optimizer research cycles.
- `experiments/steepest_random_data/`: random-label memorization experiments
  comparing steepest-descent optimizers under different norm geometries.
- `experiments/steepest_tabular_norms/`: PMLB tabular matrix-norm geometry
  benchmark.
- `experiments/qwen_sonnets/`: Qwen sonnet memorization and behavior
  preservation finetuning experiments.

## Setup

Use `uv` from the repo root. The base environment is intentionally lightweight:

```bash
uv sync
```

Install the dependency group for the experiment family you want to run:

```bash
uv sync --extra steepest
uv sync --extra tabular
uv sync --extra oja
uv sync --extra gradient-filtering
uv sync --extra qwen
```

For everything, combine extras:
`uv sync --extra gradient-filtering --extra oja --extra steepest --extra tabular --extra qwen --extra serve`.

Most experiments can run on CPU for smoke tests. Full Qwen finetuning and the
larger Oja/metaoptimizer runs need a CUDA GPU and may download public datasets
or Hugging Face models.

## Start Here

- Run commands and expected outputs: `RUNNING.md`
- Reconstructed experiment details: `EXPERIMENTS.md`
