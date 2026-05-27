# Qwen Native Mixed SFT Optimizer Comparison

## Completed Run

- Run directory: `/hdd/qwen_sonnet_native_mixed_sft_full_20260519T010607Z`
- Model: `Qwen/Qwen3.5-0.8B`
- Epochs: 50 per optimizer
- Optimizers: Adam, NuclearProductSteepestStep, SignSteepestStep, SGD, Muon
- Batch: 4, gradient accumulation: 8, effective batch: 32
- Max sequence length: 768
- Checkpoints: epochs 10, 20, 30, 40, 50 for every optimizer
- Training mix per epoch: 154 Shakespeare sonnet-task examples and 154 short Dolly instruction examples
- Chat formatting: tokenizer-native Qwen `apply_chat_template`; labels mask all tokens before the assistant generation prefix.

## Data And Prompting Changes

- Sonnet source remains Project Gutenberg ebook 1041.
- Preservation/rehearsal data uses `databricks/databricks-dolly-15k`, filtered to short examples and converted to chat messages.
- Sonnet examples rotate across recitation, begin/end cueing, first/last line questions, next-line questions, identification, and brief commentary prompts.
- Evaluation uses 96 sonnet tasks and 8 fixed base-model preservation probes.

## Final Metrics

| optimizer | sonnet logprob | preservation logprob | exact match | preservation token overlap | drift |
| --- | ---: | ---: | ---: | ---: | ---: |
| nuclear_product_steepest_step | -0.115460 | -1.258805 | 0.625 | 0.114387 | 0.200773 |
| adam | -0.173328 | -1.002383 | 0.000 | 0.145412 | 0.106524 |
| sign_steepest_step | -0.321738 | -0.877017 | 0.000 | 0.140483 | 0.080601 |
| muon | -2.246871 | -0.871359 | 0.000 | 0.144563 | 0.237189 |
| sgd | -3.267325 | -0.694340 | 0.000 | 0.257195 | 0.002114 |

## Main Takeaways

- NuclearProductSteepestStep produced the strongest memorization and was the only optimizer with sampled exact sonnet matches, but it had the worst preservation among successful memorizing runs.
- Adam gave a more moderate memorization/preservation tradeoff than NuclearProductSteepestStep.
- SignSteepestStep learned substantially while preserving better than Adam and NuclearProductSteepestStep.
- SGD was stable but too conservative at this LR; it barely memorized and mostly preserved.
- Muon was stable but underperformed SignSteepestStep on memorization at similar preservation, with high drift.

## Artifacts

- Aggregate summary: `/hdd/qwen_sonnet_native_mixed_sft_full_20260519T010607Z/aggregate/summary.md`
- Metrics CSV: `/hdd/qwen_sonnet_native_mixed_sft_full_20260519T010607Z/aggregate/metrics.csv`
- Pareto CSV: `/hdd/qwen_sonnet_native_mixed_sft_full_20260519T010607Z/aggregate/pareto_frontier.csv`
- Plots: `/hdd/qwen_sonnet_native_mixed_sft_full_20260519T010607Z/aggregate/*.html`
- Per-optimizer monitors: `/hdd/qwen_sonnet_native_mixed_sft_full_20260519T010607Z/runs/*/monitor.jsonl`
