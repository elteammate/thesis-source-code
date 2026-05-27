# Qwen Sonnet Optimizer Memorization Experiment

## Summary

This experiment compares optimizer-dependent Pareto trajectories between intentional memorization of Shakespeare's sonnets and consistency with the initial model on fixed unrelated greedy-response probes. The implemented primary run now uses one shared peak LR for all optimizers plus the same conservative scheduler for stability: linear warmup for 10% of optimizer steps, with a minimum of 20 warmup steps, followed by cosine decay to 10% of peak LR.

The schedule is justified by smoke evidence: with no schedule, Adam and SignSteepestStep disrupted preservation probes after only two optimizer steps at the MLP-derived LR, while NuclearProductSteepestStep remained much more stable. The updated schedule keeps the conceptual comparison shared across optimizers while making the run more likely to map useful Pareto-frontier points before instability.

## Literature Context

- Memorization: Carlini et al. showed that large language models can emit verbatim training examples under extraction attacks, motivating explicit measurement of memorization rather than relying only on held-out generalization metrics: https://arxiv.org/abs/2012.07805
- Scalable extraction: Nasr et al. extended extractable-memorization evidence to production and open models, reinforcing that memorized text can be a distinct behavioral artifact from generic model quality: https://arxiv.org/abs/2311.17035
- Catastrophic forgetting: Goodfellow et al. studied forgetting in gradient-trained neural nets, and Kirkpatrick et al. introduced elastic weight consolidation as a way to reduce forgetting in sequential learning. This experiment does not claim full prior-knowledge retention; it measures consistency with fixed initial-model generations only. Sources: https://arxiv.org/abs/1312.6211 and https://arxiv.org/abs/1612.00796
- Optimizers: Adam is the adaptive-moment baseline from Kingma and Ba: https://arxiv.org/abs/1412.6980. Sign-based updates are related to signSGD-style coordinatewise update rules, e.g. Bernstein et al.: https://arxiv.org/abs/1810.05291. NuclearProductSteepestStep is Muon-like in that it uses Newton-Schulz-style matrix orthogonalization; contemporary Muon literature notes both the efficiency promise and step-size sensitivity of orthogonalized momentum optimizers, e.g. NVIDIA NeMo's orthogonalized-optimizer docs and recent stability work: https://docs.nvidia.com/nemo/emerging-optimizers/latest/apidocs/orthogonalized-optimizers.html and https://arxiv.org/abs/2602.13498
- Novelty: this setup is not a new optimizer proof or a standard continual-learning benchmark. Its narrow contribution is a controlled, fixed-corpus, full-fine-tuning comparison of optimizer trajectories on a memorization-vs-initial-consistency Pareto plot using identical prompts, data order, LR policy, and evaluation probes.

## Dataset And Provenance

- Source: Project Gutenberg ebook 1041, `https://www.gutenberg.org/files/1041/1041-0.txt`.
- Cleaning: remove Gutenberg start marker, title/byline, footer material after the last sonnet if present, and parse roman-numeral headings `I` through `CLIV`.
- Preservation: punctuation, capitalization, and line breaks are preserved except for trailing whitespace and blank separator lines.
- Corpus: 154 sonnets. Sonnet 126 has 12 lines in this source; the cleaned line-count range is 12 to 15.
- Split: all sonnets are training data. The fixed memorization-evaluation subset is sampled deterministically from the same training corpus.
- Template:

```text
User: Recite Shakespeare's Sonnet {number}.
Assistant: {sonnet}
```

## Configuration

- Model: `Qwen/Qwen3.5-0.8B`, loaded successfully in the smoke runs via `AutoModelForCausalLM`; no fallback was needed.
- Fallback order if needed: `Qwen/Qwen3-0.6B`, `Qwen/Qwen2.5-0.5B`, `Qwen/Qwen2.5-0.5B-Instruct`.
- Optimizers: Adam with betas `(0.9, 0.999)` and no weight decay; `NuclearProductSteepestStep` with `momentum=0`; `SignSteepestStep` with `momentum=0`.
- LR derivation: chose `no_momentum / normal / nuclear` from `artifacts/steepest_norms_momentum_comparison/momentum_comparison_report.md`, `optimal_mlp_lr = 0.189144`; shared transformer peak LR is `0.189144 / 100 = 0.00189144`.
- Scheduler: `linear_warmup_cosine`, shared across optimizers. Warmup ratio is `0.10`, minimum warmup is `20` optimizer steps, final LR ratio is `0.10`.
- Training: full fine-tuning, 50 epochs, batch size 1, gradient accumulation 4, max sequence length 1024, no weight decay, no gradient clipping by default, deterministic data order, seed `20260505`.
- Precision: BF16 on CUDA, FP32 otherwise.
- Hardware used for smoke validation: NVIDIA GeForce RTX 5060 Ti, 16 GB VRAM.

## Artifacts

- Code: `experiments/qwen_sonnet_optimizer_memorization/run_experiment.py`
- Config: `experiments/qwen_sonnet_optimizer_memorization/config.json`
- Clean corpus: `experiments/qwen_sonnet_optimizer_memorization/sonnets_clean.jsonl`
- Dataset note: `experiments/qwen_sonnet_optimizer_memorization/dataset_provenance.json`
- Preservation prompts: `experiments/qwen_sonnet_optimizer_memorization/preservation_prompts.json`
- Base generations: `base_model_generations.jsonl` under each output directory after a model-backed run.
- Per-run metrics: `runs/<optimizer>/metrics.jsonl`
- Monitor logs: `runs/<optimizer>/monitor.jsonl`
- Aggregate plots and CSVs: `aggregate/`

## Commands

Prepare corpus and config only:

```bash
python experiments/qwen_sonnet_optimizer_memorization/run_experiment.py --prepare-only
```

Run the full 50-epoch benchmark:

```bash
python experiments/qwen_sonnet_optimizer_memorization/run_experiment.py --checkpoint-policy final
```

Run with every-epoch checkpoints if disk allows:

```bash
python experiments/qwen_sonnet_optimizer_memorization/run_experiment.py --checkpoint-policy every_epoch
```

Disable the scheduler for an ablation:

```bash
python experiments/qwen_sonnet_optimizer_memorization/run_experiment.py --scheduler none
```

## Smoke Validation

Validation tier: smoke run, not a full benchmark.

- `python -m py_compile experiments/qwen_sonnet_optimizer_memorization/run_experiment.py` passed.
- `--prepare-only` produced 154 cleaned sonnets and deterministic config/provenance files.
- The exact requested model `Qwen/Qwen3.5-0.8B` loaded successfully.
- The no-scheduler smoke showed instability for Adam and SignSteepestStep after two optimizer steps; NuclearProductSteepestStep remained much closer to the base behavior.
- The scheduled Adam smoke used effective LRs `9.4572e-05` and `0.000189144` for its two steps, reducing parameter drift from about `68.12` in the no-scheduler Adam smoke to about `4.95`. Preservation still degraded in the tiny smoke, so full-run monitoring remains necessary.

## Interpretation Rules

- The preservation metric is consistency with the initial model on fixed unrelated greedy-response probes, not full prior-knowledge preservation.
- The primary comparison is optimizer-dependent trajectory under one shared LR policy, not a universal optimizer ranking.
- Pareto points are `optimizer x epoch`, with x-axis `preservation_mean_token_logprob` and y-axis `sonnet_mean_token_logprob`.
- Instability should be reported as part of the trajectory. If all non-nuclear optimizers still collapse early under the shared schedule, the next justified follow-up is a secondary LR/scheduler sensitivity study, clearly separated from the primary run.
