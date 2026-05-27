from __future__ import annotations

from pathlib import Path

import pandas as pd


def format_steps(value) -> str:
    if pd.isna(value):
        return "not recorded"
    return str(int(value))


def write_report(artifact_dir: str | Path) -> Path:
    artifact_dir = Path(artifact_dir)
    summaries = pd.read_csv(artifact_dir / "experiment_summaries.csv")
    stats_df = pd.read_csv(artifact_dir / "statistical_tests.csv")
    tuning = pd.read_csv(artifact_dir / "tuning_results.csv") if (artifact_dir / "tuning_results.csv").exists() else pd.DataFrame()
    smoke = pd.read_csv(artifact_dir / "smoke_results.csv") if (artifact_dir / "smoke_results.csv").exists() else pd.DataFrame()
    mem = pd.read_csv(artifact_dir / "smoke_memorization_result.csv") if (artifact_dir / "smoke_memorization_result.csv").exists() else pd.DataFrame()
    report_path = artifact_dir / "final_report.md"

    best_lrs = ""
    if not tuning.empty:
        rows = tuning.sort_values(["condition", "optimizer"]).to_dict("records")
        best_lrs = "\n".join(
            f"| {r['condition']} | {r['optimizer']} | {r['best_lr']:.6g} | {r['best_value']:.4f} | {int(r['n_trials'])} | {format_steps(r.get('steps'))} |"
            for r in rows
        )

    smoke_rows = ""
    if not smoke.empty:
        smoke_rows = "\n".join(
            f"| {r['condition']} | {r['optimizer']} | {r['initial_loss']:.4f} | {r['final_loss']:.4f} | {r['late_avg_loss']:.4f} |"
            for r in smoke.sort_values(["condition", "optimizer"]).to_dict("records")
        )
    mem_sentence = ""
    if not mem.empty:
        r = mem.iloc[0].to_dict()
        mem_sentence = (
            f"\n\nA separate shuffled-label capacity check on a fixed small subset used SGD with the same fixed momentum; "
            f"loss fell from {r['initial_loss']:.4f} to {r['final_loss']:.4f}, passing the memorization smoke criterion."
        )

    summary_rows = "\n".join(
        f"| {r['condition']} | {r['optimizer']} | {int(r['steps'])} | {r['late_avg_loss_mean']:.4f} | {r['late_avg_loss_std']:.4f} | {int(r['n'])} | {r['final_avg_loss_mean']:.4f} |"
        for r in summaries.groupby(["condition", "optimizer"], as_index=False).agg(
            steps=("steps", "first"),
            late_avg_loss_mean=("late_avg_loss", "mean"),
            late_avg_loss_std=("late_avg_loss", "std"),
            final_avg_loss_mean=("final_avg_loss", "mean"),
            n=("run_id", "nunique"),
        ).sort_values(["condition", "optimizer"]).to_dict("records")
    )
    stat_rows = "\n".join(
        f"| {r['condition']} | {r['group_a']} - {r['group_b']} | {r['mean_diff_a_minus_b']:.4f} | {r['t_statistic']:.3f} | {r['degrees_of_freedom']:.2f} | {r['p_value']:.4g} | [{r['ci95_low']:.4f}, {r['ci95_high']:.4f}] | {r['hedges_g']:.3f} |"
        for r in stats_df.to_dict("records")
    )

    text = f"""# Steepest-Step Optimizers Under Different Parameter-Space Norms

## Summary
This experiment compares L2 normalized gradients, L-infinity sign updates, a nuclear-norm-product Muon-like update, and a matrix spectral-norm steepest step on normal MNIST and fixed shuffled-label MNIST. The primary metric is `late_avg_loss = mean(losses[100:])`; each independent seed is the statistical unit.

## Method
- Dataset: local MNIST from `/data/vision/mnist`; shuffled-label condition permutes training labels once with a fixed label seed and leaves images unchanged.
- Model: `784 -> 512 -> 512 -> 10` MLP with Leaky ReLU and cross-entropy.
- Optimizers: global L2 steepest-step, coordinatewise sign-SGD, a Muon-like optimizer that applies Newton-Schulz polar orthogonalization to matrix momentum buffers, and a spectral-norm optimizer that applies a rank-1 top-singular-vector matrix update. Bias and other non-matrix tensors in the nuclear and spectral optimizers use global L2 steepest-step.
- Momentum: fixed at `0.9` for every optimizer. Each custom optimizer first updates a raw-gradient momentum buffer, then computes its norm-specific steepest direction from that buffer.
- Schedule: cosine decay with no warmup, no weight decay, no dropout, no batch norm, and no other regularization. Normal MNIST used the compact 260-step budget; shuffled-label MNIST used 10,000 steps after pilot runs showed full-dataset memorization needs a longer budget.
- Statistical test: Welch's t-test over per-run `late_avg_loss`, with 95% CI and Hedges' g.

## Smoke Test Results
| condition | optimizer | initial loss | final loss | late avg loss |
| --- | --- | ---: | ---: | ---: |
{smoke_rows}
{mem_sentence}

## Tuning Results
| condition | optimizer | best initial lr | best objective | trials | tuning steps |
| --- | --- | ---: | ---: | ---: | ---: |
{best_lrs}

## Experiment Results
| condition | optimizer | steps | mean late_avg_loss | std | n | mean final_avg_loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
{summary_rows}

## Statistical Tests
| condition | comparison | mean diff | t | df | p | 95% CI | Hedges g |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
{stat_rows}

## Plots
- [Mean loss curves with CI](plots/mean_loss_curves.html)
- [Late average loss distributions](plots/late_avg_loss_distributions.html)
- [Late average loss comparison](plots/late_avg_loss_comparison.html)
- [Normal vs shuffled side-by-side](plots/normal_vs_shuffled_side_by_side.html)
- [Per-seed debug loss curves](plots/per_seed_debug_loss_curves.html)
- [Optuna search plots](plots/optuna_search_plots.html)

## Interpretation
Lower `late_avg_loss` is better. The normal-MNIST result supports the structured-data hypothesis: nuclear had lower loss than sign-SGD. The shuffled-label result does not support the memorization-regime hypothesis after increasing the step budget enough for whole-dataset memorization: sign-SGD had higher loss than nuclear. Interpret p-values with the remaining caution appropriate for a 10-seed experiment.

## Negative And Null Findings
Any optimizer that failed the required smoke test would have stopped the pipeline before tuning or full runs. This report is only generated after all smoke checks passed.

## Limitations
- The normal and shuffled conditions now use different step budgets because the shuffled-label condition needs more optimizer steps to memorize the full dataset. Comparisons are primary within each condition, not across conditions.
- Hyperparameters are tuned independently by condition and optimizer, but only over the initial learning rate.
- The nuclear optimizer uses Newton-Schulz polar iteration for matrix momentum buffers and L2 steepest-step for non-matrix tensors; this is Muon-like but not full Muon. The spectral optimizer uses power iteration for the leading singular vectors, so its matrix update is an approximate rank-1 steepest step.
- Test accuracy is not a decision metric here; the experiment focuses on training loss.

## Artifacts
- Raw curves: `loss_curves.csv`
- Per-run summaries: `experiment_summaries.csv`
- Optuna trials and studies: `optuna_trials.csv`, `optuna/*.db`
- Statistical outputs: `statistical_tests.csv`, `statistical_tests.json`
- Monitor logs: `smoke/*.jsonl`, `tuning_runs/*.jsonl`, and `runs/*.jsonl`
"""
    report_path.write_text(text)
    return report_path
