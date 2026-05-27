from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats


ROOT = Path("artifacts")
NO_MOMENTUM = ROOT / "steepest_norms_no_momentum"
MOMENTUM = ROOT / "steepest_norms_momentum"
OUT = ROOT / "steepest_norms_momentum_comparison"


def load_table(dirname: Path, name: str, variant: str) -> pd.DataFrame:
    df = pd.read_csv(dirname / name)
    df.insert(0, "variant", variant)
    return df


def group_summary(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(["variant", "condition", "optimizer"], as_index=False)
        .agg(
            steps=("steps", "first"),
            late_mean=("late_avg_loss", "mean"),
            late_std=("late_avg_loss", "std"),
            final_mean=("final_loss", "mean"),
            n=("run_id", "nunique"),
        )
        .sort_values(["condition", "variant", "late_mean"])
    )


def welch_variant_tests(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for condition in sorted(df["condition"].unique()):
        for optimizer in sorted(df["optimizer"].unique()):
            a = df[(df["condition"] == condition) & (df["optimizer"] == optimizer) & (df["variant"] == "momentum")]
            b = df[(df["condition"] == condition) & (df["optimizer"] == optimizer) & (df["variant"] == "no_momentum")]
            if len(a) < 2 or len(b) < 2:
                continue
            xa = a["late_avg_loss"].to_numpy(float)
            xb = b["late_avg_loss"].to_numpy(float)
            t = stats.ttest_ind(xa, xb, equal_var=False)
            rows.append(
                {
                    "condition": condition,
                    "optimizer": optimizer,
                    "mean_momentum": xa.mean(),
                    "mean_no_momentum": xb.mean(),
                    "diff_momentum_minus_no_momentum": xa.mean() - xb.mean(),
                    "t_statistic": t.statistic,
                    "p_value": t.pvalue,
                    "n_momentum": len(xa),
                    "n_no_momentum": len(xb),
                }
            )
    return pd.DataFrame(rows)


def hedges_g(x, y) -> float:
    nx, ny = len(x), len(y)
    sx, sy = x.std(ddof=1), y.std(ddof=1)
    pooled = ((nx - 1) * sx**2 + (ny - 1) * sy**2) / (nx + ny - 2)
    if pooled <= 0:
        return 0.0
    correction = 1.0 - 3.0 / (4.0 * (nx + ny) - 9.0)
    return float(correction * ((x.mean() - y.mean()) / (pooled**0.5)))


def portfolio_pairwise_tests(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    work = df.copy()
    work["series"] = work["variant"] + " / " + work["optimizer"]
    for condition in sorted(work["condition"].unique()):
        part = work[work["condition"] == condition]
        series = sorted(part["series"].unique())
        for i, a in enumerate(series):
            for b in series[i + 1 :]:
                xa = part[part["series"] == a]["late_avg_loss"].to_numpy(float)
                xb = part[part["series"] == b]["late_avg_loss"].to_numpy(float)
                if len(xa) < 2 or len(xb) < 2:
                    continue
                va, vb = xa.var(ddof=1), xb.var(ddof=1)
                se = (va / len(xa) + vb / len(xb)) ** 0.5
                if se == 0:
                    dfree = float("inf")
                    ci_low = ci_high = float(xa.mean() - xb.mean())
                else:
                    dfree = (va / len(xa) + vb / len(xb)) ** 2 / (
                        (va / len(xa)) ** 2 / (len(xa) - 1) + (vb / len(xb)) ** 2 / (len(xb) - 1)
                    )
                    ci_low, ci_high = stats.t.interval(0.95, dfree, loc=xa.mean() - xb.mean(), scale=se)
                test = stats.ttest_ind(xa, xb, equal_var=False)
                rows.append(
                    {
                        "condition": condition,
                        "series_a": a,
                        "series_b": b,
                        "mean_a": xa.mean(),
                        "std_a": xa.std(ddof=1),
                        "n_a": len(xa),
                        "mean_b": xb.mean(),
                        "std_b": xb.std(ddof=1),
                        "n_b": len(xb),
                        "mean_diff_a_minus_b": xa.mean() - xb.mean(),
                        "t_statistic": test.statistic,
                        "degrees_of_freedom": dfree,
                        "p_value": test.pvalue,
                        "ci95_low": ci_low,
                        "ci95_high": ci_high,
                        "hedges_g": hedges_g(xa, xb),
                    }
                )
    return pd.DataFrame(rows)


def load_curves(dirname: Path, variant: str) -> pd.DataFrame:
    df = pd.read_csv(dirname / "loss_curves.csv")
    df.insert(0, "variant", variant)
    df["series"] = df["variant"] + " / " + df["optimizer"]
    return df


def write_mean_curve_plots() -> None:
    portfolio = {
        ("no_momentum", "l2"),
        ("no_momentum", "sign"),
        ("no_momentum", "nuclear"),
        ("no_momentum", "sgd"),
        ("momentum", "l2"),
        ("momentum", "sign"),
        ("momentum", "nuclear"),
        ("momentum", "muon"),
        ("momentum", "adam"),
    }
    curves = pd.concat(
        [
            load_curves(NO_MOMENTUM, "no_momentum"),
            load_curves(MOMENTUM, "momentum"),
        ],
        ignore_index=True,
    )
    mask = curves[["variant", "optimizer"]].apply(tuple, axis=1).isin(portfolio)
    curves = curves[mask].copy()
    if curves.empty:
        return
    grouped = (
        curves.groupby(["condition", "variant", "optimizer", "series", "step"], as_index=False)
        .agg(mean_loss=("loss", "mean"), std_loss=("loss", "std"), n=("run_id", "nunique"))
        .sort_values(["condition", "variant", "optimizer", "step"])
    )
    grouped.to_csv(OUT / "mean_loss_curves_portfolio.csv", index=False)
    for condition in sorted(grouped["condition"].unique()):
        part = grouped[grouped["condition"] == condition]
        fig = go.Figure()
        for series, series_df in part.groupby("series", sort=True):
            fig.add_trace(
                go.Scatter(
                    x=series_df["step"],
                    y=series_df["mean_loss"],
                    mode="lines",
                    name=series,
                    hovertemplate="step=%{x}<br>mean loss=%{y:.4f}<extra>%{fullData.name}</extra>",
                )
            )
        fig.update_layout(
            title=f"{condition.title()} MNIST Mean Training Loss By Optimizer",
            xaxis_title="Step",
            yaxis_title="Mean training loss",
            template="plotly_white",
        )
        fig.write_html(OUT / "plots" / f"{condition}_mean_loss_portfolio.html")


def markdown_table(df: pd.DataFrame, cols: list[str]) -> str:
    if df.empty:
        return "_No rows._"
    rows = df[cols].copy()

    def fmt(value) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, float):
            return f"{value:.6g}"
        return str(value)

    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    body = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in rows.to_numpy()]
    return "\n".join([header, sep, *body])


def write_report(summary: pd.DataFrame, tuning: pd.DataFrame, variant_tests: pd.DataFrame, pairwise_tests: pd.DataFrame) -> Path:
    tuning_view = tuning[["variant", "condition", "optimizer", "best_lr", "best_value", "n_trials", "steps"]].sort_values(
        ["condition", "variant", "optimizer"]
    )
    result_cols = ["variant", "condition", "optimizer", "steps", "late_mean", "late_std", "final_mean", "n"]
    test_cols = [
        "condition",
        "optimizer",
        "mean_momentum",
        "mean_no_momentum",
        "diff_momentum_minus_no_momentum",
        "t_statistic",
        "p_value",
    ]
    pairwise_view = pairwise_tests.sort_values(["condition", "p_value"]).head(20)
    pairwise_cols = ["condition", "series_a", "series_b", "mean_diff_a_minus_b", "t_statistic", "p_value", "hedges_g"]
    report = f"""# Optimizer Portfolio Comparison

## Summary
This report compares the original no-momentum steepest-step optimizers against reruns with fixed momentum `0.9`. It also includes plain SGD as a no-momentum baseline, Adam as an adaptive baseline, and Muon with `0.9` momentum. Lower `late_avg_loss` is better.

Muon uses PyTorch's built-in `torch.optim.Muon` for 2D matrix parameters with fixed `0.9` momentum and `weight_decay=0.0`. Because PyTorch Muon only supports 2D tensors, non-matrix parameters are optimized with AdamW using the same scheduled learning rate and `weight_decay=0.0`.

## Tuning
Normal MNIST used 160-step Optuna objectives. Shuffled-label MNIST used 10,000-step Optuna objectives.

{markdown_table(tuning_view, ["variant", "condition", "optimizer", "best_lr", "best_value", "n_trials", "steps"])}

## Results
Per-run seed is the statistical unit. The final evaluation used 10 seeds for each listed optimizer-condition-variant.

{markdown_table(summary, result_cols)}

## Momentum Vs No Momentum
Welch tests compare `late_avg_loss` for the same optimizer and condition across variants. Negative differences mean momentum reduced loss.

{markdown_table(variant_tests, test_cols)}

## Portfolio Pairwise Tests
The full pairwise Welch table is saved as `portfolio_pairwise_late_avg_loss_tests.csv`. The table below shows the 20 smallest p-values.

{markdown_table(pairwise_view, pairwise_cols)}

## Interpretation
- Normal MNIST: compare `late_mean` across the full portfolio. Momentum rows show the effect of adding fixed momentum where both variants exist; SGD, Adam, and Muon provide additional baselines.
- Shuffled-label MNIST: the 10,000-step tuned objective is used for optimizers expected to need more time to memorize random labels.
- Muon is PyTorch's built-in implementation for matrix tensors, with AdamW handling biases because `torch.optim.Muon` rejects non-2D parameters.
- Spectral is present only in the no-momentum normal-MNIST artifact because its shuffled run was stopped after early evidence showed non-convergence.

## Artifacts
- Combined summaries: `combined_experiment_summaries.csv`
- Combined tuning: `combined_tuning_results.csv`
- Variant comparison tests: `momentum_vs_no_momentum_tests.csv`
- Portfolio pairwise tests: `portfolio_pairwise_late_avg_loss_tests.csv`
- Plot: `plots/late_avg_loss_by_variant.html`
- Portfolio mean curves: `plots/normal_mean_loss_portfolio.html`, `plots/shuffled_mean_loss_portfolio.html`
"""
    path = OUT / "momentum_comparison_report.md"
    path.write_text(report)
    return path


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "plots").mkdir(parents=True, exist_ok=True)
    runs = pd.concat(
        [
            load_table(NO_MOMENTUM, "experiment_summaries.csv", "no_momentum"),
            load_table(MOMENTUM, "experiment_summaries.csv", "momentum"),
        ],
        ignore_index=True,
    )
    tuning = pd.concat(
        [
            load_table(NO_MOMENTUM, "tuning_results.csv", "no_momentum"),
            load_table(MOMENTUM, "tuning_results.csv", "momentum"),
        ],
        ignore_index=True,
    )
    runs.to_csv(OUT / "combined_experiment_summaries.csv", index=False)
    tuning.to_csv(OUT / "combined_tuning_results.csv", index=False)
    summary = group_summary(runs)
    summary.to_csv(OUT / "combined_group_summary.csv", index=False)
    tests = welch_variant_tests(runs)
    tests.to_csv(OUT / "momentum_vs_no_momentum_tests.csv", index=False)
    pairwise_tests = portfolio_pairwise_tests(runs)
    pairwise_tests.to_csv(OUT / "portfolio_pairwise_late_avg_loss_tests.csv", index=False)
    fig = px.bar(
        summary,
        x="optimizer",
        y="late_mean",
        color="variant",
        facet_col="condition",
        barmode="group",
        error_y="late_std",
        title="Late Average Loss By Optimizer And Momentum Variant",
    )
    fig.write_html(OUT / "plots" / "late_avg_loss_by_variant.html")
    write_mean_curve_plots()
    report = write_report(summary, tuning, tests, pairwise_tests)
    print(report)


if __name__ == "__main__":
    main()
