from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats

from .utils import ensure_dir, write_json


def hedges_g(x: np.ndarray, y: np.ndarray) -> float:
    nx, ny = len(x), len(y)
    sx, sy = x.std(ddof=1), y.std(ddof=1)
    pooled = math.sqrt(((nx - 1) * sx**2 + (ny - 1) * sy**2) / (nx + ny - 2))
    if pooled == 0:
        return 0.0
    correction = 1.0 - 3.0 / (4.0 * (nx + ny) - 9.0)
    return float(correction * ((x.mean() - y.mean()) / pooled))


def welch_result(df: pd.DataFrame, condition: str, a: str, b: str, metric: str) -> dict[str, float | str | int]:
    xa = df[(df["condition"] == condition) & (df["optimizer"] == a)][metric].to_numpy(dtype=float)
    xb = df[(df["condition"] == condition) & (df["optimizer"] == b)][metric].to_numpy(dtype=float)
    if len(xa) < 2 or len(xb) < 2:
        raise ValueError(f"need at least 2 runs per group for {condition}: {a} vs {b}")
    test = stats.ttest_ind(xa, xb, equal_var=False)
    va, vb = xa.var(ddof=1), xb.var(ddof=1)
    na, nb = len(xa), len(xb)
    se = math.sqrt(va / na + vb / nb)
    dfree = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    diff = xa.mean() - xb.mean()
    ci = stats.t.interval(0.95, dfree, loc=diff, scale=se)
    return {
        "condition": condition,
        "metric": metric,
        "group_a": a,
        "group_b": b,
        "mean_a": float(xa.mean()),
        "std_a": float(xa.std(ddof=1)),
        "n_a": int(na),
        "mean_b": float(xb.mean()),
        "std_b": float(xb.std(ddof=1)),
        "n_b": int(nb),
        "mean_diff_a_minus_b": float(diff),
        "t_statistic": float(test.statistic),
        "degrees_of_freedom": float(dfree),
        "p_value": float(test.pvalue),
        "ci95_low": float(ci[0]),
        "ci95_high": float(ci[1]),
        "hedges_g": hedges_g(xa, xb),
    }


def analyze_experiment(artifact_dir: str | Path) -> dict[str, str]:
    artifact_dir = Path(artifact_dir)
    plots_dir = ensure_dir(artifact_dir / "plots")
    summaries = pd.read_csv(artifact_dir / "experiment_summaries.csv")
    curves = pd.read_csv(artifact_dir / "loss_curves.csv")
    tests = [
        welch_result(summaries, "normal", "nuclear", "sign", "late_avg_loss"),
        welch_result(summaries, "shuffled", "sign", "nuclear", "late_avg_loss"),
    ]
    if "spectral" in set(summaries["optimizer"]):
        for condition in sorted(summaries["condition"].unique()):
            for baseline in ["l2", "sign", "nuclear"]:
                present = set(summaries[summaries["condition"] == condition]["optimizer"])
                if baseline in present and "spectral" in present:
                    tests.append(welch_result(summaries, condition, "spectral", baseline, "late_avg_loss"))
    stats_df = pd.DataFrame(tests)
    stats_path = artifact_dir / "statistical_tests.csv"
    stats_df.to_csv(stats_path, index=False)
    write_json(artifact_dir / "statistical_tests.json", tests)

    mean_curve = (
        curves.groupby(["condition", "optimizer", "step"], as_index=False)
        .agg(mean_loss=("loss", "mean"), std_loss=("loss", "std"), n=("run_id", "nunique"))
    )
    mean_curve["sem"] = mean_curve["std_loss"] / np.sqrt(mean_curve["n"])
    mean_curve["ci95"] = 1.96 * mean_curve["sem"]
    fig = go.Figure()
    for (condition, opt), part in mean_curve.groupby(["condition", "optimizer"]):
        part = part.sort_values("step")
        name = f"{condition}/{opt}"
        fig.add_trace(go.Scatter(x=part["step"], y=part["mean_loss"], mode="lines", name=name))
        fig.add_trace(
            go.Scatter(
                x=pd.concat([part["step"], part["step"][::-1]]),
                y=pd.concat([part["mean_loss"] + part["ci95"], (part["mean_loss"] - part["ci95"])[::-1]]),
                fill="toself",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
                opacity=0.18,
                name=f"{name} 95% CI",
            )
        )
    fig.update_layout(title="Mean Training Loss Curves With 95% CI", xaxis_title="step", yaxis_title="loss")
    mean_curve_path = plots_dir / "mean_loss_curves.html"
    fig.write_html(mean_curve_path)

    dist = px.violin(
        summaries,
        x="optimizer",
        y="late_avg_loss",
        color="optimizer",
        facet_col="condition",
        box=True,
        points="all",
        title="Late Average Loss Distributions",
    )
    dist_path = plots_dir / "late_avg_loss_distributions.html"
    dist.write_html(dist_path)

    bar = px.bar(
        summaries.groupby(["condition", "optimizer"], as_index=False).agg(
            mean_late=("late_avg_loss", "mean"),
            std_late=("late_avg_loss", "std"),
            n=("run_id", "nunique"),
        ),
        x="condition",
        y="mean_late",
        color="optimizer",
        barmode="group",
        error_y="std_late",
        title="Late Average Loss By Condition",
    )
    bar_path = plots_dir / "late_avg_loss_comparison.html"
    bar.write_html(bar_path)

    side = make_subplots(rows=1, cols=2, subplot_titles=("Normal MNIST", "Shuffled-label MNIST"))
    for col, condition in enumerate(["normal", "shuffled"], start=1):
        for opt, part in mean_curve[mean_curve["condition"] == condition].groupby("optimizer"):
            side.add_trace(go.Scatter(x=part["step"], y=part["mean_loss"], mode="lines", name=f"{condition}/{opt}"), row=1, col=col)
    side.update_layout(title="Normal vs Shuffled Mean Loss Curves", xaxis_title="step", yaxis_title="loss")
    side_path = plots_dir / "normal_vs_shuffled_side_by_side.html"
    side.write_html(side_path)

    debug = px.line(
        curves,
        x="step",
        y="loss",
        color="run_id",
        facet_row="condition",
        facet_col="optimizer",
        title="Per-seed Loss Curves",
    )
    debug_path = plots_dir / "per_seed_debug_loss_curves.html"
    debug.write_html(debug_path)

    return {
        "stats_csv": str(stats_path),
        "mean_loss_curves": str(mean_curve_path),
        "late_avg_loss_distributions": str(dist_path),
        "late_avg_loss_comparison": str(bar_path),
        "side_by_side": str(side_path),
        "per_seed_debug": str(debug_path),
    }
