from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


ROOT = Path(__file__).resolve().parents[3]
DRAFT_OUT = ROOT / "finale/drafts/silent_alignment/assets"
PAPER_OUT = ROOT / "finale/paper/assets/c-04-theory"

EPSILON = 0.02
SIGMAS = [0.2, 0.5, 1.0, 2.0]
COLORS = ["#2563eb", "#059669", "#d97706", "#dc2626"]
X_RANGES = {
    ("sgd", 1): 6.0,
    ("sgd", 2): 30.0,
    ("sgd", 4): 8_000.0,
    ("spectral", 2): 1.45,
}


def sgd_trajectory(layer_count: int, sigma: float, time_max: float, points: int = 1200) -> tuple[np.ndarray, np.ndarray]:
    time = np.linspace(0.0, time_max, points)
    target = sigma ** (1.0 / layer_count)

    if layer_count == 1:
        omega = sigma - (sigma - EPSILON) * np.exp(-time)
        return time, omega

    if layer_count == 2:
        ratio = sigma / EPSILON**2 - 1.0
        omega = np.sqrt(sigma / (1.0 + ratio * np.exp(-2.0 * sigma * time)))
        return time, omega

    # For L > 2, use the separable ODE from the proof. The grid is in omega,
    # then inverted onto a fixed time grid so traces do not visually stop early.
    omega_grid = np.linspace(EPSILON, (1.0 - 1e-7) * target, 80_000)
    denom = np.maximum(sigma - omega_grid**layer_count, 1e-14)
    integrand = 1.0 / (np.maximum(omega_grid, 1e-14) ** (layer_count - 1) * denom)
    dt = 0.5 * (integrand[1:] + integrand[:-1]) * np.diff(omega_grid)
    inverse_time = np.concatenate([[0.0], np.cumsum(dt)])
    omega = np.interp(time, inverse_time, omega_grid, left=EPSILON, right=omega_grid[-1])
    return time, omega


def spectral_trajectory(layer_count: int, sigma: float, time_max: float) -> tuple[np.ndarray, np.ndarray]:
    target = sigma ** (1.0 / layer_count)
    hit_time = target - EPSILON
    omega = np.array([EPSILON, target, target])
    time = np.array([0.0, hit_time, time_max])
    return time, omega


def add_panel(
    fig: go.Figure,
    row: int,
    col: int,
    method: str,
    layer_count: int,
    show_legend: bool,
    rows: list[dict[str, float | int | str]],
) -> None:
    time_max = X_RANGES[(method, layer_count)]
    for sigma, color in zip(SIGMAS, COLORS, strict=True):
        if method == "sgd":
            time, omega = sgd_trajectory(layer_count, sigma, time_max)
        else:
            time, omega = spectral_trajectory(layer_count, sigma, time_max)

        name = f"sigma={sigma:g}"
        fig.add_trace(
            go.Scatter(
                x=time,
                y=omega,
                mode="lines",
                name=name,
                legendgroup=name,
                showlegend=show_legend,
                line=dict(color=color, width=2.5),
            ),
            row=row,
            col=col,
        )
        rows.extend(
            {
                "method": method,
                "L": layer_count,
                "sigma": sigma,
                "time": float(t),
                "omega": float(w),
            }
            for t, w in zip(time, omega, strict=True)
        )


def build_plot() -> None:
    rows: list[dict[str, float | int | str]] = []
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=("SGD, L=1", "SGD, L=2", "SGD, L=4", "Spectral GD, L=2"),
        horizontal_spacing=0.12,
        vertical_spacing=0.16,
    )

    panels = [
        (1, 1, "sgd", 1),
        (1, 2, "sgd", 2),
        (2, 1, "sgd", 4),
        (2, 2, "spectral", 2),
    ]
    for index, (row, col, method, layer_count) in enumerate(panels):
        add_panel(fig, row, col, method, layer_count, index == 0, rows)

    fig.update_layout(
        width=920,
        height=660,
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="center", x=0.5),
        margin=dict(l=72, r=28, t=92, b=72),
        font=dict(family="Arial, sans-serif", size=15),
    )
    fig.update_annotations(font=dict(size=18, color="#111827"))
    fig.update_xaxes(title="t", showgrid=True, gridcolor="#e5e7eb", zeroline=False)
    fig.update_yaxes(title="omega_i(t)", showgrid=True, gridcolor="#e5e7eb", zeroline=False)

    # The L=4 panel has a much longer intrinsic time scale; the axis is kept
    # linear to make the delay visible rather than hiding it by rescaling time.
    fig.update_xaxes(range=[0, X_RANGES[("sgd", 1)]], row=1, col=1)
    fig.update_xaxes(range=[0, X_RANGES[("sgd", 2)]], row=1, col=2)
    fig.update_xaxes(range=[0, X_RANGES[("sgd", 4)]], row=2, col=1)
    fig.update_xaxes(range=[0, X_RANGES[("spectral", 2)]], row=2, col=2)
    fig.update_yaxes(range=[0, 2.08], row=1, col=1)
    fig.update_yaxes(range=[0, 1.5], row=1, col=2)
    fig.update_yaxes(range=[0, 1.25], row=2, col=1)
    fig.update_yaxes(range=[0, 1.5], row=2, col=2)

    DRAFT_OUT.mkdir(parents=True, exist_ok=True)
    PAPER_OUT.mkdir(parents=True, exist_ok=True)
    svg_draft = DRAFT_OUT / "c04_singular_dynamics.svg"
    csv_draft = DRAFT_OUT / "c04_singular_dynamics.csv"
    svg_paper = PAPER_OUT / "c04_singular_dynamics.svg"
    csv_paper = PAPER_OUT / "c04_singular_dynamics.csv"
    fig.write_image(svg_draft)
    pd.DataFrame(rows).to_csv(csv_draft, index=False)
    svg_paper.write_text(svg_draft.read_text())
    csv_paper.write_text(csv_draft.read_text())


if __name__ == "__main__":
    build_plot()
