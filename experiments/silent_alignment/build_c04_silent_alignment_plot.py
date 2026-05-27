from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go


ROOT = Path(__file__).resolve().parents[3]
ARTIFACTS = ROOT / "finale/drafts/silent_alignment/artifacts"
DRAFT_OUT = ROOT / "finale/drafts/silent_alignment/assets"
PAPER_OUT = ROOT / "finale/paper/assets/c-04-theory"

LABELS = {
    "sgd": "SGD",
    "spectral_gd": "Spectral GD",
}

COLORS = {
    "sgd": "#4b5563",
    "spectral_gd": "#0891b2",
}


def build_plot() -> None:
    mean = pd.read_csv(ARTIFACTS / "mean_ntk_metrics.csv")
    out_rows = []
    fig = go.Figure()
    for optimizer in ["sgd", "spectral_gd"]:
        part = mean[mean["optimizer"] == optimizer].sort_values("step").copy()
        final_loss_ratio = float(part["loss_ratio"].iloc[-1])
        denom = max(1.0 - final_loss_ratio, 1e-12)
        part["mean_loss_drop_fraction"] = (1.0 - part["loss_ratio"]) / denom
        part["mean_loss_drop_fraction"] = part["mean_loss_drop_fraction"].clip(lower=0.0, upper=1.0)
        out_rows.extend(
            {
                "optimizer": optimizer,
                "step": int(row.step),
                "mean_alignment_gain_fraction": float(row.alignment_gain_fraction),
                "mean_loss_drop_fraction": float(row.mean_loss_drop_fraction),
                "runs": int(row.n),
            }
            for row in part.itertuples()
        )
        fig.add_trace(
            go.Scatter(
                x=part["step"],
                y=part["alignment_gain_fraction"],
                mode="lines",
                name=f"{LABELS[optimizer]}: alignment gain",
                line=dict(color=COLORS[optimizer], width=3),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=part["step"],
                y=part["mean_loss_drop_fraction"],
                mode="lines",
                name=f"{LABELS[optimizer]}: loss drop",
                line=dict(color=COLORS[optimizer], width=2, dash="dash"),
            )
        )

    fig.update_layout(
        width=920,
        height=520,
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="center", x=0.5),
        margin=dict(l=68, r=26, t=82, b=62),
        font=dict(family="Arial, sans-serif", size=18),
    )
    fig.update_xaxes(title="Optimizer step", showgrid=True, gridcolor="#e5e7eb", zeroline=False)
    fig.update_yaxes(
        title="Fraction of final change",
        range=[-0.02, 1.04],
        tickformat=".0%",
        showgrid=True,
        gridcolor="#e5e7eb",
        zeroline=False,
    )
    fig.add_annotation(
        x=0.99,
        y=0.06,
        xref="paper",
        yref="paper",
        xanchor="right",
        text="Solid: alignment gain; dashed: loss drop",
        showarrow=False,
        font=dict(size=14, color="#374151"),
    )

    DRAFT_OUT.mkdir(parents=True, exist_ok=True)
    PAPER_OUT.mkdir(parents=True, exist_ok=True)
    svg_draft = DRAFT_OUT / "c04_silent_alignment_average_curves.svg"
    csv_draft = DRAFT_OUT / "c04_silent_alignment_average_curves.csv"
    svg_paper = PAPER_OUT / "c04_silent_alignment_average_curves.svg"
    csv_paper = PAPER_OUT / "c04_silent_alignment_average_curves.csv"
    fig.write_image(svg_draft)
    pd.DataFrame(out_rows).to_csv(csv_draft, index=False)
    svg_paper.write_text(svg_draft.read_text())
    csv_paper.write_text(csv_draft.read_text())


if __name__ == "__main__":
    build_plot()
