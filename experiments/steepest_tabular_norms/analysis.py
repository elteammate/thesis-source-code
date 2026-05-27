"""Statistical analysis and report generation.

Steps:
1. Per-dataset normalization (z-score across 7 norms, averaged over seeds).
2. Friedman test across datasets.
3. Pairwise Wilcoxon signed-rank tests with Bonferroni correction.
4. Mixed-effects model for layer-depth analysis.
5. Interaction analysis (task type, dataset size, dimensionality).
6. Generate markdown report.
"""

import itertools
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import friedmanchisquare, wilcoxon

RESULTS_DIR = Path("results")
NORM_NAMES = [
    "sign",
    "row_norm",
    "frobenius",
    "schatten43",
    "muon",
    "nuclear",
    "coord",
]

NORM_LABELS = {
    "sign": "Sign-SGD (ℓ∞)",
    "row_norm": "Row-norm (ℓ_{2,∞})",
    "frobenius": "Frobenius",
    "schatten43": "Schatten-4/3",
    "muon": "Muon (Spectral)",
    "nuclear": "Nuclear (Rank-1)",
    "coord": "Coord. Descent (ℓ1)",
}


def load_results() -> pd.DataFrame:
    p = RESULTS_DIR / "raw_results.parquet"
    if p.exists():
        return pd.read_parquet(p)
    p2 = RESULTS_DIR / "raw_results.jsonl"
    rows = []
    with open(p2) as f:
        for line in f:
            rows.append(json.loads(line))
    return pd.DataFrame(rows)


def aggregate_seeds(df: pd.DataFrame) -> pd.DataFrame:
    """Average metric over seeds per (dataset, norm)."""
    # For regression, lower MSE is better; for classification, higher accuracy is better.
    # We'll invert regression metrics before normalization so that higher = better always.
    df = df.copy()
    # Mark regression rows so we can invert
    reg_mask = df["task"] == "regression"
    df.loc[reg_mask, "metric"] = -df.loc[reg_mask, "metric"]

    agg = (
        df.groupby(["dataset", "norm", "task", "n_samples", "n_features"])["metric"]
        .mean()
        .reset_index()
    )
    return agg


def normalize_per_dataset(agg: pd.DataFrame) -> pd.DataFrame:
    """Z-score normalize metric per dataset across the 7 norms."""
    rows = []
    for ds, grp in agg.groupby("dataset"):
        mu = grp["metric"].mean()
        sigma = grp["metric"].std(ddof=1)
        grp = grp.copy()
        grp["metric_z"] = (grp["metric"] - mu) / (sigma if sigma > 1e-12 else 1.0)
        rows.append(grp)
    return pd.concat(rows, ignore_index=True)


def friedman_test(wide: pd.DataFrame) -> dict:
    """Run Friedman test on wide-format data (datasets × norms)."""
    cols = [c for c in NORM_NAMES if c in wide.columns]
    data_arrays = [wide[c].values for c in cols]
    stat, pval = friedmanchisquare(*data_arrays)
    n = wide.shape[0]
    k = len(cols)
    # Effect size: Kendall's W
    W = stat / (n * (k - 1))
    return {"statistic": stat, "pval": pval, "kendall_W": W, "n_datasets": n, "k_norms": k}


def pairwise_wilcoxon(wide: pd.DataFrame) -> pd.DataFrame:
    """All-pairs Wilcoxon signed-rank tests with Bonferroni correction."""
    cols = [c for c in NORM_NAMES if c in wide.columns]
    pairs = list(itertools.combinations(cols, 2))
    results = []
    for a, b in pairs:
        diff = wide[a].values - wide[b].values
        if np.all(diff == 0):
            stat, pval = np.nan, 1.0
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                stat, pval = wilcoxon(wide[a].values, wide[b].values, alternative="two-sided")
        results.append({"norm_a": a, "norm_b": b, "stat": stat, "pval_raw": pval})
    df_res = pd.DataFrame(results)
    # Bonferroni correction
    df_res["pval_bonf"] = np.minimum(df_res["pval_raw"] * len(pairs), 1.0)
    df_res["significant"] = df_res["pval_bonf"] < 0.05
    return df_res


def rank_norms(wide: pd.DataFrame) -> pd.DataFrame:
    """Mean z-score ranking of each norm."""
    cols = [c for c in NORM_NAMES if c in wide.columns]
    means = wide[cols].mean()
    stds = wide[cols].std()
    ranking = pd.DataFrame({"norm": means.index, "mean_z": means.values, "std_z": stds.values})
    ranking = ranking.sort_values("mean_z", ascending=False).reset_index(drop=True)
    ranking["rank"] = ranking.index + 1
    ranking["label"] = ranking["norm"].map(NORM_LABELS)
    return ranking


def layer_depth_analysis(df_raw: pd.DataFrame) -> str:
    """Load per-layer stats files and fit a linear mixed-effects-style analysis.

    Since we don't have statsmodels as a hard dependency, fall back to
    per-layer ANOVA / Kruskal-Wallis across norms if needed.
    """
    layer_files = list(RESULTS_DIR.glob("layer_stats_*.json"))
    if not layer_files:
        return "No per-layer statistics were collected."

    records = []
    # Build norm list sorted longest-first to avoid greedy prefix mismatches
    NORM_SUFFIXES = sorted(NORM_NAMES, key=len, reverse=True)

    for fp in layer_files:
        stem = fp.stem
        prefix = "layer_stats_"
        rest = stem[len(prefix):]  # "<ds>_<norm>_<seed>"
        # seed is always the last token (integer)
        last_us = rest.rfind("_")
        if last_us < 0:
            continue
        try:
            seed = int(rest[last_us + 1:])
        except ValueError:
            continue
        ds_norm = rest[:last_us]  # "<ds>_<norm>"
        # Match norm greedily from the known list
        norm = None
        for n in NORM_SUFFIXES:
            if ds_norm.endswith("_" + n):
                norm = n
                ds = ds_norm[: -(len(n) + 1)]
                break
        if norm is None:
            continue
        with open(fp) as f:
            layer_data = json.load(f)
        for entry in layer_data:
            epoch = entry["epoch"]
            for layer_idx_str, s in entry["stats"].items():
                records.append({
                    "dataset": ds,
                    "norm": norm,
                    "seed": seed,
                    "epoch": epoch,
                    "layer_idx": int(layer_idx_str),
                    "update_norm": s["update_norm"],
                    "grad_norm": s["grad_norm"],
                })

    if not records:
        return "Layer stats files were empty."

    df_layer = pd.DataFrame(records)

    # Per-layer mean update norm by norm type
    layer_summary = (
        df_layer.groupby(["norm", "layer_idx"])["update_norm"].mean().reset_index()
    )

    # Kruskal-Wallis: does optimal norm vary by layer?
    # For each layer, rank norms by mean update_norm
    layer_lines = ["### Per-Layer Update Norm Summary\n"]
    layer_lines.append("| Layer | " + " | ".join(NORM_LABELS[n] for n in NORM_NAMES if n in df_layer['norm'].unique()) + " |")
    layer_lines.append("|" + "---|" * (1 + sum(1 for n in NORM_NAMES if n in df_layer['norm'].unique())) )

    pivot = layer_summary.pivot(index="layer_idx", columns="norm", values="update_norm")
    for idx, row in pivot.iterrows():
        vals = " | ".join(f"{row.get(n, float('nan')):.4f}" for n in NORM_NAMES if n in df_layer['norm'].unique())
        layer_lines.append(f"| {idx} | {vals} |")

    # Kruskal-Wallis test per layer: do norms differ in update magnitude?
    kw_lines = ["\n### Kruskal-Wallis Test (update_norm ~ norm, per layer)\n"]
    for layer_idx, grp in df_layer.groupby("layer_idx"):
        groups = [grp[grp["norm"] == n]["update_norm"].values for n in NORM_NAMES if n in grp["norm"].unique()]
        groups = [g for g in groups if len(g) > 1]
        if len(groups) >= 2:
            stat, pval = stats.kruskal(*groups)
            kw_lines.append(f"- Layer {layer_idx}: H={stat:.2f}, p={pval:.4f}")

    return "\n".join(layer_lines + kw_lines)


def interaction_analysis(norm_z: pd.DataFrame, wide: pd.DataFrame) -> str:
    """Analyze interactions between dataset characteristics and optimal norm."""
    lines = []

    # 1. Classification vs regression
    lines.append("### Classification vs. Regression\n")
    cols = [c for c in NORM_NAMES if c in wide.columns]

    # Merge task info
    task_info = norm_z[["dataset", "task"]].drop_duplicates()
    wide2 = wide.merge(task_info, on="dataset")

    for task in ["classification", "regression"]:
        sub = wide2[wide2["task"] == task]
        if sub.empty:
            continue
        means = sub[cols].mean().sort_values(ascending=False)
        lines.append(f"**{task.title()}** (n={len(sub)} datasets):")
        for n, v in means.items():
            lines.append(f"  - {NORM_LABELS.get(n, n)}: {v:.4f}")
        lines.append("")

    # 2. Dataset size (small < median ≤ large)
    lines.append("### Dataset Size Interaction\n")
    size_info = norm_z[["dataset", "n_samples"]].drop_duplicates()
    wide3 = wide.merge(size_info, on="dataset")
    median_n = wide3["n_samples"].median()
    for label, threshold, sub in [
        ("small", f"n≤{median_n:.0f}", wide3[wide3["n_samples"] <= median_n]),
        ("large", f"n>{median_n:.0f}", wide3[wide3["n_samples"] > median_n]),
    ]:
        means = sub[cols].mean().sort_values(ascending=False)
        lines.append(f"**{label.title()} datasets** ({threshold}, k={len(sub)}):")
        for n, v in means.items():
            lines.append(f"  - {NORM_LABELS.get(n, n)}: {v:.4f}")
        lines.append("")

    # 3. Feature dimensionality
    lines.append("### Feature Dimensionality Interaction\n")
    feat_info = norm_z[["dataset", "n_features"]].drop_duplicates()
    wide4 = wide.merge(feat_info, on="dataset")
    median_d = wide4["n_features"].median()
    for label, threshold, sub in [
        ("low-dim", f"d≤{median_d:.0f}", wide4[wide4["n_features"] <= median_d]),
        ("high-dim", f"d>{median_d:.0f}", wide4[wide4["n_features"] > median_d]),
    ]:
        means = sub[cols].mean().sort_values(ascending=False)
        lines.append(f"**{label.title()} datasets** ({threshold}, k={len(sub)}):")
        for n, v in means.items():
            lines.append(f"  - {NORM_LABELS.get(n, n)}: {v:.4f}")
        lines.append("")

    return "\n".join(lines)


def generate_report(df_raw: pd.DataFrame) -> str:
    """Run all analyses and return a markdown report string."""

    # --- Prepare data ---
    agg = aggregate_seeds(df_raw)
    norm_z = normalize_per_dataset(agg)

    # Wide format: one row per dataset, one column per norm
    wide = norm_z.pivot_table(index="dataset", columns="norm", values="metric_z").reset_index()
    # Drop datasets that don't have all norms
    wide = wide.dropna()

    n_datasets = len(wide)
    n_norms = sum(1 for n in NORM_NAMES if n in wide.columns)

    # --- Friedman test ---
    friedman = friedman_test(wide)

    # --- Pairwise Wilcoxon ---
    pw = pairwise_wilcoxon(wide)

    # --- Rankings ---
    ranking = rank_norms(wide)

    # --- Layer analysis ---
    layer_text = layer_depth_analysis(df_raw)

    # --- Interaction analysis ---
    interaction_text = interaction_analysis(norm_z, wide)

    # --- Format report ---
    lines = []
    lines.append("# Optimal Matrix Norm Geometry for MLP Steepest Descent")
    lines.append(f"\n*{n_datasets} datasets × {n_norms} norm conditions × 3 seeds*\n")

    lines.append("---\n")
    lines.append("## 1. Overall Statistical Significance\n")
    lines.append(
        f"Friedman test across {n_datasets} datasets (block = dataset, treatment = norm):\n"
    )
    lines.append(f"- χ²({friedman['k_norms']-1}) = {friedman['statistic']:.3f},  "
                 f"p = {friedman['pval']:.2e}")
    lines.append(f"- Kendall's W (effect size) = {friedman['kendall_W']:.4f}\n")
    if friedman["pval"] < 0.05:
        lines.append(
            "**Norm choice has a statistically significant effect on test performance** "
            f"(p < 0.05). Effect size (Kendall's W = {friedman['kendall_W']:.4f}) "
            + ("indicates a strong effect." if friedman["kendall_W"] > 0.3 else
               "indicates a moderate effect." if friedman["kendall_W"] > 0.1 else
               "is small.")
        )
    else:
        lines.append(
            "Norm choice does **not** reach statistical significance (p ≥ 0.05)."
        )

    lines.append("\n---\n")
    lines.append("## 2. Layer-Depth Analysis\n")
    lines.append(layer_text)

    lines.append("\n---\n")
    lines.append("## 3. Norm Rankings\n")
    lines.append("Mean z-score across all datasets (higher = better):\n")
    lines.append("| Rank | Norm | Mean z | Std z |")
    lines.append("|------|------|--------|-------|")
    for _, row in ranking.iterrows():
        lines.append(
            f"| {int(row['rank'])} | {row['label']} | {row['mean_z']:.4f} | {row['std_z']:.4f} |"
        )

    lines.append("\n### Pairwise Wilcoxon Tests (Bonferroni-corrected)\n")
    lines.append("| Norm A | Norm B | W | p (raw) | p (Bonferroni) | Significant? |")
    lines.append("|--------|--------|---|---------|----------------|--------------|")
    for _, row in pw.sort_values("pval_bonf").iterrows():
        sig = "✓" if row["significant"] else ""
        lines.append(
            f"| {NORM_LABELS.get(row['norm_a'], row['norm_a'])} "
            f"| {NORM_LABELS.get(row['norm_b'], row['norm_b'])} "
            f"| {row['stat']:.1f} | {row['pval_raw']:.4f} "
            f"| {row['pval_bonf']:.4f} | {sig} |"
        )

    lines.append("\n---\n")
    lines.append("## 4. Dataset Characteristic Interactions\n")
    lines.append(interaction_text)

    report = "\n".join(lines)
    return report


if __name__ == "__main__":
    df = load_results()
    print(f"Loaded {len(df)} result rows from {df['dataset'].nunique()} datasets.")
    report = generate_report(df)
    out = RESULTS_DIR / "report.md"
    out.write_text(report)
    print(f"\nReport written to {out}")
    print("\n" + report)
