#!/usr/bin/env python3
"""Offline reanalysis for C2 real-gradient Oja trace artifacts.

This script reads existing metrics JSON files only. It does not train, touch
the dataset, or use GPU. The lazy-SVD labels are limited to fields saved by the
original trace: Oja-vs-current-SVD projector overlap/distance, not raw SVD
bases.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


WORKSPACE = Path("/workspace/research/cycle-oja-optimizer-probes")
MAIN_REPORT = Path("/workspace/reports/C2_optimizer_probes.md")
DEFAULT_INPUTS = (
    WORKSPACE / "C2_real_gradient_oja_trace_20260501T031500Z_metrics.json",
    WORKSPACE / "C2_real_gradient_oja_trace_oja_lr1_20260501T032000Z_metrics.json",
    WORKSPACE / "C2_real_gradient_oja_trace_raw_20260501T033000Z_metrics.json",
)


@dataclass(frozen=True)
class Thresholds:
    energy: float = 0.85
    residual: float = 0.40
    kmax: int = 8
    rho: float = 0.04
    beta: float = 0.95
    prior_energy: float = 0.80


def finite(values: Iterable[float | None]) -> list[float]:
    return [float(v) for v in values if v is not None and math.isfinite(float(v))]


def mean(values: Iterable[float | None]) -> float | None:
    vals = finite(values)
    return sum(vals) / len(vals) if vals else None


def balanced_accuracy(pred: list[bool], truth: list[bool]) -> dict[str, object]:
    if len(pred) != len(truth):
        raise ValueError("prediction and truth lengths differ")
    tp = sum(1 for p, t in zip(pred, truth) if p and t)
    tn = sum(1 for p, t in zip(pred, truth) if (not p) and (not t))
    fp = sum(1 for p, t in zip(pred, truth) if p and not t)
    fn = sum(1 for p, t in zip(pred, truth) if (not p) and t)
    pos = tp + fn
    neg = tn + fp
    tpr = tp / pos if pos else None
    tnr = tn / neg if neg else None
    if tpr is None and tnr is None:
        ba = None
    elif tpr is None:
        ba = tnr
    elif tnr is None:
        ba = tpr
    else:
        ba = 0.5 * (tpr + tnr)
    total = max(len(pred), 1)
    return {
        "balanced_accuracy": ba,
        "tp": tp,
        "tn": tn,
        "false_use": fp,
        "false_skip": fn,
        "false_use_rate_total": fp / total,
        "false_skip_rate_total": fn / total,
        "false_use_rate_conditional": fp / neg if neg else None,
        "false_skip_rate_conditional": fn / pos if pos else None,
        "positive_count": pos,
        "negative_count": neg,
        "n": len(pred),
    }


def vector_cosine(a: list[float], b: list[float]) -> float | None:
    n = min(len(a), len(b))
    if n == 0:
        return None
    av = [max(0.0, float(x)) for x in a[:n]]
    bv = [max(0.0, float(x)) for x in b[:n]]
    an = math.sqrt(sum(x * x for x in av))
    bn = math.sqrt(sum(x * x for x in bv))
    if an <= 0.0 or bn <= 0.0:
        return None
    return sum(x * y for x, y in zip(av, bv)) / (an * bn)


def normalized_l1(a: list[float], b: list[float]) -> float | None:
    n = min(len(a), len(b))
    if n == 0:
        return None
    av = [max(0.0, float(x)) for x in a[:n]]
    bv = [max(0.0, float(x)) for x in b[:n]]
    asum = sum(av)
    bsum = sum(bv)
    if asum <= 0.0 or bsum <= 0.0:
        return None
    return sum(abs((x / asum) - (y / bsum)) for x, y in zip(av, bv))


def infer_dim(tensor: str, hidden_dim: int) -> int | None:
    if tensor == "fc1.weight":
        return hidden_dim * 28 * 28
    if tensor == "fc1.bias":
        return hidden_dim
    if tensor == "fc2.weight":
        return 10 * hidden_dim
    if tensor == "fc2.bias":
        return 10
    return None


def state_bytes(tensor: str, config: dict[str, object]) -> dict[str, int | None]:
    hidden_dim = int(config.get("hidden_dim", 64))
    rank = int(config.get("rank", 8))
    svd_window = int(config.get("svd_window", 32))
    dim = infer_dim(tensor, hidden_dim)
    if dim is None:
        return {"dim": None, "oja_state_bytes": None, "svd_window_state_bytes": None}
    fp32 = 4
    oja_state = (dim * rank + rank + 1) * fp32
    svd_window_state = (svd_window * dim + dim * rank + rank) * fp32
    return {
        "dim": dim,
        "oja_state_bytes": oja_state,
        "svd_window_state_bytes": svd_window_state,
    }


def low_rank_signal(snapshot: dict[str, object], thresholds: Thresholds, *, prior: bool = False) -> bool:
    energy = thresholds.prior_energy if prior else thresholds.energy
    current = float(snapshot["oja_current_captured_energy"])
    window = float(snapshot["oja_window_topk_energy"])
    if prior:
        return max(current, window) >= energy
    residual = float(snapshot["oja_residual_fraction"])
    rank = int(snapshot["oja_useful_rank"])
    return max(current, window) >= energy or residual <= thresholds.residual or rank <= thresholds.kmax


def svd_low_rank_label(snapshot: dict[str, object], thresholds: Thresholds, *, prior: bool = False) -> bool:
    energy = thresholds.prior_energy if prior else thresholds.energy
    current = float(snapshot["svd_current_captured_energy"])
    window = float(snapshot["svd_window_topk_energy"])
    if prior:
        return max(current, window) >= energy
    residual = 1.0 - max(current, window)
    rank = int(snapshot["svd_useful_rank"])
    return max(current, window) >= energy or residual <= thresholds.residual or rank <= thresholds.kmax


def flatten_snapshots(data: dict[str, object]) -> list[dict[str, object]]:
    snapshots = data.get("snapshots")
    if not isinstance(snapshots, dict):
        return []
    rows: list[dict[str, object]] = []
    for tensor, tensor_rows in snapshots.items():
        if not isinstance(tensor_rows, list):
            continue
        for row in tensor_rows:
            if isinstance(row, dict):
                item = dict(row)
                item.setdefault("tensor", tensor)
                rows.append(item)
    return rows


def lazy_labels_for_tensor(rows: list[dict[str, object]], thresholds: Thresholds) -> dict[str, list[bool]]:
    rows = sorted(rows, key=lambda row: int(row["step"]))
    oracle_refresh: list[bool] = []
    overlap_change_proxy: list[bool] = []
    prior_overlap: float | None = None
    for row in rows:
        distance = float(row["projector_distance"])
        overlap = float(row["projector_overlap"])
        oracle_refresh.append(distance > thresholds.rho)
        if prior_overlap is None:
            overlap_change_proxy.append(True)
        else:
            overlap_change_proxy.append(abs(overlap - prior_overlap) > thresholds.rho)
        prior_overlap = overlap
    return {
        "oracle_distance_refresh": oracle_refresh,
        "overlap_scalar_change_proxy": overlap_change_proxy,
    }


def analyze_file(path: Path, thresholds: Thresholds) -> dict[str, object]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = flatten_snapshots(data)
    config = data.get("config", {})
    if not isinstance(config, dict):
        config = {}
    per_layer: dict[str, object] = {}
    all_pred_c3: list[bool] = []
    all_truth_c3: list[bool] = []
    all_pred_prior: list[bool] = []
    all_truth_prior: list[bool] = []
    all_pred_lazy: list[bool] = []
    all_truth_lazy_oracle: list[bool] = []
    all_truth_lazy_change: list[bool] = []

    tensors = sorted({str(row["tensor"]) for row in rows})
    for tensor in tensors:
        tensor_rows = sorted([row for row in rows if row["tensor"] == tensor], key=lambda row: int(row["step"]))
        pred_c3 = [low_rank_signal(row, thresholds) for row in tensor_rows]
        truth_c3 = [svd_low_rank_label(row, thresholds) for row in tensor_rows]
        pred_prior = [low_rank_signal(row, thresholds, prior=True) for row in tensor_rows]
        truth_prior = [svd_low_rank_label(row, thresholds, prior=True) for row in tensor_rows]
        lazy = lazy_labels_for_tensor(tensor_rows, thresholds)
        pred_lazy = pred_c3
        spec_cos = [vector_cosine(row.get("oja_eigenvalues", []), row.get("svd_eigenvalues", [])) for row in tensor_rows]
        spec_l1 = [normalized_l1(row.get("oja_eigenvalues", []), row.get("svd_eigenvalues", [])) for row in tensor_rows]
        rank_abs = [abs(int(row["oja_useful_rank"]) - int(row["svd_useful_rank"])) for row in tensor_rows]
        captured_abs = [abs(float(row["oja_current_captured_energy"]) - float(row["svd_current_captured_energy"])) for row in tensor_rows]
        cost = state_bytes(tensor, config)
        per_layer[tensor] = {
            "snapshots": len(tensor_rows),
            "c3_energy_residual_balanced_accuracy": balanced_accuracy(pred_c3, truth_c3),
            "prior80_balanced_accuracy": balanced_accuracy(pred_prior, truth_prior),
            "lazy_oracle_distance_balanced_accuracy": balanced_accuracy(pred_lazy, lazy["oracle_distance_refresh"]),
            "lazy_overlap_change_proxy_balanced_accuracy": balanced_accuracy(pred_lazy, lazy["overlap_scalar_change_proxy"]),
            "mean_spectrum_cosine": mean(spec_cos),
            "mean_spectrum_normalized_l1": mean(spec_l1),
            "rank_mae": mean(rank_abs),
            "captured_energy_abs_diff": mean(captured_abs),
            "mean_projector_overlap": mean(float(row["projector_overlap"]) for row in tensor_rows),
            "mean_projector_distance": mean(float(row["projector_distance"]) for row in tensor_rows),
            "cost_state_bytes": cost,
        }
        all_pred_c3.extend(pred_c3)
        all_truth_c3.extend(truth_c3)
        all_pred_prior.extend(pred_prior)
        all_truth_prior.extend(truth_prior)
        all_pred_lazy.extend(pred_lazy)
        all_truth_lazy_oracle.extend(lazy["oracle_distance_refresh"])
        all_truth_lazy_change.extend(lazy["overlap_scalar_change_proxy"])

    summary = data.get("summary", {})
    if not isinstance(summary, dict):
        summary = {}
    aggregate = {
        "path": str(path),
        "run_id": data.get("run_id"),
        "oja_lr": config.get("oja_lr"),
        "oja_beta": config.get("oja_beta", thresholds.beta),
        "oja_update_scale": config.get("oja_update_scale", config.get("update_scale")),
        "energy_threshold_original": config.get("energy_threshold"),
        "snapshot_count": len(rows),
        "original_overall_label_agreement": summary.get("overall_label_agreement"),
        "c3_energy_residual_balanced_accuracy": balanced_accuracy(all_pred_c3, all_truth_c3),
        "prior80_balanced_accuracy": balanced_accuracy(all_pred_prior, all_truth_prior),
        "lazy_oracle_distance_balanced_accuracy": balanced_accuracy(all_pred_lazy, all_truth_lazy_oracle),
        "lazy_overlap_change_proxy_balanced_accuracy": balanced_accuracy(all_pred_lazy, all_truth_lazy_change),
        "total_oja_update_wall_sec": summary.get("total_oja_update_wall_sec"),
        "total_svd_snapshot_wall_sec": summary.get("total_svd_snapshot_wall_sec"),
        "svd_to_oja_time_ratio": summary.get("svd_to_oja_time_ratio"),
        "per_layer": per_layer,
    }
    return aggregate


def choose_decision(analyses: list[dict[str, object]]) -> dict[str, object]:
    best = None
    for item in analyses:
        c3 = item["c3_energy_residual_balanced_accuracy"]
        lazy = item["lazy_oracle_distance_balanced_accuracy"]
        if not isinstance(c3, dict) or not isinstance(lazy, dict):
            continue
        score = (
            (c3.get("balanced_accuracy") or 0.0),
            -(c3.get("false_skip_rate_total") or 1.0),
            (lazy.get("balanced_accuracy") or 0.0),
        )
        if best is None or score > best[0]:
            best = (score, item)
    best_item = best[1] if best is not None else None
    fc2_fixed = False
    if best_item is not None:
        fc2 = best_item.get("per_layer", {}).get("fc2.weight", {})
        if isinstance(fc2, dict):
            fc2_c3 = fc2.get("c3_energy_residual_balanced_accuracy", {})
            if isinstance(fc2_c3, dict):
                fc2_fixed = (fc2_c3.get("balanced_accuracy") or 0.0) >= 0.80 and (
                    fc2_c3.get("false_skip_rate_conditional") or 0.0
                ) <= 0.20
    pass_gate = False
    reasons = []
    if best_item is None:
        reasons.append("no analyzable snapshot files")
    else:
        c3 = best_item["c3_energy_residual_balanced_accuracy"]
        lazy = best_item["lazy_oracle_distance_balanced_accuracy"]
        c3_ba = c3.get("balanced_accuracy") if isinstance(c3, dict) else None
        lazy_ba = lazy.get("balanced_accuracy") if isinstance(lazy, dict) else None
        if c3_ba is None or c3_ba < 0.80:
            reasons.append(f"best C3 balanced accuracy {c3_ba} is below 0.80")
        if lazy_ba is None or lazy_ba < 0.80:
            reasons.append(f"best lazy-SVD oracle-distance balanced accuracy {lazy_ba} is below 0.80")
        if not fc2_fixed:
            reasons.append("fc2.weight miss is not fixed under the C3 labels")
        pass_gate = not reasons
    return {
        "pass_gate": pass_gate,
        "best_run_id": best_item.get("run_id") if best_item else None,
        "fc2_miss_fixed": fc2_fixed,
        "recommendation": "pass" if pass_gate else "stop_real_gradient_diagnostic_or_collect_broader_traces",
        "reasons": reasons,
        "lazy_svd_exact_available": False,
        "lazy_svd_limitation": (
            "Artifacts contain Oja-vs-current-SVD overlap/distance scalars, but not SVD bases; "
            "snapshot-to-snapshot projector change is therefore reported only as a scalar-overlap proxy."
        ),
    }


def fmt(value: object, digits: int = 4) -> str:
    if value is None:
        return "NA"
    if isinstance(value, float):
        if not math.isfinite(value):
            return "NA"
        return f"{value:.{digits}f}"
    return str(value)


def render_report(run_id: str, analyses: list[dict[str, object]], decision: dict[str, object], thresholds: Thresholds) -> str:
    lines = [
        f"# C2 Real-Gradient Trace Offline Reanalysis: {run_id}",
        "",
        "## Scope",
        "",
        "No new training, dataset access, or GPU work was performed. This reanalysis reads the saved C2 real-gradient trace metrics only.",
        "",
        "## Thresholds",
        "",
        f"- C3 defaults: energy threshold `{thresholds.energy}`, residual threshold `{thresholds.residual}`, kmax `{thresholds.kmax}`, rho `{thresholds.rho}`, beta `{thresholds.beta}`.",
        f"- Prior raw threshold comparison: energy threshold `{thresholds.prior_energy}`.",
        "",
        "## Aggregate Metrics",
        "",
        "| Run | Oja lr | Scale | Original agreement | C3 bal. acc. | C3 false-use | C3 false-skip | Lazy distance bal. acc. | Lazy change-proxy bal. acc. | Lazy false-use | Lazy false-skip | Oja wall (s) | SVD wall (s) |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in analyses:
        c3 = item["c3_energy_residual_balanced_accuracy"]
        lazy = item["lazy_oracle_distance_balanced_accuracy"]
        lazy_change = item["lazy_overlap_change_proxy_balanced_accuracy"]
        lines.append(
            "| "
            + " | ".join(
                [
                    str(item["run_id"]),
                    fmt(item["oja_lr"]),
                    str(item["oja_update_scale"]),
                    fmt(item["original_overall_label_agreement"]),
                    fmt(c3["balanced_accuracy"]),
                    f"{c3['false_use']}/{c3['n']}",
                    f"{c3['false_skip']}/{c3['n']}",
                    fmt(lazy["balanced_accuracy"]),
                    fmt(lazy_change["balanced_accuracy"]),
                    f"{lazy['false_use']}/{lazy['n']}",
                    f"{lazy['false_skip']}/{lazy['n']}",
                    fmt(item["total_oja_update_wall_sec"]),
                    fmt(item["total_svd_snapshot_wall_sec"]),
                ]
            )
            + " |"
        )
    lines.extend([
        "",
        "## Per-Layer Diagnostics",
        "",
        "| Run | Tensor | C3 bal. acc. | Prior80 bal. acc. | Lazy distance bal. acc. | Lazy change-proxy bal. acc. | Spectrum cosine | Rank MAE | Captured-energy diff | Oja state bytes | SVD window bytes |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for item in analyses:
        per_layer = item.get("per_layer", {})
        if not isinstance(per_layer, dict):
            continue
        for tensor, layer in per_layer.items():
            c3 = layer["c3_energy_residual_balanced_accuracy"]
            prior = layer["prior80_balanced_accuracy"]
            lazy = layer["lazy_oracle_distance_balanced_accuracy"]
            lazy_change = layer["lazy_overlap_change_proxy_balanced_accuracy"]
            cost = layer["cost_state_bytes"]
            lines.append(
                "| "
                + " | ".join(
                    [
                        str(item["run_id"]),
                        str(tensor),
                        fmt(c3["balanced_accuracy"]),
                        fmt(prior["balanced_accuracy"]),
                        fmt(lazy["balanced_accuracy"]),
                        fmt(lazy_change["balanced_accuracy"]),
                        fmt(layer["mean_spectrum_cosine"]),
                        fmt(layer["rank_mae"]),
                        fmt(layer["captured_energy_abs_diff"]),
                        fmt(cost["oja_state_bytes"]),
                        fmt(cost["svd_window_state_bytes"]),
                    ]
                )
                + " |"
            )
    lines.extend([
        "",
        "## Lazy-SVD Label Limitation",
        "",
        decision["lazy_svd_limitation"],
        "",
        "## Decision",
        "",
        f"- Gate pass: `{decision['pass_gate']}`.",
        f"- Best run: `{decision['best_run_id']}`.",
        f"- fc2 miss fixed: `{decision['fc2_miss_fixed']}`.",
        f"- Recommendation: `{decision['recommendation']}`.",
    ])
    if decision["reasons"]:
        lines.append("- Reasons:")
        for reason in decision["reasons"]:
            lines.append(f"  - {reason}")
    lines.extend([
        "",
        "## Continuity",
        "",
        "Cycle C2 remains owned by manager M2. The projected/residual, direct-vector, eigen-tail, event-triggered, and current real-gradient diagnostic branches remain stopped unless the team lead explicitly admits broader trace collection.",
        "",
    ])
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=f"C2_real_gradient_trace_reanalysis_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}")
    parser.add_argument("--input", action="append", default=None, help="Existing metrics JSON to reanalyze; may be repeated.")
    parser.add_argument("--energy-threshold", type=float, default=0.85)
    parser.add_argument("--residual-threshold", type=float, default=0.40)
    parser.add_argument("--kmax", type=int, default=8)
    parser.add_argument("--rho", type=float, default=0.04)
    parser.add_argument("--beta", type=float, default=0.95)
    parser.add_argument("--prior-energy-threshold", type=float, default=0.80)
    parser.add_argument("--append-main-report", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    thresholds = Thresholds(
        energy=args.energy_threshold,
        residual=args.residual_threshold,
        kmax=args.kmax,
        rho=args.rho,
        beta=args.beta,
        prior_energy=args.prior_energy_threshold,
    )
    paths = [Path(p) for p in args.input] if args.input else list(DEFAULT_INPUTS)
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing input metrics: {missing}")
    analyses = [analyze_file(path, thresholds) for path in paths]
    decision = choose_decision(analyses)
    output = {
        "run_id": args.run_id,
        "inputs": [str(path) for path in paths],
        "thresholds": thresholds.__dict__,
        "analyses": analyses,
        "decision": decision,
    }
    metrics_path = WORKSPACE / f"{args.run_id}_metrics.json"
    report_path = WORKSPACE / f"{args.run_id}_report.md"
    metrics_path.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report_path.write_text(render_report(args.run_id, analyses, decision, thresholds), encoding="utf-8")
    if args.append_main_report:
        with MAIN_REPORT.open("a", encoding="utf-8") as f:
            f.write("\n\n")
            f.write(f"## C2 Real-Gradient Trace Offline Reanalysis: {args.run_id}\n\n")
            f.write(f"- Report: `{report_path}`\n")
            f.write(f"- Metrics: `{metrics_path}`\n")
            f.write(f"- Best run: `{decision['best_run_id']}`\n")
            f.write(f"- Gate pass: `{decision['pass_gate']}`; fc2 miss fixed: `{decision['fc2_miss_fixed']}`\n")
            f.write(f"- Recommendation: `{decision['recommendation']}`\n")
            if decision["reasons"]:
                f.write("- Reasons: " + "; ".join(decision["reasons"]) + "\n")
    print(json.dumps({"metrics_path": str(metrics_path), "report_path": str(report_path), "decision": decision}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
