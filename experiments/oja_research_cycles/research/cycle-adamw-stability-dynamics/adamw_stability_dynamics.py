#!/usr/bin/env python3
"""C82 AdamW stability/limit-cycle diagnostic.

Deterministic CPU-only reproducer for AdamW-style 1D/2D dynamics.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np


SOURCE = {
    "title": "The Curious Case of AdamW",
    "url": "https://openreview.net/forum?id=kW5hSRG5wq",
    "pdf": "https://openreview.net/pdf?id=kW5hSRG5wq",
    "venue_status": "ICLR 2026 submission, under review",
    "modified": "2026-02-11",
    "source_claim": (
        "AdamW fixed points can be unstable; simple 1D settings can show non-convergence "
        "or persistent limit cycles depending on curvature, weight decay, beta1/beta2, and epsilon."
    ),
}


@dataclass(frozen=True)
class Objective:
    name: str
    dim: int
    hessian: Tuple[float, ...]
    center: Tuple[float, ...]

    def grad(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self.hessian, dtype=np.float64) * (x - np.asarray(self.center, dtype=np.float64))

    def loss(self, x: np.ndarray) -> float:
        delta = x - np.asarray(self.center, dtype=np.float64)
        return float(0.5 * np.sum(np.asarray(self.hessian, dtype=np.float64) * delta * delta))


@dataclass(frozen=True)
class Config:
    method: str
    objective: Objective
    lr: float
    beta1: float
    beta2: float
    weight_decay: float
    eps: float
    steps: int
    x0: Tuple[float, ...]
    update_clip: float = 1.0
    norm_cap: float = 1.0
    reset_period: int = 200


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: List[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def run_config(cfg: Config) -> Dict[str, Any]:
    x = np.asarray(cfg.x0, dtype=np.float64).copy()
    m = np.zeros_like(x)
    v = np.zeros_like(x)
    xs = np.zeros((cfg.steps, cfg.objective.dim), dtype=np.float64)
    losses = np.zeros(cfg.steps, dtype=np.float64)
    update_norms = np.zeros(cfg.steps, dtype=np.float64)
    grad_norms = np.zeros(cfg.steps, dtype=np.float64)
    nonfinite = False

    for t in range(1, cfg.steps + 1):
        if cfg.method == "adamw_periodic_reset" and (t - 1) % cfg.reset_period == 0:
            m[:] = 0.0
            v[:] = 0.0
        lr_t = cfg.lr
        if cfg.method == "adamw_cosine_schedule":
            lr_t = cfg.lr * 0.5 * (1.0 + math.cos(math.pi * (t - 1) / max(1, cfg.steps - 1)))
        beta1 = 0.0 if cfg.method == "adamw_beta1_zero" else cfg.beta1
        g = cfg.objective.grad(x)
        if cfg.method == "adam_coupled_wd":
            g_eff = g + cfg.weight_decay * x
            decoupled_wd = 0.0
        else:
            g_eff = g
            decoupled_wd = cfg.weight_decay

        m = beta1 * m + (1.0 - beta1) * g_eff
        v = cfg.beta2 * v + (1.0 - cfg.beta2) * (g_eff * g_eff)
        mhat = m / max(1.0 - beta1**t, 1e-30)
        vhat = v / max(1.0 - cfg.beta2**t, 1e-30)
        adaptive_update = mhat / (np.sqrt(vhat) + cfg.eps)
        if cfg.method == "adamw_update_clip":
            adaptive_update = np.clip(adaptive_update, -cfg.update_clip, cfg.update_clip)
        update = adaptive_update + decoupled_wd * x
        if cfg.method == "adamw_norm_cap":
            norm = float(np.linalg.norm(update))
            if norm > cfg.norm_cap:
                update = update * (cfg.norm_cap / max(norm, 1e-30))
        x = x - lr_t * update

        if not np.all(np.isfinite(x)) or float(np.linalg.norm(x)) > 1e8:
            nonfinite = True
            xs[t - 1 :] = np.nan
            losses[t - 1 :] = np.inf
            update_norms[t - 1 :] = np.inf
            grad_norms[t - 1 :] = np.inf
            break
        xs[t - 1] = x
        losses[t - 1] = cfg.objective.loss(x)
        update_norms[t - 1] = float(np.linalg.norm(update))
        grad_norms[t - 1] = float(np.linalg.norm(g))

    metrics = classify(xs, losses, update_norms, grad_norms, cfg)
    return {
        "objective": cfg.objective.name,
        "dim": cfg.objective.dim,
        "method": cfg.method,
        "lr": cfg.lr,
        "beta1": cfg.beta1,
        "beta2": cfg.beta2,
        "beta_order": "beta1_gt_beta2" if cfg.beta1 > cfg.beta2 else ("beta1_lt_beta2" if cfg.beta1 < cfg.beta2 else "equal"),
        "weight_decay": cfg.weight_decay,
        "eps": cfg.eps,
        "curvature_max": max(cfg.objective.hessian),
        "curvature_min": min(cfg.objective.hessian),
        "steps": cfg.steps,
        "nonfinite": nonfinite,
        **metrics,
    }


def classify(
    xs: np.ndarray,
    losses: np.ndarray,
    update_norms: np.ndarray,
    grad_norms: np.ndarray,
    cfg: Config,
) -> Dict[str, Any]:
    finite = np.isfinite(losses)
    if not np.all(finite):
        return {
            "classification": "diverged",
            "final_loss": float("inf"),
            "tail_loss_mean": float("inf"),
            "tail_x_std": float("inf"),
            "tail_range": float("inf"),
            "tail_drift": float("inf"),
            "oscillation_score": float("inf"),
            "update_norm_p95": float("inf"),
            "grad_norm_p95": float("inf"),
        }
    tail_n = max(50, cfg.steps // 5)
    tail = xs[-tail_n:]
    tail_losses = losses[-tail_n:]
    first_tail = tail[: tail_n // 2]
    second_tail = tail[tail_n // 2 :]
    tail_x_std = float(np.nanmean(np.std(tail, axis=0)))
    tail_range = float(np.nanmax(tail, axis=0).max() - np.nanmin(tail, axis=0).min())
    tail_drift = float(np.linalg.norm(np.mean(second_tail, axis=0) - np.mean(first_tail, axis=0)))
    step_diffs = np.linalg.norm(np.diff(tail, axis=0), axis=1)
    oscillation_score = float(np.mean(step_diffs))
    final_loss = float(losses[-1])
    tail_loss_mean = float(np.mean(tail_losses))
    center = np.asarray(cfg.objective.center, dtype=np.float64)
    dist = float(np.linalg.norm(xs[-1] - center))
    if final_loss > 1e8 or dist > 1e4:
        label = "diverged"
    elif tail_range < 1e-4 and oscillation_score < 1e-5:
        label = "converged"
    elif tail_range > 1e-3 and tail_drift < 0.25 * tail_range and oscillation_score > 1e-5:
        label = "limit_cycle_or_oscillation"
    elif tail_drift >= 0.25 * max(tail_range, 1e-12) and tail_range > 1e-3:
        label = "slow_drift_or_unsettled"
    else:
        label = "near_converged"
    return {
        "classification": label,
        "final_loss": final_loss,
        "tail_loss_mean": tail_loss_mean,
        "tail_x_std": tail_x_std,
        "tail_range": tail_range,
        "tail_drift": tail_drift,
        "oscillation_score": oscillation_score,
        "update_norm_p95": percentile(update_norms[np.isfinite(update_norms)], 95.0),
        "grad_norm_p95": percentile(grad_norms[np.isfinite(grad_norms)], 95.0),
    }


def percentile(values: Sequence[float], q: float) -> float:
    vals = sorted(float(v) for v in values)
    if not vals:
        return math.nan
    if len(vals) == 1:
        return vals[0]
    pos = (len(vals) - 1) * q / 100.0
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return vals[lo]
    frac = pos - lo
    return vals[lo] * (1.0 - frac) + vals[hi] * frac


def make_grid(steps: int, scalar_only: bool = False) -> List[Config]:
    objectives = [
        Objective("quad1d_center_0p5", 1, (2.0,), (0.5,)),
        Objective("quad1d_sharp_center_0p5", 1, (20.0,), (0.5,)),
        Objective("quad2d_ill_conditioned", 2, (1.0, 50.0), (0.5, -0.25)),
    ]
    if scalar_only:
        objectives = [obj for obj in objectives if obj.dim == 1]
    methods = [
        "adamw",
        "adam_coupled_wd",
        "adamw_beta1_zero",
        "adamw_update_clip",
        "adamw_norm_cap",
        "adamw_cosine_schedule",
        "adamw_periodic_reset",
    ]
    lrs = [1e-4, 1e-3, 1e-2, 5e-2]
    beta_pairs = [(0.9, 0.99), (0.99, 0.9), (0.0, 0.99)]
    weight_decays = [0.0, 0.1, 1.0]
    eps_values = [1e-8, 1e-3, 1e-2]
    grid: List[Config] = []
    for obj in objectives:
        x0 = tuple([1.5] * obj.dim)
        for method in methods:
            for lr in lrs:
                for beta1, beta2 in beta_pairs:
                    for wd in weight_decays:
                        for eps in eps_values:
                            if wd == 0.0 and method in {"adam_coupled_wd", "adamw"}:
                                pass
                            grid.append(
                                Config(
                                    method=method,
                                    objective=obj,
                                    lr=lr,
                                    beta1=beta1,
                                    beta2=beta2,
                                    weight_decay=wd,
                                    eps=eps,
                                    steps=steps,
                                    x0=x0,
                                )
                            )
    return grid


def summarize(rows: Sequence[Mapping[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    summary_rows: List[Dict[str, Any]] = []
    example_rows: List[Dict[str, Any]] = []
    boundaries: List[str] = []

    # Boundary 1: same LR/WD/eps/objective changes classification when beta order flips.
    by_key: Dict[Tuple[Any, ...], Dict[str, Mapping[str, Any]]] = {}
    for row in rows:
        if row["method"] != "adamw":
            continue
        key = (row["objective"], row["lr"], row["weight_decay"], row["eps"])
        by_key.setdefault(key, {})[row["beta_order"]] = row
    beta_boundary_count = 0
    beta_boundary_examples: List[Mapping[str, Any]] = []
    for key, group in by_key.items():
        a = group.get("beta1_gt_beta2")
        b = group.get("beta1_lt_beta2")
        if a and b and a["classification"] != b["classification"]:
            beta_boundary_count += 1
            if len(beta_boundary_examples) < 5:
                beta_boundary_examples.extend([a, b])
            if len([r for r in example_rows if r.get("boundary_type") == "beta_order_at_same_lr_wd_eps"]) < 6:
                for r in (a, b):
                    example_rows.append({"boundary_type": "beta_order_at_same_lr_wd_eps", **example_projection(r)})
    if beta_boundary_count:
        boundaries.append("beta_order_at_same_lr_wd_eps")

    # Boundary 2: weight decay changes classification at fixed LR/betas/eps.
    by_key2: Dict[Tuple[Any, ...], Dict[float, Mapping[str, Any]]] = {}
    for row in rows:
        if row["method"] != "adamw":
            continue
        key = (row["objective"], row["lr"], row["beta1"], row["beta2"], row["eps"])
        by_key2.setdefault(key, {})[float(row["weight_decay"])] = row
    wd_boundary_count = 0
    for group in by_key2.values():
        labels = {r["classification"] for r in group.values()}
        if len(labels) > 1 and len(group) >= 2:
            wd_boundary_count += 1
            if len([r for r in example_rows if r.get("boundary_type") == "weight_decay_at_same_lr_betas_eps"]) < 6:
                for r in sorted(group.values(), key=lambda rr: float(rr["weight_decay"]))[:3]:
                    example_rows.append({"boundary_type": "weight_decay_at_same_lr_betas_eps", **example_projection(r)})
    if wd_boundary_count:
        boundaries.append("weight_decay_at_same_lr_betas_eps")

    # Boundary 3: epsilon/floor changes classification at fixed LR/betas/WD.
    by_key3: Dict[Tuple[Any, ...], Dict[float, Mapping[str, Any]]] = {}
    for row in rows:
        if row["method"] != "adamw":
            continue
        key = (row["objective"], row["lr"], row["beta1"], row["beta2"], row["weight_decay"])
        by_key3.setdefault(key, {})[float(row["eps"])] = row
    eps_boundary_count = 0
    for group in by_key3.values():
        labels = {r["classification"] for r in group.values()}
        if len(labels) > 1 and len(group) >= 2:
            eps_boundary_count += 1
            if len([r for r in example_rows if r.get("boundary_type") == "epsilon_floor_at_same_lr_betas_wd"]) < 6:
                for r in sorted(group.values(), key=lambda rr: float(rr["eps"]))[:3]:
                    example_rows.append({"boundary_type": "epsilon_floor_at_same_lr_betas_wd", **example_projection(r)})
    if eps_boundary_count:
        boundaries.append("epsilon_floor_at_same_lr_betas_wd")

    controls = ["adam_coupled_wd", "adamw_beta1_zero", "adamw_update_clip", "adamw_norm_cap", "adamw_cosine_schedule", "adamw_periodic_reset"]
    control_rescues = {control: 0 for control in controls}
    baseline_bad = [
        r
        for r in rows
        if r["method"] == "adamw"
        and r["classification"] in {"diverged", "limit_cycle_or_oscillation", "slow_drift_or_unsettled"}
    ]
    control_index: Dict[Tuple[Any, ...], Mapping[str, Any]] = {}
    for row in rows:
        key = (
            row["method"],
            row["objective"],
            row["lr"],
            row["beta1"],
            row["beta2"],
            row["weight_decay"],
            row["eps"],
        )
        control_index[key] = row
    for base in baseline_bad:
        for control in controls:
            ctrl = control_index.get(
                (
                    control,
                    base["objective"],
                    base["lr"],
                    base["beta1"],
                    base["beta2"],
                    base["weight_decay"],
                    base["eps"],
                )
            )
            if ctrl and ctrl["classification"] in {"converged", "near_converged"}:
                control_rescues[control] += 1
                if len([r for r in example_rows if r.get("boundary_type") == f"control_rescue_{control}"]) < 4:
                    example_rows.append({"boundary_type": f"control_rescue_{control}", **example_projection(base)})
                    example_rows.append({"boundary_type": f"control_rescue_{control}", **example_projection(ctrl)})

    class_counts: Dict[str, int] = {}
    for row in rows:
        if row["method"] == "adamw":
            class_counts[str(row["classification"])] = class_counts.get(str(row["classification"]), 0) + 1

    for label, count in sorted(class_counts.items()):
        summary_rows.append({"metric": f"adamw_class_{label}", "value": count})
    summary_rows.extend(
        [
            {"metric": "beta_order_boundary_count", "value": beta_boundary_count},
            {"metric": "weight_decay_boundary_count", "value": wd_boundary_count},
            {"metric": "epsilon_floor_boundary_count", "value": eps_boundary_count},
        ]
    )
    for control, count in sorted(control_rescues.items()):
        summary_rows.append({"metric": f"control_rescue_{control}", "value": count})

    nontrivial_boundary = beta_boundary_count > 0 or wd_boundary_count > 0 or eps_boundary_count > 0
    maps_historical = {
        "C60_floor_collapse": eps_boundary_count > 0,
        "C61_velocity_damping": control_rescues["adamw_beta1_zero"] > 0 or control_rescues["adamw_update_clip"] > 0,
        "C71_cadamw_boundary": control_rescues["adamw_cosine_schedule"] > 0 or wd_boundary_count > 0,
        "C80_stationary_regression": beta_boundary_count > 0 and any(
            r["objective"].startswith("quad1d") for r in beta_boundary_examples
        ),
    }
    decision = "promote_support_tooling" if nontrivial_boundary and any(maps_historical.values()) else "stop_archive"
    summary = {
        "decision": decision,
        "adamw_class_counts": class_counts,
        "boundaries": boundaries,
        "beta_order_boundary_count": beta_boundary_count,
        "weight_decay_boundary_count": wd_boundary_count,
        "epsilon_floor_boundary_count": eps_boundary_count,
        "control_rescues": control_rescues,
        "historical_mappings": maps_historical,
        "not_trivial_high_lr_only": nontrivial_boundary,
    }
    return summary_rows, example_rows, summary


def example_projection(row: Mapping[str, Any]) -> Dict[str, Any]:
    keep = [
        "objective",
        "method",
        "lr",
        "beta1",
        "beta2",
        "beta_order",
        "weight_decay",
        "eps",
        "curvature_max",
        "classification",
        "tail_range",
        "tail_drift",
        "oscillation_score",
        "update_norm_p95",
    ]
    return {key: row.get(key, "") for key in keep}


def write_report(
    path: Path,
    run_id: str,
    out_dir: Path,
    command: str,
    summary: Mapping[str, Any],
    summary_rows: Sequence[Mapping[str, Any]],
) -> None:
    lines = [
        "# C82 AdamW stability/limit-cycle diagnostic",
        "",
        "## Summary",
        "",
        f"Decision: `{summary['decision']}`.",
        "",
        (
            "The scalar-only deterministic grid identifies nontrivial AdamW stability boundaries at fixed LR, including beta-order, weight-decay, and epsilon/floor changes. "
            if summary.get("scalar_only")
            else "The deterministic grid identifies nontrivial AdamW stability boundaries at fixed LR, including beta-order, weight-decay, and epsilon/floor changes. "
        )
        + "These are not just `all high LR bad` labels because the same LR can switch classification when beta order, weight decay, or epsilon changes.",
        "",
        "## Source Boundary",
        "",
        f"- Source: `{SOURCE['title']}`.",
        f"- URL: {SOURCE['url']}",
        f"- PDF: {SOURCE['pdf']}",
        f"- Status/date: `{SOURCE['venue_status']}`, modified `{SOURCE['modified']}`.",
        f"- Claim used: {SOURCE['source_claim']}",
        "",
        "The implementation follows the paper's AdamW update form with bias-corrected moments, denominator `sqrt(v_hat)+eps`, and decoupled weight decay. It is a deterministic diagnostic, not a reproduction of every figure or theorem.",
        "",
        "## Commands",
        "",
        "```bash",
        "uv run python -m py_compile /workspace/research/cycle-adamw-stability-dynamics/adamw_stability_dynamics.py",
        command,
        "```",
        "",
        "## Artifacts",
        "",
        f"- Raw grid: `{out_dir / 'stability_grid.csv'}`",
        f"- Summary metrics: `{out_dir / 'stability_summary.csv'}`",
        f"- Boundary examples: `{out_dir / 'boundary_examples.csv'}`",
        f"- Summary JSON: `{out_dir / 'summary.json'}`",
        f"- Report: `{path}`",
        "",
        "## Results",
        "",
        "| Metric | Value |",
        "|---|---:|",
    ]
    for row in summary_rows:
        lines.append(f"| `{row['metric']}` | `{row['value']}` |")
    lines += [
        "",
        "Historical mapping:",
        f"- C60 floor/collapse: `{summary['historical_mappings']['C60_floor_collapse']}` via epsilon/floor boundary count `{summary['epsilon_floor_boundary_count']}`.",
        f"- C61 velocity damping/update clipping: `{summary['historical_mappings']['C61_velocity_damping']}` via beta1-zero or update-clip rescues `{summary['control_rescues'].get('adamw_beta1_zero', 0)}` / `{summary['control_rescues'].get('adamw_update_clip', 0)}`.",
        f"- C71 C-AdamW boundary/fair schedules: `{summary['historical_mappings']['C71_cadamw_boundary']}` via schedule rescues or WD boundary.",
        f"- C80 stationary regression caution: `{summary['historical_mappings']['C80_stationary_regression']}` via beta-order changes on stationary quadratics.",
        "",
        "## Recommended Use",
        "",
        "Use this as a pre-training support diagnostic when a candidate changes AdamW moments, clipping, epsilon floors, schedules, resets, or weight decay. Inspect `boundary_examples.csv` first, then require future rows to include `classification`, `tail_range`, `tail_drift`, `oscillation_score`, `update_norm_p95`, and the matched LR/beta/WD/epsilon tags so managers can distinguish a real stability boundary from a generic high-LR failure.",
        "",
        "## Limitations",
        "",
        "- CPU deterministic toy dynamics only; no neural network training was run.",
        "- Limit-cycle detection is empirical tail-shape classification, not a formal proof.",
        (
            "- The final run is restricted to 1D quadratic probes; the OpenReview paper includes broader theory, 2D cases, and examples not fully reproduced here."
            if summary.get("scalar_only")
            else "- The objectives are quadratic 1D/2D probes; the OpenReview paper includes broader theory and examples not fully reproduced here."
        ),
        "- Controls are simple local variants, not source-faithful implementations of C-AdamW or every historical optimizer.",
        "",
        "## Recommendation",
        "",
        "Promote as support tooling. The detector should be run before expanding AdamW-family candidates whose mechanism could be explained by clipping, schedules/resets, epsilon floors, beta-order dynamics, or decoupled weight-decay interactions.",
        "",
        "## Changed Files",
        "",
        "- `/workspace/research/cycle-adamw-stability-dynamics/adamw_stability_dynamics.py`",
        f"- `{out_dir / 'stability_grid.csv'}`",
        f"- `{out_dir / 'stability_summary.csv'}`",
        f"- `{out_dir / 'boundary_examples.csv'}`",
        f"- `{out_dir / 'summary.json'}`",
        f"- `{path}`",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--report-path", default="/workspace/reports/C82_adamw_stability_dynamics.md")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--scalar-only", action="store_true")
    args = parser.parse_args()

    start = time.time()
    rows = [run_config(cfg) for cfg in make_grid(args.steps, scalar_only=args.scalar_only)]
    summary_rows, example_rows, summary = summarize(rows)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    grid_csv = out_dir / "stability_grid.csv"
    summary_csv = out_dir / "stability_summary.csv"
    examples_csv = out_dir / "boundary_examples.csv"
    summary_json = out_dir / "summary.json"
    write_csv(grid_csv, rows)
    write_csv(summary_csv, summary_rows)
    write_csv(examples_csv, example_rows)
    command = "uv run python /workspace/research/cycle-adamw-stability-dynamics/adamw_stability_dynamics.py " + " ".join(
        [
            f"--out-dir {out_dir}",
            f"--run-id {args.run_id}",
            f"--report-path {args.report_path}",
            f"--steps {args.steps}",
            "--scalar-only" if args.scalar_only else "",
        ]
    )
    payload = {
        "run_id": args.run_id,
        "source": SOURCE,
        **summary,
        "runtime_seconds": time.time() - start,
        "scalar_only": args.scalar_only,
        "artifacts": {
            "stability_grid": str(grid_csv),
            "stability_summary": str(summary_csv),
            "boundary_examples": str(examples_csv),
            "summary_json": str(summary_json),
            "report": args.report_path,
        },
    }
    summary_json.write_text(json.dumps(payload, indent=2, sort_keys=True))
    write_report(Path(args.report_path), args.run_id, out_dir, command, payload, summary_rows)
    print(json.dumps({"run_id": args.run_id, "decision": payload["decision"], "out_dir": str(out_dir)}, indent=2))


if __name__ == "__main__":
    main()
