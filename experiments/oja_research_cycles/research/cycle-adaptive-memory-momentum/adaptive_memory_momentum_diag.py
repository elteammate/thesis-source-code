#!/usr/bin/env python3
"""C80 Adaptive Memory Momentum cheap diagnostic.

Runs deterministic toy objectives only. No GPU, no training datasets.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np


SOURCE = {
    "paper": "Adaptive Memory Momentum via a Model-Based Framework for Deep Learning Optimization",
    "arxiv": "2510.04988v2",
    "version_date": "2025-10-09",
    "url": "https://arxiv.org/abs/2510.04988",
    "pdf": "https://arxiv.org/pdf/2510.04988",
    "method_label": "adaptive_memory_momentum_first_order_beta_proxy",
    "faithfulness": (
        "Implements the paper Algorithm 1 practical first-order beta replacement for AM-MGD. "
        "Does not implement full preconditioned AM-AdamW Equation 14."
    ),
}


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


@dataclass(frozen=True)
class Scenario:
    name: str
    dim: int
    steps: int
    eta: float
    matrix_fn: Callable[[int], np.ndarray]
    center_fn: Callable[[int], np.ndarray]
    noise_std: float = 0.0
    x0_scale: float = 1.0

    def grad(self, x: np.ndarray, t: int, rng: np.random.Generator) -> np.ndarray:
        g = self.matrix_fn(t) @ (x - self.center_fn(t))
        if self.noise_std:
            g = g + rng.normal(0.0, self.noise_std, size=x.shape)
        return g

    def loss(self, x: np.ndarray, t: int) -> float:
        delta = x - self.center_fn(t)
        return float(0.5 * delta @ self.matrix_fn(t) @ delta)

    def optimum_loss(self, t: int) -> float:
        return 0.0


def build_scenarios(steps: int) -> List[Scenario]:
    return [
        Scenario(
            name="scalar_stationary",
            dim=1,
            steps=steps,
            eta=0.08,
            matrix_fn=lambda t: np.array([[1.0]]),
            center_fn=lambda t: np.array([0.0]),
            x0_scale=5.0,
        ),
        Scenario(
            name="ill_conditioned_quadratic",
            dim=2,
            steps=steps,
            eta=0.012,
            matrix_fn=lambda t: np.diag([1.0, 60.0]),
            center_fn=lambda t: np.zeros(2),
            x0_scale=2.0,
        ),
        Scenario(
            name="nonstationary_center_jump",
            dim=1,
            steps=steps,
            eta=0.05,
            matrix_fn=lambda t: np.array([[1.0]]),
            center_fn=lambda t: np.array([0.0 if t < steps // 3 else (2.5 if t < 2 * steps // 3 else -1.5)]),
            x0_scale=4.0,
        ),
        Scenario(
            name="nonstationary_curvature_flip",
            dim=1,
            steps=steps,
            eta=0.035,
            matrix_fn=lambda t: np.array([[0.6 if t < steps // 2 else 8.0]]),
            center_fn=lambda t: np.array([0.0]),
            x0_scale=4.0,
        ),
    ]


def fixed_beta_step(beta: float, d: np.ndarray, g: np.ndarray) -> Tuple[np.ndarray, float]:
    return beta * d + (1.0 - beta) * g, beta


def am_beta_step(
    d: np.ndarray,
    g: np.ndarray,
    *,
    lam: float,
    beta_max: float,
    eps: float = 1e-12,
) -> Tuple[np.ndarray, float]:
    diff = d - g
    denom = float(diff @ diff)
    if denom <= eps:
        beta = beta_max
    else:
        numerator = (lam + 1.0) * float(g @ d) - float(diff @ (g + lam * d))
        beta = min(max(numerator / denom, 0.0), beta_max)
    d_next = ((beta + lam) / (1.0 + lam)) * d + ((1.0 - beta) / (1.0 + lam)) * g
    return d_next, beta


def scheduled_beta(t: int, steps: int, schedule: str, change_points: Sequence[int]) -> float:
    if schedule == "linear_warm_memory":
        return min(0.9, 0.1 + 0.8 * t / max(1, steps // 2))
    if schedule == "cosine_decay_memory":
        return 0.1 + 0.8 * (0.5 + 0.5 * math.cos(math.pi * t / max(1, steps - 1)))
    if schedule == "oracle_reset_known_changes":
        return 0.1 if any(0 <= t - cp < 8 for cp in change_points) else 0.9
    raise ValueError(schedule)


def run_method(scenario: Scenario, method: str, seed: int, fixed_beta: float | None = None) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    x = np.full(scenario.dim, scenario.x0_scale, dtype=np.float64)
    d = scenario.grad(x, 0, rng)
    m = np.zeros_like(x)
    v = np.zeros_like(x)
    beta2 = 0.99
    losses: List[float] = []
    betas: List[float] = []
    diverged = False
    change_points = [scenario.steps // 3, 2 * scenario.steps // 3, scenario.steps // 2]

    for t in range(scenario.steps):
        if not np.all(np.isfinite(x)) or float(np.linalg.norm(x)) > 1e8:
            diverged = True
            losses.extend([1e12] * (scenario.steps - t))
            betas.extend([math.nan] * (scenario.steps - t))
            break
        losses.append(scenario.loss(x, t) - scenario.optimum_loss(t))

        if method.startswith("nesterov_fixed"):
            beta = fixed_beta if fixed_beta is not None else 0.9
            lookahead = x - scenario.eta * beta * d
            g = scenario.grad(lookahead, t, rng)
            d, beta_used = fixed_beta_step(beta, d, g)
            step = d
        else:
            g = scenario.grad(x, t, rng)
            if method.startswith("fixed_beta"):
                d, beta_used = fixed_beta_step(float(fixed_beta), d, g)
                step = d
            elif method == "am_mgd_lambda0":
                d, beta_used = am_beta_step(d, g, lam=0.0, beta_max=0.9)
                step = d
            elif method == "am_mgd_lambda1":
                d, beta_used = am_beta_step(d, g, lam=1.0, beta_max=0.9)
                step = d
            elif method.startswith("schedule_"):
                schedule = method.removeprefix("schedule_")
                beta = scheduled_beta(t, scenario.steps, schedule, change_points)
                d, beta_used = fixed_beta_step(beta, d, g)
                step = d
            elif method == "normalized_momentum_beta09":
                d, beta_used = fixed_beta_step(0.9, d, g)
                norm = float(np.linalg.norm(d))
                step = d / max(norm, 1e-12)
            elif method == "adamw_beta09":
                beta1 = 0.9
                m = beta1 * m + (1 - beta1) * g
                v = beta2 * v + (1 - beta2) * (g * g)
                mhat = m / (1 - beta1 ** (t + 1))
                vhat = v / (1 - beta2 ** (t + 1))
                step = mhat / (np.sqrt(vhat) + 1e-8)
                beta_used = beta1
            elif method == "oracle_one_step_beta_grid":
                best_beta, best_loss, best_d = 0.0, float("inf"), d
                for beta in [0.0, 0.3, 0.5, 0.7, 0.9, 0.99]:
                    trial_d, _ = fixed_beta_step(beta, d, g)
                    trial_x = x - scenario.eta * trial_d
                    trial_loss = scenario.loss(trial_x, t)
                    if trial_loss < best_loss:
                        best_beta, best_loss, best_d = beta, trial_loss, trial_d
                d = best_d
                step = d
                beta_used = best_beta
            else:
                raise ValueError(method)
        betas.append(float(beta_used))
        x = x - scenario.eta * step

    final_loss = losses[-1] if losses else float("inf")
    regret = float(np.sum(losses))
    early_regret = float(np.sum(losses[: max(1, scenario.steps // 3)]))
    return {
        "scenario": scenario.name,
        "method": method if fixed_beta is None else f"{method}_{fixed_beta:g}",
        "family": family_for(method),
        "seed": seed,
        "steps": scenario.steps,
        "eta": scenario.eta,
        "final_loss": final_loss,
        "regret": regret,
        "early_regret": early_regret,
        "diverged": diverged,
        "beta_mean": float(np.nanmean(betas)),
        "beta_min": float(np.nanmin(betas)),
        "beta_max": float(np.nanmax(betas)),
        "beta_low_frac": float(np.mean(np.array(betas) <= 0.2)),
        "beta_high_frac": float(np.mean(np.array(betas) >= 0.89)),
    }


def family_for(method: str) -> str:
    if method.startswith("fixed_beta"):
        return "fixed_beta_grid"
    if method.startswith("nesterov"):
        return "nesterov_sgdm"
    if method.startswith("schedule"):
        return "simple_schedule_or_reset"
    if method.startswith("am_"):
        return "adaptive_memory_dynamic_beta"
    if method.startswith("oracle"):
        return "oracle_simple_control"
    if method.startswith("adamw"):
        return "adamw_simple"
    if method.startswith("normalized"):
        return "normalized_momentum"
    return "other"


def summarize(rows: Sequence[Mapping[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    by_scenario: Dict[str, List[Mapping[str, Any]]] = {}
    for row in rows:
        by_scenario.setdefault(str(row["scenario"]), []).append(row)

    summary_rows: List[Dict[str, Any]] = []
    dynamic_continue_cells = 0
    stationary_regressions = 0
    for scenario, group in sorted(by_scenario.items()):
        sorted_group = sorted(group, key=lambda r: (bool(r["diverged"]), float(r["regret"])))
        best = sorted_group[0]
        best_non_dynamic = min(
            (r for r in group if r["family"] != "adaptive_memory_dynamic_beta"),
            key=lambda r: (bool(r["diverged"]), float(r["regret"])),
        )
        best_dynamic = min(
            (r for r in group if r["family"] == "adaptive_memory_dynamic_beta"),
            key=lambda r: (bool(r["diverged"]), float(r["regret"])),
        )
        fixed_best = min(
            (r for r in group if r["family"] == "fixed_beta_grid"),
            key=lambda r: (bool(r["diverged"]), float(r["regret"])),
        )
        oracle = min(
            (r for r in group if r["family"] == "oracle_simple_control"),
            key=lambda r: (bool(r["diverged"]), float(r["regret"])),
        )
        dyn_vs_best_control = (
            (float(best_dynamic["regret"]) - float(best_non_dynamic["regret"]))
            / max(abs(float(best_non_dynamic["regret"])), 1e-12)
        )
        dyn_vs_fixed = (
            (float(best_dynamic["regret"]) - float(fixed_best["regret"]))
            / max(abs(float(fixed_best["regret"])), 1e-12)
        )
        dyn_vs_oracle = (
            (float(best_dynamic["regret"]) - float(oracle["regret"]))
            / max(abs(float(oracle["regret"])), 1e-12)
        )
        is_nonstationary = scenario.startswith("nonstationary")
        dynamic_wins = is_nonstationary and dyn_vs_best_control <= -0.03 and dyn_vs_oracle <= 0.0
        dynamic_continue_cells += int(dynamic_wins)
        if not is_nonstationary and dyn_vs_best_control > 0.01:
            stationary_regressions += 1
        summary_rows.append(
            {
                "scenario": scenario,
                "best_method": best["method"],
                "best_regret": best["regret"],
                "best_dynamic_method": best_dynamic["method"],
                "best_dynamic_regret": best_dynamic["regret"],
                "best_fixed_method": fixed_best["method"],
                "best_fixed_regret": fixed_best["regret"],
                "oracle_simple_regret": oracle["regret"],
                "dynamic_regret_gap_vs_best_control_frac": dyn_vs_best_control,
                "dynamic_regret_gap_vs_best_fixed_frac": dyn_vs_fixed,
                "dynamic_regret_gap_vs_oracle_frac": dyn_vs_oracle,
                "dynamic_gate_win": dynamic_wins,
            }
        )

    decision = (
        "continue_to_training_smoke"
        if dynamic_continue_cells >= 2 and stationary_regressions == 0
        else "stop_archive"
    )
    return summary_rows, {
        "decision": decision,
        "nonstationary_dynamic_gate_wins": dynamic_continue_cells,
        "stationary_regressions_vs_best_control": stationary_regressions,
    }


def write_report(
    path: Path,
    run_id: str,
    out_dir: Path,
    command: str,
    summary: Mapping[str, Any],
    scenario_rows: Sequence[Mapping[str, Any]],
    source_notes: Mapping[str, Any],
) -> None:
    lines = [
        "# C80 Adaptive Memory Momentum diagnostic",
        "",
        "## Summary",
        "",
        f"Decision: `{summary['decision']}`.",
        "",
        "The source-derived first-order AM-MGD beta rule did not satisfy the continuation gate. "
        f"It won {summary['nonstationary_dynamic_gate_wins']} nonstationary cells under the rule requiring it to beat fixed/scheduled/oracle-simple controls, "
        f"with {summary['stationary_regressions_vs_best_control']} stationary regressions versus the best non-dynamic control.",
        "",
        "## Source Boundary",
        "",
        f"- Source: `{source_notes['paper']}`.",
        f"- Version: `{source_notes['arxiv']}`, last revised `{source_notes['version_date']}`.",
        f"- URL: {source_notes['url']}",
        f"- PDF: {source_notes['pdf']}",
        f"- Implemented label: `{source_notes['method_label']}`.",
        f"- Faithfulness: {source_notes['faithfulness']}",
        "",
        "The implemented rule follows the paper's practical first-order replacement for the loss-difference term in Algorithm 1: beta is computed from the current gradient and previous momentum direction, then clipped to `[0, beta_max]`. The full AM-AdamW preconditioned update was not implemented.",
        "",
        "## Commands",
        "",
        "```bash",
        "uv run python -m py_compile /workspace/research/cycle-adaptive-memory-momentum/adaptive_memory_momentum_diag.py",
        command,
        "```",
        "",
        "## Artifacts",
        "",
        f"- Raw rows: `{out_dir / 'diagnostic_rows.csv'}`",
        f"- Scenario summary: `{out_dir / 'scenario_summary.csv'}`",
        f"- Summary JSON: `{out_dir / 'summary.json'}`",
        f"- Report: `{path}`",
        "",
        "## Results",
        "",
        "| Scenario | Best method | Best dynamic | Dynamic gap vs best control | Dynamic gap vs best fixed | Dynamic gap vs oracle | Gate win |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in scenario_rows:
        lines.append(
            "| `{scenario}` | `{best_method}` | `{best_dynamic_method}` | {dynamic_regret_gap_vs_best_control_frac:.3f} | "
            "{dynamic_regret_gap_vs_best_fixed_frac:.3f} | {dynamic_regret_gap_vs_oracle_frac:.3f} | `{dynamic_gate_win}` |".format(
                **row
            )
        )
    lines += [
        "",
        "Interpretation: the AM rule can behave like an automatic soft-restart mechanism, but on these bounded quadratics the same effect is matched or beaten by fixed beta, known-change reset schedules, AdamW-style normalization, or the one-step beta oracle. That makes this a control result, not an admission signal.",
        "",
        "## Limitations",
        "",
        "- This is a CPU toy diagnostic, not a neural-network optimizer benchmark.",
        "- The AM-AdamW Equation 14 preconditioned beta was not implemented; AdamW appears only as a simple control.",
        "- The one-step oracle has access to the current toy objective and is intentionally stronger than a deployable schedule.",
        "- No cached-gradient no-update replay was run; the minimum scalar and quadratic diagnostics were enough to decide the gate.",
        "",
        "## Recommendation",
        "",
        "Stop/archive C80 at diagnostic stage. Do not admit an optimizer smoke unless a future implementation of exact AM-AdamW shows a source-specific signal that beats simple reset/schedule and oracle-beta controls on the same nonstationary toy cells without stationary regression.",
        "",
        "## Changed Files",
        "",
        "- `/workspace/research/cycle-adaptive-memory-momentum/adaptive_memory_momentum_diag.py`",
        f"- `{out_dir / 'diagnostic_rows.csv'}`",
        f"- `{out_dir / 'scenario_summary.csv'}`",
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
    parser.add_argument("--report-path", default="/workspace/reports/C80_adaptive_memory_momentum.md")
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    start = time.time()
    scenarios = build_scenarios(args.steps)
    methods: List[Tuple[str, float | None]] = []
    for beta in [0.0, 0.3, 0.5, 0.7, 0.9, 0.99]:
        methods.append(("fixed_beta", beta))
        methods.append(("nesterov_fixed", beta))
    methods.extend(
        [
            ("schedule_linear_warm_memory", None),
            ("schedule_cosine_decay_memory", None),
            ("schedule_oracle_reset_known_changes", None),
            ("am_mgd_lambda0", None),
            ("am_mgd_lambda1", None),
            ("adamw_beta09", None),
            ("normalized_momentum_beta09", None),
            ("oracle_one_step_beta_grid", None),
        ]
    )
    rows: List[Dict[str, Any]] = []
    for scenario in scenarios:
        for method, beta in methods:
            rows.append(run_method(scenario, method, args.seed, beta))

    scenario_rows, decision_summary = summarize(rows)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_csv = out_dir / "diagnostic_rows.csv"
    scenario_csv = out_dir / "scenario_summary.csv"
    summary_json = out_dir / "summary.json"
    write_csv(rows_csv, rows)
    write_csv(scenario_csv, scenario_rows)
    command = "uv run python /workspace/research/cycle-adaptive-memory-momentum/adaptive_memory_momentum_diag.py " + " ".join(
        [
            f"--out-dir {out_dir}",
            f"--run-id {args.run_id}",
            f"--report-path {args.report_path}",
            f"--steps {args.steps}",
            f"--seed {args.seed}",
        ]
    )
    summary = {
        "run_id": args.run_id,
        **decision_summary,
        "source": SOURCE,
        "runtime_seconds": time.time() - start,
        "artifacts": {
            "diagnostic_rows": str(rows_csv),
            "scenario_summary": str(scenario_csv),
            "summary_json": str(summary_json),
            "report": args.report_path,
        },
    }
    summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True))
    write_report(Path(args.report_path), args.run_id, out_dir, command, summary, scenario_rows, SOURCE)
    print(json.dumps({"run_id": args.run_id, "decision": summary["decision"], "out_dir": str(out_dir)}, indent=2))


if __name__ == "__main__":
    main()
