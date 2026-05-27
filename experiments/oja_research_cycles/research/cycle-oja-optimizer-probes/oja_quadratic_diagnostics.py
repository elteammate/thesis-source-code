#!/usr/bin/env python3
"""CPU diagnostics for the C2 Oja quadratic optimizer probe.

The script reuses the tiny synthetic quadratic defaults from
``oja_quadratic_probe.py`` and measures whether the Oja variants are acting like
known projected-gradient, Adam, or normalized-momentum baselines.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import resource
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import oja_quadratic_probe as probe


DIAGNOSTIC_VARIANTS = (
    "oja_projected",
    "oja_eigen_precond",
    "oja_projected_sgd_tail",
    "oja_eigen_precond_sgd_tail",
)
EIGEN_VARIANTS = {"oja_eigen_precond", "oja_eigen_precond_sgd_tail"}
SCHEMA = probe.SCHEMA


@dataclass
class SeedDiagnostics:
    optimizer: str
    seed: int
    final_loss: float
    min_loss: float
    nonfinite: bool
    steps_completed: int
    wall_time_sec: float
    mean_cos_sgd_update: float
    mean_cos_adam_update: float
    mean_cos_norm_momentum_update: float
    mean_residual_energy: float
    max_residual_energy: float
    mean_projector_delta: float
    max_projector_delta: float
    projector_changed_frac_gt_1e_6: float
    projector_changed_frac_gt_1e_3: float
    eigenvalue_min: float | None
    eigenvalue_median: float | None
    eigenvalue_max: float | None
    precond_scale_min: float | None
    precond_scale_median: float | None
    precond_scale_max: float | None
    coeff_abs_median: float | None
    precond_coeff_abs_median: float | None
    loglog_slope: float | None
    loglog_intercept: float | None
    loglog_scale_coefficient: float | None
    loglog_points: int


class AdamDirectionTracker:
    """Adam direction state evaluated on a supplied gradient stream."""

    def __init__(self, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1.0e-8) -> None:
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.m: torch.Tensor | None = None
        self.v: torch.Tensor | None = None

    def direction(self, grad: torch.Tensor) -> torch.Tensor:
        if self.m is None or self.v is None:
            self.m = torch.zeros_like(grad)
            self.v = torch.zeros_like(grad)
        self.t += 1
        self.m.mul_(self.beta1).add_(grad, alpha=1.0 - self.beta1)
        self.v.mul_(self.beta2).addcmul_(grad, grad, value=1.0 - self.beta2)
        m_hat = self.m / (1.0 - self.beta1**self.t)
        v_hat = self.v / (1.0 - self.beta2**self.t)
        return m_hat / (v_hat.sqrt() + self.eps)


class NormalizedMomentumTracker:
    """Standard beta=0.9 EMA of gradients, returned as a unit gradient direction."""

    def __init__(self, beta: float = 0.9, eps: float = 1.0e-12) -> None:
        self.beta = beta
        self.eps = eps
        self.m: torch.Tensor | None = None

    def direction(self, grad: torch.Tensor) -> torch.Tensor:
        if self.m is None:
            self.m = torch.zeros_like(grad)
        self.m.mul_(self.beta).add_(grad, alpha=1.0 - self.beta)
        return self.m / self.m.norm().clamp_min(self.eps)


def parse_seeds(text: str) -> tuple[int, ...]:
    return probe.parse_seeds(text)


def cosine(a: torch.Tensor, b: torch.Tensor, eps: float = 1.0e-12) -> float:
    denom = a.norm() * b.norm()
    if float(denom.item()) <= eps:
        return float("nan")
    return float(torch.dot(a, b).div(denom).clamp(-1.0, 1.0).item())


def finite_mean(values: Iterable[float]) -> float:
    vals = [value for value in values if math.isfinite(value)]
    if not vals:
        return float("nan")
    return float(torch.tensor(vals, dtype=torch.float64).mean().item())


def finite_max(values: Iterable[float]) -> float:
    vals = [value for value in values if math.isfinite(value)]
    if not vals:
        return float("nan")
    return max(vals)


def quantile(values: list[float], q: float) -> float | None:
    vals = [value for value in values if math.isfinite(value)]
    if not vals:
        return None
    return float(torch.tensor(vals, dtype=torch.float64).quantile(q).item())


def loglog_fit(xs: list[float], ys: list[float]) -> tuple[float | None, float | None, float | None, int]:
    filtered = [
        (math.log(x), math.log(y))
        for x, y in zip(xs, ys, strict=True)
        if math.isfinite(x) and math.isfinite(y) and x > 1.0e-12 and y > 1.0e-12
    ]
    if len(filtered) < 3:
        return None, None, None, len(filtered)
    x = torch.tensor([pair[0] for pair in filtered], dtype=torch.float64)
    y = torch.tensor([pair[1] for pair in filtered], dtype=torch.float64)
    x_centered = x - x.mean()
    denom = torch.sum(x_centered.square())
    if float(denom.item()) <= 1.0e-20:
        return None, None, None, len(filtered)
    slope = torch.sum(x_centered * (y - y.mean())) / denom
    intercept = y.mean() - slope * x.mean()
    intercept_value = float(intercept.item())
    return float(slope.item()), intercept_value, float(math.exp(intercept_value)), len(filtered)


def state_from_optimizer(opt: object) -> probe.OjaState:
    state = getattr(opt, "state", None)
    if state is None:
        raise TypeError("diagnostic variants must expose an Oja state")
    return state


def run_one_diagnostic(
    name: str,
    spec: probe.OptimizerSpec,
    config: probe.ProbeConfig,
    problem: probe.Problem,
    seed: int,
    logger: probe.JsonlLogger,
) -> SeedDiagnostics:
    theta = torch.zeros_like(problem.theta_star)
    opt = probe.make_optimizer(name, spec, config, seed)
    adam_tracker = AdamDirectionTracker()
    momentum_tracker = NormalizedMomentumTracker(beta=0.9)
    min_loss = float(probe.population_loss(theta, problem).item())
    nonfinite = False
    steps_completed = 0
    start = time.perf_counter()

    cos_sgd: list[float] = []
    cos_adam: list[float] = []
    cos_momentum: list[float] = []
    residual_energy: list[float] = []
    projector_delta: list[float] = []
    eigenvalues: list[float] = []
    precond_scales: list[float] = []
    coeff_abs: list[float] = []
    precond_coeff_abs: list[float] = []
    fit_coeff_abs: list[float] = []
    fit_precond_coeff_abs: list[float] = []

    previous_projector: torch.Tensor | None = None
    for step in range(1, config.steps + 1):
        grad = probe.stochastic_grad(theta, problem.xs[step - 1], problem.ys[step - 1])
        sgd_descent = -grad
        adam_descent = -adam_tracker.direction(grad)
        norm_momentum_descent = -momentum_tracker.direction(grad)

        theta_before = theta
        theta = opt.step(theta, grad)  # type: ignore[attr-defined]
        actual_update = theta - theta_before
        state = state_from_optimizer(opt)
        vectors = state.vectors
        coeff = vectors.T @ grad
        projected_grad = vectors @ coeff
        residual = grad - projected_grad
        grad_norm_sq = float(grad.square().sum().item())
        residual_energy.append(
            float(residual.square().sum().div(max(grad_norm_sq, 1.0e-30)).item())
        )

        projector = vectors @ vectors.T
        if previous_projector is not None:
            denom = math.sqrt(max(2 * config.rank, 1))
            projector_delta.append(float((projector - previous_projector).norm().div(denom).item()))
        previous_projector = projector.detach().clone()

        cos_sgd.append(cosine(actual_update, sgd_descent))
        cos_adam.append(cosine(actual_update, adam_descent))
        cos_momentum.append(cosine(actual_update, norm_momentum_descent))

        if name in EIGEN_VARIANTS:
            lambdas = state.corrected_eigenvalues().detach()
            denom = lambdas.sqrt().clamp_min(state.eps)
            scales = denom.reciprocal()
            precond = coeff.detach() / denom
            eigenvalues.extend(float(value) for value in lambdas.cpu().tolist())
            precond_scales.extend(float(value) for value in scales.cpu().tolist())
            coeff_abs.extend(float(value) for value in coeff.detach().abs().cpu().tolist())
            precond_coeff_abs.extend(float(value) for value in precond.abs().cpu().tolist())
            fit_coeff_abs.extend(float(value) for value in coeff.detach().abs().cpu().tolist())
            fit_precond_coeff_abs.extend(float(value) for value in precond.abs().cpu().tolist())

        if not torch.isfinite(theta).all():
            nonfinite = True
            logger.emit(
                "warning",
                "train",
                step,
                "warning",
                message=f"{name} seed {seed} produced nonfinite theta during diagnostics",
                extra={"optimizer": name, "seed": seed},
            )
            break
        loss = float(probe.population_loss(theta, problem).item())
        if not math.isfinite(loss):
            nonfinite = True
            logger.emit(
                "warning",
                "train",
                step,
                "warning",
                metrics={"loss": loss},
                message=f"{name} seed {seed} produced nonfinite loss during diagnostics",
                extra={"optimizer": name, "seed": seed},
            )
            break
        min_loss = min(min_loss, loss)
        steps_completed = step
        if step % config.log_every == 0 or step == 1 or step == config.steps:
            logger.emit(
                "train_step",
                "train",
                step,
                "running",
                metrics={
                    "loss": loss,
                    "cos_sgd_update": finite_mean(cos_sgd[-config.log_every :]),
                    "cos_adam_update": finite_mean(cos_adam[-config.log_every :]),
                    "cos_norm_momentum_update": finite_mean(cos_momentum[-config.log_every :]),
                    "residual_energy": finite_mean(residual_energy[-config.log_every :]),
                },
                message=f"diagnostics {name} seed={seed}",
                extra={"optimizer": name, "seed": seed},
            )

    final_loss = float(probe.population_loss(theta, problem).item())
    wall = time.perf_counter() - start
    slope, intercept, coefficient, points = loglog_fit(fit_coeff_abs, fit_precond_coeff_abs)
    return SeedDiagnostics(
        optimizer=name,
        seed=seed,
        final_loss=final_loss,
        min_loss=min_loss,
        nonfinite=nonfinite,
        steps_completed=steps_completed,
        wall_time_sec=wall,
        mean_cos_sgd_update=finite_mean(cos_sgd),
        mean_cos_adam_update=finite_mean(cos_adam),
        mean_cos_norm_momentum_update=finite_mean(cos_momentum),
        mean_residual_energy=finite_mean(residual_energy),
        max_residual_energy=finite_max(residual_energy),
        mean_projector_delta=finite_mean(projector_delta),
        max_projector_delta=finite_max(projector_delta),
        projector_changed_frac_gt_1e_6=(
            sum(1 for value in projector_delta if value > 1.0e-6) / len(projector_delta)
            if projector_delta
            else float("nan")
        ),
        projector_changed_frac_gt_1e_3=(
            sum(1 for value in projector_delta if value > 1.0e-3) / len(projector_delta)
            if projector_delta
            else float("nan")
        ),
        eigenvalue_min=quantile(eigenvalues, 0.0),
        eigenvalue_median=quantile(eigenvalues, 0.5),
        eigenvalue_max=quantile(eigenvalues, 1.0),
        precond_scale_min=quantile(precond_scales, 0.0),
        precond_scale_median=quantile(precond_scales, 0.5),
        precond_scale_max=quantile(precond_scales, 1.0),
        coeff_abs_median=quantile(coeff_abs, 0.5),
        precond_coeff_abs_median=quantile(precond_coeff_abs, 0.5),
        loglog_slope=slope,
        loglog_intercept=intercept,
        loglog_scale_coefficient=coefficient,
        loglog_points=points,
    )


def summarize(rows: list[SeedDiagnostics]) -> list[dict[str, object]]:
    grouped: dict[str, list[SeedDiagnostics]] = {}
    for row in rows:
        grouped.setdefault(row.optimizer, []).append(row)
    summary: list[dict[str, object]] = []
    for name, items in sorted(grouped.items()):
        entry: dict[str, object] = {
            "optimizer": name,
            "seeds": len(items),
            "final_loss_mean": finite_mean(row.final_loss for row in items),
            "wall_time_sec_mean": finite_mean(row.wall_time_sec for row in items),
            "mean_cos_sgd_update": finite_mean(row.mean_cos_sgd_update for row in items),
            "mean_cos_adam_update": finite_mean(row.mean_cos_adam_update for row in items),
            "mean_cos_norm_momentum_update": finite_mean(
                row.mean_cos_norm_momentum_update for row in items
            ),
            "mean_residual_energy": finite_mean(row.mean_residual_energy for row in items),
            "max_residual_energy": finite_max(row.max_residual_energy for row in items),
            "mean_projector_delta": finite_mean(row.mean_projector_delta for row in items),
            "projector_changed_frac_gt_1e_6": finite_mean(
                row.projector_changed_frac_gt_1e_6 for row in items
            ),
            "projector_changed_frac_gt_1e_3": finite_mean(
                row.projector_changed_frac_gt_1e_3 for row in items
            ),
            "nonfinite_runs": sum(1 for row in items if row.nonfinite),
        }
        if name in EIGEN_VARIANTS:
            entry.update(
                {
                    "eigenvalue_min": quantile(
                        [row.eigenvalue_min for row in items if row.eigenvalue_min is not None],
                        0.0,
                    ),
                    "eigenvalue_median": quantile(
                        [
                            row.eigenvalue_median
                            for row in items
                            if row.eigenvalue_median is not None
                        ],
                        0.5,
                    ),
                    "eigenvalue_max": quantile(
                        [row.eigenvalue_max for row in items if row.eigenvalue_max is not None],
                        1.0,
                    ),
                    "precond_scale_min": quantile(
                        [
                            row.precond_scale_min
                            for row in items
                            if row.precond_scale_min is not None
                        ],
                        0.0,
                    ),
                    "precond_scale_median": quantile(
                        [
                            row.precond_scale_median
                            for row in items
                            if row.precond_scale_median is not None
                        ],
                        0.5,
                    ),
                    "precond_scale_max": quantile(
                        [
                            row.precond_scale_max
                            for row in items
                            if row.precond_scale_max is not None
                        ],
                        1.0,
                    ),
                    "coeff_abs_median": quantile(
                        [row.coeff_abs_median for row in items if row.coeff_abs_median is not None],
                        0.5,
                    ),
                    "precond_coeff_abs_median": quantile(
                        [
                            row.precond_coeff_abs_median
                            for row in items
                            if row.precond_coeff_abs_median is not None
                        ],
                        0.5,
                    ),
                    "loglog_slope_mean": finite_mean(
                        row.loglog_slope for row in items if row.loglog_slope is not None
                    ),
                    "loglog_scale_coefficient_mean": finite_mean(
                        row.loglog_scale_coefficient
                        for row in items
                        if row.loglog_scale_coefficient is not None
                    ),
                    "loglog_points_total": sum(row.loglog_points for row in items),
                }
            )
        summary.append(entry)
    return summary


def direction_table(summary: list[dict[str, object]]) -> str:
    lines = [
        "| Oja variant | Cos vs SGD update | Cos vs Adam update | Cos vs normalized momentum | Residual energy mean | Residual energy max |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary:
        lines.append(
            "| {optimizer} | {sgd:.4f} | {adam:.4f} | {mom:.4f} | {res:.4f} | {max_res:.4f} |".format(
                optimizer=row["optimizer"],
                sgd=float(row["mean_cos_sgd_update"]),
                adam=float(row["mean_cos_adam_update"]),
                mom=float(row["mean_cos_norm_momentum_update"]),
                res=float(row["mean_residual_energy"]),
                max_res=float(row["max_residual_energy"]),
            )
        )
    return "\n".join(lines)


def projector_table(summary: list[dict[str, object]]) -> str:
    lines = [
        "| Oja variant | Mean projector delta | Changed >1e-6 | Changed >1e-3 | Mean wall time (s/seed) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in summary:
        lines.append(
            "| {optimizer} | {delta:.6f} | {frac_small:.3f} | {frac_large:.3f} | {wall:.4f} |".format(
                optimizer=row["optimizer"],
                delta=float(row["mean_projector_delta"]),
                frac_small=float(row["projector_changed_frac_gt_1e_6"]),
                frac_large=float(row["projector_changed_frac_gt_1e_3"]),
                wall=float(row["wall_time_sec_mean"]),
            )
        )
    return "\n".join(lines)


def eigen_table(summary: list[dict[str, object]]) -> str:
    lines = [
        "| Oja eigen variant | Corrected eigenvalue min/median/max | Scale min/median/max | Median |coeff| -> |coeff/sqrt(lambda)| | Log-log slope |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in summary:
        if row["optimizer"] not in EIGEN_VARIANTS:
            continue
        lines.append(
            "| {optimizer} | {emin:.4g} / {emed:.4g} / {emax:.4g} | {smin:.4g} / {smed:.4g} / {smax:.4g} | {cmed:.4g} -> {pcmed:.4g} | {slope:.4f} |".format(
                optimizer=row["optimizer"],
                emin=float(row["eigenvalue_min"]),
                emed=float(row["eigenvalue_median"]),
                emax=float(row["eigenvalue_max"]),
                smin=float(row["precond_scale_min"]),
                smed=float(row["precond_scale_median"]),
                smax=float(row["precond_scale_max"]),
                cmed=float(row["coeff_abs_median"]),
                pcmed=float(row["precond_coeff_abs_median"]),
                slope=float(row["loglog_slope_mean"]),
            )
        )
    return "\n".join(lines)


def recommendation(summary: list[dict[str, object]]) -> tuple[str, str]:
    projected_tail = next(row for row in summary if row["optimizer"] == "oja_projected_sgd_tail")
    projected = next(row for row in summary if row["optimizer"] == "oja_projected")
    eigen_tail = next(row for row in summary if row["optimizer"] == "oja_eigen_precond_sgd_tail")
    tail_sgd_cos = float(projected_tail["mean_cos_sgd_update"])
    tail_residual = float(projected_tail["mean_residual_energy"])
    projected_residual = float(projected["mean_residual_energy"])
    eigen_slope = float(eigen_tail["loglog_slope_mean"])
    wall_ratio_note = "previous tail run was 7.59x-9.21x Adam, above the <=1.5x promotion path"

    reasons = []
    if tail_sgd_cos > 0.95:
        reasons.append(
            f"projected tail update is highly aligned with SGD at mean cosine {tail_sgd_cos:.4f}"
        )
    elif tail_sgd_cos > float(projected["mean_cos_sgd_update"]):
        reasons.append(
            f"projected tail update is more SGD-aligned than pure projection ({tail_sgd_cos:.4f} vs {float(projected['mean_cos_sgd_update']):.4f}) because it includes an explicit residual step"
        )
    if tail_residual > 0.5:
        reasons.append(
            f"projected tail still leaves high mean residual energy outside the Oja subspace ({tail_residual:.4f}, pure projection {projected_residual:.4f})"
        )
    if eigen_slope > 0.9:
        reasons.append(
            f"eigen tail log-log slope {eigen_slope:.4f} is close to linear coefficient scaling, not a distinct exponent"
        )
    reasons.append(wall_ratio_note)
    return "revise", "; ".join(reasons)


def write_report(
    report_path: Path,
    metrics_path: Path,
    log_path: Path,
    run_id: str,
    config: probe.ProbeConfig,
    summary: list[dict[str, object]],
    total_wall: float,
    peak_rss_mb: float,
    command: str,
) -> None:
    decision, decision_reason = recommendation(summary)
    text = f"""# C2 Optimizer Probe Diagnostics

## Summary
This CPU diagnostic pass reused the existing synthetic quadratic defaults and Oja optimizer variants. It compares each Oja variant's actual parameter displacement against same-trajectory baseline descent directions: SGD `-grad`, Adam `-(m_hat / (sqrt(v_hat) + eps))`, and normalized momentum `-m / ||m||` where `m = 0.9*m + 0.1*grad`. Recommendation: **{decision}**, not promote. {decision_reason}.

## Method
- Run ID: `{run_id}`
- Script: `/workspace/research/cycle-oja-optimizer-probes/oja_quadratic_diagnostics.py`
- Metrics artifact: `{metrics_path}`
- JSONL log: `{log_path}`
- Device and dtype: `{config.device}`, `{config.dtype}`
- Problem: vector dimension `{config.dim}`, Oja rank `{config.rank}`, `{config.steps}` steps, batch size `{config.batch_size}`, seeds `{','.join(str(seed) for seed in config.seeds)}`
- Total wall time: `{total_wall:.3f}` seconds
- Peak resident memory from `resource.getrusage`: `{peak_rss_mb:.1f}` MB

Command run:

```bash
{command}
```

The Adam and normalized-momentum baselines are diagnostic states evaluated on each Oja variant's own gradient stream. This isolates update-rule direction at the same parameter point; it is not a separate Adam trajectory comparison.

## Direction And Residual Diagnostics
{direction_table(summary)}

Residual energy is `||grad - P grad||^2 / ||grad||^2` after the Oja state update for that step, matching the state used by the variant's actual update.

## Eigen And Preconditioning Diagnostics
{eigen_table(summary)}

The log-log slope fits `log(|coeff / sqrt(lambda)|)` against `log(|coeff|)` across rank components and steps. It is a rough diagnostic only: the fitted relation mixes time-varying Oja vectors, changing corrected eigenvalues, and coefficients from a nonstationary optimizer trajectory.

## Projector Timing Diagnostics
{projector_table(summary)}

C2 maintains a continuous online projector: every Oja variant calls `OjaState.update` on every optimizer step, updates `V <- qr(V + eta * g * (V^T g)^T)`, and then uses the post-update projector in the same step. The measured projector deltas show the state changes on essentially every step at the `1e-6` threshold. This differs mechanically from periodic SVD or recomputed projector baselines such as GaLore-like timing, but it is still a projected-gradient method until diagnostics show useful behavior beyond known projector-plus-residual baselines. No novelty claim follows from this run.

## Analysis
- `oja_projected_sgd_tail` has very high cosine with SGD and much lower residual energy than pure projection because its actual update includes an explicit residual-gradient term. This supports treating the useful tail result as a projected-gradient plus SGD residual baseline unless a later diagnostic separates the Oja component's contribution.
- Pure `oja_projected` keeps substantial residual energy outside the tracked rank-`{config.rank}` subspace, which explains why the prior tail fallback helped loss on this quadratic.
- Eigen variants use corrected eigenvalues and per-component `1/sqrt(lambda)` scales. The simple slope should not be read as a rigorous exponent; it is a quick degeneracy check for whether preconditioning is behaving like a qualitatively different transformation.
- Prior C2 wall-time evidence remains binding: tail variants were `7.59x` to `9.21x` Adam on this CPU probe, far from the requested plausible path to `<=1.5x` Adam.

## Limitations
- This is a toy CPU vector-parameter diagnostic, not neural training.
- Baseline directions are evaluated on Oja trajectories, so they answer local update similarity, not end-to-end optimizer trajectory equivalence.
- Learning rates and Oja rank are inherited from the previous probe rather than retuned.
- Projector timing is measured by subspace delta, not by profiler attribution or optimized fused kernels.

## Next Gate Recommendation
**Revise.** Do not promote neural projected-gradient training from C2 yet. The next useful revision would either isolate the Oja low-rank component against an explicit projected-gradient plus SGD-residual baseline at equal wall time, or produce an implementation sketch showing how continuous Oja updates could plausibly approach `<=1.5x` Adam wall time. Without that, the current evidence is compatible with a known projector/residual baseline plus expensive per-step QR.
"""
    report_path.write_text(text, encoding="utf-8")


def append_main_report_link(main_report: Path, focused_report: Path, run_id: str) -> None:
    marker = f"- Diagnostic report `{focused_report}` from run `{run_id}`."
    existing = main_report.read_text(encoding="utf-8") if main_report.exists() else ""
    if marker in existing:
        return
    addition = (
        "\n\n## Diagnostic Pass Update\n"
        f"{marker}\n"
        "- Gate recommendation after diagnostics: revise; do not promote neural training yet.\n"
    )
    main_report.write_text(existing.rstrip() + addition + "\n", encoding="utf-8")


def self_test() -> None:
    config = probe.ProbeConfig(steps=5, batch_size=8, seeds=(0,))
    logger = probe.JsonlLogger(
        Path("/workspace/logs/C2_diagnostic_selftest.jsonl"),
        "C2_diagnostic_selftest",
        config,
    )
    problem = probe.make_problem(config, seed=0)
    spec = probe.optimizer_specs(config)["oja_projected"]
    result = run_one_diagnostic("oja_projected", spec, config, problem, 0, logger)
    if result.steps_completed != config.steps:
        raise AssertionError("diagnostic self-test did not complete all steps")
    if not math.isfinite(result.mean_residual_energy):
        raise AssertionError("residual energy diagnostic is nonfinite")
    if result.mean_residual_energy < -1.0e-7:
        raise AssertionError("residual energy must be nonnegative")
    if not (-1.0001 <= result.mean_cos_sgd_update <= 1.0001):
        raise AssertionError("cosine diagnostic outside valid range")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--steps", type=int, default=probe.ProbeConfig.steps)
    parser.add_argument("--batch-size", type=int, default=probe.ProbeConfig.batch_size)
    parser.add_argument("--dim", type=int, default=probe.ProbeConfig.dim)
    parser.add_argument("--rank", type=int, default=probe.ProbeConfig.rank)
    parser.add_argument("--seeds", type=parse_seeds, default=probe.ProbeConfig.seeds)
    parser.add_argument("--threshold", type=float, default=probe.ProbeConfig.threshold)
    parser.add_argument("--write-report", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()

    config = probe.ProbeConfig(
        dim=args.dim,
        rank=args.rank,
        steps=args.steps,
        batch_size=args.batch_size,
        seeds=args.seeds,
        threshold=args.threshold,
    )
    if config.device != "cpu":
        raise ValueError("This C2 diagnostic pass is intentionally CPU-only")

    run_id = args.run_id or f"C2_optimizer_diagnostics_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    log_path = Path(f"/workspace/logs/C2_{run_id}.jsonl")
    metrics_path = SCRIPT_DIR / f"{run_id}_metrics.json"
    report_path = SCRIPT_DIR / f"{run_id}_report.md"
    main_report_path = Path("/workspace/reports/C2_optimizer_probes.md")
    logger = probe.JsonlLogger(log_path, run_id, config)

    logger.emit(
        "run_start",
        "setup",
        0,
        "starting",
        message="starting C2 Oja quadratic diagnostics",
        extra={
            "config": {
                **asdict(config),
                "diagnostic_variants": DIAGNOSTIC_VARIANTS,
                "torch_version": torch.__version__,
                "python": platform.python_version(),
                "platform": platform.platform(),
            }
        },
    )

    specs = probe.optimizer_specs(config)
    rows: list[SeedDiagnostics] = []
    total_start = time.perf_counter()
    stopped_for_budget = False
    for seed in config.seeds:
        problem = probe.make_problem(config, seed)
        for name in DIAGNOSTIC_VARIANTS:
            result = run_one_diagnostic(name, specs[name], config, problem, seed, logger)
            rows.append(result)
            logger.emit(
                "eval",
                "eval",
                result.steps_completed,
                "ok",
                metrics={
                    "final_loss": result.final_loss,
                    "mean_cos_sgd_update": result.mean_cos_sgd_update,
                    "mean_residual_energy": result.mean_residual_energy,
                    "wall_time_sec": result.wall_time_sec,
                },
                message=f"completed diagnostics {name} seed={seed}",
                extra={"optimizer": name, "seed": seed, "nonfinite": result.nonfinite},
            )
            elapsed = time.perf_counter() - total_start
            if elapsed > config.max_wall_time_sec:
                stopped_for_budget = True
                logger.emit(
                    "warning",
                    "train",
                    result.steps_completed,
                    "stopped",
                    metrics={"wall_time_sec": elapsed},
                    message="stopping because C2 diagnostic wall-time budget was exceeded",
                )
                break
        if stopped_for_budget:
            break

    total_wall = time.perf_counter() - total_start
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    summary = summarize(rows)
    command = (
        "uv run --with torch python "
        "/workspace/research/cycle-oja-optimizer-probes/oja_quadratic_diagnostics.py "
        f"--run-id {run_id} --write-report"
    )
    metrics = {
        "run_id": run_id,
        "config": asdict(config),
        "diagnostic_variants": DIAGNOSTIC_VARIANTS,
        "summary": summary,
        "per_seed": [asdict(row) for row in rows],
        "artifacts": {
            "log_path": str(log_path),
            "metrics_path": str(metrics_path),
            "report_path": str(report_path) if args.write_report else None,
            "main_report_path": str(main_report_path) if args.write_report else None,
        },
        "environment": {
            "torch_version": torch.__version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cuda_available": torch.cuda.is_available(),
            "device_used": config.device,
            "peak_rss_mb": peak_rss_mb,
            "total_wall_time_sec": total_wall,
            "pid": os.getpid(),
        },
        "stopped_for_budget": stopped_for_budget,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if args.write_report:
        write_report(report_path, metrics_path, log_path, run_id, config, summary, total_wall, peak_rss_mb, command)
        append_main_report_link(main_report_path, report_path, run_id)

    logger.emit(
        "run_end",
        "done",
        config.steps,
        "completed" if not stopped_for_budget else "stopped",
        metrics={"wall_time_sec": total_wall, "peak_rss_mb": peak_rss_mb},
        message="completed C2 Oja quadratic diagnostics",
        extra={"artifacts": metrics["artifacts"], "summary": summary},
    )

    print(direction_table(summary))
    print()
    print(eigen_table(summary))
    print()
    print(projector_table(summary))
    decision, reason = recommendation(summary)
    print(f"recommendation={decision}: {reason}")
    print(f"run_id={run_id}")
    print(f"metrics_path={metrics_path}")
    print(f"log_path={log_path}")
    if args.write_report:
        print(f"report_path={report_path}")
        print(f"main_report_path={main_report_path}")
    print(f"total_wall_time_sec={total_wall:.3f}")
    print(f"peak_rss_mb={peak_rss_mb:.1f}")


if __name__ == "__main__":
    main()
