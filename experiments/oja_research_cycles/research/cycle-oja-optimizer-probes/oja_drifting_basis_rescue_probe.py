#!/usr/bin/env python3
"""Tiny drifting-basis quadratic rescue probe for C2 optimizer-probes.

The stationary projector-residual comparator is already stopped as an optimizer
candidate. This companion script asks one narrower question: whether continuous
Oja adapts to a nonstationary top subspace faster than stale, periodic, or
rolling explicit projectors on the same small CPU quadratic scale.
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
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import torch


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import oja_quadratic_probe as probe


SCHEMA = probe.SCHEMA
DRIFT_VARIANTS = (
    "adam",
    "sgd",
    "oja_projected_sgd_tail",
    "frozen_projector_sgd_tail",
    "stale_oracle_projector_sgd_tail",
    "periodic_svd_projector_sgd_tail",
    "rolling_svd_projector_sgd_tail",
    "fresh_oracle_projector_sgd_tail",
)
ADAPTATION_BASELINES = (
    "frozen_projector_sgd_tail",
    "stale_oracle_projector_sgd_tail",
    "periodic_svd_projector_sgd_tail",
)


@dataclass(frozen=True)
class DriftConfig:
    dim: int = 64
    rank: int = 4
    steps: int = 800
    shift_step: int = 400
    batch_size: int = 128
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    threshold: float = 1.0e-3
    recovery_threshold: float = 0.1
    noise_std: float = 0.05
    eig_max: float = 80.0
    eig_min: float = 0.2
    dtype: str = "float32"
    device: str = "cpu"
    log_every: int = 100
    max_wall_time_sec: float = 600.0
    oja_lr: float = 0.08
    oja_beta: float = 0.98
    oja_eps: float = 1.0e-8


@dataclass(frozen=True)
class Phase:
    basis: torch.Tensor
    eigvals: torch.Tensor
    theta_star: torch.Tensor


@dataclass(frozen=True)
class DriftProblem:
    pre: Phase
    post: Phase
    xs: torch.Tensor
    ys: torch.Tensor


@dataclass
class DriftResult:
    optimizer: str
    seed: int
    final_loss: float
    loss_at_shift: float
    post_shift_auc: float
    post_shift_mean_loss: float
    post_shift_min_loss: float
    adaptation_lag_steps: int | None
    post_shift_threshold_hit: bool
    steps_completed: int
    wall_time_sec: float
    mean_update_cos_to_oja_post: float | None
    mean_update_cos_to_oja_all: float | None
    projector_alignment_pre_mean: float | None
    projector_alignment_post_mean: float | None
    projector_alignment_final: float | None
    projector_refreshes: int
    projector_refresh_wall_sec: float
    diagnostic_oja_wall_sec: float
    nonfinite: bool


def parse_seeds(text: str) -> tuple[int, ...]:
    return probe.parse_seeds(text)


def finite_values(values: Iterable[float | None]) -> list[float]:
    return [float(value) for value in values if value is not None and math.isfinite(float(value))]


def finite_mean(values: Iterable[float | None]) -> float | None:
    vals = finite_values(values)
    if not vals:
        return None
    return float(torch.tensor(vals, dtype=torch.float64).mean().item())


def finite_std(values: Iterable[float]) -> float:
    vals = finite_values(values)
    if not vals:
        return float("nan")
    return float(torch.tensor(vals, dtype=torch.float64).std(unbiased=False).item())


def finite_median(values: Iterable[float | int | None]) -> float | None:
    vals = finite_values(float(value) if value is not None else None for value in values)
    if not vals:
        return None
    return float(torch.tensor(vals, dtype=torch.float64).median().item())


def cosine(a: torch.Tensor, b: torch.Tensor, eps: float = 1.0e-12) -> float:
    denom = a.norm() * b.norm()
    if float(denom.item()) <= eps:
        return float("nan")
    return float(torch.dot(a, b).div(denom).clamp(-1.0, 1.0).item())


def subspace_alignment(vectors: torch.Tensor, true_topk: torch.Tensor) -> float:
    rank = true_topk.shape[1]
    overlap = vectors.T @ true_topk
    return float(overlap.square().sum().div(rank).clamp(0.0, 1.0).item())


def random_orthonormal(dim: int, rank: int, dtype: torch.dtype, device: torch.device, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    matrix = torch.randn(dim, rank, generator=gen, dtype=dtype).to(device)
    vectors, _ = torch.linalg.qr(matrix, mode="reduced")
    return vectors


def make_drift_problem(config: DriftConfig, seed: int) -> DriftProblem:
    dtype = getattr(torch, config.dtype)
    device = torch.device(config.device)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    random_matrix = torch.randn(config.dim, config.dim, generator=gen, dtype=dtype)
    basis_pre, _ = torch.linalg.qr(random_matrix)
    basis_pre = basis_pre.to(device)
    if 2 * config.rank > config.dim:
        raise ValueError("drifting-basis switch needs 2 * rank <= dim")
    basis_post = torch.cat(
        [
            basis_pre[:, config.rank : 2 * config.rank],
            basis_pre[:, : config.rank],
            basis_pre[:, 2 * config.rank :],
        ],
        dim=1,
    ).contiguous()

    top = torch.linspace(config.eig_max, 8.0, config.rank, dtype=dtype)
    tail = torch.logspace(
        math.log10(config.eig_min),
        math.log10(1.0),
        config.dim - config.rank,
        dtype=dtype,
    )
    eigvals = torch.cat([top, tail]).to(device)

    coeff = torch.zeros(config.dim, dtype=dtype, device=device)
    coeff[: config.rank] = torch.linspace(1.0, 0.4, config.rank, dtype=dtype, device=device)
    pre = Phase(basis=basis_pre, eigvals=eigvals, theta_star=basis_pre @ coeff)
    post = Phase(basis=basis_post, eigvals=eigvals, theta_star=basis_post @ coeff)

    xs = torch.empty(config.steps, config.batch_size, config.dim, dtype=dtype, device=device)
    ys = torch.empty(config.steps, config.batch_size, dtype=dtype, device=device)
    for idx in range(config.steps):
        phase = pre if idx < config.shift_step else post
        z = torch.randn(config.batch_size, config.dim, generator=gen, dtype=dtype, device=device)
        x = (z * phase.eigvals.sqrt()) @ phase.basis.T
        noise = config.noise_std * torch.randn(config.batch_size, generator=gen, dtype=dtype, device=device)
        y = x @ phase.theta_star + noise
        xs[idx] = x
        ys[idx] = y
    return DriftProblem(pre=pre, post=post, xs=xs, ys=ys)


def phase_for_step(problem: DriftProblem, config: DriftConfig, step: int) -> Phase:
    return problem.pre if step <= config.shift_step else problem.post


def population_loss(theta: torch.Tensor, phase: Phase) -> torch.Tensor:
    delta_in_basis = phase.basis.T @ (theta - phase.theta_star)
    return 0.5 * torch.sum(phase.eigvals * delta_in_basis.square())


def projected_tail_update(
    grad: torch.Tensor,
    vectors: torch.Tensor,
    lr: float,
    tail_lr: float,
) -> torch.Tensor:
    coeff = vectors.T @ grad
    projected = vectors @ coeff
    residual = grad - projected
    return -lr * projected - tail_lr * residual


def oja_tail_update_for_grad(
    grad: torch.Tensor,
    state: probe.OjaState,
    lr: float,
    tail_lr: float,
) -> torch.Tensor:
    state.update(grad)
    return projected_tail_update(grad, state.vectors, lr, tail_lr)


class RecentGradientSvdProjector:
    def __init__(
        self,
        dim: int,
        rank: int,
        dtype: torch.dtype,
        device: torch.device,
        seed: int,
        window_size: int,
        period: int,
        rolling: bool,
    ) -> None:
        self.rank = rank
        self.window_size = window_size
        self.period = period
        self.rolling = rolling
        self.vectors = random_orthonormal(dim, rank, dtype, device, seed)
        self.buffer: deque[torch.Tensor] = deque(maxlen=window_size)
        self.refreshes = 0
        self.refresh_wall_sec = 0.0

    def observe_and_maybe_refresh(self, grad: torch.Tensor, step: int) -> None:
        self.buffer.append(grad.detach().clone())
        if len(self.buffer) < self.rank:
            return
        should_refresh = self.rolling or self.refreshes == 0 or step % self.period == 0
        if not should_refresh:
            return
        start = time.perf_counter()
        try:
            gradients = torch.stack(tuple(self.buffer), dim=0)
            _, _, vh = torch.linalg.svd(gradients, full_matrices=False)
            vectors = vh[: self.rank].T.contiguous()
            if vectors.shape[1] < self.rank:
                return
            self.vectors, _ = torch.linalg.qr(vectors, mode="reduced")
            self.refreshes += 1
        finally:
            self.refresh_wall_sec += time.perf_counter() - start


def make_reference_optimizer(name: str, config: DriftConfig) -> object:
    if name == "sgd":
        return probe.SgdVector(0.015)
    if name == "adam":
        return probe.AdamVector(0.08)
    raise ValueError(f"unknown reference optimizer {name}")


def make_oja_state(config: DriftConfig, seed: int) -> probe.OjaState:
    dtype = getattr(torch, config.dtype)
    device = torch.device(config.device)
    return probe.OjaState(
        dim=config.dim,
        rank=config.rank,
        dtype=dtype,
        device=device,
        seed=10_000 + seed,
        oja_lr=config.oja_lr,
        beta=config.oja_beta,
        eps=config.oja_eps,
    )


def run_one_variant(
    name: str,
    config: DriftConfig,
    problem: DriftProblem,
    seed: int,
    logger: probe.JsonlLogger,
    *,
    periodic_window: int,
    periodic_period: int,
    rolling_window: int,
) -> DriftResult:
    dtype = getattr(torch, config.dtype)
    device = torch.device(config.device)
    lr = 0.012
    tail_lr = 0.003
    theta = torch.zeros_like(problem.pre.theta_star)
    opt: object | None = None
    oja_state: probe.OjaState | None = None
    fixed_vectors: torch.Tensor | None = None
    svd_projector: RecentGradientSvdProjector | None = None
    shadow_oja: probe.OjaState | None = None

    if name in {"adam", "sgd"}:
        opt = make_reference_optimizer(name, config)
    elif name == "oja_projected_sgd_tail":
        oja_state = make_oja_state(config, seed)
    elif name == "frozen_projector_sgd_tail":
        fixed_vectors = random_orthonormal(config.dim, config.rank, dtype, device, 20_000 + seed)
        shadow_oja = make_oja_state(config, seed)
    elif name == "stale_oracle_projector_sgd_tail":
        fixed_vectors = problem.pre.basis[:, : config.rank].contiguous()
        shadow_oja = make_oja_state(config, seed)
    elif name == "fresh_oracle_projector_sgd_tail":
        shadow_oja = make_oja_state(config, seed)
    elif name == "periodic_svd_projector_sgd_tail":
        svd_projector = RecentGradientSvdProjector(
            config.dim,
            config.rank,
            dtype,
            device,
            30_000 + seed,
            window_size=periodic_window,
            period=periodic_period,
            rolling=False,
        )
        shadow_oja = make_oja_state(config, seed)
    elif name == "rolling_svd_projector_sgd_tail":
        svd_projector = RecentGradientSvdProjector(
            config.dim,
            config.rank,
            dtype,
            device,
            40_000 + seed,
            window_size=rolling_window,
            period=1,
            rolling=True,
        )
        shadow_oja = make_oja_state(config, seed)
    else:
        raise ValueError(f"unknown drifting-basis variant {name}")

    update_cos_all: list[float] = []
    update_cos_post: list[float] = []
    align_pre: list[float] = []
    align_post: list[float] = []
    post_losses: list[float] = []
    loss_at_shift = float(population_loss(theta, problem.pre).item())
    adaptation_lag_steps: int | None = None
    nonfinite = False
    steps_completed = 0
    diagnostic_oja_wall_sec = 0.0
    final_projector: torch.Tensor | None = None
    start = time.perf_counter()

    for step in range(1, config.steps + 1):
        phase = phase_for_step(problem, config, step)
        grad = probe.stochastic_grad(theta, problem.xs[step - 1], problem.ys[step - 1])
        theta_before = theta
        update: torch.Tensor
        active_vectors: torch.Tensor | None = None

        if name in {"adam", "sgd"}:
            if opt is None:
                raise RuntimeError("reference optimizer was not initialized")
            theta = opt.step(theta, grad)  # type: ignore[attr-defined]
            update = theta - theta_before
        elif name == "oja_projected_sgd_tail":
            if oja_state is None:
                raise RuntimeError("Oja state was not initialized")
            oja_state.update(grad)
            active_vectors = oja_state.vectors
            update = projected_tail_update(grad, active_vectors, lr, tail_lr)
            theta = theta + update
            update_cos_all.append(1.0)
            if step > config.shift_step:
                update_cos_post.append(1.0)
        else:
            if name == "fresh_oracle_projector_sgd_tail":
                active_vectors = phase.basis[:, : config.rank].contiguous()
            elif svd_projector is not None:
                svd_projector.observe_and_maybe_refresh(grad, step)
                active_vectors = svd_projector.vectors
            else:
                active_vectors = fixed_vectors
            if active_vectors is None:
                raise RuntimeError("projector vectors missing")
            update = projected_tail_update(grad, active_vectors, lr, tail_lr)
            theta = theta + update
            if shadow_oja is None:
                raise RuntimeError("shadow Oja state was not initialized")
            diagnostic_start = time.perf_counter()
            oja_update = oja_tail_update_for_grad(grad, shadow_oja, lr, tail_lr)
            diagnostic_oja_wall_sec += time.perf_counter() - diagnostic_start
            cos_value = cosine(update, oja_update)
            update_cos_all.append(cos_value)
            if step > config.shift_step:
                update_cos_post.append(cos_value)

        if active_vectors is not None:
            current_align = subspace_alignment(active_vectors, phase.basis[:, : config.rank])
            final_projector = active_vectors
            if step <= config.shift_step:
                align_pre.append(current_align)
            else:
                align_post.append(current_align)

        if not torch.isfinite(theta).all():
            nonfinite = True
            logger.emit(
                "warning",
                "train",
                step,
                "warning",
                message=f"{name} seed {seed} produced nonfinite theta",
                extra={"optimizer": name, "seed": seed},
            )
            break

        current_phase = problem.pre if step <= config.shift_step else problem.post
        loss = float(population_loss(theta, current_phase).item())
        if step == config.shift_step:
            loss_at_shift = loss
        if step > config.shift_step:
            post_losses.append(loss)
            if adaptation_lag_steps is None and loss <= config.recovery_threshold:
                adaptation_lag_steps = step - config.shift_step
        if not math.isfinite(loss):
            nonfinite = True
            logger.emit(
                "warning",
                "train",
                step,
                "warning",
                metrics={"loss": loss},
                message=f"{name} seed {seed} produced nonfinite loss",
                extra={"optimizer": name, "seed": seed},
            )
            break

        steps_completed = step
        if step % config.log_every == 0 or step in {1, config.shift_step, config.shift_step + 1, config.steps}:
            logger.emit(
                "train_step",
                "train",
                step,
                "running",
                metrics={
                    "loss": loss,
                    "lr": 0.08 if name == "adam" else (0.015 if name == "sgd" else lr),
                    "tail_lr": tail_lr if name not in {"adam", "sgd"} else 0.0,
                    "update_cos_to_oja_post": finite_mean(update_cos_post),
                    "projector_alignment": subspace_alignment(active_vectors, phase.basis[:, : config.rank])
                    if active_vectors is not None
                    else None,
                },
                message=f"drifting-basis {name} seed={seed}",
                extra={"optimizer": name, "seed": seed},
            )

    raw_wall = time.perf_counter() - start
    wall = max(raw_wall - diagnostic_oja_wall_sec, 0.0)
    final_loss = float(population_loss(theta, problem.post).item())
    post_shift_auc = float(sum(post_losses))
    post_shift_mean = post_shift_auc / max(len(post_losses), 1)
    post_shift_min = min(post_losses) if post_losses else final_loss
    refreshes = svd_projector.refreshes if svd_projector is not None else 0
    refresh_wall = svd_projector.refresh_wall_sec if svd_projector is not None else 0.0
    final_alignment = (
        subspace_alignment(final_projector, problem.post.basis[:, : config.rank])
        if final_projector is not None
        else None
    )
    return DriftResult(
        optimizer=name,
        seed=seed,
        final_loss=final_loss,
        loss_at_shift=loss_at_shift,
        post_shift_auc=post_shift_auc,
        post_shift_mean_loss=post_shift_mean,
        post_shift_min_loss=post_shift_min,
        adaptation_lag_steps=adaptation_lag_steps,
        post_shift_threshold_hit=adaptation_lag_steps is not None,
        steps_completed=steps_completed,
        wall_time_sec=wall,
        mean_update_cos_to_oja_post=finite_mean(update_cos_post),
        mean_update_cos_to_oja_all=finite_mean(update_cos_all),
        projector_alignment_pre_mean=finite_mean(align_pre),
        projector_alignment_post_mean=finite_mean(align_post),
        projector_alignment_final=final_alignment,
        projector_refreshes=refreshes,
        projector_refresh_wall_sec=refresh_wall,
        diagnostic_oja_wall_sec=diagnostic_oja_wall_sec,
        nonfinite=nonfinite,
    )


def summarize(rows: list[DriftResult]) -> list[dict[str, object]]:
    grouped: dict[str, list[DriftResult]] = {}
    for row in rows:
        grouped.setdefault(row.optimizer, []).append(row)
    summary: list[dict[str, object]] = []
    for name in DRIFT_VARIANTS:
        items = grouped.get(name, [])
        if not items:
            continue
        final_losses = [row.final_loss for row in items]
        walls = [row.wall_time_sec for row in items]
        lags = [row.adaptation_lag_steps for row in items if row.adaptation_lag_steps is not None]
        summary.append(
            {
                "optimizer": name,
                "seeds": len(items),
                "final_loss_mean": float(torch.tensor(final_losses, dtype=torch.float64).mean().item()),
                "final_loss_std": finite_std(final_losses),
                "loss_at_shift_mean": finite_mean(row.loss_at_shift for row in items),
                "post_shift_auc_mean": finite_mean(row.post_shift_auc for row in items),
                "post_shift_mean_loss": finite_mean(row.post_shift_mean_loss for row in items),
                "post_shift_min_loss": finite_mean(row.post_shift_min_loss for row in items),
                "adaptation_lag_median": finite_median(lags),
                "adaptation_lag_mean": finite_mean(float(value) for value in lags),
                "post_shift_threshold_hits": sum(1 for row in items if row.post_shift_threshold_hit),
                "wall_time_sec_mean": float(torch.tensor(walls, dtype=torch.float64).mean().item()),
                "wall_time_sec_std": finite_std(walls),
                "mean_update_cos_to_oja_post": finite_mean(row.mean_update_cos_to_oja_post for row in items),
                "mean_update_cos_to_oja_all": finite_mean(row.mean_update_cos_to_oja_all for row in items),
                "projector_alignment_pre_mean": finite_mean(row.projector_alignment_pre_mean for row in items),
                "projector_alignment_post_mean": finite_mean(row.projector_alignment_post_mean for row in items),
                "projector_alignment_final": finite_mean(row.projector_alignment_final for row in items),
                "projector_refreshes_mean": finite_mean(float(row.projector_refreshes) for row in items),
                "projector_refresh_wall_sec_mean": finite_mean(row.projector_refresh_wall_sec for row in items),
                "diagnostic_oja_wall_sec_mean": finite_mean(row.diagnostic_oja_wall_sec for row in items),
                "nonfinite_runs": sum(1 for row in items if row.nonfinite),
            }
        )
    return summary


def row_by_name(summary: list[dict[str, object]], name: str) -> dict[str, object]:
    return next(row for row in summary if row["optimizer"] == name)


def format_optional(value: object, fmt: str = ".4f") -> str:
    if value is None:
        return "n/a"
    number = float(value)
    if not math.isfinite(number):
        return "n/a"
    return format(number, fmt)


def metrics_table(summary: list[dict[str, object]]) -> str:
    adam_wall = float(row_by_name(summary, "adam")["wall_time_sec_mean"])
    oja_wall = float(row_by_name(summary, "oja_projected_sgd_tail")["wall_time_sec_mean"])
    lines = [
        "| Optimizer | Final loss | Post AUC/step | Lag median | Post hits | Wall/seed (s) | Wall/Adam | Wall/Oja | Cos to Oja post | Align pre | Align post | Align final |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary:
        wall = float(row["wall_time_sec_mean"])
        lines.append(
            "| {name} | {loss:.6g} | {auc_step:.6g} | {lag} | {hits}/{seeds} | {wall:.4f} | {adam_ratio:.2f}x | {oja_ratio:.2f}x | {cos} | {align_pre} | {align_post} | {align_final} |".format(
                name=row["optimizer"],
                loss=float(row["final_loss_mean"]),
                auc_step=float(row["post_shift_mean_loss"]),
                lag=format_optional(row["adaptation_lag_median"], ".0f"),
                hits=int(row["post_shift_threshold_hits"]),
                seeds=int(row["seeds"]),
                wall=wall,
                adam_ratio=wall / adam_wall,
                oja_ratio=wall / oja_wall,
                cos=format_optional(row["mean_update_cos_to_oja_post"], ".4f"),
                align_pre=format_optional(row["projector_alignment_pre_mean"], ".4f"),
                align_post=format_optional(row["projector_alignment_post_mean"], ".4f"),
                align_final=format_optional(row["projector_alignment_final"], ".4f"),
            )
        )
    return "\n".join(lines)


def improvement(lower_is_better: float, baseline: float) -> float:
    if baseline <= 0.0 or not math.isfinite(baseline):
        return float("nan")
    return (baseline - lower_is_better) / baseline


def decision(summary: list[dict[str, object]]) -> tuple[str, str]:
    oja = row_by_name(summary, "oja_projected_sgd_tail")
    adam = row_by_name(summary, "adam")
    oja_auc = float(oja["post_shift_mean_loss"])
    oja_wall_ratio = float(oja["wall_time_sec_mean"]) / float(adam["wall_time_sec_mean"])
    oja_lag = oja["adaptation_lag_median"]
    beats: list[str] = []
    misses: list[str] = []
    for name in ADAPTATION_BASELINES:
        row = row_by_name(summary, name)
        auc_gain = improvement(oja_auc, float(row["post_shift_mean_loss"]))
        baseline_lag = row["adaptation_lag_median"]
        if oja_lag is None or baseline_lag is None:
            lag_gain = float("nan")
        else:
            lag_gain = improvement(float(oja_lag), float(baseline_lag))
        if auc_gain >= 0.20 and (math.isnan(lag_gain) or lag_gain >= 0.20):
            beats.append(f"{name}: AUC gain {auc_gain:.1%}, lag gain {format_optional(lag_gain, '.1%')}")
        else:
            misses.append(f"{name}: AUC gain {format_optional(auc_gain, '.1%')}, lag gain {format_optional(lag_gain, '.1%')}")

    if len(beats) == len(ADAPTATION_BASELINES) and oja_wall_ratio <= 1.5:
        return (
            "promote/revise",
            "continuous Oja clears the nonstationary adaptation gate against frozen, stale, and periodic projectors while staying within 1.5x Adam wall time.",
        )
    if len(beats) == len(ADAPTATION_BASELINES):
        return (
            "stop/pivot",
            f"continuous Oja clears the required toy adaptation deltas, but wall time is {oja_wall_ratio:.2f}x Adam in this implementation, so it does not meet the plausibly-improvable-toward-<=1.5x gate.",
        )
    return (
        "stop/pivot",
        "continuous Oja does not beat frozen/stale/periodic projectors by >=20% on the defined post-shift adaptation metrics: "
        + "; ".join(misses),
    )


def write_focused_report(
    report_path: Path,
    metrics_path: Path,
    log_path: Path,
    run_id: str,
    config: DriftConfig,
    summary: list[dict[str, object]],
    total_wall: float,
    peak_rss_mb: float,
    command: str,
    periodic_window: int,
    periodic_period: int,
    rolling_window: int,
) -> None:
    rec, reason = decision(summary)
    text = f"""# C2 Drifting-Basis Quadratic Rescue Probe

## Summary
This CPU toy probe tests only whether continuous `oja_projected_sgd_tail` has a nonstationary adaptation advantage after the quadratic's top covariance and target subspace switch. Recommendation: **{rec}**. {reason}

## Method
- Run ID: `{run_id}`
- Script: `/workspace/research/cycle-oja-optimizer-probes/oja_drifting_basis_rescue_probe.py`
- Metrics artifact: `{metrics_path}`
- JSONL log: `{log_path}`
- Device and dtype: `{config.device}`, `{config.dtype}`
- Synthetic problem: dimension `{config.dim}`, rank `{config.rank}`, steps `{config.steps}`, shift step `{config.shift_step}`, batch size `{config.batch_size}`, seeds `{','.join(str(seed) for seed in config.seeds)}`
- Drift: at step `{config.shift_step + 1}`, the true top-`{config.rank}` covariance/target subspace switches to an orthogonal rank-`{config.rank}` block from the same basis.
- Projector-tail scales: low-rank LR `0.012`, residual tail LR `0.003`; references use inherited SGD LR `0.015` and Adam LR `0.08`.
- Periodic SVD projector: recent-gradient window `{periodic_window}`, recompute period `{periodic_period}`.
- Rolling SVD projector: recent-gradient window `{rolling_window}`, recompute every step after rank support.
- Total wall time: `{total_wall:.3f}` seconds; peak resident memory: `{peak_rss_mb:.1f}` MB.

Command run:

```bash
{command}
```

Metrics definitions:
- `Post AUC/step` is raw post-shift population loss summed over steps `{config.shift_step + 1}` through `{config.steps}`, divided by the number of completed post-shift steps. Lower is better.
- `Lag median` is the median number of post-shift steps needed to recover to population loss `<= {config.recovery_threshold:g}`. Missing lags mean the threshold was not hit.
- `Post hits` counts seeds that hit that threshold after the shift.
- `Cos to Oja post` is update cosine versus a shadow continuous-Oja tail update on the same gradient stream and trajectory for explicit projector baselines; Oja is `1.0` by definition.
- `Align pre/post/final` is `||V^T U_true||_F^2 / k` against the current true top-`k` subspace. Adam and SGD have no projector.

## Results
{metrics_table(summary)}

## Decision Rule
Promote or revise only if continuous Oja beats frozen, stale-oracle, and periodic projectors by `>=20%` on post-shift adaptation metrics while wall time is plausibly improvable toward `<=1.5x` Adam. The optional fresh oracle/current projector is included as an upper-bound reference and is not allowed to dominate the decision rule.

Decision: **{rec}**. {reason}

## Negative And Null Findings
- This does not reopen the stopped stationary projected-tail optimizer line. It is only a nonstationary rescue check.
- Rolling SVD and fresh oracle are context references, not promotion gates.
- Single toy quadratic evidence does not validate neural training behavior, layerwise scaling, mixed precision, distributed behavior, or optimizer novelty.

## Analysis
- Continuous Oja is valuable here only if its online state adapts faster than stale or scheduled projectors after the subspace switch. The table reports both loss adaptation (`Post AUC/step`, `Lag median`) and direct subspace tracking (`Align post`, `Align final`).
- Wall ratios are from this dense CPU implementation. Shadow-Oja diagnostic time is subtracted from explicit projector baseline wall time; SVD refresh time remains charged to SVD baselines.
- If Oja loses to stale or periodic projectors on adaptation, the likely pivot is away from continuous projector memory and toward event-triggered resets, cheap rolling projectors, or a different nonstationary signal.

## Limitations
- The drift is an abrupt orthogonal switch, not a gradual neural training phase transition.
- Learning rates are inherited from earlier C2 probes and were not swept equally per variant.
- The stochastic gradients are generated from synthetic linear regression with known population loss.
- Results are preliminary five-seed CPU toy evidence for the next C2 gate, not a benchmark conclusion.

## Next Gate Recommendation
**{rec.capitalize()}**. {reason}
"""
    report_path.write_text(text, encoding="utf-8")


def append_main_report(main_report: Path, focused_report: Path, run_id: str, rec: str, reason: str) -> None:
    existing = main_report.read_text(encoding="utf-8") if main_report.exists() else ""
    marker = f"- Drifting-basis rescue report `{focused_report}` from run `{run_id}`."
    if marker in existing:
        return
    addition = (
        "\n\n## Drifting-Basis Rescue Probe Update\n"
        f"{marker}\n"
        f"- Gate recommendation after drifting-basis rescue probe: **{rec}**. {reason}\n"
    )
    main_report.write_text(existing.rstrip() + addition + "\n", encoding="utf-8")


def self_test() -> None:
    config = DriftConfig(steps=12, shift_step=6, batch_size=8, seeds=(0,), log_every=6, recovery_threshold=10.0)
    logger = probe.JsonlLogger(
        Path("/workspace/logs/C2_drifting_basis_rescue_selftest.jsonl"),
        "C2_drifting_basis_rescue_selftest",
        config,  # type: ignore[arg-type]
    )
    problem = make_drift_problem(config, seed=0)
    rows = [
        run_one_variant(
            name,
            config,
            problem,
            0,
            logger,
            periodic_window=4,
            periodic_period=4,
            rolling_window=4,
        )
        for name in ("oja_projected_sgd_tail", "stale_oracle_projector_sgd_tail", "periodic_svd_projector_sgd_tail")
    ]
    for row in rows:
        if row.steps_completed != config.steps:
            raise AssertionError(f"{row.optimizer} did not finish self-test steps")
        if not math.isfinite(row.final_loss):
            raise AssertionError(f"{row.optimizer} produced nonfinite final loss")
        if row.optimizer != "oja_projected_sgd_tail" and row.mean_update_cos_to_oja_post is None:
            raise AssertionError(f"{row.optimizer} missing post-shift cosine")
    if rows[0].projector_alignment_final is None:
        raise AssertionError("Oja self-test missing final projector alignment")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--steps", type=int, default=DriftConfig.steps)
    parser.add_argument("--shift-step", type=int, default=DriftConfig.shift_step)
    parser.add_argument("--batch-size", type=int, default=DriftConfig.batch_size)
    parser.add_argument("--dim", type=int, default=DriftConfig.dim)
    parser.add_argument("--rank", type=int, default=DriftConfig.rank)
    parser.add_argument("--seeds", type=parse_seeds, default=DriftConfig.seeds)
    parser.add_argument("--threshold", type=float, default=DriftConfig.threshold)
    parser.add_argument("--recovery-threshold", type=float, default=DriftConfig.recovery_threshold)
    parser.add_argument("--periodic-window", type=int, default=64)
    parser.add_argument("--periodic-period", type=int, default=50)
    parser.add_argument("--rolling-window", type=int, default=16)
    parser.add_argument("--write-report", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return

    config = DriftConfig(
        dim=args.dim,
        rank=args.rank,
        steps=args.steps,
        shift_step=args.shift_step,
        batch_size=args.batch_size,
        seeds=args.seeds,
        threshold=args.threshold,
        recovery_threshold=args.recovery_threshold,
    )
    if config.device != "cpu":
        raise ValueError("This C2 drifting-basis rescue probe is intentionally CPU-only")
    if not (0 < config.shift_step < config.steps):
        raise ValueError("shift-step must be between 1 and steps-1")
    if 2 * config.rank > config.dim:
        raise ValueError("rank must satisfy 2 * rank <= dim")

    run_id = args.run_id or f"C2_drifting_basis_rescue_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    log_path = Path(f"/workspace/logs/C2_{run_id}.jsonl")
    metrics_path = SCRIPT_DIR / f"{run_id}_metrics.json"
    focused_report_path = SCRIPT_DIR / f"{run_id}_report.md"
    main_report_path = Path("/workspace/reports/C2_optimizer_probes.md")
    logger = probe.JsonlLogger(log_path, run_id, config)  # type: ignore[arg-type]

    command = (
        "uv run --with torch python "
        "/workspace/research/cycle-oja-optimizer-probes/oja_drifting_basis_rescue_probe.py "
        f"--run-id {run_id} --write-report"
    )
    logger.emit(
        "run_start",
        "setup",
        0,
        "starting",
        message="starting C2 drifting-basis rescue probe",
        extra={
            "config": {
                **asdict(config),
                "variants": DRIFT_VARIANTS,
                "periodic_window": args.periodic_window,
                "periodic_period": args.periodic_period,
                "rolling_window": args.rolling_window,
                "torch_version": torch.__version__,
                "python": platform.python_version(),
                "platform": platform.platform(),
            }
        },
    )

    rows: list[DriftResult] = []
    total_start = time.perf_counter()
    stopped_for_budget = False
    for seed in config.seeds:
        problem = make_drift_problem(config, seed)
        for name in DRIFT_VARIANTS:
            result = run_one_variant(
                name,
                config,
                problem,
                seed,
                logger,
                periodic_window=args.periodic_window,
                periodic_period=args.periodic_period,
                rolling_window=args.rolling_window,
            )
            rows.append(result)
            logger.emit(
                "eval",
                "eval",
                result.steps_completed,
                "ok",
                metrics={
                    "final_loss": result.final_loss,
                    "post_shift_auc": result.post_shift_auc,
                    "post_shift_mean_loss": result.post_shift_mean_loss,
                    "adaptation_lag_steps": result.adaptation_lag_steps,
                    "wall_time_sec": result.wall_time_sec,
                    "mean_update_cos_to_oja_post": result.mean_update_cos_to_oja_post,
                    "projector_alignment_post_mean": result.projector_alignment_post_mean,
                    "projector_alignment_final": result.projector_alignment_final,
                },
                message=f"completed drifting-basis {name} seed={seed}",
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
                    message="stopping because C2 drifting-basis wall-time budget was exceeded",
                )
                break
        if stopped_for_budget:
            break

    total_wall = time.perf_counter() - total_start
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    summary = summarize(rows)
    rec, reason = decision(summary)
    metrics = {
        "run_id": run_id,
        "config": asdict(config),
        "variants": DRIFT_VARIANTS,
        "summary": summary,
        "per_seed": [asdict(row) for row in rows],
        "decision": {"recommendation": rec, "reason": reason},
        "artifacts": {
            "log_path": str(log_path),
            "metrics_path": str(metrics_path),
            "focused_report_path": str(focused_report_path) if args.write_report else None,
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
        write_focused_report(
            focused_report_path,
            metrics_path,
            log_path,
            run_id,
            config,
            summary,
            total_wall,
            peak_rss_mb,
            command,
            args.periodic_window,
            args.periodic_period,
            args.rolling_window,
        )
        append_main_report(main_report_path, focused_report_path, run_id, rec, reason)

    logger.emit(
        "run_end",
        "done",
        config.steps,
        "completed" if not stopped_for_budget else "stopped",
        metrics={"wall_time_sec": total_wall, "peak_rss_mb": peak_rss_mb},
        message="completed C2 drifting-basis rescue probe",
        extra={"artifacts": metrics["artifacts"], "summary": summary, "decision": metrics["decision"]},
    )

    print(metrics_table(summary))
    print(f"recommendation={rec}: {reason}")
    print(f"run_id={run_id}")
    print(f"metrics_path={metrics_path}")
    print(f"log_path={log_path}")
    if args.write_report:
        print(f"focused_report_path={focused_report_path}")
        print(f"main_report_path={main_report_path}")
    print(f"total_wall_time_sec={total_wall:.3f}")
    print(f"peak_rss_mb={peak_rss_mb:.1f}")


if __name__ == "__main__":
    main()
