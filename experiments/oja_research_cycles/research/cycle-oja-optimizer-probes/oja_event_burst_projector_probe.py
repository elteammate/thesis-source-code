#!/usr/bin/env python3
"""Event-triggered burst Oja projector-maintenance probe for C2.

This script does not test Oja as an optimizer update rule. It tests whether a
cheap detector can trigger short Oja maintenance bursts that keep a low-rank
gradient projector close to a rolling-window SVD oracle on synthetic
nonstationary gradient streams.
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
STRATEGIES = (
    "rolling_svd_oracle",
    "periodic_svd",
    "continuous_oja",
    "event_burst_oja",
    "fixed_burst_oja",
    "frozen_initial",
)


@dataclass(frozen=True)
class EventBurstConfig:
    dim: int = 96
    rank: int = 4
    steps: int = 900
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    switch_step: int = 300
    drift_start: int = 600
    drift_end: int = 780
    oracle_window: int = 64
    periodic_period: int = 80
    burst_length: int = 24
    fixed_period: int = 120
    detector_warmup: int = 80
    detector_beta: float = 0.98
    detector_margin: float = 0.12
    detector_min_residual: float = 0.38
    detector_cooldown: int = 48
    adaptation_horizon: int = 160
    adaptation_ratio: float = 0.90
    adaptation_consecutive: int = 8
    top_eig_max: float = 24.0
    top_eig_min: float = 8.0
    noise_std: float = 0.80
    dtype: str = "float32"
    device: str = "cpu"
    oja_lr: float = 0.035
    oja_beta: float = 0.98
    oja_eps: float = 1.0e-8
    max_wall_time_sec: float = 600.0
    log_every: int = 100


@dataclass(frozen=True)
class Stream:
    gradients: torch.Tensor
    top_bases: torch.Tensor
    switch_step: int
    drift_start: int
    drift_end: int


@dataclass(frozen=True)
class Oracle:
    projectors: torch.Tensor
    captured_energy: torch.Tensor
    projected_grads: torch.Tensor
    wall_time_sec: float
    refreshes: int


@dataclass
class StrategyResult:
    strategy: str
    seed: int
    captured_energy_mean: float
    captured_energy_post_switch_mean: float
    captured_energy_drift_mean: float
    oracle_capture_ratio_mean: float
    projector_distance_mean: float
    projector_distance_post_switch_mean: float
    projector_distance_drift_mean: float
    update_cos_to_oracle_mean: float
    update_cos_to_oracle_post_switch_mean: float
    update_cos_to_oracle_drift_mean: float
    switch_lag_steps: int | None
    drift_lag_steps: int | None
    wall_time_sec: float
    oja_updates: int
    svd_refreshes: int
    trigger_count: int
    false_trigger_count: int
    missed_trigger_count: int
    nonfinite: bool


def parse_seeds(text: str) -> tuple[int, ...]:
    return probe.parse_seeds(text)


def finite_values(values: Iterable[float | int | None]) -> list[float]:
    return [float(value) for value in values if value is not None and math.isfinite(float(value))]


def finite_mean(values: Iterable[float | int | None]) -> float | None:
    vals = finite_values(values)
    if not vals:
        return None
    return float(torch.tensor(vals, dtype=torch.float64).mean().item())


def finite_std(values: Iterable[float | int | None]) -> float:
    vals = finite_values(values)
    if not vals:
        return float("nan")
    return float(torch.tensor(vals, dtype=torch.float64).std(unbiased=False).item())


def finite_median(values: Iterable[float | int | None]) -> float | None:
    vals = finite_values(values)
    if not vals:
        return None
    return float(torch.tensor(vals, dtype=torch.float64).median().item())


def random_orthonormal(
    dim: int,
    cols: int,
    dtype: torch.dtype,
    device: torch.device,
    gen: torch.Generator,
) -> torch.Tensor:
    matrix = torch.randn(dim, cols, generator=gen, dtype=dtype, device=device)
    q, _ = torch.linalg.qr(matrix, mode="reduced")
    return q


def complete_basis(top_basis: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    dim, rank = top_basis.shape
    random_tail = torch.randn(dim, dim - rank, generator=gen, dtype=top_basis.dtype, device=top_basis.device)
    matrix = torch.cat([top_basis, random_tail], dim=1)
    q, _ = torch.linalg.qr(matrix)
    return q


def make_stream(config: EventBurstConfig, seed: int) -> Stream:
    dtype = getattr(torch, config.dtype)
    device = torch.device(config.device)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if 2 * config.rank > config.dim:
        raise ValueError("event-burst probe needs 2 * rank <= dim")
    if not (0 < config.switch_step < config.drift_start < config.drift_end < config.steps):
        raise ValueError("expected switch_step < drift_start < drift_end < steps")

    base_full = random_orthonormal(config.dim, config.dim, dtype, device, gen)
    basis_a = base_full[:, : config.rank].contiguous()
    basis_b = base_full[:, config.rank : 2 * config.rank].contiguous()
    random_c = random_orthonormal(config.dim, config.rank, dtype, device, gen)
    basis_c, _ = torch.linalg.qr(random_c - basis_b @ (basis_b.T @ random_c), mode="reduced")

    top_eigs = torch.linspace(config.top_eig_max, config.top_eig_min, config.rank, dtype=dtype, device=device)
    gradients = torch.empty(config.steps, config.dim, dtype=dtype, device=device)
    top_bases = torch.empty(config.steps, config.dim, config.rank, dtype=dtype, device=device)
    for step in range(config.steps):
        if step < config.switch_step:
            top_basis = basis_a
        elif step < config.drift_start:
            top_basis = basis_b
        elif step <= config.drift_end:
            alpha = (step - config.drift_start) / max(config.drift_end - config.drift_start, 1)
            mixed = (1.0 - alpha) * basis_b + alpha * basis_c
            top_basis, _ = torch.linalg.qr(mixed, mode="reduced")
        else:
            top_basis = basis_c
        top_bases[step] = top_basis
        coeff = torch.randn(config.rank, generator=gen, dtype=dtype, device=device) * top_eigs.sqrt()
        gradient = top_basis @ coeff + config.noise_std * torch.randn(
            config.dim, generator=gen, dtype=dtype, device=device
        )
        gradients[step] = gradient
    return Stream(
        gradients=gradients,
        top_bases=top_bases,
        switch_step=config.switch_step,
        drift_start=config.drift_start,
        drift_end=config.drift_end,
    )


def top_right_svd_projector(gradients: torch.Tensor, rank: int) -> torch.Tensor:
    _, _, vh = torch.linalg.svd(gradients, full_matrices=False)
    vectors = vh[:rank].T.contiguous()
    vectors, _ = torch.linalg.qr(vectors, mode="reduced")
    return vectors


def projector_matrix(vectors: torch.Tensor) -> torch.Tensor:
    return vectors @ vectors.T


def projector_distance(vectors: torch.Tensor, oracle_vectors: torch.Tensor) -> float:
    overlap = (vectors.T @ oracle_vectors).square().sum()
    rank = vectors.shape[1]
    return float(torch.sqrt(torch.clamp((rank - overlap) / rank, min=0.0, max=1.0)).item())


def captured_energy(vectors: torch.Tensor, grad: torch.Tensor) -> float:
    denom = float(grad.square().sum().item())
    if denom <= 1.0e-30:
        return float("nan")
    coeff = vectors.T @ grad
    return float(coeff.square().sum().div(denom).clamp(0.0, 1.0).item())


def projected_grad(vectors: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
    return vectors @ (vectors.T @ grad)


def cosine(a: torch.Tensor, b: torch.Tensor, eps: float = 1.0e-12) -> float:
    denom = a.norm() * b.norm()
    if float(denom.item()) <= eps:
        return float("nan")
    return float(torch.dot(a, b).div(denom).clamp(-1.0, 1.0).item())


def make_oracle(config: EventBurstConfig, stream: Stream) -> Oracle:
    projectors = torch.empty(
        config.steps,
        config.dim,
        config.rank,
        dtype=stream.gradients.dtype,
        device=stream.gradients.device,
    )
    captured = torch.empty(config.steps, dtype=stream.gradients.dtype, device=stream.gradients.device)
    projected = torch.empty_like(stream.gradients)
    buffer: deque[torch.Tensor] = deque(maxlen=config.oracle_window)
    refreshes = 0
    start = time.perf_counter()
    current = top_right_svd_projector(stream.gradients[: config.oracle_window], config.rank)
    for step in range(config.steps):
        buffer.append(stream.gradients[step].detach().clone())
        if len(buffer) >= config.rank:
            window = torch.stack(tuple(buffer), dim=0)
            current = top_right_svd_projector(window, config.rank)
            refreshes += 1
        projectors[step] = current
        projected[step] = projected_grad(current, stream.gradients[step])
        captured[step] = captured_energy(current, stream.gradients[step])
    return Oracle(
        projectors=projectors,
        captured_energy=captured,
        projected_grads=projected,
        wall_time_sec=time.perf_counter() - start,
        refreshes=refreshes,
    )


class OjaProjector:
    def __init__(self, vectors: torch.Tensor, config: EventBurstConfig) -> None:
        self.vectors = vectors.clone()
        self.eigenvalues = torch.zeros(config.rank, dtype=vectors.dtype, device=vectors.device)
        self.steps = 0
        self.oja_lr = config.oja_lr
        self.beta = config.oja_beta

    def update(self, grad: torch.Tensor) -> None:
        with torch.no_grad():
            self.steps += 1
            coeff = self.vectors.T @ grad
            self.eigenvalues.mul_(self.beta).add_(coeff.square(), alpha=1.0 - self.beta)
            candidate = self.vectors + self.oja_lr * torch.outer(grad, coeff)
            self.vectors, _ = torch.linalg.qr(candidate, mode="reduced")


class PeriodicSvdProjector:
    def __init__(self, init_vectors: torch.Tensor, config: EventBurstConfig) -> None:
        self.vectors = init_vectors.clone()
        self.rank = config.rank
        self.window = config.oracle_window
        self.period = config.periodic_period
        self.buffer: deque[torch.Tensor] = deque(maxlen=self.window)
        self.refreshes = 0

    def observe_and_maybe_refresh(self, grad: torch.Tensor, step: int) -> None:
        self.buffer.append(grad.detach().clone())
        if len(self.buffer) < self.rank:
            return
        if self.refreshes == 0 or (step + 1) % self.period == 0:
            self.vectors = top_right_svd_projector(torch.stack(tuple(self.buffer), dim=0), self.rank)
            self.refreshes += 1


def expected_trigger_window(config: EventBurstConfig, step: int) -> bool:
    post_switch = config.switch_step <= step < config.switch_step + config.adaptation_horizon
    drift = config.drift_start <= step < min(config.steps, config.drift_end + config.adaptation_horizon // 2)
    return post_switch or drift


def adaptation_lag(
    ratios: list[float],
    event_step: int,
    horizon: int,
    threshold: float,
    consecutive: int,
) -> int | None:
    max_step = min(len(ratios), event_step + horizon)
    for step in range(event_step, max_step):
        values = ratios[step : min(step + consecutive, max_step)]
        if len(values) < consecutive:
            return None
        if all(math.isfinite(value) and value >= threshold for value in values):
            return step - event_step
    return None


def count_missed_triggers(config: EventBurstConfig, triggers: list[int]) -> int:
    missed = 0
    switch_hits = [step for step in triggers if config.switch_step <= step < config.switch_step + config.adaptation_horizon]
    drift_hits = [
        step
        for step in triggers
        if config.drift_start <= step < min(config.steps, config.drift_end + config.adaptation_horizon // 2)
    ]
    if not switch_hits:
        missed += 1
    if not drift_hits:
        missed += 1
    return missed


def run_strategy(
    strategy: str,
    config: EventBurstConfig,
    stream: Stream,
    oracle: Oracle,
    init_vectors: torch.Tensor,
    seed: int,
) -> StrategyResult:
    captures: list[float] = []
    ratios: list[float] = []
    distances: list[float] = []
    cosines: list[float] = []
    triggers: list[int] = []
    false_triggers = 0
    missed_triggers = 0
    oja_updates = 0
    svd_refreshes = 0
    nonfinite = False

    oja: OjaProjector | None = None
    periodic: PeriodicSvdProjector | None = None
    vectors = init_vectors.clone()
    if strategy in {"continuous_oja", "event_burst_oja", "fixed_burst_oja"}:
        oja = OjaProjector(init_vectors, config)
    elif strategy == "periodic_svd":
        periodic = PeriodicSvdProjector(init_vectors, config)
    elif strategy not in {"frozen_initial", "rolling_svd_oracle"}:
        raise ValueError(f"unknown strategy {strategy}")

    residual_ema: float | None = None
    burst_remaining = 0
    cooldown_remaining = 0
    start = time.perf_counter()
    for step in range(config.steps):
        grad = stream.gradients[step]
        if strategy == "rolling_svd_oracle":
            vectors = oracle.projectors[step]
            svd_refreshes = oracle.refreshes
        elif strategy == "periodic_svd":
            if periodic is None:
                raise RuntimeError("periodic projector missing")
            periodic.observe_and_maybe_refresh(grad, step)
            vectors = periodic.vectors
            svd_refreshes = periodic.refreshes
        elif strategy == "continuous_oja":
            if oja is None:
                raise RuntimeError("Oja projector missing")
            oja.update(grad)
            vectors = oja.vectors
            oja_updates += 1
        elif strategy == "fixed_burst_oja":
            if oja is None:
                raise RuntimeError("Oja projector missing")
            if step % config.fixed_period < config.burst_length:
                oja.update(grad)
                oja_updates += 1
            vectors = oja.vectors
        elif strategy == "event_burst_oja":
            if oja is None:
                raise RuntimeError("Oja projector missing")
            current_capture_for_detector = captured_energy(oja.vectors, grad)
            residual = 1.0 - current_capture_for_detector
            if residual_ema is None:
                residual_ema = residual
            trigger = (
                step >= config.detector_warmup
                and cooldown_remaining <= 0
                and burst_remaining <= 0
                and residual > max(config.detector_min_residual, residual_ema + config.detector_margin)
            )
            if trigger:
                triggers.append(step)
                if not expected_trigger_window(config, step):
                    false_triggers += 1
                burst_remaining = config.burst_length
                cooldown_remaining = config.detector_cooldown
            if burst_remaining > 0:
                oja.update(grad)
                oja_updates += 1
                burst_remaining -= 1
            else:
                residual_ema = config.detector_beta * residual_ema + (1.0 - config.detector_beta) * residual
            cooldown_remaining = max(cooldown_remaining - 1, 0)
            vectors = oja.vectors

        capture = captured_energy(vectors, grad)
        oracle_capture = float(oracle.captured_energy[step].item())
        distance = projector_distance(vectors, oracle.projectors[step])
        update_cos = cosine(projected_grad(vectors, grad), oracle.projected_grads[step])
        values = (capture, oracle_capture, distance, update_cos)
        if not all(math.isfinite(value) for value in values):
            nonfinite = True
            break
        captures.append(capture)
        ratios.append(capture / max(oracle_capture, 1.0e-12))
        distances.append(distance)
        cosines.append(update_cos)

    wall = time.perf_counter() - start
    if strategy == "event_burst_oja":
        missed_triggers = count_missed_triggers(config, triggers)
    switch_lag = adaptation_lag(
        ratios,
        config.switch_step,
        config.adaptation_horizon,
        config.adaptation_ratio,
        config.adaptation_consecutive,
    )
    drift_lag = adaptation_lag(
        ratios,
        config.drift_start,
        config.drift_end - config.drift_start + config.adaptation_horizon // 2,
        config.adaptation_ratio,
        config.adaptation_consecutive,
    )

    post_switch_slice = slice(config.switch_step, min(config.steps, config.switch_step + config.adaptation_horizon))
    drift_slice = slice(config.drift_start, min(config.steps, config.drift_end + config.adaptation_horizon // 2))
    return StrategyResult(
        strategy=strategy,
        seed=seed,
        captured_energy_mean=float(torch.tensor(captures, dtype=torch.float64).mean().item()),
        captured_energy_post_switch_mean=float(torch.tensor(captures[post_switch_slice], dtype=torch.float64).mean().item()),
        captured_energy_drift_mean=float(torch.tensor(captures[drift_slice], dtype=torch.float64).mean().item()),
        oracle_capture_ratio_mean=float(torch.tensor(ratios, dtype=torch.float64).mean().item()),
        projector_distance_mean=float(torch.tensor(distances, dtype=torch.float64).mean().item()),
        projector_distance_post_switch_mean=float(torch.tensor(distances[post_switch_slice], dtype=torch.float64).mean().item()),
        projector_distance_drift_mean=float(torch.tensor(distances[drift_slice], dtype=torch.float64).mean().item()),
        update_cos_to_oracle_mean=float(torch.tensor(cosines, dtype=torch.float64).mean().item()),
        update_cos_to_oracle_post_switch_mean=float(torch.tensor(cosines[post_switch_slice], dtype=torch.float64).mean().item()),
        update_cos_to_oracle_drift_mean=float(torch.tensor(cosines[drift_slice], dtype=torch.float64).mean().item()),
        switch_lag_steps=switch_lag,
        drift_lag_steps=drift_lag,
        wall_time_sec=wall,
        oja_updates=oja_updates,
        svd_refreshes=svd_refreshes,
        trigger_count=len(triggers),
        false_trigger_count=false_triggers,
        missed_trigger_count=missed_triggers,
        nonfinite=nonfinite,
    )


def summarize(rows: list[StrategyResult]) -> list[dict[str, object]]:
    grouped: dict[str, list[StrategyResult]] = {}
    for row in rows:
        grouped.setdefault(row.strategy, []).append(row)
    summary: list[dict[str, object]] = []
    for strategy in STRATEGIES:
        items = grouped.get(strategy, [])
        if not items:
            continue
        summary.append(
            {
                "strategy": strategy,
                "seeds": len(items),
                "captured_energy_mean": finite_mean(row.captured_energy_mean for row in items),
                "captured_energy_post_switch_mean": finite_mean(row.captured_energy_post_switch_mean for row in items),
                "captured_energy_drift_mean": finite_mean(row.captured_energy_drift_mean for row in items),
                "oracle_capture_ratio_mean": finite_mean(row.oracle_capture_ratio_mean for row in items),
                "projector_distance_mean": finite_mean(row.projector_distance_mean for row in items),
                "projector_distance_post_switch_mean": finite_mean(row.projector_distance_post_switch_mean for row in items),
                "projector_distance_drift_mean": finite_mean(row.projector_distance_drift_mean for row in items),
                "update_cos_to_oracle_mean": finite_mean(row.update_cos_to_oracle_mean for row in items),
                "update_cos_to_oracle_post_switch_mean": finite_mean(row.update_cos_to_oracle_post_switch_mean for row in items),
                "update_cos_to_oracle_drift_mean": finite_mean(row.update_cos_to_oracle_drift_mean for row in items),
                "switch_lag_median": finite_median(row.switch_lag_steps for row in items),
                "drift_lag_median": finite_median(row.drift_lag_steps for row in items),
                "switch_lag_hits": sum(1 for row in items if row.switch_lag_steps is not None),
                "drift_lag_hits": sum(1 for row in items if row.drift_lag_steps is not None),
                "wall_time_sec_mean": finite_mean(row.wall_time_sec for row in items),
                "wall_time_sec_std": finite_std(row.wall_time_sec for row in items),
                "oja_updates_mean": finite_mean(row.oja_updates for row in items),
                "svd_refreshes_mean": finite_mean(row.svd_refreshes for row in items),
                "trigger_count_mean": finite_mean(row.trigger_count for row in items),
                "false_trigger_count_mean": finite_mean(row.false_trigger_count for row in items),
                "missed_trigger_count_mean": finite_mean(row.missed_trigger_count for row in items),
                "nonfinite_runs": sum(1 for row in items if row.nonfinite),
            }
        )
    return summary


def row_by_name(summary: list[dict[str, object]], strategy: str) -> dict[str, object]:
    return next(row for row in summary if row["strategy"] == strategy)


def format_optional(value: object, fmt: str = ".4f") -> str:
    if value is None:
        return "n/a"
    number = float(value)
    if not math.isfinite(number):
        return "n/a"
    return format(number, fmt)


def metrics_table(summary: list[dict[str, object]]) -> str:
    continuous = row_by_name(summary, "continuous_oja")
    continuous_wall = float(continuous["wall_time_sec_mean"])
    continuous_updates = float(continuous["oja_updates_mean"])
    lines = [
        "| Strategy | Capture | Post-switch capture | Drift capture | Dist to oracle | Cos(Pg, oracle Pg) | Switch lag | Drift lag | Wall/seed (s) | Wall/cont | Oja updates | SVD refreshes | Triggers | False trig | Missed trig |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary:
        wall = float(row["wall_time_sec_mean"])
        lines.append(
            "| {strategy} | {capture} | {post_capture} | {drift_capture} | {dist} | {cos} | {switch_lag} | {drift_lag} | {wall:.4f} | {wall_ratio:.2f}x | {oja_updates} | {svd_refreshes} | {triggers} | {false_triggers} | {missed_triggers} |".format(
                strategy=row["strategy"],
                capture=format_optional(row["captured_energy_mean"], ".4f"),
                post_capture=format_optional(row["captured_energy_post_switch_mean"], ".4f"),
                drift_capture=format_optional(row["captured_energy_drift_mean"], ".4f"),
                dist=format_optional(row["projector_distance_mean"], ".4f"),
                cos=format_optional(row["update_cos_to_oracle_mean"], ".4f"),
                switch_lag=format_optional(row["switch_lag_median"], ".0f"),
                drift_lag=format_optional(row["drift_lag_median"], ".0f"),
                wall=wall,
                wall_ratio=wall / max(continuous_wall, 1.0e-12),
                oja_updates=format_optional(row["oja_updates_mean"], ".0f"),
                svd_refreshes=format_optional(row["svd_refreshes_mean"], ".0f"),
                triggers=format_optional(row["trigger_count_mean"], ".1f"),
                false_triggers=format_optional(row["false_trigger_count_mean"], ".1f"),
                missed_triggers=format_optional(row["missed_trigger_count_mean"], ".1f"),
            )
        )
    lines.append("")
    lines.append(f"Continuous Oja update denominator: `{continuous_updates:.0f}` Oja updates/seed.")
    return "\n".join(lines)


def lag_value(row: dict[str, object], key: str, fallback: float) -> float:
    value = row[key]
    if value is None:
        return fallback
    number = float(value)
    return number if math.isfinite(number) else fallback


def decision(summary: list[dict[str, object]], config: EventBurstConfig) -> tuple[str, str]:
    event = row_by_name(summary, "event_burst_oja")
    continuous = row_by_name(summary, "continuous_oja")
    frozen = row_by_name(summary, "frozen_initial")
    fixed = row_by_name(summary, "fixed_burst_oja")
    horizon = float(config.adaptation_horizon)

    event_updates = float(event["oja_updates_mean"])
    continuous_updates = float(continuous["oja_updates_mean"])
    event_wall = float(event["wall_time_sec_mean"])
    continuous_wall = float(continuous["wall_time_sec_mean"])
    materially_lower_updates = event_updates <= 0.50 * continuous_updates
    materially_lower_wall = event_wall <= 0.75 * continuous_wall
    switch_close = lag_value(event, "switch_lag_median", horizon + 1.0) <= lag_value(
        continuous, "switch_lag_median", horizon + 1.0
    ) + 20.0
    drift_close = lag_value(event, "drift_lag_median", horizon + 1.0) <= lag_value(
        continuous, "drift_lag_median", horizon + 1.0
    ) + 20.0
    switch_capture_close = float(event["captured_energy_post_switch_mean"]) >= 0.90 * float(
        continuous["captured_energy_post_switch_mean"]
    )
    drift_capture_close = float(event["captured_energy_drift_mean"]) >= 0.90 * float(
        continuous["captured_energy_drift_mean"]
    )
    event_dist = float(event["projector_distance_mean"])
    continuous_dist = float(continuous["projector_distance_mean"])
    distance_close = event_dist <= 1.25 * continuous_dist + 0.03
    event_capture = float(event["captured_energy_mean"])
    beats_frozen = event_capture >= float(frozen["captured_energy_mean"]) + 0.05
    beats_fixed = event_capture >= float(fixed["captured_energy_mean"]) + 0.02
    missed = float(event["missed_trigger_count_mean"])
    false_triggers = float(event["false_trigger_count_mean"])

    if (
        materially_lower_updates
        and materially_lower_wall
        and switch_close
        and drift_close
        and switch_capture_close
        and drift_capture_close
        and distance_close
        and beats_frozen
        and beats_fixed
        and missed < 1.0
        and false_triggers <= 2.0
    ):
        return (
            "revise/promote-control-signal",
            "event-burst Oja matched continuous-Oja adaptation within the local lag/capture/distance rule using <=50% of continuous Oja updates, <=75% of continuous wall time, and beat frozen/fixed schedules on captured energy.",
        )
    reasons: list[str] = []
    if not materially_lower_updates:
        reasons.append(f"event Oja updates {event_updates:.1f}/seed are not <=50% of continuous {continuous_updates:.1f}")
    if not materially_lower_wall:
        reasons.append(f"event wall time {event_wall / max(continuous_wall, 1.0e-12):.2f}x continuous is not <=0.75x")
    if not switch_close:
        reasons.append("event switch lag is not within 20 steps of continuous Oja")
    if not drift_close:
        reasons.append("event drift lag is not within 20 steps of continuous Oja")
    if not switch_capture_close:
        reasons.append("event post-switch captured energy is not >=90% of continuous Oja")
    if not drift_capture_close:
        reasons.append("event drift captured energy is not >=90% of continuous Oja")
    if not distance_close:
        reasons.append(f"event projector distance {event_dist:.4f} is not close to continuous {continuous_dist:.4f}")
    if not beats_frozen:
        reasons.append("event captured energy does not beat frozen by >=0.05")
    if not beats_fixed:
        reasons.append("event captured energy does not beat fixed low-frequency Oja by >=0.02")
    if missed >= 1.0:
        reasons.append(f"event detector missed {missed:.1f}/2 expected nonstationarity windows on average")
    if false_triggers > 2.0:
        reasons.append(f"event detector has {false_triggers:.1f} false triggers/seed on average")
    return ("stop", "; ".join(reasons))


def write_report(
    report_path: Path,
    metrics_path: Path,
    log_path: Path,
    run_id: str,
    config: EventBurstConfig,
    summary: list[dict[str, object]],
    oracle_wall_mean: float,
    total_wall: float,
    peak_rss_mb: float,
    commands: list[str],
) -> None:
    rec, reason = decision(summary, config)
    command_block = "\n".join(commands)
    text = f"""# C2 Event-Burst Oja Projector Maintenance Probe

## Summary
This CPU toy probe tests event-triggered/burst Oja only as low-rank projector state maintenance for a possible projection-refresh control signal. It does not use Oja as the optimizer update rule. On synthetic gradient streams with one abrupt subspace switch and one gradual drift, the gate recommendation is **{rec}**: {reason}

## Method
- Run ID: `{run_id}`
- Script: `/workspace/research/cycle-oja-optimizer-probes/oja_event_burst_projector_probe.py`
- Metrics artifact: `{metrics_path}`
- JSONL log: `{log_path}`
- Device and dtype: `{config.device}`, `{config.dtype}`
- Gradient stream: dimension `{config.dim}`, rank `{config.rank}`, steps `{config.steps}`, seeds `{','.join(str(seed) for seed in config.seeds)}`
- Nonstationarity: abrupt switch at step `{config.switch_step}`, gradual drift over steps `{config.drift_start}`-`{config.drift_end}`
- Oracle/reference: rolling-window top-`{config.rank}` SVD with window `{config.oracle_window}`, recomputed every step for measurement
- Periodic SVD baseline: same window, refresh period `{config.periodic_period}`
- Continuous Oja: one Oja update every step
- Event-burst Oja detector: trigger a `{config.burst_length}`-step Oja burst when current residual energy `1 - ||P g||^2 / ||g||^2` exceeds `max({config.detector_min_residual}, EMA + {config.detector_margin})` after warmup `{config.detector_warmup}`, with cooldown `{config.detector_cooldown}`
- Fixed low-frequency Oja: `{config.burst_length}` Oja updates every `{config.fixed_period}` steps
- Adaptation lag: first step after switch/drift where captured-energy/oracle-captured-energy stays >= `{config.adaptation_ratio}` for `{config.adaptation_consecutive}` consecutive steps within the local horizon
- Total wall time: `{total_wall:.3f}` seconds
- Mean oracle SVD measurement wall time per seed: `{oracle_wall_mean:.4f}` seconds
- Peak resident memory from `resource.getrusage`: `{peak_rss_mb:.1f}` MB

Commands run:

```bash
{command_block}
```

## Results
{metrics_table(summary)}

## Analysis
- Captured energy is `||P g||^2 / ||g||^2`; projector distance is normalized Frobenius distance to the rolling SVD oracle projector; update cosine is between diagnostic projected SGD directions `P g` and `P_oracle g`.
- The event detector is intentionally cheap: it uses only the current maintained projector and the current gradient, plus one scalar EMA. It does not inspect the rolling SVD oracle.
- False triggers are trigger steps outside the post-switch or drift evaluation windows. Missed triggers count the abrupt switch and gradual drift windows with no event trigger.
- The useful-control gate requires event-burst Oja to be close to continuous Oja on adaptation lag, post-switch/drift captured energy, and projector distance, while using `<=50%` of continuous Oja updates and `<=75%` of continuous wall time. The false-trigger budget is `<=2` per seed on average.
- Wall time is CPU Python/PyTorch toy timing. The update/refresh counts are included because they are a more stable proxy for algorithmic cost, but wall time remains part of the stop/promote rule.

## Negative And Null Findings
- A positive gate requires event-burst Oja to approach continuous Oja adaptation with materially fewer Oja updates and to beat both frozen and fixed low-frequency Oja. Failing this gate recommends stopping this adjacent direction rather than promoting it to neural runs.
- This probe can show state-maintenance behavior only. It cannot establish optimizer quality, convergence, memory savings, or GPU kernel efficiency.

## Limitations
- Synthetic gradient streams are Gaussian with controlled covariance changes; real neural gradients may have heavier tails, optimizer-coupled dynamics, layerwise scale changes, and warmup effects.
- Detector thresholds were hand-set once, not swept. A more favorable detector might exist, but that would need to beat fixed schedules after accounting for tuning complexity.
- The rolling SVD oracle is used as a measurement reference, not a feasible optimizer-side cost at neural scale.
- Single CPU toy timings should not be interpreted as implementation-level performance claims.

## Next Gate Recommendation
**{rec}**. {reason}
"""
    report_path.write_text(text, encoding="utf-8")


def append_main_report(main_report: Path, focused_report: Path, run_id: str, rec: str, reason: str) -> None:
    existing = main_report.read_text(encoding="utf-8") if main_report.exists() else ""
    marker = f"- Event-burst projector-maintenance report `{focused_report}` from run `{run_id}`."
    if marker in existing:
        return
    addition = (
        "\n\n## Event-Burst Oja Projector Maintenance Update\n"
        f"{marker}\n"
        f"- Gate recommendation after event-burst state-maintenance probe: **{rec}**. {reason}\n"
        "- Note: this corrected decision gate supersedes `C2_event_burst_oja_projector_20260501T020116Z`, "
        "which used a too-loose promotion rule that did not require wall-time reduction or captured-energy "
        "closeness to continuous Oja.\n"
    )
    main_report.write_text(existing.rstrip() + addition + "\n", encoding="utf-8")


def self_test() -> None:
    config = EventBurstConfig(
        dim=24,
        rank=3,
        steps=72,
        seeds=(0,),
        switch_step=24,
        drift_start=44,
        drift_end=60,
        oracle_window=12,
        periodic_period=16,
        burst_length=6,
        fixed_period=18,
        detector_warmup=10,
        detector_cooldown=8,
        adaptation_horizon=24,
        adaptation_consecutive=3,
    )
    stream = make_stream(config, seed=0)
    oracle = make_oracle(config, stream)
    init_vectors = oracle.projectors[config.oracle_window - 1]
    rows = [run_strategy(strategy, config, stream, oracle, init_vectors, seed=0) for strategy in STRATEGIES]
    if len(rows) != len(STRATEGIES):
        raise AssertionError("self-test did not run all strategies")
    for row in rows:
        if row.nonfinite:
            raise AssertionError(f"{row.strategy} produced nonfinite values")
        if not (0.0 <= row.captured_energy_mean <= 1.0):
            raise AssertionError(f"{row.strategy} captured energy outside [0, 1]")
    oracle_row = next(row for row in rows if row.strategy == "rolling_svd_oracle")
    if oracle_row.projector_distance_mean > 1.0e-3:
        raise AssertionError("oracle should have zero distance to itself")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--dim", type=int, default=EventBurstConfig.dim)
    parser.add_argument("--rank", type=int, default=EventBurstConfig.rank)
    parser.add_argument("--steps", type=int, default=EventBurstConfig.steps)
    parser.add_argument("--seeds", type=parse_seeds, default=EventBurstConfig.seeds)
    parser.add_argument("--switch-step", type=int, default=EventBurstConfig.switch_step)
    parser.add_argument("--drift-start", type=int, default=EventBurstConfig.drift_start)
    parser.add_argument("--drift-end", type=int, default=EventBurstConfig.drift_end)
    parser.add_argument("--oracle-window", type=int, default=EventBurstConfig.oracle_window)
    parser.add_argument("--periodic-period", type=int, default=EventBurstConfig.periodic_period)
    parser.add_argument("--burst-length", type=int, default=EventBurstConfig.burst_length)
    parser.add_argument("--fixed-period", type=int, default=EventBurstConfig.fixed_period)
    parser.add_argument("--detector-margin", type=float, default=EventBurstConfig.detector_margin)
    parser.add_argument("--detector-min-residual", type=float, default=EventBurstConfig.detector_min_residual)
    parser.add_argument("--write-report", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        if args.run_id is None and not args.write_report:
            return

    config = EventBurstConfig(
        dim=args.dim,
        rank=args.rank,
        steps=args.steps,
        seeds=args.seeds,
        switch_step=args.switch_step,
        drift_start=args.drift_start,
        drift_end=args.drift_end,
        oracle_window=args.oracle_window,
        periodic_period=args.periodic_period,
        burst_length=args.burst_length,
        fixed_period=args.fixed_period,
        detector_margin=args.detector_margin,
        detector_min_residual=args.detector_min_residual,
    )
    if config.device != "cpu":
        raise ValueError("This C2 event-burst probe is intentionally CPU-only")

    run_id = args.run_id or f"C2_event_burst_oja_projector_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    log_path = Path(f"/workspace/logs/C2_{run_id}.jsonl")
    metrics_path = SCRIPT_DIR / f"{run_id}_metrics.json"
    focused_report_path = SCRIPT_DIR / f"{run_id}_report.md"
    main_report_path = Path("/workspace/reports/C2_optimizer_probes.md")
    logger = probe.JsonlLogger(log_path, run_id, config)  # type: ignore[arg-type]
    compile_command = (
        "uv run --with torch python -m py_compile "
        "/workspace/research/cycle-oja-optimizer-probes/oja_event_burst_projector_probe.py"
    )
    self_test_command = (
        "uv run --with torch python "
        "/workspace/research/cycle-oja-optimizer-probes/oja_event_burst_projector_probe.py --self-test"
    )
    run_command = (
        "uv run --with torch python "
        "/workspace/research/cycle-oja-optimizer-probes/oja_event_burst_projector_probe.py "
        f"--run-id {run_id} --write-report"
    )

    logger.emit(
        "run_start",
        "setup",
        0,
        "starting",
        message="starting C2 event-burst Oja projector maintenance probe",
        extra={
            "config": {
                **asdict(config),
                "strategies": STRATEGIES,
                "torch_version": torch.__version__,
                "python": platform.python_version(),
                "platform": platform.platform(),
            }
        },
    )

    rows: list[StrategyResult] = []
    oracle_walls: list[float] = []
    total_start = time.perf_counter()
    stopped_for_budget = False
    for seed in config.seeds:
        stream = make_stream(config, seed)
        oracle = make_oracle(config, stream)
        oracle_walls.append(oracle.wall_time_sec)
        init_vectors = oracle.projectors[config.oracle_window - 1]
        for strategy in STRATEGIES:
            row = run_strategy(strategy, config, stream, oracle, init_vectors, seed)
            rows.append(row)
            logger.emit(
                "eval",
                "eval",
                config.steps,
                "ok" if not row.nonfinite else "warning",
                metrics={
                    "captured_energy_mean": row.captured_energy_mean,
                    "projector_distance_mean": row.projector_distance_mean,
                    "update_cos_to_oracle_mean": row.update_cos_to_oracle_mean,
                    "wall_time_sec": row.wall_time_sec,
                    "oja_updates": float(row.oja_updates),
                    "svd_refreshes": float(row.svd_refreshes),
                    "trigger_count": float(row.trigger_count),
                    "false_trigger_count": float(row.false_trigger_count),
                    "missed_trigger_count": float(row.missed_trigger_count),
                },
                message=f"completed {strategy} seed={seed}",
                extra={"strategy": strategy, "seed": seed},
            )
            if row.nonfinite:
                stopped_for_budget = True
                break
            if time.perf_counter() - total_start > config.max_wall_time_sec:
                stopped_for_budget = True
                logger.emit(
                    "warning",
                    "eval",
                    config.steps,
                    "stopped",
                    message="stopping because wall-time budget was exceeded",
                )
                break
        if stopped_for_budget:
            break

    total_wall = time.perf_counter() - total_start
    summary = summarize(rows)
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    rec, reason = decision(summary, config)
    payload = {
        "schema": SCHEMA,
        "run_id": run_id,
        "config": asdict(config),
        "strategies": STRATEGIES,
        "rows": [asdict(row) for row in rows],
        "summary": summary,
        "oracle_wall_time_sec_mean": finite_mean(oracle_walls),
        "total_wall_time_sec": total_wall,
        "peak_rss_mb": peak_rss_mb,
        "recommendation": rec,
        "recommendation_reason": reason,
        "stopped_for_budget_or_nonfinite": stopped_for_budget,
    }
    metrics_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.write_report:
        write_report(
            focused_report_path,
            metrics_path,
            log_path,
            run_id,
            config,
            summary,
            float(finite_mean(oracle_walls) or 0.0),
            total_wall,
            peak_rss_mb,
            [compile_command, self_test_command, run_command],
        )
        append_main_report(main_report_path, focused_report_path, run_id, rec, reason)

    logger.emit(
        "run_end",
        "done",
        config.steps,
        "completed" if not stopped_for_budget else "stopped",
        metrics={"total_wall_time_sec": total_wall, "peak_rss_mb": peak_rss_mb},
        message=f"recommendation={rec}: {reason}",
        extra={"artifacts": {"metrics": str(metrics_path), "report": str(focused_report_path)}},
    )
    print(metrics_table(summary))
    print(f"\nRecommendation: {rec}. {reason}")
    print(f"Metrics: {metrics_path}")
    if args.write_report:
        print(f"Report: {focused_report_path}")


if __name__ == "__main__":
    main()
