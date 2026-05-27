#!/usr/bin/env python3
"""Compare Oja projected-tail against explicit projector+residual baselines.

This is a companion script for the C2 optimizer-probes cycle. It intentionally
reuses the tiny synthetic quadratic defaults and optimizer hyperparameters from
``oja_quadratic_probe.py`` while keeping the original probe stable.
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
PROJECTOR_BASELINES = {
    "frozen_random_projector_sgd_tail",
    "oracle_topk_projector_sgd_tail",
    "periodic_svd_projector_sgd_tail",
    "rolling_svd_projector_sgd_tail",
}
COMPARATOR_VARIANTS = (
    "adam",
    "sgd",
    "oja_projected_sgd_tail",
    "frozen_random_projector_sgd_tail",
    "oracle_topk_projector_sgd_tail",
    "periodic_svd_projector_sgd_tail",
    "rolling_svd_projector_sgd_tail",
)


@dataclass
class ComparatorResult:
    optimizer: str
    seed: int
    final_loss: float
    initial_loss: float
    min_loss: float
    steps_to_threshold: int | None
    steps_completed: int
    wall_time_sec: float
    lr: float
    tail_lr: float | None
    mean_cos_to_oja_tail: float | None
    mean_residual_energy: float | None
    max_residual_energy: float | None
    projector_refreshes: int
    projector_refresh_wall_sec: float
    diagnostic_oja_wall_sec: float
    nonfinite: bool


def parse_seeds(text: str) -> tuple[int, ...]:
    return probe.parse_seeds(text)


def finite_mean(values: Iterable[float | None]) -> float | None:
    vals = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    if not vals:
        return None
    return float(torch.tensor(vals, dtype=torch.float64).mean().item())


def finite_std(values: Iterable[float]) -> float:
    vals = [float(value) for value in values if math.isfinite(float(value))]
    if not vals:
        return float("nan")
    return float(torch.tensor(vals, dtype=torch.float64).std(unbiased=False).item())


def finite_max(values: Iterable[float | None]) -> float | None:
    vals = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    if not vals:
        return None
    return max(vals)


def cosine(a: torch.Tensor, b: torch.Tensor, eps: float = 1.0e-12) -> float:
    denom = a.norm() * b.norm()
    if float(denom.item()) <= eps:
        return float("nan")
    return float(torch.dot(a, b).div(denom).clamp(-1.0, 1.0).item())


def random_orthonormal(dim: int, rank: int, dtype: torch.dtype, device: torch.device, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    matrix = torch.randn(dim, rank, generator=gen, dtype=dtype).to(device)
    vectors, _ = torch.linalg.qr(matrix, mode="reduced")
    return vectors


def projected_tail_update(
    grad: torch.Tensor,
    vectors: torch.Tensor,
    lr: float,
    tail_lr: float,
) -> tuple[torch.Tensor, float]:
    coeff = vectors.T @ grad
    projected = vectors @ coeff
    residual = grad - projected
    grad_norm_sq = float(grad.square().sum().item())
    residual_energy = float(residual.square().sum().div(max(grad_norm_sq, 1.0e-30)).item())
    update = -lr * projected - tail_lr * residual
    return update, residual_energy


def oja_tail_update_for_grad(
    grad: torch.Tensor,
    state: probe.OjaState,
    lr: float,
    tail_lr: float,
) -> tuple[torch.Tensor, float]:
    state.update(grad)
    return projected_tail_update(grad, state.vectors, lr, tail_lr)


class RecentGradientSvdProjector:
    """Top-k projector from a recent gradient matrix, recomputed on a schedule."""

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
        gradients = torch.stack(tuple(self.buffer), dim=0)
        try:
            _, _, vh = torch.linalg.svd(gradients, full_matrices=False)
            vectors = vh[: self.rank].T.contiguous()
            if vectors.shape[1] < self.rank:
                return
            self.vectors, _ = torch.linalg.qr(vectors, mode="reduced")
            self.refreshes += 1
        finally:
            self.refresh_wall_sec += time.perf_counter() - start


def make_reference_optimizer(name: str, config: probe.ProbeConfig, seed: int) -> object:
    spec = probe.optimizer_specs(config)[name]
    return probe.make_optimizer(name, spec, config, seed)


def run_one_comparator(
    name: str,
    config: probe.ProbeConfig,
    problem: probe.Problem,
    seed: int,
    logger: probe.JsonlLogger,
    *,
    periodic_window: int,
    periodic_period: int,
    rolling_window: int,
) -> ComparatorResult:
    dtype = getattr(torch, config.dtype)
    device = torch.device(config.device)
    projected_spec = probe.optimizer_specs(config)["oja_projected_sgd_tail"]
    if projected_spec.tail_lr is None:
        raise ValueError("oja_projected_sgd_tail requires tail_lr")
    lr = projected_spec.lr
    tail_lr = projected_spec.tail_lr

    theta = torch.zeros_like(problem.theta_star)
    initial_loss = float(probe.population_loss(theta, problem).item())
    min_loss = initial_loss
    steps_to_threshold: int | None = None
    nonfinite = False
    steps_completed = 0

    opt: object | None = None
    fixed_vectors: torch.Tensor | None = None
    svd_projector: RecentGradientSvdProjector | None = None
    shadow_oja: probe.OjaState | None = None
    cos_to_oja: list[float] = []
    residual_energies: list[float] = []
    diagnostic_oja_wall_sec = 0.0

    if name in {"adam", "sgd", "oja_projected_sgd_tail"}:
        opt = make_reference_optimizer(name, config, seed)
    elif name == "frozen_random_projector_sgd_tail":
        fixed_vectors = random_orthonormal(config.dim, config.rank, dtype, device, 20_000 + seed)
        shadow_oja = probe.OjaState(
            config.dim, config.rank, dtype, device, 10_000 + seed, config.oja_lr, config.oja_beta, config.oja_eps
        )
    elif name == "oracle_topk_projector_sgd_tail":
        fixed_vectors = problem.basis[:, : config.rank].contiguous()
        shadow_oja = probe.OjaState(
            config.dim, config.rank, dtype, device, 10_000 + seed, config.oja_lr, config.oja_beta, config.oja_eps
        )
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
        shadow_oja = probe.OjaState(
            config.dim, config.rank, dtype, device, 10_000 + seed, config.oja_lr, config.oja_beta, config.oja_eps
        )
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
        shadow_oja = probe.OjaState(
            config.dim, config.rank, dtype, device, 10_000 + seed, config.oja_lr, config.oja_beta, config.oja_eps
        )
    else:
        raise ValueError(f"unknown comparator {name}")

    start = time.perf_counter()
    for step in range(1, config.steps + 1):
        grad = probe.stochastic_grad(theta, problem.xs[step - 1], problem.ys[step - 1])
        theta_before = theta
        update: torch.Tensor
        residual_energy: float | None = None

        if name in {"adam", "sgd"}:
            if opt is None:
                raise RuntimeError("reference optimizer was not initialized")
            theta = opt.step(theta, grad)  # type: ignore[attr-defined]
            update = theta - theta_before
        elif name == "oja_projected_sgd_tail":
            if opt is None:
                raise RuntimeError("Oja optimizer was not initialized")
            state = getattr(opt, "state")
            state.update(grad)
            update, residual_energy = projected_tail_update(grad, state.vectors, lr, tail_lr)
            theta = theta + update
            cos_to_oja.append(1.0)
            residual_energies.append(residual_energy)
        else:
            if fixed_vectors is None and svd_projector is None:
                raise RuntimeError("projector baseline was not initialized")
            if svd_projector is not None:
                svd_projector.observe_and_maybe_refresh(grad, step)
                vectors = svd_projector.vectors
            else:
                vectors = fixed_vectors
            if vectors is None:
                raise RuntimeError("projector vectors missing")
            update, residual_energy = projected_tail_update(grad, vectors, lr, tail_lr)
            theta = theta + update
            if shadow_oja is None:
                raise RuntimeError("shadow Oja state was not initialized")
            diagnostic_start = time.perf_counter()
            oja_update, _ = oja_tail_update_for_grad(grad, shadow_oja, lr, tail_lr)
            cos_value = cosine(update, oja_update)
            diagnostic_oja_wall_sec += time.perf_counter() - diagnostic_start
            cos_to_oja.append(cos_value)
            residual_energies.append(residual_energy)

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
        loss = float(probe.population_loss(theta, problem).item())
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
        min_loss = min(min_loss, loss)
        steps_completed = step
        if steps_to_threshold is None and loss <= config.threshold:
            steps_to_threshold = step
        if step % config.log_every == 0 or step == 1 or step == config.steps:
            logger.emit(
                "train_step",
                "train",
                step,
                "running",
                metrics={
                    "loss": loss,
                    "lr": lr if name != "adam" else probe.optimizer_specs(config)["adam"].lr,
                    "tail_lr": tail_lr if name not in {"adam", "sgd"} else 0.0,
                    "cos_to_oja_tail": finite_mean(cos_to_oja),
                    "residual_energy": finite_mean(residual_energies),
                },
                message=f"comparator {name} seed={seed}",
                extra={"optimizer": name, "seed": seed},
            )

    raw_wall = time.perf_counter() - start
    wall = max(raw_wall - diagnostic_oja_wall_sec, 0.0)
    final_loss = float(probe.population_loss(theta, problem).item())
    refreshes = svd_projector.refreshes if svd_projector is not None else 0
    refresh_wall = svd_projector.refresh_wall_sec if svd_projector is not None else 0.0
    spec = probe.optimizer_specs(config).get(name)
    return ComparatorResult(
        optimizer=name,
        seed=seed,
        final_loss=final_loss,
        initial_loss=initial_loss,
        min_loss=min_loss,
        steps_to_threshold=steps_to_threshold,
        steps_completed=steps_completed,
        wall_time_sec=wall,
        lr=spec.lr if spec is not None else lr,
        tail_lr=spec.tail_lr if spec is not None else (tail_lr if name not in {"adam", "sgd"} else None),
        mean_cos_to_oja_tail=finite_mean(cos_to_oja),
        mean_residual_energy=finite_mean(residual_energies),
        max_residual_energy=finite_max(residual_energies),
        projector_refreshes=refreshes,
        projector_refresh_wall_sec=refresh_wall,
        diagnostic_oja_wall_sec=diagnostic_oja_wall_sec,
        nonfinite=nonfinite,
    )


def summarize(rows: list[ComparatorResult]) -> list[dict[str, object]]:
    grouped: dict[str, list[ComparatorResult]] = {}
    for row in rows:
        grouped.setdefault(row.optimizer, []).append(row)

    summary: list[dict[str, object]] = []
    for name in COMPARATOR_VARIANTS:
        items = grouped.get(name, [])
        if not items:
            continue
        final_losses = [row.final_loss for row in items]
        walls = [row.wall_time_sec for row in items]
        threshold_steps = [row.steps_to_threshold for row in items if row.steps_to_threshold is not None]
        summary.append(
            {
                "optimizer": name,
                "seeds": len(items),
                "final_loss_mean": float(torch.tensor(final_losses, dtype=torch.float64).mean().item()),
                "final_loss_std": finite_std(final_losses),
                "min_final_loss": min(final_losses),
                "max_final_loss": max(final_losses),
                "threshold_hits": len(threshold_steps),
                "steps_to_threshold_median": (
                    float(torch.tensor(threshold_steps, dtype=torch.float64).median().item())
                    if threshold_steps
                    else None
                ),
                "wall_time_sec_mean": float(torch.tensor(walls, dtype=torch.float64).mean().item()),
                "wall_time_sec_std": finite_std(walls),
                "mean_cos_to_oja_tail": finite_mean(row.mean_cos_to_oja_tail for row in items),
                "mean_residual_energy": finite_mean(row.mean_residual_energy for row in items),
                "max_residual_energy": finite_max(row.max_residual_energy for row in items),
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


def comparator_table(summary: list[dict[str, object]]) -> str:
    adam_wall = float(row_by_name(summary, "adam")["wall_time_sec_mean"])
    oja_wall = float(row_by_name(summary, "oja_projected_sgd_tail")["wall_time_sec_mean"])
    lines = [
        "| Optimizer | Final loss mean | Final loss std | Threshold hits | Median step | Wall/seed (s) | Wall/Adam | Wall/Oja-tail | Cos to Oja-tail | Residual energy | SVD refreshes |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary:
        median = row["steps_to_threshold_median"]
        median_text = "n/a" if median is None else f"{float(median):.0f}"
        wall = float(row["wall_time_sec_mean"])
        lines.append(
            "| {name} | {loss:.6g} | {std:.3g} | {hits}/{seeds} | {median} | {wall:.4f} | {adam_ratio:.2f}x | {oja_ratio:.2f}x | {cos} | {res} | {refreshes} |".format(
                name=row["optimizer"],
                loss=float(row["final_loss_mean"]),
                std=float(row["final_loss_std"]),
                hits=int(row["threshold_hits"]),
                seeds=int(row["seeds"]),
                median=median_text,
                wall=wall,
                adam_ratio=wall / adam_wall,
                oja_ratio=wall / oja_wall,
                cos=format_optional(row["mean_cos_to_oja_tail"], ".4f"),
                res=format_optional(row["mean_residual_energy"], ".4f"),
                refreshes=format_optional(row["projector_refreshes_mean"], ".1f"),
            )
        )
    return "\n".join(lines)


def decision(summary: list[dict[str, object]]) -> tuple[str, str]:
    oja = row_by_name(summary, "oja_projected_sgd_tail")
    oja_loss = float(oja["final_loss_mean"])
    oja_wall = float(oja["wall_time_sec_mean"])
    matching: list[str] = []
    faster_losses: list[str] = []
    for name in PROJECTOR_BASELINES:
        row = row_by_name(summary, name)
        loss = float(row["final_loss_mean"])
        wall = float(row["wall_time_sec_mean"])
        if loss <= 1.1 * oja_loss and wall < oja_wall:
            matching.append(f"{name} loss={loss:.6g}, wall={wall / oja_wall:.2f}x Oja")
        elif wall < oja_wall:
            faster_losses.append(f"{name} loss={loss:.6g}, wall={wall / oja_wall:.2f}x Oja")

    if matching:
        return (
            "stop/reposition",
            "explicit projector+residual baselines match Oja within 10% loss at lower wall time: "
            + "; ".join(sorted(matching)),
        )

    best_baseline = min((row_by_name(summary, name) for name in PROJECTOR_BASELINES), key=lambda row: float(row["final_loss_mean"]))
    if float(best_baseline["final_loss_mean"]) > 1.1 * oja_loss:
        return (
            "revise",
            "Oja wins this stationary comparator on loss, but this probe has no nonstationary/adaptation metric; the cheapest next gate is a drifting-basis quadratic with the same explicit baselines.",
        )

    return (
        "revise",
        "explicit baselines are competitive but did not satisfy the strict lower-wall match rule in this run: "
        + "; ".join(sorted(faster_losses)),
    )


def cost_path_note() -> str:
    return """## Cost Path To <=1.5x Adam
- QR frequency: per-step QR is the largest obvious constant in this toy implementation. Running QR every `m` steps or only when `V^T V` drifts would cut cost, but the method becomes partly stale between corrections and the continuous-Oja claim weakens as `m` grows.
- Rank: wall cost scales with `O(dk)` matvecs plus `O(dk^2)`/QR terms. Keeping rank very small per tensor or layer is the simplest route to `<=1.5x`, but low rank is also the failure mode that required a residual SGD tail here.
- Fused matvecs: `V^T g`, `V coeff`, and residual construction should be fused or implemented with grouped foreach/block kernels. This preserves the update mathematically, but only removes Python/kernel-launch overhead; it does not solve QR cost.
- Per-layer grouping: grouping small tensors into blocks can amortize launches and QR calls. It changes the covariance object being tracked, so it needs a separate validity check against true per-layer Oja behavior.
- No-QR approximations: column normalization, occasional Gram correction, or GHA/Sanger-style triangular competition can reduce orthonormalization cost. These may preserve an approximate online subspace, but drift and vector collapse directly affect projector quality and must be measured with `||V^T V - I||` and loss.
- Reset-only updates: updating Oja only during warmup, phase changes, or fixed reset windows would be much cheaper and close to periodic projector baselines. It likely no longer supports the distinguishing claim of continuous online Oja replacing optimizer memory unless adaptation metrics show resets are enough.
"""


def write_focused_report(
    report_path: Path,
    metrics_path: Path,
    log_path: Path,
    run_id: str,
    config: probe.ProbeConfig,
    summary: list[dict[str, object]],
    total_wall: float,
    peak_rss_mb: float,
    command: str,
    periodic_window: int,
    periodic_period: int,
    rolling_window: int,
) -> None:
    rec, reason = decision(summary)
    text = f"""# C2 Projector-Residual Comparator

## Summary
This CPU comparator tests whether `oja_projected_sgd_tail` adds value beyond cheaper explicit projector plus residual-SGD baselines on the same synthetic quadratic defaults. All projector-residual variants use the inherited Oja-tail scales: low-rank LR `0.012`, tail LR `0.003`, rank `{config.rank}`, steps `{config.steps}`, seeds `{','.join(str(seed) for seed in config.seeds)}`.

Recommendation: **{rec}**. {reason}

## Method
- Run ID: `{run_id}`
- Script: `/workspace/research/cycle-oja-optimizer-probes/oja_projector_residual_comparator.py`
- Metrics artifact: `{metrics_path}`
- JSONL log: `{log_path}`
- Device and dtype: `{config.device}`, `{config.dtype}`
- Problem: vector dimension `{config.dim}`, Oja rank `{config.rank}`, signal rank `{config.signal_rank}`, batch size `{config.batch_size}`
- Periodic SVD projector: recent-gradient window `{periodic_window}`, recompute period `{periodic_period}`
- Rolling SVD projector: recent-gradient window `{rolling_window}`, recompute every step after the window has rank support
- Total wall time: `{total_wall:.3f}` seconds
- Peak resident memory from `resource.getrusage`: `{peak_rss_mb:.1f}` MB

Command run:

```bash
{command}
```

For each explicit projector baseline, update cosine is measured against a shadow `oja_projected_sgd_tail` update on the same gradient stream and parameter trajectory. Shadow Oja time is diagnostic-only and is subtracted from the reported optimizer wall time, while SVD refresh time remains charged to SVD baselines. Residual energy is `||g - P g||^2 / ||g||^2` for the projector used by that optimizer on that step. Adam and SGD are included as trajectory references and have no projector residual metric.

## Metrics
{comparator_table(summary)}

## Interpretation
- The decision rule is applied directly against `oja_projected_sgd_tail`: if an explicit projector+residual baseline is within `10%` of Oja final loss at lower wall time, C2 should stop or reposition rather than promote continuous Oja as adding value on this gate.
- The oracle projector is an optimistic explicit baseline using the known top problem basis. The frozen random projector tests whether the residual tail is doing most of the useful work without adaptation. Periodic and rolling SVD projectors test cheaper recompute schedules closer to GaLore-style projector maintenance.
- Same-trajectory cosine near `1.0` means the explicit baseline is making nearly the same local step as Oja-tail on its own path. Residual energy shows how much gradient energy is handled by the tail rather than the low-rank projector.

{cost_path_note()}
## Limitations
- This is still a CPU toy quadratic, not neural training.
- The problem is stationary, so this run cannot show a nonstationary adaptation advantage for continuous Oja.
- Learning rates were inherited rather than independently swept for each baseline.
- SVD baselines are simple dense PyTorch implementations for timing comparability at this tiny dimension, not optimized GaLore kernels.

## Next Gate Recommendation
**{rec.capitalize()}**. {reason}
"""
    report_path.write_text(text, encoding="utf-8")


def append_main_report(main_report: Path, focused_report: Path, run_id: str, rec: str, reason: str) -> None:
    existing = main_report.read_text(encoding="utf-8") if main_report.exists() else ""
    marker = f"- Comparator report `{focused_report}` from run `{run_id}`."
    if marker in existing:
        return
    addition = (
        "\n\n## Projector-Residual Comparator Update\n"
        f"{marker}\n"
        f"- Gate recommendation after comparator: **{rec}**. {reason}\n"
    )
    main_report.write_text(existing.rstrip() + addition + "\n", encoding="utf-8")


def self_test() -> None:
    config = probe.ProbeConfig(steps=8, batch_size=8, seeds=(0,))
    logger = probe.JsonlLogger(
        Path("/workspace/logs/C2_projector_residual_comparator_selftest.jsonl"),
        "C2_projector_residual_comparator_selftest",
        config,
    )
    problem = probe.make_problem(config, seed=0)
    rows = [
        run_one_comparator(
            name,
            config,
            problem,
            0,
            logger,
            periodic_window=4,
            periodic_period=4,
            rolling_window=4,
        )
        for name in ("oja_projected_sgd_tail", "oracle_topk_projector_sgd_tail", "periodic_svd_projector_sgd_tail")
    ]
    summary = summarize(rows)
    if len(summary) != 3:
        raise AssertionError("self-test did not summarize all comparator variants")
    for row in rows:
        if row.steps_completed != config.steps:
            raise AssertionError(f"{row.optimizer} did not finish self-test steps")
        if not math.isfinite(row.final_loss):
            raise AssertionError(f"{row.optimizer} produced nonfinite final loss")
    oracle = next(row for row in rows if row.optimizer == "oracle_topk_projector_sgd_tail")
    if oracle.mean_residual_energy is None or oracle.mean_residual_energy < -1.0e-7:
        raise AssertionError("oracle residual energy should be finite and nonnegative")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--steps", type=int, default=probe.ProbeConfig.steps)
    parser.add_argument("--batch-size", type=int, default=probe.ProbeConfig.batch_size)
    parser.add_argument("--dim", type=int, default=probe.ProbeConfig.dim)
    parser.add_argument("--rank", type=int, default=probe.ProbeConfig.rank)
    parser.add_argument("--seeds", type=parse_seeds, default=probe.ProbeConfig.seeds)
    parser.add_argument("--threshold", type=float, default=probe.ProbeConfig.threshold)
    parser.add_argument("--periodic-window", type=int, default=64)
    parser.add_argument("--periodic-period", type=int, default=50)
    parser.add_argument("--rolling-window", type=int, default=16)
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
        raise ValueError("This C2 comparator is intentionally CPU-only")
    if config.rank > config.dim:
        raise ValueError("rank must be <= dim")

    run_id = args.run_id or f"C2_projector_residual_comparator_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    log_path = Path(f"/workspace/logs/C2_{run_id}.jsonl")
    metrics_path = SCRIPT_DIR / f"{run_id}_metrics.json"
    focused_report_path = SCRIPT_DIR / f"{run_id}_report.md"
    main_report_path = Path("/workspace/reports/C2_optimizer_probes.md")
    logger = probe.JsonlLogger(log_path, run_id, config)

    command = (
        "uv run --with torch python "
        "/workspace/research/cycle-oja-optimizer-probes/oja_projector_residual_comparator.py "
        f"--run-id {run_id} --write-report"
    )
    logger.emit(
        "run_start",
        "setup",
        0,
        "starting",
        message="starting C2 projector-residual comparator",
        extra={
            "config": {
                **asdict(config),
                "comparator_variants": COMPARATOR_VARIANTS,
                "periodic_window": args.periodic_window,
                "periodic_period": args.periodic_period,
                "rolling_window": args.rolling_window,
                "torch_version": torch.__version__,
                "python": platform.python_version(),
                "platform": platform.platform(),
            }
        },
    )

    rows: list[ComparatorResult] = []
    total_start = time.perf_counter()
    stopped_for_budget = False
    for seed in config.seeds:
        problem = probe.make_problem(config, seed)
        for name in COMPARATOR_VARIANTS:
            result = run_one_comparator(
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
                    "min_loss": result.min_loss,
                    "wall_time_sec": result.wall_time_sec,
                    "mean_cos_to_oja_tail": result.mean_cos_to_oja_tail,
                    "mean_residual_energy": result.mean_residual_energy,
                    "projector_refresh_wall_sec": result.projector_refresh_wall_sec,
                },
                message=f"completed comparator {name} seed={seed}",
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
                    message="stopping because C2 comparator wall-time budget was exceeded",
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
        "comparator_variants": COMPARATOR_VARIANTS,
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
        message="completed C2 projector-residual comparator",
        extra={"artifacts": metrics["artifacts"], "summary": summary, "decision": metrics["decision"]},
    )

    print(comparator_table(summary))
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
