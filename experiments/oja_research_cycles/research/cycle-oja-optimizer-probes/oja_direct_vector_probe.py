#!/usr/bin/env python3
"""Tiny CPU probe for direct-leading-vector Oja optimizer rules.

The direct variants use the leading Oja covariance vector as the whole update
axis, rather than projecting the full gradient into an Oja subspace.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import resource
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import torch


SCHEMA = "ml-pytorch-experiment-v1"
WORKSPACE = Path("/workspace/research/cycle-oja-optimizer-probes")
CENTRAL_REPORT = Path("/workspace/reports/C2_optimizer_probes.md")
LOG_DIR = Path("/workspace/logs")


@dataclass(frozen=True)
class ProbeConfig:
    dim: int = 16
    rank: int = 1
    steps: int = 240
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    threshold: float = 1.0e-3
    target_norm: float = 1.0
    background_noise_std: float = 0.05
    top_noise_std: float = 2.0
    dtype: str = "float32"
    device: str = "cpu"
    oja_lr: float = 0.05
    oja_beta: float = 0.98
    oja_eps: float = 1.0e-8
    log_every: int = 60
    max_wall_time_sec: float = 600.0


@dataclass(frozen=True)
class TaskSpec:
    name: str
    target_axis: int
    covariance_top_axis: int


@dataclass
class RunResult:
    task: str
    optimizer: str
    seed: int
    initial_loss: float
    final_loss: float
    min_loss: float
    steps_to_threshold: int | None
    steps_completed: int
    wall_time_sec: float
    nonfinite: bool
    sign_flips: int | None
    mean_cos_to_sgd: float | None
    mean_cos_to_norm_momentum: float | None
    mean_cos_to_adam: float | None
    mean_cos_to_sign_grad: float | None
    mean_cos_to_normalized_grad: float | None
    mean_cos_to_direct_random: float | None
    mean_oja_align_cov_top: float | None
    final_oja_align_cov_top: float | None
    mean_oja_align_mean_descent: float | None
    final_oja_align_mean_descent: float | None


class JsonlLogger:
    def __init__(self, path: Path, run_id: str, config: ProbeConfig) -> None:
        self.path = path
        self.run_id = run_id
        self.config = config
        path.parent.mkdir(parents=True, exist_ok=True)

    def emit(
        self,
        event: str,
        phase: str,
        step: int,
        status: str,
        *,
        metrics: dict[str, float] | None = None,
        message: str = "",
        extra: dict[str, object] | None = None,
    ) -> None:
        record: dict[str, object] = {
            "schema": SCHEMA,
            "run_id": self.run_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": event,
            "phase": phase,
            "step": step,
            "epoch": None,
            "status": status,
            "message": message,
        }
        if metrics:
            record["metrics"] = metrics
        if extra:
            record.update(extra)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")


def parse_seeds(text: str) -> tuple[int, ...]:
    seeds = tuple(int(part.strip()) for part in text.split(",") if part.strip())
    if not seeds:
        raise argparse.ArgumentTypeError("at least one seed is required")
    return seeds


def unit_axis(dim: int, axis: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    vec = torch.zeros(dim, dtype=dtype, device=device)
    vec[axis] = 1.0
    return vec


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


def cosine(a: torch.Tensor, b: torch.Tensor, eps: float = 1.0e-12) -> float:
    denom = a.norm() * b.norm()
    if float(denom.item()) <= eps:
        return float("nan")
    return float(torch.dot(a, b).div(denom).clamp(-1.0, 1.0).item())


def normalize(vec: torch.Tensor, eps: float = 1.0e-12) -> torch.Tensor:
    norm = vec.norm()
    if float(norm.item()) <= eps:
        return torch.zeros_like(vec)
    return vec / norm


def loss(theta: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return 0.5 * (theta - target).square().sum()


def mean_grad(theta: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return theta - target


def make_noise(config: ProbeConfig, task: TaskSpec, seed: int) -> torch.Tensor:
    dtype = getattr(torch, config.dtype)
    device = torch.device(config.device)
    gen = torch.Generator(device="cpu").manual_seed(1000 * seed + 17 * task.covariance_top_axis)
    noise = config.background_noise_std * torch.randn(config.steps, config.dim, generator=gen, dtype=dtype)
    noise[:, task.covariance_top_axis] = (
        config.top_noise_std * torch.randn(config.steps, generator=gen, dtype=dtype)
    )
    return noise.to(device)


class OjaState:
    def __init__(self, dim: int, rank: int, dtype: torch.dtype, device: torch.device, seed: int, lr: float, beta: float) -> None:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        init = torch.randn(dim, rank, generator=gen, dtype=dtype).to(device)
        self.vectors, _ = torch.linalg.qr(init, mode="reduced")
        self.eigenvalues = torch.zeros(rank, dtype=dtype, device=device)
        self.steps = 0
        self.lr = lr
        self.beta = beta

    def update(self, grad: torch.Tensor) -> None:
        with torch.no_grad():
            self.steps += 1
            coeff = self.vectors.T @ grad
            self.eigenvalues.mul_(self.beta).add_(coeff.square(), alpha=1.0 - self.beta)
            candidate = self.vectors + self.lr * torch.outer(grad, coeff)
            self.vectors, _ = torch.linalg.qr(candidate, mode="reduced")

    def leading(self) -> torch.Tensor:
        return self.vectors[:, 0]

    def leading_eigenvalue(self) -> torch.Tensor:
        correction = 1.0 - self.beta**max(self.steps, 1)
        return self.eigenvalues[0] / correction


class AdamDirection:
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
        return -m_hat / (v_hat.sqrt() + self.eps)


class MomentumDirection:
    def __init__(self, beta: float = 0.9) -> None:
        self.beta = beta
        self.m: torch.Tensor | None = None

    def direction(self, grad: torch.Tensor) -> torch.Tensor:
        if self.m is None:
            self.m = torch.zeros_like(grad)
        self.m.mul_(self.beta).add_(grad, alpha=1.0 - self.beta)
        return -normalize(self.m)


def random_unit(config: ProbeConfig, seed: int) -> torch.Tensor:
    dtype = getattr(torch, config.dtype)
    device = torch.device(config.device)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return normalize(torch.randn(config.dim, generator=gen, dtype=dtype).to(device))


def direct_axis_direction(grad: torch.Tensor, axis: torch.Tensor, magnitude: torch.Tensor | float) -> tuple[torch.Tensor, float]:
    coeff = torch.dot(grad, axis)
    sign = 1.0 if float(coeff.item()) >= 0.0 else -1.0
    if isinstance(magnitude, torch.Tensor):
        mag_tensor = magnitude.to(dtype=grad.dtype, device=grad.device)
    else:
        mag_tensor = torch.tensor(magnitude, dtype=grad.dtype, device=grad.device)
    return -sign * mag_tensor * axis, sign


def optimizer_lrs() -> dict[str, float]:
    return {
        "sgd": 0.05,
        "adam": 0.035,
        "normalized_momentum": 0.07,
        "direct_random": 0.04,
        "sign_grad": 0.006,
        "normalized_grad": 0.07,
        "direct_oja": 0.04,
        "direct_oja_eigenscaled": 0.02,
    }


def optimizer_names() -> tuple[str, ...]:
    return (
        "sgd",
        "adam",
        "normalized_momentum",
        "direct_random",
        "sign_grad",
        "normalized_grad",
        "direct_oja",
        "direct_oja_eigenscaled",
    )


def run_one(
    task: TaskSpec,
    optimizer: str,
    config: ProbeConfig,
    seed: int,
    logger: JsonlLogger,
) -> RunResult:
    dtype = getattr(torch, config.dtype)
    device = torch.device(config.device)
    target = config.target_norm * unit_axis(config.dim, task.target_axis, dtype, device)
    cov_top = unit_axis(config.dim, task.covariance_top_axis, dtype, device)
    noise = make_noise(config, task, seed)
    theta = torch.zeros(config.dim, dtype=dtype, device=device)
    lr = optimizer_lrs()[optimizer]

    actual_adam = AdamDirection()
    actual_momentum = MomentumDirection()
    ref_adam = AdamDirection()
    ref_momentum = MomentumDirection()
    oja_state = OjaState(config.dim, config.rank, dtype, device, 10_000 + seed, config.oja_lr, config.oja_beta)
    random_axis = random_unit(config, 20_000 + seed)
    ref_random_axis = random_axis.clone()

    initial_loss = float(loss(theta, target).item())
    min_loss = initial_loss
    steps_to_threshold: int | None = None
    nonfinite = False
    sign_flips = 0
    previous_direct_sign: float | None = None
    steps_completed = 0
    cos_to_sgd: list[float] = []
    cos_to_momentum: list[float] = []
    cos_to_adam: list[float] = []
    cos_to_sign: list[float] = []
    cos_to_norm_grad: list[float] = []
    cos_to_random: list[float] = []
    align_cov: list[float] = []
    align_mean: list[float] = []
    start = time.perf_counter()

    for step in range(1, config.steps + 1):
        grad = mean_grad(theta, target) + noise[step - 1]
        sgd_direction = -grad
        norm_grad_direction = -normalize(grad)
        sign_direction = -torch.sign(grad)
        momentum_direction = ref_momentum.direction(grad)
        adam_direction = ref_adam.direction(grad)
        random_direction, _ = direct_axis_direction(grad, ref_random_axis, grad.norm())

        if optimizer == "sgd":
            direction = sgd_direction
        elif optimizer == "adam":
            direction = actual_adam.direction(grad)
        elif optimizer == "normalized_momentum":
            direction = actual_momentum.direction(grad)
        elif optimizer == "direct_random":
            direction = random_direction
        elif optimizer == "sign_grad":
            direction = sign_direction
        elif optimizer == "normalized_grad":
            direction = norm_grad_direction
        elif optimizer in {"direct_oja", "direct_oja_eigenscaled"}:
            oja_state.update(grad)
            axis = oja_state.leading()
            if optimizer == "direct_oja":
                direction, direct_sign = direct_axis_direction(grad, axis, grad.norm())
            else:
                magnitude = oja_state.leading_eigenvalue().clamp_min(config.oja_eps).sqrt()
                direction, direct_sign = direct_axis_direction(grad, axis, magnitude)
            if previous_direct_sign is not None and direct_sign != previous_direct_sign:
                sign_flips += 1
            previous_direct_sign = direct_sign
            mean_descent = normalize(-mean_grad(theta, target))
            align_cov.append(abs(cosine(axis, cov_top)))
            align_mean.append(abs(cosine(axis, mean_descent)))
        else:
            raise ValueError(f"unknown optimizer {optimizer}")

        if optimizer.startswith("direct_oja"):
            cos_to_sgd.append(cosine(direction, sgd_direction))
            cos_to_momentum.append(cosine(direction, momentum_direction))
            cos_to_adam.append(cosine(direction, adam_direction))
            cos_to_sign.append(cosine(direction, sign_direction))
            cos_to_norm_grad.append(cosine(direction, norm_grad_direction))
            cos_to_random.append(cosine(direction, random_direction))

        theta = theta + lr * direction
        if not torch.isfinite(theta).all():
            nonfinite = True
            logger.emit(
                "warning",
                "train",
                step,
                "warning",
                message=f"{optimizer} {task.name} seed {seed} produced nonfinite theta",
                extra={"optimizer": optimizer, "task": task.name, "seed": seed},
            )
            break

        value = float(loss(theta, target).item())
        if not math.isfinite(value):
            nonfinite = True
            logger.emit(
                "warning",
                "train",
                step,
                "warning",
                metrics={"loss": value},
                message=f"{optimizer} {task.name} seed {seed} produced nonfinite loss",
                extra={"optimizer": optimizer, "task": task.name, "seed": seed},
            )
            break
        min_loss = min(min_loss, value)
        steps_completed = step
        if steps_to_threshold is None and value <= config.threshold:
            steps_to_threshold = step
        if step % config.log_every == 0 or step == 1 or step == config.steps:
            logger.emit(
                "train_step",
                "train",
                step,
                "running",
                metrics={
                    "loss": value,
                    "lr": lr,
                    "mean_cos_to_sgd": finite_mean(cos_to_sgd) or 0.0,
                    "mean_oja_align_cov_top": finite_mean(align_cov) or 0.0,
                    "sign_flips": float(sign_flips),
                },
                message=f"direct-vector {optimizer} task={task.name} seed={seed}",
                extra={"optimizer": optimizer, "task": task.name, "seed": seed},
            )

    final_loss = float(loss(theta, target).item())
    final_align_cov = align_cov[-1] if align_cov else None
    final_align_mean = align_mean[-1] if align_mean else None
    return RunResult(
        task=task.name,
        optimizer=optimizer,
        seed=seed,
        initial_loss=initial_loss,
        final_loss=final_loss,
        min_loss=min_loss,
        steps_to_threshold=steps_to_threshold,
        steps_completed=steps_completed,
        wall_time_sec=time.perf_counter() - start,
        nonfinite=nonfinite,
        sign_flips=sign_flips if optimizer.startswith("direct_oja") else None,
        mean_cos_to_sgd=finite_mean(cos_to_sgd),
        mean_cos_to_norm_momentum=finite_mean(cos_to_momentum),
        mean_cos_to_adam=finite_mean(cos_to_adam),
        mean_cos_to_sign_grad=finite_mean(cos_to_sign),
        mean_cos_to_normalized_grad=finite_mean(cos_to_norm_grad),
        mean_cos_to_direct_random=finite_mean(cos_to_random),
        mean_oja_align_cov_top=finite_mean(align_cov),
        final_oja_align_cov_top=final_align_cov,
        mean_oja_align_mean_descent=finite_mean(align_mean),
        final_oja_align_mean_descent=final_align_mean,
    )


def summarize(rows: list[RunResult]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[RunResult]] = {}
    for row in rows:
        grouped.setdefault((row.task, row.optimizer), []).append(row)

    summary: list[dict[str, object]] = []
    for task in ("mismatch_cov_top_orthogonal", "collinear_cov_top_aligned"):
        for optimizer in optimizer_names():
            items = grouped.get((task, optimizer), [])
            if not items:
                continue
            final_losses = [row.final_loss for row in items]
            walls = [row.wall_time_sec for row in items]
            threshold_steps = [row.steps_to_threshold for row in items if row.steps_to_threshold is not None]
            summary.append(
                {
                    "task": task,
                    "optimizer": optimizer,
                    "seeds": len(items),
                    "final_loss_mean": float(torch.tensor(final_losses, dtype=torch.float64).mean().item()),
                    "final_loss_std": finite_std(final_losses),
                    "threshold_hits": len(threshold_steps),
                    "steps_to_threshold_median": (
                        float(torch.tensor(threshold_steps, dtype=torch.float64).median().item())
                        if threshold_steps
                        else None
                    ),
                    "wall_time_sec_mean": float(torch.tensor(walls, dtype=torch.float64).mean().item()),
                    "wall_time_sec_std": finite_std(walls),
                    "wall_time_sec_total": float(torch.tensor(walls, dtype=torch.float64).sum().item()),
                    "nonfinite_runs": sum(1 for row in items if row.nonfinite),
                    "sign_flips_mean": finite_mean(row.sign_flips for row in items),
                    "mean_cos_to_sgd": finite_mean(row.mean_cos_to_sgd for row in items),
                    "mean_cos_to_norm_momentum": finite_mean(row.mean_cos_to_norm_momentum for row in items),
                    "mean_cos_to_adam": finite_mean(row.mean_cos_to_adam for row in items),
                    "mean_cos_to_sign_grad": finite_mean(row.mean_cos_to_sign_grad for row in items),
                    "mean_cos_to_normalized_grad": finite_mean(row.mean_cos_to_normalized_grad for row in items),
                    "mean_cos_to_direct_random": finite_mean(row.mean_cos_to_direct_random for row in items),
                    "mean_oja_align_cov_top": finite_mean(row.mean_oja_align_cov_top for row in items),
                    "final_oja_align_cov_top": finite_mean(row.final_oja_align_cov_top for row in items),
                    "mean_oja_align_mean_descent": finite_mean(row.mean_oja_align_mean_descent for row in items),
                    "final_oja_align_mean_descent": finite_mean(row.final_oja_align_mean_descent for row in items),
                }
            )
    return summary


def row(summary: list[dict[str, object]], task: str, optimizer: str) -> dict[str, object]:
    return next(item for item in summary if item["task"] == task and item["optimizer"] == optimizer)


def fmt_optional(value: object, fmt: str = ".4f") -> str:
    if value is None:
        return "n/a"
    number = float(value)
    if not math.isfinite(number):
        return "n/a"
    return format(number, fmt)


def metrics_table(summary: list[dict[str, object]]) -> str:
    lines = [
        "| Task | Optimizer | Final loss mean | Final loss std | Threshold hits | Median step | Wall/seed (s) | Wall/Adam | Nonfinite |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in summary:
        task_name = str(item["task"])
        adam_wall = float(row(summary, task_name, "adam")["wall_time_sec_mean"])
        median = item["steps_to_threshold_median"]
        median_text = "n/a" if median is None else f"{float(median):.0f}"
        wall = float(item["wall_time_sec_mean"])
        lines.append(
            "| {task} | {opt} | {loss:.6g} | {std:.3g} | {hits}/{seeds} | {median} | {wall:.5f} | {ratio:.2f}x | {nonfinite} |".format(
                task=task_name,
                opt=item["optimizer"],
                loss=float(item["final_loss_mean"]),
                std=float(item["final_loss_std"]),
                hits=int(item["threshold_hits"]),
                seeds=int(item["seeds"]),
                median=median_text,
                wall=wall,
                ratio=wall / adam_wall,
                nonfinite=int(item["nonfinite_runs"]),
            )
        )
    return "\n".join(lines)


def direct_diagnostics_table(summary: list[dict[str, object]]) -> str:
    lines = [
        "| Task | Optimizer | Cos to SGD | Cos to norm-mom | Cos to Adam | Cos to sign-grad | Cos to random-direct | Sign flips | Oja align cov-top | Oja align mean-descent |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in summary:
        if str(item["optimizer"]) not in {"direct_oja", "direct_oja_eigenscaled"}:
            continue
        lines.append(
            "| {task} | {opt} | {sgd} | {mom} | {adam} | {sign} | {random} | {flips} | {cov} | {mean} |".format(
                task=item["task"],
                opt=item["optimizer"],
                sgd=fmt_optional(item["mean_cos_to_sgd"]),
                mom=fmt_optional(item["mean_cos_to_norm_momentum"]),
                adam=fmt_optional(item["mean_cos_to_adam"]),
                sign=fmt_optional(item["mean_cos_to_sign_grad"]),
                random=fmt_optional(item["mean_cos_to_direct_random"]),
                flips=fmt_optional(item["sign_flips_mean"], ".1f"),
                cov=fmt_optional(item["final_oja_align_cov_top"]),
                mean=fmt_optional(item["final_oja_align_mean_descent"]),
            )
        )
    return "\n".join(lines)


def decision(summary: list[dict[str, object]]) -> tuple[str, str]:
    direct = "direct_oja"
    simpler = ("sgd", "adam", "normalized_momentum", "sign_grad", "normalized_grad", "direct_random")
    nonfinite = sum(int(item["nonfinite_runs"]) for item in summary)
    if nonfinite:
        return "stop/pivot", f"{nonfinite} runs produced nonfinite values."

    for task_name in ("mismatch_cov_top_orthogonal", "collinear_cov_top_aligned"):
        direct_row = row(summary, task_name, direct)
        for key, label in (
            ("mean_cos_to_sgd", "SGD"),
            ("mean_cos_to_norm_momentum", "normalized momentum"),
            ("mean_cos_to_adam", "Adam"),
            ("mean_cos_to_sign_grad", "sign gradient"),
            ("mean_cos_to_normalized_grad", "normalized gradient"),
            ("mean_cos_to_direct_random", "random direct vector"),
        ):
            value = direct_row[key]
            if value is not None and abs(float(value)) > 0.99:
                return "stop/pivot", f"direct Oja cosine to {label} is {float(value):.4f} on {task_name}."

    worse_tasks = []
    for task_name in ("mismatch_cov_top_orthogonal", "collinear_cov_top_aligned"):
        if float(row(summary, task_name, direct)["final_loss_mean"]) > float(
            row(summary, task_name, "normalized_momentum")["final_loss_mean"]
        ):
            worse_tasks.append(task_name)
    if len(worse_tasks) == 2:
        return "stop/pivot", "direct Oja is worse than normalized momentum on both synthetic tasks."

    mismatch_direct = row(summary, "mismatch_cov_top_orthogonal", direct)
    mismatch_baseline_best = min(float(row(summary, "mismatch_cov_top_orthogonal", name)["final_loss_mean"]) for name in simpler)
    direct_loss = float(mismatch_direct["final_loss_mean"])
    direct_cos_max = max(
        abs(float(mismatch_direct[key]))
        for key in (
            "mean_cos_to_sgd",
            "mean_cos_to_norm_momentum",
            "mean_cos_to_adam",
            "mean_cos_to_sign_grad",
            "mean_cos_to_normalized_grad",
            "mean_cos_to_direct_random",
        )
        if mismatch_direct[key] is not None
    )
    if direct_loss < mismatch_baseline_best and direct_cos_max <= 0.95:
        return (
            "revise",
            "direct Oja wins the covariance-vs-mean mismatch task with distinct update geometry; tune only enough to confirm this is not a toy artifact.",
        )

    return (
        "stop/pivot",
        f"direct Oja does not win the mismatch task: loss {direct_loss:.6g} vs best simple baseline {mismatch_baseline_best:.6g}.",
    )


def write_focused_report(
    path: Path,
    metrics_path: Path,
    log_path: Path,
    run_id: str,
    config: ProbeConfig,
    summary: list[dict[str, object]],
    total_wall: float,
    peak_rss_mb: float,
    command: str,
) -> tuple[str, str]:
    recommendation, reason = decision(summary)
    text = f"""# C2 Direct-Leading-Vector Oja Probe

## Summary
This fast-lane companion probe tests direct-leading-vector optimizer rules after the projected/residual branch was stopped. Oja tracks the top eigenvector of the stochastic gradient outer product, then the direct rule updates only along that vector with `-sign(g^T v) * ||g|| * v`; the eigen-scaled variant uses `sqrt(lambda_hat)` as the magnitude.

Recommendation: **{recommendation}**. {reason}

## Method
- Run ID: `{run_id}`
- Script: `/workspace/research/cycle-oja-optimizer-probes/oja_direct_vector_probe.py`
- Metrics artifact: `{metrics_path}`
- JSONL log: `{log_path}`
- Device and dtype: `{config.device}`, `{config.dtype}`
- Shape: vector dimension `{config.dim}`, Oja rank `{config.rank}`, steps `{config.steps}`, seeds `{','.join(str(seed) for seed in config.seeds)}`
- Stop budget: `{config.max_wall_time_sec}` seconds; stop on nonfinite loss or theta
- Total wall time: `{total_wall:.3f}` seconds
- Peak resident memory from `resource.getrusage`: `{peak_rss_mb:.1f}` MB

Command run:

```bash
{command}
```

## Synthetic Tasks
- `mismatch_cov_top_orthogonal`: mean descent direction starts on axis 0, while the dominant gradient-covariance/noise axis is axis 1. This checks whether direct covariance-leading updates hurt when covariance top is not the mean descent direction.
- `collinear_cov_top_aligned`: mean descent and dominant covariance/noise direction both use axis 0. This is the favorable control for direct leading-vector updates.

## Metrics
{metrics_table(summary)}

## Direct-Vector Diagnostics
{direct_diagnostics_table(summary)}

## Interpretation
- `direct_oja` is the main candidate. `direct_oja_eigenscaled` is a cheap scale variant, not a separately tuned optimizer.
- Cosines are measured for direct Oja updates against same-trajectory shadow directions for SGD, Adam, normalized momentum, sign gradient, normalized gradient, and a fixed random direct vector.
- Oja alignment uses absolute cosine of the tracked vector with the known covariance-top axis and with the instantaneous mean-descent direction.
- Sign flips count changes in `sign(g^T v)` across steps; high counts mean the direct rule is being driven by noisy covariance-axis sign rather than a stable descent signal.

## Next Gate Recommendation
**{recommendation}**. {reason}
"""
    path.write_text(text, encoding="utf-8")
    return recommendation, reason


def append_central_report(report_path: Path, run_id: str, focused_report: Path, recommendation: str, reason: str) -> None:
    update = f"""

## Direct-Leading-Vector Probe Update
- Direct-vector report `{focused_report}` from run `{run_id}`.
- Gate recommendation after direct-vector probe: **{recommendation}**. {reason}
"""
    with report_path.open("a", encoding="utf-8") as f:
        f.write(update)


def self_test() -> None:
    config = ProbeConfig(steps=8, seeds=(0,))
    task = TaskSpec("mismatch_cov_top_orthogonal", 0, 1)
    run_id = f"C2_direct_vector_selftest_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    logger = JsonlLogger(LOG_DIR / f"{run_id}.jsonl", run_id, config)
    result = run_one(task, "direct_oja", config, 0, logger)
    if result.steps_completed != config.steps:
        raise AssertionError("self-test did not complete expected steps")
    if result.final_oja_align_cov_top is None:
        raise AssertionError("missing Oja alignment metric")
    if not math.isfinite(result.final_loss):
        raise AssertionError("nonfinite self-test loss")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--steps", type=int, default=ProbeConfig.steps)
    parser.add_argument("--dim", type=int, default=ProbeConfig.dim)
    parser.add_argument("--rank", type=int, default=ProbeConfig.rank)
    parser.add_argument("--seeds", type=parse_seeds, default=ProbeConfig.seeds)
    parser.add_argument("--threshold", type=float, default=ProbeConfig.threshold)
    parser.add_argument("--write-report", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return

    config = ProbeConfig(dim=args.dim, rank=args.rank, steps=args.steps, seeds=args.seeds, threshold=args.threshold)
    if config.device != "cpu":
        raise ValueError("direct-vector fast-lane probe is intentionally CPU-only")
    if config.rank != 1:
        raise ValueError("direct-leading-vector probe expects rank=1 for unambiguous sign metrics")

    run_id = args.run_id or f"C2_direct_vector_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    log_path = LOG_DIR / f"C2_{run_id}.jsonl"
    metrics_path = WORKSPACE / f"{run_id}_metrics.json"
    focused_report = WORKSPACE / f"{run_id}_report.md"
    logger = JsonlLogger(log_path, run_id, config)
    command = (
        "uv run --with torch python "
        "/workspace/research/cycle-oja-optimizer-probes/oja_direct_vector_probe.py "
        f"--run-id {run_id} --write-report"
    )

    logger.emit(
        "run_start",
        "setup",
        0,
        "starting",
        message="starting C2 direct-leading-vector probe",
        extra={
            "config": {
                **asdict(config),
                "torch_version": torch.__version__,
                "python": platform.python_version(),
                "platform": platform.platform(),
            }
        },
    )

    tasks = (
        TaskSpec("mismatch_cov_top_orthogonal", target_axis=0, covariance_top_axis=1),
        TaskSpec("collinear_cov_top_aligned", target_axis=0, covariance_top_axis=0),
    )
    rows: list[RunResult] = []
    total_start = time.perf_counter()
    stopped_for_time = False
    for task in tasks:
        for seed in config.seeds:
            for optimizer in optimizer_names():
                result = run_one(task, optimizer, config, seed, logger)
                rows.append(result)
                logger.emit(
                    "eval",
                    "eval",
                    result.steps_completed,
                    "ok" if not result.nonfinite else "warning",
                    metrics={
                        "final_loss": result.final_loss,
                        "min_loss": result.min_loss,
                        "wall_time_sec": result.wall_time_sec,
                    },
                    message=f"completed {optimizer} task={task.name} seed={seed}",
                    extra={
                        "task": task.name,
                        "optimizer": optimizer,
                        "seed": seed,
                        "steps_to_threshold": result.steps_to_threshold,
                        "sign_flips": result.sign_flips,
                        "nonfinite": result.nonfinite,
                    },
                )
                if result.nonfinite:
                    logger.emit(
                        "warning",
                        "train",
                        result.steps_completed,
                        "stopped",
                        message="stopping probe after nonfinite result",
                    )
                    stopped_for_time = True
                    break
                elapsed = time.perf_counter() - total_start
                if elapsed > config.max_wall_time_sec:
                    logger.emit(
                        "warning",
                        "train",
                        result.steps_completed,
                        "stopped",
                        metrics={"wall_time_sec": elapsed},
                        message="stopping probe because wall-time budget was exceeded",
                    )
                    stopped_for_time = True
                    break
            if stopped_for_time:
                break
        if stopped_for_time:
            break

    total_wall = time.perf_counter() - total_start
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    summary = summarize(rows)
    metrics = {
        "run_id": run_id,
        "config": asdict(config),
        "tasks": [asdict(task) for task in tasks],
        "optimizer_lrs": optimizer_lrs(),
        "summary": summary,
        "per_seed": [asdict(item) for item in rows],
        "artifacts": {
            "metrics_path": str(metrics_path),
            "log_path": str(log_path),
            "focused_report": str(focused_report) if args.write_report else None,
            "central_report": str(CENTRAL_REPORT) if args.write_report else None,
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
    }
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    recommendation = "not_reported"
    reason = "report writing disabled"
    if args.write_report:
        recommendation, reason = write_focused_report(
            focused_report, metrics_path, log_path, run_id, config, summary, total_wall, peak_rss_mb, command
        )
        append_central_report(CENTRAL_REPORT, run_id, focused_report, recommendation, reason)

    logger.emit(
        "run_end",
        "done",
        config.steps,
        "completed",
        metrics={"wall_time_sec": total_wall, "peak_rss_mb": peak_rss_mb},
        message="completed C2 direct-leading-vector probe",
        extra={"artifacts": metrics["artifacts"], "summary": summary, "recommendation": recommendation},
    )

    print(metrics_table(summary))
    print()
    print(direct_diagnostics_table(summary))
    print(f"recommendation={recommendation}: {reason}")
    print(f"run_id={run_id}")
    print(f"metrics_path={metrics_path}")
    print(f"log_path={log_path}")
    if args.write_report:
        print(f"focused_report={focused_report}")
        print(f"central_report={CENTRAL_REPORT}")
    print(f"total_wall_time_sec={total_wall:.3f}")
    print(f"peak_rss_mb={peak_rss_mb:.1f}")


if __name__ == "__main__":
    main()
