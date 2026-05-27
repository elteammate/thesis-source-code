#!/usr/bin/env python3
"""CPU probe for damped low-rank Oja eigen-preconditioning with tail handling.

This is a focused C2 fast-lane probe. It uses tiny synthetic quadratics only
and is not a general optimizer implementation.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import resource
import time
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import torch


SCHEMA = "ml-pytorch-experiment-v1"
WORKSPACE = Path("/workspace/research/cycle-oja-optimizer-probes")
MAIN_REPORT = Path("/workspace/reports/C2_optimizer_probes.md")
LOG_DIR = Path("/workspace/logs")
ALPHAS = (0.25, 0.5, 1.0)


@dataclass(frozen=True)
class ProbeConfig:
    dim: int = 64
    rank: int = 4
    steps: int = 420
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    threshold: float = 1.0e-3
    dtype: str = "float32"
    device: str = "cpu"
    oja_lr: float = 0.035
    beta: float = 0.98
    damping: float = 1.0
    log_every: int = 105
    max_wall_time_sec: float = 600.0
    svd_window: int = 64
    svd_period: int = 35


@dataclass(frozen=True)
class TaskSpec:
    name: str
    basis: torch.Tensor
    curvature_eigvals: torch.Tensor
    theta_star: torch.Tensor
    noise_scale: torch.Tensor
    cov_top_vectors: torch.Tensor
    curvature_top_vectors: torch.Tensor
    note: str


@dataclass
class RunResult:
    task: str
    optimizer: str
    seed: int
    alpha: float | None
    initial_loss: float
    final_loss: float
    min_loss: float
    steps_to_threshold: int | None
    steps_completed: int
    wall_time_sec: float
    lr: float
    nonfinite: bool
    mean_cos_sgd: float | None
    mean_cos_adam: float | None
    mean_cos_diag: float | None
    mean_cos_curvature_oracle: float | None
    eigen_min: float | None
    eigen_median: float | None
    eigen_max: float | None
    scale_min: float | None
    scale_median: float | None
    scale_max: float | None
    tail_var_median: float | None
    tail_scale_median: float | None
    orthogonality_error_max: float | None
    mean_align_curvature_top: float | None
    final_align_curvature_top: float | None
    mean_align_cov_top: float | None
    final_align_cov_top: float | None
    refreshes: int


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
        metrics: dict[str, float | None] | None = None,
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
        if metrics is not None:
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


def quantile(values: Iterable[float | None], q: float) -> float | None:
    vals = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    if not vals:
        return None
    return float(torch.tensor(vals, dtype=torch.float64).quantile(q).item())


def fmt_optional(value: object, fmt: str = ".4f") -> str:
    if value is None:
        return "n/a"
    number = float(value)
    if not math.isfinite(number):
        return "n/a"
    return format(number, fmt)


def cosine(a: torch.Tensor, b: torch.Tensor, eps: float = 1.0e-12) -> float:
    denom = a.norm() * b.norm()
    if float(denom.item()) <= eps:
        return float("nan")
    return float(torch.dot(a, b).div(denom).clamp(-1.0, 1.0).item())


def subspace_alignment(vectors: torch.Tensor, target: torch.Tensor) -> float:
    if vectors.numel() == 0 or target.numel() == 0:
        return float("nan")
    overlap = target.T @ vectors
    denom = max(min(vectors.shape[1], target.shape[1]), 1)
    return float(overlap.square().sum().div(denom).clamp(0.0, 1.0).item())


def make_basis(dim: int, dtype: torch.dtype, device: torch.device, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    matrix = torch.randn(dim, dim, generator=gen, dtype=dtype)
    basis, _ = torch.linalg.qr(matrix)
    return basis.to(device)


def make_tasks(config: ProbeConfig, seed: int) -> list[TaskSpec]:
    dtype = getattr(torch, config.dtype)
    device = torch.device(config.device)
    gen = torch.Generator(device="cpu").manual_seed(5_000 + seed)

    random_basis = make_basis(config.dim, dtype, device, 7_000 + seed)
    top = torch.tensor([90.0, 45.0, 18.0, 8.0], dtype=dtype, device=device)
    tail = torch.logspace(math.log10(0.05), math.log10(1.0), config.dim - 4, dtype=dtype).to(device)
    eigvals = torch.cat([top, tail])
    coeff = torch.zeros(config.dim, dtype=dtype, device=device)
    coeff[:4] = torch.tensor([1.0, -0.7, 0.45, -0.3], dtype=dtype, device=device)
    coeff[4:] = 0.025 * torch.randn(config.dim - 4, generator=gen, dtype=dtype, device=device)
    theta_star = random_basis @ coeff
    noise_scale = torch.full((config.dim,), 0.08, dtype=dtype, device=device)
    low_rank_tail = TaskSpec(
        name="ill_conditioned_low_rank_tail",
        basis=random_basis,
        curvature_eigvals=eigvals,
        theta_star=theta_star,
        noise_scale=noise_scale,
        cov_top_vectors=random_basis[:, : config.rank],
        curvature_top_vectors=random_basis[:, : config.rank],
        note="stationary ill-conditioned quadratic with low-rank signal plus small tail target",
    )

    eye = torch.eye(config.dim, dtype=dtype, device=device)
    mismatch_eigs = torch.cat(
        [
            torch.tensor([80.0, 1.0, 22.0, 10.0], dtype=dtype, device=device),
            torch.logspace(math.log10(0.08), math.log10(0.9), config.dim - 4, dtype=dtype).to(device),
        ]
    )
    mismatch_theta = torch.zeros(config.dim, dtype=dtype, device=device)
    mismatch_theta[0] = 1.0
    mismatch_theta[2] = -0.35
    mismatch_theta[3] = 0.2
    mismatch_theta[4:] = 0.015 * torch.randn(config.dim - 4, generator=gen, dtype=dtype, device=device)
    mismatch_noise = torch.full((config.dim,), 0.05, dtype=dtype, device=device)
    mismatch_noise[1] = 24.0
    mismatch_noise[5] = 3.0
    cov_top = eye[:, [1, 5, 0, 2]]
    curv_top = eye[:, [0, 2, 3, 1]]
    mismatch = TaskSpec(
        name="covariance_curvature_mismatch",
        basis=eye,
        curvature_eigvals=mismatch_eigs,
        theta_star=mismatch_theta,
        noise_scale=mismatch_noise,
        cov_top_vectors=cov_top[:, : config.rank],
        curvature_top_vectors=curv_top[:, : config.rank],
        note="dominant observed gradient second moment is driven by noise axis 1, while curvature is led by axis 0",
    )
    return [low_rank_tail, mismatch]


def hessian_mv(task: TaskSpec, vec: torch.Tensor) -> torch.Tensor:
    coeff = task.basis.T @ vec
    return task.basis @ (task.curvature_eigvals * coeff)


def population_loss(theta: torch.Tensor, task: TaskSpec) -> torch.Tensor:
    delta = theta - task.theta_star
    return 0.5 * torch.dot(delta, hessian_mv(task, delta))


def mean_grad(theta: torch.Tensor, task: TaskSpec) -> torch.Tensor:
    return hessian_mv(task, theta - task.theta_star)


def make_noise(task: TaskSpec, config: ProbeConfig, seed: int) -> torch.Tensor:
    dtype = getattr(torch, config.dtype)
    gen = torch.Generator(device="cpu").manual_seed(11_000 + 97 * seed + len(task.name))
    noise = torch.randn(config.steps, config.dim, generator=gen, dtype=dtype, device=task.basis.device)
    return noise * task.noise_scale


def diag_curvature(task: TaskSpec) -> torch.Tensor:
    return (task.basis.square() @ task.curvature_eigvals).clamp_min(1.0e-12)


def rayleigh_values(task: TaskSpec, vectors: torch.Tensor) -> torch.Tensor:
    h_vectors = task.basis @ (task.curvature_eigvals[:, None] * (task.basis.T @ vectors))
    return torch.sum(vectors * h_vectors, dim=0).clamp_min(1.0e-12)


def gradient_second_moment_at_origin(task: TaskSpec) -> torch.Tensor:
    mu = mean_grad(torch.zeros_like(task.theta_star), task)
    noise_cov = torch.diag(task.noise_scale.square())
    return torch.outer(mu, mu) + noise_cov


def precondition_with_eig(
    grad: torch.Tensor,
    vectors: torch.Tensor,
    values: torch.Tensor,
    alpha: float,
    damping: float,
) -> torch.Tensor:
    coeff = vectors.T @ grad
    scales = (values + damping).clamp_min(1.0e-12).pow(-alpha)
    return vectors @ (coeff * scales)


def low_rank_tail_direction(
    grad: torch.Tensor,
    vectors: torch.Tensor,
    values: torch.Tensor,
    alpha: float,
    damping: float,
    tail_value: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    coeff = vectors.T @ grad
    projected = vectors @ coeff
    residual = grad - projected
    scales = (values + damping).clamp_min(1.0e-12).pow(-alpha)
    tail_scale = (tail_value + damping).clamp_min(1.0e-12).pow(-alpha)
    return vectors @ (coeff * scales) + tail_scale * residual, scales, tail_scale


class AdamTracker:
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


class OjaState:
    def __init__(self, dim: int, rank: int, dtype: torch.dtype, device: torch.device, seed: int, lr: float, beta: float) -> None:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        init = torch.randn(dim, rank, generator=gen, dtype=dtype).to(device)
        self.vectors, _ = torch.linalg.qr(init, mode="reduced")
        self.eigenvalues = torch.zeros(rank, dtype=dtype, device=device)
        self.tail_value = torch.tensor(0.0, dtype=dtype, device=device)
        self.steps = 0
        self.lr = lr
        self.beta = beta

    def update(self, grad: torch.Tensor) -> None:
        with torch.no_grad():
            self.steps += 1
            coeff = self.vectors.T @ grad
            projected = self.vectors @ coeff
            residual = grad - projected
            tail_dim = max(grad.numel() - self.vectors.shape[1], 1)
            self.eigenvalues.mul_(self.beta).add_(coeff.square(), alpha=1.0 - self.beta)
            self.tail_value.mul_(self.beta).add_(residual.square().sum() / tail_dim, alpha=1.0 - self.beta)
            candidate = self.vectors + self.lr * torch.outer(grad, coeff)
            self.vectors, _ = torch.linalg.qr(candidate, mode="reduced")

    def corrected_values(self) -> tuple[torch.Tensor, torch.Tensor]:
        correction = 1.0 - self.beta**max(self.steps, 1)
        return self.eigenvalues / correction, self.tail_value / correction


class PeriodicSvdState:
    def __init__(self, dim: int, rank: int, dtype: torch.dtype, device: torch.device, seed: int, window: int, period: int) -> None:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        init = torch.randn(dim, rank, generator=gen, dtype=dtype).to(device)
        self.vectors, _ = torch.linalg.qr(init, mode="reduced")
        self.values = torch.zeros(rank, dtype=dtype, device=device)
        self.tail_value = torch.tensor(0.0, dtype=dtype, device=device)
        self.buffer: deque[torch.Tensor] = deque(maxlen=window)
        self.period = period
        self.rank = rank
        self.refreshes = 0

    def update(self, grad: torch.Tensor, step: int) -> None:
        self.buffer.append(grad.detach().clone())
        if len(self.buffer) < self.rank:
            return
        if self.refreshes > 0 and step % self.period != 0:
            return
        gradients = torch.stack(tuple(self.buffer), dim=0)
        _, s, vh = torch.linalg.svd(gradients, full_matrices=False)
        vectors = vh[: self.rank].T.contiguous()
        self.vectors, _ = torch.linalg.qr(vectors, mode="reduced")
        values = s[: self.rank].square() / max(gradients.shape[0], 1)
        if values.numel() < self.rank:
            values = torch.nn.functional.pad(values, (0, self.rank - values.numel()))
        self.values = values.to(dtype=grad.dtype, device=grad.device)
        total = gradients.square().sum(dim=1).mean()
        top = self.values.sum()
        tail_dim = max(grad.numel() - self.rank, 1)
        self.tail_value = ((total - top).clamp_min(0.0) / tail_dim).to(dtype=grad.dtype, device=grad.device)
        self.refreshes += 1


def optimizer_lrs() -> dict[str, float]:
    return {
        "sgd": 0.006,
        "adam": 0.045,
        "rmsprop": 0.018,
        "adagrad": 0.16,
        "diag_curvature": 0.02,
        "full_curvature_oracle": 0.85,
        "full_gradcov_oracle": 0.02,
        "low_rank_curvature_oracle_tail": 0.08,
        "periodic_svd_eigen_tail_alpha_0p5": 0.006,
        "oja_eigen_tail_alpha_0p25": 0.04,
        "oja_eigen_tail_alpha_0p5": 0.04,
        "oja_eigen_tail_alpha_1": 0.10,
        "oja_eigen_notail_alpha_0p5": 0.04,
    }


def optimizer_names() -> tuple[str, ...]:
    return (
        "sgd",
        "adam",
        "rmsprop",
        "adagrad",
        "diag_curvature",
        "full_curvature_oracle",
        "full_gradcov_oracle",
        "low_rank_curvature_oracle_tail",
        "periodic_svd_eigen_tail_alpha_0p5",
        "oja_eigen_tail_alpha_0p25",
        "oja_eigen_tail_alpha_0p5",
        "oja_eigen_tail_alpha_1",
        "oja_eigen_notail_alpha_0p5",
    )


def alpha_for_optimizer(name: str) -> float | None:
    if name.endswith("0p25"):
        return 0.25
    if name.endswith("0p5"):
        return 0.5
    if name.endswith("alpha_1"):
        return 1.0
    return None


def run_one(task: TaskSpec, optimizer: str, config: ProbeConfig, seed: int, logger: JsonlLogger) -> RunResult:
    dtype = getattr(torch, config.dtype)
    device = torch.device(config.device)
    theta = torch.zeros(config.dim, dtype=dtype, device=device)
    noise = make_noise(task, config, seed)
    lr = optimizer_lrs()[optimizer]
    alpha = alpha_for_optimizer(optimizer)
    initial_loss = float(population_loss(theta, task).item())
    min_loss = initial_loss
    steps_to_threshold: int | None = None
    steps_completed = 0
    nonfinite = False
    start = time.perf_counter()

    adam = AdamTracker()
    rms_avg = torch.zeros(config.dim, dtype=dtype, device=device)
    adagrad_sum = torch.zeros(config.dim, dtype=dtype, device=device)
    diag = diag_curvature(task)
    gradcov_values, gradcov_vectors = torch.linalg.eigh(gradient_second_moment_at_origin(task))
    gradcov_values = gradcov_values.flip(0)
    gradcov_vectors = gradcov_vectors.flip(1)
    oja_state = OjaState(config.dim, config.rank, dtype, device, 17_000 + seed, config.oja_lr, config.beta)
    svd_state = PeriodicSvdState(
        config.dim, config.rank, dtype, device, 23_000 + seed, config.svd_window, config.svd_period
    )

    ref_adam = AdamTracker()
    cos_sgd: list[float] = []
    cos_adam: list[float] = []
    cos_diag: list[float] = []
    cos_curv: list[float] = []
    eigs: list[float] = []
    scales: list[float] = []
    tail_values: list[float] = []
    tail_scales: list[float] = []
    orth_errors: list[float] = []
    align_curv: list[float] = []
    align_cov: list[float] = []

    for step in range(1, config.steps + 1):
        grad = mean_grad(theta, task) + noise[step - 1]
        sgd_direction = grad
        adam_direction = ref_adam.direction(grad)
        diag_direction = grad / (diag + config.damping).sqrt()
        curv_direction = precondition_with_eig(grad, task.basis, task.curvature_eigvals, 1.0, config.damping)

        if optimizer == "sgd":
            direction = sgd_direction
        elif optimizer == "adam":
            direction = adam.direction(grad)
        elif optimizer == "rmsprop":
            rms_avg.mul_(0.99).addcmul_(grad, grad, value=0.01)
            direction = grad / (rms_avg.sqrt() + 1.0e-8)
        elif optimizer == "adagrad":
            adagrad_sum.addcmul_(grad, grad)
            direction = grad / (adagrad_sum.sqrt() + 1.0e-8)
        elif optimizer == "diag_curvature":
            direction = diag_direction
        elif optimizer == "full_curvature_oracle":
            direction = curv_direction
        elif optimizer == "full_gradcov_oracle":
            direction = precondition_with_eig(grad, gradcov_vectors, gradcov_values, 0.5, config.damping)
        elif optimizer == "low_rank_curvature_oracle_tail":
            top_vectors = task.curvature_top_vectors[:, : config.rank]
            top_values = rayleigh_values(task, top_vectors)
            tail = task.curvature_eigvals[config.rank :].mean()
            direction, low_scales, tail_scale = low_rank_tail_direction(
                grad, top_vectors, top_values, 0.5, config.damping, tail
            )
            scales.extend(float(value) for value in low_scales.cpu().tolist())
            tail_values.append(float(tail.item()))
            tail_scales.append(float(tail_scale.item()))
            align_curv.append(subspace_alignment(top_vectors, task.curvature_top_vectors[:, : config.rank]))
            align_cov.append(subspace_alignment(top_vectors, task.cov_top_vectors[:, : config.rank]))
        elif optimizer == "periodic_svd_eigen_tail_alpha_0p5":
            svd_state.update(grad, step)
            direction, low_scales, tail_scale = low_rank_tail_direction(
                grad, svd_state.vectors, svd_state.values, 0.5, config.damping, svd_state.tail_value
            )
            eigs.extend(float(value) for value in svd_state.values.cpu().tolist())
            scales.extend(float(value) for value in low_scales.cpu().tolist())
            tail_values.append(float(svd_state.tail_value.item()))
            tail_scales.append(float(tail_scale.item()))
            align_curv.append(subspace_alignment(svd_state.vectors, task.curvature_top_vectors[:, : config.rank]))
            align_cov.append(subspace_alignment(svd_state.vectors, task.cov_top_vectors[:, : config.rank]))
        elif optimizer.startswith("oja_eigen"):
            if alpha is None:
                raise RuntimeError(f"missing alpha for {optimizer}")
            oja_state.update(grad)
            values, tail_value = oja_state.corrected_values()
            coeff = oja_state.vectors.T @ grad
            low_scales = (values + config.damping).clamp_min(1.0e-12).pow(-alpha)
            low_rank = oja_state.vectors @ (coeff * low_scales)
            if "notail" in optimizer:
                direction = low_rank
            else:
                projected = oja_state.vectors @ coeff
                residual = grad - projected
                tail_scale = (tail_value + config.damping).clamp_min(1.0e-12).pow(-alpha)
                direction = low_rank + tail_scale * residual
                tail_scales.append(float(tail_scale.item()))
            eigs.extend(float(value) for value in values.cpu().tolist())
            scales.extend(float(value) for value in low_scales.cpu().tolist())
            tail_values.append(float(tail_value.item()))
            gram = oja_state.vectors.T @ oja_state.vectors
            identity = torch.eye(config.rank, dtype=dtype, device=device)
            orth_errors.append(float((gram - identity).norm().item()))
            align_curv.append(subspace_alignment(oja_state.vectors, task.curvature_top_vectors[:, : config.rank]))
            align_cov.append(subspace_alignment(oja_state.vectors, task.cov_top_vectors[:, : config.rank]))
        else:
            raise ValueError(f"unknown optimizer {optimizer}")

        update = -lr * direction
        cos_sgd.append(cosine(update, -sgd_direction))
        cos_adam.append(cosine(update, -adam_direction))
        cos_diag.append(cosine(update, -diag_direction))
        cos_curv.append(cosine(update, -curv_direction))
        theta = theta + update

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
        loss = float(population_loss(theta, task).item())
        if not math.isfinite(loss):
            nonfinite = True
            logger.emit(
                "warning",
                "train",
                step,
                "warning",
                metrics={"loss": loss},
                message=f"{optimizer} {task.name} seed {seed} produced nonfinite loss",
                extra={"optimizer": optimizer, "task": task.name, "seed": seed},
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
                    "lr": lr,
                    "cos_sgd": finite_mean(cos_sgd[-config.log_every :]),
                    "cos_curvature_oracle": finite_mean(cos_curv[-config.log_every :]),
                    "align_curvature_top": finite_mean(align_curv[-config.log_every :]),
                    "align_cov_top": finite_mean(align_cov[-config.log_every :]),
                },
                message=f"eigen-tail {optimizer} task={task.name} seed={seed}",
                extra={"optimizer": optimizer, "task": task.name, "seed": seed},
            )

    final_loss = float(population_loss(theta, task).item())
    return RunResult(
        task=task.name,
        optimizer=optimizer,
        seed=seed,
        alpha=alpha,
        initial_loss=initial_loss,
        final_loss=final_loss,
        min_loss=min_loss,
        steps_to_threshold=steps_to_threshold,
        steps_completed=steps_completed,
        wall_time_sec=time.perf_counter() - start,
        lr=lr,
        nonfinite=nonfinite,
        mean_cos_sgd=finite_mean(cos_sgd),
        mean_cos_adam=finite_mean(cos_adam),
        mean_cos_diag=finite_mean(cos_diag),
        mean_cos_curvature_oracle=finite_mean(cos_curv),
        eigen_min=quantile(eigs, 0.0),
        eigen_median=quantile(eigs, 0.5),
        eigen_max=quantile(eigs, 1.0),
        scale_min=quantile(scales, 0.0),
        scale_median=quantile(scales, 0.5),
        scale_max=quantile(scales, 1.0),
        tail_var_median=quantile(tail_values, 0.5),
        tail_scale_median=quantile(tail_scales, 0.5),
        orthogonality_error_max=quantile(orth_errors, 1.0),
        mean_align_curvature_top=finite_mean(align_curv),
        final_align_curvature_top=align_curv[-1] if align_curv else None,
        mean_align_cov_top=finite_mean(align_cov),
        final_align_cov_top=align_cov[-1] if align_cov else None,
        refreshes=svd_state.refreshes if optimizer == "periodic_svd_eigen_tail_alpha_0p5" else 0,
    )


def summarize(rows: list[RunResult]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[RunResult]] = {}
    for row in rows:
        grouped.setdefault((row.task, row.optimizer), []).append(row)
    summary: list[dict[str, object]] = []
    for task in ("ill_conditioned_low_rank_tail", "covariance_curvature_mismatch"):
        for optimizer in optimizer_names():
            items = grouped.get((task, optimizer), [])
            if not items:
                continue
            losses = [row.final_loss for row in items]
            walls = [row.wall_time_sec for row in items]
            threshold_steps = [row.steps_to_threshold for row in items if row.steps_to_threshold is not None]
            summary.append(
                {
                    "task": task,
                    "optimizer": optimizer,
                    "seeds": len(items),
                    "final_loss_mean": float(torch.tensor(losses, dtype=torch.float64).mean().item()),
                    "final_loss_std": finite_std(losses),
                    "min_final_loss": min(losses),
                    "max_final_loss": max(losses),
                    "threshold_hits": len(threshold_steps),
                    "steps_to_threshold_median": (
                        float(torch.tensor(threshold_steps, dtype=torch.float64).median().item())
                        if threshold_steps
                        else None
                    ),
                    "wall_time_sec_mean": float(torch.tensor(walls, dtype=torch.float64).mean().item()),
                    "wall_time_sec_total": float(torch.tensor(walls, dtype=torch.float64).sum().item()),
                    "nonfinite_runs": sum(1 for row in items if row.nonfinite),
                    "mean_cos_sgd": finite_mean(row.mean_cos_sgd for row in items),
                    "mean_cos_adam": finite_mean(row.mean_cos_adam for row in items),
                    "mean_cos_diag": finite_mean(row.mean_cos_diag for row in items),
                    "mean_cos_curvature_oracle": finite_mean(row.mean_cos_curvature_oracle for row in items),
                    "eigen_min": quantile((row.eigen_min for row in items), 0.0),
                    "eigen_median": quantile((row.eigen_median for row in items), 0.5),
                    "eigen_max": quantile((row.eigen_max for row in items), 1.0),
                    "scale_min": quantile((row.scale_min for row in items), 0.0),
                    "scale_median": quantile((row.scale_median for row in items), 0.5),
                    "scale_max": quantile((row.scale_max for row in items), 1.0),
                    "tail_var_median": quantile((row.tail_var_median for row in items), 0.5),
                    "tail_scale_median": quantile((row.tail_scale_median for row in items), 0.5),
                    "orthogonality_error_max": quantile((row.orthogonality_error_max for row in items), 1.0),
                    "mean_align_curvature_top": finite_mean(row.mean_align_curvature_top for row in items),
                    "final_align_curvature_top": finite_mean(row.final_align_curvature_top for row in items),
                    "mean_align_cov_top": finite_mean(row.mean_align_cov_top for row in items),
                    "final_align_cov_top": finite_mean(row.final_align_cov_top for row in items),
                    "refreshes_mean": finite_mean(float(row.refreshes) for row in items),
                }
            )
    return summary


def row(summary: list[dict[str, object]], task: str, optimizer: str) -> dict[str, object]:
    return next(item for item in summary if item["task"] == task and item["optimizer"] == optimizer)


def metrics_table(summary: list[dict[str, object]]) -> str:
    lines = [
        "| Task | Optimizer | Final loss mean | Final loss std | Hits | Median step | Wall/seed (s) | Wall/Adam | Nonfinite |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in summary:
        adam_wall = float(row(summary, str(item["task"]), "adam")["wall_time_sec_mean"])
        median = item["steps_to_threshold_median"]
        median_text = "n/a" if median is None else f"{float(median):.0f}"
        wall = float(item["wall_time_sec_mean"])
        lines.append(
            "| {task} | {opt} | {loss:.6g} | {std:.3g} | {hits}/{seeds} | {median} | {wall:.5f} | {ratio:.2f}x | {nonfinite} |".format(
                task=item["task"],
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


def diagnostic_table(summary: list[dict[str, object]]) -> str:
    lines = [
        "| Task | Optimizer | Cos SGD | Cos Adam | Cos diag | Cos curvature oracle | Eig min/med/max | Scale min/med/max | Tail var/scale med | Orth err max | Align curv/cov final |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    interesting = {
        "diag_curvature",
        "full_curvature_oracle",
        "full_gradcov_oracle",
        "low_rank_curvature_oracle_tail",
        "periodic_svd_eigen_tail_alpha_0p5",
        "oja_eigen_tail_alpha_0p25",
        "oja_eigen_tail_alpha_0p5",
        "oja_eigen_tail_alpha_1",
        "oja_eigen_notail_alpha_0p5",
    }
    for item in summary:
        if str(item["optimizer"]) not in interesting:
            continue
        eig = (
            "n/a"
            if item["eigen_median"] is None
            else f"{float(item['eigen_min']):.3g}/{float(item['eigen_median']):.3g}/{float(item['eigen_max']):.3g}"
        )
        scale = (
            "n/a"
            if item["scale_median"] is None
            else f"{float(item['scale_min']):.3g}/{float(item['scale_median']):.3g}/{float(item['scale_max']):.3g}"
        )
        tail = (
            "n/a"
            if item["tail_var_median"] is None
            else f"{float(item['tail_var_median']):.3g}/{float(item['tail_scale_median'] or 0.0):.3g}"
        )
        align = (
            "n/a"
            if item["final_align_curvature_top"] is None
            else f"{float(item['final_align_curvature_top']):.3f}/{float(item['final_align_cov_top']):.3f}"
        )
        lines.append(
            "| {task} | {opt} | {sgd} | {adam} | {diag} | {curv} | {eig} | {scale} | {tail} | {orth} | {align} |".format(
                task=item["task"],
                opt=item["optimizer"],
                sgd=fmt_optional(item["mean_cos_sgd"]),
                adam=fmt_optional(item["mean_cos_adam"]),
                diag=fmt_optional(item["mean_cos_diag"]),
                curv=fmt_optional(item["mean_cos_curvature_oracle"]),
                eig=eig,
                scale=scale,
                tail=tail,
                orth=fmt_optional(item["orthogonality_error_max"], ".2e"),
                align=align,
            )
        )
    return "\n".join(lines)


def decision(summary: list[dict[str, object]]) -> tuple[str, str]:
    nonfinite = sum(int(item["nonfinite_runs"]) for item in summary)
    if nonfinite:
        return "stop", f"{nonfinite} runs produced nonfinite values."
    reasons: list[str] = []
    for task in ("ill_conditioned_low_rank_tail", "covariance_curvature_mismatch"):
        adam_row = row(summary, task, "adam")
        adam_loss = float(adam_row["final_loss_mean"])
        adam_wall = float(adam_row["wall_time_sec_mean"])
        diag_loss = float(row(summary, task, "diag_curvature")["final_loss_mean"])
        oracle_loss = float(row(summary, task, "low_rank_curvature_oracle_tail")["final_loss_mean"])
        periodic_loss = float(row(summary, task, "periodic_svd_eigen_tail_alpha_0p5")["final_loss_mean"])
        best_oja = min(
            (row(summary, task, name) for name in ("oja_eigen_tail_alpha_0p25", "oja_eigen_tail_alpha_0p5", "oja_eigen_tail_alpha_1")),
            key=lambda item: float(item["final_loss_mean"]),
        )
        best_oja_loss = float(best_oja["final_loss_mean"])
        best_oja_wall = float(best_oja["wall_time_sec_mean"])
        matched = []
        for label, loss in (("low-rank oracle", oracle_loss), ("periodic SVD", periodic_loss), ("diagonal", diag_loss)):
            if loss <= 1.1 * best_oja_loss:
                matched.append(f"{label} loss {loss:.6g}")
        if matched:
            reasons.append(f"{task}: best Oja {best_oja['optimizer']} loss {best_oja_loss:.6g} is matched by {', '.join(matched)}")
        if best_oja_loss > 1.5 * adam_loss:
            reasons.append(f"{task}: best Oja loss {best_oja_loss:.6g} is >1.5x Adam {adam_loss:.6g}")
        if best_oja_wall / adam_wall > 1.5:
            reasons.append(f"{task}: best Oja wall {best_oja_wall / adam_wall:.2f}x Adam")
    if reasons:
        return "stop/revise", "; ".join(reasons)
    return "revise", "Oja eigen-tail showed a distinct stable improvement on this toy gate; next step would require a stronger equal-wall implementation check."


def write_report(
    report_path: Path,
    metrics_path: Path,
    log_path: Path,
    run_id: str,
    config: ProbeConfig,
    summary: list[dict[str, object]],
    total_wall: float,
    peak_rss_mb: float,
    command: str,
) -> None:
    rec, reason = decision(summary)
    text = f"""# C2 Damped Oja Eigen-Tail Probe

## Summary
This CPU fast-lane probe tested damped low-rank Oja eigen-preconditioning with explicit scalar tail handling on two tiny quadratics: an ill-conditioned low-rank-plus-tail task and a covariance/curvature mismatch control. Recommendation: **{rec}**. {reason}

## Method
- Run ID: `{run_id}`
- Script: `/workspace/research/cycle-oja-optimizer-probes/oja_eigen_tail_probe.py`
- Metrics artifact: `{metrics_path}`
- JSONL log: `{log_path}`
- Device and dtype: `{config.device}`, `{config.dtype}`
- Problem size: dimension `{config.dim}`, rank `{config.rank}`, steps `{config.steps}`, seeds `{','.join(str(seed) for seed in config.seeds)}`
- Candidate Oja variants: alpha `1/4`, `1/2`, `1` with `(lambda + {config.damping})^(-alpha)` low-rank scaling and residual tail; plus alpha `1/2` no-tail.
- Baselines: SGD, Adam, RMSProp, AdaGrad, diagonal curvature preconditioner, full curvature oracle, full gradient-second-moment oracle, low-rank curvature oracle with tail, periodic SVD low-rank eigen-tail.
- Total wall time: `{total_wall:.3f}` seconds
- Peak resident memory from `resource.getrusage`: `{peak_rss_mb:.1f}` MB

Command run:

```bash
{command}
```

## Results
{metrics_table(summary)}

## Direction, Stability, And Alignment Diagnostics
{diagnostic_table(summary)}

For the mismatch task, `Align curv/cov final` reports final subspace overlap with the population curvature top-`k` eigenspace and the deliberately dominant observed-gradient second-moment directions. The mismatch control is constructed so noise axis `1` dominates observed gradients while curvature axis `0` is the leading population preconditioning direction.

## Negative And Null Findings
- The decision rule did not require promotion unless Oja eigen-tail produced a distinct stable loss improvement and stayed within `1.5x` Adam wall time. The measured wall ratios remain part of the gate, even on this tiny CPU implementation.
- Matching by low-rank oracle, periodic SVD, or diagonal baselines counts against the continuous-Oja claim because it suggests the benefit is not unique to online Oja memory.
- The covariance/curvature mismatch task is intentionally adversarial for covariance preconditioning: alignment with observed covariance can be the wrong basis for curvature reduction.

## Analysis
- Oja eigen-tail uses the post-update Oja subspace on each step, corrected EMA eigenvalues, and an EMA scalar residual variance for the tail. The no-tail variant isolates whether the explicit residual term is carrying the useful update.
- The full curvature oracle is an optimistic population-Hessian preconditioner. The full gradient-second-moment oracle is an optimistic covariance preconditioner and can point at the wrong basis in the mismatch task.
- Periodic SVD is charged for dense refreshes and serves as a cheap GaLore-like low-rank maintenance control, not an optimized implementation claim.

## Limitations
- This is a toy CPU quadratic probe, not neural training.
- Learning rates are hand-set for a bounded fast-lane check rather than equally swept.
- Gradient noise is synthetic and stationary; warmup, phase transitions, layerwise tensors, mixed precision, and distributed behavior are untested.
- Wall time is Python/PyTorch CPU timing at dimension `{config.dim}`; it is useful for relative constant-factor warning signs, not final systems benchmarking.

## Next Gate Recommendation
**{rec.capitalize()}**. {reason}
"""
    report_path.write_text(text, encoding="utf-8")


def append_main_report(main_report: Path, focused_report: Path, run_id: str, rec: str, reason: str) -> None:
    existing = main_report.read_text(encoding="utf-8") if main_report.exists() else ""
    marker = f"- Eigen-tail report `{focused_report}` from run `{run_id}`."
    if marker in existing:
        return
    addition = (
        "\n\n## Damped Eigen-Tail Probe Update\n"
        f"{marker}\n"
        f"- Gate recommendation after damped eigen-tail probe: **{rec}**. {reason}\n"
    )
    main_report.write_text(existing.rstrip() + addition + "\n", encoding="utf-8")


def self_test() -> None:
    config = ProbeConfig(steps=6, seeds=(0,), dim=16, rank=2, svd_window=4, svd_period=3)
    logger = JsonlLogger(LOG_DIR / "C2_oja_eigen_tail_selftest.jsonl", "C2_oja_eigen_tail_selftest", config)
    task = make_tasks(config, 0)[0]
    rows = [run_one(task, name, config, 0, logger) for name in ("adam", "oja_eigen_tail_alpha_0p5", "periodic_svd_eigen_tail_alpha_0p5")]
    if any(row.steps_completed != config.steps for row in rows):
        raise AssertionError("self-test did not complete all steps")
    if any(not math.isfinite(row.final_loss) for row in rows):
        raise AssertionError("self-test produced nonfinite loss")
    oja = next(row for row in rows if row.optimizer == "oja_eigen_tail_alpha_0p5")
    if oja.orthogonality_error_max is None or oja.orthogonality_error_max > 1.0e-4:
        raise AssertionError("Oja vectors lost orthogonality in self-test")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--steps", type=int, default=ProbeConfig.steps)
    parser.add_argument("--dim", type=int, default=ProbeConfig.dim)
    parser.add_argument("--rank", type=int, default=ProbeConfig.rank)
    parser.add_argument("--seeds", type=parse_seeds, default=ProbeConfig.seeds)
    parser.add_argument("--threshold", type=float, default=ProbeConfig.threshold)
    parser.add_argument("--svd-window", type=int, default=ProbeConfig.svd_window)
    parser.add_argument("--svd-period", type=int, default=ProbeConfig.svd_period)
    parser.add_argument("--write-report", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return

    config = ProbeConfig(
        dim=args.dim,
        rank=args.rank,
        steps=args.steps,
        seeds=args.seeds,
        threshold=args.threshold,
        svd_window=args.svd_window,
        svd_period=args.svd_period,
    )
    if config.device != "cpu":
        raise ValueError("This C2 eigen-tail probe is intentionally CPU-only")
    if config.rank >= config.dim:
        raise ValueError("rank must be smaller than dim for explicit tail handling")

    run_id = args.run_id or f"C2_oja_eigen_tail_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    log_path = LOG_DIR / f"C2_{run_id}.jsonl"
    metrics_path = WORKSPACE / f"{run_id}_metrics.json"
    report_path = WORKSPACE / f"{run_id}_report.md"
    logger = JsonlLogger(log_path, run_id, config)
    command = (
        "uv run --with torch python "
        "/workspace/research/cycle-oja-optimizer-probes/oja_eigen_tail_probe.py "
        f"--run-id {run_id} --write-report"
    )

    logger.emit(
        "run_start",
        "setup",
        0,
        "starting",
        message="starting C2 damped Oja eigen-tail probe",
        extra={
            "config": {
                **asdict(config),
                "optimizers": optimizer_names(),
                "torch_version": torch.__version__,
                "python": platform.python_version(),
                "platform": platform.platform(),
            }
        },
    )

    rows: list[RunResult] = []
    total_start = time.perf_counter()
    stopped_for_budget = False
    for seed in config.seeds:
        for task in make_tasks(config, seed):
            for name in optimizer_names():
                result = run_one(task, name, config, seed, logger)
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
                        "mean_align_curvature_top": result.mean_align_curvature_top,
                        "mean_align_cov_top": result.mean_align_cov_top,
                    },
                    message=f"completed eigen-tail {name} task={task.name} seed={seed}",
                    extra={"optimizer": name, "task": task.name, "seed": seed, "nonfinite": result.nonfinite},
                )
                elapsed = time.perf_counter() - total_start
                if result.nonfinite or elapsed > config.max_wall_time_sec:
                    stopped_for_budget = elapsed > config.max_wall_time_sec
                    logger.emit(
                        "warning",
                        "train",
                        result.steps_completed,
                        "stopped",
                        metrics={"wall_time_sec": elapsed, "nonfinite": float(result.nonfinite)},
                        message="stopping C2 eigen-tail probe due to nonfinite value or wall-time budget",
                    )
                    break
            if stopped_for_budget or (rows and rows[-1].nonfinite):
                break
        if stopped_for_budget or (rows and rows[-1].nonfinite):
            break

    total_wall = time.perf_counter() - total_start
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    summary = summarize(rows)
    rec, reason = decision(summary)
    metrics = {
        "run_id": run_id,
        "config": asdict(config),
        "summary": summary,
        "per_seed": [asdict(row) for row in rows],
        "decision": {"recommendation": rec, "reason": reason},
        "artifacts": {
            "log_path": str(log_path),
            "metrics_path": str(metrics_path),
            "focused_report_path": str(report_path) if args.write_report else None,
            "main_report_path": str(MAIN_REPORT) if args.write_report else None,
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
        append_main_report(MAIN_REPORT, report_path, run_id, rec, reason)

    logger.emit(
        "run_end",
        "done",
        config.steps,
        "completed" if not stopped_for_budget else "stopped",
        metrics={"wall_time_sec": total_wall, "peak_rss_mb": peak_rss_mb},
        message="completed C2 damped Oja eigen-tail probe",
        extra={"artifacts": metrics["artifacts"], "summary": summary, "decision": metrics["decision"]},
    )

    print(metrics_table(summary))
    print()
    print(diagnostic_table(summary))
    print(f"recommendation={rec}: {reason}")
    print(f"run_id={run_id}")
    print(f"metrics_path={metrics_path}")
    print(f"log_path={log_path}")
    if args.write_report:
        print(f"focused_report_path={report_path}")
        print(f"main_report_path={MAIN_REPORT}")
    print(f"total_wall_time_sec={total_wall:.3f}")
    print(f"peak_rss_mb={peak_rss_mb:.1f}")


if __name__ == "__main__":
    main()
