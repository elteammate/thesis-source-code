#!/usr/bin/env python3
"""Tiny CPU probe for online low-rank Oja optimizer variants.

This is deliberately scoped to one vector parameter on a synthetic stochastic
linear-regression problem. It is not a general optimizer implementation.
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
PREVIOUS_RUN_ID = "C2_optimizer_probe_20260501T000200Z"


@dataclass(frozen=True)
class ProbeConfig:
    dim: int = 64
    rank: int = 4
    signal_rank: int = 4
    steps: int = 800
    batch_size: int = 128
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    threshold: float = 1.0e-3
    noise_std: float = 0.05
    tail_signal_scale: float = 0.02
    eig_max: float = 80.0
    eig_min: float = 0.2
    dtype: str = "float32"
    device: str = "cpu"
    log_every: int = 100
    max_wall_time_sec: float = 600.0
    oja_lr: float = 0.08
    oja_beta: float = 0.98
    oja_eps: float = 1.0e-8


@dataclass
class OptimizerResult:
    name: str
    seed: int
    final_loss: float
    initial_loss: float
    steps_to_threshold: int | None
    wall_time_sec: float
    lr: float
    tail_lr: float | None
    min_loss: float
    nonfinite: bool


@dataclass(frozen=True)
class OptimizerSpec:
    lr: float
    tail_lr: float | None = None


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


@dataclass(frozen=True)
class Problem:
    basis: torch.Tensor
    eigvals: torch.Tensor
    theta_star: torch.Tensor
    xs: torch.Tensor
    ys: torch.Tensor


def parse_seeds(text: str) -> tuple[int, ...]:
    seeds = tuple(int(part.strip()) for part in text.split(",") if part.strip())
    if not seeds:
        raise argparse.ArgumentTypeError("at least one seed is required")
    return seeds


def make_problem(config: ProbeConfig, seed: int) -> Problem:
    dtype = getattr(torch, config.dtype)
    device = torch.device(config.device)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    random_matrix = torch.randn(config.dim, config.dim, generator=gen, dtype=dtype)
    basis, _ = torch.linalg.qr(random_matrix)
    basis = basis.to(device)

    top = torch.linspace(config.eig_max, 8.0, config.signal_rank, dtype=dtype)
    tail_count = config.dim - config.signal_rank
    tail = torch.logspace(
        math.log10(config.eig_min),
        math.log10(1.0),
        tail_count,
        dtype=dtype,
    )
    eigvals = torch.cat([top, tail]).to(device)

    coeff = torch.zeros(config.dim, dtype=dtype, device=device)
    coeff[: config.signal_rank] = torch.linspace(1.0, 0.4, config.signal_rank, dtype=dtype)
    if tail_count > 0 and config.tail_signal_scale > 0:
        coeff[config.signal_rank :] = (
            config.tail_signal_scale
            * torch.randn(tail_count, generator=gen, dtype=dtype, device=device)
            / math.sqrt(tail_count)
        )
    theta_star = basis @ coeff

    z = torch.randn(
        config.steps,
        config.batch_size,
        config.dim,
        generator=gen,
        dtype=dtype,
        device=device,
    )
    xs = (z * eigvals.sqrt()) @ basis.T
    noise = config.noise_std * torch.randn(
        config.steps,
        config.batch_size,
        generator=gen,
        dtype=dtype,
        device=device,
    )
    ys = xs @ theta_star + noise
    return Problem(basis=basis, eigvals=eigvals, theta_star=theta_star, xs=xs, ys=ys)


def population_loss(theta: torch.Tensor, problem: Problem) -> torch.Tensor:
    delta_in_basis = problem.basis.T @ (theta - problem.theta_star)
    return 0.5 * torch.sum(problem.eigvals * delta_in_basis.square())


def stochastic_grad(theta: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    residual = x @ theta - y
    return x.T @ residual / x.shape[0]


class SgdVector:
    def __init__(self, lr: float) -> None:
        self.lr = lr

    def direction(self, grad: torch.Tensor) -> torch.Tensor:
        return grad

    def step(self, theta: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
        return theta - self.lr * self.direction(grad)


class AdamVector:
    def __init__(self, lr: float, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8) -> None:
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.m: torch.Tensor | None = None
        self.v: torch.Tensor | None = None

    def step(self, theta: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
        if self.m is None or self.v is None:
            self.m = torch.zeros_like(grad)
            self.v = torch.zeros_like(grad)
        self.t += 1
        self.m.mul_(self.beta1).add_(grad, alpha=1.0 - self.beta1)
        self.v.mul_(self.beta2).addcmul_(grad, grad, value=1.0 - self.beta2)
        m_hat = self.m / (1.0 - self.beta1**self.t)
        v_hat = self.v / (1.0 - self.beta2**self.t)
        return theta - self.lr * m_hat / (v_hat.sqrt() + self.eps)


class OjaState:
    """Online rank-k tracker for the dominant eigenspace of E[g g^T]."""

    def __init__(
        self,
        dim: int,
        rank: int,
        dtype: torch.dtype,
        device: torch.device,
        seed: int,
        oja_lr: float,
        beta: float,
        eps: float,
    ) -> None:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        init = torch.randn(dim, rank, generator=gen, dtype=dtype).to(device)
        self.vectors, _ = torch.linalg.qr(init, mode="reduced")
        self.eigenvalues = torch.zeros(rank, dtype=dtype, device=device)
        self.steps = 0
        self.oja_lr = oja_lr
        self.beta = beta
        self.eps = eps

    def update(self, grad: torch.Tensor) -> None:
        with torch.no_grad():
            self.steps += 1
            projected = self.vectors.T @ grad
            self.eigenvalues.mul_(self.beta).add_(projected.square(), alpha=1.0 - self.beta)
            # Stochastic subspace iteration for C = E[g g^T], followed by QR.
            candidate = self.vectors + self.oja_lr * torch.outer(grad, projected)
            self.vectors, _ = torch.linalg.qr(candidate, mode="reduced")

    def corrected_eigenvalues(self) -> torch.Tensor:
        correction = 1.0 - self.beta**max(self.steps, 1)
        return self.eigenvalues / correction


class OjaProjectedVector:
    def __init__(self, lr: float, state: OjaState) -> None:
        self.lr = lr
        self.state = state

    def step(self, theta: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
        self.state.update(grad)
        coeff = self.state.vectors.T @ grad
        direction = self.state.vectors @ coeff
        return theta - self.lr * direction


class OjaProjectedSgdTailVector:
    def __init__(self, lr: float, tail_lr: float, state: OjaState) -> None:
        self.lr = lr
        self.tail_lr = tail_lr
        self.state = state

    def step(self, theta: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
        self.state.update(grad)
        coeff = self.state.vectors.T @ grad
        low_rank_direction = self.state.vectors @ coeff
        residual = grad - low_rank_direction
        return theta - self.lr * low_rank_direction - self.tail_lr * residual


class OjaEigenPrecondVector:
    def __init__(self, lr: float, state: OjaState) -> None:
        self.lr = lr
        self.state = state

    def step(self, theta: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
        self.state.update(grad)
        coeff = self.state.vectors.T @ grad
        denom = self.state.corrected_eigenvalues().sqrt().clamp_min(self.state.eps)
        direction = self.state.vectors @ (coeff / denom)
        return theta - self.lr * direction


class OjaEigenPrecondSgdTailVector:
    def __init__(self, lr: float, tail_lr: float, state: OjaState) -> None:
        self.lr = lr
        self.tail_lr = tail_lr
        self.state = state

    def step(self, theta: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
        self.state.update(grad)
        coeff = self.state.vectors.T @ grad
        denom = self.state.corrected_eigenvalues().sqrt().clamp_min(self.state.eps)
        low_rank_direction = self.state.vectors @ (coeff / denom)
        projected_grad = self.state.vectors @ coeff
        residual = grad - projected_grad
        return theta - self.lr * low_rank_direction - self.tail_lr * residual


def optimizer_specs(config: ProbeConfig) -> dict[str, OptimizerSpec]:
    del config
    return {
        "sgd": OptimizerSpec(lr=0.015),
        "adam": OptimizerSpec(lr=0.08),
        "oja_projected": OptimizerSpec(lr=0.012),
        "oja_eigen_precond": OptimizerSpec(lr=0.035),
        # Tail LR is intentionally below the full SGD baseline LR. It lets the
        # residual coordinates move without turning the variant into plain SGD.
        "oja_projected_sgd_tail": OptimizerSpec(lr=0.012, tail_lr=0.003),
        "oja_eigen_precond_sgd_tail": OptimizerSpec(lr=0.035, tail_lr=0.003),
    }


def make_optimizer(name: str, spec: OptimizerSpec, config: ProbeConfig, seed: int) -> object:
    dtype = getattr(torch, config.dtype)
    device = torch.device(config.device)
    if name == "sgd":
        return SgdVector(spec.lr)
    if name == "adam":
        return AdamVector(spec.lr)
    oja_state = OjaState(
        dim=config.dim,
        rank=config.rank,
        dtype=dtype,
        device=device,
        seed=10_000 + seed,
        oja_lr=config.oja_lr,
        beta=config.oja_beta,
        eps=config.oja_eps,
    )
    if name == "oja_projected":
        return OjaProjectedVector(spec.lr, oja_state)
    if name == "oja_eigen_precond":
        return OjaEigenPrecondVector(spec.lr, oja_state)
    if name == "oja_projected_sgd_tail":
        if spec.tail_lr is None:
            raise ValueError(f"{name} requires tail_lr")
        return OjaProjectedSgdTailVector(spec.lr, spec.tail_lr, oja_state)
    if name == "oja_eigen_precond_sgd_tail":
        if spec.tail_lr is None:
            raise ValueError(f"{name} requires tail_lr")
        return OjaEigenPrecondSgdTailVector(spec.lr, spec.tail_lr, oja_state)
    raise ValueError(f"unknown optimizer {name}")


def run_one_optimizer(
    name: str,
    spec: OptimizerSpec,
    config: ProbeConfig,
    problem: Problem,
    seed: int,
    logger: JsonlLogger,
) -> OptimizerResult:
    theta = torch.zeros_like(problem.theta_star)
    opt = make_optimizer(name, spec, config, seed)
    initial_loss = float(population_loss(theta, problem).item())
    min_loss = initial_loss
    steps_to_threshold: int | None = None
    nonfinite = False
    start = time.perf_counter()

    for step in range(1, config.steps + 1):
        grad = stochastic_grad(theta, problem.xs[step - 1], problem.ys[step - 1])
        theta = opt.step(theta, grad)  # type: ignore[attr-defined]
        if not torch.isfinite(theta).all():
            nonfinite = True
            logger.emit(
                "warning",
                "train",
                step,
                "warning",
                message=f"{name} seed {seed} produced nonfinite theta",
            )
            break
        loss = float(population_loss(theta, problem).item())
        min_loss = min(min_loss, loss)
        if not math.isfinite(loss):
            nonfinite = True
            logger.emit(
                "warning",
                "train",
                step,
                "warning",
                metrics={"loss": loss, "lr": spec.lr, "tail_lr": spec.tail_lr or 0.0},
                message=f"{name} seed {seed} produced nonfinite loss",
            )
            break
        if steps_to_threshold is None and loss <= config.threshold:
            steps_to_threshold = step
        if step % config.log_every == 0 or step == 1 or step == config.steps:
            logger.emit(
                "train_step",
                "train",
                step,
                "running",
                metrics={"loss": loss, "lr": spec.lr, "tail_lr": spec.tail_lr or 0.0},
                message=f"{name} seed={seed}",
                extra={"optimizer": name, "seed": seed},
            )

    final_loss = float(population_loss(theta, problem).item())
    wall = time.perf_counter() - start
    return OptimizerResult(
        name=name,
        seed=seed,
        final_loss=final_loss,
        initial_loss=initial_loss,
        steps_to_threshold=steps_to_threshold,
        wall_time_sec=wall,
        lr=spec.lr,
        tail_lr=spec.tail_lr,
        min_loss=min_loss,
        nonfinite=nonfinite,
    )


def summarize(results: Iterable[OptimizerResult]) -> list[dict[str, object]]:
    grouped: dict[str, list[OptimizerResult]] = {}
    for result in results:
        grouped.setdefault(result.name, []).append(result)

    summary: list[dict[str, object]] = []
    for name, rows in sorted(grouped.items()):
        final_losses = torch.tensor([row.final_loss for row in rows], dtype=torch.float64)
        walls = torch.tensor([row.wall_time_sec for row in rows], dtype=torch.float64)
        threshold_steps = [row.steps_to_threshold for row in rows if row.steps_to_threshold is not None]
        summary.append(
            {
                "optimizer": name,
                "seeds": len(rows),
                "final_loss_mean": float(final_losses.mean().item()),
                "final_loss_std": float(final_losses.std(unbiased=False).item()),
                "min_final_loss": float(final_losses.min().item()),
                "max_final_loss": float(final_losses.max().item()),
                "steps_to_threshold_median": (
                    float(torch.tensor(threshold_steps, dtype=torch.float64).median().item())
                    if threshold_steps
                    else None
                ),
                "threshold_hits": len(threshold_steps),
                "wall_time_sec_mean": float(walls.mean().item()),
                "nonfinite_runs": sum(1 for row in rows if row.nonfinite),
            }
        )
    return summary


def markdown_table(summary: list[dict[str, object]]) -> str:
    lines = [
        "| Optimizer | Final loss mean | Final loss std | Threshold hits | Median steps to threshold | Mean wall time (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary:
        median_steps = row["steps_to_threshold_median"]
        median_text = "n/a" if median_steps is None else f"{median_steps:.0f}"
        lines.append(
            "| {optimizer} | {final_loss_mean:.6g} | {final_loss_std:.3g} | {threshold_hits}/{seeds} | {median} | {wall:.4f} |".format(
                optimizer=row["optimizer"],
                final_loss_mean=row["final_loss_mean"],
                final_loss_std=row["final_loss_std"],
                threshold_hits=row["threshold_hits"],
                seeds=row["seeds"],
                median=median_text,
                wall=row["wall_time_sec_mean"],
            )
        )
    return "\n".join(lines)


def comparison_table(current: list[dict[str, object]], previous: list[dict[str, object]]) -> str:
    previous_by_name = {str(row["optimizer"]): row for row in previous}
    lines = [
        "| Optimizer | Previous final loss mean | New final loss mean | New threshold hits | New/Adam wall time | Gate status |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    current_adam = next(row for row in current if row["optimizer"] == "adam")
    adam_wall = float(current_adam["wall_time_sec_mean"])
    adam_loss = float(current_adam["final_loss_mean"])
    for row in current:
        name = str(row["optimizer"])
        prev = previous_by_name.get(name)
        prev_loss = "n/a" if prev is None else f"{float(prev['final_loss_mean']):.6g}"
        current_loss = float(row["final_loss_mean"])
        hits = int(row["threshold_hits"])
        wall_ratio = float(row["wall_time_sec_mean"]) / adam_wall
        loss_ok = current_loss <= 1.1 * adam_loss
        hit_ok = hits >= 4
        wall_ok = wall_ratio <= 1.5
        if name in {"oja_projected_sgd_tail", "oja_eigen_precond_sgd_tail"}:
            gate = "pass" if loss_ok and hit_ok and wall_ok else "fail"
        else:
            gate = "reference"
        lines.append(
            "| {optimizer} | {prev_loss} | {current_loss:.6g} | {hits}/{seeds} | {wall_ratio:.2f}x | {gate} |".format(
                optimizer=name,
                prev_loss=prev_loss,
                current_loss=current_loss,
                hits=hits,
                seeds=row["seeds"],
                wall_ratio=wall_ratio,
                gate=gate,
            )
        )
    return "\n".join(lines)


def load_previous_summary() -> list[dict[str, object]]:
    previous_metrics = Path(
        f"/workspace/research/cycle-oja-optimizer-probes/{PREVIOUS_RUN_ID}_metrics.json"
    )
    if not previous_metrics.exists():
        return []
    with previous_metrics.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return list(data["summary"])


def promotion_decision(summary: list[dict[str, object]]) -> tuple[str, str]:
    adam = next(row for row in summary if row["optimizer"] == "adam")
    adam_loss = float(adam["final_loss_mean"])
    adam_wall = float(adam["wall_time_sec_mean"])
    candidates = [
        row
        for row in summary
        if row["optimizer"] in {"oja_projected_sgd_tail", "oja_eigen_precond_sgd_tail"}
    ]
    passing = []
    failure_reasons = []
    for row in candidates:
        name = str(row["optimizer"])
        loss = float(row["final_loss_mean"])
        hits = int(row["threshold_hits"])
        wall_ratio = float(row["wall_time_sec_mean"]) / adam_wall
        failed = []
        if hits < 4:
            failed.append(f"only {hits}/5 threshold hits")
        if loss > 1.1 * adam_loss:
            failed.append(f"mean final loss {loss:.6g} is >10% above Adam {adam_loss:.6g}")
        if wall_ratio > 1.5:
            failed.append(f"wall time {wall_ratio:.2f}x Adam")
        if failed:
            failure_reasons.append(f"{name}: {', '.join(failed)}")
        else:
            passing.append(name)
    if passing:
        return "promote", f"{', '.join(passing)} passed the CPU tail gate."
    return "revise", "; ".join(failure_reasons)


def write_report(
    report_path: Path,
    metrics_path: Path,
    log_path: Path,
    run_id: str,
    config: ProbeConfig,
    summary: list[dict[str, object]],
    total_wall: float,
    peak_rss_mb: float,
) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    previous_summary = load_previous_summary()
    decision, decision_reason = promotion_decision(summary)
    command = (
        "uv run --with torch python "
        "/workspace/research/cycle-oja-optimizer-probes/oja_quadratic_probe.py "
        f"--run-id {run_id} --write-report"
    )
    text = f"""# C2 Optimizer Probes: Tiny Oja Quadratic Probe

## Summary
This fast-lane continuation added residual-tail fallback variants to the C2 Oja quadratic probe. The new variants keep the online rank-`{config.rank}` Oja state, use the same low-rank projected or eigen-preconditioned direction as the previous C2 run, and add a small SGD step on the residual gradient outside the tracked subspace.

Decision: **{decision}**. {decision_reason}

Cross-cycle interpretation constraint: broad online projection novelty is crowded by OSD/Ori-style work. C2 must not propose neural training for projected-gradient rule 1 as a novel method from this result alone; any projected-gradient interpretation first needs diagnostics against OSD/Ori/GaLore-like behavior.

C3 diagnostic status: the current probe does not include Oja-vs-normalized-momentum cosine, residual-gradient energy outside the tracked Oja subspace/factors, or effective eigen scaling coefficient/exponent diagnostics. Treat those as the next CPU diagnostic gate before any neural promotion or broad interpretation.

## Method
- Run ID: `{run_id}`
- Previous comparison run: `{PREVIOUS_RUN_ID}`
- Script: `/workspace/research/cycle-oja-optimizer-probes/oja_quadratic_probe.py`
- Metrics artifact: `{metrics_path}`
- JSONL log: `{log_path}`
- Device and dtype: `{config.device}`, `{config.dtype}`
- Problem: vector dimension `{config.dim}`, Oja rank `{config.rank}`, `{config.steps}` steps, batch size `{config.batch_size}`, seeds `{','.join(str(seed) for seed in config.seeds)}`
- Objective metric: exact population quadratic loss, not minibatch training loss
- Threshold: population loss <= `{config.threshold}`
- Tail fallback learning rate: `0.003` for both tail variants, chosen conservatively below the SGD baseline learning rate `0.015`
- Total wall time: `{total_wall:.3f}` seconds
- Peak resident memory from `resource.getrusage`: `{peak_rss_mb:.1f}` MB

Command run:

```bash
{command}
```

## Results
{markdown_table(summary)}

## Comparison To Previous C2 Run
{comparison_table(summary, previous_summary)}

Tail performance gate: a tail variant only clears the local performance screen if it reaches population loss <= `1e-3` on at least `4/5` seeds, is within `10%` of Adam final loss, and stays under `1.5x` Adam wall time. Passing this local screen is not enough for neural promotion until the C1/C3 diagnostic gate below is complete.

## Negative And Null Findings
- The tail variants test whether a small residual-gradient fallback fixes the known blind spot where pure low-rank Oja ignores target components outside the tracked subspace.
- Any gate failure here is narrow evidence about this CPU quadratic probe only. The probe still does not test neural nonstationarity, layerwise scaling, mixed precision, or large parameter tensors.
- C1 found that broad online projection novelty is crowded by OSD/Ori-style work. Do not propose neural training for the projected-gradient rule as a novel method from this result alone; require explicit diagnostics against OSD/Ori/GaLore-like behavior first.

## Analysis
The run preserves the same synthetic problem, seeds, steps, batch size, and baseline learning rates as the previous C2 result. The only added optimizer behavior is the residual-tail SGD term. This makes the tail comparison directly attributable to adding `grad - P grad` updates, subject to the light hand tuning noted above.

## Limitations
- This is a toy CPU vector-parameter experiment, not a neural network optimizer benchmark.
- Learning rates were hand-tuned lightly, not searched equally across optimizers. The tail learning rate was not swept.
- The stochastic gradients come from synthetic linear regression; real training nonstationarity, warmup, and layerwise scaling are untested.
- The Oja variants still pay per-step QR orthonormalization overhead in Python/PyTorch, which is visible in wall-clock comparisons at this small dimension.
- Results are preliminary five-seed evidence for deciding the next probe, not a benchmark conclusion.

## Recommendation
{decision.capitalize()}: {decision_reason}

If the decision above is `promote` by the local tail performance gate, interpret that only as permission to run the next CPU diagnostic gate. It is not a neural-promotion decision until the diagnostics below are complete.

## Next CPU Diagnostic Gate
Before interpreting the C2 tail follow-up, proposing neural training, or making broad novelty claims, run a CPU-only diagnostic pass on the same quadratic setup and report:

- Oja update direction versus normalized-momentum/update cosine, per optimizer and seed.
- Residual gradient energy outside the tracked Oja subspace/factors, `||grad - P grad||^2 / ||grad||^2`, with seed-level and step-averaged summaries.
- Effective eigen scaling coefficient or exponent for eigen-preconditioned/matrix-style rules, so `oja_eigen_precond` and `oja_eigen_precond_sgd_tail` can be checked for degenerate normalized-momentum, Shampoo-like, or GaLore-like behavior.
- OSD/Ori/GaLore-like comparison notes for projected-gradient variants before any novelty claim or neural probe proposal.

This diagnostic gate should reuse CPU defaults where possible, stay under the same 10-minute budget, avoid GPU use unless a later team lead decision admits it, and leave completed run metrics unchanged.
"""
    report_path.write_text(text, encoding="utf-8")


def self_test() -> None:
    config = ProbeConfig(steps=4, batch_size=8, seeds=(0,))
    problem = make_problem(config, seed=0)
    grad = stochastic_grad(torch.zeros_like(problem.theta_star), problem.xs[0], problem.ys[0])
    state = OjaState(
        dim=config.dim,
        rank=config.rank,
        dtype=getattr(torch, config.dtype),
        device=torch.device(config.device),
        seed=123,
        oja_lr=config.oja_lr,
        beta=config.oja_beta,
        eps=config.oja_eps,
    )
    state.update(grad)
    gram = state.vectors.T @ state.vectors
    identity = torch.eye(config.rank, dtype=gram.dtype, device=gram.device)
    if not torch.allclose(gram, identity, atol=2e-5, rtol=2e-5):
        raise AssertionError("Oja vectors are not orthonormal after update")
    if state.eigenvalues.shape != (config.rank,):
        raise AssertionError("Oja eigenvalue shape mismatch")
    if not torch.isfinite(state.eigenvalues).all():
        raise AssertionError("Oja eigenvalues are nonfinite")
    for name in ("oja_projected_sgd_tail", "oja_eigen_precond_sgd_tail"):
        spec = optimizer_specs(config)[name]
        opt = make_optimizer(name, spec, config, seed=0)
        theta = opt.step(torch.zeros_like(problem.theta_star), grad)  # type: ignore[attr-defined]
        if theta.shape != problem.theta_star.shape:
            raise AssertionError(f"{name} returned wrong theta shape")
        if not torch.isfinite(theta).all():
            raise AssertionError(f"{name} returned nonfinite theta")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--steps", type=int, default=ProbeConfig.steps)
    parser.add_argument("--batch-size", type=int, default=ProbeConfig.batch_size)
    parser.add_argument("--dim", type=int, default=ProbeConfig.dim)
    parser.add_argument("--rank", type=int, default=ProbeConfig.rank)
    parser.add_argument("--seeds", type=parse_seeds, default=ProbeConfig.seeds)
    parser.add_argument("--threshold", type=float, default=ProbeConfig.threshold)
    parser.add_argument("--write-report", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()

    config = ProbeConfig(
        dim=args.dim,
        rank=args.rank,
        steps=args.steps,
        batch_size=args.batch_size,
        seeds=args.seeds,
        threshold=args.threshold,
    )
    if config.device != "cpu":
        raise ValueError("This C2 fast-lane probe is intentionally CPU-only")

    run_id = args.run_id or f"C2_optimizer_probe_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    log_path = Path(f"/workspace/logs/C2_{run_id}.jsonl")
    metrics_path = Path(f"/workspace/research/cycle-oja-optimizer-probes/{run_id}_metrics.json")
    report_path = Path("/workspace/reports/C2_optimizer_probes.md")
    logger = JsonlLogger(log_path, run_id, config)

    logger.emit(
        "run_start",
        "setup",
        0,
        "starting",
        message="starting tiny Oja quadratic probe",
        extra={
            "config": {
                **asdict(config),
                "torch_version": torch.__version__,
                "python": platform.python_version(),
                "platform": platform.platform(),
            }
        },
    )

    all_results: list[OptimizerResult] = []
    specs = optimizer_specs(config)
    total_start = time.perf_counter()
    for seed in config.seeds:
        problem = make_problem(config, seed)
        for name, spec in specs.items():
            result = run_one_optimizer(name, spec, config, problem, seed, logger)
            all_results.append(result)
            logger.emit(
                "eval",
                "eval",
                config.steps,
                "ok",
                metrics={
                    "final_loss": result.final_loss,
                    "min_loss": result.min_loss,
                    "wall_time_sec": result.wall_time_sec,
                },
                message=f"completed {name} seed={seed}",
                extra={
                    "optimizer": name,
                    "seed": seed,
                    "steps_to_threshold": result.steps_to_threshold,
                    "nonfinite": result.nonfinite,
                },
            )
            elapsed = time.perf_counter() - total_start
            if elapsed > config.max_wall_time_sec:
                logger.emit(
                    "warning",
                    "train",
                    config.steps,
                    "stopped",
                    metrics={"wall_time_sec": elapsed},
                    message="stopping because C2 wall-time budget was exceeded",
                )
                break
        else:
            continue
        break

    total_wall = time.perf_counter() - total_start
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    summary = summarize(all_results)
    metrics = {
        "run_id": run_id,
        "config": asdict(config),
        "summary": summary,
        "per_seed": [asdict(result) for result in all_results],
        "artifacts": {
            "log_path": str(log_path),
            "metrics_path": str(metrics_path),
            "report_path": str(report_path) if args.write_report else None,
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

    if args.write_report:
        write_report(report_path, metrics_path, log_path, run_id, config, summary, total_wall, peak_rss_mb)

    logger.emit(
        "run_end",
        "done",
        config.steps,
        "completed",
        metrics={"wall_time_sec": total_wall, "peak_rss_mb": peak_rss_mb},
        message="completed tiny Oja quadratic probe",
        extra={"artifacts": metrics["artifacts"], "summary": summary},
    )

    print(markdown_table(summary))
    print(f"run_id={run_id}")
    print(f"metrics_path={metrics_path}")
    print(f"log_path={log_path}")
    if args.write_report:
        print(f"report_path={report_path}")
    print(f"total_wall_time_sec={total_wall:.3f}")
    print(f"peak_rss_mb={peak_rss_mb:.1f}")


if __name__ == "__main__":
    main()
