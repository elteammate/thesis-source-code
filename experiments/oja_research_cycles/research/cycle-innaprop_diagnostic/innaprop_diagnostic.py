#!/usr/bin/env python3
"""C85 INNAprop deterministic dynamics and update-geometry diagnostic.

This is a source-bounded local proxy. It implements the INNAprop recurrence
from Algorithm 1 of the OpenReview/TMLR source on synthetic objectives, then
compares it to AdamW, RMSprop, SGDM, Nesterov, and C82 controls.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np


ROOT = Path("/workspace")
OWNED = ROOT / "research/cycle-innaprop_diagnostic"
REPORT = ROOT / "reports/C85_innaprop_diagnostic.md"
RUN_PREFIX = "C85_innaprop_diagnostic"
SOURCE = {
    "title": "A second-order-like optimizer with adaptive gradient scaling for deep learning",
    "url": "https://openreview.net/forum?id=3khtiJDXQW",
    "pdf": "https://openreview.net/pdf?id=3khtiJDXQW",
    "venue_status_date": "accepted TMLR; published 2025-12-03; accessed 2026-05-01",
    "source_trigger": (
        "INNAprop combines INNA dynamics with RMSprop adaptive gradient scaling while keeping "
        "AdamW/SGD-like memory/compute and improving some LLM settings."
    ),
}
EPS = 1.0e-12


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def default_run_id() -> str:
    return f"{RUN_PREFIX}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_cpu_proxy"


def json_safe(value: object) -> object:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        val = float(value)
        return val if math.isfinite(val) else None
    return value


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(payload), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def finite_values(values: Iterable[float]) -> list[float]:
    return [float(v) for v in values if math.isfinite(float(v))]


def finite_min(values: Iterable[float]) -> float:
    vals = finite_values(values)
    return float(np.min(vals)) if vals else float("nan")


def finite_max(values: Iterable[float]) -> float:
    vals = finite_values(values)
    return float(np.max(vals)) if vals else float("nan")


def finite_mean(values: Iterable[float]) -> float:
    vals = finite_values(values)
    return float(np.mean(vals)) if vals else float("nan")


def percentile(values: Iterable[float], q: float) -> float:
    vals = sorted(finite_values(values))
    if not vals:
        return float("nan")
    if len(vals) == 1:
        return vals[0]
    pos = (len(vals) - 1) * q / 100.0
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return vals[lo]
    frac = pos - lo
    return vals[lo] * (1.0 - frac) + vals[hi] * frac


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    aa = np.asarray(a, dtype=np.float64).reshape(-1)
    bb = np.asarray(b, dtype=np.float64).reshape(-1)
    denom = float(np.linalg.norm(aa) * np.linalg.norm(bb))
    if denom <= EPS:
        return float("nan")
    return float(np.dot(aa, bb) / denom)


def best_scale(a: np.ndarray, ref: np.ndarray) -> float:
    aa = np.asarray(a, dtype=np.float64).reshape(-1)
    rr = np.asarray(ref, dtype=np.float64).reshape(-1)
    denom = float(np.dot(rr, rr))
    if denom <= EPS:
        return float("nan")
    return float(np.dot(aa, rr) / denom)


@dataclass(frozen=True)
class ObjectiveSpec:
    name: str
    kind: str
    dim: int
    diag: tuple[float, ...]
    x0: tuple[float, ...]
    steps: int
    condition_number: float
    nonstationary: bool = False

    def center(self, step: int) -> np.ndarray:
        if self.kind == "nonstationary_scalar":
            if step < self.steps // 3:
                return np.array([0.0], dtype=np.float64)
            if step < 2 * self.steps // 3:
                return np.array([3.0], dtype=np.float64)
            return np.array([-2.0], dtype=np.float64)
        return np.zeros(self.dim, dtype=np.float64)

    def curvature(self, step: int) -> np.ndarray:
        if self.kind == "nonstationary_scalar":
            if step < self.steps // 3:
                return np.array([1.0], dtype=np.float64)
            if step < 2 * self.steps // 3:
                return np.array([16.0], dtype=np.float64)
            return np.array([0.5], dtype=np.float64)
        return np.asarray(self.diag, dtype=np.float64)

    def value(self, x: np.ndarray, step: int) -> float:
        z = x - self.center(step)
        return float(0.5 * np.sum(self.curvature(step) * z * z))

    def grad(self, x: np.ndarray, step: int) -> np.ndarray:
        return self.curvature(step) * (x - self.center(step))


@dataclass(frozen=True)
class MethodSpec:
    method_identity: str
    family: str
    beta1: float = 0.9
    beta2: float = 0.999
    sigma: float = 0.999
    alpha: float = 1.0
    beta_inna: float = 1.0
    eps: float = 1.0e-8
    weight_decay: float = 0.0
    schedule: str = "constant"
    reset_period: int = 0
    update_clip: float = 0.0
    norm_cap: float = 0.0
    is_proxy: bool = False
    proxy_target: str = ""
    proxy_faithfulness: str = ""

    def state_bytes(self, dim: int) -> int:
        if self.family in {"adamw"}:
            return int(2 * dim * 8)
        if self.family in {"rmsprop", "sgdm", "nesterov"}:
            return int(dim * 8)
        if self.family == "innaprop":
            return int(2 * dim * 8)
        return 0

    def transient_bytes_upper(self, dim: int) -> int:
        # Conservative fixed-size upper bound for temporary update/denominator vectors.
        return self.state_bytes(dim) + int(3 * dim * 8)

    def tags(self) -> dict[str, object]:
        return {
            "c82_beta1_zero": self.beta1 == 0.0 or self.method_identity.endswith("_beta1_zero"),
            "c82_cosine_schedule": self.schedule == "cosine",
            "c82_periodic_reset": self.reset_period > 0,
            "c82_update_clip": self.update_clip > 0.0,
            "c82_norm_cap": self.norm_cap > 0.0,
            "c82_epsilon_floor": self.eps >= 1.0e-3,
            "c82_weight_decay_boundary": self.weight_decay > 0.0,
        }


@dataclass
class OptimState:
    m: np.ndarray
    v: np.ndarray
    psi: np.ndarray
    velocity: np.ndarray


@dataclass
class ReplayResult:
    row: dict[str, object]
    updates: np.ndarray
    xs: np.ndarray
    losses: np.ndarray
    update_norms: np.ndarray


@dataclass(frozen=True)
class Config:
    run_id: str
    output_dir: Path
    report_path: Path
    status_path: Path
    steps_scale: float
    lr_values: tuple[float, ...]
    divergence_loss: float
    divergence_norm: float
    run_digits_geometry: bool
    run_methodology_gate: bool
    command: str
    py_compile_status: str
    py_compile_command: str


def make_objectives(steps_scale: float) -> list[ObjectiveSpec]:
    scalar_steps = max(120, int(round(500 * steps_scale)))
    two_d_steps = max(160, int(round(650 * steps_scale)))
    switch_steps = max(150, int(round(600 * steps_scale)))
    return [
        ObjectiveSpec("scalar_quadratic", "scalar_quadratic", 1, (1.0,), (5.0,), scalar_steps, 1.0),
        ObjectiveSpec("ill_conditioned_2d", "ill_conditioned_2d", 2, (1.0, 100.0), (4.0, -4.0), two_d_steps, 100.0),
        ObjectiveSpec("nonstationary_scalar", "nonstationary_scalar", 1, (1.0,), (3.0,), switch_steps, 32.0, True),
    ]


def make_methods(weight_decay: float) -> list[MethodSpec]:
    common = {"weight_decay": weight_decay}
    return [
        MethodSpec("adamw", "adamw", **common),
        MethodSpec("adamw_beta1_zero", "adamw", beta1=0.0, **common),
        MethodSpec("adamw_cosine_schedule", "adamw", schedule="cosine", **common),
        MethodSpec("adamw_periodic_reset", "adamw", reset_period=100, **common),
        MethodSpec("adamw_update_clip", "adamw", update_clip=1.0, **common),
        MethodSpec("adamw_norm_cap", "adamw", norm_cap=1.0, **common),
        MethodSpec("adamw_eps_floor", "adamw", eps=1.0e-3, **common),
        MethodSpec("rmsprop", "rmsprop", **common),
        MethodSpec("rmsprop_cosine_schedule", "rmsprop", schedule="cosine", **common),
        MethodSpec("rmsprop_periodic_reset", "rmsprop", reset_period=100, **common),
        MethodSpec("rmsprop_update_clip", "rmsprop", update_clip=1.0, **common),
        MethodSpec("rmsprop_norm_cap", "rmsprop", norm_cap=1.0, **common),
        MethodSpec("rmsprop_eps_floor", "rmsprop", eps=1.0e-3, **common),
        MethodSpec("sgdm", "sgdm", **common),
        MethodSpec("sgdm_beta1_zero", "sgdm", beta1=0.0, **common),
        MethodSpec("nesterov", "nesterov", **common),
        MethodSpec(
            "innaprop_proxy_a0p1_b0p9",
            "innaprop",
            alpha=0.1,
            beta_inna=0.9,
            is_proxy=True,
            proxy_target="INNAprop",
            proxy_faithfulness="medium:source_algorithm_1_recurrence_on_synthetic_objectives",
            **common,
        ),
        MethodSpec(
            "innaprop_proxy_a1_b1_adamw_b1zero_degeneracy",
            "innaprop",
            alpha=1.0,
            beta_inna=1.0,
            is_proxy=True,
            proxy_target="INNAprop",
            proxy_faithfulness="medium:source_remark_degenerate_to_adamw_beta1_zero",
            **common,
        ),
        MethodSpec(
            "innaprop_proxy_a2_b2",
            "innaprop",
            alpha=2.0,
            beta_inna=2.0,
            is_proxy=True,
            proxy_target="INNAprop",
            proxy_faithfulness="medium:source_algorithm_1_recurrence_on_synthetic_objectives",
            **common,
        ),
        MethodSpec(
            "innaprop_proxy_a0p5_b1",
            "innaprop",
            alpha=0.5,
            beta_inna=1.0,
            is_proxy=True,
            proxy_target="INNAprop",
            proxy_faithfulness="medium:source_algorithm_1_recurrence_on_synthetic_objectives",
            **common,
        ),
    ]


def lr_at_step(base_lr: float, step: int, steps: int, schedule: str) -> float:
    if schedule == "cosine":
        return float(base_lr * 0.5 * (1.0 + math.cos(math.pi * step / max(1, steps - 1))))
    return float(base_lr)


def init_state(method: MethodSpec, x: np.ndarray) -> OptimState:
    zeros = np.zeros_like(x)
    psi = (1.0 - method.alpha * method.beta_inna) * x if method.family == "innaprop" else zeros.copy()
    return OptimState(m=zeros.copy(), v=zeros.copy(), psi=psi.copy(), velocity=zeros.copy())


def maybe_reset(method: MethodSpec, state: OptimState, x: np.ndarray, step: int) -> None:
    if method.reset_period <= 0 or step % method.reset_period != 0:
        return
    state.m[:] = 0.0
    state.v[:] = 0.0
    state.velocity[:] = 0.0
    if method.family == "innaprop":
        state.psi[:] = (1.0 - method.alpha * method.beta_inna) * x


def clip_update(update: np.ndarray, method: MethodSpec) -> np.ndarray:
    out = update
    if method.update_clip > 0.0:
        out = np.clip(out, -method.update_clip, method.update_clip)
    if method.norm_cap > 0.0:
        norm = float(np.linalg.norm(out))
        if norm > method.norm_cap:
            out = out * (method.norm_cap / max(norm, EPS))
    return out


def propose_next(
    x: np.ndarray,
    g: np.ndarray,
    method: MethodSpec,
    state: OptimState,
    base_lr: float,
    lr_t: float,
    step: int,
    steps: int,
) -> tuple[np.ndarray, np.ndarray, str]:
    del steps
    t = step + 1
    if method.family == "adamw":
        state.m = method.beta1 * state.m + (1.0 - method.beta1) * g
        state.v = method.beta2 * state.v + (1.0 - method.beta2) * (g * g)
        m_hat = state.m / max(1.0 - method.beta1**t, EPS)
        v_hat = state.v / max(1.0 - method.beta2**t, EPS)
        update = m_hat / (np.sqrt(v_hat) + method.eps) + method.weight_decay * x
        update = clip_update(update, method)
        x_next = x - lr_t * update
        return x_next, x_next - x, ""
    if method.family == "rmsprop":
        state.v = method.beta2 * state.v + (1.0 - method.beta2) * (g * g)
        v_hat = state.v / max(1.0 - method.beta2**t, EPS)
        update = g / (np.sqrt(v_hat) + method.eps) + method.weight_decay * x
        update = clip_update(update, method)
        x_next = x - lr_t * update
        return x_next, x_next - x, ""
    if method.family == "sgdm":
        state.velocity = method.beta1 * state.velocity + g
        update = state.velocity + method.weight_decay * x
        update = clip_update(update, method)
        x_next = x - lr_t * update
        return x_next, x_next - x, ""
    if method.family == "nesterov":
        state.velocity = method.beta1 * state.velocity + g
        update = g + method.beta1 * state.velocity + method.weight_decay * x
        update = clip_update(update, method)
        x_next = x - lr_t * update
        return x_next, x_next - x, ""
    if method.family == "innaprop":
        if lr_t >= method.beta_inna:
            return x.copy(), np.zeros_like(x), "lr_not_less_than_beta"
        theta_wd = (1.0 - method.weight_decay * lr_t) * x
        state.v = method.sigma * state.v + (1.0 - method.sigma) * (g * g)
        v_hat = state.v / max(1.0 - method.sigma**t, EPS)
        psi_new = (1.0 - lr_t / method.beta_inna) * state.psi + lr_t * (1.0 / method.beta_inna - method.alpha) * theta_wd
        rms_update = g / (np.sqrt(v_hat) + method.eps)
        theta_next = (
            (1.0 + lr_t * (1.0 - method.alpha * method.beta_inna) / (method.beta_inna - lr_t)) * theta_wd
            - (lr_t / (method.beta_inna - lr_t)) * psi_new
            - lr_t * method.beta_inna * rms_update
        )
        delta = theta_next - x
        delta = clip_update(delta, method) if (method.update_clip > 0.0 or method.norm_cap > 0.0) else delta
        state.psi = psi_new
        if method.update_clip > 0.0 or method.norm_cap > 0.0:
            theta_next = x + delta
        return theta_next, delta, ""
    raise ValueError(f"unknown family: {method.family}")


def classify(xs: np.ndarray, losses: np.ndarray, update_norms: np.ndarray, objective: ObjectiveSpec, diverged: bool) -> dict[str, object]:
    if diverged or len(losses) == 0 or not np.all(np.isfinite(losses)):
        return {
            "classification": "diverged",
            "tail_range": float("inf"),
            "tail_drift": float("inf"),
            "oscillation_score": float("inf"),
            "update_norm_p95": float("inf"),
        }
    tail_n = max(50, min(len(xs), len(xs) // 5 if len(xs) >= 250 else len(xs) // 2))
    tail = xs[-tail_n:]
    first = tail[: max(1, tail_n // 2)]
    second = tail[max(1, tail_n // 2) :]
    tail_range = float(np.nanmax(tail, axis=0).max() - np.nanmin(tail, axis=0).min())
    tail_drift = float(np.linalg.norm(np.mean(second, axis=0) - np.mean(first, axis=0))) if len(second) else 0.0
    diffs = np.linalg.norm(np.diff(tail, axis=0), axis=1) if len(tail) > 1 else np.array([0.0])
    oscillation = float(np.mean(diffs))
    final_loss = float(losses[-1])
    dist = float(np.linalg.norm(xs[-1] - objective.center(objective.steps - 1)))
    if final_loss > 1.0e8 or dist > 1.0e4:
        label = "diverged"
    elif tail_range < 1.0e-5 and oscillation < 1.0e-6:
        label = "converged"
    elif tail_range > 1.0e-3 and tail_drift < 0.25 * tail_range and oscillation > 1.0e-5:
        label = "limit_cycle_or_oscillation"
    elif tail_drift >= 0.25 * max(tail_range, EPS) and tail_range > 1.0e-3:
        label = "slow_drift_or_unsettled"
    else:
        label = "near_converged"
    return {
        "classification": label,
        "tail_range": tail_range,
        "tail_drift": tail_drift,
        "oscillation_score": oscillation,
        "update_norm_p95": percentile(update_norms, 95.0),
    }


def run_replay(objective: ObjectiveSpec, method: MethodSpec, lr: float, cfg: Config) -> ReplayResult:
    x = np.asarray(objective.x0, dtype=np.float64).copy()
    state = init_state(method, x)
    losses: list[float] = []
    update_norms: list[float] = []
    grad_norms: list[float] = []
    xs: list[np.ndarray] = []
    updates: list[np.ndarray] = []
    nonfinite_count = 0
    diverged = False
    divergence_step = -1
    divergence_reason = ""
    switch_regret = 0.0
    switch_window = max(4, objective.steps // 15)

    for step in range(objective.steps):
        maybe_reset(method, state, x, step)
        lr_t = lr_at_step(lr, step, objective.steps, method.schedule)
        g = objective.grad(x, step)
        x_next, delta, reason = propose_next(x, g, method, state, lr, lr_t, step, objective.steps)
        if reason:
            diverged = True
            divergence_step = step
            divergence_reason = reason
            nonfinite_count += 1
            break
        f_after = objective.value(x_next, step)
        if not np.all(np.isfinite(x_next)) or not math.isfinite(f_after):
            nonfinite_count += 1
        losses.append(f_after)
        update_norms.append(float(np.linalg.norm(delta)))
        grad_norms.append(float(np.linalg.norm(g)))
        updates.append(delta.copy())
        xs.append(x_next.copy())

        if objective.nonstationary:
            b1 = objective.steps // 3
            b2 = 2 * objective.steps // 3
            if b1 <= step < b1 + switch_window or b2 <= step < b2 + switch_window:
                switch_regret += max(0.0, f_after)

        if (
            nonfinite_count > 0
            or f_after > cfg.divergence_loss
            or float(np.linalg.norm(x_next)) > cfg.divergence_norm
        ):
            diverged = True
            divergence_step = step + 1
            divergence_reason = "post_update_nonfinite_or_unbounded"
            break
        x = x_next

    xs_arr = np.stack(xs, axis=0) if xs else np.zeros((0, objective.dim), dtype=np.float64)
    updates_arr = np.stack(updates, axis=0) if updates else np.zeros((0, objective.dim), dtype=np.float64)
    losses_arr = np.asarray(losses, dtype=np.float64)
    update_norms_arr = np.asarray(update_norms, dtype=np.float64)
    metrics = classify(xs_arr, losses_arr, update_norms_arr, objective, diverged)
    final_center = objective.center(objective.steps - 1)
    tags = method.tags()
    row = {
        "run_id": cfg.run_id,
        "objective": objective.name,
        "objective_kind": objective.kind,
        "dimension": objective.dim,
        "condition_number": objective.condition_number,
        "method_identity": method.method_identity,
        "family": method.family,
        "is_proxy": method.is_proxy,
        "proxy_target": method.proxy_target,
        "proxy_faithfulness": method.proxy_faithfulness,
        "alpha": method.alpha if method.family == "innaprop" else "",
        "beta_inna": method.beta_inna if method.family == "innaprop" else "",
        "beta1": method.beta1,
        "beta2": method.beta2,
        "sigma": method.sigma,
        "lr": float(lr),
        "base_lr": float(lr),
        "weight_decay": method.weight_decay,
        "eps": method.eps,
        "schedule": method.schedule,
        "reset_period": method.reset_period,
        "update_clip": method.update_clip,
        "norm_cap": method.norm_cap,
        "steps_requested": objective.steps,
        "steps_completed": len(losses_arr),
        "diverged": diverged,
        "divergence_step": divergence_step,
        "divergence_reason": divergence_reason,
        "nonfinite_count": nonfinite_count,
        "initial_objective": objective.value(np.asarray(objective.x0, dtype=np.float64), 0),
        "final_objective": float(losses_arr[-1]) if len(losses_arr) else float("inf"),
        "min_objective": finite_min(losses_arr),
        "tail_loss_mean": finite_mean(losses_arr[-max(1, len(losses_arr) // 5) :]) if len(losses_arr) else float("inf"),
        "cumulative_regret": float(np.sum(np.maximum(losses_arr, 0.0))) if len(losses_arr) else float("inf"),
        "switch_window_regret": switch_regret if objective.nonstationary else "",
        "final_distance": float(np.linalg.norm(xs_arr[-1] - final_center)) if len(xs_arr) else float("inf"),
        "path_length": float(np.sum(np.linalg.norm(updates_arr, axis=1))) if len(updates_arr) else 0.0,
        "update_norm_mean": finite_mean(update_norms_arr),
        "grad_norm_p95": percentile(grad_norms, 95.0),
        "state_bytes": method.state_bytes(objective.dim),
        "state_bytes_persistent": method.state_bytes(objective.dim),
        "state_bytes_transient_upper": method.transient_bytes_upper(objective.dim),
        **tags,
        **metrics,
    }
    return ReplayResult(row=row, updates=updates_arr, xs=xs_arr, losses=losses_arr, update_norms=update_norms_arr)


def stable_interval(rows: list[dict[str, object]]) -> str:
    ordered = sorted(rows, key=lambda r: float(r["lr"]))
    intervals: list[tuple[float, float]] = []
    start: float | None = None
    prev: float | None = None
    for row in ordered:
        lr = float(row["lr"])
        stable = str(row["classification"]) in {"converged", "near_converged"} and not bool(row["diverged"])
        if stable and start is None:
            start = lr
        if not stable and start is not None:
            intervals.append((start, prev if prev is not None else start))
            start = None
        prev = lr
    if start is not None:
        intervals.append((start, prev if prev is not None else start))
    return "; ".join(f"{lo:.6g}..{hi:.6g}" if lo != hi else f"{lo:.6g}" for lo, hi in intervals)


def aggregate_results(
    rows: list[dict[str, object]],
    results: dict[tuple[str, str, float, float], ReplayResult],
) -> tuple[list[dict[str, object]], dict[tuple[str, str, float], ReplayResult]]:
    grouped: dict[tuple[str, str, float], list[dict[str, object]]] = {}
    for row in rows:
        key = (str(row["objective"]), str(row["method_identity"]), float(row["weight_decay"]))
        grouped.setdefault(key, []).append(row)

    aggregate: list[dict[str, object]] = []
    best: dict[tuple[str, str, float], ReplayResult] = {}
    for (objective, method, wd), group in sorted(grouped.items()):
        stable = [r for r in group if str(r["classification"]) in {"converged", "near_converged"} and not bool(r["diverged"])]
        candidates = stable if stable else group
        score = "cumulative_regret" if objective == "nonstationary_scalar" else "final_objective"
        best_row = min(candidates, key=lambda r: (float(r[score]), float(r["cumulative_regret"])))
        best[(objective, method, wd)] = results[(objective, method, wd, float(best_row["lr"]))]
        aggregate.append(
            {
                "run_id": best_row["run_id"],
                "objective": objective,
                "method_identity": method,
                "family": best_row["family"],
                "is_proxy": best_row["is_proxy"],
                "proxy_target": best_row["proxy_target"],
                "proxy_faithfulness": best_row["proxy_faithfulness"],
                "alpha": best_row["alpha"],
                "beta_inna": best_row["beta_inna"],
                "beta1": best_row["beta1"],
                "beta2": best_row["beta2"],
                "sigma": best_row["sigma"],
                "weight_decay": wd,
                "eps": best_row["eps"],
                "schedule": best_row["schedule"],
                "stable_lr_interval": stable_interval(group),
                "max_stable_lr": finite_max([float(r["lr"]) for r in stable]),
                "stable_lr_count": len(stable),
                "lr_grid_count": len(group),
                "divergence_count": sum(1 for r in group if bool(r["diverged"])),
                "limit_cycle_count": sum(1 for r in group if str(r["classification"]) == "limit_cycle_or_oscillation"),
                "slow_drift_count": sum(1 for r in group if str(r["classification"]) == "slow_drift_or_unsettled"),
                "best_lr": best_row["lr"],
                "best_lr_selection_metric": score,
                "best_classification": best_row["classification"],
                "best_final_objective": best_row["final_objective"],
                "best_tail_loss_mean": best_row["tail_loss_mean"],
                "best_tail_range": best_row["tail_range"],
                "best_tail_drift": best_row["tail_drift"],
                "best_oscillation_score": best_row["oscillation_score"],
                "best_update_norm_p95": best_row["update_norm_p95"],
                "best_cumulative_regret": best_row["cumulative_regret"],
                "best_switch_window_regret": best_row["switch_window_regret"],
                "best_final_distance": best_row["final_distance"],
                "state_bytes": best_row["state_bytes"],
                "state_bytes_persistent": best_row["state_bytes_persistent"],
                "state_bytes_transient_upper": best_row["state_bytes_transient_upper"],
                "c82_beta1_zero": best_row["c82_beta1_zero"],
                "c82_cosine_schedule": best_row["c82_cosine_schedule"],
                "c82_periodic_reset": best_row["c82_periodic_reset"],
                "c82_update_clip": best_row["c82_update_clip"],
                "c82_norm_cap": best_row["c82_norm_cap"],
                "c82_epsilon_floor": best_row["c82_epsilon_floor"],
                "c82_weight_decay_boundary": best_row["c82_weight_decay_boundary"],
            }
        )
    return aggregate, best


def add_geometry_to_aggregate(
    aggregate: list[dict[str, object]],
    best: dict[tuple[str, str, float], ReplayResult],
) -> None:
    controls = ["adamw", "adamw_beta1_zero", "rmsprop", "sgdm", "nesterov"]
    for row in aggregate:
        objective = str(row["objective"])
        method = str(row["method_identity"])
        wd = float(row["weight_decay"])
        candidate = best.get((objective, method, wd))
        if candidate is None:
            continue
        for control in controls:
            ref = best.get((objective, control, wd))
            cos_key = f"update_cosine_to_{control}_bestlr"
            scale_key = f"update_scale_to_{control}_bestlr"
            if ref is None:
                row[cos_key] = ""
                row[scale_key] = ""
                continue
            n = min(candidate.updates.shape[0], ref.updates.shape[0])
            if n <= 0:
                row[cos_key] = ""
                row[scale_key] = ""
                continue
            row[cos_key] = cosine(candidate.updates[:n], ref.updates[:n])
            row[scale_key] = best_scale(candidate.updates[:n], ref.updates[:n])


def make_normalized_rows(aggregate: list[dict[str, object]]) -> list[dict[str, object]]:
    by_key = {(str(r["objective"]), float(r["weight_decay"]), str(r["method_identity"])): r for r in aggregate}
    normalized: list[dict[str, object]] = []
    for row in aggregate:
        objective = str(row["objective"])
        wd = float(row["weight_decay"])
        ref = by_key.get((objective, wd, "adamw")) or row
        final_loss = float(row["best_final_objective"])
        ref_loss = float(ref["best_final_objective"])
        early = float(row["best_cumulative_regret"])
        ref_early = float(ref["best_cumulative_regret"])
        loss_gap = final_loss - ref_loss if math.isfinite(final_loss) and math.isfinite(ref_loss) else float("nan")
        early_gap = (early - ref_early) / ref_early if math.isfinite(early) and math.isfinite(ref_early) and ref_early > 0 else float("nan")
        normalized.append(
            {
                "source": "C85",
                "task": objective,
                "optimizer": row["method_identity"],
                "method_identity": row["method_identity"],
                "is_proxy": row["is_proxy"],
                "proxy_target": row["proxy_target"],
                "lr": row["best_lr"],
                "weight_decay": row["weight_decay"],
                "final_loss": final_loss,
                "final_acc": "",
                "early_loss_auc": early,
                "ref_optimizer": "adamw",
                "ref_final_loss": ref_loss,
                "ref_final_acc": "",
                "ref_early_loss_auc": ref_early,
                "loss_gap_vs_ref": loss_gap,
                "early_auc_gap_vs_ref_frac": early_gap,
                "state_bytes_persistent": row["state_bytes_persistent"],
                "state_bytes_transient_upper": row["state_bytes_transient_upper"],
                "state_saving_vs_ref": 1.0 - float(row["state_bytes_persistent"]) / max(float(ref["state_bytes_persistent"]), 1.0),
                "loss_ok": str(loss_gap <= 0.0).lower() if math.isfinite(loss_gap) else "false",
                "acc_ok": "",
                "state_ok": str(float(row["state_bytes_persistent"]) <= float(ref["state_bytes_persistent"])).lower(),
                "gate_pass": str(loss_gap <= 0.0 and early_gap <= 0.03).lower() if math.isfinite(loss_gap) and math.isfinite(early_gap) else "false",
                "dominated_by": "",
            }
        )
    return normalized


def make_gate_rows(aggregate: list[dict[str, object]]) -> tuple[list[dict[str, object]], dict[str, object]]:
    controls = {"adamw", "adamw_beta1_zero", "rmsprop", "sgdm", "nesterov"}
    c82_controls = {
        "adamw_cosine_schedule",
        "adamw_periodic_reset",
        "adamw_update_clip",
        "adamw_norm_cap",
        "adamw_eps_floor",
        "rmsprop_cosine_schedule",
        "rmsprop_periodic_reset",
        "rmsprop_update_clip",
        "rmsprop_norm_cap",
        "rmsprop_eps_floor",
        "sgdm_beta1_zero",
    }
    by_obj_wd: dict[tuple[str, float], list[dict[str, object]]] = {}
    for row in aggregate:
        by_obj_wd.setdefault((str(row["objective"]), float(row["weight_decay"])), []).append(row)

    gate_rows: list[dict[str, object]] = []
    continue_candidates = 0
    explained_by_controls = 0
    proxy_too_close = 0
    nonstationary_worse = 0
    best_proxy_summary: dict[str, object] = {}
    for (objective, wd), rows in sorted(by_obj_wd.items()):
        control_rows = [r for r in rows if str(r["method_identity"]) in controls]
        c82_rows = [r for r in rows if str(r["method_identity"]) in c82_controls]
        proxy_rows = [r for r in rows if str(r["proxy_target"]) == "INNAprop"]
        best_control_lr = finite_max([float(r["max_stable_lr"]) for r in control_rows])
        best_c82_lr = finite_max([float(r["max_stable_lr"]) for r in c82_rows])
        best_control_loss = finite_min([float(r["best_final_objective"]) for r in control_rows])
        best_c82_loss = finite_min([float(r["best_final_objective"]) for r in c82_rows])
        best_control_regret = finite_min([float(r["best_cumulative_regret"]) for r in control_rows])
        best_c82_regret = finite_min([float(r["best_cumulative_regret"]) for r in c82_rows])
        best_proxy = min(proxy_rows, key=lambda r: (float(r["best_cumulative_regret"]), float(r["best_final_objective"]))) if proxy_rows else None
        if best_proxy is None:
            continue
        proxy_lr = float(best_proxy["max_stable_lr"])
        proxy_loss = float(best_proxy["best_final_objective"])
        proxy_regret = float(best_proxy["best_cumulative_regret"])
        proxy_switch = best_proxy["best_switch_window_regret"]
        rms_cos = float(best_proxy.get("update_cosine_to_rmsprop_bestlr", float("nan")))
        adam_b0_cos = float(best_proxy.get("update_cosine_to_adamw_beta1_zero_bestlr", float("nan")))
        mom_cos = max(
            [
                float(best_proxy.get("update_cosine_to_sgdm_bestlr", float("nan"))),
                float(best_proxy.get("update_cosine_to_nesterov_bestlr", float("nan"))),
            ]
        )
        stability_gain = (
            math.isfinite(proxy_lr)
            and math.isfinite(best_control_lr)
            and proxy_lr > 1.5 * max(best_control_lr, EPS)
        )
        quality_not_worse = (
            math.isfinite(proxy_loss)
            and math.isfinite(best_control_loss)
            and proxy_loss <= 1.05 * max(best_control_loss, EPS)
        )
        c82_explains = (
            math.isfinite(best_c82_lr)
            and proxy_lr <= 1.05 * max(best_c82_lr, EPS)
            and math.isfinite(best_c82_regret)
            and proxy_regret >= 0.98 * best_c82_regret
        )
        too_close = max(v for v in [rms_cos, adam_b0_cos, mom_cos] if math.isfinite(v)) >= 0.98 if any(math.isfinite(v) for v in [rms_cos, adam_b0_cos, mom_cos]) else False
        worse_nonstationary = objective == "nonstationary_scalar" and math.isfinite(proxy_regret) and math.isfinite(best_control_regret) and proxy_regret > 1.10 * best_control_regret
        recommendation = "continue_candidate" if stability_gain and quality_not_worse and not c82_explains and not too_close and not worse_nonstationary else "stop"
        if recommendation == "continue_candidate":
            continue_candidates += 1
        if c82_explains:
            explained_by_controls += 1
        if too_close:
            proxy_too_close += 1
        if worse_nonstationary:
            nonstationary_worse += 1
        gate_row = {
            "objective": objective,
            "weight_decay": wd,
            "best_proxy_method": best_proxy["method_identity"],
            "is_proxy": True,
            "proxy_target": "INNAprop",
            "proxy_faithfulness": best_proxy["proxy_faithfulness"],
            "proxy_max_stable_lr": proxy_lr,
            "best_control_max_stable_lr": best_control_lr,
            "best_c82_control_max_stable_lr": best_c82_lr,
            "proxy_best_final_objective": proxy_loss,
            "best_control_final_objective": best_control_loss,
            "best_c82_control_final_objective": best_c82_loss,
            "proxy_cumulative_regret": proxy_regret,
            "best_control_cumulative_regret": best_control_regret,
            "proxy_switch_window_regret": proxy_switch,
            "cosine_to_rmsprop": rms_cos,
            "cosine_to_adamw_beta1_zero": adam_b0_cos,
            "cosine_to_momentum_or_nesterov": mom_cos,
            "stability_gain_over_controls": stability_gain,
            "quality_not_worse_than_controls": quality_not_worse,
            "explained_by_c82_controls": c82_explains,
            "proxy_too_close_to_control_geometry": too_close,
            "worse_than_controls_on_nonstationary": worse_nonstationary,
            "recommendation": recommendation,
        }
        gate_rows.append(gate_row)
        if not best_proxy_summary or proxy_regret < float(best_proxy_summary.get("proxy_cumulative_regret", float("inf"))):
            best_proxy_summary = gate_row

    decision = "continue_prepare_team_lead_compute_proposal" if continue_candidates > 0 else "stop_no_training"
    summary = {
        "decision": decision,
        "continue_candidate_count": continue_candidates,
        "explained_by_controls_count": explained_by_controls,
        "proxy_too_close_count": proxy_too_close,
        "nonstationary_worse_count": nonstationary_worse,
        "best_proxy_summary": best_proxy_summary,
        "rule": (
            "Continue only if an INNAprop proxy has a stability/conditioning region not explained by "
            "RMSprop, AdamW beta1=0, momentum/Nesterov, or C82 schedule/reset/clipping/epsilon controls."
        ),
    }
    return gate_rows, summary


def make_trajectory_sidecar(
    best: dict[tuple[str, str, float], ReplayResult],
    aggregate: list[dict[str, object]],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    selected_methods = {
        "adamw",
        "adamw_beta1_zero",
        "rmsprop",
        "sgdm",
        "nesterov",
        "innaprop_proxy_a0p1_b0p9",
        "innaprop_proxy_a1_b1_adamw_b1zero_degeneracy",
        "innaprop_proxy_a2_b2",
        "innaprop_proxy_a0p5_b1",
    }
    agg_map = {(str(r["objective"]), str(r["method_identity"]), float(r["weight_decay"])): r for r in aggregate}
    for key, result in sorted(best.items()):
        objective, method, wd = key
        if method not in selected_methods:
            continue
        agg = agg_map[key]
        n = result.xs.shape[0]
        if n == 0:
            continue
        idxs = sorted({0, max(0, n // 3), max(0, 2 * n // 3), n - 1})
        for idx in idxs:
            rows.append(
                {
                    "objective": objective,
                    "method_identity": method,
                    "weight_decay": wd,
                    "best_lr": agg["best_lr"],
                    "step": idx + 1,
                    "loss": float(result.losses[idx]),
                    "x0": float(result.xs[idx, 0]),
                    "x1": float(result.xs[idx, 1]) if result.xs.shape[1] > 1 else "",
                    "update_norm": float(result.update_norms[idx]),
                }
            )
    return rows


def digits_geometry_rows(methods: list[MethodSpec]) -> tuple[list[dict[str, object]], str]:
    try:
        from sklearn.datasets import load_digits
    except Exception as exc:  # pragma: no cover - optional dependency
        return [], f"skipped: sklearn unavailable: {type(exc).__name__}: {exc}"

    data = load_digits()
    x = np.asarray(data.data, dtype=np.float64) / 16.0
    y = np.asarray(data.target, dtype=np.int64)
    classes = 10
    dim = x.shape[1] * classes + classes
    rng = np.random.default_rng(8501)
    theta = rng.normal(0.0, 0.01, size=dim)
    batches = [np.arange(i, min(i + 128, len(x))) for i in range(0, min(len(x), 512), 128)]
    gradients: list[np.ndarray] = []
    for batch in batches:
        xb = x[batch]
        yb = y[batch]
        w = theta[: x.shape[1] * classes].reshape(x.shape[1], classes)
        b = theta[x.shape[1] * classes :]
        logits = xb @ w + b
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(yb)), yb] -= 1.0
        probs /= len(yb)
        gw = xb.T @ probs
        gb = probs.sum(axis=0)
        gradients.append(np.concatenate([gw.reshape(-1), gb]))

    selected = [
        m
        for m in methods
        if m.weight_decay == 0.0
        and m.method_identity
        in {
            "adamw",
            "adamw_beta1_zero",
            "rmsprop",
            "sgdm",
            "nesterov",
            "innaprop_proxy_a0p1_b0p9",
            "innaprop_proxy_a1_b1_adamw_b1zero_degeneracy",
            "innaprop_proxy_a2_b2",
            "innaprop_proxy_a0p5_b1",
        }
    ]
    updates: dict[str, np.ndarray] = {}
    for method in selected:
        state = init_state(method, theta)
        proposed: list[np.ndarray] = []
        for step, g in enumerate(gradients):
            x_next, delta, reason = propose_next(theta, g, method, state, 1.0e-3, 1.0e-3, step, len(gradients))
            del x_next
            if reason:
                delta = np.full_like(theta, np.nan)
            proposed.append(delta)
        updates[method.method_identity] = np.stack(proposed, axis=0)

    refs = ["adamw", "adamw_beta1_zero", "rmsprop", "sgdm", "nesterov"]
    rows: list[dict[str, object]] = []
    for method in selected:
        upd = updates[method.method_identity]
        row: dict[str, object] = {
            "task": "sklearn_digits_fixed_gradient_no_update",
            "method_identity": method.method_identity,
            "is_proxy": method.is_proxy,
            "proxy_target": method.proxy_target,
            "proxy_faithfulness": method.proxy_faithfulness,
            "gradient_batches": len(gradients),
            "parameter_dim": dim,
            "lr": 1.0e-3,
            "state_bytes": method.state_bytes(dim),
            "update_norm_mean": finite_mean(np.linalg.norm(upd, axis=1)),
            "nonfinite_count": int(np.sum(~np.isfinite(upd))),
        }
        for ref in refs:
            ref_upd = updates.get(ref)
            row[f"cosine_to_{ref}"] = cosine(upd, ref_upd) if ref_upd is not None else ""
            row[f"scale_to_{ref}"] = best_scale(upd, ref_upd) if ref_upd is not None else ""
        rows.append(row)
    return rows, "completed"


def run_command(cmd: list[str], cwd: Path) -> dict[str, object]:
    started = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(cwd), text=True, capture_output=True, check=False)
    return {
        "command": shlex.join(cmd),
        "returncode": proc.returncode,
        "stdout_tail": proc.stdout[-2000:],
        "stderr_tail": proc.stderr[-2000:],
        "wall_sec": time.perf_counter() - started,
    }


def write_report(
    cfg: Config,
    artifacts: dict[str, str],
    summary: dict[str, object],
    gate_rows: list[dict[str, object]],
    aggregate: list[dict[str, object]],
    digits_status: str,
    methodology_gate: dict[str, object],
    wall_sec: float,
) -> None:
    best_gate = summary["gate"].get("best_proxy_summary", {}) if isinstance(summary.get("gate"), dict) else {}
    top_proxy = [r for r in aggregate if str(r.get("proxy_target")) == "INNAprop"]
    top_proxy = sorted(top_proxy, key=lambda r: (float(r["best_cumulative_regret"]), float(r["best_final_objective"])))[:6]
    lines = [
        "# C85 INNAprop Diagnostic",
        "",
        "## Status",
        "",
        f"Decision: **{summary['gate_decision']}**.",
        "",
        "This is a fast-lane Stage 2 diagnostic only. It is source-bounded local proxy evidence, not a training run and not an INNAprop superiority claim.",
        "",
        "## Cycle",
        "",
        "- Cycle ID: C85 INNAprop diagnostic",
        "- Manager: Planck",
        f"- Workspace: `{OWNED}`",
        f"- Run ID: `{cfg.run_id}`",
        "- Run/artifact prefix: `C85_innaprop_diagnostic`",
        "- Stage: fast-lane stage 2 diagnostic",
        "",
        "## Source",
        "",
        f"- Source: `{SOURCE['title']}`",
        f"- OpenReview: {SOURCE['url']}",
        f"- PDF: {SOURCE['pdf']}",
        f"- Venue/status/date: {SOURCE['venue_status_date']}",
        f"- Source trigger: {SOURCE['source_trigger']}",
        "",
        "Equation used for the INNAprop-like rows: Algorithm 1 recurrence with RMSprop EMA `v`, phase variable `psi`, decoupled weight decay, bias-corrected RMSprop denominator, and the well-posedness condition `lr < beta`. Rows remain `is_proxy=true` because the recurrence is applied to synthetic deterministic objectives and fixed-gradient geometry, not the source training setup.",
        "",
        "## Commands",
        "",
        "```bash",
        cfg.py_compile_command,
        cfg.command,
    ]
    if methodology_gate.get("command"):
        lines.append(str(methodology_gate["command"]))
    lines += [
        "```",
        "",
        f"- `py_compile`: `{cfg.py_compile_status}`",
        f"- Diagnostic wall time: `{wall_sec:.3f}` seconds",
        f"- Methodology gate status: `{methodology_gate.get('status', 'not_run')}`",
        f"- Digits no-update geometry: `{digits_status}`",
        "",
        "## Artifacts",
        "",
    ]
    for name, path in artifacts.items():
        lines.append(f"- `{name}`: `{path}`")
    lines += [
        "",
        "## Gate Verdict",
        "",
        f"- Recommendation: `{summary['gate_decision']}`",
        f"- Continue candidates: `{summary['gate'].get('continue_candidate_count')}`",
        f"- Explained by C82 controls: `{summary['gate'].get('explained_by_controls_count')}`",
        f"- Too close to control update geometry: `{summary['gate'].get('proxy_too_close_count')}`",
        f"- Worse on nonstationary replay: `{summary['gate'].get('nonstationary_worse_count')}`",
    ]
    if best_gate:
        lines += [
            f"- Best proxy row: `{best_gate.get('objective')}` / `{best_gate.get('best_proxy_method')}` / wd `{best_gate.get('weight_decay')}`",
            f"- Proxy max stable LR vs best control: `{best_gate.get('proxy_max_stable_lr')}` vs `{best_gate.get('best_control_max_stable_lr')}`",
            f"- Cosines to RMSprop / AdamW beta1=0 / momentum-or-Nesterov: `{best_gate.get('cosine_to_rmsprop')}`, `{best_gate.get('cosine_to_adamw_beta1_zero')}`, `{best_gate.get('cosine_to_momentum_or_nesterov')}`",
        ]
    lines += [
        "",
        "Gate interpretation: stop unless a proxy row shows a stability/conditioning region not explained by RMSprop, AdamW, momentum/Nesterov, or C82 schedule/reset/clipping/epsilon-floor controls.",
        "",
        "## Proxy Identity",
        "",
        "- `method_identity`: INNAprop-like rows use `innaprop_proxy_*` identities.",
        "- `is_proxy`: `true` for all INNAprop-like rows.",
        "- `proxy_target`: `INNAprop`.",
        "- `proxy_faithfulness`: `medium`, source Algorithm 1 recurrence on synthetic objectives; low for external performance claims.",
        "",
        "## Stability And Geometry",
        "",
        "| objective | method | wd | max stable LR | best final objective | regret | state bytes | cos RMSprop | cos AdamW b1=0 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in top_proxy:
        lines.append(
            "| {objective} | {method_identity} | {weight_decay} | {max_stable_lr} | {best_final_objective:.6g} | {best_cumulative_regret:.6g} | {state_bytes} | {cos_rms} | {cos_b0} |".format(
                objective=row["objective"],
                method_identity=row["method_identity"],
                weight_decay=row["weight_decay"],
                max_stable_lr=row["max_stable_lr"],
                best_final_objective=float(row["best_final_objective"]),
                best_cumulative_regret=float(row["best_cumulative_regret"]),
                state_bytes=row["state_bytes"],
                cos_rms=row.get("update_cosine_to_rmsprop_bestlr", ""),
                cos_b0=row.get("update_cosine_to_adamw_beta1_zero_bestlr", ""),
            )
        )
    lines += [
        "",
        "C82 fields are emitted in `dynamics_rows.csv` and `aggregate.csv`: `classification`, `tail_range`, `tail_drift`, `oscillation_score`, `update_norm_p95`, LR/beta/WD/epsilon tags, schedule/reset/clipping flags, and state-byte fields.",
        "",
        "## Methodology Gate",
        "",
        f"- Status: `{methodology_gate.get('status', 'not_run')}`",
        f"- Output dir: `{methodology_gate.get('out_dir', '')}`",
        f"- Return code: `{methodology_gate.get('returncode', '')}`",
        "",
        "## Limitations",
        "",
        "- CPU deterministic scalar/2D/fixed-gradient proxy only; no training and no convergence claim.",
        "- The INNAprop recurrence is source-bounded, but implementation details from the public codebase were not treated as authoritative for this diagnostic.",
        "- Synthetic losses can expose stability and geometry degeneracy, not real LLM/CV performance.",
        "- Single deterministic replay has no seed variance estimate except the optional fixed-gradient sidecar.",
        "- The methodology gate is a historical optimizer-probe audit; for C85 it is used as a schema/risk check, not as a promotion rule.",
        "",
        "## Recommendation",
        "",
    ]
    if summary["gate_decision"] == "stop_no_training":
        lines.append("Stop. Do not promote a larger/training run from this proxy unless Planck asks for a different, source-faithful implementation or a new hypothesis; the observed proxy behavior is either control-explained, geometry-close to RMSprop/AdamW beta1=0/momentum controls, or worse on nonstationary replay.")
    else:
        lines.append("Continue only via team-lead admission. Prepare a small training run proposal before using the GPU; do not launch it from this stage-2 diagnostic.")
    lines += [
        "",
        "## Changed Files",
        "",
        f"- `{OWNED / 'innaprop_diagnostic.py'}`",
        f"- `{cfg.status_path}`",
        f"- `{cfg.report_path}`",
    ]
    for path in artifacts.values():
        lines.append(f"- `{path}`")
    cfg.report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_status(cfg: Config, summary: dict[str, object], artifacts: dict[str, str], methodology_gate: dict[str, object]) -> None:
    lines = [
        "# C85 INNAprop Diagnostic Status",
        "",
        "- Cycle ID: C85 INNAprop diagnostic",
        "- Manager: Planck",
        f"- Workspace: `{OWNED}`",
        f"- Report: `{cfg.report_path}`",
        "- Run/artifact prefix: `C85_innaprop_diagnostic`",
        "- Current stage: fast-lane stage 2 diagnostic complete",
        "- Budget: cheap diagnostic only; CPU preferred",
        "",
        "## Source Bound",
        "",
        f"- Source: `{SOURCE['title']}`",
        f"- URL: `{SOURCE['url']}`",
        f"- Venue/status/date: {SOURCE['venue_status_date']}",
        f"- Source trigger: {SOURCE['source_trigger']}",
        "",
        "## Research Question",
        "",
        "Before training, does an INNAprop-like state/update have a distinct stability or update-geometry signal beyond AdamW/RMSprop/momentum controls under C82 stability filters?",
        "",
        "## Diagnostic Completed",
        "",
        f"- Run ID: `{cfg.run_id}`",
        f"- Decision: `{summary['gate_decision']}`",
        f"- Methodology gate: `{methodology_gate.get('status', 'not_run')}`",
        f"- py_compile: `{cfg.py_compile_status}`",
        "",
        "## Key Artifacts",
        "",
    ]
    for name, path in artifacts.items():
        lines.append(f"- `{name}`: `{path}`")
    lines += [
        "",
        "## Current Decision",
        "",
    ]
    if summary["gate_decision"] == "stop_no_training":
        lines.append("Stop. The C85 proxy does not pass the fast-lane gate for a larger run.")
    else:
        lines.append("Continue only with a team-lead accepted compute proposal; no training has been launched.")
    cfg.status_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(cfg: Config) -> dict[str, object]:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    objectives = make_objectives(cfg.steps_scale)
    lrs = list(cfg.lr_values)
    rows: list[dict[str, object]] = []
    results: dict[tuple[str, str, float, float], ReplayResult] = {}
    all_methods: list[MethodSpec] = []
    for wd in (0.0, 0.01):
        methods = make_methods(wd)
        all_methods.extend(methods)
        for objective in objectives:
            for method in methods:
                for lr in lrs:
                    result = run_replay(objective, method, lr, cfg)
                    rows.append(result.row)
                    results[(objective.name, method.method_identity, wd, float(lr))] = result

    aggregate, best = aggregate_results(rows, results)
    add_geometry_to_aggregate(aggregate, best)
    normalized = make_normalized_rows(aggregate)
    gate_rows, gate_summary = make_gate_rows(aggregate)
    trajectory_rows = make_trajectory_sidecar(best, aggregate)
    digits_rows, digits_status = digits_geometry_rows(all_methods) if cfg.run_digits_geometry else ([], "skipped_by_arg")

    artifacts = {
        "dynamics_rows": str(cfg.output_dir / "dynamics_rows.csv"),
        "per_config": str(cfg.output_dir / "per_config.csv"),
        "aggregate": str(cfg.output_dir / "aggregate.csv"),
        "gate": str(cfg.output_dir / "gate.csv"),
        "normalized_methodology": str(cfg.output_dir / "normalized_methodology.csv"),
        "trajectory_sidecar": str(cfg.output_dir / "trajectory_sidecar.csv"),
        "digits_geometry": str(cfg.output_dir / "digits_geometry_rows.csv"),
        "summary": str(cfg.output_dir / "summary.json"),
        "methodology_gate": str(cfg.output_dir / "methodology_gate"),
        "report": str(cfg.report_path),
        "status": str(cfg.status_path),
    }
    write_csv(Path(artifacts["dynamics_rows"]), rows)
    write_csv(Path(artifacts["per_config"]), rows)
    write_csv(Path(artifacts["aggregate"]), aggregate)
    write_csv(Path(artifacts["gate"]), gate_rows)
    write_csv(Path(artifacts["normalized_methodology"]), normalized)
    write_csv(Path(artifacts["trajectory_sidecar"]), trajectory_rows)
    write_csv(Path(artifacts["digits_geometry"]), digits_rows)

    methodology_gate: dict[str, object] = {"status": "not_run", "out_dir": artifacts["methodology_gate"]}
    if cfg.run_methodology_gate:
        cmd = [
            "uv",
            "run",
            "python",
            "/workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py",
            "--normalized-csv",
            artifacts["normalized_methodology"],
            "--source",
            "C85",
            "--out-dir",
            artifacts["methodology_gate"],
        ]
        result = run_command(cmd, ROOT)
        methodology_gate = {
            "status": "pass" if int(result["returncode"]) == 0 else "fail",
            "out_dir": artifacts["methodology_gate"],
            **result,
        }

    wall_sec = time.perf_counter() - started
    summary = {
        "source": SOURCE,
        "run_id": cfg.run_id,
        "artifact_dir": str(cfg.output_dir),
        "created_at": utc_now(),
        "gate_decision": gate_summary["decision"],
        "gate": gate_summary,
        "artifacts": artifacts,
        "commands": {
            "py_compile": cfg.py_compile_command,
            "diagnostic": cfg.command,
            "methodology_gate": methodology_gate.get("command", ""),
        },
        "py_compile": {"status": cfg.py_compile_status, "command": cfg.py_compile_command},
        "methodology_gate": methodology_gate,
        "digits_geometry_status": digits_status,
        "row_counts": {
            "dynamics_rows": len(rows),
            "aggregate_rows": len(aggregate),
            "gate_rows": len(gate_rows),
            "normalized_methodology_rows": len(normalized),
            "trajectory_sidecar_rows": len(trajectory_rows),
            "digits_geometry_rows": len(digits_rows),
        },
        "wall_sec": wall_sec,
        "limitations": [
            "CPU deterministic proxy only; no training.",
            "INNAprop-like rows are source-bounded but synthetic-objective proxies.",
            "Gate cannot support external INNAprop superiority claims.",
        ],
    }
    write_json(Path(artifacts["summary"]), summary)
    write_report(cfg, artifacts, summary, gate_rows, aggregate, digits_status, methodology_gate, wall_sec)
    write_status(cfg, summary, artifacts, methodology_gate)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=default_run_id())
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--report-path", type=Path, default=REPORT)
    parser.add_argument("--status-path", type=Path, default=OWNED / "C85_status.md")
    parser.add_argument("--steps-scale", type=float, default=1.0)
    parser.add_argument(
        "--lr-values",
        default="0.0001,0.0003,0.001,0.003,0.01,0.03,0.1,0.3,0.8,1.2",
        help="Comma-separated base LR grid.",
    )
    parser.add_argument("--divergence-loss", type=float, default=1.0e10)
    parser.add_argument("--divergence-norm", type=float, default=1.0e6)
    parser.add_argument("--digits-geometry", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--run-methodology-gate", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--py-compile-status", default="not_provided")
    parser.add_argument("--py-compile-command", default="")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_dir = args.output_dir or (OWNED / "artifacts" / args.run_id)
    lrs = tuple(float(x.strip()) for x in str(args.lr_values).split(",") if x.strip())
    command = "uv run --with numpy --with scikit-learn python " + shlex.join([str(Path(__file__)), *sys.argv[1:]])
    cfg = Config(
        run_id=args.run_id,
        output_dir=output_dir,
        report_path=args.report_path,
        status_path=args.status_path,
        steps_scale=float(args.steps_scale),
        lr_values=lrs,
        divergence_loss=float(args.divergence_loss),
        divergence_norm=float(args.divergence_norm),
        run_digits_geometry=bool(args.digits_geometry),
        run_methodology_gate=bool(args.run_methodology_gate),
        command=command,
        py_compile_status=str(args.py_compile_status),
        py_compile_command=str(args.py_compile_command),
    )
    summary = run(cfg)
    print(json.dumps(json_safe({"run_id": summary["run_id"], "gate_decision": summary["gate_decision"], "artifacts": summary["artifacts"]}), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
