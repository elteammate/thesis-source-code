#!/usr/bin/env python3
"""C75 Homogeneous Momentum dynamics no-training replay probe.

This script intentionally implements a local HomM-style proxy, not source-faithful
Homogeneous Momentum. It runs deterministic math replays only: scalar quadratic,
ill-conditioned quadratic, and a nonstationary scalar objective.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import resource
import shlex
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np


ROOT = Path("/workspace")
OWNED = ROOT / "research/cycle-homm-dynamics-probe"
REPORT = ROOT / "reports/C75_homm_dynamics_probe.md"
RUN_PREFIX = "C75_homm_dynamics_probe"
SCHEMA = "ml-pytorch-experiment-v1"
EPS = 1.0e-12


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def default_run_id() -> str:
    return f"{RUN_PREFIX}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"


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
        v = float(value)
        return v if math.isfinite(v) else None
    return value


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(payload), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


class JsonlLogger:
    def __init__(self, path: Path, run_id: str) -> None:
        self.path = path
        self.run_id = run_id
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("", encoding="utf-8")

    def write(self, event: str, phase: str, step: int, status: str, **payload: object) -> None:
        row = {
            "schema": SCHEMA,
            "run_id": self.run_id,
            "timestamp": utc_now(),
            "event": event,
            "phase": phase,
            "step": int(step),
            "epoch": payload.pop("epoch", None),
            "status": status,
        }
        row.update(payload)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(json_safe(row), sort_keys=True, allow_nan=False) + "\n")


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
                return np.array([4.0], dtype=np.float64)
            return np.array([-2.0], dtype=np.float64)
        return np.zeros(self.dim, dtype=np.float64)

    def curvature(self, step: int) -> np.ndarray:
        if self.kind == "nonstationary_scalar":
            if step < self.steps // 3:
                return np.array([1.0], dtype=np.float64)
            if step < 2 * self.steps // 3:
                return np.array([12.0], dtype=np.float64)
            return np.array([0.25], dtype=np.float64)
        return np.array(self.diag, dtype=np.float64)

    def value(self, x: np.ndarray, step: int) -> float:
        z = x - self.center(step)
        return float(0.5 * np.sum(self.curvature(step) * z * z))

    def grad(self, x: np.ndarray, step: int) -> np.ndarray:
        return self.curvature(step) * (x - self.center(step))


@dataclass(frozen=True)
class MethodSpec:
    method_identity: str
    family: str
    beta: float = 0.9
    beta2: float = 0.999
    homogeneity_exponent: float | None = None
    homogeneous_scaling: bool = False
    semi_implicit: bool = False
    is_proxy: bool = False
    proxy_target: str = ""

    def state_bytes(self, dim: int) -> int:
        if self.family in {"sgdm", "nesterov", "normalized_momentum", "homm"}:
            return int(dim * 8)
        if self.family == "adamw":
            return int(dim * 8 * 2)
        return 0


@dataclass
class ReplayResult:
    row: dict[str, object]
    objectives: np.ndarray
    regrets: np.ndarray
    distances: np.ndarray
    updates: np.ndarray
    xs: np.ndarray


@dataclass(frozen=True)
class Config:
    run_id: str
    output_dir: Path
    report_path: Path
    lr_min: float
    lr_max: float
    lr_points: int
    beta: float
    homogeneity_exponent: float
    divergence_objective: float
    divergence_norm: float


def finite_mean(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.mean(vals)) if vals else float("nan")


def finite_min(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.min(vals)) if vals else float("nan")


def finite_max(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.max(vals)) if vals else float("nan")


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    aa = np.asarray(a, dtype=np.float64).reshape(-1)
    bb = np.asarray(b, dtype=np.float64).reshape(-1)
    n = float(np.linalg.norm(aa) * np.linalg.norm(bb))
    if n <= EPS:
        return float("nan")
    return float(np.dot(aa, bb) / n)


def best_scale_to_reference(a: np.ndarray, ref: np.ndarray) -> float:
    aa = np.asarray(a, dtype=np.float64).reshape(-1)
    rr = np.asarray(ref, dtype=np.float64).reshape(-1)
    denom = float(np.dot(rr, rr))
    if denom <= EPS:
        return float("nan")
    return float(np.dot(aa, rr) / denom)


def homogeneous_transform(g: np.ndarray, exponent: float) -> np.ndarray:
    norm = float(np.linalg.norm(g))
    return g / ((norm + EPS) ** exponent)


def make_objectives() -> list[ObjectiveSpec]:
    diag = np.geomspace(1.0, 1000.0, 16)
    x0 = np.array([((-1.0) ** i) * 3.0 / math.sqrt(i + 1.0) for i in range(16)], dtype=np.float64)
    return [
        ObjectiveSpec(
            name="scalar_quadratic",
            kind="scalar_quadratic",
            dim=1,
            diag=(1.0,),
            x0=(5.0,),
            steps=220,
            condition_number=1.0,
        ),
        ObjectiveSpec(
            name="ill_conditioned_quadratic",
            kind="ill_conditioned_quadratic",
            dim=16,
            diag=tuple(float(v) for v in diag),
            x0=tuple(float(v) for v in x0),
            steps=420,
            condition_number=1000.0,
        ),
        ObjectiveSpec(
            name="nonstationary_scalar",
            kind="nonstationary_scalar",
            dim=1,
            diag=(1.0,),
            x0=(3.0,),
            steps=270,
            condition_number=48.0,
            nonstationary=True,
        ),
    ]


def make_methods(beta: float, alpha: float) -> list[MethodSpec]:
    return [
        MethodSpec("sgdm", "sgdm", beta=beta),
        MethodSpec("nesterov", "nesterov", beta=beta),
        MethodSpec(
            "normalized_momentum",
            "normalized_momentum",
            beta=beta,
            homogeneity_exponent=1.0,
            homogeneous_scaling=True,
        ),
        MethodSpec(
            "homm_proxy_alpha1_semiimplicit",
            "homm",
            beta=beta,
            homogeneity_exponent=alpha,
            homogeneous_scaling=True,
            semi_implicit=True,
            is_proxy=True,
            proxy_target="HomM",
        ),
        MethodSpec(
            "homm_ablation_homogeneous_scaling_disabled",
            "homm",
            beta=beta,
            homogeneity_exponent=0.0,
            homogeneous_scaling=False,
            semi_implicit=True,
            is_proxy=True,
            proxy_target="HomM",
        ),
        MethodSpec(
            "homm_ablation_semiimplicit_disabled",
            "homm",
            beta=beta,
            homogeneity_exponent=alpha,
            homogeneous_scaling=True,
            semi_implicit=False,
            is_proxy=True,
            proxy_target="HomM",
        ),
        MethodSpec("normalized_gradient", "normalized_gradient", homogeneity_exponent=1.0, homogeneous_scaling=True),
        MethodSpec("adamw_simple", "adamw", beta=beta),
    ]


def make_lr_grid(cfg: Config) -> np.ndarray:
    base = np.geomspace(cfg.lr_min, cfg.lr_max, cfg.lr_points)
    extras = np.array(
        [
            1.0e-5,
            3.0e-5,
            1.0e-4,
            3.0e-4,
            1.0e-3,
            2.0e-3,
            3.0e-3,
            1.0e-2,
            3.0e-2,
            1.0e-1,
            3.0e-1,
            1.0,
            3.0,
            10.0,
            30.0,
        ],
        dtype=np.float64,
    )
    grid = np.unique(np.concatenate([base, extras]))
    grid = grid[(grid >= cfg.lr_min) & (grid <= cfg.lr_max)]
    return np.sort(grid)


def run_replay(method: MethodSpec, objective: ObjectiveSpec, lr: float, cfg: Config) -> ReplayResult:
    x = np.array(objective.x0, dtype=np.float64)
    momentum = np.zeros_like(x)
    adam_m = np.zeros_like(x)
    adam_v = np.zeros_like(x)
    obj_values: list[float] = []
    regrets: list[float] = []
    distances: list[float] = []
    updates: list[np.ndarray] = []
    xs: list[np.ndarray] = []
    diverged = False
    divergence_step = -1
    divergence_reason = ""
    switch_regret = 0.0
    switch_window = max(3, objective.steps // 15)

    for step in range(objective.steps):
        center = objective.center(step)
        f_before = objective.value(x, step)
        if not math.isfinite(f_before) or f_before > cfg.divergence_objective or np.linalg.norm(x) > cfg.divergence_norm:
            diverged = True
            divergence_step = step
            divergence_reason = "pre_update_nonfinite_or_unbounded"
            break

        if method.family == "sgdm":
            g = objective.grad(x, step)
            momentum = method.beta * momentum + g
            update = momentum
        elif method.family == "nesterov":
            g = objective.grad(x, step)
            momentum = method.beta * momentum + g
            update = g + method.beta * momentum
        elif method.family == "normalized_momentum":
            g = objective.grad(x, step)
            momentum = method.beta * momentum + homogeneous_transform(g, 1.0)
            update = momentum
        elif method.family == "normalized_gradient":
            g = objective.grad(x, step)
            update = homogeneous_transform(g, 1.0)
        elif method.family == "homm":
            lookahead = x - lr * method.beta * momentum if method.semi_implicit else x
            g = objective.grad(lookahead, step)
            exponent = float(method.homogeneity_exponent or 0.0)
            h = homogeneous_transform(g, exponent) if method.homogeneous_scaling else g
            momentum = method.beta * momentum + h
            update = momentum
        elif method.family == "adamw":
            g = objective.grad(x, step)
            adam_m = method.beta * adam_m + (1.0 - method.beta) * g
            adam_v = method.beta2 * adam_v + (1.0 - method.beta2) * (g * g)
            m_hat = adam_m / max(1.0 - method.beta ** (step + 1), EPS)
            v_hat = adam_v / max(1.0 - method.beta2 ** (step + 1), EPS)
            update = m_hat / (np.sqrt(v_hat) + 1.0e-8)
        else:
            raise ValueError(f"unknown method family: {method.family}")

        delta = -lr * update
        x = x + delta
        f_after = objective.value(x, step)
        regret = max(0.0, f_after)
        obj_values.append(f_after)
        regrets.append(regret)
        distances.append(float(np.linalg.norm(x - center)))
        updates.append(delta.copy())
        xs.append(x.copy())

        if objective.nonstationary:
            boundary1 = objective.steps // 3
            boundary2 = 2 * objective.steps // 3
            if boundary1 <= step < boundary1 + switch_window or boundary2 <= step < boundary2 + switch_window:
                switch_regret += regret

        if (
            not np.all(np.isfinite(x))
            or not math.isfinite(f_after)
            or f_after > cfg.divergence_objective
            or np.linalg.norm(x) > cfg.divergence_norm
        ):
            diverged = True
            divergence_step = step + 1
            divergence_reason = "post_update_nonfinite_or_unbounded"
            break

    obj_arr = np.array(obj_values, dtype=np.float64)
    reg_arr = np.array(regrets, dtype=np.float64)
    dist_arr = np.array(distances, dtype=np.float64)
    upd_arr = np.stack(updates, axis=0) if updates else np.zeros((0, objective.dim), dtype=np.float64)
    xs_arr = np.stack(xs, axis=0) if xs else np.zeros((0, objective.dim), dtype=np.float64)
    initial_objective = objective.value(np.array(objective.x0, dtype=np.float64), 0)

    row = {
        "objective": objective.name,
        "objective_kind": objective.kind,
        "condition_number": objective.condition_number,
        "dimension": objective.dim,
        "method_identity": method.method_identity,
        "family": method.family,
        "is_proxy": method.is_proxy,
        "proxy_target": method.proxy_target,
        "homogeneity_exponent": method.homogeneity_exponent if method.homogeneity_exponent is not None else "",
        "homogeneous_scaling": method.homogeneous_scaling,
        "semi_implicit": method.semi_implicit,
        "lr": float(lr),
        "beta": method.beta,
        "steps_requested": objective.steps,
        "steps_completed": int(len(obj_arr)),
        "diverged": diverged,
        "divergence_step": divergence_step,
        "divergence_reason": divergence_reason,
        "initial_objective": initial_objective,
        "final_objective": float(obj_arr[-1]) if len(obj_arr) else float("inf"),
        "min_objective": finite_min(obj_arr),
        "max_objective": finite_max(obj_arr),
        "cumulative_regret": float(np.sum(reg_arr)) if len(reg_arr) else float("inf"),
        "mean_regret": finite_mean(reg_arr),
        "final_distance_to_current_optimum": float(dist_arr[-1]) if len(dist_arr) else float("inf"),
        "mean_distance_to_current_optimum": finite_mean(dist_arr),
        "path_length": float(np.sum(np.linalg.norm(upd_arr, axis=1))) if len(upd_arr) else 0.0,
        "mean_update_norm": finite_mean(np.linalg.norm(upd_arr, axis=1)) if len(upd_arr) else float("nan"),
        "switch_window_regret": switch_regret if objective.nonstationary else "",
        "state_bytes": method.state_bytes(objective.dim),
    }
    return ReplayResult(row=row, objectives=obj_arr, regrets=reg_arr, distances=dist_arr, updates=upd_arr, xs=xs_arr)


def stable_intervals(lrs: list[float], stable_flags: list[bool]) -> str:
    intervals: list[tuple[float, float]] = []
    start: float | None = None
    prev: float | None = None
    for lr, stable in zip(lrs, stable_flags):
        if stable and start is None:
            start = lr
        if not stable and start is not None:
            intervals.append((float(start), float(prev if prev is not None else start)))
            start = None
        prev = lr
    if start is not None:
        intervals.append((float(start), float(prev if prev is not None else start)))
    return "; ".join(f"{lo:.6g}..{hi:.6g}" if lo != hi else f"{lo:.6g}" for lo, hi in intervals)


def aggregate_results(
    per_config: list[dict[str, object]],
    results: dict[tuple[str, str, float], ReplayResult],
    lr_grid: np.ndarray,
) -> tuple[list[dict[str, object]], dict[tuple[str, str], ReplayResult]]:
    aggregate: list[dict[str, object]] = []
    best: dict[tuple[str, str], ReplayResult] = {}
    by_pair: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in per_config:
        by_pair.setdefault((str(row["objective"]), str(row["method_identity"])), []).append(row)

    for (objective, method), rows in sorted(by_pair.items()):
        rows = sorted(rows, key=lambda r: float(r["lr"]))
        stable_rows = [r for r in rows if not bool(r["diverged"])]
        stable_flags = [not bool(r["diverged"]) for r in rows]
        lrs = [float(r["lr"]) for r in rows]
        if stable_rows:
            score_key = "cumulative_regret" if objective == "nonstationary_scalar" else "final_objective"
            best_row = min(stable_rows, key=lambda r: (float(r[score_key]), float(r["cumulative_regret"])))
            best_result = results[(objective, method, float(best_row["lr"]))]
            best[(objective, method)] = best_result
        else:
            best_row = min(rows, key=lambda r: int(r["steps_completed"]))
            best_result = results[(objective, method, float(best_row["lr"]))]

        aggregate.append(
            {
                "objective": objective,
                "method_identity": method,
                "family": best_row["family"],
                "is_proxy": best_row["is_proxy"],
                "proxy_target": best_row["proxy_target"],
                "homogeneity_exponent": best_row["homogeneity_exponent"],
                "homogeneous_scaling": best_row["homogeneous_scaling"],
                "semi_implicit": best_row["semi_implicit"],
                "stable_lr_interval": stable_intervals(lrs, stable_flags),
                "max_stable_lr": finite_max([float(r["lr"]) for r in stable_rows]),
                "min_stable_lr": finite_min([float(r["lr"]) for r in stable_rows]),
                "stable_lr_count": len(stable_rows),
                "lr_grid_count": len(lr_grid),
                "divergence_count": len(rows) - len(stable_rows),
                "best_lr": best_row["lr"],
                "best_lr_selection_metric": "cumulative_regret" if objective == "nonstationary_scalar" else "final_objective",
                "best_final_objective": best_row["final_objective"],
                "best_min_objective": best_row["min_objective"],
                "best_cumulative_regret": best_row["cumulative_regret"],
                "best_mean_regret": best_row["mean_regret"],
                "best_final_distance": best_row["final_distance_to_current_optimum"],
                "best_path_length": best_row["path_length"],
                "best_switch_window_regret": best_row["switch_window_regret"],
                "state_bytes": best_row["state_bytes"],
            }
        )
    return aggregate, best


def add_normalized_rows(
    aggregate: list[dict[str, object]],
    best: dict[tuple[str, str], ReplayResult],
    results: dict[tuple[str, str, float], ReplayResult],
) -> list[dict[str, object]]:
    agg_by_pair = {(str(r["objective"]), str(r["method_identity"])): r for r in aggregate}
    normalized: list[dict[str, object]] = []
    for row in aggregate:
        objective = str(row["objective"])
        method = str(row["method_identity"])
        sgdm = agg_by_pair.get((objective, "sgdm"))
        nesterov = agg_by_pair.get((objective, "nesterov"))
        normmom = best.get((objective, "normalized_momentum"))

        max_baseline_lr = finite_max(
            [
                float(sgdm["max_stable_lr"]) if sgdm and math.isfinite(float(sgdm["max_stable_lr"])) else float("nan"),
                float(nesterov["max_stable_lr"]) if nesterov and math.isfinite(float(nesterov["max_stable_lr"])) else float("nan"),
            ]
        )
        best_baseline_final = finite_min(
            [
                float(sgdm["best_final_objective"]) if sgdm else float("nan"),
                float(nesterov["best_final_objective"]) if nesterov else float("nan"),
            ]
        )
        best_baseline_regret = finite_min(
            [
                float(sgdm["best_cumulative_regret"]) if sgdm else float("nan"),
                float(nesterov["best_cumulative_regret"]) if nesterov else float("nan"),
            ]
        )
        nesterov_regret = float(nesterov["best_cumulative_regret"]) if nesterov else float("nan")
        nesterov_switch = float(nesterov["best_switch_window_regret"]) if nesterov and nesterov["best_switch_window_regret"] != "" else float("nan")

        cos_to_norm = float("nan")
        scale_to_norm = float("nan")
        normmom_lr = float("nan")
        if normmom is not None and (objective, method) in best:
            candidate = best[(objective, method)]
            best_cos = -float("inf")
            best_scale = float("nan")
            best_lr = float("nan")
            for (res_objective, res_method, res_lr), ref_result in results.items():
                if res_objective != objective or res_method != "normalized_momentum" or bool(ref_result.row["diverged"]):
                    continue
                n = min(candidate.updates.shape[0], ref_result.updates.shape[0])
                if n <= 0:
                    continue
                cand = candidate.updates[:n]
                ref = ref_result.updates[:n]
                cand_cos = cosine(cand, ref)
                if math.isfinite(cand_cos) and cand_cos > best_cos:
                    best_cos = cand_cos
                    best_scale = best_scale_to_reference(cand, ref)
                    best_lr = float(res_lr)
            if math.isfinite(best_cos):
                cos_to_norm = best_cos
                scale_to_norm = best_scale
                normmom_lr = best_lr

        max_stable_lr = float(row["max_stable_lr"])
        best_final = float(row["best_final_objective"])
        best_regret = float(row["best_cumulative_regret"])
        switch = row["best_switch_window_regret"]
        switch_value = float(switch) if switch != "" else float("nan")
        normalized.append(
            {
                "objective": objective,
                "method_identity": method,
                "is_proxy": row["is_proxy"],
                "proxy_target": row["proxy_target"],
                "homogeneity_exponent": row["homogeneity_exponent"],
                "semi_implicit": row["semi_implicit"],
                "max_stable_lr": max_stable_lr,
                "max_stable_lr_ratio_vs_best_sgdm_or_nesterov": max_stable_lr / max_baseline_lr
                if math.isfinite(max_baseline_lr) and max_baseline_lr > 0
                else float("nan"),
                "best_final_objective_ratio_vs_best_sgdm_or_nesterov": best_final / best_baseline_final
                if math.isfinite(best_baseline_final) and best_baseline_final > 0
                else float("nan"),
                "best_cumulative_regret_ratio_vs_best_sgdm_or_nesterov": best_regret / best_baseline_regret
                if math.isfinite(best_baseline_regret) and best_baseline_regret > 0
                else float("nan"),
                "nonstationary_regret_ratio_vs_nesterov": best_regret / nesterov_regret
                if objective == "nonstationary_scalar" and math.isfinite(nesterov_regret) and nesterov_regret > 0
                else "",
                "nonstationary_switch_regret_ratio_vs_nesterov": switch_value / nesterov_switch
                if objective == "nonstationary_scalar" and math.isfinite(nesterov_switch) and nesterov_switch > 0
                else "",
                "update_cosine_to_normalized_momentum_after_best_lr_rescaling": cos_to_norm,
                "best_lr_rescale_to_normalized_momentum": scale_to_norm,
                "normalized_momentum_reference_lr": normmom_lr,
                "state_bytes": row["state_bytes"],
            }
        )
    return normalized


def make_trajectory_sidecar(best: dict[tuple[str, str], ReplayResult]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for (objective, method), result in sorted(best.items()):
        steps = result.updates.shape[0]
        if steps == 0:
            continue
        sample_steps = sorted(set([0, 1, 2, 3, 4, steps // 4, steps // 2, 3 * steps // 4, steps - 1]))
        for step in sample_steps:
            x = result.xs[step]
            update = result.updates[step]
            rows.append(
                {
                    "objective": objective,
                    "method_identity": method,
                    "lr": result.row["lr"],
                    "step": step,
                    "objective_value": result.objectives[step],
                    "regret": result.regrets[step],
                    "distance_to_current_optimum": result.distances[step],
                    "x0": float(x[0]) if x.size else "",
                    "x_norm": float(np.linalg.norm(x)),
                    "update0": float(update[0]) if update.size else "",
                    "update_norm": float(np.linalg.norm(update)),
                }
            )
    return rows


def decision(normalized: list[dict[str, object]]) -> tuple[str, list[str]]:
    proxy_rows = [r for r in normalized if r["method_identity"] == "homm_proxy_alpha1_semiimplicit"]
    reasons: list[str] = []
    if not proxy_rows:
        return "stop_missing_proxy_rows", ["HomM proxy rows were not produced."]

    wider_count = 0
    equivalent_count = 0
    worse_nonstationary = False
    for row in proxy_rows:
        objective = str(row["objective"])
        lr_ratio = float(row["max_stable_lr_ratio_vs_best_sgdm_or_nesterov"])
        cos_to_norm = float(row["update_cosine_to_normalized_momentum_after_best_lr_rescaling"])
        if math.isfinite(lr_ratio) and lr_ratio > 1.05:
            wider_count += 1
        else:
            reasons.append(f"{objective}: max stable LR ratio vs SGDM/Nesterov was {lr_ratio:.4g}, not > 1.05.")
        if math.isfinite(cos_to_norm) and abs(cos_to_norm) >= 0.995:
            equivalent_count += 1
            reasons.append(f"{objective}: update cosine to normalized momentum was {cos_to_norm:.6f}.")
        if objective == "nonstationary_scalar":
            ratio = row["nonstationary_regret_ratio_vs_nesterov"]
            if ratio != "" and float(ratio) > 1.0:
                worse_nonstationary = True
                reasons.append(f"nonstationary_scalar: cumulative regret ratio vs Nesterov was {float(ratio):.4g}.")

    if worse_nonstationary:
        return "stop_nonstationary_worse_than_nesterov", reasons
    if equivalent_count > 0:
        return "stop_degenerates_to_normalized_momentum", reasons
    if wider_count == len(proxy_rows):
        return "continue", reasons
    return "stop_no_distinct_stability_advantage", reasons


def markdown_table(rows: list[dict[str, object]], columns: list[str], max_rows: int | None = None) -> str:
    selected = rows[: max_rows or len(rows)]
    out = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in selected:
        vals = []
        for col in columns:
            value = row.get(col, "")
            if isinstance(value, float):
                vals.append(f"{value:.6g}" if math.isfinite(value) else "nan")
            else:
                vals.append(str(value))
        out.append("| " + " | ".join(vals) + " |")
    return "\n".join(out)


def write_report(
    cfg: Config,
    artifacts: dict[str, Path],
    aggregate: list[dict[str, object]],
    normalized: list[dict[str, object]],
    decision_value: str,
    decision_reasons: list[str],
    elapsed: float,
) -> None:
    proxy_rows = [r for r in aggregate if r["method_identity"] == "homm_proxy_alpha1_semiimplicit"]
    norm_proxy_rows = [r for r in normalized if r["method_identity"] == "homm_proxy_alpha1_semiimplicit"]
    nonstationary_rows = [r for r in normalized if r["objective"] == "nonstationary_scalar"]
    command = "uv run --with numpy python " + shlex.join(sys.argv)
    py_compile_command = "uv run --with numpy python -m py_compile /workspace/research/cycle-homm-dynamics-probe/homm_dynamics_probe.py"
    report = f"""# C75 Homogeneous Momentum Dynamics Probe

## Summary

Decision: **{decision_value}**. This was a no-training deterministic math replay of a local HomM-style proxy against SGDM, Nesterov, normalized momentum, HomM ablations, normalized-gradient, and simple AdamW controls. The local method is explicitly marked `is_proxy=true`, `proxy_target=HomM`; no primary-source HomM equations were implemented.

## Proxy Equation

For the HomM proxy, with learning rate $\\eta$, momentum $\\beta=0.9$, and homogeneity exponent $\\alpha=1$, the replay uses

$$h_\\alpha(g)=g/(\\lVert g\\rVert_2+\\epsilon)^\\alpha.$$

The semi-implicit proxy evaluates the objective gradient at a momentum lookahead point

$$y_t=x_t-\\eta\\beta v_t,$$

then applies

$$v_{{t+1}}=\\beta v_t+h_\\alpha(\\nabla f_t(y_t)), \\quad x_{{t+1}}=x_t-\\eta v_{{t+1}}.$$

`homm_ablation_homogeneous_scaling_disabled` sets $\\alpha=0$ and uses raw gradients at the same lookahead point. `homm_ablation_semiimplicit_disabled` keeps $\\alpha=1$ but evaluates the gradient at $x_t$; in this replay that is algebraically the same update rule as the `normalized_momentum` control.

## Method

- Run ID: `{cfg.run_id}`
- Runtime: `{elapsed:.2f}` sec CPU replay; no GPU and no training.
- Objectives: scalar quadratic, 16D diagonal ill-conditioned quadratic with condition number 1000, and deterministic nonstationary scalar objective with two center/curvature switches.
- LR grid: `{cfg.lr_points}` log-spaced points plus anchors from `{cfg.lr_min:g}` to `{cfg.lr_max:g}`.
- Stability criterion: nonfinite state, objective above `{cfg.divergence_objective:g}`, or parameter norm above `{cfg.divergence_norm:g}` is divergent.
- Best LR selection: final objective for stationary quadratics; cumulative regret for nonstationary replay.
- Cosine-to-normalized-momentum uses the best stable normalized-momentum LR match from the replay grid for each selected method trajectory.

## Validation Commands

```bash
{py_compile_command}
{command}
```

## HomM Proxy Replay Rows

{markdown_table(proxy_rows, ["objective", "stable_lr_interval", "max_stable_lr", "divergence_count", "best_lr", "best_final_objective", "best_cumulative_regret", "best_switch_window_regret", "state_bytes"])}

## Normalized Gate Rows

{markdown_table(norm_proxy_rows, ["objective", "max_stable_lr_ratio_vs_best_sgdm_or_nesterov", "best_final_objective_ratio_vs_best_sgdm_or_nesterov", "best_cumulative_regret_ratio_vs_best_sgdm_or_nesterov", "nonstationary_regret_ratio_vs_nesterov", "update_cosine_to_normalized_momentum_after_best_lr_rescaling", "best_lr_rescale_to_normalized_momentum"])}

## Nonstationary Scalar Behavior

{markdown_table(nonstationary_rows, ["method_identity", "max_stable_lr", "best_cumulative_regret_ratio_vs_best_sgdm_or_nesterov", "nonstationary_regret_ratio_vs_nesterov", "nonstationary_switch_regret_ratio_vs_nesterov", "update_cosine_to_normalized_momentum_after_best_lr_rescaling"], max_rows=20)}

## Decision Reasons

"""
    if decision_reasons:
        report += "\n".join(f"- {reason}" for reason in decision_reasons) + "\n"
    else:
        report += "- All first-gate continuation checks passed.\n"

    report += "\n## Artifacts\n\n"
    for name, path in artifacts.items():
        size = path.stat().st_size if path.exists() else 0
        report += f"- `{name}`: `{path}` ({size} bytes)\n"

    report += """
## Changed Files

- `/workspace/research/cycle-homm-dynamics-probe/homm_dynamics_probe.py`
- `/workspace/reports/C75_homm_dynamics_probe.md`

## Limitations

- This is a local proxy, not an exact HomM implementation from a checked primary source.
- The objectives are analytic toy replays; no cached-task training, minibatch noise, model gradients, or GPU behavior was tested.
- Stability uses a finite-horizon boundedness criterion over the declared LR grid, not an analytic proof of stability.
- The nonstationary replay is deterministic and single-scenario; it is useful for first-gate dynamics only.
- Cosine equivalence is evaluated by matching each selected best stable trajectory to the closest stable normalized-momentum LR in the replay grid; it does not prove global algebraic equivalence outside the explicitly identical semi-implicit-disabled ablation.
"""
    cfg.report_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.report_path.write_text(report, encoding="utf-8")


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=default_run_id())
    parser.add_argument("--output-dir", type=Path, default=OWNED)
    parser.add_argument("--report-path", type=Path, default=REPORT)
    parser.add_argument("--lr-min", type=float, default=1.0e-5)
    parser.add_argument("--lr-max", type=float, default=30.0)
    parser.add_argument("--lr-points", type=int, default=72)
    parser.add_argument("--beta", type=float, default=0.9)
    parser.add_argument("--homogeneity-exponent", type=float, default=1.0)
    parser.add_argument("--divergence-objective", type=float, default=1.0e12)
    parser.add_argument("--divergence-norm", type=float, default=1.0e8)
    args = parser.parse_args()
    return Config(
        run_id=args.run_id,
        output_dir=args.output_dir,
        report_path=args.report_path,
        lr_min=args.lr_min,
        lr_max=args.lr_max,
        lr_points=args.lr_points,
        beta=args.beta,
        homogeneity_exponent=args.homogeneity_exponent,
        divergence_objective=args.divergence_objective,
        divergence_norm=args.divergence_norm,
    )


def main() -> None:
    cfg = parse_args()
    started = time.time()
    run_dir = cfg.output_dir / "artifacts" / cfg.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = JsonlLogger(run_dir / "events.jsonl", cfg.run_id)
    objectives = make_objectives()
    methods = make_methods(cfg.beta, cfg.homogeneity_exponent)
    lr_grid = make_lr_grid(cfg)
    logger.write(
        "run_start",
        "setup",
        0,
        "starting",
        config={
            "run_id": cfg.run_id,
            "lr_min": cfg.lr_min,
            "lr_max": cfg.lr_max,
            "lr_points": cfg.lr_points,
            "objectives": [o.name for o in objectives],
            "methods": [m.method_identity for m in methods],
        },
        message="starting deterministic HomM dynamics replay",
    )

    results: dict[tuple[str, str, float], ReplayResult] = {}
    per_config: list[dict[str, object]] = []
    total = len(objectives) * len(methods) * len(lr_grid)
    completed = 0
    for objective in objectives:
        for method in methods:
            for lr in lr_grid:
                replay = run_replay(method, objective, float(lr), cfg)
                results[(objective.name, method.method_identity, float(lr))] = replay
                per_config.append(replay.row)
                completed += 1
                if completed % 250 == 0:
                    logger.write(
                        "heartbeat",
                        "eval",
                        completed,
                        "running",
                        metrics={"completed_replays": completed, "total_replays": total},
                    )

    aggregate, best = aggregate_results(per_config, results, lr_grid)
    normalized = add_normalized_rows(aggregate, best, results)
    trajectory_rows = make_trajectory_sidecar(best)
    decision_value, decision_reasons = decision(normalized)

    artifacts = {
        "per_config_csv": run_dir / "per_config.csv",
        "aggregate_csv": run_dir / "aggregate.csv",
        "normalized_aggregate_csv": run_dir / "normalized_aggregate.csv",
        "trajectory_sidecar_csv": run_dir / "trajectory_sidecar.csv",
        "summary_json": run_dir / "summary.json",
        "events_jsonl": run_dir / "events.jsonl",
    }
    write_csv(artifacts["per_config_csv"], per_config)
    write_csv(artifacts["aggregate_csv"], aggregate)
    write_csv(artifacts["normalized_aggregate_csv"], normalized)
    write_csv(artifacts["trajectory_sidecar_csv"], trajectory_rows)

    elapsed = time.time() - started
    max_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    summary = {
        "run_id": cfg.run_id,
        "schema": SCHEMA,
        "decision": decision_value,
        "decision_reasons": decision_reasons,
        "elapsed_sec": elapsed,
        "max_rss_mb": max_rss_mb,
        "replay_count": total,
        "lr_grid": json_safe(lr_grid),
        "objectives": [o.__dict__ for o in objectives],
        "methods": [m.__dict__ for m in methods],
        "artifacts": {k: str(v) for k, v in artifacts.items()},
        "proxy_warning": "Local method is is_proxy=true, proxy_target=HomM; no checked primary-source HomM equations implemented.",
    }
    write_json(artifacts["summary_json"], summary)
    logger.write(
        "run_end",
        "done",
        total,
        "completed",
        metrics={"elapsed_sec": elapsed, "max_rss_mb": max_rss_mb, "replay_count": total},
        artifacts={k: str(v) for k, v in artifacts.items()},
        message=f"completed with decision {decision_value}",
    )
    write_report(cfg, artifacts, aggregate, normalized, decision_value, decision_reasons, elapsed)
    print(json.dumps(json_safe({"run_id": cfg.run_id, "decision": decision_value, "artifacts": summary["artifacts"]}), sort_keys=True))


if __name__ == "__main__":
    main()
