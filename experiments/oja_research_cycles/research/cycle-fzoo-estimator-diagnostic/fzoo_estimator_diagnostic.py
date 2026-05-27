#!/usr/bin/env python3
"""C70 FZOO-style zeroth-order estimator diagnostic.

No training and no optimizer updates are performed. The probe compares local
one-sided batched Rademacher finite-difference estimates against exact
backpropagation gradients on fixed no-update batches.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import resource
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch.nn.utils import parameters_to_vector, vector_to_parameters


SOURCE = "C70"
RUN_PREFIX = "C70_fzoo_estimator_diagnostic"
ROOT = Path("/workspace")
WORKSPACE = ROOT / "research/cycle-fzoo-estimator-diagnostic"
REPORT_PATH = ROOT / "reports/C70_fzoo_estimator_diagnostic.md"
STATUS_PATH = WORKSPACE / "C70_status.md"
METHODOLOGY_CLI = ROOT / "research/cycle-methodology-gate-cli/methodology_gate_cli.py"
EPS = 1.0e-12


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, Path):
        return str(value)
    return value


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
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


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def finite_median(values: Iterable[Any]) -> float:
    vals = [float(v) for v in values if _finite(v)]
    return float(np.median(vals)) if vals else float("nan")


def finite_mean(values: Iterable[Any]) -> float:
    vals = [float(v) for v in values if _finite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def _finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def max_rss_bytes() -> int:
    # Linux reports ru_maxrss in KiB.
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


def parse_csv_ints(text: str) -> tuple[int, ...]:
    vals = tuple(int(part.strip()) for part in text.split(",") if part.strip())
    if not vals:
        raise ValueError("at least one integer is required")
    return vals


def parse_csv_strings(text: str) -> tuple[str, ...]:
    vals = tuple(part.strip() for part in text.split(",") if part.strip())
    allowed = {"sklearn_digits", "mnist", "fashion_mnist"}
    unknown = sorted(set(vals) - allowed)
    if unknown:
        raise ValueError(f"unknown tasks: {unknown}")
    return vals


def set_deterministic(seed: int, torch_threads: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(torch_threads)
    torch.use_deterministic_algorithms(True)


class TinyMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int, classes: int = 10) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.view(x.shape[0], -1))


@dataclass(frozen=True)
class TaskBatch:
    task: str
    model: str
    x: torch.Tensor
    y: torch.Tensor
    in_dim: int
    hidden: int
    data_source: str


@dataclass(frozen=True)
class Config:
    tasks: tuple[str, ...]
    rademacher_seeds: tuple[int, ...]
    forward_ns: tuple[int, ...]
    epsilon: float
    fixed_step_norm: float
    batch_size: int
    image_subset_size: int
    digits_subset_size: int
    torch_threads: int
    device: str
    output_dir: Path
    run_id: str
    run_methodology: bool


def image_to_tensor(image: object) -> torch.Tensor:
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[..., 0]
    return torch.from_numpy(arr).div(255.0)


def load_hf_image_batch(name: str, path: Path, cfg: Config) -> TaskBatch:
    from datasets import load_from_disk

    ds = load_from_disk(str(path))["train"]
    rng = np.random.default_rng(7001 if name == "mnist" else 9001)
    subset_n = min(cfg.image_subset_size, len(ds))
    pool_idx = rng.choice(len(ds), size=subset_n, replace=False)
    batch_idx = pool_idx[: min(cfg.batch_size, subset_n)]
    x = torch.stack([image_to_tensor(ds[int(i)]["image"]) for i in batch_idx])
    y = torch.tensor([int(ds[int(i)]["label"]) for i in batch_idx], dtype=torch.long)
    return TaskBatch(
        task=name,
        model="tiny_mlp_h16",
        x=x,
        y=y,
        in_dim=28 * 28,
        hidden=16,
        data_source=f"datasets.load_from_disk({path}) train fixed subset",
    )


def load_digits_batch(cfg: Config) -> TaskBatch:
    digits = load_digits()
    x = torch.tensor(digits.images, dtype=torch.float32).div_(16.0)
    y = torch.tensor(digits.target, dtype=torch.long)
    subset_n = min(cfg.digits_subset_size, len(y))
    idx, _ = train_test_split(
        np.arange(len(y)),
        train_size=subset_n,
        stratify=y.numpy(),
        random_state=1234,
    )
    batch_idx = idx[: min(cfg.batch_size, len(idx))]
    return TaskBatch(
        task="sklearn_digits",
        model="tiny_mlp_h16",
        x=x[batch_idx],
        y=y[batch_idx],
        in_dim=64,
        hidden=16,
        data_source="sklearn.datasets.load_digits fixed stratified subset",
    )


def load_task_batch(task: str, cfg: Config) -> TaskBatch:
    if task == "sklearn_digits":
        return load_digits_batch(cfg)
    if task == "mnist":
        return load_hf_image_batch("mnist", Path("/data/vision/mnist"), cfg)
    if task == "fashion_mnist":
        return load_hf_image_batch("fashion_mnist", Path("/data/vision/fashion_mnist"), cfg)
    raise ValueError(task)


def make_model(task: TaskBatch, device: torch.device) -> nn.Module:
    model = TinyMLP(task.in_dim, task.hidden).to(device)
    return model


def param_byte_count(model: nn.Module) -> int:
    return int(sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad))


def grad_nonfinite_count(vec: torch.Tensor) -> int:
    return int((~torch.isfinite(vec)).sum().item())


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    denom = torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b)
    if float(denom.item()) <= EPS:
        return float("nan")
    return float(torch.dot(a, b).div(denom).item())


def sign_agreement(a: torch.Tensor, b: torch.Tensor) -> float:
    mask = (a != 0) & (b != 0) & torch.isfinite(a) & torch.isfinite(b)
    if int(mask.sum().item()) == 0:
        return float("nan")
    return float((torch.sign(a[mask]) == torch.sign(b[mask])).float().mean().item())


def loss_for_current_params(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(model(x), y)


def exact_gradient(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> tuple[float, torch.Tensor, float]:
    model.zero_grad(set_to_none=True)
    start = time.perf_counter()
    loss = loss_for_current_params(model, x, y)
    loss.backward()
    wall = time.perf_counter() - start
    grads = []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if p.grad is None:
            grads.append(torch.zeros_like(p).reshape(-1))
        else:
            grads.append(p.grad.detach().reshape(-1).clone())
    grad_vec = torch.cat(grads)
    model.zero_grad(set_to_none=True)
    return float(loss.detach().item()), grad_vec, float(wall)


def evaluate_loss_at(
    model: nn.Module,
    params: list[nn.Parameter],
    theta: torch.Tensor,
    candidate: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
) -> float:
    vector_to_parameters(candidate, params)
    with torch.no_grad():
        loss = loss_for_current_params(model, x, y)
    vector_to_parameters(theta, params)
    return float(loss.item())


def rademacher_like(dim: int, seed: int, device: torch.device) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    # Generate on CPU for deterministic behavior across CPU/CUDA, then transfer.
    values = torch.randint(0, 2, (dim,), generator=gen, dtype=torch.int8)
    return values.to(device=device, dtype=torch.float32).mul_(2.0).sub_(1.0)


def step_metrics(
    exact_grad: torch.Tensor,
    estimate: torch.Tensor,
    finite_diffs: list[float],
    fixed_step_norm: float,
) -> dict[str, float]:
    estimate_norm = float(torch.linalg.vector_norm(estimate).item())
    grad_norm = float(torch.linalg.vector_norm(exact_grad).item())
    if estimate_norm <= EPS:
        fixed_pred = float("nan")
        adaptive_pred = float("nan")
    else:
        direction = estimate / estimate_norm
        raw_pred = float(torch.dot(exact_grad, direction).item())
        fixed_pred = fixed_step_norm * raw_pred
        fd_std = float(np.std(np.asarray(finite_diffs, dtype=np.float64))) if finite_diffs else float("nan")
        # Conservative loss-std adaptation: shrink the same normalized update
        # when finite-difference slopes vary by more than one loss unit.
        if math.isfinite(fd_std):
            adaptive_step = fixed_step_norm / max(1.0, fd_std)
        else:
            adaptive_step = fixed_step_norm
        adaptive_pred = adaptive_step * raw_pred
    return {
        "estimate_norm": estimate_norm,
        "exact_grad_norm": grad_norm,
        "finite_diff_std": float(np.std(np.asarray(finite_diffs, dtype=np.float64))) if finite_diffs else float("nan"),
        "perturbed_loss_std": float("nan"),
        "fixed_step_norm": fixed_step_norm,
        "adaptive_step_norm": (
            fixed_step_norm
            / max(1.0, float(np.std(np.asarray(finite_diffs, dtype=np.float64))))
            if finite_diffs and math.isfinite(float(np.std(np.asarray(finite_diffs, dtype=np.float64))))
            else fixed_step_norm
        ),
        "predicted_loss_decrease_fixed": fixed_pred,
        "predicted_loss_decrease_adaptive": adaptive_pred,
        "adaptive_minus_fixed_predicted": adaptive_pred - fixed_pred if math.isfinite(adaptive_pred) and math.isfinite(fixed_pred) else float("nan"),
    }


def add_common_metrics(
    row: dict[str, Any],
    exact_grad: torch.Tensor,
    estimate: torch.Tensor,
    finite_diffs: list[float],
    perturbed_losses: list[float],
    cfg: Config,
    exact_backward_wall: float,
    wall: float,
    forward_multiplier: int,
    param_bytes: int,
    transient_bytes: int,
    persistent_bytes: int,
    step_mode: str,
) -> dict[str, Any]:
    metrics = step_metrics(exact_grad, estimate, finite_diffs, cfg.fixed_step_norm)
    if perturbed_losses:
        metrics["perturbed_loss_std"] = float(np.std(np.asarray(perturbed_losses, dtype=np.float64)))
    predicted = metrics["predicted_loss_decrease_adaptive"] if step_mode == "loss_std_adaptive" else metrics["predicted_loss_decrease_fixed"]
    row.update(
        {
            "exact_gradient_cosine": cosine(estimate, exact_grad),
            "sign_agreement": sign_agreement(estimate, exact_grad),
            "predicted_loss_decrease": predicted,
            "step_mode": step_mode,
            "forward_pass_multiplier": forward_multiplier,
            "wall_time_sec": wall,
            "exact_backward_wall_time_sec": exact_backward_wall,
            "wall_ratio_vs_exact_backward": wall / max(exact_backward_wall, EPS),
            "param_bytes": param_bytes,
            "grad_bytes": param_bytes,
            "persistent_optimizer_state_bytes": persistent_bytes,
            "transient_estimator_bytes": transient_bytes,
            "max_rss_bytes": max_rss_bytes(),
            "nonfinite_count": grad_nonfinite_count(estimate) + sum(0 if math.isfinite(v) else 1 for v in perturbed_losses + finite_diffs),
        }
    )
    row.update(metrics)
    return row


def fzoo_one_sided_rows(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    exact_grad: torch.Tensor,
    base_loss: float,
    exact_backward_wall: float,
    task: TaskBatch,
    cfg: Config,
    forward_n: int,
    rademacher_seed: int,
    param_bytes: int,
) -> list[dict[str, Any]]:
    params = [p for p in model.parameters() if p.requires_grad]
    theta = parameters_to_vector(params).detach().clone()
    estimate = torch.zeros_like(theta)
    finite_diffs: list[float] = []
    perturbed_losses: list[float] = []
    start = time.perf_counter()
    for i in range(forward_n):
        u = rademacher_like(theta.numel(), rademacher_seed * 1_000_003 + i, theta.device)
        loss_plus = evaluate_loss_at(model, params, theta, theta + cfg.epsilon * u, x, y)
        slope = (loss_plus - base_loss) / cfg.epsilon
        estimate.add_(u, alpha=slope / float(forward_n))
        finite_diffs.append(float(slope))
        perturbed_losses.append(float(loss_plus))
    wall = time.perf_counter() - start
    rows = []
    common = {
        "source": SOURCE,
        "run_id": cfg.run_id,
        "task": task.task,
        "model": task.model,
        "method_family": "fzoo_one_sided",
        "is_proxy": "true",
        "proxy_target": "FZOO",
        "forward_n": forward_n,
        "epsilon": cfg.epsilon,
        "rademacher_seed": rademacher_seed,
        "base_loss": base_loss,
        "data_source": task.data_source,
        "batch_size": int(x.shape[0]),
    }
    for step_mode, suffix in (("fixed", "fixed"), ("loss_std_adaptive", "loss_std_adaptive")):
        row = dict(common)
        row["method_identity"] = f"fzoo_one_sided_proxy_{suffix}"
        add_common_metrics(
            row,
            exact_grad,
            estimate,
            finite_diffs,
            perturbed_losses,
            cfg,
            exact_backward_wall,
            wall,
            forward_n + 1,
            param_bytes,
            transient_bytes=2 * param_bytes,
            persistent_bytes=0,
            step_mode=step_mode,
        )
        rows.append(row)
    return rows


def mezo_two_point_rows(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    exact_grad: torch.Tensor,
    base_loss: float,
    exact_backward_wall: float,
    task: TaskBatch,
    cfg: Config,
    forward_n: int,
    rademacher_seed: int,
    param_bytes: int,
) -> list[dict[str, Any]]:
    params = [p for p in model.parameters() if p.requires_grad]
    theta = parameters_to_vector(params).detach().clone()
    pair_count = max(1, forward_n // 2)
    estimate = torch.zeros_like(theta)
    finite_diffs: list[float] = []
    perturbed_losses: list[float] = []
    start = time.perf_counter()
    for i in range(pair_count):
        u = rademacher_like(theta.numel(), rademacher_seed * 2_000_003 + i, theta.device)
        loss_plus = evaluate_loss_at(model, params, theta, theta + cfg.epsilon * u, x, y)
        loss_minus = evaluate_loss_at(model, params, theta, theta - cfg.epsilon * u, x, y)
        slope = (loss_plus - loss_minus) / (2.0 * cfg.epsilon)
        estimate.add_(u, alpha=slope / float(pair_count))
        finite_diffs.append(float(slope))
        perturbed_losses.extend([float(loss_plus), float(loss_minus)])
    wall = time.perf_counter() - start
    rows = []
    common = {
        "source": SOURCE,
        "run_id": cfg.run_id,
        "task": task.task,
        "model": task.model,
        "method_family": "mezo_two_point",
        "is_proxy": "true",
        "proxy_target": "MeZO-style two-point control",
        "forward_n": forward_n,
        "mezo_pair_count": pair_count,
        "epsilon": cfg.epsilon,
        "rademacher_seed": rademacher_seed,
        "base_loss": base_loss,
        "data_source": task.data_source,
        "batch_size": int(x.shape[0]),
    }
    for step_mode, suffix in (("fixed", "fixed"), ("loss_std_adaptive", "loss_std_adaptive")):
        row = dict(common)
        row["method_identity"] = f"mezo_two_point_proxy_{suffix}"
        add_common_metrics(
            row,
            exact_grad,
            estimate,
            finite_diffs,
            perturbed_losses,
            cfg,
            exact_backward_wall,
            wall,
            2 * pair_count,
            param_bytes,
            transient_bytes=2 * param_bytes,
            persistent_bytes=0,
            step_mode=step_mode,
        )
        rows.append(row)
    return rows


def random_direction_row(
    exact_grad: torch.Tensor,
    base_loss: float,
    exact_backward_wall: float,
    task: TaskBatch,
    cfg: Config,
    forward_n: int,
    rademacher_seed: int,
    param_bytes: int,
) -> dict[str, Any]:
    start = time.perf_counter()
    estimate = torch.zeros_like(exact_grad)
    for i in range(forward_n):
        estimate.add_(rademacher_like(exact_grad.numel(), rademacher_seed * 3_000_017 + i, exact_grad.device))
    estimate.div_(float(forward_n))
    wall = time.perf_counter() - start
    row = {
        "source": SOURCE,
        "run_id": cfg.run_id,
        "task": task.task,
        "model": task.model,
        "method_family": "random_direction",
        "method_identity": "random_direction_baseline",
        "is_proxy": "true",
        "proxy_target": "random direction diagnostic control",
        "forward_n": forward_n,
        "epsilon": cfg.epsilon,
        "rademacher_seed": rademacher_seed,
        "base_loss": base_loss,
        "data_source": task.data_source,
        "batch_size": int(task.x.shape[0]),
    }
    return add_common_metrics(
        row,
        exact_grad,
        estimate,
        finite_diffs=[],
        perturbed_losses=[],
        cfg=cfg,
        exact_backward_wall=exact_backward_wall,
        wall=wall,
        forward_multiplier=0,
        param_bytes=param_bytes,
        transient_bytes=2 * param_bytes,
        persistent_bytes=0,
        step_mode="fixed",
    )


def exact_reference_row(
    exact_grad: torch.Tensor,
    base_loss: float,
    exact_backward_wall: float,
    task: TaskBatch,
    cfg: Config,
    forward_n: int,
    rademacher_seed: int,
    param_bytes: int,
) -> dict[str, Any]:
    row = {
        "source": SOURCE,
        "run_id": cfg.run_id,
        "task": task.task,
        "model": task.model,
        "method_family": "exact_gradient",
        "method_identity": "exact_normalized_sgd_reference",
        "is_proxy": "false",
        "proxy_target": "",
        "forward_n": forward_n,
        "epsilon": cfg.epsilon,
        "rademacher_seed": rademacher_seed,
        "base_loss": base_loss,
        "data_source": task.data_source,
        "batch_size": int(task.x.shape[0]),
    }
    return add_common_metrics(
        row,
        exact_grad,
        exact_grad,
        finite_diffs=[],
        perturbed_losses=[],
        cfg=cfg,
        exact_backward_wall=exact_backward_wall,
        wall=exact_backward_wall,
        forward_multiplier=1,
        param_bytes=param_bytes,
        transient_bytes=param_bytes,
        persistent_bytes=0,
        step_mode="fixed",
    )


def aggregate_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str, int], list[dict[str, Any]]] = {}
    for row in rows:
        key = (str(row["task"]), str(row["model"]), str(row["method_identity"]), int(row["forward_n"]))
        groups.setdefault(key, []).append(row)
    out = []
    for (task, model, method, forward_n), group in sorted(groups.items()):
        out.append(
            {
                "source": SOURCE,
                "task": task,
                "model": model,
                "method_identity": method,
                "forward_n": forward_n,
                "row_count": len(group),
                "is_proxy": group[0].get("is_proxy", ""),
                "proxy_target": group[0].get("proxy_target", ""),
                "median_exact_gradient_cosine": finite_median(r.get("exact_gradient_cosine") for r in group),
                "mean_exact_gradient_cosine": finite_mean(r.get("exact_gradient_cosine") for r in group),
                "median_sign_agreement": finite_median(r.get("sign_agreement") for r in group),
                "median_predicted_loss_decrease": finite_median(r.get("predicted_loss_decrease") for r in group),
                "positive_predicted_decrease_fraction": finite_mean(float(r.get("predicted_loss_decrease", 0.0)) > 0.0 for r in group if _finite(r.get("predicted_loss_decrease"))),
                "median_fixed_predicted_loss_decrease": finite_median(r.get("predicted_loss_decrease_fixed") for r in group),
                "median_adaptive_predicted_loss_decrease": finite_median(r.get("predicted_loss_decrease_adaptive") for r in group),
                "median_adaptive_minus_fixed_predicted": finite_median(r.get("adaptive_minus_fixed_predicted") for r in group),
                "median_forward_pass_multiplier": finite_median(r.get("forward_pass_multiplier") for r in group),
                "median_wall_time_sec": finite_median(r.get("wall_time_sec") for r in group),
                "median_wall_ratio_vs_exact_backward": finite_median(r.get("wall_ratio_vs_exact_backward") for r in group),
                "median_param_bytes": finite_median(r.get("param_bytes") for r in group),
                "median_grad_bytes": finite_median(r.get("grad_bytes") for r in group),
                "median_persistent_optimizer_state_bytes": finite_median(r.get("persistent_optimizer_state_bytes") for r in group),
                "median_transient_estimator_bytes": finite_median(r.get("transient_estimator_bytes") for r in group),
                "max_nonfinite_count": max(int(r.get("nonfinite_count", 0)) for r in group),
                "max_rss_bytes": max(int(r.get("max_rss_bytes", 0)) for r in group),
            }
        )
    return out


def gate_rows(rows: list[dict[str, Any]], aggregate: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    fzoo_fixed = [
        r
        for r in rows
        if r["method_identity"] == "fzoo_one_sided_proxy_fixed" and int(r["forward_n"]) <= 8
    ]
    fzoo_agg = [
        r
        for r in aggregate
        if r["method_identity"] == "fzoo_one_sided_proxy_fixed" and int(r["forward_n"]) <= 8
    ]
    best_cosine_by_forward: dict[int, float] = {}
    for n in sorted({int(r["forward_n"]) for r in fzoo_fixed}):
        best_cosine_by_forward[n] = finite_median(r["exact_gradient_cosine"] for r in fzoo_fixed if int(r["forward_n"]) == n)
    best_forward_n = max(best_cosine_by_forward, key=lambda n: best_cosine_by_forward[n]) if best_cosine_by_forward else None
    best_median_cosine = best_cosine_by_forward.get(best_forward_n, float("nan")) if best_forward_n is not None else float("nan")
    task_positive = []
    for task in sorted({str(r["task"]) for r in fzoo_fixed}):
        task_rows = [r for r in fzoo_fixed if r["task"] == task]
        task_best_pred = max(
            (finite_median(r["predicted_loss_decrease"] for r in task_rows if int(r["forward_n"]) == n) for n in {int(r["forward_n"]) for r in task_rows}),
            default=float("nan"),
        )
        task_positive.append({"task": task, "best_median_predicted_loss_decrease_forward_n_le_8": task_best_pred, "positive": bool(task_best_pred > 0.0)})
    positive_cells = sum(1 for r in task_positive if r["positive"])
    total_cells = len(task_positive)
    adaptive_improvement = finite_median(r["adaptive_minus_fixed_predicted"] for r in fzoo_fixed)
    median_wall_ratio = finite_median(r["wall_ratio_vs_exact_backward"] for r in fzoo_fixed)
    median_forward_multiplier = finite_median(r["forward_pass_multiplier"] for r in fzoo_fixed)
    cosine_gate = bool(math.isfinite(best_median_cosine) and best_median_cosine >= 0.25)
    positive_gate = bool(total_cells >= 3 and positive_cells >= 2)
    adaptive_gate = bool(math.isfinite(adaptive_improvement) and adaptive_improvement > 0.0)
    wall_gate = bool(math.isfinite(median_wall_ratio) and median_wall_ratio <= 1.0)
    continue_gate = cosine_gate and positive_gate and adaptive_gate and wall_gate
    reason_bits = []
    if not cosine_gate:
        reason_bits.append(f"median FZOO cosine <=8 was {best_median_cosine:.6g}, below 0.25")
    if not positive_gate:
        reason_bits.append(f"positive predicted decrease cells {positive_cells}/{total_cells}, below required 2/3 with 3 cells")
    if not adaptive_gate:
        reason_bits.append(f"loss-std adaptation median delta was {adaptive_improvement:.6g}, not an improvement")
    if not wall_gate:
        reason_bits.append(f"median FZOO wall ratio <=8 was {median_wall_ratio:.6g}, above exact backward timing")
    gate = {
        "source": SOURCE,
        "decision": "continue_to_training_proposal" if continue_gate else "stop_no_training",
        "is_proxy": True,
        "proxy_target": "FZOO",
        "best_forward_n_le_8": best_forward_n,
        "best_median_cosine_le_8": best_median_cosine,
        "cosine_gate_pass": cosine_gate,
        "positive_predicted_cells": positive_cells,
        "total_task_model_cells": total_cells,
        "positive_predicted_gate_pass": positive_gate,
        "loss_std_adaptive_minus_fixed_median": adaptive_improvement,
        "loss_std_adaptation_gate_pass": adaptive_gate,
        "median_wall_ratio_vs_exact_backward_le_8": median_wall_ratio,
        "median_forward_multiplier_le_8": median_forward_multiplier,
        "wall_gate_pass": wall_gate,
        "recommendation": "continue" if continue_gate else "stop",
        "stop_reason": "; ".join(reason_bits) if reason_bits else "",
    }
    gate_detail = [
        {
            "gate_component": "cosine_forward_n_le_8",
            "threshold": ">=0.25",
            "observed": best_median_cosine,
            "pass": cosine_gate,
            "best_forward_n": best_forward_n,
        },
        {
            "gate_component": "positive_predicted_decrease_cells",
            "threshold": ">=2/3 task/model cells and at least 3 cells",
            "observed": f"{positive_cells}/{total_cells}",
            "pass": positive_gate,
            "task_details": json.dumps(json_safe(task_positive), sort_keys=True),
        },
        {
            "gate_component": "loss_std_adaptation_improves",
            "threshold": ">0 median adaptive_minus_fixed predicted decrease",
            "observed": adaptive_improvement,
            "pass": adaptive_gate,
        },
        {
            "gate_component": "wall_ratio_vs_exact_backward",
            "threshold": "<=1.0 without memory-constrained use case",
            "observed": median_wall_ratio,
            "pass": wall_gate,
        },
    ]
    _ = fzoo_agg
    return gate_detail, gate


def normalized_methodology_rows(aggregate: list[dict[str, Any]]) -> list[dict[str, Any]]:
    refs: dict[tuple[str, str, int], dict[str, Any]] = {}
    for row in aggregate:
        if row["method_identity"] == "exact_normalized_sgd_reference":
            refs[(str(row["task"]), str(row["model"]), int(row["forward_n"]))] = row
    out = []
    for row in aggregate:
        ref = refs.get((str(row["task"]), str(row["model"]), int(row["forward_n"])))
        ref_pred = ref.get("median_predicted_loss_decrease") if ref else ""
        pred = row.get("median_predicted_loss_decrease")
        pred_loss = -float(pred) if _finite(pred) else ""
        ref_loss = -float(ref_pred) if _finite(ref_pred) else ""
        loss_gap = (float(pred_loss) - float(ref_loss)) / max(abs(float(ref_loss)), EPS) if _finite(pred_loss) and _finite(ref_loss) else ""
        out.append(
            {
                "source": SOURCE,
                "task": row["task"],
                "architecture": row["model"],
                "seed": "",
                "optimizer": row["method_identity"],
                "method_identity": row["method_identity"],
                "is_proxy": row.get("is_proxy", ""),
                "proxy_target": row.get("proxy_target", ""),
                "forward_n": row["forward_n"],
                "epsilon": "",
                "final_loss": pred_loss,
                "final_acc": row.get("median_exact_gradient_cosine", ""),
                "early_loss_auc": pred_loss,
                "ref_optimizer": "exact_normalized_sgd_reference",
                "ref_final_loss": ref_loss,
                "ref_final_acc": 1.0,
                "ref_early_loss_auc": ref_loss,
                "state_bytes_persistent": row.get("median_persistent_optimizer_state_bytes", ""),
                "state_bytes_transient_upper": row.get("median_transient_estimator_bytes", ""),
                "state_saving_vs_ref": 1.0 if _finite(row.get("median_persistent_optimizer_state_bytes")) else "",
                "loss_gap_vs_ref": loss_gap,
                "acc_gap_vs_ref_pp": (float(row["median_exact_gradient_cosine"]) - 1.0) if _finite(row.get("median_exact_gradient_cosine")) else "",
                "early_auc_gap_vs_ref_frac": loss_gap,
                "loss_ok": str(bool(_finite(loss_gap) and float(loss_gap) <= 0.01)),
                "acc_ok": str(bool(_finite(row.get("median_exact_gradient_cosine")) and float(row["median_exact_gradient_cosine"]) >= 0.25)),
                "early_ok": str(bool(_finite(loss_gap) and float(loss_gap) <= 0.01)),
                "state_ok": "true",
                "not_dominated": "",
                "dominated_by": "",
                "gate_pass": "",
                "diagnostic_note": "C70 estimator proxy row: final_loss is negative predicted one-step loss decrease; final_acc is gradient cosine.",
            }
        )
    return out


def seed_sidecar_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ref_by_key: dict[tuple[str, str, int, int], dict[str, Any]] = {}
    for row in rows:
        if row["method_identity"] == "exact_normalized_sgd_reference":
            ref_by_key[(str(row["task"]), str(row["model"]), int(row["forward_n"]), int(row["rademacher_seed"]))] = row
    out = []
    for row in rows:
        ref = ref_by_key.get((str(row["task"]), str(row["model"]), int(row["forward_n"]), int(row["rademacher_seed"])))
        pred = row.get("predicted_loss_decrease")
        ref_pred = ref.get("predicted_loss_decrease") if ref else ""
        final_loss_delta = (-float(pred) + float(ref_pred)) if _finite(pred) and _finite(ref_pred) else ""
        out.append(
            {
                "source": SOURCE,
                "task": row["task"],
                "architecture": row["model"],
                "seed": row["rademacher_seed"],
                "rademacher_seed": row["rademacher_seed"],
                "optimizer": row["method_identity"],
                "method_identity": row["method_identity"],
                "ref_optimizer": "exact_normalized_sgd_reference",
                "is_proxy": row.get("is_proxy", ""),
                "proxy_target": row.get("proxy_target", ""),
                "forward_n": row["forward_n"],
                "epsilon": row["epsilon"],
                "final_loss_delta": final_loss_delta,
                "final_acc_delta_pp": (float(row["exact_gradient_cosine"]) - 1.0) if _finite(row.get("exact_gradient_cosine")) else "",
                "early_auc_delta_frac": final_loss_delta,
                "predicted_loss_decrease": row.get("predicted_loss_decrease", ""),
                "exact_gradient_cosine": row.get("exact_gradient_cosine", ""),
                "sign_agreement": row.get("sign_agreement", ""),
                "wall_ratio_vs_exact_backward": row.get("wall_ratio_vs_exact_backward", ""),
                "nonfinite_count": row.get("nonfinite_count", ""),
            }
        )
    return out


def run_methodology_gate(output_dir: Path) -> dict[str, Any]:
    out_dir = output_dir / "methodology_gate"
    cmd = [
        sys.executable,
        str(METHODOLOGY_CLI),
        "--normalized-csv",
        str(output_dir / "normalized_methodology.csv"),
        "--seed-csv",
        str(output_dir / "seed_sidecar.csv"),
        "--source",
        SOURCE,
        "--out-dir",
        str(out_dir),
    ]
    started = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(ROOT), text=True, capture_output=True, check=False)
    result = {
        "command": "uv run python " + shlex.join([str(METHODOLOGY_CLI), "--normalized-csv", str(output_dir / "normalized_methodology.csv"), "--seed-csv", str(output_dir / "seed_sidecar.csv"), "--source", SOURCE, "--out-dir", str(out_dir)]),
        "returncode": proc.returncode,
        "stdout": proc.stdout[-4000:],
        "stderr": proc.stderr[-4000:],
        "wall_time_sec": time.perf_counter() - started,
        "out_dir": str(out_dir),
        "summary_path": str(out_dir / "summary.json"),
        "compatibility_note": "CLI is optimizer-outcome oriented; C70 rows map predicted decrease to negative final_loss and gradient cosine to final_acc.",
    }
    (output_dir / "methodology_gate_command.json").write_text(json.dumps(json_safe(result), indent=2, sort_keys=True), encoding="utf-8")
    summary_path = out_dir / "summary.json"
    if summary_path.exists():
        result["summary"] = json.loads(summary_path.read_text(encoding="utf-8"))
    return result


def run_probe(cfg: Config, command: str) -> dict[str, Any]:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(cfg.device)
    all_rows: list[dict[str, Any]] = []
    task_summaries = []
    started = time.perf_counter()
    for task_name in cfg.tasks:
        set_deterministic(100 + len(all_rows), cfg.torch_threads)
        task = load_task_batch(task_name, cfg)
        x = task.x.to(device)
        y = task.y.to(device)
        set_deterministic(4242 + len(all_rows), cfg.torch_threads)
        model = make_model(task, device)
        param_bytes = param_byte_count(model)
        base_loss, grad_vec, exact_backward_wall = exact_gradient(model, x, y)
        task_summaries.append(
            {
                "task": task.task,
                "model": task.model,
                "base_loss": base_loss,
                "param_count": int(parameters_to_vector([p for p in model.parameters() if p.requires_grad]).numel()),
                "param_bytes": param_bytes,
                "exact_grad_norm": float(torch.linalg.vector_norm(grad_vec).item()),
                "exact_backward_wall_time_sec": exact_backward_wall,
                "data_source": task.data_source,
            }
        )
        for forward_n in cfg.forward_ns:
            for rseed in cfg.rademacher_seeds:
                all_rows.append(exact_reference_row(grad_vec, base_loss, exact_backward_wall, task, cfg, forward_n, rseed, param_bytes))
                all_rows.append(random_direction_row(grad_vec, base_loss, exact_backward_wall, task, cfg, forward_n, rseed, param_bytes))
                all_rows.extend(fzoo_one_sided_rows(model, x, y, grad_vec, base_loss, exact_backward_wall, task, cfg, forward_n, rseed, param_bytes))
                all_rows.extend(mezo_two_point_rows(model, x, y, grad_vec, base_loss, exact_backward_wall, task, cfg, forward_n, rseed, param_bytes))
    aggregate = aggregate_rows(all_rows)
    gate_detail, gate = gate_rows(all_rows, aggregate)
    seed_sidecar = seed_sidecar_rows(all_rows)
    normalized = normalized_methodology_rows(aggregate)
    artifacts = {
        "diagnostic_rows": str(cfg.output_dir / "diagnostic_rows.csv"),
        "aggregate": str(cfg.output_dir / "aggregate.csv"),
        "seed_sidecar": str(cfg.output_dir / "seed_sidecar.csv"),
        "normalized_methodology": str(cfg.output_dir / "normalized_methodology.csv"),
        "gate": str(cfg.output_dir / "gate.csv"),
        "summary": str(cfg.output_dir / "summary.json"),
        "methodology_gate": str(cfg.output_dir / "methodology_gate"),
        "methodology_gate_command": str(cfg.output_dir / "methodology_gate_command.json"),
    }
    write_csv(Path(artifacts["diagnostic_rows"]), all_rows)
    write_csv(Path(artifacts["aggregate"]), aggregate)
    write_csv(Path(artifacts["seed_sidecar"]), seed_sidecar)
    write_csv(Path(artifacts["normalized_methodology"]), normalized)
    write_csv(Path(artifacts["gate"]), gate_detail)
    methodology = run_methodology_gate(cfg.output_dir) if cfg.run_methodology else None
    total_wall = time.perf_counter() - started
    summary = {
        "run_id": cfg.run_id,
        "source": SOURCE,
        "stage": "fast_lane_stage_2_diagnostic",
        "is_proxy": True,
        "proxy_target": "FZOO",
        "decision": gate["decision"],
        "gate": gate,
        "tasks": list(cfg.tasks),
        "rademacher_seeds": list(cfg.rademacher_seeds),
        "forward_ns": list(cfg.forward_ns),
        "epsilon": cfg.epsilon,
        "fixed_step_norm": cfg.fixed_step_norm,
        "loss_std_adaptation_formula": "adaptive_step_norm = fixed_step_norm / max(1, std(finite_difference_slopes)); predicted decrease uses the same normalized estimate direction.",
        "no_training_no_updates": True,
        "device": cfg.device,
        "torch_threads": cfg.torch_threads,
        "task_summaries": task_summaries,
        "artifacts": artifacts,
        "methodology_gate": methodology,
        "command": command,
        "total_wall_sec": total_wall,
        "created_at": utc_now(),
        "limitations": [
            "No optimizer update, no training trajectory, and no FZOO superiority claim.",
            "CPU-only local proxy diagnostic on small cached batches.",
            "Methodology gate CLI is not native to estimator diagnostics; normalized rows are compatibility rows.",
        ],
    }
    Path(artifacts["summary"]).write_text(json.dumps(json_safe(summary), indent=2, sort_keys=True), encoding="utf-8")
    return summary


def default_output_dir() -> Path:
    return WORKSPACE / "artifacts" / f"{RUN_PREFIX}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_cpu_proxy"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", default="sklearn_digits,mnist,fashion_mnist")
    parser.add_argument("--rademacher-seeds", default="101,202,303")
    parser.add_argument("--forward-ns", default="2,4,8,16")
    parser.add_argument("--epsilon", type=float, default=1.0e-4)
    parser.add_argument("--fixed-step-norm", type=float, default=1.0e-3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--image-subset-size", type=int, default=512)
    parser.add_argument("--digits-subset-size", type=int, default=512)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--run-id", default="")
    parser.add_argument("--skip-methodology-gate", action="store_true")
    args = parser.parse_args(argv)

    output_dir = args.output_dir or default_output_dir()
    run_id = args.run_id or output_dir.name
    command = "uv run python " + shlex.join([str(Path(__file__)), *sys.argv[1:]])
    cfg = Config(
        tasks=parse_csv_strings(args.tasks),
        rademacher_seeds=parse_csv_ints(args.rademacher_seeds),
        forward_ns=parse_csv_ints(args.forward_ns),
        epsilon=float(args.epsilon),
        fixed_step_norm=float(args.fixed_step_norm),
        batch_size=int(args.batch_size),
        image_subset_size=int(args.image_subset_size),
        digits_subset_size=int(args.digits_subset_size),
        torch_threads=int(args.torch_threads),
        device=str(args.device),
        output_dir=output_dir,
        run_id=run_id,
        run_methodology=not args.skip_methodology_gate,
    )
    summary = run_probe(cfg, command)
    print(json.dumps(json_safe({"summary": str(cfg.output_dir / "summary.json"), "decision": summary["decision"], "gate": summary["gate"]}), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
