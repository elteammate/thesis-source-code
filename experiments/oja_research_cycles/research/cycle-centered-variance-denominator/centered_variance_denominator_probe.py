#!/usr/bin/env python3
"""C60 centered/noise denominator AdamW fast-lane probe.

This is a bounded sklearn-digits and cached-image proxy probe. It tests AdamW
denominator semantics only: raw RMS, exact C-AdamW mask control,
AdaBelief-style residual variance, and centered variance E[g^2] - E[g]^2 with
denominator floors.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import resource
import shlex
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


SCHEMA = "ml-pytorch-experiment-v1"
SOURCE = "C60"
RUN_PREFIX = "C60_centered_variance_denominator"
EPS = 1.0e-12
EARLY_GAIN = 0.03
LOSS_TOL = 0.01
ACC_TOL = -0.005
TASKS = ("digits_mlp", "digits_linear", "digits_scaled_noise_mlp", "mnist_mlp", "fashion_mnist_mlp")
IMAGE_TASKS = {"mnist_mlp", "fashion_mnist_mlp"}
FAMILIES = ("adamw", "cautious_adamw", "adabelief_residual", "centered_variance")
HIGH_FLOOR_FRAC = 0.25
HIGH_COLLAPSE_FRAC = 0.25


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def default_run_id() -> str:
    return f"{RUN_PREFIX}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_cpu_smoke"


def json_safe(value: object) -> object:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


class JsonlLogger:
    def __init__(self, path: Path, run_id: str) -> None:
        self.path = path
        self.run_id = run_id
        self.path.parent.mkdir(parents=True, exist_ok=True)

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


class TinyMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 96, classes: int = 10) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.view(x.shape[0], -1))


class LinearDigits(nn.Module):
    def __init__(self, in_dim: int = 64, classes: int = 10) -> None:
        super().__init__()
        self.head = nn.Linear(in_dim, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x.view(x.shape[0], -1))


@dataclass(frozen=True)
class TaskData:
    name: str
    architecture: str
    in_dim: int
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_eval: torch.Tensor
    y_eval: torch.Tensor
    source: str
    proxy_label: str


@dataclass(frozen=True)
class OptimizerSpec:
    optimizer: str
    method_family: str
    lr: float
    weight_decay: float
    beta1: float
    beta2: float
    eps: float
    denom_floor: float

    @property
    def config_id(self) -> str:
        return (
            f"{self.optimizer}_lr{self.lr:g}_wd{self.weight_decay:g}"
            f"_b1{self.beta1:g}_b2{self.beta2:g}_eps{self.eps:g}_floor{self.denom_floor:g}"
        )

    @property
    def floor_label(self) -> str:
        if self.optimizer in {"centered_variance", "adabelief_residual"}:
            return f"{self.denom_floor:g}"
        return "not_applicable"


@dataclass(frozen=True)
class Config:
    tasks: tuple[str, ...]
    seeds: tuple[int, ...]
    example_budget: int
    eval_every_examples: int
    batch_size: int
    digits_train_size: int
    digits_eval_size: int
    image_train_size: int
    image_eval_size: int
    lrs: tuple[float, ...]
    beta2s: tuple[float, ...]
    epsilons: tuple[float, ...]
    floors: tuple[float, ...]
    weight_decay: float
    beta1: float
    device: str
    torch_threads: int
    output_dir: Path
    report_path: Path
    run_id: str


def parse_csv_floats(text: str) -> tuple[float, ...]:
    vals = tuple(float(part.strip()) for part in text.split(",") if part.strip())
    if not vals:
        raise ValueError("expected at least one float")
    return vals


def parse_csv_ints(text: str) -> tuple[int, ...]:
    vals = tuple(int(part.strip()) for part in text.split(",") if part.strip())
    if not vals:
        raise ValueError("expected at least one integer")
    return vals


def parse_csv_tasks(text: str) -> tuple[str, ...]:
    vals = tuple(part.strip() for part in text.split(",") if part.strip())
    unknown = sorted(set(vals) - set(TASKS))
    if unknown:
        raise ValueError(f"unknown tasks: {unknown}")
    if not vals:
        raise ValueError("expected at least one task")
    return vals


def set_deterministic(seed: int, torch_threads: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(torch_threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def finite_mean(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.mean(vals)) if vals else float("nan")


def finite_std(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.std(vals)) if vals else float("nan")


def finite_percentile(values: Iterable[float], q: float) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.percentile(vals, q)) if vals else float("nan")


def tensor_percentile(x: torch.Tensor, q: float) -> float:
    flat = x.detach().reshape(-1)
    if flat.numel() == 0:
        return float("nan")
    return float(torch.quantile(flat.float(), q / 100.0).item())


def load_digits_base(seed: int, cfg: Config) -> tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]:
    digits = load_digits()
    x = torch.tensor(digits.images, dtype=torch.float32).div_(16.0)
    y = torch.tensor(digits.target, dtype=torch.long)
    eval_n = min(cfg.digits_eval_size, max(1, len(y) // 5))
    train_n = min(cfg.digits_train_size, len(y) - eval_n)
    train_idx, eval_idx = train_test_split(
        np.arange(len(y)),
        train_size=train_n,
        test_size=eval_n,
        stratify=y.numpy(),
        random_state=seed,
    )
    return x, y, train_idx, eval_idx


def image_to_tensor(image: object) -> torch.Tensor:
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[..., 0]
    return torch.from_numpy(arr).div(255.0).reshape(-1)


def load_cached_image_task(task_name: str, seed: int, cfg: Config) -> TaskData:
    from datasets import load_from_disk

    dataset_name = "mnist" if task_name == "mnist_mlp" else "fashion_mnist"
    path = Path("/data/vision") / dataset_name
    ds = load_from_disk(str(path))
    train_ds = ds["train"]
    eval_ds = ds["test"]
    rng = np.random.default_rng(seed + (60_101 if dataset_name == "mnist" else 60_202))
    train_n = min(cfg.image_train_size, len(train_ds))
    eval_n = min(cfg.image_eval_size, len(eval_ds))
    train_idx = rng.choice(len(train_ds), size=train_n, replace=False)
    eval_idx = rng.choice(len(eval_ds), size=eval_n, replace=False)
    x_train = torch.stack([image_to_tensor(train_ds[int(i)]["image"]) for i in train_idx])
    y_train = torch.tensor([int(train_ds[int(i)]["label"]) for i in train_idx], dtype=torch.long)
    x_eval = torch.stack([image_to_tensor(eval_ds[int(i)]["image"]) for i in eval_idx])
    y_eval = torch.tensor([int(eval_ds[int(i)]["label"]) for i in eval_idx], dtype=torch.long)
    return TaskData(
        task_name,
        "tiny_mlp",
        28 * 28,
        x_train,
        y_train,
        x_eval,
        y_eval,
        f"datasets.load_from_disk({path}); deterministic subset by seed",
        f"cached image proxy: {dataset_name} tiny MLP classification",
    )


def load_task(task_name: str, seed: int, cfg: Config) -> TaskData:
    if task_name in IMAGE_TASKS:
        return load_cached_image_task(task_name, seed, cfg)
    x, y, train_idx, eval_idx = load_digits_base(seed, cfg)
    source = "sklearn.datasets.load_digits; stratified train/eval split by seed"
    if task_name == "digits_mlp":
        return TaskData(
            task_name,
            "tiny_mlp",
            64,
            x[train_idx],
            y[train_idx],
            x[eval_idx],
            y[eval_idx],
            source,
            "small proxy: 8x8 sklearn digits MLP classification",
        )
    if task_name == "digits_linear":
        return TaskData(
            task_name,
            "linear",
            64,
            x[train_idx].view(len(train_idx), -1),
            y[train_idx],
            x[eval_idx].view(len(eval_idx), -1),
            y[eval_idx],
            source,
            "small proxy: 8x8 sklearn digits linear classifier",
        )
    if task_name == "digits_scaled_noise_mlp":
        gen = torch.Generator(device="cpu").manual_seed(seed + 60_060)
        flat = x.view(x.shape[0], -1).clone()
        perm = torch.randperm(flat.shape[1], generator=gen)
        scales = torch.logspace(math.log10(0.25), math.log10(4.0), steps=flat.shape[1])
        inv_perm = torch.empty_like(perm)
        inv_perm[perm] = torch.arange(flat.shape[1])
        flat = flat * scales[inv_perm]
        noise = torch.randn(flat.shape, generator=gen, dtype=flat.dtype).mul_(0.035)
        flat = (flat + noise).clamp_(0.0, 4.5)
        return TaskData(
            task_name,
            "tiny_mlp",
            64,
            flat[train_idx],
            y[train_idx],
            flat[eval_idx],
            y[eval_idx],
            f"{source}; deterministic per-feature scale sweep 0.25..4.0 plus N(0,0.035) noise",
            "small proxy: feature-scaled/noisy digits MLP stress",
        )
    raise ValueError(f"unknown task: {task_name}")


def make_model(task: TaskData, device: torch.device) -> nn.Module:
    if task.architecture == "linear":
        return LinearDigits(task.in_dim).to(device)
    if task.architecture == "tiny_mlp":
        return TinyMLP(task.in_dim).to(device)
    raise ValueError(f"unknown architecture: {task.architecture}")


def make_indices(num_examples: int, batch_size: int, seed: int, salt: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed * 1_000_003 + salt)
    return torch.randint(0, num_examples, (batch_size,), generator=gen)


@torch.no_grad()
def evaluate(model: nn.Module, x: torch.Tensor, y: torch.Tensor, batch_size: int = 1024) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    for start in range(0, x.shape[0], batch_size):
        xb = x[start : start + batch_size]
        yb = y[start : start + batch_size]
        logits = model(xb)
        total_loss += float(F.cross_entropy(logits, yb, reduction="sum").item())
        correct += int((logits.argmax(dim=1) == yb).sum().item())
        total += int(yb.numel())
    return float(total_loss / max(total, 1)), float(correct / max(total, 1))


def auc_over_examples(points: list[tuple[int, float]], budget: int) -> float:
    pts = sorted((max(0, min(int(x), budget)), float(y)) for x, y in points if math.isfinite(float(y)))
    if not pts:
        return float("nan")
    if pts[0][0] > 0:
        pts.insert(0, (0, pts[0][1]))
    if pts[-1][0] < budget:
        pts.append((budget, pts[-1][1]))
    area = 0.0
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        if x1 > x0:
            area += 0.5 * (y0 + y1) * (x1 - x0)
    return float(area / max(budget, 1))


def param_count(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


class ProbeOptimizer:
    """Local AdamW-family implementation with denominator instrumentation."""

    def __init__(self, params: Iterable[nn.Parameter], spec: OptimizerSpec) -> None:
        self.params = [p for p in params if p.requires_grad]
        self.spec = spec
        self.step_idx = 0
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    def state_bytes(self) -> int:
        return int(sum((m.numel() * m.element_size()) + (v.numel() * v.element_size()) for m, v in zip(self.m, self.v)))

    def transient_extra_bytes(self) -> int:
        param_bytes = int(sum(p.numel() * p.element_size() for p in self.params))
        if self.spec.optimizer == "cautious_adamw":
            return param_bytes
        if self.spec.optimizer in {"centered_variance", "adabelief_residual"}:
            return param_bytes
        return 0

    @torch.no_grad()
    def cautious_update(self, update: torch.Tensor, grad: torch.Tensor) -> tuple[torch.Tensor, float]:
        mask = update.mul(grad).gt(0)
        keep = int(mask.sum().item())
        if keep == 0:
            return torch.zeros_like(update), 0.0
        scale = float(mask.numel()) / float(keep)
        return update.mul(mask).mul(scale), keep / float(mask.numel())

    @torch.no_grad()
    def step(self) -> dict[str, float]:
        if self.spec.optimizer in {"adamw", "cautious_adamw"}:
            return self._adamw_step(cautious=self.spec.optimizer == "cautious_adamw")
        if self.spec.optimizer == "centered_variance":
            return self._centered_step()
        if self.spec.optimizer == "adabelief_residual":
            return self._adabelief_step()
        raise ValueError(f"unknown optimizer: {self.spec.optimizer}")

    @torch.no_grad()
    def _common_start(self) -> tuple[float, float, float, float, float]:
        self.step_idx += 1
        b1 = self.spec.beta1
        b2 = self.spec.beta2
        b1_corr = max(1.0 - b1**self.step_idx, EPS)
        b2_corr = max(1.0 - b2**self.step_idx, EPS)
        return self.spec.lr, b1, b2, b1_corr, b2_corr

    @torch.no_grad()
    def _adamw_step(self, cautious: bool) -> dict[str, float]:
        lr, b1, b2, b1_corr, b2_corr = self._common_start()
        denom_means: list[float] = []
        denom_mins: list[float] = []
        denom_medians: list[float] = []
        denom_p95s: list[float] = []
        update_abs: list[float] = []
        mask_keeps: list[float] = []
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            grad = p.grad
            if not torch.isfinite(grad).all():
                raise FloatingPointError("nonfinite gradient")
            if self.spec.weight_decay:
                p.mul_(1.0 - lr * self.spec.weight_decay)
            m = self.m[i]
            v = self.v[i]
            m.mul_(b1).add_(grad, alpha=1.0 - b1)
            v.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
            m_hat = m / b1_corr
            v_hat = v / b2_corr
            denom = v_hat.sqrt().add(self.spec.eps)
            update = m_hat / denom
            if cautious:
                update, keep = self.cautious_update(update, grad)
                mask_keeps.append(keep)
            p.add_(update, alpha=-lr)
            denom_means.append(float(denom.mean().item()))
            denom_mins.append(float(denom.min().item()))
            denom_medians.append(tensor_percentile(denom, 50.0))
            denom_p95s.append(tensor_percentile(denom, 95.0))
            update_abs.append(float(update.abs().mean().item()))
        return {
            "lr": lr,
            "denom_mean": finite_mean(denom_means),
            "denom_min": finite_mean(denom_mins),
            "denom_median": finite_mean(denom_medians),
            "denom_p95": finite_mean(denom_p95s),
            "denom_floor_frac": float("nan"),
            "centered_var_mean": float("nan"),
            "centered_var_min": float("nan"),
            "centered_collapse_frac": float("nan"),
            "mask_keep_frac": finite_mean(mask_keeps),
            "update_abs_mean": finite_mean(update_abs),
        }

    @torch.no_grad()
    def _centered_step(self) -> dict[str, float]:
        lr, b1, b2, b1_corr, b2_corr = self._common_start()
        denom_means: list[float] = []
        denom_mins: list[float] = []
        denom_medians: list[float] = []
        denom_p95s: list[float] = []
        floor_fracs: list[float] = []
        centered_means: list[float] = []
        centered_mins: list[float] = []
        collapse_fracs: list[float] = []
        update_abs: list[float] = []
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            grad = p.grad
            if not torch.isfinite(grad).all():
                raise FloatingPointError("nonfinite gradient")
            if self.spec.weight_decay:
                p.mul_(1.0 - lr * self.spec.weight_decay)
            m = self.m[i]
            v = self.v[i]
            m.mul_(b1).add_(grad, alpha=1.0 - b1)
            v.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
            m_hat = m / b1_corr
            v_hat = v / b2_corr
            centered = v_hat - m_hat.square()
            centered_clamped = centered.clamp_min(self.spec.denom_floor)
            denom = centered_clamped.sqrt().add(self.spec.eps)
            update = m_hat / denom
            p.add_(update, alpha=-lr)
            denom_means.append(float(denom.mean().item()))
            denom_mins.append(float(denom.min().item()))
            denom_medians.append(tensor_percentile(denom, 50.0))
            denom_p95s.append(tensor_percentile(denom, 95.0))
            floor_fracs.append(float((centered <= self.spec.denom_floor).float().mean().item()))
            centered_means.append(float(centered.mean().item()))
            centered_mins.append(float(centered.min().item()))
            collapse_fracs.append(float((centered.abs() <= 1.0e-12).float().mean().item()))
            update_abs.append(float(update.abs().mean().item()))
        return {
            "lr": lr,
            "denom_mean": finite_mean(denom_means),
            "denom_min": finite_mean(denom_mins),
            "denom_median": finite_mean(denom_medians),
            "denom_p95": finite_mean(denom_p95s),
            "denom_floor_frac": finite_mean(floor_fracs),
            "centered_var_mean": finite_mean(centered_means),
            "centered_var_min": finite_mean(centered_mins),
            "centered_collapse_frac": finite_mean(collapse_fracs),
            "mask_keep_frac": float("nan"),
            "update_abs_mean": finite_mean(update_abs),
        }

    @torch.no_grad()
    def _adabelief_step(self) -> dict[str, float]:
        lr, b1, b2, b1_corr, b2_corr = self._common_start()
        denom_means: list[float] = []
        denom_mins: list[float] = []
        denom_medians: list[float] = []
        denom_p95s: list[float] = []
        floor_fracs: list[float] = []
        residual_var_means: list[float] = []
        residual_var_mins: list[float] = []
        update_abs: list[float] = []
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            grad = p.grad
            if not torch.isfinite(grad).all():
                raise FloatingPointError("nonfinite gradient")
            if self.spec.weight_decay:
                p.mul_(1.0 - lr * self.spec.weight_decay)
            m = self.m[i]
            v = self.v[i]
            m.mul_(b1).add_(grad, alpha=1.0 - b1)
            residual = grad - m
            v.mul_(b2).addcmul_(residual, residual, value=1.0 - b2)
            m_hat = m / b1_corr
            v_hat = v / b2_corr
            v_clamped = v_hat.clamp_min(self.spec.denom_floor)
            denom = v_clamped.sqrt().add(self.spec.eps)
            update = m_hat / denom
            p.add_(update, alpha=-lr)
            denom_means.append(float(denom.mean().item()))
            denom_mins.append(float(denom.min().item()))
            denom_medians.append(tensor_percentile(denom, 50.0))
            denom_p95s.append(tensor_percentile(denom, 95.0))
            floor_fracs.append(float((v_hat <= self.spec.denom_floor).float().mean().item()))
            residual_var_means.append(float(v_hat.mean().item()))
            residual_var_mins.append(float(v_hat.min().item()))
            update_abs.append(float(update.abs().mean().item()))
        return {
            "lr": lr,
            "denom_mean": finite_mean(denom_means),
            "denom_min": finite_mean(denom_mins),
            "denom_median": finite_mean(denom_medians),
            "denom_p95": finite_mean(denom_p95s),
            "denom_floor_frac": finite_mean(floor_fracs),
            "centered_var_mean": finite_mean(residual_var_means),
            "centered_var_min": finite_mean(residual_var_mins),
            "centered_collapse_frac": float("nan"),
            "mask_keep_frac": float("nan"),
            "update_abs_mean": finite_mean(update_abs),
        }


def make_specs(cfg: Config) -> list[OptimizerSpec]:
    specs: list[OptimizerSpec] = []
    for lr in cfg.lrs:
        for beta2 in cfg.beta2s:
            for eps in cfg.epsilons:
                specs.append(OptimizerSpec("adamw", "adamw", lr, cfg.weight_decay, cfg.beta1, beta2, eps, 0.0))
                specs.append(OptimizerSpec("cautious_adamw", "cautious_adamw", lr, cfg.weight_decay, cfg.beta1, beta2, eps, 0.0))
                for floor in cfg.floors:
                    specs.append(OptimizerSpec("adabelief_residual", "adabelief_residual", lr, cfg.weight_decay, cfg.beta1, beta2, eps, floor))
                    specs.append(OptimizerSpec("centered_variance", "centered_variance", lr, cfg.weight_decay, cfg.beta1, beta2, eps, floor))
    return specs


def run_one(task: TaskData, seed: int, spec: OptimizerSpec, cfg: Config, logger: JsonlLogger) -> tuple[dict[str, object], list[dict[str, object]]]:
    set_deterministic(seed, cfg.torch_threads)
    device = torch.device(cfg.device)
    x_train = task.x_train.to(device)
    y_train = task.y_train.to(device)
    x_eval = task.x_eval.to(device)
    y_eval = task.y_eval.to(device)
    model = make_model(task, device)
    optimizer = ProbeOptimizer(model.parameters(), spec)
    step_budget = math.ceil(cfg.example_budget / cfg.batch_size)
    batches = [make_indices(x_train.shape[0], cfg.batch_size, seed, 10_000 + step) for step in range(step_budget + 2)]

    logger.write(
        "run_start",
        "setup",
        0,
        "starting",
        config={
            "task": task.name,
            "proxy_label": task.proxy_label,
            "seed": seed,
            "optimizer": spec.optimizer,
            "config_id": spec.config_id,
            "device": cfg.device,
            "example_budget": cfg.example_budget,
            "batch_size": cfg.batch_size,
        },
    )

    examples_seen = 0
    step = 0
    next_eval = 0
    eval_points: list[tuple[int, float]] = []
    curve_rows: list[dict[str, object]] = []
    denom_means: list[float] = []
    denom_mins: list[float] = []
    denom_medians: list[float] = []
    denom_p95s: list[float] = []
    floor_fracs: list[float] = []
    centered_means: list[float] = []
    centered_mins: list[float] = []
    collapse_fracs: list[float] = []
    mask_keeps: list[float] = []
    update_abs: list[float] = []
    nonfinite_count = 0
    started = time.perf_counter()

    while examples_seen < cfg.example_budget:
        if examples_seen >= next_eval:
            eval_loss, eval_acc = evaluate(model, x_eval, y_eval)
            eval_points.append((examples_seen, eval_loss))
            curve_rows.append(
                {
                    "task": task.name,
                    "seed": seed,
                    "optimizer": spec.optimizer,
                    "method_family": spec.method_family,
                    "config_id": spec.config_id,
                    "examples_seen": examples_seen,
                    "step": step,
                    "eval_loss": eval_loss,
                    "eval_acc": eval_acc,
                    "denom_mean": finite_mean(denom_means),
                    "denom_min": finite_mean(denom_mins),
                    "denom_median": finite_mean(denom_medians),
                    "denom_p95": finite_mean(denom_p95s),
                    "denom_floor_frac": finite_mean(floor_fracs),
                    "centered_collapse_frac": finite_mean(collapse_fracs),
                }
            )
            next_eval += cfg.eval_every_examples
            if not math.isfinite(eval_loss):
                nonfinite_count += 1
                break

        batch_size = min(cfg.batch_size, cfg.example_budget - examples_seen)
        idx = batches[step][:batch_size].to(device)
        optimizer.zero_grad()
        model.train()
        loss = F.cross_entropy(model(x_train[idx]), y_train[idx])
        if not torch.isfinite(loss):
            nonfinite_count += 1
            break
        loss.backward()
        try:
            info = optimizer.step()
        except FloatingPointError:
            nonfinite_count += 1
            break
        denom_means.append(float(info["denom_mean"]))
        denom_mins.append(float(info["denom_min"]))
        denom_medians.append(float(info["denom_median"]))
        denom_p95s.append(float(info["denom_p95"]))
        floor_fracs.append(float(info["denom_floor_frac"]))
        centered_means.append(float(info["centered_var_mean"]))
        centered_mins.append(float(info["centered_var_min"]))
        collapse_fracs.append(float(info["centered_collapse_frac"]))
        mask_keeps.append(float(info["mask_keep_frac"]))
        update_abs.append(float(info["update_abs_mean"]))
        examples_seen += int(batch_size)
        step += 1

    final_loss, final_acc = evaluate(model, x_eval, y_eval)
    if not eval_points or eval_points[-1][0] != examples_seen:
        eval_points.append((examples_seen, final_loss))
        curve_rows.append(
            {
                "task": task.name,
                "seed": seed,
                "optimizer": spec.optimizer,
                "method_family": spec.method_family,
                "config_id": spec.config_id,
                "examples_seen": examples_seen,
                "step": step,
                "eval_loss": final_loss,
                "eval_acc": final_acc,
                "denom_mean": finite_mean(denom_means),
                "denom_min": finite_mean(denom_mins),
                "denom_median": finite_mean(denom_medians),
                "denom_p95": finite_mean(denom_p95s),
                "denom_floor_frac": finite_mean(floor_fracs),
                "centered_collapse_frac": finite_mean(collapse_fracs),
            }
        )
    if not math.isfinite(final_loss):
        nonfinite_count += 1

    wall = time.perf_counter() - started
    param_bytes = param_count(model) * 4
    grad_bytes = param_count(model) * 4
    persistent_bytes = optimizer.state_bytes()
    transient_upper = persistent_bytes + grad_bytes + optimizer.transient_extra_bytes()
    peak_gpu_mb = float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0
    summary = {
        "run_id": cfg.run_id,
        "task": task.name,
        "proxy_label": task.proxy_label,
        "seed": seed,
        "optimizer": spec.optimizer,
        "method_family": spec.method_family,
        "method_identity": spec.method_family,
        "config_id": spec.config_id,
        "lr": spec.lr,
        "weight_decay": spec.weight_decay,
        "beta1": spec.beta1,
        "beta2": spec.beta2,
        "eps": spec.eps,
        "denom_floor": spec.denom_floor,
        "floor_label": spec.floor_label,
        "example_budget": cfg.example_budget,
        "examples_seen": examples_seen,
        "steps_completed": step,
        "early_loss_auc": auc_over_examples(eval_points, cfg.example_budget),
        "final_loss": final_loss,
        "final_acc": final_acc,
        "denom_mean": finite_mean(denom_means),
        "denom_min": finite_mean(denom_mins),
        "denom_median": finite_mean(denom_medians),
        "denom_p95": finite_mean(denom_p95s),
        "denom_floor_frac": finite_mean(floor_fracs),
        "centered_or_residual_var_mean": finite_mean(centered_means),
        "centered_or_residual_var_min": finite_mean(centered_mins),
        "centered_collapse_frac": finite_mean(collapse_fracs),
        "mask_keep_frac_mean": finite_mean(mask_keeps),
        "update_abs_mean": finite_mean(update_abs),
        "wall_time_sec": wall,
        "examples_per_sec": examples_seen / max(wall, EPS),
        "nonfinite_count": nonfinite_count,
        "state_bytes_persistent": persistent_bytes,
        "state_bytes_transient_upper": transient_upper,
        "param_bytes": param_bytes,
        "grad_bytes": grad_bytes,
        "total_train_bytes_upper": param_bytes + transient_upper,
        "peak_gpu_mem_mb": peak_gpu_mb,
        "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "source": task.source,
    }
    logger.write(
        "eval",
        "eval",
        step,
        "ok" if nonfinite_count == 0 else "warning",
        metrics={
            "final_loss": final_loss,
            "final_acc": final_acc,
            "early_loss_auc": summary["early_loss_auc"],
            "denom_mean": summary["denom_mean"],
            "denom_floor_frac": summary["denom_floor_frac"],
            "centered_collapse_frac": summary["centered_collapse_frac"],
            "wall_time_sec": wall,
            "examples_seen": examples_seen,
            "nonfinite_count": nonfinite_count,
        },
    )
    return summary, curve_rows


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


def aggregate(rows: list[dict[str, object]]) -> tuple[list[dict[str, object]], dict[tuple[str, str], dict[str, object]]]:
    grouped: dict[tuple[str, str, str], list[dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault((str(row["task"]), str(row["method_family"]), str(row["config_id"])), []).append(row)

    by_config: list[dict[str, object]] = []
    for (task, family, config_id), rs in sorted(grouped.items()):
        first = rs[0]
        by_config.append(
            {
                "source": SOURCE,
                "task": task,
                "proxy_label": first["proxy_label"],
                "method_family": family,
                "optimizer": first["optimizer"],
                "method_identity": first["method_identity"],
                "config_id": config_id,
                "lr": first["lr"],
                "weight_decay": first["weight_decay"],
                "beta1": first["beta1"],
                "beta2": first["beta2"],
                "eps": first["eps"],
                "denom_floor": first["denom_floor"],
                "floor_label": first["floor_label"],
                "n": len(rs),
                "early_loss_auc_mean": finite_mean(float(r["early_loss_auc"]) for r in rs),
                "early_loss_auc_std": finite_std(float(r["early_loss_auc"]) for r in rs),
                "final_loss_mean": finite_mean(float(r["final_loss"]) for r in rs),
                "final_loss_std": finite_std(float(r["final_loss"]) for r in rs),
                "final_acc_mean": finite_mean(float(r["final_acc"]) for r in rs),
                "final_acc_std": finite_std(float(r["final_acc"]) for r in rs),
                "denom_mean": finite_mean(float(r["denom_mean"]) for r in rs),
                "denom_min": finite_mean(float(r["denom_min"]) for r in rs),
                "denom_median": finite_mean(float(r["denom_median"]) for r in rs),
                "denom_p95": finite_mean(float(r["denom_p95"]) for r in rs),
                "denom_floor_frac": finite_mean(float(r["denom_floor_frac"]) for r in rs),
                "centered_or_residual_var_mean": finite_mean(float(r["centered_or_residual_var_mean"]) for r in rs),
                "centered_or_residual_var_min": finite_mean(float(r["centered_or_residual_var_min"]) for r in rs),
                "centered_collapse_frac": finite_mean(float(r["centered_collapse_frac"]) for r in rs),
                "mask_keep_frac_mean": finite_mean(float(r["mask_keep_frac_mean"]) for r in rs),
                "update_abs_mean": finite_mean(float(r["update_abs_mean"]) for r in rs),
                "wall_time_sec_mean": finite_mean(float(r["wall_time_sec"]) for r in rs),
                "wall_time_sec_sum": sum(float(r["wall_time_sec"]) for r in rs),
                "examples_per_sec_mean": finite_mean(float(r["examples_per_sec"]) for r in rs),
                "nonfinite_count": sum(int(r["nonfinite_count"]) for r in rs),
                "state_bytes_persistent": int(first["state_bytes_persistent"]),
                "state_bytes_transient_upper": int(first["state_bytes_transient_upper"]),
                "total_train_bytes_upper": int(first["total_train_bytes_upper"]),
                "peak_gpu_mem_mb_mean": finite_mean(float(r["peak_gpu_mem_mb"]) for r in rs),
                "max_rss_mb_mean": finite_mean(float(r["max_rss_mb"]) for r in rs),
            }
        )

    best: dict[tuple[str, str], dict[str, object]] = {}
    for row in by_config:
        key = (str(row["task"]), str(row["method_family"]))
        rank = (
            int(row["nonfinite_count"]),
            float(row["early_loss_auc_mean"]),
            float(row["final_loss_mean"]),
            -float(row["final_acc_mean"]),
        )
        prior = best.get(key)
        if prior is None:
            best[key] = row
            continue
        prior_rank = (
            int(prior["nonfinite_count"]),
            float(prior["early_loss_auc_mean"]),
            float(prior["final_loss_mean"]),
            -float(prior["final_acc_mean"]),
        )
        if rank < prior_rank:
            best[key] = row
    return by_config, best


def tuning_budgets(specs: list[OptimizerSpec]) -> dict[str, int]:
    budgets: dict[str, set[str]] = {}
    for spec in specs:
        budgets.setdefault(spec.method_family, set()).add(spec.config_id)
    return {family: len(configs) for family, configs in sorted(budgets.items())}


def compare(candidate: dict[str, object], ref: dict[str, object]) -> dict[str, object]:
    cand_auc = float(candidate["early_loss_auc_mean"])
    ref_auc = float(ref["early_loss_auc_mean"])
    cand_loss = float(candidate["final_loss_mean"])
    ref_loss = float(ref["final_loss_mean"])
    cand_acc = float(candidate["final_acc_mean"])
    ref_acc = float(ref["final_acc_mean"])
    early_gain = (ref_auc - cand_auc) / max(abs(ref_auc), EPS)
    loss_harm = (cand_loss - ref_loss) / max(abs(ref_loss), EPS)
    acc_delta = cand_acc - ref_acc
    return {
        "early_gain_frac": early_gain,
        "loss_harm_frac": loss_harm,
        "acc_delta": acc_delta,
        "early_ok": early_gain >= EARLY_GAIN,
        "loss_ok": loss_harm <= LOSS_TOL,
        "acc_ok": acc_delta >= ACC_TOL,
        "nonfinite_ok": int(candidate["nonfinite_count"]) == 0,
    }


def gate_rows(best: dict[tuple[str, str], dict[str, object]], budgets: dict[str, int]) -> tuple[list[dict[str, object]], dict[str, object]]:
    rows: list[dict[str, object]] = []
    passed_tasks: list[str] = []
    task_names = sorted({key[0] for key in best})
    image_followup = len(task_names) == 1 and task_names[0] in IMAGE_TASKS
    for task in task_names:
        adamw = best[(task, "adamw")]
        cadamw = best[(task, "cautious_adamw")]
        belief = best[(task, "adabelief_residual")]
        centered = best[(task, "centered_variance")]
        vs_adamw = compare(centered, adamw)
        vs_belief = compare(centered, belief)
        vs_cadamw = compare(centered, cadamw)
        floor_frac = float(centered["denom_floor_frac"]) if math.isfinite(float(centered["denom_floor_frac"])) else 0.0
        collapse_frac = float(centered["centered_collapse_frac"]) if math.isfinite(float(centered["centered_collapse_frac"])) else 0.0
        floor_threshold = HIGH_FLOOR_FRAC if image_followup else 0.50
        collapse_threshold = HIGH_COLLAPSE_FRAC if image_followup else 0.50
        not_floor_explained = floor_frac < floor_threshold
        not_residual_explained = float(vs_belief["early_gain_frac"]) > (0.0 if image_followup else 0.005)
        not_collapsed = collapse_frac < collapse_threshold
        task_pass = bool(
            vs_adamw["early_ok"]
            and vs_adamw["loss_ok"]
            and vs_adamw["acc_ok"]
            and vs_adamw["nonfinite_ok"]
            and not_residual_explained
            and not_floor_explained
            and not_collapsed
        )
        if task_pass:
            passed_tasks.append(task)
        rows.append(
            {
                "source": SOURCE,
                "task": task,
                "centered_config_id": centered["config_id"],
                "centered_early_loss_auc": centered["early_loss_auc_mean"],
                "centered_final_loss": centered["final_loss_mean"],
                "centered_final_acc": centered["final_acc_mean"],
                "centered_denom_floor_frac": centered["denom_floor_frac"],
                "centered_collapse_frac": centered["centered_collapse_frac"],
                "centered_denom_min": centered["denom_min"],
                "centered_denom_median": centered["denom_median"],
                "centered_denom_p95": centered["denom_p95"],
                "centered_state_bytes": centered["state_bytes_persistent"],
                "adamw_config_id": adamw["config_id"],
                "adamw_early_loss_auc": adamw["early_loss_auc_mean"],
                "adamw_final_loss": adamw["final_loss_mean"],
                "adamw_final_acc": adamw["final_acc_mean"],
                "adamw_state_bytes": adamw["state_bytes_persistent"],
                "cadamw_config_id": cadamw["config_id"],
                "cadamw_early_loss_auc": cadamw["early_loss_auc_mean"],
                "cadamw_final_loss": cadamw["final_loss_mean"],
                "cadamw_final_acc": cadamw["final_acc_mean"],
                "cadamw_mask_keep_frac_mean": cadamw["mask_keep_frac_mean"],
                "belief_config_id": belief["config_id"],
                "belief_early_loss_auc": belief["early_loss_auc_mean"],
                "belief_final_loss": belief["final_loss_mean"],
                "belief_final_acc": belief["final_acc_mean"],
                "early_gain_vs_adamw_frac": vs_adamw["early_gain_frac"],
                "final_loss_harm_vs_adamw_frac": vs_adamw["loss_harm_frac"],
                "final_acc_delta_vs_adamw_pp": float(vs_adamw["acc_delta"]) * 100.0,
                "early_gain_vs_adabelief_frac": vs_belief["early_gain_frac"],
                "early_gain_vs_cadamw_frac": vs_cadamw["early_gain_frac"],
                "beats_adamw_gate": bool(vs_adamw["early_ok"] and vs_adamw["loss_ok"] and vs_adamw["acc_ok"] and vs_adamw["nonfinite_ok"]),
                "not_explained_by_adabelief": not_residual_explained,
                "not_explained_by_floor": not_floor_explained,
                "not_collapsed_to_floor": not_collapsed,
                "high_floor_or_collapse": bool(not not_floor_explained or not not_collapsed),
                "image_single_cell_strict_gate": image_followup,
                "task_pass": task_pass,
            }
        )
    if image_followup:
        decision = "continue_or_promote_followup" if len(passed_tasks) == 1 else "stop_archive_or_narrow_revision"
    else:
        decision = "continue_or_promote_followup" if len(passed_tasks) >= 2 else "stop_archive_or_narrow_revision"
    gate = {
        "decision": decision,
        "passed_tasks": passed_tasks,
        "tasks": task_names,
        "budgets": budgets,
        "image_single_cell_strict_gate": image_followup,
        "high_floor_frac_threshold": HIGH_FLOOR_FRAC if image_followup else 0.50,
        "high_collapse_frac_threshold": HIGH_COLLAPSE_FRAC if image_followup else 0.50,
        "gate_rule": (
            "Continue only if centered denominator beats tuned AdamW by >=3% early-loss AUC on >=2/3 tasks, "
            "final loss within 1%, accuracy within 0.5 pp, and the result is not explained by AdaBelief/residual "
            "variance or epsilon/floor tuning. For a single cached-image follow-up, stop if AdaBelief matches/beats "
            "centered or if the best centered row has high floor/collapse behavior."
        ),
    }
    return rows, gate


def seed_pairs(rows: list[dict[str, object]], gates: list[dict[str, object]], ref_name: str) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for gate in gates:
        task = str(gate["task"])
        cand_cfg = str(gate["centered_config_id"])
        if ref_name == "adamw":
            ref_cfg = str(gate["adamw_config_id"])
        elif ref_name == "adabelief_residual":
            ref_cfg = str(gate["belief_config_id"])
        elif ref_name == "cautious_adamw":
            ref_cfg = str(gate["cadamw_config_id"])
        else:
            raise ValueError(ref_name)
        cand_rows = {int(r["seed"]): r for r in rows if str(r["task"]) == task and str(r["config_id"]) == cand_cfg}
        ref_rows = {int(r["seed"]): r for r in rows if str(r["task"]) == task and str(r["config_id"]) == ref_cfg}
        loss_signs: list[str] = []
        acc_signs: list[str] = []
        auc_signs: list[str] = []
        for seed in sorted(set(cand_rows) & set(ref_rows)):
            c = cand_rows[seed]
            r = ref_rows[seed]
            loss_delta = float(c["final_loss"]) - float(r["final_loss"])
            acc_delta = float(c["final_acc"]) - float(r["final_acc"])
            auc_delta = float(c["early_loss_auc"]) - float(r["early_loss_auc"])
            loss_signs.append("-" if loss_delta < 0 else "+" if loss_delta > 0 else "0")
            acc_signs.append("+" if acc_delta > 0 else "-" if acc_delta < 0 else "0")
            auc_signs.append("-" if auc_delta < 0 else "+" if auc_delta > 0 else "0")
            out.append(
                {
                    "source": SOURCE,
                    "task": task,
                    "seed": seed,
                    "optimizer": "centered_variance",
                    "candidate_config_id": cand_cfg,
                    "ref_optimizer": ref_name,
                    "ref_config_id": ref_cfg,
                    "final_loss_delta": loss_delta,
                    "final_acc_delta_pp": acc_delta * 100.0,
                    "early_auc_delta_frac": auc_delta / max(abs(float(r["early_loss_auc"])), EPS),
                }
            )
        out.append(
            {
                "source": SOURCE,
                "task": task,
                "seed": f"signs_vs_{ref_name}",
                "optimizer": "centered_variance",
                "candidate_config_id": cand_cfg,
                "ref_optimizer": ref_name,
                "ref_config_id": ref_cfg,
                "final_loss_delta": "".join(loss_signs),
                "final_acc_delta_pp": "".join(acc_signs),
                "early_auc_delta_frac": "".join(auc_signs),
            }
        )
    return out


def normalized_rows(best: dict[tuple[str, str], dict[str, object]], gates: list[dict[str, object]]) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    gate_by_task = {str(g["task"]): g for g in gates}
    for task in sorted({key[0] for key in best}):
        adamw = best[(task, "adamw")]
        gate = gate_by_task[task]
        for family in FAMILIES:
            row = best[(task, family)]
            comp = compare(row, adamw)
            out.append(
                {
                    "source": SOURCE,
                    "task": task,
                    "method_family": family,
                    "optimizer": row["optimizer"],
                    "method_identity": row["method_identity"],
                    "config_id": row["config_id"],
                    "reference_optimizer": "adamw",
                    "reference_config_id": adamw["config_id"],
                    "early_loss_auc": row["early_loss_auc_mean"],
                    "final_loss": row["final_loss_mean"],
                    "final_acc": row["final_acc_mean"],
                    "early_loss_auc_delta_frac_vs_adamw": comp["early_gain_frac"],
                    "final_loss_harm_frac_vs_adamw": comp["loss_harm_frac"],
                    "final_acc_delta_pp_vs_adamw": float(comp["acc_delta"]) * 100.0,
                    "denom_min": row["denom_min"],
                    "denom_median": row["denom_median"],
                    "denom_p95": row["denom_p95"],
                    "denom_floor_frac": row["denom_floor_frac"],
                    "centered_collapse_frac": row["centered_collapse_frac"],
                    "state_bytes_persistent": row["state_bytes_persistent"],
                    "state_bytes_transient_upper": row["state_bytes_transient_upper"],
                    "wall_time_sec_mean": row["wall_time_sec_mean"],
                    "nonfinite_count": row["nonfinite_count"],
                    "proxy_label": row["proxy_label"],
                    "is_proxy": "true",
                    "proxy_target": "cached image smoke; not a broad benchmark" if task in IMAGE_TASKS else "sklearn digits CPU smoke; not a broad benchmark",
                    "gate_decision": gate["task_pass"] if family == "centered_variance" else "",
                }
            )
    return out


def denominator_diagnostics(rows: list[dict[str, object]], best: dict[tuple[str, str], dict[str, object]]) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for (task, family), best_row in sorted(best.items()):
        method_rows = [r for r in rows if str(r["task"]) == task and str(r["method_family"]) == family]
        out.append(
            {
                "source": SOURCE,
                "task": task,
                "method_family": family,
                "best_config_id": best_row["config_id"],
                "best_denom_mean": best_row["denom_mean"],
                "best_denom_min": best_row["denom_min"],
                "best_denom_median": best_row["denom_median"],
                "best_denom_p95": best_row["denom_p95"],
                "best_denom_floor_frac": best_row["denom_floor_frac"],
                "best_centered_or_residual_var_mean": best_row["centered_or_residual_var_mean"],
                "best_centered_or_residual_var_min": best_row["centered_or_residual_var_min"],
                "best_centered_collapse_frac": best_row["centered_collapse_frac"],
                "best_near_zero_or_collapse_flag": bool(
                    math.isfinite(float(best_row["centered_collapse_frac"]))
                    and float(best_row["centered_collapse_frac"]) >= HIGH_COLLAPSE_FRAC
                ),
                "best_high_floor_flag": bool(
                    math.isfinite(float(best_row["denom_floor_frac"]))
                    and float(best_row["denom_floor_frac"]) >= HIGH_FLOOR_FRAC
                ),
                "best_update_abs_mean": best_row["update_abs_mean"],
                "all_config_denom_min": finite_percentile((float(r["denom_min"]) for r in method_rows), 0.0),
                "all_config_denom_median": finite_percentile((float(r["denom_median"]) for r in method_rows), 50.0),
                "all_config_denom_p95": finite_percentile((float(r["denom_p95"]) for r in method_rows), 95.0),
                "all_config_floor_frac_mean": finite_mean(float(r["denom_floor_frac"]) for r in method_rows),
                "all_config_collapse_frac_mean": finite_mean(float(r["centered_collapse_frac"]) for r in method_rows),
                "all_config_nonfinite_count": sum(int(r["nonfinite_count"]) for r in method_rows),
            }
        )
    return out


def run_equation_smoke(output_dir: Path, run_id: str) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    checks: list[dict[str, object]] = []

    p = nn.Parameter(torch.tensor([10.0, -10.0], dtype=torch.float64))
    p.grad = torch.tensor([2.0, 4.0], dtype=torch.float64)
    raw = ProbeOptimizer([p], OptimizerSpec("adamw", "adamw", 0.0, 0.0, 0.5, 0.5, 1.0e-8, 0.0))
    raw.step()
    raw_denom = (raw.v[0] / 0.5).sqrt().add(1.0e-8)
    checks.append(
        {
            "check": "raw_adamw_denominator",
            "status": "pass" if torch.allclose(raw_denom, torch.tensor([2.0, 4.0], dtype=torch.float64).add(1.0e-8)) else "fail",
            "observed": raw_denom.detach().cpu().tolist(),
            "expected": [2.00000001, 4.00000001],
        }
    )

    p2 = nn.Parameter(torch.tensor([10.0, -10.0], dtype=torch.float64))
    p2.grad = torch.tensor([2.0, 4.0], dtype=torch.float64)
    centered = ProbeOptimizer([p2], OptimizerSpec("centered_variance", "centered_variance", 0.0, 0.0, 0.5, 0.5, 1.0e-8, 1.0e-4))
    info_centered = centered.step()
    centered_raw = centered.v[0] / 0.5 - (centered.m[0] / 0.5).square()
    centered_denom = centered_raw.clamp_min(1.0e-4).sqrt().add(1.0e-8)
    checks.append(
        {
            "check": "centered_variance_clamp_floor",
            "status": "pass"
            if torch.allclose(centered_raw, torch.zeros_like(centered_raw)) and torch.allclose(centered_denom, torch.full_like(centered_denom, 0.01000001))
            else "fail",
            "observed_centered_raw": centered_raw.detach().cpu().tolist(),
            "observed_denom": centered_denom.detach().cpu().tolist(),
            "floor_frac": info_centered["denom_floor_frac"],
        }
    )

    p3 = nn.Parameter(torch.tensor([10.0, -10.0], dtype=torch.float64))
    p3.grad = torch.tensor([2.0, 4.0], dtype=torch.float64)
    belief = ProbeOptimizer([p3], OptimizerSpec("adabelief_residual", "adabelief_residual", 0.0, 0.0, 0.5, 0.5, 1.0e-8, 0.0))
    belief.step()
    belief_denom = (belief.v[0] / 0.5).sqrt().add(1.0e-8)
    checks.append(
        {
            "check": "adabelief_residual_denominator",
            "status": "pass" if torch.allclose(belief_denom, torch.tensor([1.0, 2.0], dtype=torch.float64).add(1.0e-8)) else "fail",
            "observed": belief_denom.detach().cpu().tolist(),
            "expected": [1.00000001, 2.00000001],
        }
    )

    p4 = nn.Parameter(torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64))
    cadamw = ProbeOptimizer([p4], OptimizerSpec("cautious_adamw", "cautious_adamw", 0.0, 0.0, 0.5, 0.5, 1.0e-8, 0.0))
    masked, keep = cadamw.cautious_update(torch.tensor([1.0, -2.0, 3.0], dtype=torch.float64), torch.tensor([1.0, 1.0, -1.0], dtype=torch.float64))
    checks.append(
        {
            "check": "exact_cadamw_coordinate_mask_path",
            "status": "pass" if torch.allclose(masked, torch.tensor([3.0, 0.0, 0.0], dtype=torch.float64)) and abs(keep - 1.0 / 3.0) < 1.0e-12 else "fail",
            "observed_masked_update": masked.detach().cpu().tolist(),
            "observed_keep_frac": keep,
        }
    )

    state_bytes_ok = raw.state_bytes() == 32
    checks.append({"check": "state_byte_accounting_float64_two_slots", "status": "pass" if state_bytes_ok else "fail", "observed": raw.state_bytes(), "expected": 32})

    p5 = nn.Parameter(torch.tensor([1.0], dtype=torch.float32))
    p5.grad = torch.tensor([float("nan")], dtype=torch.float32)
    nonfinite_ok = False
    try:
        ProbeOptimizer([p5], OptimizerSpec("adamw", "adamw", 0.0, 0.0, 0.9, 0.999, 1.0e-8, 0.0)).step()
    except FloatingPointError:
        nonfinite_ok = True
    checks.append({"check": "nonfinite_gradient_raises", "status": "pass" if nonfinite_ok else "fail"})

    status = "pass" if all(row["status"] == "pass" for row in checks) else "fail"
    result = {"run_id": run_id, "status": status, "checks": checks, "created_at": utc_now()}
    (output_dir / "equation_smoke.json").write_text(json.dumps(json_safe(result), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    write_csv(output_dir / "equation_smoke.csv", checks)
    if status != "pass":
        raise AssertionError(f"equation smoke failed: {result}")
    return result


def write_run_report(
    path: Path,
    cfg: Config,
    artifacts: dict[str, str],
    gate: dict[str, object],
    gates: list[dict[str, object]],
    norm_rows: list[dict[str, object]],
    equation: dict[str, object],
    total_wall: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image_tasks = [task for task in cfg.tasks if task in IMAGE_TASKS]
    scope = (
        "Cheap cached-image follow-up smoke. This tests one tiny MLP image cell with the same denominator semantics and stricter floor/AdaBelief stop rules."
        if image_tasks
        else "Cheap CPU-first sklearn-digits proxy only. This tests denominator semantics for raw AdamW, exact C-AdamW, AdaBelief-style residual variance, and centered variance `E[g^2] - E[g]^2` with floor sweeps. It is not a broad benchmark or convergence claim."
    )
    run_command = (
        f"uv run python {Path(__file__)} "
        f"--output-dir {shlex.quote(str(cfg.output_dir))} "
        f"--report-path {shlex.quote(str(cfg.report_path))} "
        f"--run-id {shlex.quote(cfg.run_id)} "
        f"--tasks {shlex.quote(','.join(cfg.tasks))} "
        f"--seeds {shlex.quote(','.join(str(s) for s in cfg.seeds))} "
        f"--example-budget {cfg.example_budget} "
        f"--eval-every-examples {cfg.eval_every_examples} "
        f"--batch-size {cfg.batch_size} "
        f"--digits-train-size {cfg.digits_train_size} "
        f"--digits-eval-size {cfg.digits_eval_size} "
        f"--image-train-size {cfg.image_train_size} "
        f"--image-eval-size {cfg.image_eval_size} "
        f"--lrs {shlex.quote(','.join(f'{v:g}' for v in cfg.lrs))} "
        f"--beta2s {shlex.quote(','.join(f'{v:g}' for v in cfg.beta2s))} "
        f"--epsilons {shlex.quote(','.join(f'{v:g}' for v in cfg.epsilons))} "
        f"--floors {shlex.quote(','.join(f'{v:g}' for v in cfg.floors))} "
        f"--weight-decay {cfg.weight_decay:g} --beta1 {cfg.beta1:g} "
        f"--device {shlex.quote(cfg.device)} --torch-threads {cfg.torch_threads}"
    )
    lines = [
        f"# C60 Centered-Variance/SNR Denominator AdamW",
        "",
        f"Run ID: `{cfg.run_id}`",
        f"Created: `{utc_now()}`",
        "",
        "## Scope",
        "",
        scope,
        "",
        "Prior digits gate: `C60_centered_variance_denominator_20260501T0543Z_cpu_smoke` was positive on 3/3 sklearn-digits proxy tasks, but best centered rows used nontrivial floor/collapse behavior: floor fractions `0.197`, `0.423`, `0.387`; collapse fractions `0.103`, `0.180`, `0.133`. This image follow-up is a stricter continuation check, not a benchmark.",
        "",
        "## Commands",
        "",
        "```bash",
        f"uv run python -m py_compile {Path(__file__)}",
        f"uv run python {Path(__file__)} --equation-smoke-only --output-dir {cfg.output_dir} --run-id {cfg.run_id}",
        run_command,
        "```",
        "",
        "## Equation Smoke",
        "",
        f"Status: `{equation['status']}`. Covered raw AdamW denominator, centered variance clamp/floor, AdaBelief residual denominator, exact C-AdamW coordinate mask path, state byte accounting, and nonfinite gradient handling.",
        "",
        "## Gate Decision",
        "",
        f"Decision: `{gate['decision']}`",
        f"Image cell used: `{','.join(image_tasks) if image_tasks else 'none'}`",
        f"Passed tasks: `{','.join(gate['passed_tasks']) if gate['passed_tasks'] else 'none'}`",
        "",
        "| task | centered early gain vs AdamW | centered gain vs AdaBelief | loss harm vs AdamW | acc delta pp | denom min | denom median | denom p95 | floor frac | collapse frac | high floor/collapse | task pass |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in gates:
        lines.append(
            "| {task} | {gain:.4f} | {belief:.4f} | {loss:.4f} | {acc:.3f} | {dmin:.6g} | {dmed:.6g} | {dp95:.6g} | {floor:.3f} | {collapse:.3f} | {high} | {passed} |".format(
                task=row["task"],
                gain=float(row["early_gain_vs_adamw_frac"]),
                belief=float(row["early_gain_vs_adabelief_frac"]),
                loss=float(row["final_loss_harm_vs_adamw_frac"]),
                acc=float(row["final_acc_delta_vs_adamw_pp"]),
                dmin=float(row["centered_denom_min"]),
                dmed=float(row["centered_denom_median"]),
                dp95=float(row["centered_denom_p95"]),
                floor=float(row["centered_denom_floor_frac"]) if str(row["centered_denom_floor_frac"]) else float("nan"),
                collapse=float(row["centered_collapse_frac"]) if str(row["centered_collapse_frac"]) else float("nan"),
                high=row["high_floor_or_collapse"],
                passed=row["task_pass"],
            )
        )
    lines.extend(
        [
            "",
            "Gate rule: continue only if centered denominator beats tuned AdamW by >=3% early-loss AUC, keeps final loss within 1% and accuracy within 0.5 pp, and is not explained by AdaBelief/residual variance or epsilon/floor tuning. For the single cached-image follow-up, AdaBelief match/beat or high floor/collapse forces stop.",
            "",
            "## Methodology Notes",
            "",
            f"Tasks: `{','.join(cfg.tasks)}`; seeds: `{','.join(str(s) for s in cfg.seeds)}`; example budget: `{cfg.example_budget}`; eval every `{cfg.eval_every_examples}` examples; CPU threads: `{cfg.torch_threads}`.",
            f"Tuning budgets: `{json.dumps(gate['budgets'], sort_keys=True)}`.",
            "AdamW and exact C-AdamW use the same LR/beta2/epsilon grid. Centered variance and AdaBelief residual add the same denominator-floor sweep for floor ablations.",
            "Rows include normalized aggregate metrics, paired seed sidecars, final loss + accuracy gates, state bytes, wall time, and denominator diagnostics.",
            "",
            "## State And Runtime",
            "",
            "| task | method | persistent bytes | transient upper bytes | wall sec mean | nonfinite count |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in norm_rows:
        lines.append(
            "| {task} | {method} | {persistent} | {transient} | {wall:.4f} | {nonfinite} |".format(
                task=row["task"],
                method=row["method_family"],
                persistent=int(row["state_bytes_persistent"]),
                transient=int(row["state_bytes_transient_upper"]),
                wall=float(row["wall_time_sec_mean"]),
                nonfinite=int(row["nonfinite_count"]),
            )
        )
    lines.extend(
        [
            "",
            "## Artifacts",
            "",
        ]
    )
    for key, val in artifacts.items():
        lines.append(f"- `{key}`: `{val}`")
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "- Digits and cached-image tasks are proxies with tiny models and short budgets; they can only decide whether a cheap follow-up is warranted.",
            "- Tuning is intentionally small. A null or negative result here does not rule out larger data, longer schedules, or different floor parameterizations.",
            "- CPU-only run; no CUDA kernel, mixed precision, or distributed behavior was validated.",
            f"- Total wall time for this script invocation: `{total_wall:.2f}` seconds.",
            "",
            "## Recommendation",
            "",
            "Follow the gate decision above. Do not promote to broad benchmarks unless the centered denominator clears the proxy gate without floor/collapse or AdaBelief explanation.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def run_probe(cfg: Config) -> dict[str, object]:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    logger = JsonlLogger(cfg.output_dir / "experiment_log.jsonl", cfg.run_id)
    specs = make_specs(cfg)
    logger.write(
        "run_start",
        "setup",
        0,
        "starting",
        config={
            "tasks": cfg.tasks,
            "seeds": cfg.seeds,
            "device": cfg.device,
            "spec_count": len(specs),
            "grid": {
                "lrs": cfg.lrs,
                "beta2s": cfg.beta2s,
                "epsilons": cfg.epsilons,
                "floors": cfg.floors,
                "weight_decay": cfg.weight_decay,
                "beta1": cfg.beta1,
            },
        },
    )
    started = time.perf_counter()
    equation = run_equation_smoke(cfg.output_dir, cfg.run_id)

    all_rows: list[dict[str, object]] = []
    all_curves: list[dict[str, object]] = []
    for task_name in cfg.tasks:
        for seed in cfg.seeds:
            task = load_task(task_name, seed, cfg)
            for spec in specs:
                row, curves = run_one(task, seed, spec, cfg, logger)
                all_rows.append(row)
                all_curves.extend(curves)

    by_config, best = aggregate(all_rows)
    budgets = tuning_budgets(specs)
    gates, gate = gate_rows(best, budgets)
    pairs = (
        seed_pairs(all_rows, gates, "adamw")
        + seed_pairs(all_rows, gates, "adabelief_residual")
        + seed_pairs(all_rows, gates, "cautious_adamw")
    )
    diag_rows = denominator_diagnostics(all_rows, best)
    norm = normalized_rows(best, gates)
    total_wall = time.perf_counter() - started

    metrics = {
        "run_id": cfg.run_id,
        "decision": gate["decision"],
        "gate": gate,
        "gate_rows": gates,
        "tuning_budgets": budgets,
        "tasks": cfg.tasks,
        "seeds": cfg.seeds,
        "total_wall_time_sec": total_wall,
        "row_count": len(all_rows),
        "config_count": len(specs),
        "equation_smoke": equation,
    }
    artifacts = {
        "seed_results": str(cfg.output_dir / "seed_results.csv"),
        "eval_curves": str(cfg.output_dir / "eval_curves.csv"),
        "aggregate": str(cfg.output_dir / "aggregate.csv"),
        "gate": str(cfg.output_dir / "gate.csv"),
        "normalized_aggregate": str(cfg.output_dir / "normalized_aggregate.csv"),
        "normalized_seed_sidecar": str(cfg.output_dir / "normalized_seed_sidecar.csv"),
        "seed_sidecar_all_controls": str(cfg.output_dir / "seed_sidecar_all_controls.csv"),
        "denominator_diagnostics_csv": str(cfg.output_dir / "denominator_diagnostics.csv"),
        "denominator_diagnostics_json": str(cfg.output_dir / "denominator_diagnostics.json"),
        "metrics_json": str(cfg.output_dir / "metrics.json"),
        "experiment_log": str(cfg.output_dir / "experiment_log.jsonl"),
        "run_report": str(cfg.output_dir / "run_report.md"),
        "required_report": str(cfg.report_path),
        "equation_smoke_json": str(cfg.output_dir / "equation_smoke.json"),
    }

    write_csv(Path(artifacts["seed_results"]), all_rows)
    write_csv(Path(artifacts["eval_curves"]), all_curves)
    write_csv(Path(artifacts["aggregate"]), by_config)
    write_csv(Path(artifacts["gate"]), gates)
    write_csv(Path(artifacts["normalized_aggregate"]), norm)
    write_csv(Path(artifacts["normalized_seed_sidecar"]), [r for r in pairs if str(r["ref_optimizer"]) == "adamw"])
    write_csv(Path(artifacts["seed_sidecar_all_controls"]), pairs)
    write_csv(Path(artifacts["denominator_diagnostics_csv"]), diag_rows)
    Path(artifacts["denominator_diagnostics_json"]).write_text(json.dumps(json_safe(diag_rows), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    Path(artifacts["metrics_json"]).write_text(json.dumps(json_safe(metrics | {"artifacts": artifacts}), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    write_run_report(Path(artifacts["run_report"]), cfg, artifacts, gate, gates, norm, equation, total_wall)
    write_run_report(cfg.report_path, cfg, artifacts, gate, gates, norm, equation, total_wall)
    logger.write("run_end", "done", 0, "completed", metrics={"total_wall_time_sec": total_wall, "decision": gate["decision"]}, artifacts=artifacts)
    return metrics | {"artifacts": artifacts}


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=default_run_id())
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--report-path", type=Path, default=Path("/workspace/reports/C60_centered_variance_denominator.md"))
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--seeds", default="101,202,303")
    parser.add_argument("--example-budget", type=int, default=768)
    parser.add_argument("--eval-every-examples", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--digits-train-size", type=int, default=1200)
    parser.add_argument("--digits-eval-size", type=int, default=360)
    parser.add_argument("--image-train-size", type=int, default=1536)
    parser.add_argument("--image-eval-size", type=int, default=512)
    parser.add_argument("--lrs", default="0.001,0.003")
    parser.add_argument("--beta2s", default="0.99,0.999")
    parser.add_argument("--epsilons", default="1e-8,1e-6")
    parser.add_argument("--floors", default="0,1e-8,1e-6")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--equation-smoke-only", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_argparser().parse_args(argv)
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = Path("/workspace/research/cycle-centered-variance-denominator/artifacts") / args.run_id
    cfg = Config(
        tasks=parse_csv_tasks(args.tasks),
        seeds=parse_csv_ints(args.seeds),
        example_budget=args.example_budget,
        eval_every_examples=args.eval_every_examples,
        batch_size=args.batch_size,
        digits_train_size=args.digits_train_size,
        digits_eval_size=args.digits_eval_size,
        image_train_size=args.image_train_size,
        image_eval_size=args.image_eval_size,
        lrs=parse_csv_floats(args.lrs),
        beta2s=parse_csv_floats(args.beta2s),
        epsilons=parse_csv_floats(args.epsilons),
        floors=parse_csv_floats(args.floors),
        weight_decay=args.weight_decay,
        beta1=args.beta1,
        device=args.device,
        torch_threads=args.torch_threads,
        output_dir=output_dir,
        report_path=args.report_path,
        run_id=args.run_id,
    )
    if cfg.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("requested cuda but torch.cuda.is_available() is false")
    if args.equation_smoke_only:
        result = run_equation_smoke(cfg.output_dir, cfg.run_id)
        print(json.dumps(json_safe(result), indent=2, sort_keys=True, allow_nan=False))
        return 0
    result = run_probe(cfg)
    print(json.dumps(json_safe({"run_id": cfg.run_id, "decision": result["decision"], "artifacts": result["artifacts"]}), indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
