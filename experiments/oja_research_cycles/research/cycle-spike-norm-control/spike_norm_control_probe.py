#!/usr/bin/env python3
"""C55 spike/norm control probe.

This bounded cached-task probe tests a GradientStabilizer/SPAM-like local proxy:
direction-preserving gradient-norm stabilization plus AdamW moment reset after
rare injected gradient spikes. It is a proxy/control experiment, not an official
implementation claim.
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
TASKS = ("sklearn_digits_clean", "sklearn_digits_spike", "fashion_mnist_spike")
EPS = 1.0e-12


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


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
    def __init__(self, in_dim: int, hidden: int, classes: int = 10) -> None:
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


class TinyCNN(nn.Module):
    def __init__(self, classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.head = nn.Linear(16 * 4 * 4, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x.view(x.shape[0], 1, 28, 28)).flatten(1))


@dataclass(frozen=True)
class TaskData:
    name: str
    base_task: str
    regime: str
    architecture: str
    in_dim: int
    hidden: int
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_eval: torch.Tensor
    y_eval: torch.Tensor
    source: str


@dataclass(frozen=True)
class OptimizerSpec:
    optimizer: str
    method_family: str
    lr: float
    weight_decay: float
    schedule: str = "constant"
    beta1: float = 0.9
    beta2: float = 0.999
    agc_clip: float = 0.01
    global_clip: float = 1.0
    spike_threshold: float = 4.0
    spike_target: float = 1.5

    @property
    def cautious(self) -> bool:
        return self.optimizer == "cautious_adamw"

    @property
    def is_proxy(self) -> bool:
        return self.optimizer in {
            "adamw_agc",
            "adamw_global_clip",
            "spike_norm_reset",
            "spike_norm_only",
            "spike_reset_only",
            "spike_random_reset",
        }

    @property
    def proxy_target(self) -> str:
        if self.optimizer == "adamw_agc":
            return "NFNet AGC-style unitwise clipping local proxy"
        if self.optimizer == "adamw_global_clip":
            return "global gradient clipping AdamW control"
        if self.optimizer == "spike_norm_reset":
            return "GradientStabilizer/SPAM-like norm-stat transform plus momentum reset proxy"
        if self.optimizer == "spike_norm_only":
            return "norm-stat transform without momentum reset control"
        if self.optimizer == "spike_reset_only":
            return "momentum reset without norm-stat transform control"
        if self.optimizer == "spike_random_reset":
            return "same-reset-count random momentum reset control"
        return ""

    @property
    def config_id(self) -> str:
        base = f"{self.optimizer}_lr{self.lr:g}_wd{self.weight_decay:g}_sched{self.schedule}_b1{self.beta1:g}_b2{self.beta2:g}"
        if self.optimizer == "adamw_agc":
            return f"{base}_agc{self.agc_clip:g}"
        if self.optimizer == "adamw_global_clip":
            return f"{base}_gclip{self.global_clip:g}"
        if self.optimizer.startswith("spike_"):
            return f"{base}_thr{self.spike_threshold:g}_target{self.spike_target:g}"
        return base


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
    adamw_lrs: tuple[float, ...]
    adamw_wds: tuple[float, ...]
    schedules: tuple[str, ...]
    agc_clips: tuple[float, ...]
    global_clips: tuple[float, ...]
    spike_thresholds: tuple[float, ...]
    spike_targets: tuple[float, ...]
    injected_spike_steps: tuple[int, ...]
    spike_scale: float
    spike_noise: float
    device: str
    torch_threads: int
    output_dir: Path
    report_path: Path
    run_id: str
    smoke: bool


class ProbeOptimizer:
    """Local AdamW-family controls with cautious, clipping, and spike/reset proxies."""

    def __init__(self, params: Iterable[nn.Parameter], spec: OptimizerSpec, expected_reset_steps: set[int] | None = None) -> None:
        self.params = [p for p in params if p.requires_grad]
        self.spec = spec
        self.expected_reset_steps = set(expected_reset_steps or set())
        self.step_idx = 0
        self.m: list[torch.Tensor] = []
        self.v: list[torch.Tensor] = []
        self.norm_ema = 0.0
        self.norm_sq_ema = 0.0
        self.norm_beta = 0.95
        if spec.optimizer in {
            "adamw",
            "cautious_adamw",
            "adamw_agc",
            "adamw_global_clip",
            "spike_norm_reset",
            "spike_norm_only",
            "spike_reset_only",
            "spike_random_reset",
        }:
            self.m = [torch.zeros_like(p) for p in self.params]
            self.v = [torch.zeros_like(p) for p in self.params]

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    def state_bytes(self) -> int:
        return int(sum(t.numel() * 4 for tensors in (self.m, self.v) for t in tensors))

    def transient_extra_bytes(self) -> int:
        param_bytes = int(sum(p.numel() * 4 for p in self.params))
        if self.spec.optimizer in {
            "cautious_adamw",
            "adamw_agc",
            "adamw_global_clip",
            "spike_norm_reset",
            "spike_norm_only",
            "spike_reset_only",
            "spike_random_reset",
        }:
            return param_bytes
        return 0

    @torch.no_grad()
    def _global_grad_norm(self) -> float:
        total = 0.0
        for p in self.params:
            if p.grad is not None:
                total += float(p.grad.detach().pow(2).sum().item())
        return math.sqrt(max(total, 0.0))

    @torch.no_grad()
    def _scale_grads(self, scale: float) -> None:
        for p in self.params:
            if p.grad is not None:
                p.grad.mul_(scale)

    @torch.no_grad()
    def _reset_moments(self) -> None:
        for m, v in zip(self.m, self.v):
            m.zero_()
            v.zero_()

    @torch.no_grad()
    def cautious_update(self, update: torch.Tensor, grad: torch.Tensor) -> tuple[torch.Tensor, float]:
        mask = update.mul(grad).gt(0)
        keep = int(mask.sum().item())
        if keep == 0:
            return torch.zeros_like(update), 0.0
        scale = float(mask.numel()) / float(keep)
        return update.mul(mask).mul(scale), keep / float(mask.numel())

    @torch.no_grad()
    def step(self, lr: float) -> dict[str, float]:
        self.step_idx += 1
        if self.spec.optimizer in {
            "adamw",
            "cautious_adamw",
            "adamw_agc",
            "adamw_global_clip",
            "spike_norm_reset",
            "spike_norm_only",
            "spike_reset_only",
            "spike_random_reset",
        }:
            info = self._adamw_step(lr=lr)
        else:
            raise ValueError(f"unknown optimizer: {self.spec.optimizer}")
        return info

    @torch.no_grad()
    def _adamw_step(self, lr: float) -> dict[str, float]:
        b1 = self.spec.beta1
        b2 = self.spec.beta2
        b1_corr = max(1.0 - b1**self.step_idx, EPS)
        b2_corr = max(1.0 - b2**self.step_idx, EPS)
        kept: list[float] = []
        agc_clip_fracs: list[float] = []
        reset_count = 0
        spike_detected = 0
        norm_scale = 1.0
        grad_norm = self._global_grad_norm()
        prior_mean = self.norm_ema
        prior_var = max(self.norm_sq_ema - self.norm_ema * self.norm_ema, 0.0)
        prior_std = math.sqrt(prior_var)
        threshold = prior_mean + self.spec.spike_threshold * max(prior_std, EPS)
        warmed = self.step_idx > 2 and prior_mean > 0.0
        is_spike = bool(warmed and grad_norm > threshold)
        if self.spec.optimizer in {"spike_norm_reset", "spike_norm_only"} and is_spike:
            target_norm = prior_mean + self.spec.spike_target * max(prior_std, EPS)
            norm_scale = min(1.0, target_norm / max(grad_norm, EPS))
            self._scale_grads(norm_scale)
            spike_detected = 1
        elif self.spec.optimizer == "spike_reset_only" and is_spike:
            spike_detected = 1
        elif self.spec.optimizer == "spike_random_reset" and self.step_idx in self.expected_reset_steps:
            spike_detected = 1
        elif self.spec.optimizer == "adamw_global_clip":
            norm_scale = min(1.0, self.spec.global_clip / max(grad_norm, EPS))
            if norm_scale < 1.0:
                self._scale_grads(norm_scale)
                spike_detected = 1

        if self.spec.optimizer in {"spike_norm_reset", "spike_reset_only", "spike_random_reset"} and spike_detected:
            self._reset_moments()
            reset_count = 1

        post_norm = grad_norm * norm_scale
        beta = self.norm_beta
        self.norm_ema = beta * self.norm_ema + (1.0 - beta) * post_norm
        self.norm_sq_ema = beta * self.norm_sq_ema + (1.0 - beta) * post_norm * post_norm
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            grad = p.grad
            if not torch.isfinite(grad).all():
                raise FloatingPointError("nonfinite gradient")
            if self.spec.optimizer == "adamw_agc":
                grad, clip_frac = agc_clip_grad(
                    p,
                    grad,
                    self.spec.agc_clip,
                )
                agc_clip_fracs.append(clip_frac)
            if self.spec.weight_decay:
                p.mul_(1.0 - lr * self.spec.weight_decay)
            m = self.m[i]
            v = self.v[i]
            m.mul_(b1).add_(grad, alpha=1.0 - b1)
            v.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
            update = (m / b1_corr) / ((v / b2_corr).sqrt().add(1.0e-8))
            if self.spec.optimizer == "cautious_adamw":
                update, keep = self.cautious_update(update, grad)
                kept.append(keep)
            p.add_(update, alpha=-lr)
        return {
            "mask_keep_frac": finite_mean(kept) if kept else float("nan"),
            "agc_clip_frac": finite_mean(agc_clip_fracs) if agc_clip_fracs else float("nan"),
            "grad_norm": grad_norm,
            "norm_scale": norm_scale,
            "norm_ema": self.norm_ema,
            "norm_std": math.sqrt(max(self.norm_sq_ema - self.norm_ema * self.norm_ema, 0.0)),
            "spike_detected": float(spike_detected),
            "reset_count": float(reset_count),
        }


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


def parse_csv_strings(text: str) -> tuple[str, ...]:
    vals = tuple(part.strip() for part in text.split(",") if part.strip())
    if not vals:
        raise ValueError("expected at least one task")
    unknown = sorted(set(vals) - set(TASKS))
    if unknown:
        raise ValueError(f"unknown tasks: {unknown}")
    return vals


def parse_csv_schedule_strings(text: str) -> tuple[str, ...]:
    vals = tuple(part.strip() for part in text.split(",") if part.strip())
    if not vals:
        raise ValueError("expected at least one schedule")
    unknown = sorted(set(vals) - {"constant", "cosine"})
    if unknown:
        raise ValueError(f"unknown schedules: {unknown}")
    return vals


def set_deterministic(seed: int, torch_threads: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(torch_threads)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False


def finite_mean(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.mean(vals)) if vals else float("nan")


def finite_std(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.std(vals)) if vals else float("nan")


@torch.no_grad()
def agc_clip_grad(param: torch.Tensor, grad: torch.Tensor, clip: float, randomize: bool = False) -> tuple[torch.Tensor, float]:
    if grad.ndim <= 1:
        grad_norm = grad.norm().clamp_min(EPS)
        param_norm = param.detach().norm().clamp_min(EPS)
        max_norm = param_norm.mul(clip)
        scale = torch.clamp(max_norm / grad_norm, max=1.0)
        clipped = float(scale.item() < 1.0)
        return grad.mul(scale), clipped
    grad_flat = grad.reshape(grad.shape[0], -1)
    param_flat = param.detach().reshape(param.shape[0], -1)
    grad_norm = grad_flat.norm(dim=1).clamp_min(EPS)
    param_norm = param_flat.norm(dim=1).clamp_min(EPS)
    max_norm = param_norm.mul(clip)
    scale = torch.clamp(max_norm / grad_norm, max=1.0)
    if randomize and scale.numel() > 1:
        scale = scale[torch.randperm(scale.numel(), device=scale.device)]
    view_shape = (grad.shape[0],) + (1,) * (grad.ndim - 1)
    clipped_frac = float(scale.lt(1.0).float().mean().item())
    return grad.mul(scale.reshape(view_shape)), clipped_frac


def scheduled_lr(base_lr: float, schedule: str, examples_seen: int, budget: int) -> float:
    if schedule == "constant":
        return float(base_lr)
    if schedule == "cosine":
        progress = min(max(float(examples_seen) / max(float(budget), 1.0), 0.0), 1.0)
        return float(base_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))
    raise ValueError(f"unknown schedule: {schedule}")


def image_to_tensor(image: object) -> torch.Tensor:
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[..., 0]
    return torch.from_numpy(arr).div(255.0)


def load_digits_task(seed: int, cfg: Config) -> TaskData:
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
    return TaskData(
        name="sklearn_digits_clean",
        base_task="sklearn_digits",
        regime="clean",
        architecture="tiny_mlp",
        in_dim=64,
        hidden=96,
        x_train=x[train_idx],
        y_train=y[train_idx],
        x_eval=x[eval_idx],
        y_eval=y[eval_idx],
        source="sklearn.datasets.load_digits",
    )


def load_hf_image_task(name: str, path: Path, seed: int, cfg: Config) -> TaskData:
    from datasets import load_from_disk

    ds = load_from_disk(str(path))
    train_ds = ds["train"]
    eval_ds = ds["test"]
    rng = np.random.default_rng(seed + (13_003 if name == "mnist" else 17_017))
    train_n = min(cfg.image_train_size, len(train_ds))
    eval_n = min(cfg.image_eval_size, len(eval_ds))
    train_idx = rng.choice(len(train_ds), size=train_n, replace=False)
    eval_idx = rng.choice(len(eval_ds), size=eval_n, replace=False)
    x_train = torch.stack([image_to_tensor(train_ds[int(i)]["image"]) for i in train_idx])
    y_train = torch.tensor([int(train_ds[int(i)]["label"]) for i in train_idx], dtype=torch.long)
    x_eval = torch.stack([image_to_tensor(eval_ds[int(i)]["image"]) for i in eval_idx])
    y_eval = torch.tensor([int(eval_ds[int(i)]["label"]) for i in eval_idx], dtype=torch.long)
    return TaskData(
        name=f"{name}_spike",
        base_task=name,
        regime="spike",
        architecture="tiny_cnn",
        in_dim=28 * 28,
        hidden=128,
        x_train=x_train,
        y_train=y_train,
        x_eval=x_eval,
        y_eval=y_eval,
        source=f"datasets.load_from_disk({path})",
    )


def load_task(task_name: str, seed: int, cfg: Config) -> TaskData:
    if task_name in {"sklearn_digits_clean", "sklearn_digits_spike"}:
        task = load_digits_task(seed, cfg)
        if task_name == "sklearn_digits_spike":
            return TaskData(
                name="sklearn_digits_spike",
                base_task=task.base_task,
                regime="spike",
                architecture=task.architecture,
                in_dim=task.in_dim,
                hidden=task.hidden,
                x_train=task.x_train,
                y_train=task.y_train,
                x_eval=task.x_eval,
                y_eval=task.y_eval,
                source=task.source,
            )
        return task
    if task_name == "fashion_mnist_spike":
        return load_hf_image_task("fashion_mnist", Path("/data/vision/fashion_mnist"), seed, cfg)
    raise ValueError(f"unknown task: {task_name}")


def make_model(task: TaskData, device: torch.device) -> nn.Module:
    if task.architecture == "tiny_cnn":
        return TinyCNN().to(device)
    if task.architecture == "tiny_mlp":
        return TinyMLP(task.in_dim, task.hidden).to(device)
    raise ValueError(f"unknown architecture: {task.architecture}")


def make_indices(num_examples: int, batch_size: int, seed: int, salt: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed * 1_000_003 + salt)
    return torch.randint(0, num_examples, (batch_size,), generator=gen)


def evaluate(model: nn.Module, x: torch.Tensor, y: torch.Tensor, batch_size: int = 1024) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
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


def make_specs(cfg: Config) -> list[OptimizerSpec]:
    specs: list[OptimizerSpec] = []
    for schedule in cfg.schedules:
        for wd in cfg.adamw_wds:
            for lr in cfg.adamw_lrs:
                specs.append(OptimizerSpec("adamw", "adamw", lr, wd, schedule=schedule))
                specs.append(OptimizerSpec("cautious_adamw", "cautious_adamw", lr, wd, schedule=schedule))
                for clip in cfg.agc_clips:
                    specs.append(OptimizerSpec("adamw_agc", "adamw_agc", lr, wd, schedule=schedule, agc_clip=clip))
                for clip in cfg.global_clips:
                    specs.append(OptimizerSpec("adamw_global_clip", "adamw_global_clip", lr, wd, schedule=schedule, global_clip=clip))
                for threshold in cfg.spike_thresholds:
                    for target in cfg.spike_targets:
                        specs.append(
                            OptimizerSpec(
                                "spike_norm_reset",
                                "spike_norm_reset",
                                lr,
                                wd,
                                schedule=schedule,
                                spike_threshold=threshold,
                                spike_target=target,
                            )
                        )
                        specs.append(
                            OptimizerSpec(
                                "spike_norm_only",
                                "spike_norm_only",
                                lr,
                                wd,
                                schedule=schedule,
                                spike_threshold=threshold,
                                spike_target=target,
                            )
                        )
                        specs.append(
                            OptimizerSpec(
                                "spike_reset_only",
                                "spike_reset_only",
                                lr,
                                wd,
                                schedule=schedule,
                                spike_threshold=threshold,
                                spike_target=target,
                            )
                        )
                        specs.append(
                            OptimizerSpec(
                                "spike_random_reset",
                                "spike_random_reset",
                                lr,
                                wd,
                                schedule=schedule,
                                spike_threshold=threshold,
                                spike_target=target,
                            )
                        )
    return specs


def inject_gradient_spike(model: nn.Module, seed: int, step: int, cfg: Config) -> int:
    if step not in set(cfg.injected_spike_steps):
        return 0
    gen = torch.Generator(device="cpu").manual_seed(seed * 1_000_003 + step * 9_176 + 55)
    with torch.no_grad():
        for p in model.parameters():
            if p.grad is None:
                continue
            noise = torch.randn(p.grad.shape, generator=gen, device="cpu", dtype=p.grad.dtype).to(p.grad.device)
            p.grad.mul_(cfg.spike_scale).add_(noise, alpha=cfg.spike_noise)
    return 1


def run_one(
    seed: int,
    task: TaskData,
    spec: OptimizerSpec,
    base_state: dict[str, torch.Tensor],
    batches: list[torch.Tensor],
    cfg: Config,
    logger: JsonlLogger,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    set_deterministic(seed, cfg.torch_threads)
    device = torch.device(cfg.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = make_model(task, device)
    model.load_state_dict({k: v.clone().to(device) for k, v in base_state.items()})
    x_train = task.x_train.to(device)
    y_train = task.y_train.to(device)
    x_eval = task.x_eval.to(device)
    y_eval = task.y_eval.to(device)

    examples_seen = 0
    step = 0
    next_eval = 0
    eval_points: list[tuple[int, float]] = []
    curve_rows: list[dict[str, object]] = []
    nonfinite_count = 0
    mask_keep_points: list[float] = []
    agc_clip_frac_points: list[float] = []
    grad_norm_points: list[float] = []
    norm_scale_points: list[float] = []
    norm_ema_points: list[float] = []
    norm_std_points: list[float] = []
    detected_spike_count = 0
    injected_spike_count = 0
    reset_count = 0
    expected_reset_steps: set[int] = set()
    if task.regime == "spike":
        expected_reset_steps = {int(step) + 1 for step in cfg.injected_spike_steps}
    optimizer = ProbeOptimizer(model.parameters(), spec, expected_reset_steps=expected_reset_steps)
    started = time.perf_counter()

    while examples_seen < cfg.example_budget:
        if examples_seen >= next_eval:
            eval_loss, eval_acc = evaluate(model, x_eval, y_eval)
            eval_points.append((examples_seen, eval_loss))
            curve_rows.append(
                {
                    "task": task.name,
                    "base_task": task.base_task,
                    "regime": task.regime,
                    "architecture": task.architecture,
                    "seed": seed,
                    "optimizer": spec.optimizer,
                    "method_family": spec.method_family,
                    "config_id": spec.config_id,
                    "examples_seen": examples_seen,
                    "step": step,
                    "eval_loss": eval_loss,
                    "eval_acc": eval_acc,
                    "mask_keep_frac_mean": finite_mean(mask_keep_points),
                    "agc_clip_frac_mean": finite_mean(agc_clip_frac_points),
                    "grad_norm_mean": finite_mean(grad_norm_points),
                    "norm_scale_mean": finite_mean(norm_scale_points),
                    "norm_ema_mean": finite_mean(norm_ema_points),
                    "norm_std_mean": finite_mean(norm_std_points),
                    "detected_spike_count": detected_spike_count,
                    "injected_spike_count": injected_spike_count,
                    "reset_count": reset_count,
                }
            )
            next_eval += cfg.eval_every_examples
            if not math.isfinite(eval_loss):
                nonfinite_count += 1
                break

        batch_size = min(cfg.batch_size, cfg.example_budget - examples_seen)
        idx = batches[step].to(device)
        optimizer.zero_grad()
        model.train()
        loss = F.cross_entropy(model(x_train[idx]), y_train[idx])
        if not torch.isfinite(loss):
            nonfinite_count += 1
            break
        loss.backward()
        if task.regime == "spike":
            injected_spike_count += inject_gradient_spike(model, seed, step, cfg)
        try:
            lr_now = scheduled_lr(spec.lr, spec.schedule, examples_seen, cfg.example_budget)
            info = optimizer.step(lr=lr_now)
            for values, key in (
                (mask_keep_points, "mask_keep_frac"),
                (agc_clip_frac_points, "agc_clip_frac"),
                (grad_norm_points, "grad_norm"),
                (norm_scale_points, "norm_scale"),
                (norm_ema_points, "norm_ema"),
                (norm_std_points, "norm_std"),
            ):
                val = float(info.get(key, float("nan")))
                if math.isfinite(val):
                    values.append(val)
            detected_spike_count += int(float(info.get("spike_detected", 0.0)) > 0.0)
            reset_count += int(float(info.get("reset_count", 0.0)) > 0.0)
        except FloatingPointError:
            nonfinite_count += 1
            break
        examples_seen += int(batch_size)
        step += 1

    final_loss, final_acc = evaluate(model, x_eval, y_eval)
    if not eval_points or eval_points[-1][0] != examples_seen:
        eval_points.append((examples_seen, final_loss))
        curve_rows.append(
            {
                "task": task.name,
                "base_task": task.base_task,
                "regime": task.regime,
                "architecture": task.architecture,
                "seed": seed,
                "optimizer": spec.optimizer,
                "method_family": spec.method_family,
                "config_id": spec.config_id,
                "examples_seen": examples_seen,
                "step": step,
                "eval_loss": final_loss,
                "eval_acc": final_acc,
                "mask_keep_frac_mean": finite_mean(mask_keep_points),
                "agc_clip_frac_mean": finite_mean(agc_clip_frac_points),
                "grad_norm_mean": finite_mean(grad_norm_points),
                "norm_scale_mean": finite_mean(norm_scale_points),
                "norm_ema_mean": finite_mean(norm_ema_points),
                "norm_std_mean": finite_mean(norm_std_points),
                "detected_spike_count": detected_spike_count,
                "injected_spike_count": injected_spike_count,
                "reset_count": reset_count,
            }
        )
    if not math.isfinite(final_loss):
        nonfinite_count += 1
    wall = time.perf_counter() - started
    peak_gpu_mb = float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0
    persistent_state_bytes = optimizer.state_bytes()
    model_param_bytes = param_count(model) * 4
    grad_bytes = param_count(model) * 4
    transient_extra_bytes = optimizer.transient_extra_bytes()
    summary = {
        "run_id": cfg.run_id,
        "task": task.name,
        "base_task": task.base_task,
        "regime": task.regime,
        "architecture": task.architecture,
        "seed": seed,
        "optimizer": spec.optimizer,
        "method_family": spec.method_family,
        "method_identity": spec.optimizer,
        "is_proxy": spec.is_proxy,
        "proxy_target": spec.proxy_target,
        "config_id": spec.config_id,
        "lr": spec.lr,
        "weight_decay": spec.weight_decay,
        "schedule": spec.schedule,
        "beta1": spec.beta1,
        "beta2": spec.beta2,
        "agc_clip": spec.agc_clip if spec.optimizer == "adamw_agc" else "",
        "global_clip": spec.global_clip if spec.optimizer == "adamw_global_clip" else "",
        "spike_threshold": spec.spike_threshold if spec.optimizer.startswith("spike_") else "",
        "spike_target": spec.spike_target if spec.optimizer.startswith("spike_") else "",
        "example_budget": cfg.example_budget,
        "examples_seen": examples_seen,
        "steps_completed": step,
        "early_loss_auc": auc_over_examples(eval_points, cfg.example_budget),
        "loss_auc_per_example": auc_over_examples(eval_points, cfg.example_budget),
        "final_loss": final_loss,
        "final_acc": final_acc,
        "mask_keep_frac_mean": finite_mean(mask_keep_points),
        "agc_clip_frac_mean": finite_mean(agc_clip_frac_points),
        "grad_norm_mean": finite_mean(grad_norm_points),
        "norm_scale_mean": finite_mean(norm_scale_points),
        "norm_ema_mean": finite_mean(norm_ema_points),
        "norm_std_mean": finite_mean(norm_std_points),
        "injected_spike_count": injected_spike_count,
        "detected_spike_count": detected_spike_count,
        "reset_count": reset_count,
        "wall_time_sec": wall,
        "examples_per_sec": examples_seen / max(wall, EPS),
        "nonfinite_count": nonfinite_count,
        "state_bytes_persistent": persistent_state_bytes,
        "state_bytes_transient_upper": persistent_state_bytes + grad_bytes + transient_extra_bytes,
        "param_bytes": model_param_bytes,
        "grad_bytes": grad_bytes,
        "transient_extra_bytes": transient_extra_bytes,
        "total_train_bytes_upper": persistent_state_bytes + model_param_bytes + grad_bytes + transient_extra_bytes,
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
            "mask_keep_frac_mean": summary["mask_keep_frac_mean"],
            "agc_clip_frac_mean": summary["agc_clip_frac_mean"],
            "grad_norm_mean": summary["grad_norm_mean"],
            "norm_scale_mean": summary["norm_scale_mean"],
            "injected_spike_count": injected_spike_count,
            "detected_spike_count": detected_spike_count,
            "reset_count": reset_count,
            "wall_time_sec": wall,
            "examples_seen": examples_seen,
            "nonfinite_count": nonfinite_count,
        },
        config={
            "task": task.name,
            "regime": task.regime,
            "architecture": task.architecture,
            "seed": seed,
            "optimizer": spec.optimizer,
            "config_id": spec.config_id,
            "device": cfg.device,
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
                "source": "C55",
                "task": task,
                "base_task": first["base_task"],
                "regime": first["regime"],
                "architecture": first["architecture"],
                "method_family": family,
                "optimizer": first["optimizer"],
                "method_identity": first["method_identity"],
                "config_id": config_id,
                "is_proxy": first["is_proxy"],
                "proxy_target": first["proxy_target"],
                "lr": first["lr"],
                "weight_decay": first["weight_decay"],
                "schedule": first["schedule"],
                "beta1": first["beta1"],
                "beta2": first["beta2"],
                "agc_clip": first["agc_clip"],
                "global_clip": first["global_clip"],
                "spike_threshold": first["spike_threshold"],
                "spike_target": first["spike_target"],
                "n": len(rs),
                "early_loss_auc_mean": finite_mean(float(r["early_loss_auc"]) for r in rs),
                "early_loss_auc_std": finite_std(float(r["early_loss_auc"]) for r in rs),
                "final_loss_mean": finite_mean(float(r["final_loss"]) for r in rs),
                "final_loss_std": finite_std(float(r["final_loss"]) for r in rs),
                "final_acc_mean": finite_mean(float(r["final_acc"]) for r in rs),
                "final_acc_std": finite_std(float(r["final_acc"]) for r in rs),
                "mask_keep_frac_mean": finite_mean(float(r["mask_keep_frac_mean"]) for r in rs),
                "agc_clip_frac_mean": finite_mean(float(r["agc_clip_frac_mean"]) for r in rs),
                "grad_norm_mean": finite_mean(float(r["grad_norm_mean"]) for r in rs),
                "norm_scale_mean": finite_mean(float(r["norm_scale_mean"]) for r in rs),
                "norm_ema_mean": finite_mean(float(r["norm_ema_mean"]) for r in rs),
                "norm_std_mean": finite_mean(float(r["norm_std_mean"]) for r in rs),
                "injected_spike_count_mean": finite_mean(float(r["injected_spike_count"]) for r in rs),
                "detected_spike_count_mean": finite_mean(float(r["detected_spike_count"]) for r in rs),
                "reset_count_mean": finite_mean(float(r["reset_count"]) for r in rs),
                "wall_time_sec_mean": finite_mean(float(r["wall_time_sec"]) for r in rs),
                "examples_per_sec_mean": finite_mean(float(r["examples_per_sec"]) for r in rs),
                "nonfinite_count": sum(int(r["nonfinite_count"]) for r in rs),
                "state_bytes_persistent": int(first["state_bytes_persistent"]),
                "state_bytes_transient_upper": int(first["state_bytes_transient_upper"]),
                "transient_extra_bytes": int(first["transient_extra_bytes"]),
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


def seed_pairs(
    rows: list[dict[str, object]],
    best: dict[tuple[str, str], dict[str, object]],
) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    tasks = sorted({str(r["task"]) for r in rows})
    families = sorted({str(r["method_family"]) for r in rows if str(r["method_family"]) != "adamw"})
    for task in tasks:
        adam_best = best[(task, "adamw")]
        adam_rows = {
            int(r["seed"]): r
            for r in rows
            if str(r["task"]) == task and str(r["config_id"]) == str(adam_best["config_id"])
        }
        for family in families:
            fam_best = best.get((task, family))
            if fam_best is None:
                continue
            fam_rows = {
                int(r["seed"]): r
                for r in rows
                if str(r["task"]) == task and str(r["config_id"]) == str(fam_best["config_id"])
            }
            signs_loss = []
            signs_acc = []
            signs_auc = []
            for seed in sorted(set(adam_rows) & set(fam_rows)):
                a = adam_rows[seed]
                f = fam_rows[seed]
                loss_delta = float(f["final_loss"]) - float(a["final_loss"])
                acc_delta = float(f["final_acc"]) - float(a["final_acc"])
                auc_delta = float(f["early_loss_auc"]) - float(a["early_loss_auc"])
                signs_loss.append("-" if loss_delta < 0 else "+" if loss_delta > 0 else "0")
                signs_acc.append("+" if acc_delta > 0 else "-" if acc_delta < 0 else "0")
                signs_auc.append("-" if auc_delta < 0 else "+" if auc_delta > 0 else "0")
                out.append(
                    {
                        "source": "C55",
                        "task": task,
                        "architecture": a["architecture"],
                        "seed": seed,
                        "method_family": family,
                        "candidate_config_id": fam_best["config_id"],
                        "adamw_config_id": adam_best["config_id"],
                        "final_loss_delta": loss_delta,
                        "final_acc_delta_pp": acc_delta * 100.0,
                        "early_auc_delta_frac": auc_delta / max(abs(float(a["early_loss_auc"])), EPS),
                    }
                )
            out.append(
                {
                    "source": "C55",
                    "task": task,
                    "architecture": adam_rows[sorted(adam_rows)[0]]["architecture"] if adam_rows else "",
                    "seed": "signs",
                    "method_family": family,
                    "candidate_config_id": fam_best["config_id"],
                    "adamw_config_id": adam_best["config_id"],
                    "final_loss_delta": "".join(signs_loss),
                    "final_acc_delta_pp": "".join(signs_acc),
                    "early_auc_delta_frac": "".join(signs_auc),
                }
            )
    return out


def gate_rows(
    by_config: list[dict[str, object]],
    best: dict[tuple[str, str], dict[str, object]],
    budgets: dict[str, int],
) -> tuple[list[dict[str, object]], dict[str, object]]:
    rows: list[dict[str, object]] = []
    tasks = sorted({str(row["task"]) for row in by_config})
    control_families = (
        "adamw",
        "cautious_adamw",
        "adamw_agc",
        "adamw_global_clip",
        "spike_random_reset",
        "spike_norm_only",
        "spike_reset_only",
    )
    candidate_family = "spike_norm_reset"
    spike_pass_tasks: list[str] = []
    clean_rows: list[dict[str, object]] = []
    stress_rows: list[dict[str, object]] = []

    for task in tasks:
        cand = best.get((task, candidate_family))
        if cand is None:
            continue
        adamw = best[(task, "adamw")]
        controls = [best[(task, fam)] for fam in control_families if (task, fam) in best]
        best_control = min(controls, key=lambda r: (int(r["nonfinite_count"]), float(r["early_loss_auc_mean"]), float(r["final_loss_mean"])))
        best_control_loss = min(controls, key=lambda r: (int(r["nonfinite_count"]), float(r["final_loss_mean"])))
        best_control_acc = max(controls, key=lambda r: (-int(r["nonfinite_count"]), float(r["final_acc_mean"])))
        early_gap_vs_best = (float(cand["early_loss_auc_mean"]) - float(best_control["early_loss_auc_mean"])) / max(
            abs(float(best_control["early_loss_auc_mean"])), EPS
        )
        early_gap_vs_adamw = (float(cand["early_loss_auc_mean"]) - float(adamw["early_loss_auc_mean"])) / max(
            abs(float(adamw["early_loss_auc_mean"])), EPS
        )
        loss_gap_vs_best = (float(cand["final_loss_mean"]) - float(best_control_loss["final_loss_mean"])) / max(
            abs(float(best_control_loss["final_loss_mean"])), EPS
        )
        acc_gap_vs_best = float(cand["final_acc_mean"]) - float(best_control_acc["final_acc_mean"])
        final_no_harm = bool(loss_gap_vs_best <= 0.01 and acc_gap_vs_best >= -0.005)
        clean_regression_ok = bool(early_gap_vs_adamw <= 0.01)
        stress_pass = bool(
            str(cand["regime"]) == "spike"
            and early_gap_vs_best <= -0.03
            and final_no_harm
            and int(cand["nonfinite_count"]) == 0
        )
        clean_pass = bool(str(cand["regime"]) == "clean" and clean_regression_ok and int(cand["nonfinite_count"]) == 0)
        if stress_pass:
            spike_pass_tasks.append(task)
        row = {
            "source": "C55",
            "task": task,
            "base_task": cand["base_task"],
            "regime": cand["regime"],
            "architecture": cand["architecture"],
            "method_family": candidate_family,
            "method_identity": cand["method_identity"],
            "candidate_config_id": cand["config_id"],
            "best_control_family": best_control["method_family"],
            "best_control_config_id": best_control["config_id"],
            "adamw_ref_config_id": adamw["config_id"],
            "early_auc_gap_vs_best_control_frac": early_gap_vs_best,
            "early_auc_gap_vs_adamw_frac": early_gap_vs_adamw,
            "loss_gap_vs_best_control_frac": loss_gap_vs_best,
            "acc_gap_vs_best_control_pp": acc_gap_vs_best * 100.0,
            "stress_early_ok": early_gap_vs_best <= -0.03,
            "final_no_harm": final_no_harm,
            "clean_regression_ok": clean_regression_ok,
            "state_bytes_persistent": cand["state_bytes_persistent"],
            "state_bytes_transient_upper": cand["state_bytes_transient_upper"],
            "transient_extra_bytes": cand["transient_extra_bytes"],
            "adamw_state_bytes_persistent": adamw["state_bytes_persistent"],
            "injected_spike_count_mean": cand["injected_spike_count_mean"],
            "detected_spike_count_mean": cand["detected_spike_count_mean"],
            "reset_count_mean": cand["reset_count_mean"],
            "grad_norm_mean": cand["grad_norm_mean"],
            "norm_scale_mean": cand["norm_scale_mean"],
            "norm_ema_mean": cand["norm_ema_mean"],
            "norm_std_mean": cand["norm_std_mean"],
            "nonfinite_count": cand["nonfinite_count"],
            "task_pass": stress_pass if str(cand["regime"]) == "spike" else clean_pass,
        }
        rows.append(row)
        if str(cand["regime"]) == "spike":
            stress_rows.append(row)
        else:
            clean_rows.append(row)

    clean_ok = bool(clean_rows and all(bool(r["clean_regression_ok"]) for r in clean_rows))
    stress_ok = bool(stress_rows and all(bool(r["task_pass"]) for r in stress_rows))
    if stress_ok and clean_ok:
        decision = "continue_spike_norm_control"
    elif not clean_ok:
        decision = "stop_clean_iid_regression"
    else:
        decision = "stop_spike_norm_not_above_controls"
    gate = {
        "decision": decision,
        "candidate_family": candidate_family,
        "control_families": list(control_families),
        "spike_pass_tasks": spike_pass_tasks,
        "clean_ok": clean_ok,
        "stress_ok": stress_ok,
        "clean_tasks": [r["task"] for r in clean_rows],
        "stress_tasks": [r["task"] for r in stress_rows],
        "gate_rule": "continue only if spike_norm_reset beats the best control by >=3% early-AUC in spike stress with final no-harm, and clean-IID early-AUC regression is <=1%",
        "budgets": budgets,
    }
    return rows, gate


def normalized_rows(
    best: dict[tuple[str, str], dict[str, object]],
    families: tuple[str, ...] = (
        "cautious_adamw",
        "adamw_agc",
        "adamw_global_clip",
        "spike_norm_reset",
        "spike_norm_only",
        "spike_reset_only",
        "spike_random_reset",
    ),
    methodology_transient_as_state: bool = False,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    tasks = sorted({task for task, _ in best})
    for task in tasks:
        adam = best[(task, "adamw")]
        for family in families:
            cand = best.get((task, family))
            if cand is None:
                continue
            loss_gap = (float(cand["final_loss_mean"]) - float(adam["final_loss_mean"])) / max(abs(float(adam["final_loss_mean"])), EPS)
            acc_gap = float(cand["final_acc_mean"]) - float(adam["final_acc_mean"])
            early_gap = (float(cand["early_loss_auc_mean"]) - float(adam["early_loss_auc_mean"])) / max(abs(float(adam["early_loss_auc_mean"])), EPS)
            state_ok = int(cand["state_bytes_persistent"]) <= int(adam["state_bytes_persistent"])
            rows.append(
                {
                    "source": "C55",
                    "task": task,
                    "architecture": cand["architecture"],
                    "seed": "",
                    "optimizer": cand["optimizer"],
                    "method_identity": cand["method_identity"],
                    "is_proxy": str(cand["is_proxy"]).lower(),
                    "proxy_target": cand["proxy_target"],
                    "lr": cand["lr"],
                    "weight_decay": cand["weight_decay"],
                    "schedule": cand["schedule"],
                    "final_loss": cand["final_loss_mean"],
                    "final_acc": cand["final_acc_mean"],
                    "early_loss_auc": cand["early_loss_auc_mean"],
                    "ref_optimizer": "adamw",
                    "ref_final_loss": adam["final_loss_mean"],
                    "ref_final_acc": adam["final_acc_mean"],
                    "ref_early_loss_auc": adam["early_loss_auc_mean"],
                    "state_bytes_persistent": cand["state_bytes_persistent"],
                    "state_bytes_transient_upper": cand["state_bytes_persistent"] if methodology_transient_as_state else cand["state_bytes_transient_upper"],
                    "state_saving_vs_ref": 1.0 - (float(cand["state_bytes_persistent"]) / max(float(adam["state_bytes_persistent"]), EPS)),
                    "loss_gap_vs_ref": loss_gap,
                    "acc_gap_vs_ref_pp": acc_gap,
                    "early_auc_gap_vs_ref_frac": early_gap,
                    "loss_ok": str(loss_gap <= 0.01),
                    "acc_ok": str(acc_gap >= -0.005),
                    "early_ok": str(early_gap <= 0.03),
                    "state_ok": str(state_ok),
                    "not_dominated": "",
                    "dominated_by": "",
                    "gate_pass": "",
                }
            )
        rows.append(
            {
                    "source": "C55",
                "task": task,
                "architecture": adam["architecture"],
                "seed": "",
                "optimizer": "adamw",
                "method_identity": "adamw",
                "is_proxy": "false",
                "proxy_target": "",
                "lr": adam["lr"],
                "weight_decay": adam["weight_decay"],
                "schedule": adam["schedule"],
                "final_loss": adam["final_loss_mean"],
                "final_acc": adam["final_acc_mean"],
                "early_loss_auc": adam["early_loss_auc_mean"],
                "ref_optimizer": "adamw",
                "ref_final_loss": adam["final_loss_mean"],
                "ref_final_acc": adam["final_acc_mean"],
                "ref_early_loss_auc": adam["early_loss_auc_mean"],
                "state_bytes_persistent": adam["state_bytes_persistent"],
                "state_bytes_transient_upper": adam["state_bytes_persistent"] if methodology_transient_as_state else adam["state_bytes_transient_upper"],
                "state_saving_vs_ref": 0.0,
                "loss_gap_vs_ref": 0.0,
                "acc_gap_vs_ref_pp": 0.0,
                "early_auc_gap_vs_ref_frac": 0.0,
                "loss_ok": "true",
                "acc_ok": "true",
                "early_ok": "true",
                "state_ok": "true",
                "not_dominated": "true",
                "dominated_by": "",
                "gate_pass": "true",
            }
        )
    return rows


def normalized_promoted_claim_rows(
    by_config: list[dict[str, object]],
    gates: list[dict[str, object]],
    methodology_transient_as_state: bool = True,
) -> list[dict[str, object]]:
    """Deprecated promoted-claim shape kept for import compatibility; C55 uses normalized_rows()."""
    _ = (by_config, gates, methodology_transient_as_state)
    return []


def markdown_bool(value: object) -> str:
    return "yes" if bool(value) else "no"


def write_report(
    path: Path,
    cfg: Config,
    command: str,
    by_config: list[dict[str, object]],
    best: dict[tuple[str, str], dict[str, object]],
    gates: list[dict[str, object]],
    gate: dict[str, object],
    pairs: list[dict[str, object]],
    artifacts: dict[str, str],
    total_wall: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    lines.append("# C55 Spike Norm Control")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append(f"Decision: **{gate['decision']}**.")
    lines.append("This proxy probe tests whether direction-preserving gradient-norm stabilization plus AdamW moment reset helps injected spike/state-contamination regimes without regressing clean IID digits.")
    lines.append("Gate: continue only if the same `spike_norm_reset` method identity beats the best AdamW/C-AdamW/AGC/global-clip/random-reset/norm-only/reset-only control by >=3% early-loss AUC on spike stress with final no-harm, and clean-IID early-AUC regression is <=1%.")
    lines.append("")
    lines.append("## Method")
    lines.append("")
    lines.append(f"- Run ID: `{cfg.run_id}`")
    lines.append(f"- Command: `{command}`")
    lines.append(f"- Device: `{cfg.device}`; torch threads: `{cfg.torch_threads}`")
    lines.append(f"- Runtime: {total_wall:.2f} sec")
    lines.append(f"- Tasks: {', '.join(cfg.tasks)}; seeds: {', '.join(map(str, cfg.seeds))}")
    lines.append(
        f"- Budget: {cfg.example_budget} train examples per config, batch {cfg.batch_size}, eval every {cfg.eval_every_examples} examples."
    )
    lines.append(f"- Injected spike steps: `{','.join(map(str, cfg.injected_spike_steps))}`; spike scale: `{cfg.spike_scale:g}`; spike noise: `{cfg.spike_noise:g}`.")
    lines.append("- Architecture: sklearn digits uses tiny MLP; optional cached Fashion-MNIST stress uses tiny CNN.")
    lines.append("- Models use matched initialization and batch order per task/seed.")
    lines.append("- `spike_norm_reset` scales detected spike gradients toward a running norm-stat target and resets AdamW moments; all spike/norm methods are proxy-labeled.")
    lines.append("- Required controls included tuned AdamW, exact C-AdamW, AGC-style AdamW, global clipping, random reset with the injected reset count, norm-stat transform without reset, and reset without norm-stat transform.")
    lines.append("")
    lines.append("## Tuning Budget")
    lines.append("")
    lines.append("| method family | configs |")
    lines.append("|---|---:|")
    for family, budget in sorted(dict(gate["budgets"]).items()):
        lines.append(f"| {family} | {budget} |")
    lines.append("")
    lines.append("## Gate Components")
    lines.append("")
    lines.append(
        "| task | regime | arch | candidate config | best control | early gap vs best | early gap vs AdamW | loss gap vs best | acc gap pp | injected | detected | resets | clean ok | task pass |"
    )
    lines.append("|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in sorted(gates, key=lambda row: str(row["task"])):
        lines.append(
            "| {task} | {regime} | {arch} | {cfgid} | {control} | {early_best:.2%} | {early_adamw:.2%} | {loss:.2%} | {acc:.3f} | {inj:.1f} | {det:.1f} | {resets:.1f} | {clean_ok} | {task_pass} |".format(
                task=r["task"],
                regime=r.get("regime", ""),
                arch=r.get("architecture", ""),
                cfgid=r["candidate_config_id"],
                control=f"{r['best_control_family']}:{r['best_control_config_id']}",
                early_best=float(r["early_auc_gap_vs_best_control_frac"]),
                early_adamw=float(r["early_auc_gap_vs_adamw_frac"]),
                loss=float(r["loss_gap_vs_best_control_frac"]),
                acc=float(r["acc_gap_vs_best_control_pp"]),
                inj=float(r["injected_spike_count_mean"]),
                det=float(r["detected_spike_count_mean"]),
                resets=float(r["reset_count_mean"]),
                clean_ok=markdown_bool(r["clean_regression_ok"]),
                task_pass=markdown_bool(r["task_pass"]),
            )
        )
    lines.append("")
    lines.append(f"Gate metadata: `{json.dumps(json_safe(gate), sort_keys=True)}`")
    lines.append("")
    lines.append("## Best Config Metrics")
    lines.append("")
    lines.append("| task | regime | arch | family | config | early loss AUC | final loss | final acc | injected | detected | resets | norm scale | persistent state | transient upper | nonfinite |")
    lines.append("|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key in sorted(best):
        row = best[key]
        lines.append(
            "| {task} | {regime} | {arch} | {family} | {cfgid} | {auc:.6f} | {loss:.6f} | {acc:.4f} | {inj:.1f} | {det:.1f} | {resets:.1f} | {scale:.3f} | {state} | {transient} | {nf} |".format(
                task=row["task"],
                regime=row.get("regime", ""),
                arch=row.get("architecture", ""),
                family=row["method_family"],
                cfgid=row["config_id"],
                auc=float(row["early_loss_auc_mean"]),
                loss=float(row["final_loss_mean"]),
                acc=float(row["final_acc_mean"]),
                inj=float(row["injected_spike_count_mean"]),
                det=float(row["detected_spike_count_mean"]),
                resets=float(row["reset_count_mean"]),
                scale=float(row["norm_scale_mean"]) if math.isfinite(float(row["norm_scale_mean"])) else float("nan"),
                state=row["state_bytes_persistent"],
                transient=row["state_bytes_transient_upper"],
                nf=row["nonfinite_count"],
            )
        )
    lines.append("")
    lines.append("## Paired Seed Signs Vs Tuned AdamW")
    lines.append("")
    lines.append("Signs use `-` as better for final loss and early AUC, `+` as better for accuracy.")
    lines.append("")
    lines.append("| task | arch | family | loss signs | acc signs | early AUC signs |")
    lines.append("|---|---|---|---:|---:|---:|")
    for r in pairs:
        if r["seed"] == "signs":
            lines.append(
                f"| {r['task']} | {r.get('architecture', '')} | {r['method_family']} | {r['final_loss_delta']} | {r['final_acc_delta_pp']} | {r['early_auc_delta_frac']} |"
            )
    lines.append("")
    lines.append("## Artifacts")
    lines.append("")
    for name, artifact_path in artifacts.items():
        lines.append(f"- `{name}`: `{artifact_path}`")
    lines.append("")
    lines.append("## Limitations")
    lines.append("")
    lines.append("- This is a local proxy for GradientStabilizer/SPAM-like spike/norm control, not a pinned official implementation.")
    lines.append("- The spike stress is synthetic gradient contamination; it does not prove value on naturally spiky large-scale training.")
    lines.append("- The LR/WD/schedule grid is compact and matched across AdamW-family rows.")
    lines.append("- Transient memory is an upper-bound accounting field, not a fused-kernel peak-memory profile.")
    lines.append("- Single-process deterministic runs do not establish large-model throughput or distributed behavior.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(cfg: Config, command: str) -> dict[str, object]:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    logger = JsonlLogger(cfg.output_dir / "events.jsonl", cfg.run_id)
    logger.write(
        "run_start",
        "setup",
        0,
        "starting",
        config={
            "tasks": cfg.tasks,
            "seeds": cfg.seeds,
            "example_budget": cfg.example_budget,
            "batch_size": cfg.batch_size,
            "device": cfg.device,
            "torch_threads": cfg.torch_threads,
        },
        message="C55 spike/norm control probe starting",
    )
    started = time.perf_counter()
    all_rows: list[dict[str, object]] = []
    all_curves: list[dict[str, object]] = []
    specs = make_specs(cfg)
    for task_name in cfg.tasks:
        for seed in cfg.seeds:
            set_deterministic(seed, cfg.torch_threads)
            task = load_task(task_name, seed, cfg)
            device = torch.device(cfg.device)
            base_model = make_model(task, device)
            base_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
            max_steps = math.ceil(cfg.example_budget / cfg.batch_size)
            batches = [make_indices(task.x_train.shape[0], cfg.batch_size, seed, salt=i) for i in range(max_steps + 1)]
            for spec in specs:
                summary, curves = run_one(seed, task, spec, base_state, batches, cfg, logger)
                all_rows.append(summary)
                all_curves.extend(curves)
    by_config, best = aggregate(all_rows)
    budgets = tuning_budgets(specs)
    gates, gate = gate_rows(by_config, best, budgets)
    pairs = seed_pairs(all_rows, best)
    norm = normalized_rows(best, methodology_transient_as_state=True)
    norm_all = normalized_rows(best)
    total_wall = time.perf_counter() - started

    artifacts = {
        "seed_results": str(cfg.output_dir / "seed_results.csv"),
        "eval_curves": str(cfg.output_dir / "eval_curves.csv"),
        "aggregate": str(cfg.output_dir / "aggregate.csv"),
        "gate": str(cfg.output_dir / "gate.csv"),
        "seed_pairs": str(cfg.output_dir / "seed_pairs.csv"),
        "normalized_methodology": str(cfg.output_dir / "normalized_methodology.csv"),
        "normalized_all_controls": str(cfg.output_dir / "normalized_all_controls.csv"),
        "summary": str(cfg.output_dir / "summary.json"),
        "events": str(cfg.output_dir / "events.jsonl"),
        "report": str(cfg.report_path),
    }
    write_csv(Path(artifacts["seed_results"]), all_rows)
    write_csv(Path(artifacts["eval_curves"]), all_curves)
    write_csv(Path(artifacts["aggregate"]), by_config)
    write_csv(Path(artifacts["gate"]), gates)
    write_csv(Path(artifacts["seed_pairs"]), pairs)
    write_csv(Path(artifacts["normalized_methodology"]), norm)
    write_csv(Path(artifacts["normalized_all_controls"]), norm_all)
    summary = {
        "run_id": cfg.run_id,
        "decision": gate["decision"],
        "gate": gate,
        "artifacts": artifacts,
        "tasks": cfg.tasks,
        "seeds": cfg.seeds,
        "example_budget": cfg.example_budget,
        "total_wall_sec": total_wall,
        "command": command,
        "sources": {
            "cautious_optimizers_arxiv": "https://arxiv.org/abs/2411.16085",
            "nfnet_agc": "https://proceedings.mlr.press/v139/brock21a.html",
            "spam_like_source_label": "GradientStabilizer/SPAM-like local proxy; no pinned official implementation used",
        },
    }
    Path(artifacts["summary"]).write_text(json.dumps(json_safe(summary), indent=2, sort_keys=True), encoding="utf-8")
    write_report(cfg.report_path, cfg, command, by_config, best, gates, gate, pairs, artifacts, total_wall)
    logger.write("run_end", "done", 0, "completed", metrics={"total_wall_sec": total_wall}, artifacts=artifacts)
    return summary


def default_run_id(smoke: bool) -> str:
    suffix = "smoke" if smoke else "pilot"
    return f"C55_spike_norm_control_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{suffix}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", default="sklearn_digits_clean,sklearn_digits_spike")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--example-budget", type=int, default=2048)
    parser.add_argument("--eval-every-examples", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--digits-train-size", type=int, default=1200)
    parser.add_argument("--digits-eval-size", type=int, default=360)
    parser.add_argument("--image-train-size", type=int, default=2048)
    parser.add_argument("--image-eval-size", type=int, default=1024)
    parser.add_argument("--adamw-lrs", default="0.001,0.003,0.01")
    parser.add_argument("--adamw-wds", default="0,0.01")
    parser.add_argument("--schedules", default="constant")
    parser.add_argument("--agc-clips", default="0.01")
    parser.add_argument("--global-clips", default="1.0")
    parser.add_argument("--spike-thresholds", default="2.0,3.0")
    parser.add_argument("--spike-targets", default="1.0")
    parser.add_argument("--injected-spike-steps", default="8,20")
    parser.add_argument("--spike-scale", type=float, default=25.0)
    parser.add_argument("--spike-noise", type=float, default=1.0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--report-path", type=Path, default=Path("/workspace/reports/C55_spike_norm_control.md"))
    parser.add_argument("--run-id", default="")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)

    if args.smoke:
        args.tasks = "sklearn_digits_clean,sklearn_digits_spike"
        args.seeds = "0"
        args.example_budget = min(args.example_budget, 512)
        args.eval_every_examples = min(args.eval_every_examples, 128)
        args.adamw_lrs = "0.003"
        args.adamw_wds = "0"
        args.schedules = "constant"
        args.agc_clips = "0.01"
        args.global_clips = "1.0"
        args.spike_thresholds = "2.0"
        args.spike_targets = "1.0"
        args.injected_spike_steps = "2,5"

    run_id = args.run_id or default_run_id(args.smoke)
    output_dir = args.output_dir or Path("/workspace/research/cycle-spike-norm-control/artifacts") / run_id
    cfg = Config(
        tasks=parse_csv_strings(args.tasks),
        seeds=parse_csv_ints(args.seeds),
        example_budget=args.example_budget,
        eval_every_examples=args.eval_every_examples,
        batch_size=args.batch_size,
        digits_train_size=args.digits_train_size,
        digits_eval_size=args.digits_eval_size,
        image_train_size=args.image_train_size,
        image_eval_size=args.image_eval_size,
        adamw_lrs=parse_csv_floats(args.adamw_lrs),
        adamw_wds=parse_csv_floats(args.adamw_wds),
        schedules=parse_csv_schedule_strings(args.schedules),
        agc_clips=parse_csv_floats(args.agc_clips),
        global_clips=parse_csv_floats(args.global_clips),
        spike_thresholds=parse_csv_floats(args.spike_thresholds),
        spike_targets=parse_csv_floats(args.spike_targets),
        injected_spike_steps=parse_csv_ints(args.injected_spike_steps),
        spike_scale=args.spike_scale,
        spike_noise=args.spike_noise,
        device=args.device,
        torch_threads=args.torch_threads,
        output_dir=output_dir,
        report_path=args.report_path,
        run_id=run_id,
        smoke=args.smoke,
    )
    command = "uv run python " + " ".join(shlex.quote(part) for part in [str(Path(__file__)), *sys.argv[1:]])
    summary = run(cfg, command)
    print(json.dumps(json_safe(summary), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
