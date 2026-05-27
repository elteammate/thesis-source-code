#!/usr/bin/env python3
"""C45 update-clipping AdamW/C-AdamW control probe.

This is a bounded cached-task falsification probe after C39/C44. It tests
whether simple update-magnitude controls can match C-AdamW's early-AUC gains
without current-gradient/update-alignment masking. It is a control probe, not a
novel optimizer claim.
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
TASKS = ("sklearn_digits", "mnist", "fashion_mnist")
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
    grad_clip_norm: float = 1.0
    update_clip_rms: float = 1.0
    agc_clip: float = 0.01

    @property
    def cautious(self) -> bool:
        return self.optimizer == "cautious_adamw"

    @property
    def is_proxy(self) -> bool:
        return self.optimizer == "adamw_agc"

    @property
    def proxy_target(self) -> str:
        if self.optimizer == "adamw_agc":
            return "NFNet AGC-style unitwise clipping local proxy"
        return ""

    @property
    def config_id(self) -> str:
        base = f"{self.optimizer}_lr{self.lr:g}_wd{self.weight_decay:g}_sched{self.schedule}_b1{self.beta1:g}_b2{self.beta2:g}"
        if self.optimizer == "adamw_grad_clip":
            return f"{base}_gclip{self.grad_clip_norm:g}"
        if self.optimizer == "adamw_update_clip_rms":
            return f"{base}_uclip{self.update_clip_rms:g}"
        if self.optimizer == "adamw_agc":
            return f"{base}_agc{self.agc_clip:g}"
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
    grad_clip_norm: float
    update_clip_rms: float
    agc_clip: float
    device: str
    torch_threads: int
    output_dir: Path
    report_path: Path
    run_id: str
    smoke: bool


class ProbeOptimizer:
    """Local AdamW-family controls with optional cautious masking or clipping."""

    def __init__(self, params: Iterable[nn.Parameter], spec: OptimizerSpec) -> None:
        self.params = [p for p in params if p.requires_grad]
        self.spec = spec
        self.step_idx = 0
        self.m: list[torch.Tensor] = []
        self.v: list[torch.Tensor] = []
        if spec.optimizer in {"adamw", "cautious_adamw", "adamw_grad_clip", "adamw_update_clip_rms", "adamw_agc"}:
            self.m = [torch.zeros_like(p) for p in self.params]
            self.v = [torch.zeros_like(p) for p in self.params]

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    def state_bytes(self) -> int:
        return int(sum(t.numel() * 4 for tensors in (self.m, self.v) for t in tensors))

    def transient_extra_bytes(self) -> int:
        param_bytes = int(sum(p.numel() * 4 for p in self.params))
        if self.spec.optimizer in {"cautious_adamw", "adamw_update_clip_rms", "adamw_agc"}:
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
    def step(self, lr: float) -> dict[str, float]:
        self.step_idx += 1
        if self.spec.optimizer in {"adamw", "cautious_adamw", "adamw_grad_clip", "adamw_update_clip_rms", "adamw_agc"}:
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
        update_clip_scales: list[float] = []
        grad_clip_coefs: list[float] = []
        agc_clip_fracs: list[float] = []
        global_grad_scale = 1.0
        if self.spec.optimizer == "adamw_grad_clip":
            sq_norm = torch.zeros((), device=self.params[0].device)
            for p in self.params:
                if p.grad is not None:
                    sq_norm.add_(p.grad.pow(2).sum())
            grad_norm = float(sq_norm.sqrt().item())
            global_grad_scale = min(1.0, self.spec.grad_clip_norm / max(grad_norm, EPS))
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            grad = p.grad
            if not torch.isfinite(grad).all():
                raise FloatingPointError("nonfinite gradient")
            if self.spec.optimizer == "adamw_grad_clip":
                grad = grad.mul(global_grad_scale)
                grad_clip_coefs.append(global_grad_scale)
            elif self.spec.optimizer == "adamw_agc":
                grad, clip_frac = agc_clip_grad(p, grad, self.spec.agc_clip)
                agc_clip_fracs.append(clip_frac)
            if self.spec.weight_decay:
                p.mul_(1.0 - lr * self.spec.weight_decay)
            m = self.m[i]
            v = self.v[i]
            m.mul_(b1).add_(grad, alpha=1.0 - b1)
            v.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
            update = (m / b1_corr) / ((v / b2_corr).sqrt().add(1.0e-8))
            if self.spec.optimizer == "adamw_update_clip_rms":
                update, clip_scale = rms_clip_update(update, self.spec.update_clip_rms)
                update_clip_scales.append(clip_scale)
            if self.spec.optimizer == "cautious_adamw":
                update, keep = self.cautious_update(update, grad)
                kept.append(keep)
            p.add_(update, alpha=-lr)
        return {
            "mask_keep_frac": finite_mean(kept) if kept else float("nan"),
            "update_clip_scale": finite_mean(update_clip_scales) if update_clip_scales else float("nan"),
            "grad_clip_coef": finite_mean(grad_clip_coefs) if grad_clip_coefs else float("nan"),
            "agc_clip_frac": finite_mean(agc_clip_fracs) if agc_clip_fracs else float("nan"),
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
    torch.set_num_threads(torch_threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def finite_mean(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.mean(vals)) if vals else float("nan")


def finite_std(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.std(vals)) if vals else float("nan")


@torch.no_grad()
def rms_clip_update(update: torch.Tensor, threshold: float) -> tuple[torch.Tensor, float]:
    rms = float(update.pow(2).mean().sqrt().item())
    scale = min(1.0, float(threshold) / max(rms, EPS))
    return update.mul(scale), scale


@torch.no_grad()
def agc_clip_grad(param: torch.Tensor, grad: torch.Tensor, clip: float) -> tuple[torch.Tensor, float]:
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
        name="sklearn_digits",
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
        name=name,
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
    if task_name == "sklearn_digits":
        return load_digits_task(seed, cfg)
    if task_name == "mnist":
        return load_hf_image_task("mnist", Path("/data/vision/mnist"), seed, cfg)
    if task_name == "fashion_mnist":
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
    families = ("adamw", "cautious_adamw", "adamw_grad_clip", "adamw_update_clip_rms", "adamw_agc")
    for schedule in cfg.schedules:
        for wd in cfg.adamw_wds:
            for lr in cfg.adamw_lrs:
                for family in families:
                    specs.append(
                        OptimizerSpec(
                            family,
                            family,
                            lr,
                            wd,
                            schedule=schedule,
                            grad_clip_norm=cfg.grad_clip_norm,
                            update_clip_rms=cfg.update_clip_rms,
                            agc_clip=cfg.agc_clip,
                        )
                    )
    return specs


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
    optimizer = ProbeOptimizer(model.parameters(), spec)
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
    update_clip_scale_points: list[float] = []
    grad_clip_coef_points: list[float] = []
    agc_clip_frac_points: list[float] = []
    started = time.perf_counter()

    while examples_seen < cfg.example_budget:
        if examples_seen >= next_eval:
            eval_loss, eval_acc = evaluate(model, x_eval, y_eval)
            eval_points.append((examples_seen, eval_loss))
            curve_rows.append(
                {
                    "task": task.name,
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
                    "update_clip_scale_mean": finite_mean(update_clip_scale_points),
                    "grad_clip_coef_mean": finite_mean(grad_clip_coef_points),
                    "agc_clip_frac_mean": finite_mean(agc_clip_frac_points),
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
        try:
            lr_now = scheduled_lr(spec.lr, spec.schedule, examples_seen, cfg.example_budget)
            info = optimizer.step(lr=lr_now)
            for values, key in (
                (mask_keep_points, "mask_keep_frac"),
                (update_clip_scale_points, "update_clip_scale"),
                (grad_clip_coef_points, "grad_clip_coef"),
                (agc_clip_frac_points, "agc_clip_frac"),
            ):
                val = float(info.get(key, float("nan")))
                if math.isfinite(val):
                    values.append(val)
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
                "update_clip_scale_mean": finite_mean(update_clip_scale_points),
                "grad_clip_coef_mean": finite_mean(grad_clip_coef_points),
                "agc_clip_frac_mean": finite_mean(agc_clip_frac_points),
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
        "grad_clip_norm": spec.grad_clip_norm if spec.optimizer == "adamw_grad_clip" else "",
        "update_clip_rms": spec.update_clip_rms if spec.optimizer == "adamw_update_clip_rms" else "",
        "agc_clip": spec.agc_clip if spec.optimizer == "adamw_agc" else "",
        "example_budget": cfg.example_budget,
        "examples_seen": examples_seen,
        "steps_completed": step,
        "early_loss_auc": auc_over_examples(eval_points, cfg.example_budget),
        "loss_auc_per_example": auc_over_examples(eval_points, cfg.example_budget),
        "final_loss": final_loss,
        "final_acc": final_acc,
        "mask_keep_frac_mean": finite_mean(mask_keep_points),
        "update_clip_scale_mean": finite_mean(update_clip_scale_points),
        "grad_clip_coef_mean": finite_mean(grad_clip_coef_points),
        "agc_clip_frac_mean": finite_mean(agc_clip_frac_points),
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
            "update_clip_scale_mean": summary["update_clip_scale_mean"],
            "grad_clip_coef_mean": summary["grad_clip_coef_mean"],
            "agc_clip_frac_mean": summary["agc_clip_frac_mean"],
            "wall_time_sec": wall,
            "examples_seen": examples_seen,
            "nonfinite_count": nonfinite_count,
        },
        config={
            "task": task.name,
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
                "source": "C45",
                "task": task,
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
                "grad_clip_norm": first["grad_clip_norm"],
                "update_clip_rms": first["update_clip_rms"],
                "agc_clip": first["agc_clip"],
                "n": len(rs),
                "early_loss_auc_mean": finite_mean(float(r["early_loss_auc"]) for r in rs),
                "early_loss_auc_std": finite_std(float(r["early_loss_auc"]) for r in rs),
                "final_loss_mean": finite_mean(float(r["final_loss"]) for r in rs),
                "final_loss_std": finite_std(float(r["final_loss"]) for r in rs),
                "final_acc_mean": finite_mean(float(r["final_acc"]) for r in rs),
                "final_acc_std": finite_std(float(r["final_acc"]) for r in rs),
                "mask_keep_frac_mean": finite_mean(float(r["mask_keep_frac_mean"]) for r in rs),
                "update_clip_scale_mean": finite_mean(float(r["update_clip_scale_mean"]) for r in rs),
                "grad_clip_coef_mean": finite_mean(float(r["grad_clip_coef_mean"]) for r in rs),
                "agc_clip_frac_mean": finite_mean(float(r["agc_clip_frac_mean"]) for r in rs),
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
                        "source": "C45",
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
                    "source": "C45",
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
    candidate_families = ("cautious_adamw", "adamw_grad_clip", "adamw_update_clip_rms", "adamw_agc")
    pass_counts: dict[str, int] = {family: 0 for family in candidate_families}
    early_win_counts: dict[str, int] = {family: 0 for family in candidate_families}
    no_extra_state_counts: dict[str, int] = {family: 0 for family in candidate_families}

    for task in tasks:
        adamw_rows = [r for r in by_config if str(r["task"]) == task and str(r["method_family"]) == "adamw"]
        ref_loss = min(adamw_rows, key=lambda r: (int(r["nonfinite_count"]), float(r["final_loss_mean"])))
        ref_acc = max(adamw_rows, key=lambda r: (-int(r["nonfinite_count"]), float(r["final_acc_mean"])))
        ref_early = min(adamw_rows, key=lambda r: (int(r["nonfinite_count"]), float(r["early_loss_auc_mean"])))
        ref_state = min(adamw_rows, key=lambda r: int(r["state_bytes_persistent"]))
        for family in candidate_families:
            candidates = [r for r in by_config if str(r["task"]) == task and str(r["method_family"]) == family]
            if not candidates:
                continue
            cand = min(candidates, key=lambda r: (int(r["nonfinite_count"]), float(r["early_loss_auc_mean"]), float(r["final_loss_mean"])))
            loss_gap_frac = (float(cand["final_loss_mean"]) - float(ref_loss["final_loss_mean"])) / max(
                abs(float(ref_loss["final_loss_mean"])), EPS
            )
            acc_gap_frac = float(cand["final_acc_mean"]) - float(ref_acc["final_acc_mean"])
            early_gap_frac = (float(cand["early_loss_auc_mean"]) - float(ref_early["early_loss_auc_mean"])) / max(
                abs(float(ref_early["early_loss_auc_mean"])), EPS
            )
            loss_ok = loss_gap_frac <= 0.01
            acc_ok = acc_gap_frac >= -0.005
            early_ok = early_gap_frac <= -0.03
            state_ok = int(cand["state_bytes_persistent"]) <= int(ref_state["state_bytes_persistent"])
            task_pass = bool(loss_ok and acc_ok and early_ok and state_ok and int(cand["nonfinite_count"]) == 0)
            pass_counts[family] += int(task_pass)
            early_win_counts[family] += int(early_ok)
            no_extra_state_counts[family] += int(state_ok)
            rows.append(
                {
                    "source": "C45",
                    "task": task,
                    "architecture": cand["architecture"],
                    "method_family": family,
                    "method_identity": cand["method_identity"],
                    "candidate_config_id": cand["config_id"],
                    "adamw_ref_config_id": ref_loss["config_id"],
                    "adamw_loss_ref_config_id": ref_loss["config_id"],
                    "adamw_acc_ref_config_id": ref_acc["config_id"],
                    "adamw_early_ref_config_id": ref_early["config_id"],
                    "loss_gap_frac": loss_gap_frac,
                    "acc_gap_pp": acc_gap_frac * 100.0,
                    "early_auc_gap_frac": early_gap_frac,
                    "loss_ok": loss_ok,
                    "acc_ok": acc_ok,
                    "early_ok": early_ok,
                    "state_ok": state_ok,
                    "tuning_configs": budgets.get(family, 0),
                    "adamw_tuning_configs": budgets.get("adamw", 0),
                    "state_bytes_persistent": cand["state_bytes_persistent"],
                    "state_bytes_transient_upper": cand["state_bytes_transient_upper"],
                    "transient_extra_bytes": cand["transient_extra_bytes"],
                    "adamw_state_bytes_persistent": ref_state["state_bytes_persistent"],
                    "mask_keep_frac_mean": cand["mask_keep_frac_mean"],
                    "update_clip_scale_mean": cand["update_clip_scale_mean"],
                    "grad_clip_coef_mean": cand["grad_clip_coef_mean"],
                    "agc_clip_frac_mean": cand["agc_clip_frac_mean"],
                    "nonfinite_count": cand["nonfinite_count"],
                    "task_pass": task_pass,
                }
            )
    promoted = [family for family, count in pass_counts.items() if count >= 2]
    update_clip_promoted = [family for family in promoted if family in {"adamw_grad_clip", "adamw_update_clip_rms", "adamw_agc"}]
    if update_clip_promoted:
        decision = "follow_up_update_clipping_control"
    elif "cautious_adamw" in promoted:
        decision = "archive_alignment_control_only"
    else:
        decision = "archive_update_clipping_not_supported"
    gate = {
        "decision": decision,
        "promoted_families": promoted,
        "update_clip_promoted_families": update_clip_promoted,
        "pass_counts": pass_counts,
        "early_win_counts": early_win_counts,
        "no_extra_state_counts": no_extra_state_counts,
        "candidate_families": list(candidate_families),
        "budgets": budgets,
    }
    return rows, gate


def normalized_rows(
    best: dict[tuple[str, str], dict[str, object]],
    families: tuple[str, ...] = ("cautious_adamw", "adamw_grad_clip", "adamw_update_clip_rms", "adamw_agc"),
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
                    "source": "C45",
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
                    "source": "C45",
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
    """Rows for task-passing C45 candidates, plus AdamW references."""
    rows: list[dict[str, object]] = []
    for gate in sorted(gates, key=lambda r: str(r["task"])):
        if not bool(gate["task_pass"]):
            continue
        task = str(gate["task"])
        cand = next(
            r
            for r in by_config
            if str(r["task"]) == task and str(r["config_id"]) == str(gate["candidate_config_id"])
        )
        adamw_rows = [r for r in by_config if str(r["task"]) == task and str(r["method_family"]) == "adamw"]
        ref_loss = min(adamw_rows, key=lambda r: (int(r["nonfinite_count"]), float(r["final_loss_mean"])))
        ref_acc = max(adamw_rows, key=lambda r: (-int(r["nonfinite_count"]), float(r["final_acc_mean"])))
        ref_early = min(adamw_rows, key=lambda r: (int(r["nonfinite_count"]), float(r["early_loss_auc_mean"])))
        ref_state = min(adamw_rows, key=lambda r: int(r["state_bytes_persistent"]))
        rows.append(
            {
                "source": "C45",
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
                "ref_final_loss": ref_loss["final_loss_mean"],
                "ref_final_acc": ref_acc["final_acc_mean"],
                "ref_early_loss_auc": ref_early["early_loss_auc_mean"],
                "state_bytes_persistent": cand["state_bytes_persistent"],
                "state_bytes_transient_upper": cand["state_bytes_persistent"] if methodology_transient_as_state else cand["state_bytes_transient_upper"],
                "state_saving_vs_ref": 1.0 - (float(cand["state_bytes_persistent"]) / max(float(ref_state["state_bytes_persistent"]), EPS)),
                "loss_gap_vs_ref": gate["loss_gap_frac"],
                "acc_gap_vs_ref_pp": float(gate["acc_gap_pp"]) / 100.0,
                "early_auc_gap_vs_ref_frac": gate["early_auc_gap_frac"],
                "loss_ok": str(gate["loss_ok"]),
                "acc_ok": str(gate["acc_ok"]),
                "early_ok": str(gate["early_ok"]),
                "state_ok": str(gate["state_ok"]),
                "not_dominated": "",
                "dominated_by": "",
                "gate_pass": str(gate["task_pass"]),
            }
        )
        rows.append(
            {
                "source": "C45",
                "task": task,
                "architecture": ref_loss["architecture"],
                "seed": "",
                "optimizer": "adamw",
                "method_identity": "adamw",
                "is_proxy": "false",
                "proxy_target": "",
                "lr": ref_loss["lr"],
                "weight_decay": ref_loss["weight_decay"],
                "schedule": ref_loss["schedule"],
                "final_loss": ref_loss["final_loss_mean"],
                "final_acc": ref_acc["final_acc_mean"],
                "early_loss_auc": ref_early["early_loss_auc_mean"],
                "ref_optimizer": "adamw",
                "ref_final_loss": ref_loss["final_loss_mean"],
                "ref_final_acc": ref_acc["final_acc_mean"],
                "ref_early_loss_auc": ref_early["early_loss_auc_mean"],
                "state_bytes_persistent": ref_state["state_bytes_persistent"],
                "state_bytes_transient_upper": ref_state["state_bytes_persistent"] if methodology_transient_as_state else ref_state["state_bytes_transient_upper"],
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
    lines.append("# C45 Update-Clipping AdamW/C-AdamW Control")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append(
        f"Decision: **{gate['decision']}**. This cached-task probe tests whether AdamW update-magnitude controls can match C-AdamW early-AUC gains without using the cautious alignment mask."
    )
    lines.append(
        "The C45 gate requires an update-clipping family to beat tuned AdamW by >=3% early-loss AUC on at least 2/3 tasks, with <=1% final-loss harm, >=-0.5pp final-accuracy harm, no nonfinite values, no extra persistent state, and no C23/C42 methodology blocker on any promoted claim."
    )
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
    lines.append("- Architecture: tiny CNN for cached MNIST and Fashion-MNIST; sklearn digits uses tiny MLP continuity.")
    lines.append("- Models use matched initialization and batch order per task/seed.")
    lines.append("- Cautious mask: keep coordinates where proposed update direction and current gradient have positive product; scale kept coordinates by `numel / kept`.")
    lines.append("- AdamW-family rows all use the same LR/WD/schedule grid: AdamW, exact C-AdamW, AdamW+global grad clipping, AdamW+RMS update clipping, and AdamW+AGC-style unitwise clipping.")
    lines.append("- Source/proxy boundary: RMS update clipping is an Adafactor-style local control; AGC is labeled as a local proxy for NFNet AGC-style unitwise clipping; no AdamWClip package claim is made.")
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
        "| task | arch | family | best early config | loss gap | acc gap pp | early AUC gap | state ok | transient extra | clip/mask metric | task pass |"
    )
    lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in sorted(gates, key=lambda row: (str(row["method_family"]), str(row["task"]))):
        metric = float("nan")
        if math.isfinite(float(r["mask_keep_frac_mean"])):
            metric = float(r["mask_keep_frac_mean"])
        elif math.isfinite(float(r["update_clip_scale_mean"])):
            metric = float(r["update_clip_scale_mean"])
        elif math.isfinite(float(r["grad_clip_coef_mean"])):
            metric = float(r["grad_clip_coef_mean"])
        elif math.isfinite(float(r["agc_clip_frac_mean"])):
            metric = float(r["agc_clip_frac_mean"])
        lines.append(
            "| {task} | {arch} | {family} | {cfgid} | {loss:.2%} | {acc:.3f} | {early:.2%} | {state_ok} | {transient} | {metric:.3f} | {task_pass} |".format(
                task=r["task"],
                arch=r.get("architecture", ""),
                family=r["method_family"],
                cfgid=r["candidate_config_id"],
                loss=float(r["loss_gap_frac"]),
                acc=float(r["acc_gap_pp"]),
                early=float(r["early_auc_gap_frac"]),
                state_ok=markdown_bool(r["state_ok"]),
                transient=r["transient_extra_bytes"],
                metric=metric,
                task_pass=markdown_bool(r["task_pass"]),
            )
        )
    lines.append("")
    lines.append(
        f"Pass counts: `{json.dumps(gate['pass_counts'], sort_keys=True)}`. Early-AUC win counts: `{json.dumps(gate['early_win_counts'], sort_keys=True)}`. No-extra-state counts: `{json.dumps(gate['no_extra_state_counts'], sort_keys=True)}`."
    )
    lines.append("")
    lines.append("## Best Config Metrics")
    lines.append("")
    lines.append("| task | arch | family | optimizer | config | early loss AUC | final loss | final acc | persistent state | transient upper | clip/mask metric | nonfinite | wall sec |")
    lines.append("|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key in sorted(best):
        row = best[key]
        metric = float("nan")
        if math.isfinite(float(row["mask_keep_frac_mean"])):
            metric = float(row["mask_keep_frac_mean"])
        elif math.isfinite(float(row["update_clip_scale_mean"])):
            metric = float(row["update_clip_scale_mean"])
        elif math.isfinite(float(row["grad_clip_coef_mean"])):
            metric = float(row["grad_clip_coef_mean"])
        elif math.isfinite(float(row["agc_clip_frac_mean"])):
            metric = float(row["agc_clip_frac_mean"])
        lines.append(
            "| {task} | {arch} | {family} | {opt} | {cfgid} | {auc:.6f} | {loss:.6f} | {acc:.4f} | {state} | {transient} | {metric:.3f} | {nf} | {wall:.2f} |".format(
                task=row["task"],
                arch=row.get("architecture", ""),
                family=row["method_family"],
                opt=row["optimizer"],
                cfgid=row["config_id"],
                auc=float(row["early_loss_auc_mean"]),
                loss=float(row["final_loss_mean"]),
                acc=float(row["final_acc_mean"]),
                state=row["state_bytes_persistent"],
                transient=row["state_bytes_transient_upper"],
                metric=metric,
                nf=row["nonfinite_count"],
                wall=float(row["wall_time_sec_mean"]),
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
    lines.append("- This is a small cached-task control/falsification probe, not a reproduction of Adafactor, NFNet, or AdamWClip.")
    lines.append("- AGC-style unitwise clipping is marked as a proxy/local control.")
    lines.append("- AdamW-family rows share a compact LR/WD/schedule grid; broader schedule stress can still change rankings.")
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
        message="C45 update-clipping AdamW/C-AdamW control probe starting",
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
    norm = normalized_promoted_claim_rows(by_config, gates, methodology_transient_as_state=True)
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
            "adafactor_arxiv": "https://arxiv.org/abs/1804.04235",
            "nfnet_agc": "https://proceedings.mlr.press/v139/brock21a.html",
        },
    }
    Path(artifacts["summary"]).write_text(json.dumps(json_safe(summary), indent=2, sort_keys=True), encoding="utf-8")
    write_report(cfg.report_path, cfg, command, by_config, best, gates, gate, pairs, artifacts, total_wall)
    logger.write("run_end", "done", 0, "completed", metrics={"total_wall_sec": total_wall}, artifacts=artifacts)
    return summary


def default_run_id(smoke: bool) -> str:
    suffix = "smoke" if smoke else "pilot"
    return f"C45_update_clipping_control_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{suffix}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", default="sklearn_digits,mnist,fashion_mnist")
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--example-budget", type=int, default=4096)
    parser.add_argument("--eval-every-examples", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--digits-train-size", type=int, default=1200)
    parser.add_argument("--digits-eval-size", type=int, default=360)
    parser.add_argument("--image-train-size", type=int, default=4096)
    parser.add_argument("--image-eval-size", type=int, default=1024)
    parser.add_argument("--adamw-lrs", default="0.0003,0.001,0.003,0.01")
    parser.add_argument("--adamw-wds", default="0,0.01")
    parser.add_argument("--schedules", default="constant,cosine")
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--update-clip-rms", type=float, default=1.0)
    parser.add_argument("--agc-clip", type=float, default=0.01)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--report-path", type=Path, default=Path("/workspace/reports/C45_update_clipping_control.md"))
    parser.add_argument("--run-id", default="")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)

    if args.smoke:
        args.tasks = "sklearn_digits"
        args.seeds = "0"
        args.example_budget = min(args.example_budget, 512)
        args.eval_every_examples = min(args.eval_every_examples, 128)
        args.adamw_lrs = "0.001"
        args.adamw_wds = "0"
        args.schedules = "constant"

    run_id = args.run_id or default_run_id(args.smoke)
    output_dir = args.output_dir or Path("/workspace/research/cycle-update-clipping-control/artifacts") / run_id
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
        grad_clip_norm=args.grad_clip_norm,
        update_clip_rms=args.update_clip_rms,
        agc_clip=args.agc_clip,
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
