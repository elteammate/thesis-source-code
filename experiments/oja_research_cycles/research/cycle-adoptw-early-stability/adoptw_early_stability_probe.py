#!/usr/bin/env python3
"""C54 ADOPTW early-stability fast-lane probe.

This script is intentionally self-contained. It implements a source-faithful
single-tensor ADOPTW path from the official iShohei220/adopt semantics, plus
matched AdamW, C-AdamW, unclipped ADOPTW, and one delayed-denominator guard
control for cached small-task early stability.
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
SOURCE = "C54"
TASKS = ("sklearn_digits", "mnist", "fashion_mnist")
EPS = 1.0e-12
LOSS_TOL = 0.01
ACC_TOL = -0.005
EARLY_GAIN = 0.03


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


@dataclass(frozen=True)
class TaskData:
    name: str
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
    schedule: str
    beta1: float
    beta2: float
    eps: float = 1.0e-6

    @property
    def config_id(self) -> str:
        return (
            f"{self.optimizer}_{self.schedule}_lr{self.lr:g}_wd{self.weight_decay:g}"
            f"_b1{self.beta1:g}_b2{self.beta2:g}"
        )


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
    weight_decays: tuple[float, ...]
    beta2s: tuple[float, ...]
    schedules: tuple[str, ...]
    include_guard: bool
    device: str
    torch_threads: int
    output_dir: Path
    report_path: Path
    run_id: str
    smoke: bool


class ProbeOptimizer:
    """Local AdamW/C-AdamW/ADOPTW implementations for exact step instrumentation."""

    def __init__(self, params: Iterable[nn.Parameter], spec: OptimizerSpec, total_steps: int) -> None:
        self.params = [p for p in params if p.requires_grad]
        self.spec = spec
        self.total_steps = max(int(total_steps), 1)
        self.step_idx = 0
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    def state_bytes(self) -> int:
        return int(sum(t.numel() * t.element_size() for tensors in (self.m, self.v) for t in tensors))

    def lr_now(self) -> float:
        if self.spec.schedule == "constant":
            return self.spec.lr
        if self.spec.schedule == "cosine":
            if self.total_steps <= 1:
                return self.spec.lr
            progress = min(max(self.step_idx / float(self.total_steps - 1), 0.0), 1.0)
            return self.spec.lr * 0.5 * (1.0 + math.cos(math.pi * progress))
        raise ValueError(f"unknown schedule: {self.spec.schedule}")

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
        if self.spec.optimizer == "adamw":
            return self._adamw_step(cautious=False)
        if self.spec.optimizer == "cautious_adamw":
            return self._adamw_step(cautious=True)
        if self.spec.optimizer in {"adoptw_clipped", "adoptw_unclipped"}:
            return self._adoptw_step(clipped=self.spec.optimizer == "adoptw_clipped")
        if self.spec.optimizer == "delayed_denom_guard":
            return self._delayed_denom_guard_step()
        raise ValueError(f"unknown optimizer: {self.spec.optimizer}")

    @torch.no_grad()
    def _adamw_step(self, cautious: bool) -> dict[str, float]:
        lr = self.lr_now()
        self.step_idx += 1
        b1 = self.spec.beta1
        b2 = self.spec.beta2
        b1_corr = max(1.0 - b1**self.step_idx, EPS)
        b2_corr = max(1.0 - b2**self.step_idx, EPS)
        kept: list[float] = []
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
            update = (m / b1_corr) / ((v / b2_corr).sqrt().add(1.0e-8))
            if cautious:
                update, keep = self.cautious_update(update, grad)
                kept.append(keep)
            p.add_(update, alpha=-lr)
        return {
            "lr": lr,
            "mask_keep_frac": finite_mean(kept) if kept else float("nan"),
            "clip_frac": float("nan"),
            "clip_value": float("nan"),
            "skipped_update": 0.0,
        }

    @torch.no_grad()
    def _adoptw_step(self, clipped: bool) -> dict[str, float]:
        lr = self.lr_now()
        b1 = self.spec.beta1
        b2 = self.spec.beta2
        clip_fracs: list[float] = []
        clip_values: list[float] = []
        if self.step_idx == 0:
            for i, p in enumerate(self.params):
                if p.grad is None:
                    continue
                grad = p.grad
                if not torch.isfinite(grad).all():
                    raise FloatingPointError("nonfinite gradient")
                self.v[i].addcmul_(grad, grad)
            self.step_idx += 1
            return {
                "lr": lr,
                "mask_keep_frac": float("nan"),
                "clip_frac": float("nan"),
                "clip_value": float("nan"),
                "skipped_update": 1.0,
            }
        clip_value = float(self.step_idx**0.25) if clipped else float("nan")
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            grad = p.grad
            if not torch.isfinite(grad).all():
                raise FloatingPointError("nonfinite gradient")
            denom = self.v[i].sqrt().clamp_min(self.spec.eps)
            normed_grad = grad / denom
            if clipped:
                clip_fracs.append(float((normed_grad.abs() > clip_value).float().mean().item()))
                clip_values.append(clip_value)
                normed_grad = normed_grad.clamp(-clip_value, clip_value)
            self.m[i].lerp_(normed_grad, 1.0 - b1)
            if self.spec.weight_decay:
                p.add_(p, alpha=-lr * self.spec.weight_decay)
            p.add_(self.m[i], alpha=-lr)
            self.v[i].mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
        self.step_idx += 1
        return {
            "lr": lr,
            "mask_keep_frac": float("nan"),
            "clip_frac": finite_mean(clip_fracs),
            "clip_value": finite_mean(clip_values),
            "skipped_update": 0.0,
        }

    @torch.no_grad()
    def _delayed_denom_guard_step(self) -> dict[str, float]:
        lr = self.lr_now()
        b1 = self.spec.beta1
        b2 = self.spec.beta2
        if self.step_idx == 0:
            for i, p in enumerate(self.params):
                if p.grad is None:
                    continue
                grad = p.grad
                if not torch.isfinite(grad).all():
                    raise FloatingPointError("nonfinite gradient")
                self.m[i].add_(grad, alpha=1.0 - b1)
                self.v[i].addcmul_(grad, grad)
            self.step_idx += 1
            return {"lr": lr, "mask_keep_frac": float("nan"), "clip_frac": float("nan"), "clip_value": float("nan"), "skipped_update": 1.0}
        self.step_idx += 1
        b1_corr = max(1.0 - b1**self.step_idx, EPS)
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            grad = p.grad
            if not torch.isfinite(grad).all():
                raise FloatingPointError("nonfinite gradient")
            if self.spec.weight_decay:
                p.add_(p, alpha=-lr * self.spec.weight_decay)
            self.m[i].mul_(b1).add_(grad, alpha=1.0 - b1)
            update = (self.m[i] / b1_corr) / self.v[i].sqrt().clamp_min(self.spec.eps)
            p.add_(update, alpha=-lr)
            self.v[i].mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
        return {"lr": lr, "mask_keep_frac": float("nan"), "clip_frac": float("nan"), "clip_value": float("nan"), "skipped_update": 0.0}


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


def parse_csv_strings(text: str, allowed: tuple[str, ...] | None = None) -> tuple[str, ...]:
    vals = tuple(part.strip() for part in text.split(",") if part.strip())
    if not vals:
        raise ValueError("expected at least one value")
    if allowed is not None:
        unknown = sorted(set(vals) - set(allowed))
        if unknown:
            raise ValueError(f"unknown values: {unknown}")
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


def image_to_tensor(image: object) -> torch.Tensor:
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[..., 0]
    return torch.from_numpy(arr).div(255.0)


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
    return TaskData(name, 28 * 28, 128, x_train, y_train, x_eval, y_eval, f"datasets.load_from_disk({path})")


def load_sklearn_digits_task(seed: int, cfg: Config) -> TaskData:
    data = load_digits()
    x = data.data.astype(np.float32) / 16.0
    y = data.target.astype(np.int64)
    x_train, x_eval, y_train, y_eval = train_test_split(
        x,
        y,
        test_size=0.25,
        random_state=20260501,
        stratify=y,
    )
    rng = np.random.default_rng(seed + 23_023)
    train_n = min(cfg.digits_train_size, len(x_train))
    eval_n = min(cfg.digits_eval_size, len(x_eval))
    train_idx = rng.choice(len(x_train), size=train_n, replace=False)
    eval_idx = rng.choice(len(x_eval), size=eval_n, replace=False)
    return TaskData(
        "sklearn_digits",
        8 * 8,
        64,
        torch.from_numpy(x_train[train_idx]),
        torch.from_numpy(y_train[train_idx]).long(),
        torch.from_numpy(x_eval[eval_idx]),
        torch.from_numpy(y_eval[eval_idx]).long(),
        "sklearn.datasets.load_digits stratified split",
    )


def load_task(task_name: str, seed: int, cfg: Config) -> TaskData:
    if task_name == "sklearn_digits":
        return load_sklearn_digits_task(seed, cfg)
    if task_name == "mnist":
        return load_hf_image_task("mnist", Path("/data/vision/mnist"), seed, cfg)
    if task_name == "fashion_mnist":
        return load_hf_image_task("fashion_mnist", Path("/data/vision/fashion_mnist"), seed, cfg)
    raise ValueError(f"unknown task: {task_name}")


def make_model(task: TaskData, device: torch.device) -> TinyMLP:
    return TinyMLP(task.in_dim, task.hidden).to(device)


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
    methods = [
        ("adamw", "adamw"),
        ("cautious_adamw", "cautious_adamw"),
        ("adoptw_clipped", "adoptw_clipped"),
        ("adoptw_unclipped", "adoptw_unclipped"),
    ]
    if cfg.include_guard:
        methods.append(("delayed_denom_guard", "delayed_denom_guard"))
    specs: list[OptimizerSpec] = []
    for optimizer, family in methods:
        for schedule in cfg.schedules:
            for beta2 in cfg.beta2s:
                for wd in cfg.weight_decays:
                    for lr in cfg.lrs:
                        specs.append(OptimizerSpec(optimizer, family, lr, wd, schedule, 0.9, beta2))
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
    total_steps = math.ceil(cfg.example_budget / cfg.batch_size)
    optimizer = ProbeOptimizer(model.parameters(), spec, total_steps=total_steps)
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
    clip_frac_points: list[float] = []
    clip_value_points: list[float] = []
    skipped_points: list[float] = []
    lr_points: list[float] = []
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
                    "mask_keep_frac_mean": finite_mean(mask_keep_points),
                    "clip_frac_mean": finite_mean(clip_frac_points),
                    "clip_value_mean": finite_mean(clip_value_points),
                    "lr_mean": finite_mean(lr_points),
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
            mask_keep_points.append(float(info["mask_keep_frac"]))
            clip_frac_points.append(float(info["clip_frac"]))
            clip_value_points.append(float(info["clip_value"]))
            skipped_points.append(float(info["skipped_update"]))
            lr_points.append(float(info["lr"]))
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
                "seed": seed,
                "optimizer": spec.optimizer,
                "method_family": spec.method_family,
                "config_id": spec.config_id,
                "examples_seen": examples_seen,
                "step": step,
                "eval_loss": final_loss,
                "eval_acc": final_acc,
                "mask_keep_frac_mean": finite_mean(mask_keep_points),
                "clip_frac_mean": finite_mean(clip_frac_points),
                "clip_value_mean": finite_mean(clip_value_points),
                "lr_mean": finite_mean(lr_points),
            }
        )
    if not math.isfinite(final_loss):
        nonfinite_count += 1
    wall = time.perf_counter() - started
    peak_gpu_mb = float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0
    persistent_state_bytes = optimizer.state_bytes()
    model_param_bytes = param_count(model) * 4
    grad_bytes = param_count(model) * 4
    summary = {
        "run_id": cfg.run_id,
        "task": task.name,
        "seed": seed,
        "optimizer": spec.optimizer,
        "method_family": spec.method_family,
        "method_identity": spec.method_family,
        "config_id": spec.config_id,
        "lr": spec.lr,
        "weight_decay": spec.weight_decay,
        "schedule": spec.schedule,
        "beta1": spec.beta1,
        "beta2": spec.beta2,
        "eps": spec.eps,
        "example_budget": cfg.example_budget,
        "examples_seen": examples_seen,
        "steps_completed": step,
        "early_loss_auc": auc_over_examples(eval_points, cfg.example_budget),
        "final_loss": final_loss,
        "final_acc": final_acc,
        "mask_keep_frac_mean": finite_mean(mask_keep_points),
        "clip_frac_mean": finite_mean(clip_frac_points),
        "clip_value_mean": finite_mean(clip_value_points),
        "skipped_update_mean": finite_mean(skipped_points),
        "lr_mean": finite_mean(lr_points),
        "lr_last": lr_points[-1] if lr_points else float("nan"),
        "wall_time_sec": wall,
        "examples_per_sec": examples_seen / max(wall, EPS),
        "nonfinite_count": nonfinite_count,
        "state_bytes_persistent": persistent_state_bytes,
        "state_bytes_transient_upper": persistent_state_bytes + grad_bytes,
        "param_bytes": model_param_bytes,
        "grad_bytes": grad_bytes,
        "total_train_bytes_upper": persistent_state_bytes + model_param_bytes + grad_bytes,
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
            "clip_frac_mean": summary["clip_frac_mean"],
            "clip_value_mean": summary["clip_value_mean"],
            "wall_time_sec": wall,
            "examples_seen": examples_seen,
            "nonfinite_count": nonfinite_count,
        },
        config={
            "task": task.name,
            "seed": seed,
            "method_family": spec.method_family,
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
                "source": SOURCE,
                "task": task,
                "method_family": family,
                "optimizer": first["optimizer"],
                "method_identity": first["method_identity"],
                "config_id": config_id,
                "lr": first["lr"],
                "weight_decay": first["weight_decay"],
                "schedule": first["schedule"],
                "beta1": first["beta1"],
                "beta2": first["beta2"],
                "n": len(rs),
                "early_loss_auc_mean": finite_mean(float(r["early_loss_auc"]) for r in rs),
                "early_loss_auc_std": finite_std(float(r["early_loss_auc"]) for r in rs),
                "final_loss_mean": finite_mean(float(r["final_loss"]) for r in rs),
                "final_loss_std": finite_std(float(r["final_loss"]) for r in rs),
                "final_acc_mean": finite_mean(float(r["final_acc"]) for r in rs),
                "final_acc_std": finite_std(float(r["final_acc"]) for r in rs),
                "mask_keep_frac_mean": finite_mean(float(r["mask_keep_frac_mean"]) for r in rs),
                "clip_frac_mean": finite_mean(float(r["clip_frac_mean"]) for r in rs),
                "clip_value_mean": finite_mean(float(r["clip_value_mean"]) for r in rs),
                "skipped_update_mean": finite_mean(float(r["skipped_update_mean"]) for r in rs),
                "lr_mean": finite_mean(float(r["lr_mean"]) for r in rs),
                "lr_last_mean": finite_mean(float(r["lr_last"]) for r in rs),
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


def gate_rows(
    by_config: list[dict[str, object]],
    best: dict[tuple[str, str], dict[str, object]],
    budgets: dict[str, int],
) -> tuple[list[dict[str, object]], dict[str, object]]:
    rows: list[dict[str, object]] = []
    passed_tasks: list[str] = []
    task_names = sorted({str(row["task"]) for row in by_config})
    for task in task_names:
        adamw = best[(task, "adamw")]
        clipped = best[(task, "adoptw_clipped")]
        unclipped = best[(task, "adoptw_unclipped")]
        cadamw = best[(task, "cautious_adamw")]
        guard = best.get((task, "delayed_denom_guard"))
        vs_adamw = compare(clipped, adamw)
        unclipped_vs_adamw = compare(unclipped, adamw)
        vs_cadamw = compare(clipped, cadamw)
        vs_guard = compare(clipped, guard) if guard is not None else {}
        task_pass = bool(
            vs_adamw["early_ok"]
            and vs_adamw["loss_ok"]
            and vs_adamw["acc_ok"]
            and vs_adamw["nonfinite_ok"]
            and unclipped_vs_adamw["early_ok"]
            and unclipped_vs_adamw["loss_ok"]
            and unclipped_vs_adamw["acc_ok"]
            and vs_cadamw["early_ok"]
            and vs_cadamw["loss_ok"]
            and vs_cadamw["acc_ok"]
        )
        if task_pass:
            passed_tasks.append(task)
        rows.append(
            {
                "source": SOURCE,
                "task": task,
                "adoptw_clipped_config_id": clipped["config_id"],
                "adoptw_clipped_early_loss_auc": clipped["early_loss_auc_mean"],
                "adoptw_clipped_final_loss": clipped["final_loss_mean"],
                "adoptw_clipped_final_acc": clipped["final_acc_mean"],
                "adoptw_clipped_beta2": clipped["beta2"],
                "adoptw_clipped_lr": clipped["lr"],
                "adoptw_clipped_weight_decay": clipped["weight_decay"],
                "adoptw_clipped_schedule": clipped["schedule"],
                "adoptw_clip_frac_mean": clipped["clip_frac_mean"],
                "adoptw_clip_value_mean": clipped["clip_value_mean"],
                "adoptw_state_bytes": clipped["state_bytes_persistent"],
                "adamw_config_id": adamw["config_id"],
                "adamw_early_loss_auc": adamw["early_loss_auc_mean"],
                "adamw_final_loss": adamw["final_loss_mean"],
                "adamw_final_acc": adamw["final_acc_mean"],
                "adamw_beta2": adamw["beta2"],
                "cadamw_config_id": cadamw["config_id"],
                "cadamw_early_loss_auc": cadamw["early_loss_auc_mean"],
                "cadamw_final_loss": cadamw["final_loss_mean"],
                "cadamw_final_acc": cadamw["final_acc_mean"],
                "cadamw_mask_keep_frac_mean": cadamw["mask_keep_frac_mean"],
                "unclipped_config_id": unclipped["config_id"],
                "unclipped_early_loss_auc": unclipped["early_loss_auc_mean"],
                "unclipped_final_loss": unclipped["final_loss_mean"],
                "unclipped_final_acc": unclipped["final_acc_mean"],
                "guard_config_id": guard["config_id"] if guard else "",
                "guard_early_loss_auc": guard["early_loss_auc_mean"] if guard else "",
                "guard_final_loss": guard["final_loss_mean"] if guard else "",
                "guard_final_acc": guard["final_acc_mean"] if guard else "",
                "early_gain_vs_adamw_frac": vs_adamw["early_gain_frac"],
                "final_loss_harm_vs_adamw_frac": vs_adamw["loss_harm_frac"],
                "final_acc_delta_vs_adamw_pp": float(vs_adamw["acc_delta"]) * 100.0,
                "unclipped_early_gain_vs_adamw_frac": unclipped_vs_adamw["early_gain_frac"],
                "early_gain_vs_cadamw_frac": vs_cadamw["early_gain_frac"],
                "guard_early_gain_frac": vs_guard.get("early_gain_frac", ""),
                "beats_adamw_gate": bool(vs_adamw["early_ok"] and vs_adamw["loss_ok"] and vs_adamw["acc_ok"] and vs_adamw["nonfinite_ok"]),
                "survives_unclipped_control": bool(unclipped_vs_adamw["early_ok"] and unclipped_vs_adamw["loss_ok"] and unclipped_vs_adamw["acc_ok"]),
                "survives_cadamw_control": bool(vs_cadamw["early_ok"] and vs_cadamw["loss_ok"] and vs_cadamw["acc_ok"]),
                "task_pass": task_pass,
            }
        )
    decision = "continue_or_promote_followup" if len(passed_tasks) >= 2 else "stop_archive_or_narrow_revision"
    gate = {
        "decision": decision,
        "passed_tasks": passed_tasks,
        "tasks": task_names,
        "budgets": budgets,
        "gate_rule": "Continue only if best ADOPTW clipped beats best tuned AdamW by >=3% early-loss AUC on >=2/3 tasks with <=1% final-loss harm and >=-0.5 pp accuracy, and the same task positives survive ADOPTW-unclipped and exact C-AdamW controls.",
    }
    return rows, gate


def seed_pairs(rows: list[dict[str, object]], gates: list[dict[str, object]], ref_name: str = "adamw") -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for gate in gates:
        task = str(gate["task"])
        cand_cfg = str(gate["adoptw_clipped_config_id"])
        if ref_name == "adamw":
            ref_cfg = str(gate["adamw_config_id"])
            ref_label = "adamw"
        elif ref_name == "cautious_adamw":
            ref_cfg = str(gate["cadamw_config_id"])
            ref_label = "cautious_adamw"
        else:
            ref_cfg = str(gate["unclipped_config_id"])
            ref_label = "adoptw_unclipped"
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
                    "optimizer": "adoptw_clipped",
                    "candidate_config_id": cand_cfg,
                    "ref_optimizer": ref_label,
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
                "seed": f"signs_vs_{ref_label}",
                "optimizer": "adoptw_clipped",
                "candidate_config_id": cand_cfg,
                "ref_optimizer": ref_label,
                "ref_config_id": ref_cfg,
                "final_loss_delta": "".join(loss_signs),
                "final_acc_delta_pp": "".join(acc_signs),
                "early_auc_delta_frac": "".join(auc_signs),
            }
        )
    return out


def normalized_rows(best: dict[tuple[str, str], dict[str, object]], gates: list[dict[str, object]]) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for gate in gates:
        task = str(gate["task"])
        ref = best[(task, "adamw")]
        for family in sorted(f for (t, f) in best if t == task):
            row = best[(task, family)]
            cmp = compare(row, ref)
            is_ref = family == "adamw"
            out.append(
                {
                    "source": SOURCE,
                    "task": task,
                    "optimizer": family,
                    "method_identity": family,
                    "is_proxy": "false" if family != "delayed_denom_guard" else "true",
                    "proxy_target": "" if family != "delayed_denom_guard" else "delayed denominator/RAdam-like guard control",
                    "lr": row["lr"],
                    "config_id": row["config_id"],
                    "final_loss": row["final_loss_mean"],
                    "final_acc": row["final_acc_mean"],
                    "early_loss_auc": row["early_loss_auc_mean"],
                    "ref_optimizer": "adamw",
                    "ref_final_loss": ref["final_loss_mean"],
                    "ref_final_acc": ref["final_acc_mean"],
                    "ref_early_loss_auc": ref["early_loss_auc_mean"],
                    "state_bytes_persistent": row["state_bytes_persistent"],
                    "state_bytes_transient_upper": row["state_bytes_transient_upper"],
                    "state_saving_vs_ref": 1.0 - float(row["state_bytes_persistent"]) / max(float(ref["state_bytes_persistent"]), EPS),
                    "loss_gap_vs_ref": 0.0 if is_ref else cmp["loss_harm_frac"],
                    "acc_gap_vs_ref_pp": 0.0 if is_ref else cmp["acc_delta"],
                    "early_auc_gap_vs_ref_frac": 0.0 if is_ref else -float(cmp["early_gain_frac"]),
                    "loss_ok": "true" if is_ref else str(bool(cmp["loss_ok"])),
                    "acc_ok": "true" if is_ref else str(bool(cmp["acc_ok"])),
                    "early_ok": "true" if is_ref else str(bool(cmp["early_ok"])),
                    "state_ok": str(float(row["state_bytes_persistent"]) <= float(ref["state_bytes_persistent"])),
                    "not_dominated": "true",
                    "gate_pass": "true" if is_ref else str(bool(cmp["early_ok"] and cmp["loss_ok"] and cmp["acc_ok"])),
                }
            )
    return out


def pct(value: object) -> str:
    if value == "":
        return ""
    return f"{float(value):.2%}"


def yesno(value: object) -> str:
    return "yes" if bool(value) else "no"


def best_rows_for_report(best: dict[tuple[str, str], dict[str, object]]) -> list[dict[str, object]]:
    return [best[key] for key in sorted(best)]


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
    methodology_cmd = (
        "uv run python /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py "
        f"--normalized-csv {shlex.quote(artifacts['normalized_csv'])} "
        f"--seed-csv {shlex.quote(artifacts['normalized_seed_csv'])} "
        f"--source C54 --out-dir {shlex.quote(artifacts['methodology_gate_dir'])}"
    )
    lines: list[str] = []
    lines.append("# C54 ADOPTW Early-Stability Fast-Lane Probe")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append(f"Recommendation: **{gate['decision']}**.")
    lines.append(
        "This is a bounded cached-task early-stability gate, not a broad ADOPTW benchmark. "
        "The source-faithful ADOPTW implementation follows the official iShohei220/adopt semantics: first step initializes `exp_avg_sq` and skips the parameter update; later steps normalize the current gradient by the previous second moment, optionally clip that normalized gradient, update momentum, apply decoupled weight decay in AdamW style, apply the parameter update, and only then update `exp_avg_sq` with the current gradient."
    )
    lines.append("")
    lines.append("## Source And Proxy Boundary")
    lines.append("")
    lines.append("- Primary paper/source boundary: arXiv `2411.02853` v3 / NeurIPS 2024 and official `iShohei220/adopt`.")
    lines.append("- Official code boundary used here: `decouple=True` ADOPTW semantics, default clipped mode with `clip_lambda(step)=step**0.25`, and `clip_lambda=None` for the unclipped/original behavior.")
    lines.append("- The local `delayed_denom_guard` is a proxy guard control, not an ADOPT source implementation.")
    lines.append("- The result must not be read as a large-model, transformer, distributed, fused-kernel, or convergence claim.")
    invalid_smoke = Path("/workspace/research/cycle-adoptw-early-stability/artifacts/C54_adoptw_early_stability_smoke")
    if invalid_smoke.exists() and cfg.run_id != "C54_adoptw_early_stability_smoke":
        lines.append("- Quarantined artifact warning: `/workspace/research/cycle-adoptw-early-stability/artifacts/C54_adoptw_early_stability_smoke` was produced before the corrective interrupt and is marked invalid for C54 conclusions. Metrics below use only the current run ID.")
    lines.append("")
    lines.append("## Commands")
    lines.append("")
    lines.append("```bash")
    lines.append("uv run python /workspace/research/cycle-adoptw-early-stability/adoptw_early_stability_probe.py --equation-tests")
    lines.append("uv run python /workspace/research/cycle-adoptw-early-stability/adoptw_early_stability_probe.py --smoke")
    lines.append(command)
    lines.append(methodology_cmd)
    lines.append("```")
    lines.append("")
    lines.append("## Method")
    lines.append("")
    lines.append(f"- Manager: M2 Boole; cycle: C54 adoptw early stability.")
    lines.append(f"- Run ID: `{cfg.run_id}`")
    lines.append(f"- Device: `{cfg.device}`; torch threads: `{cfg.torch_threads}`")
    lines.append(f"- Runtime: {total_wall:.2f} sec")
    lines.append(f"- Tasks: {', '.join(cfg.tasks)}; seeds: {', '.join(map(str, cfg.seeds))}")
    lines.append(f"- Budget: {cfg.example_budget} train examples/config, batch {cfg.batch_size}, eval every {cfg.eval_every_examples} examples.")
    lines.append(f"- Grid per method family: LR {list(cfg.lrs)}, WD {list(cfg.weight_decays)}, beta2 {list(cfg.beta2s)}, schedule {list(cfg.schedules)}.")
    lines.append("- Matched controls: all optimizer families receive the same LR/WD/schedule/beta2 grid; each task/seed shares initialization, train/eval subset, and sampled batch indices across configs.")
    lines.append("- C-AdamW convention: AdamW update masked by `(update * grad) > 0`, rescaled by `numel / kept`, same persistent AdamW `m/v` state.")
    lines.append("")
    lines.append("## Tuning Budget")
    lines.append("")
    lines.append("| method family | configs |")
    lines.append("|---|---:|")
    for family, budget in sorted(dict(gate["budgets"]).items()):
        lines.append(f"| {family} | {budget} |")
    lines.append("")
    lines.append("## Gate")
    lines.append("")
    lines.append("| task | pass | ADOPTW clipped cfg | AdamW cfg | early gain vs AdamW | loss harm vs AdamW | acc delta pp | unclipped survives | C-AdamW survives | clip frac |")
    lines.append("|---|---:|---|---|---:|---:|---:|---:|---:|---:|")
    for r in sorted(gates, key=lambda row: str(row["task"])):
        lines.append(
            "| {task} | {passed} | {ccfg} | {acfg} | {gain} | {loss} | {acc:.3f} | {unclip} | {cadamw} | {clip} |".format(
                task=r["task"],
                passed=yesno(r["task_pass"]),
                ccfg=r["adoptw_clipped_config_id"],
                acfg=r["adamw_config_id"],
                gain=pct(r["early_gain_vs_adamw_frac"]),
                loss=pct(r["final_loss_harm_vs_adamw_frac"]),
                acc=float(r["final_acc_delta_vs_adamw_pp"]),
                unclip=yesno(r["survives_unclipped_control"]),
                cadamw=yesno(r["survives_cadamw_control"]),
                clip=pct(r["adoptw_clip_frac_mean"]) if math.isfinite(float(r["adoptw_clip_frac_mean"])) else "",
            )
        )
    lines.append("")
    lines.append("## Best Config Metrics")
    lines.append("")
    lines.append("| task | family | config | early loss AUC | final loss | final acc | beta2 | state bytes | nonfinite | wall sec/config |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in best_rows_for_report(best):
        lines.append(
            "| {task} | {family} | {cfgid} | {auc:.6f} | {loss:.6f} | {acc:.4f} | {beta2:g} | {state} | {nf} | {wall:.2f} |".format(
                task=row["task"],
                family=row["method_family"],
                cfgid=row["config_id"],
                auc=float(row["early_loss_auc_mean"]),
                loss=float(row["final_loss_mean"]),
                acc=float(row["final_acc_mean"]),
                beta2=float(row["beta2"]),
                state=row["state_bytes_persistent"],
                nf=row["nonfinite_count"],
                wall=float(row["wall_time_sec_mean"]),
            )
        )
    lines.append("")
    lines.append("## Seed Signs")
    lines.append("")
    lines.append("Signs are ADOPTW clipped minus the reference. Lower final loss and early AUC use `-` as better for ADOPTW; higher accuracy uses `+` as better for ADOPTW.")
    lines.append("")
    lines.append("| task | reference | loss signs | acc signs | early AUC signs |")
    lines.append("|---|---|---:|---:|---:|")
    for r in pairs:
        if str(r["seed"]).startswith("signs"):
            lines.append(f"| {r['task']} | {r['ref_optimizer']} | {r['final_loss_delta']} | {r['final_acc_delta_pp']} | {r['early_auc_delta_frac']} |")
    lines.append("")
    lines.append("## Artifacts")
    lines.append("")
    for name, artifact_path in artifacts.items():
        lines.append(f"- `{name}`: `{artifact_path}`")
    lines.append("")
    lines.append("## Negative And Null Findings")
    lines.append("")
    if gate["passed_tasks"]:
        lines.append(f"- Passed task count: {len(gate['passed_tasks'])}/{len(gate['tasks'])}: `{', '.join(gate['passed_tasks'])}`.")
    else:
        lines.append("- No task passed the full ADOPTW clipped plus unclipped plus exact C-AdamW control gate.")
    lines.append("- Any task that beats tuned AdamW but fails the unclipped or C-AdamW control is treated as a local null for the stated hypothesis.")
    lines.append("")
    lines.append("## Limitations")
    lines.append("")
    lines.append("- Fast-lane cached-task MLP probe only; not a broad benchmark.")
    lines.append("- The delayed-denominator guard is a local proxy control and is not source-faithful ADOPT.")
    lines.append("- Persistent optimizer state is counted exactly for local tensors; transient bytes are an upper-bound accounting field, not a profiler trace.")
    lines.append("- Single-process behavior does not validate fused, mixed-precision, or distributed optimizer behavior.")
    lines.append("- Three seeds can detect gross sign instability but do not establish a final optimizer ranking.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_equation_tests(output_dir: Path) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    p = nn.Parameter(torch.tensor([1.0, -2.0], dtype=torch.float64))
    opt = ProbeOptimizer([p], OptimizerSpec("adoptw_unclipped", "adoptw_unclipped", 0.1, 0.1, "constant", 0.5, 0.9, eps=1.0e-6), total_steps=4)
    p.grad = torch.tensor([2.0, -4.0], dtype=torch.float64)
    info0 = opt.step()
    assert torch.allclose(p.detach(), torch.tensor([1.0, -2.0], dtype=torch.float64))
    assert torch.allclose(opt.v[0], torch.tensor([4.0, 16.0], dtype=torch.float64))
    assert info0["skipped_update"] == 1.0
    p.grad = torch.tensor([1.0, 2.0], dtype=torch.float64)
    opt.step()
    normed = torch.tensor([1.0 / 2.0, 2.0 / 4.0], dtype=torch.float64)
    m_expected = torch.zeros(2, dtype=torch.float64).lerp(normed, 0.5)
    p_expected = torch.tensor([1.0, -2.0], dtype=torch.float64)
    p_expected = p_expected.add(p_expected, alpha=-0.1 * 0.1).add(m_expected, alpha=-0.1)
    v_expected = 0.9 * torch.tensor([4.0, 16.0], dtype=torch.float64) + 0.1 * torch.tensor([1.0, 4.0], dtype=torch.float64)
    current_denom_normed = torch.tensor([1.0, 2.0], dtype=torch.float64) / v_expected.sqrt()
    ordinary_adamw_first_step = torch.tensor([1.0, -2.0], dtype=torch.float64) - 0.1 * torch.tensor([1.0, -1.0], dtype=torch.float64)
    assert torch.allclose(p.detach(), p_expected)
    assert torch.allclose(opt.m[0], m_expected)
    assert torch.allclose(opt.v[0], v_expected)
    assert not torch.allclose(opt.m[0], torch.zeros(2, dtype=torch.float64).lerp(current_denom_normed, 0.5))
    assert not torch.allclose(p.detach(), ordinary_adamw_first_step)

    pl = nn.Parameter(torch.tensor([1.0], dtype=torch.float64))
    lagged = ProbeOptimizer([pl], OptimizerSpec("adoptw_unclipped", "adoptw_unclipped", 0.01, 0.0, "constant", 0.5, 0.9, eps=1.0e-12), total_steps=4)
    pl.grad = torch.tensor([0.1], dtype=torch.float64)
    lagged.step()
    pl.grad = torch.tensor([10.0], dtype=torch.float64)
    lagged.step()
    lagged_m = lagged.m[0].clone()
    current_v = 0.9 * torch.tensor([0.01], dtype=torch.float64) + 0.1 * torch.tensor([100.0], dtype=torch.float64)
    current_grad_m = torch.zeros(1, dtype=torch.float64).lerp(torch.tensor([10.0], dtype=torch.float64) / current_v.sqrt(), 0.5)
    assert torch.allclose(lagged_m, torch.tensor([50.0], dtype=torch.float64))
    assert not torch.allclose(lagged_m, current_grad_m)

    pc = nn.Parameter(torch.tensor([1.0, -2.0], dtype=torch.float64))
    optc = ProbeOptimizer([pc], OptimizerSpec("adoptw_clipped", "adoptw_clipped", 0.1, 0.0, "constant", 0.5, 0.9, eps=1.0e-6), total_steps=4)
    pc.grad = torch.tensor([0.01, 0.01], dtype=torch.float64)
    optc.step()
    pc.grad = torch.tensor([10.0, -10.0], dtype=torch.float64)
    info1 = optc.step()
    clipped_normed = torch.tensor([1.0, -1.0], dtype=torch.float64)
    assert math.isclose(float(info1["clip_value"]), 1.0, rel_tol=0.0, abs_tol=1.0e-12)
    assert math.isclose(float(info1["clip_frac"]), 1.0, rel_tol=0.0, abs_tol=1.0e-12)
    assert torch.allclose(optc.m[0], torch.zeros(2, dtype=torch.float64).lerp(clipped_normed, 0.5))

    pa = nn.Parameter(torch.tensor([1.0, -2.0], dtype=torch.float64))
    ca = ProbeOptimizer([pa], OptimizerSpec("cautious_adamw", "cautious_adamw", 0.1, 0.0, "constant", 0.5, 0.9), total_steps=2)
    pa.grad = torch.tensor([1.0, -1.0], dtype=torch.float64)
    ca.step()
    assert torch.isfinite(pa).all()
    result = {
        "status": "passed",
        "tests": [
            "ADOPTW first step initializes delayed exp_avg_sq and skips parameter update",
            "ADOPTW second step normalizes by previous exp_avg_sq before momentum and updates exp_avg_sq after parameter update",
            "ADOPTW lagged denominator test separates it from current-gradient-in-denominator ADOPT/AdamW-style normalization",
            "ADOPTW first-step skip test separates it from ordinary AdamW",
            "ADOPTW clipped clamps normalized gradient with step**0.25 before momentum",
            "C-AdamW cautious mask path runs with same m/v state shape",
        ],
        "output": str(output_dir / "equation_tests.json"),
    }
    (output_dir / "equation_tests.json").write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    return result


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
        message="C54 ADOPTW early-stability probe starting",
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
    pairs = seed_pairs(all_rows, gates, "adamw") + seed_pairs(all_rows, gates, "cautious_adamw") + seed_pairs(all_rows, gates, "adoptw_unclipped")
    total_wall = time.perf_counter() - started

    artifacts = {
        "seed_results": str(cfg.output_dir / "seed_results.csv"),
        "eval_curves": str(cfg.output_dir / "eval_curves.csv"),
        "aggregate": str(cfg.output_dir / "aggregate.csv"),
        "gate": str(cfg.output_dir / "gate.csv"),
        "seed_pairs": str(cfg.output_dir / "seed_pairs.csv"),
        "normalized_csv": str(cfg.output_dir / "normalized_aggregate.csv"),
        "normalized_seed_csv": str(cfg.output_dir / "normalized_seed_sidecar.csv"),
        "summary": str(cfg.output_dir / "summary.json"),
        "events": str(cfg.output_dir / "events.jsonl"),
        "methodology_gate_dir": str(cfg.output_dir / "methodology_gate"),
        "report": str(cfg.report_path),
    }
    write_csv(Path(artifacts["seed_results"]), all_rows)
    write_csv(Path(artifacts["eval_curves"]), all_curves)
    write_csv(Path(artifacts["aggregate"]), by_config)
    write_csv(Path(artifacts["gate"]), gates)
    write_csv(Path(artifacts["seed_pairs"]), pairs)
    write_csv(Path(artifacts["normalized_csv"]), normalized_rows(best, gates))
    write_csv(Path(artifacts["normalized_seed_csv"]), [r for r in pairs if str(r["ref_optimizer"]) == "adamw"])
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
    }
    Path(artifacts["summary"]).write_text(json.dumps(json_safe(summary), indent=2, sort_keys=True), encoding="utf-8")
    write_report(cfg.report_path, cfg, command, by_config, best, gates, gate, pairs, artifacts, total_wall)
    logger.write("run_end", "done", 0, "completed", metrics={"total_wall_sec": total_wall}, artifacts=artifacts)
    return summary


def default_run_id(smoke: bool) -> str:
    suffix = "smoke" if smoke else "pilot"
    return f"C54_adoptw_early_stability_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{suffix}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--equation-tests", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--tasks", default="sklearn_digits,mnist,fashion_mnist")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--example-budget", type=int, default=1536)
    parser.add_argument("--eval-every-examples", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--digits-train-size", type=int, default=1024)
    parser.add_argument("--digits-eval-size", type=int, default=450)
    parser.add_argument("--image-train-size", type=int, default=1024)
    parser.add_argument("--image-eval-size", type=int, default=512)
    parser.add_argument("--lrs", default="0.001,0.003,0.01,0.03")
    parser.add_argument("--weight-decays", default="0,0.01")
    parser.add_argument("--beta2s", default="0.99,0.999")
    parser.add_argument("--schedules", default="constant,cosine")
    parser.add_argument("--no-guard", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--report-path", default="/workspace/reports/C54_adoptw_early_stability.md")
    parser.add_argument("--run-id", default="")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.equation_tests:
        out = Path(args.output_dir) if args.output_dir else Path("/workspace/research/cycle-adoptw-early-stability/equation_tests")
        result = run_equation_tests(out)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0

    smoke = bool(args.smoke)
    tasks = parse_csv_strings(args.tasks, TASKS)
    seeds = parse_csv_ints(args.seeds)
    lrs = parse_csv_floats(args.lrs)
    beta2s = parse_csv_floats(args.beta2s)
    schedules = parse_csv_strings(args.schedules, ("constant", "cosine"))
    if smoke:
        tasks = ("sklearn_digits",)
        seeds = (0,)
        lrs = (0.003, 0.03)
        beta2s = (0.99,)
        schedules = ("constant",)
        args.example_budget = min(args.example_budget, 384)
        args.eval_every_examples = min(args.eval_every_examples, 128)
        args.digits_train_size = min(args.digits_train_size, 256)
        args.digits_eval_size = min(args.digits_eval_size, 128)
        args.image_train_size = min(args.image_train_size, 256)
        args.image_eval_size = min(args.image_eval_size, 128)
    run_id = args.run_id or default_run_id(smoke)
    output_dir = Path(args.output_dir) if args.output_dir else Path(f"/workspace/research/cycle-adoptw-early-stability/artifacts/{run_id}")
    cfg = Config(
        tasks=tasks,
        seeds=seeds,
        example_budget=int(args.example_budget),
        eval_every_examples=int(args.eval_every_examples),
        batch_size=int(args.batch_size),
        digits_train_size=int(args.digits_train_size),
        digits_eval_size=int(args.digits_eval_size),
        image_train_size=int(args.image_train_size),
        image_eval_size=int(args.image_eval_size),
        lrs=lrs,
        weight_decays=parse_csv_floats(args.weight_decays),
        beta2s=beta2s,
        schedules=schedules,
        include_guard=not bool(args.no_guard),
        device=str(args.device),
        torch_threads=int(args.torch_threads),
        output_dir=output_dir,
        report_path=Path(args.report_path),
        run_id=run_id,
        smoke=smoke,
    )
    command = "uv run python " + shlex.quote(str(Path(__file__).resolve())) + " " + shlex.join(sys.argv[1:])
    summary = run(cfg, command)
    print(json.dumps(json_safe(summary), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
