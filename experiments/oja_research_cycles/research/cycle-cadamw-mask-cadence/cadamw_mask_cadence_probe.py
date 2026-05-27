#!/usr/bin/env python3
"""C53 C-AdamW mask cadence/blockwise approximation probe.

This is a bounded small-task control probe. It tests whether cheaper cautious
mask approximations retain exact C-AdamW early-AUC gains while reducing the
unfused wall-time overhead and adding no persistent optimizer state.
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


SCHEMA = "ml-pytorch-experiment-v1"
EPS = 1.0e-12
TASKS = ("mnist", "fashion_mnist")
FAMILIES = (
    "adamw",
    "cautious_adamw",
    "cadamw_periodic2",
    "cadamw_periodic4",
    "cadamw_periodic8",
    "cadamw_tensor_gate",
    "cadamw_unitwise_gate",
)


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


class TinyCNN(nn.Module):
    def __init__(self, classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=3, stride=3),
        )
        self.head = nn.Linear(16 * 4 * 4, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x.view(x.shape[0], 1, 28, 28)).flatten(1))


@dataclass(frozen=True)
class TaskData:
    name: str
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_eval: torch.Tensor
    y_eval: torch.Tensor
    source: str


@dataclass(frozen=True)
class OptimizerSpec:
    optimizer: str
    lr: float
    weight_decay: float
    schedule: str = "constant"
    beta1: float = 0.9
    beta2: float = 0.999

    @property
    def method_family(self) -> str:
        return self.optimizer

    @property
    def cadence(self) -> int:
        if self.optimizer == "cadamw_periodic2":
            return 2
        if self.optimizer == "cadamw_periodic4":
            return 4
        if self.optimizer == "cadamw_periodic8":
            return 8
        return 1

    @property
    def approximation_type(self) -> str:
        if self.optimizer.startswith("cadamw_periodic"):
            return f"periodic_mask_refresh_{self.cadence}"
        if self.optimizer == "cadamw_tensor_gate":
            return "tensor_block_sign_gate"
        if self.optimizer == "cadamw_unitwise_gate":
            return "unitwise_dim0_sign_gate"
        if self.optimizer == "cautious_adamw":
            return "exact_coordinate_mask"
        return "none"

    @property
    def config_id(self) -> str:
        return f"{self.optimizer}_lr{self.lr:g}_wd{self.weight_decay:g}_sched{self.schedule}"


@dataclass(frozen=True)
class Config:
    tasks: tuple[str, ...]
    seeds: tuple[int, ...]
    example_budget: int
    eval_every_examples: int
    batch_size: int
    image_train_size: int
    image_eval_size: int
    lrs: tuple[float, ...]
    weight_decays: tuple[float, ...]
    schedules: tuple[str, ...]
    device: str
    torch_threads: int
    output_dir: Path
    report_path: Path
    run_id: str
    smoke: bool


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


def parse_csv_schedules(text: str) -> tuple[str, ...]:
    vals = tuple(part.strip() for part in text.split(",") if part.strip())
    unknown = sorted(set(vals) - {"constant", "cosine"})
    if unknown:
        raise ValueError(f"unknown schedules: {unknown}")
    if not vals:
        raise ValueError("expected at least one schedule")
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
    return TaskData(name, x_train, y_train, x_eval, y_eval, f"datasets.load_from_disk({path})")


def load_task(task_name: str, seed: int, cfg: Config) -> TaskData:
    if task_name == "mnist":
        return load_hf_image_task("mnist", Path("/data/vision/mnist"), seed, cfg)
    if task_name == "fashion_mnist":
        return load_hf_image_task("fashion_mnist", Path("/data/vision/fashion_mnist"), seed, cfg)
    raise ValueError(f"unknown task: {task_name}")


def make_model(device: torch.device) -> nn.Module:
    return TinyCNN().to(device)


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


def scheduled_lr(base_lr: float, schedule: str, examples_seen: int, budget: int) -> float:
    if schedule == "constant":
        return float(base_lr)
    if schedule == "cosine":
        progress = min(max(float(examples_seen) / max(float(budget), 1.0), 0.0), 1.0)
        return float(base_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))
    raise ValueError(f"unknown schedule: {schedule}")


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


def flatten_dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.dot(a.reshape(-1), b.reshape(-1))


class CadamwProbeOptimizer:
    def __init__(self, params: Iterable[nn.Parameter], spec: OptimizerSpec) -> None:
        self.params = [p for p in params if p.requires_grad]
        self.spec = spec
        self.step_idx = 0
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.cached_masks = [torch.ones_like(p, dtype=torch.bool) for p in self.params]
        self.cached_scales = [1.0 for _ in self.params]

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    def state_bytes(self) -> int:
        return int(sum((m.numel() + v.numel()) * 4 for m, v in zip(self.m, self.v)))

    def mask_cache_bytes(self) -> int:
        if not self.spec.optimizer.startswith("cadamw_periodic"):
            return 0
        return int(sum(p.numel() for p in self.params))

    def transient_extra_bytes(self) -> int:
        pbytes = int(sum(p.numel() * 4 for p in self.params))
        if self.spec.optimizer == "adamw":
            return 0
        if self.spec.optimizer.startswith("cadamw_periodic"):
            return pbytes + self.mask_cache_bytes()
        if self.spec.optimizer in {"cadamw_tensor_gate", "cadamw_unitwise_gate"}:
            return max(1, pbytes // 64)
        return pbytes

    @torch.no_grad()
    def exact_mask(self, update: torch.Tensor, grad: torch.Tensor) -> tuple[torch.Tensor, float]:
        mask = update.mul(grad).gt(0)
        keep = int(mask.sum().item())
        if keep == 0:
            return torch.zeros_like(update), 0.0
        scale = float(mask.numel()) / float(keep)
        return update.mul(mask).mul(scale), keep / float(mask.numel())

    @torch.no_grad()
    def tensor_gate(self, update: torch.Tensor, grad: torch.Tensor) -> tuple[torch.Tensor, float]:
        keep = bool(float(flatten_dot(update, grad).item()) > 0.0)
        return (update if keep else torch.zeros_like(update)), float(keep)

    @torch.no_grad()
    def unitwise_gate(self, update: torch.Tensor, grad: torch.Tensor) -> tuple[torch.Tensor, float]:
        if update.ndim <= 1:
            return self.tensor_gate(update, grad)
        uf = update.reshape(update.shape[0], -1)
        gf = grad.reshape(grad.shape[0], -1)
        unit_keep = (uf * gf).sum(dim=1).gt(0)
        keep_count = int(unit_keep.sum().item())
        if keep_count == 0:
            return torch.zeros_like(update), 0.0
        scale = float(unit_keep.numel()) / float(keep_count)
        view = (update.shape[0],) + (1,) * (update.ndim - 1)
        return update.mul(unit_keep.reshape(view)).mul(scale), keep_count / float(unit_keep.numel())

    @torch.no_grad()
    def periodic_gate(self, i: int, update: torch.Tensor, grad: torch.Tensor) -> tuple[torch.Tensor, float, float]:
        refresh = (self.step_idx - 1) % self.spec.cadence == 0
        if refresh:
            mask = update.mul(grad).gt(0)
            keep = int(mask.sum().item())
            if keep == 0:
                self.cached_masks[i] = torch.zeros_like(mask)
                self.cached_scales[i] = 0.0
            else:
                self.cached_masks[i] = mask
                self.cached_scales[i] = float(mask.numel()) / float(keep)
        mask = self.cached_masks[i]
        scale = self.cached_scales[i]
        keep_frac = float(mask.float().mean().item()) if mask.numel() else 0.0
        return update.mul(mask).mul(scale), keep_frac, float(refresh)

    @torch.no_grad()
    def step(self, lr: float) -> dict[str, float]:
        self.step_idx += 1
        b1 = self.spec.beta1
        b2 = self.spec.beta2
        b1_corr = max(1.0 - b1**self.step_idx, EPS)
        b2_corr = max(1.0 - b2**self.step_idx, EPS)
        kept: list[float] = []
        refreshes: list[float] = []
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
            if self.spec.optimizer == "adamw":
                gated = update
            elif self.spec.optimizer == "cautious_adamw":
                gated, keep = self.exact_mask(update, grad)
                kept.append(keep)
            elif self.spec.optimizer.startswith("cadamw_periodic"):
                gated, keep, refreshed = self.periodic_gate(i, update, grad)
                kept.append(keep)
                refreshes.append(refreshed)
            elif self.spec.optimizer == "cadamw_tensor_gate":
                gated, keep = self.tensor_gate(update, grad)
                kept.append(keep)
            elif self.spec.optimizer == "cadamw_unitwise_gate":
                gated, keep = self.unitwise_gate(update, grad)
                kept.append(keep)
            else:
                raise ValueError(f"unknown optimizer: {self.spec.optimizer}")
            p.add_(gated, alpha=-lr)
        return {"mask_keep_frac": finite_mean(kept), "mask_refresh_frac": finite_mean(refreshes)}


def make_specs(cfg: Config) -> list[OptimizerSpec]:
    specs: list[OptimizerSpec] = []
    for schedule in cfg.schedules:
        for wd in cfg.weight_decays:
            for lr in cfg.lrs:
                for family in FAMILIES:
                    specs.append(OptimizerSpec(family, lr, wd, schedule=schedule))
    return specs


def run_one(seed: int, task: TaskData, spec: OptimizerSpec, base_state: dict[str, torch.Tensor], batches: list[torch.Tensor], cfg: Config, logger: JsonlLogger) -> tuple[dict[str, object], list[dict[str, object]]]:
    set_deterministic(seed, cfg.torch_threads)
    device = torch.device(cfg.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = make_model(device)
    model.load_state_dict({k: v.clone().to(device) for k, v in base_state.items()})
    optimizer = CadamwProbeOptimizer(model.parameters(), spec)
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
    keep_points: list[float] = []
    refresh_points: list[float] = []
    started = time.perf_counter()
    while examples_seen < cfg.example_budget:
        if examples_seen >= next_eval:
            eval_loss, eval_acc = evaluate(model, x_eval, y_eval)
            eval_points.append((examples_seen, eval_loss))
            curve_rows.append(
                {
                    "task": task.name,
                    "architecture": "tiny_cnn",
                    "seed": seed,
                    "optimizer": spec.optimizer,
                    "method_family": spec.method_family,
                    "config_id": spec.config_id,
                    "examples_seen": examples_seen,
                    "step": step,
                    "eval_loss": eval_loss,
                    "eval_acc": eval_acc,
                    "mask_keep_frac_mean": finite_mean(keep_points),
                    "mask_refresh_frac_mean": finite_mean(refresh_points),
                }
            )
            next_eval += cfg.eval_every_examples
            if not math.isfinite(eval_loss):
                nonfinite_count += 1
                break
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
            info = optimizer.step(lr_now)
            for values, key in ((keep_points, "mask_keep_frac"), (refresh_points, "mask_refresh_frac")):
                val = float(info.get(key, float("nan")))
                if math.isfinite(val):
                    values.append(val)
        except FloatingPointError:
            nonfinite_count += 1
            break
        examples_seen += min(cfg.batch_size, cfg.example_budget - examples_seen)
        step += 1
    final_loss, final_acc = evaluate(model, x_eval, y_eval)
    if not eval_points or eval_points[-1][0] != examples_seen:
        eval_points.append((examples_seen, final_loss))
    if not math.isfinite(final_loss):
        nonfinite_count += 1
    wall = time.perf_counter() - started
    pcount = param_count(model)
    persistent = optimizer.state_bytes()
    grad_bytes = pcount * 4
    transient_extra = optimizer.transient_extra_bytes()
    summary = {
        "run_id": cfg.run_id,
        "task": task.name,
        "architecture": "tiny_cnn",
        "seed": seed,
        "optimizer": spec.optimizer,
        "method_family": spec.method_family,
        "method_identity": spec.optimizer,
        "is_proxy": "false",
        "proxy_target": "",
        "approximation_type": spec.approximation_type,
        "config_id": spec.config_id,
        "lr": spec.lr,
        "weight_decay": spec.weight_decay,
        "schedule": spec.schedule,
        "example_budget": cfg.example_budget,
        "examples_seen": examples_seen,
        "steps_completed": step,
        "early_loss_auc": auc_over_examples(eval_points, cfg.example_budget),
        "final_loss": final_loss,
        "final_acc": final_acc,
        "mask_keep_frac_mean": finite_mean(keep_points),
        "mask_refresh_frac_mean": finite_mean(refresh_points),
        "wall_time_sec": wall,
        "examples_per_sec": examples_seen / max(wall, EPS),
        "nonfinite_count": nonfinite_count,
        "state_bytes_persistent": persistent,
        "added_persistent_state_bytes": 0,
        "mask_cache_bytes": optimizer.mask_cache_bytes(),
        "state_bytes_transient_upper": persistent + grad_bytes + transient_extra,
        "transient_extra_bytes": transient_extra,
        "param_bytes": pcount * 4,
        "grad_bytes": grad_bytes,
        "peak_gpu_mem_mb": float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0,
        "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "source": task.source,
    }
    logger.write(
        "eval",
        "eval",
        step,
        "ok" if nonfinite_count == 0 else "warning",
        metrics={"task": task.name, "seed": seed, "optimizer": spec.optimizer, "early_loss_auc": summary["early_loss_auc"], "final_loss": final_loss, "final_acc": final_acc, "wall_time_sec": wall, "nonfinite_count": nonfinite_count},
    )
    return summary, curve_rows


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
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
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
                "source": "C53",
                "task": task,
                "architecture": "tiny_cnn",
                "method_family": family,
                "optimizer": first["optimizer"],
                "method_identity": first["method_identity"],
                "approximation_type": first["approximation_type"],
                "config_id": config_id,
                "lr": first["lr"],
                "weight_decay": first["weight_decay"],
                "schedule": first["schedule"],
                "n": len(rs),
                "early_loss_auc_mean": finite_mean(float(r["early_loss_auc"]) for r in rs),
                "early_loss_auc_std": finite_std(float(r["early_loss_auc"]) for r in rs),
                "final_loss_mean": finite_mean(float(r["final_loss"]) for r in rs),
                "final_acc_mean": finite_mean(float(r["final_acc"]) for r in rs),
                "mask_keep_frac_mean": finite_mean(float(r["mask_keep_frac_mean"]) for r in rs),
                "mask_refresh_frac_mean": finite_mean(float(r["mask_refresh_frac_mean"]) for r in rs),
                "wall_time_sec_mean": finite_mean(float(r["wall_time_sec"]) for r in rs),
                "examples_per_sec_mean": finite_mean(float(r["examples_per_sec"]) for r in rs),
                "nonfinite_count": sum(int(r["nonfinite_count"]) for r in rs),
                "state_bytes_persistent": int(first["state_bytes_persistent"]),
                "added_persistent_state_bytes": int(first["added_persistent_state_bytes"]),
                "mask_cache_bytes": int(first["mask_cache_bytes"]),
                "state_bytes_transient_upper": int(first["state_bytes_transient_upper"]),
                "transient_extra_bytes": int(first["transient_extra_bytes"]),
                "peak_gpu_mem_mb_mean": finite_mean(float(r["peak_gpu_mem_mb"]) for r in rs),
                "max_rss_mb_mean": finite_mean(float(r["max_rss_mb"]) for r in rs),
            }
        )
    best: dict[tuple[str, str], dict[str, object]] = {}
    for row in by_config:
        key = (str(row["task"]), str(row["method_family"]))
        rank = (int(row["nonfinite_count"]), float(row["early_loss_auc_mean"]), float(row["final_loss_mean"]), -float(row["final_acc_mean"]))
        prior = best.get(key)
        if prior is None or rank < (int(prior["nonfinite_count"]), float(prior["early_loss_auc_mean"]), float(prior["final_loss_mean"]), -float(prior["final_acc_mean"])):
            best[key] = row
    return by_config, best


def tuning_budgets(specs: list[OptimizerSpec]) -> dict[str, int]:
    budgets: dict[str, set[str]] = {}
    for spec in specs:
        budgets.setdefault(spec.method_family, set()).add(spec.config_id)
    return {family: len(configs) for family, configs in sorted(budgets.items())}


def gate_rows(best: dict[tuple[str, str], dict[str, object]], budgets: dict[str, int]) -> tuple[list[dict[str, object]], dict[str, object]]:
    tasks = sorted({task for task, _ in best})
    approximations = [f for f in FAMILIES if f not in {"adamw", "cautious_adamw"}]
    rows: list[dict[str, object]] = []
    pass_counts = {fam: 0 for fam in approximations}
    exact_gain_tasks = 0
    for task in tasks:
        adam = best[(task, "adamw")]
        exact = best[(task, "cautious_adamw")]
        exact_gain = float(adam["early_loss_auc_mean"]) - float(exact["early_loss_auc_mean"])
        if exact_gain > 0:
            exact_gain_tasks += 1
        for fam in approximations:
            cand = best[(task, fam)]
            approx_gain = float(adam["early_loss_auc_mean"]) - float(cand["early_loss_auc_mean"])
            retain = approx_gain / max(exact_gain, EPS) if exact_gain > 0 else float("nan")
            loss_gap = (float(cand["final_loss_mean"]) - float(adam["final_loss_mean"])) / max(abs(float(adam["final_loss_mean"])), EPS)
            acc_gap = float(cand["final_acc_mean"]) - float(adam["final_acc_mean"])
            wall_over = (float(cand["wall_time_sec_mean"]) - float(adam["wall_time_sec_mean"])) / max(float(adam["wall_time_sec_mean"]), EPS)
            state_ok = int(cand["added_persistent_state_bytes"]) == 0 and int(cand["state_bytes_persistent"]) == int(adam["state_bytes_persistent"])
            retain_ok = exact_gain > 0 and retain >= 0.80
            wall_ok = wall_over <= 0.25
            loss_ok = loss_gap <= 0.01
            acc_ok = acc_gap >= -0.005
            nonfinite_ok = int(cand["nonfinite_count"]) == 0
            task_pass = bool(retain_ok and wall_ok and loss_ok and acc_ok and state_ok and nonfinite_ok)
            pass_counts[fam] += int(task_pass)
            rows.append(
                {
                    "source": "C53",
                    "task": task,
                    "architecture": "tiny_cnn",
                    "method_family": fam,
                    "method_identity": cand["method_identity"],
                    "candidate_config_id": cand["config_id"],
                    "adamw_config_id": adam["config_id"],
                    "exact_cadamw_config_id": exact["config_id"],
                    "exact_early_auc_gain": exact_gain,
                    "approx_early_auc_gain": approx_gain,
                    "retained_exact_gain_frac": retain,
                    "wall_overhead_vs_adamw_frac": wall_over,
                    "loss_gap_vs_adamw_frac": loss_gap,
                    "acc_gap_vs_adamw_pp": acc_gap * 100.0,
                    "retain_ok": retain_ok,
                    "wall_ok": wall_ok,
                    "loss_ok": loss_ok,
                    "acc_ok": acc_ok,
                    "state_ok": state_ok,
                    "nonfinite_ok": nonfinite_ok,
                    "task_pass": task_pass,
                    "state_bytes_persistent": cand["state_bytes_persistent"],
                    "mask_cache_bytes": cand["mask_cache_bytes"],
                    "state_bytes_transient_upper": cand["state_bytes_transient_upper"],
                }
            )
    promoted = [fam for fam, count in pass_counts.items() if count >= 2]
    if exact_gain_tasks < len(tasks):
        decision = "revise_cell_exact_cadamw_no_gain"
    elif promoted:
        decision = "continue_mask_cadence_followup"
    else:
        decision = "stop_archive_no_cheap_mask_approximation"
    return rows, {"decision": decision, "pass_counts": pass_counts, "promoted": promoted, "exact_gain_tasks": exact_gain_tasks, "tasks": tasks, "budgets": budgets}


def seed_pairs(rows: list[dict[str, object]], best: dict[tuple[str, str], dict[str, object]]) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    tasks = sorted({str(r["task"]) for r in rows})
    for task in tasks:
        adam = best[(task, "adamw")]
        adam_rows = {int(r["seed"]): r for r in rows if str(r["task"]) == task and str(r["config_id"]) == str(adam["config_id"])}
        for fam in [f for f in FAMILIES if f != "adamw"]:
            cand = best[(task, fam)]
            cand_rows = {int(r["seed"]): r for r in rows if str(r["task"]) == task and str(r["config_id"]) == str(cand["config_id"])}
            loss_signs: list[str] = []
            acc_signs: list[str] = []
            auc_signs: list[str] = []
            for seed in sorted(set(adam_rows) & set(cand_rows)):
                a = adam_rows[seed]
                c = cand_rows[seed]
                loss_delta = float(c["final_loss"]) - float(a["final_loss"])
                acc_delta = float(c["final_acc"]) - float(a["final_acc"])
                auc_delta = float(c["early_loss_auc"]) - float(a["early_loss_auc"])
                loss_signs.append("-" if loss_delta < 0 else "+" if loss_delta > 0 else "0")
                acc_signs.append("+" if acc_delta > 0 else "-" if acc_delta < 0 else "0")
                auc_signs.append("-" if auc_delta < 0 else "+" if auc_delta > 0 else "0")
                out.append(
                    {
                        "source": "C53",
                        "task": task,
                        "architecture": "tiny_cnn",
                        "seed": seed,
                        "optimizer": cand["optimizer"],
                        "method_family": fam,
                        "candidate_config_id": cand["config_id"],
                        "adamw_config_id": adam["config_id"],
                        "ref_optimizer": "adamw",
                        "final_loss_delta": loss_delta,
                        "final_acc_delta_pp": acc_delta * 100.0,
                        "early_auc_delta_frac": auc_delta / max(abs(float(a["early_loss_auc"])), EPS),
                    }
                )
            out.append(
                {
                    "source": "C53",
                    "task": task,
                    "architecture": "tiny_cnn",
                    "seed": "signs",
                    "optimizer": cand["optimizer"],
                    "method_family": fam,
                    "candidate_config_id": cand["config_id"],
                    "adamw_config_id": adam["config_id"],
                    "ref_optimizer": "adamw",
                    "final_loss_delta": "".join(loss_signs),
                    "final_acc_delta_pp": "".join(acc_signs),
                    "early_auc_delta_frac": "".join(auc_signs),
                }
            )
    return out


def normalized_rows(best: dict[tuple[str, str], dict[str, object]], gates: list[dict[str, object]]) -> list[dict[str, object]]:
    gate_by = {(str(g["task"]), str(g["method_family"])): g for g in gates}
    rows: list[dict[str, object]] = []
    tasks = sorted({task for task, _ in best})
    for task in tasks:
        adam = best[(task, "adamw")]
        for fam in FAMILIES:
            cand = best[(task, fam)]
            if fam == "adamw":
                loss_gap = acc_gap = early_gap = 0.0
                gate_pass = "true"
            else:
                loss_gap = (float(cand["final_loss_mean"]) - float(adam["final_loss_mean"])) / max(abs(float(adam["final_loss_mean"])), EPS)
                acc_gap = float(cand["final_acc_mean"]) - float(adam["final_acc_mean"])
                early_gap = (float(cand["early_loss_auc_mean"]) - float(adam["early_loss_auc_mean"])) / max(abs(float(adam["early_loss_auc_mean"])), EPS)
                gate_pass = str(bool(gate_by.get((task, fam), {}).get("task_pass", False))).lower()
            rows.append(
                {
                    "source": "C53",
                    "task": task,
                    "architecture": "tiny_cnn",
                    "seed": "",
                    "optimizer": cand["optimizer"],
                    "method_identity": cand["method_identity"],
                    "is_proxy": "false",
                    "proxy_target": "",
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
                    "state_bytes_transient_upper": cand["state_bytes_transient_upper"],
                    "state_saving_vs_ref": 1.0 - (float(cand["state_bytes_persistent"]) / max(float(adam["state_bytes_persistent"]), EPS)),
                    "loss_gap_vs_ref": loss_gap,
                    "acc_gap_vs_ref_pp": acc_gap,
                    "early_auc_gap_vs_ref_frac": early_gap,
                    "loss_ok": str(loss_gap <= 0.01).lower(),
                    "acc_ok": str(acc_gap >= -0.005).lower(),
                    "early_ok": str(early_gap <= 0.03).lower(),
                    "state_ok": str(float(cand["state_bytes_persistent"]) <= float(adam["state_bytes_persistent"])).lower(),
                    "not_dominated": "",
                    "dominated_by": "",
                    "gate_pass": gate_pass,
                }
            )
    return rows


def write_report(path: Path, cfg: Config, command: str, best: dict[tuple[str, str], dict[str, object]], gates: list[dict[str, object]], gate: dict[str, object], pairs: list[dict[str, object]], artifacts: dict[str, str], total_wall: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    lines.append("# C53 C-AdamW Mask Cadence")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append(f"Decision: **{gate['decision']}**. This bounded proxy tests whether periodic or blockwise C-AdamW masks retain exact C-AdamW early-AUC gains with <=25% wall-time overhead over tuned AdamW and no extra persistent optimizer state.")
    lines.append("")
    lines.append("## Method")
    lines.append("")
    lines.append(f"- Run ID: `{cfg.run_id}`")
    lines.append(f"- Command: `{command}`")
    lines.append(f"- Device: `{cfg.device}`; torch threads: `{cfg.torch_threads}`; runtime: {total_wall:.2f} sec")
    lines.append(f"- Tasks: {', '.join(cfg.tasks)}; seeds: {', '.join(map(str, cfg.seeds))}")
    lines.append(f"- Budget: {cfg.example_budget} train examples/config, batch {cfg.batch_size}, eval every {cfg.eval_every_examples} examples.")
    lines.append("- Baselines: tuned AdamW and exact coordinate C-AdamW.")
    lines.append("- Approximations: periodic mask reuse N=2/4/8, tensor-block sign gate, and dim0 unitwise sign gate.")
    lines.append("- Periodic variants cache boolean masks between refreshes; this is reported as `mask_cache_bytes` and transient/cache overhead, not hidden in Adam moment state.")
    lines.append("")
    lines.append("## Gate")
    lines.append("")
    lines.append("| task | family | retained exact gain | wall overhead | loss gap | acc gap pp | state ok | cache bytes | task pass |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in gates:
        lines.append(
            "| {task} | {family} | {retain:.2%} | {wall:.2%} | {loss:.2%} | {acc:.3f} | {state_ok} | {cache} | {task_pass} |".format(
                task=r["task"],
                family=r["method_family"],
                retain=float(r["retained_exact_gain_frac"]) if math.isfinite(float(r["retained_exact_gain_frac"])) else float("nan"),
                wall=float(r["wall_overhead_vs_adamw_frac"]),
                loss=float(r["loss_gap_vs_adamw_frac"]),
                acc=float(r["acc_gap_vs_adamw_pp"]),
                state_ok="yes" if bool(r["state_ok"]) else "no",
                cache=r["mask_cache_bytes"],
                task_pass="yes" if bool(r["task_pass"]) else "no",
            )
        )
    lines.append("")
    lines.append(f"Pass counts: `{json.dumps(gate['pass_counts'], sort_keys=True)}`; promoted: `{gate['promoted']}`; exact C-AdamW gain tasks: `{gate['exact_gain_tasks']}/{len(gate['tasks'])}`.")
    lines.append("")
    lines.append("## Best Config Metrics")
    lines.append("")
    lines.append("| task | family | config | early AUC | final loss | final acc | mask keep | refresh frac | wall sec | persistent | cache | transient upper | nonfinite |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key in sorted(best):
        r = best[key]
        lines.append(
            "| {task} | {family} | {cfgid} | {auc:.6f} | {loss:.6f} | {acc:.4f} | {keep:.3f} | {refresh:.3f} | {wall:.3f} | {state} | {cache} | {transient} | {nf} |".format(
                task=r["task"],
                family=r["method_family"],
                cfgid=r["config_id"],
                auc=float(r["early_loss_auc_mean"]),
                loss=float(r["final_loss_mean"]),
                acc=float(r["final_acc_mean"]),
                keep=float(r["mask_keep_frac_mean"]) if math.isfinite(float(r["mask_keep_frac_mean"])) else float("nan"),
                refresh=float(r["mask_refresh_frac_mean"]) if math.isfinite(float(r["mask_refresh_frac_mean"])) else float("nan"),
                wall=float(r["wall_time_sec_mean"]),
                state=r["state_bytes_persistent"],
                cache=r["mask_cache_bytes"],
                transient=r["state_bytes_transient_upper"],
                nf=r["nonfinite_count"],
            )
        )
    lines.append("")
    lines.append("## Seed Signs Vs Tuned AdamW")
    lines.append("")
    lines.append("Signs use `-` as better for final loss and early AUC, `+` as better for accuracy.")
    lines.append("")
    lines.append("| task | family | loss signs | acc signs | early AUC signs |")
    lines.append("|---|---|---:|---:|---:|")
    for r in pairs:
        if str(r["seed"]) == "signs":
            lines.append(f"| {r['task']} | {r['method_family']} | {r['final_loss_delta']} | {r['final_acc_delta_pp']} | {r['early_auc_delta_frac']} |")
    lines.append("")
    lines.append("## Artifacts")
    lines.append("")
    for name, artifact_path in artifacts.items():
        lines.append(f"- `{name}`: `{artifact_path}`")
    lines.append("")
    lines.append("## Methodology Gate")
    lines.append("")
    lines.append("C42 methodology gate output is added after running the external CLI.")
    lines.append("")
    lines.append("## Limitations")
    lines.append("")
    lines.append("- This is an unfused Python/PyTorch tiny-CNN probe; wall-time overhead may differ with fused kernels.")
    lines.append("- Periodic mask reuse requires cached boolean masks. The report treats those bytes as cache/transient overhead, not Adam moment persistent state; a stricter deployment memory policy may reject periodic variants.")
    lines.append("- The gate is conditional on exact C-AdamW showing early-AUC gain in the chosen cell; if that fails, the cell should be revised before larger compute.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(cfg: Config, command: str) -> dict[str, object]:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    logger = JsonlLogger(cfg.output_dir / "events.jsonl", cfg.run_id)
    logger.write("run_start", "setup", 0, "starting", config={"tasks": cfg.tasks, "seeds": cfg.seeds, "example_budget": cfg.example_budget, "device": cfg.device})
    started = time.perf_counter()
    all_rows: list[dict[str, object]] = []
    all_curves: list[dict[str, object]] = []
    specs = make_specs(cfg)
    for task_name in cfg.tasks:
        for seed in cfg.seeds:
            set_deterministic(seed, cfg.torch_threads)
            task = load_task(task_name, seed, cfg)
            device = torch.device(cfg.device)
            base_model = make_model(device)
            base_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
            max_steps = math.ceil(cfg.example_budget / cfg.batch_size)
            batches = [make_indices(task.x_train.shape[0], cfg.batch_size, seed, salt=i) for i in range(max_steps + 1)]
            for spec in specs:
                row, curves = run_one(seed, task, spec, base_state, batches, cfg, logger)
                all_rows.append(row)
                all_curves.extend(curves)
    by_config, best = aggregate(all_rows)
    budgets = tuning_budgets(specs)
    gates, gate = gate_rows(best, budgets)
    pairs = seed_pairs(all_rows, best)
    norm = normalized_rows(best, gates)
    total_wall = time.perf_counter() - started
    artifacts = {
        "seed_results": str(cfg.output_dir / "seed_results.csv"),
        "eval_curves": str(cfg.output_dir / "eval_curves.csv"),
        "aggregate": str(cfg.output_dir / "aggregate.csv"),
        "gate": str(cfg.output_dir / "gate.csv"),
        "seed_pairs": str(cfg.output_dir / "seed_pairs.csv"),
        "normalized_methodology": str(cfg.output_dir / "normalized_methodology.csv"),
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
    summary = {"run_id": cfg.run_id, "decision": gate["decision"], "gate": gate, "artifacts": artifacts, "tasks": cfg.tasks, "seeds": cfg.seeds, "example_budget": cfg.example_budget, "total_wall_sec": total_wall, "command": command}
    Path(artifacts["summary"]).write_text(json.dumps(json_safe(summary), indent=2, sort_keys=True), encoding="utf-8")
    write_report(cfg.report_path, cfg, command, best, gates, gate, pairs, artifacts, total_wall)
    logger.write("run_end", "done", 0, "completed", metrics={"total_wall_sec": total_wall}, artifacts=artifacts)
    return summary


def default_run_id(smoke: bool) -> str:
    return f"C53_cadamw_mask_cadence_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{'smoke' if smoke else 'pilot'}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", default="mnist,fashion_mnist")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--example-budget", type=int, default=4096)
    parser.add_argument("--eval-every-examples", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--image-train-size", type=int, default=4096)
    parser.add_argument("--image-eval-size", type=int, default=1024)
    parser.add_argument("--lrs", default="0.001,0.003")
    parser.add_argument("--weight-decays", default="0,0.01")
    parser.add_argument("--schedules", default="constant")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--report-path", type=Path, default=Path("/workspace/reports/C53_cadamw_mask_cadence.md"))
    parser.add_argument("--run-id", default="")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if args.smoke:
        args.tasks = "mnist"
        args.seeds = "0"
        args.example_budget = min(args.example_budget, 1024)
        args.eval_every_examples = min(args.eval_every_examples, 256)
        args.lrs = "0.003"
        args.weight_decays = "0"
        args.schedules = "constant"
    run_id = args.run_id or default_run_id(args.smoke)
    output_dir = args.output_dir or Path("/workspace/research/cycle-cadamw-mask-cadence/artifacts") / run_id
    cfg = Config(
        tasks=parse_csv_tasks(args.tasks),
        seeds=parse_csv_ints(args.seeds),
        example_budget=args.example_budget,
        eval_every_examples=args.eval_every_examples,
        batch_size=args.batch_size,
        image_train_size=args.image_train_size,
        image_eval_size=args.image_eval_size,
        lrs=parse_csv_floats(args.lrs),
        weight_decays=parse_csv_floats(args.weight_decays),
        schedules=parse_csv_schedules(args.schedules),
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
