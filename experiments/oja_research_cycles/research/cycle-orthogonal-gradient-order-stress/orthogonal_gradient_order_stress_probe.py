#!/usr/bin/env python3
"""C46 orthogonal-gradient AdamW non-IID order stress probe.

This is a bounded cached-data proxy, not a reproduction of Orthogonal Gradients
for Streaming Video. It tests whether a full-flattened previous-gradient
projection helps tiny CNN training when consecutive mini-batches are made
highly correlated by sorted-by-label ordering.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import resource
import shlex
import subprocess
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
TASKS = ("mnist", "fashion_mnist", "sklearn_digits")
ORDER_MODES = ("shuffled_iid", "sorted_label")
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
    lr_multiplier: float = 1.0
    beta1: float = 0.9
    beta2: float = 0.999

    @property
    def cautious(self) -> bool:
        return self.optimizer == "cautious_adamw"

    @property
    def orthogonal(self) -> bool:
        return self.optimizer == "orthogonal_adamw"

    @property
    def effective_lr(self) -> float:
        return self.lr * self.lr_multiplier

    @property
    def config_id(self) -> str:
        mult = "" if abs(self.lr_multiplier - 1.0) <= 1e-12 else f"_lrm{self.lr_multiplier:.4f}"
        return f"{self.optimizer}{mult}_lr{self.lr:g}_wd{self.weight_decay:g}_b1{self.beta1:g}_b2{self.beta2:g}"


@dataclass(frozen=True)
class Config:
    tasks: tuple[str, ...]
    order_modes: tuple[str, ...]
    seeds: tuple[int, ...]
    example_budget: int
    eval_every_examples: int
    batch_size: int
    image_train_size: int
    image_eval_size: int
    digits_train_size: int
    digits_eval_size: int
    lr: float
    weight_decay: float
    device: str
    torch_threads: int
    lr_mult_probe_steps: int
    output_dir: Path
    report_path: Path
    run_id: str
    smoke: bool


def set_deterministic(seed: int, torch_threads: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(torch_threads)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False


def finite_mean(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.mean(vals)) if vals else float("nan")


def finite_std(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.std(vals)) if vals else float("nan")


def pct(value: object) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "nan"
    return f"{100.0 * v:.2f}%" if math.isfinite(v) else "nan"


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


def make_batches(y: torch.Tensor, order_mode: str, batch_size: int, total_steps: int, seed: int) -> list[torch.Tensor]:
    n = int(y.numel())
    if n <= 0:
        raise ValueError("empty training labels")
    if order_mode == "shuffled_iid":
        gen = torch.Generator(device="cpu").manual_seed(seed * 1_000_003 + 97)
        stream: list[torch.Tensor] = []
        while len(stream) * batch_size < total_steps * batch_size:
            stream.append(torch.randperm(n, generator=gen))
        flat = torch.cat(stream)
        return [flat[i * batch_size : (i + 1) * batch_size].clone() for i in range(total_steps)]
    if order_mode == "sorted_label":
        sorted_idx = torch.argsort(y, stable=True)
        need = total_steps * batch_size
        reps = math.ceil(need / n) + 1
        flat = sorted_idx.repeat(reps)[:need]
        return [flat[i * batch_size : (i + 1) * batch_size].clone() for i in range(total_steps)]
    raise ValueError(f"unknown order mode: {order_mode}")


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


def flatten_grads(params: list[nn.Parameter]) -> torch.Tensor:
    parts = []
    for p in params:
        if p.grad is None:
            parts.append(torch.zeros_like(p).reshape(-1))
        else:
            parts.append(p.grad.detach().reshape(-1))
    return torch.cat(parts) if parts else torch.empty(0)


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    denom = float(a.norm().item() * b.norm().item())
    if denom <= EPS:
        return float("nan")
    return float(torch.dot(a, b).item() / denom)


def param_count(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


class ProbeAdamW:
    """Local AdamW variants for raw, cautious, and full-flattened orthogonal grads."""

    def __init__(self, params: Iterable[nn.Parameter], spec: OptimizerSpec) -> None:
        self.params = [p for p in params if p.requires_grad]
        self.spec = spec
        self.step_idx = 0
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.prev_grad: torch.Tensor | None = None

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    def param_bytes(self) -> int:
        return int(sum(p.numel() * p.element_size() for p in self.params))

    def prev_buffer_bytes(self) -> int:
        return self.param_bytes() if self.spec.orthogonal else 0

    def state_bytes(self) -> int:
        mv = int(sum(t.numel() * t.element_size() for tensors in (self.m, self.v) for t in tensors))
        return mv + self.prev_buffer_bytes()

    def transient_upper_bytes(self) -> int:
        grad_bytes = self.param_bytes()
        if self.spec.orthogonal:
            return self.state_bytes() + 2 * grad_bytes
        if self.spec.cautious:
            return self.state_bytes() + grad_bytes
        return self.state_bytes()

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
        self.step_idx += 1
        b1 = self.spec.beta1
        b2 = self.spec.beta2
        b1_corr = max(1.0 - b1**self.step_idx, EPS)
        b2_corr = max(1.0 - b2**self.step_idx, EPS)
        lr = self.spec.effective_lr

        raw_flat = flatten_grads(self.params)
        if not torch.isfinite(raw_flat).all():
            raise FloatingPointError("nonfinite gradient")
        raw_prev_cos = cosine(raw_flat, self.prev_grad) if self.prev_grad is not None else float("nan")
        projected_flat = raw_flat
        projected_prev_cos = float("nan")
        proj_norm_ratio = 1.0
        if self.spec.orthogonal and self.prev_grad is not None:
            denom = self.prev_grad.dot(self.prev_grad).clamp_min(EPS)
            projected_flat = raw_flat - self.prev_grad * (raw_flat.dot(self.prev_grad) / denom)
            projected_prev_cos = cosine(projected_flat, self.prev_grad)
            proj_norm_ratio = float(projected_flat.norm().item() / max(float(raw_flat.norm().item()), EPS))

        if self.spec.weight_decay:
            for p in self.params:
                p.mul_(1.0 - lr * self.spec.weight_decay)

        kept: list[float] = []
        offset = 0
        for i, p in enumerate(self.params):
            numel = p.numel()
            raw_grad = raw_flat[offset : offset + numel].view_as(p)
            grad_for_mom = projected_flat[offset : offset + numel].view_as(p)
            offset += numel
            m = self.m[i]
            v = self.v[i]
            m.mul_(b1).add_(grad_for_mom, alpha=1.0 - b1)
            v.mul_(b2).addcmul_(grad_for_mom, grad_for_mom, value=1.0 - b2)
            update = (m / b1_corr) / ((v / b2_corr).sqrt().add(1.0e-8))
            if self.spec.cautious:
                update, keep = self.cautious_update(update, raw_grad)
                kept.append(keep)
            p.add_(update, alpha=-lr)

        self.prev_grad = raw_flat.detach().clone()
        return {
            "mask_keep_frac": finite_mean(kept) if kept else float("nan"),
            "raw_prev_grad_cos": raw_prev_cos,
            "projected_prev_grad_cos": projected_prev_cos,
            "projection_norm_ratio": proj_norm_ratio,
            "lr": lr,
        }


def estimate_lr_multiplier(
    seed: int,
    task: TaskData,
    base_state: dict[str, torch.Tensor],
    batches: list[torch.Tensor],
    cfg: Config,
) -> float:
    set_deterministic(seed, cfg.torch_threads)
    device = torch.device(cfg.device)
    model = make_model(task, device)
    model.load_state_dict({k: v.clone().to(device) for k, v in base_state.items()})
    params = [p for p in model.parameters() if p.requires_grad]
    x_train = task.x_train.to(device)
    y_train = task.y_train.to(device)
    prev: torch.Tensor | None = None
    ratios: list[float] = []
    for idx in batches[: max(cfg.lr_mult_probe_steps, 1)]:
        model.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x_train[idx.to(device)]), y_train[idx.to(device)])
        loss.backward()
        g = flatten_grads(params)
        if prev is not None:
            denom = prev.dot(prev).clamp_min(EPS)
            projected = g - prev * (g.dot(prev) / denom)
            ratios.append(float(projected.norm().item() / max(float(g.norm().item()), EPS)))
        prev = g.detach().clone()
    return float(min(1.0, max(0.25, finite_mean(ratios)))) if ratios else 1.0


def run_one(
    seed: int,
    task: TaskData,
    order_mode: str,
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
    optimizer = ProbeAdamW(model.parameters(), spec)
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
    raw_cos_points: list[float] = []
    projected_cos_points: list[float] = []
    projection_ratio_points: list[float] = []
    started = time.perf_counter()

    while examples_seen < cfg.example_budget:
        if examples_seen >= next_eval:
            eval_loss, eval_acc = evaluate(model, x_eval, y_eval)
            eval_points.append((examples_seen, eval_loss))
            curve_rows.append(
                {
                    "run_id": cfg.run_id,
                    "task": task.name,
                    "order_mode": order_mode,
                    "architecture": task.architecture,
                    "seed": seed,
                    "optimizer": spec.optimizer,
                    "method_family": spec.method_family,
                    "config_id": spec.config_id,
                    "examples_seen": examples_seen,
                    "step": step,
                    "eval_loss": eval_loss,
                    "eval_acc": eval_acc,
                    "raw_grad_cos_mean": finite_mean(raw_cos_points),
                    "projection_norm_ratio_mean": finite_mean(projection_ratio_points),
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
            info = optimizer.step()
        except FloatingPointError:
            nonfinite_count += 1
            break
        if math.isfinite(float(info["mask_keep_frac"])):
            mask_keep_points.append(float(info["mask_keep_frac"]))
        if math.isfinite(float(info["raw_prev_grad_cos"])):
            raw_cos_points.append(float(info["raw_prev_grad_cos"]))
        if math.isfinite(float(info["projected_prev_grad_cos"])):
            projected_cos_points.append(float(info["projected_prev_grad_cos"]))
        if math.isfinite(float(info["projection_norm_ratio"])):
            projection_ratio_points.append(float(info["projection_norm_ratio"]))
        examples_seen += int(cfg.batch_size)
        step += 1

    final_loss, final_acc = evaluate(model, x_eval, y_eval)
    if not eval_points or eval_points[-1][0] != examples_seen:
        eval_points.append((examples_seen, final_loss))
        curve_rows.append(
            {
                "run_id": cfg.run_id,
                "task": task.name,
                "order_mode": order_mode,
                "architecture": task.architecture,
                "seed": seed,
                "optimizer": spec.optimizer,
                "method_family": spec.method_family,
                "config_id": spec.config_id,
                "examples_seen": examples_seen,
                "step": step,
                "eval_loss": final_loss,
                "eval_acc": final_acc,
                "raw_grad_cos_mean": finite_mean(raw_cos_points),
                "projection_norm_ratio_mean": finite_mean(projection_ratio_points),
            }
        )
    if not math.isfinite(final_loss):
        nonfinite_count += 1
    wall = time.perf_counter() - started
    peak_gpu_mb = float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0
    model_param_bytes = param_count(model) * 4
    grad_bytes = model_param_bytes
    summary = {
        "run_id": cfg.run_id,
        "task": task.name,
        "task_order": f"{task.name}__{order_mode}",
        "order_mode": order_mode,
        "architecture": task.architecture,
        "seed": seed,
        "optimizer": spec.optimizer,
        "method_family": spec.method_family,
        "method_identity": spec.optimizer,
        "is_proxy": spec.orthogonal,
        "proxy_target": "full-flattened previous-gradient projection proxy, not streaming-video reproduction" if spec.orthogonal else "",
        "config_id": spec.config_id,
        "lr": spec.lr,
        "effective_lr": spec.effective_lr,
        "lr_multiplier": spec.lr_multiplier,
        "weight_decay": spec.weight_decay,
        "beta1": spec.beta1,
        "beta2": spec.beta2,
        "example_budget": cfg.example_budget,
        "examples_seen": examples_seen,
        "steps_completed": step,
        "early_loss_auc": auc_over_examples(eval_points, cfg.example_budget),
        "final_loss": final_loss,
        "final_acc": final_acc,
        "mask_keep_frac_mean": finite_mean(mask_keep_points),
        "raw_grad_cos_mean": finite_mean(raw_cos_points),
        "raw_grad_cos_std": finite_std(raw_cos_points),
        "projected_prev_grad_cos_mean": finite_mean(projected_cos_points),
        "projection_norm_ratio_mean": finite_mean(projection_ratio_points),
        "prev_grad_buffer_bytes": optimizer.prev_buffer_bytes(),
        "wall_time_sec": wall,
        "examples_per_sec": examples_seen / max(wall, EPS),
        "nonfinite_count": nonfinite_count,
        "state_bytes_persistent": optimizer.state_bytes(),
        "state_bytes_transient_upper": optimizer.transient_upper_bytes(),
        "param_bytes": model_param_bytes,
        "grad_bytes": grad_bytes,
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
            "raw_grad_cos_mean": summary["raw_grad_cos_mean"],
            "projection_norm_ratio_mean": summary["projection_norm_ratio_mean"],
            "wall_time_sec": wall,
            "nonfinite_count": nonfinite_count,
        },
        config={
            "task": task.name,
            "order_mode": order_mode,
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


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def aggregate(rows: list[dict[str, object]]) -> tuple[list[dict[str, object]], dict[tuple[str, str, str], dict[str, object]]]:
    grouped: dict[tuple[str, str, str, str], list[dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault(
            (str(row["task"]), str(row["order_mode"]), str(row["method_family"]), str(row["config_id"])),
            [],
        ).append(row)
    by_config: list[dict[str, object]] = []
    for (task, order_mode, family, config_id), rs in sorted(grouped.items()):
        first = rs[0]
        by_config.append(
            {
                "source": "C46",
                "task": task,
                "task_order": f"{task}__{order_mode}",
                "order_mode": order_mode,
                "architecture": first["architecture"],
                "method_family": family,
                "optimizer": first["optimizer"],
                "method_identity": first["method_identity"],
                "config_id": config_id,
                "is_proxy": first["is_proxy"],
                "proxy_target": first["proxy_target"],
                "lr": first["lr"],
                "effective_lr_mean": finite_mean(float(r["effective_lr"]) for r in rs),
                "lr_multiplier_mean": finite_mean(float(r["lr_multiplier"]) for r in rs),
                "weight_decay": first["weight_decay"],
                "n": len(rs),
                "early_loss_auc_mean": finite_mean(float(r["early_loss_auc"]) for r in rs),
                "early_loss_auc_std": finite_std(float(r["early_loss_auc"]) for r in rs),
                "final_loss_mean": finite_mean(float(r["final_loss"]) for r in rs),
                "final_loss_std": finite_std(float(r["final_loss"]) for r in rs),
                "final_acc_mean": finite_mean(float(r["final_acc"]) for r in rs),
                "final_acc_std": finite_std(float(r["final_acc"]) for r in rs),
                "raw_grad_cos_mean": finite_mean(float(r["raw_grad_cos_mean"]) for r in rs),
                "projected_prev_grad_cos_mean": finite_mean(float(r["projected_prev_grad_cos_mean"]) for r in rs),
                "projection_norm_ratio_mean": finite_mean(float(r["projection_norm_ratio_mean"]) for r in rs),
                "mask_keep_frac_mean": finite_mean(float(r["mask_keep_frac_mean"]) for r in rs),
                "prev_grad_buffer_bytes": int(first["prev_grad_buffer_bytes"]),
                "wall_time_sec_mean": finite_mean(float(r["wall_time_sec"]) for r in rs),
                "examples_per_sec_mean": finite_mean(float(r["examples_per_sec"]) for r in rs),
                "nonfinite_count": sum(int(r["nonfinite_count"]) for r in rs),
                "state_bytes_persistent": int(first["state_bytes_persistent"]),
                "state_bytes_transient_upper": int(first["state_bytes_transient_upper"]),
                "peak_gpu_mem_mb_mean": finite_mean(float(r["peak_gpu_mem_mb"]) for r in rs),
                "max_rss_mb_mean": finite_mean(float(r["max_rss_mb"]) for r in rs),
            }
        )
    best: dict[tuple[str, str, str], dict[str, object]] = {}
    for row in by_config:
        key = (str(row["task"]), str(row["order_mode"]), str(row["method_family"]))
        rank = (
            int(row["nonfinite_count"]),
            float(row["early_loss_auc_mean"]),
            float(row["final_loss_mean"]),
            -float(row["final_acc_mean"]),
        )
        if key not in best:
            best[key] = row
            continue
        prior = best[key]
        prior_rank = (
            int(prior["nonfinite_count"]),
            float(prior["early_loss_auc_mean"]),
            float(prior["final_loss_mean"]),
            -float(prior["final_acc_mean"]),
        )
        if rank < prior_rank:
            best[key] = row
    return by_config, best


def seed_pairs(
    rows: list[dict[str, object]],
    best: dict[tuple[str, str, str], dict[str, object]],
) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    cells = sorted({(str(r["task"]), str(r["order_mode"])) for r in rows})
    families = sorted({str(r["method_family"]) for r in rows if str(r["method_family"]) != "adamw"})
    for task, order_mode in cells:
        adam_best = best[(task, order_mode, "adamw")]
        adam_rows = {
            int(r["seed"]): r
            for r in rows
            if str(r["task"]) == task and str(r["order_mode"]) == order_mode and str(r["config_id"]) == str(adam_best["config_id"])
        }
        for family in families:
            fam_best = best.get((task, order_mode, family))
            if fam_best is None:
                continue
            fam_rows = {
                int(r["seed"]): r
                for r in rows
                if str(r["task"]) == task and str(r["order_mode"]) == order_mode and str(r["config_id"]) == str(fam_best["config_id"])
            }
            signs_loss: list[str] = []
            signs_acc: list[str] = []
            signs_auc: list[str] = []
            for seed in sorted(set(adam_rows) & set(fam_rows)):
                a = adam_rows[seed]
                f = fam_rows[seed]
                loss_delta = float(f["final_loss"]) - float(a["final_loss"])
                acc_delta = float(f["final_acc"]) - float(a["final_acc"])
                auc_delta_frac = (float(f["early_loss_auc"]) - float(a["early_loss_auc"])) / max(abs(float(a["early_loss_auc"])), EPS)
                signs_loss.append("-" if loss_delta < 0 else "+" if loss_delta > 0 else "0")
                signs_acc.append("+" if acc_delta > 0 else "-" if acc_delta < 0 else "0")
                signs_auc.append("-" if auc_delta_frac < 0 else "+" if auc_delta_frac > 0 else "0")
                out.append(
                    {
                        "source": "C46",
                        "task": f"{task}__{order_mode}",
                        "base_task": task,
                        "order_mode": order_mode,
                        "architecture": a["architecture"],
                        "seed": seed,
                        "optimizer": fam_best["optimizer"],
                        "method_family": family,
                        "lr": fam_best["lr"],
                        "candidate_config_id": fam_best["config_id"],
                        "ref_optimizer": "adamw",
                        "ref_config_id": adam_best["config_id"],
                        "final_loss_delta": loss_delta,
                        "final_acc_delta_pp": acc_delta * 100.0,
                        "early_auc_delta_frac": auc_delta_frac,
                    }
                )
            out.append(
                {
                    "source": "C46",
                    "task": f"{task}__{order_mode}",
                    "base_task": task,
                    "order_mode": order_mode,
                    "architecture": adam_rows[sorted(adam_rows)[0]]["architecture"] if adam_rows else "",
                    "seed": "signs",
                    "optimizer": fam_best["optimizer"],
                    "method_family": family,
                    "lr": fam_best["lr"],
                    "candidate_config_id": fam_best["config_id"],
                    "ref_optimizer": "adamw",
                    "ref_config_id": adam_best["config_id"],
                    "final_loss_delta": "".join(signs_loss),
                    "final_acc_delta_pp": "".join(signs_acc),
                    "early_auc_delta_frac": "".join(signs_auc),
                }
            )
    return out


def normalized_rows(best: dict[tuple[str, str, str], dict[str, object]]) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    cells = sorted({(task, order) for task, order, _ in best})
    families = ("adamw", "cautious_adamw", "orthogonal_adamw", "adamw_lr_mult")
    for task, order_mode in cells:
        adam = best[(task, order_mode, "adamw")]
        for family in families:
            cand = best.get((task, order_mode, family))
            if cand is None:
                continue
            loss_gap = (float(cand["final_loss_mean"]) - float(adam["final_loss_mean"])) / max(abs(float(adam["final_loss_mean"])), EPS)
            acc_gap = float(cand["final_acc_mean"]) - float(adam["final_acc_mean"])
            early_gap = (float(cand["early_loss_auc_mean"]) - float(adam["early_loss_auc_mean"])) / max(abs(float(adam["early_loss_auc_mean"])), EPS)
            state_ok = int(cand["state_bytes_persistent"]) <= int(adam["state_bytes_persistent"])
            is_ref = family == "adamw"
            out.append(
                {
                    "source": "C46",
                    "task": f"{task}__{order_mode}",
                    "base_task": task,
                    "order_mode": order_mode,
                    "architecture": cand["architecture"],
                    "seed": "",
                    "optimizer": cand["optimizer"],
                    "method_identity": cand["method_identity"],
                    "is_proxy": str(cand["is_proxy"]).lower(),
                    "proxy_target": cand["proxy_target"],
                    "lr": cand["lr"],
                    "effective_lr": cand["effective_lr_mean"],
                    "lr_multiplier": cand["lr_multiplier_mean"],
                    "weight_decay": cand["weight_decay"],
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
                    "loss_gap_vs_ref": 0.0 if is_ref else loss_gap,
                    "acc_gap_vs_ref_pp": 0.0 if is_ref else acc_gap,
                    "early_auc_gap_vs_ref_frac": 0.0 if is_ref else early_gap,
                    "loss_ok": str(True if is_ref else loss_gap <= 0.01),
                    "acc_ok": str(True if is_ref else acc_gap >= -0.005),
                    "early_ok": str(True if is_ref else early_gap <= 0.03),
                    "state_ok": str(True if is_ref else state_ok),
                    "not_dominated": "true" if is_ref else "",
                    "dominated_by": "",
                    "gate_pass": "true" if is_ref else "",
                }
            )
    return out


def gate_rows(best: dict[tuple[str, str, str], dict[str, object]]) -> tuple[list[dict[str, object]], dict[str, object]]:
    rows: list[dict[str, object]] = []
    correlated_passes = 0
    shuffled_regressions = 0
    final_harms = 0
    nonfinite = 0
    for task, order_mode in sorted({(task, order) for task, order, _ in best}):
        adam = best[(task, order_mode, "adamw")]
        cadam = best[(task, order_mode, "cautious_adamw")]
        orth = best[(task, order_mode, "orthogonal_adamw")]
        control = best.get((task, order_mode, "adamw_lr_mult"))
        orth_auc_gain_vs_adam = (float(adam["early_loss_auc_mean"]) - float(orth["early_loss_auc_mean"])) / max(abs(float(adam["early_loss_auc_mean"])), EPS)
        orth_auc_gain_vs_cadam = (float(cadam["early_loss_auc_mean"]) - float(orth["early_loss_auc_mean"])) / max(abs(float(cadam["early_loss_auc_mean"])), EPS)
        loss_gap_vs_adam = (float(orth["final_loss_mean"]) - float(adam["final_loss_mean"])) / max(abs(float(adam["final_loss_mean"])), EPS)
        acc_gap_vs_adam = float(orth["final_acc_mean"]) - float(adam["final_acc_mean"])
        loss_gap_vs_cadam = (float(orth["final_loss_mean"]) - float(cadam["final_loss_mean"])) / max(abs(float(cadam["final_loss_mean"])), EPS)
        acc_gap_vs_cadam = float(orth["final_acc_mean"]) - float(cadam["final_acc_mean"])
        no_final_harm = loss_gap_vs_adam <= 0.01 and acc_gap_vs_adam >= -0.005 and loss_gap_vs_cadam <= 0.01 and acc_gap_vs_cadam >= -0.005
        correlated_pass = order_mode == "sorted_label" and orth_auc_gain_vs_adam >= 0.03 and orth_auc_gain_vs_cadam >= 0.03
        shuffled_regression = order_mode == "shuffled_iid" and (
            orth_auc_gain_vs_adam < -0.03 or loss_gap_vs_adam > 0.01 or acc_gap_vs_adam < -0.005
        )
        correlated_passes += int(correlated_pass and no_final_harm and int(orth["nonfinite_count"]) == 0)
        shuffled_regressions += int(shuffled_regression)
        final_harms += int(not no_final_harm)
        nonfinite += int(orth["nonfinite_count"])
        rows.append(
            {
                "source": "C46",
                "task": task,
                "order_mode": order_mode,
                "orth_config": orth["config_id"],
                "adamw_config": adam["config_id"],
                "cautious_config": cadam["config_id"],
                "lr_mult_config": control["config_id"] if control else "",
                "orth_early_auc_gain_vs_adamw_frac": orth_auc_gain_vs_adam,
                "orth_early_auc_gain_vs_cautious_frac": orth_auc_gain_vs_cadam,
                "orth_final_loss_gap_vs_adamw_frac": loss_gap_vs_adam,
                "orth_final_acc_gap_vs_adamw_pp": acc_gap_vs_adam * 100.0,
                "orth_final_loss_gap_vs_cautious_frac": loss_gap_vs_cadam,
                "orth_final_acc_gap_vs_cautious_pp": acc_gap_vs_cadam * 100.0,
                "no_final_harm": no_final_harm,
                "correlated_gate_pass": correlated_pass and no_final_harm and int(orth["nonfinite_count"]) == 0,
                "shuffled_regression": shuffled_regression,
                "orth_prev_buffer_bytes": orth["prev_grad_buffer_bytes"],
                "orth_raw_grad_cos_mean": orth["raw_grad_cos_mean"],
                "orth_projected_prev_grad_cos_mean": orth["projected_prev_grad_cos_mean"],
                "orth_projection_norm_ratio_mean": orth["projection_norm_ratio_mean"],
                "adamw_raw_grad_cos_mean": adam["raw_grad_cos_mean"],
                "cautious_raw_grad_cos_mean": cadam["raw_grad_cos_mean"],
                "orth_wall_overhead_vs_adamw_frac": (float(orth["wall_time_sec_mean"]) - float(adam["wall_time_sec_mean"])) / max(float(adam["wall_time_sec_mean"]), EPS),
                "orth_persistent_bytes": orth["state_bytes_persistent"],
                "orth_transient_upper_bytes": orth["state_bytes_transient_upper"],
                "orth_nonfinite_count": orth["nonfinite_count"],
            }
        )
    required_sorted_cells = len([1 for task, order, family in best if order == "sorted_label" and family == "orthogonal_adamw"])
    decision = (
        "recommend_follow_up"
        if required_sorted_cells > 0
        and correlated_passes == required_sorted_cells
        and shuffled_regressions == 0
        and final_harms == 0
        and nonfinite == 0
        else "stop_archive_or_revise_narrowly"
    )
    return rows, {
        "decision": decision,
        "correlated_passes": correlated_passes,
        "required_sorted_cells": required_sorted_cells,
        "shuffled_regressions": shuffled_regressions,
        "final_harms": final_harms,
        "orthogonal_nonfinite": nonfinite,
    }


def parse_csv_ints(text: str) -> tuple[int, ...]:
    vals = tuple(int(part.strip()) for part in text.split(",") if part.strip())
    if not vals:
        raise ValueError("expected at least one integer")
    return vals


def parse_csv_strings(text: str, allowed: tuple[str, ...], label: str) -> tuple[str, ...]:
    vals = tuple(part.strip() for part in text.split(",") if part.strip())
    if not vals:
        raise ValueError(f"expected at least one {label}")
    unknown = sorted(set(vals) - set(allowed))
    if unknown:
        raise ValueError(f"unknown {label}: {unknown}")
    return vals


def make_run_id(prefix: str) -> str:
    return f"{prefix}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"


def build_cells(cfg: Config) -> list[dict[str, object]]:
    total_steps = math.ceil(cfg.example_budget / cfg.batch_size)
    cells: list[dict[str, object]] = []
    for task_name in cfg.tasks:
        for seed in cfg.seeds:
            task = load_task(task_name, seed, cfg)
            set_deterministic(seed, cfg.torch_threads)
            model = make_model(task, torch.device("cpu"))
            base_state = {k: v.detach().clone().cpu() for k, v in model.state_dict().items()}
            for order_mode in cfg.order_modes:
                batches = make_batches(task.y_train, order_mode, cfg.batch_size, total_steps, seed + len(task_name) * 31)
                cells.append({"task": task, "seed": seed, "order_mode": order_mode, "base_state": base_state, "batches": batches})
    return cells


def run_probe(args: argparse.Namespace) -> dict[str, object]:
    run_id = args.run_id or make_run_id("C46_smoke" if args.smoke else "C46_orthogonal_gradient_order_stress")
    tasks = parse_csv_strings(args.tasks, TASKS, "tasks")
    order_modes = parse_csv_strings(args.order_modes, ORDER_MODES, "order modes")
    if args.smoke:
        tasks = (tasks[0],)
        order_modes = (order_modes[0],)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = Config(
        tasks=tasks,
        order_modes=order_modes,
        seeds=parse_csv_ints(args.seeds if not args.smoke else str(parse_csv_ints(args.seeds)[0])),
        example_budget=args.example_budget if not args.smoke else min(args.example_budget, args.batch_size * 2),
        eval_every_examples=args.eval_every_examples,
        batch_size=args.batch_size,
        image_train_size=args.image_train_size if not args.smoke else min(args.image_train_size, 256),
        image_eval_size=args.image_eval_size if not args.smoke else min(args.image_eval_size, 128),
        digits_train_size=args.digits_train_size if not args.smoke else min(args.digits_train_size, 256),
        digits_eval_size=args.digits_eval_size if not args.smoke else min(args.digits_eval_size, 128),
        lr=args.lr,
        weight_decay=args.weight_decay,
        device=device,
        torch_threads=args.torch_threads,
        lr_mult_probe_steps=args.lr_mult_probe_steps,
        output_dir=args.output_dir or Path("/workspace/research/cycle-orthogonal-gradient-order-stress/artifacts") / run_id,
        report_path=args.report_path,
        run_id=run_id,
        smoke=args.smoke,
    )
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    logger = JsonlLogger(cfg.output_dir / "events.jsonl", cfg.run_id)
    logger.write(
        "run_start",
        "setup",
        0,
        "starting",
        config={
            "tasks": cfg.tasks,
            "order_modes": cfg.order_modes,
            "seeds": cfg.seeds,
            "example_budget": cfg.example_budget,
            "batch_size": cfg.batch_size,
            "device": cfg.device,
            "lr": cfg.lr,
            "weight_decay": cfg.weight_decay,
            "smoke": cfg.smoke,
        },
        message="C46 orthogonal-gradient order stress starting",
    )
    cells = build_cells(cfg)

    multiplier_measurements: dict[tuple[str, str], list[float]] = {}
    for cell in cells:
        task = cell["task"]
        assert isinstance(task, TaskData)
        key = (task.name, str(cell["order_mode"]))
        multiplier_measurements.setdefault(key, []).append(
            estimate_lr_multiplier(
                int(cell["seed"]),
                task,
                cell["base_state"],  # type: ignore[arg-type]
                cell["batches"],  # type: ignore[arg-type]
                cfg,
            )
        )
    lr_multipliers = {key: finite_mean(vals) for key, vals in multiplier_measurements.items()}
    multiplier_rows = [
        {"source": "C46", "task": k[0], "order_mode": k[1], "lr_multiplier": v, "n": len(multiplier_measurements[k])}
        for k, v in sorted(lr_multipliers.items())
    ]
    write_csv(cfg.output_dir / "lr_multiplier_measurements.csv", multiplier_rows)

    seed_rows: list[dict[str, object]] = []
    curves: list[dict[str, object]] = []
    for cell_i, cell in enumerate(cells):
        task = cell["task"]
        assert isinstance(task, TaskData)
        seed = int(cell["seed"])
        order_mode = str(cell["order_mode"])
        lr_mult = lr_multipliers[(task.name, order_mode)]
        specs = [
            OptimizerSpec("adamw", "adamw", cfg.lr, cfg.weight_decay),
            OptimizerSpec("cautious_adamw", "cautious_adamw", cfg.lr, cfg.weight_decay),
            OptimizerSpec("orthogonal_adamw", "orthogonal_adamw", cfg.lr, cfg.weight_decay),
            OptimizerSpec("adamw_lr_mult", "adamw_lr_mult", cfg.lr, cfg.weight_decay, lr_multiplier=lr_mult),
        ]
        for spec in specs:
            summary, curve_rows = run_one(
                seed,
                task,
                order_mode,
                spec,
                cell["base_state"],  # type: ignore[arg-type]
                cell["batches"],  # type: ignore[arg-type]
                cfg,
                logger,
            )
            seed_rows.append(summary)
            curves.extend(curve_rows)
        logger.write(
            "heartbeat",
            "train",
            cell_i + 1,
            "running",
            metrics={"cells_completed": cell_i + 1, "total_cells": len(cells)},
        )

    by_config, best = aggregate(seed_rows)
    seed_pair_rows = seed_pairs(seed_rows, best)
    norm_rows = normalized_rows(best)
    gates, gate_summary = gate_rows(best)

    paths = {
        "seed_results_csv": cfg.output_dir / "seed_results.csv",
        "eval_curves_csv": cfg.output_dir / "eval_curves.csv",
        "aggregate_csv": cfg.output_dir / "aggregate.csv",
        "normalized_csv": cfg.output_dir / "normalized_methodology.csv",
        "seed_pairs_csv": cfg.output_dir / "seed_pairs.csv",
        "gate_csv": cfg.output_dir / "gate_by_order.csv",
        "summary_json": cfg.output_dir / "summary.json",
        "events_jsonl": cfg.output_dir / "events.jsonl",
        "lr_multiplier_csv": cfg.output_dir / "lr_multiplier_measurements.csv",
    }
    write_csv(paths["seed_results_csv"], seed_rows)
    write_csv(paths["eval_curves_csv"], curves)
    write_csv(paths["aggregate_csv"], by_config)
    write_csv(paths["normalized_csv"], norm_rows)
    write_csv(paths["seed_pairs_csv"], seed_pair_rows)
    write_csv(paths["gate_csv"], gates)
    summary = {
        "run_id": cfg.run_id,
        "decision": gate_summary["decision"],
        "gate_summary": gate_summary,
        "paths": {k: str(v) for k, v in paths.items()},
        "config": {
            "tasks": cfg.tasks,
            "order_modes": cfg.order_modes,
            "seeds": cfg.seeds,
            "example_budget": cfg.example_budget,
            "eval_every_examples": cfg.eval_every_examples,
            "batch_size": cfg.batch_size,
            "image_train_size": cfg.image_train_size,
            "image_eval_size": cfg.image_eval_size,
            "lr": cfg.lr,
            "weight_decay": cfg.weight_decay,
            "device": cfg.device,
            "torch_threads": cfg.torch_threads,
            "smoke": cfg.smoke,
        },
        "lr_multipliers": {f"{k[0]}__{k[1]}": v for k, v in lr_multipliers.items()},
    }
    paths["summary_json"].write_text(json.dumps(json_safe(summary), indent=2, sort_keys=True), encoding="utf-8")
    logger.write("run_end", "done", len(seed_rows), "completed", metrics={"seed_rows": len(seed_rows)}, artifacts=summary["paths"])
    print(json.dumps(json_safe(summary), indent=2, sort_keys=True))
    return summary


def table(rows: list[dict[str, str]], columns: list[str]) -> list[str]:
    out = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for r in rows:
        out.append("| " + " | ".join(str(r.get(c, "")) for c in columns) + " |")
    return out


def fmt_float(value: object, digits: int = 4) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "nan"
    return f"{v:.{digits}f}" if math.isfinite(v) else "nan"


def load_summary(output_dir: Path) -> dict[str, object]:
    path = output_dir / "summary.json"
    return json.loads(path.read_text(encoding="utf-8"))


def run_methodology_gate(args: argparse.Namespace) -> int:
    out_dir = args.gate_out_dir or (args.output_dir / "methodology_gate")
    cmd = [
        "uv",
        "run",
        "python",
        "/workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py",
        "--normalized-csv",
        str(args.output_dir / "normalized_methodology.csv"),
        "--seed-csv",
        str(args.output_dir / "seed_pairs.csv"),
        "--source",
        "C46",
        "--out-dir",
        str(out_dir),
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / "methodology_gate_command.json"
    completed = subprocess.run(cmd, cwd="/workspace", text=True, capture_output=True, check=False)
    result_path.write_text(
        json.dumps(
            {
                "command": " ".join(shlex.quote(part) for part in cmd),
                "returncode": completed.returncode,
                "stdout": completed.stdout,
                "stderr": completed.stderr,
                "out_dir": str(out_dir),
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    sys.stdout.write(completed.stdout)
    sys.stderr.write(completed.stderr)
    return int(completed.returncode)


def write_report(args: argparse.Namespace) -> None:
    summary = load_summary(args.output_dir)
    aggregate = read_csv(args.output_dir / "aggregate.csv")
    gates = read_csv(args.output_dir / "gate_by_order.csv")
    seed_pairs_rows = [r for r in read_csv(args.output_dir / "seed_pairs.csv") if r.get("seed") == "signs"]
    gate_summary = summary.get("gate_summary", {})
    methodology_dir = args.methodology_dir or (args.output_dir / "methodology_gate")
    methodology_summary_path = methodology_dir / "summary.json"
    methodology_command_path = methodology_dir / "methodology_gate_command.json"
    methodology_text = str(methodology_summary_path)
    if not methodology_summary_path.exists():
        methodology_text = f"{methodology_summary_path} (missing; command log {methodology_command_path})"

    gate_display = []
    for r in gates:
        gate_display.append(
            {
                "task": r["task"],
                "order": r["order_mode"],
                "orth AUC gain vs AdamW": pct(r["orth_early_auc_gain_vs_adamw_frac"]),
                "orth AUC gain vs C-AdamW": pct(r["orth_early_auc_gain_vs_cautious_frac"]),
                "loss gap vs AdamW": pct(r["orth_final_loss_gap_vs_adamw_frac"]),
                "acc gap pp": fmt_float(r["orth_final_acc_gap_vs_adamw_pp"], 3),
                "pass": r["correlated_gate_pass"] if r["order_mode"] == "sorted_label" else f"regression={r['shuffled_regression']}",
            }
        )
    seed_display = []
    for r in seed_pairs_rows:
        if r.get("optimizer") == "orthogonal_adamw":
            seed_display.append(
                {
                    "task": r["base_task"],
                    "order": r["order_mode"],
                    "optimizer": r["optimizer"],
                    "loss signs": r["final_loss_delta"],
                    "acc signs": r["final_acc_delta_pp"],
                    "early AUC signs": r["early_auc_delta_frac"],
                }
            )

    agg_display = []
    for r in aggregate:
        if r.get("optimizer") in {"adamw", "cautious_adamw", "orthogonal_adamw", "adamw_lr_mult"}:
            agg_display.append(
                {
                    "task": r["task"],
                    "order": r["order_mode"],
                    "optimizer": r["optimizer"],
                    "early AUC": fmt_float(r["early_loss_auc_mean"], 5),
                    "final loss": fmt_float(r["final_loss_mean"], 5),
                    "final acc": fmt_float(r["final_acc_mean"], 4),
                    "grad cos": fmt_float(r["raw_grad_cos_mean"], 4),
                    "prev bytes": r["prev_grad_buffer_bytes"],
                    "persistent": r["state_bytes_persistent"],
                    "transient upper": r["state_bytes_transient_upper"],
                    "wall s": fmt_float(r["wall_time_sec_mean"], 3),
                    "nonfinite": r["nonfinite_count"],
                }
            )

    decision = str(gate_summary.get("decision", summary.get("decision", "")))
    recommendation = (
        "Recommend follow-up."
        if decision == "recommend_follow_up"
        else "Recommend stop/archive or revise narrowly; this proxy did not satisfy the required C46 follow-up gate."
    )

    lines = [
        "# C46 Orthogonal-Gradient Order Stress",
        "",
        "## Source / Proxy Warning",
        "",
        "This is a proxy stress cycle inspired by Orthogonal Gradients for Streaming Video. It is not a CVPR streaming-video reproduction and does not test the paper's video models, data stream, augmentations, or full training recipe.",
        "",
        f"Run ID: `{summary['run_id']}`",
        "",
        "## Commands",
        "",
        "```bash",
        "uv run python /workspace/research/cycle-orthogonal-gradient-order-stress/orthogonal_gradient_order_stress_probe.py run --smoke --tasks mnist,fashion_mnist --order-modes shuffled_iid,sorted_label --seeds 0,1,2 --device auto",
        "uv run python /workspace/research/cycle-orthogonal-gradient-order-stress/orthogonal_gradient_order_stress_probe.py run --tasks mnist,fashion_mnist --order-modes shuffled_iid,sorted_label --seeds 0,1,2 --device auto --example-budget 4096 --eval-every-examples 512 --batch-size 64",
        f"uv run python /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py --normalized-csv {args.output_dir / 'normalized_methodology.csv'} --seed-csv {args.output_dir / 'seed_pairs.csv'} --source C46 --out-dir {methodology_dir}",
        f"uv run python /workspace/research/cycle-orthogonal-gradient-order-stress/orthogonal_gradient_order_stress_probe.py report --output-dir {args.output_dir} --methodology-dir {methodology_dir} --report-path {args.report_path}",
        "```",
        "",
        "## Implementation",
        "",
        "- AdamW and C-AdamW use local AdamW m/v buffers with identical LR, WD, beta, schedule-free budget.",
        "- C-AdamW follows the C37/C40/C43 convention: `mask = (update * grad) > 0`, rescale by `numel / kept`, zero update if no coordinates are kept, and no extra persistent state beyond AdamW m/v.",
        "- Orthogonal-AdamW stores one full previous flattened raw gradient buffer. At each step it uses `g_proj = g - g_prev * dot(g, g_prev) / ||g_prev||^2` for AdamW m/v; the first step is unprojected. This is full flattened projection, not per-parameter projection.",
        "- AdamW LR-multiplier control uses a task/order measured mean projection norm ratio from cheap initial gradients, then runs AdamW with `lr * ratio`.",
        "",
        "## Gate Table",
        "",
        *table(gate_display, ["task", "order", "orth AUC gain vs AdamW", "orth AUC gain vs C-AdamW", "loss gap vs AdamW", "acc gap pp", "pass"]),
        "",
        "## Aggregate Metrics",
        "",
        *table(
            agg_display,
            [
                "task",
                "order",
                "optimizer",
                "early AUC",
                "final loss",
                "final acc",
                "grad cos",
                "prev bytes",
                "persistent",
                "transient upper",
                "wall s",
                "nonfinite",
            ],
        ),
        "",
        "## Seed Signs",
        "",
        "Signs are candidate minus AdamW. For final loss and early AUC, `-` is better; for accuracy, `+` is better.",
        "",
        *table(seed_display, ["task", "order", "optimizer", "loss signs", "acc signs", "early AUC signs"]),
        "",
        "## Methodology Gate",
        "",
        f"Methodology-gate output path: `{methodology_text}`",
        f"Command capture: `{methodology_command_path}`",
        "",
        "## Changed Files",
        "",
        "- `/workspace/research/cycle-orthogonal-gradient-order-stress/orthogonal_gradient_order_stress_probe.py`",
        "- `/workspace/reports/C46_orthogonal_gradient_order_stress.md`",
        "",
        "## Recommendation",
        "",
        recommendation,
        "",
        "## Limitations",
        "",
        "- Cached MNIST/Fashion-MNIST tiny CNNs are only a local stress proxy, not streaming video.",
        "- The run uses a compact fixed LR/WD budget and three seeds; it can expose order sensitivity but cannot establish broad optimizer quality.",
        "- Transient memory is a proxy upper bound from tensor sizes, not an allocator peak profile.",
        "- The methodology gate is generic optimizer-probe tooling; C46's decisive gate is the stricter correlated-order no-harm rule above.",
        "",
    ]
    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text("\n".join(lines), encoding="utf-8")
    print(str(args.report_path))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run")
    run.add_argument("--run-id", default="")
    run.add_argument("--tasks", default="mnist,fashion_mnist")
    run.add_argument("--order-modes", default="shuffled_iid,sorted_label")
    run.add_argument("--seeds", default="0,1,2")
    run.add_argument("--example-budget", type=int, default=4096)
    run.add_argument("--eval-every-examples", type=int, default=512)
    run.add_argument("--batch-size", type=int, default=64)
    run.add_argument("--image-train-size", type=int, default=2048)
    run.add_argument("--image-eval-size", type=int, default=1024)
    run.add_argument("--digits-train-size", type=int, default=1200)
    run.add_argument("--digits-eval-size", type=int, default=360)
    run.add_argument("--lr", type=float, default=0.001)
    run.add_argument("--weight-decay", type=float, default=0.01)
    run.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    run.add_argument("--torch-threads", type=int, default=1)
    run.add_argument("--lr-mult-probe-steps", type=int, default=8)
    run.add_argument("--output-dir", type=Path, default=None)
    run.add_argument("--report-path", type=Path, default=Path("/workspace/reports/C46_orthogonal_gradient_order_stress.md"))
    run.add_argument("--smoke", action="store_true")

    gate = sub.add_parser("methodology-gate")
    gate.add_argument("--output-dir", type=Path, required=True)
    gate.add_argument("--gate-out-dir", type=Path, default=None)

    report = sub.add_parser("report")
    report.add_argument("--output-dir", type=Path, required=True)
    report.add_argument("--methodology-dir", type=Path, default=None)
    report.add_argument("--report-path", type=Path, default=Path("/workspace/reports/C46_orthogonal_gradient_order_stress.md"))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "run":
        run_probe(args)
    elif args.command == "methodology-gate":
        raise SystemExit(run_methodology_gate(args))
    elif args.command == "report":
        write_report(args)
    else:
        raise ValueError(args.command)


if __name__ == "__main__":
    main()
