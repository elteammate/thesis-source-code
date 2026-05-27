#!/usr/bin/env python3
"""C57 LR-squared decoupled weight decay sidecar.

Bounded cached-task probe for whether AdamW/C-AdamW schedule sensitivity can be
partly explained by replacing standard decoupled weight decay
``p *= 1 - lr_t * wd`` with a no-state sidecar
``p *= 1 - (wd / lr_ref) * lr_t**2``.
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
LR2_CONVENTION = "calibrated_wd_lr2_eq_weight_decay_div_reference_lr"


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
    schedule: str = "constant"
    beta1: float = 0.9
    beta2: float = 0.999

    @property
    def cautious(self) -> bool:
        return self.optimizer in {"cautious_adamw", "cautious_adamw_lr2_wd"}

    @property
    def lr2_decay(self) -> bool:
        return self.optimizer in {"adamw_lr2_wd", "cautious_adamw_lr2_wd"}

    @property
    def base_family(self) -> str:
        if self.optimizer in {"adamw", "adamw_lr2_wd"}:
            return "adamw"
        return "cautious_adamw"

    @property
    def active_decay(self) -> bool:
        return self.weight_decay > 0.0

    @property
    def config_key(self) -> str:
        return f"{self.schedule}|lr={self.lr:g}|wd={self.weight_decay:g}|b1={self.beta1:g}|b2={self.beta2:g}"

    @property
    def config_id(self) -> str:
        sched = "" if self.schedule == "constant" else f"_{self.schedule}"
        return f"{self.optimizer}{sched}_lr{self.lr:g}_wd{self.weight_decay:g}_b1{self.beta1:g}_b2{self.beta2:g}"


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
    schedules: tuple[str, ...]
    enable_cautious_lr2: bool
    device: str
    torch_threads: int
    output_dir: Path
    report_path: Path
    run_id: str
    smoke: bool


class ProbeAdamW:
    """Local AdamW/C-AdamW with standard or LR-squared decoupled WD."""

    def __init__(self, params: Iterable[nn.Parameter], spec: OptimizerSpec, total_steps: int, seed: int) -> None:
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
            progress = min(max((self.step_idx - 1) / float(self.total_steps - 1), 0.0), 1.0)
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
    def decay_factor(self, lr: float) -> tuple[float, float, float]:
        """Return multiplicative shrink, effective per-step decay, wd_lr2.

        LR-squared WD uses wd_lr2 = wd / lr_ref with lr_ref set to the base LR
        of the row. Thus constant LR matches standard AdamW cumulative shrink,
        while decaying schedules apply less shrink late in training.
        """
        if self.spec.weight_decay <= 0.0:
            return 1.0, 0.0, 0.0
        if self.spec.lr2_decay:
            lr_ref = max(float(self.spec.lr), EPS)
            wd_lr2 = float(self.spec.weight_decay) / lr_ref
            effective_decay = wd_lr2 * lr * lr
        else:
            wd_lr2 = float("nan")
            effective_decay = float(self.spec.weight_decay) * lr
        return 1.0 - effective_decay, effective_decay, wd_lr2

    @torch.no_grad()
    def step(self) -> dict[str, float]:
        self.step_idx += 1
        lr = self.lr_now()
        b1 = self.spec.beta1
        b2 = self.spec.beta2
        b1_corr = max(1.0 - b1**self.step_idx, EPS)
        b2_corr = max(1.0 - b2**self.step_idx, EPS)
        cautious_kept: list[float] = []
        shrink, effective_decay, wd_lr2 = self.decay_factor(lr)
        if shrink <= 0.0 or not math.isfinite(shrink):
            raise FloatingPointError(f"invalid decay shrink factor {shrink}")
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            grad = p.grad
            if not torch.isfinite(grad).all():
                raise FloatingPointError("nonfinite gradient")
            m = self.m[i]
            v = self.v[i]
            m.mul_(b1).add_(grad, alpha=1.0 - b1)
            v.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
            update = (m / b1_corr) / ((v / b2_corr).sqrt().add(1.0e-8))
            if self.spec.cautious:
                update, keep = self.cautious_update(update, grad)
                cautious_kept.append(keep)

            if self.spec.weight_decay:
                p.mul_(shrink)

            p.add_(update, alpha=-lr)
        return {
            "cautious_keep_frac": finite_mean(cautious_kept) if cautious_kept else float("nan"),
            "decay_shrink": shrink,
            "effective_decay": effective_decay,
            "wd_lr2": wd_lr2,
            "lr": lr,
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


def parse_csv_strings(text: str, allowed: tuple[str, ...], what: str) -> tuple[str, ...]:
    vals = tuple(part.strip() for part in text.split(",") if part.strip())
    if not vals:
        raise ValueError(f"expected at least one {what}")
    unknown = sorted(set(vals) - set(allowed))
    if unknown:
        raise ValueError(f"unknown {what}: {unknown}")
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


def pearson_corr(xs: Iterable[float], ys: Iterable[float]) -> float:
    pairs = [(float(x), float(y)) for x, y in zip(xs, ys) if math.isfinite(float(x)) and math.isfinite(float(y))]
    if len(pairs) < 2:
        return float("nan")
    x = np.asarray([p[0] for p in pairs], dtype=np.float64)
    y = np.asarray([p[1] for p in pairs], dtype=np.float64)
    if float(np.std(x)) <= EPS or float(np.std(y)) <= EPS:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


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


@torch.no_grad()
def param_l2_norm(model: nn.Module) -> float:
    total = 0.0
    for p in model.parameters():
        if p.requires_grad:
            total += float(p.detach().pow(2).sum().item())
    return math.sqrt(total)


@torch.no_grad()
def grad_l2_norm(model: nn.Module) -> float:
    total = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total += float(p.grad.detach().pow(2).sum().item())
    return math.sqrt(total)


def make_specs(cfg: Config) -> list[OptimizerSpec]:
    specs: list[OptimizerSpec] = []
    methods = [
        ("adamw", "adamw"),
        ("adamw_lr2_wd", "adamw_lr2_wd"),
        ("cautious_adamw", "cautious_adamw"),
    ]
    if cfg.enable_cautious_lr2:
        methods.append(("cautious_adamw_lr2_wd", "cautious_adamw_lr2_wd"))
    for schedule in cfg.schedules:
        for wd in cfg.weight_decays:
            for lr in cfg.lrs:
                for opt, family in methods:
                    specs.append(OptimizerSpec(opt, family, lr, wd, schedule=schedule))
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
    optimizer = ProbeAdamW(model.parameters(), spec, total_steps=total_steps, seed=seed)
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
    cautious_keep_points: list[float] = []
    effective_decay_points: list[float] = []
    decay_shrink_points: list[float] = []
    wd_lr2_points: list[float] = []
    lr_points: list[float] = []
    param_norm_points: list[float] = [param_l2_norm(model)]
    grad_norm_points: list[float] = []
    cumulative_shrink = 1.0
    started = time.perf_counter()

    while examples_seen < cfg.example_budget:
        if examples_seen >= next_eval:
            eval_loss, eval_acc = evaluate(model, x_eval, y_eval)
            param_norm = param_l2_norm(model)
            param_norm_points.append(param_norm)
            eval_points.append((examples_seen, eval_loss))
            curve_rows.append(
                {
                    "task": task.name,
                    "seed": seed,
                    "optimizer": spec.optimizer,
                    "method_family": spec.method_family,
                    "config_id": spec.config_id,
                    "config_key": spec.config_key,
                    "examples_seen": examples_seen,
                    "step": step,
                    "eval_loss": eval_loss,
                    "eval_acc": eval_acc,
                    "cautious_keep_frac_mean": finite_mean(cautious_keep_points),
                    "effective_decay_mean": finite_mean(effective_decay_points),
                    "decay_shrink_mean": finite_mean(decay_shrink_points),
                    "cumulative_shrink": cumulative_shrink,
                    "lr_mean": finite_mean(lr_points),
                    "param_l2_norm": param_norm,
                    "grad_l2_norm_mean": finite_mean(grad_norm_points),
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
        grad_norm_points.append(grad_l2_norm(model))
        try:
            info = optimizer.step()
            cautious_keep_points.append(float(info["cautious_keep_frac"]))
            effective_decay_points.append(float(info["effective_decay"]))
            decay_shrink_points.append(float(info["decay_shrink"]))
            wd_lr2_points.append(float(info["wd_lr2"]))
            cumulative_shrink *= float(info["decay_shrink"])
            lr_points.append(float(info["lr"]))
        except FloatingPointError:
            nonfinite_count += 1
            break
        examples_seen += int(batch_size)
        step += 1

    final_loss, final_acc = evaluate(model, x_eval, y_eval)
    if not eval_points or eval_points[-1][0] != examples_seen:
        param_norm = param_l2_norm(model)
        param_norm_points.append(param_norm)
        eval_points.append((examples_seen, final_loss))
        curve_rows.append(
            {
                "task": task.name,
                "seed": seed,
                "optimizer": spec.optimizer,
                "method_family": spec.method_family,
                "config_id": spec.config_id,
                "config_key": spec.config_key,
                "examples_seen": examples_seen,
                "step": step,
                "eval_loss": final_loss,
                "eval_acc": final_acc,
                "cautious_keep_frac_mean": finite_mean(cautious_keep_points),
                "effective_decay_mean": finite_mean(effective_decay_points),
                "decay_shrink_mean": finite_mean(decay_shrink_points),
                "cumulative_shrink": cumulative_shrink,
                "lr_mean": finite_mean(lr_points),
                "param_l2_norm": param_norm,
                "grad_l2_norm_mean": finite_mean(grad_norm_points),
            }
        )
    if not math.isfinite(final_loss):
        nonfinite_count += 1
    wall = time.perf_counter() - started
    peak_gpu_mb = float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0
    persistent_state_bytes = optimizer.state_bytes()
    model_param_bytes = param_count(model) * 4
    grad_bytes = param_count(model) * 4
    transient_extra_bytes = 0
    param_norm_initial = param_norm_points[0] if param_norm_points else float("nan")
    param_norm_final = param_norm_points[-1] if param_norm_points else float("nan")
    param_norm_mean = finite_mean(param_norm_points)
    param_norm_std = finite_std(param_norm_points)
    param_norm_cv = param_norm_std / max(abs(param_norm_mean), EPS) if math.isfinite(param_norm_mean) else float("nan")
    param_norm_drift_frac = (param_norm_final - param_norm_initial) / max(abs(param_norm_initial), EPS)
    summary = {
        "source": "C57",
        "run_id": cfg.run_id,
        "task": task.name,
        "seed": seed,
        "optimizer": spec.optimizer,
        "method_family": spec.method_family,
        "method_identity": spec.method_family,
        "base_family": spec.base_family,
        "config_id": spec.config_id,
        "config_key": spec.config_key,
        "lr": spec.lr,
        "weight_decay": spec.weight_decay,
        "schedule": spec.schedule,
        "beta1": spec.beta1,
        "beta2": spec.beta2,
        "lr2_decay": spec.lr2_decay,
        "decay_convention": LR2_CONVENTION if spec.lr2_decay else "standard_adamw_decoupled_wd",
        "wd_lr2": finite_mean(wd_lr2_points),
        "example_budget": cfg.example_budget,
        "examples_seen": examples_seen,
        "steps_completed": step,
        "early_loss_auc": auc_over_examples(eval_points, cfg.example_budget),
        "loss_auc_per_example": auc_over_examples(eval_points, cfg.example_budget),
        "final_loss": final_loss,
        "final_acc": final_acc,
        "cautious_keep_frac_mean": finite_mean(cautious_keep_points),
        "effective_decay_mean": finite_mean(effective_decay_points),
        "effective_decay_first": effective_decay_points[0] if effective_decay_points else 0.0,
        "effective_decay_last": effective_decay_points[-1] if effective_decay_points else 0.0,
        "decay_shrink_mean": finite_mean(decay_shrink_points),
        "cumulative_shrink": cumulative_shrink,
        "lr_mean": finite_mean(lr_points),
        "lr_last": lr_points[-1] if lr_points else float("nan"),
        "param_l2_norm_initial": param_norm_initial,
        "param_l2_norm_mean": param_norm_mean,
        "param_l2_norm_std": param_norm_std,
        "param_l2_norm_cv": param_norm_cv,
        "param_l2_norm_final": param_norm_final,
        "param_l2_norm_drift_frac": param_norm_drift_frac,
        "grad_l2_norm_mean": finite_mean(grad_norm_points),
        "grad_l2_norm_max": max(grad_norm_points) if grad_norm_points else float("nan"),
        "wall_time_sec": wall,
        "examples_per_sec": examples_seen / max(wall, EPS),
        "nonfinite_count": nonfinite_count,
        "state_bytes_persistent": persistent_state_bytes,
        "state_bytes_transient_upper": persistent_state_bytes + grad_bytes + transient_extra_bytes,
        "param_bytes": model_param_bytes,
        "grad_bytes": grad_bytes,
        "sidecar_bytes_transient_upper": transient_extra_bytes,
        "total_train_bytes_upper": persistent_state_bytes + model_param_bytes + grad_bytes + transient_extra_bytes,
        "peak_gpu_mem_mb": peak_gpu_mb,
        "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "task_source": task.source,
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
            "cautious_keep_frac_mean": summary["cautious_keep_frac_mean"],
            "effective_decay_mean": summary["effective_decay_mean"],
            "cumulative_shrink": summary["cumulative_shrink"],
            "param_l2_norm_final": summary["param_l2_norm_final"],
            "grad_l2_norm_mean": summary["grad_l2_norm_mean"],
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
                "source": "C57",
                "task": task,
                "method_family": family,
                "optimizer": first["optimizer"],
                "method_identity": first["method_identity"],
                "base_family": first["base_family"],
                "config_id": config_id,
                "config_key": first["config_key"],
                "lr": first["lr"],
                "weight_decay": first["weight_decay"],
                "schedule": first["schedule"],
                "beta1": first["beta1"],
                "beta2": first["beta2"],
                "lr2_decay": first["lr2_decay"],
                "decay_convention": first["decay_convention"],
                "wd_lr2": finite_mean(float(r["wd_lr2"]) for r in rs),
                "n": len(rs),
                "early_loss_auc_mean": finite_mean(float(r["early_loss_auc"]) for r in rs),
                "early_loss_auc_std": finite_std(float(r["early_loss_auc"]) for r in rs),
                "final_loss_mean": finite_mean(float(r["final_loss"]) for r in rs),
                "final_loss_std": finite_std(float(r["final_loss"]) for r in rs),
                "final_acc_mean": finite_mean(float(r["final_acc"]) for r in rs),
                "final_acc_std": finite_std(float(r["final_acc"]) for r in rs),
                "cautious_keep_frac_mean": finite_mean(float(r["cautious_keep_frac_mean"]) for r in rs),
                "effective_decay_mean": finite_mean(float(r["effective_decay_mean"]) for r in rs),
                "effective_decay_first_mean": finite_mean(float(r["effective_decay_first"]) for r in rs),
                "effective_decay_last_mean": finite_mean(float(r["effective_decay_last"]) for r in rs),
                "decay_shrink_mean": finite_mean(float(r["decay_shrink_mean"]) for r in rs),
                "cumulative_shrink_mean": finite_mean(float(r["cumulative_shrink"]) for r in rs),
                "lr_mean": finite_mean(float(r["lr_mean"]) for r in rs),
                "lr_last_mean": finite_mean(float(r["lr_last"]) for r in rs),
                "param_l2_norm_initial_mean": finite_mean(float(r["param_l2_norm_initial"]) for r in rs),
                "param_l2_norm_final_mean": finite_mean(float(r["param_l2_norm_final"]) for r in rs),
                "param_l2_norm_cv_mean": finite_mean(float(r["param_l2_norm_cv"]) for r in rs),
                "param_l2_norm_drift_frac_mean": finite_mean(float(r["param_l2_norm_drift_frac"]) for r in rs),
                "grad_l2_norm_mean": finite_mean(float(r["grad_l2_norm_mean"]) for r in rs),
                "grad_l2_norm_max_mean": finite_mean(float(r["grad_l2_norm_max"]) for r in rs),
                "wall_time_sec_mean": finite_mean(float(r["wall_time_sec"]) for r in rs),
                "wall_time_sec_sum": sum(float(r["wall_time_sec"]) for r in rs),
                "examples_per_sec_mean": finite_mean(float(r["examples_per_sec"]) for r in rs),
                "nonfinite_count": sum(int(r["nonfinite_count"]) for r in rs),
                "state_bytes_persistent": int(first["state_bytes_persistent"]),
                "state_bytes_transient_upper": int(first["state_bytes_transient_upper"]),
                "sidecar_bytes_transient_upper": int(first["sidecar_bytes_transient_upper"]),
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
        budgets.setdefault(spec.method_family, set()).add(spec.config_key)
    return {family: len(configs) for family, configs in sorted(budgets.items())}


def select_rows(by_config: list[dict[str, object]], task: str, family: str) -> list[dict[str, object]]:
    return [r for r in by_config if str(r["task"]) == task and str(r["method_family"]) == family]


def best_early(rows: list[dict[str, object]]) -> dict[str, object]:
    return min(rows, key=lambda r: (int(r["nonfinite_count"]), float(r["early_loss_auc_mean"]), float(r["final_loss_mean"])))


def best_loss(rows: list[dict[str, object]]) -> dict[str, object]:
    return min(rows, key=lambda r: (int(r["nonfinite_count"]), float(r["final_loss_mean"])))


def best_acc(rows: list[dict[str, object]]) -> dict[str, object]:
    return max(rows, key=lambda r: (-int(r["nonfinite_count"]), float(r["final_acc_mean"])))


def gate_rows(
    by_config: list[dict[str, object]],
    budgets: dict[str, int],
) -> tuple[list[dict[str, object]], dict[str, object]]:
    rows: list[dict[str, object]] = []
    comparisons = (
        ("adamw_lr2_wd", "adamw"),
        ("cautious_adamw_lr2_wd", "cautious_adamw"),
    )
    pass_counts = {candidate: 0 for candidate, _ in comparisons}
    early_win_counts = {candidate: 0 for candidate, _ in comparisons}
    no_harm_counts = {candidate: 0 for candidate, _ in comparisons}
    active_counts = {candidate: 0 for candidate, _ in comparisons}
    metric_improvements: list[float] = []
    norm_stabilization_improvements: list[float] = []
    tasks = sorted({str(row["task"]) for row in by_config})
    for task in tasks:
        for candidate_family, baseline_family in comparisons:
            cand_rows = select_rows(by_config, task, candidate_family)
            base_rows = select_rows(by_config, task, baseline_family)
            if not cand_rows or not base_rows:
                continue
            active_cands = [r for r in cand_rows if float(r["weight_decay"]) > 0.0]
            if not active_cands:
                continue
            cand = best_early(active_cands)
            std_wd_rows = [r for r in base_rows if float(r["weight_decay"]) > 0.0]
            zero_wd_rows = [r for r in base_rows if float(r["weight_decay"]) == 0.0]
            if not std_wd_rows or not zero_wd_rows:
                continue
            std_early = best_early(std_wd_rows)
            zero_early = best_early(zero_wd_rows)
            std_loss = best_loss(std_wd_rows)
            zero_loss = best_loss(zero_wd_rows)
            std_acc = best_acc(std_wd_rows)
            zero_acc = best_acc(zero_wd_rows)
            matched_std = next((r for r in std_wd_rows if str(r["config_key"]) == str(cand["config_key"])), None)
            matched_zero = next(
                (
                    r
                    for r in zero_wd_rows
                    if str(r["schedule"]) == str(cand["schedule"]) and float(r["lr"]) == float(cand["lr"])
                ),
                None,
            )

            early_gap_std = (float(cand["early_loss_auc_mean"]) - float(std_early["early_loss_auc_mean"])) / max(
                abs(float(std_early["early_loss_auc_mean"])), EPS
            )
            early_gap_zero = (float(cand["early_loss_auc_mean"]) - float(zero_early["early_loss_auc_mean"])) / max(
                abs(float(zero_early["early_loss_auc_mean"])), EPS
            )
            loss_gap_std = (float(cand["final_loss_mean"]) - float(std_loss["final_loss_mean"])) / max(
                abs(float(std_loss["final_loss_mean"])), EPS
            )
            loss_gap_zero = (float(cand["final_loss_mean"]) - float(zero_loss["final_loss_mean"])) / max(
                abs(float(zero_loss["final_loss_mean"])), EPS
            )
            acc_gap_std_pp = (float(cand["final_acc_mean"]) - float(std_acc["final_acc_mean"])) * 100.0
            acc_gap_zero_pp = (float(cand["final_acc_mean"]) - float(zero_acc["final_acc_mean"])) * 100.0
            matched_std_early_gap = float("nan")
            matched_std_loss_gap = float("nan")
            matched_std_acc_gap_pp = float("nan")
            if matched_std is not None:
                matched_std_early_gap = (
                    float(cand["early_loss_auc_mean"]) - float(matched_std["early_loss_auc_mean"])
                ) / max(abs(float(matched_std["early_loss_auc_mean"])), EPS)
                matched_std_loss_gap = (
                    float(cand["final_loss_mean"]) - float(matched_std["final_loss_mean"])
                ) / max(abs(float(matched_std["final_loss_mean"])), EPS)
                matched_std_acc_gap_pp = (float(cand["final_acc_mean"]) - float(matched_std["final_acc_mean"])) * 100.0
            matched_zero_early_gap = float("nan")
            matched_zero_loss_gap = float("nan")
            matched_zero_acc_gap_pp = float("nan")
            if matched_zero is not None:
                matched_zero_early_gap = (
                    float(cand["early_loss_auc_mean"]) - float(matched_zero["early_loss_auc_mean"])
                ) / max(abs(float(matched_zero["early_loss_auc_mean"])), EPS)
                matched_zero_loss_gap = (
                    float(cand["final_loss_mean"]) - float(matched_zero["final_loss_mean"])
                ) / max(abs(float(matched_zero["final_loss_mean"])), EPS)
                matched_zero_acc_gap_pp = (float(cand["final_acc_mean"]) - float(matched_zero["final_acc_mean"])) * 100.0

            early_ok = early_gap_std <= -0.015 and early_gap_zero <= -0.015
            final_no_harm_std = loss_gap_std <= 0.01 and acc_gap_std_pp >= -0.5
            final_no_harm_zero = loss_gap_zero <= 0.01 and acc_gap_zero_pp >= -0.5
            final_advantage_std = loss_gap_std < 0.0 or acc_gap_std_pp > 0.0
            final_advantage_zero = loss_gap_zero < 0.0 or acc_gap_zero_pp > 0.0
            final_advantage_ok = (
                final_no_harm_std and final_no_harm_zero and final_advantage_std and final_advantage_zero
            )
            active_decay_ok = float(cand["cumulative_shrink_mean"]) < 0.999999
            nonfinite_ok = (
                int(cand["nonfinite_count"]) == 0
                and int(std_early["nonfinite_count"]) == 0
                and int(zero_early["nonfinite_count"]) == 0
            )
            budget_ok = budgets.get(candidate_family, 0) == budgets.get(baseline_family, -1)
            task_pass = bool((early_ok or final_advantage_ok) and active_decay_ok and nonfinite_ok and budget_ok)
            pass_counts[candidate_family] += int(task_pass)
            early_win_counts[candidate_family] += int(early_ok)
            no_harm_counts[candidate_family] += int(final_advantage_ok and nonfinite_ok)
            active_counts[candidate_family] += int(active_decay_ok)
            norm_stab = min(
                float(std_early["param_l2_norm_cv_mean"]) - float(cand["param_l2_norm_cv_mean"]),
                float(zero_early["param_l2_norm_cv_mean"]) - float(cand["param_l2_norm_cv_mean"]),
            )
            metric_improvement = max(-early_gap_std, -early_gap_zero, -loss_gap_std, -loss_gap_zero)
            if math.isfinite(norm_stab) and math.isfinite(metric_improvement):
                norm_stabilization_improvements.append(norm_stab)
                metric_improvements.append(metric_improvement)
            rows.append(
                {
                    "source": "C57",
                    "task": task,
                    "candidate_family": candidate_family,
                    "baseline_family": baseline_family,
                    "candidate_config_id": cand["config_id"],
                    "candidate_config_key": cand["config_key"],
                    "standard_wd_early_config_id": std_early["config_id"],
                    "zero_wd_early_config_id": zero_early["config_id"],
                    "standard_wd_loss_config_id": std_loss["config_id"],
                    "zero_wd_loss_config_id": zero_loss["config_id"],
                    "standard_wd_acc_config_id": std_acc["config_id"],
                    "zero_wd_acc_config_id": zero_acc["config_id"],
                    "matched_standard_config_id": matched_std["config_id"] if matched_std is not None else "",
                    "matched_zero_config_id": matched_zero["config_id"] if matched_zero is not None else "",
                    "candidate_early_loss_auc": cand["early_loss_auc_mean"],
                    "standard_wd_early_loss_auc": std_early["early_loss_auc_mean"],
                    "zero_wd_early_loss_auc": zero_early["early_loss_auc_mean"],
                    "matched_standard_early_loss_auc": matched_std["early_loss_auc_mean"] if matched_std is not None else "",
                    "matched_zero_early_loss_auc": matched_zero["early_loss_auc_mean"] if matched_zero is not None else "",
                    "candidate_final_loss": cand["final_loss_mean"],
                    "standard_wd_best_final_loss": std_loss["final_loss_mean"],
                    "zero_wd_best_final_loss": zero_loss["final_loss_mean"],
                    "matched_standard_final_loss": matched_std["final_loss_mean"] if matched_std is not None else "",
                    "matched_zero_final_loss": matched_zero["final_loss_mean"] if matched_zero is not None else "",
                    "candidate_final_acc": cand["final_acc_mean"],
                    "standard_wd_best_final_acc": std_acc["final_acc_mean"],
                    "zero_wd_best_final_acc": zero_acc["final_acc_mean"],
                    "matched_standard_final_acc": matched_std["final_acc_mean"] if matched_std is not None else "",
                    "matched_zero_final_acc": matched_zero["final_acc_mean"] if matched_zero is not None else "",
                    "early_auc_gap_vs_standard_frac": early_gap_std,
                    "early_auc_gap_vs_zero_frac": early_gap_zero,
                    "loss_gap_vs_standard_frac": loss_gap_std,
                    "loss_gap_vs_zero_frac": loss_gap_zero,
                    "acc_gap_vs_standard_pp": acc_gap_std_pp,
                    "acc_gap_vs_zero_pp": acc_gap_zero_pp,
                    "matched_standard_early_auc_gap_frac": matched_std_early_gap,
                    "matched_standard_loss_gap_frac": matched_std_loss_gap,
                    "matched_standard_acc_gap_pp": matched_std_acc_gap_pp,
                    "matched_zero_early_auc_gap_frac": matched_zero_early_gap,
                    "matched_zero_loss_gap_frac": matched_zero_loss_gap,
                    "matched_zero_acc_gap_pp": matched_zero_acc_gap_pp,
                    "early_ok": early_ok,
                    "final_no_harm_std": final_no_harm_std,
                    "final_no_harm_zero": final_no_harm_zero,
                    "final_advantage_std": final_advantage_std,
                    "final_advantage_zero": final_advantage_zero,
                    "final_advantage_ok": final_advantage_ok,
                    "active_decay_ok": active_decay_ok,
                    "nonfinite_ok": nonfinite_ok,
                    "budget_ok": budget_ok,
                    "candidate_tuning_configs": budgets.get(candidate_family, 0),
                    "baseline_tuning_configs": budgets.get(baseline_family, 0),
                    "candidate_state_bytes_persistent": cand["state_bytes_persistent"],
                    "baseline_state_bytes_persistent": std_early["state_bytes_persistent"],
                    "candidate_state_bytes_transient_upper": cand["state_bytes_transient_upper"],
                    "candidate_cautious_keep_frac_mean": cand["cautious_keep_frac_mean"],
                    "candidate_effective_decay_mean": cand["effective_decay_mean"],
                    "candidate_effective_decay_first_mean": cand["effective_decay_first_mean"],
                    "candidate_effective_decay_last_mean": cand["effective_decay_last_mean"],
                    "candidate_cumulative_shrink_mean": cand["cumulative_shrink_mean"],
                    "standard_cumulative_shrink_mean": std_early["cumulative_shrink_mean"],
                    "zero_cumulative_shrink_mean": zero_early["cumulative_shrink_mean"],
                    "candidate_param_l2_norm_cv_mean": cand["param_l2_norm_cv_mean"],
                    "standard_param_l2_norm_cv_mean": std_early["param_l2_norm_cv_mean"],
                    "zero_param_l2_norm_cv_mean": zero_early["param_l2_norm_cv_mean"],
                    "norm_stabilization_improvement": norm_stab,
                    "metric_improvement_proxy": metric_improvement,
                    "nonfinite_count": int(cand["nonfinite_count"]) + int(std_early["nonfinite_count"]) + int(zero_early["nonfinite_count"]),
                    "task_pass": task_pass,
                }
            )
    required_cells = max(len(rows), 1)
    threshold = math.ceil(2 * required_cells / 3)
    corr = pearson_corr(norm_stabilization_improvements, metric_improvements)
    norm_corr_ok = math.isfinite(corr) and corr > 0.0
    promoted = [
        family
        for family, count in pass_counts.items()
        if count >= math.ceil(2 * max(sum(1 for r in rows if r["candidate_family"] == family), 1) / 3)
    ]
    decision = "continue_followup_lr2_wd" if sum(pass_counts.values()) >= threshold and promoted and norm_corr_ok else "stop_archive_or_narrow_revision"
    gate = {
        "decision": decision,
        "promoted_families": promoted,
        "pass_counts": pass_counts,
        "early_win_counts": early_win_counts,
        "no_harm_counts": no_harm_counts,
        "active_decay_counts": active_counts,
        "norm_stabilization_metric_corr": corr,
        "norm_corr_ok": norm_corr_ok,
        "required_cells": required_cells,
        "pass_threshold": threshold,
        "tasks": tasks,
        "budgets": budgets,
        "rule": "Continue only if active LR2 WD gives >=1.5% early-AUC improvement or a final loss/accuracy advantage with no-harm tolerances over both standard WD and wd=0 on >=2/3 cells, does not collapse to wd=0, has zero nonfinite, matched tuning budget, and positive norm-stabilization/metric-improvement correlation.",
    }
    return rows, gate


def seed_pairs(seed_rows: list[dict[str, object]], gates: list[dict[str, object]]) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for gate in gates:
        task = str(gate["task"])
        candidate_family = str(gate["candidate_family"])
        baseline_family = str(gate["baseline_family"])
        c_cfg = str(gate["candidate_config_id"])
        for label, b_cfg in (
            ("standard_wd", str(gate["standard_wd_early_config_id"])),
            ("zero_wd", str(gate["zero_wd_early_config_id"])),
        ):
            c_rows = {int(r["seed"]): r for r in seed_rows if str(r["task"]) == task and str(r["config_id"]) == c_cfg}
            b_rows = {int(r["seed"]): r for r in seed_rows if str(r["task"]) == task and str(r["config_id"]) == b_cfg}
            loss_signs: list[str] = []
            acc_signs: list[str] = []
            auc_signs: list[str] = []
            for seed in sorted(set(c_rows) & set(b_rows)):
                c = c_rows[seed]
                b = b_rows[seed]
                loss_delta = float(c["final_loss"]) - float(b["final_loss"])
                acc_delta = float(c["final_acc"]) - float(b["final_acc"])
                auc_delta = float(c["early_loss_auc"]) - float(b["early_loss_auc"])
                loss_signs.append("-" if loss_delta < 0 else "+" if loss_delta > 0 else "0")
                acc_signs.append("+" if acc_delta > 0 else "-" if acc_delta < 0 else "0")
                auc_signs.append("-" if auc_delta < 0 else "+" if auc_delta > 0 else "0")
                out.append(
                    {
                        "source": "C57",
                        "task": task,
                        "seed": seed,
                        "candidate_family": candidate_family,
                        "baseline_family": f"{baseline_family}_{label}",
                        "candidate_config_id": c_cfg,
                        "baseline_config_id": b_cfg,
                        "candidate_final_loss_minus_baseline": loss_delta,
                        "candidate_final_acc_delta_pp": acc_delta * 100.0,
                        "candidate_early_auc_minus_baseline_frac": auc_delta / max(abs(float(b["early_loss_auc"])), EPS),
                    }
                )
            out.append(
                {
                    "source": "C57",
                    "task": task,
                    "seed": "signs",
                    "candidate_family": candidate_family,
                    "baseline_family": f"{baseline_family}_{label}",
                    "candidate_config_id": c_cfg,
                    "baseline_config_id": b_cfg,
                    "candidate_final_loss_minus_baseline": "".join(loss_signs),
                    "candidate_final_acc_delta_pp": "".join(acc_signs),
                    "candidate_early_auc_minus_baseline_frac": "".join(auc_signs),
                }
            )
    return out


def best_rows_for_report(by_config: list[dict[str, object]], gates: list[dict[str, object]]) -> list[dict[str, object]]:
    selected_ids = set()
    for gate in gates:
        for key in (
            "candidate_config_id",
            "standard_wd_early_config_id",
            "zero_wd_early_config_id",
            "standard_wd_loss_config_id",
            "zero_wd_loss_config_id",
            "standard_wd_acc_config_id",
            "zero_wd_acc_config_id",
            "matched_standard_config_id",
            "matched_zero_config_id",
        ):
            if gate.get(key):
                selected_ids.add((str(gate["task"]), str(gate[key])))
    return [r for r in by_config if (str(r["task"]), str(r["config_id"])) in selected_ids]


def pct(value: object) -> str:
    return f"{float(value):.2%}"


def yesno(value: object) -> str:
    return "yes" if bool(value) else "no"


NORMALIZED_FIELDS = [
    "source",
    "task",
    "seed",
    "optimizer",
    "method_identity",
    "is_proxy",
    "proxy_target",
    "lr",
    "weight_decay",
    "schedule",
    "config_id",
    "final_loss",
    "final_acc",
    "early_loss_auc",
    "ref_optimizer",
    "ref_final_loss",
    "ref_final_acc",
    "ref_early_loss_auc",
    "state_bytes_persistent",
    "state_bytes_transient_upper",
    "state_saving_vs_ref",
    "loss_gap_vs_ref",
    "acc_gap_vs_ref_pp",
    "early_auc_gap_vs_ref_frac",
    "loss_ok",
    "acc_ok",
    "early_ok",
    "state_ok",
    "not_dominated",
    "dominated_by",
    "gate_pass",
]


NORMALIZED_SEED_FIELDS = [
    "source",
    "task",
    "seed",
    "optimizer",
    "ref_optimizer",
    "candidate_config_id",
    "baseline_config_id",
    "final_loss_delta",
    "final_acc_delta_pp",
    "early_auc_delta_frac",
]


def normalized_rows(gates: list[dict[str, object]], by_config: list[dict[str, object]]) -> list[dict[str, object]]:
    by_key = {(str(r["task"]), str(r["config_id"])): r for r in by_config}
    rows: list[dict[str, object]] = []
    seen_refs: set[tuple[str, str, str]] = set()
    for gate in gates:
        task = str(gate["task"])
        cand_cfg = str(gate["candidate_config_id"])
        cand = by_key[(task, cand_cfg)]
        for ref_label, ref_cfg, loss_gap, acc_gap_pp, auc_gap in (
            (
                "standard_wd",
                str(gate["standard_wd_early_config_id"]),
                gate["loss_gap_vs_standard_frac"],
                gate["acc_gap_vs_standard_pp"],
                gate["early_auc_gap_vs_standard_frac"],
            ),
            (
                "zero_wd",
                str(gate["zero_wd_early_config_id"]),
                gate["loss_gap_vs_zero_frac"],
                gate["acc_gap_vs_zero_pp"],
                gate["early_auc_gap_vs_zero_frac"],
            ),
        ):
            ref = by_key[(task, ref_cfg)]
            ref_optimizer = f"{gate['baseline_family']}_{ref_label}"
            ref_key = (task, ref_optimizer, ref_cfg)
            if ref_key not in seen_refs:
                seen_refs.add(ref_key)
                rows.append(
                    {
                        "source": "C57",
                        "task": task,
                        "seed": "",
                        "optimizer": ref_optimizer,
                        "method_identity": ref_optimizer,
                        "is_proxy": "false",
                        "proxy_target": "",
                        "lr": ref["lr"],
                        "weight_decay": ref["weight_decay"],
                        "schedule": ref["schedule"],
                        "config_id": ref_cfg,
                        "final_loss": ref["final_loss_mean"],
                        "final_acc": ref["final_acc_mean"],
                        "early_loss_auc": ref["early_loss_auc_mean"],
                        "ref_optimizer": ref_optimizer,
                        "ref_final_loss": ref["final_loss_mean"],
                        "ref_final_acc": ref["final_acc_mean"],
                        "ref_early_loss_auc": ref["early_loss_auc_mean"],
                        "state_bytes_persistent": ref["state_bytes_persistent"],
                        "state_bytes_transient_upper": ref["state_bytes_transient_upper"],
                        "state_saving_vs_ref": "0.0",
                        "loss_gap_vs_ref": "0.0",
                        "acc_gap_vs_ref_pp": "0.0",
                        "early_auc_gap_vs_ref_frac": "0.0",
                        "loss_ok": "true",
                        "acc_ok": "true",
                        "early_ok": "true",
                        "state_ok": "true",
                        "not_dominated": "true",
                        "dominated_by": "",
                        "gate_pass": "true",
                    }
                )
            state_saving = 1.0 - float(cand["state_bytes_persistent"]) / max(float(ref["state_bytes_persistent"]), 1.0)
            rows.append(
                {
                    "source": "C57",
                    "task": task,
                    "seed": "",
                    "optimizer": gate["candidate_family"],
                    "method_identity": gate["candidate_family"],
                    "is_proxy": "false",
                    "proxy_target": "",
                    "lr": cand["lr"],
                    "weight_decay": cand["weight_decay"],
                    "schedule": cand["schedule"],
                    "config_id": cand_cfg,
                    "final_loss": cand["final_loss_mean"],
                    "final_acc": cand["final_acc_mean"],
                    "early_loss_auc": cand["early_loss_auc_mean"],
                    "ref_optimizer": ref_optimizer,
                    "ref_final_loss": ref["final_loss_mean"],
                    "ref_final_acc": ref["final_acc_mean"],
                    "ref_early_loss_auc": ref["early_loss_auc_mean"],
                    "state_bytes_persistent": cand["state_bytes_persistent"],
                    "state_bytes_transient_upper": cand["state_bytes_transient_upper"],
                    "state_saving_vs_ref": state_saving,
                    "loss_gap_vs_ref": loss_gap,
                    "acc_gap_vs_ref_pp": float(acc_gap_pp) / 100.0,
                    "early_auc_gap_vs_ref_frac": auc_gap,
                    "loss_ok": str(float(loss_gap) <= 0.01).lower(),
                    "acc_ok": str(float(acc_gap_pp) >= -0.5).lower(),
                    "early_ok": str(float(auc_gap) <= -0.015).lower(),
                    "state_ok": str(state_saving >= 0.0).lower(),
                    "not_dominated": "",
                    "dominated_by": "",
                    "gate_pass": str(bool(gate["task_pass"])).lower(),
                }
            )
    return rows


def normalized_seed_rows(pairs: list[dict[str, object]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for r in pairs:
        rows.append(
            {
                "source": "C57",
                "task": r["task"],
                "seed": r["seed"],
                "optimizer": r["candidate_family"],
                "ref_optimizer": r["baseline_family"],
                "candidate_config_id": r["candidate_config_id"],
                "baseline_config_id": r["baseline_config_id"],
                "final_loss_delta": r["candidate_final_loss_minus_baseline"],
                "final_acc_delta_pp": r["candidate_final_acc_delta_pp"],
                "early_auc_delta_frac": r["candidate_early_auc_minus_baseline_frac"],
            }
        )
    return rows


def write_report(
    path: Path,
    cfg: Config,
    command: str,
    by_config: list[dict[str, object]],
    gates: list[dict[str, object]],
    gate: dict[str, object],
    pairs: list[dict[str, object]],
    artifacts: dict[str, str],
    total_wall: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    lines.append("# C57 LR-Squared Weight Decay Sidecar")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append(f"Decision: **{gate['decision']}**.")
    lines.append(
        "This is a norm/schedule sidecar probe, not a sign-selective CWD revival. It changes only the decoupled weight-decay shrink schedule and adds no optimizer state."
    )
    lines.append(
        "LR-squared WD uses `p *= (1 - wd_lr2 * lr_t^2)` with `wd_lr2 = weight_decay / base_lr`, so constant-LR cumulative shrink matches standard AdamW at the same LR while cosine schedules apply weaker late shrink."
    )
    lines.append(
        f"Gate rule: {gate['rule']} Norm-stabilization/metric-improvement correlation was `{float(gate['norm_stabilization_metric_corr']):.4f}`."
    )
    lines.append("")
    lines.append("## Source and Proxy Boundary")
    lines.append("")
    lines.append(
        "- Source/proxy warning: this is a small cached-task proxy for AdamW/C-AdamW schedule sensitivity, not a paper reproduction, not a large-model optimizer claim, and not a CWD or sign-selective decay claim."
    )
    lines.append(
        "- Exact C-AdamW follows the C37/C40/C43 convention: same persistent AdamW `m/v`, adaptive update masked by `(update * grad) > 0`, rescaled by kept fraction, then subtracted from parameters. Decoupled WD is applied before the adaptive update."
    )
    lines.append("")
    lines.append("## Method")
    lines.append("")
    lines.append("- Manager: M2 Boole; cycle: C57 lr2 weight decay sidecar.")
    lines.append(f"- Run ID: `{cfg.run_id}`")
    lines.append(f"- Command: `{command}`")
    lines.append(f"- Device: `{cfg.device}`; torch threads: `{cfg.torch_threads}`")
    lines.append(f"- Runtime: {total_wall:.2f} sec")
    lines.append(f"- Tasks: {', '.join(cfg.tasks)}; seeds: {', '.join(map(str, cfg.seeds))}")
    lines.append(
        f"- Budget: {cfg.example_budget} train examples/config, batch {cfg.batch_size}, eval every {cfg.eval_every_examples} examples."
    )
    lines.append(f"- LR grid: {list(cfg.lrs)}; WD grid: {list(cfg.weight_decays)}; schedules: {list(cfg.schedules)}.")
    lines.append(
        "- Controls: AdamW standard decoupled WD, AdamW `wd=0`, AdamW LR-squared WD, exact C-AdamW standard WD, and optional C-AdamW LR-squared WD."
    )
    lines.append(
        "- Standard WD per-step shrink is `1 - lr_t * weight_decay`; LR2 per-step shrink is `1 - (weight_decay / base_lr) * lr_t^2`."
    )
    lines.append("- `wd=0` rows are retained only as controls; LR2 gate candidates must use active nonzero decay.")
    lines.append("- Persistent and transient sidecar bytes are unchanged versus AdamW/C-AdamW in this implementation.")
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
    lines.append("| task | comparison | candidate config | std config | zero config | early vs std | early vs zero | loss vs std | loss vs zero | acc std pp | acc zero pp | shrink | norm stab | pass |")
    lines.append("|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in sorted(gates, key=lambda row: (str(row["task"]), str(row["candidate_family"]))):
        lines.append(
            "| {task} | {cand} vs {base} | {ccfg} | {stdcfg} | {zerocfg} | {egap_std} | {egap_zero} | {lgap_std} | {lgap_zero} | {acc_std:.3f} | {acc_zero:.3f} | {shrink:.6f} | {norm:.6f} | {passed} |".format(
                task=r["task"],
                cand=r["candidate_family"],
                base=r["baseline_family"],
                ccfg=r["candidate_config_id"],
                stdcfg=r["standard_wd_early_config_id"],
                zerocfg=r["zero_wd_early_config_id"],
                egap_std=pct(r["early_auc_gap_vs_standard_frac"]),
                egap_zero=pct(r["early_auc_gap_vs_zero_frac"]),
                lgap_std=pct(r["loss_gap_vs_standard_frac"]),
                lgap_zero=pct(r["loss_gap_vs_zero_frac"]),
                acc_std=float(r["acc_gap_vs_standard_pp"]),
                acc_zero=float(r["acc_gap_vs_zero_pp"]),
                shrink=float(r["candidate_cumulative_shrink_mean"]),
                norm=float(r["norm_stabilization_improvement"]),
                passed=yesno(r["task_pass"]),
            )
        )
    lines.append("")
    lines.append("## Selected Metrics")
    lines.append("")
    lines.append("| task | family | config | early AUC | final loss | final acc | eff decay | cum shrink | param norm cv | grad norm | persistent | transient | nonfinite |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in sorted(best_rows_for_report(by_config, gates), key=lambda r: (str(r["task"]), str(r["method_family"]), str(r["config_id"]))):
        lines.append(
            "| {task} | {family} | {cfgid} | {auc:.6f} | {loss:.6f} | {acc:.4f} | {decay:.8f} | {shrink:.6f} | {normcv:.6f} | {grad:.6f} | {state} | {transient} | {nf} |".format(
                task=row["task"],
                family=row["method_family"],
                cfgid=row["config_id"],
                auc=float(row["early_loss_auc_mean"]),
                loss=float(row["final_loss_mean"]),
                acc=float(row["final_acc_mean"]),
                decay=float(row["effective_decay_mean"]),
                shrink=float(row["cumulative_shrink_mean"]),
                normcv=float(row["param_l2_norm_cv_mean"]),
                grad=float(row["grad_l2_norm_mean"]),
                state=row["state_bytes_persistent"],
                transient=row["state_bytes_transient_upper"],
                nf=row["nonfinite_count"],
            )
        )
    lines.append("")
    lines.append("## Seed Signs")
    lines.append("")
    lines.append(
        "Signs are candidate minus baseline. Lower final loss and early AUC use `-` as better for LR2 WD; higher accuracy uses `+` as better for LR2 WD."
    )
    lines.append("")
    lines.append("| task | comparison | loss signs | acc signs | early AUC signs |")
    lines.append("|---|---|---:|---:|---:|")
    for r in pairs:
        if r["seed"] == "signs":
            lines.append(
                f"| {r['task']} | {r['candidate_family']} vs {r['baseline_family']} | {r['candidate_final_loss_minus_baseline']} | {r['candidate_final_acc_delta_pp']} | {r['candidate_early_auc_minus_baseline_frac']} |"
            )
    lines.append("")
    lines.append("## Decay and Norm Summary")
    lines.append("")
    lines.append(
        f"- Cumulative shrink and effective decay are logged per row in `aggregate.csv`; selected rows above show that LR2 active candidates did not silently collapse to exact `wd=0` unless their cumulative shrink is 1.0."
    )
    lines.append(
        f"- Norm stabilization correlation with the metric-improvement proxy: `{float(gate['norm_stabilization_metric_corr']):.6f}`; positive correlation required for continue."
    )
    lines.append("")
    lines.append("## Artifacts")
    lines.append("")
    for name, artifact_path in artifacts.items():
        lines.append(f"- `{name}`: `{artifact_path}`")
    lines.append("")
    lines.append("## Limitations")
    lines.append("")
    lines.append("- This is a cached tiny-MLP/CNN-sized proxy, not evidence for large transformers, long schedules, distributed training, or fused optimizer behavior.")
    lines.append("- The budget covers constant and cosine schedules but not warmup, plateau, longer horizons, larger architectures, or broader WD calibration rules.")
    lines.append("- The final no-harm thresholds are gate tolerances, not a statistical equivalence proof.")
    lines.append("- Norm stabilization is summarized by parameter-norm CV/drift and gradient-norm summaries, not full trajectory modeling.")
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
            "lrs": cfg.lrs,
            "weight_decays": cfg.weight_decays,
            "schedules": cfg.schedules,
        },
        message="C57 LR-squared weight decay sidecar starting",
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
    by_config, _best = aggregate(all_rows)
    budgets = tuning_budgets(specs)
    gates, gate = gate_rows(by_config, budgets)
    pairs = seed_pairs(all_rows, gates)
    total_wall = time.perf_counter() - started

    artifacts = {
        "seed_results": str(cfg.output_dir / "seed_results.csv"),
        "eval_curves": str(cfg.output_dir / "eval_curves.csv"),
        "aggregate": str(cfg.output_dir / "aggregate.csv"),
        "gate": str(cfg.output_dir / "gate.csv"),
        "cell_table": str(cfg.output_dir / "cell_table.csv"),
        "seed_pairs": str(cfg.output_dir / "seed_pairs.csv"),
        "seed_signs": str(cfg.output_dir / "seed_signs.csv"),
        "normalized_methodology": str(cfg.output_dir / "normalized_methodology.csv"),
        "normalized_seed_pairs": str(cfg.output_dir / "normalized_seed_pairs.csv"),
        "methodology_gate": str(cfg.output_dir / "methodology_gate"),
        "summary": str(cfg.output_dir / "summary.json"),
        "events": str(cfg.output_dir / "events.jsonl"),
        "report": str(cfg.report_path),
    }
    write_csv(Path(artifacts["seed_results"]), all_rows)
    write_csv(Path(artifacts["eval_curves"]), all_curves)
    write_csv(Path(artifacts["aggregate"]), by_config)
    write_csv(Path(artifacts["gate"]), gates)
    write_csv(Path(artifacts["cell_table"]), gates)
    write_csv(Path(artifacts["seed_pairs"]), pairs)
    write_csv(Path(artifacts["seed_signs"]), [p for p in pairs if p["seed"] == "signs"])
    write_csv(Path(artifacts["normalized_methodology"]), normalized_rows(gates, by_config))
    write_csv(Path(artifacts["normalized_seed_pairs"]), normalized_seed_rows(pairs))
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
        "implementation_notes": {
            "adamw_update_direction": "update tensor subtracted from parameters",
            "cautious_mask": "update * grad > 0 with total/kept scaling",
            "standard_wd": "p *= 1 - lr_t * weight_decay before adaptive update",
            "lr2_wd": "p *= 1 - (weight_decay / base_lr) * lr_t**2 before adaptive update",
            "persistent_extra_state_bytes_for_lr2_wd": 0,
        },
    }
    Path(artifacts["summary"]).write_text(json.dumps(json_safe(summary), indent=2, sort_keys=True), encoding="utf-8")
    write_report(cfg.report_path, cfg, command, by_config, gates, gate, pairs, artifacts, total_wall)
    logger.write("run_end", "done", 0, "completed", metrics={"total_wall_sec": total_wall}, artifacts=artifacts)
    return summary


def default_run_id(smoke: bool) -> str:
    suffix = "smoke" if smoke else "pilot"
    return f"C57_lr2_weight_decay_sidecar_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{suffix}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", default="sklearn_digits,mnist,fashion_mnist")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--example-budget", type=int, default=4096)
    parser.add_argument("--eval-every-examples", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--digits-train-size", type=int, default=1200)
    parser.add_argument("--digits-eval-size", type=int, default=360)
    parser.add_argument("--image-train-size", type=int, default=2048)
    parser.add_argument("--image-eval-size", type=int, default=1024)
    parser.add_argument("--lrs", default="0.003,0.006")
    parser.add_argument("--weight-decays", default="0,0.01")
    parser.add_argument("--schedules", default="constant,cosine")
    parser.add_argument("--enable-cautious-lr2", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--report-path", type=Path, default=Path("/workspace/reports/C57_lr2_weight_decay_sidecar.md"))
    parser.add_argument("--run-id", default="")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)

    if args.smoke:
        args.tasks = "sklearn_digits"
        args.seeds = "0"
        args.example_budget = min(args.example_budget, 512)
        args.eval_every_examples = min(args.eval_every_examples, 128)
        args.lrs = "0.003"
        args.weight_decays = "0,0.01"
        args.schedules = "constant"

    run_id = args.run_id or default_run_id(args.smoke)
    output_dir = args.output_dir or Path("/workspace/research/cycle-lr2-weight-decay-sidecar/artifacts") / run_id
    cfg = Config(
        tasks=parse_csv_strings(args.tasks, TASKS, "tasks"),
        seeds=parse_csv_ints(args.seeds),
        example_budget=args.example_budget,
        eval_every_examples=args.eval_every_examples,
        batch_size=args.batch_size,
        digits_train_size=args.digits_train_size,
        digits_eval_size=args.digits_eval_size,
        image_train_size=args.image_train_size,
        image_eval_size=args.image_eval_size,
        lrs=parse_csv_floats(args.lrs),
        weight_decays=parse_csv_floats(args.weight_decays),
        schedules=parse_csv_strings(args.schedules, ("constant", "cosine"), "schedules"),
        enable_cautious_lr2=bool(args.enable_cautious_lr2),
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
