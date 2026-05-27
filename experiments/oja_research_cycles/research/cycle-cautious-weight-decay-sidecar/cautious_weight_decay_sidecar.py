#!/usr/bin/env python3
"""C41 cautious weight decay sidecar.

Bounded cached-task gate for whether Cautious Weight Decay (CWD) improves
AdamW or C-AdamW under matched small-task LR/WD/schedule budgets, or whether
any apparent win is explained by ordinary tuning choice.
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
SOURCE_ARXIV = "https://arxiv.org/abs/2510.12402"
SOURCE_OPENREVIEW = "https://openreview.net/forum?id=Gwe6gbGng5"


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
    random_mask: bool = False

    @property
    def cautious(self) -> bool:
        return self.optimizer in {"cautious_adamw", "cautious_adamw_cwd"}

    @property
    def cwd(self) -> bool:
        return self.optimizer in {"adamw_cwd", "cautious_adamw_cwd", "adamw_cwd_random_mask"}

    @property
    def base_family(self) -> str:
        if self.optimizer in {"adamw", "adamw_cwd", "adamw_cwd_random_mask"}:
            return "adamw"
        return "cautious_adamw"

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
    guard_lrs: tuple[float, ...]
    guard_weight_decays: tuple[float, ...]
    guard_schedules: tuple[str, ...]
    enable_random_guard: bool
    device: str
    torch_threads: int
    output_dir: Path
    report_path: Path
    run_id: str
    smoke: bool


class ProbeAdamW:
    """Local AdamW/C-AdamW with optional CWD sidecar and cosine schedule."""

    def __init__(self, params: Iterable[nn.Parameter], spec: OptimizerSpec, total_steps: int, seed: int) -> None:
        self.params = [p for p in params if p.requires_grad]
        self.spec = spec
        self.total_steps = max(int(total_steps), 1)
        self.step_idx = 0
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.random_generators: list[torch.Generator | None] = []
        for i, p in enumerate(self.params):
            if p.device.type == "cpu":
                gen = torch.Generator(device="cpu").manual_seed(seed * 1_000_003 + i * 97 + 41)
            else:
                gen = None
            self.random_generators.append(gen)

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
    def cwd_mask(self, p: torch.Tensor, update: torch.Tensor, param_index: int) -> torch.Tensor:
        if self.spec.random_mask:
            # Guard only: random mask with the same per-tensor active fraction as CWD.
            cwd_mask = p.mul(update).gt(0)
            keep_prob = float(cwd_mask.float().mean().item()) if cwd_mask.numel() else 0.0
            if p.device.type == "cpu":
                rand = torch.rand(p.shape, generator=self.random_generators[param_index], device=p.device, dtype=p.dtype)
            else:
                rand = torch.rand_like(p)
            return rand.lt(keep_prob)
        return p.mul(update).gt(0)

    @torch.no_grad()
    def step(self) -> dict[str, float]:
        self.step_idx += 1
        lr = self.lr_now()
        b1 = self.spec.beta1
        b2 = self.spec.beta2
        b1_corr = max(1.0 - b1**self.step_idx, EPS)
        b2_corr = max(1.0 - b2**self.step_idx, EPS)
        cautious_kept: list[float] = []
        cwd_kept: list[float] = []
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
                if self.spec.cwd:
                    mask = self.cwd_mask(p, update, i)
                    cwd_kept.append(float(mask.float().mean().item()) if mask.numel() else 0.0)
                    p.add_(p.mul(mask), alpha=-lr * self.spec.weight_decay)
                else:
                    p.mul_(1.0 - lr * self.spec.weight_decay)
            elif self.spec.cwd:
                mask = self.cwd_mask(p, update, i)
                cwd_kept.append(float(mask.float().mean().item()) if mask.numel() else 0.0)

            p.add_(update, alpha=-lr)
        return {
            "cautious_keep_frac": finite_mean(cautious_kept) if cautious_kept else float("nan"),
            "cwd_keep_frac": finite_mean(cwd_kept) if cwd_kept else float("nan"),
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


def make_specs(cfg: Config) -> list[OptimizerSpec]:
    specs: list[OptimizerSpec] = []
    methods = (
        ("adamw", "adamw", False),
        ("adamw_cwd", "adamw_cwd", False),
        ("cautious_adamw", "cautious_adamw", False),
        ("cautious_adamw_cwd", "cautious_adamw_cwd", False),
    )
    for schedule in cfg.schedules:
        for wd in cfg.weight_decays:
            for lr in cfg.lrs:
                for opt, family, random_mask in methods:
                    specs.append(OptimizerSpec(opt, family, lr, wd, schedule=schedule, random_mask=random_mask))
    if cfg.enable_random_guard:
        for schedule in cfg.guard_schedules:
            for wd in cfg.guard_weight_decays:
                for lr in cfg.guard_lrs:
                    specs.append(
                        OptimizerSpec(
                            "adamw_cwd_random_mask",
                            "adamw_cwd_random_mask",
                            lr,
                            wd,
                            schedule=schedule,
                            random_mask=True,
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
    cwd_keep_points: list[float] = []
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
                    "config_key": spec.config_key,
                    "examples_seen": examples_seen,
                    "step": step,
                    "eval_loss": eval_loss,
                    "eval_acc": eval_acc,
                    "cautious_keep_frac_mean": finite_mean(cautious_keep_points),
                    "cwd_keep_frac_mean": finite_mean(cwd_keep_points),
                    "lr_mean": finite_mean(lr_points),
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
            info = optimizer.step()
            cautious_keep_points.append(float(info["cautious_keep_frac"]))
            cwd_keep_points.append(float(info["cwd_keep_frac"]))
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
                "config_key": spec.config_key,
                "examples_seen": examples_seen,
                "step": step,
                "eval_loss": final_loss,
                "eval_acc": final_acc,
                "cautious_keep_frac_mean": finite_mean(cautious_keep_points),
                "cwd_keep_frac_mean": finite_mean(cwd_keep_points),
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
    mask_bytes = param_count(model)
    summary = {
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
        "example_budget": cfg.example_budget,
        "examples_seen": examples_seen,
        "steps_completed": step,
        "early_loss_auc": auc_over_examples(eval_points, cfg.example_budget),
        "loss_auc_per_example": auc_over_examples(eval_points, cfg.example_budget),
        "final_loss": final_loss,
        "final_acc": final_acc,
        "cautious_keep_frac_mean": finite_mean(cautious_keep_points),
        "cwd_keep_frac_mean": finite_mean(cwd_keep_points),
        "lr_mean": finite_mean(lr_points),
        "lr_last": lr_points[-1] if lr_points else float("nan"),
        "wall_time_sec": wall,
        "examples_per_sec": examples_seen / max(wall, EPS),
        "nonfinite_count": nonfinite_count,
        "state_bytes_persistent": persistent_state_bytes,
        "state_bytes_transient_upper": persistent_state_bytes + grad_bytes + mask_bytes,
        "param_bytes": model_param_bytes,
        "grad_bytes": grad_bytes,
        "mask_bytes_transient_upper": mask_bytes,
        "total_train_bytes_upper": persistent_state_bytes + model_param_bytes + grad_bytes + mask_bytes,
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
            "cautious_keep_frac_mean": summary["cautious_keep_frac_mean"],
            "cwd_keep_frac_mean": summary["cwd_keep_frac_mean"],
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
                "source": "C41",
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
                "n": len(rs),
                "early_loss_auc_mean": finite_mean(float(r["early_loss_auc"]) for r in rs),
                "early_loss_auc_std": finite_std(float(r["early_loss_auc"]) for r in rs),
                "final_loss_mean": finite_mean(float(r["final_loss"]) for r in rs),
                "final_loss_std": finite_std(float(r["final_loss"]) for r in rs),
                "final_acc_mean": finite_mean(float(r["final_acc"]) for r in rs),
                "final_acc_std": finite_std(float(r["final_acc"]) for r in rs),
                "cautious_keep_frac_mean": finite_mean(float(r["cautious_keep_frac_mean"]) for r in rs),
                "cwd_keep_frac_mean": finite_mean(float(r["cwd_keep_frac_mean"]) for r in rs),
                "lr_mean": finite_mean(float(r["lr_mean"]) for r in rs),
                "lr_last_mean": finite_mean(float(r["lr_last"]) for r in rs),
                "wall_time_sec_mean": finite_mean(float(r["wall_time_sec"]) for r in rs),
                "wall_time_sec_sum": sum(float(r["wall_time_sec"]) for r in rs),
                "examples_per_sec_mean": finite_mean(float(r["examples_per_sec"]) for r in rs),
                "nonfinite_count": sum(int(r["nonfinite_count"]) for r in rs),
                "state_bytes_persistent": int(first["state_bytes_persistent"]),
                "state_bytes_transient_upper": int(first["state_bytes_transient_upper"]),
                "mask_bytes_transient_upper": int(first["mask_bytes_transient_upper"]),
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
        ("adamw_cwd", "adamw"),
        ("cautious_adamw_cwd", "cautious_adamw"),
    )
    pass_counts = {candidate: 0 for candidate, _ in comparisons}
    early_win_counts = {candidate: 0 for candidate, _ in comparisons}
    no_harm_counts = {candidate: 0 for candidate, _ in comparisons}
    tasks = sorted({str(row["task"]) for row in by_config})
    for task in tasks:
        for candidate_family, baseline_family in comparisons:
            cand_rows = select_rows(by_config, task, candidate_family)
            base_rows = select_rows(by_config, task, baseline_family)
            if not cand_rows or not base_rows:
                continue
            cand = best_early(cand_rows)
            base_early = best_early(base_rows)
            base_loss = best_loss(base_rows)
            base_acc = best_acc(base_rows)
            matched = next((r for r in base_rows if str(r["config_key"]) == str(cand["config_key"])), None)
            early_gap_frac = (float(cand["early_loss_auc_mean"]) - float(base_early["early_loss_auc_mean"])) / max(
                abs(float(base_early["early_loss_auc_mean"])), EPS
            )
            loss_gap_frac = (float(cand["final_loss_mean"]) - float(base_loss["final_loss_mean"])) / max(
                abs(float(base_loss["final_loss_mean"])), EPS
            )
            acc_gap_pp = (float(cand["final_acc_mean"]) - float(base_acc["final_acc_mean"])) * 100.0
            matched_early_gap_frac = float("nan")
            matched_loss_gap_frac = float("nan")
            matched_acc_gap_pp = float("nan")
            if matched is not None:
                matched_early_gap_frac = (
                    float(cand["early_loss_auc_mean"]) - float(matched["early_loss_auc_mean"])
                ) / max(abs(float(matched["early_loss_auc_mean"])), EPS)
                matched_loss_gap_frac = (float(cand["final_loss_mean"]) - float(matched["final_loss_mean"])) / max(
                    abs(float(matched["final_loss_mean"])), EPS
                )
                matched_acc_gap_pp = (float(cand["final_acc_mean"]) - float(matched["final_acc_mean"])) * 100.0
            early_ok = early_gap_frac <= -0.03
            loss_ok = loss_gap_frac <= 0.01
            acc_ok = acc_gap_pp >= -0.5
            nonfinite_ok = int(cand["nonfinite_count"]) == 0 and int(base_early["nonfinite_count"]) == 0
            budget_ok = budgets.get(candidate_family, 0) == budgets.get(baseline_family, -1)
            task_pass = bool(early_ok and loss_ok and acc_ok and nonfinite_ok and budget_ok)
            pass_counts[candidate_family] += int(task_pass)
            early_win_counts[candidate_family] += int(early_ok)
            no_harm_counts[candidate_family] += int(loss_ok and acc_ok and nonfinite_ok)
            rows.append(
                {
                    "source": "C41",
                    "task": task,
                    "candidate_family": candidate_family,
                    "baseline_family": baseline_family,
                    "candidate_config_id": cand["config_id"],
                    "candidate_config_key": cand["config_key"],
                    "baseline_early_config_id": base_early["config_id"],
                    "baseline_loss_config_id": base_loss["config_id"],
                    "baseline_acc_config_id": base_acc["config_id"],
                    "matched_baseline_config_id": matched["config_id"] if matched is not None else "",
                    "candidate_early_loss_auc": cand["early_loss_auc_mean"],
                    "baseline_early_loss_auc": base_early["early_loss_auc_mean"],
                    "matched_baseline_early_loss_auc": matched["early_loss_auc_mean"] if matched is not None else "",
                    "candidate_final_loss": cand["final_loss_mean"],
                    "baseline_best_final_loss": base_loss["final_loss_mean"],
                    "matched_baseline_final_loss": matched["final_loss_mean"] if matched is not None else "",
                    "candidate_final_acc": cand["final_acc_mean"],
                    "baseline_best_final_acc": base_acc["final_acc_mean"],
                    "matched_baseline_final_acc": matched["final_acc_mean"] if matched is not None else "",
                    "early_auc_gap_frac": early_gap_frac,
                    "loss_gap_frac": loss_gap_frac,
                    "acc_gap_pp": acc_gap_pp,
                    "matched_early_auc_gap_frac": matched_early_gap_frac,
                    "matched_loss_gap_frac": matched_loss_gap_frac,
                    "matched_acc_gap_pp": matched_acc_gap_pp,
                    "early_ok": early_ok,
                    "loss_ok": loss_ok,
                    "acc_ok": acc_ok,
                    "nonfinite_ok": nonfinite_ok,
                    "budget_ok": budget_ok,
                    "candidate_tuning_configs": budgets.get(candidate_family, 0),
                    "baseline_tuning_configs": budgets.get(baseline_family, 0),
                    "candidate_state_bytes_persistent": cand["state_bytes_persistent"],
                    "baseline_state_bytes_persistent": base_early["state_bytes_persistent"],
                    "candidate_state_bytes_transient_upper": cand["state_bytes_transient_upper"],
                    "candidate_cautious_keep_frac_mean": cand["cautious_keep_frac_mean"],
                    "candidate_cwd_keep_frac_mean": cand["cwd_keep_frac_mean"],
                    "nonfinite_count": int(cand["nonfinite_count"]) + int(base_early["nonfinite_count"]),
                    "task_pass": task_pass,
                }
            )
    required_cells = max(len(tasks), 1)
    promoted = [family for family, count in pass_counts.items() if count >= math.ceil(2 * required_cells / 3)]
    decision = "keep_cwd_required_sidecar_control" if promoted else "stop_archive_optional_tuning_sensitive"
    gate = {
        "decision": decision,
        "promoted_families": promoted,
        "pass_counts": pass_counts,
        "early_win_counts": early_win_counts,
        "no_harm_counts": no_harm_counts,
        "tasks": tasks,
        "budgets": budgets,
        "rule": "Pass requires >=3% early-loss-AUC improvement over the best matched-budget baseline on at least 2/3 tasks, <=1% final-loss harm, >=-0.5 pp final-accuracy harm, zero nonfinite, and equal schedule/LR/WD budget.",
    }
    return rows, gate


def seed_pairs(seed_rows: list[dict[str, object]], gates: list[dict[str, object]]) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for gate in gates:
        task = str(gate["task"])
        candidate_family = str(gate["candidate_family"])
        baseline_family = str(gate["baseline_family"])
        c_cfg = str(gate["candidate_config_id"])
        b_cfg = str(gate["baseline_early_config_id"])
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
                    "source": "C41",
                    "task": task,
                    "seed": seed,
                    "candidate_family": candidate_family,
                    "baseline_family": baseline_family,
                    "candidate_config_id": c_cfg,
                    "baseline_config_id": b_cfg,
                    "candidate_final_loss_minus_baseline": loss_delta,
                    "candidate_final_acc_delta_pp": acc_delta * 100.0,
                    "candidate_early_auc_minus_baseline_frac": auc_delta / max(abs(float(b["early_loss_auc"])), EPS),
                }
            )
        out.append(
            {
                "source": "C41",
                "task": task,
                "seed": "signs",
                "candidate_family": candidate_family,
                "baseline_family": baseline_family,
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
            "baseline_early_config_id",
            "baseline_loss_config_id",
            "baseline_acc_config_id",
            "matched_baseline_config_id",
        ):
            if gate.get(key):
                selected_ids.add((str(gate["task"]), str(gate[key])))
    return [r for r in by_config if (str(r["task"]), str(r["config_id"])) in selected_ids]


def pct(value: object) -> str:
    return f"{float(value):.2%}"


def yesno(value: object) -> str:
    return "yes" if bool(value) else "no"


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
    lines.append("# C41 Cautious Weight Decay Sidecar")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append(f"Decision: **{gate['decision']}**.")
    lines.append(
        "CWD did not count as a new optimizer here; it was tested only as a local sidecar/control on the C35 cached tiny-MLP gate."
    )
    lines.append(
        "The gate compares AdamW+CWD vs AdamW and C-AdamW+CWD vs C-AdamW over equal LR/WD/schedule budgets, selecting by best early-loss AUC and applying final no-harm checks."
    )
    selected_zero_wd = sum(1 for r in gates if float(str(r["candidate_config_key"]).split("|wd=")[1].split("|")[0]) == 0.0)
    lines.append(
        f"Selected CWD candidates used `wd=0` in {selected_zero_wd}/{len(gates)} cells; those selections are diagnostic no-op CWD choices, not active weight-decay sidecar wins."
    )
    lines.append("")
    lines.append("## Primary-Source Boundary")
    lines.append("")
    lines.append(
        f"- arXiv: `{SOURCE_ARXIV}`. The arXiv page lists v2 as last revised 2026-02-24 and describes CWD as applying weight decay only where parameter signs align with the optimizer update."
    )
    lines.append(
        f"- OpenReview: `{SOURCE_OPENREVIEW}`. The page lists ICLR 2026 Poster status, published 2026-01-26 and last modified 2026-04-11."
    )
    lines.append(
        "- Source claim treated as background only: drop-in use for AdamW/Lion/Muon without new hyperparameters. This C41 run is not a novelty claim and not a full reproduction."
    )
    lines.append("")
    lines.append("## Method")
    lines.append("")
    lines.append(f"- Manager: McClintock; stage: C41 cautious weight-decay sidecar.")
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
        "- AdamW update direction is the tensor subtracted from parameters. C-AdamW masks `update * grad > 0` and rescales by total/kept coordinates."
    )
    lines.append(
        "- CWD masks decoupled weight decay by `parameter * actual_update > 0`. For C-AdamW+CWD, `actual_update` is the cautious update after masking and kept-fraction scaling."
    )
    lines.append("- When `wd=0`, the script logs the diagnostic CWD mask fraction but applies no decay.")
    lines.append(
        "- CWD adds no persistent optimizer state. The transient upper bound includes gradients plus one boolean mask over trainable parameters."
    )
    if cfg.enable_random_guard:
        lines.append(
            f"- Guard: `adamw_cwd_random_mask` on LR {list(cfg.guard_lrs)}, WD {list(cfg.guard_weight_decays)}, schedules {list(cfg.guard_schedules)}."
        )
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
    lines.append("| task | comparison | candidate config | baseline early config | early gap | loss gap | acc gap pp | CWD keep | pass |")
    lines.append("|---|---|---|---|---:|---:|---:|---:|---:|")
    for r in sorted(gates, key=lambda row: (str(row["task"]), str(row["candidate_family"]))):
        lines.append(
            "| {task} | {cand} vs {base} | {ccfg} | {bcfg} | {egap} | {lgap} | {acc:.3f} | {keep:.3f} | {passed} |".format(
                task=r["task"],
                cand=r["candidate_family"],
                base=r["baseline_family"],
                ccfg=r["candidate_config_id"],
                bcfg=r["baseline_early_config_id"],
                egap=pct(r["early_auc_gap_frac"]),
                lgap=pct(r["loss_gap_frac"]),
                acc=float(r["acc_gap_pp"]),
                keep=float(r["candidate_cwd_keep_frac_mean"]),
                passed=yesno(r["task_pass"]),
            )
        )
    lines.append("")
    lines.append("## Selected Metrics")
    lines.append("")
    lines.append("| task | family | config | early AUC | final loss | final acc | persistent state | transient upper | nonfinite |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|")
    for row in sorted(best_rows_for_report(by_config, gates), key=lambda r: (str(r["task"]), str(r["method_family"]), str(r["config_id"]))):
        lines.append(
            "| {task} | {family} | {cfgid} | {auc:.6f} | {loss:.6f} | {acc:.4f} | {state} | {transient} | {nf} |".format(
                task=row["task"],
                family=row["method_family"],
                cfgid=row["config_id"],
                auc=float(row["early_loss_auc_mean"]),
                loss=float(row["final_loss_mean"]),
                acc=float(row["final_acc_mean"]),
                state=row["state_bytes_persistent"],
                transient=row["state_bytes_transient_upper"],
                nf=row["nonfinite_count"],
            )
        )
    lines.append("")
    lines.append("## Seed Signs")
    lines.append("")
    lines.append(
        "Signs are candidate minus baseline. Lower final loss and early AUC use `-` as better for CWD; higher accuracy uses `+` as better for CWD."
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
    lines.append("## Artifacts")
    lines.append("")
    for name, artifact_path in artifacts.items():
        lines.append(f"- `{name}`: `{artifact_path}`")
    lines.append("")
    lines.append("## Limitations")
    lines.append("")
    lines.append("- This is a cached tiny-MLP gate, not a large-model CWD reproduction.")
    lines.append("- The budget covers constant and cosine schedules but not warmup, plateau, longer horizons, or larger architectures.")
    lines.append("- The final no-harm thresholds are gate tolerances, not a statistical equivalence proof.")
    lines.append("- Transient mask memory is counted as an upper bound, not profiled fused-kernel memory.")
    lines.append("- Single-process CPU/GPU behavior does not establish distributed or fused optimizer behavior.")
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
        message="C41 cautious weight decay sidecar starting",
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
            "cautious_weight_decay_arxiv": SOURCE_ARXIV,
            "cautious_weight_decay_openreview": SOURCE_OPENREVIEW,
        },
        "implementation_notes": {
            "adamw_update_direction": "update tensor subtracted from parameters",
            "cautious_mask": "update * grad > 0 with total/kept scaling",
            "cwd_mask": "parameter * actual_update > 0; actual_update is post-cautious update for C-AdamW+CWD",
            "persistent_extra_state_bytes_for_cwd": 0,
        },
    }
    Path(artifacts["summary"]).write_text(json.dumps(json_safe(summary), indent=2, sort_keys=True), encoding="utf-8")
    write_report(cfg.report_path, cfg, command, by_config, gates, gate, pairs, artifacts, total_wall)
    logger.write("run_end", "done", 0, "completed", metrics={"total_wall_sec": total_wall}, artifacts=artifacts)
    return summary


def default_run_id(smoke: bool) -> str:
    suffix = "smoke" if smoke else "pilot"
    return f"C41_cautious_weight_decay_sidecar_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{suffix}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", default="sklearn_digits,mnist,fashion_mnist")
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--example-budget", type=int, default=8192)
    parser.add_argument("--eval-every-examples", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--digits-train-size", type=int, default=1200)
    parser.add_argument("--digits-eval-size", type=int, default=360)
    parser.add_argument("--image-train-size", type=int, default=2048)
    parser.add_argument("--image-eval-size", type=int, default=1024)
    parser.add_argument("--lrs", default="0.0003,0.001,0.003,0.006,0.01,0.02")
    parser.add_argument("--weight-decays", default="0,0.01")
    parser.add_argument("--schedules", default="constant,cosine")
    parser.add_argument("--enable-random-guard", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--guard-lrs", default="0.003")
    parser.add_argument("--guard-weight-decays", default="0.01")
    parser.add_argument("--guard-schedules", default="constant")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--report-path", type=Path, default=Path("/workspace/reports/C41_cautious_weight_decay_sidecar.md"))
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
        args.guard_lrs = "0.003"
        args.guard_weight_decays = "0.01"
        args.guard_schedules = "constant"

    run_id = args.run_id or default_run_id(args.smoke)
    output_dir = args.output_dir or Path("/workspace/research/cycle-cautious-weight-decay-sidecar/artifacts") / run_id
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
        guard_lrs=parse_csv_floats(args.guard_lrs),
        guard_weight_decays=parse_csv_floats(args.guard_weight_decays),
        guard_schedules=parse_csv_strings(args.guard_schedules, ("constant", "cosine"), "guard schedules"),
        enable_random_guard=bool(args.enable_random_guard),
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
