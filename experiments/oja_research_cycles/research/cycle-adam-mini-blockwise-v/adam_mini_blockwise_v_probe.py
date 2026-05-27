#!/usr/bin/env python3
"""C59 Adam-mini-style blockwise-v proxy probe.

Local optimizer controls for cheap cached tasks. Adam-mini/CAME/SM3 are treated
as prior-art boundaries; blockwise, rowwise, scalar, and random-block variants
implemented here are local proxies unless explicitly named AdamW/C-AdamW.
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
TASKS = ("sklearn_digits", "fashion_mnist")
EPS = 1e-12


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
    block_size: int = 256

    @property
    def is_proxy(self) -> bool:
        return self.optimizer in {
            "v_only_adamw",
            "scalar_v_adamw",
            "rowwise_v_adamw",
            "blockwise_v_adamw",
            "random_block_v_adamw",
        }

    @property
    def proxy_target(self) -> str:
        if self.optimizer == "blockwise_v_adamw":
            return "Adam-mini-style source-motivated per-block second-moment sharing proxy"
        if self.optimizer == "random_block_v_adamw":
            return "same-byte random block second-moment sharing control"
        if self.optimizer == "rowwise_v_adamw":
            return "rowwise/factored-v sharing proxy related to CAME/SM3 boundaries"
        if self.optimizer == "scalar_v_adamw":
            return "global scalar-v sharing control"
        if self.optimizer == "v_only_adamw":
            return "AdamW v-only no-first-moment control"
        return ""

    @property
    def config_id(self) -> str:
        base = f"{self.optimizer}_lr{self.lr:g}_wd{self.weight_decay:g}_sched{self.schedule}_b1{self.beta1:g}_b2{self.beta2:g}"
        if self.optimizer in {"blockwise_v_adamw", "random_block_v_adamw"}:
            return f"{base}_block{self.block_size}"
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
    lrs: tuple[float, ...]
    weight_decays: tuple[float, ...]
    schedules: tuple[str, ...]
    block_sizes: tuple[int, ...]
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
    return vals


def parse_csv_schedules(text: str) -> tuple[str, ...]:
    vals = tuple(part.strip() for part in text.split(",") if part.strip())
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


def scheduled_lr(base_lr: float, schedule: str, examples_seen: int, budget: int) -> float:
    if schedule == "constant":
        return float(base_lr)
    progress = min(max(examples_seen / max(float(budget), 1.0), 0.0), 1.0)
    return float(base_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))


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
    return TaskData("sklearn_digits", "tiny_mlp", 64, 96, x[train_idx], y[train_idx], x[eval_idx], y[eval_idx], "sklearn.datasets.load_digits")


def load_fashion_task(seed: int, cfg: Config) -> TaskData:
    from datasets import load_from_disk

    path = Path("/data/vision/fashion_mnist")
    ds = load_from_disk(str(path))
    train_ds = ds["train"]
    eval_ds = ds["test"]
    rng = np.random.default_rng(seed + 17_017)
    train_idx = rng.choice(len(train_ds), size=min(cfg.image_train_size, len(train_ds)), replace=False)
    eval_idx = rng.choice(len(eval_ds), size=min(cfg.image_eval_size, len(eval_ds)), replace=False)
    x_train = torch.stack([image_to_tensor(train_ds[int(i)]["image"]) for i in train_idx])
    y_train = torch.tensor([int(train_ds[int(i)]["label"]) for i in train_idx], dtype=torch.long)
    x_eval = torch.stack([image_to_tensor(eval_ds[int(i)]["image"]) for i in eval_idx])
    y_eval = torch.tensor([int(eval_ds[int(i)]["label"]) for i in eval_idx], dtype=torch.long)
    return TaskData("fashion_mnist", "tiny_cnn", 28 * 28, 128, x_train, y_train, x_eval, y_eval, f"datasets.load_from_disk({path})")


def load_task(task_name: str, seed: int, cfg: Config) -> TaskData:
    if task_name == "sklearn_digits":
        return load_digits_task(seed, cfg)
    if task_name == "fashion_mnist":
        return load_fashion_task(seed, cfg)
    raise ValueError(task_name)


def make_model(task: TaskData, device: torch.device) -> nn.Module:
    if task.architecture == "tiny_cnn":
        return TinyCNN().to(device)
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
    return total_loss / max(total, 1), correct / max(total, 1)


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
        area += 0.5 * (y0 + y1) * max(0, x1 - x0)
    return area / max(budget, 1)


def param_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class BlockSpec:
    def __init__(self, kind: str, p: torch.Tensor, block_size: int, rng: torch.Generator) -> None:
        self.kind = kind
        self.shape = tuple(p.shape)
        self.numel = p.numel()
        self.block_size = block_size
        if kind == "full":
            self.state = torch.zeros_like(p)
            self.mapping = None
        elif kind == "scalar":
            self.state = torch.zeros((), device=p.device, dtype=p.dtype)
            self.mapping = None
        elif kind == "rowwise" and p.ndim >= 2:
            self.state = torch.zeros((p.shape[0],) + (1,) * (p.ndim - 1), device=p.device, dtype=p.dtype)
            self.mapping = None
        elif kind in {"blockwise", "random_block"} and p.ndim >= 2:
            blocks = max(1, math.ceil(p.shape[0] / max(block_size, 1)))
            self.state = torch.zeros((blocks,) + (1,) * (p.ndim - 1), device=p.device, dtype=p.dtype)
            if kind == "random_block":
                rows = p.shape[0]
                self.mapping = torch.randint(0, blocks, (rows,), generator=rng, device="cpu").to(p.device)
            else:
                self.mapping = torch.div(torch.arange(p.shape[0], device=p.device), max(block_size, 1), rounding_mode="floor").clamp_max(blocks - 1)
        else:
            self.state = torch.zeros_like(p)
            self.mapping = None

    def state_numel(self) -> int:
        return int(self.state.numel())

    def update_and_expand(self, grad: torch.Tensor, beta2: float) -> torch.Tensor:
        g2 = grad.pow(2)
        if self.kind == "full" or self.state.shape == grad.shape:
            self.state.mul_(beta2).add_(g2, alpha=1.0 - beta2)
            return self.state
        if self.kind == "scalar":
            self.state.mul_(beta2).add_(g2.mean(), alpha=1.0 - beta2)
            return self.state.expand_as(grad)
        if self.kind == "rowwise" and grad.ndim >= 2:
            row_mean = g2.reshape(g2.shape[0], -1).mean(dim=1).reshape(self.state.shape)
            self.state.mul_(beta2).add_(row_mean, alpha=1.0 - beta2)
            return self.state.expand_as(grad)
        if self.kind in {"blockwise", "random_block"} and grad.ndim >= 2:
            flat = g2.reshape(g2.shape[0], -1).mean(dim=1)
            blocks = self.state.shape[0]
            vals = []
            assert self.mapping is not None
            for b in range(blocks):
                mask = self.mapping == b
                vals.append(flat[mask].mean() if bool(mask.any()) else self.state[b].mean())
            block_mean = torch.stack(vals).reshape(self.state.shape)
            self.state.mul_(beta2).add_(block_mean, alpha=1.0 - beta2)
            return self.state[self.mapping].reshape((grad.shape[0],) + (1,) * (grad.ndim - 1)).expand_as(grad)
        self.state.mul_(beta2).add_(g2, alpha=1.0 - beta2)
        return self.state


class ProbeOptimizer:
    def __init__(self, params: Iterable[nn.Parameter], spec: OptimizerSpec, seed: int = 0) -> None:
        self.params = [p for p in params if p.requires_grad]
        self.spec = spec
        self.step_idx = 0
        self.m = [] if spec.optimizer == "v_only_adamw" else [torch.zeros_like(p) for p in self.params]
        rng = torch.Generator(device="cpu").manual_seed(seed + 91_337)
        kind = {
            "adamw": "full",
            "cautious_adamw": "full",
            "v_only_adamw": "full",
            "scalar_v_adamw": "scalar",
            "rowwise_v_adamw": "rowwise",
            "blockwise_v_adamw": "blockwise",
            "random_block_v_adamw": "random_block",
        }[spec.optimizer]
        self.v = [BlockSpec(kind, p, spec.block_size, rng) for p in self.params]

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    def state_bytes(self) -> int:
        m_bytes = sum(t.numel() * 4 for t in self.m)
        v_bytes = sum(v.state_numel() * 4 for v in self.v)
        return int(m_bytes + v_bytes)

    def transient_extra_bytes(self) -> int:
        return int(sum(p.numel() * 4 for p in self.params)) if self.spec.optimizer != "adamw" else 0

    @torch.no_grad()
    def step(self, lr: float) -> dict[str, float]:
        self.step_idx += 1
        b1 = self.spec.beta1
        b2 = self.spec.beta2
        b1_corr = max(1.0 - b1**self.step_idx, EPS)
        b2_corr = max(1.0 - b2**self.step_idx, EPS)
        keep_fracs: list[float] = []
        v_state_elems = 0
        param_elems = 0
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            grad = p.grad
            if not torch.isfinite(grad).all():
                raise FloatingPointError("nonfinite gradient")
            if self.spec.weight_decay:
                p.mul_(1.0 - lr * self.spec.weight_decay)
            v_shared = self.v[i].update_and_expand(grad, b2)
            vhat = v_shared / b2_corr
            if self.spec.optimizer == "v_only_adamw":
                update = grad / vhat.sqrt().add(1e-8)
            else:
                m = self.m[i]
                m.mul_(b1).add_(grad, alpha=1.0 - b1)
                update = (m / b1_corr) / vhat.sqrt().add(1e-8)
            if self.spec.optimizer == "cautious_adamw":
                mask = update.mul(grad).gt(0)
                keep = int(mask.sum().item())
                update = update.mul(mask).mul(float(mask.numel()) / max(float(keep), 1.0)) if keep else torch.zeros_like(update)
                keep_fracs.append(keep / max(float(mask.numel()), 1.0))
            p.add_(update, alpha=-lr)
            v_state_elems += self.v[i].state_numel()
            param_elems += p.numel()
        return {
            "mask_keep_frac": finite_mean(keep_fracs),
            "v_state_ratio": v_state_elems / max(float(param_elems), 1.0),
        }


def make_specs(cfg: Config) -> list[OptimizerSpec]:
    specs: list[OptimizerSpec] = []
    for schedule in cfg.schedules:
        for wd in cfg.weight_decays:
            for lr in cfg.lrs:
                specs.append(OptimizerSpec("adamw", "adamw", lr, wd, schedule=schedule))
                specs.append(OptimizerSpec("cautious_adamw", "cautious_adamw", lr, wd, schedule=schedule))
                specs.append(OptimizerSpec("v_only_adamw", "v_only_adamw", lr, wd, schedule=schedule))
                specs.append(OptimizerSpec("scalar_v_adamw", "scalar_v_adamw", lr, wd, schedule=schedule))
                specs.append(OptimizerSpec("rowwise_v_adamw", "rowwise_v_adamw", lr, wd, schedule=schedule))
                for block_size in cfg.block_sizes:
                    specs.append(OptimizerSpec("blockwise_v_adamw", "blockwise_v_adamw", lr, wd, schedule=schedule, block_size=block_size))
                    specs.append(OptimizerSpec("random_block_v_adamw", "random_block_v_adamw", lr, wd, schedule=schedule, block_size=block_size))
    return specs


def run_one(seed: int, task: TaskData, spec: OptimizerSpec, base_state: dict[str, torch.Tensor], batches: list[torch.Tensor], cfg: Config, logger: JsonlLogger) -> tuple[dict[str, object], list[dict[str, object]]]:
    set_deterministic(seed, cfg.torch_threads)
    device = torch.device(cfg.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = make_model(task, device)
    model.load_state_dict({k: v.detach().clone().to(device) for k, v in base_state.items()})
    opt = ProbeOptimizer(model.parameters(), spec, seed=seed)
    x_train = task.x_train.to(device)
    y_train = task.y_train.to(device)
    x_eval = task.x_eval.to(device)
    y_eval = task.y_eval.to(device)
    examples_seen = 0
    step = 0
    next_eval = 0
    eval_points: list[tuple[int, float]] = []
    curves: list[dict[str, object]] = []
    nonfinite = 0
    keep_points: list[float] = []
    v_ratio_points: list[float] = []
    started = time.perf_counter()
    while examples_seen < cfg.example_budget:
        if examples_seen >= next_eval:
            loss, acc = evaluate(model, x_eval, y_eval)
            eval_points.append((examples_seen, loss))
            curves.append({"task": task.name, "architecture": task.architecture, "seed": seed, "optimizer": spec.optimizer, "method_family": spec.method_family, "config_id": spec.config_id, "examples_seen": examples_seen, "step": step, "eval_loss": loss, "eval_acc": acc})
            next_eval += cfg.eval_every_examples
            if not math.isfinite(loss):
                nonfinite += 1
                break
        idx = batches[step].to(device)
        opt.zero_grad()
        loss = F.cross_entropy(model(x_train[idx]), y_train[idx])
        if not torch.isfinite(loss):
            nonfinite += 1
            break
        loss.backward()
        try:
            info = opt.step(scheduled_lr(spec.lr, spec.schedule, examples_seen, cfg.example_budget))
            if math.isfinite(float(info["mask_keep_frac"])):
                keep_points.append(float(info["mask_keep_frac"]))
            if math.isfinite(float(info["v_state_ratio"])):
                v_ratio_points.append(float(info["v_state_ratio"]))
        except FloatingPointError:
            nonfinite += 1
            break
        examples_seen += min(cfg.batch_size, cfg.example_budget - examples_seen)
        step += 1
    final_loss, final_acc = evaluate(model, x_eval, y_eval)
    if not eval_points or eval_points[-1][0] != examples_seen:
        eval_points.append((examples_seen, final_loss))
    wall = time.perf_counter() - started
    model_bytes = param_count(model) * 4
    grad_bytes = model_bytes
    row = {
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
        "block_size": spec.block_size if spec.optimizer in {"blockwise_v_adamw", "random_block_v_adamw"} else "",
        "example_budget": cfg.example_budget,
        "examples_seen": examples_seen,
        "early_loss_auc": auc_over_examples(eval_points, cfg.example_budget),
        "final_loss": final_loss,
        "final_acc": final_acc,
        "mask_keep_frac_mean": finite_mean(keep_points),
        "v_state_ratio_mean": finite_mean(v_ratio_points),
        "nonfinite_count": nonfinite,
        "wall_time_sec": wall,
        "examples_per_sec": examples_seen / max(wall, EPS),
        "state_bytes_persistent": opt.state_bytes(),
        "state_bytes_transient_upper": opt.state_bytes() + grad_bytes + opt.transient_extra_bytes(),
        "param_bytes": model_bytes,
        "grad_bytes": grad_bytes,
        "transient_extra_bytes": opt.transient_extra_bytes(),
        "peak_gpu_mem_mb": float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0,
        "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "source": task.source,
    }
    logger.write("eval", "eval", step, "ok" if nonfinite == 0 else "warning", metrics={"final_loss": final_loss, "final_acc": final_acc, "early_loss_auc": row["early_loss_auc"], "state_bytes_persistent": row["state_bytes_persistent"], "v_state_ratio_mean": row["v_state_ratio_mean"], "nonfinite_count": nonfinite}, config={"task": task.name, "architecture": task.architecture, "seed": seed, "optimizer": spec.optimizer, "config_id": spec.config_id, "device": cfg.device})
    return row, curves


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
    out: list[dict[str, object]] = []
    for (task, family, config_id), rs in sorted(grouped.items()):
        first = rs[0]
        out.append({
            "source": "C59",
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
            "block_size": first["block_size"],
            "n": len(rs),
            "early_loss_auc_mean": finite_mean(float(r["early_loss_auc"]) for r in rs),
            "early_loss_auc_std": finite_std(float(r["early_loss_auc"]) for r in rs),
            "final_loss_mean": finite_mean(float(r["final_loss"]) for r in rs),
            "final_loss_std": finite_std(float(r["final_loss"]) for r in rs),
            "final_acc_mean": finite_mean(float(r["final_acc"]) for r in rs),
            "final_acc_std": finite_std(float(r["final_acc"]) for r in rs),
            "mask_keep_frac_mean": finite_mean(float(r["mask_keep_frac_mean"]) for r in rs),
            "v_state_ratio_mean": finite_mean(float(r["v_state_ratio_mean"]) for r in rs),
            "nonfinite_count": sum(int(r["nonfinite_count"]) for r in rs),
            "wall_time_sec_mean": finite_mean(float(r["wall_time_sec"]) for r in rs),
            "state_bytes_persistent": int(first["state_bytes_persistent"]),
            "state_bytes_transient_upper": int(first["state_bytes_transient_upper"]),
            "transient_extra_bytes": int(first["transient_extra_bytes"]),
            "peak_gpu_mem_mb_mean": finite_mean(float(r["peak_gpu_mem_mb"]) for r in rs),
        })
    best: dict[tuple[str, str], dict[str, object]] = {}
    for row in out:
        key = (str(row["task"]), str(row["method_family"]))
        rank = (int(row["nonfinite_count"]), float(row["early_loss_auc_mean"]), float(row["final_loss_mean"]), -float(row["final_acc_mean"]))
        if key not in best or rank < (int(best[key]["nonfinite_count"]), float(best[key]["early_loss_auc_mean"]), float(best[key]["final_loss_mean"]), -float(best[key]["final_acc_mean"])):
            best[key] = row
    return out, best


def seed_pairs(rows: list[dict[str, object]], best: dict[tuple[str, str], dict[str, object]]) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for task in sorted({str(r["task"]) for r in rows}):
        ref = best[(task, "adamw")]
        ref_rows = {int(r["seed"]): r for r in rows if str(r["task"]) == task and str(r["config_id"]) == str(ref["config_id"])}
        for family in sorted({str(r["method_family"]) for r in rows if str(r["method_family"]) != "adamw"}):
            cand = best.get((task, family))
            if cand is None:
                continue
            cand_rows = {int(r["seed"]): r for r in rows if str(r["task"]) == task and str(r["config_id"]) == str(cand["config_id"])}
            signs_loss: list[str] = []
            signs_acc: list[str] = []
            signs_auc: list[str] = []
            for seed in sorted(set(ref_rows) & set(cand_rows)):
                a = ref_rows[seed]
                c = cand_rows[seed]
                loss_delta = float(c["final_loss"]) - float(a["final_loss"])
                acc_delta = float(c["final_acc"]) - float(a["final_acc"])
                auc_delta = float(c["early_loss_auc"]) - float(a["early_loss_auc"])
                signs_loss.append("-" if loss_delta < 0 else "+" if loss_delta > 0 else "0")
                signs_acc.append("+" if acc_delta > 0 else "-" if acc_delta < 0 else "0")
                signs_auc.append("-" if auc_delta < 0 else "+" if auc_delta > 0 else "0")
                out.append({"source": "C59", "task": task, "architecture": a["architecture"], "seed": seed, "method_family": family, "candidate_config_id": cand["config_id"], "adamw_config_id": ref["config_id"], "final_loss_delta": loss_delta, "final_acc_delta_pp": acc_delta * 100.0, "early_auc_delta_frac": auc_delta / max(abs(float(a["early_loss_auc"])), EPS)})
            out.append({"source": "C59", "task": task, "architecture": ref_rows[sorted(ref_rows)[0]]["architecture"] if ref_rows else "", "seed": "signs", "method_family": family, "candidate_config_id": cand["config_id"], "adamw_config_id": ref["config_id"], "final_loss_delta": "".join(signs_loss), "final_acc_delta_pp": "".join(signs_acc), "early_auc_delta_frac": "".join(signs_auc)})
    return out


def gate_rows(by_config: list[dict[str, object]], best: dict[tuple[str, str], dict[str, object]]) -> tuple[list[dict[str, object]], dict[str, object]]:
    rows: list[dict[str, object]] = []
    pass_tasks: list[str] = []
    explained_tasks: list[str] = []
    for task in sorted({str(r["task"]) for r in by_config}):
        adam = best[(task, "adamw")]
        block = best.get((task, "blockwise_v_adamw"))
        if block is None:
            continue
        controls = [best[(task, fam)] for fam in ("adamw", "cautious_adamw", "v_only_adamw", "scalar_v_adamw", "rowwise_v_adamw", "random_block_v_adamw") if (task, fam) in best]
        best_control = min(controls, key=lambda r: (int(r["nonfinite_count"]), float(r["early_loss_auc_mean"]), float(r["final_loss_mean"])))
        best_control_loss = min(controls, key=lambda r: (int(r["nonfinite_count"]), float(r["final_loss_mean"])))
        best_control_acc = max(controls, key=lambda r: (-int(r["nonfinite_count"]), float(r["final_acc_mean"])))
        early_gap_adam = (float(block["early_loss_auc_mean"]) - float(adam["early_loss_auc_mean"])) / max(abs(float(adam["early_loss_auc_mean"])), EPS)
        loss_gap_adam = (float(block["final_loss_mean"]) - float(adam["final_loss_mean"])) / max(abs(float(adam["final_loss_mean"])), EPS)
        early_gap_best = (float(block["early_loss_auc_mean"]) - float(best_control["early_loss_auc_mean"])) / max(abs(float(best_control["early_loss_auc_mean"])), EPS)
        loss_gap_best = (float(block["final_loss_mean"]) - float(best_control_loss["final_loss_mean"])) / max(abs(float(best_control_loss["final_loss_mean"])), EPS)
        acc_gap_best = float(block["final_acc_mean"]) - float(best_control_acc["final_acc_mean"])
        state_ok = int(block["state_bytes_persistent"]) <= int(adam["state_bytes_persistent"])
        no_harm_vs_adam = early_gap_adam <= 0.01 and loss_gap_adam <= 0.01
        early_win = early_gap_adam <= -0.03
        task_pass = bool(state_ok and int(block["nonfinite_count"]) == 0 and (no_harm_vs_adam or early_win))
        explained = bool(early_gap_best > -0.01 or loss_gap_best > 0.01 or acc_gap_best < -0.005)
        if task_pass:
            pass_tasks.append(task)
        if explained:
            explained_tasks.append(task)
        rows.append({"source": "C59", "task": task, "architecture": block["architecture"], "method_family": "blockwise_v_adamw", "candidate_config_id": block["config_id"], "best_control_family": best_control["method_family"], "best_control_config_id": best_control["config_id"], "early_auc_gap_vs_adamw_frac": early_gap_adam, "final_loss_gap_vs_adamw_frac": loss_gap_adam, "early_auc_gap_vs_best_control_frac": early_gap_best, "final_loss_gap_vs_best_control_frac": loss_gap_best, "acc_gap_vs_best_control_pp": acc_gap_best * 100.0, "state_bytes_persistent": block["state_bytes_persistent"], "adamw_state_bytes_persistent": adam["state_bytes_persistent"], "v_state_ratio_mean": block["v_state_ratio_mean"], "state_ok": state_ok, "no_harm_vs_adam": no_harm_vs_adam, "early_win_vs_adam": early_win, "partition_specific_unexplained": not explained, "nonfinite_count": block["nonfinite_count"], "task_pass": task_pass})
    decision = "continue_blockwise_v_probe" if len(pass_tasks) >= 2 and not explained_tasks else "stop_or_hold_blockwise_v_smoke"
    return rows, {"decision": decision, "pass_tasks": pass_tasks, "explained_tasks": explained_tasks, "gate_rule": "continue only if blockwise-v gives same/lower-state dominance on at least 2/3 cells with <=1% early-AUC/final-loss harm or clear early-AUC win, and partition controls do not explain it"}


def normalized_rows(best: dict[tuple[str, str], dict[str, object]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for task in sorted({task for task, _ in best}):
        ref = best[(task, "adamw")]
        for (_, family), cand in sorted(best.items()):
            if _ != task:
                continue
            loss_gap = (float(cand["final_loss_mean"]) - float(ref["final_loss_mean"])) / max(abs(float(ref["final_loss_mean"])), EPS)
            acc_gap = float(cand["final_acc_mean"]) - float(ref["final_acc_mean"])
            early_gap = (float(cand["early_loss_auc_mean"]) - float(ref["early_loss_auc_mean"])) / max(abs(float(ref["early_loss_auc_mean"])), EPS)
            rows.append({"source": "C59", "task": task, "architecture": cand["architecture"], "seed": "", "optimizer": cand["optimizer"], "method_identity": cand["method_identity"], "is_proxy": str(cand["is_proxy"]).lower(), "proxy_target": cand["proxy_target"], "lr": cand["lr"], "weight_decay": cand["weight_decay"], "schedule": cand["schedule"], "final_loss": cand["final_loss_mean"], "final_acc": cand["final_acc_mean"], "early_loss_auc": cand["early_loss_auc_mean"], "ref_optimizer": "adamw", "ref_final_loss": ref["final_loss_mean"], "ref_final_acc": ref["final_acc_mean"], "ref_early_loss_auc": ref["early_loss_auc_mean"], "state_bytes_persistent": cand["state_bytes_persistent"], "state_bytes_transient_upper": cand["state_bytes_transient_upper"], "state_saving_vs_ref": 1.0 - float(cand["state_bytes_persistent"]) / max(float(ref["state_bytes_persistent"]), EPS), "loss_gap_vs_ref": loss_gap, "acc_gap_vs_ref_pp": acc_gap, "early_auc_gap_vs_ref_frac": early_gap, "loss_ok": str(loss_gap <= 0.01), "acc_ok": str(acc_gap >= -0.005), "early_ok": str(early_gap <= 0.01), "state_ok": str(int(cand["state_bytes_persistent"]) <= int(ref["state_bytes_persistent"])), "not_dominated": "", "dominated_by": "", "gate_pass": ""})
    return rows


def write_report(path: Path, cfg: Config, command: str, best: dict[tuple[str, str], dict[str, object]], gates: list[dict[str, object]], gate: dict[str, object], artifacts: dict[str, str], total_wall: float) -> None:
    lines = ["# C59 Adam-mini Blockwise V", "", "## Summary", "", f"Decision: **{gate['decision']}**.", "This is a local proxy probe for Adam-mini-style per-block second-moment sharing. Adam-mini, CAME, and SM3 remain prior-art boundaries; only AdamW and C-AdamW are exact local controls.", "", "## Method", "", f"- Run ID: `{cfg.run_id}`", f"- Command: `{command}`", f"- Device: `{cfg.device}`; runtime: {total_wall:.2f} sec", f"- Tasks: {', '.join(cfg.tasks)}; seeds: {', '.join(map(str, cfg.seeds))}", f"- Budget: {cfg.example_budget} examples/config, batch {cfg.batch_size}, eval every {cfg.eval_every_examples}.", "- Controls: tuned AdamW, exact C-AdamW, v-only AdamW, scalar-v, rowwise-v, source-motivated blockwise-v, random-block same-byte.", "", "## Gate", "", "| task | candidate | best control | early gap vs AdamW | loss gap vs AdamW | early gap vs best | state bytes | AdamW bytes | v ratio | pass | unexplained |", "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in gates:
        lines.append(f"| {r['task']} | {r['candidate_config_id']} | {r['best_control_family']} | {float(r['early_auc_gap_vs_adamw_frac']):.2%} | {float(r['final_loss_gap_vs_adamw_frac']):.2%} | {float(r['early_auc_gap_vs_best_control_frac']):.2%} | {r['state_bytes_persistent']} | {r['adamw_state_bytes_persistent']} | {float(r['v_state_ratio_mean']):.3f} | {r['task_pass']} | {r['partition_specific_unexplained']} |")
    lines += ["", f"Gate metadata: `{json.dumps(json_safe(gate), sort_keys=True)}`", "", "## Best Rows", "", "| task | family | config | early AUC | final loss | final acc | state bytes | v ratio | nonfinite |", "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for key in sorted(best):
        r = best[key]
        lines.append(f"| {r['task']} | {r['method_family']} | {r['config_id']} | {float(r['early_loss_auc_mean']):.6f} | {float(r['final_loss_mean']):.6f} | {float(r['final_acc_mean']):.4f} | {r['state_bytes_persistent']} | {float(r['v_state_ratio_mean']):.3f} | {r['nonfinite_count']} |")
    lines += ["", "## Artifacts", ""]
    for name, artifact_path in artifacts.items():
        lines.append(f"- `{name}`: `{artifact_path}`")
    lines += ["", "## Limitations", "", "- This is a local approximation, not exact Adam-mini/CAME/SM3 code.", "- Small cached tasks do not validate transformer block semantics or large-model memory behavior.", "- Transient memory is upper-bound accounting, not profiler peak.", "- If only smoke tasks are present, the result is a stop/continue scout, not a promotion."]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(cfg: Config, command: str) -> dict[str, object]:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    logger = JsonlLogger(cfg.output_dir / "events.jsonl", cfg.run_id)
    logger.write("run_start", "setup", 0, "starting", config={"tasks": cfg.tasks, "seeds": cfg.seeds, "device": cfg.device}, message="C59 Adam-mini blockwise-v probe starting")
    started = time.perf_counter()
    specs = make_specs(cfg)
    rows: list[dict[str, object]] = []
    curves: list[dict[str, object]] = []
    for task_name in cfg.tasks:
        for seed in cfg.seeds:
            set_deterministic(seed, cfg.torch_threads)
            task = load_task(task_name, seed, cfg)
            device = torch.device(cfg.device)
            base_model = make_model(task, device)
            base_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
            batches = [make_indices(task.x_train.shape[0], cfg.batch_size, seed, i) for i in range(math.ceil(cfg.example_budget / cfg.batch_size) + 1)]
            for spec in specs:
                row, curve = run_one(seed, task, spec, base_state, batches, cfg, logger)
                rows.append(row)
                curves.extend(curve)
    by_config, best = aggregate(rows)
    gates, gate = gate_rows(by_config, best)
    pairs = seed_pairs(rows, best)
    norm = normalized_rows(best)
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
    write_csv(Path(artifacts["seed_results"]), rows)
    write_csv(Path(artifacts["eval_curves"]), curves)
    write_csv(Path(artifacts["aggregate"]), by_config)
    write_csv(Path(artifacts["gate"]), gates)
    write_csv(Path(artifacts["seed_pairs"]), pairs)
    write_csv(Path(artifacts["normalized_methodology"]), norm)
    summary = {"run_id": cfg.run_id, "decision": gate["decision"], "gate": gate, "artifacts": artifacts, "tasks": cfg.tasks, "seeds": cfg.seeds, "example_budget": cfg.example_budget, "total_wall_sec": total_wall, "command": command}
    Path(artifacts["summary"]).write_text(json.dumps(json_safe(summary), indent=2, sort_keys=True), encoding="utf-8")
    write_report(cfg.report_path, cfg, command, best, gates, gate, artifacts, total_wall)
    logger.write("run_end", "done", 0, "completed", metrics={"total_wall_sec": total_wall}, artifacts=artifacts)
    return summary


def equation_smoke(device: str = "cuda" if torch.cuda.is_available() else "cpu") -> dict[str, object]:
    set_deterministic(0, 1)
    p = nn.Parameter(torch.arange(12, dtype=torch.float32, device=device).reshape(3, 4).div(10).add(0.1))
    results: dict[str, object] = {}
    for opt_name in ("adamw", "v_only_adamw", "scalar_v_adamw", "rowwise_v_adamw", "blockwise_v_adamw", "random_block_v_adamw", "cautious_adamw"):
        q = nn.Parameter(p.detach().clone())
        spec = OptimizerSpec(opt_name, opt_name, lr=0.01, weight_decay=0.0, block_size=2)
        opt = ProbeOptimizer([q], spec, seed=3)
        q.grad = torch.linspace(-0.5, 0.5, q.numel(), device=q.device).reshape_as(q)
        before = q.detach().clone()
        info = opt.step(0.01)
        delta = (q.detach() - before).abs().sum().item()
        results[opt_name] = {"finite": bool(torch.isfinite(q).all()), "delta_l1": delta, "state_bytes": opt.state_bytes(), "v_state_ratio": info["v_state_ratio"]}
    assert results["scalar_v_adamw"]["state_bytes"] < results["adamw"]["state_bytes"]
    assert results["blockwise_v_adamw"]["state_bytes"] < results["adamw"]["state_bytes"]
    assert all(bool(v["finite"]) and float(v["delta_l1"]) > 0 for v in results.values())
    return {"status": "ok", "device": device, "results": results}


def default_run_id(smoke: bool) -> str:
    suffix = "smoke" if smoke else "pilot"
    return f"C59_adam_mini_blockwise_v_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{suffix}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", default="sklearn_digits")
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--example-budget", type=int, default=1024)
    parser.add_argument("--eval-every-examples", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--digits-train-size", type=int, default=1200)
    parser.add_argument("--digits-eval-size", type=int, default=360)
    parser.add_argument("--image-train-size", type=int, default=2048)
    parser.add_argument("--image-eval-size", type=int, default=1024)
    parser.add_argument("--lrs", default="0.001,0.003,0.01")
    parser.add_argument("--weight-decays", default="0,0.01")
    parser.add_argument("--schedules", default="constant")
    parser.add_argument("--block-sizes", default="16,64")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--report-path", type=Path, default=Path("/workspace/reports/C59_adam_mini_blockwise_v.md"))
    parser.add_argument("--run-id", default="")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--equation-smoke", action="store_true")
    args = parser.parse_args(argv)
    if args.equation_smoke:
        print(json.dumps(json_safe(equation_smoke(args.device)), indent=2, sort_keys=True))
        return 0
    if args.smoke:
        args.tasks = "sklearn_digits"
        args.seeds = "0"
        args.example_budget = min(args.example_budget, 512)
        args.eval_every_examples = min(args.eval_every_examples, 128)
        args.lrs = "0.003"
        args.weight_decays = "0"
        args.schedules = "constant"
        args.block_sizes = "16"
    run_id = args.run_id or default_run_id(args.smoke)
    output_dir = args.output_dir or Path("/workspace/research/cycle-adam-mini-blockwise-v/artifacts") / run_id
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
        weight_decays=parse_csv_floats(args.weight_decays),
        schedules=parse_csv_schedules(args.schedules),
        block_sizes=parse_csv_ints(args.block_sizes),
        device=args.device,
        torch_threads=args.torch_threads,
        output_dir=output_dir,
        report_path=args.report_path,
        run_id=run_id,
        smoke=args.smoke,
    )
    command = "uv run python " + " ".join(shlex.quote(part) for part in [str(Path(__file__)), *sys.argv[1:]])
    print(json.dumps(json_safe(run(cfg, command)), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
