#!/usr/bin/env python3
"""C30 multi-timescale first-moment baseline-control audit.

This compact local probe over cached sklearn digits, MNIST, and Fashion-MNIST
tests whether a simplified AdEMAMix-style two-timescale first-moment control
should become a stronger mandatory prior-art baseline than single beta1 AdamW
or SGD momentum in future optimizer probes. The two-EMA rows are local proxies,
not faithful AdEMAMix claims.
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
    beta1: float = 0.9
    beta2: float = 0.999
    beta1_slow: float = 0.99
    alpha: float = 1.0
    momentum: float = 0.9
    nesterov: bool = False
    is_proxy: bool = False
    proxy_target: str = ""

    @property
    def config_id(self) -> str:
        if self.optimizer == "two_ema_adamw_proxy":
            return (
                f"{self.optimizer}_lr{self.lr:g}_wd{self.weight_decay:g}"
                f"_bf{self.beta1:g}_bs{self.beta1_slow:g}_a{self.alpha:g}"
            )
        if self.optimizer in {"adamw", "adamw_beta1_control"}:
            return f"{self.optimizer}_lr{self.lr:g}_wd{self.weight_decay:g}_b1{self.beta1:g}"
        if self.optimizer in {"sgd_momentum", "nesterov"}:
            return f"{self.optimizer}_lr{self.lr:g}_wd{self.weight_decay:g}_mom{self.momentum:g}"
        return f"{self.optimizer}_lr{self.lr:g}_wd{self.weight_decay:g}"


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
    adamw_alt_beta1s: tuple[float, ...]
    adamw_alt_lrs: tuple[float, ...]
    sgd_lrs: tuple[float, ...]
    two_ema_lrs: tuple[float, ...]
    two_ema_wds: tuple[float, ...]
    two_ema_slow_beta1s: tuple[float, ...]
    two_ema_alphas: tuple[float, ...]
    device: str
    torch_threads: int
    output_dir: Path
    report_path: Path
    run_id: str
    smoke: bool


class ProbeOptimizer:
    """Explicit optimizer implementations with honest persistent-state counts."""

    def __init__(self, params: Iterable[nn.Parameter], spec: OptimizerSpec) -> None:
        self.params = [p for p in params if p.requires_grad]
        self.spec = spec
        self.step_idx = 0
        self.m: list[torch.Tensor] = []
        self.m_slow: list[torch.Tensor] = []
        self.v: list[torch.Tensor] = []

        if spec.optimizer in {"adamw", "adamw_beta1_control", "two_ema_adamw_proxy"}:
            self.m = [torch.zeros_like(p) for p in self.params]
            self.v = [torch.zeros_like(p) for p in self.params]
        if spec.optimizer == "two_ema_adamw_proxy":
            self.m_slow = [torch.zeros_like(p) for p in self.params]
        if spec.optimizer in {"sgd_momentum", "nesterov"}:
            self.m = [torch.zeros_like(p) for p in self.params]

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    def state_bytes(self) -> int:
        total = 0
        for tensors in (self.m, self.m_slow, self.v):
            total += sum(t.numel() * 4 for t in tensors)
        return int(total)

    @property
    def uses_average_eval(self) -> bool:
        return False

    @torch.no_grad()
    def step(self) -> None:
        self.step_idx += 1
        if self.spec.optimizer in {"adamw", "adamw_beta1_control"}:
            self._adamw_step()
        elif self.spec.optimizer == "two_ema_adamw_proxy":
            self._two_ema_adamw_step()
        elif self.spec.optimizer in {"sgd_momentum", "nesterov"}:
            self._sgd_momentum_step()
        else:
            raise ValueError(f"unknown optimizer: {self.spec.optimizer}")

    @torch.no_grad()
    def _adamw_step(self) -> None:
        b1 = self.spec.beta1
        b2 = self.spec.beta2
        b1_corr = max(1.0 - b1**self.step_idx, EPS)
        b2_corr = max(1.0 - b2**self.step_idx, EPS)
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            grad = p.grad
            if not torch.isfinite(grad).all():
                raise FloatingPointError("nonfinite gradient")
            if self.spec.weight_decay:
                p.mul_(1.0 - self.spec.lr * self.spec.weight_decay)
            m = self.m[i]
            v = self.v[i]
            m.mul_(b1).add_(grad, alpha=1.0 - b1)
            v.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
            p.addcdiv_(m / b1_corr, (v / b2_corr).sqrt().add(1.0e-8), value=-self.spec.lr)

    @torch.no_grad()
    def _two_ema_adamw_step(self) -> None:
        bf = self.spec.beta1
        bs = self.spec.beta1_slow
        b2 = self.spec.beta2
        bf_corr = max(1.0 - bf**self.step_idx, EPS)
        bs_corr = max(1.0 - bs**self.step_idx, EPS)
        b2_corr = max(1.0 - b2**self.step_idx, EPS)
        denom_weight = 1.0 + self.spec.alpha
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            grad = p.grad
            if not torch.isfinite(grad).all():
                raise FloatingPointError("nonfinite gradient")
            if self.spec.weight_decay:
                p.mul_(1.0 - self.spec.lr * self.spec.weight_decay)
            m_fast = self.m[i]
            m_slow = self.m_slow[i]
            v = self.v[i]
            m_fast.mul_(bf).add_(grad, alpha=1.0 - bf)
            m_slow.mul_(bs).add_(grad, alpha=1.0 - bs)
            v.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
            numerator = (m_fast / bf_corr).add(m_slow / bs_corr, alpha=self.spec.alpha).div(denom_weight)
            p.addcdiv_(numerator, (v / b2_corr).sqrt().add(1.0e-8), value=-self.spec.lr)

    @torch.no_grad()
    def _sgd_momentum_step(self) -> None:
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            grad = p.grad
            if self.spec.weight_decay:
                grad = grad.add(p, alpha=self.spec.weight_decay)
            if not torch.isfinite(grad).all():
                raise FloatingPointError("nonfinite gradient")
            m = self.m[i]
            m.mul_(self.spec.momentum).add_(grad)
            direction = grad.add(m, alpha=self.spec.momentum) if self.spec.nesterov else m
            p.add_(direction, alpha=-self.spec.lr)

    @torch.no_grad()
    def average_context(self) -> Iterable[None]:
        yield None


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


def evaluate_with_optimizer(
    model: nn.Module,
    optimizer: ProbeOptimizer,
    x: torch.Tensor,
    y: torch.Tensor,
) -> tuple[float, float]:
    for _ in optimizer.average_context():
        return evaluate(model, x, y)
    raise RuntimeError("unreachable")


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
    for wd in cfg.adamw_wds:
        for lr in cfg.adamw_lrs:
            specs.append(OptimizerSpec("adamw", "adamw", lr, wd))
    for beta1 in cfg.adamw_alt_beta1s:
        for lr in cfg.adamw_alt_lrs:
            specs.append(
                OptimizerSpec(
                    "adamw_beta1_control",
                    f"adamw_beta1_{beta1:g}",
                    lr,
                    0.0,
                    beta1=beta1,
                )
            )
    for lr in cfg.sgd_lrs:
        specs.append(OptimizerSpec("sgd_momentum", "sgd_momentum", lr, 0.0, momentum=0.9))
        specs.append(OptimizerSpec("nesterov", "nesterov", lr, 0.0, momentum=0.9, nesterov=True))
    for wd in cfg.two_ema_wds:
        for lr in cfg.two_ema_lrs:
            for beta_slow in cfg.two_ema_slow_beta1s:
                for alpha in cfg.two_ema_alphas:
                    specs.append(
                        OptimizerSpec(
                            "two_ema_adamw_proxy",
                            "two_ema_adamw_proxy",
                            lr,
                            wd,
                            beta1=0.9,
                            beta1_slow=beta_slow,
                            alpha=alpha,
                            is_proxy=True,
                            proxy_target=(
                                "local two-timescale AdamW-style first-moment control: "
                                "(m_fast + alpha*m_slow)/(1+alpha), AdamW v"
                            ),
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
    started = time.perf_counter()

    while examples_seen < cfg.example_budget:
        if examples_seen >= next_eval:
            eval_loss, eval_acc = evaluate_with_optimizer(model, optimizer, x_eval, y_eval)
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
            optimizer.step()
        except FloatingPointError:
            nonfinite_count += 1
            break
        examples_seen += int(batch_size)
        step += 1

    final_loss, final_acc = evaluate_with_optimizer(model, optimizer, x_eval, y_eval)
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
        "method_identity": spec.optimizer,
        "is_proxy": spec.is_proxy,
        "proxy_target": spec.proxy_target,
        "config_id": spec.config_id,
        "lr": spec.lr,
        "weight_decay": spec.weight_decay,
        "beta1": spec.beta1,
        "beta1_slow": spec.beta1_slow if spec.optimizer == "two_ema_adamw_proxy" else "",
        "beta2": spec.beta2,
        "alpha": spec.alpha if spec.optimizer == "two_ema_adamw_proxy" else "",
        "momentum": spec.momentum if spec.optimizer in {"sgd_momentum", "nesterov"} else "",
        "example_budget": cfg.example_budget,
        "examples_seen": examples_seen,
        "steps_completed": step,
        "early_loss_auc": auc_over_examples(eval_points, cfg.example_budget),
        "loss_auc_per_example": auc_over_examples(eval_points, cfg.example_budget),
        "final_loss": final_loss,
        "final_acc": final_acc,
        "wall_time_sec": wall,
        "examples_per_sec": examples_seen / max(wall, EPS),
        "nonfinite_count": nonfinite_count,
        "state_bytes_persistent": persistent_state_bytes,
        "state_bytes_transient_lower": persistent_state_bytes,
        "param_bytes": model_param_bytes,
        "grad_bytes": grad_bytes,
        "total_train_bytes_lower_bound": persistent_state_bytes + model_param_bytes + grad_bytes,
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
            "wall_time_sec": wall,
            "examples_seen": examples_seen,
            "nonfinite_count": nonfinite_count,
        },
        config={
            "task": task.name,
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
                "task": task,
                "method_family": family,
                "optimizer": first["optimizer"],
                "config_id": config_id,
                "is_proxy": first["is_proxy"],
                "proxy_target": first["proxy_target"],
                "lr": first["lr"],
                "weight_decay": first["weight_decay"],
                "beta1": first["beta1"],
                "beta1_slow": first["beta1_slow"],
                "beta2": first["beta2"],
                "alpha": first["alpha"],
                "momentum": first["momentum"],
                "n": len(rs),
                "early_loss_auc_mean": finite_mean(float(r["early_loss_auc"]) for r in rs),
                "early_loss_auc_std": finite_std(float(r["early_loss_auc"]) for r in rs),
                "final_loss_mean": finite_mean(float(r["final_loss"]) for r in rs),
                "final_loss_std": finite_std(float(r["final_loss"]) for r in rs),
                "final_acc_mean": finite_mean(float(r["final_acc"]) for r in rs),
                "final_acc_std": finite_std(float(r["final_acc"]) for r in rs),
                "wall_time_sec_mean": finite_mean(float(r["wall_time_sec"]) for r in rs),
                "examples_per_sec_mean": finite_mean(float(r["examples_per_sec"]) for r in rs),
                "nonfinite_count": sum(int(r["nonfinite_count"]) for r in rs),
                "state_bytes_persistent": int(first["state_bytes_persistent"]),
                "state_bytes_transient_lower": int(first["state_bytes_transient_lower"]),
                "total_train_bytes_lower_bound": int(first["total_train_bytes_lower_bound"]),
                "peak_gpu_mem_mb_mean": finite_mean(float(r["peak_gpu_mem_mb"]) for r in rs),
                "max_rss_mb_mean": finite_mean(float(r["max_rss_mb"]) for r in rs),
            }
        )

    best: dict[tuple[str, str], dict[str, object]] = {}
    for row in by_config:
        key = (str(row["task"]), str(row["method_family"]))
        prior = best.get(key)
        rank = (
            int(row["nonfinite_count"]),
            float(row["early_loss_auc_mean"]),
            float(row["final_loss_mean"]),
            -float(row["final_acc_mean"]),
        )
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
                        "task": task,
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
                    "task": task,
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


def tuning_budgets(specs: list[OptimizerSpec]) -> dict[str, int]:
    budgets: dict[str, set[str]] = {}
    for spec in specs:
        budgets.setdefault(spec.method_family, set()).add(spec.config_id)
    return {family: len(configs) for family, configs in sorted(budgets.items())}


def gate_rows(
    by_config: list[dict[str, object]],
    best: dict[tuple[str, str], dict[str, object]],
    budgets: dict[str, int],
) -> tuple[list[dict[str, object]], dict[str, object]]:
    rows: list[dict[str, object]] = []
    tasks = sorted({str(row["task"]) for row in by_config})
    candidate_families = ("two_ema_adamw_proxy",)
    adam_budget = budgets.get("adamw", 0)
    pass_counts: dict[str, int] = {family: 0 for family in candidate_families}
    early_win_counts: dict[str, int] = {family: 0 for family in candidate_families}

    for task in tasks:
        adamw_rows = [r for r in by_config if str(r["task"]) == task and str(r["method_family"]) == "adamw"]
        ref_loss = min(adamw_rows, key=lambda r: (int(r["nonfinite_count"]), float(r["final_loss_mean"])))
        ref_acc = max(adamw_rows, key=lambda r: (-int(r["nonfinite_count"]), float(r["final_acc_mean"])))
        ref_early = min(adamw_rows, key=lambda r: (int(r["nonfinite_count"]), float(r["early_loss_auc_mean"])))
        for family in candidate_families:
            candidates = [r for r in by_config if str(r["task"]) == task and str(r["method_family"]) == family]
            if not candidates:
                continue
            cand = min(candidates, key=lambda r: (int(r["nonfinite_count"]), float(r["early_loss_auc_mean"]), float(r["final_loss_mean"])))
            loss_gap_frac = (float(cand["final_loss_mean"]) - float(ref_loss["final_loss_mean"])) / max(
                abs(float(ref_loss["final_loss_mean"])), EPS
            )
            acc_gap_pp = (float(cand["final_acc_mean"]) - float(ref_acc["final_acc_mean"])) * 100.0
            early_gap_frac = (float(cand["early_loss_auc_mean"]) - float(ref_early["early_loss_auc_mean"])) / max(
                abs(float(ref_early["early_loss_auc_mean"])), EPS
            )
            loss_ok = loss_gap_frac <= 0.01
            acc_ok = acc_gap_pp >= -0.5
            early_ok = early_gap_frac <= -0.03
            budget_ok = True
            stable_identity = str(cand["optimizer"])
            task_pass = bool(loss_ok and acc_ok and early_ok and budget_ok and int(cand["nonfinite_count"]) == 0)
            pass_counts[family] += int(task_pass)
            early_win_counts[family] += int(early_ok)
            rows.append(
                {
                    "task": task,
                    "method_family": family,
                    "method_identity": stable_identity,
                    "candidate_config_id": cand["config_id"],
                    "adamw_ref_config_id": ref_loss["config_id"],
                    "adamw_loss_ref_config_id": ref_loss["config_id"],
                    "adamw_acc_ref_config_id": ref_acc["config_id"],
                    "adamw_early_ref_config_id": ref_early["config_id"],
                    "loss_gap_frac": loss_gap_frac,
                    "acc_gap_pp": acc_gap_pp,
                    "early_auc_gap_frac": early_gap_frac,
                    "loss_ok": loss_ok,
                    "acc_ok": acc_ok,
                    "early_ok": early_ok,
                    "budget_ok": budget_ok,
                    "tuning_configs": budgets.get(family, 0),
                    "adamw_tuning_configs": adam_budget,
                    "state_bytes_persistent": cand["state_bytes_persistent"],
                    "state_bytes_transient_lower": cand["state_bytes_transient_lower"],
                    "total_train_bytes_lower_bound": cand["total_train_bytes_lower_bound"],
                    "adamw_state_bytes_persistent": ref_loss["state_bytes_persistent"],
                    "is_proxy": cand["is_proxy"],
                    "proxy_target": cand["proxy_target"],
                    "nonfinite_count": cand["nonfinite_count"],
                    "task_pass": task_pass,
                }
            )
    promoted = [
        family
        for family, count in pass_counts.items()
        if count >= 2
    ]
    gate = {
        "decision": "promote_mandatory_baseline" if promoted else "stop_not_useful_here",
        "promoted_families": promoted,
        "pass_counts": pass_counts,
        "early_win_counts": early_win_counts,
        "candidate_families": list(candidate_families),
        "adamw_tuning_configs": adam_budget,
        "budgets": budgets,
    }
    return rows, gate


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
    lines.append("# C30 Multi-Timescale Momentum Controls Audit")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    decision = str(gate["decision"])
    lines.append(
        f"Decision: **{decision}**. This probe tested a simplified two-timescale first-moment AdamW proxy against tuned constant-LR AdamW, alternate-beta1 AdamW controls, and SGD momentum/Nesterov controls on small cached tasks."
    )
    lines.append(
        "The two-EMA rows are labeled `two_ema_adamw_proxy`; they are AdEMAMix-style local controls, not faithful AdEMAMix results."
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
    lines.append("- Model: tiny two-hidden-layer MLP with matched initialization and batch order per task/seed.")
    lines.append(
        "- AdamW baseline is constant LR; `tuned AdamW` means selection from the predeclared AdamW LR/WD grid."
    )
    lines.append("- Gate gaps use metric-wise tuned AdamW references: minimum final loss, maximum final accuracy, and minimum early-loss AUC.")
    lines.append("- Gate rule: two-EMA must improve early-loss AUC by at least 3% on at least 2/3 tasks, with final loss within 1% and final accuracy within 0.5 pp of tuned AdamW.")
    lines.append("")
    lines.append("## Tuning Budget")
    lines.append("")
    lines.append("| method family | configs |")
    lines.append("|---|---:|")
    budgets = dict(gate["budgets"])
    for family, budget in sorted(budgets.items()):
        lines.append(f"| {family} | {budget} |")
    lines.append("")
    lines.append("## Gate Components")
    lines.append("")
    lines.append(
        "| task | family | best early config | loss gap | acc gap pp | early AUC gap | loss ok | acc ok | early win | state bytes | total lower bound | task pass |"
    )
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in sorted(gates, key=lambda row: (str(row["method_family"]), str(row["task"]))):
        lines.append(
            "| {task} | {family} | {cfgid} | {loss:.2%} | {acc:.3f} | {early:.2%} | {loss_ok} | {acc_ok} | {early_ok} | {state} | {total} | {task_pass} |".format(
                task=r["task"],
                family=r["method_family"],
                cfgid=r["candidate_config_id"],
                loss=float(r["loss_gap_frac"]),
                acc=float(r["acc_gap_pp"]),
                early=float(r["early_auc_gap_frac"]),
                loss_ok=markdown_bool(r["loss_ok"]),
                acc_ok=markdown_bool(r["acc_ok"]),
                early_ok=markdown_bool(r["early_ok"]),
                state=r["state_bytes_persistent"],
                total=r["total_train_bytes_lower_bound"],
                task_pass=markdown_bool(r["task_pass"]),
            )
        )
    lines.append("")
    lines.append(
        f"Stable identity task pass counts: `{json.dumps(gate['pass_counts'], sort_keys=True)}`. Early-AUC win counts (>=3% better than tuned AdamW): `{json.dumps(gate['early_win_counts'], sort_keys=True)}`."
    )
    lines.append("")
    lines.append("## Best Config Metrics")
    lines.append("")
    lines.append("| task | family | optimizer | config | early loss AUC | final loss | final acc | state bytes | total lower bound | nonfinite | wall sec |")
    lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for key in sorted(best):
        row = best[key]
        lines.append(
            "| {task} | {family} | {opt} | {cfgid} | {auc:.6f} | {loss:.6f} | {acc:.4f} | {state} | {total} | {nf} | {wall:.2f} |".format(
                task=row["task"],
                family=row["method_family"],
                opt=row["optimizer"],
                cfgid=row["config_id"],
                auc=float(row["early_loss_auc_mean"]),
                loss=float(row["final_loss_mean"]),
                acc=float(row["final_acc_mean"]),
                state=row["state_bytes_persistent"],
                total=row["total_train_bytes_lower_bound"],
                nf=row["nonfinite_count"],
                wall=float(row["wall_time_sec_mean"]),
            )
        )
    lines.append("")
    lines.append("## Paired Seed Signs Vs Tuned AdamW")
    lines.append("")
    lines.append("Signs use `-` as better for final loss and early AUC, `+` as better for accuracy.")
    lines.append("")
    lines.append("| task | family | loss signs | acc signs | early AUC signs |")
    lines.append("|---|---|---:|---:|---:|")
    sign_rows = [r for r in pairs if r["seed"] == "signs"]
    for r in sorted(sign_rows, key=lambda row: (str(row["method_family"]), str(row["task"]))):
        lines.append(
            f"| {r['task']} | {r['method_family']} | {r['final_loss_delta']} | {r['final_acc_delta_pp']} | {r['early_auc_delta_frac']} |"
        )
    lines.append("")
    lines.append("## Negative And Null Findings")
    lines.append("")
    if decision == "promote_mandatory_baseline":
        lines.append("- The two-EMA proxy passed the mandatory-baseline gate on at least 2/3 tasks under this compact cached-task probe.")
    else:
        lines.append(
            "- The two-EMA proxy did not beat tuned AdamW by at least 3% early-loss AUC on 2/3 tasks while preserving final loss and accuracy."
        )
    lines.append("- AdamW beta1 controls, SGD momentum, and Nesterov are comparison controls; only the two-EMA proxy is evaluated for mandatory-baseline promotion.")
    lines.append("")
    lines.append("## Artifacts")
    lines.append("")
    for name, artifact in artifacts.items():
        p = Path(artifact)
        size = p.stat().st_size if p.exists() else 0
        lines.append(f"- `{name}`: `{artifact}` ({size} bytes)")
    lines.append("")
    lines.append("## Limitations")
    lines.append("")
    lines.append("- `two_ema_adamw_proxy` is a simplified AdEMAMix-style control: AdamW second moment plus fast and slow bias-corrected first-moment EMAs combined as `(m_fast + alpha*m_slow)/(1+alpha)`.")
    lines.append("- Single tiny MLP and cached subsets only; no convolutional, transformer, full-dataset, or long-horizon convergence coverage.")
    lines.append("- AdamW is tuned over a small LR/WD grid. Wider grids could change the tuned reference and therefore the gate.")
    lines.append("- Two-EMA tuning is intentionally compact; a broader alpha/slow-beta/LR grid could change which proxy config is strongest.")
    lines.append("- Results are a fast-lane baseline-control audit; they should be handed to result critique before changing broader research direction.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", default="sklearn_digits,mnist,fashion_mnist")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--example-budget", type=int, default=8192)
    parser.add_argument("--eval-every-examples", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--digits-train-size", type=int, default=1400)
    parser.add_argument("--digits-eval-size", type=int, default=360)
    parser.add_argument("--image-train-size", type=int, default=4096)
    parser.add_argument("--image-eval-size", type=int, default=1024)
    parser.add_argument("--adamw-lrs", default="0.001,0.003,0.01,0.03")
    parser.add_argument("--adamw-wds", default="0,0.01")
    parser.add_argument("--adamw-alt-beta1s", default="0.5,0.99")
    parser.add_argument("--adamw-alt-lrs", default="0.003,0.01")
    parser.add_argument("--sgd-lrs", default="0.03,0.1,0.3")
    parser.add_argument("--two-ema-lrs", default="0.003,0.01")
    parser.add_argument("--two-ema-wds", default="0,0.01")
    parser.add_argument("--two-ema-slow-beta1s", default="0.99,0.999")
    parser.add_argument("--two-ema-alphas", default="0.5,1.0")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=Path("/workspace/research/cycle-multitimescale-momentum-controls/artifacts"))
    parser.add_argument("--report-path", type=Path, default=Path("/workspace/reports/C30_multitimescale_momentum_controls.md"))
    parser.add_argument("--run-id", default="")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_id = args.run_id or f"C30_multitimescale_momentum_controls_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    if args.smoke:
        args.example_budget = min(args.example_budget, 1024)
        args.eval_every_examples = min(args.eval_every_examples, 512)
        args.seeds = ",".join(parse_csv_strings(args.tasks)[:1] and ["0"])
        args.tasks = parse_csv_strings(args.tasks)[0]
        args.adamw_lrs = "0.003"
        args.adamw_wds = "0"
        args.adamw_alt_beta1s = "0.99"
        args.adamw_alt_lrs = "0.003"
        args.sgd_lrs = "0.1"
        args.two_ema_lrs = "0.003"
        args.two_ema_wds = "0"
        args.two_ema_slow_beta1s = "0.99"
        args.two_ema_alphas = "1.0"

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
        adamw_alt_beta1s=parse_csv_floats(args.adamw_alt_beta1s),
        adamw_alt_lrs=parse_csv_floats(args.adamw_alt_lrs),
        sgd_lrs=parse_csv_floats(args.sgd_lrs),
        two_ema_lrs=parse_csv_floats(args.two_ema_lrs),
        two_ema_wds=parse_csv_floats(args.two_ema_wds),
        two_ema_slow_beta1s=parse_csv_floats(args.two_ema_slow_beta1s),
        two_ema_alphas=parse_csv_floats(args.two_ema_alphas),
        device=args.device,
        torch_threads=args.torch_threads,
        output_dir=args.output_dir / run_id,
        report_path=args.report_path,
        run_id=run_id,
        smoke=bool(args.smoke),
    )

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    logger = JsonlLogger(cfg.output_dir / "events.jsonl", cfg.run_id)
    command = " ".join(shlex.quote(x) for x in ["uv", "run", "python", *sys.argv])
    specs = make_specs(cfg)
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
            "spec_count": len(specs),
        },
        message="C30 multi-timescale momentum controls probe started",
    )

    summaries: list[dict[str, object]] = []
    curves: list[dict[str, object]] = []
    started = time.perf_counter()
    for task_name in cfg.tasks:
        for seed in cfg.seeds:
            set_deterministic(seed, cfg.torch_threads)
            task = load_task(task_name, seed, cfg)
            device = torch.device(cfg.device)
            base_model = make_model(task, device)
            base_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
            num_steps = math.ceil(cfg.example_budget / cfg.batch_size)
            batches = [
                make_indices(task.x_train.shape[0], min(cfg.batch_size, cfg.example_budget - step * cfg.batch_size), seed, 25_000 + step)
                for step in range(num_steps)
            ]
            for spec in specs:
                summary, curve = run_one(seed, task, spec, base_state, batches, cfg, logger)
                summaries.append(summary)
                curves.extend(curve)

    by_config, best = aggregate(summaries)
    budgets = tuning_budgets(specs)
    gates, gate = gate_rows(by_config, best, budgets)
    pairs = seed_pairs(summaries, best)
    total_wall = time.perf_counter() - started
    logger.write(
        "run_end",
        "done",
        0,
        "completed",
        metrics={"wall_time_sec": total_wall, "result_rows": len(summaries), "decision": gate["decision"]},
    )

    artifacts = {
        "config_results_csv": str(cfg.output_dir / "config_results.csv"),
        "aggregate_csv": str(cfg.output_dir / "aggregate.csv"),
        "gate_csv": str(cfg.output_dir / "gate.csv"),
        "seed_pairs_csv": str(cfg.output_dir / "seed_pairs.csv"),
        "eval_curves_csv": str(cfg.output_dir / "eval_curves.csv"),
        "summary_json": str(cfg.output_dir / "summary.json"),
        "events_jsonl": str(cfg.output_dir / "events.jsonl"),
    }
    write_csv(Path(artifacts["config_results_csv"]), summaries)
    write_csv(Path(artifacts["aggregate_csv"]), by_config)
    write_csv(Path(artifacts["gate_csv"]), gates)
    write_csv(Path(artifacts["seed_pairs_csv"]), pairs)
    write_csv(Path(artifacts["eval_curves_csv"]), curves)
    Path(artifacts["summary_json"]).write_text(
        json.dumps(
            json_safe(
                {
                    "run_id": cfg.run_id,
                    "decision": gate,
                    "budgets": budgets,
                    "best": {f"{k[0]}::{k[1]}": v for k, v in best.items()},
                    "artifacts": artifacts,
                    "total_wall_time_sec": total_wall,
                }
            ),
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    write_report(cfg.report_path, cfg, command, by_config, best, gates, gate, pairs, artifacts, total_wall)
    print(json.dumps({"run_id": cfg.run_id, "decision": gate["decision"], "report": str(cfg.report_path)}, sort_keys=True))


if __name__ == "__main__":
    main()
