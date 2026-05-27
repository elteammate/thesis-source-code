#!/usr/bin/env python3
"""C34 Muon Newton-Schulz cost/quality audit.

This is a bounded local probe, not a faithful production Muon benchmark. It
compares tuned AdamW and momentum controls against Muon-style matrix momentum
updates with configurable Newton-Schulz steps/cadence plus a tiny exact-polar
control when enabled.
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
EPS = 1.0e-12


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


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
            f.write(json.dumps(row, sort_keys=True) + "\n")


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
    lr: float
    beta1: float = 0.9
    beta2: float = 0.999
    weight_decay: float = 0.01
    eps: float = 1.0e-8
    ns_steps: int = 0
    cadence: int = 1
    exact_polar: bool = False

    @property
    def config_id(self) -> str:
        bits = [self.optimizer, f"lr{self.lr:g}", f"wd{self.weight_decay:g}"]
        if self.optimizer.startswith("muon"):
            bits.extend([f"ns{self.ns_steps}", f"cad{self.cadence}"])
        return "_".join(bits)


@dataclass(frozen=True)
class Config:
    seeds: tuple[int, ...]
    tasks: tuple[str, ...]
    steps: int
    early_steps: int
    eval_every: int
    batch_size: int
    digits_train_size: int
    digits_eval_size: int
    image_train_size: int
    image_eval_size: int
    device: str
    torch_threads: int
    output_dir: Path
    report_path: Path
    run_id: str
    include_exact_polar: bool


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


class AuditOptimizer:
    """Small optimizer collection with explicit state and Muon cost counters."""

    def __init__(self, named_params: Iterable[tuple[str, nn.Parameter]], spec: OptimizerSpec) -> None:
        self.named_params = [(name, p) for name, p in named_params if p.requires_grad]
        self.spec = spec
        self.step_idx = 0
        self.state: dict[str, dict[str, torch.Tensor]] = {}
        self.ns_step_count = 0
        self.polar_apply_count = 0
        self.matmul_proxy_ops = 0
        self.last_orthogonality_errors: list[float] = []
        self.last_refresh_count = 0
        for name, p in self.named_params:
            st: dict[str, torch.Tensor] = {}
            if spec.optimizer == "adamw":
                st["m"] = torch.zeros_like(p)
                st["v"] = torch.zeros_like(p)
            elif spec.optimizer in {"sgd_momentum", "nesterov"}:
                st["m"] = torch.zeros_like(p)
            elif spec.optimizer.startswith("muon"):
                st["m"] = torch.zeros_like(p)
                if self.is_matrix_param(p):
                    st["q"] = torch.zeros_like(p)
            else:
                raise ValueError(f"unknown optimizer: {spec.optimizer}")
            self.state[name] = st

    @staticmethod
    def is_matrix_param(p: torch.Tensor) -> bool:
        return p.ndim == 2 and min(p.shape) >= 2

    def zero_grad(self, set_to_none: bool = True) -> None:
        for _, p in self.named_params:
            p.grad = None if set_to_none else torch.zeros_like(p)

    def persistent_state_bytes(self) -> int:
        return int(
            sum(t.numel() * t.element_size() for st in self.state.values() for t in st.values() if torch.is_tensor(t))
        )

    def transient_workspace_bytes_upper(self) -> int:
        param_bytes = sum(p.numel() * p.element_size() for _, p in self.named_params)
        if self.spec.optimizer == "adamw":
            return int(2 * param_bytes)
        if self.spec.optimizer in {"sgd_momentum", "nesterov"}:
            return int(param_bytes)
        if self.spec.optimizer.startswith("muon"):
            max_matrix = max((p.numel() * p.element_size() for _, p in self.named_params if self.is_matrix_param(p)), default=0)
            return int(param_bytes + 3 * max_matrix)
        return int(param_bytes)

    @torch.no_grad()
    def step(self) -> None:
        self.step_idx += 1
        self.last_orthogonality_errors = []
        self.last_refresh_count = 0
        for name, p in self.named_params:
            if p.grad is None:
                continue
            grad = p.grad
            if self.spec.weight_decay:
                p.mul_(1.0 - self.spec.lr * self.spec.weight_decay)
            if self.spec.optimizer == "adamw":
                self._adamw_step(p, grad, self.state[name])
            elif self.spec.optimizer in {"sgd_momentum", "nesterov"}:
                self._momentum_step(p, grad, self.state[name], nesterov=(self.spec.optimizer == "nesterov"))
            elif self.spec.optimizer.startswith("muon"):
                self._muon_step(p, grad, self.state[name])
            else:
                raise ValueError(f"unknown optimizer: {self.spec.optimizer}")

    def _adamw_step(self, p: torch.Tensor, grad: torch.Tensor, st: dict[str, torch.Tensor]) -> None:
        m, v = st["m"], st["v"]
        b1, b2 = self.spec.beta1, self.spec.beta2
        m.mul_(b1).add_(grad, alpha=1.0 - b1)
        v.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
        m_hat = m / max(1.0 - b1**self.step_idx, EPS)
        v_hat = v / max(1.0 - b2**self.step_idx, EPS)
        p.addcdiv_(m_hat, v_hat.sqrt().add_(self.spec.eps), value=-self.spec.lr)

    def _momentum_step(self, p: torch.Tensor, grad: torch.Tensor, st: dict[str, torch.Tensor], nesterov: bool) -> None:
        m = st["m"]
        m.mul_(self.spec.beta1).add_(grad)
        direction = grad.add(m, alpha=self.spec.beta1) if nesterov else m
        p.add_(direction, alpha=-self.spec.lr)

    def _muon_step(self, p: torch.Tensor, grad: torch.Tensor, st: dict[str, torch.Tensor]) -> None:
        m = st["m"]
        m.mul_(self.spec.beta1).add_(grad)
        if self.is_matrix_param(p):
            should_refresh = (self.step_idx - 1) % max(self.spec.cadence, 1) == 0
            if should_refresh:
                q = self.polar_factor(m)
                st["q"].copy_(q)
                self.last_refresh_count += 1
            direction = st["q"]
            self.last_orthogonality_errors.append(orthogonality_error(direction))
            p.add_(direction, alpha=-self.spec.lr)
        else:
            p.add_(m, alpha=-self.spec.lr)

    def polar_factor(self, x: torch.Tensor) -> torch.Tensor:
        self.polar_apply_count += 1
        rows, cols = int(x.shape[0]), int(x.shape[1])
        r, c = min(rows, cols), max(rows, cols)
        if self.spec.exact_polar:
            self.matmul_proxy_ops += int(4 * r * r * c + 8 * r * r * r)
            u, _, vh = torch.linalg.svd(x, full_matrices=False)
            return u @ vh
        self.ns_step_count += int(self.spec.ns_steps)
        self.matmul_proxy_ops += int(self.spec.ns_steps * (2 * r * r * c + r * r * r))
        return zeropower_newton_schulz(x, self.spec.ns_steps)


def zeropower_newton_schulz(g: torch.Tensor, steps: int) -> torch.Tensor:
    if steps <= 0:
        return g / torch.linalg.vector_norm(g).clamp_min(EPS)
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.float()
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    x = x / torch.linalg.matrix_norm(x).clamp_min(EPS)
    for _ in range(steps):
        aa = x @ x.T
        bb = b * aa + c * (aa @ aa)
        x = a * x + bb @ x
    if transposed:
        x = x.T
    return x.to(dtype=g.dtype)


def orthogonality_error(q: torch.Tensor) -> float:
    if q.numel() == 0:
        return float("nan")
    if q.shape[0] >= q.shape[1]:
        eye = torch.eye(q.shape[1], dtype=q.dtype, device=q.device)
        err = q.T @ q - eye
        denom = math.sqrt(q.shape[1])
    else:
        eye = torch.eye(q.shape[0], dtype=q.dtype, device=q.device)
        err = q @ q.T - eye
        denom = math.sqrt(q.shape[0])
    return float((torch.linalg.matrix_norm(err) / max(denom, 1.0)).item())


def set_deterministic(seed: int, torch_threads: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(torch_threads)


def parse_seeds(text: str) -> tuple[int, ...]:
    seeds = tuple(int(part.strip()) for part in text.split(",") if part.strip())
    if not seeds:
        raise ValueError("at least one seed is required")
    return seeds


def finite_mean(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.mean(vals)) if vals else float("nan")


def finite_std(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.std(vals)) if vals else float("nan")


def auc_mean(points: list[tuple[int, float]], max_step: int) -> float:
    kept = [(s, v) for s, v in points if s <= max_step and math.isfinite(v)]
    if not kept:
        return float("nan")
    if len(kept) == 1:
        return float(kept[0][1])
    xs = np.asarray([s for s, _ in kept], dtype=np.float64)
    ys = np.asarray([v for _, v in kept], dtype=np.float64)
    return float(np.trapezoid(ys, xs) / max(float(xs[-1] - xs[0]), 1.0))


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


def load_digits_task(seed: int, cfg: Config) -> TaskData:
    digits = load_digits()
    x = torch.tensor(digits.images, dtype=torch.float32).div_(16.0)
    y = torch.tensor(digits.target, dtype=torch.long)
    all_idx = np.arange(len(y))
    eval_n = min(cfg.digits_eval_size, max(1, len(y) // 5))
    train_n = min(cfg.digits_train_size, len(y) - eval_n)
    train_idx, eval_idx = train_test_split(
        all_idx,
        train_size=train_n,
        test_size=eval_n,
        stratify=y.numpy(),
        random_state=seed,
    )
    return TaskData(
        "sklearn_digits",
        64,
        96,
        x[train_idx],
        y[train_idx],
        x[eval_idx],
        y[eval_idx],
        "sklearn.datasets.load_digits",
    )


def load_task(task_name: str, seed: int, cfg: Config) -> TaskData:
    if task_name == "sklearn_digits":
        return load_digits_task(seed, cfg)
    if task_name == "mnist":
        return load_hf_image_task("mnist", Path("/data/vision/mnist"), seed, cfg)
    if task_name == "fashion_mnist":
        return load_hf_image_task("fashion_mnist", Path("/data/vision/fashion_mnist"), seed, cfg)
    raise ValueError(f"unknown task: {task_name}")


def make_batches(num_examples: int, steps: int, batch_size: int, seed: int, salt: int) -> list[torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed + salt)
    return [torch.randint(0, num_examples, (batch_size,), generator=gen) for _ in range(steps)]


def evaluate(model: nn.Module, x: torch.Tensor, y: torch.Tensor, batch_size: int = 2048) -> tuple[float, float]:
    model.eval()
    loss_sum = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for start in range(0, x.shape[0], batch_size):
            xb = x[start : start + batch_size]
            yb = y[start : start + batch_size]
            logits = model(xb)
            loss_sum += float(F.cross_entropy(logits, yb, reduction="sum").item())
            correct += int((logits.argmax(dim=1) == yb).sum().item())
            total += int(yb.numel())
    return float(loss_sum / max(total, 1)), float(correct / max(total, 1))


def make_specs(include_exact_polar: bool) -> list[OptimizerSpec]:
    specs: list[OptimizerSpec] = []
    for lr in (0.001, 0.003, 0.01):
        specs.append(OptimizerSpec("adamw", lr=lr, beta1=0.9, beta2=0.999, weight_decay=0.01))
    for opt in ("sgd_momentum", "nesterov"):
        for lr in (0.03, 0.1, 0.3):
            specs.append(OptimizerSpec(opt, lr=lr, beta1=0.9, weight_decay=0.01))
    for opt, ns_steps, cadence in (
        ("muon_ns5", 5, 1),
        ("muon_ns3", 3, 1),
        ("muon_ns1", 1, 1),
        ("muon_ns5_cadence4", 5, 4),
    ):
        for lr in (0.003, 0.01, 0.03):
            specs.append(OptimizerSpec(opt, lr=lr, beta1=0.9, weight_decay=0.01, ns_steps=ns_steps, cadence=cadence))
    if include_exact_polar:
        for lr in (0.003, 0.01, 0.03):
            specs.append(OptimizerSpec("muon_svd_exact", lr=lr, beta1=0.9, weight_decay=0.01, exact_polar=True))
    return specs


def param_bytes(model: nn.Module) -> int:
    return int(sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad))


def cuda_peak_gb(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    return float(torch.cuda.max_memory_allocated(device) / (1024**3))


def run_one(
    seed: int,
    task: TaskData,
    spec: OptimizerSpec,
    base_state: dict[str, torch.Tensor],
    batches: list[torch.Tensor],
    cfg: Config,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    set_deterministic(seed, cfg.torch_threads)
    device = torch.device(cfg.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = TinyMLP(task.in_dim, task.hidden).to(device)
    model.load_state_dict({k: v.clone().to(device) for k, v in base_state.items()})
    optimizer = AuditOptimizer(model.named_parameters(), spec)
    x_train = task.x_train.to(device)
    y_train = task.y_train.to(device)
    x_eval = task.x_eval.to(device)
    y_eval = task.y_eval.to(device)

    curve: list[tuple[int, float]] = []
    step_rows: list[dict[str, object]] = []
    nonfinite = False
    started = time.perf_counter()
    initial_loss, initial_acc = evaluate(model, x_eval, y_eval)
    curve.append((0, initial_loss))
    final_loss, final_acc = initial_loss, initial_acc

    for step in range(1, cfg.steps + 1):
        idx = batches[step - 1].to(device)
        xb = x_train[idx]
        yb = y_train[idx]
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(xb)
        train_loss = F.cross_entropy(logits, yb)
        if not torch.isfinite(train_loss):
            nonfinite = True
            break
        train_loss.backward()
        optimizer.step()
        if step % cfg.eval_every == 0 or step == cfg.steps:
            final_loss, final_acc = evaluate(model, x_eval, y_eval)
            if not math.isfinite(final_loss):
                nonfinite = True
            curve.append((step, final_loss))
            step_rows.append(
                {
                    "task": task.name,
                    "seed": seed,
                    "optimizer": spec.optimizer,
                    "config_id": spec.config_id,
                    "lr": spec.lr,
                    "step": step,
                    "train_loss": float(train_loss.item()),
                    "eval_loss": final_loss,
                    "eval_acc": final_acc,
                    "wall_time_sec": time.perf_counter() - started,
                    "ns_step_count": optimizer.ns_step_count,
                    "polar_apply_count": optimizer.polar_apply_count,
                    "ns_refresh_count_last_step": optimizer.last_refresh_count,
                    "orthogonality_error_mean": finite_mean(optimizer.last_orthogonality_errors),
                    "matmul_proxy_ops": optimizer.matmul_proxy_ops,
                    "nonfinite": nonfinite,
                }
            )
            if nonfinite:
                break

    elapsed = time.perf_counter() - started
    row = {
        "run_id": cfg.run_id,
        "task": task.name,
        "task_source": task.source,
        "seed": seed,
        "optimizer": spec.optimizer,
        "method_family": method_family(spec.optimizer),
        "is_proxy": spec.optimizer.startswith("muon"),
        "config_id": spec.config_id,
        "lr": spec.lr,
        "beta1": spec.beta1,
        "beta2": spec.beta2,
        "weight_decay": spec.weight_decay,
        "ns_steps": spec.ns_steps,
        "cadence": spec.cadence,
        "exact_polar": spec.exact_polar,
        "initial_loss": initial_loss,
        "initial_acc": initial_acc,
        "early_loss_auc": auc_mean(curve, cfg.early_steps),
        "full_loss_auc": auc_mean(curve, cfg.steps),
        "final_loss": final_loss,
        "final_acc": final_acc,
        "steps_completed": max((int(r["step"]) for r in step_rows), default=0),
        "wall_time_sec": elapsed,
        "ns_step_count": optimizer.ns_step_count,
        "polar_apply_count": optimizer.polar_apply_count,
        "matmul_proxy_ops": optimizer.matmul_proxy_ops,
        "state_bytes_persistent": optimizer.persistent_state_bytes(),
        "state_bytes_transient_upper": optimizer.transient_workspace_bytes_upper(),
        "param_bytes": param_bytes(model),
        "grad_bytes": param_bytes(model),
        "total_memory_lower_bound_bytes": param_bytes(model) * 2 + optimizer.persistent_state_bytes(),
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "peak_cuda_gb": cuda_peak_gb(device),
        "orthogonality_error_mean": finite_mean(float(r["orthogonality_error_mean"]) for r in step_rows),
        "nonfinite": nonfinite,
    }
    return row, step_rows


def method_family(name: str) -> str:
    if name == "adamw":
        return "adamw"
    if name in {"sgd_momentum", "nesterov"}:
        return "momentum"
    if name.startswith("muon"):
        return "muon_like"
    return name


def task_salt(name: str) -> int:
    return sum((idx + 1) * ord(ch) for idx, ch in enumerate(name)) % 10_000


def aggregate(seed_rows: list[dict[str, object]]) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]], dict[str, object]]:
    groups: dict[tuple[str, str, str], list[dict[str, object]]] = {}
    for row in seed_rows:
        groups.setdefault((str(row["task"]), str(row["optimizer"]), str(row["config_id"])), []).append(row)

    config_means: list[dict[str, object]] = []
    for (task, optimizer, config_id), rows in sorted(groups.items()):
        config_means.append(
            {
                "task": task,
                "optimizer": optimizer,
                "config_id": config_id,
                "n": len(rows),
                "lr": rows[0]["lr"],
                "ns_steps": rows[0]["ns_steps"],
                "cadence": rows[0]["cadence"],
                "exact_polar": rows[0]["exact_polar"],
                "early_loss_auc_mean": finite_mean(float(r["early_loss_auc"]) for r in rows),
                "early_loss_auc_std": finite_std(float(r["early_loss_auc"]) for r in rows),
                "final_loss_mean": finite_mean(float(r["final_loss"]) for r in rows),
                "final_loss_std": finite_std(float(r["final_loss"]) for r in rows),
                "final_acc_mean": finite_mean(float(r["final_acc"]) for r in rows),
                "final_acc_std": finite_std(float(r["final_acc"]) for r in rows),
                "wall_time_sec_mean": finite_mean(float(r["wall_time_sec"]) for r in rows),
                "ns_step_count_mean": finite_mean(float(r["ns_step_count"]) for r in rows),
                "polar_apply_count_mean": finite_mean(float(r["polar_apply_count"]) for r in rows),
                "matmul_proxy_ops_mean": finite_mean(float(r["matmul_proxy_ops"]) for r in rows),
                "state_bytes_persistent": rows[0]["state_bytes_persistent"],
                "state_bytes_transient_upper": rows[0]["state_bytes_transient_upper"],
                "total_memory_lower_bound_bytes": rows[0]["total_memory_lower_bound_bytes"],
                "peak_rss_mb_mean": finite_mean(float(r["peak_rss_mb"]) for r in rows),
                "peak_cuda_gb_mean": finite_mean(float(r["peak_cuda_gb"]) for r in rows),
                "orthogonality_error_mean": finite_mean(float(r["orthogonality_error_mean"]) for r in rows),
                "nonfinite_count": sum(bool(r["nonfinite"]) for r in rows),
            }
        )

    best: list[dict[str, object]] = []
    for task in sorted({str(r["task"]) for r in config_means}):
        for optimizer in sorted({str(r["optimizer"]) for r in config_means if str(r["task"]) == task}):
            candidates = [r for r in config_means if r["task"] == task and r["optimizer"] == optimizer and int(r["nonfinite_count"]) == 0]
            if not candidates:
                candidates = [r for r in config_means if r["task"] == task and r["optimizer"] == optimizer]
            best_auc = min(candidates, key=lambda r: float(r["early_loss_auc_mean"]))
            best_loss = min(candidates, key=lambda r: float(r["final_loss_mean"]))
            best_acc = max(candidates, key=lambda r: float(r["final_acc_mean"]))
            best.append(
                {
                    "task": task,
                    "optimizer": optimizer,
                    "best_auc_config_id": best_auc["config_id"],
                    "best_auc_lr": best_auc["lr"],
                    "best_early_loss_auc_mean": best_auc["early_loss_auc_mean"],
                    "best_auc_final_loss_mean": best_auc["final_loss_mean"],
                    "best_auc_final_acc_mean": best_auc["final_acc_mean"],
                    "best_loss_config_id": best_loss["config_id"],
                    "best_final_loss_mean": best_loss["final_loss_mean"],
                    "best_loss_early_loss_auc_mean": best_loss["early_loss_auc_mean"],
                    "best_loss_final_acc_mean": best_loss["final_acc_mean"],
                    "best_acc_config_id": best_acc["config_id"],
                    "best_final_acc_mean": best_acc["final_acc_mean"],
                    "best_acc_final_loss_mean": best_acc["final_loss_mean"],
                    "best_wall_time_sec_mean": best_auc["wall_time_sec_mean"],
                    "best_ns_step_count_mean": best_auc["ns_step_count_mean"],
                    "best_polar_apply_count_mean": best_auc["polar_apply_count_mean"],
                    "best_matmul_proxy_ops_mean": best_auc["matmul_proxy_ops_mean"],
                    "state_bytes_persistent": best_auc["state_bytes_persistent"],
                    "state_bytes_transient_upper": best_auc["state_bytes_transient_upper"],
                }
            )

    seed_pairs = paired_seed_deltas(seed_rows, config_means)
    gate = gate_decision(config_means, seed_pairs)
    return config_means, best, seed_pairs, gate


def paired_seed_deltas(seed_rows: list[dict[str, object]], config_means: list[dict[str, object]]) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    best_by_task_opt: dict[tuple[str, str], str] = {}
    for task in sorted({str(r["task"]) for r in config_means}):
        for optimizer in sorted({str(r["optimizer"]) for r in config_means if str(r["task"]) == task}):
            rows = [r for r in config_means if r["task"] == task and r["optimizer"] == optimizer and int(r["nonfinite_count"]) == 0]
            if rows:
                best = min(rows, key=lambda r: float(r["early_loss_auc_mean"]))
                best_by_task_opt[(task, optimizer)] = str(best["config_id"])
    lookup = {(str(r["task"]), str(r["config_id"]), int(r["seed"])): r for r in seed_rows}
    for task in sorted({k[0] for k in best_by_task_opt}):
        adam_cfg = best_by_task_opt.get((task, "adamw"))
        muon_full_cfg = best_by_task_opt.get((task, "muon_ns5"))
        if adam_cfg is None:
            continue
        for optimizer in sorted({opt for t, opt in best_by_task_opt if t == task and opt != "adamw"}):
            cfg_id = best_by_task_opt[(task, optimizer)]
            seeds = sorted(
                set(seed for (t, c, seed) in lookup if t == task and c == cfg_id)
                & set(seed for (t, c, seed) in lookup if t == task and c == adam_cfg)
            )
            loss_signs = []
            acc_signs = []
            auc_signs = []
            for seed in seeds:
                cand = lookup[(task, cfg_id, seed)]
                ref = lookup[(task, adam_cfg, seed)]
                d_loss = float(cand["final_loss"]) - float(ref["final_loss"])
                d_acc = float(cand["final_acc"]) - float(ref["final_acc"])
                d_auc = float(cand["early_loss_auc"]) - float(ref["early_loss_auc"])
                loss_signs.append(sign_char(-d_loss))
                acc_signs.append(sign_char(d_acc))
                auc_signs.append(sign_char(-d_auc))
            out.append(
                {
                    "task": task,
                    "optimizer": optimizer,
                    "config_id": cfg_id,
                    "adamw_ref_config_id": adam_cfg,
                    "muon_full_ref_config_id": muon_full_cfg or "",
                    "n": len(seeds),
                    "loss_signs_vs_adamw": "".join(loss_signs),
                    "acc_signs_vs_adamw": "".join(acc_signs),
                    "early_auc_signs_vs_adamw": "".join(auc_signs),
                }
            )
    return out


def sign_char(delta_good: float) -> str:
    if delta_good > 1.0e-9:
        return "+"
    if delta_good < -1.0e-9:
        return "-"
    return "0"


def gate_decision(config_means: list[dict[str, object]], seed_pairs: list[dict[str, object]]) -> dict[str, object]:
    task_results: list[dict[str, object]] = []
    candidates = {"muon_ns3", "muon_ns1", "muon_ns5_cadence4"}
    for task in sorted({str(r["task"]) for r in config_means}):
        rows = [r for r in config_means if r["task"] == task and int(r["nonfinite_count"]) == 0]
        adam_refs = metric_refs(rows, "adamw")
        full_refs = metric_refs(rows, "muon_ns5")
        if adam_refs is None or full_refs is None:
            task_results.append({"task": task, "passes": False, "reason": "missing AdamW or full Muon"})
            continue
        best_candidate = None
        best_candidate_score = -float("inf")
        candidate_rows = [r for r in rows if str(r["optimizer"]) in candidates]
        full_cost_ref = full_refs["auc"]
        for row in candidate_rows:
            final_loss_ok = float(row["final_loss_mean"]) <= min(
                float(adam_refs["loss"]["final_loss_mean"]),
                float(full_refs["loss"]["final_loss_mean"]),
            ) * 1.01
            final_acc_ok = float(row["final_acc_mean"]) >= max(
                float(adam_refs["acc"]["final_acc_mean"]),
                float(full_refs["acc"]["final_acc_mean"]),
            ) - 0.005
            early_ok = float(row["early_loss_auc_mean"]) <= min(
                float(adam_refs["auc"]["early_loss_auc_mean"]),
                float(full_refs["auc"]["early_loss_auc_mean"]),
            ) * 1.03
            wall_benefit = float(row["wall_time_sec_mean"]) < float(full_cost_ref["wall_time_sec_mean"]) * 0.95
            op_benefit = float(row["matmul_proxy_ops_mean"]) < float(full_cost_ref["matmul_proxy_ops_mean"]) * 0.80
            passes = final_loss_ok and final_acc_ok and early_ok and (wall_benefit or op_benefit)
            score = float(final_loss_ok) + float(final_acc_ok) + float(early_ok) + float(wall_benefit or op_benefit)
            if passes:
                score += 10.0
            if score > best_candidate_score:
                best_candidate_score = score
                best_candidate = {
                    "task": task,
                    "optimizer": row["optimizer"],
                    "config_id": row["config_id"],
                    "passes": passes,
                    "final_loss_ok": final_loss_ok,
                    "final_acc_ok": final_acc_ok,
                    "early_auc_ok": early_ok,
                    "wall_benefit": wall_benefit,
                    "op_benefit": op_benefit,
                    "candidate_final_loss": row["final_loss_mean"],
                    "candidate_final_acc": row["final_acc_mean"],
                    "candidate_early_loss_auc": row["early_loss_auc_mean"],
                    "adamw_final_loss_ref": adam_refs["loss"]["final_loss_mean"],
                    "adamw_final_acc_ref": adam_refs["acc"]["final_acc_mean"],
                    "adamw_early_loss_auc_ref": adam_refs["auc"]["early_loss_auc_mean"],
                    "full_muon_final_loss_ref": full_refs["loss"]["final_loss_mean"],
                    "full_muon_final_acc_ref": full_refs["acc"]["final_acc_mean"],
                    "full_muon_early_loss_auc_ref": full_refs["auc"]["early_loss_auc_mean"],
                    "candidate_wall_time_sec": row["wall_time_sec_mean"],
                    "full_muon_wall_time_sec": full_cost_ref["wall_time_sec_mean"],
                    "candidate_matmul_proxy_ops": row["matmul_proxy_ops_mean"],
                    "full_muon_matmul_proxy_ops": full_cost_ref["matmul_proxy_ops_mean"],
                }
        if best_candidate is None:
            task_results.append({"task": task, "passes": False, "reason": "missing lower-cost Muon candidate"})
        else:
            task_results.append(best_candidate)

    passes_all = bool(task_results) and all(bool(r.get("passes")) for r in task_results)
    passes_any = any(bool(r.get("passes")) for r in task_results)
    if passes_all:
        decision = "promote"
        reason = "a lower-cost Muon variant passed final-loss, final-accuracy, early-AUC, and cost checks on all audited tasks"
    elif passes_any:
        decision = "revise"
        reason = "a lower-cost Muon variant passed on at least one task but not the full audited task set"
    else:
        decision = "stop"
        reason = "no lower-cost Muon variant matched both full Muon and tuned AdamW on quality while showing a clear cost benefit"
    return {
        "decision": decision,
        "reason": reason,
        "task_results": task_results,
        "seed_pair_rows": len(seed_pairs),
        "gate_rule": "lower-cost Muon must be <=1% worse than best AdamW/full-Muon final loss, >= within 0.5 pp final accuracy, <=3% worse early-loss AUC, and >=5% wall or >=20% op-proxy cheaper than full Muon",
    }


def best_metric(rows: list[dict[str, object]], optimizer: str) -> dict[str, object] | None:
    candidates = [r for r in rows if r["optimizer"] == optimizer]
    if not candidates:
        return None
    viable = [
        r
        for r in candidates
        if math.isfinite(float(r["early_loss_auc_mean"]))
        and math.isfinite(float(r["final_loss_mean"]))
        and math.isfinite(float(r["final_acc_mean"]))
    ]
    if not viable:
        return candidates[0]
    return min(viable, key=lambda r: (float(r["early_loss_auc_mean"]), float(r["final_loss_mean"])))


def metric_refs(rows: list[dict[str, object]], optimizer: str) -> dict[str, dict[str, object]] | None:
    candidates = [
        r
        for r in rows
        if r["optimizer"] == optimizer
        and math.isfinite(float(r["early_loss_auc_mean"]))
        and math.isfinite(float(r["final_loss_mean"]))
        and math.isfinite(float(r["final_acc_mean"]))
    ]
    if not candidates:
        return None
    return {
        "auc": min(candidates, key=lambda r: float(r["early_loss_auc_mean"])),
        "loss": min(candidates, key=lambda r: float(r["final_loss_mean"])),
        "acc": max(candidates, key=lambda r: float(r["final_acc_mean"])),
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: object, digits: int = 4) -> str:
    try:
        val = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(val):
        return "nan"
    return f"{val:.{digits}f}"


def markdown_table(headers: list[str], rows: list[list[object]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(item) for item in row) + " |")
    return "\n".join(lines)


def write_report(
    cfg: Config,
    artifact_dir: Path,
    config_means: list[dict[str, object]],
    best_rows: list[dict[str, object]],
    seed_pairs: list[dict[str, object]],
    gate: dict[str, object],
    commands: list[str],
) -> None:
    cfg.report_path.parent.mkdir(parents=True, exist_ok=True)
    best_table = []
    for row in sorted(best_rows, key=lambda r: (str(r["task"]), str(r["optimizer"]))):
        best_table.append(
            [
                row["task"],
                row["optimizer"],
                row["best_auc_config_id"],
                fmt(row["best_early_loss_auc_mean"]),
                fmt(row["best_auc_final_loss_mean"]),
                fmt(row["best_auc_final_acc_mean"]),
                fmt(row["best_wall_time_sec_mean"], 3),
                fmt(row["best_ns_step_count_mean"], 1),
                fmt(row["best_matmul_proxy_ops_mean"], 0),
            ]
        )
    config_table = []
    for row in sorted(config_means, key=lambda r: (str(r["task"]), str(r["optimizer"]), str(r["config_id"]))):
        config_table.append(
            [
                row["task"],
                row["optimizer"],
                row["config_id"],
                row["n"],
                fmt(row["early_loss_auc_mean"]),
                fmt(row["final_loss_mean"]),
                fmt(row["final_acc_mean"]),
                fmt(row["wall_time_sec_mean"], 3),
                fmt(row["ns_step_count_mean"], 1),
                fmt(row["polar_apply_count_mean"], 1),
                fmt(row["matmul_proxy_ops_mean"], 0),
                row["state_bytes_persistent"],
            ]
        )
    gate_table = []
    for row in gate["task_results"]:
        gate_table.append(
            [
                row.get("task", ""),
                row.get("optimizer", ""),
                row.get("config_id", ""),
                row.get("passes", False),
                row.get("final_loss_ok", ""),
                row.get("final_acc_ok", ""),
                row.get("early_auc_ok", ""),
                row.get("wall_benefit", ""),
                row.get("op_benefit", ""),
            ]
        )
    pair_table = []
    for row in seed_pairs:
        pair_table.append(
            [
                row["task"],
                row["optimizer"],
                row["config_id"],
                row["n"],
                row["loss_signs_vs_adamw"],
                row["acc_signs_vs_adamw"],
                row["early_auc_signs_vs_adamw"],
            ]
        )

    cmd_block = "\n".join(commands)
    task_text = ", ".join(cfg.tasks)
    text = f"""# C34 Muon Cost-Quality Audit

## Summary

Decision: `{gate['decision']}`. {gate['reason']}

This is a bounded local cost/quality audit of Muon-like orthogonalized matrix momentum, not a novelty claim and not a faithful distributed Muon implementation. Matrix parameters use momentum followed by Newton-Schulz or exact-SVD polar updates; vector and bias parameters use momentum updates.

## Method

- Run ID: `{cfg.run_id}`
- Tasks: `{task_text}`
- Seeds: `{','.join(str(s) for s in cfg.seeds)}`
- Steps: `{cfg.steps}` minibatch steps, eval every `{cfg.eval_every}`, early-loss AUC through step `{cfg.early_steps}`.
- Batch size: `{cfg.batch_size}`.
- Device: `{cfg.device}`; torch threads: `{cfg.torch_threads}`.
- Stop criterion: complete the configured sweep within the 30 minute cap and stop immediately on nonfinite loss for a config.
- Gate: {gate['gate_rule']}.
- Approximations: Muon rows are local proxies. Newton-Schulz matmul counts are operation-count proxies; exact SVD control uses a coarse proxy and is present only because matrices are tiny.

Commands:

```bash
{cmd_block}
```

Artifacts:

- Artifact directory: `{artifact_dir}`
- Seed results: `{artifact_dir / 'seed_results.csv'}`
- Config means: `{artifact_dir / 'config_means.csv'}`
- Best by optimizer: `{artifact_dir / 'best_by_optimizer.csv'}`
- Gate JSON: `{artifact_dir / 'gate.json'}`
- JSONL log: `{artifact_dir / 'events.jsonl'}`

## Gate Results

{markdown_table(['task', 'candidate', 'config', 'pass', 'loss_ok', 'acc_ok', 'early_ok', 'wall_benefit', 'op_benefit'], gate_table)}

## Best Per Optimizer

{markdown_table(['task', 'optimizer', 'best_auc_config', 'early_auc', 'final_loss', 'final_acc', 'wall_sec', 'ns_steps', 'op_proxy'], best_table)}

## Config Means

{markdown_table(['task', 'optimizer', 'config', 'n', 'early_auc', 'final_loss', 'final_acc', 'wall_sec', 'ns_steps', 'polar_calls', 'op_proxy', 'state_bytes'], config_table)}

## Paired Seed Signs Versus Tuned AdamW

Signs are good-direction signs relative to the tuned AdamW early-AUC config for each optimizer: `+` means candidate better on that seed, `-` means worse, `0` means tied.

{markdown_table(['task', 'optimizer', 'config', 'n', 'loss', 'acc', 'early_auc'], pair_table)}

## Runtime And Memory

The run used unique artifact paths under `{artifact_dir}`. Peak CUDA memory is recorded per seed/config and is `0` for CPU runs. Persistent state bytes count optimizer tensors only; total-memory lower bound is parameters plus gradients plus persistent optimizer state.

## Recommendation

Archive as `{gate['decision']}` for this local proxy audit. A promotion would require the same lower-cost Muon identity to pass the C23-style final-loss, final-accuracy, early-AUC, seed-sign, and cost checks on the audited task set; otherwise this remains a cost-only or negative-control result.

## Limitations

- Small MLP tasks only; no transformer, convolutional, distributed, mixed-precision, or large-batch validation.
- Local Muon proxy uses SGD-style momentum for non-matrix parameters.
- LR grids are intentionally small but include tuned AdamW and momentum controls.
- Single run of this harness gives preliminary evidence; seed signs are reported instead of treating means as conclusive.
"""
    cfg.report_path.write_text(text, encoding="utf-8")


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=f"C34_muon_cost_quality_audit_{utc_now().replace('-', '').replace(':', '')}")
    parser.add_argument("--tasks", default="sklearn_digits,mnist")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--early-steps", type=int, default=40)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--digits-train-size", type=int, default=1400)
    parser.add_argument("--digits-eval-size", type=int, default=360)
    parser.add_argument("--image-train-size", type=int, default=2048)
    parser.add_argument("--image-eval-size", type=int, default=1024)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=Path("/workspace/research/cycle-muon-cost-quality-audit/artifacts"))
    parser.add_argument("--report-path", type=Path, default=Path("/workspace/reports/C34_muon_cost_quality_audit.md"))
    parser.add_argument("--skip-exact-polar", action="store_true")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("requested --device cuda but CUDA is not available")
    return Config(
        seeds=parse_seeds(args.seeds),
        tasks=tuple(part.strip() for part in args.tasks.split(",") if part.strip()),
        steps=args.steps,
        early_steps=args.early_steps,
        eval_every=args.eval_every,
        batch_size=args.batch_size,
        digits_train_size=args.digits_train_size,
        digits_eval_size=args.digits_eval_size,
        image_train_size=args.image_train_size,
        image_eval_size=args.image_eval_size,
        device=args.device,
        torch_threads=args.torch_threads,
        output_dir=args.output_dir,
        report_path=args.report_path,
        run_id=args.run_id,
        include_exact_polar=not args.skip_exact_polar,
    )


def main() -> None:
    cfg = parse_args()
    artifact_dir = cfg.output_dir / cfg.run_id
    artifact_dir.mkdir(parents=True, exist_ok=False)
    log = JsonlLogger(artifact_dir / "events.jsonl", cfg.run_id)
    command = "uv run --with torch --with scikit-learn --with numpy --with datasets python " + shlex.join(sys.argv)
    log.write(
        "run_start",
        "setup",
        0,
        "starting",
        config={
            "tasks": cfg.tasks,
            "seeds": cfg.seeds,
            "steps": cfg.steps,
            "early_steps": cfg.early_steps,
            "eval_every": cfg.eval_every,
            "batch_size": cfg.batch_size,
            "device": cfg.device,
            "include_exact_polar": cfg.include_exact_polar,
        },
        message="starting C34 Muon cost-quality audit",
    )

    seed_rows: list[dict[str, object]] = []
    step_rows: list[dict[str, object]] = []
    specs = make_specs(cfg.include_exact_polar)
    started = time.perf_counter()
    for seed in cfg.seeds:
        for task_name in cfg.tasks:
            task = load_task(task_name, seed, cfg)
            set_deterministic(seed, cfg.torch_threads)
            base_model = TinyMLP(task.in_dim, task.hidden)
            base_state = {k: v.detach().clone() for k, v in base_model.state_dict().items()}
            batches = make_batches(len(task.y_train), cfg.steps, cfg.batch_size, seed, salt=task_salt(task.name))
            for spec in specs:
                summary, rows = run_one(seed, task, spec, base_state, batches, cfg)
                seed_rows.append(summary)
                step_rows.extend(rows)
                log.write(
                    "eval",
                    "eval",
                    int(summary["steps_completed"]),
                    "ok" if not summary["nonfinite"] else "warning",
                    metrics={
                        "task": task.name,
                        "seed": seed,
                        "optimizer": spec.optimizer,
                        "config_id": spec.config_id,
                        "final_loss": summary["final_loss"],
                        "final_acc": summary["final_acc"],
                        "early_loss_auc": summary["early_loss_auc"],
                        "wall_time_sec": summary["wall_time_sec"],
                        "peak_cuda_gb": summary["peak_cuda_gb"],
                    },
                    compute={
                        "wall_clock_sec": time.perf_counter() - started,
                        "optimizer_steps": summary["steps_completed"],
                        "samples_seen": int(summary["steps_completed"]) * cfg.batch_size,
                    },
                )

    config_means, best_rows, seed_pairs, gate = aggregate(seed_rows)
    write_csv(artifact_dir / "seed_results.csv", seed_rows)
    write_csv(artifact_dir / "step_results.csv", step_rows)
    write_csv(artifact_dir / "config_means.csv", config_means)
    write_csv(artifact_dir / "best_by_optimizer.csv", best_rows)
    write_csv(artifact_dir / "seed_pairs.csv", seed_pairs)
    (artifact_dir / "gate.json").write_text(json.dumps(gate, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = {
        "run_id": cfg.run_id,
        "artifact_dir": str(artifact_dir),
        "report_path": str(cfg.report_path),
        "elapsed_sec": time.perf_counter() - started,
        "gate": gate,
    }
    (artifact_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    commands = [
        f"uv run python -m py_compile {Path(__file__).resolve()}",
        command,
    ]
    write_report(cfg, artifact_dir, config_means, best_rows, seed_pairs, gate, commands)
    log.write(
        "run_end",
        "done",
        cfg.steps,
        "completed",
        metrics={"elapsed_sec": time.perf_counter() - started},
        artifacts={"artifact_dir": str(artifact_dir), "report_path": str(cfg.report_path)},
        message=f"C34 audit completed with decision {gate['decision']}",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
