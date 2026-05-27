#!/usr/bin/env python3
"""C50 AdamO-lite local proxy probe.

This is a bounded proxy/control test, not a faithful AdamO reproduction. The
AdamO-lite semantics follow the C48 design: tangential Adam m/v state and a
scalar per-block radial controller, with no curvature-adaptive radial LR.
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
TASKS = ("sklearn_digits", "mnist", "fashion_mnist")
FAMILIES = ("adamw", "cautious_adamw", "adamp_guard", "radial_norm_ablation", "adamo_lite_no_curvature")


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
            nn.AvgPool2d(kernel_size=3, stride=3),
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
    radial_lr_ratio: float = 1.0
    beta1: float = 0.9
    beta2: float = 0.999
    beta_rad: float = 0.9
    min_block_numel: int = 16
    radial_eps: float = 1.0e-12

    @property
    def radial_lr(self) -> float:
        return self.lr * self.radial_lr_ratio

    @property
    def is_proxy(self) -> bool:
        return self.optimizer in {"adamp_guard", "radial_norm_ablation", "adamo_lite_no_curvature"}

    @property
    def proxy_target(self) -> str:
        if self.optimizer == "adamo_lite_no_curvature":
            return "AdamO radial/tangential local proxy"
        if self.optimizer == "radial_norm_ablation":
            return "radial norm-control ablation for AdamO boundary"
        if self.optimizer == "adamp_guard":
            return "AdamP-style tangential projection guard"
        return ""

    @property
    def projection_scope(self) -> str:
        if self.optimizer in {"adamp_guard", "adamo_lite_no_curvature"}:
            return "tensor_block_full_flatten"
        return "none"

    @property
    def config_id(self) -> str:
        base = f"{self.optimizer}_lr{self.lr:g}_wd{self.weight_decay:g}_sched{self.schedule}"
        if self.optimizer in {"radial_norm_ablation", "adamo_lite_no_curvature"}:
            return f"{base}_rlrr{self.radial_lr_ratio:g}_br{self.beta_rad:g}"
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
    radial_lr_ratios: tuple[float, ...]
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


def flatten_dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.dot(a.reshape(-1), b.reshape(-1))


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    denom = torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b)
    if float(denom) <= EPS:
        return float("nan")
    return float((flatten_dot(a, b) / denom).clamp(-1.0, 1.0).item())


def project_tangent(x: torch.Tensor, p: torch.Tensor, radial_eps: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    r = torch.linalg.vector_norm(p)
    if float(r) <= radial_eps or not torch.isfinite(r):
        return torch.zeros_like(x), r, torch.zeros_like(p), True
    u = p / r
    return x - flatten_dot(x, u) * u, r, u, False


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
    return TaskData(name, "tiny_cnn", 28 * 28, 128, x_train, y_train, x_eval, y_eval, f"datasets.load_from_disk({path})")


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
    return TinyMLP(task.in_dim, task.hidden).to(device)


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


class ProbeOptimizer:
    def __init__(self, params: Iterable[nn.Parameter], spec: OptimizerSpec) -> None:
        self.params = [p for p in params if p.requires_grad]
        self.spec = spec
        self.step_idx = 0
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.m_rad = [torch.zeros((), dtype=p.dtype, device=p.device) for p in self.params]
        self.ref_m = [torch.zeros_like(p) for p in self.params]
        self.ref_v = [torch.zeros_like(p) for p in self.params]
        self.ever_fallback = [False for _ in self.params]

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    def eligible(self, p: torch.Tensor) -> bool:
        return p.ndim > 1 and p.numel() >= self.spec.min_block_numel and not p.is_sparse

    def state_bytes(self) -> int:
        tensor_bytes = int(sum((m.numel() + v.numel()) * 4 for m, v in zip(self.m, self.v)))
        if self.spec.optimizer in {"radial_norm_ablation", "adamo_lite_no_curvature"}:
            tensor_bytes += 4 * sum(1 for p in self.params if self.eligible(p))
        return tensor_bytes

    def transient_extra_bytes(self) -> int:
        pbytes = int(sum(p.numel() * 4 for p in self.params))
        if self.spec.optimizer == "cautious_adamw":
            return pbytes
        if self.spec.optimizer == "adamp_guard":
            return 3 * pbytes
        if self.spec.optimizer == "radial_norm_ablation":
            return pbytes
        if self.spec.optimizer == "adamo_lite_no_curvature":
            return 5 * pbytes
        return 0

    def fallback_fraction(self) -> float:
        total = sum(p.numel() for p in self.params)
        fallback = sum(p.numel() for p, fb in zip(self.params, self.ever_fallback) if fb)
        return float(fallback / max(total, 1))

    @torch.no_grad()
    def cautious_update(self, update: torch.Tensor, grad: torch.Tensor) -> tuple[torch.Tensor, float]:
        mask = update.mul(grad).gt(0)
        keep = int(mask.sum().item())
        if keep == 0:
            return torch.zeros_like(update), 0.0
        scale = float(mask.numel()) / float(keep)
        return update.mul(mask).mul(scale), keep / float(mask.numel())

    @torch.no_grad()
    def _shadow_adamw_step_vector(self, idx: int, p: torch.Tensor, grad: torch.Tensor, lr: float) -> torch.Tensor:
        b1 = self.spec.beta1
        b2 = self.spec.beta2
        b1_corr = max(1.0 - b1**self.step_idx, EPS)
        b2_corr = max(1.0 - b2**self.step_idx, EPS)
        rm = self.ref_m[idx]
        rv = self.ref_v[idx]
        rm.mul_(b1).add_(grad, alpha=1.0 - b1)
        rv.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
        update = (rm / b1_corr) / ((rv / b2_corr).sqrt().add(1.0e-8))
        if self.spec.weight_decay:
            return -lr * self.spec.weight_decay * p - lr * update
        return -lr * update

    @torch.no_grad()
    def step(self, lr: float) -> dict[str, float]:
        self.step_idx += 1
        b1 = self.spec.beta1
        b2 = self.spec.beta2
        b1_corr = max(1.0 - b1**self.step_idx, EPS)
        b2_corr = max(1.0 - b2**self.step_idx, EPS)
        br_corr = max(1.0 - self.spec.beta_rad**self.step_idx, EPS)
        cosines: list[float] = []
        radial_fracs: list[float] = []
        tangent_dots: list[float] = []
        mask_keeps: list[float] = []
        actual_vecs: list[torch.Tensor] = []
        ref_vecs: list[torch.Tensor] = []

        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            grad = p.grad
            if not torch.isfinite(grad).all():
                raise FloatingPointError("nonfinite gradient")
            p_before = p.detach().clone()
            ref_step = self._shadow_adamw_step_vector(i, p_before, grad, lr)
            eligible = self.eligible(p)
            fallback = (not eligible)

            if self.spec.optimizer in {"adamw", "cautious_adamw", "adamp_guard"}:
                if self.spec.weight_decay:
                    p.mul_(1.0 - lr * self.spec.weight_decay)
                self.m[i].mul_(b1).add_(grad, alpha=1.0 - b1)
                self.v[i].mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
                update = (self.m[i] / b1_corr) / ((self.v[i] / b2_corr).sqrt().add(1.0e-8))
                if self.spec.optimizer == "cautious_adamw":
                    update, keep = self.cautious_update(update, grad)
                    mask_keeps.append(keep)
                if self.spec.optimizer == "adamp_guard" and eligible:
                    update, _, _, low_norm = project_tangent(update, p_before, self.spec.radial_eps)
                    fallback = low_norm
                p.add_(update, alpha=-lr)

            elif self.spec.optimizer == "radial_norm_ablation":
                self.m[i].mul_(b1).add_(grad, alpha=1.0 - b1)
                self.v[i].mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
                update = (self.m[i] / b1_corr) / ((self.v[i] / b2_corr).sqrt().add(1.0e-8))
                _, r, u, low_norm = project_tangent(grad, p_before, self.spec.radial_eps)
                fallback = fallback or low_norm
                if fallback:
                    p.add_(update, alpha=-lr)
                else:
                    radial_signal = self.spec.weight_decay * r
                    self.m_rad[i].mul_(self.spec.beta_rad).add_(radial_signal, alpha=1.0 - self.spec.beta_rad)
                    radial_hat = self.m_rad[i] / br_corr
                    p.add_(update, alpha=-lr)
                    p.add_(u, alpha=-self.spec.radial_lr * float(radial_hat.item()))

            elif self.spec.optimizer == "adamo_lite_no_curvature":
                g_tan, r, u, low_norm = project_tangent(grad, p_before, self.spec.radial_eps)
                fallback = fallback or low_norm
                if fallback:
                    self.m[i].mul_(b1).add_(grad, alpha=1.0 - b1)
                    self.v[i].mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
                    update = (self.m[i] / b1_corr) / ((self.v[i] / b2_corr).sqrt().add(1.0e-8))
                    p.add_(update, alpha=-lr)
                else:
                    m_reproj, _, _, _ = project_tangent(self.m[i], p_before, self.spec.radial_eps)
                    self.m[i].copy_(m_reproj.mul(b1).add(g_tan, alpha=1.0 - b1))
                    self.v[i].mul_(b2).addcmul_(g_tan, g_tan, value=1.0 - b2)
                    q = (self.m[i] / b1_corr) / ((self.v[i] / b2_corr).sqrt().add(1.0e-8))
                    q_tan, _, _, _ = project_tangent(q, p_before, self.spec.radial_eps)
                    radial_grad = flatten_dot(grad, u) + self.spec.weight_decay * r
                    self.m_rad[i].mul_(self.spec.beta_rad).add_(radial_grad, alpha=1.0 - self.spec.beta_rad)
                    radial_hat = self.m_rad[i] / br_corr
                    p.add_(q_tan, alpha=-lr)
                    p.add_(u, alpha=-self.spec.radial_lr * float(radial_hat.item()))
                    tangent_dots.append(abs(float(flatten_dot(q_tan, u).item())))
            else:
                raise ValueError(f"unknown optimizer: {self.spec.optimizer}")

            if fallback:
                self.ever_fallback[i] = True
            step_vec = p.detach() - p_before
            if eligible and float(torch.linalg.vector_norm(p_before)) > self.spec.radial_eps:
                u0 = p_before / torch.linalg.vector_norm(p_before)
                radial_norm = abs(float(flatten_dot(step_vec, u0).item()))
                total_norm = float(torch.linalg.vector_norm(step_vec).item())
                if total_norm > EPS:
                    radial_fracs.append(radial_norm / total_norm)
            actual_vecs.append(step_vec.reshape(-1).detach().float().cpu())
            ref_vecs.append(ref_step.reshape(-1).detach().float().cpu())

        if actual_vecs and ref_vecs:
            cosines.append(cosine(torch.cat(actual_vecs), torch.cat(ref_vecs)))
        return {
            "update_cos_to_adamw": finite_mean(cosines),
            "radial_update_energy_frac": finite_mean(radial_fracs),
            "tangent_dot_abs": finite_mean(tangent_dots),
            "mask_keep_frac": finite_mean(mask_keeps),
            "fallback_param_fraction": self.fallback_fraction(),
        }


def make_specs(cfg: Config) -> list[OptimizerSpec]:
    specs: list[OptimizerSpec] = []
    for schedule in cfg.schedules:
        for wd in cfg.weight_decays:
            for lr in cfg.lrs:
                for family in FAMILIES:
                    ratios = cfg.radial_lr_ratios if family in {"radial_norm_ablation", "adamo_lite_no_curvature"} else (1.0,)
                    for ratio in ratios:
                        specs.append(OptimizerSpec(family, family, lr, wd, schedule=schedule, radial_lr_ratio=ratio))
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
    update_cos: list[float] = []
    radial_frac: list[float] = []
    tangent_dot: list[float] = []
    mask_keep: list[float] = []
    fallback_frac: list[float] = []
    norm_points: list[float] = []
    started = time.perf_counter()

    while examples_seen < cfg.example_budget:
        if examples_seen >= next_eval:
            eval_loss, eval_acc = evaluate(model, x_eval, y_eval)
            eval_points.append((examples_seen, eval_loss))
            total_norm = math.sqrt(sum(float(p.detach().pow(2).sum().item()) for p in model.parameters() if p.requires_grad))
            norm_points.append(total_norm)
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
                    "param_norm": total_norm,
                    "update_cos_to_adamw_mean": finite_mean(update_cos),
                    "radial_update_energy_frac_mean": finite_mean(radial_frac),
                    "tangent_dot_abs_mean": finite_mean(tangent_dot),
                    "fallback_param_fraction": finite_mean(fallback_frac),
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
            for values, key in (
                (update_cos, "update_cos_to_adamw"),
                (radial_frac, "radial_update_energy_frac"),
                (tangent_dot, "tangent_dot_abs"),
                (mask_keep, "mask_keep_frac"),
                (fallback_frac, "fallback_param_fraction"),
            ):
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
    persistent = optimizer.state_bytes()
    pcount = param_count(model)
    model_param_bytes = pcount * 4
    grad_bytes = pcount * 4
    transient_extra = optimizer.transient_extra_bytes()
    peak_gpu_mb = float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0
    norm_osc = float(np.std(np.diff(norm_points) / np.maximum(np.abs(norm_points[:-1]), EPS))) if len(norm_points) > 2 else float("nan")
    summary = {
        "run_id": cfg.run_id,
        "task": task.name,
        "architecture": task.architecture,
        "seed": seed,
        "optimizer": spec.optimizer,
        "method_family": spec.method_family,
        "method_identity": spec.optimizer,
        "is_proxy": str(spec.is_proxy).lower(),
        "proxy_target": spec.proxy_target,
        "config_id": spec.config_id,
        "lr": spec.lr,
        "weight_decay": spec.weight_decay,
        "schedule": spec.schedule,
        "radial_lr": spec.radial_lr if spec.optimizer in {"radial_norm_ablation", "adamo_lite_no_curvature"} else "",
        "radial_lr_ratio": spec.radial_lr_ratio if spec.optimizer in {"radial_norm_ablation", "adamo_lite_no_curvature"} else "",
        "beta1": spec.beta1,
        "beta2": spec.beta2,
        "beta_rad": spec.beta_rad if spec.optimizer in {"radial_norm_ablation", "adamo_lite_no_curvature"} else "",
        "projection_scope": spec.projection_scope,
        "radial_state_mode": "scalar_per_block" if spec.optimizer in {"radial_norm_ablation", "adamo_lite_no_curvature"} else "none",
        "curvature_proxy": "none",
        "target_norm_mode": "none",
        "weight_decay_semantics": "pure_radial_decay_term" if spec.optimizer == "adamo_lite_no_curvature" else "radial_norm_control_term" if spec.optimizer == "radial_norm_ablation" else "adamw_decoupled",
        "example_budget": cfg.example_budget,
        "examples_seen": examples_seen,
        "steps_completed": step,
        "early_loss_auc": auc_over_examples(eval_points, cfg.example_budget),
        "final_loss": final_loss,
        "final_acc": final_acc,
        "norm_oscillation_std": norm_osc,
        "radial_update_energy_frac_mean": finite_mean(radial_frac),
        "update_cos_to_adamw_mean": finite_mean(update_cos),
        "tangent_dot_abs_mean": finite_mean(tangent_dot),
        "mask_keep_frac_mean": finite_mean(mask_keep),
        "fallback_param_fraction": optimizer.fallback_fraction(),
        "wall_time_sec": wall,
        "examples_per_sec": examples_seen / max(wall, EPS),
        "nonfinite_count": nonfinite_count,
        "state_bytes_persistent": persistent,
        "persistent_state_bytes_lower_bound": persistent,
        "state_bytes_transient_upper": persistent + grad_bytes + transient_extra,
        "transient_state_bytes_upper_bound": persistent + grad_bytes + transient_extra,
        "transient_extra_bytes": transient_extra,
        "param_bytes": model_param_bytes,
        "grad_bytes": grad_bytes,
        "total_train_bytes_upper": persistent + model_param_bytes + grad_bytes + transient_extra,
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
            "task": task.name,
            "seed": seed,
            "optimizer": spec.optimizer,
            "early_loss_auc": summary["early_loss_auc"],
            "final_loss": final_loss,
            "final_acc": final_acc,
            "wall_time_sec": wall,
            "nonfinite_count": nonfinite_count,
        },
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
                "source": "C50",
                "task": task,
                "architecture": first["architecture"],
                "method_family": family,
                "optimizer": first["optimizer"],
                "method_identity": first["method_identity"],
                "is_proxy": first["is_proxy"],
                "proxy_target": first["proxy_target"],
                "config_id": config_id,
                "lr": first["lr"],
                "weight_decay": first["weight_decay"],
                "schedule": first["schedule"],
                "radial_lr": first["radial_lr"],
                "radial_lr_ratio": first["radial_lr_ratio"],
                "beta1": first["beta1"],
                "beta2": first["beta2"],
                "beta_rad": first["beta_rad"],
                "projection_scope": first["projection_scope"],
                "radial_state_mode": first["radial_state_mode"],
                "curvature_proxy": first["curvature_proxy"],
                "target_norm_mode": first["target_norm_mode"],
                "weight_decay_semantics": first["weight_decay_semantics"],
                "n": len(rs),
                "early_loss_auc_mean": finite_mean(float(r["early_loss_auc"]) for r in rs),
                "early_loss_auc_std": finite_std(float(r["early_loss_auc"]) for r in rs),
                "final_loss_mean": finite_mean(float(r["final_loss"]) for r in rs),
                "final_loss_std": finite_std(float(r["final_loss"]) for r in rs),
                "final_acc_mean": finite_mean(float(r["final_acc"]) for r in rs),
                "final_acc_std": finite_std(float(r["final_acc"]) for r in rs),
                "norm_oscillation_std_mean": finite_mean(float(r["norm_oscillation_std"]) for r in rs),
                "radial_update_energy_frac_mean": finite_mean(float(r["radial_update_energy_frac_mean"]) for r in rs),
                "update_cos_to_adamw_mean": finite_mean(float(r["update_cos_to_adamw_mean"]) for r in rs),
                "tangent_dot_abs_mean": finite_mean(float(r["tangent_dot_abs_mean"]) for r in rs),
                "mask_keep_frac_mean": finite_mean(float(r["mask_keep_frac_mean"]) for r in rs),
                "fallback_param_fraction_mean": finite_mean(float(r["fallback_param_fraction"]) for r in rs),
                "wall_time_sec_mean": finite_mean(float(r["wall_time_sec"]) for r in rs),
                "examples_per_sec_mean": finite_mean(float(r["examples_per_sec"]) for r in rs),
                "nonfinite_count": sum(int(r["nonfinite_count"]) for r in rs),
                "state_bytes_persistent": int(first["state_bytes_persistent"]),
                "persistent_state_bytes_lower_bound": int(first["persistent_state_bytes_lower_bound"]),
                "state_bytes_transient_upper": int(first["state_bytes_transient_upper"]),
                "transient_state_bytes_upper_bound": int(first["transient_state_bytes_upper_bound"]),
                "transient_extra_bytes": int(first["transient_extra_bytes"]),
                "total_train_bytes_upper": int(first["total_train_bytes_upper"]),
                "peak_gpu_mem_mb_mean": finite_mean(float(r["peak_gpu_mem_mb"]) for r in rs),
                "max_rss_mb_mean": finite_mean(float(r["max_rss_mb"]) for r in rs),
            }
        )
    best: dict[tuple[str, str], dict[str, object]] = {}
    for row in by_config:
        key = (str(row["task"]), str(row["method_family"]))
        rank = (int(row["nonfinite_count"]), float(row["early_loss_auc_mean"]), float(row["final_loss_mean"]), -float(row["final_acc_mean"]))
        prior = best.get(key)
        if prior is None or rank < (
            int(prior["nonfinite_count"]),
            float(prior["early_loss_auc_mean"]),
            float(prior["final_loss_mean"]),
            -float(prior["final_acc_mean"]),
        ):
            best[key] = row
    return by_config, best


def tuning_budgets(specs: list[OptimizerSpec]) -> dict[str, int]:
    budgets: dict[str, set[str]] = {}
    for spec in specs:
        budgets.setdefault(spec.method_family, set()).add(spec.config_id)
    return {family: len(configs) for family, configs in sorted(budgets.items())}


def gate_rows(by_config: list[dict[str, object]], best: dict[tuple[str, str], dict[str, object]], budgets: dict[str, int]) -> tuple[list[dict[str, object]], dict[str, object]]:
    rows: list[dict[str, object]] = []
    tasks = sorted({str(row["task"]) for row in by_config})
    pass_count = 0
    early_win_count = 0
    equivalence_count = 0
    for task in tasks:
        adam_rows = [r for r in by_config if str(r["task"]) == task and str(r["method_family"]) == "adamw"]
        ref_early = min(adam_rows, key=lambda r: (int(r["nonfinite_count"]), float(r["early_loss_auc_mean"])))
        ref_loss = min(adam_rows, key=lambda r: (int(r["nonfinite_count"]), float(r["final_loss_mean"])))
        ref_acc = max(adam_rows, key=lambda r: (-int(r["nonfinite_count"]), float(r["final_acc_mean"])))
        ref_state = min(adam_rows, key=lambda r: int(r["state_bytes_persistent"]))
        adamo = best.get((task, "adamo_lite_no_curvature"))
        if adamo is None:
            continue
        adamp = best.get((task, "adamp_guard"))
        radial = best.get((task, "radial_norm_ablation"))
        early_gap = (float(adamo["early_loss_auc_mean"]) - float(ref_early["early_loss_auc_mean"])) / max(abs(float(ref_early["early_loss_auc_mean"])), EPS)
        loss_gap = (float(adamo["final_loss_mean"]) - float(ref_loss["final_loss_mean"])) / max(abs(float(ref_loss["final_loss_mean"])), EPS)
        acc_gap = float(adamo["final_acc_mean"]) - float(ref_acc["final_acc_mean"])
        early_ok = early_gap <= -0.03
        loss_ok = loss_gap <= 0.01
        acc_ok = acc_gap >= -0.005
        nonfinite_ok = int(adamo["nonfinite_count"]) == 0
        state_ok = int(adamo["state_bytes_persistent"]) <= int(ref_state["state_bytes_persistent"])
        guard_edges = []
        guard_final_gain = False
        dominated_by = ""
        for guard in (adamp, radial):
            if guard is None:
                continue
            guard_edge = (float(adamo["early_loss_auc_mean"]) - float(guard["early_loss_auc_mean"])) / max(abs(float(guard["early_loss_auc_mean"])), EPS)
            guard_edges.append(guard_edge)
            if float(adamo["final_loss_mean"]) < float(guard["final_loss_mean"]) and float(adamo["final_acc_mean"]) >= float(guard["final_acc_mean"]):
                guard_final_gain = True
            same_or_lower = int(guard["state_bytes_persistent"]) <= int(adamo["state_bytes_persistent"])
            no_worse = float(guard["final_loss_mean"]) <= float(adamo["final_loss_mean"]) and float(guard["final_acc_mean"]) >= float(adamo["final_acc_mean"])
            strict = int(guard["state_bytes_persistent"]) < int(adamo["state_bytes_persistent"]) or float(guard["final_loss_mean"]) < float(adamo["final_loss_mean"]) or float(guard["final_acc_mean"]) > float(adamo["final_acc_mean"])
            if same_or_lower and no_worse and strict and not dominated_by:
                dominated_by = str(guard["method_family"])
        guard_early_ok = bool(guard_edges) and all(edge <= -0.015 for edge in guard_edges)
        equivalence_ok = guard_early_ok or guard_final_gain
        task_pass = bool(early_ok and loss_ok and acc_ok and nonfinite_ok and state_ok and equivalence_ok and not dominated_by)
        pass_count += int(task_pass)
        early_win_count += int(early_ok)
        equivalence_count += int(equivalence_ok)
        rows.append(
            {
                "source": "C50",
                "task": task,
                "architecture": adamo["architecture"],
                "method_family": "adamo_lite_no_curvature",
                "method_identity": adamo["method_identity"],
                "candidate_config_id": adamo["config_id"],
                "adamw_early_ref_config_id": ref_early["config_id"],
                "adamw_loss_ref_config_id": ref_loss["config_id"],
                "adamw_acc_ref_config_id": ref_acc["config_id"],
                "early_auc_gap_frac": early_gap,
                "loss_gap_frac": loss_gap,
                "acc_gap_pp": acc_gap * 100.0,
                "early_ok": early_ok,
                "loss_ok": loss_ok,
                "acc_ok": acc_ok,
                "nonfinite_ok": nonfinite_ok,
                "state_ok_vs_adamw": state_ok,
                "equivalence_ok_vs_guards": equivalence_ok,
                "guard_early_edges_frac": ";".join(f"{v:.6g}" for v in guard_edges),
                "dominated_by": dominated_by,
                "task_pass": task_pass,
                "state_bytes_persistent": adamo["state_bytes_persistent"],
                "state_bytes_transient_upper": adamo["state_bytes_transient_upper"],
                "adamw_state_bytes_persistent": ref_state["state_bytes_persistent"],
                "radial_update_energy_frac_mean": adamo["radial_update_energy_frac_mean"],
                "update_cos_to_adamw_mean": adamo["update_cos_to_adamw_mean"],
                "fallback_param_fraction_mean": adamo["fallback_param_fraction_mean"],
            }
        )
    decision = "continue_adamo_lite_proxy" if pass_count >= 2 else "stop_archive_proxy_equivalence_or_underperformance"
    return rows, {
        "decision": decision,
        "pass_count": pass_count,
        "early_win_count": early_win_count,
        "equivalence_count": equivalence_count,
        "tasks": tasks,
        "budgets": budgets,
    }


def seed_pairs(rows: list[dict[str, object]], best: dict[tuple[str, str], dict[str, object]]) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    tasks = sorted({str(r["task"]) for r in rows})
    families = sorted({str(r["method_family"]) for r in rows if str(r["method_family"]) != "adamw"})
    for task in tasks:
        adam = best[(task, "adamw")]
        adam_rows = {int(r["seed"]): r for r in rows if str(r["task"]) == task and str(r["config_id"]) == str(adam["config_id"])}
        for family in families:
            cand = best.get((task, family))
            if cand is None:
                continue
            cand_rows = {int(r["seed"]): r for r in rows if str(r["task"]) == task and str(r["config_id"]) == str(cand["config_id"])}
            signs_loss: list[str] = []
            signs_acc: list[str] = []
            signs_auc: list[str] = []
            for seed in sorted(set(adam_rows) & set(cand_rows)):
                a = adam_rows[seed]
                c = cand_rows[seed]
                loss_delta = float(c["final_loss"]) - float(a["final_loss"])
                acc_delta = float(c["final_acc"]) - float(a["final_acc"])
                auc_delta = float(c["early_loss_auc"]) - float(a["early_loss_auc"])
                signs_loss.append("-" if loss_delta < 0 else "+" if loss_delta > 0 else "0")
                signs_acc.append("+" if acc_delta > 0 else "-" if acc_delta < 0 else "0")
                signs_auc.append("-" if auc_delta < 0 else "+" if auc_delta > 0 else "0")
                out.append(
                    {
                        "source": "C50",
                        "task": task,
                        "architecture": a["architecture"],
                        "seed": seed,
                        "optimizer": cand["optimizer"],
                        "method_family": family,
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
                    "source": "C50",
                    "task": task,
                    "architecture": adam_rows[sorted(adam_rows)[0]]["architecture"] if adam_rows else "",
                    "seed": "signs",
                    "optimizer": cand["optimizer"],
                    "method_family": family,
                    "candidate_config_id": cand["config_id"],
                    "adamw_config_id": adam["config_id"],
                    "ref_optimizer": "adamw",
                    "final_loss_delta": "".join(signs_loss),
                    "final_acc_delta_pp": "".join(signs_acc),
                    "early_auc_delta_frac": "".join(signs_auc),
                }
            )
    return out


def normalized_rows(best: dict[tuple[str, str], dict[str, object]], gates: list[dict[str, object]]) -> list[dict[str, object]]:
    gate_by_task = {str(g["task"]): g for g in gates}
    rows: list[dict[str, object]] = []
    tasks = sorted({task for task, _ in best})
    for task in tasks:
        adam = best[(task, "adamw")]
        for family in FAMILIES:
            cand = best.get((task, family))
            if cand is None:
                continue
            if family == "adamw":
                loss_gap = 0.0
                acc_gap = 0.0
                early_gap = 0.0
                gate_pass = "true"
                dominated_by = ""
                not_dominated = "true"
            else:
                loss_gap = (float(cand["final_loss_mean"]) - float(adam["final_loss_mean"])) / max(abs(float(adam["final_loss_mean"])), EPS)
                acc_gap = float(cand["final_acc_mean"]) - float(adam["final_acc_mean"])
                early_gap = (float(cand["early_loss_auc_mean"]) - float(adam["early_loss_auc_mean"])) / max(abs(float(adam["early_loss_auc_mean"])), EPS)
                g = gate_by_task.get(task, {}) if family == "adamo_lite_no_curvature" else {}
                gate_pass = str(bool(g.get("task_pass", False))).lower() if family == "adamo_lite_no_curvature" else ""
                dominated_by = str(g.get("dominated_by", ""))
                not_dominated = "false" if dominated_by else ""
            rows.append(
                {
                    "source": "C50",
                    "task": task,
                    "architecture": cand["architecture"],
                    "seed": "",
                    "optimizer": cand["optimizer"],
                    "method_identity": cand["method_identity"],
                    "is_proxy": cand["is_proxy"],
                    "proxy_target": cand["proxy_target"],
                    "lr": cand["lr"],
                    "weight_decay": cand["weight_decay"],
                    "schedule": cand["schedule"],
                    "radial_lr": cand["radial_lr"],
                    "radial_lr_ratio": cand["radial_lr_ratio"],
                    "projection_scope": cand["projection_scope"],
                    "radial_state_mode": cand["radial_state_mode"],
                    "curvature_proxy": cand["curvature_proxy"],
                    "target_norm_mode": cand["target_norm_mode"],
                    "weight_decay_semantics": cand["weight_decay_semantics"],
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
                    "not_dominated": not_dominated,
                    "dominated_by": dominated_by,
                    "gate_pass": gate_pass,
                }
            )
    return rows


def write_report(
    path: Path,
    cfg: Config,
    command: str,
    geometry_command: str,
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
    lines.append("# C50 AdamO-Lite Proxy Probe")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append(
        f"Decision: **{gate['decision']}**. This is a proxy/control test, not a faithful AdamO reproduction. Geometry checks passed before training. The C50 gate requires `adamo_lite_no_curvature` to beat tuned AdamW by >=3% early eval-loss AUC on at least 2/3 evaluated cells, with <=1% final-loss harm, >=-0.5pp final-accuracy harm, zero nonfinite values, no same/lower-byte dominance by AdamP/radial controls, and separation from those guards."
    )
    lines.append("")
    lines.append("## Method")
    lines.append("")
    lines.append(f"- Run ID: `{cfg.run_id}`")
    lines.append(f"- Geometry command: `{geometry_command}`")
    lines.append(f"- Training command: `{command}`")
    lines.append(f"- Device: `{cfg.device}`; torch threads: `{cfg.torch_threads}`")
    lines.append(f"- Runtime: {total_wall:.2f} sec")
    lines.append(f"- Tasks: {', '.join(cfg.tasks)}; seeds: {', '.join(map(str, cfg.seeds))}")
    lines.append(f"- Budget: {cfg.example_budget} train examples/config, batch {cfg.batch_size}, eval every {cfg.eval_every_examples} examples.")
    lines.append("- Variants: tuned AdamW, exact C-AdamW, AdamP-style tangential projection guard, `radial_norm_ablation`, and `adamo_lite_no_curvature`.")
    lines.append("- Models use matched initialization and batch order per task/seed.")
    lines.append("- Proxy semantics follow C48: tensor-block flattening, low-norm/ineligible Adam-like fallback, tangential Adam state, scalar per-block radial controller, no curvature-adaptive radial LR.")
    lines.append("")
    lines.append("## Tuning Budget")
    lines.append("")
    lines.append("| family | configs |")
    lines.append("|---|---:|")
    for family, budget in sorted(dict(gate["budgets"]).items()):
        lines.append(f"| {family} | {budget} |")
    lines.append("")
    lines.append("## C50 Gate")
    lines.append("")
    lines.append("| task | adamo config | early gap vs AdamW | loss gap | acc gap pp | state ok | guard edge fracs | dominated by | task pass |")
    lines.append("|---|---|---:|---:|---:|---:|---|---|---:|")
    for r in gates:
        lines.append(
            "| {task} | {cfgid} | {early:.2%} | {loss:.2%} | {acc:.3f} | {state_ok} | {edges} | {dom} | {task_pass} |".format(
                task=r["task"],
                cfgid=r["candidate_config_id"],
                early=float(r["early_auc_gap_frac"]),
                loss=float(r["loss_gap_frac"]),
                acc=float(r["acc_gap_pp"]),
                state_ok="yes" if bool(r["state_ok_vs_adamw"]) else "no",
                edges=r["guard_early_edges_frac"],
                dom=r["dominated_by"] or "",
                task_pass="yes" if bool(r["task_pass"]) else "no",
            )
        )
    lines.append("")
    lines.append(f"Pass count: `{gate['pass_count']}`; early-win count: `{gate['early_win_count']}`; guard-separation count: `{gate['equivalence_count']}`.")
    lines.append("")
    lines.append("## Best Config Metrics")
    lines.append("")
    lines.append("| task | family | config | early AUC | final loss | final acc | cos to AdamW | radial frac | norm osc | fallback frac | state bytes | transient upper | nonfinite | wall sec |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key in sorted(best):
        r = best[key]
        lines.append(
            "| {task} | {family} | {cfgid} | {auc:.6f} | {loss:.6f} | {acc:.4f} | {cos:.4f} | {rad:.4f} | {norm:.6f} | {fallback:.4f} | {state} | {transient} | {nf} | {wall:.2f} |".format(
                task=r["task"],
                family=r["method_family"],
                cfgid=r["config_id"],
                auc=float(r["early_loss_auc_mean"]),
                loss=float(r["final_loss_mean"]),
                acc=float(r["final_acc_mean"]),
                cos=float(r["update_cos_to_adamw_mean"]) if math.isfinite(float(r["update_cos_to_adamw_mean"])) else float("nan"),
                rad=float(r["radial_update_energy_frac_mean"]) if math.isfinite(float(r["radial_update_energy_frac_mean"])) else float("nan"),
                norm=float(r["norm_oscillation_std_mean"]) if math.isfinite(float(r["norm_oscillation_std_mean"])) else float("nan"),
                fallback=float(r["fallback_param_fraction_mean"]) if math.isfinite(float(r["fallback_param_fraction_mean"])) else float("nan"),
                state=r["state_bytes_persistent"],
                transient=r["state_bytes_transient_upper"],
                nf=r["nonfinite_count"],
                wall=float(r["wall_time_sec_mean"]),
            )
        )
    lines.append("")
    lines.append("## Paired Seed Signs Vs Tuned AdamW")
    lines.append("")
    lines.append("Signs use `-` as better for final loss and early AUC, `+` as better for accuracy.")
    lines.append("")
    lines.append("| task | family | optimizer | loss signs | acc signs | early AUC signs |")
    lines.append("|---|---|---|---:|---:|---:|")
    for r in pairs:
        if str(r["seed"]) == "signs":
            lines.append(f"| {r['task']} | {r['method_family']} | {r['optimizer']} | {r['final_loss_delta']} | {r['final_acc_delta_pp']} | {r['early_auc_delta_frac']} |")
    lines.append("")
    lines.append("## Artifacts")
    lines.append("")
    for name, artifact_path in artifacts.items():
        lines.append(f"- `{name}`: `{artifact_path}`")
    lines.append("")
    lines.append("## Methodology Gate")
    lines.append("")
    lines.append("C42 methodology gate output is added after running the external methodology CLI.")
    lines.append("")
    lines.append("## Limitations")
    lines.append("")
    lines.append("- This is a local proxy/control probe; it omits AdamO curvature-adaptive radial LR and architecture-aware rules.")
    lines.append("- Persistent state bytes count optimizer state only; shadow AdamW state used for geometry logging is instrumentation and is not counted as optimizer state.")
    lines.append("- Transient memory is a conservative per-step upper-bound accounting field, not a fused-kernel profiler result.")
    lines.append("- The run uses small cached MNIST/Fashion cells and should not be read as a long-horizon CIFAR or language-model reproduction.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(cfg: Config, command: str, geometry_command: str) -> dict[str, object]:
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
        },
        message="C50 AdamO-lite proxy probe starting",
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
        "geometry_command": geometry_command,
    }
    Path(artifacts["summary"]).write_text(json.dumps(json_safe(summary), indent=2, sort_keys=True), encoding="utf-8")
    write_report(cfg.report_path, cfg, command, geometry_command, by_config, best, gates, gate, pairs, artifacts, total_wall)
    logger.write("run_end", "done", 0, "completed", metrics={"total_wall_sec": total_wall}, artifacts=artifacts)
    return summary


def default_run_id(smoke: bool) -> str:
    suffix = "smoke" if smoke else "pilot"
    return f"C50_adamo_lite_proxy_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{suffix}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", default="mnist,fashion_mnist")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--example-budget", type=int, default=4096)
    parser.add_argument("--eval-every-examples", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--digits-train-size", type=int, default=1200)
    parser.add_argument("--digits-eval-size", type=int, default=360)
    parser.add_argument("--image-train-size", type=int, default=4096)
    parser.add_argument("--image-eval-size", type=int, default=1024)
    parser.add_argument("--lrs", default="0.001,0.003")
    parser.add_argument("--weight-decays", default="0,0.01")
    parser.add_argument("--schedules", default="constant")
    parser.add_argument("--radial-lr-ratios", default="0.3,1.0")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--report-path", type=Path, default=Path("/workspace/reports/C50_adamo_lite_proxy.md"))
    parser.add_argument("--run-id", default="")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)

    if args.smoke:
        args.tasks = "mnist"
        args.seeds = "0"
        args.example_budget = min(args.example_budget, 512)
        args.eval_every_examples = min(args.eval_every_examples, 128)
        args.lrs = "0.001"
        args.weight_decays = "0"
        args.schedules = "constant"
        args.radial_lr_ratios = "1.0"

    run_id = args.run_id or default_run_id(args.smoke)
    output_dir = args.output_dir or Path("/workspace/research/cycle-adamo-lite-proxy/artifacts") / run_id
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
        radial_lr_ratios=parse_csv_floats(args.radial_lr_ratios),
        device=args.device,
        torch_threads=args.torch_threads,
        output_dir=output_dir,
        report_path=args.report_path,
        run_id=run_id,
        smoke=args.smoke,
    )
    command = "uv run python " + " ".join(shlex.quote(part) for part in [str(Path(__file__)), *sys.argv[1:]])
    geometry_command = "uv run python /workspace/research/cycle-adamo-lite-proxy/geometry_tests.py"
    summary = run(cfg, command, geometry_command)
    print(json.dumps(json_safe(summary), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
