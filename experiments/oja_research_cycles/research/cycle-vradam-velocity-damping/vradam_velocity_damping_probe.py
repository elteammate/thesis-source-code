#!/usr/bin/env python3
"""C61 VRAdam-style velocity damping fast-lane probe.

This is a bounded local proxy probe.  It does not claim to reproduce an
external VRAdam implementation.  The candidate keeps AdamW's first/second
moment state, computes the AdamW parameter delta, and damps that optimizer
velocity when its RMS is above a configured target.  Controls use the same
AdamW m/v state and apply exact C-AdamW masking, matched update-RMS clipping,
or a post-update global norm cap.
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


ROOT = Path("/workspace")
OWNED = ROOT / "research/cycle-vradam-velocity-damping"
REPORT = ROOT / "reports/C61_vradam_velocity_damping.md"
METHODOLOGY_CLI = ROOT / "research/cycle-methodology-gate-cli/methodology_gate_cli.py"
SCHEMA = "ml-pytorch-experiment-v1"
SOURCE = "C61"
EPS = 1.0e-12
TASKS = ("sklearn_digits", "mnist", "fashion_mnist")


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
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if math.isfinite(v) else None
    return value


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(payload), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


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


def finite_mean(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(np.mean(vals)) if vals else float("nan")


def finite_std(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(np.std(vals)) if vals else float("nan")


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


def parse_tasks(text: str) -> tuple[str, ...]:
    vals = tuple(part.strip() for part in text.split(",") if part.strip())
    unknown = sorted(set(vals) - set(TASKS))
    if unknown:
        raise ValueError(f"unknown tasks: {unknown}")
    if not vals:
        raise ValueError("expected at least one task")
    return vals


def set_deterministic(seed: int, torch_threads: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(torch_threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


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
    def __init__(self, in_dim: int = 64, hidden: int = 96, classes: int = 10) -> None:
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
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1.0e-8
    update_rms_cap: float = 0.03
    post_update_norm_cap: float = 4.0
    damping_target_rms: float = 0.03
    damping_strength: float = 1.0
    damping_min_coeff: float = 0.05
    damping_active: bool = False
    damping_beta: float = 0.95

    @property
    def config_id(self) -> str:
        base = f"{self.optimizer}_lr{self.lr:g}_wd{self.weight_decay:g}_b1{self.beta1:g}_b2{self.beta2:g}"
        if self.optimizer == "adamw_update_rms_clip":
            return f"{base}_rmscap{self.update_rms_cap:g}"
        if self.optimizer == "adamw_post_update_norm_cap":
            return f"{base}_normcap{self.post_update_norm_cap:g}"
        if self.optimizer in {"vradam_damping", "vradam_damping_disabled"}:
            state = "on" if self.damping_active else "off"
            return f"{base}_damp{state}_target{self.damping_target_rms:g}_strength{self.damping_strength:g}"
        return base

    @property
    def method_identity(self) -> str:
        if self.optimizer == "vradam_damping":
            return "local_vradam_style_velocity_damping_proxy"
        if self.optimizer == "vradam_damping_disabled":
            return "vradam_velocity_damping_codepath_disabled"
        if self.optimizer == "cautious_adamw":
            return "exact_cautious_adamw_update_mask"
        return self.optimizer

    @property
    def is_proxy(self) -> bool:
        return self.optimizer in {"vradam_damping", "vradam_damping_disabled"}

    @property
    def proxy_target(self) -> str:
        if self.optimizer == "vradam_damping":
            return "Local VRAdam-style velocity/update RMS damping proxy; not external source code."
        if self.optimizer == "vradam_damping_disabled":
            return "Shared VRAdam damping code path and diagnostics with coefficient forced to 1."
        return ""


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
    update_rms_cap: float
    post_update_norm_cap: float
    damping_target_rms: float
    damping_strength: float
    damping_min_coeff: float
    damping_beta: float
    stable_loss_threshold: float
    stable_acc_threshold: float
    clean_lr: float
    device: str
    torch_threads: int
    output_dir: Path
    report_path: Path
    run_id: str
    smoke: bool
    run_methodology: bool


class AdamWFamilyOptimizer:
    """Manual AdamW-family optimizer with update-space controls."""

    def __init__(self, params: Iterable[nn.Parameter], spec: OptimizerSpec) -> None:
        self.params = [p for p in params if p.requires_grad]
        self.spec = spec
        self.step_idx = 0
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.velocity_rms_sq_ema = torch.zeros((), device=self.params[0].device)
        self.velocity_norm_sq_ema = torch.zeros((), device=self.params[0].device)

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    def state_bytes(self) -> int:
        moment_bytes = sum(t.numel() * t.element_size() for tensors in (self.m, self.v) for t in tensors)
        scalar_bytes = 0
        if self.spec.optimizer in {"vradam_damping", "vradam_damping_disabled"}:
            scalar_bytes = 2 * self.velocity_rms_sq_ema.element_size()
        return int(moment_bytes + scalar_bytes)

    def transient_extra_bytes(self) -> int:
        param_bytes = int(sum(p.numel() * p.element_size() for p in self.params))
        if self.spec.optimizer == "cautious_adamw":
            return int(param_bytes + max(1, param_bytes // 4))
        if self.spec.optimizer in {"adamw_update_rms_clip", "adamw_post_update_norm_cap", "vradam_damping", "vradam_damping_disabled"}:
            return int(param_bytes)
        return 0

    @torch.no_grad()
    def _cautious_update(self, update: torch.Tensor, grad: torch.Tensor) -> tuple[torch.Tensor, float]:
        mask = update.mul(grad).gt(0)
        keep = int(mask.sum().item())
        if keep == 0:
            return torch.zeros_like(update), 0.0
        scale = float(mask.numel()) / float(keep)
        return update.mul(mask).mul(scale), keep / float(mask.numel())

    @torch.no_grad()
    def _collect_updates(self) -> tuple[list[tuple[nn.Parameter, torch.Tensor, torch.Tensor]], float, float, int]:
        self.step_idx += 1
        b1 = self.spec.beta1
        b2 = self.spec.beta2
        b1_corr = max(1.0 - b1**self.step_idx, EPS)
        b2_corr = max(1.0 - b2**self.step_idx, EPS)
        entries: list[tuple[nn.Parameter, torch.Tensor, torch.Tensor]] = []
        sq_sum = torch.zeros((), device=self.params[0].device)
        numel = 0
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
            update = (m / b1_corr) / ((v / b2_corr).sqrt().add(self.spec.eps))
            entries.append((p, grad, update))
            sq_sum.add_(update.pow(2).sum())
            numel += update.numel()
        update_norm = float(sq_sum.sqrt().item())
        update_rms = float((sq_sum / max(numel, 1)).sqrt().item())
        return entries, update_norm, update_rms, numel

    @torch.no_grad()
    def step(self) -> dict[str, float]:
        entries, update_norm, update_rms, update_numel = self._collect_updates()
        lr = self.spec.lr
        mask_keep: list[float] = []
        update_scale = 1.0
        rms_clip_scale = float("nan")
        norm_cap_scale = float("nan")
        damping_coeff = float("nan")
        damping_active = 0.0
        eff_lr_multiplier = 1.0
        delta_rms_pre = lr * update_rms
        delta_norm_pre = lr * update_norm

        if self.spec.optimizer == "adamw_update_rms_clip":
            update_scale = min(1.0, self.spec.update_rms_cap / max(delta_rms_pre, EPS))
            rms_clip_scale = update_scale
        elif self.spec.optimizer == "adamw_post_update_norm_cap":
            update_scale = min(1.0, self.spec.post_update_norm_cap / max(delta_norm_pre, EPS))
            norm_cap_scale = update_scale
        elif self.spec.optimizer in {"vradam_damping", "vradam_damping_disabled"}:
            prior_rms = float(self.velocity_rms_sq_ema.sqrt().item())
            ratio = delta_rms_pre / max(self.spec.damping_target_rms, EPS)
            raw_coeff = 1.0 / (1.0 + self.spec.damping_strength * max(0.0, ratio - 1.0))
            damping_coeff = max(self.spec.damping_min_coeff, min(1.0, raw_coeff))
            if not self.spec.damping_active:
                damping_coeff = 1.0
            damping_active = float(damping_coeff < 0.999999)
            update_scale = damping_coeff
            beta = self.spec.damping_beta
            sq = torch.tensor(delta_rms_pre * delta_rms_pre, device=self.velocity_rms_sq_ema.device)
            nsq = torch.tensor(delta_norm_pre * delta_norm_pre, device=self.velocity_norm_sq_ema.device)
            if self.step_idx == 1:
                self.velocity_rms_sq_ema.copy_(sq)
                self.velocity_norm_sq_ema.copy_(nsq)
            else:
                self.velocity_rms_sq_ema.mul_(beta).add_(sq, alpha=1.0 - beta)
                self.velocity_norm_sq_ema.mul_(beta).add_(nsq, alpha=1.0 - beta)
            if not math.isfinite(prior_rms):
                prior_rms = float("nan")
        eff_lr_multiplier = update_scale

        for p, grad, update in entries:
            if self.spec.optimizer == "cautious_adamw":
                update, keep = self._cautious_update(update, grad)
                mask_keep.append(keep)
            if self.spec.weight_decay:
                p.mul_(1.0 - lr * self.spec.weight_decay)
            p.add_(update, alpha=-lr * update_scale)

        return {
            "mask_keep_frac": finite_mean(mask_keep),
            "update_rms_pre": update_rms,
            "update_norm_pre": update_norm,
            "delta_rms_pre": delta_rms_pre,
            "delta_norm_pre": delta_norm_pre,
            "delta_rms_post": delta_rms_pre * eff_lr_multiplier,
            "delta_norm_post": delta_norm_pre * eff_lr_multiplier,
            "effective_lr_multiplier": eff_lr_multiplier,
            "damping_coeff": damping_coeff,
            "damping_active": damping_active,
            "velocity_rms_ema": float(self.velocity_rms_sq_ema.sqrt().item()),
            "velocity_norm_ema": float(self.velocity_norm_sq_ema.sqrt().item()),
            "rms_clip_scale": rms_clip_scale,
            "norm_cap_scale": norm_cap_scale,
            "update_numel": float(update_numel),
        }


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
        x_train=x[train_idx].contiguous(),
        y_train=y[train_idx].contiguous(),
        x_eval=x[eval_idx].contiguous(),
        y_eval=y[eval_idx].contiguous(),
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
    x_train = torch.stack([image_to_tensor(train_ds[int(i)]["image"]) for i in train_idx]).contiguous()
    y_train = torch.tensor([int(train_ds[int(i)]["label"]) for i in train_idx], dtype=torch.long)
    x_eval = torch.stack([image_to_tensor(eval_ds[int(i)]["image"]) for i in eval_idx]).contiguous()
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
    if task.architecture == "tiny_mlp":
        return TinyMLP(task.in_dim, task.hidden).to(device)
    if task.architecture == "tiny_cnn":
        return TinyCNN().to(device)
    raise ValueError(f"unknown architecture: {task.architecture}")


def make_indices(num_examples: int, batch_size: int, seed: int, salt: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed * 1_000_003 + salt)
    return torch.randint(0, num_examples, (batch_size,), generator=gen)


@torch.no_grad()
def evaluate(model: nn.Module, x: torch.Tensor, y: torch.Tensor, batch_size: int = 1024) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total = 0
    for start in range(0, x.shape[0], batch_size):
        xb = x[start : start + batch_size]
        yb = y[start : start + batch_size]
        logits = model(xb)
        total_loss += float(F.cross_entropy(logits, yb, reduction="sum").item())
        total_correct += int((logits.argmax(dim=1) == yb).sum().item())
        total += int(yb.numel())
    model.train()
    return float(total_loss / max(total, 1)), float(total_correct / max(total, 1))


def auc_over_examples(points: list[tuple[int, float]], budget: int, fill: float) -> float:
    pts = [(max(0, min(int(x), budget)), float(y)) for x, y in points if math.isfinite(float(y))]
    if not pts:
        return fill
    pts = sorted(pts)
    if pts[0][0] > 0:
        pts.insert(0, (0, pts[0][1]))
    if pts[-1][0] < budget:
        pts.append((budget, fill))
    area = 0.0
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        if x1 > x0:
            area += 0.5 * (y0 + y1) * (x1 - x0)
    return float(area / max(budget, 1))


def param_bytes(model: nn.Module) -> int:
    return int(sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad))


def make_specs(cfg: Config) -> list[OptimizerSpec]:
    specs: list[OptimizerSpec] = []
    families = (
        "adamw",
        "cautious_adamw",
        "adamw_update_rms_clip",
        "adamw_post_update_norm_cap",
        "vradam_damping",
        "vradam_damping_disabled",
    )
    for wd in cfg.weight_decays:
        for lr in cfg.lrs:
            for family in families:
                specs.append(
                    OptimizerSpec(
                        optimizer=family,
                        method_family=family,
                        lr=lr,
                        weight_decay=wd,
                        update_rms_cap=cfg.update_rms_cap,
                        post_update_norm_cap=cfg.post_update_norm_cap,
                        damping_target_rms=cfg.damping_target_rms,
                        damping_strength=cfg.damping_strength,
                        damping_min_coeff=cfg.damping_min_coeff,
                        damping_active=family == "vradam_damping",
                        damping_beta=cfg.damping_beta,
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
    model.load_state_dict({k: v.detach().cpu().clone().to(device) for k, v in base_state.items()})
    optimizer = AdamWFamilyOptimizer(model.parameters(), spec)
    x_train = task.x_train.to(device)
    y_train = task.y_train.to(device)
    x_eval = task.x_eval.to(device)
    y_eval = task.y_eval.to(device)

    examples_seen = 0
    step = 0
    next_eval = 0
    eval_points: list[tuple[int, float]] = []
    curve_rows: list[dict[str, object]] = []
    metrics: dict[str, list[float]] = {
        "mask_keep_frac": [],
        "update_rms_pre": [],
        "update_norm_pre": [],
        "delta_rms_pre": [],
        "delta_norm_pre": [],
        "delta_rms_post": [],
        "delta_norm_post": [],
        "effective_lr_multiplier": [],
        "damping_coeff": [],
        "damping_active": [],
        "velocity_rms_ema": [],
        "velocity_norm_ema": [],
        "rms_clip_scale": [],
        "norm_cap_scale": [],
    }
    nonfinite_count = 0
    diverged = False
    divergence_reason = ""
    started = time.perf_counter()

    def append_eval() -> None:
        eval_loss, eval_acc = evaluate(model, x_eval, y_eval)
        eval_points.append((examples_seen, eval_loss))
        curve_rows.append(
            {
                "run_id": cfg.run_id,
                "task": task.name,
                "architecture": task.architecture,
                "seed": seed,
                "optimizer": spec.optimizer,
                "method_family": spec.method_family,
                "config_id": spec.config_id,
                "lr": spec.lr,
                "weight_decay": spec.weight_decay,
                "examples_seen": examples_seen,
                "step": step,
                "eval_loss": eval_loss,
                "eval_acc": eval_acc,
                "effective_lr_multiplier_mean": finite_mean(metrics["effective_lr_multiplier"]),
                "damping_coeff_mean": finite_mean(metrics["damping_coeff"]),
                "delta_rms_pre_mean": finite_mean(metrics["delta_rms_pre"]),
                "delta_rms_post_mean": finite_mean(metrics["delta_rms_post"]),
                "velocity_rms_ema_mean": finite_mean(metrics["velocity_rms_ema"]),
            }
        )

    while examples_seen < cfg.example_budget:
        if examples_seen >= next_eval:
            append_eval()
            next_eval += cfg.eval_every_examples
            if not math.isfinite(eval_points[-1][1]):
                nonfinite_count += 1
                diverged = True
                divergence_reason = "nonfinite_eval"
                break
        batch_size = min(cfg.batch_size, cfg.example_budget - examples_seen)
        idx = batches[step].to(device)
        optimizer.zero_grad()
        model.train()
        loss = F.cross_entropy(model(x_train[idx]), y_train[idx])
        if not torch.isfinite(loss):
            nonfinite_count += 1
            diverged = True
            divergence_reason = "nonfinite_train_loss"
            break
        loss.backward()
        try:
            info = optimizer.step()
        except FloatingPointError:
            nonfinite_count += 1
            diverged = True
            divergence_reason = "nonfinite_gradient"
            break
        for key, val in info.items():
            if key in metrics and math.isfinite(float(val)):
                metrics[key].append(float(val))
        examples_seen += int(batch_size)
        step += 1
        if step >= len(batches):
            break

    final_loss, final_acc = evaluate(model, x_eval, y_eval)
    if not math.isfinite(final_loss):
        nonfinite_count += 1
        diverged = True
        if not divergence_reason:
            divergence_reason = "nonfinite_final_eval"
    if final_loss > cfg.stable_loss_threshold:
        diverged = True
        if not divergence_reason:
            divergence_reason = f"final_loss_gt_{cfg.stable_loss_threshold:g}"
    if final_acc < cfg.stable_acc_threshold:
        diverged = True
        if not divergence_reason:
            divergence_reason = f"final_acc_lt_{cfg.stable_acc_threshold:g}"
    if not eval_points or eval_points[-1][0] != examples_seen:
        append_eval()

    wall = time.perf_counter() - started
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    peak_gpu_mb = float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0
    pbytes = param_bytes(model)
    fill_loss = cfg.stable_loss_threshold if diverged else final_loss
    summary = {
        "run_id": cfg.run_id,
        "task": task.name,
        "architecture": task.architecture,
        "seed": seed,
        "optimizer": spec.optimizer,
        "method_family": spec.method_family,
        "method_identity": spec.method_identity,
        "is_proxy": str(spec.is_proxy).lower(),
        "proxy_target": spec.proxy_target,
        "config_id": spec.config_id,
        "lr": spec.lr,
        "weight_decay": spec.weight_decay,
        "beta1": spec.beta1,
        "beta2": spec.beta2,
        "update_rms_cap": spec.update_rms_cap if spec.optimizer == "adamw_update_rms_clip" else "",
        "post_update_norm_cap": spec.post_update_norm_cap if spec.optimizer == "adamw_post_update_norm_cap" else "",
        "damping_target_rms": spec.damping_target_rms if spec.optimizer in {"vradam_damping", "vradam_damping_disabled"} else "",
        "damping_strength": spec.damping_strength if spec.optimizer in {"vradam_damping", "vradam_damping_disabled"} else "",
        "damping_min_coeff": spec.damping_min_coeff if spec.optimizer in {"vradam_damping", "vradam_damping_disabled"} else "",
        "damping_beta": spec.damping_beta if spec.optimizer in {"vradam_damping", "vradam_damping_disabled"} else "",
        "example_budget": cfg.example_budget,
        "examples_seen": examples_seen,
        "steps_completed": step,
        "early_loss_auc": auc_over_examples(eval_points, cfg.example_budget, fill_loss),
        "final_loss": final_loss,
        "final_acc": final_acc,
        "stable": (not diverged) and nonfinite_count == 0 and examples_seen >= cfg.example_budget,
        "diverged": diverged,
        "divergence_reason": divergence_reason,
        "nonfinite_count": nonfinite_count,
        "mask_keep_frac_mean": finite_mean(metrics["mask_keep_frac"]),
        "update_rms_pre_mean": finite_mean(metrics["update_rms_pre"]),
        "update_norm_pre_mean": finite_mean(metrics["update_norm_pre"]),
        "delta_rms_pre_mean": finite_mean(metrics["delta_rms_pre"]),
        "delta_norm_pre_mean": finite_mean(metrics["delta_norm_pre"]),
        "delta_rms_post_mean": finite_mean(metrics["delta_rms_post"]),
        "delta_norm_post_mean": finite_mean(metrics["delta_norm_post"]),
        "effective_lr_multiplier_mean": finite_mean(metrics["effective_lr_multiplier"]),
        "effective_lr_multiplier_min": min(metrics["effective_lr_multiplier"]) if metrics["effective_lr_multiplier"] else float("nan"),
        "damping_coeff_mean": finite_mean(metrics["damping_coeff"]),
        "damping_coeff_min": min(metrics["damping_coeff"]) if metrics["damping_coeff"] else float("nan"),
        "damping_active_frac": finite_mean(metrics["damping_active"]),
        "velocity_rms_ema_mean": finite_mean(metrics["velocity_rms_ema"]),
        "velocity_norm_ema_mean": finite_mean(metrics["velocity_norm_ema"]),
        "rms_clip_scale_mean": finite_mean(metrics["rms_clip_scale"]),
        "norm_cap_scale_mean": finite_mean(metrics["norm_cap_scale"]),
        "wall_time_sec": wall,
        "examples_per_sec": examples_seen / max(wall, EPS),
        "state_bytes_persistent": optimizer.state_bytes(),
        "state_bytes_transient_upper": optimizer.state_bytes() + pbytes + optimizer.transient_extra_bytes(),
        "transient_extra_bytes": optimizer.transient_extra_bytes(),
        "param_bytes": pbytes,
        "grad_bytes": pbytes,
        "peak_gpu_mem_mb": peak_gpu_mb,
        "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "data_source": task.source,
        "source": SOURCE,
    }
    logger.write(
        "eval",
        "eval",
        step,
        "ok" if summary["stable"] else "warning",
        metrics={
            "task": task.name,
            "seed": seed,
            "optimizer": spec.optimizer,
            "lr": spec.lr,
            "final_loss": final_loss,
            "final_acc": final_acc,
            "early_loss_auc": summary["early_loss_auc"],
            "stable": summary["stable"],
            "effective_lr_multiplier_mean": summary["effective_lr_multiplier_mean"],
            "damping_coeff_mean": summary["damping_coeff_mean"],
            "wall_time_sec": wall,
        },
        compute={"samples_seen": examples_seen, "optimizer_steps": step, "wall_clock_sec": wall},
        config={"config_id": spec.config_id, "device": cfg.device, "architecture": task.architecture},
    )
    return summary, curve_rows


def aggregate(seed_rows: list[dict[str, object]]) -> tuple[list[dict[str, object]], dict[tuple[str, str], dict[str, object]]]:
    grouped: dict[tuple[str, str, str], list[dict[str, object]]] = {}
    for row in seed_rows:
        grouped.setdefault((str(row["task"]), str(row["method_family"]), str(row["config_id"])), []).append(row)
    by_config: list[dict[str, object]] = []
    for (task, family, config_id), rows in sorted(grouped.items()):
        first = rows[0]
        by_config.append(
            {
                "source": SOURCE,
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
                "n": len(rows),
                "stable_count": sum(1 for r in rows if bool(r["stable"])),
                "divergence_count": sum(1 for r in rows if bool(r["diverged"])),
                "nonfinite_count": sum(int(r["nonfinite_count"]) for r in rows),
                "early_loss_auc_mean": finite_mean(float(r["early_loss_auc"]) for r in rows),
                "early_loss_auc_std": finite_std(float(r["early_loss_auc"]) for r in rows),
                "final_loss_mean": finite_mean(float(r["final_loss"]) for r in rows),
                "final_loss_std": finite_std(float(r["final_loss"]) for r in rows),
                "final_acc_mean": finite_mean(float(r["final_acc"]) for r in rows),
                "final_acc_std": finite_std(float(r["final_acc"]) for r in rows),
                "mask_keep_frac_mean": finite_mean(float(r["mask_keep_frac_mean"]) for r in rows),
                "update_rms_pre_mean": finite_mean(float(r["update_rms_pre_mean"]) for r in rows),
                "delta_rms_pre_mean": finite_mean(float(r["delta_rms_pre_mean"]) for r in rows),
                "delta_rms_post_mean": finite_mean(float(r["delta_rms_post_mean"]) for r in rows),
                "delta_norm_post_mean": finite_mean(float(r["delta_norm_post_mean"]) for r in rows),
                "effective_lr_multiplier_mean": finite_mean(float(r["effective_lr_multiplier_mean"]) for r in rows),
                "effective_lr_multiplier_min": finite_mean(float(r["effective_lr_multiplier_min"]) for r in rows),
                "damping_coeff_mean": finite_mean(float(r["damping_coeff_mean"]) for r in rows),
                "damping_coeff_min": finite_mean(float(r["damping_coeff_min"]) for r in rows),
                "damping_active_frac": finite_mean(float(r["damping_active_frac"]) for r in rows),
                "velocity_rms_ema_mean": finite_mean(float(r["velocity_rms_ema_mean"]) for r in rows),
                "rms_clip_scale_mean": finite_mean(float(r["rms_clip_scale_mean"]) for r in rows),
                "norm_cap_scale_mean": finite_mean(float(r["norm_cap_scale_mean"]) for r in rows),
                "wall_time_sec_mean": finite_mean(float(r["wall_time_sec"]) for r in rows),
                "examples_per_sec_mean": finite_mean(float(r["examples_per_sec"]) for r in rows),
                "state_bytes_persistent": int(first["state_bytes_persistent"]),
                "state_bytes_transient_upper": int(first["state_bytes_transient_upper"]),
                "transient_extra_bytes": int(first["transient_extra_bytes"]),
                "peak_gpu_mem_mb_mean": finite_mean(float(r["peak_gpu_mem_mb"]) for r in rows),
                "max_rss_mb_mean": finite_mean(float(r["max_rss_mb"]) for r in rows),
            }
        )

    best: dict[tuple[str, str], dict[str, object]] = {}
    for row in by_config:
        key = (str(row["task"]), str(row["method_family"]))
        rank = (
            -int(row["stable_count"]),
            int(row["divergence_count"]),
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
            -int(prior["stable_count"]),
            int(prior["divergence_count"]),
            int(prior["nonfinite_count"]),
            float(prior["early_loss_auc_mean"]),
            float(prior["final_loss_mean"]),
            -float(prior["final_acc_mean"]),
        )
        if rank < prior_rank:
            best[key] = row
    return by_config, best


def largest_stable_lr(rows: list[dict[str, object]]) -> float:
    stable = [float(r["lr"]) for r in rows if int(r["stable_count"]) == int(r["n"])]
    return max(stable) if stable else 0.0


def stability_rows(
    by_config: list[dict[str, object]],
    best: dict[tuple[str, str], dict[str, object]],
    clean_lr: float,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    by_task_family: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in by_config:
        by_task_family.setdefault((str(row["task"]), str(row["method_family"])), []).append(row)
    families = sorted({family for _, family in by_task_family})
    out: list[dict[str, object]] = []
    stable_band: dict[str, dict[str, float]] = {}
    for task in sorted({task for task, _ in by_task_family}):
        adam_rows = by_task_family.get((task, "adamw"), [])
        adam_largest = largest_stable_lr(adam_rows)
        adam_best = best.get((task, "adamw"))
        for family in families:
            rows = by_task_family.get((task, family), [])
            if not rows:
                continue
            fam_best = best[(task, family)]
            fully_stable = [r for r in rows if int(r["stable_count"]) == int(r["n"])]
            largest_row = max(fully_stable, key=lambda r: (float(r["lr"]), -float(r["early_loss_auc_mean"]))) if fully_stable else fam_best
            largest = largest_stable_lr(rows)
            clean_gap = float("nan")
            if adam_best is not None:
                fam_clean = [r for r in rows if abs(float(r["lr"]) - clean_lr) < EPS and float(r["weight_decay"]) == float(adam_best["weight_decay"])]
                adam_clean = [r for r in adam_rows if abs(float(r["lr"]) - clean_lr) < EPS and float(r["weight_decay"]) == float(adam_best["weight_decay"])]
                if fam_clean and adam_clean:
                    clean_gap = (float(fam_clean[0]["early_loss_auc_mean"]) - float(adam_clean[0]["early_loss_auc_mean"])) / max(
                        abs(float(adam_clean[0]["early_loss_auc_mean"])), EPS
                    )
            wall_ratio = float("nan")
            if adam_best is not None and float(adam_best["wall_time_sec_mean"]) > 0:
                wall_ratio = float(fam_best["wall_time_sec_mean"]) / float(adam_best["wall_time_sec_mean"])
            early_gap = float("nan")
            final_gap = float("nan")
            acc_gap = float("nan")
            if adam_best is not None:
                early_gap = (float(fam_best["early_loss_auc_mean"]) - float(adam_best["early_loss_auc_mean"])) / max(
                    abs(float(adam_best["early_loss_auc_mean"])), EPS
                )
                final_gap = (float(fam_best["final_loss_mean"]) - float(adam_best["final_loss_mean"])) / max(
                    abs(float(adam_best["final_loss_mean"])), EPS
                )
                acc_gap = float(fam_best["final_acc_mean"]) - float(adam_best["final_acc_mean"])
            out.append(
                {
                    "source": SOURCE,
                    "task": task,
                    "method_family": family,
                    "best_config_id": fam_best["config_id"],
                    "largest_stable_config_id": largest_row["config_id"],
                    "best_lr": fam_best["lr"],
                    "largest_stable_lr": largest,
                    "adamw_largest_stable_lr": adam_largest,
                    "stable_lr_expansion": largest > adam_largest,
                    "stable_lr_ratio_vs_adamw": largest / max(adam_largest, EPS) if adam_largest > 0 else float("inf") if largest > 0 else 1.0,
                    "early_auc_gap_vs_tuned_adamw": early_gap,
                    "final_loss_gap_vs_tuned_adamw": final_gap,
                    "final_acc_gap_pp_vs_tuned_adamw": acc_gap * 100.0 if math.isfinite(acc_gap) else float("nan"),
                    "clean_lr_early_auc_gap_vs_adamw": clean_gap,
                    "divergence_count": fam_best["divergence_count"],
                    "nonfinite_count": fam_best["nonfinite_count"],
                    "largest_stable_divergence_count": largest_row["divergence_count"],
                    "largest_stable_nonfinite_count": largest_row["nonfinite_count"],
                    "effective_lr_multiplier_mean": largest_row["effective_lr_multiplier_mean"],
                    "damping_coeff_mean": largest_row["damping_coeff_mean"],
                    "damping_active_frac": largest_row["damping_active_frac"],
                    "delta_rms_pre_mean": largest_row["delta_rms_pre_mean"],
                    "delta_rms_post_mean": largest_row["delta_rms_post_mean"],
                    "wall_ratio_vs_tuned_adamw": wall_ratio,
                    "state_bytes_persistent": fam_best["state_bytes_persistent"],
                    "state_bytes_transient_upper": fam_best["state_bytes_transient_upper"],
                }
            )
            stable_band.setdefault(task, {})[family] = largest
    vr_expands = any(
        bool(r["stable_lr_expansion"]) for r in out if str(r["method_family"]) == "vradam_damping"
    )
    vr_rows = [r for r in out if str(r["method_family"]) == "vradam_damping"]
    clip_rows = [r for r in out if str(r["method_family"]) in {"adamw_update_rms_clip", "adamw_post_update_norm_cap"}]
    lower_lr_adamw_matches = False
    clipping_matches = False
    for vr in vr_rows:
        if float(vr["effective_lr_multiplier_mean"]) < 0.9:
            lower_lr_adamw_matches = True
        for ctrl in clip_rows:
            if str(ctrl["task"]) != str(vr["task"]):
                continue
            if float(ctrl["largest_stable_lr"]) >= float(vr["largest_stable_lr"]) and float(ctrl["early_auc_gap_vs_tuned_adamw"]) <= float(vr["early_auc_gap_vs_tuned_adamw"]) + 0.001:
                clipping_matches = True
    wall_bad = any(
        math.isfinite(float(r["wall_ratio_vs_tuned_adamw"])) and float(r["wall_ratio_vs_tuned_adamw"]) > 1.25
        for r in vr_rows
    )
    if not vr_expands:
        decision = "stop_no_stable_lr_band_expansion"
    elif clipping_matches:
        decision = "stop_update_clipping_control_matches"
    elif lower_lr_adamw_matches:
        decision = "stop_effective_lr_reduction"
    elif wall_bad:
        decision = "stop_wall_ratio_gt_1p25"
    else:
        decision = "admit_image_smoke"
    gate = {
        "decision": decision,
        "image_smoke_admitted": decision == "admit_image_smoke",
        "vradam_digits_expands_stable_lr": vr_expands,
        "update_clipping_or_norm_cap_matches": clipping_matches,
        "effective_lr_reduction_flag": lower_lr_adamw_matches,
        "wall_ratio_gt_1p25": wall_bad,
        "stable_band": stable_band,
    }
    return out, gate


def seed_pairs(seed_rows: list[dict[str, object]], best: dict[tuple[str, str], dict[str, object]]) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    tasks = sorted({str(r["task"]) for r in seed_rows})
    families = sorted({str(r["method_family"]) for r in seed_rows if str(r["method_family"]) != "adamw"})
    for task in tasks:
        adam_best = best.get((task, "adamw"))
        if adam_best is None:
            continue
        adam_rows = {
            int(r["seed"]): r
            for r in seed_rows
            if str(r["task"]) == task and str(r["config_id"]) == str(adam_best["config_id"])
        }
        for family in families:
            fam_best = best.get((task, family))
            if fam_best is None:
                continue
            fam_rows = {
                int(r["seed"]): r
                for r in seed_rows
                if str(r["task"]) == task and str(r["config_id"]) == str(fam_best["config_id"])
            }
            signs_loss: list[str] = []
            signs_acc: list[str] = []
            signs_auc: list[str] = []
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
                        "source": SOURCE,
                        "task": task,
                        "seed": seed,
                        "optimizer": family,
                        "method_family": family,
                        "lr": fam_best["lr"],
                        "candidate_config_id": fam_best["config_id"],
                        "ref_optimizer": "adamw",
                        "ref_config_id": adam_best["config_id"],
                        "final_loss_delta": loss_delta,
                        "final_acc_delta_pp": acc_delta * 100.0,
                        "early_auc_delta_frac": auc_delta / max(abs(float(a["early_loss_auc"])), EPS),
                    }
                )
            out.append(
                {
                    "source": SOURCE,
                    "task": task,
                    "seed": "signs",
                    "optimizer": family,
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


def normalized_rows(best: dict[tuple[str, str], dict[str, object]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    tasks = sorted({task for task, _ in best})
    for task in tasks:
        adam = best.get((task, "adamw"))
        if adam is None:
            continue
        for family in sorted({family for t, family in best if t == task}):
            cand = best[(task, family)]
            loss_gap = (float(cand["final_loss_mean"]) - float(adam["final_loss_mean"])) / max(abs(float(adam["final_loss_mean"])), EPS)
            acc_gap = float(cand["final_acc_mean"]) - float(adam["final_acc_mean"])
            early_gap = (float(cand["early_loss_auc_mean"]) - float(adam["early_loss_auc_mean"])) / max(abs(float(adam["early_loss_auc_mean"])), EPS)
            state_ok = int(cand["state_bytes_persistent"]) <= int(adam["state_bytes_persistent"]) + 16
            rows.append(
                {
                    "source": SOURCE,
                    "task": task,
                    "architecture": cand["architecture"],
                    "seed": "",
                    "optimizer": cand["optimizer"],
                    "method_identity": cand["method_identity"],
                    "is_proxy": cand["is_proxy"],
                    "proxy_target": cand["proxy_target"],
                    "lr": cand["lr"],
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
                    "state_saving_vs_ref": 1.0 - float(cand["state_bytes_persistent"]) / max(float(adam["state_bytes_persistent"]), EPS),
                    "loss_gap_vs_ref": loss_gap,
                    "acc_gap_vs_ref_pp": acc_gap,
                    "early_auc_gap_vs_ref_frac": early_gap,
                    "loss_ok": str(loss_gap <= 0.01).lower(),
                    "acc_ok": str(acc_gap >= -0.005).lower(),
                    "early_ok": str(early_gap <= 0.03).lower(),
                    "state_ok": str(state_ok).lower(),
                    "not_dominated": "",
                    "dominated_by": "",
                    "gate_pass": "",
                }
            )
    return rows


def run_methodology_gate(output_dir: Path) -> dict[str, object]:
    out_dir = output_dir / "methodology_gate"
    cmd = [
        sys.executable,
        str(METHODOLOGY_CLI),
        "--normalized-csv",
        str(output_dir / "normalized_methodology.csv"),
        "--seed-csv",
        str(output_dir / "seed_pairs.csv"),
        "--source",
        SOURCE,
        "--out-dir",
        str(out_dir),
    ]
    started = time.perf_counter()
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    result = {
        "path": str(out_dir / "summary.json"),
        "command": "uv run python " + " ".join(shlex.quote(x) for x in [str(METHODOLOGY_CLI), "--normalized-csv", str(output_dir / "normalized_methodology.csv"), "--seed-csv", str(output_dir / "seed_pairs.csv"), "--source", SOURCE, "--out-dir", str(out_dir)]),
        "returncode": proc.returncode,
        "stdout": proc.stdout[-4000:],
        "stderr": proc.stderr[-4000:],
        "wall_sec": time.perf_counter() - started,
    }
    if proc.returncode == 0 and (out_dir / "summary.json").exists():
        try:
            result["summary"] = json.loads((out_dir / "summary.json").read_text(encoding="utf-8")).get("summary", {})
        except json.JSONDecodeError:
            result["summary"] = {}
    return result


def fmt_float(value: object, digits: int = 4) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "nan"
    return f"{v:.{digits}f}" if math.isfinite(v) else "nan"


def write_report(
    cfg: Config,
    command: str,
    by_config: list[dict[str, object]],
    best: dict[tuple[str, str], dict[str, object]],
    stability: list[dict[str, object]],
    gate: dict[str, object],
    pairs: list[dict[str, object]],
    artifacts: dict[str, str],
    methodology: dict[str, object] | None,
    total_wall: float,
) -> None:
    cfg.report_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    lines.append("# C61 VRAdam Velocity Damping")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append(f"Decision: **{gate['decision']}**.")
    lines.append(
        "This fast-lane probe used a local VRAdam-style proxy: AdamW computes its normal adaptive update, then the parameter delta is damped when update RMS exceeds the configured velocity target. No external VRAdam source code was used."
    )
    lines.append("")
    lines.append("## Proxy Boundary And Exclusions")
    lines.append("")
    lines.append("- `vradam_damping` is a local update-velocity damping proxy, not a faithful reproduction of an external package.")
    lines.append("- Damping is applied to the optimizer update/delta after AdamW m/v computation; gradients are not clipped.")
    lines.append("- Weight decay remains decoupled AdamW weight decay; no C57-style weight-decay scaling is used.")
    lines.append("- Exact C-AdamW follows the C37/C40/C43 convention: mask AdamW update coordinates where `(update * grad) > 0`, rescale kept coordinates by `numel / kept`, and use the same m/v state.")
    lines.append("- Matched update-RMS clipping and post-update norm cap are controls, not candidate methods.")
    lines.append("- This lane excludes AGC, RMS update clipping as candidate, global gradient clipping, spike reset, Orthogonal-AdamW, Muon, MARS, and Oja-state optimizers.")
    lines.append("")
    lines.append("## Commands")
    lines.append("")
    lines.append(f"- Run ID: `{cfg.run_id}`")
    lines.append(f"- Main command: `{command}`")
    lines.append(f"- Methodology command: `{methodology.get('command') if methodology else 'not run'}`")
    lines.append(f"- Device: `{cfg.device}`; torch threads: `{cfg.torch_threads}`; runtime: {total_wall:.2f} sec")
    lines.append(f"- Tasks: `{','.join(cfg.tasks)}`; seeds: `{','.join(str(s) for s in cfg.seeds)}`")
    lines.append(f"- LR grid: `{','.join(str(v) for v in cfg.lrs)}`; WD grid: `{','.join(str(v) for v in cfg.weight_decays)}`")
    lines.append("")
    lines.append("## Digits Gate Table")
    lines.append("")
    lines.append("| task | method | best lr | largest stable lr | vs AdamW band | early AUC gap | clean AUC gap | final loss gap | acc gap pp | eff LR mult at band | damp coeff | active frac | wall ratio | stable expand |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in sorted(stability, key=lambda r: (str(r["task"]), str(r["method_family"]))):
        lines.append(
            "| {task} | {method} | {best_lr:g} | {largest:g} | {ratio:.3f} | {auc:.2%} | {clean:.2%} | {loss:.2%} | {acc:.3f} | {mult:.3f} | {damp:.3f} | {active:.3f} | {wall:.3f} | {expand} |".format(
                task=row["task"],
                method=row["method_family"],
                best_lr=float(row["best_lr"]),
                largest=float(row["largest_stable_lr"]),
                ratio=float(row["stable_lr_ratio_vs_adamw"]),
                auc=float(row["early_auc_gap_vs_tuned_adamw"]),
                clean=float(row["clean_lr_early_auc_gap_vs_adamw"]),
                loss=float(row["final_loss_gap_vs_tuned_adamw"]),
                acc=float(row["final_acc_gap_pp_vs_tuned_adamw"]),
                mult=float(row["effective_lr_multiplier_mean"]),
                damp=float(row["damping_coeff_mean"]) if math.isfinite(float(row["damping_coeff_mean"])) else float("nan"),
                active=float(row["damping_active_frac"]) if math.isfinite(float(row["damping_active_frac"])) else float("nan"),
                wall=float(row["wall_ratio_vs_tuned_adamw"]) if math.isfinite(float(row["wall_ratio_vs_tuned_adamw"])) else float("nan"),
                expand="yes" if bool(row["stable_lr_expansion"]) else "no",
            )
        )
    lines.append("")
    lines.append("Diagnostics in the gate table are taken from each method's largest fully stable LR, while early/final metric gaps use the best tuned row against tuned AdamW.")
    lines.append("")
    lines.append("## Divergence By LR")
    lines.append("")
    lines.append("Compact view for `weight_decay=0`; full LR/WD grid is in `aggregate.csv`.")
    lines.append("")
    lines.append("| method | lr | stable seeds | divergence | nonfinite | final loss | final acc | eff LR mult | delta RMS pre/post |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    lr_rows = [
        r
        for r in by_config
        if str(r["task"]) == "sklearn_digits" and abs(float(r["weight_decay"])) < EPS
    ]
    for row in sorted(lr_rows, key=lambda r: (str(r["method_family"]), float(r["lr"]))):
        lines.append(
            "| {method} | {lr:g} | {stable}/{n} | {div} | {nf} | {loss:.4f} | {acc:.4f} | {mult:.3f} | {pre:.4f}/{post:.4f} |".format(
                method=row["method_family"],
                lr=float(row["lr"]),
                stable=row["stable_count"],
                n=row["n"],
                div=row["divergence_count"],
                nf=row["nonfinite_count"],
                loss=float(row["final_loss_mean"]),
                acc=float(row["final_acc_mean"]),
                mult=float(row["effective_lr_multiplier_mean"]) if math.isfinite(float(row["effective_lr_multiplier_mean"])) else float("nan"),
                pre=float(row["delta_rms_pre_mean"]),
                post=float(row["delta_rms_post_mean"]),
            )
        )
    lines.append("")
    lines.append("## Best Config Metrics")
    lines.append("")
    lines.append("| task | method | config | stable seeds | div | nonfinite | early AUC | final loss | final acc | delta RMS pre/post | persistent | transient upper |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key in sorted(best):
        row = best[key]
        lines.append(
            "| {task} | {method} | `{cfgid}` | {stable}/{n} | {div} | {nf} | {auc:.6f} | {loss:.6f} | {acc:.4f} | {pre:.4f}/{post:.4f} | {state} | {transient} |".format(
                task=row["task"],
                method=row["method_family"],
                cfgid=row["config_id"],
                stable=row["stable_count"],
                n=row["n"],
                div=row["divergence_count"],
                nf=row["nonfinite_count"],
                auc=float(row["early_loss_auc_mean"]),
                loss=float(row["final_loss_mean"]),
                acc=float(row["final_acc_mean"]),
                pre=float(row["delta_rms_pre_mean"]),
                post=float(row["delta_rms_post_mean"]),
                state=row["state_bytes_persistent"],
                transient=row["state_bytes_transient_upper"],
            )
        )
    lines.append("")
    lines.append("## Seed Signs")
    lines.append("")
    lines.append("Signs are candidate minus tuned AdamW: `-` is better for final loss and early AUC, `+` is better for accuracy.")
    lines.append("")
    lines.append("| task | method | loss signs | acc signs | early AUC signs |")
    lines.append("|---|---|---:|---:|---:|")
    for row in pairs:
        if str(row["seed"]) == "signs":
            lines.append(f"| {row['task']} | {row['method_family']} | {row['final_loss_delta']} | {row['final_acc_delta_pp']} | {row['early_auc_delta_frac']} |")
    lines.append("")
    lines.append("## Methodology Gate")
    lines.append("")
    if methodology:
        lines.append(f"- Summary path: `{methodology.get('path')}`")
        lines.append(f"- Return code: `{methodology.get('returncode')}`")
        if isinstance(methodology.get("summary"), dict):
            summary = methodology["summary"]
            lines.append(f"- Decision: `{summary.get('decision', 'unknown')}`; caught flags: `{summary.get('caught_flag_count', 'unknown')}`; clear checks: `{summary.get('clear_check_count', 'unknown')}`")
    else:
        lines.append("- Not run.")
    lines.append("")
    lines.append("## Image Smoke Decision")
    lines.append("")
    lines.append(f"Image smoke admitted: **{'yes' if gate['image_smoke_admitted'] else 'no'}**.")
    if not gate["image_smoke_admitted"]:
        lines.append("No <=2GB image smoke was launched because the CPU digits gate did not justify expansion under the requested stop criteria.")
    lines.append("")
    lines.append("## Artifacts")
    lines.append("")
    for name, path in artifacts.items():
        lines.append(f"- `{name}`: `{path}`")
    lines.append("")
    lines.append("## Recommendation")
    lines.append("")
    if gate["decision"] == "admit_image_smoke":
        lines.append("Recommend a bounded <=2GB image smoke before any larger run; the digits gate showed stable-LR expansion without a matched control explanation.")
    elif gate["decision"] == "stop_effective_lr_reduction":
        lines.append("Stop this proxy as a VRAdam continuation candidate: the damping primarily lowered the effective LR, so a lower-LR AdamW or update-space cap is the cleaner explanation.")
    elif gate["decision"] == "stop_update_clipping_control_matches":
        lines.append("Stop this proxy: update-space clipping/norm-cap controls match or dominate the stability gain, so the result does not isolate VRAdam-style velocity damping.")
    elif gate["decision"] == "stop_wall_ratio_gt_1p25":
        lines.append("Stop this proxy: wall time exceeded the 1.25x AdamW budget without a metric-linked stability advantage.")
    else:
        lines.append("Stop at digits: VRAdam-style damping did not expand the non-divergent LR band versus widened-grid tuned AdamW.")
    lines.append("")
    lines.append("## Limitations")
    lines.append("")
    lines.append("- CPU sklearn digits is a fast-lane stress probe, not convergence evidence for larger image or language models.")
    lines.append("- The stability rule combines nonfinite checks with final-loss and final-accuracy thresholds; it is intentionally conservative for high-LR stress.")
    lines.append("- The damping target is hand-set for the proxy; a faithful VRAdam source could make different choices.")
    lines.append("- Single-machine CPU timing does not establish GPU or fused-kernel wall ratios.")
    lines.append("- Transient memory is an upper-bound accounting field, not a measured fused optimizer workspace.")
    lines.append("")
    lines.append("## Changed Files")
    lines.append("")
    lines.append(f"- `{OWNED / 'vradam_velocity_damping_probe.py'}`")
    lines.append(f"- `{cfg.report_path}`")
    cfg.report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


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
            "lrs": cfg.lrs,
            "weight_decays": cfg.weight_decays,
            "device": cfg.device,
        },
        message="C61 VRAdam-style velocity damping probe starting",
    )
    started = time.perf_counter()
    specs = make_specs(cfg)
    seed_rows: list[dict[str, object]] = []
    curve_rows: list[dict[str, object]] = []
    for task_name in cfg.tasks:
        for seed in cfg.seeds:
            set_deterministic(seed, cfg.torch_threads)
            task = load_task(task_name, seed, cfg)
            device = torch.device(cfg.device)
            base_model = make_model(task, device)
            base_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
            max_steps = math.ceil(cfg.example_budget / cfg.batch_size)
            batches = [make_indices(task.x_train.shape[0], cfg.batch_size, seed, i) for i in range(max_steps + 2)]
            for spec in specs:
                summary, curves = run_one(seed, task, spec, base_state, batches, cfg, logger)
                seed_rows.append(summary)
                curve_rows.extend(curves)

    by_config, best = aggregate(seed_rows)
    stability, gate = stability_rows(by_config, best, cfg.clean_lr)
    pairs = seed_pairs(seed_rows, best)
    norm = normalized_rows(best)
    artifacts = {
        "seed_results": str(cfg.output_dir / "seed_results.csv"),
        "eval_curves": str(cfg.output_dir / "eval_curves.csv"),
        "aggregate": str(cfg.output_dir / "aggregate.csv"),
        "stability_gate": str(cfg.output_dir / "stability_gate.csv"),
        "seed_pairs": str(cfg.output_dir / "seed_pairs.csv"),
        "normalized_methodology": str(cfg.output_dir / "normalized_methodology.csv"),
        "summary": str(cfg.output_dir / "summary.json"),
        "events": str(cfg.output_dir / "events.jsonl"),
        "report": str(cfg.report_path),
    }
    write_csv(Path(artifacts["seed_results"]), seed_rows)
    write_csv(Path(artifacts["eval_curves"]), curve_rows)
    write_csv(Path(artifacts["aggregate"]), by_config)
    write_csv(Path(artifacts["stability_gate"]), stability)
    write_csv(Path(artifacts["seed_pairs"]), pairs)
    write_csv(Path(artifacts["normalized_methodology"]), norm)
    methodology = run_methodology_gate(cfg.output_dir) if cfg.run_methodology else None
    if methodology:
        artifacts["methodology_gate"] = str(methodology.get("path", ""))
    total_wall = time.perf_counter() - started
    summary = {
        "run_id": cfg.run_id,
        "decision": gate["decision"],
        "image_smoke_admitted": gate["image_smoke_admitted"],
        "gate": gate,
        "artifacts": artifacts,
        "tasks": cfg.tasks,
        "seeds": cfg.seeds,
        "example_budget": cfg.example_budget,
        "command": command,
        "methodology": methodology,
        "total_wall_sec": total_wall,
        "source_proxy_notes": {
            "vradam_damping": "local update-RMS velocity damping proxy; no external source code used",
            "exact_c_adamw": "mask AdamW update coordinates where update*grad > 0 and rescale by kept fraction",
        },
    }
    write_json(Path(artifacts["summary"]), summary)
    write_report(cfg, command, by_config, best, stability, gate, pairs, artifacts, methodology, total_wall)
    logger.write("run_end", "done", 0, "completed", metrics={"total_wall_sec": total_wall}, artifacts=artifacts)
    return summary


def default_run_id(smoke: bool) -> str:
    suffix = "smoke" if smoke else "digits"
    return f"C61_vradam_velocity_damping_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{suffix}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", default="sklearn_digits")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--example-budget", type=int, default=4096)
    parser.add_argument("--eval-every-examples", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--digits-train-size", type=int, default=1200)
    parser.add_argument("--digits-eval-size", type=int, default=360)
    parser.add_argument("--image-train-size", type=int, default=1536)
    parser.add_argument("--image-eval-size", type=int, default=512)
    parser.add_argument("--lrs", default="0.001,0.003,0.01,0.03,0.1,0.3,1.0")
    parser.add_argument("--weight-decays", default="0,0.01")
    parser.add_argument("--update-rms-cap", type=float, default=0.03)
    parser.add_argument("--post-update-norm-cap", type=float, default=4.0)
    parser.add_argument("--damping-target-rms", type=float, default=0.03)
    parser.add_argument("--damping-strength", type=float, default=1.0)
    parser.add_argument("--damping-min-coeff", type=float, default=0.05)
    parser.add_argument("--damping-beta", type=float, default=0.95)
    parser.add_argument("--stable-loss-threshold", type=float, default=10.0)
    parser.add_argument("--stable-acc-threshold", type=float, default=0.15)
    parser.add_argument("--clean-lr", type=float, default=0.003)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--report-path", type=Path, default=REPORT)
    parser.add_argument("--run-id", default="")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--skip-methodology", action="store_true")
    args = parser.parse_args(argv)

    if args.smoke:
        args.tasks = "sklearn_digits"
        args.seeds = "0"
        args.example_budget = min(args.example_budget, 512)
        args.eval_every_examples = min(args.eval_every_examples, 128)
        args.lrs = "0.003,0.1"
        args.weight_decays = "0"

    run_id = args.run_id or default_run_id(args.smoke)
    output_dir = args.output_dir or (OWNED / "artifacts" / run_id)
    cfg = Config(
        tasks=parse_tasks(args.tasks),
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
        update_rms_cap=args.update_rms_cap,
        post_update_norm_cap=args.post_update_norm_cap,
        damping_target_rms=args.damping_target_rms,
        damping_strength=args.damping_strength,
        damping_min_coeff=args.damping_min_coeff,
        damping_beta=args.damping_beta,
        stable_loss_threshold=args.stable_loss_threshold,
        stable_acc_threshold=args.stable_acc_threshold,
        clean_lr=args.clean_lr,
        device=args.device,
        torch_threads=args.torch_threads,
        output_dir=output_dir,
        report_path=args.report_path,
        run_id=run_id,
        smoke=args.smoke,
        run_methodology=not args.skip_methodology,
    )
    command = "uv run python " + " ".join(shlex.quote(part) for part in [str(Path(__file__)), *sys.argv[1:]])
    summary = run(cfg, command)
    print(json.dumps(json_safe(summary), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
