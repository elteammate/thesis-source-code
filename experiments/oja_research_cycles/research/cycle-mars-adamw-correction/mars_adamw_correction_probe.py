#!/usr/bin/env python3
"""C56 MARS-AdamW correction proxy probe."""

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
FAMILIES = (
    "adamw",
    "cautious_adamw",
    "mars_adamw_proxy",
    "mars_gamma0",
    "adamw_ct_clip",
    "mars_no_prev_buffer",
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


class TinyMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int, classes: int = 10) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, classes))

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
    lr: float
    weight_decay: float
    schedule: str = "constant"
    beta1: float = 0.95
    beta2: float = 0.99
    gamma: float = 0.025
    clip_correction: bool = True

    @property
    def method_family(self) -> str:
        return self.optimizer

    @property
    def effective_gamma(self) -> float:
        if self.optimizer in {"mars_gamma0", "adamw_ct_clip"}:
            return 0.0
        return self.gamma

    @property
    def uses_prev_grad(self) -> bool:
        return self.optimizer == "mars_adamw_proxy"

    @property
    def is_proxy(self) -> bool:
        return self.optimizer in {"mars_adamw_proxy", "mars_no_prev_buffer"}

    @property
    def proxy_target(self) -> str:
        if self.optimizer == "mars_adamw_proxy":
            return "MARS-approx AdamW previous-gradient correction"
        if self.optimizer == "mars_no_prev_buffer":
            return "MARS correction with previous-gradient buffer ablated"
        return ""

    @property
    def config_id(self) -> str:
        extra = ""
        if self.optimizer.startswith("mars") or self.optimizer == "adamw_ct_clip":
            extra = f"_g{self.effective_gamma:g}_clip{int(self.clip_correction)}"
        return f"{self.optimizer}_lr{self.lr:g}_wd{self.weight_decay:g}_sched{self.schedule}_b1{self.beta1:g}_b2{self.beta2:g}{extra}"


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
    gammas: tuple[float, ...]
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
    train_idx, eval_idx = train_test_split(np.arange(len(y)), train_size=train_n, test_size=eval_n, stratify=y.numpy(), random_state=seed)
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
    raise ValueError(task_name)


def make_model(task: TaskData, device: torch.device) -> nn.Module:
    return TinyCNN().to(device) if task.architecture == "tiny_cnn" else TinyMLP(task.in_dim, task.hidden).to(device)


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
    progress = min(max(float(examples_seen) / max(float(budget), 1.0), 0.0), 1.0)
    return float(base_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))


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


class MarsProbeOptimizer:
    def __init__(self, params: Iterable[nn.Parameter], spec: OptimizerSpec) -> None:
        self.params = [p for p in params if p.requires_grad]
        self.spec = spec
        self.step_idx = 0
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.last_grad = [torch.zeros_like(p) for p in self.params]

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    def state_bytes(self) -> int:
        bytes_ = sum((m.numel() + v.numel()) * 4 for m, v in zip(self.m, self.v))
        if self.spec.optimizer in {"mars_adamw_proxy", "mars_no_prev_buffer"}:
            bytes_ += sum(g.numel() * 4 for g in self.last_grad)
        return int(bytes_)

    def transient_extra_bytes(self) -> int:
        pbytes = int(sum(p.numel() * 4 for p in self.params))
        if self.spec.optimizer == "cautious_adamw":
            return pbytes
        if self.spec.optimizer in {"mars_adamw_proxy", "mars_gamma0", "adamw_ct_clip", "mars_no_prev_buffer"}:
            return pbytes
        return 0

    @torch.no_grad()
    def cautious_update(self, update: torch.Tensor, grad: torch.Tensor) -> tuple[torch.Tensor, float]:
        mask = update.mul(grad).gt(0)
        keep = int(mask.sum().item())
        if keep == 0:
            return torch.zeros_like(update), 0.0
        scale = float(mask.numel()) / float(keep)
        return update.mul(mask).mul(scale), keep / float(mask.numel())

    @torch.no_grad()
    def correction(self, grad: torch.Tensor, last_grad: torch.Tensor) -> tuple[torch.Tensor, float, float]:
        if self.spec.optimizer == "mars_no_prev_buffer":
            last_grad = torch.zeros_like(grad)
        if self.spec.optimizer in {"mars_gamma0", "adamw_ct_clip"}:
            gamma = 0.0
        else:
            gamma = self.spec.gamma
        raw = grad + (grad - last_grad).mul(gamma * (self.spec.beta1 / (1.0 - self.spec.beta1)))
        raw_norm = float(torch.linalg.vector_norm(raw).item())
        clipped = 0.0
        if self.spec.clip_correction and raw_norm > 1.0:
            raw = raw / raw_norm
            clipped = 1.0
        corr_norm = float(torch.linalg.vector_norm(raw).item())
        return raw, raw_norm, clipped if raw_norm > 0 else 0.0

    @torch.no_grad()
    def step(self, lr: float) -> dict[str, float]:
        self.step_idx += 1
        b1 = self.spec.beta1
        b2 = self.spec.beta2
        b1_corr = max(1.0 - b1**self.step_idx, EPS)
        b2_corr = max(1.0 - b2**self.step_idx, EPS)
        mask_keeps: list[float] = []
        clip_fracs: list[float] = []
        corr_norms: list[float] = []
        corr_cos: list[float] = []
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            grad = p.grad
            if not torch.isfinite(grad).all():
                raise FloatingPointError("nonfinite gradient")
            if self.spec.optimizer in {"mars_adamw_proxy", "mars_gamma0", "adamw_ct_clip", "mars_no_prev_buffer"}:
                c_t, c_norm, clipped = self.correction(grad, self.last_grad[i])
                clip_fracs.append(clipped)
                corr_norms.append(c_norm)
                denom_cos = torch.linalg.vector_norm(c_t) * torch.linalg.vector_norm(grad)
                if float(denom_cos) > EPS:
                    corr_cos.append(float(torch.dot(c_t.reshape(-1), grad.reshape(-1)).div(denom_cos).clamp(-1, 1).item()))
                update_source = c_t
            else:
                update_source = grad
            if self.spec.weight_decay:
                p.mul_(1.0 - lr * self.spec.weight_decay)
            m = self.m[i]
            v = self.v[i]
            m.mul_(b1).add_(update_source, alpha=1.0 - b1)
            v.mul_(b2).addcmul_(update_source, update_source, value=1.0 - b2)
            update = (m / b1_corr) / ((v / b2_corr).sqrt().add(1.0e-8))
            if self.spec.optimizer == "cautious_adamw":
                update, keep = self.cautious_update(update, grad)
                mask_keeps.append(keep)
            p.add_(update, alpha=-lr)
            if self.spec.optimizer == "mars_adamw_proxy":
                self.last_grad[i].copy_(grad)
        return {
            "mask_keep_frac": finite_mean(mask_keeps),
            "correction_clip_frac": finite_mean(clip_fracs),
            "correction_raw_norm": finite_mean(corr_norms),
            "correction_cos_to_grad": finite_mean(corr_cos),
        }


def make_specs(cfg: Config) -> list[OptimizerSpec]:
    specs: list[OptimizerSpec] = []
    for schedule in cfg.schedules:
        for wd in cfg.weight_decays:
            for lr in cfg.lrs:
                for fam in FAMILIES:
                    gammas = cfg.gammas if fam in {"mars_adamw_proxy", "mars_no_prev_buffer"} else (0.0,)
                    for gamma in gammas:
                        specs.append(OptimizerSpec(fam, lr, wd, schedule=schedule, gamma=gamma))
    return specs


def run_one(seed: int, task: TaskData, spec: OptimizerSpec, base_state: dict[str, torch.Tensor], batches: list[torch.Tensor], cfg: Config, logger: JsonlLogger) -> tuple[dict[str, object], list[dict[str, object]]]:
    set_deterministic(seed, cfg.torch_threads)
    device = torch.device(cfg.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = make_model(task, device)
    model.load_state_dict({k: v.clone().to(device) for k, v in base_state.items()})
    optimizer = MarsProbeOptimizer(model.parameters(), spec)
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
    mask_points: list[float] = []
    clip_points: list[float] = []
    corr_norms: list[float] = []
    corr_cos: list[float] = []
    started = time.perf_counter()
    while examples_seen < cfg.example_budget:
        if examples_seen >= next_eval:
            eval_loss, eval_acc = evaluate(model, x_eval, y_eval)
            eval_points.append((examples_seen, eval_loss))
            curve_rows.append({"task": task.name, "architecture": task.architecture, "seed": seed, "optimizer": spec.optimizer, "method_family": spec.method_family, "config_id": spec.config_id, "examples_seen": examples_seen, "step": step, "eval_loss": eval_loss, "eval_acc": eval_acc})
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
            info = optimizer.step(scheduled_lr(spec.lr, spec.schedule, examples_seen, cfg.example_budget))
            for values, key in ((mask_points, "mask_keep_frac"), (clip_points, "correction_clip_frac"), (corr_norms, "correction_raw_norm"), (corr_cos, "correction_cos_to_grad")):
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
    wall = time.perf_counter() - started
    pcount = param_count(model)
    persistent = optimizer.state_bytes()
    transient_extra = optimizer.transient_extra_bytes()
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
        "beta1": spec.beta1,
        "beta2": spec.beta2,
        "gamma": spec.effective_gamma,
        "clip_correction": str(spec.clip_correction).lower() if spec.optimizer in {"mars_adamw_proxy", "mars_gamma0", "adamw_ct_clip", "mars_no_prev_buffer"} else "",
        "uses_prev_grad": str(spec.uses_prev_grad).lower(),
        "example_budget": cfg.example_budget,
        "examples_seen": examples_seen,
        "steps_completed": step,
        "early_loss_auc": auc_over_examples(eval_points, cfg.example_budget),
        "final_loss": final_loss,
        "final_acc": final_acc,
        "mask_keep_frac_mean": finite_mean(mask_points),
        "correction_clip_frac_mean": finite_mean(clip_points),
        "correction_raw_norm_mean": finite_mean(corr_norms),
        "correction_cos_to_grad_mean": finite_mean(corr_cos),
        "wall_time_sec": wall,
        "examples_per_sec": examples_seen / max(wall, EPS),
        "nonfinite_count": nonfinite_count,
        "state_bytes_persistent": persistent,
        "prev_grad_state_bytes": sum(p.numel() * 4 for p in model.parameters() if p.requires_grad) if spec.optimizer in {"mars_adamw_proxy", "mars_no_prev_buffer"} else 0,
        "state_bytes_transient_upper": persistent + pcount * 4 + transient_extra,
        "transient_extra_bytes": transient_extra,
        "peak_gpu_mem_mb": float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0,
        "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "source": task.source,
    }
    logger.write("eval", "eval", step, "ok" if nonfinite_count == 0 else "warning", metrics={"task": task.name, "optimizer": spec.optimizer, "early_loss_auc": summary["early_loss_auc"], "final_loss": final_loss, "final_acc": final_acc})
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
        by_config.append({
            "source": "C56", "task": task, "architecture": first["architecture"], "method_family": family, "optimizer": first["optimizer"], "method_identity": first["method_identity"], "is_proxy": first["is_proxy"], "proxy_target": first["proxy_target"], "config_id": config_id, "lr": first["lr"], "weight_decay": first["weight_decay"], "schedule": first["schedule"], "beta1": first["beta1"], "beta2": first["beta2"], "gamma": first["gamma"], "clip_correction": first["clip_correction"], "uses_prev_grad": first["uses_prev_grad"], "n": len(rs), "early_loss_auc_mean": finite_mean(float(r["early_loss_auc"]) for r in rs), "early_loss_auc_std": finite_std(float(r["early_loss_auc"]) for r in rs), "final_loss_mean": finite_mean(float(r["final_loss"]) for r in rs), "final_acc_mean": finite_mean(float(r["final_acc"]) for r in rs), "mask_keep_frac_mean": finite_mean(float(r["mask_keep_frac_mean"]) for r in rs), "correction_clip_frac_mean": finite_mean(float(r["correction_clip_frac_mean"]) for r in rs), "correction_raw_norm_mean": finite_mean(float(r["correction_raw_norm_mean"]) for r in rs), "correction_cos_to_grad_mean": finite_mean(float(r["correction_cos_to_grad_mean"]) for r in rs), "wall_time_sec_mean": finite_mean(float(r["wall_time_sec"]) for r in rs), "nonfinite_count": sum(int(r["nonfinite_count"]) for r in rs), "state_bytes_persistent": int(first["state_bytes_persistent"]), "prev_grad_state_bytes": int(first["prev_grad_state_bytes"]), "state_bytes_transient_upper": int(first["state_bytes_transient_upper"]), "transient_extra_bytes": int(first["transient_extra_bytes"]), "peak_gpu_mem_mb_mean": finite_mean(float(r["peak_gpu_mem_mb"]) for r in rs), "max_rss_mb_mean": finite_mean(float(r["max_rss_mb"]) for r in rs)})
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
    rows: list[dict[str, object]] = []
    pass_count = 0
    for task in tasks:
        adam = best[(task, "adamw")]
        mars = best[(task, "mars_adamw_proxy")]
        gamma0 = best[(task, "mars_gamma0")]
        clip = best[(task, "adamw_ct_clip")]
        no_prev = best[(task, "mars_no_prev_buffer")]
        early_gap = (float(mars["early_loss_auc_mean"]) - float(adam["early_loss_auc_mean"])) / max(abs(float(adam["early_loss_auc_mean"])), EPS)
        loss_gap = (float(mars["final_loss_mean"]) - float(adam["final_loss_mean"])) / max(abs(float(adam["final_loss_mean"])), EPS)
        acc_gap = float(mars["final_acc_mean"]) - float(adam["final_acc_mean"])
        gamma0_edge = (float(mars["early_loss_auc_mean"]) - float(gamma0["early_loss_auc_mean"])) / max(abs(float(gamma0["early_loss_auc_mean"])), EPS)
        clip_edge = (float(mars["early_loss_auc_mean"]) - float(clip["early_loss_auc_mean"])) / max(abs(float(clip["early_loss_auc_mean"])), EPS)
        no_prev_edge = (float(mars["early_loss_auc_mean"]) - float(no_prev["early_loss_auc_mean"])) / max(abs(float(no_prev["early_loss_auc_mean"])), EPS)
        wall_over = float(mars["wall_time_sec_mean"]) / max(float(adam["wall_time_sec_mean"]), EPS)
        task_pass = bool(early_gap <= -0.03 and loss_gap <= 0.01 and acc_gap >= -0.005 and gamma0_edge <= -0.015 and clip_edge <= -0.015 and no_prev_edge <= -0.015 and (wall_over <= 2.0 or early_gap <= -0.05) and int(mars["nonfinite_count"]) == 0)
        pass_count += int(task_pass)
        rows.append({"source": "C56", "task": task, "method_family": "mars_adamw_proxy", "candidate_config_id": mars["config_id"], "adamw_config_id": adam["config_id"], "early_auc_gap_frac": early_gap, "loss_gap_frac": loss_gap, "acc_gap_pp": acc_gap * 100.0, "gamma0_edge_frac": gamma0_edge, "clip_edge_frac": clip_edge, "no_prev_edge_frac": no_prev_edge, "wall_ratio_vs_adamw": wall_over, "nonfinite_count": mars["nonfinite_count"], "task_pass": task_pass})
    decision = "continue_mars_adamw_followup" if pass_count >= 2 else "stop_archive_mars_adamw_proxy"
    return rows, {"decision": decision, "pass_count": pass_count, "tasks": tasks, "budgets": budgets}


def seed_pairs(rows: list[dict[str, object]], best: dict[tuple[str, str], dict[str, object]]) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for task in sorted({str(r["task"]) for r in rows}):
        adam = best[(task, "adamw")]
        adam_rows = {int(r["seed"]): r for r in rows if str(r["task"]) == task and str(r["config_id"]) == str(adam["config_id"])}
        for fam in [f for f in FAMILIES if f != "adamw"]:
            cand = best[(task, fam)]
            cand_rows = {int(r["seed"]): r for r in rows if str(r["task"]) == task and str(r["config_id"]) == str(cand["config_id"])}
            loss_signs: list[str] = []
            acc_signs: list[str] = []
            auc_signs: list[str] = []
            for seed in sorted(set(adam_rows) & set(cand_rows)):
                a = adam_rows[seed]; c = cand_rows[seed]
                loss_delta = float(c["final_loss"]) - float(a["final_loss"])
                acc_delta = float(c["final_acc"]) - float(a["final_acc"])
                auc_delta = float(c["early_loss_auc"]) - float(a["early_loss_auc"])
                loss_signs.append("-" if loss_delta < 0 else "+" if loss_delta > 0 else "0")
                acc_signs.append("+" if acc_delta > 0 else "-" if acc_delta < 0 else "0")
                auc_signs.append("-" if auc_delta < 0 else "+" if auc_delta > 0 else "0")
                out.append({"source": "C56", "task": task, "architecture": a["architecture"], "seed": seed, "optimizer": cand["optimizer"], "method_family": fam, "candidate_config_id": cand["config_id"], "adamw_config_id": adam["config_id"], "ref_optimizer": "adamw", "final_loss_delta": loss_delta, "final_acc_delta_pp": acc_delta * 100.0, "early_auc_delta_frac": auc_delta / max(abs(float(a["early_loss_auc"])), EPS)})
            out.append({"source": "C56", "task": task, "architecture": "signs", "seed": "signs", "optimizer": cand["optimizer"], "method_family": fam, "candidate_config_id": cand["config_id"], "adamw_config_id": adam["config_id"], "ref_optimizer": "adamw", "final_loss_delta": "".join(loss_signs), "final_acc_delta_pp": "".join(acc_signs), "early_auc_delta_frac": "".join(auc_signs)})
    return out


def normalized_rows(best: dict[tuple[str, str], dict[str, object]], gates: list[dict[str, object]]) -> list[dict[str, object]]:
    gate_tasks = {str(g["task"]): g for g in gates}
    rows: list[dict[str, object]] = []
    for task in sorted({task for task, _ in best}):
        adam = best[(task, "adamw")]
        for fam in FAMILIES:
            cand = best[(task, fam)]
            loss_gap = 0.0 if fam == "adamw" else (float(cand["final_loss_mean"]) - float(adam["final_loss_mean"])) / max(abs(float(adam["final_loss_mean"])), EPS)
            acc_gap = 0.0 if fam == "adamw" else float(cand["final_acc_mean"]) - float(adam["final_acc_mean"])
            early_gap = 0.0 if fam == "adamw" else (float(cand["early_loss_auc_mean"]) - float(adam["early_loss_auc_mean"])) / max(abs(float(adam["early_loss_auc_mean"])), EPS)
            rows.append({"source": "C56", "task": task, "architecture": cand["architecture"], "seed": "", "optimizer": cand["optimizer"], "method_identity": cand["method_identity"], "is_proxy": cand["is_proxy"], "proxy_target": cand["proxy_target"], "lr": cand["lr"], "weight_decay": cand["weight_decay"], "schedule": cand["schedule"], "final_loss": cand["final_loss_mean"], "final_acc": cand["final_acc_mean"], "early_loss_auc": cand["early_loss_auc_mean"], "ref_optimizer": "adamw", "ref_final_loss": adam["final_loss_mean"], "ref_final_acc": adam["final_acc_mean"], "ref_early_loss_auc": adam["early_loss_auc_mean"], "state_bytes_persistent": cand["state_bytes_persistent"], "state_bytes_transient_upper": cand["state_bytes_transient_upper"], "state_saving_vs_ref": 1.0 - (float(cand["state_bytes_persistent"]) / max(float(adam["state_bytes_persistent"]), EPS)), "loss_gap_vs_ref": loss_gap, "acc_gap_vs_ref_pp": acc_gap, "early_auc_gap_vs_ref_frac": early_gap, "loss_ok": str(loss_gap <= 0.01).lower(), "acc_ok": str(acc_gap >= -0.005).lower(), "early_ok": str(early_gap <= 0.03).lower(), "state_ok": str(float(cand["state_bytes_persistent"]) <= float(adam["state_bytes_persistent"])).lower(), "not_dominated": "", "dominated_by": "", "gate_pass": str(bool(gate_tasks.get(task, {}).get("task_pass", False))).lower() if fam == "mars_adamw_proxy" else ("true" if fam == "adamw" else "")})
    return rows


def write_report(path: Path, cfg: Config, command: str, equation_command: str, best: dict[tuple[str, str], dict[str, object]], gates: list[dict[str, object]], gate: dict[str, object], pairs: list[dict[str, object]], artifacts: dict[str, str], total_wall: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# C56 MARS-AdamW Correction", "", "## Summary", "", f"Decision: **{gate['decision']}**. This is MARS-AdamW only and the local implementation is labelled `mars_adamw_proxy` because it uses the official approximate previous-gradient form rather than a second same-batch backward pass.", "", "## Source-Faithfulness Notes", "", "- Primary sources: MARS arXiv `2411.10438`, ICML 2025 OpenReview `NrcKQ3ASLZ`, and official `AGI-Arena/MARS` code.", "- Source form tested: `c_t = grad + gamma * beta1/(1-beta1) * (grad - last_grad)`, optional norm clip to 1, AdamW-style preconditioning on the corrected tensor, and `last_grad = grad` in approximate mode.", f"- Equation checks: `{equation_command}`.", "", "## Method", "", f"- Run ID: `{cfg.run_id}`", f"- Command: `{command}`", f"- Device: `{cfg.device}`; runtime: {total_wall:.2f} sec", f"- Tasks: {', '.join(cfg.tasks)}; seeds: {', '.join(map(str, cfg.seeds))}", "- Controls: tuned AdamW, exact C-AdamW, `mars_adamw_proxy`, `mars_gamma0`, matched `adamw_ct_clip`, and `mars_no_prev_buffer`.", "", "## Gate", "", "| task | config | early gap | loss gap | acc gap pp | gamma0 edge | clip edge | no-prev edge | wall ratio | pass |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in gates:
        lines.append("| {task} | {cfg} | {early:.2%} | {loss:.2%} | {acc:.3f} | {g0:.2%} | {clip:.2%} | {nop:.2%} | {wall:.2f} | {p} |".format(task=r["task"], cfg=r["candidate_config_id"], early=float(r["early_auc_gap_frac"]), loss=float(r["loss_gap_frac"]), acc=float(r["acc_gap_pp"]), g0=float(r["gamma0_edge_frac"]), clip=float(r["clip_edge_frac"]), nop=float(r["no_prev_edge_frac"]), wall=float(r["wall_ratio_vs_adamw"]), p="yes" if bool(r["task_pass"]) else "no"))
    lines += ["", f"Pass count: `{gate['pass_count']}` / {len(gate['tasks'])}.", "", "## Best Config Metrics", "", "| task | family | config | early AUC | final loss | final acc | clip frac | corr norm | corr cos | wall | state | prev-grad bytes | nonfinite |", "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key in sorted(best):
        r = best[key]
        lines.append("| {task} | {fam} | {cfgid} | {auc:.6f} | {loss:.6f} | {acc:.4f} | {clip:.3f} | {norm:.3f} | {cos:.3f} | {wall:.3f} | {state} | {prev} | {nf} |".format(task=r["task"], fam=r["method_family"], cfgid=r["config_id"], auc=float(r["early_loss_auc_mean"]), loss=float(r["final_loss_mean"]), acc=float(r["final_acc_mean"]), clip=float(r["correction_clip_frac_mean"]) if math.isfinite(float(r["correction_clip_frac_mean"])) else float("nan"), norm=float(r["correction_raw_norm_mean"]) if math.isfinite(float(r["correction_raw_norm_mean"])) else float("nan"), cos=float(r["correction_cos_to_grad_mean"]) if math.isfinite(float(r["correction_cos_to_grad_mean"])) else float("nan"), wall=float(r["wall_time_sec_mean"]), state=r["state_bytes_persistent"], prev=r["prev_grad_state_bytes"], nf=r["nonfinite_count"]))
    lines += ["", "## Seed Signs Vs Tuned AdamW", "", "Signs use `-` as better for final loss and early AUC, `+` as better for accuracy.", "", "| task | family | loss signs | acc signs | early AUC signs |", "|---|---|---:|---:|---:|"]
    for r in pairs:
        if str(r["seed"]) == "signs":
            lines.append(f"| {r['task']} | {r['method_family']} | {r['final_loss_delta']} | {r['final_acc_delta_pp']} | {r['early_auc_delta_frac']} |")
    lines += ["", "## Artifacts", ""]
    for name, p in artifacts.items():
        lines.append(f"- `{name}`: `{p}`")
    lines += ["", "## Methodology Gate", "", "C42 methodology output is added after running the external CLI.", "", "## Limitations", "", "- `mars_adamw_proxy` is approximate MARS and carries an extra previous-gradient buffer; it is not a memory-efficient claim.", "- The run excludes MARS-Lion, MARS-Shampoo, Muon/RACS, and memory-efficient variants.", "- Small cached tasks can falsify this local control but cannot validate GPT-scale claims."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(cfg: Config, command: str, equation_command: str) -> dict[str, object]:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    logger = JsonlLogger(cfg.output_dir / "events.jsonl", cfg.run_id)
    logger.write("run_start", "setup", 0, "starting", config={"tasks": cfg.tasks, "seeds": cfg.seeds, "device": cfg.device})
    started = time.perf_counter()
    specs = make_specs(cfg)
    all_rows: list[dict[str, object]] = []
    all_curves: list[dict[str, object]] = []
    for task_name in cfg.tasks:
        for seed in cfg.seeds:
            set_deterministic(seed, cfg.torch_threads)
            task = load_task(task_name, seed, cfg)
            device = torch.device(cfg.device)
            base_model = make_model(task, device)
            base_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
            batches = [make_indices(task.x_train.shape[0], cfg.batch_size, seed, salt=i) for i in range(math.ceil(cfg.example_budget / cfg.batch_size) + 1)]
            for spec in specs:
                row, curves = run_one(seed, task, spec, base_state, batches, cfg, logger)
                all_rows.append(row); all_curves.extend(curves)
    by_config, best = aggregate(all_rows)
    budgets = tuning_budgets(specs)
    gates, gate = gate_rows(best, budgets)
    pairs = seed_pairs(all_rows, best)
    norm = normalized_rows(best, gates)
    total_wall = time.perf_counter() - started
    artifacts = {"seed_results": str(cfg.output_dir / "seed_results.csv"), "eval_curves": str(cfg.output_dir / "eval_curves.csv"), "aggregate": str(cfg.output_dir / "aggregate.csv"), "gate": str(cfg.output_dir / "gate.csv"), "seed_pairs": str(cfg.output_dir / "seed_pairs.csv"), "normalized_methodology": str(cfg.output_dir / "normalized_methodology.csv"), "summary": str(cfg.output_dir / "summary.json"), "events": str(cfg.output_dir / "events.jsonl"), "report": str(cfg.report_path)}
    write_csv(Path(artifacts["seed_results"]), all_rows); write_csv(Path(artifacts["eval_curves"]), all_curves); write_csv(Path(artifacts["aggregate"]), by_config); write_csv(Path(artifacts["gate"]), gates); write_csv(Path(artifacts["seed_pairs"]), pairs); write_csv(Path(artifacts["normalized_methodology"]), norm)
    summary = {"run_id": cfg.run_id, "decision": gate["decision"], "gate": gate, "artifacts": artifacts, "tasks": cfg.tasks, "seeds": cfg.seeds, "example_budget": cfg.example_budget, "total_wall_sec": total_wall, "command": command, "equation_command": equation_command}
    Path(artifacts["summary"]).write_text(json.dumps(json_safe(summary), indent=2, sort_keys=True), encoding="utf-8")
    write_report(cfg.report_path, cfg, command, equation_command, best, gates, gate, pairs, artifacts, total_wall)
    logger.write("run_end", "done", 0, "completed", metrics={"total_wall_sec": total_wall}, artifacts=artifacts)
    return summary


def default_run_id(smoke: bool) -> str:
    return f"C56_mars_adamw_correction_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{'smoke' if smoke else 'pilot'}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", default="sklearn_digits,mnist,fashion_mnist")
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
    parser.add_argument("--gammas", default="0.025")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--report-path", type=Path, default=Path("/workspace/reports/C56_mars_adamw_correction.md"))
    parser.add_argument("--run-id", default="")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if args.smoke:
        args.tasks = "sklearn_digits"
        args.seeds = "0"
        args.example_budget = min(args.example_budget, 1024)
        args.eval_every_examples = min(args.eval_every_examples, 256)
        args.lrs = "0.003"
        args.weight_decays = "0"
    run_id = args.run_id or default_run_id(args.smoke)
    output_dir = args.output_dir or Path("/workspace/research/cycle-mars-adamw-correction/artifacts") / run_id
    cfg = Config(tasks=parse_csv_tasks(args.tasks), seeds=parse_csv_ints(args.seeds), example_budget=args.example_budget, eval_every_examples=args.eval_every_examples, batch_size=args.batch_size, digits_train_size=args.digits_train_size, digits_eval_size=args.digits_eval_size, image_train_size=args.image_train_size, image_eval_size=args.image_eval_size, lrs=parse_csv_floats(args.lrs), weight_decays=parse_csv_floats(args.weight_decays), schedules=parse_csv_schedules(args.schedules), gammas=parse_csv_floats(args.gammas), device=args.device, torch_threads=args.torch_threads, output_dir=output_dir, report_path=args.report_path, run_id=run_id, smoke=args.smoke)
    command = "uv run python " + " ".join(shlex.quote(part) for part in [str(Path(__file__)), *sys.argv[1:]])
    equation_command = "uv run python /workspace/research/cycle-mars-adamw-correction/mars_equation_tests.py"
    print(json.dumps(json_safe(run(cfg, command, equation_command)), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
