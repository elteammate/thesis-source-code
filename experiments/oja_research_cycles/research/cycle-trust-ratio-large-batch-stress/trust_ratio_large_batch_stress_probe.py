#!/usr/bin/env python3
"""C66 trust-ratio AdamW large-batch stress probe.

Local LAMB/LARS-style layerwise update-to-weight trust-ratio control for cached
small tasks. This is not AGC/update clipping as a candidate, not WD scaling, and
not layerwise state allocation.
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


class TinyCNN(nn.Module):
    def __init__(self, classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.head = nn.Linear(16 * 4 * 4, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x.view(x.shape[0], 1, 28, 28)).flatten(1))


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


@dataclass(frozen=True)
class TaskData:
    name: str
    architecture: str
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_eval: torch.Tensor
    y_eval: torch.Tensor
    source: str


@dataclass(frozen=True)
class Regime:
    name: str
    batch_size: int
    lr_scale: float
    tag: str


@dataclass(frozen=True)
class Spec:
    optimizer: str
    method_family: str
    base_lr: float
    weight_decay: float
    regime: Regime
    beta1: float = 0.9
    beta2: float = 0.999
    trust_clip: float = 10.0
    agc_clip: float = 0.01
    global_clip: float = 1.0
    exclude_wd_from_trust: bool = False

    @property
    def lr(self) -> float:
        if self.optimizer == "adamw_same_batch_lower_lr":
            return self.base_lr
        return self.base_lr * self.regime.lr_scale

    @property
    def is_proxy(self) -> bool:
        return self.optimizer in {"trust_ratio_adamw", "trust_ratio_adamw_exclude_wd", "adamw_agc", "adamw_global_clip"}

    @property
    def proxy_target(self) -> str:
        if self.optimizer.startswith("trust_ratio"):
            return "LAMB/LARS-style layerwise update-to-weight trust-ratio AdamW proxy"
        if self.optimizer == "adamw_agc":
            return "AGC-style AdamW historical control"
        if self.optimizer == "adamw_global_clip":
            return "global gradient clipping historical control"
        return ""

    @property
    def config_id(self) -> str:
        return f"{self.optimizer}_{self.regime.tag}_lr{self.lr:g}_wd{self.weight_decay:g}_b{self.regime.batch_size}"


@dataclass(frozen=True)
class Config:
    tasks: tuple[str, ...]
    seeds: tuple[int, ...]
    example_budget: int
    eval_every_examples: int
    image_train_size: int
    image_eval_size: int
    digits_train_size: int
    digits_eval_size: int
    normal_batch: int
    large_batch: int
    base_lrs: tuple[float, ...]
    high_lr_scales: tuple[float, ...]
    lower_lr_scale: float
    weight_decays: tuple[float, ...]
    device: str
    torch_threads: int
    output_dir: Path
    report_path: Path
    run_id: str
    smoke: bool


def parse_csv_floats(text: str) -> tuple[float, ...]:
    vals = tuple(float(p.strip()) for p in text.split(",") if p.strip())
    if not vals:
        raise ValueError("expected float csv")
    return vals


def parse_csv_ints(text: str) -> tuple[int, ...]:
    vals = tuple(int(p.strip()) for p in text.split(",") if p.strip())
    if not vals:
        raise ValueError("expected int csv")
    return vals


def parse_csv_tasks(text: str) -> tuple[str, ...]:
    vals = tuple(p.strip() for p in text.split(",") if p.strip())
    unknown = sorted(set(vals) - set(TASKS))
    if unknown:
        raise ValueError(f"unknown tasks: {unknown}")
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


def finite_percentile(values: Iterable[float], q: float) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.quantile(vals, q)) if vals else float("nan")


def image_to_tensor(image: object) -> torch.Tensor:
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[..., 0]
    return torch.from_numpy(arr).div(255.0)


def load_task(name: str, seed: int, cfg: Config) -> TaskData:
    if name == "sklearn_digits":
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
        return TaskData("sklearn_digits", "tiny_mlp", x[train_idx], y[train_idx], x[eval_idx], y[eval_idx], "sklearn.datasets.load_digits")
    from datasets import load_from_disk

    path = Path("/data/vision/mnist" if name == "mnist" else "/data/vision/fashion_mnist")
    ds = load_from_disk(str(path))
    train_ds = ds["train"]
    eval_ds = ds["test"]
    rng = np.random.default_rng(seed + (13_003 if name == "mnist" else 17_017))
    train_idx = rng.choice(len(train_ds), size=min(cfg.image_train_size, len(train_ds)), replace=False)
    eval_idx = rng.choice(len(eval_ds), size=min(cfg.image_eval_size, len(eval_ds)), replace=False)
    x_train = torch.stack([image_to_tensor(train_ds[int(i)]["image"]) for i in train_idx])
    y_train = torch.tensor([int(train_ds[int(i)]["label"]) for i in train_idx], dtype=torch.long)
    x_eval = torch.stack([image_to_tensor(eval_ds[int(i)]["image"]) for i in eval_idx])
    y_eval = torch.tensor([int(eval_ds[int(i)]["label"]) for i in eval_idx], dtype=torch.long)
    return TaskData(name, "tiny_cnn", x_train, y_train, x_eval, y_eval, f"datasets.load_from_disk({path})")


def make_model(task: TaskData, device: torch.device) -> nn.Module:
    if task.architecture == "tiny_mlp":
        return TinyMLP().to(device)
    return TinyCNN().to(device)


def param_count(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def make_indices(n: int, batch_size: int, seed: int, salt: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed * 1_000_003 + salt)
    return torch.randint(0, n, (batch_size,), generator=gen)


def evaluate(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for start in range(0, x.shape[0], 1024):
            xb = x[start : start + 1024]
            yb = y[start : start + 1024]
            logits = model(xb)
            total_loss += float(F.cross_entropy(logits, yb, reduction="sum").item())
            correct += int((logits.argmax(dim=1) == yb).sum().item())
            total += int(yb.numel())
    return total_loss / max(total, 1), correct / max(total, 1)


def auc(points: list[tuple[int, float]], budget: int) -> float:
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


def agc_clip_grad(param: torch.Tensor, grad: torch.Tensor, clip: float) -> tuple[torch.Tensor, float]:
    if grad.ndim <= 1:
        gnorm = grad.norm().clamp_min(EPS)
        pnorm = param.detach().norm().clamp_min(EPS)
        scale = torch.clamp(pnorm * clip / gnorm, max=1.0)
        return grad * scale, float(scale.item() < 1.0)
    gflat = grad.reshape(grad.shape[0], -1)
    pflat = param.detach().reshape(param.shape[0], -1)
    gnorm = gflat.norm(dim=1).clamp_min(EPS)
    pnorm = pflat.norm(dim=1).clamp_min(EPS)
    scale = torch.clamp(pnorm * clip / gnorm, max=1.0)
    view = (grad.shape[0],) + (1,) * (grad.ndim - 1)
    return grad * scale.reshape(view), float(scale.lt(1.0).float().mean().item())


class ProbeOptimizer:
    def __init__(self, named_params: list[tuple[str, nn.Parameter]], spec: Spec) -> None:
        self.named_params = [(n, p) for n, p in named_params if p.requires_grad]
        self.spec = spec
        self.step_idx = 0
        self.m = [torch.zeros_like(p) for _, p in self.named_params]
        self.v = [torch.zeros_like(p) for _, p in self.named_params]

    def zero_grad(self) -> None:
        for _, p in self.named_params:
            p.grad = None

    def state_bytes(self) -> int:
        return int(sum((m.numel() + v.numel()) * 4 for m, v in zip(self.m, self.v)))

    def transient_extra_bytes(self) -> int:
        return int(sum(p.numel() * 4 for _, p in self.named_params)) if self.spec.optimizer != "adamw" else 0

    @torch.no_grad()
    def step(self) -> dict[str, float]:
        self.step_idx += 1
        b1 = self.spec.beta1
        b2 = self.spec.beta2
        b1_corr = max(1.0 - b1**self.step_idx, EPS)
        b2_corr = max(1.0 - b2**self.step_idx, EPS)
        trust_values: list[float] = []
        update_weight_ratios: list[float] = []
        weight_norms: list[float] = []
        update_norms: list[float] = []
        agc_fracs: list[float] = []
        global_norm = math.sqrt(sum(float(p.grad.detach().pow(2).sum().item()) for _, p in self.named_params if p.grad is not None))
        global_scale = min(1.0, self.spec.global_clip / max(global_norm, EPS)) if self.spec.optimizer == "adamw_global_clip" else 1.0
        for i, (name, p) in enumerate(self.named_params):
            if p.grad is None:
                continue
            grad = p.grad
            if self.spec.optimizer == "adamw_agc":
                grad, frac = agc_clip_grad(p, grad, self.spec.agc_clip)
                agc_fracs.append(frac)
            elif self.spec.optimizer == "adamw_global_clip":
                grad = grad * global_scale
            if not torch.isfinite(grad).all():
                raise FloatingPointError("nonfinite gradient")
            m = self.m[i]
            v = self.v[i]
            m.mul_(b1).add_(grad, alpha=1.0 - b1)
            v.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
            update = (m / b1_corr) / ((v / b2_corr).sqrt().add(1e-8))
            if self.spec.optimizer == "cautious_adamw":
                mask = update.mul(grad).gt(0)
                keep = int(mask.sum().item())
                update = update.mul(mask).mul(float(mask.numel()) / max(float(keep), 1.0)) if keep else torch.zeros_like(update)
            if self.spec.optimizer in {"trust_ratio_adamw", "trust_ratio_adamw_exclude_wd"}:
                trust_update = update
                if self.spec.optimizer == "trust_ratio_adamw" and self.spec.weight_decay:
                    trust_update = trust_update + p.detach() * self.spec.weight_decay
                wnorm = float(p.detach().norm().item())
                unorm = float(trust_update.norm().item())
                trust = wnorm / max(unorm, EPS) if wnorm > 0 and unorm > 0 else 1.0
                trust = max(0.0, min(self.spec.trust_clip, trust))
                update = update * trust
                trust_values.append(trust)
            else:
                trust = 1.0
            if self.spec.weight_decay:
                p.mul_(1.0 - self.spec.lr * self.spec.weight_decay)
            unorm_final = float(update.norm().item())
            wnorm_final = float(p.detach().norm().item())
            update_weight_ratios.append(unorm_final / max(wnorm_final, EPS))
            update_norms.append(unorm_final)
            weight_norms.append(wnorm_final)
            p.add_(update, alpha=-self.spec.lr)
        return {
            "trust_min": finite_percentile(trust_values, 0.0),
            "trust_median": finite_percentile(trust_values, 0.5),
            "trust_p95": finite_percentile(trust_values, 0.95),
            "update_weight_ratio_median": finite_percentile(update_weight_ratios, 0.5),
            "update_weight_ratio_p95": finite_percentile(update_weight_ratios, 0.95),
            "weight_norm_median": finite_percentile(weight_norms, 0.5),
            "update_norm_median": finite_percentile(update_norms, 0.5),
            "agc_clip_frac": finite_mean(agc_fracs),
            "global_clip_scale": global_scale,
        }


def make_specs(cfg: Config) -> list[Spec]:
    specs: list[Spec] = []
    normal = Regime("normal", cfg.normal_batch, 1.0, "normal")
    for wd in cfg.weight_decays:
        for base_lr in cfg.base_lrs:
            for regime in [normal, *[Regime("large_highlr", cfg.large_batch, s, f"large_x{s:g}") for s in cfg.high_lr_scales]]:
                specs.append(Spec("adamw", "adamw", base_lr, wd, regime))
                specs.append(Spec("cautious_adamw", "cautious_adamw", base_lr, wd, regime))
                specs.append(Spec("adamw_agc", "adamw_agc", base_lr, wd, regime))
                specs.append(Spec("adamw_global_clip", "adamw_global_clip", base_lr, wd, regime))
                specs.append(Spec("trust_ratio_adamw", "trust_ratio_adamw", base_lr, wd, regime))
                specs.append(Spec("trust_ratio_adamw_exclude_wd", "trust_ratio_adamw_exclude_wd", base_lr, wd, regime, exclude_wd_from_trust=True))
            lower = Regime("large_lowerlr", cfg.large_batch, cfg.lower_lr_scale, f"large_lower_x{cfg.lower_lr_scale:g}")
            specs.append(Spec("adamw_same_batch_lower_lr", "adamw_same_batch_lower_lr", base_lr, wd, lower))
    return specs


def run_one(seed: int, task: TaskData, spec: Spec, base_state: dict[str, torch.Tensor], cfg: Config, logger: JsonlLogger) -> tuple[dict[str, object], list[dict[str, object]]]:
    set_deterministic(seed, cfg.torch_threads)
    device = torch.device(cfg.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = make_model(task, device)
    model.load_state_dict({k: v.detach().clone().to(device) for k, v in base_state.items()})
    opt = ProbeOptimizer(list(model.named_parameters()), spec)
    x_train = task.x_train.to(device)
    y_train = task.y_train.to(device)
    x_eval = task.x_eval.to(device)
    y_eval = task.y_eval.to(device)
    examples = 0
    step = 0
    next_eval = 0
    eval_points: list[tuple[int, float]] = []
    curves: list[dict[str, object]] = []
    nonfinite = 0
    trust_min: list[float] = []
    trust_med: list[float] = []
    trust_p95: list[float] = []
    uw_med: list[float] = []
    uw_p95: list[float] = []
    weight_med: list[float] = []
    update_med: list[float] = []
    agc_fracs: list[float] = []
    global_scales: list[float] = []
    started = time.perf_counter()
    batches = [make_indices(task.x_train.shape[0], spec.regime.batch_size, seed, i) for i in range(math.ceil(cfg.example_budget / spec.regime.batch_size) + 1)]
    while examples < cfg.example_budget:
        if examples >= next_eval:
            loss_eval, acc_eval = evaluate(model, x_eval, y_eval)
            eval_points.append((examples, loss_eval))
            curves.append({"task": task.name, "seed": seed, "method_family": spec.method_family, "config_id": spec.config_id, "regime": spec.regime.name, "batch_size": spec.regime.batch_size, "lr": spec.lr, "examples_seen": examples, "eval_loss": loss_eval, "eval_acc": acc_eval})
            next_eval += cfg.eval_every_examples
            if not math.isfinite(loss_eval):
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
            info = opt.step()
        except FloatingPointError:
            nonfinite += 1
            break
        for vals, key in ((trust_min, "trust_min"), (trust_med, "trust_median"), (trust_p95, "trust_p95"), (uw_med, "update_weight_ratio_median"), (uw_p95, "update_weight_ratio_p95"), (weight_med, "weight_norm_median"), (update_med, "update_norm_median"), (agc_fracs, "agc_clip_frac"), (global_scales, "global_clip_scale")):
            val = float(info.get(key, float("nan")))
            if math.isfinite(val):
                vals.append(val)
        examples += min(spec.regime.batch_size, cfg.example_budget - examples)
        step += 1
    final_loss, final_acc = evaluate(model, x_eval, y_eval)
    eval_points.append((examples, final_loss))
    wall = time.perf_counter() - started
    params = param_count(model)
    row = {
        "source": "C66",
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
        "regime": spec.regime.name,
        "regime_tag": spec.regime.tag,
        "batch_size": spec.regime.batch_size,
        "base_lr": spec.base_lr,
        "lr": spec.lr,
        "weight_decay": spec.weight_decay,
        "examples_seen": examples,
        "steps": step,
        "early_loss_auc": auc(eval_points, cfg.example_budget),
        "final_loss": final_loss,
        "final_acc": final_acc,
        "trust_min_mean": finite_mean(trust_min),
        "trust_median_mean": finite_mean(trust_med),
        "trust_p95_mean": finite_mean(trust_p95),
        "update_weight_ratio_median": finite_mean(uw_med),
        "update_weight_ratio_p95": finite_mean(uw_p95),
        "weight_norm_median": finite_mean(weight_med),
        "update_norm_median": finite_mean(update_med),
        "agc_clip_frac_mean": finite_mean(agc_fracs),
        "global_clip_scale_mean": finite_mean(global_scales),
        "wall_time_sec": wall,
        "nonfinite_count": nonfinite,
        "state_bytes_persistent": opt.state_bytes(),
        "state_bytes_transient_upper": opt.state_bytes() + params * 4 + opt.transient_extra_bytes(),
        "transient_extra_bytes": opt.transient_extra_bytes(),
        "peak_gpu_mem_mb": float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0,
        "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
    }
    logger.write("eval", "eval", step, "ok" if nonfinite == 0 else "warning", metrics=row, config={"task": task.name, "seed": seed, "optimizer": spec.optimizer, "config_id": spec.config_id})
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


def aggregate(rows: list[dict[str, object]]) -> tuple[list[dict[str, object]], dict[tuple[str, str, str], dict[str, object]]]:
    grouped: dict[tuple[str, str, str, str], list[dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault((str(row["task"]), str(row["regime"]), str(row["method_family"]), str(row["config_id"])), []).append(row)
    out: list[dict[str, object]] = []
    for (task, regime, family, config_id), rs in sorted(grouped.items()):
        first = rs[0]
        out.append({key: first[key] for key in ("source", "task", "architecture", "regime", "regime_tag", "batch_size", "method_family", "optimizer", "method_identity", "config_id", "is_proxy", "proxy_target", "base_lr", "lr", "weight_decay")})
        row = out[-1]
        row.update({
            "n": len(rs),
            "early_loss_auc_mean": finite_mean(float(r["early_loss_auc"]) for r in rs),
            "early_loss_auc_std": finite_std(float(r["early_loss_auc"]) for r in rs),
            "final_loss_mean": finite_mean(float(r["final_loss"]) for r in rs),
            "final_loss_std": finite_std(float(r["final_loss"]) for r in rs),
            "final_acc_mean": finite_mean(float(r["final_acc"]) for r in rs),
            "final_acc_std": finite_std(float(r["final_acc"]) for r in rs),
            "trust_min_mean": finite_mean(float(r["trust_min_mean"]) for r in rs),
            "trust_median_mean": finite_mean(float(r["trust_median_mean"]) for r in rs),
            "trust_p95_mean": finite_mean(float(r["trust_p95_mean"]) for r in rs),
            "update_weight_ratio_median": finite_mean(float(r["update_weight_ratio_median"]) for r in rs),
            "update_weight_ratio_p95": finite_mean(float(r["update_weight_ratio_p95"]) for r in rs),
            "weight_norm_median": finite_mean(float(r["weight_norm_median"]) for r in rs),
            "update_norm_median": finite_mean(float(r["update_norm_median"]) for r in rs),
            "agc_clip_frac_mean": finite_mean(float(r["agc_clip_frac_mean"]) for r in rs),
            "global_clip_scale_mean": finite_mean(float(r["global_clip_scale_mean"]) for r in rs),
            "wall_time_sec_mean": finite_mean(float(r["wall_time_sec"]) for r in rs),
            "nonfinite_count": sum(int(r["nonfinite_count"]) for r in rs),
            "state_bytes_persistent": int(first["state_bytes_persistent"]),
            "state_bytes_transient_upper": int(first["state_bytes_transient_upper"]),
            "transient_extra_bytes": int(first["transient_extra_bytes"]),
            "peak_gpu_mem_mb_mean": finite_mean(float(r["peak_gpu_mem_mb"]) for r in rs),
        })
    best: dict[tuple[str, str, str], dict[str, object]] = {}
    for row in out:
        key = (str(row["task"]), str(row["regime"]), str(row["method_family"]))
        rank = (int(row["nonfinite_count"]), float(row["early_loss_auc_mean"]), float(row["final_loss_mean"]), -float(row["final_acc_mean"]))
        if key not in best or rank < (int(best[key]["nonfinite_count"]), float(best[key]["early_loss_auc_mean"]), float(best[key]["final_loss_mean"]), -float(best[key]["final_acc_mean"])):
            best[key] = row
    return out, best


def seed_pairs(rows: list[dict[str, object]], best: dict[tuple[str, str, str], dict[str, object]]) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for task, regime, family in sorted({(str(r["task"]), str(r["regime"]), str(r["method_family"])) for r in rows if str(r["method_family"]) != "adamw"}):
        ref = best.get((task, regime, "adamw"))
        cand = best.get((task, regime, family))
        if ref is None or cand is None:
            continue
        ref_rows = {int(r["seed"]): r for r in rows if str(r["task"]) == task and str(r["regime"]) == regime and str(r["config_id"]) == str(ref["config_id"])}
        cand_rows = {int(r["seed"]): r for r in rows if str(r["task"]) == task and str(r["regime"]) == regime and str(r["config_id"]) == str(cand["config_id"])}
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
            out.append({"source": "C66", "task": f"{task}:{regime}", "architecture": a["architecture"], "seed": seed, "method_family": family, "candidate_config_id": cand["config_id"], "adamw_config_id": ref["config_id"], "final_loss_delta": loss_delta, "final_acc_delta_pp": acc_delta * 100.0, "early_auc_delta_frac": auc_delta / max(abs(float(a["early_loss_auc"])), EPS)})
        out.append({"source": "C66", "task": f"{task}:{regime}", "architecture": ref_rows[sorted(ref_rows)[0]]["architecture"] if ref_rows else "", "seed": "signs", "method_family": family, "candidate_config_id": cand["config_id"], "adamw_config_id": ref["config_id"], "final_loss_delta": "".join(signs_loss), "final_acc_delta_pp": "".join(signs_acc), "early_auc_delta_frac": "".join(signs_auc)})
    return out


def gate_rows(best: dict[tuple[str, str, str], dict[str, object]]) -> tuple[list[dict[str, object]], dict[str, object]]:
    rows: list[dict[str, object]] = []
    pass_tasks: list[str] = []
    clean_regressions: list[str] = []
    for task in sorted({k[0] for k in best}):
        normal_adam = best.get((task, "normal", "adamw"))
        normal_trust = best.get((task, "normal", "trust_ratio_adamw"))
        if normal_adam and normal_trust:
            clean_gap = (float(normal_trust["early_loss_auc_mean"]) - float(normal_adam["early_loss_auc_mean"])) / max(abs(float(normal_adam["early_loss_auc_mean"])), EPS)
            if clean_gap > 0.01:
                clean_regressions.append(task)
        for regime in sorted({k[1] for k in best if k[0] == task and k[1].startswith("large")}):
            adam = best.get((task, regime, "adamw"))
            cadam = best.get((task, regime, "cautious_adamw"))
            trust = best.get((task, regime, "trust_ratio_adamw"))
            trust_ex = best.get((task, regime, "trust_ratio_adamw_exclude_wd"))
            if not (adam and cadam and trust):
                continue
            cand = min([r for r in (trust, trust_ex) if r], key=lambda r: (int(r["nonfinite_count"]), float(r["early_loss_auc_mean"])))
            ref = min([adam, cadam], key=lambda r: (int(r["nonfinite_count"]), float(r["early_loss_auc_mean"])))
            early_gap = (float(cand["early_loss_auc_mean"]) - float(ref["early_loss_auc_mean"])) / max(abs(float(ref["early_loss_auc_mean"])), EPS)
            loss_gap = (float(cand["final_loss_mean"]) - float(ref["final_loss_mean"])) / max(abs(float(ref["final_loss_mean"])), EPS)
            acc_gap = float(cand["final_acc_mean"]) - float(ref["final_acc_mean"])
            task_pass = bool(early_gap <= -0.03 and loss_gap <= 0.01 and acc_gap >= -0.005 and not clean_regressions)
            if task_pass:
                pass_tasks.append(f"{task}:{regime}")
            rows.append({"source": "C66", "task": task, "regime": regime, "method_family": cand["method_family"], "candidate_config_id": cand["config_id"], "ref_family": ref["method_family"], "ref_config_id": ref["config_id"], "early_auc_gap_vs_best_adam_cadam_frac": early_gap, "final_loss_gap_vs_best_adam_cadam_frac": loss_gap, "acc_gap_vs_best_adam_cadam_pp": acc_gap * 100.0, "trust_min_mean": cand["trust_min_mean"], "trust_median_mean": cand["trust_median_mean"], "trust_p95_mean": cand["trust_p95_mean"], "update_weight_ratio_median": cand["update_weight_ratio_median"], "update_weight_ratio_p95": cand["update_weight_ratio_p95"], "state_bytes_persistent": cand["state_bytes_persistent"], "state_bytes_transient_upper": cand["state_bytes_transient_upper"], "nonfinite_count": cand["nonfinite_count"], "task_pass": task_pass})
    decision = "continue_trust_ratio_large_batch" if pass_tasks else "stop_trust_ratio_large_batch_smoke"
    return rows, {"decision": decision, "pass_tasks": pass_tasks, "clean_regressions": clean_regressions, "gate_rule": "continue only if trust-ratio AdamW reduces large-batch early-AUC harm by >=3% versus tuned AdamW/C-AdamW with final no-harm and <=1% normal-batch regression"}


def normalized_rows(best: dict[tuple[str, str, str], dict[str, object]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for task, regime, family in sorted(best):
        ref = best.get((task, regime, "adamw"))
        cand = best[(task, regime, family)]
        if ref is None:
            continue
        loss_gap = (float(cand["final_loss_mean"]) - float(ref["final_loss_mean"])) / max(abs(float(ref["final_loss_mean"])), EPS)
        acc_gap = float(cand["final_acc_mean"]) - float(ref["final_acc_mean"])
        early_gap = (float(cand["early_loss_auc_mean"]) - float(ref["early_loss_auc_mean"])) / max(abs(float(ref["early_loss_auc_mean"])), EPS)
        rows.append({"source": "C66", "task": f"{task}:{regime}", "architecture": cand["architecture"], "seed": "", "optimizer": cand["optimizer"], "method_identity": cand["method_identity"], "is_proxy": str(cand["is_proxy"]).lower(), "proxy_target": cand["proxy_target"], "lr": cand["lr"], "weight_decay": cand["weight_decay"], "schedule": "constant", "final_loss": cand["final_loss_mean"], "final_acc": cand["final_acc_mean"], "early_loss_auc": cand["early_loss_auc_mean"], "ref_optimizer": "adamw", "ref_final_loss": ref["final_loss_mean"], "ref_final_acc": ref["final_acc_mean"], "ref_early_loss_auc": ref["early_loss_auc_mean"], "state_bytes_persistent": cand["state_bytes_persistent"], "state_bytes_transient_upper": cand["state_bytes_transient_upper"], "state_saving_vs_ref": 1.0 - float(cand["state_bytes_persistent"]) / max(float(ref["state_bytes_persistent"]), EPS), "loss_gap_vs_ref": loss_gap, "acc_gap_vs_ref_pp": acc_gap, "early_auc_gap_vs_ref_frac": early_gap, "loss_ok": str(loss_gap <= 0.01), "acc_ok": str(acc_gap >= -0.005), "early_ok": str(early_gap <= 0.01), "state_ok": str(int(cand["state_bytes_persistent"]) <= int(ref["state_bytes_persistent"])), "not_dominated": "", "dominated_by": "", "gate_pass": ""})
    return rows


def write_report(path: Path, cfg: Config, command: str, best: dict[tuple[str, str, str], dict[str, object]], gates: list[dict[str, object]], gate: dict[str, object], artifacts: dict[str, str], total_wall: float, methodology: dict[str, object] | None = None) -> None:
    lines = ["# C66 Trust-Ratio Large-Batch Stress", "", "## Summary", "", f"Decision: **{gate['decision']}**.", "This smoke tested whether LAMB/LARS-style trust ratios help large-batch/high-LR stress beyond tuned AdamW, C-AdamW, AGC, global clipping, and lower-LR AdamW controls.", "", "## Method", "", f"- Run ID: `{cfg.run_id}`", f"- Command: `{command}`", f"- Device: `{cfg.device}`; runtime: {total_wall:.2f} sec", f"- Tasks: {', '.join(cfg.tasks)}; seeds: {', '.join(map(str, cfg.seeds))}", f"- Normal batch: {cfg.normal_batch}; large batch: {cfg.large_batch}; example budget: {cfg.example_budget}.", "", "## Gate", "", "| task | regime | candidate | ref | early gap | loss gap | acc gap pp | trust min | trust med | trust p95 | update/weight med | pass |", "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in gates:
        lines.append(f"| {r['task']} | {r['regime']} | {r['candidate_config_id']} | {r['ref_family']} | {float(r['early_auc_gap_vs_best_adam_cadam_frac']):.2%} | {float(r['final_loss_gap_vs_best_adam_cadam_frac']):.2%} | {float(r['acc_gap_vs_best_adam_cadam_pp']):.2f} | {float(r['trust_min_mean']):.3f} | {float(r['trust_median_mean']):.3f} | {float(r['trust_p95_mean']):.3f} | {float(r['update_weight_ratio_median']):.3f} | {r['task_pass']} |")
    lines += ["", f"Gate metadata: `{json.dumps(json_safe(gate), sort_keys=True)}`", "", "## Best Rows", "", "| task | regime | family | config | early AUC | final loss | final acc | trust med | state | transient | nonfinite |", "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key in sorted(best):
        r = best[key]
        lines.append(f"| {r['task']} | {r['regime']} | {r['method_family']} | {r['config_id']} | {float(r['early_loss_auc_mean']):.6f} | {float(r['final_loss_mean']):.6f} | {float(r['final_acc_mean']):.4f} | {float(r['trust_median_mean']) if math.isfinite(float(r['trust_median_mean'])) else float('nan'):.3f} | {r['state_bytes_persistent']} | {r['state_bytes_transient_upper']} | {r['nonfinite_count']} |")
    if methodology:
        summary = methodology.get("summary", methodology)
        lines += ["", "## Methodology Gate", "", f"- Decision: `{summary.get('decision')}`", f"- Counts: caught={summary.get('caught_flag_count')}, clear={summary.get('clear_check_count')}, not_available={summary.get('not_available_check_count')}", f"- Output: `{cfg.output_dir / 'methodology_gate' / 'summary.json'}`"]
    lines += ["", "## Artifacts", ""]
    for name, artifact_path in artifacts.items():
        lines.append(f"- `{name}`: `{artifact_path}`")
    lines += ["", "## Recommendation", ""]
    if gate["decision"].startswith("continue"):
        lines.append("Continue only if C42 flags are clean enough; this smoke alone is not a broad optimizer claim.")
    else:
        lines.append("Stop C66 at this smoke. Trust-ratio AdamW did not clear the large-batch stress gate against tuned AdamW/C-AdamW controls.")
    lines += ["", "## Limitations", "", "- Tiny cached-image stress, not a large-batch foundation-model result.", "- Local LAMB/LARS-style trust-ratio proxy; not an external optimizer implementation.", "- AGC/global clipping are historical controls, not candidates for this cycle.", "- Single-process timing and upper-bound transient state bytes."]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(cfg: Config, command: str) -> dict[str, object]:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    logger = JsonlLogger(cfg.output_dir / "events.jsonl", cfg.run_id)
    logger.write("run_start", "setup", 0, "starting", config={"tasks": cfg.tasks, "seeds": cfg.seeds, "device": cfg.device}, message="C66 trust-ratio large-batch stress starting")
    started = time.perf_counter()
    specs = make_specs(cfg)
    rows: list[dict[str, object]] = []
    curves: list[dict[str, object]] = []
    for task_name in cfg.tasks:
        for seed in cfg.seeds:
            set_deterministic(seed, cfg.torch_threads)
            task = load_task(task_name, seed, cfg)
            device = torch.device(cfg.device)
            base = make_model(task, device)
            base_state = {k: v.detach().cpu().clone() for k, v in base.state_dict().items()}
            for spec in specs:
                row, curve = run_one(seed, task, spec, base_state, cfg, logger)
                rows.append(row)
                curves.extend(curve)
    by_config, best = aggregate(rows)
    pairs = seed_pairs(rows, best)
    gates, gate = gate_rows(best)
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
    summary = {"run_id": cfg.run_id, "decision": gate["decision"], "command": command, "tasks": cfg.tasks, "seeds": cfg.seeds, "gate": gate, "artifacts": artifacts, "total_wall_sec": total_wall}
    Path(artifacts["summary"]).write_text(json.dumps(json_safe(summary), indent=2, sort_keys=True), encoding="utf-8")
    write_report(cfg.report_path, cfg, command, best, gates, gate, artifacts, total_wall)
    logger.write("run_end", "done", 0, "completed", metrics={"total_wall_sec": total_wall, "decision": gate["decision"]}, artifacts=artifacts)
    print(json.dumps(json_safe(summary), indent=2, sort_keys=True))
    return summary


def default_run_id(smoke: bool) -> str:
    suffix = "smoke" if smoke else "pilot"
    return f"C66_trust_ratio_large_batch_stress_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{suffix}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", default="mnist,fashion_mnist")
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--example-budget", type=int, default=1024)
    parser.add_argument("--eval-every-examples", type=int, default=256)
    parser.add_argument("--image-train-size", type=int, default=2048)
    parser.add_argument("--image-eval-size", type=int, default=1024)
    parser.add_argument("--digits-train-size", type=int, default=1200)
    parser.add_argument("--digits-eval-size", type=int, default=360)
    parser.add_argument("--normal-batch", type=int, default=64)
    parser.add_argument("--large-batch", type=int, default=256)
    parser.add_argument("--base-lrs", default="0.001,0.003")
    parser.add_argument("--high-lr-scales", default="4")
    parser.add_argument("--lower-lr-scale", type=float, default=0.5)
    parser.add_argument("--weight-decays", default="0,0.01")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--report-path", type=Path, default=Path("/workspace/reports/C66_trust_ratio_large_batch_stress.md"))
    parser.add_argument("--run-id", default="")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if args.smoke:
        args.example_budget = min(args.example_budget, 512)
        args.eval_every_examples = min(args.eval_every_examples, 128)
        args.base_lrs = "0.003"
        args.high_lr_scales = "4"
        args.weight_decays = "0"
        args.seeds = "0"
    run_id = args.run_id or default_run_id(args.smoke)
    output_dir = args.output_dir or Path("/workspace/research/cycle-trust-ratio-large-batch-stress/artifacts") / run_id
    cfg = Config(parse_csv_tasks(args.tasks), parse_csv_ints(args.seeds), args.example_budget, args.eval_every_examples, args.image_train_size, args.image_eval_size, args.digits_train_size, args.digits_eval_size, args.normal_batch, args.large_batch, parse_csv_floats(args.base_lrs), parse_csv_floats(args.high_lr_scales), args.lower_lr_scale, parse_csv_floats(args.weight_decays), args.device, args.torch_threads, output_dir, args.report_path, run_id, args.smoke)
    command = "uv run python " + " ".join(shlex.quote(part) for part in [str(Path(__file__)), *sys.argv[1:]])
    run(cfg, command)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
