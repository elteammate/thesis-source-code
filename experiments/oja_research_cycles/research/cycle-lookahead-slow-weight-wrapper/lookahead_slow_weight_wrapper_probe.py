#!/usr/bin/env python3
"""C64 Lookahead slow-weight wrapper fast-lane probe.

The probe keeps the scope deliberately small: sklearn digits only by default,
matched initialization and batch order per task/seed, local AdamW/C-AdamW
implementations for exact state semantics, and evaluation-only EMA/SWA controls
that do not feed averaged weights back into training.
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


ROOT = Path("/workspace")
OWNED = ROOT / "research/cycle-lookahead-slow-weight-wrapper"
REPORT = ROOT / "reports/C64_lookahead_slow_weight_wrapper.md"
SCHEMA = "ml-pytorch-experiment-v1"
EPS = 1.0e-12
TASKS = ("digits_mlp64", "digits_mlp128", "digits_linear")
ADAMW_FAMILY = "adamw"
LOOKAHEAD_FAMILY = "lookahead_adamw"
CONTROL_FAMILIES = ("adamw_ema_eval", "adamw_swa_eval")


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


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(payload), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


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


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def finite_mean(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.mean(vals)) if vals else float("nan")


def finite_std(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.std(vals)) if vals else float("nan")


def pct_gap(candidate: float, reference: float) -> float:
    if not math.isfinite(candidate) or not math.isfinite(reference) or abs(reference) < EPS:
        return float("nan")
    return (candidate - reference) / abs(reference)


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


class DigitsModel(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        if hidden <= 0:
            self.net = nn.Linear(64, 10)
        else:
            self.net = nn.Sequential(
                nn.Linear(64, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
                nn.ReLU(),
                nn.Linear(hidden, 10),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.view(x.shape[0], -1))


@dataclass(frozen=True)
class TaskData:
    name: str
    architecture: str
    hidden: int
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_eval: torch.Tensor
    y_eval: torch.Tensor
    source: str


@dataclass(frozen=True)
class MethodSpec:
    optimizer: str
    method_family: str
    lr: float
    weight_decay: float
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1.0e-8
    lookahead_k: int = 0
    lookahead_alpha: float = 0.0
    ema_decay: float = 0.0
    swa_start_frac: float = 0.0

    @property
    def inner_optimizer(self) -> str:
        if self.optimizer in {"lookahead_adamw", "adamw_ema_eval", "adamw_swa_eval"}:
            return "adamw"
        if self.optimizer == "lookahead_cautious_adamw":
            return "cautious_adamw"
        return self.optimizer

    @property
    def config_id(self) -> str:
        base = f"{self.optimizer}_lr{self.lr:g}_wd{self.weight_decay:g}_b1{self.beta1:g}_b2{self.beta2:g}"
        if self.optimizer.startswith("lookahead_"):
            base += f"_k{self.lookahead_k}_alpha{self.lookahead_alpha:g}"
        if self.optimizer == "adamw_ema_eval":
            base += f"_ema{self.ema_decay:g}"
        if self.optimizer == "adamw_swa_eval":
            base += f"_swa{self.swa_start_frac:g}"
        return base

    @property
    def inner_config_id(self) -> str:
        return f"adamw_lr{self.lr:g}_wd{self.weight_decay:g}_b1{self.beta1:g}_b2{self.beta2:g}"


@dataclass(frozen=True)
class Config:
    tasks: tuple[str, ...]
    seeds: tuple[int, ...]
    example_budget: int
    eval_every_examples: int
    batch_size: int
    digits_train_size: int
    digits_eval_size: int
    lrs: tuple[float, ...]
    weight_decays: tuple[float, ...]
    lookahead_ks: tuple[int, ...]
    lookahead_alphas: tuple[float, ...]
    include_lookahead_cadamw: bool
    ema_decay: float
    swa_start_frac: float
    device: str
    torch_threads: int
    output_dir: Path
    report_path: Path
    run_id: str
    smoke: bool
    methodology_output_dir: Path | None


class LocalAdamW:
    """AdamW with optional exact C-AdamW masking over the final Adam update."""

    def __init__(self, params: Iterable[nn.Parameter], spec: MethodSpec) -> None:
        self.params = [p for p in params if p.requires_grad]
        self.spec = spec
        self.step_idx = 0
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    def state_bytes(self) -> int:
        return int(sum((m.numel() * m.element_size()) + (v.numel() * v.element_size()) for m, v in zip(self.m, self.v)))

    @torch.no_grad()
    def cautious_update(self, update: torch.Tensor, grad: torch.Tensor) -> tuple[torch.Tensor, float]:
        mask = update.mul(grad).gt(0)
        keep = int(mask.sum().item())
        if keep == 0:
            return torch.zeros_like(update), 0.0
        return update.mul(mask).mul(float(mask.numel()) / float(keep)), keep / float(mask.numel())

    @torch.no_grad()
    def step(self, lr: float) -> dict[str, float]:
        self.step_idx += 1
        b1 = self.spec.beta1
        b2 = self.spec.beta2
        b1_corr = max(1.0 - b1**self.step_idx, EPS)
        b2_corr = max(1.0 - b2**self.step_idx, EPS)
        keep_fracs: list[float] = []
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            grad = p.grad
            if not torch.isfinite(grad).all():
                raise FloatingPointError("nonfinite gradient")
            if self.spec.weight_decay:
                p.mul_(1.0 - lr * self.spec.weight_decay)
            m = self.m[i]
            v = self.v[i]
            m.mul_(b1).add_(grad, alpha=1.0 - b1)
            v.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
            update = (m / b1_corr) / ((v / b2_corr).sqrt().add(self.spec.eps))
            if self.spec.inner_optimizer == "cautious_adamw":
                update, keep_frac = self.cautious_update(update, grad)
                keep_fracs.append(keep_frac)
            p.add_(update, alpha=-lr)
        return {"mask_keep_frac": finite_mean(keep_fracs) if keep_fracs else 1.0}


class LookaheadWrapper:
    def __init__(self, inner: LocalAdamW, params: Iterable[nn.Parameter], k: int, alpha: float) -> None:
        if k <= 0:
            raise ValueError("lookahead k must be positive")
        if not (0.0 < alpha <= 1.0):
            raise ValueError("lookahead alpha must be in (0, 1]")
        self.inner = inner
        self.params = [p for p in params if p.requires_grad]
        self.k = int(k)
        self.alpha = float(alpha)
        self.slow = [p.detach().clone() for p in self.params]
        self.step_idx = 0
        self.sync_count = 0

    def zero_grad(self) -> None:
        self.inner.zero_grad()

    def slow_state_bytes(self) -> int:
        return int(sum(t.numel() * t.element_size() for t in self.slow))

    def state_bytes(self) -> int:
        return self.inner.state_bytes() + self.slow_state_bytes()

    @torch.no_grad()
    def slow_fast_distance(self) -> float:
        total = 0.0
        denom = 0.0
        for p, slow in zip(self.params, self.slow):
            diff = p.detach() - slow
            total += float(diff.pow(2).sum().item())
            denom += float(slow.pow(2).sum().item())
        return math.sqrt(total / max(denom, EPS))

    @torch.no_grad()
    def step(self, lr: float) -> dict[str, float]:
        info = self.inner.step(lr)
        self.step_idx += 1
        synced = 0.0
        pre_distance = self.slow_fast_distance()
        if self.step_idx % self.k == 0:
            for p, slow in zip(self.params, self.slow):
                slow.add_(p.detach() - slow, alpha=self.alpha)
                p.copy_(slow)
            self.sync_count += 1
            synced = 1.0
        info.update(
            {
                "lookahead_synced": synced,
                "slow_fast_distance": self.slow_fast_distance(),
                "slow_fast_distance_pre_sync": pre_distance,
            }
        )
        return info


class ShadowAverager:
    def __init__(self, params: Iterable[nn.Parameter], mode: str, decay: float = 0.0, start_step: int = 0) -> None:
        self.params = [p for p in params if p.requires_grad]
        self.mode = mode
        self.decay = float(decay)
        self.start_step = int(start_step)
        self.shadow = [p.detach().clone() for p in self.params]
        self.count = 0

    def state_bytes(self) -> int:
        return int(sum(t.numel() * t.element_size() for t in self.shadow))

    @torch.no_grad()
    def update(self, step_idx: int) -> None:
        if self.mode == "ema":
            for shadow, p in zip(self.shadow, self.params):
                shadow.mul_(self.decay).add_(p.detach(), alpha=1.0 - self.decay)
            self.count += 1
            return
        if self.mode == "swa" and step_idx >= self.start_step:
            self.count += 1
            inv = 1.0 / float(self.count)
            for shadow, p in zip(self.shadow, self.params):
                if self.count == 1:
                    shadow.copy_(p.detach())
                else:
                    shadow.add_(p.detach() - shadow, alpha=inv)

    @torch.no_grad()
    def usable(self) -> bool:
        return self.mode == "ema" or self.count > 0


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


def set_deterministic(seed: int, torch_threads: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(torch_threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def load_task(task_name: str, seed: int, cfg: Config) -> TaskData:
    hidden_by_task = {
        "digits_mlp64": 64,
        "digits_mlp128": 128,
        "digits_linear": 0,
    }
    hidden = hidden_by_task[task_name]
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
    architecture = "linear" if hidden <= 0 else f"mlp_hidden{hidden}"
    return TaskData(
        name=task_name,
        architecture=architecture,
        hidden=hidden,
        x_train=x[train_idx],
        y_train=y[train_idx],
        x_eval=x[eval_idx],
        y_eval=y[eval_idx],
        source="sklearn.datasets.load_digits",
    )


def make_model(task: TaskData, device: torch.device) -> nn.Module:
    return DigitsModel(task.hidden).to(device)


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


@torch.no_grad()
def evaluate_shadow(model: nn.Module, shadow: ShadowAverager | None, x: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
    if shadow is None or not shadow.usable():
        return evaluate(model, x, y)
    params = [p for p in model.parameters() if p.requires_grad]
    backup = [p.detach().clone() for p in params]
    try:
        for p, avg in zip(params, shadow.shadow):
            p.copy_(avg)
        return evaluate(model, x, y)
    finally:
        for p, old in zip(params, backup):
            p.copy_(old)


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


def make_specs(cfg: Config) -> list[MethodSpec]:
    specs: list[MethodSpec] = []
    for wd in cfg.weight_decays:
        for lr in cfg.lrs:
            specs.append(MethodSpec("adamw", "adamw", lr, wd))
            specs.append(MethodSpec("cautious_adamw", "cautious_adamw", lr, wd))
            specs.append(MethodSpec("adamw_ema_eval", "adamw_ema_eval", lr, wd, ema_decay=cfg.ema_decay))
            specs.append(MethodSpec("adamw_swa_eval", "adamw_swa_eval", lr, wd, swa_start_frac=cfg.swa_start_frac))
            for k in cfg.lookahead_ks:
                for alpha in cfg.lookahead_alphas:
                    specs.append(MethodSpec("lookahead_adamw", "lookahead_adamw", lr, wd, lookahead_k=k, lookahead_alpha=alpha))
                    if cfg.include_lookahead_cadamw:
                        specs.append(
                            MethodSpec(
                                "lookahead_cautious_adamw",
                                "lookahead_cautious_adamw",
                                lr,
                                wd,
                                lookahead_k=k,
                                lookahead_alpha=alpha,
                            )
                        )
    return specs


def make_optimizer(model: nn.Module, spec: MethodSpec) -> tuple[LocalAdamW | LookaheadWrapper, ShadowAverager | None]:
    params = [p for p in model.parameters() if p.requires_grad]
    inner = LocalAdamW(params, spec)
    shadow: ShadowAverager | None = None
    if spec.optimizer.startswith("lookahead_"):
        return LookaheadWrapper(inner, params, spec.lookahead_k, spec.lookahead_alpha), None
    if spec.optimizer == "adamw_ema_eval":
        shadow = ShadowAverager(params, "ema", decay=spec.ema_decay)
    elif spec.optimizer == "adamw_swa_eval":
        shadow = ShadowAverager(params, "swa", start_step=0)
    return inner, shadow


def run_one(
    seed: int,
    task: TaskData,
    spec: MethodSpec,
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
    optimizer, shadow = make_optimizer(model, spec)
    if shadow is not None and shadow.mode == "swa":
        steps = max(1, math.ceil(cfg.example_budget / cfg.batch_size))
        shadow.start_step = max(1, int(round(float(steps) * spec.swa_start_frac)))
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
    distance_points: list[float] = []
    sync_points: list[float] = []
    started = time.perf_counter()

    while examples_seen < cfg.example_budget:
        if examples_seen >= next_eval:
            eval_loss, eval_acc = evaluate_shadow(model, shadow, x_eval, y_eval)
            eval_points.append((examples_seen, eval_loss))
            curve_rows.append(
                {
                    "task": task.name,
                    "architecture": task.architecture,
                    "seed": seed,
                    "optimizer": spec.optimizer,
                    "method_family": spec.method_family,
                    "config_id": spec.config_id,
                    "inner_config_id": spec.inner_config_id,
                    "examples_seen": examples_seen,
                    "step": step,
                    "eval_loss": eval_loss,
                    "eval_acc": eval_acc,
                    "mask_keep_frac_mean": finite_mean(mask_keep_points),
                    "slow_fast_distance_mean": finite_mean(distance_points),
                    "lookahead_sync_frac": finite_mean(sync_points),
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
            info = optimizer.step(spec.lr)
        except FloatingPointError:
            nonfinite_count += 1
            break
        keep = float(info.get("mask_keep_frac", 1.0))
        if spec.inner_optimizer == "cautious_adamw" and math.isfinite(keep):
            mask_keep_points.append(keep)
        distance = float(info.get("slow_fast_distance", float("nan")))
        if math.isfinite(distance):
            distance_points.append(distance)
        synced = float(info.get("lookahead_synced", float("nan")))
        if math.isfinite(synced):
            sync_points.append(synced)
        step += 1
        if shadow is not None:
            shadow.update(step)
        examples_seen += int(batch_size)

    final_loss, final_acc = evaluate_shadow(model, shadow, x_eval, y_eval)
    if not eval_points or eval_points[-1][0] != examples_seen:
        eval_points.append((examples_seen, final_loss))
        curve_rows.append(
            {
                "task": task.name,
                "architecture": task.architecture,
                "seed": seed,
                "optimizer": spec.optimizer,
                "method_family": spec.method_family,
                "config_id": spec.config_id,
                "inner_config_id": spec.inner_config_id,
                "examples_seen": examples_seen,
                "step": step,
                "eval_loss": final_loss,
                "eval_acc": final_acc,
                "mask_keep_frac_mean": finite_mean(mask_keep_points),
                "slow_fast_distance_mean": finite_mean(distance_points),
                "lookahead_sync_frac": finite_mean(sync_points),
            }
        )
    if not math.isfinite(final_loss):
        nonfinite_count += 1

    wall = time.perf_counter() - started
    pcount = param_count(model)
    param_bytes = pcount * 4
    grad_bytes = pcount * 4
    adamw_state = optimizer.inner.state_bytes() if isinstance(optimizer, LookaheadWrapper) else optimizer.state_bytes()
    slow_bytes = optimizer.slow_state_bytes() if isinstance(optimizer, LookaheadWrapper) else 0
    ema_bytes = shadow.state_bytes() if shadow is not None and shadow.mode == "ema" else 0
    swa_bytes = shadow.state_bytes() if shadow is not None and shadow.mode == "swa" else 0
    persistent = adamw_state + slow_bytes + ema_bytes + swa_bytes
    final_distance = optimizer.slow_fast_distance() if isinstance(optimizer, LookaheadWrapper) else 0.0
    peak_gpu_mb = float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0

    summary = {
        "run_id": cfg.run_id,
        "task": task.name,
        "architecture": task.architecture,
        "seed": seed,
        "optimizer": spec.optimizer,
        "method_family": spec.method_family,
        "method_identity": spec.optimizer,
        "is_proxy": "false",
        "proxy_target": "",
        "inner_optimizer": spec.inner_optimizer,
        "config_id": spec.config_id,
        "inner_config_id": spec.inner_config_id,
        "lr": spec.lr,
        "weight_decay": spec.weight_decay,
        "beta1": spec.beta1,
        "beta2": spec.beta2,
        "lookahead_k": spec.lookahead_k,
        "lookahead_alpha": spec.lookahead_alpha,
        "ema_decay": spec.ema_decay,
        "swa_start_frac": spec.swa_start_frac,
        "example_budget": cfg.example_budget,
        "examples_seen": examples_seen,
        "steps_completed": step,
        "early_loss_auc": auc_over_examples(eval_points, cfg.example_budget),
        "final_loss": final_loss,
        "final_acc": final_acc,
        "mask_keep_frac_mean": finite_mean(mask_keep_points),
        "slow_fast_distance_final": final_distance,
        "slow_fast_distance_mean": finite_mean(distance_points),
        "lookahead_sync_frac": finite_mean(sync_points),
        "lookahead_syncs": optimizer.sync_count if isinstance(optimizer, LookaheadWrapper) else 0,
        "ema_swa_count": shadow.count if shadow is not None else 0,
        "wall_time_sec": wall,
        "examples_per_sec": examples_seen / max(wall, EPS),
        "nonfinite_count": nonfinite_count,
        "adamw_m_v_state_bytes": adamw_state,
        "slow_weight_state_bytes": slow_bytes,
        "ema_state_bytes": ema_bytes,
        "swa_state_bytes": swa_bytes,
        "state_bytes_persistent": persistent,
        "state_bytes_transient_upper": persistent + grad_bytes + param_bytes,
        "param_bytes": param_bytes,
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
            "task": task.name,
            "seed": seed,
            "optimizer": spec.optimizer,
            "early_loss_auc": summary["early_loss_auc"],
            "final_loss": final_loss,
            "final_acc": final_acc,
            "wall_time_sec": wall,
            "nonfinite_count": nonfinite_count,
            "slow_fast_distance_final": final_distance,
        },
        config={
            "task": task.name,
            "seed": seed,
            "optimizer": spec.optimizer,
            "config_id": spec.config_id,
            "inner_config_id": spec.inner_config_id,
            "device": cfg.device,
        },
    )
    return summary, curve_rows


def aggregate(rows: list[dict[str, object]]) -> tuple[list[dict[str, object]], dict[tuple[str, str], dict[str, object]]]:
    grouped: dict[tuple[str, str, str], list[dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault((str(row["task"]), str(row["method_family"]), str(row["config_id"])), []).append(row)
    by_config: list[dict[str, object]] = []
    for (task, family, config_id), rs in sorted(grouped.items()):
        first = rs[0]
        by_config.append(
            {
                "source": "C64",
                "task": task,
                "architecture": first["architecture"],
                "method_family": family,
                "optimizer": first["optimizer"],
                "method_identity": first["method_identity"],
                "inner_optimizer": first["inner_optimizer"],
                "config_id": config_id,
                "inner_config_id": first["inner_config_id"],
                "is_proxy": first["is_proxy"],
                "proxy_target": first["proxy_target"],
                "lr": first["lr"],
                "weight_decay": first["weight_decay"],
                "lookahead_k": first["lookahead_k"],
                "lookahead_alpha": first["lookahead_alpha"],
                "ema_decay": first["ema_decay"],
                "swa_start_frac": first["swa_start_frac"],
                "n": len(rs),
                "early_loss_auc_mean": finite_mean(float(r["early_loss_auc"]) for r in rs),
                "early_loss_auc_std": finite_std(float(r["early_loss_auc"]) for r in rs),
                "final_loss_mean": finite_mean(float(r["final_loss"]) for r in rs),
                "final_loss_std": finite_std(float(r["final_loss"]) for r in rs),
                "final_acc_mean": finite_mean(float(r["final_acc"]) for r in rs),
                "final_acc_std": finite_std(float(r["final_acc"]) for r in rs),
                "mask_keep_frac_mean": finite_mean(float(r["mask_keep_frac_mean"]) for r in rs),
                "slow_fast_distance_final_mean": finite_mean(float(r["slow_fast_distance_final"]) for r in rs),
                "slow_fast_distance_mean": finite_mean(float(r["slow_fast_distance_mean"]) for r in rs),
                "lookahead_sync_frac_mean": finite_mean(float(r["lookahead_sync_frac"]) for r in rs),
                "wall_time_sec_mean": finite_mean(float(r["wall_time_sec"]) for r in rs),
                "examples_per_sec_mean": finite_mean(float(r["examples_per_sec"]) for r in rs),
                "nonfinite_count": sum(int(r["nonfinite_count"]) for r in rs),
                "adamw_m_v_state_bytes": int(first["adamw_m_v_state_bytes"]),
                "slow_weight_state_bytes": int(first["slow_weight_state_bytes"]),
                "ema_state_bytes": int(first["ema_state_bytes"]),
                "swa_state_bytes": int(first["swa_state_bytes"]),
                "state_bytes_persistent": int(first["state_bytes_persistent"]),
                "state_bytes_transient_upper": int(first["state_bytes_transient_upper"]),
                "peak_gpu_mem_mb_mean": finite_mean(float(r["peak_gpu_mem_mb"]) for r in rs),
                "max_rss_mb_mean": finite_mean(float(r["max_rss_mb"]) for r in rs),
            }
        )
    best: dict[tuple[str, str], dict[str, object]] = {}
    for row in by_config:
        key = (str(row["task"]), str(row["method_family"]))
        rank = (
            int(row["nonfinite_count"]),
            float(row["final_loss_mean"]),
            -float(row["final_acc_mean"]),
            float(row["early_loss_auc_mean"]),
        )
        prior = best.get(key)
        if prior is None:
            best[key] = row
            continue
        prior_rank = (
            int(prior["nonfinite_count"]),
            float(prior["final_loss_mean"]),
            -float(prior["final_acc_mean"]),
            float(prior["early_loss_auc_mean"]),
        )
        if rank < prior_rank:
            best[key] = row
    return by_config, best


def normalized_rows(best: dict[tuple[str, str], dict[str, object]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    tasks = sorted({task for task, _ in best})
    families = sorted({family for _, family in best})
    for task in tasks:
        adam = best[(task, ADAMW_FAMILY)]
        for family in families:
            row = best.get((task, family))
            if row is None:
                continue
            loss_gap = pct_gap(float(row["final_loss_mean"]), float(adam["final_loss_mean"]))
            acc_gap = float(row["final_acc_mean"]) - float(adam["final_acc_mean"])
            early_gap = pct_gap(float(row["early_loss_auc_mean"]), float(adam["early_loss_auc_mean"]))
            state_saving = 1.0 - (float(row["state_bytes_persistent"]) / max(float(adam["state_bytes_persistent"]), EPS))
            rows.append(
                {
                    "source": "C64",
                    "task": task,
                    "seed": "",
                    "optimizer": row["optimizer"],
                    "method_identity": row["method_identity"],
                    "is_proxy": "false",
                    "proxy_target": "",
                    "lr": row["lr"],
                    "weight_decay": row["weight_decay"],
                    "final_loss": row["final_loss_mean"],
                    "final_acc": row["final_acc_mean"],
                    "early_loss_auc": row["early_loss_auc_mean"],
                    "ref_optimizer": "adamw",
                    "ref_final_loss": adam["final_loss_mean"],
                    "ref_final_acc": adam["final_acc_mean"],
                    "ref_early_loss_auc": adam["early_loss_auc_mean"],
                    "state_bytes_persistent": row["state_bytes_persistent"],
                    "state_bytes_transient_upper": row["state_bytes_transient_upper"],
                    "state_saving_vs_ref": state_saving,
                    "loss_gap_vs_ref": loss_gap,
                    "acc_gap_vs_ref_pp": acc_gap,
                    "early_auc_gap_vs_ref_frac": early_gap,
                    "loss_ok": str(loss_gap <= 0.01),
                    "acc_ok": str(acc_gap >= -0.005),
                    "early_ok": str(early_gap <= 0.03),
                    "state_ok": str(int(row["state_bytes_persistent"]) <= int(adam["state_bytes_persistent"])),
                    "not_dominated": "",
                    "dominated_by": "",
                    "gate_pass": "",
                }
            )
    return rows


def seed_pairs(rows: list[dict[str, object]], best: dict[tuple[str, str], dict[str, object]]) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    tasks = sorted({str(r["task"]) for r in rows})
    families = sorted({str(r["method_family"]) for r in rows if str(r["method_family"]) != ADAMW_FAMILY})
    for task in tasks:
        adam_best = best[(task, ADAMW_FAMILY)]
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
                auc_delta = pct_gap(float(f["early_loss_auc"]), float(a["early_loss_auc"]))
                signs_loss.append("-" if loss_delta < 0 else "+" if loss_delta > 0 else "0")
                signs_acc.append("+" if acc_delta > 0 else "-" if acc_delta < 0 else "0")
                signs_auc.append("-" if auc_delta < 0 else "+" if auc_delta > 0 else "0")
                out.append(
                    {
                        "source": "C64",
                        "task": task,
                        "seed": seed,
                        "optimizer": fam_best["optimizer"],
                        "method_family": family,
                        "candidate_config_id": fam_best["config_id"],
                        "ref_optimizer": "adamw",
                        "ref_config_id": adam_best["config_id"],
                        "final_loss_delta": loss_delta,
                        "final_acc_delta_pp": acc_delta * 100.0,
                        "early_auc_delta_frac": auc_delta,
                    }
                )
            out.append(
                {
                    "source": "C64",
                    "task": task,
                    "seed": "signs",
                    "optimizer": fam_best["optimizer"],
                    "method_family": family,
                    "candidate_config_id": fam_best["config_id"],
                    "ref_optimizer": "adamw",
                    "ref_config_id": adam_best["config_id"],
                    "final_loss_delta": "".join(signs_loss),
                    "final_acc_delta_pp": "".join(signs_acc),
                    "early_auc_delta_frac": "".join(signs_auc),
                }
            )
    return out


def compute_gate(by_config: list[dict[str, object]], best: dict[tuple[str, str], dict[str, object]], tasks: tuple[str, ...]) -> tuple[list[dict[str, object]], dict[str, object]]:
    rows: list[dict[str, object]] = []
    pass_count = 0
    nonfinite_count = sum(int(row["nonfinite_count"]) for row in by_config)
    config_by_task_inner = {
        (str(row["task"]), str(row["inner_config_id"]), str(row["method_family"])): row
        for row in by_config
    }
    for task in tasks:
        adam = best.get((task, ADAMW_FAMILY))
        look = best.get((task, LOOKAHEAD_FAMILY))
        if adam is None or look is None:
            continue
        matched_adam = config_by_task_inner.get((task, str(look["inner_config_id"]), ADAMW_FAMILY), adam)
        ema = best.get((task, "adamw_ema_eval"))
        swa = best.get((task, "adamw_swa_eval"))
        best_avg_loss = min(
            [float(r["final_loss_mean"]) for r in (ema, swa) if r is not None],
            default=float("inf"),
        )
        best_avg_acc = max(
            [float(r["final_acc_mean"]) for r in (ema, swa) if r is not None],
            default=-float("inf"),
        )
        loss_improve_vs_tuned = -pct_gap(float(look["final_loss_mean"]), float(adam["final_loss_mean"]))
        acc_improve_vs_tuned = float(look["final_acc_mean"]) - float(adam["final_acc_mean"])
        loss_improve_vs_matched = -pct_gap(float(look["final_loss_mean"]), float(matched_adam["final_loss_mean"]))
        acc_improve_vs_matched = float(look["final_acc_mean"]) - float(matched_adam["final_acc_mean"])
        early_regress_vs_matched = pct_gap(float(look["early_loss_auc_mean"]), float(matched_adam["early_loss_auc_mean"]))
        final_improves = loss_improve_vs_tuned >= 0.02 or acc_improve_vs_tuned >= 0.005
        matched_improves = loss_improve_vs_matched >= 0.02 or acc_improve_vs_matched >= 0.005
        early_ok = early_regress_vs_matched <= 0.01
        controls_explain = (best_avg_loss <= float(look["final_loss_mean"])) or (best_avg_acc >= float(look["final_acc_mean"]))
        task_pass = bool(final_improves and matched_improves and early_ok and not controls_explain and int(look["nonfinite_count"]) == 0)
        pass_count += int(task_pass)
        rows.append(
            {
                "task": task,
                "lookahead_config_id": look["config_id"],
                "lookahead_inner_config_id": look["inner_config_id"],
                "adamw_tuned_config_id": adam["config_id"],
                "adamw_matched_inner_config_id": matched_adam["config_id"],
                "lookahead_final_loss": look["final_loss_mean"],
                "adamw_final_loss": adam["final_loss_mean"],
                "matched_adamw_final_loss": matched_adam["final_loss_mean"],
                "lookahead_final_acc": look["final_acc_mean"],
                "adamw_final_acc": adam["final_acc_mean"],
                "matched_adamw_final_acc": matched_adam["final_acc_mean"],
                "lookahead_early_loss_auc": look["early_loss_auc_mean"],
                "matched_adamw_early_loss_auc": matched_adam["early_loss_auc_mean"],
                "loss_improve_vs_tuned": loss_improve_vs_tuned,
                "acc_improve_vs_tuned_pp": acc_improve_vs_tuned * 100.0,
                "loss_improve_vs_matched_inner": loss_improve_vs_matched,
                "acc_improve_vs_matched_inner_pp": acc_improve_vs_matched * 100.0,
                "early_auc_regress_vs_matched_inner": early_regress_vs_matched,
                "ema_or_swa_best_final_loss": best_avg_loss,
                "ema_or_swa_best_final_acc": best_avg_acc,
                "ema_swa_controls_explain": controls_explain,
                "lookahead_state_bytes": look["state_bytes_persistent"],
                "slow_weight_state_bytes": look["slow_weight_state_bytes"],
                "slow_fast_distance_final_mean": look["slow_fast_distance_final_mean"],
                "slow_fast_distance_mean": look["slow_fast_distance_mean"],
                "lookahead_k": look["lookahead_k"],
                "lookahead_alpha": look["lookahead_alpha"],
                "task_pass": task_pass,
            }
        )
    gate = {
        "decision": "admit_image_expansion" if pass_count >= 2 and nonfinite_count == 0 else "stop_after_digits",
        "image_expansion_admitted": bool(pass_count >= 2 and nonfinite_count == 0),
        "pass_count": pass_count,
        "task_count": len(rows),
        "required_pass_count": 2,
        "nonfinite_count": nonfinite_count,
        "rule": "Lookahead+AdamW must improve final loss >=2% or accuracy >=0.5 pp on 2/3 digits proxy tasks, early-loss AUC regression <=1% versus matched AdamW inner config, and EMA/SWA-only controls must not explain the result.",
    }
    return rows, gate


def write_report(
    path: Path,
    cfg: Config,
    command: str,
    artifacts: dict[str, str],
    best: dict[tuple[str, str], dict[str, object]],
    gate_rows: list[dict[str, object]],
    gate: dict[str, object],
    total_wall: float,
    methodology_output_dir: Path | None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    lines.append("# C64 Lookahead Slow-Weight Wrapper")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append(f"Decision: **{gate['decision']}**. Image expansion admitted: **{str(gate['image_expansion_admitted']).lower()}**.")
    lines.append(
        "The digits proxy did not alter AdamW moment semantics for Lookahead; the slow weights are a separate outer-loop state. EMA and SWA rows are evaluation-only/checkpoint-averaging controls."
    )
    lines.append("")
    lines.append("## Proxy / Source Boundary and Exclusions")
    lines.append("")
    lines.append("- Source: `sklearn.datasets.load_digits`, stratified train/eval splits by seed.")
    lines.append("- Proxy tasks: three digits-only model variants (`digits_mlp64`, `digits_mlp128`, `digits_linear`) used to exercise the 2/3 fast-lane gate without image datasets.")
    lines.append("- Exclusions: no MNIST/Fashion/image expansion was run unless the digits gate admitted it; no GPU was used by default.")
    lines.append("- Not C6/C55/C26/v-only/C-AdamW cadence: Lookahead wraps normal AdamW inner updates, while exact C-AdamW is included only as a required comparison/control.")
    lines.append("")
    lines.append("## Run")
    lines.append("")
    lines.append(f"- Run ID: `{cfg.run_id}`")
    lines.append(f"- Command: `{command}`")
    lines.append(f"- Device: `{cfg.device}`; torch threads: `{cfg.torch_threads}`")
    lines.append(f"- Runtime: {total_wall:.2f} sec")
    lines.append(f"- Tasks: {', '.join(cfg.tasks)}; seeds: {', '.join(map(str, cfg.seeds))}")
    lines.append(f"- Budget: {cfg.example_budget} train examples/config, batch {cfg.batch_size}, eval every {cfg.eval_every_examples} examples.")
    lines.append(f"- Methodology output path: `{methodology_output_dir}`" if methodology_output_dir else "- Methodology output path: not provided at report-write time.")
    lines.append("")
    lines.append("## Digits Gate")
    lines.append("")
    lines.append("| task | lookahead config | loss improve vs tuned | acc improve pp | early AUC regress vs matched | EMA/SWA explains | slow bytes | distance mean | pass |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in gate_rows:
        lines.append(
            "| {task} | {cfgid} | {loss:.2%} | {acc:.3f} | {early:.2%} | {explains} | {slow} | {dist:.6f} | {passed} |".format(
                task=row["task"],
                cfgid=row["lookahead_config_id"],
                loss=float(row["loss_improve_vs_tuned"]),
                acc=float(row["acc_improve_vs_tuned_pp"]),
                early=float(row["early_auc_regress_vs_matched_inner"]),
                explains=str(row["ema_swa_controls_explain"]).lower(),
                slow=int(row["slow_weight_state_bytes"]),
                dist=float(row["slow_fast_distance_mean"]),
                passed=str(row["task_pass"]).lower(),
            )
        )
    lines.append("")
    lines.append(f"Gate rule: {gate['rule']}")
    lines.append("")
    lines.append("## Best Config Metrics")
    lines.append("")
    lines.append("| task | family | config | early AUC | final loss | final acc | state bytes | slow/EMA/SWA bytes | nonfinite | wall sec |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for key in sorted(best):
        row = best[key]
        extra = int(row["slow_weight_state_bytes"]) + int(row["ema_state_bytes"]) + int(row["swa_state_bytes"])
        lines.append(
            "| {task} | {family} | {cfgid} | {auc:.6f} | {loss:.6f} | {acc:.4f} | {state} | {extra} | {nf} | {wall:.2f} |".format(
                task=row["task"],
                family=row["method_family"],
                cfgid=row["config_id"],
                auc=float(row["early_loss_auc_mean"]),
                loss=float(row["final_loss_mean"]),
                acc=float(row["final_acc_mean"]),
                state=int(row["state_bytes_persistent"]),
                extra=extra,
                nf=int(row["nonfinite_count"]),
                wall=float(row["wall_time_sec_mean"]),
            )
        )
    lines.append("")
    lines.append("## Artifacts")
    lines.append("")
    for name, artifact_path in artifacts.items():
        lines.append(f"- `{name}`: `{artifact_path}`")
    lines.append("")
    lines.append("## Recommendation and Limitations")
    lines.append("")
    if gate["image_expansion_admitted"]:
        lines.append("- Recommendation: digits proxy admits a bounded image-task expansion, subject to the <=2GB GPU constraint and unique output paths.")
    else:
        lines.append("- Recommendation: stop after digits for C64; Lookahead+AdamW did not satisfy the fast-lane gate after EMA/SWA controls.")
    lines.append("- The result is a CPU digits proxy only; it does not establish image, large-model, GPU, or distributed behavior.")
    lines.append("- EMA/SWA controls are evaluation-only averages and are not equivalent to Lookahead because they never overwrite fast training weights.")
    lines.append("- The C-AdamW comparison uses exact coordinate masking `(update * grad) > 0` with `numel / kept` rescaling and the same AdamW `m/v` state.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(cfg: Config, command: str) -> dict[str, object]:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    logger = JsonlLogger(cfg.output_dir / "events.jsonl", cfg.run_id)
    started = time.perf_counter()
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
            "eval_every_examples": cfg.eval_every_examples,
            "batch_size": cfg.batch_size,
            "lrs": cfg.lrs,
            "weight_decays": cfg.weight_decays,
            "lookahead_ks": cfg.lookahead_ks,
            "lookahead_alphas": cfg.lookahead_alphas,
            "ema_decay": cfg.ema_decay,
            "swa_start_frac": cfg.swa_start_frac,
            "device": cfg.device,
            "smoke": cfg.smoke,
        },
    )
    summary_rows: list[dict[str, object]] = []
    curve_rows: list[dict[str, object]] = []
    for task_name in cfg.tasks:
        for seed in cfg.seeds:
            set_deterministic(seed, cfg.torch_threads)
            task = load_task(task_name, seed, cfg)
            device = torch.device(cfg.device)
            base_model = make_model(task, device)
            base_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
            steps = math.ceil(cfg.example_budget / cfg.batch_size)
            batches = [make_indices(task.x_train.shape[0], cfg.batch_size, seed, salt=10_000 * (1 + TASKS.index(task_name)) + i) for i in range(steps)]
            for spec in specs:
                summary, curves = run_one(seed, task, spec, base_state, batches, cfg, logger)
                summary_rows.append(summary)
                curve_rows.extend(curves)
    by_config, best = aggregate(summary_rows)
    pairs = seed_pairs(summary_rows, best)
    norms = normalized_rows(best)
    gate_rows, gate = compute_gate(by_config, best, cfg.tasks)
    total_wall = time.perf_counter() - started
    artifacts = {
        "summary_csv": str(cfg.output_dir / "seed_metrics.csv"),
        "curves_csv": str(cfg.output_dir / "eval_curves.csv"),
        "aggregate_csv": str(cfg.output_dir / "aggregate_metrics.csv"),
        "best_csv": str(cfg.output_dir / "best_by_family.csv"),
        "gate_csv": str(cfg.output_dir / "digits_gate.csv"),
        "gate_json": str(cfg.output_dir / "gate.json"),
        "normalized_csv": str(cfg.output_dir / "normalized_methodology.csv"),
        "seed_sidecar_csv": str(cfg.output_dir / "seed_sidecar.csv"),
        "events_jsonl": str(cfg.output_dir / "events.jsonl"),
        "report_md": str(cfg.report_path),
    }
    write_csv(Path(artifacts["summary_csv"]), summary_rows)
    write_csv(Path(artifacts["curves_csv"]), curve_rows)
    write_csv(Path(artifacts["aggregate_csv"]), by_config)
    write_csv(Path(artifacts["best_csv"]), list(best.values()))
    write_csv(Path(artifacts["gate_csv"]), gate_rows)
    write_json(Path(artifacts["gate_json"]), {**gate, "run_id": cfg.run_id, "artifacts": artifacts, "total_wall_sec": total_wall})
    write_csv(Path(artifacts["normalized_csv"]), norms)
    write_csv(Path(artifacts["seed_sidecar_csv"]), pairs)
    write_report(cfg.report_path, cfg, command, artifacts, best, gate_rows, gate, total_wall, cfg.methodology_output_dir)
    logger.write(
        "run_end",
        "done",
        0,
        "completed" if int(gate["nonfinite_count"]) == 0 else "warning",
        metrics={"total_wall_sec": total_wall, "nonfinite_count": gate["nonfinite_count"], "pass_count": gate["pass_count"]},
        artifacts=artifacts,
    )
    print(json.dumps(json_safe({"gate": gate, "artifacts": artifacts, "total_wall_sec": total_wall}), indent=2, sort_keys=True))
    return {"gate": gate, "artifacts": artifacts, "total_wall_sec": total_wall}


def rerender_report(artifact_dir: Path, report_path: Path, methodology_output_dir: Path | None) -> None:
    cfg_payload = read_json(artifact_dir / "gate.json")
    if not isinstance(cfg_payload, dict):
        raise ValueError("gate.json did not contain a JSON object")
    best_rows = read_csv(artifact_dir / "best_by_family.csv")
    gate_rows = read_csv(artifact_dir / "digits_gate.csv")
    best = {(r["task"], r["method_family"]): r for r in best_rows}
    dummy_cfg = Config(
        tasks=tuple(sorted({r["task"] for r in best_rows})),
        seeds=tuple(),
        example_budget=0,
        eval_every_examples=0,
        batch_size=0,
        digits_train_size=0,
        digits_eval_size=0,
        lrs=tuple(),
        weight_decays=tuple(),
        lookahead_ks=tuple(),
        lookahead_alphas=tuple(),
        include_lookahead_cadamw=False,
        ema_decay=0.0,
        swa_start_frac=0.0,
        device="cpu",
        torch_threads=0,
        output_dir=artifact_dir,
        report_path=report_path,
        run_id=str(cfg_payload.get("run_id", artifact_dir.name)),
        smoke=False,
        methodology_output_dir=methodology_output_dir,
    )
    write_report(
        report_path,
        dummy_cfg,
        "rerender_report",
        {k: str(v) for k, v in dict(cfg_payload.get("artifacts", {})).items()},
        best,
        gate_rows,
        cfg_payload,
        float(cfg_payload.get("total_wall_sec", 0.0)),
        methodology_output_dir,
    )


def build_parser() -> argparse.ArgumentParser:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", default=",".join(TASKS), type=parse_csv_tasks)
    parser.add_argument("--seeds", default="0,1,2", type=parse_csv_ints)
    parser.add_argument("--example-budget", type=int, default=4096)
    parser.add_argument("--eval-every-examples", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--digits-train-size", type=int, default=1200)
    parser.add_argument("--digits-eval-size", type=int, default=450)
    parser.add_argument("--lrs", default="0.001,0.003,0.01", type=parse_csv_floats)
    parser.add_argument("--weight-decays", default="0.0", type=parse_csv_floats)
    parser.add_argument("--lookahead-ks", default="5,10", type=parse_csv_ints)
    parser.add_argument("--lookahead-alphas", default="0.5", type=parse_csv_floats)
    parser.add_argument("--include-lookahead-cadamw", action="store_true")
    parser.add_argument("--ema-decay", type=float, default=0.98)
    parser.add_argument("--swa-start-frac", type=float, default=0.5)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=OWNED / f"artifacts/C64_lookahead_slow_weight_wrapper_{timestamp}")
    parser.add_argument("--report-path", type=Path, default=REPORT)
    parser.add_argument("--run-id", default=f"C64_lookahead_slow_weight_wrapper_{timestamp}")
    parser.add_argument("--methodology-output-dir", type=Path, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--rerender-report", type=Path, default=None, help="Existing artifact directory to use for report rewrite.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.rerender_report is not None:
        rerender_report(args.rerender_report, args.report_path, args.methodology_output_dir)
        return
    if args.smoke:
        args.tasks = ("digits_mlp64",)
        args.seeds = (0,)
        args.example_budget = min(args.example_budget, 1024)
        args.eval_every_examples = min(args.eval_every_examples, 256)
        args.lrs = (0.003,)
        args.weight_decays = (0.0,)
        args.lookahead_ks = (5,)
        args.lookahead_alphas = (0.5,)
        args.include_lookahead_cadamw = False
    cfg = Config(
        tasks=args.tasks,
        seeds=args.seeds,
        example_budget=args.example_budget,
        eval_every_examples=args.eval_every_examples,
        batch_size=args.batch_size,
        digits_train_size=args.digits_train_size,
        digits_eval_size=args.digits_eval_size,
        lrs=args.lrs,
        weight_decays=args.weight_decays,
        lookahead_ks=args.lookahead_ks,
        lookahead_alphas=args.lookahead_alphas,
        include_lookahead_cadamw=args.include_lookahead_cadamw,
        ema_decay=args.ema_decay,
        swa_start_frac=args.swa_start_frac,
        device=args.device,
        torch_threads=args.torch_threads,
        output_dir=args.output_dir,
        report_path=args.report_path,
        run_id=args.run_id,
        smoke=args.smoke,
        methodology_output_dir=args.methodology_output_dir,
    )
    command = "uv run python " + " ".join(shlex.quote(part) for part in sys.argv)
    run(cfg, command)


if __name__ == "__main__":
    main()
