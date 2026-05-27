#!/usr/bin/env python3
"""C71 C-AdamW boundary grid.

Compact calibration probe for when exact C-AdamW remains a required matched
small-task control and when widened/scheduled AdamW explains its apparent edge.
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
TASKS = {"sklearn_digits", "mnist", "fashion_mnist"}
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
class Cell:
    task: str
    batch_size: int
    architecture: str

    @property
    def cell_id(self) -> str:
        return f"{self.task}_b{self.batch_size}_{self.architecture}"


@dataclass(frozen=True)
class TaskData:
    task: str
    architecture: str
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_eval: torch.Tensor
    y_eval: torch.Tensor
    source: str


@dataclass(frozen=True)
class Spec:
    optimizer: str
    lr: float
    weight_decay: float
    schedule: str
    batch_size: int
    beta1: float = 0.9
    beta2: float = 0.999

    @property
    def method_family(self) -> str:
        return self.optimizer

    @property
    def config_id(self) -> str:
        return f"{self.optimizer}_{self.schedule}_lr{self.lr:g}_wd{self.weight_decay:g}_b{self.batch_size}_b1{self.beta1:g}_b2{self.beta2:g}"


@dataclass(frozen=True)
class Config:
    cells: tuple[Cell, ...]
    seeds: tuple[int, ...]
    example_budget: int
    eval_every_examples: int
    digits_train_size: int
    digits_eval_size: int
    image_train_size: int
    image_eval_size: int
    lrs: tuple[float, ...]
    weight_decays: tuple[float, ...]
    schedules: tuple[str, ...]
    device: str
    torch_threads: int
    output_dir: Path
    report_path: Path
    run_id: str
    smoke: bool


def parse_csv_floats(text: str) -> tuple[float, ...]:
    vals = tuple(float(p.strip()) for p in text.split(",") if p.strip())
    if not vals:
        raise ValueError("expected float CSV")
    return vals


def parse_csv_ints(text: str) -> tuple[int, ...]:
    vals = tuple(int(p.strip()) for p in text.split(",") if p.strip())
    if not vals:
        raise ValueError("expected int CSV")
    return vals


def parse_csv_strs(text: str) -> tuple[str, ...]:
    vals = tuple(p.strip() for p in text.split(",") if p.strip())
    if not vals:
        raise ValueError("expected non-empty CSV")
    return vals


def parse_cells(text: str) -> tuple[Cell, ...]:
    cells: list[Cell] = []
    for part in parse_csv_strs(text):
        bits = part.split(":")
        if len(bits) not in {2, 3}:
            raise ValueError(f"cell must be task:batch[:architecture], got {part!r}")
        task = bits[0]
        if task not in TASKS:
            raise ValueError(f"unknown task {task!r}")
        batch = int(bits[1])
        arch = bits[2] if len(bits) == 3 else ("tiny_mlp" if task == "sklearn_digits" else "tiny_cnn")
        if arch not in {"tiny_mlp", "tiny_cnn"}:
            raise ValueError(f"unknown architecture {arch!r}")
        cells.append(Cell(task, batch, arch))
    return tuple(cells)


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


def image_to_tensor(image: object) -> torch.Tensor:
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[..., 0]
    return torch.from_numpy(arr).div(255.0)


def load_task(cell: Cell, seed: int, cfg: Config) -> TaskData:
    if cell.task == "sklearn_digits":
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
        return TaskData(cell.task, cell.architecture, x[train_idx], y[train_idx], x[eval_idx], y[eval_idx], "sklearn.datasets.load_digits")
    from datasets import load_from_disk

    path = Path("/data/vision/mnist" if cell.task == "mnist" else "/data/vision/fashion_mnist")
    ds = load_from_disk(str(path))
    train_ds = ds["train"]
    eval_ds = ds["test"]
    rng = np.random.default_rng(seed + (13_003 if cell.task == "mnist" else 17_017))
    train_idx = rng.choice(len(train_ds), size=min(cfg.image_train_size, len(train_ds)), replace=False)
    eval_idx = rng.choice(len(eval_ds), size=min(cfg.image_eval_size, len(eval_ds)), replace=False)
    x_train = torch.stack([image_to_tensor(train_ds[int(i)]["image"]) for i in train_idx])
    y_train = torch.tensor([int(train_ds[int(i)]["label"]) for i in train_idx], dtype=torch.long)
    x_eval = torch.stack([image_to_tensor(eval_ds[int(i)]["image"]) for i in eval_idx])
    y_eval = torch.tensor([int(eval_ds[int(i)]["label"]) for i in eval_idx], dtype=torch.long)
    return TaskData(cell.task, cell.architecture, x_train, y_train, x_eval, y_eval, f"datasets.load_from_disk({path})")


def make_model(task: TaskData, device: torch.device) -> nn.Module:
    if task.architecture == "tiny_cnn":
        return TinyCNN().to(device)
    return TinyMLP().to(device)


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


def early_auc(points: list[tuple[int, float]], budget: int) -> float:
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


class AdamBoundaryOptimizer:
    def __init__(self, params: Iterable[nn.Parameter], spec: Spec, total_steps: int) -> None:
        self.params = [p for p in params if p.requires_grad]
        self.spec = spec
        self.total_steps = max(total_steps, 1)
        self.step_idx = 0
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    def state_bytes(self) -> int:
        return int(sum((m.numel() + v.numel()) * 4 for m, v in zip(self.m, self.v)))

    def lr_now(self) -> float:
        if self.spec.schedule == "constant":
            return self.spec.lr
        progress = min(max((self.step_idx - 1) / max(self.total_steps - 1, 1), 0.0), 1.0)
        return self.spec.lr * 0.5 * (1.0 + math.cos(math.pi * progress))

    @torch.no_grad()
    def step(self) -> dict[str, float]:
        self.step_idx += 1
        b1 = self.spec.beta1
        b2 = self.spec.beta2
        b1_corr = max(1.0 - b1**self.step_idx, EPS)
        b2_corr = max(1.0 - b2**self.step_idx, EPS)
        lr_t = self.lr_now()
        keep_fracs: list[float] = []
        update_norms: list[float] = []
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            grad = p.grad
            if not torch.isfinite(grad).all():
                raise FloatingPointError("nonfinite gradient")
            if self.spec.weight_decay:
                p.mul_(1.0 - lr_t * self.spec.weight_decay)
            m = self.m[i]
            v = self.v[i]
            m.mul_(b1).add_(grad, alpha=1.0 - b1)
            v.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
            update = (m / b1_corr) / ((v / b2_corr).sqrt().add(1e-8))
            if self.spec.optimizer == "cautious_adamw":
                mask = update.mul(grad).gt(0)
                keep = int(mask.sum().item())
                if keep:
                    update = update.mul(mask).mul(float(mask.numel()) / float(keep))
                    keep_fracs.append(keep / float(mask.numel()))
                else:
                    update = torch.zeros_like(update)
                    keep_fracs.append(0.0)
            else:
                keep_fracs.append(1.0)
            update_norms.append(float(update.norm().item()))
            p.add_(update, alpha=-lr_t)
        return {
            "lr_t": lr_t,
            "mask_keep_frac": finite_mean(keep_fracs),
            "update_norm": finite_mean(update_norms),
        }


def make_specs(cfg: Config, batch_size: int) -> list[Spec]:
    specs: list[Spec] = []
    for lr in cfg.lrs:
        for wd in cfg.weight_decays:
            for sched in cfg.schedules:
                specs.append(Spec("adamw", lr, wd, sched, batch_size))
                specs.append(Spec("cautious_adamw", lr, wd, sched, batch_size))
    return specs


def run_one(seed: int, cell: Cell, task: TaskData, spec: Spec, base_state: dict[str, torch.Tensor], cfg: Config, logger: JsonlLogger) -> tuple[dict[str, object], list[dict[str, object]]]:
    set_deterministic(seed, cfg.torch_threads)
    device = torch.device(cfg.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = make_model(task, device)
    model.load_state_dict({k: v.detach().clone().to(device) for k, v in base_state.items()})
    total_steps = math.ceil(cfg.example_budget / spec.batch_size)
    opt = AdamBoundaryOptimizer(model.parameters(), spec, total_steps=total_steps)
    x_train = task.x_train.to(device)
    y_train = task.y_train.to(device)
    x_eval = task.x_eval.to(device)
    y_eval = task.y_eval.to(device)
    examples = 0
    step = 0
    next_eval = 0
    eval_points: list[tuple[int, float]] = []
    curves: list[dict[str, object]] = []
    mask_fracs: list[float] = []
    update_norms: list[float] = []
    lr_values: list[float] = []
    nonfinite = 0
    started = time.perf_counter()
    batches = [make_indices(task.x_train.shape[0], spec.batch_size, seed, i) for i in range(total_steps + 1)]
    while examples < cfg.example_budget:
        if examples >= next_eval:
            loss_eval, acc_eval = evaluate(model, x_eval, y_eval)
            eval_points.append((examples, loss_eval))
            curves.append({
                "source": "C71",
                "run_id": cfg.run_id,
                "cell": cell.cell_id,
                "task": cell.task,
                "architecture": cell.architecture,
                "seed": seed,
                "method_family": spec.method_family,
                "config_id": spec.config_id,
                "optimizer": spec.optimizer,
                "lr": spec.lr,
                "weight_decay": spec.weight_decay,
                "schedule": spec.schedule,
                "batch_size": spec.batch_size,
                "examples_seen": examples,
                "eval_loss": loss_eval,
                "eval_acc": acc_eval,
            })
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
        mask_fracs.append(float(info["mask_keep_frac"]))
        update_norms.append(float(info["update_norm"]))
        lr_values.append(float(info["lr_t"]))
        examples += min(spec.batch_size, cfg.example_budget - examples)
        step += 1
    final_loss, final_acc = evaluate(model, x_eval, y_eval)
    eval_points.append((examples, final_loss))
    wall = time.perf_counter() - started
    params = param_count(model)
    row = {
        "source": "C71",
        "run_id": cfg.run_id,
        "cell": cell.cell_id,
        "task": cell.task,
        "architecture": cell.architecture,
        "seed": seed,
        "optimizer": spec.optimizer,
        "method_family": spec.method_family,
        "method_identity": spec.optimizer,
        "is_proxy": "false",
        "proxy_target": "",
        "config_id": spec.config_id,
        "lr": spec.lr,
        "weight_decay": spec.weight_decay,
        "schedule": spec.schedule,
        "batch_size": spec.batch_size,
        "examples_seen": examples,
        "steps": step,
        "early_loss_auc": early_auc(eval_points, cfg.example_budget),
        "final_loss": final_loss,
        "final_acc": final_acc,
        "mask_keep_frac_mean": finite_mean(mask_fracs),
        "mask_keep_frac_min": min(mask_fracs) if mask_fracs else float("nan"),
        "update_norm_mean": finite_mean(update_norms),
        "lr_t_mean": finite_mean(lr_values),
        "lr_t_final": lr_values[-1] if lr_values else float("nan"),
        "wall_time_sec": wall,
        "nonfinite_count": nonfinite,
        "state_bytes_persistent": opt.state_bytes(),
        "state_bytes_transient_upper": opt.state_bytes() + params * 4 + (params * 4 if spec.optimizer == "cautious_adamw" else 0),
        "transient_extra_bytes": params * 4 if spec.optimizer == "cautious_adamw" else 0,
        "peak_gpu_mem_mb": float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0,
        "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
    }
    logger.write("eval", "eval", step, "ok" if nonfinite == 0 else "warning", metrics=row)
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
    grouped: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault((str(row["cell"]), str(row["config_id"])), []).append(row)
    out: list[dict[str, object]] = []
    for (cell, config_id), rs in sorted(grouped.items()):
        first = rs[0]
        row = {key: first[key] for key in ("source", "cell", "task", "architecture", "optimizer", "method_family", "method_identity", "config_id", "is_proxy", "proxy_target", "lr", "weight_decay", "schedule", "batch_size")}
        row.update({
            "n": len(rs),
            "early_loss_auc_mean": finite_mean(float(r["early_loss_auc"]) for r in rs),
            "early_loss_auc_std": finite_std(float(r["early_loss_auc"]) for r in rs),
            "final_loss_mean": finite_mean(float(r["final_loss"]) for r in rs),
            "final_loss_std": finite_std(float(r["final_loss"]) for r in rs),
            "final_acc_mean": finite_mean(float(r["final_acc"]) for r in rs),
            "final_acc_std": finite_std(float(r["final_acc"]) for r in rs),
            "mask_keep_frac_mean": finite_mean(float(r["mask_keep_frac_mean"]) for r in rs),
            "mask_keep_frac_min": finite_mean(float(r["mask_keep_frac_min"]) for r in rs),
            "update_norm_mean": finite_mean(float(r["update_norm_mean"]) for r in rs),
            "wall_time_sec_mean": finite_mean(float(r["wall_time_sec"]) for r in rs),
            "nonfinite_count": sum(int(r["nonfinite_count"]) for r in rs),
            "state_bytes_persistent": int(first["state_bytes_persistent"]),
            "state_bytes_transient_upper": int(first["state_bytes_transient_upper"]),
            "transient_extra_bytes": int(first["transient_extra_bytes"]),
            "peak_gpu_mem_mb_mean": finite_mean(float(r["peak_gpu_mem_mb"]) for r in rs),
            "max_rss_mb_mean": finite_mean(float(r["max_rss_mb"]) for r in rs),
        })
        out.append(row)
    best: dict[tuple[str, str], dict[str, object]] = {}
    for row in out:
        key = (str(row["cell"]), str(row["method_family"]))
        rank = (
            int(row["nonfinite_count"]),
            float(row["early_loss_auc_mean"]),
            float(row["final_loss_mean"]),
            -float(row["final_acc_mean"]),
        )
        if key not in best or rank < (
            int(best[key]["nonfinite_count"]),
            float(best[key]["early_loss_auc_mean"]),
            float(best[key]["final_loss_mean"]),
            -float(best[key]["final_acc_mean"]),
        ):
            best[key] = row
    return out, best


def seed_pairs(rows: list[dict[str, object]], best: dict[tuple[str, str], dict[str, object]]) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for cell in sorted({str(r["cell"]) for r in rows}):
        adam = best.get((cell, "adamw"))
        cadam = best.get((cell, "cautious_adamw"))
        if adam is None or cadam is None:
            continue
        adam_rows = {int(r["seed"]): r for r in rows if str(r["cell"]) == cell and str(r["config_id"]) == str(adam["config_id"])}
        cadam_rows = {int(r["seed"]): r for r in rows if str(r["cell"]) == cell and str(r["config_id"]) == str(cadam["config_id"])}
        loss_signs: list[str] = []
        acc_signs: list[str] = []
        auc_signs: list[str] = []
        for seed in sorted(set(adam_rows) & set(cadam_rows)):
            a = adam_rows[seed]
            c = cadam_rows[seed]
            loss_delta = float(c["final_loss"]) - float(a["final_loss"])
            acc_delta = float(c["final_acc"]) - float(a["final_acc"])
            auc_delta = float(c["early_loss_auc"]) - float(a["early_loss_auc"])
            loss_signs.append("-" if loss_delta < 0 else "+" if loss_delta > 0 else "0")
            acc_signs.append("+" if acc_delta > 0 else "-" if acc_delta < 0 else "0")
            auc_signs.append("-" if auc_delta < 0 else "+" if auc_delta > 0 else "0")
            out.append({
                "source": "C71",
                "task": cell,
                "architecture": c["architecture"],
                "seed": seed,
                "method_family": "cautious_adamw",
                "candidate_config_id": cadam["config_id"],
                "adamw_config_id": adam["config_id"],
                "final_loss_delta": loss_delta,
                "final_acc_delta_pp": acc_delta * 100.0,
                "early_auc_delta_frac": auc_delta / max(abs(float(a["early_loss_auc"])), EPS),
            })
        out.append({
            "source": "C71",
            "task": cell,
            "architecture": str(cadam["architecture"]),
            "seed": "signs",
            "method_family": "cautious_adamw",
            "candidate_config_id": cadam["config_id"],
            "adamw_config_id": adam["config_id"],
            "final_loss_delta": "".join(loss_signs),
            "final_acc_delta_pp": "".join(acc_signs),
            "early_auc_delta_frac": "".join(auc_signs),
        })
    return out


def gate_rows(best: dict[tuple[str, str], dict[str, object]]) -> tuple[list[dict[str, object]], dict[str, object]]:
    rows: list[dict[str, object]] = []
    pass_cells: list[str] = []
    erased_cells: list[str] = []
    unstable_cells: list[str] = []
    for cell in sorted({k[0] for k in best}):
        adam = best.get((cell, "adamw"))
        cadam = best.get((cell, "cautious_adamw"))
        if adam is None or cadam is None:
            continue
        early_gap = (float(cadam["early_loss_auc_mean"]) - float(adam["early_loss_auc_mean"])) / max(abs(float(adam["early_loss_auc_mean"])), EPS)
        loss_gap = (float(cadam["final_loss_mean"]) - float(adam["final_loss_mean"])) / max(abs(float(adam["final_loss_mean"])), EPS)
        acc_gap = float(cadam["final_acc_mean"]) - float(adam["final_acc_mean"])
        wall_ratio = float(cadam["wall_time_sec_mean"]) / max(float(adam["wall_time_sec_mean"]), EPS)
        early_win = early_gap <= -0.03
        loss_win = loss_gap <= -0.02
        no_harm = acc_gap >= -0.005 and int(cadam["nonfinite_count"]) == 0
        acceptable_wall = wall_ratio <= 1.5
        cell_pass = bool((early_win or loss_win) and no_harm and acceptable_wall)
        if cell_pass:
            pass_cells.append(cell)
        elif abs(early_gap) < 0.03 and abs(loss_gap) < 0.02:
            erased_cells.append(cell)
        else:
            unstable_cells.append(cell)
        rows.append({
            "source": "C71",
            "cell": cell,
            "task": cadam["task"],
            "architecture": cadam["architecture"],
            "adamw_config_id": adam["config_id"],
            "cadamw_config_id": cadam["config_id"],
            "early_auc_gap_frac": early_gap,
            "final_loss_gap_frac": loss_gap,
            "final_acc_gap_pp": acc_gap * 100.0,
            "wall_ratio": wall_ratio,
            "mask_keep_frac_mean": cadam["mask_keep_frac_mean"],
            "state_bytes_persistent": cadam["state_bytes_persistent"],
            "state_bytes_transient_upper": cadam["state_bytes_transient_upper"],
            "adamw_state_bytes_persistent": adam["state_bytes_persistent"],
            "same_state_bytes": int(cadam["state_bytes_persistent"]) == int(adam["state_bytes_persistent"]),
            "nonfinite_count": cadam["nonfinite_count"],
            "cell_pass": cell_pass,
        })
    decision = "continue_cadamw_required_control" if len(pass_cells) >= 2 and len(pass_cells) >= math.ceil(len(rows) * 2 / 3) else "stop_archive_boundary_grid"
    policy = "include_cadamw_when_claiming_small_task_optimizer_gain" if decision.startswith("continue") else "include_cadamw_as_historical_control_for_mask_or_denominator_claims_not_as_unconditional_winner"
    gate = {
        "decision": decision,
        "pass_cells": pass_cells,
        "erased_or_near_tie_cells": erased_cells,
        "unstable_or_harm_cells": unstable_cells,
        "policy": policy,
        "gate_rule": "continue only if C-AdamW keeps >=3% early-AUC or >=2% final-loss advantage with no accuracy harm on at least 2/3 compact cells under matched LR/WD/schedule tuning and acceptable wall overhead",
    }
    return rows, gate


def normalized_rows(best: dict[tuple[str, str], dict[str, object]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for cell, family in sorted(best):
        ref = best.get((cell, "adamw"))
        cand = best[(cell, family)]
        if ref is None:
            continue
        loss_gap = (float(cand["final_loss_mean"]) - float(ref["final_loss_mean"])) / max(abs(float(ref["final_loss_mean"])), EPS)
        acc_gap = float(cand["final_acc_mean"]) - float(ref["final_acc_mean"])
        early_gap = (float(cand["early_loss_auc_mean"]) - float(ref["early_loss_auc_mean"])) / max(abs(float(ref["early_loss_auc_mean"])), EPS)
        rows.append({
            "source": "C71",
            "task": cell,
            "architecture": cand["architecture"],
            "seed": "",
            "optimizer": cand["optimizer"],
            "method_identity": cand["method_identity"],
            "is_proxy": cand["is_proxy"],
            "proxy_target": cand["proxy_target"],
            "lr": cand["lr"],
            "weight_decay": cand["weight_decay"],
            "schedule": cand["schedule"],
            "final_loss": cand["final_loss_mean"],
            "final_acc": cand["final_acc_mean"],
            "early_loss_auc": cand["early_loss_auc_mean"],
            "ref_optimizer": "adamw",
            "ref_final_loss": ref["final_loss_mean"],
            "ref_final_acc": ref["final_acc_mean"],
            "ref_early_loss_auc": ref["early_loss_auc_mean"],
            "state_bytes_persistent": cand["state_bytes_persistent"],
            "state_bytes_transient_upper": cand["state_bytes_transient_upper"],
            "state_saving_vs_ref": 1.0 - float(cand["state_bytes_persistent"]) / max(float(ref["state_bytes_persistent"]), EPS),
            "loss_gap_vs_ref": loss_gap,
            "acc_gap_vs_ref_pp": acc_gap * 100.0,
            "early_auc_gap_vs_ref_frac": early_gap,
            "loss_ok": str(loss_gap <= 0.01),
            "acc_ok": str(acc_gap >= -0.005),
            "early_ok": str(early_gap <= 0.01),
            "state_ok": str(int(cand["state_bytes_persistent"]) <= int(ref["state_bytes_persistent"])),
            "not_dominated": "",
            "dominated_by": "",
            "gate_pass": "",
        })
    return rows


def write_report(path: Path, cfg: Config, command: str, best: dict[tuple[str, str], dict[str, object]], gates: list[dict[str, object]], gate: dict[str, object], artifacts: dict[str, str], total_wall: float, methodology: dict[str, object] | None = None) -> None:
    lines = [
        "# C71 C-AdamW Boundary Grid",
        "",
        "## Summary",
        "",
        f"Decision: **{gate['decision']}**.",
        f"Policy recommendation: `{gate['policy']}`.",
        "This compact grid tests whether exact C-AdamW remains ahead of widened/scheduled AdamW under matched LR, WD, schedule, batch, seed, and model budgets.",
        "",
        "## Method",
        "",
        f"- Run ID: `{cfg.run_id}`",
        f"- Command: `{command}`",
        f"- Device: `{cfg.device}`; runtime: {total_wall:.2f} sec",
        f"- Cells: {', '.join(c.cell_id for c in cfg.cells)}",
        f"- Seeds: {', '.join(map(str, cfg.seeds))}",
        f"- LR grid: {', '.join(map(str, cfg.lrs))}; WD grid: {', '.join(map(str, cfg.weight_decays))}; schedules: {', '.join(cfg.schedules)}",
        f"- Example budget/config: {cfg.example_budget}; eval every: {cfg.eval_every_examples}.",
        "",
        "## Gate",
        "",
        "| cell | AdamW best | C-AdamW best | early gap | loss gap | acc gap pp | wall ratio | mask keep | pass |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in gates:
        lines.append(
            f"| {r['cell']} | {r['adamw_config_id']} | {r['cadamw_config_id']} | "
            f"{float(r['early_auc_gap_frac']):.2%} | {float(r['final_loss_gap_frac']):.2%} | {float(r['final_acc_gap_pp']):.2f} | "
            f"{float(r['wall_ratio']):.2f} | {float(r['mask_keep_frac_mean']):.3f} | {r['cell_pass']} |"
        )
    lines += [
        "",
        f"Gate metadata: `{json.dumps(json_safe(gate), sort_keys=True)}`",
        "",
        "## Best Rows",
        "",
        "| cell | family | config | early AUC | final loss | final acc | mask keep | wall sec | state | transient | peak MB | nonfinite |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key in sorted(best):
        r = best[key]
        lines.append(
            f"| {r['cell']} | {r['method_family']} | {r['config_id']} | {float(r['early_loss_auc_mean']):.6f} | "
            f"{float(r['final_loss_mean']):.6f} | {float(r['final_acc_mean']):.4f} | {float(r['mask_keep_frac_mean']):.3f} | "
            f"{float(r['wall_time_sec_mean']):.4f} | {r['state_bytes_persistent']} | {r['state_bytes_transient_upper']} | "
            f"{float(r['peak_gpu_mem_mb_mean']):.2f} | {r['nonfinite_count']} |"
        )
    if methodology:
        summary_container = methodology.get("summary", methodology)
        summary = summary_container.get("summary", summary_container) if isinstance(summary_container, dict) else {}
        lines += [
            "",
            "## Methodology Gate",
            "",
            f"- Decision: `{summary.get('decision')}`",
            f"- Counts: caught={summary.get('caught_flag_count')}, clear={summary.get('clear_check_count')}, not_available={summary.get('not_available_check_count')}",
            f"- Output: `{cfg.output_dir / 'methodology_gate' / 'summary.json'}`",
        ]
    lines += ["", "## Artifacts", ""]
    for name, artifact_path in artifacts.items():
        lines.append(f"- `{name}`: `{artifact_path}`")
    lines += [
        "",
        "## Recommendation",
        "",
    ]
    if gate["decision"].startswith("continue"):
        lines.append("Keep exact C-AdamW as a required matched-budget control for future small cached optimizer probes, especially when claiming AdamW-family early-AUC or final-loss gains.")
    else:
        lines.append("Archive this as a boundary calibration: C-AdamW should remain a historical/control row for mask or denominator claims, but these cells do not justify treating it as an unconditional small-task winner.")
    lines += [
        "",
        "## Limitations",
        "",
        "- Compact cached-task probe, not a broad optimizer benchmark.",
        "- Exact C-AdamW is local C37/C40 semantics: AdamW update masked by current-gradient agreement and rescaled by kept fraction.",
        "- Transient bytes are upper-bound accounting; GPU memory is peak allocated as reported by PyTorch.",
        "- Small grids can falsify unconditional dominance but cannot prove absence of C-AdamW value in longer or larger regimes.",
        "",
        "## Changed Files",
        "",
        "- `/workspace/research/cycle-cadamw-boundary-grid/cadamw_boundary_grid_probe.py`",
        "- `/workspace/reports/C71_cadamw_boundary_grid.md`",
        "- Generated artifacts under the C71 output directory.",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_methodology_gate(cfg: Config) -> dict[str, object] | None:
    gate_script = Path("/workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py")
    if not gate_script.exists():
        return None
    import subprocess

    out_dir = cfg.output_dir / "methodology_gate"
    cmd = [
        sys.executable,
        str(gate_script),
        "--normalized-csv",
        str(cfg.output_dir / "normalized_methodology.csv"),
        "--seed-csv",
        str(cfg.output_dir / "seed_pairs.csv"),
        "--source",
        "C71",
        "--out-dir",
        str(out_dir),
    ]
    proc = subprocess.run(cmd, cwd="/workspace", text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    summary_path = out_dir / "summary.json"
    summary: dict[str, object] = {
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }
    if summary_path.exists():
        summary["summary"] = json.loads(summary_path.read_text(encoding="utf-8"))
    return summary


def run(cfg: Config, command: str) -> dict[str, object]:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    logger = JsonlLogger(cfg.output_dir / "events.jsonl", cfg.run_id)
    logger.write("run_start", "setup", 0, "starting", config={"cells": [c.cell_id for c in cfg.cells], "seeds": cfg.seeds, "device": cfg.device}, message="C71 boundary grid starting")
    started = time.perf_counter()
    rows: list[dict[str, object]] = []
    curves: list[dict[str, object]] = []
    for cell in cfg.cells:
        specs = make_specs(cfg, cell.batch_size)
        for seed in cfg.seeds:
            set_deterministic(seed, cfg.torch_threads)
            task = load_task(cell, seed, cfg)
            device = torch.device(cfg.device)
            base = make_model(task, device)
            base_state = {k: v.detach().cpu().clone() for k, v in base.state_dict().items()}
            for spec in specs:
                row, curve = run_one(seed, cell, task, spec, base_state, cfg, logger)
                rows.append(row)
                curves.extend(curve)
    agg, best = aggregate(rows)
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
    write_csv(Path(artifacts["aggregate"]), agg)
    write_csv(Path(artifacts["gate"]), gates)
    write_csv(Path(artifacts["seed_pairs"]), pairs)
    write_csv(Path(artifacts["normalized_methodology"]), norm)
    methodology = run_methodology_gate(cfg)
    summary = {
        "run_id": cfg.run_id,
        "decision": gate["decision"],
        "policy": gate["policy"],
        "command": command,
        "cells": [c.cell_id for c in cfg.cells],
        "seeds": cfg.seeds,
        "gate": gate,
        "methodology_gate": methodology,
        "artifacts": artifacts,
        "total_wall_sec": total_wall,
        "max_peak_gpu_mem_mb": max([float(r["peak_gpu_mem_mb"]) for r in rows] or [0.0]),
        "max_rss_mb": max([float(r["max_rss_mb"]) for r in rows] or [0.0]),
    }
    Path(artifacts["summary"]).write_text(json.dumps(json_safe(summary), indent=2, sort_keys=True), encoding="utf-8")
    write_report(cfg.report_path, cfg, command, best, gates, gate, artifacts, total_wall, methodology)
    logger.write("run_end", "done", 0, "completed", metrics={"total_wall_sec": total_wall, "decision": gate["decision"]}, artifacts=artifacts)
    print(json.dumps(json_safe(summary), indent=2, sort_keys=True))
    return summary


def default_run_id(smoke: bool) -> str:
    suffix = "smoke" if smoke else "pilot"
    return f"C71_cadamw_boundary_grid_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{suffix}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", default="sklearn_digits:64:tiny_mlp,sklearn_digits:256:tiny_mlp,mnist:64:tiny_cnn")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--example-budget", type=int, default=1024)
    parser.add_argument("--eval-every-examples", type=int, default=256)
    parser.add_argument("--digits-train-size", type=int, default=1200)
    parser.add_argument("--digits-eval-size", type=int, default=360)
    parser.add_argument("--image-train-size", type=int, default=2048)
    parser.add_argument("--image-eval-size", type=int, default=1024)
    parser.add_argument("--lrs", default="0.003,0.006,0.01,0.03")
    parser.add_argument("--weight-decays", default="0,0.01")
    parser.add_argument("--schedules", default="constant,cosine")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--report-path", type=Path, default=Path("/workspace/reports/C71_cadamw_boundary_grid.md"))
    parser.add_argument("--run-id", default="")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if args.smoke:
        args.cells = "sklearn_digits:64:tiny_mlp"
        args.seeds = "0"
        args.example_budget = min(args.example_budget, 256)
        args.eval_every_examples = min(args.eval_every_examples, 128)
        args.lrs = "0.003,0.01"
        args.weight_decays = "0"
        args.schedules = "constant"
    run_id = args.run_id or default_run_id(args.smoke)
    output_dir = args.output_dir or Path("/workspace/research/cycle-cadamw-boundary-grid/artifacts") / run_id
    cfg = Config(
        parse_cells(args.cells),
        parse_csv_ints(args.seeds),
        args.example_budget,
        args.eval_every_examples,
        args.digits_train_size,
        args.digits_eval_size,
        args.image_train_size,
        args.image_eval_size,
        parse_csv_floats(args.lrs),
        parse_csv_floats(args.weight_decays),
        parse_csv_strs(args.schedules),
        args.device,
        args.torch_threads,
        output_dir,
        args.report_path,
        run_id,
        args.smoke,
    )
    command = "uv run python " + " ".join(shlex.quote(part) for part in [str(Path(__file__)), *sys.argv[1:]])
    run(cfg, command)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
