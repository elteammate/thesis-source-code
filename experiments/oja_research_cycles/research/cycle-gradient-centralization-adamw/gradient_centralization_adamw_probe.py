#!/usr/bin/env python3
"""C63 gradient-centralization AdamW smoke.

Local cached-image probe for gradient/moment centralization variants around
AdamW. This is not Orthogonal-AdamW, GAF, Oja, spike/norm reset, or AGC.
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


SCHEMA = "ml-pytorch-experiment-v1"
TASKS = ("mnist", "fashion_mnist")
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
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_eval: torch.Tensor
    y_eval: torch.Tensor
    source: str


@dataclass(frozen=True)
class Spec:
    optimizer: str
    method_family: str
    lr: float
    weight_decay: float
    beta1: float = 0.9
    beta2: float = 0.999
    include_1d: bool = False

    @property
    def is_proxy(self) -> bool:
        return self.optimizer not in {"adamw", "cautious_adamw"}

    @property
    def proxy_target(self) -> str:
        if self.optimizer == "gc_before_moments":
            return "gradient centralization before AdamW moment updates"
        if self.optimizer == "gc_after_moment_update":
            return "centralize first moment/update after moment update"
        if self.optimizer == "moment_centralization":
            return "centralize AdamW first moment buffer before update"
        if self.optimizer == "gc_before_include_1d":
            return "gradient centralization before moments including 1D bias/norm-like tensors"
        return ""

    @property
    def config_id(self) -> str:
        suffix = "_incl1d" if self.include_1d else "_excl1d"
        return f"{self.optimizer}_lr{self.lr:g}_wd{self.weight_decay:g}_b1{self.beta1:g}_b2{self.beta2:g}{suffix}"


@dataclass(frozen=True)
class Config:
    tasks: tuple[str, ...]
    seeds: tuple[int, ...]
    example_budget: int
    eval_every_examples: int
    batch_size: int
    image_train_size: int
    image_eval_size: int
    lrs: tuple[float, ...]
    weight_decays: tuple[float, ...]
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
        raise ValueError("expected at least one int")
    return vals


def parse_csv_tasks(text: str) -> tuple[str, ...]:
    vals = tuple(part.strip() for part in text.split(",") if part.strip())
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


def image_to_tensor(image: object) -> torch.Tensor:
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[..., 0]
    return torch.from_numpy(arr).div(255.0)


def load_image_task(name: str, seed: int, cfg: Config) -> TaskData:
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


def centralize(t: torch.Tensor, include_1d: bool = False) -> torch.Tensor:
    if t.ndim > 1:
        dims = tuple(range(1, t.ndim))
        return t - t.mean(dim=dims, keepdim=True)
    if include_1d and t.ndim == 1:
        return t - t.mean()
    return t


def centralization_removed_frac(before: torch.Tensor, after: torch.Tensor) -> float:
    base = float(before.norm().item())
    if base <= EPS:
        return 0.0
    return max(0.0, min(1.0, 1.0 - float(after.norm().item()) / base))


def param_count(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


class ProbeOptimizer:
    def __init__(self, params: Iterable[nn.Parameter], spec: Spec) -> None:
        self.params = [p for p in params if p.requires_grad]
        self.spec = spec
        self.step_idx = 0
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    def state_bytes(self) -> int:
        return int(sum((m.numel() + v.numel()) * 4 for m, v in zip(self.m, self.v)))

    def transient_extra_bytes(self) -> int:
        return int(sum(p.numel() * 4 for p in self.params)) if self.spec.is_proxy or self.spec.optimizer == "cautious_adamw" else 0

    @torch.no_grad()
    def step(self) -> dict[str, float]:
        self.step_idx += 1
        b1 = self.spec.beta1
        b2 = self.spec.beta2
        b1_corr = max(1.0 - b1**self.step_idx, EPS)
        b2_corr = max(1.0 - b2**self.step_idx, EPS)
        removed: list[float] = []
        keep_fracs: list[float] = []
        centralized_tensors = 0
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            grad = p.grad
            if not torch.isfinite(grad).all():
                raise FloatingPointError("nonfinite gradient")
            used_grad = grad
            if self.spec.optimizer in {"gc_before_moments", "gc_before_include_1d"}:
                used_grad = centralize(grad, include_1d=self.spec.include_1d)
                if used_grad.data_ptr() != grad.data_ptr() or self.spec.include_1d or grad.ndim > 1:
                    removed.append(centralization_removed_frac(grad, used_grad))
                    centralized_tensors += int(grad.ndim > 1 or self.spec.include_1d)
            if self.spec.weight_decay:
                p.mul_(1.0 - self.spec.lr * self.spec.weight_decay)
            m = self.m[i]
            v = self.v[i]
            m.mul_(b1).add_(used_grad, alpha=1.0 - b1)
            v.mul_(b2).addcmul_(used_grad, used_grad, value=1.0 - b2)
            mhat = m / b1_corr
            if self.spec.optimizer == "moment_centralization":
                centered = centralize(mhat, include_1d=False)
                removed.append(centralization_removed_frac(mhat, centered))
                centralized_tensors += int(mhat.ndim > 1)
                mhat = centered
            update = mhat / ((v / b2_corr).sqrt().add(1e-8))
            if self.spec.optimizer == "gc_after_moment_update":
                centered = centralize(update, include_1d=False)
                removed.append(centralization_removed_frac(update, centered))
                centralized_tensors += int(update.ndim > 1)
                update = centered
            if self.spec.optimizer == "cautious_adamw":
                mask = update.mul(grad).gt(0)
                keep = int(mask.sum().item())
                update = update.mul(mask).mul(float(mask.numel()) / max(float(keep), 1.0)) if keep else torch.zeros_like(update)
                keep_fracs.append(keep / max(float(mask.numel()), 1.0))
            p.add_(update, alpha=-self.spec.lr)
        return {
            "center_removed_frac": finite_mean(removed),
            "centralized_tensor_count": float(centralized_tensors),
            "mask_keep_frac": finite_mean(keep_fracs),
        }


def evaluate(model: nn.Module, x: torch.Tensor, y: torch.Tensor, batch_size: int = 1024) -> tuple[float, float]:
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
    return loss_sum / max(total, 1), correct / max(total, 1)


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


def make_indices(num_examples: int, batch_size: int, seed: int, salt: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed * 1_000_003 + salt)
    return torch.randint(0, num_examples, (batch_size,), generator=gen)


def make_specs(cfg: Config) -> list[Spec]:
    specs: list[Spec] = []
    for wd in cfg.weight_decays:
        for lr in cfg.lrs:
            specs.append(Spec("adamw", "adamw", lr, wd))
            specs.append(Spec("cautious_adamw", "cautious_adamw", lr, wd))
            specs.append(Spec("gc_before_moments", "gc_before_moments", lr, wd, include_1d=False))
            specs.append(Spec("gc_before_include_1d", "gc_before_include_1d", lr, wd, include_1d=True))
            specs.append(Spec("gc_after_moment_update", "gc_after_moment_update", lr, wd, include_1d=False))
            specs.append(Spec("moment_centralization", "moment_centralization", lr, wd, include_1d=False))
    return specs


def run_one(seed: int, task: TaskData, spec: Spec, base_state: dict[str, torch.Tensor], batches: list[torch.Tensor], cfg: Config, logger: JsonlLogger) -> tuple[dict[str, object], list[dict[str, object]]]:
    set_deterministic(seed, cfg.torch_threads)
    device = torch.device(cfg.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = TinyCNN().to(device)
    model.load_state_dict({k: v.detach().clone().to(device) for k, v in base_state.items()})
    opt = ProbeOptimizer(model.parameters(), spec)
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
    removed_points: list[float] = []
    centralized_counts: list[float] = []
    keep_points: list[float] = []
    started = time.perf_counter()
    while examples < cfg.example_budget:
        if examples >= next_eval:
            loss, acc = evaluate(model, x_eval, y_eval)
            eval_points.append((examples, loss))
            curves.append({"task": task.name, "architecture": task.architecture, "seed": seed, "method_family": spec.method_family, "optimizer": spec.optimizer, "config_id": spec.config_id, "examples_seen": examples, "eval_loss": loss, "eval_acc": acc})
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
            info = opt.step()
        except FloatingPointError:
            nonfinite += 1
            break
        if math.isfinite(float(info["center_removed_frac"])):
            removed_points.append(float(info["center_removed_frac"]))
        if math.isfinite(float(info["centralized_tensor_count"])):
            centralized_counts.append(float(info["centralized_tensor_count"]))
        if math.isfinite(float(info["mask_keep_frac"])):
            keep_points.append(float(info["mask_keep_frac"]))
        examples += min(cfg.batch_size, cfg.example_budget - examples)
        step += 1
    final_loss, final_acc = evaluate(model, x_eval, y_eval)
    eval_points.append((examples, final_loss))
    wall = time.perf_counter() - started
    params = param_count(model)
    row = {
        "source": "C63",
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
        "include_1d": spec.include_1d,
        "examples_seen": examples,
        "early_loss_auc": auc(eval_points, cfg.example_budget),
        "final_loss": final_loss,
        "final_acc": final_acc,
        "center_removed_frac_mean": finite_mean(removed_points),
        "centralized_tensor_count_mean": finite_mean(centralized_counts),
        "mask_keep_frac_mean": finite_mean(keep_points),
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


def aggregate(rows: list[dict[str, object]]) -> tuple[list[dict[str, object]], dict[tuple[str, str], dict[str, object]]]:
    grouped: dict[tuple[str, str, str], list[dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault((str(row["task"]), str(row["method_family"]), str(row["config_id"])), []).append(row)
    out: list[dict[str, object]] = []
    for (task, family, config_id), rs in sorted(grouped.items()):
        first = rs[0]
        out.append({
            "source": "C63",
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
            "include_1d": first["include_1d"],
            "n": len(rs),
            "early_loss_auc_mean": finite_mean(float(r["early_loss_auc"]) for r in rs),
            "early_loss_auc_std": finite_std(float(r["early_loss_auc"]) for r in rs),
            "final_loss_mean": finite_mean(float(r["final_loss"]) for r in rs),
            "final_loss_std": finite_std(float(r["final_loss"]) for r in rs),
            "final_acc_mean": finite_mean(float(r["final_acc"]) for r in rs),
            "final_acc_std": finite_std(float(r["final_acc"]) for r in rs),
            "center_removed_frac_mean": finite_mean(float(r["center_removed_frac_mean"]) for r in rs),
            "centralized_tensor_count_mean": finite_mean(float(r["centralized_tensor_count_mean"]) for r in rs),
            "mask_keep_frac_mean": finite_mean(float(r["mask_keep_frac_mean"]) for r in rs),
            "wall_time_sec_mean": finite_mean(float(r["wall_time_sec"]) for r in rs),
            "nonfinite_count": sum(int(r["nonfinite_count"]) for r in rs),
            "state_bytes_persistent": int(first["state_bytes_persistent"]),
            "state_bytes_transient_upper": int(first["state_bytes_transient_upper"]),
            "transient_extra_bytes": int(first["transient_extra_bytes"]),
            "peak_gpu_mem_mb_mean": finite_mean(float(r["peak_gpu_mem_mb"]) for r in rs),
        })
    best: dict[tuple[str, str], dict[str, object]] = {}
    for row in out:
        key = (str(row["task"]), str(row["method_family"]))
        rank = (int(row["nonfinite_count"]), float(row["early_loss_auc_mean"]), float(row["final_loss_mean"]), -float(row["final_acc_mean"]))
        if key not in best:
            best[key] = row
            continue
        prior = best[key]
        prior_rank = (int(prior["nonfinite_count"]), float(prior["early_loss_auc_mean"]), float(prior["final_loss_mean"]), -float(prior["final_acc_mean"]))
        if rank < prior_rank:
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
                out.append({"source": "C63", "task": task, "architecture": a["architecture"], "seed": seed, "method_family": family, "candidate_config_id": cand["config_id"], "adamw_config_id": ref["config_id"], "final_loss_delta": loss_delta, "final_acc_delta_pp": acc_delta * 100.0, "early_auc_delta_frac": auc_delta / max(abs(float(a["early_loss_auc"])), EPS)})
            out.append({"source": "C63", "task": task, "architecture": ref_rows[sorted(ref_rows)[0]]["architecture"] if ref_rows else "", "seed": "signs", "method_family": family, "candidate_config_id": cand["config_id"], "adamw_config_id": ref["config_id"], "final_loss_delta": "".join(signs_loss), "final_acc_delta_pp": "".join(signs_acc), "early_auc_delta_frac": "".join(signs_auc)})
    return out


def gate_rows(best: dict[tuple[str, str], dict[str, object]]) -> tuple[list[dict[str, object]], dict[str, object]]:
    candidates = ("gc_before_moments", "gc_after_moment_update", "moment_centralization", "gc_before_include_1d")
    rows: list[dict[str, object]] = []
    pass_tasks: dict[str, list[str]] = {c: [] for c in candidates}
    for task in sorted({task for task, _ in best}):
        adam = best[(task, "adamw")]
        c_adam = best.get((task, "cautious_adamw"))
        controls = [best[(task, fam)] for fam in ("adamw", "cautious_adamw") if (task, fam) in best]
        for family in candidates:
            cand = best.get((task, family))
            if cand is None:
                continue
            best_control = min(controls, key=lambda r: (int(r["nonfinite_count"]), float(r["early_loss_auc_mean"]), float(r["final_loss_mean"])))
            early_gap = (float(cand["early_loss_auc_mean"]) - float(adam["early_loss_auc_mean"])) / max(abs(float(adam["early_loss_auc_mean"])), EPS)
            loss_gap = (float(cand["final_loss_mean"]) - float(adam["final_loss_mean"])) / max(abs(float(adam["final_loss_mean"])), EPS)
            acc_gap = float(cand["final_acc_mean"]) - float(adam["final_acc_mean"])
            dominated_by_cadam = False
            if c_adam is not None:
                dominated_by_cadam = (
                    int(c_adam["state_bytes_persistent"]) <= int(cand["state_bytes_persistent"])
                    and float(c_adam["early_loss_auc_mean"]) <= float(cand["early_loss_auc_mean"])
                    and float(c_adam["final_loss_mean"]) <= float(cand["final_loss_mean"])
                    and float(c_adam["final_acc_mean"]) >= float(cand["final_acc_mean"])
                )
            state_ok = int(cand["state_bytes_persistent"]) <= int(adam["state_bytes_persistent"])
            early_win = early_gap <= -0.03
            stable_final = loss_gap <= -0.01 and acc_gap >= 0.0
            task_pass = bool(state_ok and int(cand["nonfinite_count"]) == 0 and (early_win or stable_final) and not dominated_by_cadam)
            if task_pass:
                pass_tasks[family].append(task)
            rows.append({"source": "C63", "task": task, "method_family": family, "candidate_config_id": cand["config_id"], "best_control_family": best_control["method_family"], "early_auc_gap_vs_adamw_frac": early_gap, "final_loss_gap_vs_adamw_frac": loss_gap, "acc_gap_vs_adamw_pp": acc_gap * 100.0, "center_removed_frac_mean": cand["center_removed_frac_mean"], "centralized_tensor_count_mean": cand["centralized_tensor_count_mean"], "state_bytes_persistent": cand["state_bytes_persistent"], "adamw_state_bytes_persistent": adam["state_bytes_persistent"], "state_ok": state_ok, "dominated_by_c_adamw": dominated_by_cadam, "nonfinite_count": cand["nonfinite_count"], "task_pass": task_pass})
    promoted = [fam for fam, tasks in pass_tasks.items() if len(tasks) >= 2]
    one_cell_stable = [fam for fam, tasks in pass_tasks.items() if len(tasks) == 1]
    decision = "continue_gradient_centralization" if promoted else "stop_gradient_centralization_smoke"
    return rows, {"decision": decision, "pass_tasks": pass_tasks, "promoted_families": promoted, "one_cell_pass_families": one_cell_stable, "gate_rule": "continue only if centralized AdamW beats tuned AdamW by >=3% early AUC on both image cells or one image cell plus stable final improvement, with no state increase and no C42 dominance flags"}


def normalized_rows(best: dict[tuple[str, str], dict[str, object]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for task in sorted({task for task, _ in best}):
        ref = best[(task, "adamw")]
        for (t, family), cand in sorted(best.items()):
            if t != task:
                continue
            loss_gap = (float(cand["final_loss_mean"]) - float(ref["final_loss_mean"])) / max(abs(float(ref["final_loss_mean"])), EPS)
            acc_gap = float(cand["final_acc_mean"]) - float(ref["final_acc_mean"])
            early_gap = (float(cand["early_loss_auc_mean"]) - float(ref["early_loss_auc_mean"])) / max(abs(float(ref["early_loss_auc_mean"])), EPS)
            rows.append({"source": "C63", "task": task, "architecture": cand["architecture"], "seed": "", "optimizer": cand["optimizer"], "method_identity": cand["method_identity"], "is_proxy": str(cand["is_proxy"]).lower(), "proxy_target": cand["proxy_target"], "lr": cand["lr"], "weight_decay": cand["weight_decay"], "schedule": "constant", "final_loss": cand["final_loss_mean"], "final_acc": cand["final_acc_mean"], "early_loss_auc": cand["early_loss_auc_mean"], "ref_optimizer": "adamw", "ref_final_loss": ref["final_loss_mean"], "ref_final_acc": ref["final_acc_mean"], "ref_early_loss_auc": ref["early_loss_auc_mean"], "state_bytes_persistent": cand["state_bytes_persistent"], "state_bytes_transient_upper": cand["state_bytes_transient_upper"], "state_saving_vs_ref": 1.0 - float(cand["state_bytes_persistent"]) / max(float(ref["state_bytes_persistent"]), EPS), "loss_gap_vs_ref": loss_gap, "acc_gap_vs_ref_pp": acc_gap, "early_auc_gap_vs_ref_frac": early_gap, "loss_ok": str(loss_gap <= 0.01), "acc_ok": str(acc_gap >= -0.005), "early_ok": str(early_gap <= 0.01), "state_ok": str(int(cand["state_bytes_persistent"]) <= int(ref["state_bytes_persistent"])), "not_dominated": "", "dominated_by": "", "gate_pass": ""})
    return rows


def write_report(path: Path, cfg: Config, command: str, best: dict[tuple[str, str], dict[str, object]], gates: list[dict[str, object]], gate: dict[str, object], artifacts: dict[str, str], total_wall: float, methodology_summary: dict[str, object] | None = None) -> None:
    lines = ["# C63 Gradient Centralization AdamW", "", "## Summary", "", f"Decision: **{gate['decision']}**.", "This tiny cached-image CNN smoke tested AdamW-family gradient/moment centralization without adding optimizer state.", "", "## Method", "", f"- Run ID: `{cfg.run_id}`", f"- Command: `{command}`", f"- Device: `{cfg.device}`; runtime: {total_wall:.2f} sec", f"- Tasks: {', '.join(cfg.tasks)}; seeds: {', '.join(map(str, cfg.seeds))}", f"- Budget: {cfg.example_budget} examples/config, batch {cfg.batch_size}, eval every {cfg.eval_every_examples}.", "- Controls: tuned AdamW, exact C-AdamW, GC before moments with 1D excluded, GC after moment update, moment centralization, and include-1D exclusion-control.", "", "## Gate", "", "| task | family | config | early gap | loss gap | acc gap pp | removed norm | state | dominated C-AdamW | pass |", "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in gates:
        lines.append(f"| {r['task']} | {r['method_family']} | {r['candidate_config_id']} | {float(r['early_auc_gap_vs_adamw_frac']):.2%} | {float(r['final_loss_gap_vs_adamw_frac']):.2%} | {float(r['acc_gap_vs_adamw_pp']):.2f} | {float(r['center_removed_frac_mean']):.3f} | {r['state_bytes_persistent']} | {r['dominated_by_c_adamw']} | {r['task_pass']} |")
    lines += ["", f"Gate metadata: `{json.dumps(json_safe(gate), sort_keys=True)}`", "", "## Best Rows", "", "| task | family | config | early AUC | final loss | final acc | removed norm | state | transient | nonfinite |", "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key in sorted(best):
        r = best[key]
        lines.append(f"| {r['task']} | {r['method_family']} | {r['config_id']} | {float(r['early_loss_auc_mean']):.6f} | {float(r['final_loss_mean']):.6f} | {float(r['final_acc_mean']):.4f} | {float(r['center_removed_frac_mean']) if math.isfinite(float(r['center_removed_frac_mean'])) else float('nan'):.3f} | {r['state_bytes_persistent']} | {r['state_bytes_transient_upper']} | {r['nonfinite_count']} |")
    if methodology_summary:
        summary = methodology_summary.get("summary", methodology_summary)
        lines += ["", "## Methodology Gate", "", f"- Decision: `{summary.get('decision')}`", f"- Counts: caught={summary.get('caught_flag_count')}, clear={summary.get('clear_check_count')}, not_available={summary.get('not_available_check_count')}", f"- Output: `{cfg.output_dir / 'methodology_gate' / 'summary.json'}`"]
    lines += ["", "## Artifacts", ""]
    for name, artifact_path in artifacts.items():
        lines.append(f"- `{name}`: `{artifact_path}`")
    lines += ["", "## Recommendation", ""]
    if gate["decision"].startswith("continue"):
        lines.append("Continue only as a larger controlled probe with C42 flags reviewed; do not claim a broad optimizer win from this smoke.")
    else:
        lines.append("Stop C63 at this smoke. Centralization did not clear the image-cell gate without dominance concerns.")
    lines += ["", "## Limitations", "", "- Tiny CNN cached-image smoke only; not a large-model optimizer claim.", "- Local gradient centralization implementation, not an external package reproduction.", "- Single-process CUDA timing and upper-bound transient-byte accounting.", "- If C42 reports dominance, promotion is blocked regardless of raw metric wins."]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(cfg: Config, command: str) -> dict[str, object]:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    logger = JsonlLogger(cfg.output_dir / "events.jsonl", cfg.run_id)
    logger.write("run_start", "setup", 0, "starting", config={"tasks": cfg.tasks, "seeds": cfg.seeds, "device": cfg.device}, message="C63 gradient centralization AdamW smoke starting")
    started = time.perf_counter()
    specs = make_specs(cfg)
    rows: list[dict[str, object]] = []
    curves: list[dict[str, object]] = []
    for task_name in cfg.tasks:
        for seed in cfg.seeds:
            set_deterministic(seed, cfg.torch_threads)
            task = load_image_task(task_name, seed, cfg)
            device = torch.device(cfg.device)
            base = TinyCNN().to(device)
            base_state = {k: v.detach().cpu().clone() for k, v in base.state_dict().items()}
            batches = [make_indices(task.x_train.shape[0], cfg.batch_size, seed, i) for i in range(math.ceil(cfg.example_budget / cfg.batch_size) + 1)]
            for spec in specs:
                row, curve = run_one(seed, task, spec, base_state, batches, cfg, logger)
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
    write_csv(Path(artifacts["seed_pairs"]), pairs)
    write_csv(Path(artifacts["gate"]), gates)
    write_csv(Path(artifacts["normalized_methodology"]), norm)
    summary = {"run_id": cfg.run_id, "decision": gate["decision"], "command": command, "artifacts": artifacts, "tasks": cfg.tasks, "seeds": cfg.seeds, "gate": gate, "total_wall_sec": total_wall}
    Path(artifacts["summary"]).write_text(json.dumps(json_safe(summary), indent=2, sort_keys=True), encoding="utf-8")
    write_report(cfg.report_path, cfg, command, best, gates, gate, artifacts, total_wall)
    logger.write("run_end", "done", 0, "completed", metrics={"total_wall_sec": total_wall, "decision": gate["decision"]}, artifacts=artifacts)
    print(json.dumps(json_safe(summary), indent=2, sort_keys=True))
    return summary


def default_run_id(smoke: bool) -> str:
    suffix = "smoke" if smoke else "pilot"
    return f"C63_gradient_centralization_adamw_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{suffix}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", default="mnist,fashion_mnist")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--example-budget", type=int, default=1024)
    parser.add_argument("--eval-every-examples", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--image-train-size", type=int, default=2048)
    parser.add_argument("--image-eval-size", type=int, default=1024)
    parser.add_argument("--lrs", default="0.001,0.003,0.01")
    parser.add_argument("--weight-decays", default="0,0.01")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--report-path", type=Path, default=Path("/workspace/reports/C63_gradient_centralization_adamw.md"))
    parser.add_argument("--run-id", default="")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if args.smoke:
        args.example_budget = min(args.example_budget, 512)
        args.eval_every_examples = min(args.eval_every_examples, 128)
        args.lrs = "0.003,0.01"
        args.weight_decays = "0"
        args.seeds = "0"
    run_id = args.run_id or default_run_id(args.smoke)
    output_dir = args.output_dir or Path("/workspace/research/cycle-gradient-centralization-adamw/artifacts") / run_id
    cfg = Config(parse_csv_tasks(args.tasks), parse_csv_ints(args.seeds), args.example_budget, args.eval_every_examples, args.batch_size, args.image_train_size, args.image_eval_size, parse_csv_floats(args.lrs), parse_csv_floats(args.weight_decays), args.device, args.torch_threads, output_dir, args.report_path, run_id, args.smoke)
    command = "uv run python " + " ".join(shlex.quote(part) for part in [str(Path(__file__)), *sys.argv[1:]])
    run(cfg, command)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
