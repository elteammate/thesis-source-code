#!/usr/bin/env python3
"""C65 periodic SAM equal-compute CPU digits probe.

Bounded Stage-2 smoke for periodic SAM around a local AdamW implementation.
This is a wrapper/equal-compute lane, not an Oja, curvature-denominator, update
clipping, mask-cadence, or memory-efficient optimizer experiment.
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
SOURCE = "C65"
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
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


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


@dataclass(frozen=True)
class TaskData:
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_eval: torch.Tensor
    y_eval: torch.Tensor
    source: str


@dataclass(frozen=True)
class RunSpec:
    optimizer: str
    method_family: str
    lr: float
    weight_decay: float
    step_budget: int
    rho: float = 0.0
    sam_cadence: int = 0
    control_kind: str = "none"
    control_of_config_id: str = ""
    wall_target_ratio: float = 1.0
    backward_target_multiplier: float = 1.0

    @property
    def config_id(self) -> str:
        if self.control_kind != "none":
            safe_target = self.control_of_config_id.replace(",", "_")
            return f"{self.method_family}_of_{safe_target}_lr{self.lr:g}_wd{self.weight_decay:g}"
        if self.optimizer == "sam_adamw":
            cad = "every" if self.sam_cadence == 1 else f"k{self.sam_cadence}"
            return f"{self.method_family}_{cad}_rho{self.rho:g}_lr{self.lr:g}_wd{self.weight_decay:g}"
        return f"{self.method_family}_lr{self.lr:g}_wd{self.weight_decay:g}"

    @property
    def method_identity(self) -> str:
        if self.method_family == "periodic_sam_adamw":
            return "periodic_sam_adamw"
        if self.method_family == "sam_adamw_every_step":
            return "sam_adamw_every_step"
        if self.method_family == "cautious_adamw":
            return "cautious_adamw_exact_local"
        return self.method_family

    @property
    def is_proxy(self) -> bool:
        return False

    @property
    def proxy_target(self) -> str:
        if self.method_family == "cautious_adamw":
            return "Exact/local equation note: keep update*gradient > 0 and renormalize by numel/kept, matching established repo convention."
        return ""


@dataclass(frozen=True)
class Config:
    seeds: tuple[int, ...]
    base_steps: int
    eval_every_steps: int
    batch_size: int
    digits_train_size: int
    digits_eval_size: int
    lrs: tuple[float, ...]
    weight_decays: tuple[float, ...]
    rhos: tuple[float, ...]
    cadences: tuple[int, ...]
    device: str
    torch_threads: int
    output_dir: Path
    report_path: Path
    run_id: str
    smoke: bool


class LocalAdamW:
    def __init__(self, params: Iterable[nn.Parameter], lr: float, weight_decay: float, cautious: bool = False) -> None:
        self.params = [p for p in params if p.requires_grad]
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.cautious = bool(cautious)
        self.step_idx = 0
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.eps = 1.0e-8
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    def state_bytes(self) -> int:
        return int(sum((m.numel() + v.numel()) * m.element_size() for m, v in zip(self.m, self.v)))

    @torch.no_grad()
    def step(self) -> dict[str, float]:
        self.step_idx += 1
        b1_corr = max(1.0 - self.beta1**self.step_idx, EPS)
        b2_corr = max(1.0 - self.beta2**self.step_idx, EPS)
        kept: list[float] = []
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            grad = p.grad
            if not torch.isfinite(grad).all():
                raise FloatingPointError("nonfinite gradient")
            if self.weight_decay:
                p.mul_(1.0 - self.lr * self.weight_decay)
            m = self.m[i]
            v = self.v[i]
            m.mul_(self.beta1).add_(grad, alpha=1.0 - self.beta1)
            v.mul_(self.beta2).addcmul_(grad, grad, value=1.0 - self.beta2)
            update = (m / b1_corr) / ((v / b2_corr).sqrt().add(self.eps))
            if self.cautious:
                mask = update.mul(grad).gt(0)
                keep = int(mask.sum().item())
                if keep == 0:
                    update = torch.zeros_like(update)
                    kept.append(0.0)
                else:
                    update = update.mul(mask).mul(float(mask.numel()) / float(keep))
                    kept.append(keep / float(mask.numel()))
            p.add_(update, alpha=-self.lr)
        return {"mask_keep_frac": finite_mean(kept) if kept else 1.0}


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


def set_deterministic(seed: int, torch_threads: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(torch_threads)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False


def finite_mean(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.mean(vals)) if vals else float("nan")


def finite_std(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.std(vals)) if vals else float("nan")


def load_task(seed: int, cfg: Config) -> TaskData:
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
        x_train=x[train_idx],
        y_train=y[train_idx],
        x_eval=x[eval_idx],
        y_eval=y[eval_idx],
        source="sklearn.datasets.load_digits",
    )


def make_indices(num_examples: int, batch_size: int, seed: int, step: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed * 1_000_003 + step)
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


def auc_points(points: list[tuple[float, float]], end_x: float) -> float:
    pts = sorted((max(0.0, min(float(x), end_x)), float(y)) for x, y in points if math.isfinite(float(y)))
    if not pts:
        return float("nan")
    if pts[0][0] > 0:
        pts.insert(0, (0.0, pts[0][1]))
    if pts[-1][0] < end_x:
        pts.append((end_x, pts[-1][1]))
    area = 0.0
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        if x1 > x0:
            area += 0.5 * (y0 + y1) * (x1 - x0)
    return area / max(float(end_x), EPS)


def param_count(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def global_grad_norm(params: Iterable[nn.Parameter]) -> torch.Tensor:
    norms = [p.grad.detach().norm(2) for p in params if p.grad is not None]
    if not norms:
        return torch.tensor(0.0)
    return torch.stack(norms).norm(2)


@torch.no_grad()
def perturb_params(params: list[nn.Parameter], rho: float, grad_norm: torch.Tensor) -> list[torch.Tensor]:
    scale = float(rho) / (float(grad_norm.item()) + EPS)
    perturbations: list[torch.Tensor] = []
    for p in params:
        if p.grad is None:
            perturbations.append(torch.zeros_like(p))
            continue
        e_w = p.grad.detach().mul(scale)
        p.add_(e_w)
        perturbations.append(e_w)
    return perturbations


@torch.no_grad()
def restore_params(params: list[nn.Parameter], perturbations: list[torch.Tensor]) -> None:
    for p, e_w in zip(params, perturbations):
        p.sub_(e_w)


def run_one(
    seed: int,
    task: TaskData,
    spec: RunSpec,
    base_state: dict[str, torch.Tensor],
    cfg: Config,
    logger: JsonlLogger,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    set_deterministic(seed, cfg.torch_threads)
    device = torch.device(cfg.device)
    model = TinyMLP().to(device)
    model.load_state_dict({k: v.clone().to(device) for k, v in base_state.items()})
    optimizer = LocalAdamW(
        model.parameters(),
        lr=spec.lr,
        weight_decay=spec.weight_decay,
        cautious=spec.optimizer == "cautious_adamw",
    )
    params = [p for p in model.parameters() if p.requires_grad]
    x_train = task.x_train.to(device)
    y_train = task.y_train.to(device)
    x_eval = task.x_eval.to(device)
    y_eval = task.y_eval.to(device)

    curves: list[dict[str, object]] = []
    eval_by_step: list[tuple[float, float]] = []
    eval_by_backward: list[tuple[float, float]] = []
    eval_by_wall: list[tuple[float, float]] = []
    mask_keep: list[float] = []
    sharp_delta: list[float] = []
    grad_norms: list[float] = []
    nonfinite_count = 0
    backward_calls = 0
    sam_steps = 0
    started = time.perf_counter()

    for step in range(spec.step_budget + 1):
        if step == spec.step_budget or step % cfg.eval_every_steps == 0:
            elapsed = time.perf_counter() - started
            eval_loss, eval_acc = evaluate(model, x_eval, y_eval)
            eval_by_step.append((step, eval_loss))
            eval_by_backward.append((backward_calls, eval_loss))
            eval_by_wall.append((elapsed, eval_loss))
            curves.append(
                {
                    "source": SOURCE,
                    "task": "sklearn_digits",
                    "seed": seed,
                    "optimizer": spec.optimizer,
                    "method_family": spec.method_family,
                    "config_id": spec.config_id,
                    "control_kind": spec.control_kind,
                    "control_of_config_id": spec.control_of_config_id,
                    "step": step,
                    "backward_calls": backward_calls,
                    "wall_sec": elapsed,
                    "eval_loss": eval_loss,
                    "eval_acc": eval_acc,
                    "rho": spec.rho,
                    "sam_cadence": spec.sam_cadence,
                }
            )
            if not math.isfinite(eval_loss):
                nonfinite_count += 1
                break
        if step == spec.step_budget:
            break

        idx = make_indices(task.x_train.shape[0], cfg.batch_size, seed, step).to(device)
        model.train()
        use_sam = spec.optimizer == "sam_adamw" and spec.sam_cadence > 0 and step % spec.sam_cadence == 0
        optimizer.zero_grad()
        loss = F.cross_entropy(model(x_train[idx]), y_train[idx])
        if not torch.isfinite(loss):
            nonfinite_count += 1
            break
        loss.backward()
        backward_calls += 1
        if use_sam:
            grad_norm = global_grad_norm(params)
            grad_norms.append(float(grad_norm.item()))
            perturbations = perturb_params(params, spec.rho, grad_norm)
            optimizer.zero_grad()
            neighborhood_loss = F.cross_entropy(model(x_train[idx]), y_train[idx])
            if not torch.isfinite(neighborhood_loss):
                nonfinite_count += 1
                restore_params(params, perturbations)
                break
            neighborhood_loss.backward()
            backward_calls += 1
            restore_params(params, perturbations)
            sharp_delta.append(float((neighborhood_loss.detach() - loss.detach()).item()))
            sam_steps += 1
        try:
            info = optimizer.step()
            mask_keep.append(float(info["mask_keep_frac"]))
        except FloatingPointError:
            nonfinite_count += 1
            break

    final_loss, final_acc = evaluate(model, x_eval, y_eval)
    wall = time.perf_counter() - started
    p_count = param_count(model)
    state_bytes = optimizer.state_bytes()
    param_bytes = p_count * 4
    grad_bytes = p_count * 4
    transient_sam_upper = param_bytes if spec.optimizer == "sam_adamw" else 0
    transient_mask_upper = param_bytes if spec.optimizer == "cautious_adamw" else 0
    transient_upper = state_bytes + grad_bytes + max(transient_sam_upper, transient_mask_upper)
    step_auc = auc_points(eval_by_step, max(float(spec.step_budget), 1.0))
    backward_auc = auc_points(eval_by_backward, max(float(backward_calls), 1.0))
    wall_auc = auc_points(eval_by_wall, max(float(wall), EPS))
    row = {
        "source": SOURCE,
        "run_id": cfg.run_id,
        "task": "sklearn_digits",
        "architecture": "tiny_mlp_64_96_96_10",
        "seed": seed,
        "optimizer": spec.optimizer,
        "method_family": spec.method_family,
        "method_identity": spec.method_identity,
        "is_proxy": str(spec.is_proxy).lower(),
        "proxy_target": spec.proxy_target,
        "config_id": spec.config_id,
        "control_kind": spec.control_kind,
        "control_of_config_id": spec.control_of_config_id,
        "lr": spec.lr,
        "weight_decay": spec.weight_decay,
        "rho": spec.rho,
        "sam_cadence": spec.sam_cadence,
        "step_budget": spec.step_budget,
        "steps_completed": min(spec.step_budget, len([c for c in curves if c["step"] != 0])),
        "sam_steps": sam_steps,
        "backward_multiplier": backward_calls / max(float(spec.step_budget), 1.0),
        "backward_target_multiplier": spec.backward_target_multiplier,
        "total_backward_calls": backward_calls,
        "wall_target_ratio": spec.wall_target_ratio,
        "early_loss_auc": step_auc,
        "backward_normalized_early_loss_auc": backward_auc,
        "wall_auc_raw": wall_auc,
        "wall_normalized_early_loss_auc": wall_auc,
        "final_loss": final_loss,
        "final_acc": final_acc,
        "mask_keep_frac_mean": finite_mean(mask_keep),
        "sharpness_delta_mean": finite_mean(sharp_delta),
        "sharpness_delta_max": max(sharp_delta) if sharp_delta else float("nan"),
        "sam_grad_norm_mean": finite_mean(grad_norms),
        "wall_time_sec": wall,
        "steps_per_sec": spec.step_budget / max(wall, EPS),
        "backward_calls_per_sec": backward_calls / max(wall, EPS),
        "nonfinite_count": nonfinite_count,
        "state_bytes_persistent": state_bytes,
        "state_bytes_transient_upper": transient_upper,
        "state_bytes_transient_sam_perturb_upper": transient_sam_upper,
        "param_bytes": param_bytes,
        "grad_bytes": grad_bytes,
        "total_train_bytes_upper": param_bytes + grad_bytes + transient_upper,
        "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "source_label": task.source,
    }
    logger.write(
        "eval",
        "eval",
        spec.step_budget,
        "ok" if nonfinite_count == 0 else "warning",
        metrics={
            "final_loss": final_loss,
            "final_acc": final_acc,
            "early_loss_auc": step_auc,
            "backward_calls": backward_calls,
            "wall_time_sec": wall,
            "sharpness_delta_mean": row["sharpness_delta_mean"],
            "nonfinite_count": nonfinite_count,
        },
        config={
            "seed": seed,
            "optimizer": spec.optimizer,
            "method_family": spec.method_family,
            "config_id": spec.config_id,
            "control_kind": spec.control_kind,
            "device": cfg.device,
        },
    )
    return row, curves


def base_specs(cfg: Config) -> list[RunSpec]:
    specs: list[RunSpec] = []
    for wd in cfg.weight_decays:
        for lr in cfg.lrs:
            specs.append(RunSpec("adamw", "adamw", lr, wd, cfg.base_steps))
            specs.append(RunSpec("cautious_adamw", "cautious_adamw", lr, wd, cfg.base_steps))
            for rho in cfg.rhos:
                specs.append(RunSpec("sam_adamw", "sam_adamw_every_step", lr, wd, cfg.base_steps, rho=rho, sam_cadence=1))
                for cadence in cfg.cadences:
                    if cadence <= 1:
                        continue
                    specs.append(
                        RunSpec("sam_adamw", "periodic_sam_adamw", lr, wd, cfg.base_steps, rho=rho, sam_cadence=cadence)
                    )
    return specs


def aggregate(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str, str], list[dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault((str(row["task"]), str(row["method_family"]), str(row["config_id"])), []).append(row)
    out: list[dict[str, object]] = []
    for (task, family, config_id), rs in sorted(grouped.items()):
        first = rs[0]
        out.append(
            {
                "source": SOURCE,
                "task": task,
                "method_family": family,
                "optimizer": first["optimizer"],
                "method_identity": first["method_identity"],
                "config_id": config_id,
                "control_kind": first["control_kind"],
                "control_of_config_id": first["control_of_config_id"],
                "is_proxy": first["is_proxy"],
                "proxy_target": first["proxy_target"],
                "lr": first["lr"],
                "weight_decay": first["weight_decay"],
                "rho": first["rho"],
                "sam_cadence": first["sam_cadence"],
                "n": len(rs),
                "step_budget_mean": finite_mean(float(r["step_budget"]) for r in rs),
                "total_backward_calls_mean": finite_mean(float(r["total_backward_calls"]) for r in rs),
                "backward_multiplier_mean": finite_mean(float(r["backward_multiplier"]) for r in rs),
                "wall_target_ratio_mean": finite_mean(float(r["wall_target_ratio"]) for r in rs),
                "early_loss_auc_mean": finite_mean(float(r["early_loss_auc"]) for r in rs),
                "early_loss_auc_std": finite_std(float(r["early_loss_auc"]) for r in rs),
                "backward_normalized_early_loss_auc_mean": finite_mean(float(r["backward_normalized_early_loss_auc"]) for r in rs),
                "wall_normalized_early_loss_auc_mean": finite_mean(float(r["wall_normalized_early_loss_auc"]) for r in rs),
                "final_loss_mean": finite_mean(float(r["final_loss"]) for r in rs),
                "final_loss_std": finite_std(float(r["final_loss"]) for r in rs),
                "final_acc_mean": finite_mean(float(r["final_acc"]) for r in rs),
                "final_acc_std": finite_std(float(r["final_acc"]) for r in rs),
                "mask_keep_frac_mean": finite_mean(float(r["mask_keep_frac_mean"]) for r in rs),
                "sharpness_delta_mean": finite_mean(float(r["sharpness_delta_mean"]) for r in rs),
                "sharpness_delta_max": max((float(r["sharpness_delta_max"]) for r in rs if math.isfinite(float(r["sharpness_delta_max"]))), default=float("nan")),
                "wall_time_sec_mean": finite_mean(float(r["wall_time_sec"]) for r in rs),
                "wall_time_sec_std": finite_std(float(r["wall_time_sec"]) for r in rs),
                "nonfinite_count": sum(int(r["nonfinite_count"]) for r in rs),
                "state_bytes_persistent": int(first["state_bytes_persistent"]),
                "state_bytes_transient_upper": int(first["state_bytes_transient_upper"]),
                "state_bytes_transient_sam_perturb_upper": int(first["state_bytes_transient_sam_perturb_upper"]),
                "param_bytes": int(first["param_bytes"]),
                "grad_bytes": int(first["grad_bytes"]),
                "total_train_bytes_upper": int(first["total_train_bytes_upper"]),
                "max_rss_mb_mean": finite_mean(float(r["max_rss_mb"]) for r in rs),
            }
        )
    return out


def choose_best(rows: list[dict[str, object]], family: str, control_of: str = "") -> dict[str, object] | None:
    candidates = [
        r for r in rows if str(r["method_family"]) == family and (not control_of or str(r["control_of_config_id"]) == control_of)
    ]
    if not candidates:
        return None
    return min(
        candidates,
        key=lambda r: (
            int(r["nonfinite_count"]),
            float(r["final_loss_mean"]),
            -float(r["final_acc_mean"]),
            float(r["wall_normalized_early_loss_auc_mean"]),
        ),
    )


def sign(value: float, lower_is_better: bool) -> str:
    if not math.isfinite(value) or value == 0:
        return "0"
    if lower_is_better:
        return "-" if value < 0 else "+"
    return "+" if value > 0 else "-"


def paired_rows(seed_rows: list[dict[str, object]], best: dict[str, dict[str, object]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    by_config_seed = {(str(r["config_id"]), int(r["seed"])): r for r in seed_rows}
    comparisons = [
        ("tuned_adamw", best.get("adamw")),
        ("cautious_adamw", best.get("cautious_adamw")),
        ("equal_backward_adamw", best.get("equal_backward_adamw")),
        ("equal_wall_adamw", best.get("equal_wall_adamw")),
    ]
    cand = best.get("periodic_sam_adamw")
    if cand is None:
        return rows
    for ref_name, ref in comparisons:
        if ref is None:
            continue
        loss_signs: list[str] = []
        acc_signs: list[str] = []
        auc_signs: list[str] = []
        for seed in sorted({int(r["seed"]) for r in seed_rows}):
            cr = by_config_seed.get((str(cand["config_id"]), seed))
            rr = by_config_seed.get((str(ref["config_id"]), seed))
            if cr is None or rr is None:
                continue
            loss_delta = float(cr["final_loss"]) - float(rr["final_loss"])
            acc_delta_pp = (float(cr["final_acc"]) - float(rr["final_acc"])) * 100.0
            auc_delta = (float(cr["wall_normalized_early_loss_auc"]) - float(rr["wall_normalized_early_loss_auc"])) / max(
                abs(float(rr["wall_normalized_early_loss_auc"])), EPS
            )
            loss_signs.append(sign(loss_delta, True))
            acc_signs.append(sign(acc_delta_pp, False))
            auc_signs.append(sign(auc_delta, True))
            rows.append(
                {
                    "source": SOURCE,
                    "task": "sklearn_digits",
                    "seed": seed,
                    "optimizer": "periodic_sam_adamw",
                    "ref_optimizer": ref_name,
                    "candidate_config_id": cand["config_id"],
                    "ref_config_id": ref["config_id"],
                    "final_loss_delta": loss_delta,
                    "final_acc_delta_pp": acc_delta_pp,
                    "early_auc_delta_frac": auc_delta,
                }
            )
        rows.append(
            {
                "source": SOURCE,
                "task": "sklearn_digits",
                "seed": "signs",
                "optimizer": "periodic_sam_adamw",
                "ref_optimizer": ref_name,
                "candidate_config_id": cand["config_id"],
                "ref_config_id": ref["config_id"],
                "final_loss_delta": "".join(loss_signs),
                "final_acc_delta_pp": "".join(acc_signs),
                "early_auc_delta_frac": "".join(auc_signs),
            }
        )
    return rows


def normalized_rows(best: dict[str, dict[str, object]], gate: dict[str, object]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    adam = best["adamw"]
    for family in ("adamw", "cautious_adamw", "sam_adamw_every_step", "periodic_sam_adamw", "equal_backward_adamw", "equal_wall_adamw"):
        row = best.get(family)
        if row is None:
            continue
        loss_gap = (float(row["final_loss_mean"]) - float(adam["final_loss_mean"])) / max(abs(float(adam["final_loss_mean"])), EPS)
        acc_gap = float(row["final_acc_mean"]) - float(adam["final_acc_mean"])
        early_gap = (float(row["wall_normalized_early_loss_auc_mean"]) - float(adam["wall_normalized_early_loss_auc_mean"])) / max(
            abs(float(adam["wall_normalized_early_loss_auc_mean"])), EPS
        )
        rows.append(
            {
                "source": SOURCE,
                "task": "sklearn_digits",
                "seed": "",
                "optimizer": row["optimizer"],
                "method_identity": row["method_identity"],
                "config_id": row["config_id"],
                "is_proxy": row["is_proxy"],
                "proxy_target": row["proxy_target"],
                "lr": row["lr"],
                "weight_decay": row["weight_decay"],
                "rho": row["rho"],
                "sam_cadence": row["sam_cadence"],
                "backward_multiplier": row["backward_multiplier_mean"],
                "total_backward_calls": row["total_backward_calls_mean"],
                "wall_ratio": row.get("wall_ratio_vs_tuned_adamw", ""),
                "final_loss": row["final_loss_mean"],
                "final_acc": row["final_acc_mean"],
                "early_loss_auc": row["wall_normalized_early_loss_auc_mean"],
                "ref_optimizer": "adamw",
                "ref_final_loss": adam["final_loss_mean"],
                "ref_final_acc": adam["final_acc_mean"],
                "ref_early_loss_auc": adam["wall_normalized_early_loss_auc_mean"],
                "state_bytes_persistent": row["state_bytes_persistent"],
                "state_bytes_transient_upper": row["state_bytes_transient_upper"],
                "state_saving_vs_ref": 1.0 - float(row["state_bytes_persistent"]) / max(float(adam["state_bytes_persistent"]), EPS),
                "loss_gap_vs_ref": loss_gap,
                "acc_gap_vs_ref_pp": acc_gap,
                "early_auc_gap_vs_ref_frac": early_gap,
                "loss_ok": str(loss_gap <= 0.01),
                "acc_ok": str(acc_gap >= -0.005),
                "early_ok": str(early_gap <= 0.03),
                "state_ok": str(int(row["state_bytes_persistent"]) <= int(adam["state_bytes_persistent"])),
                "not_dominated": str(family == "adamw" or gate.get("decision") == "continue_to_next_cell"),
                "dominated_by": "" if family == "adamw" or gate.get("decision") == "continue_to_next_cell" else gate.get("dominated_by", ""),
                "gate_pass": str(family == "adamw" or (family == "periodic_sam_adamw" and gate.get("decision") == "continue_to_next_cell")),
            }
        )
    return rows


def compute_gate(best: dict[str, dict[str, object]], seed_rows: list[dict[str, object]]) -> tuple[list[dict[str, object]], dict[str, object]]:
    cand = best.get("periodic_sam_adamw")
    if cand is None:
        return [], {"decision": "stop_no_periodic_sam", "reason": "no periodic SAM row"}
    ref_families = ("adamw", "cautious_adamw", "equal_backward_adamw", "equal_wall_adamw")
    by_config_seed = {(str(r["config_id"]), int(r["seed"])): r for r in seed_rows}
    gates: list[dict[str, object]] = []
    pass_counts: dict[str, int] = {}
    for family in ref_families:
        ref = best.get(family)
        if ref is None:
            continue
        wins = 0
        total = 0
        for seed in sorted({int(r["seed"]) for r in seed_rows}):
            cr = by_config_seed.get((str(cand["config_id"]), seed))
            rr = by_config_seed.get((str(ref["config_id"]), seed))
            if cr is None or rr is None:
                continue
            loss_improve = (float(rr["final_loss"]) - float(cr["final_loss"])) / max(abs(float(rr["final_loss"])), EPS)
            acc_improve_pp = (float(cr["final_acc"]) - float(rr["final_acc"])) * 100.0
            cell_pass = loss_improve >= 0.02 or acc_improve_pp >= 0.5
            wins += int(cell_pass)
            total += 1
        pass_counts[family] = wins
        gates.append(
            {
                "source": SOURCE,
                "task": "sklearn_digits",
                "candidate_family": "periodic_sam_adamw",
                "candidate_config_id": cand["config_id"],
                "ref_family": family,
                "ref_config_id": ref["config_id"],
                "seed_cells": total,
                "passing_cells": wins,
                "needs_cells": math.ceil(2 * total / 3) if total else 2,
                "cell_gate_pass": bool(total >= 3 and wins >= math.ceil(2 * total / 3)),
                "candidate_final_loss": cand["final_loss_mean"],
                "ref_final_loss": ref["final_loss_mean"],
                "final_loss_improvement_frac": (float(ref["final_loss_mean"]) - float(cand["final_loss_mean"])) / max(abs(float(ref["final_loss_mean"])), EPS),
                "candidate_final_acc": cand["final_acc_mean"],
                "ref_final_acc": ref["final_acc_mean"],
                "final_acc_improvement_pp": (float(cand["final_acc_mean"]) - float(ref["final_acc_mean"])) * 100.0,
                "candidate_wall_norm_auc": cand["wall_normalized_early_loss_auc_mean"],
                "ref_wall_norm_auc": ref["wall_normalized_early_loss_auc_mean"],
                "wall_norm_auc_regression_frac": (float(cand["wall_normalized_early_loss_auc_mean"]) - float(ref["wall_normalized_early_loss_auc_mean"])) / max(abs(float(ref["wall_normalized_early_loss_auc_mean"])), EPS),
            }
        )
    wall_auc_regression = (float(cand["wall_normalized_early_loss_auc_mean"]) - float(best["adamw"]["wall_normalized_early_loss_auc_mean"])) / max(
        abs(float(best["adamw"]["wall_normalized_early_loss_auc_mean"])), EPS
    )
    equal_compute_catches = any(pass_counts.get(fam, 0) < 2 for fam in ("equal_backward_adamw", "equal_wall_adamw"))
    cautious_catches = pass_counts.get("cautious_adamw", 0) < 2
    tuned_catches = pass_counts.get("adamw", 0) < 2
    wall_regresses = wall_auc_regression > 0.01
    if tuned_catches:
        decision = "stop_tuned_adamw_not_beaten"
        reason = "periodic SAM did not beat tuned AdamW on >=2/3 paired seed cells"
        dominated_by = "tuned_adamw"
    elif equal_compute_catches:
        decision = "stop_equal_compute_controls_explain"
        reason = "equal-backward or equal-wall AdamW catches up under paired seed gate"
        dominated_by = "equal_compute_adamw"
    elif cautious_catches:
        decision = "stop_c_adamw_catches_up"
        reason = "local exact C-AdamW catches up under paired seed gate"
        dominated_by = "cautious_adamw"
    elif wall_regresses:
        decision = "stop_wall_normalized_auc_regression"
        reason = "wall-normalized early-loss AUC regressed by more than 1%"
        dominated_by = "tuned_adamw_wall_auc"
    else:
        decision = "continue_to_next_cell"
        reason = "periodic SAM passed the smoke gate on this CPU digits cell only"
        dominated_by = ""
    summary = {
        "decision": decision,
        "reason": reason,
        "dominated_by": dominated_by,
        "pass_counts": pass_counts,
        "wall_norm_auc_regression_vs_tuned_adamw": wall_auc_regression,
        "rule": "Promote only if final validation loss improves >=2% or accuracy >=0.5 pp on >=2/3 paired seed cells vs tuned AdamW, C-AdamW, equal-backward AdamW, and equal-wall AdamW, with wall-normalized early-loss AUC regression <=1%. A single CPU digits task remains a narrow smoke.",
    }
    return gates, summary


def add_wall_ratios(agg: list[dict[str, object]], best_adam: dict[str, object]) -> None:
    ref_wall = float(best_adam["wall_time_sec_mean"])
    ref_auc = float(best_adam["wall_normalized_early_loss_auc_mean"])
    for row in agg:
        ratio = float(row["wall_time_sec_mean"]) / max(ref_wall, EPS)
        row["wall_ratio_vs_tuned_adamw"] = ratio
        row["wall_normalized_early_loss_auc_gap_vs_tuned_adamw"] = (
            float(row["wall_normalized_early_loss_auc_mean"]) - ref_auc
        ) / max(abs(ref_auc), EPS)


def add_seed_wall_normalization(seed_rows: list[dict[str, object]], best_adam: dict[str, object]) -> None:
    ref_config = str(best_adam["config_id"])
    ref_by_seed = {int(r["seed"]): r for r in seed_rows if str(r["config_id"]) == ref_config}
    for row in seed_rows:
        ref = ref_by_seed.get(int(row["seed"]))
        if ref is None:
            row["wall_ratio_vs_tuned_adamw"] = ""
            row["wall_normalized_early_loss_auc_gap_vs_tuned_adamw"] = ""
            continue
        ratio = float(row["wall_time_sec"]) / max(float(ref["wall_time_sec"]), EPS)
        row["wall_ratio_vs_tuned_adamw"] = ratio
        row["wall_normalized_early_loss_auc"] = float(row["wall_auc_raw"]) * ratio
        row["wall_normalized_early_loss_auc_gap_vs_tuned_adamw"] = (
            float(row["wall_normalized_early_loss_auc"]) - float(ref["wall_auc_raw"])
        ) / max(abs(float(ref["wall_auc_raw"])), EPS)


def write_report(
    path: Path,
    cfg: Config,
    command: str,
    artifacts: dict[str, str],
    best: dict[str, dict[str, object]],
    gates: list[dict[str, object]],
    gate: dict[str, object],
    total_wall: float,
    methodology_summary: dict[str, object] | None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    lines.append("<!-- C65_ENGINEER_SMOKE_RESULTS_START -->")
    lines.append("## Engineer Smoke Results")
    lines.append("")
    lines.append(f"Decision: **{gate['decision']}**. {gate['reason']}")
    lines.append("")
    lines.append("## Method")
    lines.append("")
    lines.append(f"- Run ID: `{cfg.run_id}`")
    lines.append(f"- Command: `{command}`")
    lines.append(f"- Device: `{cfg.device}`; torch threads: `{cfg.torch_threads}`; runtime {total_wall:.2f} sec.")
    lines.append(f"- CPU sklearn digits tiny MLP; seeds `{','.join(map(str, cfg.seeds))}`; base steps {cfg.base_steps}; batch {cfg.batch_size}.")
    lines.append("- SAM steps use two backwards: base gradient, rho-scaled perturbation by global grad norm, neighborhood-loss backward, restore, then AdamW step.")
    lines.append("- Equal-backward AdamW controls run ordinary AdamW for the same backward-call count as each periodic SAM config.")
    lines.append("- Equal-wall AdamW controls approximate the measured SAM wall by extra ordinary AdamW steps from per-seed baseline wall/step; this is labeled approximate in artifacts.")
    lines.append("- Local exact C-AdamW uses the established mask convention `update * gradient > 0`, scaled by `numel / kept`.")
    lines.append("")
    lines.append("## Best Rows")
    lines.append("")
    lines.append("| family | config | loss | acc | wall-norm AUC | bwd mult | wall ratio | rho | k | state | transient upper | sharp delta |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for family in ("adamw", "cautious_adamw", "sam_adamw_every_step", "periodic_sam_adamw", "equal_backward_adamw", "equal_wall_adamw"):
        row = best.get(family)
        if row is None:
            continue
        lines.append(
            "| {family} | `{cfgid}` | {loss:.6f} | {acc:.4f} | {auc:.6f} | {bwd:.3f} | {wall:.3f} | {rho:g} | {k} | {state} | {trans} | {sharp:.6f} |".format(
                family=family,
                cfgid=row["config_id"],
                loss=float(row["final_loss_mean"]),
                acc=float(row["final_acc_mean"]),
                auc=float(row["wall_normalized_early_loss_auc_mean"]),
                bwd=float(row["backward_multiplier_mean"]),
                wall=float(row.get("wall_ratio_vs_tuned_adamw", 1.0)),
                rho=float(row["rho"]),
                k=int(float(row["sam_cadence"])),
                state=row["state_bytes_persistent"],
                trans=row["state_bytes_transient_upper"],
                sharp=float(row["sharpness_delta_mean"]) if math.isfinite(float(row["sharpness_delta_mean"])) else float("nan"),
            )
        )
    lines.append("")
    lines.append("## Gate")
    lines.append("")
    lines.append("| ref | passing seed cells | loss improvement | acc improvement pp | wall-AUC regression | pass |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for row in gates:
        lines.append(
            "| {ref} | {wins}/{total} | {loss:.2%} | {acc:.3f} | {auc:.2%} | {ok} |".format(
                ref=row["ref_family"],
                wins=row["passing_cells"],
                total=row["seed_cells"],
                loss=float(row["final_loss_improvement_frac"]),
                acc=float(row["final_acc_improvement_pp"]),
                auc=float(row["wall_norm_auc_regression_frac"]),
                ok="yes" if row["cell_gate_pass"] else "no",
            )
        )
    lines.append("")
    lines.append("## Artifacts")
    lines.append("")
    for name, value in artifacts.items():
        lines.append(f"- `{name}`: `{value}`")
    if methodology_summary:
        lines.append(f"- C42 methodology CLI decision: `{methodology_summary.get('decision')}` with {methodology_summary.get('caught_flag_count')} caught flags.")
    lines.append("")
    lines.append("## Limitations")
    lines.append("")
    lines.append("- This is one CPU digits smoke cell with three paired seeds; it cannot promote by itself even if the local gate passes.")
    lines.append("- Equal-wall is an approximate local control from measured per-seed AdamW wall/step, not a scheduler-enforced wall-clock stop.")
    lines.append("- Radius and cadence are smoke-scale sweeps; a wider grid could change the best periodic config, which is itself a risk because radius tuning may dominate.")
    lines.append("- No GPU, tiny-image, distributed, or large-model behavior was validated.")
    lines.append("<!-- C65_ENGINEER_SMOKE_RESULTS_END -->")
    update_marked_section(path, "\n".join(lines) + "\n")


def update_marked_section(path: Path, section: str) -> None:
    start = "<!-- C65_ENGINEER_SMOKE_RESULTS_START -->"
    end = "<!-- C65_ENGINEER_SMOKE_RESULTS_END -->"
    if path.exists():
        text = path.read_text(encoding="utf-8")
        if start in text and end in text:
            prefix = text.split(start, 1)[0].rstrip()
            suffix = text.split(end, 1)[1].lstrip()
            new_text = prefix + "\n\n" + section.rstrip() + "\n"
            if suffix:
                new_text += "\n" + suffix
            path.write_text(new_text, encoding="utf-8")
            return
        path.write_text(text.rstrip() + "\n\n" + section, encoding="utf-8")
        return
    path.write_text(section, encoding="utf-8")


def write_status(path: Path, summary: dict[str, object], artifacts: dict[str, str]) -> None:
    gate = summary["gate"]
    best = summary["best"]
    periodic = best.get("periodic_sam_adamw", {})
    adamw = best.get("adamw", {})
    lines = [
        "<!-- C65_ENGINEER_SMOKE_RESULTS_START -->",
        "## Engineer Smoke Results",
        "",
        f"- Updated: `{utc_now()}`",
        f"- Run ID: `{summary['run_id']}`",
        f"- Decision: **{summary['decision']}**",
        f"- Reason: {gate.get('reason')}",
        f"- Probe command: `{summary['commands']['probe']}`",
        f"- Artifacts: `{artifacts['summary']}`",
    ]
    if periodic and adamw:
        lines.extend(
            [
                f"- Best periodic SAM: `{periodic.get('config_id')}` loss `{float(periodic.get('final_loss_mean')):.6f}`, acc `{float(periodic.get('final_acc_mean')):.4f}`.",
                f"- Tuned AdamW: `{adamw.get('config_id')}` loss `{float(adamw.get('final_loss_mean')):.6f}`, acc `{float(adamw.get('final_acc_mean')):.4f}`.",
            ]
        )
    lines.append("<!-- C65_ENGINEER_SMOKE_RESULTS_END -->")
    update_marked_section(path, "\n".join(lines) + "\n")


def run_methodology_cli(artifacts: dict[str, str]) -> dict[str, object] | None:
    import subprocess

    out_dir = Path(artifacts["methodology_gate"])
    cmd = [
        "uv",
        "run",
        "python",
        "/workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py",
        "--normalized-csv",
        artifacts["normalized_methodology"],
        "--seed-csv",
        artifacts["seed_pairs"],
        "--source",
        SOURCE,
        "--out-dir",
        str(out_dir),
    ]
    proc = subprocess.run(cmd, cwd="/workspace", text=True, capture_output=True, check=False)
    (out_dir / "methodology_cli_stdout.txt").write_text(proc.stdout, encoding="utf-8")
    (out_dir / "methodology_cli_stderr.txt").write_text(proc.stderr, encoding="utf-8")
    if proc.returncode != 0:
        return {"decision": "not_run", "returncode": proc.returncode, "stderr": proc.stderr[-1000:]}
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {"decision": "parse_failed", "stdout": proc.stdout[-1000:]}


def run(cfg: Config, command: str) -> dict[str, object]:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    logger = JsonlLogger(cfg.output_dir / "events.jsonl", cfg.run_id)
    logger.write(
        "run_start",
        "setup",
        0,
        "starting",
        config=json_safe(cfg.__dict__),
        message="C65 periodic SAM equal-compute smoke starting",
    )
    started = time.perf_counter()
    all_rows: list[dict[str, object]] = []
    all_curves: list[dict[str, object]] = []
    specs = base_specs(cfg)
    for seed in cfg.seeds:
        set_deterministic(seed, cfg.torch_threads)
        task = load_task(seed, cfg)
        base_model = TinyMLP().to(cfg.device)
        base_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
        first_pass_rows: list[dict[str, object]] = []
        for spec in specs:
            row, curves = run_one(seed, task, spec, base_state, cfg, logger)
            first_pass_rows.append(row)
            all_rows.append(row)
            all_curves.extend(curves)
        baseline_by_lr_wd = {
            (float(r["lr"]), float(r["weight_decay"])): r
            for r in first_pass_rows
            if str(r["method_family"]) == "adamw"
        }
        control_cache: dict[tuple[str, float, float, int], tuple[dict[str, object], list[dict[str, object]]]] = {}
        for candidate in [r for r in first_pass_rows if str(r["method_family"]) == "periodic_sam_adamw"]:
            lr = float(candidate["lr"])
            wd = float(candidate["weight_decay"])
            base = baseline_by_lr_wd[(lr, wd)]
            backward_steps = int(candidate["total_backward_calls"])
            bwd_spec = RunSpec(
                "adamw",
                "equal_backward_adamw",
                lr,
                wd,
                backward_steps,
                control_kind="equal_backward",
                control_of_config_id=str(candidate["config_id"]),
                backward_target_multiplier=float(candidate["backward_multiplier"]),
            )
            base_wall_per_step = float(base["wall_time_sec"]) / max(float(base["step_budget"]), 1.0)
            wall_steps = max(cfg.base_steps, int(round(float(candidate["wall_time_sec"]) / max(base_wall_per_step, EPS))))
            wall_spec = RunSpec(
                "adamw",
                "equal_wall_adamw",
                lr,
                wd,
                wall_steps,
                control_kind="equal_wall_approx",
                control_of_config_id=str(candidate["config_id"]),
                wall_target_ratio=float(candidate["wall_time_sec"]) / max(float(base["wall_time_sec"]), EPS),
            )
            for control_spec in (bwd_spec, wall_spec):
                key = (control_spec.method_family, lr, wd, control_spec.step_budget)
                if key not in control_cache:
                    control_cache[key] = run_one(seed, task, control_spec, base_state, cfg, logger)
                row, curves = control_cache[key]
                copied = dict(row)
                copied["config_id"] = control_spec.config_id
                copied["control_of_config_id"] = control_spec.control_of_config_id
                copied["wall_target_ratio"] = control_spec.wall_target_ratio
                copied["backward_target_multiplier"] = control_spec.backward_target_multiplier
                all_rows.append(copied)
                all_curves.extend(curves)

    agg = aggregate(all_rows)
    pre_best_adam = choose_best(agg, "adamw")
    if pre_best_adam is None:
        raise RuntimeError("no AdamW rows")
    add_seed_wall_normalization(all_rows, pre_best_adam)
    agg = aggregate(all_rows)
    pre_best_adam = choose_best(agg, "adamw")
    if pre_best_adam is None:
        raise RuntimeError("no AdamW rows after wall normalization")
    add_wall_ratios(agg, pre_best_adam)
    best: dict[str, dict[str, object]] = {}
    for family in ("adamw", "cautious_adamw", "sam_adamw_every_step", "periodic_sam_adamw"):
        row = choose_best(agg, family)
        if row is not None:
            best[family] = row
    periodic = best.get("periodic_sam_adamw")
    if periodic is not None:
        for family in ("equal_backward_adamw", "equal_wall_adamw"):
            row = choose_best(agg, family, str(periodic["config_id"]))
            if row is not None:
                best[family] = row
    gates, gate = compute_gate(best, all_rows)
    pairs = paired_rows(all_rows, best)
    norm = normalized_rows(best, gate)
    total_wall = time.perf_counter() - started

    artifacts = {
        "seed_results": str(cfg.output_dir / "seed_results.csv"),
        "eval_curves": str(cfg.output_dir / "eval_curves.csv"),
        "aggregate": str(cfg.output_dir / "aggregate.csv"),
        "gate": str(cfg.output_dir / "gate.csv"),
        "normalized_methodology": str(cfg.output_dir / "normalized_methodology.csv"),
        "seed_pairs": str(cfg.output_dir / "seed_pairs.csv"),
        "summary": str(cfg.output_dir / "summary.json"),
        "events": str(cfg.output_dir / "events.jsonl"),
        "methodology_gate": str(cfg.output_dir / "methodology_gate"),
        "report": str(cfg.report_path),
    }
    write_csv(Path(artifacts["seed_results"]), all_rows)
    write_csv(Path(artifacts["eval_curves"]), all_curves)
    write_csv(Path(artifacts["aggregate"]), agg)
    write_csv(Path(artifacts["gate"]), gates)
    write_csv(Path(artifacts["normalized_methodology"]), norm)
    write_csv(Path(artifacts["seed_pairs"]), pairs)
    methodology_summary = run_methodology_cli(artifacts)
    summary = {
        "run_id": cfg.run_id,
        "decision": gate["decision"],
        "gate": gate,
        "best": best,
        "artifacts": artifacts,
        "methodology_summary": methodology_summary,
        "commands": {
            "probe": command,
            "methodology_cli": "uv run python /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py --normalized-csv "
            + artifacts["normalized_methodology"]
            + " --seed-csv "
            + artifacts["seed_pairs"]
            + " --source C65 --out-dir "
            + artifacts["methodology_gate"],
        },
        "total_wall_sec": total_wall,
        "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
    }
    Path(artifacts["summary"]).write_text(json.dumps(json_safe(summary), indent=2, sort_keys=True), encoding="utf-8")
    write_report(cfg.report_path, cfg, command, artifacts, best, gates, gate, total_wall, methodology_summary)
    write_status(Path("/workspace/research/cycle-periodic-sam-equal-compute/C65_status.md"), summary, artifacts)
    logger.write("run_end", "done", 0, "completed", metrics={"total_wall_sec": total_wall}, artifacts=artifacts)
    return summary


def default_run_id(smoke: bool) -> str:
    suffix = "cpu_digits_smoke" if smoke else "cpu_digits_probe"
    return f"C65_periodic_sam_equal_compute_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{suffix}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--base-steps", type=int, default=32)
    parser.add_argument("--eval-every-steps", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--digits-train-size", type=int, default=1200)
    parser.add_argument("--digits-eval-size", type=int, default=360)
    parser.add_argument("--lrs", default="0.001,0.003,0.01")
    parser.add_argument("--weight-decays", default="0,0.01")
    parser.add_argument("--rhos", default="0.01,0.05,0.1")
    parser.add_argument("--cadences", default="2,4,8")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--report-path", type=Path, default=Path("/workspace/reports/C65_periodic_sam_equal_compute.md"))
    parser.add_argument("--run-id", default="")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if args.smoke:
        args.base_steps = min(args.base_steps, 24)
        args.eval_every_steps = min(args.eval_every_steps, 6)
    run_id = args.run_id or default_run_id(args.smoke)
    output_dir = args.output_dir or Path("/workspace/research/cycle-periodic-sam-equal-compute/artifacts") / run_id
    cfg = Config(
        seeds=parse_csv_ints(args.seeds),
        base_steps=args.base_steps,
        eval_every_steps=args.eval_every_steps,
        batch_size=args.batch_size,
        digits_train_size=args.digits_train_size,
        digits_eval_size=args.digits_eval_size,
        lrs=parse_csv_floats(args.lrs),
        weight_decays=parse_csv_floats(args.weight_decays),
        rhos=parse_csv_floats(args.rhos),
        cadences=parse_csv_ints(args.cadences),
        device=args.device,
        torch_threads=args.torch_threads,
        output_dir=output_dir,
        report_path=args.report_path,
        run_id=run_id,
        smoke=args.smoke,
    )
    command = "uv run python " + " ".join(shlex.quote(part) for part in [str(Path(__file__)), *sys.argv[1:]])
    summary = run(cfg, command)
    print(json.dumps(json_safe(summary), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
