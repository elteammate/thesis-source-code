#!/usr/bin/env python3
"""C13 Adam-vs-AdamW discrepancy audit on sklearn digits.

This runner isolates the C10/C11 disagreement by factorizing the visible
differences between the two probes: model, split, warm-start calibration,
training horizon/evaluation cadence, LR grid, and weight decay.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import random
import resource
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
from torch.nn.utils import parameters_to_vector


SCHEMA = "ml-pytorch-experiment-v1"
EPS = 1.0e-12
ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.999
ADAM_EPS = 1.0e-8
CALIB_STEPS = 16
CALIB_LR = 1.0e-3

OPTIMIZERS = (
    "adam",
    "adamw",
    "adam_vonly",
    "adam_momentum_only",
    "sgd_momentum",
    "normalized_momentum",
    "sign_momentum",
)

FAMILY = {
    "adam": "full_adam",
    "adamw": "full_adam",
    "adam_vonly": "vonly",
    "adam_momentum_only": "adam_momentum_only",
    "sgd_momentum": "sgd_momentum",
    "normalized_momentum": "normalized_momentum",
    "sign_momentum": "sign_momentum",
}

FACTOR_KEYS = ("model_style", "split_style", "warm_start", "horizon_style", "lr_grid", "weight_decay")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class JsonlLogger:
    def __init__(self, path: Path, run_id: str) -> None:
        self.path = path
        self.run_id = run_id
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, event: str, phase: str, step: int, status: str, **payload: object) -> None:
        record = {
            "schema": SCHEMA,
            "run_id": self.run_id,
            "timestamp": utc_now(),
            "event": event,
            "phase": phase,
            "step": int(step),
            "epoch": payload.pop("epoch", None),
            "status": status,
        }
        record.update(payload)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")


class TinyMLP(nn.Module):
    def __init__(self, model_style: str) -> None:
        super().__init__()
        if model_style == "c10":
            widths = (64, 128, 64, 10)
        elif model_style == "c11":
            widths = (64, 96, 96, 10)
        else:
            raise ValueError(f"unknown model_style={model_style}")
        self.net = nn.Sequential(
            nn.Linear(widths[0], widths[1]),
            nn.ReLU(),
            nn.Linear(widths[1], widths[2]),
            nn.ReLU(),
            nn.Linear(widths[2], widths[3]),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.view(x.shape[0], -1))


@dataclass(frozen=True)
class TaskTensors:
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_eval: torch.Tensor
    y_eval: torch.Tensor


@dataclass(frozen=True)
class Horizon:
    steps: int
    early_steps: int
    batch_size: int
    eval_every: int


@dataclass(frozen=True)
class Cell:
    model_style: str
    split_style: str
    warm_start: bool
    horizon_style: str
    lr_grid: str
    weight_decay: float

    @property
    def key(self) -> str:
        warm = "warm" if self.warm_start else "cold"
        wd = f"wd{self.weight_decay:g}".replace(".", "p")
        return f"m{self.model_style}_s{self.split_style}_{warm}_h{self.horizon_style}_lr{self.lr_grid}_{wd}"

    def as_dict(self) -> dict[str, object]:
        return {
            "model_style": self.model_style,
            "split_style": self.split_style,
            "warm_start": self.warm_start,
            "horizon_style": self.horizon_style,
            "lr_grid": self.lr_grid,
            "weight_decay": self.weight_decay,
        }


@dataclass
class OptimState:
    m: list[torch.Tensor]
    v: list[torch.Tensor]
    step: int = 0

    @classmethod
    def zeros(cls, params: Iterable[nn.Parameter]) -> "OptimState":
        ps = [p for p in params if p.requires_grad]
        return cls([torch.zeros_like(p) for p in ps], [torch.zeros_like(p) for p in ps], 0)

    def clone(self) -> "OptimState":
        return OptimState([x.detach().clone() for x in self.m], [x.detach().clone() for x in self.v], self.step)


def parse_csv_ints(text: str) -> tuple[int, ...]:
    return tuple(int(part.strip()) for part in text.split(",") if part.strip())


def parse_csv_floats(text: str) -> tuple[float, ...]:
    return tuple(float(part.strip()) for part in text.split(",") if part.strip())


def set_deterministic(seed: int, torch_threads: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(torch_threads)


def load_digits_tensors(seed: int, split_style: str) -> TaskTensors:
    digits = load_digits()
    x = torch.tensor(digits.images, dtype=torch.float32).div_(16.0)
    y = torch.tensor(digits.target, dtype=torch.long)
    all_idx = np.arange(len(y))
    if split_style == "c10":
        eval_n = min(400, max(1, len(y) // 4))
        train_n = min(1200, len(y) - eval_n)
    elif split_style == "c11":
        eval_n = min(360, max(1, len(y) // 5))
        train_n = min(1400, len(y) - eval_n)
    else:
        raise ValueError(f"unknown split_style={split_style}")
    train_idx, eval_idx = train_test_split(
        all_idx,
        train_size=train_n,
        test_size=eval_n,
        stratify=y.numpy(),
        random_state=seed,
    )
    return TaskTensors(x[train_idx], y[train_idx], x[eval_idx], y[eval_idx])


def horizon(style: str) -> Horizon:
    if style == "c10":
        return Horizon(steps=80, early_steps=20, batch_size=64, eval_every=1)
    if style == "c11":
        return Horizon(steps=120, early_steps=40, batch_size=128, eval_every=10)
    raise ValueError(f"unknown horizon_style={style}")


def make_batches(num_examples: int, steps: int, batch_size: int, seed: int, salt: int) -> list[torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed + salt)
    return [torch.randint(0, num_examples, (batch_size,), generator=gen) for _ in range(steps)]


def finite_mean(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.mean(vals)) if vals else float("nan")


def finite_std(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.std(vals)) if vals else float("nan")


def auc_trapezoid(curve: list[tuple[int, float]], max_step: int) -> float:
    kept = [(s, v) for s, v in curve if s <= max_step and math.isfinite(v)]
    if not kept:
        return float("nan")
    if len(kept) == 1:
        return float(kept[0][1])
    xs = np.asarray([s for s, _ in kept], dtype=np.float64)
    ys = np.asarray([v for _, v in kept], dtype=np.float64)
    duration = max(float(xs[-1] - xs[0]), 1.0)
    return float(np.trapezoid(ys, xs) / duration)


def auc_point_mean(curve: list[tuple[int, float]], max_step: int) -> float:
    vals = [float(v) for s, v in curve if s <= max_step and math.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def evaluate(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
    model.eval()
    with torch.no_grad():
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        acc = (logits.argmax(dim=1) == y).float().mean()
    return float(loss.item()), float(acc.item())


def params_requiring_grad(model: nn.Module) -> list[nn.Parameter]:
    return [p for p in model.parameters() if p.requires_grad]


def state_bytes(model: nn.Module, optimizer: str) -> int:
    numel = sum(p.numel() for p in params_requiring_grad(model))
    slots = 2 if optimizer in ("adam", "adamw") else 1
    return int(numel * slots * 4)


@torch.no_grad()
def adam_family_step(
    model: nn.Module,
    state: OptimState,
    optimizer: str,
    lr: float,
    weight_decay: float,
) -> None:
    state.step += 1
    b1_corr = 1.0 - ADAM_BETA1**state.step
    b2_corr = 1.0 - ADAM_BETA2**state.step
    for i, p in enumerate(params_requiring_grad(model)):
        if p.grad is None:
            continue
        grad = p.grad
        if not torch.isfinite(grad).all():
            raise FloatingPointError("nonfinite gradient")
        if optimizer == "adam" and weight_decay:
            grad = grad.add(p, alpha=weight_decay)
        if optimizer in ("adamw", "adam_vonly", "adam_momentum_only") and weight_decay:
            p.mul_(1.0 - lr * weight_decay)
        if optimizer in ("adam", "adamw"):
            state.m[i].mul_(ADAM_BETA1).add_(grad, alpha=1.0 - ADAM_BETA1)
            state.v[i].mul_(ADAM_BETA2).addcmul_(grad, grad, value=1.0 - ADAM_BETA2)
            m_hat = state.m[i] / b1_corr
            v_hat = state.v[i] / b2_corr
            p.addcdiv_(m_hat, v_hat.sqrt().add(ADAM_EPS), value=-lr)
        elif optimizer == "adam_vonly":
            state.v[i].mul_(ADAM_BETA2).addcmul_(grad, grad, value=1.0 - ADAM_BETA2)
            v_hat = state.v[i] / b2_corr
            p.addcdiv_(grad, v_hat.sqrt().add(ADAM_EPS), value=-lr)
        elif optimizer == "adam_momentum_only":
            state.m[i].mul_(ADAM_BETA1).add_(grad, alpha=1.0 - ADAM_BETA1)
            m_hat = state.m[i] / b1_corr
            p.add_(m_hat, alpha=-lr)
        else:
            raise ValueError(f"not an Adam-family optimizer: {optimizer}")


@torch.no_grad()
def simple_step(model: nn.Module, state: OptimState, optimizer: str, lr: float, weight_decay: float) -> None:
    params = params_requiring_grad(model)
    if optimizer == "sgd_momentum":
        for i, p in enumerate(params):
            if p.grad is None:
                continue
            grad = p.grad.add(p, alpha=weight_decay) if weight_decay else p.grad
            state.m[i].mul_(ADAM_BETA1).add_(grad)
            p.add_(state.m[i], alpha=-lr)
        return
    if optimizer == "normalized_momentum":
        for i, p in enumerate(params):
            if p.grad is None:
                continue
            if weight_decay:
                p.mul_(1.0 - lr * weight_decay)
            state.m[i].mul_(ADAM_BETA1).add_(p.grad)
        direction = parameters_to_vector(state.m)
        denom = torch.linalg.vector_norm(direction).clamp_min(EPS)
        for p, m in zip(params, state.m):
            p.add_(m / denom, alpha=-lr)
        return
    if optimizer == "sign_momentum":
        for i, p in enumerate(params):
            if p.grad is None:
                continue
            if weight_decay:
                p.mul_(1.0 - lr * weight_decay)
            state.m[i].mul_(ADAM_BETA1).add_(p.grad)
            p.add_(torch.sign(state.m[i]), alpha=-lr)
        return
    raise ValueError(f"unknown optimizer={optimizer}")


def optimizer_step(model: nn.Module, state: OptimState, optimizer: str, lr: float, weight_decay: float) -> None:
    if optimizer in ("adam", "adamw", "adam_vonly", "adam_momentum_only"):
        adam_family_step(model, state, optimizer, lr, weight_decay)
    else:
        simple_step(model, state, optimizer, lr, weight_decay)


def lr_specs(grid: str) -> list[tuple[str, float]]:
    if grid == "c10":
        return [
            ("adam", 0.001),
            ("adamw", 0.001),
            ("adam_vonly", 0.001),
            ("adam_momentum_only", 0.05),
            ("sgd_momentum", 0.05),
            ("normalized_momentum", 0.05),
            ("sign_momentum", 0.001),
        ]
    if grid == "c11":
        specs: list[tuple[str, float]] = []
        for opt in ("adam", "adamw", "adam_vonly"):
            specs.extend((opt, lr) for lr in (0.001, 0.003, 0.01))
        for opt in ("adam_momentum_only", "sgd_momentum", "normalized_momentum"):
            specs.extend((opt, lr) for lr in (0.03, 0.1, 0.3))
        specs.extend(("sign_momentum", lr) for lr in (0.0003, 0.001, 0.003))
        return specs
    raise ValueError(f"unknown lr_grid={grid}")


def compute_loss_and_grads(model: nn.Module, xb: torch.Tensor, yb: torch.Tensor) -> float:
    model.train()
    model.zero_grad(set_to_none=True)
    logits = model(xb)
    loss = F.cross_entropy(logits, yb)
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite loss")
    loss.backward()
    return float(loss.item())


def run_calibration(
    seed: int,
    cell: Cell,
    task: TaskTensors,
    device: torch.device,
    torch_threads: int,
) -> tuple[dict[str, torch.Tensor], OptimState, list[tuple[int, float]], float, float]:
    set_deterministic(seed, torch_threads)
    model = TinyMLP(cell.model_style).to(device)
    state = OptimState.zeros(params_requiring_grad(model))
    x_train, y_train = task.x_train.to(device), task.y_train.to(device)
    x_eval, y_eval = task.x_eval.to(device), task.y_eval.to(device)
    batches = make_batches(x_train.shape[0], CALIB_STEPS, horizon(cell.horizon_style).batch_size, seed, 91_001)
    curve = [(0, evaluate(model, x_eval, y_eval)[0])]
    last_loss, last_acc = curve[0][1], float("nan")
    for step, idx in enumerate(batches, start=1):
        compute_loss_and_grads(model, x_train[idx.to(device)], y_train[idx.to(device)])
        adam_family_step(model, state, "adam", CALIB_LR, 0.0)
        last_loss, last_acc = evaluate(model, x_eval, y_eval)
        curve.append((step, last_loss))
    return (
        {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        state.clone(),
        curve,
        last_loss,
        last_acc,
    )


def run_trajectory(
    seed: int,
    cell: Cell,
    optimizer: str,
    lr: float,
    task: TaskTensors,
    base_state_dict: dict[str, torch.Tensor],
    calib_state: OptimState | None,
    device: torch.device,
    torch_threads: int,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    set_deterministic(seed, torch_threads)
    h = horizon(cell.horizon_style)
    model = TinyMLP(cell.model_style).to(device)
    model.load_state_dict({k: v.to(device).clone() for k, v in base_state_dict.items()})
    state = OptimState.zeros(params_requiring_grad(model))
    if calib_state is not None:
        cloned = calib_state.clone()
        state.step = cloned.step if optimizer in ("adam", "adamw", "adam_vonly", "adam_momentum_only") else 0
        if optimizer in ("adam", "adamw"):
            state.m = [x.to(device).clone() for x in cloned.m]
            state.v = [x.to(device).clone() for x in cloned.v]
        elif optimizer == "adam_vonly":
            state.v = [x.to(device).clone() for x in cloned.v]
        elif optimizer in ("adam_momentum_only", "sgd_momentum", "normalized_momentum", "sign_momentum"):
            state.m = [x.to(device).clone() for x in cloned.m]

    x_train, y_train = task.x_train.to(device), task.y_train.to(device)
    x_eval, y_eval = task.x_eval.to(device), task.y_eval.to(device)
    batches = make_batches(x_train.shape[0], h.steps, h.batch_size, seed, 92_001 + len(cell.key))
    initial_loss, initial_acc = evaluate(model, x_eval, y_eval)
    curve = [(0, initial_loss)]
    step_rows: list[dict[str, object]] = []
    last_eval_loss = initial_loss
    last_eval_acc = initial_acc
    nonfinite = False
    started = time.perf_counter()
    for step, idx in enumerate(batches, start=1):
        try:
            train_loss = compute_loss_and_grads(model, x_train[idx.to(device)], y_train[idx.to(device)])
            optimizer_step(model, state, optimizer, lr, cell.weight_decay)
        except FloatingPointError:
            train_loss = float("nan")
            nonfinite = True
            break
        if step % h.eval_every == 0 or step == h.steps:
            last_eval_loss, last_eval_acc = evaluate(model, x_eval, y_eval)
            curve.append((step, last_eval_loss))
            if not math.isfinite(last_eval_loss):
                nonfinite = True
        step_rows.append(
            {
                **cell.as_dict(),
                "cell": cell.key,
                "seed": seed,
                "optimizer": optimizer,
                "family": FAMILY[optimizer],
                "lr": lr,
                "step": step,
                "train_loss": train_loss,
                "eval_loss": last_eval_loss,
                "eval_acc": last_eval_acc,
            }
        )
        if nonfinite:
            break
    final_loss, final_acc = evaluate(model, x_eval, y_eval)
    elapsed = time.perf_counter() - started
    summary = {
        **cell.as_dict(),
        "cell": cell.key,
        "seed": seed,
        "optimizer": optimizer,
        "family": FAMILY[optimizer],
        "lr": lr,
        "initial_loss": initial_loss,
        "initial_acc": initial_acc,
        "early_auc_c10_mean": auc_point_mean(curve, h.early_steps),
        "early_auc_c11_trap": auc_trapezoid(curve, h.early_steps),
        "full_auc_trap": auc_trapezoid(curve, h.steps),
        "final_loss": final_loss,
        "final_acc": final_acc,
        "steps_completed": len(step_rows),
        "state_bytes_fp32": state_bytes(model, optimizer),
        "wall_time_sec": elapsed,
        "nonfinite": nonfinite or not math.isfinite(final_loss),
    }
    return summary, step_rows


def aggregate(rows: list[dict[str, object]]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    grouped: dict[tuple[object, ...], list[dict[str, object]]] = {}
    keys = FACTOR_KEYS + ("optimizer", "family", "lr")
    for row in rows:
        grouped.setdefault(tuple(row[k] for k in keys), []).append(row)
    config_rows: list[dict[str, object]] = []
    for group_key, group_rows in sorted(grouped.items(), key=lambda item: tuple(map(str, item[0]))):
        out = {k: v for k, v in zip(keys, group_key)}
        out["cell"] = str(group_rows[0]["cell"])
        out["n"] = len(group_rows)
        for metric in ("early_auc_c10_mean", "early_auc_c11_trap", "final_loss", "final_acc", "state_bytes_fp32", "wall_time_sec"):
            out[f"{metric}_mean"] = finite_mean(float(r[metric]) for r in group_rows)
            out[f"{metric}_std"] = finite_std(float(r[metric]) for r in group_rows)
        out["nonfinite_count"] = sum(bool(r["nonfinite"]) for r in group_rows)
        config_rows.append(out)

    best_rows: list[dict[str, object]] = []
    cell_groups: dict[tuple[object, ...], list[dict[str, object]]] = {}
    for row in config_rows:
        cell_groups.setdefault(tuple(row[k] for k in FACTOR_KEYS), []).append(row)
    for cell_key, cell_rows in sorted(cell_groups.items(), key=lambda item: tuple(map(str, item[0]))):
        common = {k: v for k, v in zip(FACTOR_KEYS, cell_key)}
        common["cell"] = str(cell_rows[0]["cell"])
        for metric, direction in (
            ("early_auc_c10_mean", "min"),
            ("early_auc_c11_trap", "min"),
            ("final_loss", "min"),
            ("final_acc", "max"),
        ):
            candidates = [r for r in cell_rows if int(r["nonfinite_count"]) == 0]
            if not candidates:
                candidates = cell_rows
            key_name = f"{metric}_mean"
            best = min(candidates, key=lambda r: float(r[key_name])) if direction == "min" else max(candidates, key=lambda r: float(r[key_name]))
            best_rows.append(
                {
                    **common,
                    "ranking_metric": metric,
                    "winner_optimizer": best["optimizer"],
                    "winner_family": best["family"],
                    "winner_lr": best["lr"],
                    "winner_metric_mean": best[key_name],
                    "winner_final_loss_mean": best["final_loss_mean"],
                    "winner_final_acc_mean": best["final_acc_mean"],
                    "winner_state_bytes_fp32_mean": best["state_bytes_fp32_mean"],
                }
            )
    return config_rows, best_rows


def winner_for(best_rows: list[dict[str, object]], cell: Cell, metric: str) -> dict[str, object] | None:
    for row in best_rows:
        if str(row["cell"]) == cell.key and str(row["ranking_metric"]) == metric:
            return row
    return None


def paired_attribution(best_rows: list[dict[str, object]], metric: str) -> list[dict[str, object]]:
    rows = [r for r in best_rows if r["ranking_metric"] == metric]
    by_key = {tuple(r[k] for k in FACTOR_KEYS): r for r in rows}
    out: list[dict[str, object]] = []
    for factor in FACTOR_KEYS:
        flips = 0
        comparable = 0
        full_to_simple = 0
        simple_to_full = 0
        same = 0
        for key, row in by_key.items():
            values = dict(zip(FACTOR_KEYS, key))
            low_high = factor_values_for(factor)
            if values[factor] != low_high[0]:
                continue
            other_values = values | {factor: low_high[1]}
            other_key = tuple(other_values[k] for k in FACTOR_KEYS)
            other = by_key.get(other_key)
            if other is None:
                continue
            comparable += 1
            a = str(row["winner_family"])
            b = str(other["winner_family"])
            if a == b:
                same += 1
            else:
                flips += 1
                if a == "full_adam" and b != "full_adam":
                    full_to_simple += 1
                if a != "full_adam" and b == "full_adam":
                    simple_to_full += 1
        out.append(
            {
                "ranking_metric": metric,
                "factor": factor,
                "matched_pairs": comparable,
                "winner_family_flips": flips,
                "same_winner_family": same,
                "simple_to_full_adam": simple_to_full,
                "full_adam_to_simple": full_to_simple,
                "flip_rate": flips / comparable if comparable else float("nan"),
            }
        )
    return out


def factor_values_for(factor: str) -> tuple[object, object]:
    if factor in ("model_style", "split_style", "horizon_style", "lr_grid"):
        return ("c10", "c11")
    if factor == "warm_start":
        return (True, False)
    if factor == "weight_decay":
        return (0.0, 0.01)
    raise ValueError(factor)


def markdown_table(rows: list[dict[str, object]], columns: list[tuple[str, str]], limit: int | None = None) -> str:
    shown = rows if limit is None else rows[:limit]
    lines = [
        "| " + " | ".join(label for label, _ in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in shown:
        cells = []
        for _, key in columns:
            value = row.get(key, "")
            if isinstance(value, float):
                if math.isfinite(value):
                    cells.append(f"{value:.4f}")
                else:
                    cells.append("nan")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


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


def write_report(
    report_path: Path,
    run_id: str,
    cfg: argparse.Namespace,
    paths: dict[str, Path],
    summaries: list[dict[str, object]],
    config_rows: list[dict[str, object]],
    best_rows: list[dict[str, object]],
    attribution_rows: list[dict[str, object]],
    elapsed_sec: float,
) -> None:
    c10_cell = Cell("c10", "c10", True, "c10", "c10", 0.0)
    c11_cell = Cell("c11", "c11", False, "c11", "c11", 0.0)
    anchor_rows = []
    for cell_name, cell in (("C10-like", c10_cell), ("C11-like", c11_cell)):
        for metric in ("early_auc_c10_mean", "early_auc_c11_trap", "final_loss", "final_acc"):
            row = winner_for(best_rows, cell, metric)
            if row:
                anchor_rows.append({"anchor": cell_name, **row})

    config_by_cell: dict[str, list[dict[str, object]]] = {}
    for row in config_rows:
        config_by_cell.setdefault(str(row["cell"]), []).append(row)

    def top_configs(cell: Cell, metric: str, n: int = 8) -> list[dict[str, object]]:
        rows = [r for r in config_by_cell.get(cell.key, []) if int(r["nonfinite_count"]) == 0]
        key = f"{metric}_mean"
        reverse = metric == "final_acc"
        return sorted(rows, key=lambda r: float(r[key]), reverse=reverse)[:n]

    early_attr = [r for r in attribution_rows if r["ranking_metric"] == "early_auc_c11_trap"]
    final_attr = [r for r in attribution_rows if r["ranking_metric"] == "final_loss"]
    best_factor = max(early_attr, key=lambda r: (int(r["simple_to_full_adam"]), int(r["winner_family_flips"]))) if early_attr else None
    c10_early = winner_for(best_rows, c10_cell, "early_auc_c11_trap")
    c11_early = winner_for(best_rows, c11_cell, "early_auc_c11_trap")
    c10_final = winner_for(best_rows, c10_cell, "final_loss")
    c11_final = winner_for(best_rows, c11_cell, "final_loss")
    if c10_early and c11_early and c10_early["winner_family"] != c11_early["winner_family"] and best_factor:
        gate = (
            f"smallest observed single-factor candidates are ranked by matched-pair flips; "
            f"`{best_factor['factor']}` had {best_factor['simple_to_full_adam']} simple->full-Adam early-AUC flips "
            f"over {best_factor['matched_pairs']} matched pairs."
        )
    elif c10_early and c11_early and c10_early["winner_family"] == c11_early["winner_family"]:
        gate = "no C10-vs-C11 early-AUC ranking conflict reproduced in this controlled replay; mark the C10 observation non-transportable for early-AUC."
    else:
        gate = "insufficient anchor coverage to assign a stable factor."

    lines = [
        "# C13 Adam-vs-AdamW Discrepancy Audit",
        "",
        "## Summary",
        f"Run ID: `{run_id}`. Controlled sklearn-digits factorial replay over `{len(summaries)}` trajectories, seeds `{cfg.seeds}`, CPU, elapsed `{elapsed_sec:.2f}` sec.",
        f"Gate: {gate}",
        "",
        "## Changed Paths",
        "",
        f"- `{Path(__file__).resolve()}`",
        f"- `{report_path}`",
        f"- `{paths['artifact_dir']}`",
        "",
        "## Commands Run",
        "",
        "```bash",
        f"uv run --with torch --with scikit-learn --with numpy python -m py_compile {Path(__file__).resolve()}",
        (
            f"uv run --with torch --with scikit-learn --with numpy python {Path(__file__).resolve()} "
            f"--run-id {run_id} {'--smoke ' if cfg.smoke else ''}--seeds {cfg.seeds} "
            f"--output-dir {cfg.output_dir} --report-path {report_path}"
        ),
        "```",
        "",
        "## Factor Definitions",
        "",
        "- Task: sklearn digits only.",
        "- C10 model/split/horizon: `TinyMLP(64,128,64,10)`, stratified 1200/400 split, 80 post-start steps, batch 64, eval every step, early window 20 steps.",
        "- C11 model/split/horizon: `TinyMLP(64,96,96,10)`, stratified 1400/359 split, 120 steps, batch 128, eval every 10 steps, early window 40 steps.",
        "- Warm-start: 16 Adam calibration steps at lr 0.001; Adam-family variants inherit matching `m`/`v` state, and momentum controls inherit the calibration first-moment buffer.",
        "- LR grid C10: Adam-family lr 0.001, momentum lr/norm 0.05, sign lr 0.001. LR grid C11: Adam-family 0.001/0.003/0.01, momentum/norm 0.03/0.1/0.3, sign 0.0003/0.001/0.003.",
        "- Weight decay: 0 or 0.01. `adam` uses coupled L2; `adamw`, `vonly`, `momentum_only`, normalized, and sign controls use decoupled decay.",
        "- Metrics: `early_auc_c10_mean` is the mean of available eval losses through the early window; `early_auc_c11_trap` is trapezoid-normalized eval-loss AUC through the same horizon style's early window.",
        "",
        "## Anchor Winners",
        "",
        markdown_table(
            anchor_rows,
            [
                ("anchor", "anchor"),
                ("metric", "ranking_metric"),
                ("winner", "winner_optimizer"),
                ("family", "winner_family"),
                ("lr", "winner_lr"),
                ("metric_mean", "winner_metric_mean"),
                ("final_loss", "winner_final_loss_mean"),
                ("final_acc", "winner_final_acc_mean"),
                ("state_bytes", "winner_state_bytes_fp32_mean"),
            ],
        ),
        "",
        "## C10-Like Top Configs By C11 Early AUC",
        "",
        markdown_table(
            top_configs(c10_cell, "early_auc_c11_trap"),
            [
                ("optimizer", "optimizer"),
                ("family", "family"),
                ("lr", "lr"),
                ("early_auc", "early_auc_c11_trap_mean"),
                ("final_loss", "final_loss_mean"),
                ("final_acc", "final_acc_mean"),
                ("state_bytes", "state_bytes_fp32_mean"),
            ],
        ),
        "",
        "## C11-Like Top Configs By C11 Early AUC",
        "",
        markdown_table(
            top_configs(c11_cell, "early_auc_c11_trap"),
            [
                ("optimizer", "optimizer"),
                ("family", "family"),
                ("lr", "lr"),
                ("early_auc", "early_auc_c11_trap_mean"),
                ("final_loss", "final_loss_mean"),
                ("final_acc", "final_acc_mean"),
                ("state_bytes", "state_bytes_fp32_mean"),
            ],
        ),
        "",
        "## Paired Factor Attribution",
        "",
        "Matched pairs differ in exactly one factor; values are C10-side to C11-side for each factor.",
        "",
        markdown_table(
            early_attr,
            [
                ("metric", "ranking_metric"),
                ("factor", "factor"),
                ("pairs", "matched_pairs"),
                ("flips", "winner_family_flips"),
                ("simple_to_adam", "simple_to_full_adam"),
                ("adam_to_simple", "full_adam_to_simple"),
                ("flip_rate", "flip_rate"),
            ],
        ),
        "",
        "Final-loss attribution:",
        "",
        markdown_table(
            final_attr,
            [
                ("metric", "ranking_metric"),
                ("factor", "factor"),
                ("pairs", "matched_pairs"),
                ("flips", "winner_family_flips"),
                ("simple_to_adam", "simple_to_full_adam"),
                ("adam_to_simple", "full_adam_to_simple"),
                ("flip_rate", "flip_rate"),
            ],
        ),
        "",
        "## Adam vs AdamW Check",
        "",
    ]
    adam_pairs = []
    for row in config_rows:
        if row["optimizer"] != "adam" or float(row["weight_decay"]) != 0.0:
            continue
        match = next(
            (
                r
                for r in config_rows
                if r["optimizer"] == "adamw"
                and float(r["weight_decay"]) == 0.0
                and all(r[k] == row[k] for k in ("model_style", "split_style", "warm_start", "horizon_style", "lr_grid", "lr"))
            ),
            None,
        )
        if match is not None:
            adam_pairs.append(
                {
                    "cell": row["cell"],
                    "lr": row["lr"],
                    "early_auc_delta_adamw_minus_adam": float(match["early_auc_c11_trap_mean"]) - float(row["early_auc_c11_trap_mean"]),
                    "final_loss_delta_adamw_minus_adam": float(match["final_loss_mean"]) - float(row["final_loss_mean"]),
                }
            )
    lines.append(
        markdown_table(
            sorted(adam_pairs, key=lambda r: abs(float(r["early_auc_delta_adamw_minus_adam"])), reverse=True)[:8],
            [
                ("cell", "cell"),
                ("lr", "lr"),
                ("early_delta", "early_auc_delta_adamw_minus_adam"),
                ("loss_delta", "final_loss_delta_adamw_minus_adam"),
            ],
        )
    )
    lines.extend(
        [
            "",
            "## Artifacts",
            "",
            f"- Results JSON: `{paths['results_json']}`",
            f"- Per-config CSV: `{paths['config_csv']}`",
            f"- Best-by-cell CSV: `{paths['best_csv']}`",
            f"- Attribution CSV: `{paths['attribution_csv']}`",
            f"- Step CSV: `{paths['steps_csv']}`",
            f"- JSONL log: `{paths['jsonl_log']}`",
            "",
            "## Limitations",
            "",
            "- This is a CPU sklearn-digits replay, not C12's cross-task benchmark.",
            "- Weight decay 0.01 is a small audit setting, not tuned for each optimizer.",
            "- Single-factor attribution counts matched winner-family flips; interactions can still matter when two factors change together.",
            "- Seeds are enough for a discrepancy audit but not for a final optimizer ranking claim.",
            "",
            "## Recommended Next Step",
            "",
        ]
    )
    if c10_early and c11_early and c10_early["winner_family"] != c11_early["winner_family"]:
        lines.append("Promote only the smallest flip candidate above to a tighter paired replay with more seeds and the same LR budget per family.")
    else:
        lines.append("Stop: treat the C10 simple-optimizer preference as non-transportable under this replay unless a manager supplies a narrower C10 metric to reproduce.")
    lines.append("")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def build_cells(weight_decays: tuple[float, ...], smoke: bool) -> list[Cell]:
    if smoke:
        return [
            Cell("c10", "c10", True, "c10", "c10", 0.0),
            Cell("c11", "c11", False, "c11", "c11", 0.0),
        ]
    cells = []
    for model_style, split_style, warm_start, horizon_style, lr_grid, weight_decay in itertools.product(
        ("c10", "c11"),
        ("c10", "c11"),
        (True, False),
        ("c10", "c11"),
        ("c10", "c11"),
        weight_decays,
    ):
        cells.append(Cell(model_style, split_style, warm_start, horizon_style, lr_grid, weight_decay))
    return cells


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=f"C13_adamw_discrepancy_audit_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--weight-decays", default="0,0.01")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=Path("/workspace/research/cycle-adamw-discrepancy-audit/artifacts"))
    parser.add_argument("--report-path", type=Path, default=Path("/workspace/reports/C13_adamw_discrepancy_audit.md"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--max-trajectories", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seeds = parse_csv_ints(args.seeds)
    weight_decays = parse_csv_floats(args.weight_decays)
    device = torch.device(args.device)
    artifact_dir = args.output_dir / args.run_id
    artifact_dir.mkdir(parents=True, exist_ok=False)
    paths = {
        "artifact_dir": artifact_dir,
        "results_json": artifact_dir / f"{args.run_id}_results.json",
        "summary_csv": artifact_dir / f"{args.run_id}_seed_summary.csv",
        "steps_csv": artifact_dir / f"{args.run_id}_steps.csv",
        "config_csv": artifact_dir / f"{args.run_id}_config_means.csv",
        "best_csv": artifact_dir / f"{args.run_id}_best_by_cell.csv",
        "attribution_csv": artifact_dir / f"{args.run_id}_attribution.csv",
        "jsonl_log": artifact_dir / f"{args.run_id}.jsonl",
    }
    logger = JsonlLogger(paths["jsonl_log"], args.run_id)
    cells = build_cells(weight_decays, args.smoke)
    summaries: list[dict[str, object]] = []
    step_rows: list[dict[str, object]] = []
    started = time.perf_counter()
    logger.write(
        "run_start",
        "setup",
        0,
        "starting",
        config={
            "seeds": seeds,
            "cells": len(cells),
            "weight_decays": weight_decays,
            "smoke": args.smoke,
            "device": args.device,
            "torch_threads": args.torch_threads,
        },
    )
    completed = 0
    for cell in cells:
        for seed in seeds:
            task = load_digits_tensors(seed, cell.split_style)
            set_deterministic(seed, args.torch_threads)
            cold_model = TinyMLP(cell.model_style)
            cold_state = {k: v.detach().cpu().clone() for k, v in cold_model.state_dict().items()}
            if cell.warm_start:
                base_state, calib_state, calib_curve, calib_loss, calib_acc = run_calibration(
                    seed, cell, task, device, args.torch_threads
                )
            else:
                base_state = cold_state
                calib_state = None
                calib_curve = []
                calib_loss = float("nan")
                calib_acc = float("nan")
            for optimizer, lr in lr_specs(cell.lr_grid):
                summary, rows = run_trajectory(
                    seed, cell, optimizer, lr, task, base_state, calib_state, device, args.torch_threads
                )
                summary["calibration_auc_mean"] = auc_point_mean(calib_curve, CALIB_STEPS) if calib_curve else float("nan")
                summary["calibration_final_loss"] = calib_loss
                summary["calibration_final_acc"] = calib_acc
                summaries.append(summary)
                step_rows.extend(rows)
                completed += 1
                if completed % 100 == 0:
                    logger.write(
                        "heartbeat",
                        "train",
                        int(summary["steps_completed"]),
                        "running",
                        metrics={"completed_trajectories": completed, "elapsed_sec": time.perf_counter() - started},
                    )
                if args.max_trajectories and completed >= args.max_trajectories:
                    break
            if args.max_trajectories and completed >= args.max_trajectories:
                break
        if args.max_trajectories and completed >= args.max_trajectories:
            break
    config_rows, best_rows = aggregate(summaries)
    attribution_rows: list[dict[str, object]] = []
    for metric in ("early_auc_c10_mean", "early_auc_c11_trap", "final_loss", "final_acc"):
        attribution_rows.extend(paired_attribution(best_rows, metric))

    write_csv(paths["summary_csv"], summaries)
    write_csv(paths["steps_csv"], step_rows)
    write_csv(paths["config_csv"], config_rows)
    write_csv(paths["best_csv"], best_rows)
    write_csv(paths["attribution_csv"], attribution_rows)
    elapsed_sec = time.perf_counter() - started
    result = {
        "schema": SCHEMA,
        "run_id": args.run_id,
        "config": {
            "seeds": seeds,
            "weight_decays": weight_decays,
            "cells": len(cells),
            "device": args.device,
            "torch_threads": args.torch_threads,
            "smoke": args.smoke,
        },
        "elapsed_sec": elapsed_sec,
        "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "summaries": summaries,
        "config_means": config_rows,
        "best_by_cell": best_rows,
        "attribution": attribution_rows,
        "paths": {k: str(v) for k, v in paths.items()},
    }
    paths["results_json"].write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(
        args.report_path,
        args.run_id,
        args,
        paths,
        summaries,
        config_rows,
        best_rows,
        attribution_rows,
        elapsed_sec,
    )
    logger.write(
        "run_end",
        "done",
        0,
        "completed",
        metrics={
            "elapsed_sec": elapsed_sec,
            "trajectories": len(summaries),
            "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        },
        artifacts={k: str(v) for k, v in paths.items()} | {"report": str(args.report_path)},
    )
    print(json.dumps({"run_id": args.run_id, "trajectories": len(summaries), "elapsed_sec": elapsed_sec, "paths": {k: str(v) for k, v in paths.items()}}, indent=2))


if __name__ == "__main__":
    main()
