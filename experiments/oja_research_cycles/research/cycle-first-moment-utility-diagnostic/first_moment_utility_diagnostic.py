#!/usr/bin/env python3
"""C15 first-moment utility diagnostic.

Cheap probe: measure early gradient statistics for each task/seed cell, then
compare AdamW against a no-first-moment AdamW variant under a shared LR grid.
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
from torch.nn.utils import parameters_to_vector


SCHEMA = "ml-pytorch-experiment-v1"
EPS = 1.0e-12
ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.999
ADAM_EPS = 1.0e-8
WEIGHT_DECAY = 0.01
TASKS = ("sklearn_digits", "mnist", "fashion_mnist")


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
            f.write(json.dumps(json_safe(record), sort_keys=True, allow_nan=False) + "\n")


def json_safe(value: object) -> object:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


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
class Config:
    seeds: tuple[int, ...]
    tasks: tuple[str, ...]
    lrs: tuple[float, ...]
    steps: int
    stat_steps: int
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


class ProbeOptimizer:
    def __init__(self, params: Iterable[nn.Parameter], optimizer: str, lr: float) -> None:
        self.params = [p for p in params if p.requires_grad]
        self.optimizer = optimizer
        self.lr = lr
        self.step_idx = 0
        self.m = [torch.zeros_like(p) for p in self.params] if optimizer == "adamw" else []
        self.v = [torch.zeros_like(p) for p in self.params]

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.params:
            p.grad = None if set_to_none else torch.zeros_like(p)

    def state_elements(self) -> int:
        return int(sum(t.numel() for t in self.m) + sum(t.numel() for t in self.v))

    @torch.no_grad()
    def step(self) -> None:
        self.step_idx += 1
        m_i = 0
        v_i = 0
        for p in self.params:
            if p.grad is None:
                if WEIGHT_DECAY:
                    p.mul_(1.0 - self.lr * WEIGHT_DECAY)
                continue
            grad = p.grad
            if WEIGHT_DECAY:
                p.mul_(1.0 - self.lr * WEIGHT_DECAY)

            v = self.v[v_i]
            v.mul_(ADAM_BETA2).addcmul_(grad, grad, value=1.0 - ADAM_BETA2)
            v_hat = v / max(1.0 - ADAM_BETA2**self.step_idx, EPS)
            denom = v_hat.sqrt().add_(ADAM_EPS)

            if self.optimizer == "adamw":
                m = self.m[m_i]
                m.mul_(ADAM_BETA1).add_(grad, alpha=1.0 - ADAM_BETA1)
                m_hat = m / max(1.0 - ADAM_BETA1**self.step_idx, EPS)
                p.addcdiv_(m_hat, denom, value=-self.lr)
                m_i += 1
            elif self.optimizer == "vonly_adamw":
                p.addcdiv_(grad, denom, value=-self.lr)
            else:
                raise ValueError(f"unknown optimizer: {self.optimizer}")
            v_i += 1


def parse_csv_ints(text: str) -> tuple[int, ...]:
    vals = tuple(int(part.strip()) for part in text.split(",") if part.strip())
    if not vals:
        raise ValueError("at least one seed is required")
    return vals


def parse_csv_floats(text: str) -> tuple[float, ...]:
    vals = tuple(float(part.strip()) for part in text.split(",") if part.strip())
    if not vals:
        raise ValueError("at least one LR is required")
    return vals


def parse_csv_strings(text: str) -> tuple[str, ...]:
    vals = tuple(part.strip() for part in text.split(",") if part.strip())
    unknown = sorted(set(vals) - set(TASKS))
    if unknown:
        raise ValueError(f"unknown tasks: {unknown}")
    return vals


def set_deterministic(seed: int, torch_threads: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(torch_threads)


def finite_mean(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.mean(vals)) if vals else float("nan")


def finite_std(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.std(vals)) if vals else float("nan")


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    aa = a.detach().reshape(-1)
    bb = b.detach().reshape(-1)
    denom = torch.linalg.vector_norm(aa) * torch.linalg.vector_norm(bb)
    if float(denom.item()) <= EPS:
        return float("nan")
    return float(torch.dot(aa, bb).div(denom).item())


def rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    sorted_vals = values[order]
    i = 0
    while i < len(values):
        j = i + 1
        while j < len(values) and sorted_vals[j] == sorted_vals[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    return ranks


def spearman(xs: Iterable[float], ys: Iterable[float]) -> float:
    x = np.asarray(list(xs), dtype=np.float64)
    y = np.asarray(list(ys), dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if len(x) < 3 or np.std(x) <= EPS or np.std(y) <= EPS:
        return float("nan")
    xr = rankdata(x)
    yr = rankdata(y)
    return float(np.corrcoef(xr, yr)[0, 1])


def roc_auc(scores: Iterable[float], labels: Iterable[int]) -> float:
    s = np.asarray(list(scores), dtype=np.float64)
    y = np.asarray(list(labels), dtype=np.int64)
    mask = np.isfinite(s)
    s = s[mask]
    y = y[mask]
    pos = int(y.sum())
    neg = int(len(y) - pos)
    if pos == 0 or neg == 0:
        return float("nan")
    ranks = rankdata(s)
    pos_rank_sum = float(ranks[y == 1].sum())
    return float((pos_rank_sum - pos * (pos + 1) / 2.0) / (pos * neg))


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


def make_batches(num_examples: int, steps: int, batch_size: int, seed: int, salt: int) -> list[torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed + salt)
    return [torch.randint(0, num_examples, (batch_size,), generator=gen) for _ in range(steps)]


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
        name="sklearn_digits",
        in_dim=64,
        hidden=96,
        x_train=x[train_idx],
        y_train=y[train_idx],
        x_eval=x[eval_idx],
        y_eval=y[eval_idx],
        source="sklearn.datasets.load_digits",
    )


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
    return TaskData(
        name=name,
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
    return float(total_loss / max(total, 1)), float(correct / max(total, 1))


def grad_vector(model: nn.Module) -> torch.Tensor:
    grads = [torch.zeros_like(p) if p.grad is None else p.grad.detach() for p in model.parameters()]
    return parameters_to_vector(grads).detach().clone()


def param_vector(model: nn.Module) -> torch.Tensor:
    return parameters_to_vector([p.detach() for p in model.parameters()]).detach().clone()


def param_elements(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def matrix_grad_spectrum_stats(model: nn.Module) -> tuple[float, float, float]:
    top_energies: list[float] = []
    stable_ranks: list[float] = []
    effective_ranks: list[float] = []
    for p in model.parameters():
        if p.grad is None or p.grad.ndim < 2:
            continue
        g = p.grad.detach().float()
        try:
            s = torch.linalg.svdvals(g)
        except RuntimeError:
            continue
        energy = s.square()
        total = float(energy.sum().item())
        if total <= EPS or not math.isfinite(total):
            continue
        p_energy = energy / total
        top = float(p_energy.max().item())
        entropy = float((-(p_energy * p_energy.clamp_min(EPS).log()).sum()).item())
        top_energies.append(top)
        stable_ranks.append(1.0 / max(top, EPS))
        effective_ranks.append(float(math.exp(entropy)))
    return finite_mean(top_energies), finite_mean(stable_ranks), finite_mean(effective_ranks)


def collect_gradient_stats(
    seed: int,
    task: TaskData,
    base_state: dict[str, torch.Tensor],
    batches: list[torch.Tensor],
    cfg: Config,
) -> dict[str, object]:
    set_deterministic(seed, cfg.torch_threads)
    device = torch.device(cfg.device)
    model = TinyMLP(task.in_dim, task.hidden).to(device)
    model.load_state_dict({k: v.clone().to(device) for k, v in base_state.items()})
    x_train = task.x_train.to(device)
    y_train = task.y_train.to(device)

    grads: list[torch.Tensor] = []
    losses: list[float] = []
    matrix_top: list[float] = []
    matrix_stable: list[float] = []
    matrix_effective: list[float] = []
    started = time.perf_counter()

    for step, idx_cpu in enumerate(batches[: cfg.stat_steps], start=1):
        idx = idx_cpu.to(device)
        model.zero_grad(set_to_none=True)
        model.train()
        loss = F.cross_entropy(model(x_train[idx]), y_train[idx])
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite stat loss at step {step}: {float(loss.item())}")
        loss.backward()
        grads.append(grad_vector(model).cpu())
        losses.append(float(loss.item()))
        top, stable, effective = matrix_grad_spectrum_stats(model)
        matrix_top.append(top)
        matrix_stable.append(stable)
        matrix_effective.append(effective)

    grad_norms = [float(torch.linalg.vector_norm(g).item()) for g in grads]
    adjacent_cos = [cosine(a, b) for a, b in zip(grads[:-1], grads[1:])]
    sign_persistence: list[float] = []
    for a, b in zip(grads[:-1], grads[1:]):
        aa = torch.sign(a)
        bb = torch.sign(b)
        active = (aa != 0) | (bb != 0)
        if int(active.sum().item()) > 0:
            sign_persistence.append(float((aa[active] == bb[active]).float().mean().item()))

    if grads:
        g_stack = torch.stack(grads).float()
        g_mean = g_stack.mean(dim=0)
        mean_norm = float(torch.linalg.vector_norm(g_mean).item())
        noise_proxy = float(
            torch.linalg.vector_norm(g_stack - g_mean, dim=1).mean().div(max(mean_norm, EPS)).item()
        )
        mean_grad_norm_ratio = mean_norm / max(finite_mean(grad_norms), EPS)
    else:
        g_stack = torch.empty(0)
        noise_proxy = float("nan")
        mean_grad_norm_ratio = float("nan")

    m = torch.zeros_like(grads[0]) if grads else torch.empty(0)
    v = torch.zeros_like(grads[0]) if grads else torch.empty(0)
    update_cos: list[float] = []
    adamw_grad_cos: list[float] = []
    vonly_grad_cos: list[float] = []
    for step, g in enumerate(grads, start=1):
        m.mul_(ADAM_BETA1).add_(g, alpha=1.0 - ADAM_BETA1)
        v.mul_(ADAM_BETA2).addcmul_(g, g, value=1.0 - ADAM_BETA2)
        m_hat = m / max(1.0 - ADAM_BETA1**step, EPS)
        v_hat = v / max(1.0 - ADAM_BETA2**step, EPS)
        denom = v_hat.sqrt().add(ADAM_EPS)
        adam_dir = m_hat / denom
        vonly_dir = g / denom
        update_cos.append(cosine(adam_dir, vonly_dir))
        adamw_grad_cos.append(cosine(adam_dir, g))
        vonly_grad_cos.append(cosine(vonly_dir, g))

    norm_mean = finite_mean(grad_norms)
    norm_cv = finite_std(grad_norms) / max(norm_mean, EPS)
    return {
        "task": task.name,
        "seed": seed,
        "stat_steps": min(cfg.stat_steps, len(grads)),
        "stat_loss_initial": losses[0] if losses else float("nan"),
        "stat_loss_final": losses[-1] if losses else float("nan"),
        "grad_cosine_adjacent_mean": finite_mean(adjacent_cos),
        "grad_cosine_adjacent_std": finite_std(adjacent_cos),
        "sign_persistence_mean": finite_mean(sign_persistence),
        "grad_norm_mean": norm_mean,
        "grad_norm_std": finite_std(grad_norms),
        "grad_norm_cv": norm_cv,
        "batch_noise_proxy": noise_proxy,
        "mean_grad_norm_ratio": mean_grad_norm_ratio,
        "adamw_vonly_update_cosine_mean": finite_mean(update_cos),
        "adamw_update_cosine_to_grad_mean": finite_mean(adamw_grad_cos),
        "vonly_update_cosine_to_grad_mean": finite_mean(vonly_grad_cos),
        "matrix_top_energy_mean": finite_mean(matrix_top),
        "matrix_stable_rank_mean": finite_mean(matrix_stable),
        "matrix_effective_rank_mean": finite_mean(matrix_effective),
        "stat_wall_time_sec": time.perf_counter() - started,
        "param_elements": int(grads[0].numel()) if grads else 0,
    }


def train_one(
    seed: int,
    task: TaskData,
    optimizer_name: str,
    lr: float,
    base_state: dict[str, torch.Tensor],
    batches: list[torch.Tensor],
    cfg: Config,
) -> dict[str, object]:
    set_deterministic(seed, cfg.torch_threads)
    device = torch.device(cfg.device)
    model = TinyMLP(task.in_dim, task.hidden).to(device)
    model.load_state_dict({k: v.clone().to(device) for k, v in base_state.items()})
    optimizer = ProbeOptimizer(model.parameters(), optimizer_name, lr)
    x_train = task.x_train.to(device)
    y_train = task.y_train.to(device)
    x_eval = task.x_eval.to(device)
    y_eval = task.y_eval.to(device)
    started = time.perf_counter()
    nonfinite = False
    final_train_loss = float("nan")
    update_norms: list[float] = []
    update_grad_cos: list[float] = []

    initial_eval_loss, initial_eval_acc = evaluate(model, x_eval, y_eval)
    last_eval_loss = initial_eval_loss
    last_eval_acc = initial_eval_acc

    for step, idx_cpu in enumerate(batches[: cfg.steps], start=1):
        idx = idx_cpu.to(device)
        optimizer.zero_grad(set_to_none=True)
        model.train()
        loss = F.cross_entropy(model(x_train[idx]), y_train[idx])
        final_train_loss = float(loss.item())
        if not torch.isfinite(loss):
            nonfinite = True
            break
        loss.backward()
        grad = grad_vector(model)
        before = param_vector(model)
        optimizer.step()
        update = before - param_vector(model)
        update_norms.append(float(torch.linalg.vector_norm(update).item()))
        update_grad_cos.append(cosine(update, grad))
        if step % cfg.eval_every == 0 or step == cfg.steps:
            last_eval_loss, last_eval_acc = evaluate(model, x_eval, y_eval)
            if not math.isfinite(last_eval_loss):
                nonfinite = True
                break

    final_eval_loss, final_eval_acc = evaluate(model, x_eval, y_eval)
    state_elements = optimizer.state_elements()
    return {
        "task": task.name,
        "seed": seed,
        "optimizer": optimizer_name,
        "lr": lr,
        "steps_completed": step if "step" in locals() else 0,
        "initial_eval_loss": initial_eval_loss,
        "initial_eval_acc": initial_eval_acc,
        "final_train_loss": final_train_loss,
        "last_eval_loss": last_eval_loss,
        "last_eval_acc": last_eval_acc,
        "final_loss": final_eval_loss,
        "final_acc": final_eval_acc,
        "wall_time_sec": time.perf_counter() - started,
        "update_norm_mean": finite_mean(update_norms),
        "update_cosine_to_grad_mean": finite_mean(update_grad_cos),
        "state_elements_fp32_tensors": state_elements,
        "state_bytes_fp32_tensors": state_elements * 4,
        "param_elements": param_elements(model),
        "nonfinite": bool(nonfinite or not math.isfinite(final_eval_loss)),
    }


def best_by_cell(train_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, int, str], list[dict[str, object]]] = {}
    for row in train_rows:
        grouped.setdefault((str(row["task"]), int(row["seed"]), str(row["optimizer"])), []).append(row)
    best_rows: list[dict[str, object]] = []
    for (task, seed, optimizer), rows in sorted(grouped.items()):
        finite_rows = [r for r in rows if not bool(r["nonfinite"]) and math.isfinite(float(r["final_loss"]))]
        candidates = finite_rows or rows
        best = min(candidates, key=lambda r: float(r["final_loss"]))
        best_rows.append(dict(best))
    return best_rows


def make_cells(stat_rows: list[dict[str, object]], best_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    by_key: dict[tuple[str, int], dict[str, dict[str, object]]] = {}
    for row in best_rows:
        by_key.setdefault((str(row["task"]), int(row["seed"])), {})[str(row["optimizer"])] = row
    stats_by_key = {(str(r["task"]), int(r["seed"])): r for r in stat_rows}
    cells: list[dict[str, object]] = []
    for key, opts in sorted(by_key.items()):
        task, seed = key
        stat = stats_by_key.get(key)
        adam = opts.get("adamw")
        vonly = opts.get("vonly_adamw")
        if stat is None or adam is None or vonly is None:
            continue
        adam_loss = float(adam["final_loss"])
        vonly_loss = float(vonly["final_loss"])
        loss_gap = vonly_loss - adam_loss
        rel_gap = loss_gap / max(adam_loss, EPS)
        acc_gap = float(adam["final_acc"]) - float(vonly["final_acc"])
        label = int(rel_gap >= 0.03)
        row = dict(stat)
        row.update(
            {
                "adamw_best_lr": float(adam["lr"]),
                "adamw_final_loss": adam_loss,
                "adamw_final_acc": float(adam["final_acc"]),
                "vonly_best_lr": float(vonly["lr"]),
                "vonly_final_loss": vonly_loss,
                "vonly_final_acc": float(vonly["final_acc"]),
                "loss_gap_vonly_minus_adamw": loss_gap,
                "relative_loss_gap_vonly_minus_adamw": rel_gap,
                "acc_gap_adamw_minus_vonly": acc_gap,
                "first_moment_useful_label": label,
                "adamw_state_bytes": int(adam["state_bytes_fp32_tensors"]),
                "vonly_state_bytes": int(vonly["state_bytes_fp32_tensors"]),
                "state_saving_vs_adamw": (
                    int(adam["state_bytes_fp32_tensors"]) - int(vonly["state_bytes_fp32_tensors"])
                )
                / max(int(adam["state_bytes_fp32_tensors"]), 1),
                "adamw_nonfinite": bool(adam["nonfinite"]),
                "vonly_nonfinite": bool(vonly["nonfinite"]),
            }
        )
        cells.append(row)
    return cells


STAT_FEATURES = (
    "grad_cosine_adjacent_mean",
    "sign_persistence_mean",
    "grad_norm_cv",
    "batch_noise_proxy",
    "mean_grad_norm_ratio",
    "adamw_vonly_update_cosine_mean",
    "adamw_update_cosine_to_grad_mean",
    "vonly_update_cosine_to_grad_mean",
    "matrix_top_energy_mean",
    "matrix_stable_rank_mean",
    "matrix_effective_rank_mean",
    "stat_loss_initial",
    "stat_loss_final",
)


def residualize_by_task(values: np.ndarray, tasks: list[str]) -> np.ndarray:
    out = values.astype(np.float64).copy()
    for task in sorted(set(tasks)):
        idx = np.asarray([t == task for t in tasks], dtype=bool)
        out[idx] -= float(np.nanmean(out[idx]))
    return out


def standardize_train_test(x_train: np.ndarray, x_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = np.nanmean(x_train, axis=0)
    sig = np.nanstd(x_train, axis=0)
    sig[sig <= EPS] = 1.0
    x_train = np.nan_to_num((x_train - mu) / sig, nan=0.0, posinf=0.0, neginf=0.0)
    x_test = np.nan_to_num((x_test - mu) / sig, nan=0.0, posinf=0.0, neginf=0.0)
    return x_train, x_test


def ridge_predict(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, alpha: float = 1.0e-2) -> np.ndarray:
    x_train, x_test = standardize_train_test(x_train, x_test)
    ones = np.ones((x_train.shape[0], 1), dtype=np.float64)
    xt = np.concatenate([ones, x_train], axis=1)
    xs = np.concatenate([np.ones((x_test.shape[0], 1), dtype=np.float64), x_test], axis=1)
    reg = np.eye(xt.shape[1], dtype=np.float64) * alpha
    reg[0, 0] = 0.0
    coef = np.linalg.pinv(xt.T @ xt + reg) @ xt.T @ y_train
    return xs @ coef


def analyze_predictors(cells: list[dict[str, object]]) -> tuple[list[dict[str, object]], dict[str, object]]:
    if not cells:
        return [], {"recommendation": "stop", "reason": "no completed cells"}
    y_gap = np.asarray([float(r["relative_loss_gap_vonly_minus_adamw"]) for r in cells], dtype=np.float64)
    labels = np.asarray([int(r["first_moment_useful_label"]) for r in cells], dtype=np.int64)
    tasks = [str(r["task"]) for r in cells]
    xmat = np.asarray([[float(r.get(k, float("nan"))) for k in STAT_FEATURES] for r in cells], dtype=np.float64)

    predictor_rows: list[dict[str, object]] = []
    y_resid = residualize_by_task(y_gap, tasks)
    for j, feature in enumerate(STAT_FEATURES):
        x = xmat[:, j]
        x_resid = residualize_by_task(x, tasks)
        auc = roc_auc(x, labels)
        auc_abs = max(auc, 1.0 - auc) if math.isfinite(auc) else float("nan")
        predictor_rows.append(
            {
                "predictor": feature,
                "spearman_gap": spearman(x, y_gap),
                "within_task_residual_spearman_gap": spearman(x_resid, y_resid),
                "roc_auc_label": auc,
                "roc_auc_label_abs": auc_abs,
            }
        )

    heldout_preds = np.full(len(cells), np.nan, dtype=np.float64)
    for i in range(len(cells)):
        train_idx = np.arange(len(cells)) != i
        heldout_preds[i] = ridge_predict(xmat[train_idx], y_gap[train_idx], xmat[~train_idx])[0]
    loocv_spearman = spearman(heldout_preds, y_gap)
    loocv_auc = roc_auc(heldout_preds, labels)
    loocv_auc_abs = max(loocv_auc, 1.0 - loocv_auc) if math.isfinite(loocv_auc) else float("nan")

    lot_preds = np.full(len(cells), np.nan, dtype=np.float64)
    for task in sorted(set(tasks)):
        train_idx = np.asarray([t != task for t in tasks], dtype=bool)
        test_idx = ~train_idx
        if int(train_idx.sum()) >= 3:
            lot_preds[test_idx] = ridge_predict(xmat[train_idx], y_gap[train_idx], xmat[test_idx])
    lot_spearman = spearman(lot_preds, y_gap)
    lot_auc = roc_auc(lot_preds, labels)
    lot_auc_abs = max(lot_auc, 1.0 - lot_auc) if math.isfinite(lot_auc) else float("nan")

    task_mean_preds = np.asarray([np.mean(y_gap[np.asarray([u == t for u in tasks])]) for t in tasks], dtype=np.float64)
    task_identity_spearman = spearman(task_mean_preds, y_gap)

    best_s = max(
        predictor_rows,
        key=lambda r: float(r["spearman_gap"]) if math.isfinite(float(r["spearman_gap"])) else -1.0,
    )
    best_auc = max(
        predictor_rows,
        key=lambda r: float(r["roc_auc_label"]) if math.isfinite(float(r["roc_auc_label"])) else -1.0,
    )
    best_s_val = float(best_s["spearman_gap"])
    best_s_resid = float(best_s["within_task_residual_spearman_gap"])
    best_auc_val = float(best_auc["roc_auc_label"])

    univariate_spearman_pass = (
        math.isfinite(best_s_val)
        and best_s_val >= 0.70
        and math.isfinite(best_s_resid)
        and best_s_resid >= 0.30
    )
    best_auc_resid = float(best_auc["within_task_residual_spearman_gap"])
    univariate_auc_pass = (
        math.isfinite(best_auc_val)
        and best_auc_val >= 0.75
        and math.isfinite(best_auc_resid)
        and best_auc_resid >= 0.30
    )
    univariate_pass = univariate_spearman_pass or univariate_auc_pass
    linear_pass = (math.isfinite(lot_spearman) and lot_spearman >= 0.70) or (
        math.isfinite(lot_auc) and lot_auc >= 0.75
    )
    recommendation = "promote" if (univariate_pass or linear_pass) else "stop"
    reason = (
        "predeclared statistic or leave-one-task ridge met the promotion gate"
        if recommendation == "promote"
        else "no predeclared statistic or held-out ridge probe cleared the promotion gate without task-identity caveat"
    )
    aggregate = {
        "recommendation": recommendation,
        "reason": reason,
        "n_cells": len(cells),
        "positive_label_count": int(labels.sum()),
        "label_rule": "first_moment_useful_label = 1 when (vonly_best_loss - adamw_best_loss) / adamw_best_loss >= 0.03",
        "best_spearman_predictor": best_s,
        "best_auc_predictor": best_auc,
        "ridge_loocv_spearman_gap": loocv_spearman,
        "ridge_loocv_roc_auc": loocv_auc,
        "ridge_loocv_roc_auc_abs": loocv_auc_abs,
        "ridge_leave_one_task_spearman_gap": lot_spearman,
        "ridge_leave_one_task_roc_auc": lot_auc,
        "ridge_leave_one_task_roc_auc_abs": lot_auc_abs,
        "task_identity_in_sample_spearman_gap": task_identity_spearman,
        "gate": {
            "spearman_threshold": 0.70,
            "roc_auc_threshold": 0.75,
            "within_task_residual_spearman_caution_threshold": 0.30,
            "requires_not_just_task_identity": True,
        },
    }
    return predictor_rows, aggregate


def fmt_float(value: object, digits: int = 4) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(v):
        return "nan"
    return f"{v:.{digits}f}"


def write_report(
    cfg: Config,
    summary: dict[str, object],
    cells: list[dict[str, object]],
    best_rows: list[dict[str, object]],
    predictor_rows: list[dict[str, object]],
    failures: list[dict[str, object]],
    commands: list[str],
    artifact_paths: dict[str, str],
) -> None:
    agg = dict(summary["aggregate"])
    lines: list[str] = []
    lines.append("# C15 First-Moment Utility Diagnostic")
    lines.append("")
    lines.append("## Summary")
    lines.append(
        f"Run ID: `{cfg.run_id}`. Recommendation: **{agg['recommendation']}**. "
        f"{agg['reason']}."
    )
    lines.append(
        f"Completed cells: `{agg['n_cells']}`; positive first-moment-useful labels: "
        f"`{agg['positive_label_count']}`. Label rule: `{agg['label_rule']}`."
    )
    lines.append("")
    lines.append("## Method")
    lines.append(
        f"- Tasks: `{', '.join(cfg.tasks)}`; vision tasks loaded from cached "
        "`/data/vision/mnist` and `/data/vision/fashion_mnist` via `datasets.load_from_disk`."
    )
    lines.append(
        f"- Seeds: `{','.join(str(s) for s in cfg.seeds)}`; training steps `{cfg.steps}`; "
        f"early-stat steps `{cfg.stat_steps}`; batch `{cfg.batch_size}`; eval every `{cfg.eval_every}`."
    )
    lines.append(
        f"- Shared LR grid for both AdamW and v-only AdamW: "
        f"`{','.join(fmt_float(lr, 5) for lr in cfg.lrs)}`."
    )
    lines.append(
        "- Early statistics were collected at the shared initialization before optimizer updates: "
        "adjacent gradient cosine, sign persistence, gradient norm CV, batch-noise proxy, "
        "AdamW/v-only update cosine, update-to-gradient cosines, and matrix-gradient rank proxies."
    )
    lines.append(
        f"- Device: `{summary['device']}`; torch threads `{summary['torch_threads']}`; "
        f"wall time `{fmt_float(summary['wall_time_sec'], 2)}` sec; "
        f"max RSS `{fmt_float(summary['max_rss_mb'], 1)}` MB; CUDA max memory "
        f"`{fmt_float(summary['cuda_max_memory_mb'], 1)}` MB."
    )
    lines.append("")
    lines.append("## Commands")
    lines.append("```bash")
    lines.extend(commands)
    lines.append("```")
    lines.append("")
    lines.append("## Artifacts")
    for name, path in artifact_paths.items():
        try:
            size = Path(path).stat().st_size
            lines.append(f"- {name}: `{path}` ({size} bytes)")
        except FileNotFoundError:
            lines.append(f"- {name}: `{path}`")
    lines.append("")
    lines.append("## Task/Seed Cells")
    lines.append(
        "| task | seed | AdamW lr | AdamW loss | v-only lr | v-only loss | rel gap | useful | grad cos | sign persist | norm CV | noise | upd cos | top energy | state saving |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in cells:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["task"]),
                    str(row["seed"]),
                    fmt_float(row["adamw_best_lr"], 5),
                    fmt_float(row["adamw_final_loss"], 4),
                    fmt_float(row["vonly_best_lr"], 5),
                    fmt_float(row["vonly_final_loss"], 4),
                    fmt_float(row["relative_loss_gap_vonly_minus_adamw"], 4),
                    str(row["first_moment_useful_label"]),
                    fmt_float(row["grad_cosine_adjacent_mean"], 4),
                    fmt_float(row["sign_persistence_mean"], 4),
                    fmt_float(row["grad_norm_cv"], 4),
                    fmt_float(row["batch_noise_proxy"], 4),
                    fmt_float(row["adamw_vonly_update_cosine_mean"], 4),
                    fmt_float(row["matrix_top_energy_mean"], 4),
                    fmt_float(row["state_saving_vs_adamw"], 4),
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append("## Best Optimizer Rows")
    lines.append("| task | seed | optimizer | lr | final loss | final acc | state bytes | update norm | cos-to-grad | nonfinite |")
    lines.append("| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in best_rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["task"]),
                    str(row["seed"]),
                    str(row["optimizer"]),
                    fmt_float(row["lr"], 5),
                    fmt_float(row["final_loss"], 4),
                    fmt_float(row["final_acc"], 4),
                    str(row["state_bytes_fp32_tensors"]),
                    fmt_float(row["update_norm_mean"], 4),
                    fmt_float(row["update_cosine_to_grad_mean"], 4),
                    str(int(bool(row["nonfinite"]))),
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append("## Predictor Metrics")
    lines.append(
        f"- Best univariate Spearman: `{agg['best_spearman_predictor']['predictor']}` = "
        f"`{fmt_float(agg['best_spearman_predictor']['spearman_gap'], 4)}`; "
        f"within-task residual Spearman `{fmt_float(agg['best_spearman_predictor']['within_task_residual_spearman_gap'], 4)}`."
    )
    lines.append(
        f"- Best univariate raw ROC-AUC: `{agg['best_auc_predictor']['predictor']}` = "
        f"`{fmt_float(agg['best_auc_predictor']['roc_auc_label'], 4)}` "
        f"(absolute orientation diagnostic `{fmt_float(agg['best_auc_predictor']['roc_auc_label_abs'], 4)}`)."
    )
    lines.append(
        f"- Ridge all-stat LOOCV Spearman `{fmt_float(agg['ridge_loocv_spearman_gap'], 4)}`, "
        f"raw ROC-AUC `{fmt_float(agg['ridge_loocv_roc_auc'], 4)}` "
        f"(absolute `{fmt_float(agg['ridge_loocv_roc_auc_abs'], 4)}`)."
    )
    lines.append(
        f"- Ridge leave-one-task Spearman `{fmt_float(agg['ridge_leave_one_task_spearman_gap'], 4)}`, "
        f"raw ROC-AUC `{fmt_float(agg['ridge_leave_one_task_roc_auc'], 4)}` "
        f"(absolute `{fmt_float(agg['ridge_leave_one_task_roc_auc_abs'], 4)}`)."
    )
    lines.append(
        f"- In-sample task-identity Spearman `{fmt_float(agg['task_identity_in_sample_spearman_gap'], 4)}`."
    )
    lines.append("")
    lines.append("| predictor | Spearman gap | within-task Spearman | ROC-AUC | abs ROC-AUC |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for row in predictor_rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["predictor"]),
                    fmt_float(row["spearman_gap"], 4),
                    fmt_float(row["within_task_residual_spearman_gap"], 4),
                    fmt_float(row["roc_auc_label"], 4),
                    fmt_float(row["roc_auc_label_abs"], 4),
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append("## Negative And Null Findings")
    if str(agg["recommendation"]) == "stop":
        lines.append(
            "- The promotion gate was not met after the task-identity caution; the observed predictive signal "
            "is not strong enough to justify a larger run from this probe alone."
        )
    else:
        lines.append("- The promotion gate was met by the diagnostic rule, but this is still a short-run probe.")
    if failures:
        for fail in failures:
            lines.append(f"- Failed `{fail['task']}` seed `{fail.get('seed', 'all')}`: `{fail['reason']}`.")
    else:
        lines.append("- No tasks failed to load or run.")
    lines.append("")
    lines.append("## Limitations")
    lines.append("- This is a short-horizon probe on small MLPs; it does not establish convergence behavior.")
    lines.append("- Early gradient statistics were collected at initialization, not across later phase changes.")
    lines.append("- Leave-one-task and leave-one-seed style estimates are high variance with this small number of cells.")
    lines.append("- CUDA/distributed behavior was not validated unless the selected device was CUDA for this run.")
    cfg.report_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_probe(cfg: Config, commands: list[str]) -> dict[str, object]:
    started = time.perf_counter()
    run_dir = cfg.output_dir / cfg.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / f"{cfg.run_id}.jsonl"
    logger = JsonlLogger(log_path, cfg.run_id)
    logger.write(
        "run_start",
        "setup",
        0,
        "starting",
        config={
            "seeds": cfg.seeds,
            "tasks": cfg.tasks,
            "lrs": cfg.lrs,
            "steps": cfg.steps,
            "stat_steps": cfg.stat_steps,
            "batch_size": cfg.batch_size,
            "device": cfg.device,
        },
    )

    stat_rows: list[dict[str, object]] = []
    train_rows: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []
    for task_name in cfg.tasks:
        for seed in cfg.seeds:
            cell_step = len(stat_rows) + 1
            try:
                set_deterministic(seed, cfg.torch_threads)
                task = load_task(task_name, seed, cfg)
                model = TinyMLP(task.in_dim, task.hidden)
                base_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                batches = make_batches(task.x_train.shape[0], max(cfg.steps, cfg.stat_steps), cfg.batch_size, seed, 91_337)
                stat_row = collect_gradient_stats(seed, task, base_state, batches, cfg)
                stat_rows.append(stat_row)
                logger.write("eval", "eval", cell_step, "ok", metrics=stat_row)
                for optimizer_name in ("adamw", "vonly_adamw"):
                    for lr in cfg.lrs:
                        row = train_one(seed, task, optimizer_name, lr, base_state, batches, cfg)
                        train_rows.append(row)
                        logger.write("eval", "eval", len(train_rows), "ok", metrics=row)
            except Exception as exc:  # keep probing other tasks/seeds
                failure = {"task": task_name, "seed": seed, "reason": f"{type(exc).__name__}: {exc}"}
                failures.append(failure)
                logger.write("error", "eval", cell_step, "error", exception=failure)

    best_rows = best_by_cell(train_rows)
    cells = make_cells(stat_rows, best_rows)
    predictor_rows, aggregate = analyze_predictors(cells)

    artifact_paths = {
        "jsonl_log": str(log_path),
        "stat_csv": str(run_dir / f"{cfg.run_id}_stat.csv"),
        "train_csv": str(run_dir / f"{cfg.run_id}_train.csv"),
        "best_csv": str(run_dir / f"{cfg.run_id}_best.csv"),
        "cell_csv": str(run_dir / f"{cfg.run_id}_cells.csv"),
        "predictor_csv": str(run_dir / f"{cfg.run_id}_predictors.csv"),
        "summary_json": str(run_dir / f"{cfg.run_id}_summary.json"),
    }
    write_csv(Path(artifact_paths["stat_csv"]), stat_rows)
    write_csv(Path(artifact_paths["train_csv"]), train_rows)
    write_csv(Path(artifact_paths["best_csv"]), best_rows)
    write_csv(Path(artifact_paths["cell_csv"]), cells)
    write_csv(Path(artifact_paths["predictor_csv"]), predictor_rows)

    cuda_mem = 0.0
    if cfg.device.startswith("cuda") and torch.cuda.is_available():
        cuda_mem = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    summary = {
        "run_id": cfg.run_id,
        "device": cfg.device,
        "torch_threads": cfg.torch_threads,
        "wall_time_sec": time.perf_counter() - started,
        "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "cuda_max_memory_mb": cuda_mem,
        "stat_rows": len(stat_rows),
        "train_rows": len(train_rows),
        "best_rows": len(best_rows),
        "cell_rows": len(cells),
        "failures": failures,
        "aggregate": aggregate,
        "artifact_paths": artifact_paths,
    }
    Path(artifact_paths["summary_json"]).write_text(
        json.dumps(json_safe(summary), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    write_report(cfg, summary, cells, best_rows, predictor_rows, failures, commands, artifact_paths)
    logger.write("run_end", "done", len(train_rows), "completed", metrics=summary)
    return summary


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="0,1,2", help="comma-separated seeds")
    parser.add_argument("--tasks", default="sklearn_digits,mnist,fashion_mnist", help="comma-separated task names")
    parser.add_argument("--lrs", default="0.001,0.003,0.01", help="shared AdamW/v-only LR grid")
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--stat-steps", type=int, default=24)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--digits-train-size", type=int, default=1400)
    parser.add_argument("--digits-eval-size", type=int, default=360)
    parser.add_argument("--image-train-size", type=int, default=2048)
    parser.add_argument("--image-eval-size", type=int, default=512)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/workspace/research/cycle-first-moment-utility-diagnostic/artifacts"),
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=Path("/workspace/reports/C15_first_moment_utility_diagnostic.md"),
    )
    parser.add_argument("--run-id", default="")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_argparser()
    args = parser.parse_args(argv)
    run_id = args.run_id or f"C15_first_moment_utility_diagnostic_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    cfg = Config(
        seeds=parse_csv_ints(args.seeds),
        tasks=parse_csv_strings(args.tasks),
        lrs=parse_csv_floats(args.lrs),
        steps=args.steps,
        stat_steps=args.stat_steps,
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
        run_id=run_id,
    )
    command = "uv run --with torch --with scikit-learn --with numpy --with datasets python " + shlex.join(
        [str(Path(__file__).resolve()), *sys.argv[1:]]
    )
    summary = run_probe(cfg, [command])
    print(json.dumps(json_safe(summary["aggregate"]), indent=2, sort_keys=True, allow_nan=False))
    print(f"report: {cfg.report_path}")
    print(f"artifacts: {cfg.output_dir / cfg.run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
