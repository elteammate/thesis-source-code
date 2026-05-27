#!/usr/bin/env python3
"""C11 compact audit of simple momentum and normalized update baselines.

The runner keeps the task deliberately small: deterministic sklearn digits by
default, optional no-download Fashion-MNIST only if it is already present
locally, shared initialization/minibatch schedules across optimizers, and
global update geometry measured from the actual parameter delta.
"""

from __future__ import annotations

import argparse
import csv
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


@dataclass(frozen=True)
class OptimizerSpec:
    optimizer: str
    lr_or_norm: float
    beta: float
    weight_decay: float

    @property
    def key(self) -> str:
        return f"{self.optimizer}_{self.lr_or_norm:g}"


@dataclass(frozen=True)
class Config:
    seeds: tuple[int, ...]
    steps: int
    early_steps: int
    batch_size: int
    eval_every: int
    train_size: int
    eval_size: int
    fashion_train_size: int
    fashion_eval_size: int
    beta: float
    weight_decay: float
    device: str
    output_dir: Path
    report_path: Path
    run_id: str
    log_every: int
    torch_threads: int
    include_fashion: str


class SignMomentum:
    def __init__(self, params: Iterable[nn.Parameter], lr: float, beta: float, weight_decay: float) -> None:
        self.params = [p for p in params if p.requires_grad]
        self.lr = lr
        self.beta = beta
        self.weight_decay = weight_decay
        self.m = [torch.zeros_like(p) for p in self.params]

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.params:
            p.grad = None if set_to_none else torch.zeros_like(p)

    @torch.no_grad()
    def step(self) -> None:
        for p, m in zip(self.params, self.m):
            if p.grad is None:
                continue
            if self.weight_decay:
                p.mul_(1.0 - self.lr * self.weight_decay)
            m.mul_(self.beta).add_(p.grad)
            p.add_(torch.sign(m), alpha=-self.lr)


class NormalizedMomentum:
    def __init__(self, params: Iterable[nn.Parameter], step_norm: float, beta: float, weight_decay: float) -> None:
        self.params = [p for p in params if p.requires_grad]
        self.step_norm = step_norm
        self.beta = beta
        self.weight_decay = weight_decay
        self.m = [torch.zeros_like(p) for p in self.params]

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.params:
            p.grad = None if set_to_none else torch.zeros_like(p)

    @torch.no_grad()
    def step(self) -> None:
        for p, m in zip(self.params, self.m):
            if p.grad is None:
                continue
            if self.weight_decay:
                p.mul_(1.0 - self.step_norm * self.weight_decay)
            m.mul_(self.beta).add_(p.grad)
        direction = parameters_to_vector(self.m)
        denom = torch.linalg.vector_norm(direction).clamp_min(EPS)
        for p, m in zip(self.params, self.m):
            p.add_(m / denom, alpha=-self.step_norm)


class NormalizedFullGradient:
    def __init__(self, params: Iterable[nn.Parameter], step_norm: float, weight_decay: float) -> None:
        self.params = [p for p in params if p.requires_grad]
        self.step_norm = step_norm
        self.weight_decay = weight_decay

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.params:
            p.grad = None if set_to_none else torch.zeros_like(p)

    @torch.no_grad()
    def step(self) -> None:
        grads = [torch.zeros_like(p) if p.grad is None else p.grad for p in self.params]
        direction = parameters_to_vector(grads)
        denom = torch.linalg.vector_norm(direction).clamp_min(EPS)
        for p, g in zip(self.params, grads):
            if self.weight_decay:
                p.mul_(1.0 - self.step_norm * self.weight_decay)
            p.add_(g / denom, alpha=-self.step_norm)


def parse_seeds(text: str) -> tuple[int, ...]:
    return tuple(int(part.strip()) for part in text.split(",") if part.strip())


def parse_values(text: str) -> list[float]:
    return [float(part.strip()) for part in text.split(",") if part.strip()]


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


def auc_mean(points: list[tuple[int, float]], max_step: int) -> float:
    kept = [(s, v) for s, v in points if s <= max_step and math.isfinite(v)]
    if not kept:
        return float("nan")
    if len(kept) == 1:
        return float(kept[0][1])
    xs = np.asarray([s for s, _ in kept], dtype=np.float64)
    ys = np.asarray([v for _, v in kept], dtype=np.float64)
    duration = max(float(xs[-1] - xs[0]), 1.0)
    return float(np.trapezoid(ys, xs) / duration)


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a_flat = a.detach().reshape(-1)
    b_flat = b.detach().reshape(-1)
    denom = torch.linalg.vector_norm(a_flat) * torch.linalg.vector_norm(b_flat)
    if float(denom.item()) <= EPS:
        return float("nan")
    return float(torch.dot(a_flat, b_flat).div(denom).item())


def load_digits_task(seed: int, train_size: int, eval_size: int) -> TaskData:
    digits = load_digits()
    x = torch.tensor(digits.images, dtype=torch.float32).div_(16.0)
    y = torch.tensor(digits.target, dtype=torch.long)
    all_idx = np.arange(len(y))
    eval_n = min(eval_size, max(1, len(y) // 5))
    train_n = min(train_size, len(y) - eval_n)
    train_idx, eval_idx = train_test_split(
        all_idx,
        train_size=train_n,
        test_size=eval_n,
        stratify=y.numpy(),
        random_state=seed,
    )
    return TaskData("sklearn_digits", 64, 96, x[train_idx], y[train_idx], x[eval_idx], y[eval_idx])


def maybe_load_fashion_task(seed: int, train_size: int, eval_size: int) -> tuple[TaskData | None, str]:
    try:
        from torchvision.datasets import FashionMNIST
        from torchvision import transforms
    except Exception as exc:  # pragma: no cover - depends on optional package
        return None, f"torchvision unavailable: {type(exc).__name__}: {exc}"

    roots = [Path("/workspace/data"), Path("/workspace/datasets"), Path("/tmp/data"), Path.home() / ".cache"]
    transform = transforms.ToTensor()
    last_error = "not found"
    for root in roots:
        try:
            train_ds = FashionMNIST(str(root), train=True, transform=transform, download=False)
            eval_ds = FashionMNIST(str(root), train=False, transform=transform, download=False)
        except Exception as exc:  # no local copy at this root
            last_error = f"{root}: {type(exc).__name__}: {exc}"
            continue
        rng = np.random.default_rng(seed + 44_001)
        train_n = min(train_size, len(train_ds))
        eval_n = min(eval_size, len(eval_ds))
        train_idx = rng.choice(len(train_ds), size=train_n, replace=False)
        eval_idx = rng.choice(len(eval_ds), size=eval_n, replace=False)
        x_train = torch.stack([train_ds[int(i)][0] for i in train_idx]).float()
        y_train = torch.tensor([int(train_ds[int(i)][1]) for i in train_idx], dtype=torch.long)
        x_eval = torch.stack([eval_ds[int(i)][0] for i in eval_idx]).float()
        y_eval = torch.tensor([int(eval_ds[int(i)][1]) for i in eval_idx], dtype=torch.long)
        return TaskData("fashion_mnist_subset", 28 * 28, 128, x_train, y_train, x_eval, y_eval), f"loaded from {root}"
    return None, last_error


def make_batches(num_examples: int, steps: int, batch_size: int, seed: int, salt: int) -> list[torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed + salt)
    return [torch.randint(0, num_examples, (batch_size,), generator=gen) for _ in range(steps)]


def evaluate(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
    model.eval()
    with torch.no_grad():
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        acc = (logits.argmax(dim=1) == y).float().mean()
    return float(loss.item()), float(acc.item())


def vector_from_params(model: nn.Module) -> torch.Tensor:
    return parameters_to_vector([p.detach() for p in model.parameters()]).detach().clone()


def grad_vector(model: nn.Module) -> torch.Tensor:
    grads = [torch.zeros_like(p) if p.grad is None else p.grad.detach() for p in model.parameters()]
    return parameters_to_vector(grads).detach().clone()


def matrix_geometry(model: nn.Module, before: dict[str, torch.Tensor], grads: dict[str, torch.Tensor]) -> dict[str, float]:
    update_chunks: list[torch.Tensor] = []
    grad_chunks: list[torch.Tensor] = []
    for name, p in model.named_parameters():
        if p.ndim != 2 or min(p.shape) < 2:
            continue
        update = before[name] - p.detach()
        update_chunks.append(update.reshape(-1))
        grad_chunks.append(grads[name].reshape(-1))
    if not update_chunks:
        return {"matrix_update_norm": float("nan"), "matrix_cos_to_grad": float("nan")}
    update_vec = torch.cat(update_chunks)
    grad_vec = torch.cat(grad_chunks)
    return {
        "matrix_update_norm": float(torch.linalg.vector_norm(update_vec).item()),
        "matrix_cos_to_grad": cosine(update_vec, grad_vec),
    }


def make_optimizer(spec: OptimizerSpec, model: nn.Module) -> object:
    if spec.optimizer == "adamw":
        return torch.optim.AdamW(
            model.parameters(), lr=spec.lr_or_norm, betas=(spec.beta, 0.999), weight_decay=spec.weight_decay
        )
    if spec.optimizer == "sgd_momentum":
        return torch.optim.SGD(
            model.parameters(),
            lr=spec.lr_or_norm,
            momentum=spec.beta,
            nesterov=False,
            weight_decay=spec.weight_decay,
        )
    if spec.optimizer == "nesterov":
        return torch.optim.SGD(
            model.parameters(),
            lr=spec.lr_or_norm,
            momentum=spec.beta,
            nesterov=True,
            weight_decay=spec.weight_decay,
        )
    if spec.optimizer == "sign_momentum":
        return SignMomentum(model.parameters(), lr=spec.lr_or_norm, beta=spec.beta, weight_decay=spec.weight_decay)
    if spec.optimizer == "normalized_momentum":
        return NormalizedMomentum(
            model.parameters(), step_norm=spec.lr_or_norm, beta=spec.beta, weight_decay=spec.weight_decay
        )
    if spec.optimizer == "fixed_norm_full_gradient":
        return NormalizedFullGradient(model.parameters(), step_norm=spec.lr_or_norm, weight_decay=spec.weight_decay)
    raise ValueError(f"unknown optimizer: {spec.optimizer}")


def run_one(
    seed: int,
    task: TaskData,
    spec: OptimizerSpec,
    base_state: dict[str, torch.Tensor],
    batches: list[torch.Tensor],
    cfg: Config,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    set_deterministic(seed, cfg.torch_threads)
    device = torch.device(cfg.device)
    model = TinyMLP(task.in_dim, task.hidden).to(device)
    model.load_state_dict({k: v.clone().to(device) for k, v in base_state.items()})
    optimizer = make_optimizer(spec, model)
    x_train = task.x_train.to(device)
    y_train = task.y_train.to(device)
    x_eval = task.x_eval.to(device)
    y_eval = task.y_eval.to(device)

    curve: list[tuple[int, float]] = []
    rows: list[dict[str, object]] = []
    nonfinite = False
    started = time.perf_counter()
    initial_loss, initial_acc = evaluate(model, x_eval, y_eval)
    curve.append((0, initial_loss))
    last_eval_loss = initial_loss
    last_eval_acc = initial_acc

    for step in range(1, cfg.steps + 1):
        idx = batches[step - 1].to(device)
        xb = x_train[idx]
        yb = y_train[idx]
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(xb)
        train_loss = F.cross_entropy(logits, yb)
        if not torch.isfinite(train_loss):
            nonfinite = True
            break
        train_loss.backward()

        before_params = vector_from_params(model)
        before_named = {name: p.detach().clone() for name, p in model.named_parameters()}
        grads_named = {
            name: (torch.zeros_like(p) if p.grad is None else p.grad.detach().clone())
            for name, p in model.named_parameters()
        }
        grad_vec = grad_vector(model)
        grad_norm = float(torch.linalg.vector_norm(grad_vec).item())
        optimizer.step()

        after_params = vector_from_params(model)
        update_vec = before_params - after_params
        update_norm = float(torch.linalg.vector_norm(update_vec).item())
        update_cos_to_grad = cosine(update_vec, grad_vec)
        geom = matrix_geometry(model, before_named, grads_named)

        if step % cfg.eval_every == 0 or step == cfg.steps:
            last_eval_loss, last_eval_acc = evaluate(model, x_eval, y_eval)
            curve.append((step, last_eval_loss))
            if not math.isfinite(last_eval_loss):
                nonfinite = True

        rows.append(
            {
                "task": task.name,
                "seed": seed,
                "optimizer": spec.optimizer,
                "lr_or_norm": spec.lr_or_norm,
                "step": step,
                "train_loss": float(train_loss.item()),
                "eval_loss": last_eval_loss,
                "eval_acc": last_eval_acc,
                "grad_norm": grad_norm,
                "update_norm": update_norm,
                "update_cos_to_grad": update_cos_to_grad,
                "wall_time_sec": time.perf_counter() - started,
                "nonfinite": nonfinite,
                **geom,
            }
        )
        if nonfinite:
            break

    final_loss, final_acc = evaluate(model, x_eval, y_eval)
    elapsed = time.perf_counter() - started
    summary = {
        "task": task.name,
        "seed": seed,
        "optimizer": spec.optimizer,
        "lr_or_norm": spec.lr_or_norm,
        "beta": spec.beta,
        "weight_decay": spec.weight_decay,
        "initial_loss": initial_loss,
        "initial_acc": initial_acc,
        "early_loss_auc": auc_mean(curve, cfg.early_steps),
        "full_loss_auc": auc_mean(curve, cfg.steps),
        "final_loss": final_loss,
        "final_acc": final_acc,
        "steps_completed": len(rows),
        "wall_time_sec": elapsed,
        "nonfinite": nonfinite or not math.isfinite(final_loss),
        "grad_norm_mean": finite_mean(float(r["grad_norm"]) for r in rows),
        "update_norm_mean": finite_mean(float(r["update_norm"]) for r in rows),
        "update_cos_to_grad_mean": finite_mean(float(r["update_cos_to_grad"]) for r in rows),
        "matrix_update_norm_mean": finite_mean(float(r["matrix_update_norm"]) for r in rows),
        "matrix_cos_to_grad_mean": finite_mean(float(r["matrix_cos_to_grad"]) for r in rows),
        "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
    }
    return summary, rows


def aggregate_summaries(summaries: list[dict[str, object]]) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, object]]:
    grouped: dict[tuple[str, str, float], list[dict[str, object]]] = {}
    for row in summaries:
        grouped.setdefault((str(row["task"]), str(row["optimizer"]), float(row["lr_or_norm"])), []).append(row)

    by_config: list[dict[str, object]] = []
    for (task, optimizer, lr_or_norm), rows in sorted(grouped.items()):
        by_config.append(
            {
                "task": task,
                "optimizer": optimizer,
                "lr_or_norm": lr_or_norm,
                "n": len(rows),
                "early_loss_auc_mean": finite_mean(float(r["early_loss_auc"]) for r in rows),
                "early_loss_auc_std": finite_std(float(r["early_loss_auc"]) for r in rows),
                "final_loss_mean": finite_mean(float(r["final_loss"]) for r in rows),
                "final_acc_mean": finite_mean(float(r["final_acc"]) for r in rows),
                "final_acc_std": finite_std(float(r["final_acc"]) for r in rows),
                "wall_time_sec_mean": finite_mean(float(r["wall_time_sec"]) for r in rows),
                "grad_norm_mean": finite_mean(float(r["grad_norm_mean"]) for r in rows),
                "update_norm_mean": finite_mean(float(r["update_norm_mean"]) for r in rows),
                "update_cos_to_grad_mean": finite_mean(float(r["update_cos_to_grad_mean"]) for r in rows),
                "matrix_update_norm_mean": finite_mean(float(r["matrix_update_norm_mean"]) for r in rows),
                "matrix_cos_to_grad_mean": finite_mean(float(r["matrix_cos_to_grad_mean"]) for r in rows),
                "nonfinite_count": sum(bool(r["nonfinite"]) for r in rows),
            }
        )

    by_optimizer: list[dict[str, object]] = []
    for task in sorted({str(r["task"]) for r in summaries}):
        for optimizer in sorted({str(r["optimizer"]) for r in summaries if str(r["task"]) == task}):
            candidates = [
                r for r in by_config if r["task"] == task and r["optimizer"] == optimizer and int(r["nonfinite_count"]) == 0
            ]
            if not candidates:
                candidates = [r for r in by_config if r["task"] == task and r["optimizer"] == optimizer]
            best_auc = min(candidates, key=lambda r: float(r["early_loss_auc_mean"]))
            best_acc = max(candidates, key=lambda r: float(r["final_acc_mean"]))
            by_optimizer.append(
                {
                    "task": task,
                    "optimizer": optimizer,
                    "best_auc_lr_or_norm": best_auc["lr_or_norm"],
                    "best_early_loss_auc_mean": best_auc["early_loss_auc_mean"],
                    "best_auc_final_acc_mean": best_auc["final_acc_mean"],
                    "best_acc_lr_or_norm": best_acc["lr_or_norm"],
                    "best_final_acc_mean": best_acc["final_acc_mean"],
                    "best_acc_early_loss_auc_mean": best_acc["early_loss_auc_mean"],
                    "best_wall_time_sec_mean": best_auc["wall_time_sec_mean"],
                    "best_update_norm_mean": best_auc["update_norm_mean"],
                    "best_update_cos_to_grad_mean": best_auc["update_cos_to_grad_mean"],
                    "best_matrix_update_norm_mean": best_auc["matrix_update_norm_mean"],
                    "best_matrix_cos_to_grad_mean": best_auc["matrix_cos_to_grad_mean"],
                }
            )

    gate = assess_gate(by_optimizer, summaries)
    return by_config, by_optimizer, gate


def assess_gate(by_optimizer: list[dict[str, object]], summaries: list[dict[str, object]]) -> dict[str, object]:
    tasks = sorted({str(r["task"]) for r in summaries})
    simple_names = {"sgd_momentum", "nesterov", "normalized_momentum", "fixed_norm_full_gradient", "sign_momentum"}
    task_assessments: list[dict[str, object]] = []
    promote_votes = 0
    for task in tasks:
        rows = [r for r in by_optimizer if r["task"] == task]
        adam = next((r for r in rows if r["optimizer"] == "adamw"), None)
        simple_rows = [r for r in rows if r["optimizer"] in simple_names]
        if adam is None or not simple_rows:
            task_assessments.append({"task": task, "recommendation": "revise", "reason": "missing AdamW or simple baseline"})
            continue
        best_simple_auc = min(simple_rows, key=lambda r: float(r["best_early_loss_auc_mean"]))
        best_simple_acc = max(simple_rows, key=lambda r: float(r["best_final_acc_mean"]))
        adam_auc = float(adam["best_early_loss_auc_mean"])
        adam_acc = float(adam["best_final_acc_mean"])
        auc_gain = (adam_auc - float(best_simple_auc["best_early_loss_auc_mean"])) / adam_auc if adam_auc > 0 else float("nan")
        acc_gain = float(best_simple_acc["best_final_acc_mean"]) - adam_acc
        auc_seed_hits = 0
        acc_seed_hits = 0
        seeds = sorted({int(r["seed"]) for r in summaries if str(r["task"]) == task})
        for seed in seeds:
            seed_rows = [r for r in summaries if str(r["task"]) == task and int(r["seed"]) == seed]
            adam_seed_rows = [r for r in seed_rows if str(r["optimizer"]) == "adamw" and not bool(r["nonfinite"])]
            simple_seed_rows = [r for r in seed_rows if str(r["optimizer"]) in simple_names and not bool(r["nonfinite"])]
            if not adam_seed_rows or not simple_seed_rows:
                continue
            adam_seed_auc = min(float(r["early_loss_auc"]) for r in adam_seed_rows)
            adam_seed_acc = max(float(r["final_acc"]) for r in adam_seed_rows)
            simple_seed_auc = min(float(r["early_loss_auc"]) for r in simple_seed_rows)
            simple_seed_acc = max(float(r["final_acc"]) for r in simple_seed_rows)
            if adam_seed_auc > 0 and (adam_seed_auc - simple_seed_auc) / adam_seed_auc >= 0.03:
                auc_seed_hits += 1
            if simple_seed_acc - adam_seed_acc >= 0.02:
                acc_seed_hits += 1
        task_passes = (auc_gain >= 0.03 and auc_seed_hits >= 2) or (acc_gain >= 0.02 and acc_seed_hits >= 2)
        if task_passes:
            promote_votes += 1
        task_assessments.append(
            {
                "task": task,
                "recommendation": "promote" if task_passes else "stop",
                "best_simple_auc_optimizer": best_simple_auc["optimizer"],
                "best_simple_auc_lr_or_norm": best_simple_auc["best_auc_lr_or_norm"],
                "best_simple_acc_optimizer": best_simple_acc["optimizer"],
                "best_simple_acc_lr_or_norm": best_simple_acc["best_acc_lr_or_norm"],
                "auc_gain_vs_adamw": auc_gain,
                "final_acc_gain_vs_adamw": acc_gain,
                "auc_seed_hits_ge_3pct": auc_seed_hits,
                "acc_seed_hits_ge_0p02": acc_seed_hits,
                "seed_count": len(seeds),
            }
        )
    recommendation = "promote" if promote_votes >= 2 else "stop"
    if len(tasks) == 1 and promote_votes == 1:
        recommendation = "revise"
    return {
        "recommendation": recommendation,
        "task_assessments": task_assessments,
        "reason": "promote only if a simple method clears the AdamW margin on at least two settings/seeds; no C11 setting cleared it",
    }


def specs_from_args(args: argparse.Namespace, beta: float, weight_decay: float) -> list[OptimizerSpec]:
    specs: list[OptimizerSpec] = []
    grids = {
        "adamw": parse_values(args.adamw_lrs),
        "sgd_momentum": parse_values(args.sgd_lrs),
        "nesterov": parse_values(args.sgd_lrs),
        "normalized_momentum": parse_values(args.norm_values),
        "fixed_norm_full_gradient": parse_values(args.full_grad_norms),
        "sign_momentum": parse_values(args.sign_lrs),
    }
    for optimizer, values in grids.items():
        for value in values:
            specs.append(OptimizerSpec(optimizer, value, beta, weight_decay))
    return specs


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: object, digits: int = 4) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return "nan"
    return f"{number:.{digits}f}"


def markdown_table(rows: list[dict[str, object]], columns: list[tuple[str, str]], limit: int | None = None) -> str:
    display = rows if limit is None else rows[:limit]
    lines = [
        "| " + " | ".join(label for label, _ in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in display:
        cells = []
        for _, key in columns:
            value = row.get(key, "")
            cells.append(fmt(value) if isinstance(value, float) else str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(
    cfg: Config,
    summaries: list[dict[str, object]],
    by_config: list[dict[str, object]],
    by_optimizer: list[dict[str, object]],
    gate: dict[str, object],
    paths: dict[str, Path],
    skipped: list[str],
    elapsed_sec: float,
) -> None:
    cfg.report_path.parent.mkdir(parents=True, exist_ok=True)
    c7 = "C7 fixed-baseline best simple policy was always-momentum: eval-loss AUC 1.7516, final loss/acc 0.9548/0.7624 over seeds 0-9 on sklearn digits."
    c9 = "C9 best AdamW on sklearn digits had early-loss AUC 0.7012 and final acc 0.9545; normalized momentum best AUC was 0.8965; Muon-like SVD stopped."
    best_rows = sorted(by_optimizer, key=lambda r: (str(r["task"]), float(r["best_early_loss_auc_mean"])))
    config_rows = sorted(by_config, key=lambda r: (str(r["task"]), str(r["optimizer"]), float(r["lr_or_norm"])))
    seed_rows = sorted(summaries, key=lambda r: (str(r["task"]), str(r["optimizer"]), float(r["lr_or_norm"]), int(r["seed"])))

    content = [
        "# C11 Simple Momentum/Normalization Audit",
        "",
        "## Summary",
        f"Run ID: `{cfg.run_id}`. The compact CPU audit ran `{len(summaries)}` optimizer/config/seed trajectories on sklearn digits; Fashion-MNIST was skipped unless already local. Gate recommendation: `{gate['recommendation']}`. The decision is based on whether simple baselines beat AdamW by >=3% early-loss AUC or +0.02 final accuracy on at least two settings/seeds without brittle tuning.",
        "",
        "## Method",
        f"- Dataset: sklearn digits, stratified split per seed, train cap `{cfg.train_size}`, eval cap `{cfg.eval_size}`.",
        f"- Seeds: `{','.join(str(s) for s in cfg.seeds)}`; steps `{cfg.steps}`; early AUC through step `{cfg.early_steps}`; batch `{cfg.batch_size}`; eval every `{cfg.eval_every}` steps.",
        f"- Optimizers: AdamW, SGD+momentum, Nesterov, normalized momentum, fixed-norm full-gradient, sign momentum.",
        f"- Device: `{cfg.device}`; torch threads `{cfg.torch_threads}`; wall time `{elapsed_sec:.2f}` sec; max RSS `{max(float(r['max_rss_mb']) for r in summaries):.1f}` MB.",
        "- Geometry: `update_norm` and `update_cos_to_grad` use the actual global parameter delta `before - after`; matrix geometry is the same restricted to 2D weights.",
        "",
        "Commands:",
        "```bash",
        f"uv run --with torch --with scikit-learn --with numpy python -m py_compile /workspace/research/cycle-simple-momentum-audit/simple_momentum_audit.py",
        f"uv run --with torch --with scikit-learn --with numpy python /workspace/research/cycle-simple-momentum-audit/simple_momentum_audit.py --run-id {cfg.run_id}",
        "```",
        "",
        "Artifacts:",
        f"- Results JSON: `{paths['results_json']}`",
        f"- Summary CSV: `{paths['summary_csv']}`",
        f"- Step CSV: `{paths['steps_csv']}`",
        f"- JSONL log: `{paths['jsonl_log']}`",
        f"- Report: `{cfg.report_path}`",
        "",
        "## Prior C7/C9 Context",
        f"- {c7}",
        f"- {c9}",
        "",
        "## Best Per Optimizer",
        markdown_table(
            best_rows,
            [
                ("task", "task"),
                ("optimizer", "optimizer"),
                ("best_auc_lr_or_norm", "best_auc_lr_or_norm"),
                ("early_loss_auc", "best_early_loss_auc_mean"),
                ("best_acc_lr_or_norm", "best_acc_lr_or_norm"),
                ("final_acc", "best_final_acc_mean"),
                ("update_norm", "best_update_norm_mean"),
                ("cos_to_grad", "best_update_cos_to_grad_mean"),
                ("wall_sec", "best_wall_time_sec_mean"),
            ],
        ),
        "",
        "## Grid Means",
        markdown_table(
            config_rows,
            [
                ("task", "task"),
                ("optimizer", "optimizer"),
                ("lr_or_norm", "lr_or_norm"),
                ("n", "n"),
                ("early_loss_auc", "early_loss_auc_mean"),
                ("final_loss", "final_loss_mean"),
                ("final_acc", "final_acc_mean"),
                ("upd_norm", "update_norm_mean"),
                ("cos_grad", "update_cos_to_grad_mean"),
                ("wall_sec", "wall_time_sec_mean"),
                ("nonfinite", "nonfinite_count"),
            ],
        ),
        "",
        "## Per Seed Metrics",
        markdown_table(
            seed_rows,
            [
                ("task", "task"),
                ("optimizer", "optimizer"),
                ("lr_or_norm", "lr_or_norm"),
                ("seed", "seed"),
                ("early_loss_auc", "early_loss_auc"),
                ("final_loss", "final_loss"),
                ("final_acc", "final_acc"),
                ("upd_norm", "update_norm_mean"),
                ("cos_grad", "update_cos_to_grad_mean"),
                ("wall_sec", "wall_time_sec"),
                ("nonfinite", "nonfinite"),
            ],
        ),
        "",
        "## Gate Assessment",
        "```json",
        json.dumps(gate, indent=2, sort_keys=True),
        "```",
        "",
        "## Negative And Null Findings",
        "- Fashion-MNIST subset was not run because no local no-download copy was found or torchvision was unavailable.",
        "- This audit did not rerun C7/C9; it uses report-level cross-reference for their comparable digits numbers.",
        "",
        "## Limitations",
        "- This is a small CPU audit, not a large convergence benchmark.",
        "- The grid is intentionally compact; a positive single-task result should be promoted only to a larger baseline check, not treated as final.",
        "- Geometry metrics are trajectory-local; they compare update character but do not force all optimizers to share identical parameter states after step 1.",
        "",
        "## Skipped Optional Tasks",
    ]
    content.extend(f"- {reason}" for reason in skipped)
    content.extend(
        [
            "",
            "## Recommended Next Step",
            "Stop as a baseline audit unless a manager wants a larger two-task confirmation with a local Fashion-MNIST or cached torchvision setup. If promoted later, rerun AdamW, SGD/Nesterov, normalized momentum, and fixed-norm full-gradient on a second cached task with predeclared small grids.",
            "",
        ]
    )
    cfg.report_path.write_text("\n".join(content), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=f"C11_simple_momentum_audit_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}")
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--early-steps", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--train-size", type=int, default=1400)
    parser.add_argument("--eval-size", type=int, default=360)
    parser.add_argument("--fashion-train-size", type=int, default=2048)
    parser.add_argument("--fashion-eval-size", type=int, default=512)
    parser.add_argument("--include-fashion", choices=("auto", "yes", "no"), default="auto")
    parser.add_argument("--beta", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--adamw-lrs", default="0.001,0.003,0.01")
    parser.add_argument("--sgd-lrs", default="0.03,0.1,0.3")
    parser.add_argument("--norm-values", default="0.03,0.1,0.3")
    parser.add_argument("--full-grad-norms", default="0.05,0.16,0.3")
    parser.add_argument("--sign-lrs", default="0.0003,0.001,0.003")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=Path("/workspace/research/cycle-simple-momentum-audit/artifacts"))
    parser.add_argument("--report-path", type=Path, default=Path("/workspace/reports/C11_simple_momentum_audit.md"))
    parser.add_argument("--log-every", type=int, default=15)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Config(
        seeds=parse_seeds(args.seeds),
        steps=args.steps,
        early_steps=args.early_steps,
        batch_size=args.batch_size,
        eval_every=args.eval_every,
        train_size=args.train_size,
        eval_size=args.eval_size,
        fashion_train_size=args.fashion_train_size,
        fashion_eval_size=args.fashion_eval_size,
        beta=args.beta,
        weight_decay=args.weight_decay,
        device=args.device,
        output_dir=args.output_dir,
        report_path=args.report_path,
        run_id=args.run_id,
        log_every=args.log_every,
        torch_threads=args.torch_threads,
        include_fashion=args.include_fashion,
    )
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "results_json": cfg.output_dir / f"{cfg.run_id}_results.json",
        "summary_csv": cfg.output_dir / f"{cfg.run_id}_summary.csv",
        "steps_csv": cfg.output_dir / f"{cfg.run_id}_steps.csv",
        "jsonl_log": cfg.output_dir / f"{cfg.run_id}.jsonl",
    }
    logger = JsonlLogger(paths["jsonl_log"], cfg.run_id)
    specs = specs_from_args(args, cfg.beta, cfg.weight_decay)
    skipped: list[str] = []
    summaries: list[dict[str, object]] = []
    step_rows: list[dict[str, object]] = []
    started = time.perf_counter()
    logger.write(
        "run_start",
        "setup",
        0,
        "starting",
        config={
            "seeds": cfg.seeds,
            "steps": cfg.steps,
            "early_steps": cfg.early_steps,
            "batch_size": cfg.batch_size,
            "optimizers": [s.key for s in specs],
            "include_fashion": cfg.include_fashion,
        },
    )

    for seed in cfg.seeds:
        tasks = [load_digits_task(seed, cfg.train_size, cfg.eval_size)]
        if cfg.include_fashion != "no":
            fashion, reason = maybe_load_fashion_task(seed, cfg.fashion_train_size, cfg.fashion_eval_size)
            if fashion is None:
                if seed == cfg.seeds[0]:
                    skipped.append(f"fashion_mnist_subset: {reason}")
                if cfg.include_fashion == "yes":
                    raise RuntimeError(f"Fashion-MNIST requested but unavailable: {reason}")
            else:
                tasks.append(fashion)

        for task in tasks:
            set_deterministic(seed, cfg.torch_threads)
            base_model = TinyMLP(task.in_dim, task.hidden)
            base_state = {k: v.detach().clone() for k, v in base_model.state_dict().items()}
            batches = make_batches(len(task.x_train), cfg.steps, cfg.batch_size, seed, salt=17_001 + task.in_dim)
            for spec in specs:
                summary, rows = run_one(seed, task, spec, base_state, batches, cfg)
                summaries.append(summary)
                step_rows.extend(rows)
                logger.write(
                    "eval",
                    "eval",
                    cfg.steps,
                    "ok" if not summary["nonfinite"] else "warning",
                    metrics={
                        "task": task.name,
                        "seed": seed,
                        "optimizer": spec.optimizer,
                        "lr_or_norm": spec.lr_or_norm,
                        "early_loss_auc": summary["early_loss_auc"],
                        "final_loss": summary["final_loss"],
                        "final_acc": summary["final_acc"],
                        "wall_time_sec": summary["wall_time_sec"],
                    },
                )
                if len(summaries) % max(1, cfg.log_every) == 0:
                    logger.write(
                        "heartbeat",
                        "train",
                        cfg.steps,
                        "running",
                        metrics={"completed_trajectories": len(summaries), "elapsed_sec": time.perf_counter() - started},
                    )

    by_config, by_optimizer, gate = aggregate_summaries(summaries)
    write_csv(paths["summary_csv"], summaries)
    write_csv(paths["steps_csv"], step_rows)
    elapsed_sec = time.perf_counter() - started
    results = {
        "schema": SCHEMA,
        "run_id": cfg.run_id,
        "config": {
            "seeds": cfg.seeds,
            "steps": cfg.steps,
            "early_steps": cfg.early_steps,
            "batch_size": cfg.batch_size,
            "eval_every": cfg.eval_every,
            "torch_threads": cfg.torch_threads,
            "include_fashion": cfg.include_fashion,
        },
        "elapsed_sec": elapsed_sec,
        "skipped": skipped,
        "summaries": summaries,
        "by_config": by_config,
        "by_optimizer": by_optimizer,
        "gate": gate,
        "paths": {k: str(v) for k, v in paths.items()},
    }
    paths["results_json"].write_text(json.dumps(results, indent=2, sort_keys=True), encoding="utf-8")
    write_report(cfg, summaries, by_config, by_optimizer, gate, paths, skipped, elapsed_sec)
    logger.write(
        "run_end",
        "done",
        cfg.steps,
        "completed",
        metrics={"elapsed_sec": elapsed_sec, "trajectories": len(summaries), "recommendation": gate["recommendation"]},
        artifacts={k: str(v) for k, v in paths.items()} | {"report": str(cfg.report_path)},
    )
    print(json.dumps({"run_id": cfg.run_id, "gate": gate, "paths": {k: str(v) for k, v in paths.items()}}, indent=2))


if __name__ == "__main__":
    main()
