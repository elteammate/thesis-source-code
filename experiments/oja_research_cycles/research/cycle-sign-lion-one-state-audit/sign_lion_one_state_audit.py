#!/usr/bin/env python3
"""C19 compact audit of sign/Lion-like one-state optimizer baselines."""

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
DEFAULT_TASKS = ("sklearn_digits", "mnist", "fashion_mnist")
ONE_STATE_OPTS = {
    "vonly_adamw",
    "sgd_momentum",
    "nesterov",
    "normalized_momentum",
    "sign_momentum",
    "lion_like",
}
SIGN_LION_OPTS = {"sign_momentum", "lion_like"}
CONTROL_OPTS = {"sgd_momentum", "nesterov"}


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
    steps: int
    early_steps: int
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
    beta1: float = 0.9
    beta2: float = 0.999

    @property
    def label(self) -> str:
        return f"{self.optimizer}_lr{self.lr:g}_wd{self.weight_decay:g}"


@dataclass(frozen=True)
class Config:
    seeds: tuple[int, ...]
    tasks: tuple[str, ...]
    digits_steps: int
    image_steps: int
    early_steps: int
    batch_size: int
    eval_every: int
    digits_train_size: int
    digits_eval_size: int
    image_train_size: int
    image_eval_size: int
    weight_decays: tuple[float, ...]
    device: str
    torch_threads: int
    output_dir: Path
    report_path: Path
    run_id: str
    smoke: bool


class ProbeOptimizer:
    """Small explicit optimizer set for state-byte and geometry auditing."""

    def __init__(self, params: Iterable[nn.Parameter], spec: OptimizerSpec) -> None:
        self.params = [p for p in params if p.requires_grad]
        self.spec = spec
        self.step_idx = 0
        self.m = [torch.zeros_like(p) for p in self.params] if self.uses_m else []
        self.v = [torch.zeros_like(p) for p in self.params] if self.uses_v else []

    @property
    def uses_m(self) -> bool:
        return self.spec.optimizer in {
            "adam",
            "adamw",
            "sgd_momentum",
            "nesterov",
            "normalized_momentum",
            "sign_momentum",
            "lion_like",
        }

    @property
    def uses_v(self) -> bool:
        return self.spec.optimizer in {"adam", "adamw", "vonly_adamw"}

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.params:
            p.grad = None if set_to_none else torch.zeros_like(p)

    def state_bytes(self) -> int:
        slots = 0
        if self.spec.optimizer in {"adam", "adamw"}:
            slots = 2
        elif self.spec.optimizer in ONE_STATE_OPTS:
            slots = 1
        elif self.spec.optimizer == "sgd":
            slots = 0
        else:
            raise ValueError(f"unknown optimizer for state accounting: {self.spec.optimizer}")
        return int(sum(p.numel() for p in self.params) * slots * 4)

    @torch.no_grad()
    def step(self) -> None:
        self.step_idx += 1
        opt = self.spec.optimizer
        lr = self.spec.lr
        wd = self.spec.weight_decay
        b1 = self.spec.beta1
        b2 = self.spec.beta2

        if opt == "normalized_momentum":
            self._normalized_momentum_step(lr, wd, b1)
            return

        m_i = 0
        v_i = 0
        b1_corr = max(1.0 - b1**self.step_idx, EPS)
        b2_corr = max(1.0 - b2**self.step_idx, EPS)
        for p in self.params:
            if p.grad is None:
                if opt in {"adamw", "vonly_adamw", "sign_momentum", "lion_like"} and wd:
                    p.mul_(1.0 - lr * wd)
                continue
            grad = p.grad
            if not torch.isfinite(grad).all():
                raise FloatingPointError("nonfinite gradient")

            if opt in {"adam", "sgd", "sgd_momentum", "nesterov"} and wd:
                grad = grad.add(p, alpha=wd)
            if opt in {"adamw", "vonly_adamw", "sign_momentum", "lion_like"} and wd:
                p.mul_(1.0 - lr * wd)

            if opt in {"adam", "adamw"}:
                m = self.m[m_i]
                v = self.v[v_i]
                m.mul_(b1).add_(grad, alpha=1.0 - b1)
                v.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
                p.addcdiv_(m / b1_corr, (v / b2_corr).sqrt().add(1.0e-8), value=-lr)
                m_i += 1
                v_i += 1
            elif opt == "vonly_adamw":
                v = self.v[v_i]
                v.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
                p.addcdiv_(grad, (v / b2_corr).sqrt().add(1.0e-8), value=-lr)
                v_i += 1
            elif opt == "sgd":
                p.add_(grad, alpha=-lr)
            elif opt in {"sgd_momentum", "nesterov"}:
                m = self.m[m_i]
                m.mul_(b1).add_(grad)
                direction = grad.add(m, alpha=b1) if opt == "nesterov" else m
                p.add_(direction, alpha=-lr)
                m_i += 1
            elif opt == "sign_momentum":
                m = self.m[m_i]
                m.mul_(b1).add_(grad)
                p.add_(m.sign(), alpha=-lr)
                m_i += 1
            elif opt == "lion_like":
                m = self.m[m_i]
                update = m.mul(b1).add(grad, alpha=1.0 - b1)
                p.add_(update.sign(), alpha=-lr)
                m.mul_(b2).add_(grad, alpha=1.0 - b2)
                m_i += 1
            else:
                raise ValueError(f"unknown optimizer: {opt}")

    @torch.no_grad()
    def _normalized_momentum_step(self, lr: float, wd: float, beta: float) -> None:
        for p, m in zip(self.params, self.m):
            if p.grad is None:
                continue
            if not torch.isfinite(p.grad).all():
                raise FloatingPointError("nonfinite gradient")
            if wd:
                p.mul_(1.0 - lr * wd)
            m.mul_(beta).add_(p.grad)
        direction = parameters_to_vector(self.m)
        denom = torch.linalg.vector_norm(direction).clamp_min(EPS)
        for p, m in zip(self.params, self.m):
            p.add_(m / denom, alpha=-lr)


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


def parse_csv_strings(text: str) -> tuple[str, ...]:
    vals = tuple(part.strip() for part in text.split(",") if part.strip())
    if not vals:
        raise ValueError("expected at least one task")
    unknown = sorted(set(vals) - set(DEFAULT_TASKS))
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


def auc_mean(points: list[tuple[int, float]], max_step: int) -> float:
    kept = [(s, v) for s, v in points if s <= max_step and math.isfinite(v)]
    if not kept:
        return float("nan")
    if len(kept) == 1:
        return float(kept[0][1])
    xs = np.asarray([s for s, _ in kept], dtype=np.float64)
    ys = np.asarray([v for _, v in kept], dtype=np.float64)
    return float(np.trapezoid(ys, xs) / max(float(xs[-1] - xs[0]), 1.0))


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a_flat = a.detach().reshape(-1)
    b_flat = b.detach().reshape(-1)
    denom = torch.linalg.vector_norm(a_flat) * torch.linalg.vector_norm(b_flat)
    if float(denom.item()) <= EPS:
        return float("nan")
    return float(torch.dot(a_flat, b_flat).div(denom).item())


def image_to_tensor(image: object) -> torch.Tensor:
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[..., 0]
    return torch.from_numpy(arr).div(255.0)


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
        steps=cfg.digits_steps,
        early_steps=min(cfg.early_steps, cfg.digits_steps),
        x_train=x[train_idx],
        y_train=y[train_idx],
        x_eval=x[eval_idx],
        y_eval=y[eval_idx],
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
    x_train = torch.stack([image_to_tensor(train_ds[int(i)]["image"]) for i in train_idx])
    y_train = torch.tensor([int(train_ds[int(i)]["label"]) for i in train_idx], dtype=torch.long)
    x_eval = torch.stack([image_to_tensor(eval_ds[int(i)]["image"]) for i in eval_idx])
    y_eval = torch.tensor([int(eval_ds[int(i)]["label"]) for i in eval_idx], dtype=torch.long)
    return TaskData(
        name=name,
        in_dim=28 * 28,
        hidden=128,
        steps=cfg.image_steps,
        early_steps=min(cfg.early_steps, cfg.image_steps),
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


def make_batches(num_examples: int, steps: int, batch_size: int, seed: int, salt: int) -> list[torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed + salt)
    return [torch.randint(0, num_examples, (batch_size,), generator=gen) for _ in range(steps)]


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
            loss = F.cross_entropy(logits, yb, reduction="sum")
            total_loss += float(loss.item())
            correct += int((logits.argmax(dim=1) == yb).sum().item())
            total += int(yb.numel())
    return float(total_loss / max(total, 1)), float(correct / max(total, 1))


def vector_from_params(model: nn.Module) -> torch.Tensor:
    return parameters_to_vector([p.detach() for p in model.parameters() if p.requires_grad]).detach().clone()


def grad_vector(model: nn.Module) -> torch.Tensor:
    grads = [
        torch.zeros_like(p) if p.grad is None else p.grad.detach()
        for p in model.parameters()
        if p.requires_grad
    ]
    return parameters_to_vector(grads).detach().clone()


def param_count(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def make_specs(args: argparse.Namespace, cfg: Config) -> list[OptimizerSpec]:
    if cfg.smoke:
        grids = {
            "adamw": (0.003,),
            "adam": (0.003,),
            "vonly_adamw": (0.003,),
            "sgd_momentum": (0.1,),
            "nesterov": (0.1,),
            "normalized_momentum": (0.1,),
            "sign_momentum": (0.001, 0.01),
            "lion_like": (0.001, 0.01),
        }
        weight_decays = (0.0,)
    else:
        grids = {
            "adamw": parse_csv_floats(args.adam_lrs),
            "adam": parse_csv_floats(args.adam_lrs),
            "vonly_adamw": parse_csv_floats(args.vonly_lrs),
            "sgd_momentum": parse_csv_floats(args.sgd_lrs),
            "nesterov": parse_csv_floats(args.sgd_lrs),
            "normalized_momentum": parse_csv_floats(args.normalized_lrs),
            "sign_momentum": parse_csv_floats(args.sign_lrs),
            "lion_like": parse_csv_floats(args.sign_lrs),
        }
        if args.include_sgd:
            grids["sgd"] = parse_csv_floats(args.sgd_lrs)
        weight_decays = cfg.weight_decays

    specs: list[OptimizerSpec] = []
    for weight_decay in weight_decays:
        for optimizer, lrs in grids.items():
            for lr in lrs:
                beta2 = 0.99 if optimizer == "lion_like" else 0.999
                specs.append(OptimizerSpec(optimizer=optimizer, lr=lr, weight_decay=weight_decay, beta2=beta2))
    return specs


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
    optimizer = ProbeOptimizer(model.parameters(), spec)
    x_train = task.x_train.to(device)
    y_train = task.y_train.to(device)
    x_eval = task.x_eval.to(device)
    y_eval = task.y_eval.to(device)

    curve: list[tuple[int, float]] = []
    step_rows: list[dict[str, object]] = []
    nonfinite = False
    started = time.perf_counter()
    initial_loss, initial_acc = evaluate(model, x_eval, y_eval)
    curve.append((0, initial_loss))
    last_eval_loss = initial_loss
    last_eval_acc = initial_acc

    for step in range(1, task.steps + 1):
        idx = batches[step - 1].to(device)
        optimizer.zero_grad(set_to_none=True)
        model.train()
        logits = model(x_train[idx])
        train_loss = F.cross_entropy(logits, y_train[idx])
        if not torch.isfinite(train_loss):
            nonfinite = True
            break
        train_loss.backward()
        grad = grad_vector(model)
        grad_norm = float(torch.linalg.vector_norm(grad).item())
        before = vector_from_params(model)
        try:
            optimizer.step()
        except FloatingPointError:
            nonfinite = True
            break
        after = vector_from_params(model)
        update = before - after
        update_norm = float(torch.linalg.vector_norm(update).item())
        update_cos_to_grad = cosine(update, grad)

        if step % cfg.eval_every == 0 or step == task.steps:
            last_eval_loss, last_eval_acc = evaluate(model, x_eval, y_eval)
            curve.append((step, last_eval_loss))
            if not math.isfinite(last_eval_loss):
                nonfinite = True

        step_rows.append(
            {
                "task": task.name,
                "seed": seed,
                "optimizer": spec.optimizer,
                "lr": spec.lr,
                "weight_decay": spec.weight_decay,
                "step": step,
                "train_loss": float(train_loss.item()),
                "eval_loss": last_eval_loss,
                "eval_acc": last_eval_acc,
                "grad_norm": grad_norm,
                "update_norm": update_norm,
                "update_cos_to_grad": update_cos_to_grad,
                "wall_time_sec": time.perf_counter() - started,
                "nonfinite": nonfinite,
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
        "lr": spec.lr,
        "weight_decay": spec.weight_decay,
        "beta1": spec.beta1,
        "beta2": spec.beta2,
        "initial_loss": initial_loss,
        "initial_acc": initial_acc,
        "early_loss_auc": auc_mean(curve, task.early_steps),
        "final_loss": final_loss,
        "final_acc": final_acc,
        "steps_completed": len(step_rows),
        "wall_time_sec": elapsed,
        "nonfinite": bool(nonfinite or not math.isfinite(final_loss)),
        "grad_norm_mean": finite_mean(float(r["grad_norm"]) for r in step_rows),
        "update_norm_mean": finite_mean(float(r["update_norm"]) for r in step_rows),
        "update_cos_to_grad_mean": finite_mean(float(r["update_cos_to_grad"]) for r in step_rows),
        "state_bytes_fp32": optimizer.state_bytes(),
        "param_count": param_count(model),
        "source": task.source,
        "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
    }
    return summary, step_rows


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


def aggregate(summaries: list[dict[str, object]]) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]], dict[str, object]]:
    grouped: dict[tuple[str, str, float, float], list[dict[str, object]]] = {}
    for row in summaries:
        grouped.setdefault(
            (str(row["task"]), str(row["optimizer"]), float(row["lr"]), float(row["weight_decay"])), []
        ).append(row)

    by_config: list[dict[str, object]] = []
    for (task, optimizer, lr, wd), rows in sorted(grouped.items()):
        adamw_state = max(
            int(r["state_bytes_fp32"])
            for r in summaries
            if str(r["task"]) == task and str(r["optimizer"]) == "adamw"
        )
        state_bytes = int(rows[0]["state_bytes_fp32"])
        by_config.append(
            {
                "task": task,
                "optimizer": optimizer,
                "lr": lr,
                "weight_decay": wd,
                "n": len(rows),
                "early_loss_auc_mean": finite_mean(float(r["early_loss_auc"]) for r in rows),
                "early_loss_auc_std": finite_std(float(r["early_loss_auc"]) for r in rows),
                "final_loss_mean": finite_mean(float(r["final_loss"]) for r in rows),
                "final_loss_std": finite_std(float(r["final_loss"]) for r in rows),
                "final_acc_mean": finite_mean(float(r["final_acc"]) for r in rows),
                "final_acc_std": finite_std(float(r["final_acc"]) for r in rows),
                "wall_time_sec_mean": finite_mean(float(r["wall_time_sec"]) for r in rows),
                "grad_norm_mean": finite_mean(float(r["grad_norm_mean"]) for r in rows),
                "update_norm_mean": finite_mean(float(r["update_norm_mean"]) for r in rows),
                "update_cos_to_grad_mean": finite_mean(float(r["update_cos_to_grad_mean"]) for r in rows),
                "state_bytes_fp32": state_bytes,
                "state_saving_vs_adamw": (adamw_state - state_bytes) / max(adamw_state, 1),
                "nonfinite_count": sum(bool(r["nonfinite"]) for r in rows),
            }
        )

    by_optimizer: list[dict[str, object]] = []
    for task in sorted({str(r["task"]) for r in by_config}):
        for optimizer in sorted({str(r["optimizer"]) for r in by_config if str(r["task"]) == task}):
            candidates = [
                r
                for r in by_config
                if str(r["task"]) == task and str(r["optimizer"]) == optimizer and int(r["nonfinite_count"]) == 0
            ]
            if not candidates:
                candidates = [r for r in by_config if str(r["task"]) == task and str(r["optimizer"]) == optimizer]
            best_loss = min(candidates, key=lambda r: float(r["final_loss_mean"]))
            best_acc = max(candidates, key=lambda r: (float(r["final_acc_mean"]), -float(r["final_loss_mean"])))
            best_auc = min(candidates, key=lambda r: float(r["early_loss_auc_mean"]))
            by_optimizer.append(
                {
                    "task": task,
                    "optimizer": optimizer,
                    "best_loss_lr": best_loss["lr"],
                    "best_loss_wd": best_loss["weight_decay"],
                    "best_final_loss_mean": best_loss["final_loss_mean"],
                    "best_final_loss_std": best_loss["final_loss_std"],
                    "best_loss_final_acc_mean": best_loss["final_acc_mean"],
                    "best_acc_lr": best_acc["lr"],
                    "best_acc_wd": best_acc["weight_decay"],
                    "best_final_acc_mean": best_acc["final_acc_mean"],
                    "best_acc_final_loss_mean": best_acc["final_loss_mean"],
                    "best_auc_lr": best_auc["lr"],
                    "best_auc_wd": best_auc["weight_decay"],
                    "best_early_loss_auc_mean": best_auc["early_loss_auc_mean"],
                    "best_auc_final_loss_mean": best_auc["final_loss_mean"],
                    "best_auc_final_acc_mean": best_auc["final_acc_mean"],
                    "state_bytes_fp32": best_loss["state_bytes_fp32"],
                    "state_saving_vs_adamw": best_loss["state_saving_vs_adamw"],
                    "wall_time_sec_mean": best_loss["wall_time_sec_mean"],
                    "update_norm_mean": best_loss["update_norm_mean"],
                    "update_cos_to_grad_mean": best_loss["update_cos_to_grad_mean"],
                    "nonfinite_count": best_loss["nonfinite_count"],
                }
            )

    winners: list[dict[str, object]] = []
    for task in sorted({str(r["task"]) for r in by_config}):
        candidates = [r for r in by_config if str(r["task"]) == task and int(r["nonfinite_count"]) == 0]
        if not candidates:
            candidates = [r for r in by_config if str(r["task"]) == task]
        metric_specs = (
            ("early_loss_auc", min, "early_loss_auc_mean"),
            ("final_loss", min, "final_loss_mean"),
            ("final_acc", max, "final_acc_mean"),
        )
        for metric, selector, key in metric_specs:
            best = selector(candidates, key=lambda r: float(r[key]))
            winners.append(
                {
                    "task": task,
                    "metric": metric,
                    "winner_optimizer": best["optimizer"],
                    "winner_lr": best["lr"],
                    "winner_wd": best["weight_decay"],
                    "winner_value": best[key],
                    "winner_early_loss_auc": best["early_loss_auc_mean"],
                    "winner_final_loss": best["final_loss_mean"],
                    "winner_final_acc": best["final_acc_mean"],
                    "winner_state_bytes_fp32": best["state_bytes_fp32"],
                }
            )

    gate = assess_gate(by_optimizer)
    return by_config, by_optimizer, winners, gate


def assess_gate(by_optimizer: list[dict[str, object]]) -> dict[str, object]:
    task_rows: list[dict[str, object]] = []
    pass_count = 0
    tasks = sorted({str(r["task"]) for r in by_optimizer})
    for task in tasks:
        rows = [r for r in by_optimizer if str(r["task"]) == task]
        adamw = next((r for r in rows if str(r["optimizer"]) == "adamw"), None)
        vonly = next((r for r in rows if str(r["optimizer"]) == "vonly_adamw"), None)
        signs = [r for r in rows if str(r["optimizer"]) in SIGN_LION_OPTS]
        controls = [r for r in rows if str(r["optimizer"]) in CONTROL_OPTS]
        if adamw is None or vonly is None or not signs or not controls:
            task_rows.append({"task": task, "pass": False, "reason": "missing required comparator"})
            continue

        sign_loss = min(signs, key=lambda r: float(r["best_final_loss_mean"]))
        sign_acc = max(signs, key=lambda r: float(r["best_final_acc_mean"]))
        sign_auc = min(signs, key=lambda r: float(r["best_early_loss_auc_mean"]))
        control_loss = min(controls, key=lambda r: float(r["best_final_loss_mean"]))
        control_acc = max(controls, key=lambda r: float(r["best_final_acc_mean"]))

        adamw_loss = float(adamw["best_final_loss_mean"])
        adamw_acc = float(adamw["best_final_acc_mean"])
        adamw_auc = float(adamw["best_early_loss_auc_mean"])
        loss_gap_vs_adamw = (float(sign_loss["best_final_loss_mean"]) - adamw_loss) / max(adamw_loss, EPS)
        acc_gap_vs_adamw = float(sign_acc["best_final_acc_mean"]) - adamw_acc
        early_auc_gap_vs_adamw = (float(sign_auc["best_early_loss_auc_mean"]) - adamw_auc) / max(adamw_auc, EPS)

        best_control_loss = min(float(control_loss["best_final_loss_mean"]), float(vonly["best_final_loss_mean"]))
        best_control_acc = max(float(control_acc["best_final_acc_mean"]), float(vonly["best_final_acc_mean"]))
        sign_beats_controls = (
            float(sign_loss["best_final_loss_mean"]) <= best_control_loss
            or float(sign_acc["best_final_acc_mean"]) >= best_control_acc
        )
        state_ok = max(float(r["state_saving_vs_adamw"]) for r in signs) >= 0.49
        adamw_match = loss_gap_vs_adamw <= 0.01 or acc_gap_vs_adamw >= -0.005
        early_ok = early_auc_gap_vs_adamw <= 0.03
        task_pass = bool(adamw_match and sign_beats_controls and state_ok and early_ok)
        pass_count += int(task_pass)
        task_rows.append(
            {
                "task": task,
                "pass": task_pass,
                "adamw_match": adamw_match,
                "beats_sgd_nesterov_and_vonly": sign_beats_controls,
                "state_ok": state_ok,
                "early_ok": early_ok,
                "sign_best_loss_optimizer": sign_loss["optimizer"],
                "sign_best_loss_lr": sign_loss["best_loss_lr"],
                "sign_best_loss_wd": sign_loss["best_loss_wd"],
                "sign_best_final_loss": sign_loss["best_final_loss_mean"],
                "sign_best_acc_optimizer": sign_acc["optimizer"],
                "sign_best_final_acc": sign_acc["best_final_acc_mean"],
                "sign_best_auc_optimizer": sign_auc["optimizer"],
                "sign_best_early_auc": sign_auc["best_early_loss_auc_mean"],
                "adamw_best_final_loss": adamw_loss,
                "adamw_best_final_acc": adamw_acc,
                "adamw_best_early_auc": adamw_auc,
                "loss_gap_vs_adamw": loss_gap_vs_adamw,
                "acc_gap_vs_adamw": acc_gap_vs_adamw,
                "early_auc_gap_vs_adamw": early_auc_gap_vs_adamw,
                "best_control_or_vonly_final_loss": best_control_loss,
                "best_control_or_vonly_final_acc": best_control_acc,
            }
        )

    return {
        "recommendation": "promote" if pass_count >= 2 else "stop",
        "pass_count": pass_count,
        "required_pass_count": 2,
        "rule": (
            "Promote only if sign/Lion matches AdamW within 1% final loss or 0.5 pp accuracy "
            "on at least 2/3 tasks, beats tuned SGD/Nesterov and v-only at same/lower state, "
            "and is not worse than AdamW early AUC by more than 3%."
        ),
        "task_assessments": task_rows,
    }


def fmt(value: object, digits: int = 4) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.{digits}f}" if math.isfinite(value) else "nan"
    try:
        f = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f"{f:.{digits}f}" if math.isfinite(f) else "nan"


def markdown_table(rows: list[dict[str, object]], columns: list[tuple[str, str]], limit: int | None = None) -> str:
    shown = rows if limit is None else rows[:limit]
    if not shown:
        return "_No rows._"
    lines = [
        "| " + " | ".join(label for label, _ in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in shown:
        lines.append("| " + " | ".join(fmt(row.get(key, "")) for _, key in columns) + " |")
    return "\n".join(lines)


def top_per_task(rows: list[dict[str, object]], key: str, n: int, reverse: bool = False) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for task in sorted({str(r["task"]) for r in rows}):
        task_rows = [r for r in rows if str(r["task"]) == task]
        out.extend(sorted(task_rows, key=lambda r: float(r[key]), reverse=reverse)[:n])
    return out


def command_line_for_report(args: argparse.Namespace) -> str:
    parts = ["uv", "run", "--with", "torch", "--with", "scikit-learn", "--with", "datasets", "--with", "pillow", "--with", "numpy", "python"]
    parts.extend(sys.argv)
    return " ".join(shlex.quote(part) for part in parts)


def write_report(
    cfg: Config,
    args: argparse.Namespace,
    paths: dict[str, Path],
    summaries: list[dict[str, object]],
    by_config: list[dict[str, object]],
    by_optimizer: list[dict[str, object]],
    winners: list[dict[str, object]],
    gate: dict[str, object],
    elapsed_sec: float,
    max_rss_mb: float,
) -> None:
    cfg.report_path.parent.mkdir(parents=True, exist_ok=True)
    primary_rows = [r for r in by_config if float(r["weight_decay"]) == 0.0 and int(r["nonfinite_count"]) == 0]
    top_early = top_per_task(primary_rows, "early_loss_auc_mean", n=12)
    top_final = top_per_task(primary_rows, "final_loss_mean", n=12)
    best_relevant = [
        r
        for r in by_optimizer
        if str(r["optimizer"]) in {"adamw", "adam", "vonly_adamw", "sgd_momentum", "nesterov", "normalized_momentum", "sign_momentum", "lion_like"}
    ]
    best_relevant = sorted(best_relevant, key=lambda r: (str(r["task"]), str(r["optimizer"])))
    nonfinite_count = sum(bool(r["nonfinite"]) for r in summaries)
    total_wall = finite_mean(float(r["wall_time_sec"]) for r in summaries)
    recommendation = "PROMOTE" if gate["recommendation"] == "promote" else "STOP"
    task_pass_denominator = len(gate["task_assessments"])
    title = "C19 Sign/Lion One-State Baseline Audit"
    if cfg.smoke:
        title += " Smoke"

    lines = [
        f"# {title}",
        "",
        "## Summary",
        (
            f"Run `{cfg.run_id}` executed `{len(summaries)}` trajectories on `{','.join(cfg.tasks)}` "
            f"with seeds `{','.join(str(s) for s in cfg.seeds)}`. Gate recommendation: "
            f"**{recommendation}** (`{gate['pass_count']}/{task_pass_denominator}` task passes; "
            f"promotion requires `{gate['required_pass_count']}`). "
            f"Total script wall time was `{elapsed_sec:.2f}` sec; peak RSS was `{max_rss_mb:.1f}` MB."
        ),
        "",
        "## Artifacts",
        "",
        f"- Script: `{Path(__file__).resolve()}`",
        f"- Report: `{cfg.report_path}`",
        f"- Artifact directory: `{paths['artifact_dir']}`",
        f"- JSONL log: `{paths['log']}`",
        f"- Raw summaries: `{paths['summary_csv']}` and `{paths['summary_json']}`",
        f"- Step logs: `{paths['steps_csv']}`",
        "",
        "## Commands",
        "",
        "```bash",
        f"uv run --with torch --with scikit-learn --with datasets --with pillow --with numpy python -m py_compile {Path(__file__).resolve()}",
        command_line_for_report(args),
        "```",
        "",
        "## Method",
        "",
        f"- Model: fp32 `TinyMLP`, hidden `96` for sklearn digits and `128` for MNIST/Fashion-MNIST.",
        f"- Data: sklearn digits `{cfg.digits_train_size}/{cfg.digits_eval_size}` cap; image tasks `{cfg.image_train_size}/{cfg.image_eval_size}` cap from local HF Arrow directories.",
        f"- Horizon: digits `{cfg.digits_steps}` steps, image tasks `{cfg.image_steps}` steps, batch `{cfg.batch_size}`, eval every `{cfg.eval_every}`, early AUC through `{cfg.early_steps}` steps.",
        f"- Weight decay grid: `{','.join(str(w) for w in cfg.weight_decays)}`; WD=0 is the primary table below.",
        "- Optimizers: AdamW, Adam, v-only AdamW, SGD+momentum, Nesterov, normalized momentum, sign momentum, and Lion-like one-state sign update.",
        "- Persistent fp32 state accounting: Adam/AdamW `2 * params * 4`; one-state methods `1 * params * 4`; plain SGD `0` if enabled.",
        "",
        "## Gate Table",
        "",
        f"Rule: {gate['rule']}",
        "",
        markdown_table(
            list(gate["task_assessments"]),
            [
                ("task", "task"),
                ("pass", "pass"),
                ("match_adamw", "adamw_match"),
                ("beat_ctrl", "beats_sgd_nesterov_and_vonly"),
                ("early_ok", "early_ok"),
                ("sign_loss", "sign_best_final_loss"),
                ("adamw_loss", "adamw_best_final_loss"),
                ("loss_gap", "loss_gap_vs_adamw"),
                ("sign_acc", "sign_best_final_acc"),
                ("adamw_acc", "adamw_best_final_acc"),
                ("acc_gap", "acc_gap_vs_adamw"),
                ("early_gap", "early_auc_gap_vs_adamw"),
            ],
        ),
        "",
        "## Per-Task Winners",
        "",
        markdown_table(
            winners,
            [
                ("task", "task"),
                ("metric", "metric"),
                ("optimizer", "winner_optimizer"),
                ("lr", "winner_lr"),
                ("wd", "winner_wd"),
                ("value", "winner_value"),
                ("state_B", "winner_state_bytes_fp32"),
            ],
        ),
        "",
        "## Best Optimizer Rows",
        "",
        markdown_table(
            best_relevant,
            [
                ("task", "task"),
                ("optimizer", "optimizer"),
                ("loss_lr", "best_loss_lr"),
                ("loss_wd", "best_loss_wd"),
                ("final_loss", "best_final_loss_mean"),
                ("acc_lr", "best_acc_lr"),
                ("final_acc", "best_final_acc_mean"),
                ("auc_lr", "best_auc_lr"),
                ("early_auc", "best_early_loss_auc_mean"),
                ("state_save", "state_saving_vs_adamw"),
                ("upd_norm", "update_norm_mean"),
                ("cos_grad", "update_cos_to_grad_mean"),
            ],
        ),
        "",
        "## Primary WD=0 Top Rows By Early AUC",
        "",
        markdown_table(
            top_early,
            [
                ("task", "task"),
                ("optimizer", "optimizer"),
                ("lr", "lr"),
                ("early_auc", "early_loss_auc_mean"),
                ("final_loss", "final_loss_mean"),
                ("final_acc", "final_acc_mean"),
                ("nonfinite", "nonfinite_count"),
            ],
        ),
        "",
        "## Primary WD=0 Top Rows By Final Loss",
        "",
        markdown_table(
            top_final,
            [
                ("task", "task"),
                ("optimizer", "optimizer"),
                ("lr", "lr"),
                ("final_loss", "final_loss_mean"),
                ("final_acc", "final_acc_mean"),
                ("early_auc", "early_loss_auc_mean"),
                ("nonfinite", "nonfinite_count"),
            ],
        ),
        "",
        "## Nonfinite And Runtime",
        "",
        f"- Nonfinite trajectories: `{nonfinite_count}/{len(summaries)}`.",
        f"- Mean per-trajectory wall time: `{total_wall:.4f}` sec.",
        f"- Peak RSS: `{max_rss_mb:.1f}` MB.",
        "",
        "## Negative And Null Findings",
        "",
        (
            "- Sign/Lion-like one-state variants are treated as positive controls, not novelty. "
            "Promotion requires clearing the gate above; failing any task-level condition is a stop signal for this baseline lane."
        ),
        "",
        "## Limitations",
        "",
        "- This is a compact fast-lane CPU probe with small MLPs, short horizons, and small image subsets; it is not a convergence benchmark.",
        "- Hyperparameter grids are intentionally cheap. A method just outside the LR grid could be under-ranked.",
        "- The Lion-like variant uses one persistent momentum tensor and decoupled weight decay; it is labeled Lion-like to avoid overclaiming exact parity with every official implementation detail.",
        "- Early AUC is based on periodic evaluation points, not every step.",
    ]
    cfg.report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(cfg: Config, args: argparse.Namespace) -> None:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "artifact_dir": cfg.output_dir,
        "summary_csv": cfg.output_dir / "trajectory_summaries.csv",
        "summary_json": cfg.output_dir / "trajectory_summaries.json",
        "steps_csv": cfg.output_dir / "step_logs.csv",
        "by_config_csv": cfg.output_dir / "by_config.csv",
        "by_optimizer_csv": cfg.output_dir / "by_optimizer.csv",
        "winners_csv": cfg.output_dir / "winners.csv",
        "gate_json": cfg.output_dir / "gate.json",
        "log": cfg.output_dir / "run.jsonl",
    }
    logger = JsonlLogger(paths["log"], cfg.run_id)
    specs = make_specs(args, cfg)
    started = time.perf_counter()
    logger.write(
        "run_start",
        "setup",
        0,
        "starting",
        config={
            "tasks": cfg.tasks,
            "seeds": cfg.seeds,
            "num_specs": len(specs),
            "device": cfg.device,
            "smoke": cfg.smoke,
            "weight_decays": cfg.weight_decays,
        },
    )

    summaries: list[dict[str, object]] = []
    step_rows: list[dict[str, object]] = []
    for seed in cfg.seeds:
        for task_name in cfg.tasks:
            set_deterministic(seed, cfg.torch_threads)
            task = load_task(task_name, seed, cfg)
            model = TinyMLP(task.in_dim, task.hidden)
            base_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            batches = make_batches(task.x_train.shape[0], task.steps, cfg.batch_size, seed, 91_000 + len(task_name))
            logger.write(
                "note",
                "setup",
                0,
                "ok",
                message=f"loaded {task.name} seed {seed}",
                metrics={"train_examples": task.x_train.shape[0], "eval_examples": task.x_eval.shape[0]},
            )
            for spec in specs:
                summary, rows = run_one(seed, task, spec, base_state, batches, cfg)
                summaries.append(summary)
                step_rows.extend(rows)
                logger.write(
                    "eval",
                    "eval",
                    int(summary["steps_completed"]),
                    "ok" if not bool(summary["nonfinite"]) else "warning",
                    metrics={
                        "final_loss": summary["final_loss"],
                        "final_acc": summary["final_acc"],
                        "early_loss_auc": summary["early_loss_auc"],
                        "wall_clock_sec": summary["wall_time_sec"],
                    },
                    config={
                        "task": task.name,
                        "seed": seed,
                        "optimizer": spec.optimizer,
                        "lr": spec.lr,
                        "weight_decay": spec.weight_decay,
                    },
                )

    by_config, by_optimizer, winners, gate = aggregate(summaries)
    elapsed = time.perf_counter() - started
    max_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    write_csv(paths["summary_csv"], summaries)
    paths["summary_json"].write_text(json.dumps(summaries, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_csv(paths["steps_csv"], step_rows)
    write_csv(paths["by_config_csv"], by_config)
    write_csv(paths["by_optimizer_csv"], by_optimizer)
    write_csv(paths["winners_csv"], winners)
    paths["gate_json"].write_text(json.dumps(gate, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(cfg, args, paths, summaries, by_config, by_optimizer, winners, gate, elapsed, max_rss_mb)
    logger.write(
        "run_end",
        "done",
        0,
        "completed",
        metrics={"elapsed_sec": elapsed, "max_rss_mb": max_rss_mb},
        artifacts={k: str(v) for k, v in paths.items()},
        message=f"gate recommendation: {gate['recommendation']}",
    )


def build_config(args: argparse.Namespace) -> Config:
    run_id = args.run_id or f"C19_sign_lion_{'smoke' if args.smoke else 'full'}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    base_dir = Path("/workspace/research/cycle-sign-lion-one-state-audit/artifacts")
    output_dir = Path(args.output_dir) if args.output_dir else base_dir / run_id
    report_path = Path(args.report_path) if args.report_path else (
        Path("/workspace/research/cycle-sign-lion-one-state-audit/C19_smoke.md")
        if args.smoke
        else Path("/workspace/reports/C19_sign_lion_one_state_audit.md")
    )
    tasks = parse_csv_strings(args.tasks)
    seeds = parse_csv_ints(args.seeds)
    weight_decays = parse_csv_floats(args.weight_decays)
    if args.smoke:
        tasks = tuple(t for t in tasks if t in {"sklearn_digits", "mnist"})[:2]
        seeds = seeds[:1]
        weight_decays = (0.0,)
    return Config(
        seeds=seeds,
        tasks=tasks,
        digits_steps=args.digits_steps if not args.smoke else min(args.digits_steps, 8),
        image_steps=args.image_steps if not args.smoke else min(args.image_steps, 8),
        early_steps=args.early_steps if not args.smoke else min(args.early_steps, 4),
        batch_size=args.batch_size,
        eval_every=args.eval_every if not args.smoke else min(args.eval_every, 4),
        digits_train_size=args.digits_train_size if not args.smoke else min(args.digits_train_size, 256),
        digits_eval_size=args.digits_eval_size if not args.smoke else min(args.digits_eval_size, 128),
        image_train_size=args.image_train_size if not args.smoke else min(args.image_train_size, 256),
        image_eval_size=args.image_eval_size if not args.smoke else min(args.image_eval_size, 128),
        weight_decays=weight_decays,
        device=args.device,
        torch_threads=args.torch_threads,
        output_dir=output_dir,
        report_path=report_path,
        run_id=run_id,
        smoke=args.smoke,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--report-path", default="")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--tasks", default=",".join(DEFAULT_TASKS))
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--digits-steps", type=int, default=100)
    parser.add_argument("--image-steps", type=int, default=80)
    parser.add_argument("--early-steps", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--digits-train-size", type=int, default=1400)
    parser.add_argument("--digits-eval-size", type=int, default=360)
    parser.add_argument("--image-train-size", type=int, default=2048)
    parser.add_argument("--image-eval-size", type=int, default=512)
    parser.add_argument("--weight-decays", default="0.0,0.01")
    parser.add_argument("--adam-lrs", default="0.0003,0.001,0.003,0.01,0.03")
    parser.add_argument("--vonly-lrs", default="0.0003,0.001,0.003,0.01,0.03")
    parser.add_argument("--sign-lrs", default="0.0003,0.001,0.003,0.01,0.03")
    parser.add_argument("--sgd-lrs", default="0.03,0.1,0.3")
    parser.add_argument("--normalized-lrs", default="0.03,0.1,0.3")
    parser.add_argument("--include-sgd", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = build_config(args)
    run(cfg, args)


if __name__ == "__main__":
    main()
