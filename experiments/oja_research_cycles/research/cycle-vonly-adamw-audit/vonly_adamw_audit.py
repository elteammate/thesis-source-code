#!/usr/bin/env python3
"""C12 cheap audit: no-first-moment AdamW transport across small cached tasks."""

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
TASKS = ("mnist", "fashion_mnist", "sklearn_digits")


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
    source: str


@dataclass(frozen=True)
class OptimizerSpec:
    optimizer: str
    lr: float
    beta1: float
    beta2: float
    weight_decay: float
    nesterov: bool = False

    @property
    def key(self) -> str:
        return f"{self.optimizer}_lr{self.lr:g}"


@dataclass(frozen=True)
class Config:
    seeds: tuple[int, ...]
    steps: int
    early_steps: int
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
    log_every: int


class ProbeOptimizer:
    def __init__(self, params: Iterable[nn.Parameter], spec: OptimizerSpec) -> None:
        self.params = [p for p in params if p.requires_grad]
        self.spec = spec
        self.step_idx = 0
        self.m = [torch.zeros_like(p) for p in self.params] if self.uses_m else []
        self.v = [torch.zeros_like(p) for p in self.params] if self.uses_v else []

    @property
    def uses_m(self) -> bool:
        return self.spec.optimizer in {
            "adamw",
            "adam_coupled",
            "momentum_only_adamw",
            "sgd_momentum",
            "nesterov",
            "lion_sign",
        }

    @property
    def uses_v(self) -> bool:
        return self.spec.optimizer in {"adamw", "adam_coupled", "no_first_moment_adamw"}

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.params:
            p.grad = None if set_to_none else torch.zeros_like(p)

    def state_elements(self) -> int:
        return int(sum(t.numel() for t in self.m) + sum(t.numel() for t in self.v))

    @torch.no_grad()
    def step(self) -> None:
        self.step_idx += 1
        opt = self.spec.optimizer
        b1 = self.spec.beta1
        b2 = self.spec.beta2
        lr = self.spec.lr
        wd = self.spec.weight_decay
        m_i = 0
        v_i = 0
        for p in self.params:
            if p.grad is None:
                if opt in {"adamw", "momentum_only_adamw", "no_first_moment_adamw", "lion_sign"} and wd:
                    p.mul_(1.0 - lr * wd)
                continue
            grad = p.grad
            if opt in {"adam_coupled", "sgd_momentum", "nesterov"} and wd:
                grad = grad.add(p, alpha=wd)
            if opt in {"adamw", "momentum_only_adamw", "no_first_moment_adamw", "lion_sign"} and wd:
                p.mul_(1.0 - lr * wd)

            if opt in {"adamw", "adam_coupled"}:
                m = self.m[m_i]
                v = self.v[v_i]
                m.mul_(b1).add_(grad, alpha=1.0 - b1)
                v.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
                m_hat = m / max(1.0 - b1**self.step_idx, EPS)
                v_hat = v / max(1.0 - b2**self.step_idx, EPS)
                p.addcdiv_(m_hat, v_hat.sqrt().add_(1.0e-8), value=-lr)
                m_i += 1
                v_i += 1
            elif opt == "no_first_moment_adamw":
                v = self.v[v_i]
                v.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
                v_hat = v / max(1.0 - b2**self.step_idx, EPS)
                p.addcdiv_(grad, v_hat.sqrt().add_(1.0e-8), value=-lr)
                v_i += 1
            elif opt == "momentum_only_adamw":
                m = self.m[m_i]
                m.mul_(b1).add_(grad, alpha=1.0 - b1)
                m_hat = m / max(1.0 - b1**self.step_idx, EPS)
                p.add_(m_hat, alpha=-lr)
                m_i += 1
            elif opt in {"sgd_momentum", "nesterov"}:
                m = self.m[m_i]
                m.mul_(b1).add_(grad)
                direction = grad.add(m, alpha=b1) if opt == "nesterov" else m
                p.add_(direction, alpha=-lr)
                m_i += 1
            elif opt == "lion_sign":
                m = self.m[m_i]
                update = m.mul(b1).add(grad, alpha=1.0 - b1)
                p.add_(update.sign(), alpha=-lr)
                m.mul_(b2).add_(grad, alpha=1.0 - b2)
                m_i += 1
            else:
                raise ValueError(f"unknown optimizer: {opt}")


def parse_seeds(text: str) -> tuple[int, ...]:
    seeds = tuple(int(part.strip()) for part in text.split(",") if part.strip())
    if not seeds:
        raise ValueError("at least one seed is required")
    return seeds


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
        "sklearn_digits",
        64,
        96,
        x[train_idx],
        y[train_idx],
        x[eval_idx],
        y[eval_idx],
        "sklearn.datasets.load_digits",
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
    return TaskData(name, 28 * 28, 128, x_train, y_train, x_eval, y_eval, f"datasets.load_from_disk({path})")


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
    losses: list[float] = []
    correct = 0
    total = 0
    with torch.no_grad():
        for start in range(0, x.shape[0], batch_size):
            xb = x[start : start + batch_size]
            yb = y[start : start + batch_size]
            logits = model(xb)
            loss = F.cross_entropy(logits, yb, reduction="sum")
            losses.append(float(loss.item()))
            correct += int((logits.argmax(dim=1) == yb).sum().item())
            total += int(yb.numel())
    return float(sum(losses) / max(total, 1)), float(correct / max(total, 1))


def vector_from_params(model: nn.Module) -> torch.Tensor:
    return parameters_to_vector([p.detach() for p in model.parameters()]).detach().clone()


def grad_vector(model: nn.Module) -> torch.Tensor:
    grads = [torch.zeros_like(p) if p.grad is None else p.grad.detach() for p in model.parameters()]
    return parameters_to_vector(grads).detach().clone()


def make_specs() -> list[OptimizerSpec]:
    specs: list[OptimizerSpec] = []
    for opt in ("adamw", "adam_coupled", "no_first_moment_adamw"):
        for lr in (0.001, 0.003, 0.01):
            specs.append(OptimizerSpec(opt, lr, beta1=0.9, beta2=0.999, weight_decay=0.01))
    for lr in (0.003, 0.01, 0.03):
        specs.append(OptimizerSpec("momentum_only_adamw", lr, beta1=0.9, beta2=0.999, weight_decay=0.01))
    for opt in ("sgd_momentum", "nesterov"):
        for lr in (0.03, 0.1, 0.3):
            specs.append(OptimizerSpec(opt, lr, beta1=0.9, beta2=0.999, weight_decay=0.01, nesterov=(opt == "nesterov")))
    for lr in (0.0003, 0.001, 0.003):
        specs.append(OptimizerSpec("lion_sign", lr, beta1=0.9, beta2=0.99, weight_decay=0.01))
    return specs


def param_elements(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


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

    rows: list[dict[str, object]] = []
    curve: list[tuple[int, float]] = []
    nonfinite = False
    started = time.perf_counter()
    initial_loss, initial_acc = evaluate(model, x_eval, y_eval)
    curve.append((0, initial_loss))
    last_eval_loss = initial_loss
    last_eval_acc = initial_acc
    grad_norm = float("nan")
    update_norm = float("nan")
    update_cos_to_grad = float("nan")

    for step in range(1, cfg.steps + 1):
        idx = batches[step - 1].to(device)
        xb = x_train[idx]
        yb = y_train[idx]
        optimizer.zero_grad(set_to_none=True)
        model.train()
        logits = model(xb)
        train_loss = F.cross_entropy(logits, yb)
        if not torch.isfinite(train_loss):
            nonfinite = True
            break
        train_loss.backward()
        grad = grad_vector(model)
        grad_norm = float(torch.linalg.vector_norm(grad).item())
        before = vector_from_params(model)
        optimizer.step()
        after = vector_from_params(model)
        update = before - after
        update_norm = float(torch.linalg.vector_norm(update).item())
        update_cos_to_grad = cosine(update, grad)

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
                "lr": spec.lr,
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
    elems = optimizer.state_elements()
    summary = {
        "task": task.name,
        "seed": seed,
        "optimizer": spec.optimizer,
        "lr": spec.lr,
        "beta1": spec.beta1,
        "beta2": spec.beta2,
        "weight_decay": spec.weight_decay,
        "initial_loss": initial_loss,
        "initial_acc": initial_acc,
        "early_loss_auc": auc_mean(curve, cfg.early_steps),
        "full_loss_auc": auc_mean(curve, cfg.steps),
        "final_loss": final_loss,
        "final_acc": final_acc,
        "steps_completed": len(rows),
        "wall_time_sec": elapsed,
        "nonfinite": bool(nonfinite or not math.isfinite(final_loss)),
        "grad_norm_mean": finite_mean(float(r["grad_norm"]) for r in rows),
        "update_norm_mean": finite_mean(float(r["update_norm"]) for r in rows),
        "update_cos_to_grad_mean": finite_mean(float(r["update_cos_to_grad"]) for r in rows),
        "state_elements_fp32_tensors": elems,
        "state_bytes_fp32_tensors": elems * 4,
        "param_elements": param_elements(model),
        "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
    }
    return summary, rows


def aggregate(summaries: list[dict[str, object]]) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, object]]:
    grouped: dict[tuple[str, str, float], list[dict[str, object]]] = {}
    for row in summaries:
        grouped.setdefault((str(row["task"]), str(row["optimizer"]), float(row["lr"])), []).append(row)

    by_config: list[dict[str, object]] = []
    for (task, optimizer, lr), rows in sorted(grouped.items()):
        by_config.append(
            {
                "task": task,
                "optimizer": optimizer,
                "lr": lr,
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
                "state_elements_fp32_tensors": int(rows[0]["state_elements_fp32_tensors"]),
                "state_bytes_fp32_tensors": int(rows[0]["state_bytes_fp32_tensors"]),
                "param_elements": int(rows[0]["param_elements"]),
                "nonfinite_count": sum(bool(r["nonfinite"]) for r in rows),
            }
        )

    best_rows: list[dict[str, object]] = []
    for task in sorted({str(r["task"]) for r in by_config}):
        adamw_candidates = [
            r for r in by_config if r["task"] == task and r["optimizer"] == "adamw" and int(r["nonfinite_count"]) == 0
        ]
        full_state = max((int(r["state_elements_fp32_tensors"]) for r in adamw_candidates), default=0)
        for optimizer in sorted({str(r["optimizer"]) for r in by_config if r["task"] == task}):
            candidates = [
                r for r in by_config if r["task"] == task and r["optimizer"] == optimizer and int(r["nonfinite_count"]) == 0
            ]
            if not candidates:
                candidates = [r for r in by_config if r["task"] == task and r["optimizer"] == optimizer]
            best_loss = min(candidates, key=lambda r: float(r["final_loss_mean"]))
            best_auc = min(candidates, key=lambda r: float(r["early_loss_auc_mean"]))
            best_acc = max(candidates, key=lambda r: (float(r["final_acc_mean"]), -float(r["final_loss_mean"])))
            state = int(best_loss["state_elements_fp32_tensors"])
            best_rows.append(
                {
                    "task": task,
                    "optimizer": optimizer,
                    "best_loss_lr": best_loss["lr"],
                    "best_final_loss_mean": best_loss["final_loss_mean"],
                    "best_final_loss_std": best_loss["final_loss_std"],
                    "best_final_acc_mean": best_loss["final_acc_mean"],
                    "best_loss_early_auc_mean": best_loss["early_loss_auc_mean"],
                    "best_acc_lr": best_acc["lr"],
                    "best_acc_final_acc_mean": best_acc["final_acc_mean"],
                    "best_acc_final_loss_mean": best_acc["final_loss_mean"],
                    "best_acc_early_loss_auc_mean": best_acc["early_loss_auc_mean"],
                    "best_auc_lr": best_auc["lr"],
                    "best_early_loss_auc_mean": best_auc["early_loss_auc_mean"],
                    "best_auc_final_loss_mean": best_auc["final_loss_mean"],
                    "best_auc_final_acc_mean": best_auc["final_acc_mean"],
                    "state_elements_fp32_tensors": state,
                    "state_bytes_fp32_tensors": int(best_loss["state_bytes_fp32_tensors"]),
                    "state_saving_vs_adamw": (full_state - state) / max(full_state, 1),
                    "wall_time_sec_mean": best_loss["wall_time_sec_mean"],
                    "update_norm_mean": best_loss["update_norm_mean"],
                    "update_cos_to_grad_mean": best_loss["update_cos_to_grad_mean"],
                    "nonfinite_count": best_loss["nonfinite_count"],
                }
            )

    gate_tasks: list[dict[str, object]] = []
    simple_controls = {"momentum_only_adamw", "sgd_momentum", "nesterov", "lion_sign"}
    pass_count = 0
    for task in sorted({str(r["task"]) for r in best_rows}):
        adamw = next((r for r in best_rows if r["task"] == task and r["optimizer"] == "adamw"), None)
        vonly = next((r for r in best_rows if r["task"] == task and r["optimizer"] == "no_first_moment_adamw"), None)
        controls = [r for r in best_rows if r["task"] == task and r["optimizer"] in simple_controls]
        if adamw is None or vonly is None:
            gate_tasks.append({"task": task, "pass": False, "reason": "missing AdamW or no-first-moment row"})
            continue
        best_control_loss = min(float(r["best_final_loss_mean"]) for r in controls) if controls else float("inf")
        best_control_acc = max(float(r["best_acc_final_acc_mean"]) for r in controls) if controls else float("-inf")
        loss_gap_vs_adamw = (float(vonly["best_final_loss_mean"]) - float(adamw["best_final_loss_mean"])) / max(
            float(adamw["best_final_loss_mean"]), EPS
        )
        acc_gap_vs_adamw = float(vonly["best_acc_final_acc_mean"]) - float(adamw["best_acc_final_acc_mean"])
        loss_gap_vs_control = (float(vonly["best_final_loss_mean"]) - best_control_loss) / max(best_control_loss, EPS)
        acc_gap_vs_control = float(vonly["best_acc_final_acc_mean"]) - best_control_acc
        state_ok = float(vonly["state_saving_vs_adamw"]) >= 0.40
        adamw_match = loss_gap_vs_adamw <= 0.01 or acc_gap_vs_adamw >= -0.005
        control_match = loss_gap_vs_control <= 0.01 or acc_gap_vs_control >= -0.005
        task_pass = bool(state_ok and adamw_match and control_match)
        pass_count += int(task_pass)
        gate_tasks.append(
            {
                "task": task,
                "pass": task_pass,
                "state_ok": state_ok,
                "adamw_match": adamw_match,
                "control_match": control_match,
                "state_saving_vs_adamw": vonly["state_saving_vs_adamw"],
                "loss_gap_vs_adamw": loss_gap_vs_adamw,
                "acc_gap_vs_adamw": acc_gap_vs_adamw,
                "best_simple_control_loss": best_control_loss,
                "best_simple_control_acc": best_control_acc,
                "loss_gap_vs_best_simple_control": loss_gap_vs_control,
                "acc_gap_vs_best_simple_control": acc_gap_vs_control,
                "vonly_loss_lr": vonly["best_loss_lr"],
                "vonly_acc_lr": vonly["best_acc_lr"],
                "adamw_loss_lr": adamw["best_loss_lr"],
                "adamw_acc_lr": adamw["best_acc_lr"],
            }
        )

    gate = {
        "recommendation": "promote" if pass_count >= 2 else "stop",
        "pass_count": pass_count,
        "required_pass_count": 2,
        "rule": "promote only if no-first-moment AdamW matches AdamW within 1% final loss or 0.5 pp accuracy, saves >=40% state, and does not lose to simple momentum/sign controls on at least two tasks",
        "task_assessments": gate_tasks,
    }
    return by_config, best_rows, gate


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
    best_rows: list[dict[str, object]],
    by_config: list[dict[str, object]],
    skipped: list[dict[str, object]],
    commands: list[str],
    artifact_paths: dict[str, Path],
) -> None:
    lines: list[str] = []
    lines.append("# C12 v-only AdamW audit")
    lines.append("")
    lines.append("## Summary")
    lines.append(
        f"Run ID: `{cfg.run_id}`. Recommendation: **{summary['gate']['recommendation']}**. "
        f"Pass count `{summary['gate']['pass_count']}` / `{summary['gate']['required_pass_count']}` tasks."
    )
    lines.append("")
    lines.append("## Method")
    lines.append(
        f"- Tasks: sklearn digits plus cached `/data/vision/mnist` and `/data/vision/fashion_mnist` via `datasets.load_from_disk`."
    )
    lines.append(
        f"- Seeds: `{','.join(str(s) for s in cfg.seeds)}`; steps `{cfg.steps}`; early AUC through step `{cfg.early_steps}`; eval every `{cfg.eval_every}`; batch `{cfg.batch_size}`."
    )
    lines.append(
        "- Optimizers: AdamW, coupled Adam, no-first-moment AdamW, momentum-only AdamW, SGD+momentum, Nesterov, Lion-like sign momentum."
    )
    lines.append(
        "- State accounting: persistent fp32 optimizer tensor buffers only; parameters and scalar step counters are excluded."
    )
    lines.append(
        f"- Device: `{cfg.device}`; torch threads `{cfg.torch_threads}`; wall time `{fmt_float(summary['elapsed_sec'], 2)}` sec; max RSS `{fmt_float(summary['max_rss_mb'], 1)}` MB."
    )
    lines.append("")
    lines.append("## Commands")
    lines.append("```bash")
    lines.extend(commands)
    lines.append("```")
    lines.append("")
    lines.append("## Artifacts")
    for label, path in artifact_paths.items():
        size = path.stat().st_size if path.exists() else 0
        lines.append(f"- {label}: `{path}` ({size} bytes)")
    lines.append("")
    lines.append("## Best By Task And Optimizer")
    lines.append(
        "| task | optimizer | loss lr | early AUC | final loss | acc lr | best acc | state elems | state bytes | state saving vs AdamW | update norm | cos-to-grad | nonfinite |"
    )
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in best_rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["task"]),
                    str(row["optimizer"]),
                    fmt_float(row["best_loss_lr"], 4),
                    fmt_float(row["best_loss_early_auc_mean"], 4),
                    fmt_float(row["best_final_loss_mean"], 4),
                    fmt_float(row["best_acc_lr"], 4),
                    fmt_float(row["best_acc_final_acc_mean"], 4),
                    str(row["state_elements_fp32_tensors"]),
                    str(row["state_bytes_fp32_tensors"]),
                    fmt_float(row["state_saving_vs_adamw"], 4),
                    fmt_float(row["update_norm_mean"], 4),
                    fmt_float(row["update_cos_to_grad_mean"], 4),
                    str(row["nonfinite_count"]),
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append("## Gate Assessment")
    lines.append("```json")
    lines.append(json.dumps(summary["gate"], indent=2, sort_keys=True))
    lines.append("```")
    lines.append("")
    lines.append("## Config Means")
    lines.append("| task | optimizer | lr | n | early AUC | final loss | final acc | wall sec | upd norm | cos grad | nonfinite |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in by_config:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["task"]),
                    str(row["optimizer"]),
                    fmt_float(row["lr"], 4),
                    str(row["n"]),
                    fmt_float(row["early_loss_auc_mean"], 4),
                    fmt_float(row["final_loss_mean"], 4),
                    fmt_float(row["final_acc_mean"], 4),
                    fmt_float(row["wall_time_sec_mean"], 4),
                    fmt_float(row["update_norm_mean"], 4),
                    fmt_float(row["update_cos_to_grad_mean"], 4),
                    str(row["nonfinite_count"]),
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append("## Skipped Or Failed Tasks")
    if skipped:
        for item in skipped:
            lines.append(f"- {item['task']} seed {item['seed']}: {item['reason']}")
    else:
        lines.append("- None.")
    lines.append("")
    lines.append("## Recommendation And Limitations")
    if summary["gate"]["recommendation"] == "promote":
        lines.append(
            "Promote only to a larger confirmation run with more seeds and stronger models; this probe is still a small CPU audit."
        )
    else:
        lines.append(
            "Stop under the requested gate unless a manager wants a separate hyperparameter search; the result did not satisfy the two-task promotion rule."
        )
    lines.append(
        "- Learning-rate grids are compact and not equally exhaustive across optimizer families."
    )
    lines.append(
        "- Results are few-step small-model evidence, not convergence evidence or large-scale optimizer validation."
    )
    lines.append("- CUDA was not required; GPU memory is reported as zero when CPU is used.")
    lines.append("")
    cfg.report_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(cfg: Config, commands: list[str]) -> dict[str, object]:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = cfg.output_dir / f"{cfg.run_id}.jsonl"
    logger = JsonlLogger(log_path, cfg.run_id)
    logger.write(
        "run_start",
        "setup",
        0,
        "starting",
        config={
            "seeds": list(cfg.seeds),
            "steps": cfg.steps,
            "early_steps": cfg.early_steps,
            "batch_size": cfg.batch_size,
            "device": cfg.device,
            "torch_threads": cfg.torch_threads,
            "tasks": TASKS,
        },
    )
    started = time.perf_counter()
    specs = make_specs()
    summaries: list[dict[str, object]] = []
    step_rows: list[dict[str, object]] = []
    skipped: list[dict[str, object]] = []
    task_sources: dict[str, str] = {}

    for seed in cfg.seeds:
        for task_name in TASKS:
            try:
                task = load_task(task_name, seed, cfg)
                task_sources[task.name] = task.source
            except Exception as exc:
                reason = f"{type(exc).__name__}: {exc}"
                skipped.append({"task": task_name, "seed": seed, "reason": reason})
                logger.write("error", "setup", 0, "error", message=f"{task_name} seed {seed}: {reason}")
                continue
            set_deterministic(seed, cfg.torch_threads)
            base_model = TinyMLP(task.in_dim, task.hidden)
            base_state = {k: v.detach().clone() for k, v in base_model.state_dict().items()}
            batches = make_batches(task.x_train.shape[0], cfg.steps, cfg.batch_size, seed, 23_023)
            for spec in specs:
                try:
                    summary, rows = run_one(seed, task, spec, base_state, batches, cfg)
                except Exception as exc:
                    reason = f"{type(exc).__name__}: {exc}"
                    skipped.append({"task": task.name, "seed": seed, "optimizer": spec.key, "reason": reason})
                    logger.write("error", "train", 0, "error", message=f"{task.name} seed {seed} {spec.key}: {reason}")
                    continue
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
                        "lr": spec.lr,
                        "early_loss_auc": summary["early_loss_auc"],
                        "final_loss": summary["final_loss"],
                        "final_acc": summary["final_acc"],
                        "state_bytes_fp32_tensors": summary["state_bytes_fp32_tensors"],
                        "wall_time_sec": summary["wall_time_sec"],
                    },
                )

    by_config, best_rows, gate = aggregate(summaries)
    elapsed = time.perf_counter() - started
    max_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    if torch.cuda.is_available() and cfg.device.startswith("cuda"):
        max_cuda_gb = torch.cuda.max_memory_allocated() / (1024.0**3)
    else:
        max_cuda_gb = 0.0
    artifact_paths = {
        "summary_json": cfg.output_dir / f"{cfg.run_id}_summary.json",
        "best_csv": cfg.output_dir / f"{cfg.run_id}_best.csv",
        "config_csv": cfg.output_dir / f"{cfg.run_id}_config.csv",
        "seed_csv": cfg.output_dir / f"{cfg.run_id}_seed.csv",
        "steps_csv": cfg.output_dir / f"{cfg.run_id}_steps.csv",
        "jsonl_log": log_path,
    }
    summary_obj: dict[str, object] = {
        "run_id": cfg.run_id,
        "elapsed_sec": elapsed,
        "device": cfg.device,
        "max_rss_mb": max_rss_mb,
        "max_cuda_memory_gb": max_cuda_gb,
        "task_sources": task_sources,
        "seeds": list(cfg.seeds),
        "steps": cfg.steps,
        "early_steps": cfg.early_steps,
        "batch_size": cfg.batch_size,
        "nonfinite_count": sum(bool(r["nonfinite"]) for r in summaries),
        "skipped": skipped,
        "gate": gate,
        "artifacts": {k: str(v) for k, v in artifact_paths.items()},
    }
    artifact_paths["summary_json"].write_text(json.dumps(summary_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_csv(artifact_paths["best_csv"], best_rows)
    write_csv(artifact_paths["config_csv"], by_config)
    write_csv(artifact_paths["seed_csv"], summaries)
    write_csv(artifact_paths["steps_csv"], step_rows)
    write_report(cfg, summary_obj, best_rows, by_config, skipped, commands, artifact_paths)
    logger.write(
        "run_end",
        "done",
        cfg.steps,
        "completed",
        metrics={
            "elapsed_sec": elapsed,
            "max_rss_mb": max_rss_mb,
            "max_cuda_memory_gb": max_cuda_gb,
            "nonfinite_count": summary_obj["nonfinite_count"],
        },
        artifacts={k: str(v) for k, v in artifact_paths.items()},
        message=f"recommendation={gate['recommendation']}",
    )
    return summary_obj


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="0,1")
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--early-steps", type=int, default=30)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--digits-train-size", type=int, default=1400)
    parser.add_argument("--digits-eval-size", type=int, default=360)
    parser.add_argument("--image-train-size", type=int, default=2048)
    parser.add_argument("--image-eval-size", type=int, default=512)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=Path("/workspace/research/cycle-vonly-adamw-audit/artifacts"))
    parser.add_argument("--report-path", type=Path, default=Path("/workspace/reports/C12_vonly_adamw_audit.md"))
    parser.add_argument("--run-id", default=f"C12_vonly_adamw_audit_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}")
    parser.add_argument("--log-every", type=int, default=40)
    args = parser.parse_args()

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
    cfg = Config(
        seeds=parse_seeds(args.seeds),
        steps=args.steps,
        early_steps=args.early_steps,
        eval_every=args.eval_every,
        batch_size=args.batch_size,
        digits_train_size=args.digits_train_size,
        digits_eval_size=args.digits_eval_size,
        image_train_size=args.image_train_size,
        image_eval_size=args.image_eval_size,
        device=args.device,
        torch_threads=args.torch_threads,
        output_dir=args.output_dir / args.run_id,
        report_path=args.report_path,
        run_id=args.run_id,
        log_every=args.log_every,
    )
    command = "uv run --with torch --with scikit-learn --with numpy --with datasets python " + shlex.join(
        [str(Path(__file__).resolve())] + sys.argv[1:]
    )
    summary = run(cfg, [command])
    print(json.dumps({"run_id": cfg.run_id, "recommendation": summary["gate"]["recommendation"], "report": str(cfg.report_path)}, sort_keys=True))


if __name__ == "__main__":
    main()
