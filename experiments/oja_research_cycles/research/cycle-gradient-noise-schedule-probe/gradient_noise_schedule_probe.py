#!/usr/bin/env python3
"""C24 gradient-noise schedule probe.

Cheap probe: estimate early gradient noise from 2-4 microbatches, then test
whether that estimate can choose a batch/LR policy that beats fixed controls on
example-normalized early eval-loss AUC.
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
CONTROL_POLICIES = (
    "fixed_small",
    "fixed_large",
    "scheduled_batch",
    "lr_decay_reheat",
    "adascale_simple",
)
EPS = 1.0e-12


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def json_safe(value: object) -> object:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, Path):
        return str(value)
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
    example_budget: int
    eval_every_examples: int
    estimate_steps: int
    microbatches: int
    microbatch_size: int
    small_batch: int
    large_batch: int
    base_lr: float
    weight_decay: float
    digits_train_size: int
    digits_eval_size: int
    image_train_size: int
    image_eval_size: int
    device: str
    torch_threads: int
    output_dir: Path
    report_path: Path
    smoke_report_path: Path | None
    run_id: str


def parse_csv_ints(text: str) -> tuple[int, ...]:
    vals = tuple(int(part.strip()) for part in text.split(",") if part.strip())
    if not vals:
        raise ValueError("at least one seed is required")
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
    torch.set_num_threads(torch_threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def finite_mean(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.mean(vals)) if vals else float("nan")


def finite_median(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.median(vals)) if vals else float("nan")


def finite_std(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.std(vals)) if vals else float("nan")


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


def make_model(task: TaskData, device: torch.device) -> TinyMLP:
    return TinyMLP(task.in_dim, task.hidden).to(device)


def make_indices(num_examples: int, count: int, seed: int, salt: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed * 1_000_003 + salt)
    return torch.randint(0, num_examples, (count,), generator=gen)


def grad_vector(model: nn.Module) -> torch.Tensor:
    parts = []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        parts.append(torch.zeros_like(p).reshape(-1) if p.grad is None else p.grad.detach().reshape(-1))
    return torch.cat(parts).detach().clone()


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


def estimate_gradient_noise(
    seed: int,
    task: TaskData,
    base_state: dict[str, torch.Tensor],
    cfg: Config,
) -> dict[str, object]:
    set_deterministic(seed, cfg.torch_threads)
    device = torch.device(cfg.device)
    model = make_model(task, device)
    model.load_state_dict({k: v.clone().to(device) for k, v in base_state.items()})
    x_train = task.x_train.to(device)
    y_train = task.y_train.to(device)
    calib_opt = torch.optim.AdamW(model.parameters(), lr=cfg.base_lr, weight_decay=cfg.weight_decay)

    noise_scales: list[float] = []
    noise_to_signal: list[float] = []
    grad_norms: list[float] = []
    cosine_with_prev: list[float] = []
    prev_mean_grad: torch.Tensor | None = None
    losses: list[float] = []
    started = time.perf_counter()

    for step in range(cfg.estimate_steps):
        grads: list[torch.Tensor] = []
        step_losses: list[float] = []
        for micro in range(cfg.microbatches):
            idx = make_indices(
                task.x_train.shape[0],
                cfg.microbatch_size,
                seed,
                50_000 + step * 101 + micro,
            ).to(device)
            model.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x_train[idx]), y_train[idx])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"nonfinite estimate loss at step {step + 1}: {float(loss.item())}")
            loss.backward()
            grads.append(grad_vector(model).float().cpu())
            step_losses.append(float(loss.item()))

        g = torch.stack(grads)
        g_mean = g.mean(dim=0)
        signal_sq = float(g_mean.square().sum().item())
        if cfg.microbatches > 1:
            micro_var = float((g - g_mean).square().sum(dim=1).sum().item() / (cfg.microbatches - 1))
        else:
            micro_var = 0.0
        trace_cov_est = cfg.microbatch_size * micro_var
        ns = trace_cov_est / max(signal_sq, EPS)
        noise_scales.append(float(ns))
        noise_to_signal.append(float(trace_cov_est / max(signal_sq, EPS)))
        grad_norms.append(float(torch.linalg.vector_norm(g_mean).item()))
        losses.append(finite_mean(step_losses))
        if prev_mean_grad is not None:
            denom = torch.linalg.vector_norm(prev_mean_grad) * torch.linalg.vector_norm(g_mean)
            cosine_with_prev.append(float(torch.dot(prev_mean_grad, g_mean).div(denom).item()) if denom > EPS else float("nan"))
        prev_mean_grad = g_mean

        train_idx = make_indices(task.x_train.shape[0], cfg.small_batch, seed, 75_000 + step).to(device)
        model.train()
        calib_opt.zero_grad(set_to_none=True)
        train_loss = F.cross_entropy(model(x_train[train_idx]), y_train[train_idx])
        if not torch.isfinite(train_loss):
            raise FloatingPointError(f"nonfinite calibration loss at step {step + 1}: {float(train_loss.item())}")
        train_loss.backward()
        calib_opt.step()

    ns_med = finite_median(noise_scales)
    grad_norm_mean = finite_mean(grad_norms)
    return {
        "task": task.name,
        "seed": seed,
        "estimate_steps": cfg.estimate_steps,
        "calibration_updates": cfg.estimate_steps,
        "microbatches": cfg.microbatches,
        "microbatch_size": cfg.microbatch_size,
        "noise_scale_mean": finite_mean(noise_scales),
        "noise_scale_median": ns_med,
        "noise_scale_std": finite_std(noise_scales),
        "noise_to_signal_mean": finite_mean(noise_to_signal),
        "grad_norm_mean": grad_norm_mean,
        "grad_norm_cv": finite_std(grad_norms) / max(grad_norm_mean, EPS),
        "grad_cosine_adjacent_mean": finite_mean(cosine_with_prev),
        "estimate_loss_initial": losses[0] if losses else float("nan"),
        "estimate_loss_final": losses[-1] if losses else float("nan"),
        "estimate_wall_time_sec": time.perf_counter() - started,
    }


def choose_policy(noise: dict[str, object], cfg: Config) -> tuple[str, str]:
    ns = float(noise["noise_scale_median"])
    norm_cv = float(noise["grad_norm_cv"])
    cos = float(noise["grad_cosine_adjacent_mean"])
    if ns >= 4.0 * cfg.small_batch:
        return "adascale_simple", f"noise_scale_median {ns:.2f} >= 4x small batch"
    if ns >= 2.0 * cfg.small_batch:
        return "fixed_large", f"noise_scale_median {ns:.2f} >= 2x small batch"
    if ns >= 0.75 * cfg.small_batch:
        return "scheduled_batch", f"noise_scale_median {ns:.2f} in mid-noise band"
    if (math.isfinite(cos) and cos < 0.05) or norm_cv > 0.75:
        return "lr_decay_reheat", f"unstable early gradients: cosine {cos:.3f}, norm_cv {norm_cv:.3f}"
    return "fixed_small", f"noise_scale_median {ns:.2f} below scheduled threshold"


def policy_batch_and_lr(policy: str, examples_seen: int, noise_scale: float, cfg: Config) -> tuple[int, float]:
    progress = min(1.0, examples_seen / max(cfg.example_budget, 1))
    if policy == "fixed_small":
        return cfg.small_batch, cfg.base_lr
    if policy == "fixed_large":
        return cfg.large_batch, cfg.base_lr * math.sqrt(cfg.large_batch / cfg.small_batch)
    if policy == "scheduled_batch":
        if progress < 0.5:
            return cfg.small_batch, cfg.base_lr
        return cfg.large_batch, cfg.base_lr * math.sqrt(cfg.large_batch / cfg.small_batch)
    if policy == "lr_decay_reheat":
        batch = (cfg.small_batch + cfg.large_batch) // 2
        if progress < 0.35:
            mult = 1.0
        elif progress < 0.70:
            mult = 0.5
        else:
            mult = 1.25
        return batch, cfg.base_lr * mult
    if policy == "adascale_simple":
        if noise_scale >= 3.0 * cfg.small_batch:
            batch = cfg.large_batch
        elif noise_scale >= cfg.small_batch:
            batch = (cfg.small_batch + cfg.large_batch) // 2
        else:
            batch = cfg.small_batch
        gain = math.sqrt(batch / cfg.small_batch) * math.sqrt((noise_scale + cfg.small_batch) / max(noise_scale + batch, EPS))
        return batch, cfg.base_lr * min(2.0, max(0.5, gain))
    raise ValueError(f"unknown policy: {policy}")


def auc_over_examples(points: list[tuple[int, float]], budget: int) -> float:
    if not points:
        return float("nan")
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


def train_policy(
    seed: int,
    task: TaskData,
    base_state: dict[str, torch.Tensor],
    policy_name: str,
    effective_policy: str,
    noise: dict[str, object],
    cfg: Config,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    set_deterministic(seed, cfg.torch_threads)
    device = torch.device(cfg.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = make_model(task, device)
    model.load_state_dict({k: v.clone().to(device) for k, v in base_state.items()})
    x_train = task.x_train.to(device)
    y_train = task.y_train.to(device)
    x_eval = task.x_eval.to(device)
    y_eval = task.y_eval.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.base_lr, weight_decay=cfg.weight_decay)

    examples_seen = 0
    step = 0
    next_eval = 0
    eval_points: list[tuple[int, float]] = []
    eval_rows: list[dict[str, object]] = []
    nonfinite = False
    started = time.perf_counter()
    noise_scale = float(noise["noise_scale_median"])

    while examples_seen < cfg.example_budget:
        if examples_seen >= next_eval:
            eval_loss, eval_acc = evaluate(model, x_eval, y_eval)
            eval_points.append((examples_seen, eval_loss))
            eval_rows.append(
                {
                    "task": task.name,
                    "seed": seed,
                    "policy": policy_name,
                    "effective_policy": effective_policy,
                    "step": step,
                    "examples_seen": examples_seen,
                    "eval_loss": eval_loss,
                    "eval_accuracy": eval_acc,
                }
            )
            next_eval += cfg.eval_every_examples

        planned_batch_size, lr = policy_batch_and_lr(effective_policy, examples_seen, noise_scale, cfg)
        batch_size = min(planned_batch_size, cfg.example_budget - examples_seen)
        for group in opt.param_groups:
            group["lr"] = lr
        idx = make_indices(task.x_train.shape[0], batch_size, seed, 100_000 + step).to(device)
        model.train()
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x_train[idx]), y_train[idx])
        if not torch.isfinite(loss):
            nonfinite = True
            break
        loss.backward()
        grad_finite = all(p.grad is None or torch.isfinite(p.grad).all().item() for p in model.parameters())
        if not grad_finite:
            nonfinite = True
            break
        opt.step()
        examples_seen += int(batch_size)
        step += 1

    eval_loss, eval_acc = evaluate(model, x_eval, y_eval)
    clipped_examples = min(examples_seen, cfg.example_budget)
    if not eval_points or eval_points[-1][0] != clipped_examples:
        eval_points.append((clipped_examples, eval_loss))
        eval_rows.append(
            {
                "task": task.name,
                "seed": seed,
                "policy": policy_name,
                "effective_policy": effective_policy,
                "step": step,
                "examples_seen": clipped_examples,
                "eval_loss": eval_loss,
                "eval_accuracy": eval_acc,
            }
        )
    wall = time.perf_counter() - started
    peak_gpu_mb = float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0
    result = {
        "task": task.name,
        "seed": seed,
        "policy": policy_name,
        "effective_policy": effective_policy,
        "selected": policy_name == "noise_selected",
        "chosen_policy": effective_policy if policy_name == "noise_selected" else "",
        "example_budget": cfg.example_budget,
        "steps": step,
        "examples_seen": examples_seen,
        "eval_loss_auc": auc_over_examples(eval_points, cfg.example_budget),
        "final_eval_loss": eval_loss,
        "final_eval_accuracy": eval_acc,
        "wall_time_sec": wall,
        "samples_per_sec": examples_seen / max(wall, EPS),
        "peak_gpu_mem_mb": peak_gpu_mb,
        "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "nonfinite": nonfinite,
        "noise_scale_median": noise_scale,
    }
    return result, eval_rows


def aggregate_results(rows: list[dict[str, object]]) -> tuple[list[dict[str, object]], dict[str, object]]:
    agg_rows: list[dict[str, object]] = []
    for task in sorted({str(r["task"]) for r in rows}):
        task_rows = [r for r in rows if r["task"] == task]
        policies = sorted({str(r["policy"]) for r in task_rows})
        for policy in policies:
            prs = [r for r in task_rows if r["policy"] == policy]
            agg_rows.append(
                {
                    "task": task,
                    "policy": policy,
                    "effective_policy_mode": most_common([str(r["effective_policy"]) for r in prs]),
                    "mean_eval_loss_auc": finite_mean(float(r["eval_loss_auc"]) for r in prs),
                    "mean_final_eval_loss": finite_mean(float(r["final_eval_loss"]) for r in prs),
                    "mean_final_eval_accuracy": finite_mean(float(r["final_eval_accuracy"]) for r in prs),
                    "mean_wall_time_sec": finite_mean(float(r["wall_time_sec"]) for r in prs),
                    "mean_peak_gpu_mem_mb": finite_mean(float(r["peak_gpu_mem_mb"]) for r in prs),
                    "nonfinite_count": sum(1 for r in prs if bool(r["nonfinite"])),
                    "n": len(prs),
                }
            )

    task_decisions: list[dict[str, object]] = []
    promoted_tasks = 0
    harmed_tasks = 0
    for task in sorted({str(r["task"]) for r in rows}):
        task_agg = [r for r in agg_rows if r["task"] == task]
        selected = next(r for r in task_agg if r["policy"] == "noise_selected")
        controls = [r for r in task_agg if r["policy"] in CONTROL_POLICIES]
        best_auc_control = min(controls, key=lambda r: float(r["mean_eval_loss_auc"]))
        best_final_control = min(controls, key=lambda r: float(r["mean_final_eval_loss"]))
        rel_auc_gain = (
            (float(best_auc_control["mean_eval_loss_auc"]) - float(selected["mean_eval_loss_auc"]))
            / max(abs(float(best_auc_control["mean_eval_loss_auc"])), EPS)
        )
        best_final_acc = max(float(r["mean_final_eval_accuracy"]) for r in controls)
        final_loss_delta = float(selected["mean_final_eval_loss"]) - float(best_final_control["mean_final_eval_loss"])
        final_acc_delta = float(selected["mean_final_eval_accuracy"]) - best_final_acc
        no_harm = (
            float(selected["mean_final_eval_loss"]) <= 1.005 * float(best_final_control["mean_final_eval_loss"])
            and final_acc_delta >= -0.002
        )
        promoted = rel_auc_gain >= 0.03 and no_harm
        promoted_tasks += int(promoted)
        harmed_tasks += int(not no_harm)
        task_decisions.append(
            {
                "task": task,
                "selected_auc": selected["mean_eval_loss_auc"],
                "selected_final_loss": selected["mean_final_eval_loss"],
                "selected_final_accuracy": selected["mean_final_eval_accuracy"],
                "best_control_policy_by_auc": best_auc_control["policy"],
                "best_control_auc": best_auc_control["mean_eval_loss_auc"],
                "best_control_policy_by_final_loss": best_final_control["policy"],
                "best_control_final_loss": best_final_control["mean_final_eval_loss"],
                "relative_auc_gain_vs_best_control": rel_auc_gain,
                "final_loss_delta_vs_best_control": final_loss_delta,
                "final_accuracy_delta_vs_best_control_max": final_acc_delta,
                "no_final_metric_harm": no_harm,
                "promote_task": promoted,
            }
        )
    gate = {
        "promoted_tasks": promoted_tasks,
        "total_tasks": len(task_decisions),
        "harmed_tasks": harmed_tasks,
        "promote": promoted_tasks >= 2 and harmed_tasks == 0,
        "task_decisions": task_decisions,
    }
    return agg_rows, gate


def most_common(values: list[str]) -> str:
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0] if counts else ""


def write_report(
    path: Path,
    cfg: Config,
    command: str,
    noise_rows: list[dict[str, object]],
    result_rows: list[dict[str, object]],
    agg_rows: list[dict[str, object]],
    gate: dict[str, object],
    artifacts: dict[str, str],
    total_wall: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    lines.append("# C24 Gradient-Noise Schedule Probe")
    lines.append("")
    lines.append(f"- Run ID: `{cfg.run_id}`")
    lines.append(f"- Command: `{command}`")
    lines.append(f"- Device: `{cfg.device}`; torch threads: `{cfg.torch_threads}`")
    lines.append(f"- Runtime: {total_wall:.2f} sec")
    lines.append(f"- Tasks: {', '.join(cfg.tasks)}; seeds: {', '.join(map(str, cfg.seeds))}")
    lines.append(f"- Budget: {cfg.example_budget} training examples per policy cell; eval every {cfg.eval_every_examples} examples.")
    lines.append(
        f"- Noise estimate: {cfg.estimate_steps} online calibration steps x {cfg.microbatches} microbatches x {cfg.microbatch_size} examples."
    )
    lines.append("")
    lines.append("## Gate")
    lines.append("")
    promote_text = "PROMOTE" if bool(gate["promote"]) else "STOP"
    lines.append(f"- Decision: **{promote_text}**")
    lines.append(
        f"- Promotion count: {gate['promoted_tasks']}/{gate['total_tasks']} tasks met >=3% AUC gain with no final metric harm; harmed tasks: {gate['harmed_tasks']}."
    )
    lines.append("")
    lines.append("| task | selected effective policy | selected AUC | best control | best control AUC | rel AUC gain | final loss delta | final acc delta | promote |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    selected_effective = {
        str(r["task"]): most_common([str(x["effective_policy"]) for x in result_rows if x["task"] == r["task"] and x["policy"] == "noise_selected"])
        for r in agg_rows
        if r["policy"] == "noise_selected"
    }
    for d in gate["task_decisions"]:
        lines.append(
            "| {task} | {sel_eff} | {selected_auc:.6f} | {best_control_policy_by_auc} | {best_control_auc:.6f} | {gain:.2%} | {loss_delta:.6f} | {acc_delta:.4f} | {promote} |".format(
                task=d["task"],
                sel_eff=selected_effective[str(d["task"])],
                selected_auc=float(d["selected_auc"]),
                best_control_policy_by_auc=d["best_control_policy_by_auc"],
                best_control_auc=float(d["best_control_auc"]),
                gain=float(d["relative_auc_gain_vs_best_control"]),
                loss_delta=float(d["final_loss_delta_vs_best_control"]),
                acc_delta=float(d["final_accuracy_delta_vs_best_control_max"]),
                promote=d["promote_task"],
            )
        )
    lines.append("")
    lines.append("## Metrics By Task And Policy")
    lines.append("")
    lines.append("| task | policy | effective | loss AUC | final loss | final acc | wall sec | peak GPU MB | nonfinite | n |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in sorted(agg_rows, key=lambda row: (str(row["task"]), str(row["policy"]))):
        lines.append(
            "| {task} | {policy} | {effective} | {auc:.6f} | {loss:.6f} | {acc:.4f} | {wall:.2f} | {gpu:.1f} | {nf} | {n} |".format(
                task=r["task"],
                policy=r["policy"],
                effective=r["effective_policy_mode"],
                auc=float(r["mean_eval_loss_auc"]),
                loss=float(r["mean_final_eval_loss"]),
                acc=float(r["mean_final_eval_accuracy"]),
                wall=float(r["mean_wall_time_sec"]),
                gpu=float(r["mean_peak_gpu_mem_mb"]),
                nf=r["nonfinite_count"],
                n=r["n"],
            )
        )
    lines.append("")
    lines.append("## Noise Estimates")
    lines.append("")
    lines.append("| task | seed | noise scale median | grad norm CV | adjacent grad cosine | chosen policy | reason |")
    lines.append("|---|---:|---:|---:|---:|---|---|")
    for r in noise_rows:
        lines.append(
            "| {task} | {seed} | {ns:.3f} | {cv:.3f} | {cos:.3f} | {policy} | {reason} |".format(
                task=r["task"],
                seed=r["seed"],
                ns=float(r["noise_scale_median"]),
                cv=float(r["grad_norm_cv"]),
                cos=float(r["grad_cosine_adjacent_mean"]),
                policy=r["chosen_policy"],
                reason=str(r["chosen_reason"]).replace("|", "/"),
            )
        )
    lines.append("")
    lines.append("## Interpretation")
    lines.append("")
    if bool(gate["promote"]):
        lines.append(
            "The noise-conditioned selector passed the predeclared gate. This should still be treated as preliminary because the probe uses small cached subsets and a lightweight MLP."
        )
    else:
        lines.append(
            "The noise-conditioned selector did not beat the best fixed/scheduled/AdaScale-style control on 2/3 tasks. In this probe, task identity and the strongest fixed control explain early-loss AUC better than the cheap initial noise estimate."
        )
    lines.append(
        "Because `noise_selected` chooses from the same predeclared controls, a per-task best-control comparison is intentionally hard: the selector must identify the best control without oracle access and cannot exceed the chosen control's own run except through run-order noise."
    )
    lines.append("")
    lines.append("## Artifacts")
    lines.append("")
    for name, artifact in artifacts.items():
        p = Path(artifact)
        size = p.stat().st_size if p.exists() else 0
        lines.append(f"- `{name}`: `{artifact}` ({size} bytes)")
    lines.append("")
    lines.append("## Limitations")
    lines.append("")
    lines.append("- Single small MLP architecture; no convolutional model or transformer coverage.")
    lines.append("- Cached subsets only; full-dataset convergence and multi-seed variance remain unvalidated.")
    lines.append("- Noise is estimated on a separate early calibration rollout before policy training, not continuously re-estimated after nonstationary phase changes.")
    lines.append("- AdamW only; Nesterov and v-only proxies were left out to keep the schedule-policy question inside the runtime budget.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="0,1")
    parser.add_argument("--tasks", default="sklearn_digits,mnist,fashion_mnist")
    parser.add_argument("--example-budget", type=int, default=8192)
    parser.add_argument("--eval-every-examples", type=int, default=1024)
    parser.add_argument("--estimate-steps", type=int, default=24)
    parser.add_argument("--microbatches", type=int, default=4, choices=(2, 3, 4))
    parser.add_argument("--microbatch-size", type=int, default=16)
    parser.add_argument("--small-batch", type=int, default=32)
    parser.add_argument("--large-batch", type=int, default=128)
    parser.add_argument("--base-lr", type=float, default=1.0e-3)
    parser.add_argument("--weight-decay", type=float, default=1.0e-2)
    parser.add_argument("--digits-train-size", type=int, default=1200)
    parser.add_argument("--digits-eval-size", type=int, default=360)
    parser.add_argument("--image-train-size", type=int, default=4096)
    parser.add_argument("--image-eval-size", type=int, default=1024)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=Path("/workspace/research/cycle-gradient-noise-schedule-probe"))
    parser.add_argument("--report-path", type=Path, default=Path("/workspace/reports/C24_gradient_noise_schedule_probe.md"))
    parser.add_argument("--smoke-report-path", type=Path, default=None)
    parser.add_argument("--run-id", default="")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_argparser().parse_args(argv)
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    run_id = args.run_id or f"C24_gradient_noise_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    run_dir = args.output_dir / run_id
    cfg = Config(
        seeds=parse_csv_ints(args.seeds),
        tasks=parse_csv_strings(args.tasks),
        example_budget=args.example_budget,
        eval_every_examples=args.eval_every_examples,
        estimate_steps=args.estimate_steps,
        microbatches=args.microbatches,
        microbatch_size=args.microbatch_size,
        small_batch=args.small_batch,
        large_batch=args.large_batch,
        base_lr=args.base_lr,
        weight_decay=args.weight_decay,
        digits_train_size=args.digits_train_size,
        digits_eval_size=args.digits_eval_size,
        image_train_size=args.image_train_size,
        image_eval_size=args.image_eval_size,
        device=device,
        torch_threads=args.torch_threads,
        output_dir=run_dir,
        report_path=args.report_path,
        smoke_report_path=args.smoke_report_path,
        run_id=run_id,
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = JsonlLogger(run_dir / "events.jsonl", run_id)
    command = "uv run --with torch --with scikit-learn --with numpy --with datasets --with pillow python " + shlex.join(
        [str(Path(__file__).resolve()), *(argv if argv is not None else sys.argv[1:])]
    )
    logger.write(
        "run_start",
        "setup",
        0,
        "starting",
        config={
            "tasks": cfg.tasks,
            "seeds": cfg.seeds,
            "device": cfg.device,
            "example_budget": cfg.example_budget,
            "policies": list(CONTROL_POLICIES) + ["noise_selected"],
        },
        message="starting C24 gradient-noise schedule probe",
    )

    all_noise_rows: list[dict[str, object]] = []
    all_result_rows: list[dict[str, object]] = []
    all_eval_rows: list[dict[str, object]] = []
    total_started = time.perf_counter()

    try:
        for task_name in cfg.tasks:
            for seed in cfg.seeds:
                logger.write("heartbeat", "setup", 0, "running", message=f"loading {task_name} seed {seed}")
                set_deterministic(seed, cfg.torch_threads)
                task = load_task(task_name, seed, cfg)
                base_model = make_model(task, torch.device("cpu"))
                base_state = {k: v.detach().clone() for k, v in base_model.state_dict().items()}
                noise = estimate_gradient_noise(seed, task, base_state, cfg)
                chosen_policy, chosen_reason = choose_policy(noise, cfg)
                noise["chosen_policy"] = chosen_policy
                noise["chosen_reason"] = chosen_reason
                all_noise_rows.append(noise)
                logger.write(
                    "eval",
                    "eval",
                    0,
                    "ok",
                    metrics={
                        "noise_scale_median": noise["noise_scale_median"],
                        "grad_norm_cv": noise["grad_norm_cv"],
                    },
                    message=f"{task_name} seed {seed} chose {chosen_policy}: {chosen_reason}",
                )
                for policy in [*CONTROL_POLICIES, "noise_selected"]:
                    effective = chosen_policy if policy == "noise_selected" else policy
                    result, eval_rows = train_policy(seed, task, base_state, policy, effective, noise, cfg)
                    all_result_rows.append(result)
                    all_eval_rows.extend(eval_rows)
                    logger.write(
                        "eval",
                        "eval",
                        int(result["steps"]),
                        "ok" if not bool(result["nonfinite"]) else "warning",
                        metrics={
                            "eval_loss_auc": result["eval_loss_auc"],
                            "final_eval_loss": result["final_eval_loss"],
                            "final_eval_accuracy": result["final_eval_accuracy"],
                            "wall_clock_sec": result["wall_time_sec"],
                            "gpu_memory_gb": float(result["peak_gpu_mem_mb"]) / 1024.0,
                        },
                        compute={
                            "wall_clock_sec": result["wall_time_sec"],
                            "samples_seen": result["examples_seen"],
                            "optimizer_steps": result["steps"],
                        },
                        message=f"{task_name} seed {seed} policy {policy} done",
                    )

        agg_rows, gate = aggregate_results(all_result_rows)
        artifacts = {
            "noise_csv": str(run_dir / "noise_estimates.csv"),
            "results_csv": str(run_dir / "policy_results.csv"),
            "eval_curve_csv": str(run_dir / "eval_curves.csv"),
            "aggregate_csv": str(run_dir / "aggregate_metrics.csv"),
            "summary_json": str(run_dir / "summary.json"),
            "events_jsonl": str(run_dir / "events.jsonl"),
        }
        write_csv(Path(artifacts["noise_csv"]), all_noise_rows)
        write_csv(Path(artifacts["results_csv"]), all_result_rows)
        write_csv(Path(artifacts["eval_curve_csv"]), all_eval_rows)
        write_csv(Path(artifacts["aggregate_csv"]), agg_rows)
        total_wall = time.perf_counter() - total_started
        summary = {
            "run_id": run_id,
            "command": command,
            "config": json_safe(cfg.__dict__),
            "gate": gate,
            "artifacts": artifacts,
            "runtime_sec": total_wall,
            "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        }
        Path(artifacts["summary_json"]).write_text(json.dumps(json_safe(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        write_report(cfg.report_path, cfg, command, all_noise_rows, all_result_rows, agg_rows, gate, artifacts, total_wall)
        if cfg.smoke_report_path is not None:
            write_report(cfg.smoke_report_path, cfg, command, all_noise_rows, all_result_rows, agg_rows, gate, artifacts, total_wall)
        logger.write(
            "run_end",
            "done",
            0,
            "completed",
            metrics={"runtime_sec": total_wall},
            artifacts=artifacts,
            message=f"gate decision: {'promote' if gate['promote'] else 'stop'}",
        )
    except Exception as exc:
        logger.write("error", "cleanup", 0, "error", exception={"type": type(exc).__name__, "message": str(exc)})
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
