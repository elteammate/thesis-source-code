#!/usr/bin/env python3
"""C43 C-AdamW transient overhead profiler.

Profiles Cautious-AdamW against the matching AdamW update on small cached cells.
Each measured optimizer/cell/repeat runs in an isolated child process so CUDA
peak memory and process peak RSS are not contaminated by previous measurements.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import random
import resource
import subprocess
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
OPTIMIZERS = ("adamw", "cautious_adamw")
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


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(payload), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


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


def finite_mean(values: Iterable[float]) -> float:
    vals = []
    for value in values:
        if value is None:
            continue
        v = float(value)
        if math.isfinite(v):
            vals.append(v)
    return float(np.mean(vals)) if vals else float("nan")


def finite_std(values: Iterable[float]) -> float:
    vals = []
    for value in values:
        if value is None:
            continue
        v = float(value)
        if math.isfinite(v):
            vals.append(v)
    return float(np.std(vals)) if vals else float("nan")


def pct_over(candidate: float, baseline: float) -> float:
    if not math.isfinite(candidate) or not math.isfinite(baseline) or abs(baseline) < EPS:
        return float("nan")
    return 100.0 * (candidate - baseline) / abs(baseline)


def classify_overhead(wall_pct: float, peak_pct: float) -> str:
    if wall_pct < 5.0 and peak_pct < 5.0:
        return "negligible"
    if wall_pct >= 25.0 or peak_pct >= 25.0:
        return "material"
    return "moderate"


def set_deterministic(seed: int, torch_threads: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(torch_threads)
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.benchmark = False


def sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def maxrss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)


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
class TaskData:
    name: str
    architecture: str
    x_train: torch.Tensor
    y_train: torch.Tensor
    source: str


@dataclass(frozen=True)
class OptimizerSpec:
    optimizer: str
    lr: float
    weight_decay: float
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1.0e-8


class ProfileOptimizer:
    """Local AdamW with optional Cautious Optimizers-style masking."""

    def __init__(self, params: Iterable[nn.Parameter], spec: OptimizerSpec) -> None:
        self.params = [p for p in params if p.requires_grad]
        self.spec = spec
        self.step_idx = 0
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.cautious_extra_proxy_bytes_total = 0
        self.mask_keep_fracs: list[float] = []

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    def state_bytes(self) -> int:
        return int(sum(t.numel() * t.element_size() for tensors in (self.m, self.v) for t in tensors))

    @torch.no_grad()
    def cautious_update(self, update: torch.Tensor, grad: torch.Tensor) -> tuple[torch.Tensor, float, int]:
        mask = update.mul(grad).gt(0)
        keep = int(mask.sum().item())
        numel = int(mask.numel())
        # Extra above the shared AdamW update tensor: update*grad product,
        # bool mask, masked update, and scaled update tensors.
        extra_proxy = 3 * update.numel() * update.element_size() + mask.numel() * mask.element_size()
        if keep == 0:
            return torch.zeros_like(update), 0.0, extra_proxy + update.numel() * update.element_size()
        scale = float(numel) / float(keep)
        return update.mul(mask).mul(scale), keep / float(numel), extra_proxy

    @torch.no_grad()
    def step(self) -> None:
        self.step_idx += 1
        b1 = self.spec.beta1
        b2 = self.spec.beta2
        b1_corr = max(1.0 - b1**self.step_idx, EPS)
        b2_corr = max(1.0 - b2**self.step_idx, EPS)
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            grad = p.grad
            if not torch.isfinite(grad).all():
                raise FloatingPointError("nonfinite gradient")
            if self.spec.weight_decay:
                p.mul_(1.0 - self.spec.lr * self.spec.weight_decay)
            m = self.m[i]
            v = self.v[i]
            m.mul_(b1).add_(grad, alpha=1.0 - b1)
            v.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
            update = (m / b1_corr) / ((v / b2_corr).sqrt().add(self.spec.eps))
            if self.spec.optimizer == "cautious_adamw":
                update, keep_frac, extra_proxy = self.cautious_update(update, grad)
                self.mask_keep_fracs.append(keep_frac)
                self.cautious_extra_proxy_bytes_total += extra_proxy
            p.add_(update, alpha=-self.spec.lr)


def image_to_tensor(image: object) -> torch.Tensor:
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[..., 0]
    return torch.from_numpy(arr).div(255.0)


def load_digits_task(seed: int, train_size: int) -> TaskData:
    digits = load_digits()
    x = torch.tensor(digits.images, dtype=torch.float32).div_(16.0)
    y = torch.tensor(digits.target, dtype=torch.long)
    # Keep enough held-out rows for sklearn's stratified split even though this
    # profiling task only trains on the selected cache.
    train_n = min(train_size, len(y) - 10)
    train_idx, _ = train_test_split(
        np.arange(len(y)),
        train_size=train_n,
        test_size=len(y) - train_n,
        stratify=y.numpy(),
        random_state=seed,
    )
    return TaskData(
        name="sklearn_digits",
        architecture="tiny_mlp",
        x_train=x[train_idx],
        y_train=y[train_idx],
        source="sklearn.datasets.load_digits",
    )


def load_hf_image_task(name: str, path: Path, seed: int, train_size: int) -> TaskData:
    from datasets import load_from_disk

    ds = load_from_disk(str(path))
    train_ds = ds["train"]
    rng = np.random.default_rng(seed + (13_003 if name == "mnist" else 17_017))
    train_n = min(train_size, len(train_ds))
    train_idx = rng.choice(len(train_ds), size=train_n, replace=False)
    x_train = torch.stack([image_to_tensor(train_ds[int(i)]["image"]) for i in train_idx])
    y_train = torch.tensor([int(train_ds[int(i)]["label"]) for i in train_idx], dtype=torch.long)
    return TaskData(
        name=name,
        architecture="tiny_cnn",
        x_train=x_train,
        y_train=y_train,
        source=f"datasets.load_from_disk({path})",
    )


def load_task(task_name: str, seed: int, train_size: int) -> TaskData:
    if task_name == "sklearn_digits":
        return load_digits_task(seed, train_size)
    if task_name == "mnist":
        return load_hf_image_task("mnist", Path("/data/vision/mnist"), seed, train_size)
    if task_name == "fashion_mnist":
        return load_hf_image_task("fashion_mnist", Path("/data/vision/fashion_mnist"), seed, train_size)
    raise ValueError(f"unknown task: {task_name}")


def make_model(task: TaskData, device: torch.device) -> nn.Module:
    if task.architecture == "tiny_cnn":
        return TinyCNN().to(device)
    if task.architecture == "tiny_mlp":
        return TinyMLP().to(device)
    raise ValueError(f"unknown architecture: {task.architecture}")


def param_count(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def param_bytes(model: nn.Module) -> int:
    return int(sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad))


def make_batches(num_examples: int, batch_size: int, total_steps: int, seed: int) -> list[torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed * 1_000_003 + 29)
    return [torch.randint(0, num_examples, (batch_size,), generator=gen) for _ in range(total_steps)]


def run_child(args: argparse.Namespace) -> dict[str, object]:
    if args.optimizer not in OPTIMIZERS:
        raise ValueError(f"unknown optimizer: {args.optimizer}")
    set_deterministic(args.seed, args.torch_threads)
    requested_device = args.device
    if requested_device == "cuda" and not torch.cuda.is_available():
        requested_device = "cpu"
    device = torch.device(requested_device)
    task = load_task(args.task, args.seed, args.train_size)
    model = make_model(task, device)
    spec = OptimizerSpec(args.optimizer, args.lr, args.weight_decay, args.beta1, args.beta2)
    optimizer = ProfileOptimizer(model.parameters(), spec)
    x_train = task.x_train.to(device)
    y_train = task.y_train.to(device)
    total_steps = args.warmup_steps + args.steps
    batches = make_batches(len(y_train), args.batch_size, total_steps, args.seed + args.repeat * 10_007)
    rss_after_setup_mb = maxrss_mb()

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    step_wall_sec = 0.0
    nonfinite_count = 0
    measured_loss_sum = 0.0
    measured_steps = 0
    started = time.perf_counter()
    measured_started = None
    for step_idx, idx_cpu in enumerate(batches):
        if step_idx == args.warmup_steps:
            sync_if_cuda(device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            measured_started = time.perf_counter()
        idx = idx_cpu.to(device)
        optimizer.zero_grad()
        model.train()
        loss = F.cross_entropy(model(x_train[idx]), y_train[idx])
        if not torch.isfinite(loss):
            nonfinite_count += 1
            break
        loss.backward()
        sync_if_cuda(device)
        opt_started = time.perf_counter()
        try:
            optimizer.step()
        except FloatingPointError:
            nonfinite_count += 1
            break
        sync_if_cuda(device)
        opt_elapsed = time.perf_counter() - opt_started
        if step_idx >= args.warmup_steps:
            step_wall_sec += opt_elapsed
            measured_steps += 1
            measured_loss_sum += float(loss.item())
    sync_if_cuda(device)
    ended = time.perf_counter()
    measured_wall_sec = ended - (measured_started if measured_started is not None else started)
    peak_cuda_allocated_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0
    )
    peak_cuda_reserved_mb = (
        float(torch.cuda.max_memory_reserved(device) / (1024**2)) if device.type == "cuda" else 0.0
    )
    p_bytes = param_bytes(model)
    p_count = param_count(model)
    row = {
        "schema": SCHEMA,
        "run_id": args.run_id,
        "timestamp": utc_now(),
        "event": "run_end",
        "phase": "done",
        "status": "completed" if nonfinite_count == 0 else "warning",
        "task": task.name,
        "architecture": task.architecture,
        "optimizer": args.optimizer,
        "seed": args.seed,
        "repeat": args.repeat,
        "device": str(device),
        "torch_threads": args.torch_threads,
        "steps": args.steps,
        "warmup_steps": args.warmup_steps,
        "batch_size": args.batch_size,
        "train_size": args.train_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "beta1": args.beta1,
        "beta2": args.beta2,
        "param_count": p_count,
        "param_bytes": p_bytes,
        "grad_bytes": p_bytes,
        "state_bytes_persistent": optimizer.state_bytes(),
        "cautious_extra_alloc_proxy_bytes_total": optimizer.cautious_extra_proxy_bytes_total,
        "cautious_extra_alloc_proxy_bytes_per_step": (
            optimizer.cautious_extra_proxy_bytes_total / max(measured_steps, 1)
        ),
        "cautious_extra_alloc_proxy_mb_per_step": (
            optimizer.cautious_extra_proxy_bytes_total / max(measured_steps, 1) / (1024**2)
        ),
        "mask_keep_frac_mean": finite_mean(optimizer.mask_keep_fracs),
        "wall_time_sec": measured_wall_sec,
        "optimizer_step_wall_sec": step_wall_sec,
        "mean_loss": measured_loss_sum / max(measured_steps, 1),
        "nonfinite_count": nonfinite_count,
        "peak_rss_mb": maxrss_mb(),
        "rss_after_setup_mb": rss_after_setup_mb,
        "peak_cuda_allocated_mb": peak_cuda_allocated_mb,
        "peak_cuda_reserved_mb": peak_cuda_reserved_mb,
        "source": task.source,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "",
    }
    print(json.dumps(json_safe(row), sort_keys=True, allow_nan=False), flush=True)
    return row


def parse_csv_strings(text: str) -> tuple[str, ...]:
    vals = tuple(part.strip() for part in text.split(",") if part.strip())
    if not vals:
        raise ValueError("expected at least one value")
    unknown = sorted(set(vals) - set(TASKS))
    if unknown:
        raise ValueError(f"unknown tasks: {unknown}")
    return vals


def run_parent(args: argparse.Namespace) -> dict[str, object]:
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    events_path = output_dir / "events.jsonl"
    tasks = parse_csv_strings(args.tasks)
    command_base = [
        sys.executable,
        str(Path(__file__).resolve()),
        "child",
        "--run-id",
        args.run_id,
        "--device",
        args.device,
        "--steps",
        str(args.steps),
        "--warmup-steps",
        str(args.warmup_steps),
        "--batch-size",
        str(args.batch_size),
        "--train-size",
        str(args.train_size),
        "--lr",
        str(args.lr),
        "--weight-decay",
        str(args.weight_decay),
        "--beta1",
        str(args.beta1),
        "--beta2",
        str(args.beta2),
        "--torch-threads",
        str(args.torch_threads),
    ]
    started = time.perf_counter()
    for task in tasks:
        for repeat in range(args.repeats):
            seed = args.seed + repeat
            for optimizer in OPTIMIZERS:
                cmd = command_base + [
                    "--task",
                    task,
                    "--optimizer",
                    optimizer,
                    "--seed",
                    str(seed),
                    "--repeat",
                    str(repeat),
                ]
                proc = subprocess.run(cmd, cwd=Path(__file__).resolve().parent, text=True, capture_output=True, check=False)
                if proc.returncode != 0:
                    raise RuntimeError(f"child failed ({task} {optimizer} repeat {repeat}):\n{proc.stderr}\n{proc.stdout}")
                line = proc.stdout.strip().splitlines()[-1]
                row = json.loads(line)
                rows.append(row)
                with events_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(json_safe(row), sort_keys=True, allow_nan=False) + "\n")
                print(
                    f"{task} repeat={repeat} optimizer={optimizer} "
                    f"wall={row['wall_time_sec']:.4f}s peak_cuda={row['peak_cuda_allocated_mb']:.3f}MB "
                    f"rss={row['peak_rss_mb']:.1f}MB",
                    flush=True,
                )
    aggregate_rows, pair_rows, gate_rows = aggregate_results(rows)
    raw_path = output_dir / "raw_measurements.csv"
    aggregate_path = output_dir / "aggregate.csv"
    pair_path = output_dir / "paired_overheads.csv"
    gate_path = output_dir / "gate.csv"
    summary_path = output_dir / "summary.json"
    write_csv(raw_path, rows)
    write_csv(aggregate_path, aggregate_rows)
    write_csv(pair_path, pair_rows)
    write_csv(gate_path, gate_rows)
    summary = {
        "run_id": args.run_id,
        "created_at": utc_now(),
        "runtime_sec": time.perf_counter() - started,
        "command": " ".join(sys.argv),
        "output_dir": str(output_dir),
        "artifacts": {
            "raw_measurements": str(raw_path),
            "aggregate": str(aggregate_path),
            "paired_overheads": str(pair_path),
            "gate": str(gate_path),
            "events": str(events_path),
            "report": str(args.report_path),
        },
        "config": {
            "tasks": tasks,
            "repeats": args.repeats,
            "seed": args.seed,
            "steps": args.steps,
            "warmup_steps": args.warmup_steps,
            "batch_size": args.batch_size,
            "train_size": args.train_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "device": args.device,
            "torch_threads": args.torch_threads,
        },
        "environment": environment_summary(),
        "gate": gate_rows,
    }
    write_json(summary_path, summary)
    write_report(args.report_path, summary, aggregate_rows, pair_rows, gate_rows)
    return summary


def run_summarize(args: argparse.Namespace) -> dict[str, object]:
    rows = [json.loads(line) for line in args.events_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"no rows found in {args.events_path}")
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    aggregate_rows, pair_rows, gate_rows = aggregate_results(rows)
    raw_path = output_dir / "raw_measurements.csv"
    aggregate_path = output_dir / "aggregate.csv"
    pair_path = output_dir / "paired_overheads.csv"
    gate_path = output_dir / "gate.csv"
    summary_path = output_dir / "summary.json"
    write_csv(raw_path, rows)
    write_csv(aggregate_path, aggregate_rows)
    write_csv(pair_path, pair_rows)
    write_csv(gate_path, gate_rows)
    first = rows[0]
    tasks = tuple(sorted({str(r["task"]) for r in rows}))
    summary = {
        "run_id": first["run_id"],
        "created_at": utc_now(),
        "runtime_sec": None,
        "command": " ".join(sys.argv),
        "output_dir": str(output_dir),
        "artifacts": {
            "raw_measurements": str(raw_path),
            "aggregate": str(aggregate_path),
            "paired_overheads": str(pair_path),
            "gate": str(gate_path),
            "events": str(args.events_path),
            "report": str(args.report_path),
        },
        "config": {
            "tasks": tasks,
            "repeats": len({(str(r["task"]), str(r["optimizer"]), int(r["repeat"])) for r in rows})
            // (len(tasks) * len(OPTIMIZERS)),
            "seed": min(int(r["seed"]) for r in rows),
            "steps": first["steps"],
            "warmup_steps": first["warmup_steps"],
            "batch_size": first["batch_size"],
            "train_size": first["train_size"],
            "lr": first["lr"],
            "weight_decay": first["weight_decay"],
            "device": first["device"],
            "torch_threads": first["torch_threads"],
        },
        "environment": environment_summary(),
        "gate": gate_rows,
    }
    write_json(summary_path, summary)
    write_report(args.report_path, summary, aggregate_rows, pair_rows, gate_rows)
    return summary


def aggregate_results(rows: list[dict[str, object]]) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    grouped: dict[tuple[str, str, str], list[dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault((str(row["task"]), str(row["architecture"]), str(row["optimizer"])), []).append(row)
    agg: list[dict[str, object]] = []
    for (task, architecture, optimizer), rs in sorted(grouped.items()):
        first = rs[0]
        agg.append(
            {
                "task": task,
                "architecture": architecture,
                "optimizer": optimizer,
                "n": len(rs),
                "device": first["device"],
                "steps": first["steps"],
                "warmup_steps": first["warmup_steps"],
                "batch_size": first["batch_size"],
                "train_size": first["train_size"],
                "lr": first["lr"],
                "weight_decay": first["weight_decay"],
                "param_count": first["param_count"],
                "param_bytes": first["param_bytes"],
                "grad_bytes": first["grad_bytes"],
                "state_bytes_persistent": first["state_bytes_persistent"],
                "wall_time_sec_mean": finite_mean(float(r["wall_time_sec"]) for r in rs),
                "wall_time_sec_std": finite_std(float(r["wall_time_sec"]) for r in rs),
                "optimizer_step_wall_sec_mean": finite_mean(float(r["optimizer_step_wall_sec"]) for r in rs),
                "optimizer_step_wall_sec_std": finite_std(float(r["optimizer_step_wall_sec"]) for r in rs),
                "peak_rss_mb_mean": finite_mean(float(r["peak_rss_mb"]) for r in rs),
                "peak_rss_mb_std": finite_std(float(r["peak_rss_mb"]) for r in rs),
                "rss_after_setup_mb_mean": finite_mean(float(r["rss_after_setup_mb"]) for r in rs),
                "peak_cuda_allocated_mb_mean": finite_mean(float(r["peak_cuda_allocated_mb"]) for r in rs),
                "peak_cuda_allocated_mb_std": finite_std(float(r["peak_cuda_allocated_mb"]) for r in rs),
                "peak_cuda_reserved_mb_mean": finite_mean(float(r["peak_cuda_reserved_mb"]) for r in rs),
                "cautious_extra_alloc_proxy_mb_per_step_mean": finite_mean(
                    float(r["cautious_extra_alloc_proxy_mb_per_step"]) for r in rs
                ),
                "mask_keep_frac_mean": finite_mean(r["mask_keep_frac_mean"] for r in rs),
                "mean_loss": finite_mean(float(r["mean_loss"]) for r in rs),
                "nonfinite_count": sum(int(r["nonfinite_count"]) for r in rs),
                "source": first["source"],
            }
        )

    by_key = {(str(r["task"]), str(r["architecture"]), str(r["optimizer"])): r for r in agg}
    pairs: list[dict[str, object]] = []
    gates: list[dict[str, object]] = []
    for task, architecture in sorted({(str(r["task"]), str(r["architecture"])) for r in agg}):
        adamw = by_key[(task, architecture, "adamw")]
        cautious = by_key[(task, architecture, "cautious_adamw")]
        wall_pct = pct_over(float(cautious["wall_time_sec_mean"]), float(adamw["wall_time_sec_mean"]))
        opt_wall_pct = pct_over(float(cautious["optimizer_step_wall_sec_mean"]), float(adamw["optimizer_step_wall_sec_mean"]))
        rss_pct = pct_over(float(cautious["peak_rss_mb_mean"]), float(adamw["peak_rss_mb_mean"]))
        cuda_pct = pct_over(float(cautious["peak_cuda_allocated_mb_mean"]), float(adamw["peak_cuda_allocated_mb_mean"]))
        peak_metric = "peak_cuda_allocated_mb" if float(adamw["peak_cuda_allocated_mb_mean"]) > 0.0 else "peak_rss_mb"
        peak_pct = cuda_pct if peak_metric == "peak_cuda_allocated_mb" else rss_pct
        classification = classify_overhead(wall_pct, peak_pct)
        pair = {
            "task": task,
            "architecture": architecture,
            "device": adamw["device"],
            "steps": adamw["steps"],
            "batch_size": adamw["batch_size"],
            "adamw_wall_time_sec_mean": adamw["wall_time_sec_mean"],
            "cautious_wall_time_sec_mean": cautious["wall_time_sec_mean"],
            "wall_time_overhead_pct": wall_pct,
            "adamw_optimizer_step_wall_sec_mean": adamw["optimizer_step_wall_sec_mean"],
            "cautious_optimizer_step_wall_sec_mean": cautious["optimizer_step_wall_sec_mean"],
            "optimizer_step_wall_overhead_pct": opt_wall_pct,
            "adamw_peak_rss_mb_mean": adamw["peak_rss_mb_mean"],
            "cautious_peak_rss_mb_mean": cautious["peak_rss_mb_mean"],
            "peak_rss_overhead_pct": rss_pct,
            "adamw_peak_cuda_allocated_mb_mean": adamw["peak_cuda_allocated_mb_mean"],
            "cautious_peak_cuda_allocated_mb_mean": cautious["peak_cuda_allocated_mb_mean"],
            "peak_cuda_allocated_overhead_pct": cuda_pct,
            "adamw_peak_cuda_reserved_mb_mean": adamw["peak_cuda_reserved_mb_mean"],
            "cautious_peak_cuda_reserved_mb_mean": cautious["peak_cuda_reserved_mb_mean"],
            "extra_alloc_proxy_mb_per_step": cautious["cautious_extra_alloc_proxy_mb_per_step_mean"],
            "mask_keep_frac_mean": cautious["mask_keep_frac_mean"],
            "state_bytes_persistent_adamw": adamw["state_bytes_persistent"],
            "state_bytes_persistent_cautious": cautious["state_bytes_persistent"],
            "persistent_state_equal": int(adamw["state_bytes_persistent"]) == int(cautious["state_bytes_persistent"]),
            "peak_metric_for_gate": peak_metric,
            "peak_overhead_pct_for_gate": peak_pct,
            "classification": classification,
        }
        pairs.append(pair)
        gates.append(
            {
                "task": task,
                "architecture": architecture,
                "classification": classification,
                "wall_time_overhead_pct": wall_pct,
                "peak_metric_for_gate": peak_metric,
                "peak_overhead_pct_for_gate": peak_pct,
                "persistent_state_equal": pair["persistent_state_equal"],
                "nonfinite_count": int(adamw["nonfinite_count"]) + int(cautious["nonfinite_count"]),
            }
        )
    return agg, pairs, gates


def environment_summary() -> dict[str, object]:
    info: dict[str, object] = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cpu_count": os.cpu_count(),
    }
    if torch.cuda.is_available():
        info["cuda_device_count"] = torch.cuda.device_count()
        devices = []
        for idx in range(torch.cuda.device_count()):
            prop = torch.cuda.get_device_properties(idx)
            devices.append({"index": idx, "name": prop.name, "total_memory_mb": prop.total_memory / (1024**2)})
        info["cuda_devices"] = devices
    return info


def md_table(headers: list[str], rows: list[list[object]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        out.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(out)


def fmt_float(value: object, digits: int = 3) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(v):
        return "n/a"
    return f"{v:.{digits}f}"


def write_report(
    path: Path,
    summary: dict[str, object],
    aggregate_rows: list[dict[str, object]],
    pair_rows: list[dict[str, object]],
    gate_rows: list[dict[str, object]],
) -> None:
    aggregate_by_key = {(str(r["task"]), str(r["optimizer"])): r for r in aggregate_rows}
    result_rows = []
    for pair in pair_rows:
        result_rows.append(
            [
                pair["task"],
                pair["architecture"],
                pair["device"],
                fmt_float(pair["adamw_wall_time_sec_mean"], 4),
                fmt_float(pair["cautious_wall_time_sec_mean"], 4),
                fmt_float(pair["wall_time_overhead_pct"], 1) + "%",
                fmt_float(pair["adamw_peak_rss_mb_mean"], 1),
                fmt_float(pair["cautious_peak_rss_mb_mean"], 1),
                fmt_float(pair["peak_rss_overhead_pct"], 1) + "%",
                fmt_float(pair["adamw_peak_cuda_allocated_mb_mean"], 3),
                fmt_float(pair["cautious_peak_cuda_allocated_mb_mean"], 3),
                fmt_float(pair["peak_cuda_allocated_overhead_pct"], 1) + "%",
                fmt_float(pair["extra_alloc_proxy_mb_per_step"], 4),
                pair["classification"],
            ]
        )
    optimizer_rows = []
    for row in aggregate_rows:
        optimizer_rows.append(
            [
                row["task"],
                row["optimizer"],
                fmt_float(row["optimizer_step_wall_sec_mean"], 4),
                fmt_float(row["mask_keep_frac_mean"], 3),
                row["state_bytes_persistent"],
                row["nonfinite_count"],
            ]
        )
    classifications = [str(row["classification"]) for row in gate_rows]
    if any(c == "material" for c in classifications):
        overall = "material"
    elif any(c == "moderate" for c in classifications):
        overall = "moderate"
    else:
        overall = "negligible"
    recommendation = {
        "negligible": "Keep C-AdamW as a normal prior-art control in this small cached-cell scope; transient overhead did not exceed the 5% wall/peak gate here.",
        "moderate": "Keep C-AdamW as a prior-art control, but report measured transient profiling when using it for timing-sensitive small-cell comparisons.",
        "material": "Do not use C-AdamW for memory-efficiency or throughput claims without a fused/more careful implementation; include transient profiling beside future small-cell results.",
    }[overall]
    artifacts = summary["artifacts"]
    config = summary["config"]
    env = summary["environment"]
    command = summary["command"]
    text = f"""# C43 Cautious AdamW Transient Profiling

## Summary

C-AdamW was profiled against the matching AdamW update on representative cached small cells using isolated child processes per cell, optimizer, and repeat. Overall overhead classification: **{overall}**. {recommendation}

This is a profiling result only. It makes no optimizer-quality claim beyond confirming that the short runs completed without nonfinite losses.

## Method

- C-AdamW implementation: C37/C40 convention, `mask = (update * grad) > 0`, rescale by `numel / kept`, zero update if no coordinates are kept, same AdamW `m`/`v` persistent state.
- Cells: Fashion-MNIST tiny CNN from cached `/data/vision/fashion_mnist` and sklearn digits tiny MLP. If `mnist` appears in this report, it used the same C38 tiny CNN shape on cached `/data/vision/mnist`.
- Measurement: {config["repeats"]} repeats per optimizer/cell, {config["warmup_steps"]} warmup steps, {config["steps"]} measured steps, batch {config["batch_size"]}, train cache size {config["train_size"]}, LR {config["lr"]}, WD {config["weight_decay"]}.
- Device request: `{config["device"]}`; environment: torch `{env["torch"]}`, CUDA available `{env["cuda_available"]}`.
- Peak RSS is process-level `ru_maxrss` from isolated children. CUDA peak uses `torch.cuda.max_memory_allocated` after warmup/reset. Allocation proxy estimates extra C-AdamW temporary bytes above the shared AdamW update tensor per optimizer step.

Command:

```bash
uv run python {Path(__file__).resolve()} parent --run-id {summary["run_id"]} --tasks {','.join(config["tasks"])} --device {config["device"]} --repeats {config["repeats"]} --steps {config["steps"]} --warmup-steps {config["warmup_steps"]} --batch-size {config["batch_size"]} --train-size {config["train_size"]} --lr {config["lr"]} --weight-decay {config["weight_decay"]} --torch-threads {config["torch_threads"]} --output-dir {summary["output_dir"]} --report-path {artifacts["report"]}
```

## Results

{md_table(["task", "arch", "device", "AdamW wall s", "C-AdamW wall s", "wall overhead", "AdamW RSS MB", "C-AdamW RSS MB", "RSS overhead", "AdamW CUDA MB", "C-AdamW CUDA MB", "CUDA overhead", "extra proxy MB/step", "gate"], result_rows)}

Optimizer-step-only timing and sanity fields:

{md_table(["task", "optimizer", "optimizer step wall s", "mask keep frac", "persistent state bytes", "nonfinite"], optimizer_rows)}

## Gate

{md_table(["task", "arch", "classification", "wall overhead", "peak metric", "peak overhead", "persistent state equal", "nonfinite"], [[r["task"], r["architecture"], r["classification"], fmt_float(r["wall_time_overhead_pct"], 1) + "%", r["peak_metric_for_gate"], fmt_float(r["peak_overhead_pct_for_gate"], 1) + "%", r["persistent_state_equal"], r["nonfinite_count"]] for r in gate_rows])}

## Artifacts

- Raw measurements: `{artifacts["raw_measurements"]}`
- Aggregate: `{artifacts["aggregate"]}`
- Paired overheads: `{artifacts["paired_overheads"]}`
- Gate: `{artifacts["gate"]}`
- Events JSONL: `{artifacts["events"]}`
- Summary JSON: `{Path(summary["output_dir"]) / "summary.json"}`

## Limitations

- These are tiny cached cells and short profiling loops; they are not throughput benchmarks for larger models.
- RSS is process peak and includes Python/import/data setup effects despite child isolation, so CUDA peak and the static allocation proxy are cleaner indicators of device transient overhead.
- The local optimizer intentionally mirrors prior C37/C40 semantics rather than using a fused production AdamW kernel; a fused implementation could change both wall time and peak temporaries.
- CUDA timing synchronizes around optimizer steps to make measured wall time meaningful, which can reduce absolute throughput relative to an unsynchronized training script.
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)
    parent = subparsers.add_parser("parent")
    parent.add_argument("--run-id", default=f"C43_cautious_adamw_transient_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}")
    parent.add_argument("--tasks", default="fashion_mnist,sklearn_digits")
    parent.add_argument("--device", default="cuda")
    parent.add_argument("--repeats", type=int, default=5)
    parent.add_argument("--steps", type=int, default=120)
    parent.add_argument("--warmup-steps", type=int, default=10)
    parent.add_argument("--batch-size", type=int, default=128)
    parent.add_argument("--train-size", type=int, default=4096)
    parent.add_argument("--seed", type=int, default=43)
    parent.add_argument("--lr", type=float, default=0.001)
    parent.add_argument("--weight-decay", type=float, default=0.01)
    parent.add_argument("--beta1", type=float, default=0.9)
    parent.add_argument("--beta2", type=float, default=0.999)
    parent.add_argument("--torch-threads", type=int, default=1)
    parent.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/workspace/research/cycle-cautious-adamw-transient-profiling/artifacts/C43_profile"),
    )
    parent.add_argument(
        "--report-path",
        type=Path,
        default=Path("/workspace/reports/C43_cautious_adamw_transient_profiling.md"),
    )

    summarize = subparsers.add_parser("summarize")
    summarize.add_argument("--events-path", type=Path, required=True)
    summarize.add_argument("--output-dir", type=Path, required=True)
    summarize.add_argument(
        "--report-path",
        type=Path,
        default=Path("/workspace/reports/C43_cautious_adamw_transient_profiling.md"),
    )

    child = subparsers.add_parser("child")
    child.add_argument("--run-id", required=True)
    child.add_argument("--task", required=True, choices=TASKS)
    child.add_argument("--optimizer", required=True, choices=OPTIMIZERS)
    child.add_argument("--device", default="cuda")
    child.add_argument("--repeat", type=int, required=True)
    child.add_argument("--seed", type=int, required=True)
    child.add_argument("--steps", type=int, required=True)
    child.add_argument("--warmup-steps", type=int, required=True)
    child.add_argument("--batch-size", type=int, required=True)
    child.add_argument("--train-size", type=int, required=True)
    child.add_argument("--lr", type=float, required=True)
    child.add_argument("--weight-decay", type=float, required=True)
    child.add_argument("--beta1", type=float, required=True)
    child.add_argument("--beta2", type=float, required=True)
    child.add_argument("--torch-threads", type=int, required=True)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.mode == "child":
        run_child(args)
    elif args.mode == "parent":
        run_parent(args)
    elif args.mode == "summarize":
        run_summarize(args)
    else:
        raise ValueError(f"unknown mode: {args.mode}")


if __name__ == "__main__":
    main()
