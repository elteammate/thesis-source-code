#!/usr/bin/env python3
"""C49 microbatch Gradient Agreement Filtering proxy.

This is a bounded falsification probe, not a reproduction.  It compares AdamW,
exact C-AdamW, GAF-AdamW, and a same-keep-count random filter on sklearn digits
under clean IID training labels and a label-noise stress.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import random
import resource
import shlex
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


ROOT = Path("/workspace")
OWNED = ROOT / "research/cycle-gradient-agreement-filtering-proxy"
REPORT = ROOT / "reports/C49_gradient_agreement_filtering_proxy.md"
SCHEMA = "ml-pytorch-experiment-v1"
EPS = 1.0e-12
SOURCE = "C49"
OPTIMIZERS = ("adamw", "cautious_adamw", "gaf_adamw", "random_filter_adamw")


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


def read_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def finite_mean(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(np.mean(vals)) if vals else float("nan")


def finite_std(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(np.std(vals)) if vals else float("nan")


def rel_gap(candidate: float, ref: float) -> float:
    if not math.isfinite(candidate) or not math.isfinite(ref) or abs(ref) < EPS:
        return float("nan")
    return (candidate - ref) / abs(ref)


def fmt_float(value: object, digits: int = 4) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "nan"
    return f"{v:.{digits}f}" if math.isfinite(v) else "nan"


def parse_csv_ints(text: str) -> tuple[int, ...]:
    return tuple(int(part.strip()) for part in text.split(",") if part.strip())


def set_deterministic(seed: int, torch_threads: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(torch_threads)
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.benchmark = False


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def maxrss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)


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
    def __init__(self, in_dim: int = 64, hidden: int = 64, classes: int = 10) -> None:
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
    task: str
    condition: str
    architecture: str
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_eval: torch.Tensor
    y_eval: torch.Tensor
    source: str
    label_noise: float


@dataclass(frozen=True)
class OptimizerSpec:
    optimizer: str
    lr: float
    weight_decay: float
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1.0e-8

    @property
    def method_identity(self) -> str:
        if self.optimizer == "cautious_adamw":
            return "exact_cautious_adamw"
        if self.optimizer == "gaf_adamw":
            return "microbatch_gradient_agreement_filtering"
        if self.optimizer == "random_filter_adamw":
            return "microbatch_random_filter_control"
        return "adamw"

    @property
    def method_family(self) -> str:
        return self.optimizer

    @property
    def config_id(self) -> str:
        return f"{self.optimizer}_lr{self.lr:g}_wd{self.weight_decay:g}_b1{self.beta1:g}_b2{self.beta2:g}"


@dataclass(frozen=True)
class Config:
    seeds: tuple[int, ...]
    conditions: tuple[str, ...]
    example_budget: int
    batch_size: int
    microbatch_size: int
    eval_every_examples: int
    train_size: int
    eval_size: int
    label_noise: float
    lr: float
    weight_decay: float
    device: str
    torch_threads: int
    output_dir: Path
    report_path: Path
    run_id: str
    smoke: bool

    @property
    def microbatch_count(self) -> int:
        if self.batch_size % self.microbatch_size != 0:
            raise ValueError("batch_size must be divisible by microbatch_size")
        return self.batch_size // self.microbatch_size


class ManualAdamW:
    """Local AdamW with optional C-AdamW masking on the proposed update."""

    def __init__(self, params: Iterable[nn.Parameter], spec: OptimizerSpec) -> None:
        self.params = [p for p in params if p.requires_grad]
        self.spec = spec
        self.step_idx = 0
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    def state_bytes(self) -> int:
        return int(sum(t.numel() * t.element_size() for tensors in (self.m, self.v) for t in tensors))

    @torch.no_grad()
    def step(self) -> dict[str, float]:
        self.step_idx += 1
        b1 = self.spec.beta1
        b2 = self.spec.beta2
        b1_corr = max(1.0 - b1**self.step_idx, EPS)
        b2_corr = max(1.0 - b2**self.step_idx, EPS)
        keep_fracs: list[float] = []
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
                mask = update.mul(grad).gt(0)
                keep = int(mask.sum().item())
                if keep == 0:
                    update = torch.zeros_like(update)
                    keep_fracs.append(0.0)
                else:
                    update = update.mul(mask).mul(float(mask.numel()) / float(keep))
                    keep_fracs.append(keep / float(mask.numel()))
            p.add_(update, alpha=-self.spec.lr)
        return {"cautious_mask_keep_frac": finite_mean(keep_fracs) if keep_fracs else 1.0}


def param_count_bytes(model: nn.Module) -> tuple[int, int]:
    params = [p for p in model.parameters() if p.requires_grad]
    count = int(sum(p.numel() for p in params))
    bytes_ = int(sum(p.numel() * p.element_size() for p in params))
    return count, bytes_


def flatten_grads(grads: list[torch.Tensor]) -> torch.Tensor:
    return torch.cat([g.reshape(-1) for g in grads])


def unflatten_to_grads(vec: torch.Tensor, params: list[nn.Parameter]) -> list[torch.Tensor]:
    out: list[torch.Tensor] = []
    offset = 0
    for p in params:
        n = p.numel()
        out.append(vec[offset : offset + n].view_as(p).clone())
        offset += n
    return out


def assign_grads(params: list[nn.Parameter], grads: list[torch.Tensor]) -> None:
    for p, grad in zip(params, grads):
        p.grad = grad.detach().clone()


def compute_grad_list(model: nn.Module, params: list[nn.Parameter], x: torch.Tensor, y: torch.Tensor) -> tuple[float, list[torch.Tensor]]:
    model.zero_grad(set_to_none=True)
    logits = model(x)
    loss = F.cross_entropy(logits, y)
    loss.backward()
    grads: list[torch.Tensor] = []
    for p in params:
        grads.append(torch.zeros_like(p) if p.grad is None else p.grad.detach().clone())
    return float(loss.detach().item()), grads


@torch.no_grad()
def evaluate(model: nn.Module, x: torch.Tensor, y: torch.Tensor, batch_size: int = 512) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total = 0
    for start in range(0, x.shape[0], batch_size):
        xb = x[start : start + batch_size]
        yb = y[start : start + batch_size]
        logits = model(xb)
        total_loss += float(F.cross_entropy(logits, yb, reduction="sum").item())
        total_correct += int((logits.argmax(dim=1) == yb).sum().item())
        total += int(yb.numel())
    model.train()
    return total_loss / max(total, 1), total_correct / max(total, 1)


def early_auc(points: list[dict[str, object]], budget: int) -> float:
    xs = [float(p["examples_seen"]) for p in points]
    ys = [float(p["eval_loss"]) for p in points]
    if not xs:
        return float("nan")
    if len(xs) == 1:
        return ys[0]
    if xs[0] > 0:
        xs.insert(0, 0.0)
        ys.insert(0, ys[0])
    if xs[-1] < budget:
        xs.append(float(budget))
        ys.append(ys[-1])
    return float(np.trapezoid(np.asarray(ys, dtype=np.float64), np.asarray(xs, dtype=np.float64)) / max(float(budget), 1.0))


def load_digits_task(seed: int, condition: str, cfg: Config) -> TaskData:
    digits = load_digits()
    x = torch.tensor(digits.images, dtype=torch.float32).div_(16.0)
    y = torch.tensor(digits.target, dtype=torch.long)
    idx = np.arange(len(y))
    train_idx, eval_idx = train_test_split(
        idx,
        train_size=min(cfg.train_size, len(y) - cfg.eval_size),
        test_size=min(cfg.eval_size, len(y) // 2),
        random_state=seed,
        stratify=y.numpy(),
    )
    x_train = x[train_idx].contiguous()
    y_train = y[train_idx].clone().contiguous()
    x_eval = x[eval_idx].contiguous()
    y_eval = y[eval_idx].clone().contiguous()
    noise = cfg.label_noise if condition == "label_noise_40pct" else 0.0
    if noise > 0.0:
        rng = np.random.default_rng(seed * 1_000_003 + 49)
        mask = rng.random(len(y_train)) < noise
        noisy = y_train.numpy().copy()
        for pos in np.where(mask)[0]:
            old = int(noisy[pos])
            replacement = int(rng.integers(0, 9))
            if replacement >= old:
                replacement += 1
            noisy[pos] = replacement
        y_train = torch.tensor(noisy, dtype=torch.long)
    return TaskData(
        task="sklearn_digits",
        condition=condition,
        architecture="tiny_mlp",
        x_train=x_train,
        y_train=y_train,
        x_eval=x_eval,
        y_eval=y_eval,
        source="sklearn.datasets.load_digits",
        label_noise=noise,
    )


def make_batches(num_examples: int, batch_size: int, total_steps: int, seed: int) -> list[torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed * 1_000_003 + 491)
    return [torch.randint(0, num_examples, (batch_size,), generator=gen) for _ in range(total_steps)]


def optimizer_specs(cfg: Config) -> list[OptimizerSpec]:
    return [OptimizerSpec(name, cfg.lr, cfg.weight_decay) for name in OPTIMIZERS]


def optimizer_seed_salt(optimizer: str) -> int:
    return {
        "adamw": 101,
        "cautious_adamw": 211,
        "gaf_adamw": 307,
        "random_filter_adamw": 401,
    }[optimizer]


def transient_upper_bytes(spec: OptimizerSpec, param_bytes: int, microbatch_count: int) -> int:
    persistent = 2 * param_bytes
    if spec.optimizer == "cautious_adamw":
        return int(persistent + 4 * param_bytes + param_bytes // 4)
    if spec.optimizer in {"gaf_adamw", "random_filter_adamw"}:
        return int(persistent + (microbatch_count + 3) * param_bytes)
    return int(persistent + 2 * param_bytes)


def run_one(
    seed: int,
    task: TaskData,
    spec: OptimizerSpec,
    base_state: dict[str, torch.Tensor],
    batches: list[torch.Tensor],
    cfg: Config,
    logger: JsonlLogger,
    random_keep_counts: list[int] | None = None,
) -> tuple[dict[str, object], list[dict[str, object]], list[int]]:
    set_deterministic(seed + optimizer_seed_salt(spec.optimizer), cfg.torch_threads)
    device = resolve_device(cfg.device)
    model = TinyMLP().to(device)
    model.load_state_dict(base_state)
    task_x = task.x_train.to(device)
    task_y = task.y_train.to(device)
    eval_x = task.x_eval.to(device)
    eval_y = task.y_eval.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = ManualAdamW(params, spec)
    param_count, param_bytes = param_count_bytes(model)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    eval_rows: list[dict[str, object]] = []
    keep_fracs: list[float] = []
    cautious_fracs: list[float] = []
    grad_cosines: list[float] = []
    keep_counts: list[int] = []
    nonfinite_count = 0
    backward_calls = 0
    examples_seen = 0
    t0 = time.perf_counter()

    def append_eval(step: int) -> None:
        loss, acc = evaluate(model, eval_x, eval_y)
        eval_rows.append(
            {
                "run_id": cfg.run_id,
                "task": task.task,
                "condition": task.condition,
                "architecture": task.architecture,
                "seed": seed,
                "optimizer": spec.optimizer,
                "method_family": spec.method_family,
                "config_id": spec.config_id,
                "examples_seen": examples_seen,
                "step": step,
                "eval_loss": loss,
                "eval_acc": acc,
            }
        )

    append_eval(0)
    for step, batch_idx in enumerate(batches, start=1):
        model.train()
        xb = task_x[batch_idx.to(device)]
        yb = task_y[batch_idx.to(device)]
        try:
            if spec.optimizer in {"gaf_adamw", "random_filter_adamw"}:
                micro_vecs: list[torch.Tensor] = []
                micro_losses: list[float] = []
                for start in range(0, cfg.batch_size, cfg.microbatch_size):
                    loss, grads = compute_grad_list(model, params, xb[start : start + cfg.microbatch_size], yb[start : start + cfg.microbatch_size])
                    micro_losses.append(loss)
                    micro_vecs.append(flatten_grads(grads))
                    backward_calls += 1
                gmat = torch.stack(micro_vecs, dim=0)
                ref = gmat.mean(dim=0)
                if spec.optimizer == "gaf_adamw":
                    dots = torch.mv(gmat, ref)
                    keep_mask = dots.gt(0)
                    if int(keep_mask.sum().item()) == 0:
                        keep_mask = torch.ones_like(keep_mask, dtype=torch.bool)
                    cosine_denom = gmat.norm(dim=1).mul(ref.norm()).clamp_min(EPS)
                    grad_cosines.extend((dots / cosine_denom).detach().cpu().tolist())
                    selected = gmat[keep_mask]
                else:
                    if random_keep_counts is None:
                        raise ValueError("random_filter_adamw requires GAF keep counts")
                    keep_n = int(random_keep_counts[step - 1])
                    keep_n = max(1, min(keep_n, cfg.microbatch_count))
                    gen = torch.Generator(device="cpu").manual_seed(seed * 1_000_003 + step * 97 + 11)
                    chosen = torch.randperm(cfg.microbatch_count, generator=gen, device="cpu")[:keep_n].to(device)
                    keep_mask = torch.zeros(cfg.microbatch_count, dtype=torch.bool, device=device)
                    keep_mask[chosen] = True
                    selected = gmat[keep_mask]
                filtered = selected.mean(dim=0)
                assign_grads(params, unflatten_to_grads(filtered, params))
                keep_count = int(keep_mask.sum().item())
                keep_counts.append(keep_count)
                keep_fracs.append(keep_count / float(cfg.microbatch_count))
            else:
                loss, grads = compute_grad_list(model, params, xb, yb)
                backward_calls += 1
                assign_grads(params, grads)
            metrics = opt.step()
            cautious_fracs.append(float(metrics["cautious_mask_keep_frac"]))
        except FloatingPointError:
            nonfinite_count += 1
            logger.write("error", "train", step, "error", message=f"nonfinite in {spec.optimizer}", metrics={"nonfinite_count": nonfinite_count})
            break
        examples_seen += int(cfg.batch_size)
        if examples_seen % cfg.eval_every_examples == 0 or step == len(batches):
            append_eval(step)
            logger.write(
                "eval",
                "eval",
                step,
                "ok",
                metrics={
                    "eval_loss": eval_rows[-1]["eval_loss"],
                    "eval_acc": eval_rows[-1]["eval_acc"],
                    "examples_seen": examples_seen,
                    "backward_calls": backward_calls,
                },
                compute={"samples_seen": examples_seen, "optimizer_steps": step, "wall_clock_sec": time.perf_counter() - t0},
            )
    sync_if_cuda(device)
    wall = time.perf_counter() - t0
    final_loss = float(eval_rows[-1]["eval_loss"])
    final_acc = float(eval_rows[-1]["eval_acc"])
    auc = early_auc(eval_rows, cfg.example_budget)
    peak_gpu_mb = float(torch.cuda.max_memory_allocated(device) / 1024.0 / 1024.0) if device.type == "cuda" else 0.0
    summary = {
        "run_id": cfg.run_id,
        "task": task.task,
        "condition": task.condition,
        "task_cell": f"{task.task}__{task.condition}",
        "architecture": task.architecture,
        "seed": seed,
        "optimizer": spec.optimizer,
        "method_family": spec.method_family,
        "method_identity": spec.method_identity,
        "is_proxy": str(spec.optimizer in {"gaf_adamw", "random_filter_adamw"}).lower(),
        "proxy_target": "C-AdamW conflict-suppression mechanism proxy" if spec.optimizer in {"gaf_adamw", "random_filter_adamw"} else "",
        "config_id": spec.config_id,
        "lr": spec.lr,
        "weight_decay": spec.weight_decay,
        "beta1": spec.beta1,
        "beta2": spec.beta2,
        "example_budget": cfg.example_budget,
        "examples_seen": examples_seen,
        "steps_completed": len(keep_counts) if spec.optimizer in {"gaf_adamw", "random_filter_adamw"} else min(len(batches), int(examples_seen / cfg.batch_size)),
        "macro_batch_size": cfg.batch_size,
        "microbatch_size": cfg.microbatch_size,
        "microbatch_count": cfg.microbatch_count,
        "compute_multiplier": backward_calls / max(float(examples_seen / cfg.batch_size), 1.0),
        "backward_calls": backward_calls,
        "early_loss_auc": auc,
        "final_loss": final_loss,
        "final_acc": final_acc,
        "agreement_keep_frac_mean": finite_mean(keep_fracs) if keep_fracs else 1.0,
        "random_filter_keep_frac_mean": finite_mean(keep_fracs) if spec.optimizer == "random_filter_adamw" else "",
        "cautious_mask_keep_frac_mean": finite_mean(cautious_fracs) if spec.optimizer == "cautious_adamw" else "",
        "micro_grad_cos_mean": finite_mean(grad_cosines) if grad_cosines else "",
        "micro_grad_cos_std": finite_std(grad_cosines) if grad_cosines else "",
        "wall_time_sec": wall,
        "examples_per_sec": examples_seen / max(wall, EPS),
        "nonfinite_count": nonfinite_count,
        "state_bytes_persistent": opt.state_bytes(),
        "state_bytes_transient_upper": transient_upper_bytes(spec, param_bytes, cfg.microbatch_count),
        "param_count": param_count,
        "param_bytes": param_bytes,
        "grad_bytes": param_bytes,
        "peak_gpu_mem_mb": peak_gpu_mb,
        "max_rss_mb": maxrss_mb(),
        "source": SOURCE,
    }
    return summary, eval_rows, keep_counts


def aggregate(seed_rows: list[dict[str, object]]) -> tuple[list[dict[str, object]], dict[tuple[str, str], dict[str, object]]]:
    grouped: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in seed_rows:
        grouped.setdefault((str(row["task_cell"]), str(row["optimizer"])), []).append(row)
    out: list[dict[str, object]] = []
    best: dict[tuple[str, str], dict[str, object]] = {}
    for (task_cell, optimizer), rows in sorted(grouped.items()):
        first = rows[0]
        mean_row: dict[str, object] = {
            "source": SOURCE,
            "task": task_cell,
            "base_task": first["task"],
            "condition": first["condition"],
            "architecture": first["architecture"],
            "optimizer": optimizer,
            "method_family": first["method_family"],
            "method_identity": first["method_identity"],
            "is_proxy": first["is_proxy"],
            "proxy_target": first["proxy_target"],
            "config_id": first["config_id"],
            "lr": first["lr"],
            "weight_decay": first["weight_decay"],
            "seed_count": len(rows),
        }
        for key in (
            "final_loss",
            "final_acc",
            "early_loss_auc",
            "agreement_keep_frac_mean",
            "cautious_mask_keep_frac_mean",
            "compute_multiplier",
            "wall_time_sec",
            "nonfinite_count",
            "state_bytes_persistent",
            "state_bytes_transient_upper",
            "peak_gpu_mem_mb",
            "max_rss_mb",
        ):
            mean_row[f"{key}_mean"] = finite_mean(float(r[key]) for r in rows if r.get(key) != "")
            mean_row[f"{key}_std"] = finite_std(float(r[key]) for r in rows if r.get(key) != "")
        if optimizer == "random_filter_adamw":
            mean_row["random_filter_keep_frac_mean"] = finite_mean(float(r["random_filter_keep_frac_mean"]) for r in rows if r.get("random_filter_keep_frac_mean") != "")
        else:
            mean_row["random_filter_keep_frac_mean"] = ""
        out.append(mean_row)
        best[(task_cell, optimizer)] = mean_row
    return out, best


def seed_pairs(seed_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    task_cells = sorted({str(r["task_cell"]) for r in seed_rows})
    for task_cell in task_cells:
        adam_by_seed = {
            int(r["seed"]): r
            for r in seed_rows
            if str(r["task_cell"]) == task_cell and str(r["optimizer"]) == "adamw"
        }
        for optimizer in OPTIMIZERS:
            if optimizer == "adamw":
                continue
            cand_by_seed = {
                int(r["seed"]): r
                for r in seed_rows
                if str(r["task_cell"]) == task_cell and str(r["optimizer"]) == optimizer
            }
            signs_loss: list[str] = []
            signs_acc: list[str] = []
            signs_auc: list[str] = []
            for seed in sorted(set(adam_by_seed) & set(cand_by_seed)):
                a = adam_by_seed[seed]
                c = cand_by_seed[seed]
                loss_delta = float(c["final_loss"]) - float(a["final_loss"])
                acc_delta = float(c["final_acc"]) - float(a["final_acc"])
                auc_delta = rel_gap(float(c["early_loss_auc"]), float(a["early_loss_auc"]))
                signs_loss.append("-" if loss_delta < 0 else "+" if loss_delta > 0 else "0")
                signs_acc.append("+" if acc_delta > 0 else "-" if acc_delta < 0 else "0")
                signs_auc.append("-" if auc_delta < 0 else "+" if auc_delta > 0 else "0")
                out.append(
                    {
                        "source": SOURCE,
                        "task": task_cell,
                        "base_task": c["task"],
                        "condition": c["condition"],
                        "architecture": c["architecture"],
                        "seed": seed,
                        "optimizer": optimizer,
                        "method_family": c["method_family"],
                        "lr": c["lr"],
                        "candidate_config_id": c["config_id"],
                        "ref_optimizer": "adamw",
                        "ref_config_id": a["config_id"],
                        "final_loss_delta": loss_delta,
                        "final_acc_delta_pp": acc_delta * 100.0,
                        "early_auc_delta_frac": auc_delta,
                    }
                )
            out.append(
                {
                    "source": SOURCE,
                    "task": task_cell,
                    "base_task": next(iter(adam_by_seed.values()))["task"] if adam_by_seed else "",
                    "condition": next(iter(adam_by_seed.values()))["condition"] if adam_by_seed else "",
                    "architecture": next(iter(adam_by_seed.values()))["architecture"] if adam_by_seed else "",
                    "seed": "signs",
                    "optimizer": optimizer,
                    "method_family": optimizer,
                    "lr": next(iter(cand_by_seed.values()))["lr"] if cand_by_seed else "",
                    "candidate_config_id": next(iter(cand_by_seed.values()))["config_id"] if cand_by_seed else "",
                    "ref_optimizer": "adamw",
                    "ref_config_id": next(iter(adam_by_seed.values()))["config_id"] if adam_by_seed else "",
                    "final_loss_delta": "".join(signs_loss),
                    "final_acc_delta_pp": "".join(signs_acc),
                    "early_auc_delta_frac": "".join(signs_auc),
                }
            )
    return out


def normalized_rows(aggregate_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    by_task_opt = {(str(r["task"]), str(r["optimizer"])): r for r in aggregate_rows}
    out: list[dict[str, object]] = []
    for task_cell in sorted({str(r["task"]) for r in aggregate_rows}):
        adam = by_task_opt[(task_cell, "adamw")]
        random_row = by_task_opt.get((task_cell, "random_filter_adamw"))
        for optimizer in OPTIMIZERS:
            cand = by_task_opt.get((task_cell, optimizer))
            if cand is None:
                continue
            is_ref = optimizer == "adamw"
            loss_gap = 0.0 if is_ref else rel_gap(float(cand["final_loss_mean"]), float(adam["final_loss_mean"]))
            acc_gap = 0.0 if is_ref else float(cand["final_acc_mean"]) - float(adam["final_acc_mean"])
            early_gap = 0.0 if is_ref else rel_gap(float(cand["early_loss_auc_mean"]), float(adam["early_loss_auc_mean"]))
            dominated_by = ""
            if optimizer == "gaf_adamw" and random_row is not None:
                rand_loss = float(random_row["final_loss_mean"])
                rand_acc = float(random_row["final_acc_mean"])
                if rand_loss <= float(cand["final_loss_mean"]) and rand_acc >= float(cand["final_acc_mean"]):
                    dominated_by = "random_filter_adamw"
            state_saving = 1.0 - float(cand["state_bytes_persistent_mean"]) / max(float(adam["state_bytes_persistent_mean"]), EPS)
            out.append(
                {
                    "source": SOURCE,
                    "task": task_cell,
                    "base_task": cand["base_task"],
                    "condition": cand["condition"],
                    "architecture": cand["architecture"],
                    "seed": "",
                    "optimizer": optimizer,
                    "method_identity": cand["method_identity"],
                    "is_proxy": cand["is_proxy"],
                    "proxy_target": cand["proxy_target"],
                    "lr": cand["lr"],
                    "weight_decay": cand["weight_decay"],
                    "final_loss": cand["final_loss_mean"],
                    "final_acc": cand["final_acc_mean"],
                    "early_loss_auc": cand["early_loss_auc_mean"],
                    "ref_optimizer": "adamw",
                    "ref_final_loss": adam["final_loss_mean"],
                    "ref_final_acc": adam["final_acc_mean"],
                    "ref_early_loss_auc": adam["early_loss_auc_mean"],
                    "state_bytes_persistent": cand["state_bytes_persistent_mean"],
                    "state_bytes_transient_upper": cand["state_bytes_transient_upper_mean"],
                    "state_saving_vs_ref": state_saving,
                    "loss_gap_vs_ref": loss_gap,
                    "acc_gap_vs_ref_pp": acc_gap,
                    "early_auc_gap_vs_ref_frac": early_gap,
                    "loss_ok": str(True if is_ref else loss_gap <= 0.01).lower(),
                    "acc_ok": str(True if is_ref else acc_gap >= -0.005).lower(),
                    "early_ok": str(True if is_ref else early_gap <= 0.03).lower(),
                    "state_ok": "true",
                    "not_dominated": str(not dominated_by).lower(),
                    "dominated_by": dominated_by,
                    "gate_pass": "true" if is_ref else "",
                    "compute_multiplier": cand["compute_multiplier_mean"],
                    "wall_time_sec": cand["wall_time_sec_mean"],
                    "agreement_keep_frac_mean": cand["agreement_keep_frac_mean_mean"],
                    "cautious_mask_keep_frac_mean": cand["cautious_mask_keep_frac_mean_mean"],
                    "random_filter_keep_frac_mean": cand.get("random_filter_keep_frac_mean", ""),
                    "nonfinite_count": cand["nonfinite_count_mean"],
                }
            )
    return out


def gate_rows(aggregate_rows: list[dict[str, object]]) -> tuple[list[dict[str, object]], dict[str, object]]:
    by_task_opt = {(str(r["task"]), str(r["optimizer"])): r for r in aggregate_rows}
    rows: list[dict[str, object]] = []
    for task_cell in sorted({str(r["task"]) for r in aggregate_rows}):
        adam = by_task_opt[(task_cell, "adamw")]
        rand = by_task_opt.get((task_cell, "random_filter_adamw"))
        gaf = by_task_opt.get((task_cell, "gaf_adamw"))
        if gaf is None or rand is None:
            continue
        gain_vs_adam = -rel_gap(float(gaf["early_loss_auc_mean"]), float(adam["early_loss_auc_mean"]))
        gain_vs_rand = -rel_gap(float(gaf["early_loss_auc_mean"]), float(rand["early_loss_auc_mean"]))
        loss_harm_vs_adam = rel_gap(float(gaf["final_loss_mean"]), float(adam["final_loss_mean"]))
        acc_gap_vs_adam = float(gaf["final_acc_mean"]) - float(adam["final_acc_mean"])
        loss_harm_vs_rand = rel_gap(float(gaf["final_loss_mean"]), float(rand["final_loss_mean"]))
        acc_gap_vs_rand = float(gaf["final_acc_mean"]) - float(rand["final_acc_mean"])
        stressed = str(gaf["condition"]) == "label_noise_40pct"
        pass_cell = (
            gain_vs_adam >= 0.03
            and gain_vs_rand >= 0.03
            and loss_harm_vs_adam <= 0.01
            and acc_gap_vs_adam >= -0.005
            and loss_harm_vs_rand <= 0.01
            and acc_gap_vs_rand >= -0.005
        )
        clean_regression = (not stressed) and (rel_gap(float(gaf["early_loss_auc_mean"]), float(adam["early_loss_auc_mean"])) > 0.03 or loss_harm_vs_adam > 0.01 or acc_gap_vs_adam < -0.005)
        rows.append(
            {
                "task": task_cell,
                "condition": gaf["condition"],
                "gaf_early_auc": gaf["early_loss_auc_mean"],
                "adamw_early_auc": adam["early_loss_auc_mean"],
                "random_early_auc": rand["early_loss_auc_mean"],
                "gaf_gain_vs_adamw_frac": gain_vs_adam,
                "gaf_gain_vs_random_frac": gain_vs_rand,
                "gaf_final_loss": gaf["final_loss_mean"],
                "adamw_final_loss": adam["final_loss_mean"],
                "random_final_loss": rand["final_loss_mean"],
                "gaf_final_acc": gaf["final_acc_mean"],
                "adamw_final_acc": adam["final_acc_mean"],
                "random_final_acc": rand["final_acc_mean"],
                "gaf_keep_frac": gaf["agreement_keep_frac_mean_mean"],
                "random_keep_frac": rand.get("random_filter_keep_frac_mean", ""),
                "stressed": stressed,
                "cell_pass": pass_cell,
                "clean_regression": clean_regression,
            }
        )
    stressed_pass = any(bool(r["cell_pass"]) for r in rows if bool(r["stressed"]))
    clean_regress = any(bool(r["clean_regression"]) for r in rows)
    decision = "follow_up" if stressed_pass and not clean_regress else "stop_archive_or_narrow_revision"
    return rows, {"decision": decision, "stressed_pass": stressed_pass, "clean_regression": clean_regress}


def run_probe(args: argparse.Namespace) -> dict[str, object]:
    run_id = args.run_id or f"C49_gradient_agreement_filtering_proxy_{utc_now().replace('-', '').replace(':', '').replace('T', 'T').replace('Z', 'Z')}"
    output_dir = args.output_dir or (OWNED / "artifacts" / run_id)
    if args.smoke:
        run_id = args.run_id or "C49_smoke_compile"
        output_dir = args.output_dir or (OWNED / "artifacts" / run_id)
        args.seeds = str(parse_csv_ints(args.seeds)[0])
        args.example_budget = min(args.example_budget, 256)
    cfg = Config(
        seeds=parse_csv_ints(args.seeds),
        conditions=tuple(part.strip() for part in args.conditions.split(",") if part.strip()),
        example_budget=int(args.example_budget),
        batch_size=int(args.batch_size),
        microbatch_size=int(args.microbatch_size),
        eval_every_examples=int(args.eval_every_examples),
        train_size=int(args.train_size),
        eval_size=int(args.eval_size),
        label_noise=float(args.label_noise),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        device=args.device,
        torch_threads=int(args.torch_threads),
        output_dir=output_dir,
        report_path=args.report_path,
        run_id=run_id,
        smoke=bool(args.smoke),
    )
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    logger = JsonlLogger(cfg.output_dir / "events.jsonl", cfg.run_id)
    logger.write(
        "run_start",
        "setup",
        0,
        "starting",
        config={
            "seeds": cfg.seeds,
            "conditions": cfg.conditions,
            "example_budget": cfg.example_budget,
            "batch_size": cfg.batch_size,
            "microbatch_size": cfg.microbatch_size,
            "microbatch_count": cfg.microbatch_count,
            "device": cfg.device,
            "platform": platform.platform(),
            "torch": torch.__version__,
        },
        message="C49 fast-lane proxy start",
    )
    all_seed_rows: list[dict[str, object]] = []
    all_eval_rows: list[dict[str, object]] = []
    total_steps = max(1, cfg.example_budget // cfg.batch_size)
    for seed in cfg.seeds:
        for condition in cfg.conditions:
            set_deterministic(seed, cfg.torch_threads)
            task = load_digits_task(seed, condition, cfg)
            device = resolve_device(cfg.device)
            base_model = TinyMLP().to(device)
            base_state = {k: v.detach().clone() for k, v in base_model.state_dict().items()}
            batches = make_batches(task.x_train.shape[0], cfg.batch_size, total_steps, seed + len(condition) * 37)
            gaf_keep_counts: list[int] | None = None
            for spec in optimizer_specs(cfg):
                if spec.optimizer == "random_filter_adamw" and gaf_keep_counts is None:
                    raise RuntimeError("random_filter_adamw scheduled before gaf_adamw")
                summary, curves, keep_counts = run_one(seed, task, spec, base_state, batches, cfg, logger, random_keep_counts=gaf_keep_counts)
                all_seed_rows.append(summary)
                all_eval_rows.extend(curves)
                if spec.optimizer == "gaf_adamw":
                    gaf_keep_counts = keep_counts
    aggregate_rows, _ = aggregate(all_seed_rows)
    pair_rows = seed_pairs(all_seed_rows)
    norm_rows = normalized_rows(aggregate_rows)
    gates, gate_summary = gate_rows(aggregate_rows)
    paths = {
        "seed_results_csv": cfg.output_dir / "seed_results.csv",
        "eval_curves_csv": cfg.output_dir / "eval_curves.csv",
        "aggregate_csv": cfg.output_dir / "aggregate_metrics.csv",
        "normalized_csv": cfg.output_dir / "normalized_methodology.csv",
        "seed_pairs_csv": cfg.output_dir / "seed_pairs.csv",
        "gate_csv": cfg.output_dir / "gate_c49.csv",
        "summary_json": cfg.output_dir / "summary.json",
        "events_jsonl": cfg.output_dir / "events.jsonl",
    }
    write_csv(paths["seed_results_csv"], all_seed_rows)
    write_csv(paths["eval_curves_csv"], all_eval_rows)
    write_csv(paths["aggregate_csv"], aggregate_rows)
    write_csv(paths["normalized_csv"], norm_rows)
    write_csv(paths["seed_pairs_csv"], pair_rows)
    write_csv(paths["gate_csv"], gates)
    summary = {
        "run_id": cfg.run_id,
        "decision": gate_summary["decision"],
        "gate_summary": gate_summary,
        "paths": {k: str(v) for k, v in paths.items()},
        "config": {
            "seeds": cfg.seeds,
            "conditions": cfg.conditions,
            "example_budget": cfg.example_budget,
            "batch_size": cfg.batch_size,
            "microbatch_size": cfg.microbatch_size,
            "microbatch_count": cfg.microbatch_count,
            "train_size": cfg.train_size,
            "eval_size": cfg.eval_size,
            "label_noise": cfg.label_noise,
            "lr": cfg.lr,
            "weight_decay": cfg.weight_decay,
            "device": cfg.device,
            "torch_threads": cfg.torch_threads,
            "smoke": cfg.smoke,
        },
    }
    write_json(paths["summary_json"], summary)
    logger.write("run_end", "done", len(all_seed_rows), "completed", metrics={"seed_rows": len(all_seed_rows)}, artifacts=summary["paths"])
    print(json.dumps(json_safe(summary), indent=2, sort_keys=True))
    return summary


def run_methodology_gate(args: argparse.Namespace) -> int:
    out_dir = args.gate_out_dir or (args.output_dir / "methodology_gate")
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "uv",
        "run",
        "python",
        str(ROOT / "research/cycle-methodology-gate-cli/methodology_gate_cli.py"),
        "--normalized-csv",
        str(args.output_dir / "normalized_methodology.csv"),
        "--seed-csv",
        str(args.output_dir / "seed_pairs.csv"),
        "--source",
        SOURCE,
        "--out-dir",
        str(out_dir),
    ]
    completed = subprocess.run(cmd, cwd=str(ROOT), text=True, capture_output=True, check=False)
    write_json(
        out_dir / "methodology_gate_command.json",
        {
            "command": " ".join(shlex.quote(part) for part in cmd),
            "returncode": completed.returncode,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
            "out_dir": str(out_dir),
        },
    )
    if completed.stdout.strip():
        print(completed.stdout)
    if completed.stderr.strip():
        print(completed.stderr, file=sys.stderr)
    return int(completed.returncode)


def table(rows: list[dict[str, object]], columns: list[str]) -> list[str]:
    out = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in rows:
        out.append("| " + " | ".join(str(row.get(c, "")) for c in columns) + " |")
    return out


def load_methodology_summary(output_dir: Path) -> dict[str, object]:
    path = output_dir / "methodology_gate/summary.json"
    if path.exists():
        return read_json(path)  # type: ignore[return-value]
    return {}


def write_report(args: argparse.Namespace) -> None:
    summary = read_json(args.output_dir / "summary.json")  # type: ignore[assignment]
    aggregate_rows = read_csv(args.output_dir / "aggregate_metrics.csv")
    gate = read_csv(args.output_dir / "gate_c49.csv")
    signs = [r for r in read_csv(args.output_dir / "seed_pairs.csv") if r.get("seed") == "signs"]
    methodology = load_methodology_summary(args.output_dir)
    methodology_path = args.output_dir / "methodology_gate"
    metrics_display: list[dict[str, object]] = []
    for r in aggregate_rows:
        keep_value = r["agreement_keep_frac_mean_mean"]
        if r["optimizer"] == "cautious_adamw":
            keep_value = r.get("cautious_mask_keep_frac_mean_mean", "")
        metrics_display.append(
            {
                "task": r["task"],
                "optimizer": r["optimizer"],
                "early_auc": fmt_float(r["early_loss_auc_mean"]),
                "final_loss": fmt_float(r["final_loss_mean"]),
                "final_acc": fmt_float(r["final_acc_mean"]),
                "keep": fmt_float(keep_value),
                "random_keep": fmt_float(r.get("random_filter_keep_frac_mean", "")),
                "compute_x": fmt_float(r["compute_multiplier_mean"], 2),
                "wall_s": fmt_float(r["wall_time_sec_mean"], 2),
                "persistent": fmt_float(r["state_bytes_persistent_mean"], 0),
                "transient": fmt_float(r["state_bytes_transient_upper_mean"], 0),
                "nonfinite": fmt_float(r["nonfinite_count_mean"], 0),
            }
        )
    gate_display: list[dict[str, object]] = []
    for r in gate:
        gate_display.append(
            {
                "task": r["task"],
                "gaf_gain_adamw": fmt_float(float(r["gaf_gain_vs_adamw_frac"]) * 100.0, 2) + "%",
                "gaf_gain_random": fmt_float(float(r["gaf_gain_vs_random_frac"]) * 100.0, 2) + "%",
                "pass": r["cell_pass"],
                "clean_reg": r["clean_regression"],
            }
        )
    sign_display = [
        {
            "task": r["task"],
            "optimizer": r["optimizer"],
            "loss": r["final_loss_delta"],
            "acc": r["final_acc_delta_pp"],
            "early_auc": r["early_auc_delta_frac"],
        }
        for r in signs
    ]
    methodology_flags: list[dict[str, object]] = []
    if methodology:
        for row in methodology.get("flags", [])[:12]:  # type: ignore[union-attr]
            methodology_flags.append(
                {
                    "check": row.get("check", ""),
                    "status": row.get("status", ""),
                    "severity": row.get("severity", ""),
                    "evidence": str(row.get("evidence", ""))[:160],
                }
            )
    command_json = args.output_dir / "methodology_gate/methodology_gate_command.json"
    gate_summary = summary.get("gate_summary", {})  # type: ignore[union-attr]
    decision = summary.get("decision", "")  # type: ignore[union-attr]
    recommendation = (
        "Stop/archive or narrow revision. GAF did not satisfy the predeclared follow-up criterion."
        if decision != "follow_up"
        else "Recommend follow-up. GAF satisfied the predeclared stressed-cell early-AUC/no-harm criterion."
    )
    methodology_table_lines = table(methodology_flags, ["check", "status", "severity", "evidence"]) if methodology_flags else ["- Methodology output was missing or empty."]
    lines = [
        "# C49 Gradient Agreement Filtering Proxy",
        "",
        "## Proxy/source warning",
        "",
        "This is a sklearn-digits fast-lane proxy/falsification probe for a possible C-AdamW mechanism. It is not a reproduction and does not establish external optimizer superiority. GAF changes microbatch aggregation before AdamW rather than only changing the optimizer update.",
        "",
        "## Run",
        "",
        f"- Run ID: `{summary['run_id']}`",  # type: ignore[index]
        f"- Output dir: `{args.output_dir}`",
        f"- Methodology output path: `{methodology_path}`",
        f"- Methodology command capture: `{command_json}`",
        "- Stress choice: 40% training-label noise, chosen because it directly creates conflicting microbatch gradients while preserving the same macro examples per update.",
        f"- Macro batch: {summary['config']['batch_size']} examples; microbatch count: {summary['config']['microbatch_count']} x {summary['config']['microbatch_size']} examples.",  # type: ignore[index]
        "- Compute multiplier: AdamW/C-AdamW use 1 backward per macro update; GAF/random-filter use one backward per microbatch.",
        "",
        "## Commands",
        "",
        "```bash",
        "uv run python /workspace/research/cycle-gradient-agreement-filtering-proxy/gradient_agreement_filtering_proxy.py run --smoke --device cpu --seeds 0,1,2",
        f"uv run python /workspace/research/cycle-gradient-agreement-filtering-proxy/gradient_agreement_filtering_proxy.py run --device cpu --seeds 0,1,2 --conditions clean_iid,label_noise_40pct --example-budget 4096 --batch-size 64 --microbatch-size 8 --eval-every-examples 512 --run-id {summary['run_id']}",  # type: ignore[index]
        f"uv run python /workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py --normalized-csv {args.output_dir / 'normalized_methodology.csv'} --seed-csv {args.output_dir / 'seed_pairs.csv'} --source C49 --out-dir {methodology_path}",
        f"uv run python /workspace/research/cycle-gradient-agreement-filtering-proxy/gradient_agreement_filtering_proxy.py report --output-dir {args.output_dir}",
        "```",
        "",
        "## Metrics",
        "",
        *table(metrics_display, ["task", "optimizer", "early_auc", "final_loss", "final_acc", "keep", "random_keep", "compute_x", "wall_s", "persistent", "transient", "nonfinite"]),
        "",
        "## Gate Table",
        "",
        *table(gate_display, ["task", "gaf_gain_adamw", "gaf_gain_random", "pass", "clean_reg"]),
        "",
        "## Seed Signs",
        "",
        "Signs are candidate minus AdamW: final loss and early AUC prefer `-`; final accuracy prefers `+`.",
        "",
        *table(sign_display, ["task", "optimizer", "loss", "acc", "early_auc"]),
        "",
        "## Methodology Gate",
        "",
        f"- Methodology decision: `{methodology.get('summary', {}).get('decision', 'missing') if methodology else 'missing'}`",
        f"- Caught flags: `{methodology.get('summary', {}).get('caught_flag_count', 'missing') if methodology else 'missing'}`",
        "",
        *methodology_table_lines,
        "",
        "## Recommendation",
        "",
        f"{recommendation} Gate summary: `{json.dumps(json_safe(gate_summary), sort_keys=True)}`.",
        "",
        "## Changed Files",
        "",
        "- `/workspace/research/cycle-gradient-agreement-filtering-proxy/gradient_agreement_filtering_proxy.py`",
        "- `/workspace/reports/C49_gradient_agreement_filtering_proxy.md`",
        "",
        "## Limitations",
        "",
        "- sklearn digits only; MNIST/Fashion was not included to keep the fast-lane probe bounded.",
        "- GAF uses a simple predeclared rule: keep microbatches with positive dot product against the all-microbatch mean gradient; random filter uses the same per-step keep count without agreement.",
        "- Transient bytes are analytic upper estimates for optimizer/microbatch workspace, not profiler peak allocations.",
        "- Three seeds are enough for proxy falsification but not for a broad optimizer-quality claim.",
    ]
    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(str(args.report_path))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run")
    run.add_argument("--seeds", default="0,1,2")
    run.add_argument("--conditions", default="clean_iid,label_noise_40pct")
    run.add_argument("--example-budget", type=int, default=4096)
    run.add_argument("--batch-size", type=int, default=64)
    run.add_argument("--microbatch-size", type=int, default=8)
    run.add_argument("--eval-every-examples", type=int, default=512)
    run.add_argument("--train-size", type=int, default=1200)
    run.add_argument("--eval-size", type=int, default=450)
    run.add_argument("--label-noise", type=float, default=0.40)
    run.add_argument("--lr", type=float, default=0.003)
    run.add_argument("--weight-decay", type=float, default=0.0)
    run.add_argument("--device", default="cpu")
    run.add_argument("--torch-threads", type=int, default=2)
    run.add_argument("--output-dir", type=Path, default=None)
    run.add_argument("--report-path", type=Path, default=REPORT)
    run.add_argument("--run-id", default="")
    run.add_argument("--smoke", action="store_true")
    gate = sub.add_parser("gate")
    gate.add_argument("--output-dir", type=Path, required=True)
    gate.add_argument("--gate-out-dir", type=Path, default=None)
    report = sub.add_parser("report")
    report.add_argument("--output-dir", type=Path, required=True)
    report.add_argument("--report-path", type=Path, default=REPORT)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.cmd == "run":
        run_probe(args)
        return 0
    if args.cmd == "gate":
        return run_methodology_gate(args)
    if args.cmd == "report":
        write_report(args)
        return 0
    raise AssertionError(args.cmd)


if __name__ == "__main__":
    raise SystemExit(main())
