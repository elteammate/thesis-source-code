#!/usr/bin/env python3
"""C25 cheap oracle-bound layerwise optimizer-state allocation probe.

The probe asks whether a static per-layer optimizer-state assignment has oracle
value beyond uniform, size-only, and random same-byte controls. It intentionally
uses tiny MLPs and bounded assignment grids so failures are cheap.
"""

from __future__ import annotations

import argparse
import csv
import itertools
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
FAMILIES = ("adamw", "vonly_adamw", "nesterov", "adafactor_factored_v_proxy")
EPS = 1.0e-12


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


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
            f.write(json.dumps(row, sort_keys=True) + "\n")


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
class AssignmentSpec:
    name: str
    layer_families: tuple[tuple[str, str], ...]
    state_bytes: int
    tags: tuple[str, ...]

    def family_for_layer(self, layer_name: str) -> str:
        mapping = dict(self.layer_families)
        return mapping[layer_name]

    @property
    def signature(self) -> str:
        return ",".join(f"{layer}:{family}" for layer, family in self.layer_families)


@dataclass(frozen=True)
class RunSpec:
    assignment: AssignmentSpec
    adaptive_lr: float
    momentum_lr: float

    @property
    def name(self) -> str:
        return f"{self.assignment.name}|a{self.adaptive_lr:g}|m{self.momentum_lr:g}"


@dataclass(frozen=True)
class Config:
    tasks: tuple[str, ...]
    seeds: tuple[int, ...]
    steps: int
    early_steps: int
    eval_every: int
    batch_size: int
    digits_train_size: int
    digits_eval_size: int
    image_train_size: int
    image_eval_size: int
    adaptive_lrs: tuple[float, ...]
    momentum_lrs: tuple[float, ...]
    weight_decay: float
    device: str
    torch_threads: int
    random_controls: int
    output_dir: Path
    report_path: Path
    run_id: str
    smoke: bool


class LayerwiseOptimizer:
    """Small optimizer with per-Linear-layer family assignments."""

    def __init__(
        self,
        model: nn.Module,
        assignment: AssignmentSpec,
        adaptive_lr: float,
        momentum_lr: float,
        weight_decay: float,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1.0e-8,
    ) -> None:
        self.named_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        self.assignment = assignment
        self.adaptive_lr = adaptive_lr
        self.momentum_lr = momentum_lr
        self.weight_decay = weight_decay
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.step_idx = 0
        self.state = [self._init_state(name, p) for name, p in self.named_params]

    def _family(self, name: str) -> str:
        return self.assignment.family_for_layer(layer_name_from_param(name))

    def _init_state(self, name: str, p: nn.Parameter) -> dict[str, object]:
        family = self._family(name)
        if family == "adamw":
            return {"m": torch.zeros_like(p), "v": torch.zeros_like(p)}
        if family == "vonly_adamw":
            return {"v": torch.zeros_like(p)}
        if family == "nesterov":
            return {"m": torch.zeros_like(p)}
        if family == "adafactor_factored_v_proxy":
            shape = matrix_shape(p)
            if shape is None:
                return {"v": torch.zeros_like(p), "factored": False}
            rows, cols = shape
            return {
                "row": torch.zeros(rows, dtype=p.dtype, device=p.device),
                "col": torch.zeros(cols, dtype=p.dtype, device=p.device),
                "factored": True,
            }
        raise ValueError(f"unknown family: {family}")

    def zero_grad(self, set_to_none: bool = True) -> None:
        for _, p in self.named_params:
            p.grad = None if set_to_none else torch.zeros_like(p)

    @torch.no_grad()
    def step(self) -> None:
        self.step_idx += 1
        for (name, p), st in zip(self.named_params, self.state):
            if p.grad is None:
                continue
            grad = p.grad
            if not torch.isfinite(grad).all():
                raise FloatingPointError(f"nonfinite gradient in {name}")
            family = self._family(name)
            lr = self.momentum_lr if family == "nesterov" else self.adaptive_lr
            if self.weight_decay:
                p.mul_(1.0 - lr * self.weight_decay)
            if family == "adamw":
                self._adamw_step(p, grad, st)
            elif family == "vonly_adamw":
                self._vonly_step(p, grad, st)
            elif family == "nesterov":
                self._nesterov_step(p, grad, st)
            elif family == "adafactor_factored_v_proxy":
                self._adafactor_step(p, grad, st)
            else:
                raise ValueError(f"unknown family: {family}")

    def _adamw_step(self, p: torch.Tensor, grad: torch.Tensor, st: dict[str, object]) -> None:
        m = tensor_state(st, "m")
        v = tensor_state(st, "v")
        m.mul_(self.beta1).add_(grad, alpha=1.0 - self.beta1)
        v.mul_(self.beta2).addcmul_(grad, grad, value=1.0 - self.beta2)
        m_hat = m / max(1.0 - self.beta1**self.step_idx, EPS)
        v_hat = v / max(1.0 - self.beta2**self.step_idx, EPS)
        p.addcdiv_(m_hat, v_hat.sqrt().add_(self.eps), value=-self.adaptive_lr)

    def _vonly_step(self, p: torch.Tensor, grad: torch.Tensor, st: dict[str, object]) -> None:
        v = tensor_state(st, "v")
        v.mul_(self.beta2).addcmul_(grad, grad, value=1.0 - self.beta2)
        v_hat = v / max(1.0 - self.beta2**self.step_idx, EPS)
        p.addcdiv_(grad, v_hat.sqrt().add_(self.eps), value=-self.adaptive_lr)

    def _nesterov_step(self, p: torch.Tensor, grad: torch.Tensor, st: dict[str, object]) -> None:
        m = tensor_state(st, "m")
        m.mul_(self.beta1).add_(grad)
        direction = grad.add(m, alpha=self.beta1)
        p.add_(direction, alpha=-self.momentum_lr)

    def _adafactor_step(self, p: torch.Tensor, grad: torch.Tensor, st: dict[str, object]) -> None:
        if not bool(st["factored"]):
            self._vonly_step(p, grad, st)
            return
        row = tensor_state(st, "row")
        col = tensor_state(st, "col")
        g2 = grad.reshape(row.numel(), col.numel()).square()
        row.mul_(self.beta2).add_(g2.mean(dim=1), alpha=1.0 - self.beta2)
        col.mul_(self.beta2).add_(g2.mean(dim=0), alpha=1.0 - self.beta2)
        row_hat = row / max(1.0 - self.beta2**self.step_idx, EPS)
        col_hat = col / max(1.0 - self.beta2**self.step_idx, EPS)
        denom2 = row_hat[:, None] * col_hat[None, :] / row_hat.mean().clamp_min(self.eps)
        update = grad.reshape_as(denom2) / denom2.sqrt().add_(self.eps)
        update = clip_by_rms(update, 1.0).reshape_as(p)
        p.add_(update, alpha=-self.adaptive_lr)


def tensor_state(st: dict[str, object], key: str) -> torch.Tensor:
    value = st[key]
    if not torch.is_tensor(value):
        raise TypeError(f"{key} is not a tensor")
    return value


def clip_by_rms(update: torch.Tensor, clip_rms: float) -> torch.Tensor:
    rms = update.pow(2).mean().sqrt()
    return update / torch.clamp(rms / max(clip_rms, EPS), min=1.0)


def matrix_shape(p: torch.Tensor) -> tuple[int, int] | None:
    if p.ndim < 2 or p.numel() == 0:
        return None
    rows = int(p.shape[0])
    cols = int(p.numel() // rows)
    if rows <= 1 or cols <= 1:
        return None
    return rows, cols


def layer_name_from_param(param_name: str) -> str:
    return param_name.rsplit(".", 1)[0]


def parse_csv_ints(text: str) -> tuple[int, ...]:
    values = tuple(int(part.strip()) for part in text.split(",") if part.strip())
    if not values:
        raise ValueError("at least one integer is required")
    return values


def parse_csv_floats(text: str) -> tuple[float, ...]:
    values = tuple(float(part.strip()) for part in text.split(",") if part.strip())
    if not values:
        raise ValueError("at least one float is required")
    return values


def parse_csv_strs(text: str) -> tuple[str, ...]:
    values = tuple(part.strip() for part in text.split(",") if part.strip())
    if not values:
        raise ValueError("at least one task is required")
    return values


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
    salt = 13_003 if name == "mnist" else 17_017
    rng = np.random.default_rng(seed + salt)
    train_n = min(cfg.image_train_size, len(train_ds))
    eval_n = min(cfg.image_eval_size, len(eval_ds))
    train_idx = rng.choice(len(train_ds), size=train_n, replace=False)
    eval_idx = rng.choice(len(eval_ds), size=eval_n, replace=False)
    x_train = torch.stack([image_to_tensor(train_ds[int(i)]["image"]) for i in train_idx])
    y_train = torch.tensor([int(train_ds[int(i)]["label"]) for i in train_idx], dtype=torch.long)
    x_eval = torch.stack([image_to_tensor(eval_ds[int(i)]["image"]) for i in eval_idx])
    y_eval = torch.tensor([int(eval_ds[int(i)]["label"]) for i in eval_idx], dtype=torch.long)
    return TaskData(name, 28 * 28, 128, x_train, y_train, x_eval, y_eval, f"datasets.load_from_disk({path})")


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
    return TaskData("sklearn_digits", 64, 96, x[train_idx], y[train_idx], x[eval_idx], y[eval_idx], "sklearn.datasets.load_digits")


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
            total_loss += float(F.cross_entropy(logits, yb, reduction="sum").item())
            correct += int((logits.argmax(dim=1) == yb).sum().item())
            total += int(yb.numel())
    return float(total_loss / max(total, 1)), float(correct / max(total, 1))


def linear_layer_names(model: nn.Module) -> tuple[str, ...]:
    return tuple(name for name, module in model.named_modules() if isinstance(module, nn.Linear))


def layer_param_numels(model: nn.Module) -> dict[str, int]:
    out = {layer: 0 for layer in linear_layer_names(model)}
    for name, p in model.named_parameters():
        layer = layer_name_from_param(name)
        if layer in out:
            out[layer] += int(p.numel())
    return out


def state_bytes_for_param(family: str, p: torch.Tensor) -> int:
    elem = p.element_size()
    if family == "adamw":
        return int(2 * p.numel() * elem)
    if family in {"vonly_adamw", "nesterov"}:
        return int(p.numel() * elem)
    if family == "adafactor_factored_v_proxy":
        shape = matrix_shape(p)
        if shape is None:
            return int(p.numel() * elem)
        rows, cols = shape
        return int((rows + cols) * elem)
    raise ValueError(f"unknown family: {family}")


def state_bytes_for_assignment(model: nn.Module, mapping: dict[str, str]) -> int:
    total = 0
    for name, p in model.named_parameters():
        layer = layer_name_from_param(name)
        if layer in mapping:
            total += state_bytes_for_param(mapping[layer], p)
    return int(total)


def assignment_name(mapping: dict[str, str], layers: tuple[str, ...]) -> str:
    short = {
        "adamw": "A",
        "vonly_adamw": "V",
        "nesterov": "N",
        "adafactor_factored_v_proxy": "F",
    }
    return "assign_" + "".join(short[mapping[layer]] for layer in layers)


def make_assignment(mapping: dict[str, str], layers: tuple[str, ...], state_bytes: int, tags: Iterable[str]) -> AssignmentSpec:
    return AssignmentSpec(
        name=assignment_name(mapping, layers),
        layer_families=tuple((layer, mapping[layer]) for layer in layers),
        state_bytes=state_bytes,
        tags=tuple(sorted(set(tags))),
    )


def size_only_mapping(model: nn.Module, layers: tuple[str, ...], budget_bytes: int) -> dict[str, str]:
    mapping = {layer: "adafactor_factored_v_proxy" for layer in layers}
    sizes = layer_param_numels(model)
    for layer, _ in sorted(sizes.items(), key=lambda item: item[1], reverse=True):
        trial = dict(mapping)
        trial[layer] = "adamw"
        if state_bytes_for_assignment(model, trial) <= budget_bytes:
            mapping = trial
    for layer, _ in sorted(sizes.items(), key=lambda item: item[1], reverse=True):
        if mapping[layer] != "adafactor_factored_v_proxy":
            continue
        trial = dict(mapping)
        trial[layer] = "vonly_adamw"
        if state_bytes_for_assignment(model, trial) <= budget_bytes:
            mapping = trial
    return mapping


def build_assignments(model: nn.Module, cfg: Config) -> tuple[list[AssignmentSpec], int, dict[str, object]]:
    layers = linear_layer_names(model)
    uniform_v = {layer: "vonly_adamw" for layer in layers}
    budget_bytes = state_bytes_for_assignment(model, uniform_v)
    specs: dict[str, AssignmentSpec] = {}

    for family in FAMILIES:
        mapping = {layer: family for layer in layers}
        bytes_used = state_bytes_for_assignment(model, mapping)
        tags = {"uniform"}
        if bytes_used <= budget_bytes:
            tags.add("same_budget")
        else:
            tags.add("over_budget_reference")
        spec = make_assignment(mapping, layers, bytes_used, tags)
        spec = AssignmentSpec(f"uniform_{family}", spec.layer_families, spec.state_bytes, spec.tags)
        specs[spec.signature] = spec

    for combo in itertools.product(FAMILIES, repeat=len(layers)):
        mapping = {layer: family for layer, family in zip(layers, combo)}
        bytes_used = state_bytes_for_assignment(model, mapping)
        if bytes_used <= budget_bytes:
            spec = make_assignment(mapping, layers, bytes_used, {"oracle_candidate", "same_budget"})
            if spec.signature in specs:
                old = specs[spec.signature]
                specs[spec.signature] = AssignmentSpec(old.name, old.layer_families, old.state_bytes, tuple(sorted(set(old.tags) | set(spec.tags))))
            else:
                specs[spec.signature] = spec

    size_mapping = size_only_mapping(model, layers, budget_bytes)
    size_signature = ",".join(f"{layer}:{size_mapping[layer]}" for layer in layers)
    if size_signature in specs:
        old = specs[size_signature]
        specs[size_signature] = AssignmentSpec(old.name, old.layer_families, old.state_bytes, tuple(sorted(set(old.tags) | {"size_only"})))

    candidates = [s for s in specs.values() if "same_budget" in s.tags and "uniform" not in s.tags]
    close = [s for s in candidates if s.state_bytes >= int(0.85 * budget_bytes)]
    pool = close if close else candidates
    rng = random.Random(25_025 + len(layers) + budget_bytes)
    rng.shuffle(pool)
    for spec in pool[: cfg.random_controls]:
        old = specs[spec.signature]
        specs[spec.signature] = AssignmentSpec(old.name, old.layer_families, old.state_bytes, tuple(sorted(set(old.tags) | {"random_same_budget"})))

    meta = {
        "layers": list(layers),
        "layer_numels": layer_param_numels(model),
        "budget_bytes": budget_bytes,
        "num_assignments": len(specs),
    }
    return sorted(specs.values(), key=lambda s: (s.state_bytes, s.name)), budget_bytes, meta


def build_run_specs(assignments: list[AssignmentSpec], cfg: Config) -> list[RunSpec]:
    specs: list[RunSpec] = []
    for assignment in assignments:
        families = {family for _, family in assignment.layer_families}
        adaptive_lrs = cfg.adaptive_lrs if families - {"nesterov"} else (cfg.adaptive_lrs[0],)
        momentum_lrs = cfg.momentum_lrs if "nesterov" in families else (cfg.momentum_lrs[0],)
        for adaptive_lr in adaptive_lrs:
            for momentum_lr in momentum_lrs:
                specs.append(RunSpec(assignment, adaptive_lr, momentum_lr))
    return specs


def run_one(
    seed: int,
    task: TaskData,
    run_spec: RunSpec,
    base_state: dict[str, torch.Tensor],
    batches: list[torch.Tensor],
    cfg: Config,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    set_deterministic(seed, cfg.torch_threads)
    device = torch.device(cfg.device)
    model = TinyMLP(task.in_dim, task.hidden).to(device)
    model.load_state_dict({k: v.clone().to(device) for k, v in base_state.items()})
    optimizer = LayerwiseOptimizer(
        model,
        run_spec.assignment,
        adaptive_lr=run_spec.adaptive_lr,
        momentum_lr=run_spec.momentum_lr,
        weight_decay=cfg.weight_decay,
    )
    x_train = task.x_train.to(device)
    y_train = task.y_train.to(device)
    x_eval = task.x_eval.to(device)
    y_eval = task.y_eval.to(device)

    curve: list[tuple[int, float]] = []
    step_rows: list[dict[str, object]] = []
    started = time.perf_counter()
    initial_loss, initial_acc = evaluate(model, x_eval, y_eval)
    last_eval_loss, last_eval_acc = initial_loss, initial_acc
    curve.append((0, initial_loss))
    nonfinite = False
    steps_completed = 0

    for step, idx in enumerate(batches, start=1):
        idx = idx.to(device)
        optimizer.zero_grad(set_to_none=True)
        model.train()
        logits = model(x_train[idx])
        train_loss = F.cross_entropy(logits, y_train[idx])
        if not torch.isfinite(train_loss):
            nonfinite = True
            break
        train_loss.backward()
        try:
            optimizer.step()
        except FloatingPointError:
            nonfinite = True
            break
        steps_completed = step
        if step % cfg.eval_every == 0 or step == cfg.steps:
            last_eval_loss, last_eval_acc = evaluate(model, x_eval, y_eval)
            curve.append((step, last_eval_loss))
            if not math.isfinite(last_eval_loss):
                nonfinite = True
                break
        if step <= cfg.early_steps or step == cfg.steps:
            step_rows.append(
                {
                    "task": task.name,
                    "seed": seed,
                    "run_spec": run_spec.name,
                    "assignment": run_spec.assignment.name,
                    "adaptive_lr": run_spec.adaptive_lr,
                    "momentum_lr": run_spec.momentum_lr,
                    "state_bytes": run_spec.assignment.state_bytes,
                    "tags": "|".join(run_spec.assignment.tags),
                    "step": step,
                    "train_loss": float(train_loss.item()),
                    "eval_loss": last_eval_loss,
                    "eval_acc": last_eval_acc,
                }
            )

    final_loss, final_acc = evaluate(model, x_eval, y_eval)
    summary = {
        "task": task.name,
        "seed": seed,
        "run_spec": run_spec.name,
        "assignment": run_spec.assignment.name,
        "assignment_signature": run_spec.assignment.signature,
        "adaptive_lr": run_spec.adaptive_lr,
        "momentum_lr": run_spec.momentum_lr,
        "state_bytes": run_spec.assignment.state_bytes,
        "tags": "|".join(run_spec.assignment.tags),
        "initial_loss": initial_loss,
        "initial_acc": initial_acc,
        "early_loss_auc": auc_mean(curve, cfg.early_steps),
        "final_loss": final_loss,
        "final_acc": final_acc,
        "steps_completed": steps_completed,
        "wall_time_sec": time.perf_counter() - started,
        "nonfinite": nonfinite or not math.isfinite(final_loss),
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


def aggregate_configs(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    keys = ("task", "run_spec", "assignment", "assignment_signature", "adaptive_lr", "momentum_lr", "state_bytes", "tags")
    grouped: dict[tuple[object, ...], list[dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault(tuple(row[k] for k in keys), []).append(row)
    out: list[dict[str, object]] = []
    for group_key, group_rows in grouped.items():
        rec = {k: v for k, v in zip(keys, group_key)}
        rec["n"] = len(group_rows)
        for metric in ("early_loss_auc", "final_loss", "final_acc", "wall_time_sec"):
            rec[f"{metric}_mean"] = finite_mean(float(r[metric]) for r in group_rows)
            rec[f"{metric}_std"] = finite_std(float(r[metric]) for r in group_rows)
        rec["nonfinite_count"] = sum(bool(r["nonfinite"]) for r in group_rows)
        out.append(rec)
    return sorted(out, key=lambda r: (str(r["task"]), float(r["final_loss_mean"]), str(r["run_spec"])))


def best_row(rows: list[dict[str, object]], metric: str) -> dict[str, object]:
    finite = [r for r in rows if int(r.get("nonfinite_count", 0)) == 0 and math.isfinite(float(r[metric]))]
    if not finite:
        finite = rows
    return min(finite, key=lambda r: float(r[metric]))


def rows_with_tag(rows: list[dict[str, object]], task: str, tag: str) -> list[dict[str, object]]:
    return [r for r in rows if str(r["task"]) == task and tag in str(r["tags"]).split("|")]


def task_gate_rows(config_rows: list[dict[str, object]], tasks: tuple[str, ...]) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for task in tasks:
        same_budget = rows_with_tag(config_rows, task, "same_budget")
        oracle_pool = rows_with_tag(config_rows, task, "oracle_candidate")
        uniform_pool = rows_with_tag(config_rows, task, "uniform")
        uniform_same = [r for r in uniform_pool if "same_budget" in str(r["tags"]).split("|")]
        size_pool = rows_with_tag(config_rows, task, "size_only")
        random_pool = rows_with_tag(config_rows, task, "random_same_budget")
        over_budget_uniform = [r for r in uniform_pool if "over_budget_reference" in str(r["tags"]).split("|")]
        oracle = best_row(oracle_pool, "final_loss_mean")
        best_uniform_same = best_row(uniform_same, "final_loss_mean")
        predictor = best_row(oracle_pool, "early_loss_auc_mean")
        size_best = best_row(size_pool or same_budget, "final_loss_mean")
        random_best = best_row(random_pool or same_budget, "final_loss_mean")
        random_mean_loss = finite_mean(float(r["final_loss_mean"]) for r in random_pool)
        adamw_ref = best_row(over_budget_uniform or uniform_pool, "final_loss_mean")
        baseline_loss = float(best_uniform_same["final_loss_mean"])
        oracle_loss = float(oracle["final_loss_mean"])
        predictor_loss = float(predictor["final_loss_mean"])
        best_control_loss = min(baseline_loss, float(size_best["final_loss_mean"]), float(random_best["final_loss_mean"]))
        oracle_gain = (baseline_loss - oracle_loss) / max(baseline_loss, EPS)
        oracle_control_gain = (best_control_loss - oracle_loss) / max(best_control_loss, EPS)
        predictor_gain = (baseline_loss - predictor_loss) / max(baseline_loss, EPS)
        recovered = predictor_gain / oracle_gain if oracle_gain > EPS else float("nan")
        out.append(
            {
                "task": task,
                "oracle_run_spec": oracle["run_spec"],
                "oracle_assignment": oracle["assignment"],
                "oracle_signature": oracle["assignment_signature"],
                "oracle_state_bytes": oracle["state_bytes"],
                "oracle_early_auc": oracle["early_loss_auc_mean"],
                "oracle_final_loss": oracle_loss,
                "oracle_final_acc": oracle["final_acc_mean"],
                "best_uniform_run_spec": best_uniform_same["run_spec"],
                "best_uniform_final_loss": baseline_loss,
                "best_uniform_final_acc": best_uniform_same["final_acc_mean"],
                "oracle_gain_pct": 100.0 * oracle_gain,
                "best_same_budget_control_final_loss": best_control_loss,
                "oracle_gain_over_best_control_pct": 100.0 * oracle_control_gain,
                "predictor_run_spec": predictor["run_spec"],
                "predictor_final_loss": predictor_loss,
                "predictor_gain_pct": 100.0 * predictor_gain,
                "predictor_recovered_oracle_gain": recovered,
                "predictor_regret_pct_of_baseline": 100.0 * (predictor_loss - oracle_loss) / max(baseline_loss, EPS),
                "size_only_run_spec": size_best["run_spec"],
                "size_only_final_loss": size_best["final_loss_mean"],
                "random_best_run_spec": random_best["run_spec"],
                "random_best_final_loss": random_best["final_loss_mean"],
                "random_mean_final_loss": random_mean_loss,
                "best_over_budget_uniform_adamw_loss": adamw_ref["final_loss_mean"],
                "num_same_budget_configs": len(same_budget),
            }
        )
    return out


def gate_decision(gate_rows: list[dict[str, object]]) -> dict[str, object]:
    tasks_with_oracle = [r for r in gate_rows if float(r["oracle_gain_pct"]) >= 3.0]
    tasks_with_control_oracle = [r for r in gate_rows if float(r["oracle_gain_over_best_control_pct"]) >= 3.0]
    tasks_with_predictor = [
        r
        for r in gate_rows
        if float(r["oracle_gain_pct"]) >= 3.0
        and float(r["oracle_gain_over_best_control_pct"]) >= 3.0
        and math.isfinite(float(r["predictor_recovered_oracle_gain"]))
        and float(r["predictor_recovered_oracle_gain"]) >= 0.5
        and float(r["predictor_final_loss"]) < min(float(r["size_only_final_loss"]), float(r["random_best_final_loss"]))
    ]
    promoted = len(gate_rows) >= 2 and len(tasks_with_oracle) >= 2 and len(tasks_with_control_oracle) >= 2 and len(tasks_with_predictor) >= 2
    if len(gate_rows) < 2:
        recommendation = "scout_only_no_promote"
        reason = "Only one task was run; C25 gate requires at least two tasks."
    elif promoted:
        recommendation = "promote"
        reason = "Oracle cleared uniform and size/random controls on two tasks, and the first-20-step predictor cleared its threshold."
    elif len(tasks_with_oracle) < 2:
        recommendation = "stop"
        reason = "Oracle static allocation did not beat the best uniform same-byte baseline by >=3% final loss on two tasks."
    elif len(tasks_with_control_oracle) < 2:
        recommendation = "stop"
        reason = "Oracle beat uniform on at least two tasks, but not the best size/random/uniform same-budget control by >=3% on two tasks."
    else:
        recommendation = "follow_up_predictor_or_stop"
        reason = "Oracle value existed beyond controls, but the early predictor did not recover half while beating size/random controls on two tasks."
    return {
        "tasks": len(gate_rows),
        "tasks_with_oracle_gain_ge_3pct": len(tasks_with_oracle),
        "tasks_with_oracle_control_gain_ge_3pct": len(tasks_with_control_oracle),
        "tasks_with_predictor_gate": len(tasks_with_predictor),
        "promote": promoted,
        "recommendation": recommendation,
        "reason": reason,
    }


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
                cells.append(f"{value:.4f}" if math.isfinite(value) else "nan")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(
    cfg: Config,
    commands: list[str],
    paths: dict[str, Path],
    assignment_meta: dict[str, object],
    summaries: list[dict[str, object]],
    config_rows: list[dict[str, object]],
    gate_rows: list[dict[str, object]],
    decision: dict[str, object],
    elapsed_sec: float,
    max_rss_mb: float,
) -> None:
    top_rows = []
    for task in cfg.tasks:
        top_rows.extend([r for r in config_rows if str(r["task"]) == task][:10])
    lines = [
        "# C25 Layerwise Oracle Controls",
        "",
        "## Summary",
        f"Run ID: `{cfg.run_id}`. Tasks `{','.join(cfg.tasks)}`, seeds `{','.join(map(str, cfg.seeds))}`, `{len(summaries)}` trajectories, elapsed `{elapsed_sec:.2f}` sec, peak RSS `{max_rss_mb:.1f}` MB.",
        f"Recommendation: **{decision['recommendation']}**. {decision['reason']}",
        "",
        "## Changed Paths",
        "",
        f"- `{Path(__file__).resolve()}`",
        f"- `{cfg.report_path}`",
        f"- `{paths['artifact_dir']}`",
        "",
        "## Commands Run",
        "",
        "```bash",
        *commands,
        "```",
        "",
        "## Method",
        "",
        "- Dataset/model: sklearn digits first; optional MNIST/Fashion-MNIST from local `/data` when requested. All tasks use a small MLP with three `Linear` layers.",
        f"- Search space: static assignments over `{assignment_meta.get('layers')}` with families `adamw`, `vonly_adamw`, `nesterov`, and `adafactor_factored_v_proxy`.",
        f"- Fixed persistent-state budget: one fp32 slot per parameter, equal to uniform `vonly_adamw`/`nesterov`; task-specific budget bytes are recorded in `{paths['task_meta_csv']}`.",
        f"- LR budget: compact grid adaptive LRs `{cfg.adaptive_lrs}` and Nesterov LRs `{cfg.momentum_lrs}`. Mixed assignments use both; uniform families only consume their relevant axis.",
        "- Baselines: uniform AdamW over-budget reference, uniform v-only, uniform Nesterov, uniform factored proxy, size-only same-budget allocation, random same-budget allocations, and best uniform same-byte baseline.",
        "- Predictor: optimistic first-window predictor chooses the same-budget static config with best first-20-step validation-loss AUC, then reports its full-horizon final loss. This is a predictor-value upper-bound, not a deployable cheap rule.",
        "",
        "## Gate",
        "",
        markdown_table(
            [decision],
            [
                ("tasks", "tasks"),
                ("oracle_ge_3pct", "tasks_with_oracle_gain_ge_3pct"),
                ("control_ge_3pct", "tasks_with_oracle_control_gain_ge_3pct"),
                ("predictor_gate", "tasks_with_predictor_gate"),
                ("promote", "promote"),
                ("recommendation", "recommendation"),
            ],
        ),
        "",
        "## Oracle And Controls",
        "",
        markdown_table(
            gate_rows,
            [
                ("task", "task"),
                ("oracle_loss", "oracle_final_loss"),
                ("uniform_loss", "best_uniform_final_loss"),
                ("oracle_gain_%", "oracle_gain_pct"),
                ("control_gain_%", "oracle_gain_over_best_control_pct"),
                ("pred_loss", "predictor_final_loss"),
                ("pred_recovers", "predictor_recovered_oracle_gain"),
                ("size_loss", "size_only_final_loss"),
                ("random_best", "random_best_final_loss"),
                ("adamw_ref", "best_over_budget_uniform_adamw_loss"),
            ],
        ),
        "",
        "## Oracle Assignments",
        "",
        markdown_table(
            gate_rows,
            [
                ("task", "task"),
                ("oracle", "oracle_run_spec"),
                ("signature", "oracle_signature"),
                ("bytes", "oracle_state_bytes"),
                ("acc", "oracle_final_acc"),
                ("uniform", "best_uniform_run_spec"),
                ("predictor", "predictor_run_spec"),
            ],
        ),
        "",
        "## Top Configs By Task",
        "",
        markdown_table(
            top_rows,
            [
                ("task", "task"),
                ("run_spec", "run_spec"),
                ("tags", "tags"),
                ("bytes", "state_bytes"),
                ("early_auc", "early_loss_auc_mean"),
                ("loss", "final_loss_mean"),
                ("acc", "final_acc_mean"),
            ],
        ),
        "",
        "## Artifacts",
        "",
        f"- Summary JSON: `{paths['summary_json']}`",
        f"- Trajectory CSV: `{paths['trajectory_csv']}`",
        f"- Config means CSV: `{paths['config_csv']}`",
        f"- Gate CSV: `{paths['gate_csv']}`",
        f"- Task metadata CSV: `{paths['task_meta_csv']}`",
        f"- Step CSV: `{paths['step_csv']}`",
        f"- JSONL log: `{paths['jsonl']}`",
        "",
        "## Limitations",
        "",
        "- Static oracle is searched on tiny MLPs only; it does not establish value for CNNs, transformers, or longer horizons.",
        "- Same-byte means same fixed budget cap, not exact byte equality for every candidate; lower-byte candidates are allowed under the cap.",
        "- The first-20-step predictor is optimistic because it ranks all candidate assignments by early validation AUC. A practical predictor would need cheaper layer diagnostics.",
        "- `adafactor_factored_v_proxy` is a local proxy for matrix weights with v-only fallback for biases, not a faithful Adafactor implementation.",
        "- Results are preliminary single-harness evidence; seed variance remains visible in the per-trajectory CSV.",
        "",
    ]
    cfg.report_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.report_path.write_text("\n".join(lines), encoding="utf-8")


def run(cfg: Config, commands: list[str]) -> dict[str, object]:
    started = time.perf_counter()
    artifact_dir = cfg.output_dir / cfg.run_id
    artifact_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "artifact_dir": artifact_dir,
        "jsonl": artifact_dir / f"{cfg.run_id}.jsonl",
        "summary_json": artifact_dir / f"{cfg.run_id}_summary.json",
        "trajectory_csv": artifact_dir / f"{cfg.run_id}_trajectories.csv",
        "step_csv": artifact_dir / f"{cfg.run_id}_steps.csv",
        "config_csv": artifact_dir / f"{cfg.run_id}_config_means.csv",
        "gate_csv": artifact_dir / f"{cfg.run_id}_gate.csv",
        "task_meta_csv": artifact_dir / f"{cfg.run_id}_task_meta.csv",
    }
    logger = JsonlLogger(paths["jsonl"], cfg.run_id)
    logger.write(
        "run_start",
        "setup",
        0,
        "starting",
        config={
            "tasks": cfg.tasks,
            "seeds": cfg.seeds,
            "steps": cfg.steps,
            "early_steps": cfg.early_steps,
            "batch_size": cfg.batch_size,
            "adaptive_lrs": cfg.adaptive_lrs,
            "momentum_lrs": cfg.momentum_lrs,
            "device": cfg.device,
            "smoke": cfg.smoke,
        },
    )

    summaries: list[dict[str, object]] = []
    step_rows: list[dict[str, object]] = []
    task_meta_rows: list[dict[str, object]] = []
    last_assignment_meta: dict[str, object] = {}
    total_specs = 0
    for task_name in cfg.tasks:
        for seed in cfg.seeds:
            set_deterministic(seed, cfg.torch_threads)
            task = load_task(task_name, seed, cfg)
            model = TinyMLP(task.in_dim, task.hidden)
            base_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            assignments, budget_bytes, assignment_meta = build_assignments(model, cfg)
            run_specs = build_run_specs(assignments, cfg)
            total_specs += len(run_specs)
            last_assignment_meta = assignment_meta
            task_meta_rows.append(
                {
                    "task": task.name,
                    "seed": seed,
                    "source": task.source,
                    "in_dim": task.in_dim,
                    "hidden": task.hidden,
                    "train_examples": int(task.x_train.shape[0]),
                    "eval_examples": int(task.x_eval.shape[0]),
                    "budget_bytes": budget_bytes,
                    "layers": json.dumps(assignment_meta["layers"]),
                    "layer_numels": json.dumps(assignment_meta["layer_numels"], sort_keys=True),
                    "assignments": len(assignments),
                    "run_specs": len(run_specs),
                }
            )
            batches = make_batches(task.x_train.shape[0], cfg.steps, cfg.batch_size, seed, 25_025)
            for idx, run_spec in enumerate(run_specs, start=1):
                summary, steps = run_one(seed, task, run_spec, base_state, batches, cfg)
                summaries.append(summary)
                step_rows.extend(steps)
                if idx % 100 == 0:
                    logger.write(
                        "heartbeat",
                        "train",
                        len(summaries),
                        "running",
                        metrics={"completed_trajectories": len(summaries), "task": task.name, "seed": seed},
                    )
    config_rows = aggregate_configs(summaries)
    gate_rows = task_gate_rows(config_rows, cfg.tasks)
    decision = gate_decision(gate_rows)
    elapsed_sec = time.perf_counter() - started
    max_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    write_csv(paths["trajectory_csv"], summaries)
    write_csv(paths["step_csv"], step_rows)
    write_csv(paths["config_csv"], config_rows)
    write_csv(paths["gate_csv"], gate_rows)
    write_csv(paths["task_meta_csv"], task_meta_rows)
    result = {
        "run_id": cfg.run_id,
        "config": {
            "tasks": cfg.tasks,
            "seeds": cfg.seeds,
            "steps": cfg.steps,
            "early_steps": cfg.early_steps,
            "eval_every": cfg.eval_every,
            "batch_size": cfg.batch_size,
            "adaptive_lrs": cfg.adaptive_lrs,
            "momentum_lrs": cfg.momentum_lrs,
            "weight_decay": cfg.weight_decay,
            "device": cfg.device,
        },
        "paths": {k: str(v) for k, v in paths.items()},
        "num_trajectories": len(summaries),
        "num_run_specs_per_seed_total": total_specs,
        "gate_rows": gate_rows,
        "decision": decision,
        "elapsed_sec": elapsed_sec,
        "max_rss_mb": max_rss_mb,
    }
    paths["summary_json"].write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    write_report(cfg, commands, paths, last_assignment_meta, summaries, config_rows, gate_rows, decision, elapsed_sec, max_rss_mb)
    logger.write(
        "run_end",
        "done",
        len(summaries),
        "completed",
        metrics={"elapsed_sec": elapsed_sec, "max_rss_mb": max_rss_mb, "trajectories": len(summaries)},
        artifacts={k: str(v) for k, v in paths.items()},
    )
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", default="sklearn_digits", help="Comma-separated tasks: sklearn_digits,mnist,fashion_mnist.")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--early-steps", type=int, default=20)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--digits-train-size", type=int, default=1200)
    parser.add_argument("--digits-eval-size", type=int, default=400)
    parser.add_argument("--image-train-size", type=int, default=2048)
    parser.add_argument("--image-eval-size", type=int, default=1024)
    parser.add_argument("--adaptive-lrs", default="0.003,0.01,0.03")
    parser.add_argument("--momentum-lrs", default="0.1,0.3")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--random-controls", type=int, default=3)
    parser.add_argument("--output-dir", type=Path, default=Path("/workspace/research/cycle-layerwise-oracle-controls/results"))
    parser.add_argument("--report-path", type=Path, default=Path("/workspace/reports/C25_layerwise_oracle_controls.md"))
    parser.add_argument("--run-id", default="")
    parser.add_argument("--smoke", action="store_true")
    return parser


def config_from_args(args: argparse.Namespace) -> Config:
    tasks = parse_csv_strs(args.tasks)
    seeds = parse_csv_ints(args.seeds)
    adaptive_lrs = parse_csv_floats(args.adaptive_lrs)
    momentum_lrs = parse_csv_floats(args.momentum_lrs)
    steps = args.steps
    early_steps = args.early_steps
    eval_every = args.eval_every
    random_controls = args.random_controls
    if args.smoke:
        tasks = ("sklearn_digits",)
        seeds = (seeds[0],)
        steps = min(steps, 4)
        early_steps = min(early_steps, 2)
        eval_every = 1
        adaptive_lrs = (adaptive_lrs[0],)
        momentum_lrs = (momentum_lrs[0],)
        random_controls = min(random_controls, 1)
    run_id = args.run_id or f"C25_layerwise_oracle_controls_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    return Config(
        tasks=tasks,
        seeds=seeds,
        steps=steps,
        early_steps=early_steps,
        eval_every=eval_every,
        batch_size=args.batch_size,
        digits_train_size=args.digits_train_size,
        digits_eval_size=args.digits_eval_size,
        image_train_size=args.image_train_size,
        image_eval_size=args.image_eval_size,
        adaptive_lrs=adaptive_lrs,
        momentum_lrs=momentum_lrs,
        weight_decay=args.weight_decay,
        device=args.device,
        torch_threads=args.torch_threads,
        random_controls=random_controls,
        output_dir=args.output_dir,
        report_path=args.report_path,
        run_id=run_id,
        smoke=args.smoke,
    )


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    command = " ".join(shlex.quote(part) for part in [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]])
    result = run(cfg, [f"uv run --with torch --with scikit-learn --with numpy --with datasets {command}"])
    print(json.dumps({"run_id": result["run_id"], "decision": result["decision"], "paths": result["paths"]}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
