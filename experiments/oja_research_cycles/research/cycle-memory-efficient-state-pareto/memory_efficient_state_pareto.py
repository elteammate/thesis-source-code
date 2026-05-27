#!/usr/bin/env python3
"""C18 memory-efficient optimizer-state Pareto probe.

This is a cheap local harness over cached sklearn digits, MNIST, and
Fashion-MNIST. Several optimizer implementations are deliberately labeled as
proxies because they test state/quality tradeoffs, not faithful reproduction of
full library optimizers.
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
TASKS = ("mnist", "fashion_mnist", "sklearn_digits")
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
class OptimizerSpec:
    optimizer: str
    lr: float
    beta1: float = 0.9
    beta2: float = 0.999
    weight_decay: float = 0.01
    eps: float = 1.0e-8
    clip_rms: float = 1.0
    block_size: int = 2048

    @property
    def key(self) -> str:
        return f"{self.optimizer}_lr{self.lr:g}_wd{self.weight_decay:g}"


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


class ParetoProbeOptimizer:
    """Small local optimizer collection with explicit state accounting."""

    def __init__(self, params: Iterable[nn.Parameter], spec: OptimizerSpec) -> None:
        self.params = [p for p in params if p.requires_grad]
        self.spec = spec
        self.step_idx = 0
        self.state: list[dict[str, object]] = [self._init_state(p) for p in self.params]

    def _init_state(self, p: nn.Parameter) -> dict[str, object]:
        opt = self.spec.optimizer
        if opt == "adamw":
            return {"m": torch.zeros_like(p), "v": torch.zeros_like(p)}
        if opt == "vonly_adamw":
            return {"v": torch.zeros_like(p)}
        if opt in {"sgd_momentum", "nesterov", "lion_sign_proxy"}:
            return {"m": torch.zeros_like(p)}
        if opt == "adafactor_factored_v_proxy":
            matrix = matrix_shape(p)
            if matrix is None:
                return {"v": torch.zeros_like(p), "factored": False}
            rows, cols = matrix
            return {
                "row": torch.zeros(rows, dtype=p.dtype, device=p.device),
                "col": torch.zeros(cols, dtype=p.dtype, device=p.device),
                "factored": True,
            }
        if opt == "sm3_lite_sketch_proxy":
            if p.ndim == 0:
                return {"axes": [torch.zeros_like(p)]}
            return {"axes": [torch.zeros(s, dtype=p.dtype, device=p.device) for s in p.shape]}
        if opt == "grouped_v_tensor":
            return {"s": torch.zeros((), dtype=p.dtype, device=p.device)}
        if opt == "grouped_v_row_channel":
            rows = p.shape[0] if p.ndim >= 2 else 1
            return {"s": torch.zeros(rows, dtype=p.dtype, device=p.device)}
        if opt == "quantized_v_proxy":
            blocks = math.ceil(p.numel() / self.spec.block_size)
            return {
                "q": torch.zeros(p.numel(), dtype=torch.uint8, device=p.device),
                "scale": torch.ones(blocks, dtype=p.dtype, device=p.device),
                "zero": torch.zeros(blocks, dtype=p.dtype, device=p.device),
                "shape": tuple(p.shape),
            }
        raise ValueError(f"unknown optimizer: {opt}")

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.params:
            p.grad = None if set_to_none else torch.zeros_like(p)

    def persistent_state_bytes(self) -> int:
        total = 0
        for st in self.state:
            for value in st.values():
                if torch.is_tensor(value):
                    total += value.numel() * value.element_size()
                elif isinstance(value, list):
                    total += sum(t.numel() * t.element_size() for t in value if torch.is_tensor(t))
        return int(total)

    def transient_workspace_bytes_upper(self) -> int:
        opt = self.spec.optimizer
        n = sum(p.numel() for p in self.params)
        if opt == "adamw":
            return int(2 * n * 4)
        if opt in {"vonly_adamw", "sgd_momentum", "nesterov", "lion_sign_proxy"}:
            return int(n * 4)
        if opt in {
            "adafactor_factored_v_proxy",
            "sm3_lite_sketch_proxy",
            "quantized_v_proxy",
            "grouped_v_tensor",
            "grouped_v_row_channel",
        }:
            return int(2 * n * 4)
        return int(n * 4)

    @torch.no_grad()
    def step(self) -> None:
        self.step_idx += 1
        opt = self.spec.optimizer
        lr = self.spec.lr
        wd = self.spec.weight_decay
        for p, st in zip(self.params, self.state):
            if p.grad is None:
                continue
            grad = p.grad
            if wd:
                p.mul_(1.0 - lr * wd)

            if opt == "adamw":
                self._adamw_step(p, grad, st)
            elif opt == "vonly_adamw":
                self._vonly_step(p, grad, st)
            elif opt == "adafactor_factored_v_proxy":
                self._adafactor_step(p, grad, st)
            elif opt == "sm3_lite_sketch_proxy":
                self._sm3_step(p, grad, st)
            elif opt == "grouped_v_tensor":
                self._grouped_tensor_step(p, grad, st)
            elif opt == "grouped_v_row_channel":
                self._grouped_row_step(p, grad, st)
            elif opt == "quantized_v_proxy":
                self._quantized_v_step(p, grad, st)
            elif opt in {"sgd_momentum", "nesterov"}:
                self._momentum_step(p, grad, st, nesterov=(opt == "nesterov"))
            elif opt == "lion_sign_proxy":
                self._lion_step(p, grad, st)
            else:
                raise ValueError(f"unknown optimizer: {opt}")

    def _adamw_step(self, p: torch.Tensor, grad: torch.Tensor, st: dict[str, object]) -> None:
        m = tensor_state(st, "m")
        v = tensor_state(st, "v")
        b1, b2 = self.spec.beta1, self.spec.beta2
        m.mul_(b1).add_(grad, alpha=1.0 - b1)
        v.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
        m_hat = m / max(1.0 - b1**self.step_idx, EPS)
        v_hat = v / max(1.0 - b2**self.step_idx, EPS)
        p.addcdiv_(m_hat, v_hat.sqrt().add_(self.spec.eps), value=-self.spec.lr)

    def _vonly_step(self, p: torch.Tensor, grad: torch.Tensor, st: dict[str, object]) -> None:
        v = tensor_state(st, "v")
        b2 = self.spec.beta2
        v.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
        v_hat = v / max(1.0 - b2**self.step_idx, EPS)
        p.addcdiv_(grad, v_hat.sqrt().add_(self.spec.eps), value=-self.spec.lr)

    def _adafactor_step(self, p: torch.Tensor, grad: torch.Tensor, st: dict[str, object]) -> None:
        b2 = self.spec.beta2
        if bool(st["factored"]):
            g2 = grad.reshape(int(st["row"].numel()), int(st["col"].numel())).square()
            row = tensor_state(st, "row")
            col = tensor_state(st, "col")
            row.mul_(b2).add_(g2.mean(dim=1), alpha=1.0 - b2)
            col.mul_(b2).add_(g2.mean(dim=0), alpha=1.0 - b2)
            row_hat = row / max(1.0 - b2**self.step_idx, EPS)
            col_hat = col / max(1.0 - b2**self.step_idx, EPS)
            denom2 = row_hat[:, None] * col_hat[None, :] / row_hat.mean().clamp_min(self.spec.eps)
            update = grad.reshape_as(denom2) / denom2.sqrt().add_(self.spec.eps)
            update = clip_by_rms(update, self.spec.clip_rms).reshape_as(p)
            p.add_(update, alpha=-self.spec.lr)
        else:
            self._vonly_step(p, grad, st)

    def _sm3_step(self, p: torch.Tensor, grad: torch.Tensor, st: dict[str, object]) -> None:
        axes = st["axes"]
        assert isinstance(axes, list)
        g2 = grad.square()
        if grad.ndim == 0:
            axes[0].copy_(torch.maximum(self.spec.beta2 * axes[0], g2))
            denom = axes[0].sqrt().add_(self.spec.eps)
        else:
            views = []
            for dim, acc in enumerate(axes):
                reduce_dims = tuple(i for i in range(grad.ndim) if i != dim)
                stat = g2.amax(dim=reduce_dims) if reduce_dims else g2
                acc.copy_(torch.maximum(self.spec.beta2 * acc, stat))
                shape = [1] * grad.ndim
                shape[dim] = grad.shape[dim]
                views.append(acc.view(shape))
            sketch = views[0]
            for view in views[1:]:
                sketch = torch.minimum(sketch, view)
            denom = sketch.sqrt().add_(self.spec.eps)
        p.addcdiv_(grad, denom, value=-self.spec.lr)

    def _grouped_tensor_step(self, p: torch.Tensor, grad: torch.Tensor, st: dict[str, object]) -> None:
        s = tensor_state(st, "s")
        b2 = self.spec.beta2
        s.mul_(b2).add_(grad.square().mean(), alpha=1.0 - b2)
        s_hat = s / max(1.0 - b2**self.step_idx, EPS)
        p.addcdiv_(grad, s_hat.sqrt().add_(self.spec.eps), value=-self.spec.lr)

    def _grouped_row_step(self, p: torch.Tensor, grad: torch.Tensor, st: dict[str, object]) -> None:
        s = tensor_state(st, "s")
        b2 = self.spec.beta2
        if grad.ndim >= 2:
            flat = grad.reshape(grad.shape[0], -1)
            s.mul_(b2).add_(flat.square().mean(dim=1), alpha=1.0 - b2)
            s_hat = s / max(1.0 - b2**self.step_idx, EPS)
            denom = s_hat.sqrt().add_(self.spec.eps).view(-1, *([1] * (grad.ndim - 1)))
        else:
            s.mul_(b2).add_(grad.square().mean(), alpha=1.0 - b2)
            s_hat = s / max(1.0 - b2**self.step_idx, EPS)
            denom = s_hat.sqrt().add_(self.spec.eps)
        p.addcdiv_(grad, denom, value=-self.spec.lr)

    def _quantized_v_step(self, p: torch.Tensor, grad: torch.Tensor, st: dict[str, object]) -> None:
        v = dequantize_blocks(tensor_state(st, "q"), tensor_state(st, "scale"), tensor_state(st, "zero"), p.shape, self.spec.block_size)
        b2 = self.spec.beta2
        v.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
        v_hat = v / max(1.0 - b2**self.step_idx, EPS)
        p.addcdiv_(grad, v_hat.sqrt().add_(self.spec.eps), value=-self.spec.lr)
        q, scale, zero = quantize_blocks(v, self.spec.block_size)
        tensor_state(st, "q").copy_(q)
        tensor_state(st, "scale").copy_(scale)
        tensor_state(st, "zero").copy_(zero)

    def _momentum_step(self, p: torch.Tensor, grad: torch.Tensor, st: dict[str, object], nesterov: bool) -> None:
        m = tensor_state(st, "m")
        m.mul_(self.spec.beta1).add_(grad)
        direction = grad.add(m, alpha=self.spec.beta1) if nesterov else m
        p.add_(direction, alpha=-self.spec.lr)

    def _lion_step(self, p: torch.Tensor, grad: torch.Tensor, st: dict[str, object]) -> None:
        m = tensor_state(st, "m")
        update = m.mul(self.spec.beta1).add(grad, alpha=1.0 - self.spec.beta1)
        p.add_(update.sign(), alpha=-self.spec.lr)
        m.mul_(self.spec.beta2).add_(grad, alpha=1.0 - self.spec.beta2)


def tensor_state(st: dict[str, object], key: str) -> torch.Tensor:
    value = st[key]
    if not torch.is_tensor(value):
        raise TypeError(f"state {key} is not a tensor")
    return value


def matrix_shape(p: torch.Tensor) -> tuple[int, int] | None:
    if p.ndim < 2 or p.numel() == 0:
        return None
    rows = int(p.shape[0])
    cols = int(p.numel() // rows)
    if rows <= 1 or cols <= 1:
        return None
    return rows, cols


def clip_by_rms(update: torch.Tensor, clip_rms: float) -> torch.Tensor:
    rms = update.pow(2).mean().sqrt()
    scale = torch.clamp(rms / max(clip_rms, EPS), min=1.0)
    return update / scale


def quantize_blocks(v: torch.Tensor, block_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    flat = v.detach().reshape(-1)
    blocks = math.ceil(flat.numel() / block_size)
    q = torch.empty_like(flat, dtype=torch.uint8)
    scale = torch.empty(blocks, dtype=v.dtype, device=v.device)
    zero = torch.empty(blocks, dtype=v.dtype, device=v.device)
    for block in range(blocks):
        start = block * block_size
        end = min(start + block_size, flat.numel())
        chunk = flat[start:end]
        lo = chunk.min()
        hi = chunk.max()
        s = ((hi - lo) / 255.0).clamp_min(1.0e-30)
        z = lo
        q[start:end] = torch.clamp(torch.round((chunk - z) / s), 0, 255).to(torch.uint8)
        scale[block] = s
        zero[block] = z
    return q, scale, zero


def dequantize_blocks(q: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor, shape: torch.Size, block_size: int) -> torch.Tensor:
    flat_q = q.reshape(-1)
    out = torch.empty(flat_q.numel(), dtype=scale.dtype, device=q.device)
    for block in range(scale.numel()):
        start = block * block_size
        end = min(start + block_size, flat_q.numel())
        out[start:end] = flat_q[start:end].to(scale.dtype) * scale[block] + zero[block]
    return out.view(shape)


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
    losses = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for start in range(0, x.shape[0], batch_size):
            xb = x[start : start + batch_size]
            yb = y[start : start + batch_size]
            logits = model(xb)
            losses += float(F.cross_entropy(logits, yb, reduction="sum").item())
            correct += int((logits.argmax(dim=1) == yb).sum().item())
            total += int(yb.numel())
    return float(losses / max(total, 1)), float(correct / max(total, 1))


def vector_from_params(model: nn.Module) -> torch.Tensor:
    return parameters_to_vector([p.detach() for p in model.parameters()]).detach().clone()


def grad_vector(model: nn.Module) -> torch.Tensor:
    grads = [torch.zeros_like(p) if p.grad is None else p.grad.detach() for p in model.parameters()]
    return parameters_to_vector(grads).detach().clone()


def make_batches(num_examples: int, steps: int, batch_size: int, seed: int, salt: int) -> list[torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed + salt)
    return [torch.randint(0, num_examples, (batch_size,), generator=gen) for _ in range(steps)]


def make_specs() -> list[OptimizerSpec]:
    specs: list[OptimizerSpec] = []
    adaptive = (
        "adamw",
        "vonly_adamw",
        "adafactor_factored_v_proxy",
        "quantized_v_proxy",
    )
    for opt in adaptive:
        for lr in (0.001, 0.003, 0.01):
            specs.append(OptimizerSpec(opt, lr=lr, beta1=0.9, beta2=0.999, weight_decay=0.01))
    for opt in ("sgd_momentum", "nesterov"):
        for lr in (0.03, 0.1, 0.3):
            specs.append(OptimizerSpec(opt, lr=lr, beta1=0.9, beta2=0.999, weight_decay=0.01))
    for lr in (0.0003, 0.001, 0.003):
        specs.append(OptimizerSpec("lion_sign_proxy", lr=lr, beta1=0.9, beta2=0.99, weight_decay=0.01))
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
    optimizer = ParetoProbeOptimizer(model.parameters(), spec)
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
        "state_bytes_persistent": optimizer.persistent_state_bytes(),
        "state_bytes_transient_upper": optimizer.transient_workspace_bytes_upper(),
        "param_elements": param_elements(model),
        "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
    }
    return summary, rows


def aggregate(summaries: list[dict[str, object]]) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]], dict[str, object]]:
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
                "state_bytes_persistent": int(rows[0]["state_bytes_persistent"]),
                "state_bytes_transient_upper": int(rows[0]["state_bytes_transient_upper"]),
                "param_elements": int(rows[0]["param_elements"]),
                "update_norm_mean": finite_mean(float(r["update_norm_mean"]) for r in rows),
                "update_cos_to_grad_mean": finite_mean(float(r["update_cos_to_grad_mean"]) for r in rows),
                "nonfinite_count": sum(bool(r["nonfinite"]) for r in rows),
            }
        )

    best_rows: list[dict[str, object]] = []
    for task in sorted({str(r["task"]) for r in by_config}):
        adamw_candidates = [r for r in by_config if r["task"] == task and r["optimizer"] == "adamw"]
        adamw_bytes = min((int(r["state_bytes_persistent"]) for r in adamw_candidates), default=1)
        for optimizer in sorted({str(r["optimizer"]) for r in by_config if r["task"] == task}):
            candidates = [
                r for r in by_config if r["task"] == task and r["optimizer"] == optimizer and int(r["nonfinite_count"]) == 0
            ]
            if not candidates:
                candidates = [r for r in by_config if r["task"] == task and r["optimizer"] == optimizer]
            best_loss = min(candidates, key=lambda r: float(r["final_loss_mean"]))
            best_acc = max(candidates, key=lambda r: (float(r["final_acc_mean"]), -float(r["final_loss_mean"])))
            best_auc = min(candidates, key=lambda r: float(r["early_loss_auc_mean"]))
            best_rows.append(
                {
                    "task": task,
                    "optimizer": optimizer,
                    "best_loss_lr": best_loss["lr"],
                    "best_final_loss_mean": best_loss["final_loss_mean"],
                    "best_final_loss_std": best_loss["final_loss_std"],
                    "best_loss_acc_mean": best_loss["final_acc_mean"],
                    "best_loss_early_auc_mean": best_loss["early_loss_auc_mean"],
                    "best_acc_lr": best_acc["lr"],
                    "best_acc_final_acc_mean": best_acc["final_acc_mean"],
                    "best_acc_final_loss_mean": best_acc["final_loss_mean"],
                    "best_auc_lr": best_auc["lr"],
                    "best_early_loss_auc_mean": best_auc["early_loss_auc_mean"],
                    "best_auc_final_loss_mean": best_auc["final_loss_mean"],
                    "state_bytes_persistent": best_loss["state_bytes_persistent"],
                    "state_bytes_transient_upper": best_loss["state_bytes_transient_upper"],
                    "state_saving_vs_adamw": (adamw_bytes - int(best_loss["state_bytes_persistent"])) / max(adamw_bytes, 1),
                    "wall_time_sec_mean": best_loss["wall_time_sec_mean"],
                    "update_norm_mean": best_loss["update_norm_mean"],
                    "update_cos_to_grad_mean": best_loss["update_cos_to_grad_mean"],
                    "nonfinite_count": best_loss["nonfinite_count"],
                }
            )

    frontier_rows = compute_frontiers(best_rows)
    gate = compute_gate(by_config)
    return by_config, best_rows, frontier_rows, gate


def compute_frontiers(best_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for task in sorted({str(r["task"]) for r in best_rows}):
        rows = [r for r in best_rows if r["task"] == task and int(r["nonfinite_count"]) == 0]
        for row in rows:
            dominated_loss = any(
                int(other["state_bytes_persistent"]) <= int(row["state_bytes_persistent"])
                and float(other["best_final_loss_mean"]) <= float(row["best_final_loss_mean"])
                and (
                    int(other["state_bytes_persistent"]) < int(row["state_bytes_persistent"])
                    or float(other["best_final_loss_mean"]) < float(row["best_final_loss_mean"])
                )
                for other in rows
            )
            dominated_acc = any(
                int(other["state_bytes_persistent"]) <= int(row["state_bytes_persistent"])
                and float(other["best_acc_final_acc_mean"]) >= float(row["best_acc_final_acc_mean"])
                and (
                    int(other["state_bytes_persistent"]) < int(row["state_bytes_persistent"])
                    or float(other["best_acc_final_acc_mean"]) > float(row["best_acc_final_acc_mean"])
                )
                for other in rows
            )
            if not dominated_loss or not dominated_acc:
                item = dict(row)
                item["frontier_loss"] = not dominated_loss
                item["frontier_acc"] = not dominated_acc
                out.append(item)
    return sorted(out, key=lambda r: (str(r["task"]), int(r["state_bytes_persistent"]), float(r["best_final_loss_mean"])))


def is_dominated_by_same_or_lower_bytes(row: dict[str, object], rows: list[dict[str, object]]) -> tuple[bool, dict[str, object] | None]:
    for other in rows:
        if other is row or other["optimizer"] == row["optimizer"]:
            continue
        if int(other["state_bytes_persistent"]) > int(row["state_bytes_persistent"]):
            continue
        other_loss = float(other["final_loss_mean"])
        other_acc = float(other["final_acc_mean"])
        row_loss = float(row["final_loss_mean"])
        row_acc = float(row["final_acc_mean"])
        if other_loss <= row_loss and other_acc >= row_acc and (other_loss < row_loss or other_acc > row_acc):
            return True, other
    return False, None


def compute_gate(by_config: list[dict[str, object]]) -> dict[str, object]:
    task_assessments: list[dict[str, object]] = []
    method_passes: dict[str, list[str]] = {}
    candidate_assessments: list[dict[str, object]] = []
    for task in sorted({str(r["task"]) for r in by_config}):
        rows = [r for r in by_config if r["task"] == task and int(r["nonfinite_count"]) == 0]
        adamw_rows = [r for r in rows if r["optimizer"] == "adamw"]
        if not adamw_rows:
            task_assessments.append({"task": task, "pass": False, "reason": "missing AdamW"})
            continue
        adamw_loss_row = min(adamw_rows, key=lambda r: float(r["final_loss_mean"]))
        adamw_acc_row = max(adamw_rows, key=lambda r: (float(r["final_acc_mean"]), -float(r["final_loss_mean"])))
        adamw_auc_row = min(adamw_rows, key=lambda r: float(r["early_loss_auc_mean"]))
        adamw_loss = float(adamw_loss_row["final_loss_mean"])
        adamw_acc = float(adamw_acc_row["final_acc_mean"])
        adamw_auc = float(adamw_auc_row["early_loss_auc_mean"])
        adamw_bytes = int(adamw_loss_row["state_bytes_persistent"])
        controls = [r for r in rows if r["optimizer"] != "adamw"]
        candidates: list[dict[str, object]] = []
        for optimizer in sorted({str(r["optimizer"]) for r in controls}):
            opt_rows = [r for r in controls if r["optimizer"] == optimizer]
            opt_candidates: list[dict[str, object]] = []
            for row in opt_rows:
                loss_gap = (float(row["final_loss_mean"]) - adamw_loss) / max(adamw_loss, EPS)
                acc_gap = float(row["final_acc_mean"]) - adamw_acc
                early_auc_gap = (float(row["early_loss_auc_mean"]) - adamw_auc) / max(adamw_auc, EPS)
                state_saving = (adamw_bytes - int(row["state_bytes_persistent"])) / max(adamw_bytes, 1)
                state_ok = state_saving >= 0.50
                loss_ok = loss_gap <= 0.01
                acc_ok = acc_gap >= -0.005
                quality_ok = loss_ok and acc_ok
                dominated, dominator = is_dominated_by_same_or_lower_bytes(row, rows)
                item = {
                    "task": task,
                    "optimizer": optimizer,
                    "lr": row["lr"],
                    "n": row["n"],
                    "final_loss": row["final_loss_mean"],
                    "final_acc": row["final_acc_mean"],
                    "early_loss_auc": row["early_loss_auc_mean"],
                    "loss_gap_vs_adamw": loss_gap,
                    "acc_gap_vs_adamw": acc_gap,
                    "early_auc_gap_vs_adamw": early_auc_gap,
                    "early_auc_harm_gt_3pct": early_auc_gap > 0.03,
                    "state_saving_vs_adamw": state_saving,
                    "state_bytes_persistent": row["state_bytes_persistent"],
                    "state_bytes_transient_upper": row["state_bytes_transient_upper"],
                    "state_ok": state_ok,
                    "loss_ok": loss_ok,
                    "acc_ok": acc_ok,
                    "quality_ok": quality_ok,
                    "not_dominated": not dominated,
                    "dominated_by": "" if dominator is None else f"{dominator['optimizer']}@lr{float(dominator['lr']):g}",
                    "pass": bool(state_ok and quality_ok and not dominated),
                }
                opt_candidates.append(item)
                candidate_assessments.append(item)
            best_item = min(
                opt_candidates,
                key=lambda c: (
                    not bool(c["pass"]),
                    not bool(c["quality_ok"]),
                    float(c["loss_gap_vs_adamw"]),
                    -float(c["acc_gap_vs_adamw"]),
                    not bool(c["not_dominated"]),
                    float(c["early_auc_gap_vs_adamw"]),
                ),
            )
            candidates.append(best_item)
            if bool(best_item["pass"]):
                method_passes.setdefault(optimizer, []).append(task)
        passing = [c for c in candidates if bool(c["pass"])]
        best_candidate = min(
            candidates,
            key=lambda c: (
                not bool(c["pass"]),
                not bool(c["quality_ok"]),
                float(c["loss_gap_vs_adamw"]),
                -float(c["acc_gap_vs_adamw"]),
                int(c["state_bytes_persistent"]),
            ),
        ) if candidates else None
        task_assessments.append(
            {
                "task": task,
                "pass": bool(passing),
                "adamw_final_loss": adamw_loss,
                "adamw_final_loss_lr": adamw_loss_row["lr"],
                "adamw_final_acc": adamw_acc,
                "adamw_final_acc_lr": adamw_acc_row["lr"],
                "adamw_early_loss_auc": adamw_auc,
                "adamw_early_loss_auc_lr": adamw_auc_row["lr"],
                "adamw_state_bytes": adamw_bytes,
                "best_candidate": best_candidate,
                "passing_optimizers": [str(c["optimizer"]) for c in passing],
            }
        )
    method_assessments = [
        {"optimizer": optimizer, "pass_count": len(tasks), "tasks": tasks, "pass": len(tasks) >= 2}
        for optimizer, tasks in sorted(method_passes.items())
    ]
    best_method_count = max((int(item["pass_count"]) for item in method_assessments), default=0)
    promoted_methods = [str(item["optimizer"]) for item in method_assessments if bool(item["pass"])]
    task_pass_count = sum(bool(item.get("pass")) for item in task_assessments)
    if promoted_methods:
        recommendation = "promote"
    elif task_pass_count:
        recommendation = "task_conditional_frontier_note"
    else:
        recommendation = "stop"
    return {
        "recommendation": recommendation,
        "pass_count": best_method_count,
        "task_pass_count": task_pass_count,
        "required_pass_count": 2,
        "rule": "promote only if the same non-AdamW method passes on at least 2/3 tasks; each method/task pass requires final loss within 1%, accuracy within 0.5 percentage point, >=50% persistent-byte saving, and no domination by any same-or-lower-persistent-byte method on both loss and accuracy",
        "promoted_methods": promoted_methods,
        "method_assessments": method_assessments,
        "task_assessments": task_assessments,
        "candidate_assessments": candidate_assessments,
    }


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
    frontier_rows: list[dict[str, object]],
    skipped: list[dict[str, object]],
    commands: list[str],
    artifact_paths: dict[str, Path],
) -> None:
    lines: list[str] = []
    lines.append("# C18b Stricter Memory-Efficient State Pareto Confirmation")
    lines.append("")
    lines.append("## Summary")
    lines.append(
        f"Run ID: `{cfg.run_id}`. Recommendation: **{summary['gate']['recommendation']}**. "
        f"Best same-method pass count `{summary['gate']['pass_count']}` / `{summary['gate']['required_pass_count']}` tasks; "
        f"task pass count `{summary['gate']['task_pass_count']}` / `3`."
    )
    lines.append("")
    lines.append("## Method")
    lines.append("- Tasks: cached sklearn digits, `/data/vision/mnist`, `/data/vision/fashion_mnist`.")
    lines.append("- MNIST/Fashion-MNIST were loaded with `datasets.load_from_disk` and `image`/`label` columns.")
    lines.append(
        f"- Seeds: `{','.join(str(s) for s in cfg.seeds)}`; steps `{cfg.steps}`; early loss AUC through step `{cfg.early_steps}`; eval every `{cfg.eval_every}`; batch `{cfg.batch_size}`."
    )
    lines.append("- Candidate set: `adamw`, `vonly_adamw`, `adafactor_factored_v_proxy`, `quantized_v_proxy`, `nesterov`, `sgd_momentum`, `lion_sign_proxy`.")
    lines.append("- Compact LR grids: adaptive/proxy `0.001,0.003,0.01`; SGD/Nesterov `0.03,0.1,0.3`; Lion-like `0.0003,0.001,0.003`; weight decay fixed at `0.01`.")
    lines.append("- Proxies are labeled: `adafactor_factored_v_proxy`, `quantized_v_proxy`, and `lion_sign_proxy` are local proxies, not faithful library reproductions.")
    lines.append("- Tightened gate: final loss must be within 1% and final accuracy within 0.5 percentage point of tuned AdamW, persistent state saving must be at least 50%, and the method/config must not be dominated by a same-or-lower-persistent-byte method on both loss and accuracy.")
    lines.append("- State accounting excludes parameters and scalar step counters. Persistent state bytes and transient workspace upper bounds are reported separately.")
    lines.append(
        f"- Device: `{cfg.device}`; torch threads `{cfg.torch_threads}`; elapsed `{fmt_float(summary['elapsed_sec'], 2)}` sec; max RSS `{fmt_float(summary['max_rss_mb'], 1)}` MB; max CUDA `{fmt_float(summary['max_cuda_memory_gb'], 4)}` GB."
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
    lines.append("| task | optimizer | loss lr | early AUC | final loss | final acc | acc lr | best acc | persistent bytes | transient upper | saving vs AdamW | wall sec | nonfinite |")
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
                    fmt_float(row["best_loss_acc_mean"], 4),
                    fmt_float(row["best_acc_lr"], 4),
                    fmt_float(row["best_acc_final_acc_mean"], 4),
                    str(row["state_bytes_persistent"]),
                    str(row["state_bytes_transient_upper"]),
                    fmt_float(row["state_saving_vs_adamw"], 4),
                    fmt_float(row["wall_time_sec_mean"], 4),
                    str(row["nonfinite_count"]),
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append("## Pareto Frontier")
    lines.append("| task | optimizer | frontier loss | frontier acc | final loss | best acc | persistent bytes | transient upper |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in frontier_rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["task"]),
                    str(row["optimizer"]),
                    str(row["frontier_loss"]),
                    str(row["frontier_acc"]),
                    fmt_float(row["best_final_loss_mean"], 4),
                    fmt_float(row["best_acc_final_acc_mean"], 4),
                    str(row["state_bytes_persistent"]),
                    str(row["state_bytes_transient_upper"]),
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append("## Gate Assessment")
    lines.append("```json")
    compact_gate = {k: v for k, v in summary["gate"].items() if k != "candidate_assessments"}
    lines.append(json.dumps(compact_gate, indent=2, sort_keys=True))
    lines.append("```")
    lines.append("")
    lines.append("## Tightened Gate Table")
    lines.append("| task | optimizer | lr | loss | acc | early AUC | loss gap | acc gap | early AUC gap | bytes | saving | dominated by | pass |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |")
    gate_rows = sorted(
        summary["gate"]["candidate_assessments"],
        key=lambda r: (str(r["task"]), str(r["optimizer"]), float(r["lr"])),
    )
    for row in gate_rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["task"]),
                    str(row["optimizer"]),
                    fmt_float(row["lr"], 4),
                    fmt_float(row["final_loss"], 4),
                    fmt_float(row["final_acc"], 4),
                    fmt_float(row["early_loss_auc"], 4),
                    fmt_float(row["loss_gap_vs_adamw"], 4),
                    fmt_float(row["acc_gap_vs_adamw"], 4),
                    fmt_float(row["early_auc_gap_vs_adamw"], 4),
                    str(row["state_bytes_persistent"]),
                    fmt_float(row["state_saving_vs_adamw"], 4),
                    str(row["dominated_by"]),
                    str(row["pass"]),
                ]
            )
            + " |"
        )
    lines.append("")
    auc_flags = [r for r in gate_rows if bool(r["early_auc_harm_gt_3pct"])]
    lines.append("## Early AUC Flags")
    if auc_flags:
        for row in auc_flags:
            lines.append(
                f"- `{row['task']}` `{row['optimizer']}` lr `{fmt_float(row['lr'], 4)}` early AUC harm `{fmt_float(100.0 * float(row['early_auc_gap_vs_adamw']), 2)}%` versus AdamW."
            )
    else:
        lines.append("- No candidate/config exceeded the >3% early-loss-AUC harm flag.")
    lines.append("")
    lines.append("## Config Means")
    lines.append("| task | optimizer | lr | n | early AUC | final loss | final acc | persistent bytes | transient upper | update norm | cos grad | nonfinite |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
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
                    str(row["state_bytes_persistent"]),
                    str(row["state_bytes_transient_upper"]),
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
            lines.append(f"- {item.get('task')} seed {item.get('seed')}: {item.get('reason')}")
    else:
        lines.append("- None.")
    lines.append("")
    lines.append("## Recommendation And Limitations")
    if summary["gate"]["recommendation"] == "promote":
        lines.append("Promote only as a local proxy Pareto result; this is short-horizon small-model evidence.")
    elif summary["gate"]["recommendation"] == "task_conditional_frontier_note":
        lines.append("Do not promote a single method. Report a task-conditional local proxy Pareto frontier note.")
    else:
        lines.append("Stop under the requested gate and report this as a negative frontier for the tested harness.")
    lines.append("- Same-byte control handling is local to this proxy set; it is not a claim against faithful Adafactor, SM3, bitsandbytes 8-bit optimizers, Adam-mini, or Lion.")
    lines.append("- The model is a small MLP and the run is early-step CPU evidence, not convergence evidence.")
    lines.append("- LR grids are compact and independently tuned only over three learning rates per family with fixed weight decay.")
    lines.append("- CUDA and distributed behavior were not validated unless `--device cuda` was explicitly used.")
    lines.append("")
    cfg.report_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(cfg: Config, commands: list[str]) -> dict[str, object]:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = cfg.output_dir / f"{cfg.run_id}.jsonl"
    logger = JsonlLogger(log_path, cfg.run_id)
    specs = make_specs()
    logger.write(
        "run_start",
        "setup",
        0,
        "starting",
        config={
            "tasks": TASKS,
            "seeds": list(cfg.seeds),
            "steps": cfg.steps,
            "early_steps": cfg.early_steps,
            "eval_every": cfg.eval_every,
            "batch_size": cfg.batch_size,
            "device": cfg.device,
            "torch_threads": cfg.torch_threads,
            "optimizers": sorted({s.optimizer for s in specs}),
        },
    )
    started = time.perf_counter()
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
                        "state_bytes_persistent": summary["state_bytes_persistent"],
                        "state_bytes_transient_upper": summary["state_bytes_transient_upper"],
                        "wall_time_sec": summary["wall_time_sec"],
                    },
                )

    by_config, best_rows, frontier_rows, gate = aggregate(summaries)
    elapsed = time.perf_counter() - started
    max_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    max_cuda_gb = torch.cuda.max_memory_allocated() / (1024.0**3) if cfg.device.startswith("cuda") and torch.cuda.is_available() else 0.0
    artifact_paths = {
        "summary_json": cfg.output_dir / f"{cfg.run_id}_summary.json",
        "best_csv": cfg.output_dir / f"{cfg.run_id}_best.csv",
        "config_csv": cfg.output_dir / f"{cfg.run_id}_config.csv",
        "gate_csv": cfg.output_dir / f"{cfg.run_id}_gate.csv",
        "frontier_csv": cfg.output_dir / f"{cfg.run_id}_frontier.csv",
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
    write_csv(artifact_paths["gate_csv"], gate["candidate_assessments"])
    write_csv(artifact_paths["frontier_csv"], frontier_rows)
    write_csv(artifact_paths["seed_csv"], summaries)
    write_csv(artifact_paths["steps_csv"], step_rows)
    write_report(cfg, summary_obj, best_rows, by_config, frontier_rows, skipped, commands, artifact_paths)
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
    parser.add_argument("--seeds", default="0,1,2")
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
    parser.add_argument("--output-dir", type=Path, default=Path("/workspace/research/cycle-memory-efficient-state-pareto/artifacts"))
    parser.add_argument("--report-path", type=Path, default=Path("/workspace/reports/C18b_pareto_confirmation.md"))
    parser.add_argument("--run-id", default=f"C18b_pareto_confirmation_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}")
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
    )
    command = "uv run --with torch --with scikit-learn --with numpy --with datasets python " + shlex.join(
        [str(Path(__file__).resolve())] + sys.argv[1:]
    )
    summary = run(cfg, [command])
    print(
        json.dumps(
            {
                "run_id": cfg.run_id,
                "recommendation": summary["gate"]["recommendation"],
                "report": str(cfg.report_path),
                "elapsed_sec": summary["elapsed_sec"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
