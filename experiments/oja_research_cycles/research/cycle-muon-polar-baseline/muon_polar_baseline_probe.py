#!/usr/bin/env python3
"""C9 cheap positive-control probe for Muon-like polar matrix momentum.

This probe compares standard AdamW, SGD with momentum, sign momentum, and a
simple Muon-like optimizer on sklearn digits. The Muon-like optimizer applies a
polar/SVD update to 2D matrix weights and uses SGD-style momentum for vector
and bias parameters.
"""

from __future__ import annotations

import argparse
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
    def __init__(self, in_dim: int = 64, hidden: int = 96, classes: int = 10) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.shape[0], -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


@dataclass(frozen=True)
class OptimizerSpec:
    optimizer: str
    lr: float
    beta: float
    weight_decay: float

    @property
    def key(self) -> str:
        return f"{self.optimizer}_lr{self.lr:g}"


@dataclass(frozen=True)
class Config:
    seeds: tuple[int, ...]
    steps: int
    early_steps: int
    batch_size: int
    train_size: int
    eval_size: int
    beta: float
    weight_decay: float
    device: str
    output_dir: Path
    report_path: Path
    run_id: str
    log_every: int
    torch_threads: int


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
            denom = torch.linalg.vector_norm(m).clamp_min(1.0e-12)
            p.add_(m / denom, alpha=-self.lr)


class MuonSvd:
    """Small-matrix Muon-like optimizer using exact SVD polar factors.

    Matrix parameters receive -lr * polar(momentum). Non-matrix parameters use
    ordinary SGD-style momentum, so this is a matrix-weight positive control and
    not a faithful full Muon implementation.
    """

    def __init__(self, named_params: Iterable[tuple[str, nn.Parameter]], lr: float, beta: float, weight_decay: float) -> None:
        self.named_params = [(name, p) for name, p in named_params if p.requires_grad]
        self.lr = lr
        self.beta = beta
        self.weight_decay = weight_decay
        self.m = {name: torch.zeros_like(p) for name, p in self.named_params}
        self.last_polar_error: dict[str, float] = {}

    def zero_grad(self, set_to_none: bool = True) -> None:
        for _, p in self.named_params:
            p.grad = None if set_to_none else torch.zeros_like(p)

    @staticmethod
    def polar_factor(x: torch.Tensor) -> torch.Tensor:
        u, _, vh = torch.linalg.svd(x, full_matrices=False)
        return u @ vh

    @staticmethod
    def orthogonality_error(q: torch.Tensor) -> float:
        if q.numel() == 0:
            return float("nan")
        if q.shape[0] >= q.shape[1]:
            eye = torch.eye(q.shape[1], dtype=q.dtype, device=q.device)
            err = q.T @ q - eye
            denom = math.sqrt(q.shape[1])
        else:
            eye = torch.eye(q.shape[0], dtype=q.dtype, device=q.device)
            err = q @ q.T - eye
            denom = math.sqrt(q.shape[0])
        return float((torch.linalg.matrix_norm(err) / max(denom, 1.0)).item())

    @torch.no_grad()
    def step(self) -> None:
        self.last_polar_error = {}
        for name, p in self.named_params:
            if p.grad is None:
                continue
            if self.weight_decay:
                p.mul_(1.0 - self.lr * self.weight_decay)
            m = self.m[name]
            m.mul_(self.beta).add_(p.grad)
            if p.ndim == 2 and min(p.shape) >= 2:
                q = self.polar_factor(m)
                self.last_polar_error[name] = self.orthogonality_error(q)
                p.add_(q, alpha=-self.lr)
            else:
                p.add_(m, alpha=-self.lr)


def set_deterministic(seed: int, torch_threads: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(torch_threads)


def parse_seeds(text: str) -> tuple[int, ...]:
    return tuple(int(part.strip()) for part in text.split(",") if part.strip())


def parse_lrs(text: str) -> list[float]:
    return [float(part.strip()) for part in text.split(",") if part.strip()]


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


def load_digits_tensors(seed: int, train_size: int, eval_size: int) -> tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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
    return "sklearn_digits", x[train_idx], y[train_idx], x[eval_idx], y[eval_idx]


def make_batches(num_examples: int, steps: int, batch_size: int, seed: int) -> list[torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed + 1729)
    return [torch.randint(0, num_examples, (batch_size,), generator=gen) for _ in range(steps)]


def evaluate(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
    model.eval()
    with torch.no_grad():
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        acc = (logits.argmax(dim=1) == y).float().mean()
    return float(loss.item()), float(acc.item())


def vector_norm(tensors: list[torch.Tensor]) -> float:
    if not tensors:
        return 0.0
    return float(torch.linalg.vector_norm(parameters_to_vector([t.detach().reshape(-1) for t in tensors])).item())


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a_flat = a.detach().reshape(-1)
    b_flat = b.detach().reshape(-1)
    denom = torch.linalg.vector_norm(a_flat) * torch.linalg.vector_norm(b_flat)
    if float(denom.item()) <= 1.0e-12:
        return float("nan")
    return float(torch.dot(a_flat, b_flat).div(denom).item())


def matrix_geometry(
    model: nn.Module,
    before: dict[str, torch.Tensor],
    grads: dict[str, torch.Tensor],
) -> dict[str, float]:
    update_chunks: list[torch.Tensor] = []
    neg_grad_chunks: list[torch.Tensor] = []
    matrix_update_norms: list[float] = []
    for name, p in model.named_parameters():
        if p.ndim != 2 or min(p.shape) < 2:
            continue
        delta = p.detach() - before[name]
        grad = grads[name]
        update_chunks.append(delta.reshape(-1))
        neg_grad_chunks.append((-grad).reshape(-1))
        matrix_update_norms.append(float(torch.linalg.vector_norm(delta).item()))
    if not update_chunks:
        return {
            "matrix_update_norm": float("nan"),
            "matrix_neg_grad_cos": float("nan"),
            "matrix_update_norm_mean": float("nan"),
        }
    update_vec = torch.cat(update_chunks)
    neg_grad_vec = torch.cat(neg_grad_chunks)
    return {
        "matrix_update_norm": float(torch.linalg.vector_norm(update_vec).item()),
        "matrix_neg_grad_cos": cosine(update_vec, neg_grad_vec),
        "matrix_update_norm_mean": finite_mean(matrix_update_norms),
    }


def make_optimizer(spec: OptimizerSpec, model: nn.Module) -> object:
    if spec.optimizer == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=spec.lr, betas=(spec.beta, 0.999), weight_decay=spec.weight_decay)
    if spec.optimizer == "sgd_momentum":
        return torch.optim.SGD(model.parameters(), lr=spec.lr, momentum=spec.beta, weight_decay=spec.weight_decay)
    if spec.optimizer == "sign_momentum":
        return SignMomentum(model.parameters(), lr=spec.lr, beta=spec.beta, weight_decay=spec.weight_decay)
    if spec.optimizer == "normalized_momentum":
        return NormalizedMomentum(model.parameters(), lr=spec.lr, beta=spec.beta, weight_decay=spec.weight_decay)
    if spec.optimizer == "muon_svd":
        return MuonSvd(model.named_parameters(), lr=spec.lr, beta=spec.beta, weight_decay=spec.weight_decay)
    raise ValueError(f"unknown optimizer: {spec.optimizer}")


def run_one(
    seed: int,
    spec: OptimizerSpec,
    base_state: dict[str, torch.Tensor],
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_eval: torch.Tensor,
    y_eval: torch.Tensor,
    batches: list[torch.Tensor],
    cfg: Config,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    set_deterministic(seed, cfg.torch_threads)
    device = torch.device(cfg.device)
    model = TinyMLP().to(device)
    model.load_state_dict({k: v.clone().to(device) for k, v in base_state.items()})
    optimizer = make_optimizer(spec, model)
    x_train = x_train.to(device)
    y_train = y_train.to(device)
    x_eval = x_eval.to(device)
    y_eval = y_eval.to(device)

    curve: list[tuple[int, float]] = []
    rows: list[dict[str, object]] = []
    final_nonfinite = False
    started = time.perf_counter()
    initial_loss, initial_acc = evaluate(model, x_eval, y_eval)
    curve.append((0, initial_loss))

    for step in range(1, cfg.steps + 1):
        idx = batches[step - 1].to(device)
        xb = x_train[idx]
        yb = y_train[idx]
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(xb)
        train_loss = F.cross_entropy(logits, yb)
        if not torch.isfinite(train_loss):
            final_nonfinite = True
            break
        train_loss.backward()

        before = {name: p.detach().clone() for name, p in model.named_parameters()}
        grads = {
            name: (torch.zeros_like(p) if p.grad is None else p.grad.detach().clone())
            for name, p in model.named_parameters()
        }
        grad_norm = vector_norm(list(grads.values()))
        optimizer.step()

        eval_loss, eval_acc = evaluate(model, x_eval, y_eval)
        if not math.isfinite(eval_loss):
            final_nonfinite = True
        geom = matrix_geometry(model, before, grads)
        polar_errors = getattr(optimizer, "last_polar_error", {})
        row = {
            "seed": seed,
            "optimizer": spec.optimizer,
            "lr": spec.lr,
            "step": step,
            "train_loss": float(train_loss.item()),
            "eval_loss": eval_loss,
            "eval_acc": eval_acc,
            "grad_norm": grad_norm,
            "wall_time_sec": time.perf_counter() - started,
            "nonfinite": final_nonfinite,
            **geom,
            "polar_orthogonality_error_mean": finite_mean(polar_errors.values()) if polar_errors else float("nan"),
            "polar_orthogonality_error_max": max(polar_errors.values()) if polar_errors else float("nan"),
        }
        rows.append(row)
        curve.append((step, eval_loss))
        if final_nonfinite:
            break

    final_loss, final_acc = evaluate(model, x_eval, y_eval)
    elapsed = time.perf_counter() - started
    summary = {
        "seed": seed,
        "dataset": "sklearn_digits",
        "optimizer": spec.optimizer,
        "lr": spec.lr,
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
        "nonfinite": final_nonfinite,
        "matrix_update_norm_mean": finite_mean(float(r["matrix_update_norm"]) for r in rows),
        "matrix_neg_grad_cos_mean": finite_mean(float(r["matrix_neg_grad_cos"]) for r in rows),
        "polar_orthogonality_error_mean": finite_mean(float(r["polar_orthogonality_error_mean"]) for r in rows),
        "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
    }
    return summary, rows


def aggregate_summaries(summaries: list[dict[str, object]]) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, object]]:
    grouped: dict[tuple[str, float], list[dict[str, object]]] = {}
    for row in summaries:
        grouped.setdefault((str(row["optimizer"]), float(row["lr"])), []).append(row)

    by_lr: list[dict[str, object]] = []
    for (optimizer, lr), rows in sorted(grouped.items()):
        by_lr.append(
            {
                "optimizer": optimizer,
                "lr": lr,
                "n": len(rows),
                "early_loss_auc_mean": finite_mean(float(r["early_loss_auc"]) for r in rows),
                "early_loss_auc_std": finite_std(float(r["early_loss_auc"]) for r in rows),
                "final_loss_mean": finite_mean(float(r["final_loss"]) for r in rows),
                "final_acc_mean": finite_mean(float(r["final_acc"]) for r in rows),
                "final_acc_std": finite_std(float(r["final_acc"]) for r in rows),
                "wall_time_sec_mean": finite_mean(float(r["wall_time_sec"]) for r in rows),
                "matrix_update_norm_mean": finite_mean(float(r["matrix_update_norm_mean"]) for r in rows),
                "matrix_neg_grad_cos_mean": finite_mean(float(r["matrix_neg_grad_cos_mean"]) for r in rows),
                "polar_orthogonality_error_mean": finite_mean(float(r["polar_orthogonality_error_mean"]) for r in rows),
                "nonfinite_count": sum(bool(r["nonfinite"]) for r in rows),
            }
        )

    by_optimizer: list[dict[str, object]] = []
    for optimizer in sorted({str(r["optimizer"]) for r in summaries}):
        candidates = [r for r in by_lr if r["optimizer"] == optimizer and int(r["nonfinite_count"]) == 0]
        if not candidates:
            candidates = [r for r in by_lr if r["optimizer"] == optimizer]
        best_auc = min(candidates, key=lambda r: float(r["early_loss_auc_mean"]))
        best_acc = max(candidates, key=lambda r: float(r["final_acc_mean"]))
        by_optimizer.append(
            {
                "optimizer": optimizer,
                "best_auc_lr": best_auc["lr"],
                "best_early_loss_auc_mean": best_auc["early_loss_auc_mean"],
                "best_auc_final_acc_mean": best_auc["final_acc_mean"],
                "best_acc_lr": best_acc["lr"],
                "best_final_acc_mean": best_acc["final_acc_mean"],
                "best_acc_early_loss_auc_mean": best_acc["early_loss_auc_mean"],
                "best_wall_time_sec_mean": best_auc["wall_time_sec_mean"],
                "best_matrix_update_norm_mean": best_auc["matrix_update_norm_mean"],
                "best_matrix_neg_grad_cos_mean": best_auc["matrix_neg_grad_cos_mean"],
                "best_polar_orthogonality_error_mean": best_auc["polar_orthogonality_error_mean"],
            }
        )

    by_name = {str(r["optimizer"]): r for r in by_optimizer}
    muon = by_name.get("muon_svd")
    adamw = by_name.get("adamw")
    sgd = by_name.get("sgd_momentum")
    gate: dict[str, object]
    if muon is None or adamw is None or sgd is None:
        gate = {"recommendation": "revise", "reason": "missing required optimizer result"}
    else:
        muon_auc = float(muon["best_early_loss_auc_mean"])
        adam_auc = float(adamw["best_early_loss_auc_mean"])
        sgd_auc = float(sgd["best_early_loss_auc_mean"])
        muon_acc = float(muon["best_final_acc_mean"])
        adam_acc = float(adamw["best_final_acc_mean"])
        sgd_acc = float(sgd["best_final_acc_mean"])
        auc_gain_vs_adam = (adam_auc - muon_auc) / adam_auc if adam_auc > 0 else float("nan")
        auc_gain_vs_sgd = (sgd_auc - muon_auc) / sgd_auc if sgd_auc > 0 else float("nan")
        acc_gain_vs_adam = muon_acc - adam_acc
        acc_gain_vs_sgd = muon_acc - sgd_acc
        passes = (
            (auc_gain_vs_adam >= 0.03 and auc_gain_vs_sgd >= 0.03)
            or (acc_gain_vs_adam >= 0.03 and acc_gain_vs_sgd >= 0.03)
        )
        gate = {
            "recommendation": "go" if passes else "stop",
            "auc_gain_vs_adamw": auc_gain_vs_adam,
            "auc_gain_vs_sgd_momentum": auc_gain_vs_sgd,
            "acc_gain_vs_adamw": acc_gain_vs_adam,
            "acc_gain_vs_sgd_momentum": acc_gain_vs_sgd,
            "reason": "Muon-like update cleared >=3% over both AdamW and SGD+momentum"
            if passes
            else "Muon-like update did not clear >=3% early-loss AUC reduction or +0.03 final accuracy over both baselines",
        }
    return by_lr, by_optimizer, gate


def fmt_float(value: object, digits: int = 4) -> str:
    try:
        val = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(val):
        return "nan"
    return f"{val:.{digits}f}"


def markdown_table(headers: list[str], rows: list[list[object]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(item) for item in row) + " |")
    return "\n".join(lines)


def write_report(
    cfg: Config,
    result_path: Path,
    log_path: Path,
    summaries: list[dict[str, object]],
    by_lr: list[dict[str, object]],
    by_optimizer: list[dict[str, object]],
    gate: dict[str, object],
    commands: list[str],
) -> None:
    cfg.report_path.parent.mkdir(parents=True, exist_ok=True)
    compact_rows = []
    for row in by_optimizer:
        compact_rows.append(
            [
                row["optimizer"],
                fmt_float(row["best_auc_lr"], 5),
                fmt_float(row["best_early_loss_auc_mean"]),
                fmt_float(row["best_acc_lr"], 5),
                fmt_float(row["best_final_acc_mean"]),
                fmt_float(row["best_matrix_neg_grad_cos_mean"]),
                fmt_float(row["best_matrix_update_norm_mean"]),
                fmt_float(row["best_wall_time_sec_mean"], 2),
            ]
        )
    lr_rows = []
    for row in by_lr:
        lr_rows.append(
            [
                row["optimizer"],
                fmt_float(row["lr"], 5),
                row["n"],
                fmt_float(row["early_loss_auc_mean"]),
                fmt_float(row["final_loss_mean"]),
                fmt_float(row["final_acc_mean"]),
                fmt_float(row["matrix_neg_grad_cos_mean"]),
                fmt_float(row["polar_orthogonality_error_mean"], 2),
                fmt_float(row["wall_time_sec_mean"], 2),
                row["nonfinite_count"],
            ]
        )

    per_seed_rows = []
    for row in sorted(summaries, key=lambda r: (str(r["optimizer"]), float(r["lr"]), int(r["seed"]))):
        per_seed_rows.append(
            [
                row["optimizer"],
                fmt_float(row["lr"], 5),
                row["seed"],
                fmt_float(row["early_loss_auc"]),
                fmt_float(row["final_loss"]),
                fmt_float(row["final_acc"]),
                fmt_float(row["matrix_neg_grad_cos_mean"]),
                fmt_float(row["wall_time_sec"], 2),
                row["nonfinite"],
            ]
        )

    cmd_block = "\n".join(commands)
    text = f"""# C9 Muon Polar Baseline Probe

## Summary
This is a cheap CPU positive-control probe on sklearn digits, not a novelty claim. The Muon-like `muon_svd` update used exact SVD polar factors for 2D matrix weights and SGD-style momentum for bias/vector parameters. Gate recommendation: `{gate['recommendation']}`. Reason: {gate['reason']}.

## Method
- Run ID: `{cfg.run_id}`
- Dataset: `sklearn_digits`, stratified train/eval split per seed.
- Seeds: `{','.join(str(s) for s in cfg.seeds)}`
- Steps: `{cfg.steps}` minibatch steps; early-loss AUC integrates eval loss from step 0 through step `{cfg.early_steps}` and lower is better.
- Batch size: `{cfg.batch_size}`; train size cap: `{cfg.train_size}`; eval size cap: `{cfg.eval_size}`.
- Device: `{cfg.device}`; torch threads: `{cfg.torch_threads}`.
- Required baselines: `adamw`, `sgd_momentum`, `sign_momentum`; extra normalized control: `normalized_momentum`.
- Muon-like vector/bias policy: SGD-style momentum, not Adam.

Commands:
```bash
{cmd_block}
```

Artifacts:
- Results JSON: `{result_path}`
- JSONL log: `{log_path}`
- Report: `{cfg.report_path}`

## Best Per Optimizer
{markdown_table(['optimizer', 'best_auc_lr', 'early_loss_auc', 'best_acc_lr', 'final_acc', 'matrix_cos_to_-grad', 'matrix_update_norm', 'wall_sec'], compact_rows)}

## LR Grid Means
{markdown_table(['optimizer', 'lr', 'n', 'early_loss_auc', 'final_loss', 'final_acc', 'matrix_cos_to_-grad', 'polar_err', 'wall_sec', 'nonfinite'], lr_rows)}

## Per Seed Metrics
{markdown_table(['optimizer', 'lr', 'seed', 'early_loss_auc', 'final_loss', 'final_acc', 'matrix_cos_to_-grad', 'wall_sec', 'nonfinite'], per_seed_rows)}

## Gate Assessment
- Early-loss AUC gain vs AdamW: `{fmt_float(gate.get('auc_gain_vs_adamw'), 4)}`; vs SGD+momentum: `{fmt_float(gate.get('auc_gain_vs_sgd_momentum'), 4)}`. Positive means lower loss AUC for Muon-like.
- Final accuracy gain vs AdamW: `{fmt_float(gate.get('acc_gain_vs_adamw'), 4)}`; vs SGD+momentum: `{fmt_float(gate.get('acc_gain_vs_sgd_momentum'), 4)}`.
- Decision rule: go only if Muon-like beats both AdamW and SGD+momentum by at least 3% relative early-loss AUC reduction or +0.03 absolute final accuracy.
- Recommendation: `{gate['recommendation']}`.

## Negative And Null Findings
If the gate is `stop`, the tested Muon-like polar update did not produce the required positive-control margin under this cheap setting. Matching or losing here should not be reported as a negative result on Muon generally; it only stops this exact tiny sklearn-digits branch unless a manager assigns a revised task.

## Limitations
- Single task only: sklearn digits tiny MLP. Fashion-MNIST was not used because the assignment preferred digits unless local Fashion-MNIST was already available without slow download.
- This is a small CPU probe, not a convergence benchmark.
- The Muon-like optimizer uses exact SVD polar factors, not Newton-Schulz, distributed Muon, or a tuned production implementation.
- LR grids are intentionally tiny; a positive result would still need a larger seed/task check for the team-lead gate.
- Geometry metrics are measured on each optimizer's actual trajectory, so cosines compare update character but are not same-parameter pairwise direction tests.

## Next Step
{('Stop this branch and return the null result to McClintock.' if gate['recommendation'] == 'stop' else 'Promote to a second cheap task/seed check before any larger run.')}
"""
    cfg.report_path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--early-steps", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--train-size", type=int, default=1400)
    parser.add_argument("--eval-size", type=int, default=360)
    parser.add_argument("--beta", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--adamw-lrs", default="0.001,0.003,0.01")
    parser.add_argument("--sgd-lrs", default="0.03,0.1,0.3")
    parser.add_argument("--sign-lrs", default="0.0003,0.001,0.003")
    parser.add_argument("--normalized-lrs", default="0.03,0.1,0.3")
    parser.add_argument("--muon-lrs", default="0.001,0.003,0.01,0.03")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", type=Path, default=Path("/workspace/research/cycle-muon-polar-baseline/artifacts"))
    parser.add_argument("--report-path", type=Path, default=Path("/workspace/reports/C9_muon_polar_baseline.md"))
    parser.add_argument("--run-id", default="")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--torch-threads", type=int, default=2)
    args = parser.parse_args()

    run_id = args.run_id or f"C9_muon_polar_baseline_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    cfg = Config(
        seeds=parse_seeds(args.seeds),
        steps=args.steps,
        early_steps=args.early_steps,
        batch_size=args.batch_size,
        train_size=args.train_size,
        eval_size=args.eval_size,
        beta=args.beta,
        weight_decay=args.weight_decay,
        device=args.device,
        output_dir=args.output_dir,
        report_path=args.report_path,
        run_id=run_id,
        log_every=args.log_every,
        torch_threads=args.torch_threads,
    )
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    result_path = cfg.output_dir / f"{cfg.run_id}_results.json"
    log_path = cfg.output_dir / f"{cfg.run_id}.jsonl"
    logger = JsonlLogger(log_path, cfg.run_id)

    set_deterministic(0, cfg.torch_threads)
    specs = (
        [OptimizerSpec("adamw", lr, cfg.beta, cfg.weight_decay) for lr in parse_lrs(args.adamw_lrs)]
        + [OptimizerSpec("sgd_momentum", lr, cfg.beta, cfg.weight_decay) for lr in parse_lrs(args.sgd_lrs)]
        + [OptimizerSpec("sign_momentum", lr, cfg.beta, cfg.weight_decay) for lr in parse_lrs(args.sign_lrs)]
        + [OptimizerSpec("normalized_momentum", lr, cfg.beta, cfg.weight_decay) for lr in parse_lrs(args.normalized_lrs)]
        + [OptimizerSpec("muon_svd", lr, cfg.beta, cfg.weight_decay) for lr in parse_lrs(args.muon_lrs)]
    )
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
            "optimizers": [spec.__dict__ for spec in specs],
            "device": cfg.device,
        },
        message="starting C9 Muon/polar baseline CPU probe",
    )

    summaries: list[dict[str, object]] = []
    step_rows: list[dict[str, object]] = []
    total_jobs = len(cfg.seeds) * len(specs)
    job_idx = 0
    for seed in cfg.seeds:
        set_deterministic(seed, cfg.torch_threads)
        dataset_name, x_train, y_train, x_eval, y_eval = load_digits_tensors(seed, cfg.train_size, cfg.eval_size)
        base_model = TinyMLP()
        base_state = {k: v.detach().clone() for k, v in base_model.state_dict().items()}
        batches = make_batches(x_train.shape[0], cfg.steps, cfg.batch_size, seed)
        for spec in specs:
            job_idx += 1
            logger.write(
                "heartbeat",
                "train",
                0,
                "running",
                metrics={"job_idx": job_idx, "total_jobs": total_jobs, "seed": seed, "lr": spec.lr},
                message=f"{dataset_name} {spec.key}",
            )
            summary, rows = run_one(seed, spec, base_state, x_train, y_train, x_eval, y_eval, batches, cfg)
            summaries.append(summary)
            step_rows.extend(rows)
            logger.write(
                "eval",
                "eval",
                cfg.steps,
                "ok" if not summary["nonfinite"] else "warning",
                metrics={
                    "seed": seed,
                    "optimizer": spec.optimizer,
                    "lr": spec.lr,
                    "early_loss_auc": summary["early_loss_auc"],
                    "final_loss": summary["final_loss"],
                    "final_acc": summary["final_acc"],
                    "wall_time_sec": summary["wall_time_sec"],
                },
            )

    by_lr, by_optimizer, gate = aggregate_summaries(summaries)
    commands = [
        "uv run python -m py_compile /workspace/research/cycle-muon-polar-baseline/muon_polar_baseline_probe.py",
        (
            "uv run python /workspace/research/cycle-muon-polar-baseline/muon_polar_baseline_probe.py "
            f"--run-id {cfg.run_id}"
        ),
    ]
    payload = {
        "run_id": cfg.run_id,
        "schema": "C9_muon_polar_baseline_results_v1",
        "config": {
            "seeds": cfg.seeds,
            "steps": cfg.steps,
            "early_steps": cfg.early_steps,
            "batch_size": cfg.batch_size,
            "train_size": cfg.train_size,
            "eval_size": cfg.eval_size,
            "beta": cfg.beta,
            "weight_decay": cfg.weight_decay,
            "device": cfg.device,
            "torch_threads": cfg.torch_threads,
        },
        "summaries": summaries,
        "by_lr": by_lr,
        "by_optimizer": by_optimizer,
        "gate": gate,
        "step_rows": step_rows,
        "artifacts": {
            "results_json": str(result_path),
            "jsonl_log": str(log_path),
            "report": str(cfg.report_path),
        },
        "commands": commands,
    }
    result_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    write_report(cfg, result_path, log_path, summaries, by_lr, by_optimizer, gate, commands)
    logger.write(
        "run_end",
        "done",
        cfg.steps,
        "completed",
        metrics={"recommendation": gate["recommendation"], "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0},
        artifacts={"results_json": str(result_path), "report": str(cfg.report_path)},
    )
    print(json.dumps({"run_id": cfg.run_id, "gate": gate, "results": str(result_path), "report": str(cfg.report_path)}, indent=2))


if __name__ == "__main__":
    main()
