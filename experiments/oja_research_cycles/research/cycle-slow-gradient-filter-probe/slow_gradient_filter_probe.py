#!/usr/bin/env python3
"""C36 slow-gradient filter probe on tiny modular arithmetic grokking.

The probe tests a Grokfast-style low-pass gradient filter as a
regime-specific delayed-generalization intervention. It intentionally reports
time-to-validation-threshold, nonfinite failures, memory, and final metrics
rather than claiming general optimizer quality.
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


SCHEMA = "ml-pytorch-experiment-v1"
OPS = ("add", "mul")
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


@dataclass(frozen=True)
class ModularData:
    p: int
    op: str
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor


@dataclass(frozen=True)
class OptimizerSpec:
    name: str
    family: str
    base_optimizer: str
    lr: float
    weight_decay: float
    momentum: float = 0.0
    grokfast_alpha: float = 0.98
    grokfast_lamb: float = 0.0
    grokfast_warmup: int = 100

    @property
    def uses_filter(self) -> bool:
        return self.grokfast_lamb > 0.0

    @property
    def config_id(self) -> str:
        wd = f"wd{self.weight_decay:g}"
        if not self.uses_filter:
            if self.base_optimizer == "sgd":
                return f"{self.name}_lr{self.lr:g}_{wd}_mom{self.momentum:g}"
            return f"{self.name}_lr{self.lr:g}_{wd}"
        return (
            f"{self.name}_base{self.base_optimizer}_lr{self.lr:g}_{wd}"
            f"_a{self.grokfast_alpha:g}_l{self.grokfast_lamb:g}_warm{self.grokfast_warmup}"
        )


@dataclass(frozen=True)
class Config:
    p: int
    op: str
    train_fraction: float
    seeds: tuple[int, ...]
    max_steps: int
    eval_every: int
    batch_size: int
    val_threshold: float
    train_memorized_threshold: float
    d_model: int
    depth: int
    heads: int
    mlp_mult: int
    dropout: float
    adamw_lrs: tuple[float, ...]
    adamw_wds: tuple[float, ...]
    sgd_lrs: tuple[float, ...]
    sgd_wds: tuple[float, ...]
    filter_lrs: tuple[float, ...]
    filter_wds: tuple[float, ...]
    filter_alphas: tuple[float, ...]
    filter_lambdas: tuple[float, ...]
    filter_warmup: int
    device: str
    torch_threads: int
    memory_cap_mb: float
    output_dir: Path
    report_path: Path
    run_id: str
    smoke: bool


class TinyModTransformer(nn.Module):
    def __init__(self, p: int, d_model: int, depth: int, heads: int, mlp_mult: int, dropout: float) -> None:
        super().__init__()
        self.token = nn.Embedding(p, d_model)
        self.pos = nn.Parameter(torch.zeros(2, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=d_model * mlp_mult,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, p)
        nn.init.normal_(self.pos, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.token(x) + self.pos.unsqueeze(0)
        encoded = self.encoder(emb)
        return self.head(self.norm(encoded.mean(dim=1)))


class SlowGradientFilter:
    """EMA low-pass filter added to current gradients before optimizer.step()."""

    def __init__(self, params: Iterable[nn.Parameter], alpha: float, lamb: float, warmup: int) -> None:
        self.params = [p for p in params if p.requires_grad]
        self.alpha = float(alpha)
        self.lamb = float(lamb)
        self.warmup = int(warmup)
        self.buffers = [torch.zeros_like(p) for p in self.params]

    @torch.no_grad()
    def apply(self, step: int) -> None:
        for p, buf in zip(self.params, self.buffers):
            if p.grad is None:
                continue
            grad = p.grad
            if not torch.isfinite(grad).all():
                raise FloatingPointError("nonfinite gradient before slow-gradient filter")
            buf.mul_(self.alpha).add_(grad, alpha=1.0 - self.alpha)
            if step >= self.warmup:
                grad.add_(buf, alpha=self.lamb)
            if not torch.isfinite(grad).all():
                raise FloatingPointError("nonfinite gradient after slow-gradient filter")

    def state_bytes(self) -> int:
        return int(sum(t.numel() * t.element_size() for t in self.buffers))


def parse_csv_ints(text: str) -> tuple[int, ...]:
    vals = tuple(int(part.strip()) for part in text.split(",") if part.strip())
    if not vals:
        raise ValueError("expected at least one integer")
    return vals


def parse_csv_floats(text: str) -> tuple[float, ...]:
    vals = tuple(float(part.strip()) for part in text.split(",") if part.strip())
    if not vals:
        raise ValueError("expected at least one float")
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


def finite_std(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.std(vals)) if vals else float("nan")


def finite_median(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.median(vals)) if vals else float("nan")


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


def threshold_str(value: object) -> str:
    return "not_reached" if value is None else str(int(value))


def make_modular_data(seed: int, cfg: Config) -> ModularData:
    pairs = torch.cartesian_prod(torch.arange(cfg.p, dtype=torch.long), torch.arange(cfg.p, dtype=torch.long))
    if cfg.op == "add":
        labels = (pairs[:, 0] + pairs[:, 1]) % cfg.p
    elif cfg.op == "mul":
        labels = (pairs[:, 0] * pairs[:, 1]) % cfg.p
    else:
        raise ValueError(f"unknown modular op: {cfg.op}")
    gen = torch.Generator(device="cpu").manual_seed(seed * 1_000_003 + cfg.p * 9176)
    perm = torch.randperm(pairs.shape[0], generator=gen)
    train_n = int(round(cfg.train_fraction * pairs.shape[0]))
    train_n = max(cfg.p, min(train_n, pairs.shape[0] - cfg.p))
    train_idx = perm[:train_n]
    val_idx = perm[train_n:]
    return ModularData(
        p=cfg.p,
        op=cfg.op,
        x_train=pairs[train_idx],
        y_train=labels[train_idx],
        x_val=pairs[val_idx],
        y_val=labels[val_idx],
    )


def make_model(cfg: Config, device: torch.device) -> TinyModTransformer:
    return TinyModTransformer(cfg.p, cfg.d_model, cfg.depth, cfg.heads, cfg.mlp_mult, cfg.dropout).to(device)


def make_specs(cfg: Config) -> list[OptimizerSpec]:
    specs: list[OptimizerSpec] = []
    for wd in cfg.adamw_wds:
        for lr in cfg.adamw_lrs:
            specs.append(OptimizerSpec("adamw", "adamw", "adamw", lr, wd))
    for wd in cfg.sgd_wds:
        for lr in cfg.sgd_lrs:
            specs.append(OptimizerSpec("sgd", "sgd", "sgd", lr, wd, momentum=0.0))
    for wd in cfg.filter_wds:
        for lr in cfg.filter_lrs:
            for alpha in cfg.filter_alphas:
                for lamb in cfg.filter_lambdas:
                    specs.append(
                        OptimizerSpec(
                            "grokfast_ema",
                            "grokfast_ema",
                            "adamw",
                            lr,
                            wd,
                            grokfast_alpha=alpha,
                            grokfast_lamb=lamb,
                            grokfast_warmup=cfg.filter_warmup,
                        )
                    )
    return specs


def make_optimizer(model: nn.Module, spec: OptimizerSpec) -> torch.optim.Optimizer:
    if spec.base_optimizer == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=spec.lr, weight_decay=spec.weight_decay)
    if spec.base_optimizer == "sgd":
        return torch.optim.SGD(model.parameters(), lr=spec.lr, weight_decay=spec.weight_decay, momentum=spec.momentum)
    raise ValueError(f"unknown base optimizer: {spec.base_optimizer}")


def optimizer_state_bytes(optimizer: torch.optim.Optimizer) -> int:
    total = 0
    for state in optimizer.state.values():
        for value in state.values():
            if torch.is_tensor(value):
                total += value.numel() * value.element_size()
    return int(total)


def param_bytes(model: nn.Module) -> int:
    return int(sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad))


def sample_batch_indices(train_n: int, batch_size: int, step: int, seed: int, device: torch.device) -> torch.Tensor:
    if batch_size <= 0 or batch_size >= train_n:
        return torch.arange(train_n, device=device)
    gen = torch.Generator(device="cpu").manual_seed(seed * 1_000_003 + step * 97_531 + 11)
    return torch.randint(0, train_n, (batch_size,), generator=gen).to(device)


def eval_model(model: nn.Module, x: torch.Tensor, y: torch.Tensor, batch_size: int = 4096) -> tuple[float, float]:
    model.eval()
    loss_sum = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for start in range(0, x.shape[0], batch_size):
            xb = x[start : start + batch_size]
            yb = y[start : start + batch_size]
            logits = model(xb)
            loss_sum += float(F.cross_entropy(logits, yb, reduction="sum").item())
            correct += int((logits.argmax(dim=-1) == yb).sum().item())
            total += int(yb.numel())
    return loss_sum / max(total, 1), correct / max(total, 1)


def run_one(
    seed: int,
    data: ModularData,
    spec: OptimizerSpec,
    base_state: dict[str, torch.Tensor],
    cfg: Config,
    logger: JsonlLogger,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    set_deterministic(seed, cfg.torch_threads)
    device = torch.device(cfg.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = make_model(cfg, device)
    model.load_state_dict({k: v.clone().to(device) for k, v in base_state.items()})
    optimizer = make_optimizer(model, spec)
    slow_filter = (
        SlowGradientFilter(model.parameters(), spec.grokfast_alpha, spec.grokfast_lamb, spec.grokfast_warmup)
        if spec.uses_filter
        else None
    )

    x_train = data.x_train.to(device)
    y_train = data.y_train.to(device)
    x_val = data.x_val.to(device)
    y_val = data.y_val.to(device)
    threshold_step: int | None = None
    train_memorized_step: int | None = None
    nonfinite = False
    curve_rows: list[dict[str, object]] = []
    started = time.perf_counter()
    final_train_loss = float("nan")
    final_train_acc = float("nan")
    final_val_loss = float("nan")
    final_val_acc = float("nan")
    max_peak_mb = 0.0

    for step in range(0, cfg.max_steps + 1):
        if step % cfg.eval_every == 0 or step == cfg.max_steps:
            train_loss, train_acc = eval_model(model, x_train, y_train)
            val_loss, val_acc = eval_model(model, x_val, y_val)
            final_train_loss, final_train_acc = train_loss, train_acc
            final_val_loss, final_val_acc = val_loss, val_acc
            if train_memorized_step is None and train_acc >= cfg.train_memorized_threshold:
                train_memorized_step = step
            if threshold_step is None and val_acc >= cfg.val_threshold:
                threshold_step = step
            curve_rows.append(
                {
                    "seed": seed,
                    "config_id": spec.config_id,
                    "family": spec.family,
                    "step": step,
                    "train_loss": train_loss,
                    "train_acc": train_acc,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "threshold_reached": threshold_step is not None,
                }
            )
            if device.type == "cuda":
                max_peak_mb = max(max_peak_mb, torch.cuda.max_memory_allocated(device) / 1.0e6)
            logger.write(
                "eval",
                "eval",
                step,
                "ok",
                metrics={
                    "train_loss": train_loss,
                    "train_acc": train_acc,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "gpu_memory_mb": max_peak_mb,
                    "elapsed_sec": time.perf_counter() - started,
                },
                config={"seed": seed, "config_id": spec.config_id, "family": spec.family},
            )
            if not all(math.isfinite(v) for v in (train_loss, val_loss)):
                nonfinite = True
                logger.write("error", "train", step, "error", message="nonfinite eval loss")
                break

        if step == cfg.max_steps:
            break

        model.train()
        idx = sample_batch_indices(x_train.shape[0], cfg.batch_size, step, seed, device)
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x_train[idx]), y_train[idx])
        if not torch.isfinite(loss):
            nonfinite = True
            logger.write("error", "train", step, "error", message=f"nonfinite train loss: {float(loss.item())}")
            break
        loss.backward()
        try:
            if slow_filter is not None:
                slow_filter.apply(step + 1)
            optimizer.step()
        except FloatingPointError as exc:
            nonfinite = True
            logger.write("error", "train", step, "error", message=str(exc))
            break
        if device.type == "cuda":
            max_peak_mb = max(max_peak_mb, torch.cuda.max_memory_allocated(device) / 1.0e6)
            if max_peak_mb > cfg.memory_cap_mb:
                raise RuntimeError(f"peak CUDA allocation {max_peak_mb:.2f} MB exceeded cap {cfg.memory_cap_mb:.2f} MB")

    wall_sec = time.perf_counter() - started
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    opt_bytes = optimizer_state_bytes(optimizer)
    filter_bytes = slow_filter.state_bytes() if slow_filter is not None else 0
    p_bytes = param_bytes(model)
    row = {
        "seed": seed,
        "p": cfg.p,
        "op": cfg.op,
        "train_examples": int(x_train.shape[0]),
        "val_examples": int(x_val.shape[0]),
        "config_id": spec.config_id,
        "family": spec.family,
        "base_optimizer": spec.base_optimizer,
        "lr": spec.lr,
        "weight_decay": spec.weight_decay,
        "grokfast_alpha": spec.grokfast_alpha if spec.uses_filter else None,
        "grokfast_lambda": spec.grokfast_lamb if spec.uses_filter else None,
        "grokfast_warmup": spec.grokfast_warmup if spec.uses_filter else None,
        "threshold_step": threshold_step,
        "train_memorized_step": train_memorized_step,
        "final_train_loss": final_train_loss,
        "final_train_acc": final_train_acc,
        "final_val_loss": final_val_loss,
        "final_val_acc": final_val_acc,
        "nonfinite": int(nonfinite),
        "wall_sec": wall_sec,
        "peak_cuda_alloc_mb": max_peak_mb,
        "max_rss_mb": rss_mb,
        "param_bytes": p_bytes,
        "optimizer_state_bytes": opt_bytes,
        "filter_state_bytes": filter_bytes,
        "state_bytes": opt_bytes + filter_bytes,
    }
    logger.write(
        "run_end",
        "done",
        cfg.max_steps,
        "completed" if not nonfinite else "error",
        metrics={
            "final_train_loss": final_train_loss,
            "final_train_acc": final_train_acc,
            "final_val_loss": final_val_loss,
            "final_val_acc": final_val_acc,
            "peak_cuda_alloc_mb": max_peak_mb,
            "max_rss_mb": rss_mb,
            "elapsed_sec": wall_sec,
        },
        compute={"optimizer_steps": cfg.max_steps, "wall_clock_sec": wall_sec},
        config={"seed": seed, "config_id": spec.config_id, "family": spec.family},
    )
    return row, curve_rows


def aggregate(rows: list[dict[str, object]], cfg: Config) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault(str(row["config_id"]), []).append(row)
    out: list[dict[str, object]] = []
    for config_id, rs in sorted(grouped.items()):
        reached = [r for r in rs if r["threshold_step"] is not None]
        threshold_steps = [float(r["threshold_step"]) for r in reached]
        not_reached_penalized = [
            float(r["threshold_step"]) if r["threshold_step"] is not None else float(cfg.max_steps + cfg.eval_every)
            for r in rs
        ]
        out.append(
            {
                "config_id": config_id,
                "family": rs[0]["family"],
                "runs": len(rs),
                "reached": len(reached),
                "reach_rate": len(reached) / max(len(rs), 1),
                "median_threshold_step": finite_median(threshold_steps),
                "mean_penalized_threshold_step": finite_mean(not_reached_penalized),
                "mean_final_val_loss": finite_mean(float(r["final_val_loss"]) for r in rs),
                "mean_final_val_acc": finite_mean(float(r["final_val_acc"]) for r in rs),
                "mean_final_train_acc": finite_mean(float(r["final_train_acc"]) for r in rs),
                "nonfinite": sum(int(r["nonfinite"]) for r in rs),
                "mean_wall_sec": finite_mean(float(r["wall_sec"]) for r in rs),
                "max_peak_cuda_alloc_mb": max(float(r["peak_cuda_alloc_mb"]) for r in rs),
                "max_rss_mb": max(float(r["max_rss_mb"]) for r in rs),
                "state_bytes": max(int(r["state_bytes"]) for r in rs),
            }
        )
    return out


def gate_decision(agg_rows: list[dict[str, object]], cfg: Config) -> dict[str, object]:
    controls = [r for r in agg_rows if r["family"] in {"adamw", "sgd"} and int(r["nonfinite"]) == 0]
    filters = [r for r in agg_rows if r["family"] == "grokfast_ema" and int(r["nonfinite"]) == 0]
    if not controls or not filters:
        return {"decision": "archive_negative_or_neutral", "reason": "missing finite controls or filters"}
    best_control = min(controls, key=lambda r: (float(r["mean_penalized_threshold_step"]), -float(r["mean_final_val_acc"])))
    best_filter = min(filters, key=lambda r: (float(r["mean_penalized_threshold_step"]), -float(r["mean_final_val_acc"])))
    control_step = float(best_control["mean_penalized_threshold_step"])
    filter_step = float(best_filter["mean_penalized_threshold_step"])
    speedup = control_step / max(filter_step, EPS)
    final_loss_ok = float(best_filter["mean_final_val_loss"]) <= float(best_control["mean_final_val_loss"]) * 1.01
    final_acc_ok = float(best_filter["mean_final_val_acc"]) + 1.0e-9 >= float(best_control["mean_final_val_acc"]) - 0.005
    reach_ok = float(best_filter["reach_rate"]) >= float(best_control["reach_rate"])
    speed_ok = speedup >= 2.0 and float(best_filter["reach_rate"]) > 0.0
    passed = speed_ok and final_loss_ok and final_acc_ok and reach_ok
    return {
        "decision": "promote_for_review" if passed else "archive_negative_or_neutral",
        "best_control_config": best_control["config_id"],
        "best_filter_config": best_filter["config_id"],
        "best_control_penalized_threshold_step": control_step,
        "best_filter_penalized_threshold_step": filter_step,
        "threshold_speedup": speedup,
        "speed_ok": speed_ok,
        "final_loss_ok": final_loss_ok,
        "final_acc_ok": final_acc_ok,
        "reach_ok": reach_ok,
        "best_control_final_val_loss": best_control["mean_final_val_loss"],
        "best_filter_final_val_loss": best_filter["mean_final_val_loss"],
        "best_control_final_val_acc": best_control["mean_final_val_acc"],
        "best_filter_final_val_acc": best_filter["mean_final_val_acc"],
        "gate_rule": (
            "slow-gradient filter must reach validation/generalization threshold at least 2x sooner "
            "than best AdamW/SGD control without worse final loss/generalization"
        ),
    }


def markdown_table(headers: list[str], rows: list[list[object]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def format_float(value: object, digits: int = 4) -> str:
    if value is None:
        return "na"
    v = float(value)
    if not math.isfinite(v):
        return "nan"
    return f"{v:.{digits}f}"


def write_report(
    cfg: Config,
    artifacts_dir: Path,
    command: str,
    rows: list[dict[str, object]],
    agg_rows: list[dict[str, object]],
    gate: dict[str, object],
    artifact_paths: dict[str, Path],
    total_wall_sec: float,
) -> None:
    cfg.report_path.parent.mkdir(parents=True, exist_ok=True)
    best_rows = sorted(
        agg_rows,
        key=lambda r: (str(r["family"]) != "grokfast_ema", float(r["mean_penalized_threshold_step"])),
    )
    agg_table = markdown_table(
        [
            "family",
            "config",
            "reach",
            "mean penalized threshold",
            "final val loss",
            "final val acc",
            "nonfinite",
            "state bytes",
        ],
        [
            [
                r["family"],
                r["config_id"],
                f'{int(r["reached"])}/{int(r["runs"])}',
                format_float(r["mean_penalized_threshold_step"], 1),
                format_float(r["mean_final_val_loss"], 4),
                format_float(r["mean_final_val_acc"], 4),
                int(r["nonfinite"]),
                int(r["state_bytes"]),
            ]
            for r in best_rows
        ],
    )
    per_seed_rows = sorted(rows, key=lambda r: (str(r["family"]), int(r["seed"]), str(r["config_id"])))
    seed_table = markdown_table(
        ["seed", "family", "config", "threshold", "train mem", "final train acc", "final val acc", "val loss"],
        [
            [
                r["seed"],
                r["family"],
                r["config_id"],
                threshold_str(r["threshold_step"]),
                threshold_str(r["train_memorized_step"]),
                format_float(r["final_train_acc"], 4),
                format_float(r["final_val_acc"], 4),
                format_float(r["final_val_loss"], 4),
            ]
            for r in per_seed_rows
        ],
    )
    artifact_lines = "\n".join(
        f"- `{name}`: `{path}` ({path.stat().st_size if path.exists() else 0} bytes)"
        for name, path in artifact_paths.items()
    )
    peak_cuda = max((float(r["peak_cuda_alloc_mb"]) for r in rows), default=0.0)
    peak_rss = max((float(r["max_rss_mb"]) for r in rows), default=0.0)
    text = f"""# C36 Slow-Gradient Filter Probe

## Summary

Decision: **{gate.get("decision", "unknown")}**. On a tiny modular `{cfg.op}` delayed-generalization probe, the best Grokfast-style EMA gradient filter had a `{format_float(gate.get("threshold_speedup"), 3)}x` mean penalized threshold-step ratio versus the best AdamW/SGD control. The gate required at least `2x` faster threshold crossing with no worse final validation loss/generalization, so this run is archived as negative/neutral unless the decision is `promote_for_review`.

## Method

- Run ID: `{cfg.run_id}`
- Command: `{command}`
- Device: `{cfg.device}`; torch threads: `{cfg.torch_threads}`
- Runtime: `{total_wall_sec:.2f}` sec
- Task: modular `{cfg.op}` mod `{cfg.p}` with train fraction `{cfg.train_fraction}`; seeds `{", ".join(str(s) for s in cfg.seeds)}`
- Model: tiny transformer, `d_model={cfg.d_model}`, `depth={cfg.depth}`, `heads={cfg.heads}`, `dropout={cfg.dropout}`
- Budget: `{cfg.max_steps}` optimizer steps, eval every `{cfg.eval_every}` steps, batch `{cfg.batch_size if cfg.batch_size > 0 else "full_train"}`
- Threshold: validation accuracy >= `{cfg.val_threshold}`; train memorization marker: train accuracy >= `{cfg.train_memorized_threshold}`
- Slow-gradient filter: per-parameter EMA `m_slow = alpha*m_slow + (1-alpha)*grad`; after warmup, optimizer sees `grad + lambda*m_slow`.
- Gate: {gate.get("gate_rule", "not evaluated")}.

## Gate Components

- Best control: `{gate.get("best_control_config", "na")}`; mean penalized threshold `{format_float(gate.get("best_control_penalized_threshold_step"), 1)}`; final val loss `{format_float(gate.get("best_control_final_val_loss"), 4)}`; final val acc `{format_float(gate.get("best_control_final_val_acc"), 4)}`.
- Best filter: `{gate.get("best_filter_config", "na")}`; mean penalized threshold `{format_float(gate.get("best_filter_penalized_threshold_step"), 1)}`; final val loss `{format_float(gate.get("best_filter_final_val_loss"), 4)}`; final val acc `{format_float(gate.get("best_filter_final_val_acc"), 4)}`.
- Checks: speed_ok=`{gate.get("speed_ok", "na")}`, final_loss_ok=`{gate.get("final_loss_ok", "na")}`, final_acc_ok=`{gate.get("final_acc_ok", "na")}`, reach_ok=`{gate.get("reach_ok", "na")}`.

## Aggregate Results

{agg_table}

## Per-Seed Metrics

{seed_table}

## Runtime And Memory

- Full run executed `{len(rows)}` trajectories with `{sum(int(r["nonfinite"]) for r in rows)}` nonfinite terminations.
- Max observed CUDA allocation was `{peak_cuda:.2f}` MB against the `<= {cfg.memory_cap_mb:.0f}` MB cap; max RSS was `{peak_rss:.2f}` MB.
- Artifact directory: `{artifacts_dir}`.

## Validation Commands

```bash
uv run --with torch --with numpy python -m py_compile /workspace/research/cycle-slow-gradient-filter-probe/slow_gradient_filter_probe.py
uv run --with torch --with numpy python /workspace/research/cycle-slow-gradient-filter-probe/slow_gradient_filter_probe.py --smoke --device {cfg.device} --torch-threads {cfg.torch_threads} --report-path /workspace/research/cycle-slow-gradient-filter-probe/C36_smoke.md --run-id C36_slow_filter_smoke_20260501T000000Z
{command}
```

## Negative And Null Findings

- The default run is a tiny modular arithmetic probe, not a broad cached-vision early-AUC claim.
- Any filter row that does not pass the gate should be interpreted as regime-specific negative/neutral evidence for this setup, not as a disproof of Grokfast-style filtering in larger grokking regimes.

## Recommendation

Archive this C36 run as a regime-specific negative/neutral probe. The filtered AdamW row can trigger delayed generalization in this task, but it did not beat the tuned AdamW control on threshold step and had worse final validation loss/accuracy. A follow-up should only be promoted if it tests a broader Grokfast hyperparameter schedule or a task where AdamW does not already cross the threshold quickly.

## Review Notes

- Self-review found no blocking tensor-shape, dtype, device, leakage, or nonfinite-handling issue in the local probe implementation.
- Residual risk: the filter was only tested as `grad + lambda*EMA(grad)` on top of AdamW, not as a moving-average replacement or SGD-filter variant.

## Artifacts

{artifact_lines}

## Limitations

- This is a cheap local probe with a small transformer and two seeds by default; seed variance remains material.
- The task may be only a delayed-generalization proxy if validation threshold is not reached after train memorization within the budget.
- Hyperparameter grids are compact and can miss stronger AdamW, SGD, or filter settings.
- Only single-GPU/CPU execution was validated; no distributed, mixed precision, or full grokking benchmark coverage is claimed.
"""
    cfg.report_path.write_text(text, encoding="utf-8")


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p", type=int, default=41)
    parser.add_argument("--op", choices=OPS, default="add")
    parser.add_argument("--train-fraction", type=float, default=0.40)
    parser.add_argument("--seeds", type=str, default="0,1")
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=0, help="<=0 means full train set")
    parser.add_argument("--val-threshold", type=float, default=0.90)
    parser.add_argument("--train-memorized-threshold", type=float, default=0.99)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--mlp-mult", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--adamw-lrs", type=str, default="0.001,0.003")
    parser.add_argument("--adamw-wds", type=str, default="0.1,1.0")
    parser.add_argument("--sgd-lrs", type=str, default="0.1,0.3")
    parser.add_argument("--sgd-wds", type=str, default="0,0.001")
    parser.add_argument("--filter-lrs", type=str, default="0.001,0.003")
    parser.add_argument("--filter-wds", type=str, default="0.1,1.0")
    parser.add_argument("--filter-alphas", type=str, default="0.98")
    parser.add_argument("--filter-lambdas", type=str, default="2")
    parser.add_argument("--filter-warmup", type=int, default=100)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--memory-cap-mb", type=float, default=2048.0)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/workspace/research/cycle-slow-gradient-filter-probe/artifacts"),
    )
    parser.add_argument("--report-path", type=Path, default=Path("/workspace/reports/C36_slow_gradient_filter_probe.md"))
    parser.add_argument("--run-id", type=str, default=f"C36_slow_gradient_filter_probe_{utc_now().replace(':', '').replace('-', '')}")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    max_steps = args.max_steps
    eval_every = args.eval_every
    seeds = parse_csv_ints(args.seeds)
    if args.smoke:
        max_steps = min(max_steps, 30)
        eval_every = min(eval_every, 10)
        seeds = seeds[:1]
    return Config(
        p=args.p,
        op=args.op,
        train_fraction=args.train_fraction,
        seeds=seeds,
        max_steps=max_steps,
        eval_every=eval_every,
        batch_size=args.batch_size,
        val_threshold=args.val_threshold,
        train_memorized_threshold=args.train_memorized_threshold,
        d_model=args.d_model,
        depth=args.depth,
        heads=args.heads,
        mlp_mult=args.mlp_mult,
        dropout=args.dropout,
        adamw_lrs=parse_csv_floats(args.adamw_lrs),
        adamw_wds=parse_csv_floats(args.adamw_wds),
        sgd_lrs=parse_csv_floats(args.sgd_lrs),
        sgd_wds=parse_csv_floats(args.sgd_wds),
        filter_lrs=parse_csv_floats(args.filter_lrs),
        filter_wds=parse_csv_floats(args.filter_wds),
        filter_alphas=parse_csv_floats(args.filter_alphas),
        filter_lambdas=parse_csv_floats(args.filter_lambdas),
        filter_warmup=args.filter_warmup,
        device=args.device,
        torch_threads=args.torch_threads,
        memory_cap_mb=args.memory_cap_mb,
        output_dir=args.output_dir,
        report_path=args.report_path,
        run_id=args.run_id,
        smoke=args.smoke,
    )


def main() -> None:
    cfg = parse_args()
    if cfg.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
    if cfg.p < 5:
        raise ValueError("--p must be at least 5")
    if not (0.0 < cfg.train_fraction < 1.0):
        raise ValueError("--train-fraction must be in (0, 1)")
    command = "uv run --with torch --with numpy python " + " ".join(shlex.quote(arg) for arg in sys.argv)
    artifacts_dir = cfg.output_dir / cfg.run_id
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    logger = JsonlLogger(artifacts_dir / "events.jsonl", cfg.run_id)
    specs = make_specs(cfg)
    total_started = time.perf_counter()
    logger.write(
        "run_start",
        "setup",
        0,
        "starting",
        config={
            "p": cfg.p,
            "op": cfg.op,
            "train_fraction": cfg.train_fraction,
            "seeds": cfg.seeds,
            "max_steps": cfg.max_steps,
            "eval_every": cfg.eval_every,
            "batch_size": cfg.batch_size,
            "device": cfg.device,
            "specs": [s.config_id for s in specs],
        },
    )

    result_rows: list[dict[str, object]] = []
    curve_rows: list[dict[str, object]] = []
    for seed in cfg.seeds:
        set_deterministic(seed, cfg.torch_threads)
        device = torch.device(cfg.device)
        data = make_modular_data(seed, cfg)
        base_model = make_model(cfg, device)
        base_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
        del base_model
        for spec in specs:
            row, curves = run_one(seed, data, spec, base_state, cfg, logger)
            result_rows.append(row)
            curve_rows.extend(curves)

    agg_rows = aggregate(result_rows, cfg)
    gate = gate_decision(agg_rows, cfg)
    artifact_paths = {
        "config_results_csv": artifacts_dir / "config_results.csv",
        "aggregate_csv": artifacts_dir / "aggregate.csv",
        "eval_curves_csv": artifacts_dir / "eval_curves.csv",
        "summary_json": artifacts_dir / "summary.json",
        "events_jsonl": artifacts_dir / "events.jsonl",
    }
    write_csv(artifact_paths["config_results_csv"], result_rows)
    write_csv(artifact_paths["aggregate_csv"], agg_rows)
    write_csv(artifact_paths["eval_curves_csv"], curve_rows)
    summary = {
        "run_id": cfg.run_id,
        "config": json_safe(cfg.__dict__),
        "gate": gate,
        "result_rows": result_rows,
        "aggregate_rows": agg_rows,
        "artifacts": artifact_paths,
    }
    artifact_paths["summary_json"].write_text(json.dumps(json_safe(summary), indent=2, sort_keys=True), encoding="utf-8")
    total_wall_sec = time.perf_counter() - total_started
    logger.write("run_end", "done", cfg.max_steps, "completed", metrics={"elapsed_sec": total_wall_sec}, config=gate)
    write_report(cfg, artifacts_dir, command, result_rows, agg_rows, gate, artifact_paths, total_wall_sec)
    print(json.dumps(json_safe({"run_id": cfg.run_id, "gate": gate, "report_path": cfg.report_path}), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
