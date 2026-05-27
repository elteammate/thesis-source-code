#!/usr/bin/env python3
"""C16 fair-LR replay of the C10-like sklearn-digits optimizer comparison."""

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
ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.999
ADAM_EPS = 1.0e-8
EPS = 1.0e-12

OPTIMIZER_FAMILY = {
    "adam": "full_adam",
    "adamw": "full_adam",
    "adamw_vonly": "vonly",
    "adam_momentum_only": "momentum_only",
    "sgd": "sgd",
    "sgd_momentum": "sgd_momentum",
    "normalized_momentum": "normalized_momentum",
    "sign_momentum": "sign_lion_like",
}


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
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.view(x.shape[0], -1))


@dataclass(frozen=True)
class TaskTensors:
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_eval: torch.Tensor
    y_eval: torch.Tensor


@dataclass
class OptimState:
    m: list[torch.Tensor]
    v: list[torch.Tensor]
    step: int = 0

    @classmethod
    def zeros(cls, params: Iterable[nn.Parameter]) -> "OptimState":
        ps = [p for p in params if p.requires_grad]
        return cls([torch.zeros_like(p) for p in ps], [torch.zeros_like(p) for p in ps], 0)

    def clone(self) -> "OptimState":
        return OptimState([x.detach().clone() for x in self.m], [x.detach().clone() for x in self.v], self.step)


def parse_csv_ints(text: str) -> tuple[int, ...]:
    return tuple(int(part.strip()) for part in text.split(",") if part.strip())


def parse_csv_floats(text: str) -> tuple[float, ...]:
    return tuple(float(part.strip()) for part in text.split(",") if part.strip())


def set_deterministic(seed: int, torch_threads: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(torch_threads)


def load_digits_tensors(seed: int, train_size: int, eval_size: int) -> TaskTensors:
    digits = load_digits()
    x = torch.tensor(digits.images, dtype=torch.float32).div_(16.0)
    y = torch.tensor(digits.target, dtype=torch.long)
    all_idx = np.arange(len(y))
    eval_n = min(eval_size, max(1, len(y) // 4))
    train_n = min(train_size, len(y) - eval_n)
    train_idx, eval_idx = train_test_split(
        all_idx,
        train_size=train_n,
        test_size=eval_n,
        stratify=y.numpy(),
        random_state=seed,
    )
    return TaskTensors(x[train_idx], y[train_idx], x[eval_idx], y[eval_idx])


def make_batches(num_examples: int, steps: int, batch_size: int, seed: int, salt: int) -> list[torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed + salt)
    return [torch.randint(0, num_examples, (batch_size,), generator=gen) for _ in range(steps)]


def params_requiring_grad(model: nn.Module) -> list[nn.Parameter]:
    return [p for p in model.parameters() if p.requires_grad]


def evaluate(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
    model.eval()
    with torch.no_grad():
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        acc = (logits.argmax(dim=1) == y).float().mean()
    return float(loss.item()), float(acc.item())


def compute_loss_and_grads(model: nn.Module, xb: torch.Tensor, yb: torch.Tensor) -> float:
    model.train()
    model.zero_grad(set_to_none=True)
    logits = model(xb)
    loss = F.cross_entropy(logits, yb)
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite loss")
    loss.backward()
    return float(loss.item())


def state_bytes(model: nn.Module, optimizer: str) -> int:
    numel = sum(p.numel() for p in params_requiring_grad(model))
    if optimizer in ("adam", "adamw"):
        slots = 2
    elif optimizer == "sgd":
        slots = 0
    else:
        slots = 1
    return int(numel * slots * 4)


@torch.no_grad()
def adam_family_step(
    model: nn.Module,
    state: OptimState,
    optimizer: str,
    lr: float,
    weight_decay: float,
) -> None:
    state.step += 1
    b1_corr = 1.0 - ADAM_BETA1**state.step
    b2_corr = 1.0 - ADAM_BETA2**state.step
    for i, p in enumerate(params_requiring_grad(model)):
        if p.grad is None:
            continue
        grad = p.grad
        if not torch.isfinite(grad).all():
            raise FloatingPointError("nonfinite gradient")
        if optimizer == "adam" and weight_decay:
            grad = grad.add(p, alpha=weight_decay)
        if optimizer in ("adamw", "adamw_vonly", "adam_momentum_only") and weight_decay:
            p.mul_(1.0 - lr * weight_decay)
        if optimizer in ("adam", "adamw"):
            state.m[i].mul_(ADAM_BETA1).add_(grad, alpha=1.0 - ADAM_BETA1)
            state.v[i].mul_(ADAM_BETA2).addcmul_(grad, grad, value=1.0 - ADAM_BETA2)
            m_hat = state.m[i] / b1_corr
            v_hat = state.v[i] / b2_corr
            p.addcdiv_(m_hat, v_hat.sqrt().add(ADAM_EPS), value=-lr)
        elif optimizer == "adamw_vonly":
            state.v[i].mul_(ADAM_BETA2).addcmul_(grad, grad, value=1.0 - ADAM_BETA2)
            v_hat = state.v[i] / b2_corr
            p.addcdiv_(grad, v_hat.sqrt().add(ADAM_EPS), value=-lr)
        elif optimizer == "adam_momentum_only":
            state.m[i].mul_(ADAM_BETA1).add_(grad, alpha=1.0 - ADAM_BETA1)
            m_hat = state.m[i] / b1_corr
            p.add_(m_hat, alpha=-lr)
        else:
            raise ValueError(f"not an Adam-family optimizer: {optimizer}")


@torch.no_grad()
def simple_step(model: nn.Module, state: OptimState, optimizer: str, lr: float, weight_decay: float) -> None:
    params = params_requiring_grad(model)
    if optimizer == "sgd":
        for p in params:
            if p.grad is None:
                continue
            grad = p.grad.add(p, alpha=weight_decay) if weight_decay else p.grad
            if not torch.isfinite(grad).all():
                raise FloatingPointError("nonfinite gradient")
            p.add_(grad, alpha=-lr)
        return
    if optimizer == "sgd_momentum":
        for i, p in enumerate(params):
            if p.grad is None:
                continue
            grad = p.grad.add(p, alpha=weight_decay) if weight_decay else p.grad
            if not torch.isfinite(grad).all():
                raise FloatingPointError("nonfinite gradient")
            state.m[i].mul_(ADAM_BETA1).add_(grad)
            p.add_(state.m[i], alpha=-lr)
        return
    if optimizer == "normalized_momentum":
        for i, p in enumerate(params):
            if p.grad is None:
                continue
            if not torch.isfinite(p.grad).all():
                raise FloatingPointError("nonfinite gradient")
            if weight_decay:
                p.mul_(1.0 - lr * weight_decay)
            state.m[i].mul_(ADAM_BETA1).add_(p.grad)
        direction = parameters_to_vector(state.m)
        denom = torch.linalg.vector_norm(direction).clamp_min(EPS)
        for p, m in zip(params, state.m):
            p.add_(m / denom, alpha=-lr)
        return
    if optimizer == "sign_momentum":
        for i, p in enumerate(params):
            if p.grad is None:
                continue
            if not torch.isfinite(p.grad).all():
                raise FloatingPointError("nonfinite gradient")
            if weight_decay:
                p.mul_(1.0 - lr * weight_decay)
            state.m[i].mul_(ADAM_BETA1).add_(p.grad)
            p.add_(torch.sign(state.m[i]), alpha=-lr)
        return
    raise ValueError(f"unknown optimizer={optimizer}")


def optimizer_step(model: nn.Module, state: OptimState, optimizer: str, lr: float, weight_decay: float) -> None:
    if optimizer in ("adam", "adamw", "adamw_vonly", "adam_momentum_only"):
        adam_family_step(model, state, optimizer, lr, weight_decay)
    else:
        simple_step(model, state, optimizer, lr, weight_decay)


def lr_specs(include_adam_lr_003: bool, smoke: bool) -> list[tuple[str, float]]:
    adam_lrs = [0.001, 0.003, 0.01]
    if include_adam_lr_003:
        adam_lrs.append(0.03)
    if smoke:
        return [
            ("adam", 0.001),
            ("adam", adam_lrs[-1]),
            ("adamw", 0.001),
            ("adamw_vonly", 0.001),
            ("sgd_momentum", 0.05),
            ("sign_momentum", 0.001),
            ("normalized_momentum", 0.05),
        ]
    specs: list[tuple[str, float]] = []
    for opt in ("adam", "adamw", "adamw_vonly"):
        specs.extend((opt, lr) for lr in adam_lrs)
    specs.extend(("adam_momentum_only", lr) for lr in (0.03, 0.1, 0.3))
    specs.extend(("sgd", lr) for lr in (0.03, 0.1, 0.3))
    specs.extend(("sgd_momentum", lr) for lr in (0.03, 0.1, 0.3))
    specs.extend(("normalized_momentum", lr) for lr in (0.03, 0.1, 0.3))
    specs.extend(("sign_momentum", lr) for lr in (0.0003, 0.001, 0.003, 0.01))
    return specs


def auc_point_mean(curve: list[tuple[int, float]], max_step: int) -> float:
    vals = [float(v) for s, v in curve if s <= max_step and math.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def finite_mean(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.mean(vals)) if vals else float("nan")


def finite_std(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.std(vals)) if vals else float("nan")


def run_calibration(
    seed: int,
    task: TaskTensors,
    calib_steps: int,
    batch_size: int,
    device: torch.device,
    torch_threads: int,
) -> tuple[dict[str, torch.Tensor], OptimState, list[tuple[int, float]], float, float]:
    set_deterministic(seed, torch_threads)
    model = TinyMLP().to(device)
    state = OptimState.zeros(params_requiring_grad(model))
    x_train, y_train = task.x_train.to(device), task.y_train.to(device)
    x_eval, y_eval = task.x_eval.to(device), task.y_eval.to(device)
    batches = make_batches(x_train.shape[0], calib_steps, batch_size, seed, 91_001)
    curve = [(0, evaluate(model, x_eval, y_eval)[0])]
    last_loss, last_acc = curve[0][1], float("nan")
    for step, idx in enumerate(batches, start=1):
        compute_loss_and_grads(model, x_train[idx.to(device)], y_train[idx.to(device)])
        adam_family_step(model, state, "adam", 0.001, 0.0)
        last_loss, last_acc = evaluate(model, x_eval, y_eval)
        curve.append((step, last_loss))
    return (
        {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        state.clone(),
        curve,
        last_loss,
        last_acc,
    )


def run_trajectory(
    seed: int,
    optimizer: str,
    lr: float,
    weight_decay: float,
    task: TaskTensors,
    base_state_dict: dict[str, torch.Tensor],
    calib_state: OptimState | None,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    set_deterministic(seed, args.torch_threads)
    model = TinyMLP().to(device)
    model.load_state_dict({k: v.to(device).clone() for k, v in base_state_dict.items()})
    state = OptimState.zeros(params_requiring_grad(model))
    if calib_state is not None:
        cloned = calib_state.clone()
        if optimizer in ("adam", "adamw", "adamw_vonly", "adam_momentum_only"):
            state.step = cloned.step
        if optimizer in ("adam", "adamw"):
            state.m = [x.to(device).clone() for x in cloned.m]
            state.v = [x.to(device).clone() for x in cloned.v]
        elif optimizer == "adamw_vonly":
            state.v = [x.to(device).clone() for x in cloned.v]
        elif optimizer in ("adam_momentum_only", "sgd_momentum", "normalized_momentum", "sign_momentum"):
            state.m = [x.to(device).clone() for x in cloned.m]

    x_train, y_train = task.x_train.to(device), task.y_train.to(device)
    x_eval, y_eval = task.x_eval.to(device), task.y_eval.to(device)
    batches = make_batches(x_train.shape[0], args.train_steps, args.batch_size, seed, 92_001)
    initial_loss, initial_acc = evaluate(model, x_eval, y_eval)
    curve = [(0, initial_loss)]
    step_rows: list[dict[str, object]] = []
    last_eval_loss, last_eval_acc = initial_loss, initial_acc
    nonfinite = False
    started = time.perf_counter()
    steps_completed = 0
    for step, idx in enumerate(batches, start=1):
        try:
            train_loss = compute_loss_and_grads(model, x_train[idx.to(device)], y_train[idx.to(device)])
            optimizer_step(model, state, optimizer, lr, weight_decay)
        except FloatingPointError:
            train_loss = float("nan")
            nonfinite = True
            break
        last_eval_loss, last_eval_acc = evaluate(model, x_eval, y_eval)
        curve.append((step, last_eval_loss))
        steps_completed = step
        step_rows.append(
            {
                "seed": seed,
                "warm_start": args.warm_start,
                "weight_decay": weight_decay,
                "optimizer": optimizer,
                "family": OPTIMIZER_FAMILY[optimizer],
                "lr": lr,
                "step": step,
                "train_loss": train_loss,
                "eval_loss": last_eval_loss,
                "eval_acc": last_eval_acc,
            }
        )
        if not math.isfinite(last_eval_loss):
            nonfinite = True
            break
    final_loss, final_acc = evaluate(model, x_eval, y_eval)
    elapsed = time.perf_counter() - started
    summary = {
        "seed": seed,
        "warm_start": args.warm_start,
        "weight_decay": weight_decay,
        "optimizer": optimizer,
        "family": OPTIMIZER_FAMILY[optimizer],
        "lr": lr,
        "initial_loss": initial_loss,
        "initial_acc": initial_acc,
        "early_loss_auc": auc_point_mean(curve, args.early_steps),
        "final_loss": final_loss,
        "final_acc": final_acc,
        "steps_completed": steps_completed,
        "state_bytes_fp32": state_bytes(model, optimizer),
        "wall_time_sec": elapsed,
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


def aggregate_config(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    keys = ("warm_start", "weight_decay", "optimizer", "family", "lr")
    grouped: dict[tuple[object, ...], list[dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault(tuple(row[k] for k in keys), []).append(row)
    out: list[dict[str, object]] = []
    for group_key, group_rows in sorted(grouped.items(), key=lambda item: tuple(map(str, item[0]))):
        rec = {k: v for k, v in zip(keys, group_key)}
        rec["n"] = len(group_rows)
        for metric in ("early_loss_auc", "final_loss", "final_acc", "state_bytes_fp32", "wall_time_sec"):
            rec[f"{metric}_mean"] = finite_mean(float(r[metric]) for r in group_rows)
            rec[f"{metric}_std"] = finite_std(float(r[metric]) for r in group_rows)
        rec["nonfinite_count"] = sum(bool(r["nonfinite"]) for r in group_rows)
        out.append(rec)
    return out


def best_by_seed(rows: list[dict[str, object]], metric: str, weight_decay: float) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    by_seed: dict[int, list[dict[str, object]]] = {}
    for row in rows:
        if float(row["weight_decay"]) == weight_decay:
            by_seed.setdefault(int(row["seed"]), []).append(row)
    for seed, seed_rows in sorted(by_seed.items()):
        candidates = [r for r in seed_rows if not bool(r["nonfinite"])]
        if not candidates:
            candidates = seed_rows
        best = min(candidates, key=lambda r: float(r[metric]))
        out.append(
            {
                "seed": seed,
                "metric": metric,
                "weight_decay": weight_decay,
                "winner_optimizer": best["optimizer"],
                "winner_family": best["family"],
                "winner_lr": best["lr"],
                "winner_metric": best[metric],
                "winner_early_loss_auc": best["early_loss_auc"],
                "winner_final_loss": best["final_loss"],
                "winner_final_acc": best["final_acc"],
                "winner_state_bytes_fp32": best["state_bytes_fp32"],
            }
        )
    return out


def full_adam_gate(rows: list[dict[str, object]], seeds: tuple[int, ...], weight_decay: float) -> dict[str, object]:
    early_winners = best_by_seed(rows, "early_loss_auc", weight_decay)
    final_winners = best_by_seed(rows, "final_loss", weight_decay)
    early_full = sum(str(r["winner_family"]) == "full_adam" for r in early_winners)
    final_full = sum(str(r["winner_family"]) == "full_adam" for r in final_winners)
    n = len(seeds)
    pass_gate = early_full >= math.ceil(0.8 * n) or final_full >= math.ceil(0.8 * n)
    return {
        "primary_weight_decay": weight_decay,
        "num_seeds": n,
        "early_full_adam_wins": early_full,
        "final_full_adam_wins": final_full,
        "early_full_adam_win_rate": early_full / n if n else float("nan"),
        "final_full_adam_win_rate": final_full / n if n else float("nan"),
        "pass_under_tuned_adam_artifact_gate": pass_gate,
        "gate_decision": (
            "C10 all-vonly/momentum result is an under-tuned-Adam artifact; stop."
            if pass_gate
            else "C10 simple-family result persists under fair LR; identify remaining factor."
        ),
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
    report_path: Path,
    run_id: str,
    args: argparse.Namespace,
    paths: dict[str, Path],
    summaries: list[dict[str, object]],
    config_rows: list[dict[str, object]],
    winner_rows: list[dict[str, object]],
    gate: dict[str, object],
    elapsed_sec: float,
    max_rss_mb: float,
) -> None:
    primary_wd = float(gate["primary_weight_decay"])
    top_early = sorted(
        [r for r in config_rows if float(r["weight_decay"]) == primary_wd and int(r["nonfinite_count"]) == 0],
        key=lambda r: float(r["early_loss_auc_mean"]),
    )[:12]
    top_final = sorted(
        [r for r in config_rows if float(r["weight_decay"]) == primary_wd and int(r["nonfinite_count"]) == 0],
        key=lambda r: float(r["final_loss_mean"]),
    )[:12]
    wd_rows = sorted(config_rows, key=lambda r: (float(r["weight_decay"]), float(r["early_loss_auc_mean"])))
    early_winners = [r for r in winner_rows if r["metric"] == "early_loss_auc" and float(r["weight_decay"]) == primary_wd]
    final_winners = [r for r in winner_rows if r["metric"] == "final_loss" and float(r["weight_decay"]) == primary_wd]
    nonfinite_count = sum(bool(r["nonfinite"]) for r in summaries)
    command = (
        f"uv run --with torch --with scikit-learn --with numpy python {Path(__file__).resolve()} "
        f"--run-id {run_id} {'--smoke ' if args.smoke else ''}--seeds {args.seeds} "
        f"--weight-decays {args.weight_decays} {'--include-adam-lr-0.03 ' if args.include_adam_lr_0_03 else ''}"
        f"--output-dir {args.output_dir} --report-path {report_path}"
    )
    lines = [
        "# C16 Fair-LR C10 Replay",
        "",
        "## Summary",
        f"Run ID: `{run_id}`. C10-like sklearn-digits replay over `{len(summaries)}` trajectories, seeds `{args.seeds}`, CPU, elapsed `{elapsed_sec:.2f}` sec, peak RSS `{max_rss_mb:.1f}` MB.",
        f"Gate: {gate['gate_decision']}",
        "",
        "## Changed Paths",
        "",
        f"- `{Path(__file__).resolve()}`",
        f"- `{report_path}`",
        f"- `{paths['artifact_dir']}`",
        "",
        "## Commands Run",
        "",
        "```bash",
        f"uv run --with torch --with scikit-learn --with numpy python -m py_compile {Path(__file__).resolve()}",
        command,
        "```",
        "",
        "## Method",
        "",
        "- Dataset/model: `sklearn.datasets.load_digits`, fp32 pixels divided by 16, `TinyMLP(64,128,64,10)`.",
        f"- Split/horizon: stratified `{args.train_size}/{args.eval_size}`, batch `{args.batch_size}`, `{args.calib_steps}` Adam calibration steps at lr `0.001`, then `{args.train_steps}` post-start steps and early window `{args.early_steps}`.",
        "- Optimizers: full `adam`/`adamw`, `adamw_vonly`, `adam_momentum_only`, `sgd`, `sgd_momentum`, `normalized_momentum`, and `sign_momentum`.",
        "- LR grids: Adam-family `0.001,0.003,0.01` plus `0.03` when enabled; momentum/normalized `0.03,0.1,0.3`; sign `0.0003,0.001,0.003,0.01`.",
        "- Metrics: point-mean early eval-loss AUC through the early window, final eval loss/accuracy, persistent fp32 optimizer-state bytes, nonfinite count, and trajectory wall time.",
        "",
        "## Gate Assessment",
        "",
        markdown_table(
            [gate],
            [
                ("wd", "primary_weight_decay"),
                ("seeds", "num_seeds"),
                ("early_full_wins", "early_full_adam_wins"),
                ("final_full_wins", "final_full_adam_wins"),
                ("early_rate", "early_full_adam_win_rate"),
                ("final_rate", "final_full_adam_win_rate"),
                ("pass", "pass_under_tuned_adam_artifact_gate"),
            ],
        ),
        "",
        "## Primary WD=0 Top Configs By Early AUC",
        "",
        markdown_table(
            top_early,
            [
                ("optimizer", "optimizer"),
                ("family", "family"),
                ("lr", "lr"),
                ("early_auc", "early_loss_auc_mean"),
                ("final_loss", "final_loss_mean"),
                ("final_acc", "final_acc_mean"),
                ("state_bytes", "state_bytes_fp32_mean"),
                ("nonfinite", "nonfinite_count"),
            ],
        ),
        "",
        "## Primary WD=0 Top Configs By Final Loss",
        "",
        markdown_table(
            top_final,
            [
                ("optimizer", "optimizer"),
                ("family", "family"),
                ("lr", "lr"),
                ("early_auc", "early_loss_auc_mean"),
                ("final_loss", "final_loss_mean"),
                ("final_acc", "final_acc_mean"),
                ("state_bytes", "state_bytes_fp32_mean"),
                ("nonfinite", "nonfinite_count"),
            ],
        ),
        "",
        "## Per-Seed Winners At WD=0",
        "",
        "Early AUC winners:",
        "",
        markdown_table(
            early_winners,
            [
                ("seed", "seed"),
                ("optimizer", "winner_optimizer"),
                ("family", "winner_family"),
                ("lr", "winner_lr"),
                ("early_auc", "winner_early_loss_auc"),
                ("final_loss", "winner_final_loss"),
                ("final_acc", "winner_final_acc"),
                ("state_bytes", "winner_state_bytes_fp32"),
            ],
        ),
        "",
        "Final loss winners:",
        "",
        markdown_table(
            final_winners,
            [
                ("seed", "seed"),
                ("optimizer", "winner_optimizer"),
                ("family", "winner_family"),
                ("lr", "winner_lr"),
                ("early_auc", "winner_early_loss_auc"),
                ("final_loss", "winner_final_loss"),
                ("final_acc", "winner_final_acc"),
                ("state_bytes", "winner_state_bytes_fp32"),
            ],
        ),
        "",
        "## WD Sweep Check",
        "",
        markdown_table(
            wd_rows,
            [
                ("wd", "weight_decay"),
                ("optimizer", "optimizer"),
                ("family", "family"),
                ("lr", "lr"),
                ("early_auc", "early_loss_auc_mean"),
                ("final_loss", "final_loss_mean"),
                ("final_acc", "final_acc_mean"),
                ("state_bytes", "state_bytes_fp32_mean"),
                ("nonfinite", "nonfinite_count"),
            ],
            limit=24,
        ),
        "",
        "## Runtime And Artifacts",
        "",
        f"- Nonfinite trajectories: `{nonfinite_count}` / `{len(summaries)}`.",
        f"- Results JSON: `{paths['results_json']}`",
        f"- Seed summary CSV: `{paths['summary_csv']}`",
        f"- Config means CSV: `{paths['config_csv']}`",
        f"- Per-seed winners CSV: `{paths['winners_csv']}`",
        f"- Step CSV: `{paths['steps_csv']}`",
        f"- JSONL log: `{paths['jsonl_log']}`",
        "",
        "## Analysis",
        "",
    ]
    if bool(gate["pass_under_tuned_adam_artifact_gate"]):
        lines.append("Full Adam/AdamW wins at least one primary metric on >=80% of WD=0 seeds under the fair Adam-family LR grid, so the C10 all-vonly/momentum interpretation should be closed as an under-tuned-Adam artifact for this setup.")
    else:
        lines.append("Full Adam/AdamW did not win either primary metric on >=80% of WD=0 seeds under this fair grid. The remaining factor is therefore not only Adam-family LR; the narrow follow-up is to replay the same grid with the warm-start disabled to isolate whether inherited calibration state favors simple momentum/v-only updates.")
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "- This is a CPU sklearn-digits replay, not a larger dataset or architecture.",
            "- The 0.03 Adam-family LR is included only as a stability-checked extra grid point, not as a separately tuned schedule.",
            "- Weight decay 0.01 is a cheap sensitivity check; the primary gate is WD=0.",
            "- Single run uses deterministic CPU paths and matched minibatches, but it is still a small benchmark-style probe.",
            "",
        ]
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=f"C16_fair_lr_c10_replay_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}")
    parser.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--weight-decays", default="0,0.01")
    parser.add_argument("--train-size", type=int, default=1200)
    parser.add_argument("--eval-size", type=int, default=400)
    parser.add_argument("--calib-steps", type=int, default=16)
    parser.add_argument("--train-steps", type=int, default=80)
    parser.add_argument("--early-steps", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=Path("/workspace/research/cycle-fair-lr-c10-replay/artifacts"))
    parser.add_argument("--report-path", type=Path, default=Path("/workspace/reports/C16_fair_lr_c10_replay.md"))
    parser.add_argument("--warm-start", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-adam-lr-0.03", dest="include_adam_lr_0_03", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--max-trajectories", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seeds = parse_csv_ints(args.seeds)
    weight_decays = parse_csv_floats(args.weight_decays)
    device = torch.device(args.device)
    artifact_dir = args.output_dir / args.run_id
    artifact_dir.mkdir(parents=True, exist_ok=False)
    paths = {
        "artifact_dir": artifact_dir,
        "results_json": artifact_dir / f"{args.run_id}_results.json",
        "summary_csv": artifact_dir / f"{args.run_id}_seed_summary.csv",
        "steps_csv": artifact_dir / f"{args.run_id}_steps.csv",
        "config_csv": artifact_dir / f"{args.run_id}_config_means.csv",
        "winners_csv": artifact_dir / f"{args.run_id}_winners.csv",
        "jsonl_log": artifact_dir / f"{args.run_id}.jsonl",
    }
    logger = JsonlLogger(paths["jsonl_log"], args.run_id)
    summaries: list[dict[str, object]] = []
    step_rows: list[dict[str, object]] = []
    specs = lr_specs(args.include_adam_lr_0_03, args.smoke)
    started = time.perf_counter()
    logger.write(
        "run_start",
        "setup",
        0,
        "starting",
        config={
            "seeds": seeds,
            "weight_decays": weight_decays,
            "optimizer_lr_specs": specs,
            "warm_start": args.warm_start,
            "calib_steps": args.calib_steps,
            "train_steps": args.train_steps,
            "early_steps": args.early_steps,
            "device": args.device,
            "torch_threads": args.torch_threads,
        },
    )
    completed = 0
    stop = False
    for seed in seeds:
        task = load_digits_tensors(seed, args.train_size, args.eval_size)
        set_deterministic(seed, args.torch_threads)
        cold_model = TinyMLP()
        cold_state = {k: v.detach().cpu().clone() for k, v in cold_model.state_dict().items()}
        if args.warm_start:
            base_state, calib_state, calib_curve, calib_loss, calib_acc = run_calibration(
                seed, task, args.calib_steps, args.batch_size, device, args.torch_threads
            )
        else:
            base_state = cold_state
            calib_state = None
            calib_curve = []
            calib_loss = float("nan")
            calib_acc = float("nan")
        for weight_decay in weight_decays:
            for optimizer, lr in specs:
                summary, rows = run_trajectory(seed, optimizer, lr, weight_decay, task, base_state, calib_state, args, device)
                summary["calibration_auc_mean"] = auc_point_mean(calib_curve, args.calib_steps) if calib_curve else float("nan")
                summary["calibration_final_loss"] = calib_loss
                summary["calibration_final_acc"] = calib_acc
                summaries.append(summary)
                step_rows.extend(rows)
                completed += 1
                if completed % 50 == 0:
                    logger.write(
                        "heartbeat",
                        "train",
                        int(summary["steps_completed"]),
                        "running",
                        metrics={
                            "trajectories_completed": completed,
                            "elapsed_sec": time.perf_counter() - started,
                            "last_seed": seed,
                            "last_optimizer": optimizer,
                            "last_lr": lr,
                            "last_weight_decay": weight_decay,
                            "last_final_loss": summary["final_loss"],
                            "nonfinite_count": sum(bool(r["nonfinite"]) for r in summaries),
                        },
                    )
                if args.max_trajectories and completed >= args.max_trajectories:
                    stop = True
                    break
            if stop:
                break
        if stop:
            break

    elapsed_sec = time.perf_counter() - started
    max_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    config_rows = aggregate_config(summaries)
    winner_rows = (
        best_by_seed(summaries, "early_loss_auc", 0.0)
        + best_by_seed(summaries, "final_loss", 0.0)
        + best_by_seed(summaries, "early_loss_auc", 0.01)
        + best_by_seed(summaries, "final_loss", 0.01)
    )
    gate = full_adam_gate(summaries, seeds[: len({int(r["seed"]) for r in summaries})], 0.0)
    payload = {
        "run_id": args.run_id,
        "config": {
            "seeds": list(seeds),
            "weight_decays": list(weight_decays),
            "warm_start": args.warm_start,
            "include_adam_lr_0_03": args.include_adam_lr_0_03,
            "calib_steps": args.calib_steps,
            "train_steps": args.train_steps,
            "early_steps": args.early_steps,
            "batch_size": args.batch_size,
            "train_size": args.train_size,
            "eval_size": args.eval_size,
        },
        "elapsed_sec": elapsed_sec,
        "max_rss_mb": max_rss_mb,
        "gate": gate,
        "summaries": summaries,
        "config_means": config_rows,
        "winners": winner_rows,
        "artifact_paths": {k: str(v) for k, v in paths.items()},
    }
    paths["results_json"].write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    write_csv(paths["summary_csv"], summaries)
    write_csv(paths["steps_csv"], step_rows)
    write_csv(paths["config_csv"], config_rows)
    write_csv(paths["winners_csv"], winner_rows)
    write_report(args.report_path, args.run_id, args, paths, summaries, config_rows, winner_rows, gate, elapsed_sec, max_rss_mb)
    logger.write(
        "run_end",
        "done",
        0,
        "completed",
        metrics={
            "elapsed_sec": elapsed_sec,
            "max_rss_mb": max_rss_mb,
            "trajectories_completed": len(summaries),
            "nonfinite_count": sum(bool(r["nonfinite"]) for r in summaries),
        },
        artifacts={k: str(v) for k, v in paths.items()},
    )


if __name__ == "__main__":
    main()
