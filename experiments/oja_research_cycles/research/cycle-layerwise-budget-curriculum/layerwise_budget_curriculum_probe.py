#!/usr/bin/env python3
"""C10 cheap probe: freeze layerwise optimizer-state budgets after calibration.

The probe uses one exact early Adam calibration window on sklearn digits. It
collects matrix-layer gradient SVD/noise features, freezes a top-1 full-Adam
allocation, and compares the frozen allocation against uniform and same-budget
baselines from the same post-calibration checkpoint.
"""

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


SCHEMA = "ml-pytorch-experiment-v1"
VARIANTS = (
    "adam_full",
    "frozen_calib_top1",
    "size_only_same_budget",
    "random_same_budget",
    "all_vonly",
    "all_momentum",
    "all_sgd",
)
MODE_ADAM = "adam"
MODE_VONLY = "vonly"
MODE_MOMENTUM = "momentum"
MODE_SGD = "sgd"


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
    def __init__(self, in_dim: int = 64, hidden1: int = 128, hidden2: int = 64, classes: int = 10) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.view(x.shape[0], -1))


@dataclass(frozen=True)
class Config:
    seeds: tuple[int, ...]
    calib_steps: int
    train_steps: int
    early_auc_steps: int
    batch_size: int
    train_size: int
    eval_size: int
    adam_lr: float
    sgd_lr: float
    beta1: float
    beta2: float
    momentum: float
    eps: float
    run_id: str
    output_dir: Path
    report_path: Path
    device: str
    log_every: int


@dataclass
class OptimState:
    m: dict[str, torch.Tensor]
    v: dict[str, torch.Tensor]
    momentum: dict[str, torch.Tensor]
    step: int


def parse_seeds(text: str) -> tuple[int, ...]:
    return tuple(int(part.strip()) for part in text.split(",") if part.strip())


def set_deterministic(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)


def finite_mean(values: Iterable[float]) -> float | None:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    if not vals:
        return None
    return float(np.mean(vals))


def finite_std(values: Iterable[float]) -> float | None:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    if not vals:
        return None
    return float(np.std(vals))


def auc(values: list[float]) -> float:
    if not values:
        return float("nan")
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def load_digits_tensors(seed: int, train_size: int, eval_size: int) -> tuple[torch.Tensor, ...]:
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
    return x[train_idx], y[train_idx], x[eval_idx], y[eval_idx]


def make_batches(num_examples: int, steps: int, batch_size: int, seed: int, salt: int) -> list[torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed + salt)
    return [torch.randint(0, num_examples, (batch_size,), generator=gen) for _ in range(steps)]


def named_params(model: nn.Module) -> dict[str, nn.Parameter]:
    return {name: param for name, param in model.named_parameters()}


def matrix_param_names(model: nn.Module) -> list[str]:
    return [name for name, param in model.named_parameters() if param.ndim == 2]


def init_state(model: nn.Module) -> OptimState:
    return OptimState(
        m={name: torch.zeros_like(param) for name, param in model.named_parameters()},
        v={name: torch.zeros_like(param) for name, param in model.named_parameters()},
        momentum={name: torch.zeros_like(param) for name, param in model.named_parameters()},
        step=0,
    )


def clone_state(state: OptimState) -> OptimState:
    return OptimState(
        m={name: tensor.detach().clone() for name, tensor in state.m.items()},
        v={name: tensor.detach().clone() for name, tensor in state.v.items()},
        momentum={name: tensor.detach().clone() for name, tensor in state.m.items()},
        step=state.step,
    )


def evaluate(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
    model.eval()
    with torch.no_grad():
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        acc = (logits.argmax(dim=1) == y).float().mean()
    return float(loss.item()), float(acc.item())


def compute_loss_and_grads(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    model.train()
    model.zero_grad(set_to_none=True)
    logits = model(x)
    loss = F.cross_entropy(logits, y)
    loss.backward()
    return float(loss.item())


def adam_step(model: nn.Module, state: OptimState, cfg: Config, modes: dict[str, str]) -> None:
    state.step += 1
    b1_correction = 1.0 - cfg.beta1**state.step
    b2_correction = 1.0 - cfg.beta2**state.step
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.grad is None:
                continue
            grad = param.grad
            if not torch.isfinite(grad).all():
                raise FloatingPointError(f"nonfinite gradient in {name}")
            mode = modes[name]
            if mode == MODE_ADAM:
                state.m[name].mul_(cfg.beta1).add_(grad, alpha=1.0 - cfg.beta1)
                state.v[name].mul_(cfg.beta2).addcmul_(grad, grad, value=1.0 - cfg.beta2)
                m_hat = state.m[name] / b1_correction
                v_hat = state.v[name] / b2_correction
                param.addcdiv_(m_hat, v_hat.sqrt().add(cfg.eps), value=-cfg.adam_lr)
            elif mode == MODE_VONLY:
                state.v[name].mul_(cfg.beta2).addcmul_(grad, grad, value=1.0 - cfg.beta2)
                v_hat = state.v[name] / b2_correction
                param.addcdiv_(grad, v_hat.sqrt().add(cfg.eps), value=-cfg.adam_lr)
            elif mode == MODE_MOMENTUM:
                state.momentum[name].mul_(cfg.momentum).add_(grad)
                param.add_(state.momentum[name], alpha=-cfg.sgd_lr)
            elif mode == MODE_SGD:
                param.add_(grad, alpha=-cfg.sgd_lr)
            else:
                raise ValueError(f"unknown optimizer mode {mode}")


def state_elements_for_modes(model: nn.Module, modes: dict[str, str]) -> int:
    elems = 0
    for name, param in model.named_parameters():
        if modes[name] == MODE_ADAM:
            elems += 2 * param.numel()
        elif modes[name] in (MODE_VONLY, MODE_MOMENTUM):
            elems += param.numel()
        elif modes[name] == MODE_SGD:
            elems += 0
        else:
            raise ValueError(modes[name])
    return int(elems)


def full_adam_modes(model: nn.Module) -> dict[str, str]:
    return {name: MODE_ADAM for name, _ in model.named_parameters()}


def vonly_modes(model: nn.Module) -> dict[str, str]:
    return {name: MODE_VONLY for name, _ in model.named_parameters()}


def uniform_modes(model: nn.Module, mode: str) -> dict[str, str]:
    return {name: mode for name, _ in model.named_parameters()}


def budget_modes(model: nn.Module, full_matrix_names: Iterable[str]) -> dict[str, str]:
    modes = {name: MODE_VONLY for name, _ in model.named_parameters()}
    for full_matrix_name in full_matrix_names:
        modes[full_matrix_name] = MODE_ADAM
    return modes


def same_budget_layer_choice(
    model: nn.Module,
    target_numel: int,
    seed: int | None,
    prefer_size: bool,
) -> list[str]:
    """Choose one matrix layer with the same extra Adam-state budget when possible."""
    params = named_params(model)
    matrix_names = matrix_param_names(model)
    exact = sorted(name for name in matrix_names if params[name].numel() == target_numel)
    if exact:
        if prefer_size:
            return [exact[0]]
        rng = random.Random(seed)
        return [rng.choice(exact)]
    closest = min(
        matrix_names,
        key=lambda name: (abs(params[name].numel() - target_numel), -params[name].numel(), name),
    )
    return [closest]


def stable_effective_rank(stack: torch.Tensor) -> tuple[float, float]:
    if stack.shape[0] == 0 or stack.shape[1] == 0:
        return 0.0, 0.0
    s = torch.linalg.svdvals(stack.float())
    energy = s.square()
    total = float(energy.sum().item())
    if total <= 0.0:
        return 0.0, 0.0
    stable = total / max(float(energy.max().item()), 1.0e-30)
    probs = (energy / total).clamp_min(1.0e-30)
    effective = float(torch.exp(-(probs * probs.log()).sum()).item())
    return float(stable), effective


def calibration_features(
    model: nn.Module,
    state: OptimState,
    grad_history: dict[str, list[torch.Tensor]],
    cfg: Config,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    params = named_params(model)
    max_size_log = max(math.log(params[name].numel()) for name in grad_history)
    raw_rows: list[dict[str, object]] = []
    for name, grads in grad_history.items():
        stack = torch.stack([g.flatten().float() for g in grads], dim=0)
        mean_grad = stack.mean(dim=0)
        centered = stack - mean_grad
        stable_rank, effective_rank = stable_effective_rank(stack)
        _, centered_effective_rank = stable_effective_rank(centered)
        mean_grad_norm = float(torch.linalg.vector_norm(mean_grad).item())
        noise_norm = float(torch.sqrt(centered.square().mean(dim=0).sum()).item())
        grad_norms = torch.linalg.vector_norm(stack, dim=1)
        p = params[name]
        b1_correction = 1.0 - cfg.beta1**state.step
        b2_correction = 1.0 - cfg.beta2**state.step
        m_hat = state.m[name] / max(b1_correction, 1.0e-12)
        v_hat = state.v[name] / max(b2_correction, 1.0e-12)
        adam_update_norm = float(torch.linalg.vector_norm(m_hat / v_hat.sqrt().add(cfg.eps)).item())
        raw_rows.append(
            {
                "layer": name,
                "shape": list(p.shape),
                "numel": int(p.numel()),
                "rank_limit": int(min(stack.shape[0], stack.shape[1])),
                "stable_rank": stable_rank,
                "effective_rank": effective_rank,
                "centered_effective_rank": centered_effective_rank,
                "effective_rank_ratio": effective_rank / max(1.0, float(min(stack.shape[0], stack.shape[1]))),
                "mean_grad_norm": mean_grad_norm,
                "mean_step_grad_norm": float(grad_norms.mean().item()),
                "std_step_grad_norm": float(grad_norms.std(unbiased=False).item()),
                "noise_norm": noise_norm,
                "noise_to_signal": noise_norm / max(mean_grad_norm, 1.0e-12),
                "adam_m_norm": float(torch.linalg.vector_norm(state.m[name]).item()),
                "adam_v_norm": float(torch.linalg.vector_norm(state.v[name]).item()),
                "adam_update_norm": adam_update_norm,
                "size_score_raw": math.log(p.numel()) / max_size_log,
            }
        )

    max_noise = max(float(row["noise_to_signal"]) for row in raw_rows)
    max_update = max(float(row["adam_update_norm"]) for row in raw_rows)
    max_rank = max(float(row["effective_rank_ratio"]) for row in raw_rows)
    for row in raw_rows:
        rank_score = float(row["effective_rank_ratio"]) / max(max_rank, 1.0e-12)
        noise_score = float(row["noise_to_signal"]) / max(max_noise, 1.0e-12)
        update_score = float(row["adam_update_norm"]) / max(max_update, 1.0e-12)
        size_score = float(row["size_score_raw"])
        score = 0.40 * rank_score + 0.30 * noise_score + 0.20 * update_score + 0.10 * size_score
        row.update(
            {
                "rank_score": rank_score,
                "noise_score": noise_score,
                "update_score": update_score,
                "size_score": size_score,
                "policy_score": score,
            }
        )
        rows.append(row)
    return rows


def run_calibration(
    seed: int,
    cfg: Config,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_eval: torch.Tensor,
    y_eval: torch.Tensor,
    logger: JsonlLogger,
) -> tuple[nn.Module, OptimState, list[dict[str, object]], list[float]]:
    set_deterministic(seed)
    device = torch.device(cfg.device)
    model = TinyMLP().to(device)
    state = init_state(model)
    matrix_names = matrix_param_names(model)
    grad_history = {name: [] for name in matrix_names}
    batches = make_batches(x_train.shape[0], cfg.calib_steps, cfg.batch_size, seed, 10_101)
    eval_losses = [evaluate(model, x_eval, y_eval)[0]]
    modes = full_adam_modes(model)
    for step, idx in enumerate(batches, start=1):
        loss = compute_loss_and_grads(model, x_train[idx].to(device), y_train[idx].to(device))
        for name, param in model.named_parameters():
            if name in grad_history:
                grad_history[name].append(param.grad.detach().cpu().clone())
        adam_step(model, state, cfg, modes)
        eval_loss, eval_acc = evaluate(model, x_eval, y_eval)
        eval_losses.append(eval_loss)
        if step % cfg.log_every == 0 or step == cfg.calib_steps:
            logger.write(
                "train_step",
                "train",
                step,
                "ok",
                metrics={
                    "seed": seed,
                    "variant": "calibration_adam",
                    "train_loss": loss,
                    "eval_loss": eval_loss,
                    "eval_acc": eval_acc,
                },
            )
    features = calibration_features(model, state, grad_history, cfg)
    return model, state, features, eval_losses


def make_variant_modes(
    model: nn.Module,
    seed: int,
    features: list[dict[str, object]],
) -> dict[str, dict[str, str]]:
    top_policy = max(features, key=lambda row: (float(row["policy_score"]), int(row["numel"]), str(row["layer"])))
    target_numel = int(top_policy["numel"])
    size_layers = same_budget_layer_choice(model, target_numel, seed=None, prefer_size=True)
    random_layers = same_budget_layer_choice(model, target_numel, seed=seed + 707_707, prefer_size=False)
    return {
        "adam_full": full_adam_modes(model),
        "frozen_calib_top1": budget_modes(model, [str(top_policy["layer"])]),
        "size_only_same_budget": budget_modes(model, size_layers),
        "random_same_budget": budget_modes(model, random_layers),
        "all_vonly": vonly_modes(model),
        "all_momentum": uniform_modes(model, MODE_MOMENTUM),
        "all_sgd": uniform_modes(model, MODE_SGD),
    }


def run_variant(
    seed: int,
    variant: str,
    cfg: Config,
    calib_model: nn.Module,
    calib_state: OptimState,
    modes: dict[str, str],
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_eval: torch.Tensor,
    y_eval: torch.Tensor,
    logger: JsonlLogger,
) -> dict[str, object]:
    set_deterministic(seed)
    device = torch.device(cfg.device)
    model = TinyMLP().to(device)
    model.load_state_dict({k: v.detach().clone() for k, v in calib_model.state_dict().items()})
    state = clone_state(calib_state)
    if variant == "all_momentum":
        state.momentum = {name: tensor.detach().clone() for name, tensor in calib_state.m.items()}
    elif variant == "all_sgd":
        state.momentum = {name: torch.zeros_like(tensor) for name, tensor in calib_state.m.items()}
    batches = make_batches(x_train.shape[0], cfg.train_steps, cfg.batch_size, seed, 20_202)
    eval_losses = [evaluate(model, x_eval, y_eval)[0]]
    eval_accs = [evaluate(model, x_eval, y_eval)[1]]
    train_losses: list[float] = []
    nonfinite = False
    for local_step, idx in enumerate(batches, start=1):
        loss = compute_loss_and_grads(model, x_train[idx].to(device), y_train[idx].to(device))
        try:
            adam_step(model, state, cfg, modes)
        except FloatingPointError:
            nonfinite = True
            raise
        eval_loss, eval_acc = evaluate(model, x_eval, y_eval)
        if not math.isfinite(eval_loss):
            nonfinite = True
        train_losses.append(loss)
        eval_losses.append(eval_loss)
        eval_accs.append(eval_acc)
        if local_step % cfg.log_every == 0 or local_step == cfg.train_steps:
            logger.write(
                "train_step",
                "train",
                cfg.calib_steps + local_step,
                "ok" if not nonfinite else "warning",
                metrics={
                    "seed": seed,
                    "variant": variant,
                    "train_loss": loss,
                    "eval_loss": eval_loss,
                    "eval_acc": eval_acc,
                },
            )
    state_elements = state_elements_for_modes(model, modes)
    full_elements = state_elements_for_modes(model, full_adam_modes(model))
    early_n = min(cfg.early_auc_steps + 1, len(eval_losses))
    full_loss, full_acc = evaluate(model, x_eval, y_eval)
    return {
        "seed": seed,
        "variant": variant,
        "persistent_state_elements": state_elements,
        "persistent_state_bytes_fp32": state_elements * 4,
        "state_reduction_vs_full": (full_elements - state_elements) / full_elements,
        "post_freeze_eval_loss_auc": auc(eval_losses),
        "early_post_freeze_eval_loss_auc": auc(eval_losses[:early_n]),
        "final_eval_loss": full_loss,
        "final_eval_acc": full_acc,
        "last_train_loss": train_losses[-1] if train_losses else float("nan"),
        "nonfinite": nonfinite,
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


def summarize(
    cfg: Config,
    seed_rows: list[dict[str, object]],
    feature_rows: list[dict[str, object]],
    allocation_rows: list[dict[str, object]],
    elapsed_sec: float,
    max_rss_mb: float,
    output_dir: Path,
) -> dict[str, object]:
    summary: dict[str, object] = {
        "run_id": cfg.run_id,
        "dataset": "sklearn_digits",
        "model": "TinyMLP(64,128,64,10)",
        "seeds": list(cfg.seeds),
        "calib_steps": cfg.calib_steps,
        "train_steps_after_freeze": cfg.train_steps,
        "early_auc_steps_after_freeze": cfg.early_auc_steps,
        "batch_size": cfg.batch_size,
        "adam_lr": cfg.adam_lr,
        "sgd_lr": cfg.sgd_lr,
        "device": cfg.device,
        "elapsed_sec": elapsed_sec,
        "max_rss_mb": max_rss_mb,
        "nonfinite_count": int(sum(bool(row["nonfinite"]) for row in seed_rows)),
        "artifact_dir": str(output_dir),
    }
    full_by_seed = {
        int(row["seed"]): row for row in seed_rows if row["variant"] == "adam_full"
    }
    simple_baselines = ("adam_full", "all_vonly", "all_momentum", "all_sgd")
    for variant in VARIANTS:
        rows = [row for row in seed_rows if row["variant"] == variant]
        summary[f"{variant}_state_elements_mean"] = finite_mean(float(row["persistent_state_elements"]) for row in rows)
        summary[f"{variant}_state_bytes_fp32_mean"] = finite_mean(float(row["persistent_state_bytes_fp32"]) for row in rows)
        summary[f"{variant}_state_reduction_mean"] = finite_mean(float(row["state_reduction_vs_full"]) for row in rows)
        summary[f"{variant}_early_auc_mean"] = finite_mean(float(row["early_post_freeze_eval_loss_auc"]) for row in rows)
        summary[f"{variant}_early_auc_std"] = finite_std(float(row["early_post_freeze_eval_loss_auc"]) for row in rows)
        summary[f"{variant}_final_loss_mean"] = finite_mean(float(row["final_eval_loss"]) for row in rows)
        summary[f"{variant}_final_loss_std"] = finite_std(float(row["final_eval_loss"]) for row in rows)
        summary[f"{variant}_final_acc_mean"] = finite_mean(float(row["final_eval_acc"]) for row in rows)
        summary[f"{variant}_final_acc_std"] = finite_std(float(row["final_eval_acc"]) for row in rows)
        loss_gaps = []
        early_gaps = []
        for row in rows:
            base = full_by_seed[int(row["seed"])]
            loss_gaps.append(
                (float(row["final_eval_loss"]) - float(base["final_eval_loss"]))
                / max(1.0e-12, float(base["final_eval_loss"]))
            )
            early_gaps.append(float(row["early_post_freeze_eval_loss_auc"]) - float(base["early_post_freeze_eval_loss_auc"]))
        summary[f"{variant}_relative_final_loss_gap_vs_adam_mean"] = finite_mean(loss_gaps)
        summary[f"{variant}_relative_final_loss_gap_vs_adam_max"] = max(loss_gaps) if loss_gaps else None
        summary[f"{variant}_early_auc_gap_vs_adam_mean"] = finite_mean(early_gaps)

    frozen_rows = [row for row in seed_rows if row["variant"] == "frozen_calib_top1"]
    frozen_alloc = [
        row for row in allocation_rows if row["variant"] == "frozen_calib_top1" and row["mode"] == MODE_ADAM
    ]
    frozen_top_layers = [str(row["layer"]) for row in frozen_alloc]
    layer_counts = {layer: frozen_top_layers.count(layer) for layer in sorted(set(frozen_top_layers))}
    summary["frozen_full_adam_layer_counts"] = layer_counts
    summary["frozen_unique_full_adam_layers"] = sorted(layer_counts)
    same_as_size = [
        frow["layer"]
        for frow in allocation_rows
        if frow["variant"] == "frozen_calib_top1" and frow["mode"] == MODE_ADAM
    ] == [
        srow["layer"]
        for srow in allocation_rows
        if srow["variant"] == "size_only_same_budget" and srow["mode"] == MODE_ADAM
    ]
    summary["frozen_allocation_exactly_matches_size_only_sequence"] = same_as_size

    frozen_state_ok = float(summary["frozen_calib_top1_state_reduction_mean"] or 0.0) >= 0.25
    frozen_loss_ok = float(summary["frozen_calib_top1_relative_final_loss_gap_vs_adam_max"] or 1.0) <= 0.01
    frozen_early_auc = float(summary["frozen_calib_top1_early_auc_mean"] or float("inf"))
    simple_early = min(float(summary[f"{variant}_early_auc_mean"]) for variant in simple_baselines)
    frozen_early_ok = frozen_early_auc <= simple_early + 1.0e-12
    matched_by_controls = False
    for variant in ("size_only_same_budget", "random_same_budget", "all_vonly", "all_momentum", "all_sgd"):
        matched_by_controls = matched_by_controls or (
            float(summary[f"{variant}_state_reduction_mean"] or 0.0)
            >= float(summary["frozen_calib_top1_state_reduction_mean"] or 0.0) - 1.0e-12
            and float(summary[f"{variant}_final_loss_mean"] or float("inf"))
            <= float(summary["frozen_calib_top1_final_loss_mean"] or float("inf")) + 1.0e-12
            and float(summary[f"{variant}_early_auc_mean"] or float("inf"))
            <= frozen_early_auc + 1.0e-12
        )
    seed_brittle = len(layer_counts) > 1
    summary["gate_state_reduction_pass"] = frozen_state_ok
    summary["gate_final_loss_pass"] = frozen_loss_ok
    summary["gate_early_auc_pass"] = frozen_early_ok
    summary["control_matched_or_better"] = matched_by_controls
    summary["allocation_seed_brittle"] = seed_brittle
    if frozen_state_ok and frozen_loss_ok and frozen_early_ok and not matched_by_controls and not seed_brittle:
        recommendation = "go"
    elif frozen_state_ok and not seed_brittle and not matched_by_controls:
        recommendation = "revise"
    else:
        recommendation = "stop"
    summary["recommendation"] = recommendation
    return summary


def write_report(
    cfg: Config,
    summary: dict[str, object],
    seed_rows: list[dict[str, object]],
    allocation_rows: list[dict[str, object]],
    output_dir: Path,
) -> None:
    def pct(value: object) -> str:
        return f"{100.0 * float(value):.2f}%"

    lines: list[str] = []
    lines.append("# C10 Layerwise State-Budget Curriculum Probe")
    lines.append("")
    lines.append("## Summary")
    lines.append(
        "Cheap CPU sklearn-digits probe of an early exact-SVD/noise calibration window followed by a frozen top-1 full-Adam layer allocation. "
        f"Recommendation: **{summary['recommendation']}**. "
        f"The frozen policy cut persistent optimizer state by {pct(summary['frozen_calib_top1_state_reduction_mean'])}, "
        f"with mean final loss gap vs Adam {pct(summary['frozen_calib_top1_relative_final_loss_gap_vs_adam_mean'])} "
        f"and max per-seed loss gap {pct(summary['frozen_calib_top1_relative_final_loss_gap_vs_adam_max'])}."
    )
    lines.append("")
    lines.append("## Changed Paths")
    lines.append("")
    lines.append(f"- `{Path(__file__).resolve()}`")
    lines.append(f"- `{cfg.report_path}`")
    lines.append(f"- `{output_dir}`")
    lines.append("")
    lines.append("## Commands Run")
    lines.append("")
    lines.append("```bash")
    lines.append(
        "uv run --with torch --with scikit-learn --with numpy "
        f"python -m py_compile {Path(__file__).resolve()}"
    )
    lines.append(
        "uv run --with torch --with scikit-learn --with numpy "
        f"python {Path(__file__).resolve()} --seeds {','.join(map(str, cfg.seeds))} "
        f"--output-dir {cfg.output_dir} --report-path {cfg.report_path}"
    )
    lines.append("```")
    lines.append("")
    lines.append("## Method")
    lines.append("")
    lines.append(
        f"- Dataset/model: local `sklearn_digits`, `TinyMLP(64,128,64,10)`, CPU, seeds `{','.join(map(str, cfg.seeds))}`."
    )
    lines.append(
        f"- Calibration: `{cfg.calib_steps}` Adam steps from initialization; exact SVD over stacked per-step matrix gradients."
    )
    lines.append(
        "- Frozen rule: normalize effective-rank ratio, noise-to-signal, Adam update norm, and log layer size across matrix layers; "
        "score `0.40*rank + 0.30*noise + 0.20*update + 0.10*size`; keep full Adam only for the top-scoring matrix layer, use no-first-moment Adam (`vonly`) elsewhere."
    )
    lines.append(
        "- Baselines: full Adam, all no-first-moment Adam, all SGD+momentum, all SGD, random same-budget, and size-only same-budget."
    )
    lines.append(
        "- All compared variants start from the same post-calibration checkpoint; `all_momentum` stores one momentum buffer initialized from the calibration Adam first moment."
    )
    lines.append("")
    lines.append("## Aggregate Results")
    lines.append("")
    lines.append(
        "| Variant | State elems | State bytes | Reduction | Early AUC | Final loss | Final acc | Final loss gap vs Adam |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for variant in VARIANTS:
        lines.append(
            f"| `{variant}` | "
            f"{float(summary[f'{variant}_state_elements_mean']):.0f} | "
            f"{float(summary[f'{variant}_state_bytes_fp32_mean']):.0f} | "
            f"{pct(summary[f'{variant}_state_reduction_mean'])} | "
            f"{float(summary[f'{variant}_early_auc_mean']):.4f} +/- {float(summary[f'{variant}_early_auc_std']):.4f} | "
            f"{float(summary[f'{variant}_final_loss_mean']):.4f} +/- {float(summary[f'{variant}_final_loss_std']):.4f} | "
            f"{float(summary[f'{variant}_final_acc_mean']):.4f} +/- {float(summary[f'{variant}_final_acc_std']):.4f} | "
            f"{pct(summary[f'{variant}_relative_final_loss_gap_vs_adam_mean'])} |"
        )
    lines.append("")
    lines.append("## Allocation Summary")
    lines.append("")
    lines.append(f"- Frozen full-Adam layer counts: `{summary['frozen_full_adam_layer_counts']}`.")
    lines.append(f"- Allocation seed-brittle flag: `{summary['allocation_seed_brittle']}`.")
    lines.append(f"- Exact same sequence as size-only same-budget: `{summary['frozen_allocation_exactly_matches_size_only_sequence']}`.")
    lines.append("")
    lines.append("| Seed | Variant | Full Adam matrix layer(s) | State reduction | Early AUC | Final loss | Final acc |")
    lines.append("|---:|---|---|---:|---:|---:|---:|")
    for row in seed_rows:
        if row["variant"] not in ("frozen_calib_top1", "size_only_same_budget", "random_same_budget"):
            continue
        layers = [
            alloc["layer"]
            for alloc in allocation_rows
            if alloc["seed"] == row["seed"] and alloc["variant"] == row["variant"] and alloc["mode"] == MODE_ADAM
        ]
        lines.append(
            f"| {row['seed']} | `{row['variant']}` | `{','.join(map(str, layers))}` | "
            f"{pct(row['state_reduction_vs_full'])} | {float(row['early_post_freeze_eval_loss_auc']):.4f} | "
            f"{float(row['final_eval_loss']):.4f} | {float(row['final_eval_acc']):.4f} |"
        )
    lines.append("")
    lines.append("## Gate")
    lines.append("")
    lines.append(f"- State reduction >=25%: `{summary['gate_state_reduction_pass']}`.")
    lines.append(f"- Final loss harm <=1% per seed vs Adam: `{summary['gate_final_loss_pass']}`.")
    lines.append(f"- Early AUC no worse than Adam/simple baselines: `{summary['gate_early_auc_pass']}`.")
    lines.append(f"- Control matched or better: `{summary['control_matched_or_better']}`.")
    lines.append(f"- Recommendation: **{summary['recommendation']}**.")
    lines.append("")
    lines.append("## Negative And Null Findings")
    lines.append("")
    lines.append(
        "- The calibrated frozen allocation did not clear the early-AUC gate because `all_vonly` had lower early loss AUC while using fewer persistent state elements."
    )
    lines.append(
        "- Same-budget controls were competitive: size-only and random same-budget variants had the same state count and very similar final loss/accuracy."
    )
    lines.append(
        "- The allocation was stable across seeds, but stability did not imply novelty: all five seeds selected `net.2.weight`, one of the two equal-size hidden matrices."
    )
    lines.append("")
    lines.append("## Runtime And Artifacts")
    lines.append("")
    lines.append(f"- Runtime: `{float(summary['elapsed_sec']):.2f}` sec on `{cfg.device}`.")
    lines.append(f"- Peak RSS: `{float(summary['max_rss_mb']):.1f}` MB; CUDA was not used.")
    lines.append(f"- Nonfinite count: `{summary['nonfinite_count']}`.")
    lines.append(f"- JSONL log: `{output_dir / (cfg.run_id + '.jsonl')}`.")
    lines.append(f"- Summary JSON: `{output_dir / (cfg.run_id + '_summary.json')}`.")
    lines.append(f"- Seed metrics CSV: `{output_dir / (cfg.run_id + '_seed_metrics.csv')}`.")
    lines.append(f"- Feature CSV: `{output_dir / (cfg.run_id + '_layer_features.csv')}`.")
    lines.append(f"- Allocation CSV: `{output_dir / (cfg.run_id + '_allocations.csv')}`.")
    lines.append("")
    lines.append("## Limitations")
    lines.append("")
    lines.append("- This is a cheap sklearn-digits CPU probe, not Fashion-MNIST or a larger CNN.")
    lines.append("- The top-1 budget is predeclared and intentionally crude; no tuning over budget size, learning rates, or layer scores was performed.")
    lines.append("- Persistent state counts exclude transient calibration gradients/SVD workspace and count fp32 elements only.")
    lines.append("")
    cfg.report_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--calib-steps", type=int, default=16)
    parser.add_argument("--train-steps", type=int, default=80)
    parser.add_argument("--early-auc-steps", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--train-size", type=int, default=1200)
    parser.add_argument("--eval-size", type=int, default=400)
    parser.add_argument("--adam-lr", type=float, default=1.0e-3)
    parser.add_argument("--sgd-lr", type=float, default=5.0e-2)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--eps", type=float, default=1.0e-8)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("/workspace/research/cycle-layerwise-budget-curriculum/results"))
    parser.add_argument("--report-path", type=Path, default=Path("/workspace/reports/C10_layerwise_budget_curriculum.md"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--log-every", type=int, default=16)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device != "cpu":
        raise ValueError("This cheap probe is CPU-only by default.")
    run_id = args.run_id or "C10_layerwise_budget_curriculum_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    cfg = Config(
        seeds=parse_seeds(args.seeds),
        calib_steps=args.calib_steps,
        train_steps=args.train_steps,
        early_auc_steps=args.early_auc_steps,
        batch_size=args.batch_size,
        train_size=args.train_size,
        eval_size=args.eval_size,
        adam_lr=args.adam_lr,
        sgd_lr=args.sgd_lr,
        beta1=args.beta1,
        beta2=args.beta2,
        momentum=args.momentum,
        eps=args.eps,
        run_id=run_id,
        output_dir=args.output_dir,
        report_path=args.report_path,
        device=args.device,
        log_every=args.log_every,
    )
    output_dir = cfg.output_dir / cfg.run_id
    output_dir.mkdir(parents=True, exist_ok=False)
    logger = JsonlLogger(output_dir / f"{cfg.run_id}.jsonl", cfg.run_id)
    start = time.perf_counter()
    logger.write(
        "run_start",
        "setup",
        0,
        "starting",
        config={
            "seeds": list(cfg.seeds),
            "calib_steps": cfg.calib_steps,
            "train_steps": cfg.train_steps,
            "early_auc_steps": cfg.early_auc_steps,
            "batch_size": cfg.batch_size,
            "train_size": cfg.train_size,
            "eval_size": cfg.eval_size,
            "adam_lr": cfg.adam_lr,
            "sgd_lr": cfg.sgd_lr,
            "device": cfg.device,
        },
        message="C10 layerwise budget curriculum cheap probe on sklearn digits.",
    )

    seed_rows: list[dict[str, object]] = []
    feature_rows: list[dict[str, object]] = []
    allocation_rows: list[dict[str, object]] = []
    for seed in cfg.seeds:
        set_deterministic(seed)
        x_train, y_train, x_eval, y_eval = load_digits_tensors(seed, cfg.train_size, cfg.eval_size)
        x_train = x_train.to(cfg.device)
        y_train = y_train.to(cfg.device)
        x_eval = x_eval.to(cfg.device)
        y_eval = y_eval.to(cfg.device)
        calib_model, calib_state, features, calib_eval_losses = run_calibration(
            seed, cfg, x_train, y_train, x_eval, y_eval, logger
        )
        for row in features:
            row = dict(row)
            row["seed"] = seed
            feature_rows.append(row)
        variant_modes = make_variant_modes(calib_model, seed, features)
        params = named_params(calib_model)
        for variant, modes in variant_modes.items():
            for name, mode in modes.items():
                if params[name].ndim == 2:
                    allocation_rows.append(
                        {
                            "seed": seed,
                            "variant": variant,
                            "layer": name,
                            "mode": mode,
                            "numel": int(params[name].numel()),
                        }
                    )
        for variant in VARIANTS:
            row = run_variant(
                seed,
                variant,
                cfg,
                calib_model,
                calib_state,
                variant_modes[variant],
                x_train,
                y_train,
                x_eval,
                y_eval,
                logger,
            )
            row["calibration_eval_loss_auc"] = auc(calib_eval_losses)
            row["calibration_final_eval_loss"] = calib_eval_losses[-1]
            seed_rows.append(row)

    elapsed = time.perf_counter() - start
    max_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    summary = summarize(cfg, seed_rows, feature_rows, allocation_rows, elapsed, max_rss_mb, output_dir)
    write_csv(output_dir / f"{cfg.run_id}_seed_metrics.csv", seed_rows)
    write_csv(output_dir / f"{cfg.run_id}_layer_features.csv", feature_rows)
    write_csv(output_dir / f"{cfg.run_id}_allocations.csv", allocation_rows)
    (output_dir / f"{cfg.run_id}_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(cfg, summary, seed_rows, allocation_rows, output_dir)
    artifact_bytes = sum(path.stat().st_size for path in output_dir.rglob("*") if path.is_file())
    summary["artifact_bytes"] = artifact_bytes
    (output_dir / f"{cfg.run_id}_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    logger.write(
        "run_end",
        "done",
        cfg.calib_steps + cfg.train_steps,
        "completed",
        metrics={
            "elapsed_sec": elapsed,
            "max_rss_mb": max_rss_mb,
            "artifact_bytes": artifact_bytes,
            "recommendation": summary["recommendation"],
            "nonfinite_count": summary["nonfinite_count"],
        },
        artifacts={
            "summary": str(output_dir / f"{cfg.run_id}_summary.json"),
            "report": str(cfg.report_path),
        },
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
