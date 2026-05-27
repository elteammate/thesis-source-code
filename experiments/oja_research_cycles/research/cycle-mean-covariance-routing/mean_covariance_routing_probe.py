#!/usr/bin/env python3
"""C8 mean/covariance mismatch routing probe.

This is a fast CPU probe, not an optimizer proposal. It tests whether recent
gradient covariance subspaces are useful only when they agree with mean or EMA
gradient directions, and whether that disagreement can route away from a
low-rank covariance-projected update.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Deque, Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset


SCHEMA = "C8-mean-covariance-routing-v1"
MONITOR_SCHEMA = "ml-pytorch-experiment-v1"
WORKSPACE = Path("/workspace/research/cycle-mean-covariance-routing")
MAIN_REPORT = Path("/workspace/reports/C8_mean_covariance_routing.md")


@dataclass(frozen=True)
class Config:
    run_id: str
    seed: int = 20260501
    batch_size: int = 64
    train_size: int = 1438
    eval_size: int = 359
    trace_steps: int = 220
    replay_steps: int = 180
    window: int = 20
    rank: int = 4
    lr: float = 3.0e-3
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1.0e-8
    ema_beta: float = 0.9
    calibration_fraction: float = 0.4
    eval_every: int = 30
    torch_num_threads: int = 2
    max_wall_time_sec: float = 2700.0
    rescale_projection_norm: bool = True


class JsonlLogger:
    def __init__(self, path: Path, run_id: str, config: Config) -> None:
        self.path = path
        self.run_id = run_id
        self.config = config
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def emit(
        self,
        event: str,
        phase: str,
        step: int,
        status: str,
        *,
        metrics: dict[str, float | int | None] | None = None,
        message: str = "",
        extra: dict[str, object] | None = None,
    ) -> None:
        record: dict[str, object] = {
            "schema": MONITOR_SCHEMA,
            "run_id": self.run_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": event,
            "phase": phase,
            "step": int(step),
            "epoch": None,
            "status": status,
            "message": message,
        }
        if metrics is not None:
            record["metrics"] = metrics
        if extra is not None:
            record.update(extra)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")


class TinyDigitsMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(64, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


def utc_run_id() -> str:
    return f"C8_mean_covariance_routing_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"


def set_deterministic(seed: int, torch_num_threads: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(torch_num_threads)


def load_sklearn_digits(config: Config) -> tuple[TensorDataset, TensorDataset]:
    digits = load_digits()
    x = torch.tensor(digits.images, dtype=torch.float32).unsqueeze(1) / 16.0
    y = torch.tensor(digits.target, dtype=torch.long)
    generator = torch.Generator().manual_seed(config.seed)
    order = torch.randperm(x.shape[0], generator=generator)
    eval_n = min(config.eval_size, max(1, x.shape[0] // 5))
    train_n = min(config.train_size, x.shape[0] - eval_n)
    train_idx = order[:train_n]
    eval_idx = order[train_n : train_n + eval_n]
    return TensorDataset(x[train_idx], y[train_idx]), TensorDataset(x[eval_idx], y[eval_idx])


def make_loader(dataset: TensorDataset, batch_size: int, seed: int, shuffle: bool) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator, num_workers=0)


def cycle_batches(loader: DataLoader) -> Iterable[tuple[torch.Tensor, torch.Tensor]]:
    while True:
        for batch in loader:
            yield batch


def evaluate(model: nn.Module, loader: DataLoader) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    count = 0
    with torch.no_grad():
        for x, y in loader:
            logits = model(x)
            loss = F.cross_entropy(logits, y, reduction="sum")
            total_loss += float(loss.item())
            correct += int((logits.argmax(dim=1) == y).sum().item())
            count += int(y.numel())
    model.train()
    return total_loss / max(count, 1), correct / max(count, 1)


def matrix_weight_names(model: nn.Module) -> list[str]:
    return [name for name, param in model.named_parameters() if param.requires_grad and param.ndim == 2]


def clone_param_map(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: param.detach().clone() for name, param in model.named_parameters()}


def restore_param_map(model: nn.Module, saved: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for name, param in model.named_parameters():
            param.copy_(saved[name])


def adam_candidate_updates(
    model: nn.Module,
    state: dict[str, dict[str, torch.Tensor]],
    step_idx: int,
    config: Config,
) -> tuple[dict[str, torch.Tensor], dict[str, dict[str, torch.Tensor]]]:
    next_step = step_idx + 1
    b1_corr = 1.0 - config.beta1**next_step
    b2_corr = 1.0 - config.beta2**next_step
    updates: dict[str, torch.Tensor] = {}
    next_state: dict[str, dict[str, torch.Tensor]] = {}
    for name, param in model.named_parameters():
        if param.grad is None:
            raise RuntimeError(f"missing gradient for {name}")
        grad = param.grad.detach()
        prev = state[name]
        m_next = prev["m"] * config.beta1 + grad * (1.0 - config.beta1)
        v_next = prev["v"] * config.beta2 + grad.square() * (1.0 - config.beta2)
        m_hat = m_next / b1_corr
        v_hat = v_next / b2_corr
        updates[name] = m_hat / (v_hat.sqrt() + config.eps)
        next_state[name] = {"m": m_next.detach().clone(), "v": v_next.detach().clone()}
    return updates, next_state


def init_adam_state(model: nn.Module) -> dict[str, dict[str, torch.Tensor]]:
    return {
        name: {"m": torch.zeros_like(param), "v": torch.zeros_like(param)}
        for name, param in model.named_parameters()
        if param.requires_grad
    }


def apply_update(model: nn.Module, updates: dict[str, torch.Tensor], lr: float) -> None:
    with torch.no_grad():
        for name, param in model.named_parameters():
            param.add_(updates[name], alpha=-lr)


def loss_after_update(
    model: nn.Module,
    updates: dict[str, torch.Tensor],
    lr: float,
    batch: tuple[torch.Tensor, torch.Tensor],
) -> float:
    saved = clone_param_map(model)
    apply_update(model, updates, lr)
    x, y = batch
    with torch.no_grad():
        loss = float(F.cross_entropy(model(x), y).item())
    restore_param_map(model, saved)
    return loss


def covariance_basis(history: Deque[torch.Tensor], rank: int) -> tuple[torch.Tensor, float]:
    gradients = torch.stack(list(history), dim=0).to(dtype=torch.float64)
    centered = gradients - gradients.mean(dim=0, keepdim=True)
    total = float(centered.square().sum().item())
    if total <= 1.0e-20:
        return torch.empty(gradients.shape[1], 0, dtype=torch.float64), 0.0
    _, singular, vh = torch.linalg.svd(centered, full_matrices=False)
    keep = min(rank, vh.shape[0], int((singular > 1.0e-12).sum().item()))
    if keep == 0:
        return torch.empty(gradients.shape[1], 0, dtype=torch.float64), 0.0
    basis = vh[:keep].T.contiguous()
    captured = float(singular[:keep].square().sum().item() / total)
    return basis, max(0.0, min(1.0, captured))


def project_vector(
    vector: torch.Tensor,
    basis: torch.Tensor,
    *,
    rescale_norm: bool,
) -> torch.Tensor:
    flat = vector.detach().flatten().to(dtype=torch.float64)
    if basis.numel() == 0:
        return torch.zeros_like(vector)
    projected = basis @ (basis.T @ flat)
    if rescale_norm:
        vec_norm = flat.norm()
        proj_norm = projected.norm()
        if float(proj_norm.item()) > 1.0e-12:
            projected = projected * (vec_norm / proj_norm)
    return projected.to(dtype=vector.dtype).reshape_as(vector)


def projection_cosine(vector: torch.Tensor, basis: torch.Tensor) -> float:
    flat = vector.detach().flatten().to(dtype=torch.float64)
    denom = float(flat.norm().item())
    if denom <= 1.0e-12 or basis.numel() == 0:
        return 0.0
    projected = basis @ (basis.T @ flat)
    return float((projected.norm() / max(denom, 1.0e-12)).clamp(0.0, 1.0).item())


def lowrank_updates(
    full_updates: dict[str, torch.Tensor],
    histories: dict[str, Deque[torch.Tensor]],
    matrix_names: list[str],
    config: Config,
) -> tuple[dict[str, torch.Tensor], dict[str, tuple[torch.Tensor, float]]]:
    output = {name: update.detach().clone() for name, update in full_updates.items()}
    bases: dict[str, tuple[torch.Tensor, float]] = {}
    for name in matrix_names:
        basis, captured = covariance_basis(histories[name], config.rank)
        bases[name] = (basis, captured)
        output[name] = project_vector(
            full_updates[name],
            basis,
            rescale_norm=config.rescale_projection_norm,
        )
    return output, bases


def layer_features(
    histories: dict[str, Deque[torch.Tensor]],
    ema_grads: dict[str, torch.Tensor],
    full_updates: dict[str, torch.Tensor],
    bases: dict[str, tuple[torch.Tensor, float]],
    matrix_names: list[str],
) -> dict[str, object]:
    weighted: dict[str, float] = {
        "mismatch": 0.0,
        "mean_mismatch": 0.0,
        "ema_projection": 0.0,
        "mean_projection": 0.0,
        "noise_ratio": 0.0,
        "grad_norm": 0.0,
        "captured_cov_energy": 0.0,
    }
    layer_rows: dict[str, dict[str, float]] = {}
    total_weight = 0.0
    for name in matrix_names:
        basis, captured = bases[name]
        gradients = torch.stack(list(histories[name]), dim=0).to(dtype=torch.float64)
        mean_grad = gradients.mean(dim=0)
        centered = gradients - mean_grad.unsqueeze(0)
        mean_norm_sq = float(mean_grad.square().sum().item())
        noise = float(centered.square().sum(dim=1).mean().item() / max(mean_norm_sq, 1.0e-20))
        ema_cos = projection_cosine(ema_grads[name], basis)
        mean_cos = projection_cosine(mean_grad, basis)
        update_weight = float(full_updates[name].detach().norm().item())
        weight = max(update_weight, 1.0e-12)
        row = {
            "ema_projection": ema_cos,
            "mean_projection": mean_cos,
            "mismatch": 1.0 - ema_cos,
            "mean_mismatch": 1.0 - mean_cos,
            "noise_ratio": noise,
            "grad_norm": float(mean_grad.norm().item()),
            "captured_cov_energy": captured,
            "update_norm": update_weight,
        }
        layer_rows[name] = row
        total_weight += weight
        for key in weighted:
            weighted[key] += row[key] * weight
    for key in weighted:
        weighted[key] /= max(total_weight, 1.0e-12)
    weighted["layer_features"] = layer_rows
    return weighted


def has_full_history(histories: dict[str, Deque[torch.Tensor]], matrix_names: list[str], window: int) -> bool:
    return all(len(histories[name]) >= window for name in matrix_names)


def update_histories_and_ema(
    model: nn.Module,
    histories: dict[str, Deque[torch.Tensor]],
    ema_grads: dict[str, torch.Tensor],
    matrix_names: list[str],
    config: Config,
) -> None:
    for name, param in model.named_parameters():
        if name not in histories:
            continue
        if param.grad is None:
            raise RuntimeError(f"missing gradient for {name}")
        grad = param.grad.detach().flatten().to(dtype=torch.float64).cpu()
        histories[name].append(grad)
        if torch.count_nonzero(ema_grads[name]).item() == 0:
            ema_grads[name] = grad.clone()
        else:
            ema_grads[name] = ema_grads[name] * config.ema_beta + grad * (1.0 - config.ema_beta)


def init_trace_state(
    matrix_names: list[str],
    config: Config,
) -> tuple[dict[str, Deque[torch.Tensor]], dict[str, torch.Tensor]]:
    histories = {name: deque(maxlen=config.window) for name in matrix_names}
    ema_grads = {name: torch.zeros(1, dtype=torch.float64) for name in matrix_names}
    return histories, ema_grads


def route_loss(events: list[dict[str, float]], score_name: str, threshold: float, orientation: str) -> tuple[float, float]:
    losses = []
    lowrank_count = 0
    for event in events:
        score = event[score_name]
        if orientation == "high_full":
            use_lowrank = score < threshold
        elif orientation == "low_full":
            use_lowrank = score > threshold
        else:
            raise ValueError(orientation)
        lowrank_count += int(use_lowrank)
        losses.append(event["lowrank_loss"] if use_lowrank else event["full_loss"])
    return float(statistics.fmean(losses)), lowrank_count / max(len(events), 1)


def calibrate_threshold(
    events: list[dict[str, float]],
    score_name: str,
    orientations: tuple[str, ...],
) -> dict[str, float | str]:
    scores = np.array([event[score_name] for event in events], dtype=np.float64)
    if scores.size == 0:
        return {"threshold": 0.0, "orientation": orientations[0], "calibration_loss": math.nan, "selection_rate": 0.0}
    quantiles = np.linspace(0.05, 0.95, 19)
    thresholds = sorted(set(float(np.quantile(scores, q)) for q in quantiles))
    best: dict[str, float | str] | None = None
    for orientation in orientations:
        for threshold in thresholds:
            loss, rate = route_loss(events, score_name, threshold, orientation)
            candidate = {
                "threshold": threshold,
                "orientation": orientation,
                "calibration_loss": loss,
                "selection_rate": rate,
            }
            if best is None or loss < float(best["calibration_loss"]):
                best = candidate
    assert best is not None
    return best


def safe_auc(labels: list[int], scores: list[float]) -> float | None:
    if len(set(labels)) < 2:
        return None
    return float(roc_auc_score(labels, scores))


def policy_one_step_metrics(
    events: list[dict[str, float]],
    config: Config,
) -> tuple[dict[str, object], dict[str, dict[str, float | str]], list[dict[str, float]], list[dict[str, float]]]:
    split = max(1, min(len(events) - 1, int(round(len(events) * config.calibration_fraction))))
    calibration = events[:split]
    holdout = events[split:]
    thresholds = {
        "mismatch_route": calibrate_threshold(calibration, "mismatch", ("high_full",)),
        "noise_route": calibrate_threshold(calibration, "noise_ratio", ("high_full", "low_full")),
        "norm_route": calibrate_threshold(calibration, "grad_norm", ("high_full", "low_full")),
    }

    rng = random.Random(config.seed + 991)
    random_losses = []
    random_lowrank = 0
    for event in holdout:
        use_lowrank = rng.random() < 0.5
        random_lowrank += int(use_lowrank)
        random_losses.append(event["lowrank_loss"] if use_lowrank else event["full_loss"])

    fixed_full = float(statistics.fmean(event["full_loss"] for event in holdout))
    fixed_lowrank = float(statistics.fmean(event["lowrank_loss"] for event in holdout))
    best_fixed = min(fixed_full, fixed_lowrank)
    policies: dict[str, dict[str, float | str | None]] = {
        "always_full": {"mean_one_step_loss": fixed_full, "selection_rate": 0.0},
        "always_lowrank": {"mean_one_step_loss": fixed_lowrank, "selection_rate": 1.0},
        "random_route": {
            "mean_one_step_loss": float(statistics.fmean(random_losses)),
            "selection_rate": random_lowrank / max(len(holdout), 1),
        },
    }
    for policy, spec in thresholds.items():
        score_name = {
            "mismatch_route": "mismatch",
            "noise_route": "noise_ratio",
            "norm_route": "grad_norm",
        }[policy]
        loss, rate = route_loss(holdout, score_name, float(spec["threshold"]), str(spec["orientation"]))
        policies[policy] = {
            "mean_one_step_loss": loss,
            "selection_rate": rate,
            "threshold": float(spec["threshold"]),
            "orientation": str(spec["orientation"]),
            "improvement_vs_best_fixed_pct": (best_fixed - loss) / max(abs(best_fixed), 1.0e-12) * 100.0,
        }
    for name, row in policies.items():
        row["improvement_vs_best_fixed_pct"] = (best_fixed - float(row["mean_one_step_loss"])) / max(abs(best_fixed), 1.0e-12) * 100.0

    labels = [int(event["lowrank_loss"] > event["full_loss"]) for event in holdout]
    aucs = {
        "mismatch_auc_high_predicts_lowrank_underperform": safe_auc(labels, [event["mismatch"] for event in holdout]),
        "noise_auc_high_predicts_lowrank_underperform": safe_auc(labels, [event["noise_ratio"] for event in holdout]),
        "norm_auc_high_predicts_lowrank_underperform": safe_auc(labels, [event["grad_norm"] for event in holdout]),
        "neg_norm_auc_high_predicts_lowrank_underperform": safe_auc(labels, [-event["grad_norm"] for event in holdout]),
    }
    metrics: dict[str, object] = {
        "event_count": len(events),
        "calibration_count": len(calibration),
        "holdout_count": len(holdout),
        "positive_lowrank_underperform_rate": sum(labels) / max(len(labels), 1),
        "aucs": aucs,
        "policies": policies,
        "best_fixed_one_step_loss": best_fixed,
    }
    return metrics, thresholds, calibration, holdout


def collect_trace(
    train_loader: DataLoader,
    config: Config,
    logger: JsonlLogger,
) -> tuple[list[dict[str, float]], dict[str, object]]:
    set_deterministic(config.seed, config.torch_num_threads)
    model = TinyDigitsMLP()
    matrix_names = matrix_weight_names(model)
    histories, ema_grads = init_trace_state(matrix_names, config)
    adam_state = init_adam_state(model)
    batches = cycle_batches(train_loader)
    step_idx = 0
    events: list[dict[str, float]] = []

    for step in range(config.trace_steps):
        batch = next(batches)
        heldout_batch = next(batches)
        x, y = batch
        model.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        full_updates, next_adam_state = adam_candidate_updates(model, adam_state, step_idx, config)
        if has_full_history(histories, matrix_names, config.window):
            low_updates, bases = lowrank_updates(full_updates, histories, matrix_names, config)
            features = layer_features(histories, ema_grads, full_updates, bases, matrix_names)
            full_loss = loss_after_update(model, full_updates, config.lr, heldout_batch)
            lowrank_loss = loss_after_update(model, low_updates, config.lr, heldout_batch)
            event = {
                "step": float(step),
                "train_loss": float(loss.item()),
                "full_loss": full_loss,
                "lowrank_loss": lowrank_loss,
                "lowrank_minus_full": lowrank_loss - full_loss,
                "mismatch": float(features["mismatch"]),
                "mean_mismatch": float(features["mean_mismatch"]),
                "ema_projection": float(features["ema_projection"]),
                "mean_projection": float(features["mean_projection"]),
                "noise_ratio": float(features["noise_ratio"]),
                "grad_norm": float(features["grad_norm"]),
                "captured_cov_energy": float(features["captured_cov_energy"]),
            }
            events.append(event)
        apply_update(model, full_updates, config.lr)
        adam_state = next_adam_state
        step_idx += 1
        update_histories_and_ema(model, histories, ema_grads, matrix_names, config)
        if step % 50 == 0:
            logger.emit(
                "train_step",
                "train",
                step,
                "running",
                metrics={"loss": float(loss.item()), "events": len(events)},
                message="collecting full-Adam trace and one-step labels",
            )

    summary = {"matrix_names": matrix_names, "trace_final_train_loss": float(loss.item())}
    return events, summary


def decide_lowrank(
    policy: str,
    features: dict[str, object] | None,
    thresholds: dict[str, dict[str, float | str]],
    rng: random.Random,
) -> bool:
    if policy == "always_full":
        return False
    if policy == "always_lowrank":
        return features is not None
    if policy == "random_route":
        return features is not None and rng.random() < 0.5
    if features is None:
        return False
    if policy == "mismatch_route":
        score_name = "mismatch"
    elif policy == "noise_route":
        score_name = "noise_ratio"
    elif policy == "norm_route":
        score_name = "grad_norm"
    else:
        raise ValueError(policy)
    spec = thresholds[policy]
    score = float(features[score_name])
    threshold = float(spec["threshold"])
    orientation = str(spec["orientation"])
    if orientation == "high_full":
        return score < threshold
    if orientation == "low_full":
        return score > threshold
    raise ValueError(orientation)


def replay_policy(
    policy: str,
    train_loader: DataLoader,
    eval_loader: DataLoader,
    thresholds: dict[str, dict[str, float | str]],
    config: Config,
) -> dict[str, object]:
    set_deterministic(config.seed, config.torch_num_threads)
    model = TinyDigitsMLP()
    matrix_names = matrix_weight_names(model)
    histories, ema_grads = init_trace_state(matrix_names, config)
    adam_state = init_adam_state(model)
    batches = cycle_batches(train_loader)
    step_idx = 0
    lowrank_count = 0
    eligible_count = 0
    policy_seed_offsets = {
        "always_full": 11,
        "always_lowrank": 17,
        "random_route": 23,
        "mismatch_route": 31,
        "noise_route": 37,
        "norm_route": 41,
    }
    rng = random.Random(config.seed + 202 + policy_seed_offsets[policy])
    trajectory: list[dict[str, float]] = []

    for step in range(config.replay_steps):
        x, y = next(batches)
        model.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        full_updates, next_adam_state = adam_candidate_updates(model, adam_state, step_idx, config)
        features: dict[str, object] | None = None
        chosen_updates = full_updates
        if has_full_history(histories, matrix_names, config.window):
            low_updates, bases = lowrank_updates(full_updates, histories, matrix_names, config)
            features = layer_features(histories, ema_grads, full_updates, bases, matrix_names)
            eligible_count += 1
            if decide_lowrank(policy, features, thresholds, rng):
                chosen_updates = low_updates
                lowrank_count += 1
        apply_update(model, chosen_updates, config.lr)
        adam_state = next_adam_state
        step_idx += 1
        update_histories_and_ema(model, histories, ema_grads, matrix_names, config)
        if (step + 1) % config.eval_every == 0 or step == config.replay_steps - 1:
            eval_loss, eval_acc = evaluate(model, eval_loader)
            trajectory.append({"step": float(step + 1), "eval_loss": eval_loss, "eval_acc": eval_acc})

    final_loss, final_acc = evaluate(model, eval_loader)
    return {
        "policy": policy,
        "final_eval_loss": final_loss,
        "final_eval_acc": final_acc,
        "lowrank_selection_rate": lowrank_count / max(eligible_count, 1),
        "eligible_steps": eligible_count,
        "trajectory": trajectory,
    }


def replay_policies(
    train_loader: DataLoader,
    eval_loader: DataLoader,
    thresholds: dict[str, dict[str, float | str]],
    config: Config,
) -> dict[str, object]:
    policies = ["always_full", "always_lowrank", "random_route", "mismatch_route", "noise_route", "norm_route"]
    rows = {policy: replay_policy(policy, train_loader, eval_loader, thresholds, config) for policy in policies}
    best_fixed = min(float(rows["always_full"]["final_eval_loss"]), float(rows["always_lowrank"]["final_eval_loss"]))
    for row in rows.values():
        row["final_harm_vs_best_fixed_pct"] = (float(row["final_eval_loss"]) - best_fixed) / max(abs(best_fixed), 1.0e-12) * 100.0
    return {"policies": rows, "best_fixed_final_eval_loss": best_fixed}


def compact_event_stats(events: list[dict[str, float]]) -> dict[str, float]:
    keys = [
        "lowrank_minus_full",
        "mismatch",
        "mean_mismatch",
        "noise_ratio",
        "grad_norm",
        "captured_cov_energy",
    ]
    stats: dict[str, float] = {}
    for key in keys:
        values = [event[key] for event in events]
        stats[f"{key}_mean"] = float(statistics.fmean(values))
        stats[f"{key}_median"] = float(statistics.median(values))
    return stats


def gate_assessment(one_step: dict[str, object], replay: dict[str, object]) -> dict[str, object]:
    policies = one_step["policies"]  # type: ignore[index]
    mismatch = policies["mismatch_route"]  # type: ignore[index]
    noise = policies["noise_route"]  # type: ignore[index]
    norm = policies["norm_route"]  # type: ignore[index]
    best_simple_loss = min(float(noise["mean_one_step_loss"]), float(norm["mean_one_step_loss"]))
    mismatch_loss = float(mismatch["mean_one_step_loss"])
    best_fixed = float(one_step["best_fixed_one_step_loss"])  # type: ignore[index]
    one_step_improvement = (best_fixed - mismatch_loss) / max(abs(best_fixed), 1.0e-12) * 100.0
    beats_simple = mismatch_loss < best_simple_loss
    replay_rows = replay["policies"]  # type: ignore[index]
    mismatch_replay = replay_rows["mismatch_route"]  # type: ignore[index]
    final_harm = float(mismatch_replay["final_harm_vs_best_fixed_pct"])
    selection = float(mismatch["selection_rate"])
    mostly_one_baseline = selection < 0.1 or selection > 0.9
    aucs = one_step["aucs"]  # type: ignore[index]
    mismatch_auc = aucs["mismatch_auc_high_predicts_lowrank_underperform"]  # type: ignore[index]
    baseline_auc_values = [
        value
        for value in [
            aucs["noise_auc_high_predicts_lowrank_underperform"],  # type: ignore[index]
            aucs["norm_auc_high_predicts_lowrank_underperform"],  # type: ignore[index]
            aucs["neg_norm_auc_high_predicts_lowrank_underperform"],  # type: ignore[index]
        ]
        if value is not None
    ]
    best_baseline_auc = max(baseline_auc_values) if baseline_auc_values else 0.5
    auc_pass = mismatch_auc is not None and float(mismatch_auc) >= max(0.53, float(best_baseline_auc) + 0.03)
    loss_pass = one_step_improvement >= 3.0
    no_final_harm = final_harm <= 0.0
    decision = "go" if (loss_pass or auc_pass) and beats_simple and no_final_harm and not mostly_one_baseline else "stop"
    reasons = {
        "one_step_improvement_vs_best_fixed_pct": one_step_improvement,
        "mismatch_beats_simple_norm_noise_one_step": beats_simple,
        "mismatch_auc": mismatch_auc,
        "best_simple_auc": best_baseline_auc,
        "auc_pass": auc_pass,
        "loss_pass": loss_pass,
        "final_harm_vs_best_fixed_pct": final_harm,
        "no_final_harm": no_final_harm,
        "mismatch_selection_rate": selection,
        "mostly_one_baseline": mostly_one_baseline,
    }
    return {"decision": decision, "reasons": reasons}


def write_report(results: dict[str, object], report_path: Path) -> None:
    run_id = str(results["run_id"])
    artifacts = results["artifacts"]  # type: ignore[index]
    one_step = results["one_step"]  # type: ignore[index]
    replay = results["replay"]  # type: ignore[index]
    gate = results["gate"]  # type: ignore[index]
    policies = one_step["policies"]  # type: ignore[index]
    replay_policies_obj = replay["policies"]  # type: ignore[index]
    aucs = one_step["aucs"]  # type: ignore[index]
    lines = [
        "# C8 Mean-Covariance Mismatch Routing",
        "",
        "## Summary",
        "",
        (
            f"Run `{run_id}` tested whether disagreement between EMA/mean-gradient "
            "directions and centered covariance top subspaces can route away from "
            "covariance-projected matrix-weight updates on deterministic sklearn digits."
        ),
        "",
        f"Gate decision: **{gate['decision']}**.",
        "",
        "## Changed Paths",
        "",
        "- `/workspace/research/cycle-mean-covariance-routing/mean_covariance_routing_probe.py`",
        "- `/workspace/reports/C8_mean_covariance_routing.md`",
        "",
        "## Commands",
        "",
        "```bash",
        "uv run python -m py_compile /workspace/research/cycle-mean-covariance-routing/mean_covariance_routing_probe.py",
        "uv run python /workspace/research/cycle-mean-covariance-routing/mean_covariance_routing_probe.py --output-dir /workspace/research/cycle-mean-covariance-routing/logs",
        "```",
        "",
        "## Artifacts",
        "",
        f"- Results JSON: `{artifacts['results_json']}`",
        f"- JSONL log: `{artifacts['jsonl_log']}`",
        "",
        "## Setup",
        "",
        "- Dataset: sklearn digits, deterministic split.",
        "- Model: `64 -> 64 -> 32 -> 10` MLP.",
        f"- Matrix layers routed: `{', '.join(results['trace_summary']['matrix_names'])}`.",
        f"- Window/rank: `{results['config']['window']}` recent gradients, centered SVD rank `{results['config']['rank']}`.",
        "- Comparator: Adam-like full update. Low-rank route projects matrix-weight update directions into the recent centered covariance subspace; biases remain full.",
        "- Projection norm was rescaled per matrix layer to isolate direction quality from trivial step-size shrinkage.",
        "",
        "## One-Step Holdout Metrics",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Events | {one_step['event_count']} |",
        f"| Holdout events | {one_step['holdout_count']} |",
        f"| Lowrank underperform rate | {one_step['positive_lowrank_underperform_rate']:.4f} |",
        f"| Mismatch AUC | {fmt_optional(aucs['mismatch_auc_high_predicts_lowrank_underperform'])} |",
        f"| Noise AUC | {fmt_optional(aucs['noise_auc_high_predicts_lowrank_underperform'])} |",
        f"| Norm AUC | {fmt_optional(aucs['norm_auc_high_predicts_lowrank_underperform'])} |",
        f"| Negative-norm AUC | {fmt_optional(aucs['neg_norm_auc_high_predicts_lowrank_underperform'])} |",
        "",
        "| Policy | Mean One-Step Loss | Lowrank Rate | Improvement vs Best Fixed |",
        "|---|---:|---:|---:|",
    ]
    for name in ["always_full", "always_lowrank", "random_route", "mismatch_route", "noise_route", "norm_route"]:
        row = policies[name]
        lines.append(
            f"| `{name}` | {float(row['mean_one_step_loss']):.6f} | "
            f"{float(row['selection_rate']):.3f} | {float(row['improvement_vs_best_fixed_pct']):+.3f}% |"
        )
    lines.extend(
        [
            "",
            "## Replay Metrics",
            "",
            "| Policy | Final Eval Loss | Final Acc | Lowrank Rate | Final Harm vs Best Fixed |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for name in ["always_full", "always_lowrank", "random_route", "mismatch_route", "noise_route", "norm_route"]:
        row = replay_policies_obj[name]
        lines.append(
            f"| `{name}` | {float(row['final_eval_loss']):.6f} | {float(row['final_eval_acc']):.4f} | "
            f"{float(row['lowrank_selection_rate']):.3f} | {float(row['final_harm_vs_best_fixed_pct']):+.3f}% |"
        )
    reasons = gate["reasons"]
    lines.extend(
        [
            "",
            "## Gate Assessment",
            "",
            f"- Decision: **{gate['decision']}**.",
            f"- One-step mismatch route improvement vs best fixed route: `{reasons['one_step_improvement_vs_best_fixed_pct']:.3f}%`.",
            f"- Mismatch route beats simple norm/noise baselines: `{str(reasons['mismatch_beats_simple_norm_noise_one_step']).lower()}`.",
            f"- Mismatch replay final harm vs best fixed: `{reasons['final_harm_vs_best_fixed_pct']:.3f}%`.",
            f"- Mismatch low-rank selection rate: `{reasons['mismatch_selection_rate']:.3f}`.",
            f"- Mostly one baseline: `{str(reasons['mostly_one_baseline']).lower()}`.",
            "",
            "The go threshold required at least `3%` one-step/early-loss gain versus the best fixed route or a clearly better AUC signal, beating simple norm/noise baselines, and no final replay harm.",
            "",
            "## Limitations",
            "",
            "- Single deterministic sklearn-digits split and tiny MLP only.",
            "- The probe uses exact rolling SVD for measurement, not streaming Oja state.",
            "- One-step labels are local heldout losses and do not prove optimizer-level convergence.",
            "- Projection norm rescaling isolates direction quality; it does not measure raw low-rank step-size behavior.",
            "- CPU-only; no GPU throughput, memory constant, or distributed behavior was validated.",
            "",
            "## Recommended Next Step",
            "",
            "Stop this C8 route unless McClintock wants a revise probe with a different warning target, such as using mismatch only to flag covariance updates for human diagnostics rather than as an automatic route.",
            "",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")


def fmt_optional(value: object) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.4f}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=WORKSPACE / "logs")
    parser.add_argument("--run-id", type=str, default=utc_run_id())
    parser.add_argument("--seed", type=int, default=20260501)
    parser.add_argument("--trace-steps", type=int, default=220)
    parser.add_argument("--replay-steps", type=int, default=180)
    parser.add_argument("--window", type=int, default=20)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3.0e-3)
    parser.add_argument("--no-report", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = Config(
        run_id=args.run_id,
        seed=args.seed,
        trace_steps=args.trace_steps,
        replay_steps=args.replay_steps,
        window=args.window,
        rank=args.rank,
        lr=args.lr,
    )
    set_deterministic(config.seed, config.torch_num_threads)
    run_dir = args.output_dir / config.run_id
    log_path = run_dir / f"{config.run_id}.jsonl"
    results_path = run_dir / f"{config.run_id}_results.json"
    logger = JsonlLogger(log_path, config.run_id, config)
    start = time.time()
    logger.emit("run_start", "setup", 0, "starting", extra={"config": asdict(config)})

    train_set, eval_set = load_sklearn_digits(config)
    train_loader = make_loader(train_set, config.batch_size, config.seed + 1, shuffle=True)
    eval_loader = make_loader(eval_set, config.batch_size, config.seed + 2, shuffle=False)

    events, trace_summary = collect_trace(train_loader, config, logger)
    one_step, thresholds, calibration_events, holdout_events = policy_one_step_metrics(events, config)
    replay = replay_policies(train_loader, eval_loader, thresholds, config)
    gate = gate_assessment(one_step, replay)

    elapsed = time.time() - start
    results: dict[str, object] = {
        "schema": SCHEMA,
        "run_id": config.run_id,
        "config": asdict(config),
        "artifacts": {
            "results_json": str(results_path),
            "jsonl_log": str(log_path),
            "main_report": str(MAIN_REPORT),
        },
        "trace_summary": trace_summary,
        "event_stats": compact_event_stats(events),
        "one_step": one_step,
        "thresholds": thresholds,
        "replay": replay,
        "gate": gate,
        "calibration_event_count": len(calibration_events),
        "holdout_event_count": len(holdout_events),
        "elapsed_sec": elapsed,
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(results, indent=2, sort_keys=True), encoding="utf-8")
    if not args.no_report:
        write_report(results, MAIN_REPORT)
    logger.emit(
        "run_end",
        "done",
        config.trace_steps + config.replay_steps,
        "completed",
        metrics={
            "elapsed_sec": elapsed,
            "events": len(events),
            "mismatch_one_step_improvement_pct": float(
                gate["reasons"]["one_step_improvement_vs_best_fixed_pct"]  # type: ignore[index]
            ),
            "mismatch_final_harm_pct": float(gate["reasons"]["final_harm_vs_best_fixed_pct"]),  # type: ignore[index]
        },
        message=f"gate decision: {gate['decision']}",
        extra={"artifacts": results["artifacts"]},
    )
    print(json.dumps({"run_id": config.run_id, "results": str(results_path), "decision": gate["decision"]}, sort_keys=True))


if __name__ == "__main__":
    main()
