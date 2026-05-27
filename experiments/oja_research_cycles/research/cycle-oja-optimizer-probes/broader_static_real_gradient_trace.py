#!/usr/bin/env python3
"""Broader CPU-only real-gradient trace collector with exact lazy-SVD labels.

This C2 diagnostic trains a small CNN/MLP only to produce real gradient traces.
It is not an optimizer comparison and makes no convergence claim.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import resource
import time
from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_from_disk
from torch.utils.data import DataLoader, Dataset


SCHEMA = "ml-pytorch-experiment-v1"
WORKSPACE = Path("/workspace/research/cycle-oja-optimizer-probes")
MAIN_REPORT = Path("/workspace/reports/C2_optimizer_probes.md")
LOG_DIR = WORKSPACE / "logs"
LABEL_USE = "definite_use"
LABEL_AMBIGUOUS = "ambiguous"
LABEL_SKIP = "definite_skip"


@dataclass(frozen=True)
class Config:
    run_id: str
    dataset_path: str = "/data/vision/fashion_mnist"
    steps: int = 180
    batch_size: int = 64
    rank: int = 8
    svd_window: int = 32
    svd_period: int = 20
    energy_threshold: float = 0.85
    residual_threshold: float = 0.40
    kmax: int = 8
    rho: float = 0.04
    beta: float = 0.95
    oja_lr: float = 0.20
    optimizer: str = "adam"
    lr: float = 1.0e-3
    seed: int = 20260501
    dtype: str = "float32"
    max_wall_time_sec: float = 2700.0
    dataset_limit: int = 20000
    min_eligible_tensors: int = 6
    log_every: int = 25
    torch_num_threads: int = 4
    store_factors: bool = True


class JsonlLogger:
    def __init__(self, path: Path, run_id: str, config: Config) -> None:
        self.path = path
        self.run_id = run_id
        self.config = config
        path.parent.mkdir(parents=True, exist_ok=True)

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
            "schema": SCHEMA,
            "run_id": self.run_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": event,
            "phase": phase,
            "step": step,
            "epoch": None,
            "status": status,
            "message": message,
        }
        if metrics is not None:
            record["metrics"] = metrics
        if extra:
            record.update(extra)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")


class VisionDiskDataset(Dataset):
    def __init__(self, dataset_path: str, split: str, limit: int | None) -> None:
        self.dataset = load_from_disk(dataset_path)[split]
        if limit is not None:
            self.dataset = self.dataset.select(range(min(limit, len(self.dataset))))
        self.mean, self.std = self._normalization(dataset_path)

    @staticmethod
    def _normalization(dataset_path: str) -> tuple[float, float]:
        name = dataset_path.lower()
        if "fashion" in name:
            return 0.2860, 0.3530
        return 0.1307, 0.3081

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        item = self.dataset[index]
        image = item["image"].convert("L")
        pixels = torch.from_numpy(np.asarray(image, dtype=np.float32)).unsqueeze(0) / 255.0
        pixels = (pixels - self.mean) / self.std
        return pixels, int(item["label"])


class HybridCnnMlp(nn.Module):
    """Small model with seven eligible matrix-shaped weight tensors."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(8, 12, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(12, 16, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(16, 16, kernel_size=1)
        self.fc1 = nn.Linear(16 * 7 * 7, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x))
        x = F.max_pool2d(x, 2)
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


def utc_run_id(prefix: str) -> str:
    return f"{prefix}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"


def choose_dataset(default_path: str) -> str:
    path = Path(default_path)
    if path.exists():
        return default_path
    for candidate in ("/data/vision/fashion_mnist", "/data/vision/mnist"):
        if Path(candidate).exists():
            return candidate
    return default_path


def make_optimizer(model: nn.Module, config: Config) -> torch.optim.Optimizer:
    if config.optimizer == "sgd":
        return torch.optim.SGD(model.parameters(), lr=config.lr)
    if config.optimizer == "adam":
        return torch.optim.Adam(model.parameters(), lr=config.lr)
    raise ValueError(f"unsupported trace optimizer {config.optimizer!r}")


def matrix_gradient_vector(grad: torch.Tensor, mode: str) -> torch.Tensor:
    detached = grad.detach()
    if mode == "raw":
        return detached.flatten().to(dtype=torch.float32, device="cpu")
    if mode != "row_norm":
        raise ValueError(f"unknown trace mode {mode!r}")
    matrix = detached.reshape(detached.shape[0], -1).to(dtype=torch.float32, device="cpu")
    row_norm = matrix.norm(dim=1, keepdim=True).clamp_min(1.0e-12)
    return (matrix / row_norm).flatten()


def projector_overlap(a: torch.Tensor, b: torch.Tensor) -> float | None:
    if a.numel() == 0 or b.numel() == 0:
        return None
    rank = min(a.shape[1], b.shape[1])
    if rank <= 0:
        return None
    a_use = a[:, :rank]
    b_use = b[:, :rank]
    return float(((a_use.T @ b_use).square().sum() / rank).clamp(0.0, 1.0).item())


def projector_distance_from_overlap(overlap: float | None) -> float | None:
    if overlap is None:
        return None
    return math.sqrt(max(0.0, 1.0 - overlap))


def finite_mean(values: Iterable[float | None]) -> float | None:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return sum(vals) / len(vals) if vals else None


def useful_rank(values: Iterable[float], tail_energy: float, threshold: float) -> int:
    vals = [max(0.0, float(v)) for v in values if math.isfinite(float(v))]
    vals.sort(reverse=True)
    total = sum(vals) + max(0.0, float(tail_energy))
    if total <= 0.0:
        return len(vals) + 1
    running = 0.0
    for index, value in enumerate(vals, start=1):
        running += value
        if running / total >= threshold:
            return index
    return len(vals) + 1


def ternary_label(window_energy: float, current_energy: float, config: Config) -> str:
    signal = max(float(window_energy), float(current_energy))
    if signal >= config.energy_threshold:
        return LABEL_USE
    if (1.0 - signal) > config.residual_threshold:
        return LABEL_SKIP
    return LABEL_AMBIGUOUS


def balanced_accuracy(pred_use: list[bool], truth_use: list[bool]) -> dict[str, object]:
    if len(pred_use) != len(truth_use):
        raise ValueError("prediction and truth lengths differ")
    tp = sum(1 for p, t in zip(pred_use, truth_use) if p and t)
    tn = sum(1 for p, t in zip(pred_use, truth_use) if (not p) and (not t))
    fp = sum(1 for p, t in zip(pred_use, truth_use) if p and not t)
    fn = sum(1 for p, t in zip(pred_use, truth_use) if (not p) and t)
    pos = tp + fn
    neg = tn + fp
    tpr = tp / pos if pos else None
    tnr = tn / neg if neg else None
    if tpr is None and tnr is None:
        score = None
    elif tpr is None:
        score = tnr
    elif tnr is None:
        score = tpr
    else:
        score = 0.5 * (tpr + tnr)
    return {
        "balanced_accuracy": score,
        "tp": tp,
        "tn": tn,
        "false_use": fp,
        "false_skip": fn,
        "positive_count": pos,
        "negative_count": neg,
        "n": len(pred_use),
    }


def rankdata(values: list[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(indexed):
        end = start + 1
        while end < len(indexed) and indexed[end][1] == indexed[start][1]:
            end += 1
        avg = (start + 1 + end) / 2.0
        for j in range(start, end):
            ranks[indexed[j][0]] = avg
        start = end
    return ranks


def spearman(a: Iterable[float | None], b: Iterable[float | None]) -> float | None:
    pairs = [
        (float(x), float(y))
        for x, y in zip(a, b)
        if x is not None and y is not None and math.isfinite(float(x)) and math.isfinite(float(y))
    ]
    if len(pairs) < 3:
        return None
    av = [p[0] for p in pairs]
    bv = [p[1] for p in pairs]
    if len(set(av)) < 2 or len(set(bv)) < 2:
        return None
    ar = rankdata(av)
    br = rankdata(bv)
    am = sum(ar) / len(ar)
    bm = sum(br) / len(br)
    num = sum((x - am) * (y - bm) for x, y in zip(ar, br))
    den_a = math.sqrt(sum((x - am) ** 2 for x in ar))
    den_b = math.sqrt(sum((y - bm) ** 2 for y in br))
    if den_a <= 0.0 or den_b <= 0.0:
        return None
    return num / (den_a * den_b)


def fmt(value: object, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return str(value)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return "n/a"
    return f"{number:.{digits}g}"


class OjaSvdTraceState:
    def __init__(self, dim: int, rank: int, seed: int, config: Config) -> None:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        init = torch.randn(dim, rank, generator=gen, dtype=torch.float32)
        self.vectors, _ = torch.linalg.qr(init, mode="reduced")
        self.eigenvalues = torch.zeros(rank, dtype=torch.float32)
        self.tail_energy = torch.tensor(0.0, dtype=torch.float32)
        self.grad_window: deque[torch.Tensor] = deque(maxlen=config.svd_window)
        self.steps = 0
        self.oja_wall_sec = 0.0
        self.svd_wall_sec = 0.0
        self.snapshots: list[dict[str, object]] = []
        self.factor_records: list[dict[str, object]] = []
        self.previous_svd_basis: torch.Tensor | None = None
        self.reference_svd_basis: torch.Tensor | None = None

    def corrected_eigenvalues(self, beta: float) -> torch.Tensor:
        correction = 1.0 - beta ** max(self.steps, 1)
        return self.eigenvalues / max(correction, 1.0e-12)

    def corrected_tail_energy(self, beta: float) -> torch.Tensor:
        correction = 1.0 - beta ** max(self.steps, 1)
        return self.tail_energy / max(correction, 1.0e-12)

    def update(self, grad: torch.Tensor, config: Config) -> tuple[float, float]:
        start = time.perf_counter()
        grad = grad.to(dtype=torch.float32, device="cpu")
        with torch.no_grad():
            norm_sq = grad.square().sum().clamp_min(1.0e-12)
            coeff = self.vectors.T @ grad
            projected = self.vectors @ coeff
            residual_vec = grad - projected
            captured = float((coeff.square().sum() / norm_sq).clamp(0.0, 1.0).item())
            residual = float(max(0.0, 1.0 - captured))
            self.steps += 1
            self.eigenvalues.mul_(config.beta).add_(coeff.square(), alpha=1.0 - config.beta)
            self.tail_energy.mul_(config.beta).add_(residual_vec.square().sum(), alpha=1.0 - config.beta)
            candidate = self.vectors + config.oja_lr * torch.outer(grad, coeff) / norm_sq
            self.vectors, _ = torch.linalg.qr(candidate, mode="reduced")
            self.grad_window.append(grad.clone())
        self.oja_wall_sec += time.perf_counter() - start
        return residual, captured

    def maybe_snapshot(self, step: int, tensor_name: str, mode: str, config: Config) -> dict[str, object] | None:
        if len(self.grad_window) < max(config.rank + 1, 2):
            return None
        if step % config.svd_period != 0 and step != config.steps:
            return None
        start = time.perf_counter()
        with torch.no_grad():
            gradients = torch.stack(tuple(self.grad_window), dim=0)
            svd_basis, svd_values, total_energy, all_svd_values = svd_basis_from_window(gradients, config.rank)
            current = gradients[-1]
            current_norm = current.square().sum().clamp_min(1.0e-12)
            svd_current = captured_energy(svd_basis, current)
            svd_window = float((svd_values.sum() / total_energy).clamp(0.0, 1.0).item())

            oja_values = self.corrected_eigenvalues(config.beta)
            oja_tail = self.corrected_tail_energy(config.beta)
            oja_total = (oja_values.sum() + oja_tail).clamp_min(1.0e-12)
            oja_window = float((oja_values.sum() / oja_total).clamp(0.0, 1.0).item())
            oja_current = captured_energy(self.vectors, current)

            oja_rank85 = useful_rank(oja_values.tolist(), float(oja_tail.item()), config.energy_threshold)
            svd_rank85 = useful_rank(all_svd_values.tolist(), 0.0, config.energy_threshold)
            oja_rank90 = useful_rank(oja_values.tolist(), float(oja_tail.item()), 0.90)
            svd_rank90 = useful_rank(all_svd_values.tolist(), 0.0, 0.90)
            oja_label = ternary_label(oja_window, oja_current, config)
            svd_label = ternary_label(svd_window, svd_current, config)

            adjacent_overlap = projector_overlap(svd_basis, self.previous_svd_basis) if self.previous_svd_basis is not None else None
            adjacent_distance = projector_distance_from_overlap(adjacent_overlap)
            if self.reference_svd_basis is None:
                reference_overlap = None
                reference_distance = None
                mandatory_refresh = True
                self.reference_svd_basis = svd_basis.clone()
            else:
                reference_overlap = projector_overlap(svd_basis, self.reference_svd_basis)
                reference_distance = projector_distance_from_overlap(reference_overlap)
                mandatory_refresh = bool(reference_distance is not None and reference_distance > config.rho)
                if mandatory_refresh:
                    self.reference_svd_basis = svd_basis.clone()
            self.previous_svd_basis = svd_basis.clone()

            oja_svd_overlap = projector_overlap(self.vectors, svd_basis)
            snapshot = {
                "step": step,
                "tensor": tensor_name,
                "mode": mode,
                "dim": int(current.numel()),
                "current_norm_sq": float(current_norm.item()),
                "svd_window_topk_energy": svd_window,
                "svd_current_captured_energy": svd_current,
                "svd_residual_fraction": float(max(0.0, 1.0 - max(svd_window, svd_current))),
                "svd_useful_rank85": int(svd_rank85),
                "svd_rank90": int(svd_rank90),
                "svd_label": svd_label,
                "oja_window_topk_energy": oja_window,
                "oja_current_captured_energy": oja_current,
                "oja_residual_fraction": float(max(0.0, 1.0 - max(oja_window, oja_current))),
                "oja_useful_rank85": int(oja_rank85),
                "oja_rank90": int(oja_rank90),
                "oja_label": oja_label,
                "energy_abs_error": abs(oja_window - svd_window),
                "current_energy_abs_error": abs(oja_current - svd_current),
                "rank_mae": abs(int(oja_rank85) - int(svd_rank85)),
                "false_use": oja_label == LABEL_USE and svd_label == LABEL_SKIP,
                "false_skip": oja_label == LABEL_SKIP and svd_label == LABEL_USE,
                "oja_svd_projector_overlap": oja_svd_overlap,
                "oja_svd_projector_distance": projector_distance_from_overlap(oja_svd_overlap),
                "adjacent_svd_projector_overlap": adjacent_overlap,
                "adjacent_svd_projector_distance": adjacent_distance,
                "reference_svd_projector_overlap": reference_overlap,
                "reference_svd_projector_distance": reference_distance,
                "lazy_mandatory_refresh": mandatory_refresh,
                "lazy_safe_skip": not mandatory_refresh,
                "svd_eigenvalues_topk": [float(v) for v in svd_values[: config.rank].tolist()],
                "oja_eigenvalues_topk": [float(v) for v in oja_values[: config.rank].tolist()],
            }
            self.snapshots.append(snapshot)
            self.factor_records.append(
                {
                    "step": step,
                    "svd_basis": svd_basis.to(dtype=torch.float32),
                    "svd_eigenvalues": svd_values.to(dtype=torch.float32),
                    "oja_basis": self.vectors.to(dtype=torch.float32).clone(),
                    "oja_eigenvalues": oja_values.to(dtype=torch.float32),
                }
            )
        self.svd_wall_sec += time.perf_counter() - start
        return snapshot


def svd_basis_from_window(gradients: torch.Tensor, rank: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n = gradients.shape[0]
    gram = gradients @ gradients.T
    evals, evecs = torch.linalg.eigh(gram)
    order = torch.argsort(evals, descending=True)
    evals = evals[order].clamp_min(0.0)
    evecs = evecs[:, order]
    positive = evals > 1.0e-12
    keep = min(rank, int(positive.sum().item()))
    dim = gradients.shape[1]
    if keep == 0:
        basis = torch.empty(dim, 0, dtype=torch.float32)
        values = torch.empty(0, dtype=torch.float32)
    else:
        singular = evals[:keep].sqrt().clamp_min(1.0e-12)
        basis = gradients.T @ (evecs[:, :keep] / singular.unsqueeze(0))
        basis, _ = torch.linalg.qr(basis, mode="reduced")
        values = evals[:keep] / max(n, 1)
    all_values = evals / max(n, 1)
    total = gradients.square().sum(dim=1).mean().clamp_min(1.0e-12)
    return basis, values, total, all_values


def captured_energy(basis: torch.Tensor, vector: torch.Tensor) -> float:
    if basis.numel() == 0:
        return 0.0
    norm = vector.square().sum().clamp_min(1.0e-12)
    coeff = basis.T @ vector
    return float((coeff.square().sum() / norm).clamp(0.0, 1.0).item())


def summarize_labels(rows: list[dict[str, object]]) -> dict[str, object]:
    definite = [row for row in rows if row["svd_label"] != LABEL_AMBIGUOUS]
    pred_use = [row["oja_label"] == LABEL_USE for row in definite]
    truth_use = [row["svd_label"] == LABEL_USE for row in definite]
    ba = balanced_accuracy(pred_use, truth_use)
    false_use = sum(1 for row in rows if row["false_use"])
    false_skip = sum(1 for row in rows if row["false_skip"])
    return {
        "ternary_counts": {
            "oja": dict(label_counts(str(row["oja_label"]) for row in rows)),
            "svd": dict(label_counts(str(row["svd_label"]) for row in rows)),
        },
        "balanced_accuracy_definite": ba,
        "false_use": false_use,
        "false_skip": false_skip,
        "false_use_rate": false_use / len(rows) if rows else None,
        "false_skip_rate": false_skip / len(rows) if rows else None,
        "rank_mae": finite_mean(float(row["rank_mae"]) for row in rows),
        "energy_error": finite_mean(float(row["energy_abs_error"]) for row in rows),
        "current_energy_error": finite_mean(float(row["current_energy_abs_error"]) for row in rows),
        "spearman_r90": spearman([float(row["oja_rank90"]) for row in rows], [float(row["svd_rank90"]) for row in rows]),
        "spearman_residual": spearman(
            [float(row["oja_residual_fraction"]) for row in rows],
            [float(row["svd_residual_fraction"]) for row in rows],
        ),
    }


def label_counts(labels: Iterable[str]) -> dict[str, int]:
    counts = {LABEL_USE: 0, LABEL_AMBIGUOUS: 0, LABEL_SKIP: 0}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    return counts


def lazy_metrics(rows: list[dict[str, object]], seed: int) -> dict[str, object]:
    truth = [bool(row["lazy_mandatory_refresh"]) for row in rows]
    candidate = [row["oja_label"] == LABEL_USE for row in rows]
    rng = random.Random(seed)
    same_rate = sum(candidate) / len(candidate) if candidate else 0.0
    random_pred = [rng.random() < same_rate for _ in candidate]
    adjacent_dist = [row.get("adjacent_svd_projector_distance") for row in rows]
    reference_dist = [row.get("reference_svd_projector_distance") for row in rows]
    return {
        "mandatory_refresh_count": sum(truth),
        "safe_skip_count": len(truth) - sum(truth),
        "mandatory_refresh_rate": sum(truth) / len(truth) if truth else None,
        "candidate_refresh_rate": sum(candidate) / len(candidate) if candidate else None,
        "candidate_oja_definite_use": balanced_accuracy(candidate, truth),
        "always_skip": balanced_accuracy([False] * len(truth), truth),
        "always_use": balanced_accuracy([True] * len(truth), truth),
        "random_same_rate": balanced_accuracy(random_pred, truth),
        "mean_adjacent_projector_distance": finite_mean(float(v) for v in adjacent_dist if v is not None),
        "mean_reference_projector_distance": finite_mean(float(v) for v in reference_dist if v is not None),
        "max_reference_projector_distance": max([float(v) for v in reference_dist if v is not None], default=None),
    }


def aggregate_metrics(snapshots: dict[str, list[dict[str, object]]], states: dict[str, OjaSvdTraceState], config: Config) -> dict[str, object]:
    per_key: dict[str, object] = {}
    by_mode: dict[str, list[dict[str, object]]] = defaultdict(list)
    all_rows: list[dict[str, object]] = []
    for key, rows in snapshots.items():
        tensor, mode = key.split("|", 1)
        all_rows.extend(rows)
        by_mode[mode].extend(rows)
        state = states[key]
        per_key[key] = {
            "tensor": tensor,
            "mode": mode,
            "snapshots": len(rows),
            "label_metrics": summarize_labels(rows),
            "lazy_svd_metrics": lazy_metrics(rows, config.seed + len(key)),
            "mean_oja_svd_projector_distance": finite_mean(
                float(row["oja_svd_projector_distance"]) for row in rows if row.get("oja_svd_projector_distance") is not None
            ),
            "oja_update_wall_sec": state.oja_wall_sec,
            "svd_snapshot_wall_sec": state.svd_wall_sec,
            "dim": rows[0]["dim"] if rows else None,
        }
    mode_summary = {
        mode: {
            "snapshots": len(rows),
            "label_metrics": summarize_labels(rows),
            "lazy_svd_metrics": lazy_metrics(rows, config.seed + len(mode) * 97),
        }
        for mode, rows in sorted(by_mode.items())
    }
    overall = {
        "snapshots": len(all_rows),
        "label_metrics": summarize_labels(all_rows),
        "lazy_svd_metrics": lazy_metrics(all_rows, config.seed + 911),
    }
    return {"overall": overall, "by_mode": mode_summary, "per_key": per_key}


def choose_gate(summary: dict[str, object], eligible_count: int, config: Config, stopped_for_budget: bool) -> dict[str, object]:
    overall = summary["overall"]
    labels = overall["label_metrics"]
    lazy = overall["lazy_svd_metrics"]
    ba = labels["balanced_accuracy_definite"]["balanced_accuracy"]
    lazy_ba = lazy["candidate_oja_definite_use"]["balanced_accuracy"]
    reasons: list[str] = []
    if eligible_count < config.min_eligible_tensors:
        reasons.append(f"eligible matrix tensor count {eligible_count} < required {config.min_eligible_tensors}")
    if ba is None or ba < 0.80:
        reasons.append(f"overall definite-label balanced accuracy {ba} < 0.80")
    if lazy_ba is None or lazy_ba < 0.80:
        reasons.append(f"lazy-SVD mandatory-refresh balanced accuracy {lazy_ba} < 0.80")
    if stopped_for_budget:
        reasons.append("run stopped early on wall-time budget")
    pass_gate = not reasons
    return {
        "broader_trace_gate_pass": pass_gate,
        "recommendation": "promote_to_critic_review" if pass_gate else "stop_or_revise_static_trace_diagnostic",
        "reasons": reasons if reasons else ["broader trace met layer-count, definite-label, and lazy-SVD balanced-accuracy gates"],
    }


def run(config: Config, *, write_report: bool, append_main_report: bool) -> dict[str, object]:
    if torch.cuda.is_available():
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    torch.set_num_threads(max(1, config.torch_num_threads))
    torch.manual_seed(config.seed)
    np.random.seed(config.seed % (2**32))
    random.seed(config.seed)
    dtype = getattr(torch, config.dtype)
    device = torch.device("cpu")

    dataset_path = choose_dataset(config.dataset_path)
    if dataset_path != config.dataset_path:
        config = Config(**{**asdict(config), "dataset_path": dataset_path})

    log_path = LOG_DIR / f"C2_{config.run_id}.jsonl"
    metrics_path = WORKSPACE / f"{config.run_id}_metrics.json"
    factors_path = WORKSPACE / f"{config.run_id}_factors.pt"
    report_path = WORKSPACE / f"{config.run_id}_report.md"
    logger = JsonlLogger(log_path, config.run_id, config)

    dataset = VisionDiskDataset(config.dataset_path, "train", config.dataset_limit)
    generator = torch.Generator().manual_seed(config.seed)
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, num_workers=0, generator=generator)
    data_iter = iter(loader)
    model = HybridCnnMlp().to(device=device, dtype=dtype)
    optimizer = make_optimizer(model, config)
    named_params = dict(model.named_parameters())
    eligible = {
        name: param
        for name, param in named_params.items()
        if param.ndim >= 2 and param.numel() > config.rank and param.requires_grad
    }
    states: dict[str, OjaSvdTraceState] = {}
    for idx, (name, param) in enumerate(eligible.items()):
        for mode in ("raw", "row_norm"):
            states[f"{name}|{mode}"] = OjaSvdTraceState(int(param.numel()), config.rank, config.seed + 1009 * idx + len(mode), config)

    logger.emit(
        "run_start",
        "setup",
        0,
        "starting",
        message="broader static real-gradient trace diagnostic; optimizer is gradient source only",
        extra={
            "config": {
                **asdict(config),
                "device": "cpu",
                "python": platform.python_version(),
                "torch": torch.__version__,
                "cuda_available": torch.cuda.is_available(),
                "eligible_tensors": list(eligible.keys()),
            }
        },
    )

    losses: list[float] = []
    snapshots: dict[str, list[dict[str, object]]] = {key: [] for key in states}
    start = time.perf_counter()
    steps_completed = 0
    nonfinite = False
    stopped_for_budget = False

    for step in range(1, config.steps + 1):
        elapsed = time.perf_counter() - start
        if elapsed > config.max_wall_time_sec:
            stopped_for_budget = True
            logger.emit("warning", "train", step, "warning", metrics={"elapsed_sec": elapsed}, message="wall-time budget reached")
            break
        try:
            images, labels = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            images, labels = next(data_iter)

        images = images.to(device=device, dtype=dtype)
        labels = labels.to(device=device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = F.cross_entropy(logits, labels)
        if not torch.isfinite(loss):
            nonfinite = True
            logger.emit("warning", "train", step, "warning", metrics={"loss": float(loss.item())}, message="nonfinite loss")
            break
        loss.backward()

        step_snapshot_count = 0
        for name, param in eligible.items():
            if param.grad is None:
                continue
            for mode in ("raw", "row_norm"):
                key = f"{name}|{mode}"
                grad_vec = matrix_gradient_vector(param.grad, mode)
                residual, captured = states[key].update(grad_vec, config)
                snapshot = states[key].maybe_snapshot(step, name, mode, config)
                if snapshot is not None:
                    snapshots[key].append(snapshot)
                    step_snapshot_count += 1
                    logger.emit(
                        "eval",
                        "eval",
                        step,
                        "ok",
                        metrics={
                            "oja_residual_fraction": float(snapshot["oja_residual_fraction"]),
                            "svd_residual_fraction": float(snapshot["svd_residual_fraction"]),
                            "energy_abs_error": float(snapshot["energy_abs_error"]),
                            "lazy_mandatory_refresh": int(bool(snapshot["lazy_mandatory_refresh"])),
                            "reference_projector_distance": snapshot["reference_svd_projector_distance"],
                        },
                        message=f"SVD snapshot tensor={name} mode={mode}",
                        extra={"tensor": name, "mode": mode, "oja_label": snapshot["oja_label"], "svd_label": snapshot["svd_label"]},
                    )
                if step % config.log_every == 0 or step == 1:
                    logger.emit(
                        "train_step",
                        "train",
                        step,
                        "running",
                        metrics={"loss": float(loss.item()), "captured": captured, "residual": residual},
                        message=f"gradient trace tensor={name} mode={mode}",
                        extra={"tensor": name, "mode": mode},
                    )

        optimizer.step()
        losses.append(float(loss.detach().cpu().item()))
        steps_completed = step
        if step % config.log_every == 0 or step == 1 or step == config.steps or step_snapshot_count:
            logger.emit(
                "heartbeat",
                "train",
                step,
                "running",
                metrics={"loss": float(loss.item()), "elapsed_sec": time.perf_counter() - start, "snapshots": step_snapshot_count},
                message="broader static trace progressing",
            )

    wall_time = time.perf_counter() - start
    aggregate = aggregate_metrics(snapshots, states, config)
    gate = choose_gate(aggregate, len(eligible), config, stopped_for_budget)
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    factor_summary: dict[str, object] | None = None
    if config.store_factors:
        factor_payload = {
            "schema": "C2-broader-static-real-gradient-factors-v1",
            "run_id": config.run_id,
            "config": asdict(config),
            "note": "Contains compact top-k SVD and Oja bases/eigenvalues only; no raw gradient windows are stored.",
            "factors": {key: state.factor_records for key, state in states.items()},
        }
        torch.save(factor_payload, factors_path)
        factor_summary = {
            "path": str(factors_path),
            "bytes": factors_path.stat().st_size,
            "contains_raw_gradients": False,
            "contains_svd_bases": True,
            "contains_oja_bases": True,
        }

    output: dict[str, object] = {
        "schema": SCHEMA,
        "run_id": config.run_id,
        "config": asdict(config),
        "log_path": str(log_path),
        "metrics_path": str(metrics_path),
        "report_path": str(report_path),
        "factor_artifact": factor_summary,
        "summary": {
            "decision": gate,
            "dataset_path": config.dataset_path,
            "device": "cpu",
            "cpu_only": True,
            "steps_completed": steps_completed,
            "wall_time_sec": wall_time,
            "loss_initial": losses[0] if losses else None,
            "loss_final": losses[-1] if losses else None,
            "loss_mean": finite_mean(losses),
            "eligible_tensor_count": len(eligible),
            "eligible_tensors": list(eligible.keys()),
            "min_eligible_tensors": config.min_eligible_tensors,
            "snapshot_count": sum(len(rows) for rows in snapshots.values()),
            "stopped_for_budget": stopped_for_budget,
            "nonfinite": nonfinite,
            "peak_rss_mb": rss_mb,
            "total_oja_update_wall_sec": sum(state.oja_wall_sec for state in states.values()),
            "total_svd_snapshot_wall_sec": sum(state.svd_wall_sec for state in states.values()),
        },
        "metrics": aggregate,
        "snapshots": snapshots,
    }
    metrics_path.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if write_report:
        report_path.write_text(render_report(output), encoding="utf-8")
        if append_main_report:
            append_update(output)

    logger.emit(
        "run_end",
        "done",
        steps_completed,
        "completed" if not (stopped_for_budget or nonfinite) else "stopped",
        metrics={"wall_time_sec": wall_time, "optimizer_steps": steps_completed, "peak_rss_mb": rss_mb},
        message="broader static real-gradient trace complete",
        extra={"artifacts": {"metrics": str(metrics_path), "report": str(report_path), "factors": str(factors_path) if config.store_factors else None}},
    )
    return output


def render_report(output: dict[str, object]) -> str:
    config = Config(**output["config"])
    summary = output["summary"]
    decision = summary["decision"]
    metrics = output["metrics"]
    overall_labels = metrics["overall"]["label_metrics"]
    overall_lazy = metrics["overall"]["lazy_svd_metrics"]
    lines = [
        f"# C2 Broader Static Real-Gradient Trace: `{config.run_id}`",
        "",
        "## Summary",
        "",
        "This CPU-only diagnostic trained a small CNN/MLP only to collect real gradient traces. Adam/SGD was used only as the gradient source; no Oja optimizer training or convergence comparison is claimed.",
        "",
        f"Broader-trace gate pass: **{decision['broader_trace_gate_pass']}**. " + "; ".join(decision["reasons"]),
        "",
        "## Method",
        "",
        f"- Dataset: `{config.dataset_path}` train split, read-only under `/data`.",
        "- Model: four convolution weights plus three linear weights, giving seven eligible matrix tensors.",
        f"- Trace optimizer: `{config.optimizer}`, lr `{config.lr}`; optimizer is logging-only gradient source.",
        f"- Device: `cpu`; steps `{summary['steps_completed']}` / `{config.steps}`; batch size `{config.batch_size}`.",
        f"- C3 defaults/config: energy `{config.energy_threshold}`, residual `{config.residual_threshold}`, kmax `{config.kmax}`, rho `{config.rho}`, beta `{config.beta}`.",
        f"- SVD windows: rolling window `{config.svd_window}`, period `{config.svd_period}`, rank `{config.rank}`.",
        "- Modes: raw flattened gradients and row-normalized gradients for each eligible matrix tensor.",
        f"- Log: `{output['log_path']}`",
        f"- Metrics JSON: `{output['metrics_path']}`",
        f"- Factor artifact: `{output['factor_artifact']['path'] if output.get('factor_artifact') else 'not written'}`",
        "",
        "## Aggregate Metrics",
        "",
        "| Scope | Snapshots | Definite-label bal. acc. | False-use | False-skip | Rank MAE | Energy err. | Spearman r90 | Lazy bal. acc. | Lazy false-use | Lazy false-skip | Mandatory refresh |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        aggregate_row("overall", metrics["overall"]),
    ]
    for mode, item in metrics["by_mode"].items():
        lines.append(aggregate_row(mode, item))
    lines.extend(
        [
            "",
            "## Per Tensor And Mode",
            "",
            "| Tensor | Mode | Snapshots | Definite-label bal. acc. | False-use | False-skip | Rank MAE | Energy err. | Spearman r90 | Lazy bal. acc. | Mandatory refresh | Oja/SVD dist. | Oja wall (s) | SVD wall (s) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for key, item in sorted(metrics["per_key"].items()):
        label = item["label_metrics"]
        lazy = item["lazy_svd_metrics"]
        ba = label["balanced_accuracy_definite"]
        lazy_ba = lazy["candidate_oja_definite_use"]
        lines.append(
            "| "
            + " | ".join(
                [
                    str(item["tensor"]),
                    str(item["mode"]),
                    str(item["snapshots"]),
                    fmt(ba["balanced_accuracy"]),
                    str(label["false_use"]),
                    str(label["false_skip"]),
                    fmt(label["rank_mae"]),
                    fmt(label["energy_error"]),
                    fmt(label["spearman_r90"]),
                    fmt(lazy_ba["balanced_accuracy"]),
                    str(lazy["mandatory_refresh_count"]),
                    fmt(item["mean_oja_svd_projector_distance"]),
                    fmt(item["oja_update_wall_sec"]),
                    fmt(item["svd_snapshot_wall_sec"]),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Lazy-SVD Exactness",
            "",
            "The factor artifact stores top-k SVD and Oja bases/eigenvalues per snapshot, not raw gradient windows. Adjacent and reference SVD projector similarities in the JSON are computed exactly from those SVD bases.",
            "",
            "## Baselines",
            "",
            f"- Overall always-skip lazy balanced accuracy: `{fmt(overall_lazy['always_skip']['balanced_accuracy'])}`.",
            f"- Overall always-use lazy balanced accuracy: `{fmt(overall_lazy['always_use']['balanced_accuracy'])}`.",
            f"- Overall random same-rate lazy balanced accuracy: `{fmt(overall_lazy['random_same_rate']['balanced_accuracy'])}`.",
            "",
            "## Runtime And Artifact Size",
            "",
            f"- Wall time: `{fmt(summary['wall_time_sec'])}` sec; stopped for budget: `{summary['stopped_for_budget']}`.",
            f"- Peak RSS: `{fmt(summary['peak_rss_mb'])}` MB.",
            f"- Metrics JSON size: `{Path(output['metrics_path']).stat().st_size}` bytes.",
            f"- Factor artifact size: `{output['factor_artifact']['bytes'] if output.get('factor_artifact') else 0}` bytes.",
            f"- Eligible tensor minimum met: `{summary['eligible_tensor_count'] >= summary['min_eligible_tensors']}` ({summary['eligible_tensor_count']} / {summary['min_eligible_tensors']}).",
            "",
            "## Next Gate Recommendation",
            "",
            f"**{decision['recommendation']}**: " + "; ".join(decision["reasons"]),
            "",
        ]
    )
    _ = overall_labels
    return "\n".join(lines)


def aggregate_row(name: str, item: dict[str, object]) -> str:
    label = item["label_metrics"]
    lazy = item["lazy_svd_metrics"]
    ba = label["balanced_accuracy_definite"]
    lazy_ba = lazy["candidate_oja_definite_use"]
    return (
        "| "
        + " | ".join(
            [
                name,
                str(item["snapshots"]),
                fmt(ba["balanced_accuracy"]),
                str(label["false_use"]),
                str(label["false_skip"]),
                fmt(label["rank_mae"]),
                fmt(label["energy_error"]),
                fmt(label["spearman_r90"]),
                fmt(lazy_ba["balanced_accuracy"]),
                str(lazy_ba["false_use"]),
                str(lazy_ba["false_skip"]),
                str(lazy["mandatory_refresh_count"]),
            ]
        )
        + " |"
    )


def append_update(output: dict[str, object]) -> None:
    summary = output["summary"]
    decision = summary["decision"]
    with MAIN_REPORT.open("a", encoding="utf-8") as f:
        f.write("\n\n")
        f.write(f"## C2 Broader Static Real-Gradient Trace Update: {output['run_id']}\n\n")
        f.write(f"- Report: `{output['report_path']}`\n")
        f.write(f"- Metrics: `{output['metrics_path']}`\n")
        if output.get("factor_artifact"):
            f.write(f"- Factors: `{output['factor_artifact']['path']}`\n")
        f.write(f"- Gate pass: `{decision['broader_trace_gate_pass']}`; recommendation: `{decision['recommendation']}`\n")
        f.write(f"- Key result: {'; '.join(decision['reasons'])}\n")
        f.write(f"- Eligible tensors: `{summary['eligible_tensor_count']}` / `{summary['min_eligible_tensors']}`; CPU-only: `{summary['cpu_only']}`; wall time: `{fmt(summary['wall_time_sec'])}` sec.\n")


def run_self_test() -> None:
    config = Config(run_id="selftest", steps=20, svd_window=10, svd_period=5, rank=3, kmax=3, store_factors=False)
    state = OjaSvdTraceState(20, 3, 123, config)
    torch.manual_seed(123)
    basis, _ = torch.linalg.qr(torch.randn(20, 3), mode="reduced")
    for step in range(1, 21):
        grad = basis @ torch.randn(3) + 0.01 * torch.randn(20)
        state.update(grad, config)
        state.maybe_snapshot(step, "synthetic.weight", "raw", config)
    if len(state.snapshots) < 2:
        raise AssertionError("expected multiple snapshots")
    if state.snapshots[-1]["svd_window_topk_energy"] < 0.95:
        raise AssertionError("self-test low-rank window energy unexpectedly low")
    if state.snapshots[-1]["adjacent_svd_projector_distance"] is None:
        raise AssertionError("self-test expected adjacent SVD projector distance")
    print("self-test passed")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=utc_run_id("C2_broader_static_real_gradient_trace"))
    parser.add_argument("--dataset-path", default="/data/vision/fashion_mnist")
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--svd-window", type=int, default=32)
    parser.add_argument("--svd-period", type=int, default=20)
    parser.add_argument("--energy-threshold", type=float, default=0.85)
    parser.add_argument("--residual-threshold", type=float, default=0.40)
    parser.add_argument("--kmax", type=int, default=8)
    parser.add_argument("--rho", type=float, default=0.04)
    parser.add_argument("--beta", type=float, default=0.95)
    parser.add_argument("--oja-lr", type=float, default=0.20)
    parser.add_argument("--optimizer", choices=("adam", "sgd"), default="adam")
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--seed", type=int, default=20260501)
    parser.add_argument("--dtype", default="float32")
    parser.add_argument("--max-wall-time-sec", type=float, default=2700.0)
    parser.add_argument("--dataset-limit", type=int, default=20000)
    parser.add_argument("--min-eligible-tensors", type=int, default=6)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--torch-num-threads", type=int, default=4)
    parser.add_argument("--no-store-factors", action="store_true")
    parser.add_argument("--write-report", action="store_true")
    parser.add_argument("--append-main-report", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.self_test:
        run_self_test()
        return
    config = Config(
        run_id=args.run_id,
        dataset_path=args.dataset_path,
        steps=args.steps,
        batch_size=args.batch_size,
        rank=args.rank,
        svd_window=args.svd_window,
        svd_period=args.svd_period,
        energy_threshold=args.energy_threshold,
        residual_threshold=args.residual_threshold,
        kmax=args.kmax,
        rho=args.rho,
        beta=args.beta,
        oja_lr=args.oja_lr,
        optimizer=args.optimizer,
        lr=args.lr,
        seed=args.seed,
        dtype=args.dtype,
        max_wall_time_sec=args.max_wall_time_sec,
        dataset_limit=args.dataset_limit,
        min_eligible_tensors=args.min_eligible_tensors,
        log_every=args.log_every,
        torch_num_threads=args.torch_num_threads,
        store_factors=not args.no_store_factors,
    )
    output = run(config, write_report=args.write_report, append_main_report=args.append_main_report)
    print(json.dumps({"run_id": output["run_id"], "summary": output["summary"], "metrics_path": output["metrics_path"], "report_path": output["report_path"]}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
