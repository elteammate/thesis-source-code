#!/usr/bin/env python3
"""C69 no-training row/column matrix-normalization diagnostic.

This probe computes matrix-gradient geometry on freshly sampled minibatches and
constructs update-direction proxies only. It performs no optimizer step and
does not mutate model parameters after initialization.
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


SCHEMA = "ml-pytorch-experiment-v1"
SOURCE = "C69"
EPS = 1.0e-12
TASKS = ("sklearn_digits10", "sklearn_digits_evenodd")
METHODS = (
    "row_only_norm_proxy",
    "column_only_norm_proxy",
    "row_column_norm_proxy",
    "scalar_norm_control",
    "adamw_first_step_proxy_control",
    "gradient_centralization_control",
    "trust_ratio_layerwise_control",
)
CONTROL_METHODS = (
    "scalar_norm_control",
    "adamw_first_step_proxy_control",
    "gradient_centralization_control",
    "trust_ratio_layerwise_control",
)
ROWCOL_METHODS = (
    "row_only_norm_proxy",
    "column_only_norm_proxy",
    "row_column_norm_proxy",
)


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
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        val = float(value)
        return val if math.isfinite(val) else None
    return value


class JsonlLogger:
    def __init__(self, path: Path, run_id: str) -> None:
        self.path = path
        self.run_id = run_id
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            self.path.unlink()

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
class TaskData:
    name: str
    architecture: str
    x: torch.Tensor
    y: torch.Tensor
    classes: int
    source: str


@dataclass(frozen=True)
class Config:
    tasks: tuple[str, ...]
    widths: tuple[int, ...]
    seeds: tuple[int, ...]
    batches_per_seed: int
    batch_size: int
    torch_threads: int
    output_dir: Path
    report_path: Path
    run_id: str
    rowcol_iters: int


class TinyMLP(nn.Module):
    def __init__(self, in_dim: int, width: int, classes: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, width)
        self.fc2 = nn.Linear(width, width)
        self.fc3 = nn.Linear(width, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.view(x.shape[0], -1)
        h = F.gelu(self.fc1(h))
        h = F.gelu(self.fc2(h))
        return self.fc3(h)


def parse_csv_ints(text: str) -> tuple[int, ...]:
    vals = tuple(int(part.strip()) for part in text.split(",") if part.strip())
    if not vals:
        raise ValueError("expected at least one integer")
    return vals


def parse_csv_tasks(text: str) -> tuple[str, ...]:
    vals = tuple(part.strip() for part in text.split(",") if part.strip())
    unknown = sorted(set(vals) - set(TASKS))
    if unknown:
        raise ValueError(f"unknown tasks: {unknown}")
    if not vals:
        raise ValueError("expected at least one task")
    return vals


def set_deterministic(seed: int, torch_threads: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(torch_threads)
    torch.use_deterministic_algorithms(True, warn_only=True)


def load_task(name: str) -> TaskData:
    digits = load_digits()
    x = torch.tensor(digits.data, dtype=torch.float32).div(16.0)
    labels = np.asarray(digits.target, dtype=np.int64)
    if name == "sklearn_digits10":
        y = torch.tensor(labels, dtype=torch.long)
        classes = 10
    elif name == "sklearn_digits_evenodd":
        y = torch.tensor(labels % 2, dtype=torch.long)
        classes = 2
    else:
        raise ValueError(f"unknown task: {name}")
    return TaskData(name, "tiny_mlp_digits", x, y, classes, "sklearn.datasets.load_digits")


def finite_mean(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.mean(vals)) if vals else float("nan")


def finite_std(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.std(vals)) if vals else float("nan")


def percentile(values: torch.Tensor, q: float) -> float:
    flat = values.detach().float().flatten()
    if flat.numel() == 0:
        return float("nan")
    return float(torch.quantile(flat.cpu(), q / 100.0).item())


def dispersion_stats(values: torch.Tensor, prefix: str) -> dict[str, float]:
    flat = values.detach().float().flatten().cpu()
    mean = float(flat.mean().item()) if flat.numel() else float("nan")
    std = float(flat.std(unbiased=False).item()) if flat.numel() else float("nan")
    p10 = percentile(flat, 10)
    return {
        f"{prefix}_norm_mean": mean,
        f"{prefix}_norm_std": std,
        f"{prefix}_norm_cv": std / max(abs(mean), EPS) if math.isfinite(mean) else float("nan"),
        f"{prefix}_norm_p0": percentile(flat, 0),
        f"{prefix}_norm_p10": p10,
        f"{prefix}_norm_p25": percentile(flat, 25),
        f"{prefix}_norm_p50": percentile(flat, 50),
        f"{prefix}_norm_p75": percentile(flat, 75),
        f"{prefix}_norm_p90": percentile(flat, 90),
        f"{prefix}_norm_p100": percentile(flat, 100),
        f"{prefix}_norm_p90_p10_ratio": percentile(flat, 90) / max(p10, EPS),
    }


def unit_fro(t: torch.Tensor) -> torch.Tensor:
    norm = t.norm()
    if float(norm.item()) <= EPS:
        return torch.zeros_like(t)
    return t / norm.clamp_min(EPS)


def row_normalized(t: torch.Tensor) -> torch.Tensor:
    row_norms = t.norm(dim=1, keepdim=True)
    out = torch.where(row_norms > EPS, t / row_norms.clamp_min(EPS), torch.zeros_like(t))
    return unit_fro(out)


def column_normalized(t: torch.Tensor) -> torch.Tensor:
    col_norms = t.norm(dim=0, keepdim=True)
    out = torch.where(col_norms > EPS, t / col_norms.clamp_min(EPS), torch.zeros_like(t))
    return unit_fro(out)


def row_column_normalized(t: torch.Tensor, iters: int) -> torch.Tensor:
    out = unit_fro(t)
    rows, cols = out.shape
    row_target = 1.0 / math.sqrt(max(rows, 1))
    col_target = 1.0 / math.sqrt(max(cols, 1))
    for _ in range(iters):
        row_norms = out.norm(dim=1, keepdim=True)
        out = torch.where(row_norms > EPS, out / row_norms.clamp_min(EPS) * row_target, torch.zeros_like(out))
        col_norms = out.norm(dim=0, keepdim=True)
        out = torch.where(col_norms > EPS, out / col_norms.clamp_min(EPS) * col_target, torch.zeros_like(out))
        out = unit_fro(out)
    return out


def gradient_centralized(t: torch.Tensor) -> torch.Tensor:
    return unit_fro(t - t.mean(dim=1, keepdim=True))


def adamw_first_step(t: torch.Tensor) -> torch.Tensor:
    # Bias-corrected first AdamW gradient step with no decoupled weight decay:
    # m_hat = g, v_hat = g^2, so the preconditioned direction is g / (abs(g)+eps).
    return unit_fro(t / (t.abs() + 1.0e-8))


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    av = a.detach().float().flatten()
    bv = b.detach().float().flatten()
    denom = float(av.norm().item() * bv.norm().item())
    if denom <= EPS:
        return float("nan")
    return float(torch.dot(av, bv).item() / denom)


def method_axis(method: str) -> str:
    return {
        "row_only_norm_proxy": "row",
        "column_only_norm_proxy": "column",
        "row_column_norm_proxy": "row+column",
        "scalar_norm_control": "scalar",
        "adamw_first_step_proxy_control": "elementwise_adamw_first_step",
        "gradient_centralization_control": "row_mean_center",
        "trust_ratio_layerwise_control": "layerwise_scalar",
    }[method]


def method_role(method: str) -> str:
    return "candidate" if method in ROWCOL_METHODS else "control"


def update_candidates(grad_matrix: torch.Tensor, rowcol_iters: int) -> dict[str, torch.Tensor]:
    scalar = unit_fro(grad_matrix)
    return {
        "row_only_norm_proxy": row_normalized(grad_matrix),
        "column_only_norm_proxy": column_normalized(grad_matrix),
        "row_column_norm_proxy": row_column_normalized(grad_matrix, rowcol_iters),
        "scalar_norm_control": scalar,
        "adamw_first_step_proxy_control": adamw_first_step(grad_matrix),
        "gradient_centralization_control": gradient_centralized(grad_matrix),
        "trust_ratio_layerwise_control": scalar,
    }


def persistent_bytes(method: str, grad_matrix: torch.Tensor) -> int:
    if method == "adamw_first_step_proxy_control":
        return int(2 * grad_matrix.numel() * grad_matrix.element_size())
    return 0


def transient_bytes(method: str, grad_matrix: torch.Tensor) -> int:
    rows, cols = grad_matrix.shape
    elem = grad_matrix.element_size()
    base = grad_matrix.numel() * elem
    if method == "row_only_norm_proxy":
        return int(base + rows * elem)
    if method == "column_only_norm_proxy":
        return int(base + cols * elem)
    if method == "row_column_norm_proxy":
        return int(base + (rows + cols) * elem)
    if method == "scalar_norm_control":
        return int(base + elem)
    if method == "adamw_first_step_proxy_control":
        return int(3 * base)
    if method == "gradient_centralization_control":
        return int(base + rows * elem)
    if method == "trust_ratio_layerwise_control":
        return int(base + 2 * elem)
    raise ValueError(method)


def matrix_role(name: str) -> str:
    if name.endswith("fc1.weight"):
        return "input_to_hidden"
    if name.endswith("fc2.weight"):
        return "hidden_to_hidden"
    if name.endswith("fc3.weight"):
        return "hidden_to_output"
    return name.replace(".", "_")


def make_batch_indices(num_examples: int, batch_size: int, seed: int, batch_id: int, salt: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed * 1_000_003 + batch_id * 10_007 + salt)
    return torch.randint(0, num_examples, (batch_size,), generator=gen)


def compute_full_model_cosines(
    params: list[tuple[str, torch.Tensor, torch.Tensor]],
    rowcol_iters: int,
) -> dict[str, float]:
    method_vecs: dict[str, list[torch.Tensor]] = {method: [] for method in METHODS}
    for _, param, grad in params:
        if grad.ndim < 2:
            continue
        matrix = grad.reshape(grad.shape[0], -1)
        cands = update_candidates(matrix, rowcol_iters)
        weight_norm = float(param.detach().reshape(param.shape[0], -1).norm().item())
        grad_norm = float(matrix.norm().item())
        trust_scale = weight_norm / max(grad_norm, EPS)
        for method, update in cands.items():
            if method == "trust_ratio_layerwise_control":
                method_vecs[method].append((matrix * trust_scale).flatten())
            else:
                method_vecs[method].append(update.flatten())
    full: dict[str, torch.Tensor] = {}
    for method, chunks in method_vecs.items():
        full[method] = unit_fro(torch.cat(chunks)) if chunks else torch.empty(0)
    out: dict[str, float] = {}
    for method in METHODS:
        if method == "scalar_norm_control":
            continue
        out[f"full_model_cos_{method}_to_scalar"] = cosine(full[method], full["scalar_norm_control"])
    return out


def run_observation(
    cfg: Config,
    task: TaskData,
    width: int,
    seed: int,
    batch_id: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]], dict[str, object]]:
    set_deterministic(seed * 10_000 + width, cfg.torch_threads)
    model = TinyMLP(task.x.shape[1], width, task.classes)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    batch_idx = make_batch_indices(task.x.shape[0], cfg.batch_size, seed, batch_id, salt=width + len(task.name))
    model.zero_grad(set_to_none=True)
    logits = model(task.x[batch_idx])
    loss = F.cross_entropy(logits, task.y[batch_idx])
    loss.backward()
    after = {name: p.detach().clone() for name, p in model.named_parameters()}
    max_param_delta = max(float((after[name] - before[name]).abs().max().item()) for name in before)

    param_grads = [
        (name, p.detach().clone(), p.grad.detach().clone())
        for name, p in model.named_parameters()
        if p.grad is not None and p.grad.ndim >= 2
    ]
    full_cos = compute_full_model_cosines(param_grads, cfg.rowcol_iters)
    normalized_rows: list[dict[str, object]] = []
    pairwise_rows: list[dict[str, object]] = []
    matrix_rows: list[dict[str, object]] = []
    for param_index, (name, param_value, grad) in enumerate(param_grads):
        matrix = grad.reshape(grad.shape[0], -1)
        row_norms = matrix.norm(dim=1)
        col_norms = matrix.norm(dim=0)
        cands = update_candidates(matrix, cfg.rowcol_iters)
        stat_row = {
            "source": SOURCE,
            "run_id": cfg.run_id,
            "task": task.name,
            "architecture": task.architecture,
            "width": width,
            "seed": seed,
            "batch_id": batch_id,
            "batch_size": cfg.batch_size,
            "parameter_name": name,
            "parameter_role": matrix_role(name),
            "parameter_index": param_index,
            "rows": matrix.shape[0],
            "columns": matrix.shape[1],
            "grad_fro_norm": float(matrix.norm().item()),
            "weight_fro_norm": float(param_value.reshape(param_value.shape[0], -1).norm().item()),
            "loss": float(loss.item()),
            "max_param_delta_after_backward": max_param_delta,
            "no_training": True,
            "no_parameter_update": True,
        }
        stat_row.update(dispersion_stats(row_norms, "row"))
        stat_row.update(dispersion_stats(col_norms, "column"))
        matrix_rows.append(stat_row)

        control_cos = {
            "update_cosine_to_scalar_normalized": cosine(cands["scalar_norm_control"], cands["scalar_norm_control"]),
            "update_cosine_to_adamw_style": cosine(cands["scalar_norm_control"], cands["adamw_first_step_proxy_control"]),
            "update_cosine_to_gradient_centralized": cosine(cands["scalar_norm_control"], cands["gradient_centralization_control"]),
            "update_cosine_to_trust_ratio": cosine(cands["scalar_norm_control"], cands["trust_ratio_layerwise_control"]),
        }
        for method, update in cands.items():
            row = dict(stat_row)
            row.update({
                "method_identity": method,
                "method_role": method_role(method),
                "is_proxy": "true",
                "proxy_target": "MOGA",
                "normalization_axis": method_axis(method),
                "width_lr_rule": "",
                "diagnostic_tier": "no_training_minibatch_proxy",
                "no_training_diagnostic_label": "fresh_minibatch_no_update",
                "source_proxy_warning": "diagnostic update direction only; no optimizer state history or parameter update",
                "persistent_bytes": persistent_bytes(method, matrix),
                "transient_bytes": transient_bytes(method, matrix),
                "update_fro_norm": float(update.norm().item()),
                "update_cosine_to_scalar_normalized": cosine(update, cands["scalar_norm_control"]),
                "update_cosine_to_adamw_style": cosine(update, cands["adamw_first_step_proxy_control"]),
                "update_cosine_to_gradient_centralized": cosine(update, cands["gradient_centralization_control"]),
                "update_cosine_to_trust_ratio": cosine(update, cands["trust_ratio_layerwise_control"]),
                "scalar_control_cosines_reference": json.dumps(json_safe(control_cos), sort_keys=True),
            })
            normalized_rows.append(row)
        for i, method_a in enumerate(METHODS):
            for method_b in METHODS[i + 1 :]:
                pairwise_rows.append({
                    "source": SOURCE,
                    "run_id": cfg.run_id,
                    "task": task.name,
                    "architecture": task.architecture,
                    "width": width,
                    "seed": seed,
                    "batch_id": batch_id,
                    "parameter_name": name,
                    "parameter_role": matrix_role(name),
                    "method_a": method_a,
                    "method_b": method_b,
                    "normalization_axis_a": method_axis(method_a),
                    "normalization_axis_b": method_axis(method_b),
                    "update_cosine": cosine(cands[method_a], cands[method_b]),
                    "is_proxy": "true",
                    "proxy_target": "MOGA",
                    "no_training": True,
                })

    cell_row = {
        "source": SOURCE,
        "run_id": cfg.run_id,
        "task": task.name,
        "architecture": task.architecture,
        "width": width,
        "seed": seed,
        "batch_id": batch_id,
        "loss": float(loss.item()),
        "eligible_matrix_count": len(param_grads),
        "max_param_delta_after_backward": max_param_delta,
        "no_training": True,
        "no_parameter_update": True,
    }
    cell_row.update(full_cos)
    return normalized_rows, pairwise_rows, matrix_rows, cell_row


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


def aggregate_rows(rows: list[dict[str, object]], group_keys: tuple[str, ...], metric_keys: tuple[str, ...]) -> list[dict[str, object]]:
    grouped: dict[tuple[object, ...], list[dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault(tuple(row.get(key, "") for key in group_keys), []).append(row)
    out: list[dict[str, object]] = []
    for key, group in sorted(grouped.items(), key=lambda item: tuple(map(str, item[0]))):
        first = group[0]
        agg = {k: first.get(k, "") for k in group_keys}
        agg["n"] = len(group)
        for carry in (
            "source",
            "run_id",
            "architecture",
            "parameter_role",
            "rows",
            "columns",
            "method_role",
            "is_proxy",
            "proxy_target",
            "normalization_axis",
            "diagnostic_tier",
            "no_training_diagnostic_label",
            "source_proxy_warning",
        ):
            if carry in first and carry not in agg:
                agg[carry] = first[carry]
        for metric in metric_keys:
            vals: list[float] = []
            for row in group:
                try:
                    vals.append(float(row[metric]))
                except (KeyError, TypeError, ValueError):
                    pass
            agg[f"{metric}_mean"] = finite_mean(vals)
            agg[f"{metric}_std"] = finite_std(vals)
        if "persistent_bytes" in first:
            agg["persistent_bytes"] = int(first["persistent_bytes"])
        if "transient_bytes" in first:
            agg["transient_bytes"] = int(first["transient_bytes"])
        out.append(agg)
    return out


def add_width_transfer_rules(normalized_agg: list[dict[str, object]], matrix_agg: list[dict[str, object]], widths: tuple[int, ...]) -> list[dict[str, object]]:
    base_width = min(widths)
    transfer_rows: list[dict[str, object]] = []
    metric_by_key = {
        (str(r["task"]), str(r["parameter_role"]), int(r["width"])): r
        for r in matrix_agg
    }
    for task in sorted({str(r["task"]) for r in matrix_agg}):
        for role in sorted({str(r["parameter_role"]) for r in matrix_agg if str(r["task"]) == task}):
            base = metric_by_key.get((task, role, base_width))
            if base is None:
                continue
            for width in sorted(w for w in widths if w != base_width):
                target = metric_by_key.get((task, role, width))
                if target is None:
                    continue
                scalar_mult = float(base["grad_fro_norm_mean"]) / max(float(target["grad_fro_norm_mean"]), EPS)
                row_mult = float(base["row_norm_p50_mean"]) / max(float(target["row_norm_p50_mean"]), EPS)
                col_mult = float(base["column_norm_p50_mean"]) / max(float(target["column_norm_p50_mean"]), EPS)
                rowcol_mult = math.sqrt(max(row_mult * col_mult, 0.0))
                transfer_rows.append({
                    "source": SOURCE,
                    "task": task,
                    "architecture": base.get("architecture", ""),
                    "parameter_role": role,
                    "base_width": base_width,
                    "target_width": width,
                    "width_lr_rule": f"base_width_{base_width}_to_{width}",
                    "scalar_fro_lr_multiplier": scalar_mult,
                    "row_median_lr_multiplier": row_mult,
                    "column_median_lr_multiplier": col_mult,
                    "row_column_geom_lr_multiplier": rowcol_mult,
                    "sqrt_width_lr_multiplier": math.sqrt(base_width / width),
                    "linear_width_lr_multiplier": base_width / width,
                    "rule_label": "diagnostic_norm_matching_no_update",
                    "is_proxy": "true",
                    "proxy_target": "MOGA",
                    "no_training": True,
                })
                rule = (
                    f"{task}:{role}:w{base_width}->w{width}:"
                    f"scalar={scalar_mult:.4g};row={row_mult:.4g};"
                    f"column={col_mult:.4g};rowcol={rowcol_mult:.4g}"
                )
                for row in normalized_agg:
                    if (
                        str(row.get("task")) == task
                        and str(row.get("parameter_role")) == role
                        and int(row.get("width")) == width
                    ):
                        row["width_lr_rule"] = rule
    return transfer_rows


def gate_summary(normalized_agg: list[dict[str, object]], matrix_agg: list[dict[str, object]], transfer_rows: list[dict[str, object]]) -> dict[str, object]:
    cells = sorted({(str(r["task"]), int(r["width"])) for r in matrix_agg})
    cell_dispersion: list[dict[str, object]] = []
    for task, width in cells:
        rows = [r for r in matrix_agg if str(r["task"]) == task and int(r["width"]) == width]
        max_row_cv = max(float(r["row_norm_cv_mean"]) for r in rows)
        max_col_cv = max(float(r["column_norm_cv_mean"]) for r in rows)
        max_row_ratio = max(float(r["row_norm_p90_p10_ratio_mean"]) for r in rows)
        max_col_ratio = max(float(r["column_norm_p90_p10_ratio_mean"]) for r in rows)
        low = max(max_row_cv, max_col_cv) < 0.25 and max(max_row_ratio, max_col_ratio) < 1.5
        cell_dispersion.append({
            "task": task,
            "width": width,
            "max_row_cv": max_row_cv,
            "max_column_cv": max_col_cv,
            "max_row_p90_p10": max_row_ratio,
            "max_column_p90_p10": max_col_ratio,
            "dispersion_low": low,
        })

    equivalence_rows: list[dict[str, object]] = []
    for task, width in cells:
        candidates = [
            r for r in normalized_agg
            if str(r["task"]) == task and int(r["width"]) == width and str(r["method_identity"]) in ROWCOL_METHODS
        ]
        min_best_control_cos = min(
            min(
                float(r["update_cosine_to_scalar_normalized_mean"]),
                float(r["update_cosine_to_adamw_style_mean"]),
            )
            for r in candidates
        )
        all_equiv = all(
            min(
                float(r["update_cosine_to_scalar_normalized_mean"]),
                float(r["update_cosine_to_adamw_style_mean"]),
            )
            > 0.98
            for r in candidates
        )
        equivalence_rows.append({
            "task": task,
            "width": width,
            "min_rowcol_candidate_best_cosine_to_scalar_or_adamw": min_best_control_cos,
            "all_rowcol_candidates_equiv_gt_0_98": all_equiv,
        })

    # Mark task-specific if the same width transfer rule varies by >25% between
    # the two task cells for the same hidden-layer role.
    task_specific_flags: list[dict[str, object]] = []
    for role in sorted({str(r["parameter_role"]) for r in transfer_rows}):
        role_rows = [r for r in transfer_rows if str(r["parameter_role"]) == role]
        if len(role_rows) < 2:
            continue
        vals = [float(r["row_column_geom_lr_multiplier"]) for r in role_rows]
        spread = max(vals) / max(min(vals), EPS)
        task_specific_flags.append({
            "parameter_role": role,
            "row_column_geom_multiplier_spread": spread,
            "task_specific_gt_25pct": spread > 1.25,
        })

    all_dispersion_low = all(bool(r["dispersion_low"]) for r in cell_dispersion)
    all_equivalent = all(bool(r["all_rowcol_candidates_equiv_gt_0_98"]) for r in equivalence_rows)
    task_specific = any(bool(r["task_specific_gt_25pct"]) for r in task_specific_flags)
    if all_dispersion_low:
        decision = "stop_low_row_column_dispersion"
    elif all_equivalent:
        decision = "stop_row_column_updates_equivalent_to_scalar_or_adamw"
    elif task_specific:
        decision = "stop_width_transfer_rule_task_specific"
    else:
        decision = "continue_propose_cpu_only_smoke"
    return {
        "decision": decision,
        "gate_rule": (
            "continue only if row/column dispersion is not low, row/column update candidates are not "
            "all cosine >0.98 with scalar or AdamW first-step controls, and width-transfer multipliers "
            "are not task-specific by >25% spread across task cells"
        ),
        "dispersion_cells": cell_dispersion,
        "equivalence_cells": equivalence_rows,
        "width_transfer_task_specific_flags": task_specific_flags,
        "all_dispersion_low": all_dispersion_low,
        "all_equivalent_to_scalar_or_adamw": all_equivalent,
        "width_transfer_task_specific": task_specific,
        "cpu_smoke_proposed": decision == "continue_propose_cpu_only_smoke",
        "cpu_smoke_admitted": False,
    }


def markdown_table(rows: list[dict[str, object]], columns: list[tuple[str, str]], limit: int | None = None) -> list[str]:
    shown = rows[:limit] if limit is not None else rows
    lines = [
        "| " + " | ".join(label for label, _ in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in shown:
        vals: list[str] = []
        for _, key in columns:
            val = row.get(key, "")
            if isinstance(val, float):
                vals.append(f"{val:.4g}")
            else:
                vals.append(str(val))
        lines.append("| " + " | ".join(vals) + " |")
    return lines


def write_report(
    path: Path,
    cfg: Config,
    command: str,
    artifacts: dict[str, str],
    gate: dict[str, object],
    matrix_agg: list[dict[str, object]],
    normalized_agg: list[dict[str, object]],
    transfer_rows: list[dict[str, object]],
    cell_rows: list[dict[str, object]],
    wall_sec: float,
) -> None:
    key_matrix = sorted(
        matrix_agg,
        key=lambda r: (str(r["task"]), int(r["width"]), int(r["parameter_index"])),
    )
    rowcol = [
        r for r in normalized_agg
        if str(r["method_identity"]) in ROWCOL_METHODS and str(r["parameter_role"]) == "hidden_to_hidden"
    ]
    rowcol = sorted(rowcol, key=lambda r: (str(r["task"]), int(r["width"]), str(r["method_identity"])))
    lines: list[str] = [
        "# C69 Row/Column Matrix-Normalization Diagnostic",
        "",
        "## Summary",
        "",
        f"Decision: **{gate['decision']}**.",
        "This is a source/proxy diagnostic for MOGA-style row/column matrix-gradient normalization. It computed minibatch gradients and update-direction candidates only; it ran no optimizer training and made no parameter updates.",
        f"Run ID: `{cfg.run_id}`. CPU-only runtime was `{wall_sec:.2f}` seconds.",
        "",
        "## Method",
        "",
        f"- Command: `{command}`",
        f"- Tasks: `{', '.join(cfg.tasks)}` from `sklearn.datasets.load_digits`.",
        f"- Model family: `TinyMLP`; widths: `{', '.join(map(str, cfg.widths))}`.",
        f"- Seeds: `{', '.join(map(str, cfg.seeds))}`; batches per seed: `{cfg.batches_per_seed}`; batch size: `{cfg.batch_size}`.",
        "- Eligible parameters: matrix weights with `ndim >= 2`; MLP biases were excluded.",
        "- Controls: scalar-normalized gradient, AdamW first-step gradient-only proxy, gradient centralization, and layerwise trust-ratio scaling.",
        "- Warning: all method rows are `is_proxy=true`, `proxy_target=MOGA`; AdamW and trust-ratio controls are no-training direction proxies, not optimizer reproductions.",
        "",
        "## Validation Commands",
        "",
        "```bash",
        "uv run python -m py_compile /workspace/research/cycle-rowcol-matrix-normalization/rowcol_matrix_normalization_diagnostic.py",
        command,
        "```",
        "",
        "## Gate",
        "",
        f"- Rule: {gate['gate_rule']}",
        f"- All dispersion low: `{gate['all_dispersion_low']}`",
        f"- All row/column candidates equivalent to scalar or AdamW controls: `{gate['all_equivalent_to_scalar_or_adamw']}`",
        f"- Width-transfer task-specific by gate threshold: `{gate['width_transfer_task_specific']}`",
        f"- CPU smoke proposed: `{gate['cpu_smoke_proposed']}`; admitted/run: `{gate['cpu_smoke_admitted']}`",
        "",
        "### Dispersion Cells",
        "",
    ]
    lines += markdown_table(
        list(gate["dispersion_cells"]),
        [
            ("task", "task"),
            ("width", "width"),
            ("max row cv", "max_row_cv"),
            ("max col cv", "max_column_cv"),
            ("max row p90/p10", "max_row_p90_p10"),
            ("max col p90/p10", "max_column_p90_p10"),
            ("low", "dispersion_low"),
        ],
    )
    lines += ["", "### Hidden-To-Hidden Row/Column Candidate Cosines", ""]
    lines += markdown_table(
        rowcol,
        [
            ("task", "task"),
            ("width", "width"),
            ("method", "method_identity"),
            ("row cv", "row_norm_cv_mean"),
            ("col cv", "column_norm_cv_mean"),
            ("cos scalar", "update_cosine_to_scalar_normalized_mean"),
            ("cos AdamW proxy", "update_cosine_to_adamw_style_mean"),
            ("cos GC", "update_cosine_to_gradient_centralized_mean"),
        ],
    )
    lines += ["", "## Matrix Geometry", ""]
    lines += markdown_table(
        key_matrix,
        [
            ("task", "task"),
            ("width", "width"),
            ("param", "parameter_role"),
            ("rows", "rows"),
            ("cols", "columns"),
            ("grad fro", "grad_fro_norm_mean"),
            ("row p10", "row_norm_p10_mean"),
            ("row p50", "row_norm_p50_mean"),
            ("row p90", "row_norm_p90_mean"),
            ("col p10", "column_norm_p10_mean"),
            ("col p50", "column_norm_p50_mean"),
            ("col p90", "column_norm_p90_mean"),
        ],
    )
    lines += ["", "## Width Transfer Rules", ""]
    lines += markdown_table(
        sorted(transfer_rows, key=lambda r: (str(r["task"]), str(r["parameter_role"]))),
        [
            ("task", "task"),
            ("param", "parameter_role"),
            ("base", "base_width"),
            ("target", "target_width"),
            ("scalar", "scalar_fro_lr_multiplier"),
            ("row", "row_median_lr_multiplier"),
            ("column", "column_median_lr_multiplier"),
            ("row+col", "row_column_geom_lr_multiplier"),
            ("sqrt", "sqrt_width_lr_multiplier"),
        ],
    )
    lines += ["", "## Full-Model Controls", ""]
    lines += markdown_table(
        sorted(cell_rows, key=lambda r: (str(r["task"]), int(r["width"]), int(r["seed"]), int(r["batch_id"]))),
        [
            ("task", "task"),
            ("width", "width"),
            ("seed", "seed"),
            ("batch", "batch_id"),
            ("loss", "loss"),
            ("row scalar", "full_model_cos_row_only_norm_proxy_to_scalar"),
            ("col scalar", "full_model_cos_column_only_norm_proxy_to_scalar"),
            ("row+col scalar", "full_model_cos_row_column_norm_proxy_to_scalar"),
            ("trust scalar", "full_model_cos_trust_ratio_layerwise_control_to_scalar"),
            ("max delta", "max_param_delta_after_backward"),
        ],
        limit=12,
    )
    lines += [
        "",
        "## Normalized Row Paths",
        "",
        f"- Per-minibatch normalized rows: `{artifacts['normalized_diagnostic_rows']}`",
        f"- Aggregate normalized rows: `{artifacts['normalized_diagnostic_aggregate']}`",
        f"- Seed/batch sidecar: `{artifacts['seed_batch_sidecar']}`",
        f"- Pairwise update cosines: `{artifacts['pairwise_update_cosines']}`",
        f"- Width-transfer rules: `{artifacts['width_transfer_rules']}`",
        "",
        "## Artifacts",
        "",
    ]
    for name, artifact_path in artifacts.items():
        lines.append(f"- `{name}`: `{artifact_path}`")
    lines += [
        "",
        "## Changed Files",
        "",
        "- `/workspace/research/cycle-rowcol-matrix-normalization/rowcol_matrix_normalization_diagnostic.py`",
        "- `/workspace/reports/C69_rowcol_matrix_normalization.md`",
        "",
        "## Recommendation",
        "",
    ]
    if gate["decision"] == "continue_propose_cpu_only_smoke":
        lines.append("Propose, but do not admit here, a CPU-only no-momentum training smoke using the same digits MLP widths and only the row/column-normalized candidate against scalar-normalized and AdamW controls. The smoke should stay sub-minute, use at least two seeds, and preserve the C23/C42 normalized rows.")
    else:
        lines.append("Stop before optimizer training under the stated gate. The diagnostic did not justify even a CPU smoke.")
    lines += [
        "",
        "## Limitations",
        "",
        "- Single small sklearn digits source; this is geometry evidence, not optimizer-quality evidence.",
        "- AdamW control is a first-step gradient-only proxy with no moment history and no decoupled weight decay term.",
        "- Trust-ratio is direction-identical to scalar normalization within each matrix; only the full-model layerwise vector can differ.",
        "- The >25% task-specific width-transfer threshold is a diagnostic heuristic, not a literature-validated rule.",
        "- No GPU, no long training, no convergence, and no distributed behavior were tested.",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(cfg: Config, command: str) -> dict[str, object]:
    started = time.perf_counter()
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    logger = JsonlLogger(cfg.output_dir / "events.jsonl", cfg.run_id)
    logger.write(
        "run_start",
        "setup",
        0,
        "starting",
        config={
            "tasks": cfg.tasks,
            "widths": cfg.widths,
            "seeds": cfg.seeds,
            "batches_per_seed": cfg.batches_per_seed,
            "batch_size": cfg.batch_size,
            "device": "cpu",
            "no_training": True,
        },
        message="starting no-training row/column matrix-normalization diagnostic",
    )
    all_normalized: list[dict[str, object]] = []
    all_pairwise: list[dict[str, object]] = []
    all_matrix: list[dict[str, object]] = []
    all_cell: list[dict[str, object]] = []
    tasks = [load_task(name) for name in cfg.tasks]
    step = 0
    for task in tasks:
        for width in cfg.widths:
            for seed in cfg.seeds:
                for batch_id in range(cfg.batches_per_seed):
                    normalized, pairwise, matrix, cell = run_observation(cfg, task, width, seed, batch_id)
                    all_normalized.extend(normalized)
                    all_pairwise.extend(pairwise)
                    all_matrix.extend(matrix)
                    all_cell.append(cell)
                    step += 1
                    logger.write(
                        "eval",
                        "eval",
                        step,
                        "ok",
                        metrics={
                            "task": task.name,
                            "width": width,
                            "seed": seed,
                            "batch_id": batch_id,
                            "loss": cell["loss"],
                            "eligible_matrix_count": cell["eligible_matrix_count"],
                            "max_param_delta_after_backward": cell["max_param_delta_after_backward"],
                        },
                    )

    normalized_metric_keys = (
        "loss",
        "grad_fro_norm",
        "weight_fro_norm",
        "row_norm_mean",
        "row_norm_std",
        "row_norm_cv",
        "row_norm_p0",
        "row_norm_p10",
        "row_norm_p25",
        "row_norm_p50",
        "row_norm_p75",
        "row_norm_p90",
        "row_norm_p100",
        "row_norm_p90_p10_ratio",
        "column_norm_mean",
        "column_norm_std",
        "column_norm_cv",
        "column_norm_p0",
        "column_norm_p10",
        "column_norm_p25",
        "column_norm_p50",
        "column_norm_p75",
        "column_norm_p90",
        "column_norm_p100",
        "column_norm_p90_p10_ratio",
        "update_fro_norm",
        "update_cosine_to_scalar_normalized",
        "update_cosine_to_adamw_style",
        "update_cosine_to_gradient_centralized",
        "update_cosine_to_trust_ratio",
        "max_param_delta_after_backward",
    )
    matrix_metric_keys = tuple(k for k in normalized_metric_keys if not k.startswith("update_"))
    normalized_agg = aggregate_rows(
        all_normalized,
        ("task", "width", "parameter_index", "parameter_name", "method_identity"),
        normalized_metric_keys,
    )
    matrix_agg = aggregate_rows(
        all_matrix,
        ("task", "width", "parameter_index", "parameter_name"),
        matrix_metric_keys,
    )
    pairwise_agg = aggregate_rows(
        all_pairwise,
        ("task", "width", "parameter_index", "parameter_name", "method_a", "method_b"),
        ("update_cosine",),
    )
    cell_agg = aggregate_rows(
        all_cell,
        ("task", "width"),
        tuple(k for k in all_cell[0] if k.startswith("full_model_cos_")) + ("loss", "max_param_delta_after_backward"),
    )
    transfer_rows = add_width_transfer_rules(normalized_agg, matrix_agg, cfg.widths)
    gate = gate_summary(normalized_agg, matrix_agg, transfer_rows)
    artifacts = {
        "normalized_diagnostic_rows": str(cfg.output_dir / "normalized_diagnostic_rows.csv"),
        "normalized_diagnostic_aggregate": str(cfg.output_dir / "normalized_diagnostic_aggregate.csv"),
        "matrix_geometry_aggregate": str(cfg.output_dir / "matrix_geometry_aggregate.csv"),
        "pairwise_update_cosines": str(cfg.output_dir / "pairwise_update_cosines.csv"),
        "pairwise_update_cosines_aggregate": str(cfg.output_dir / "pairwise_update_cosines_aggregate.csv"),
        "seed_batch_sidecar": str(cfg.output_dir / "seed_batch_sidecar.csv"),
        "cell_aggregate": str(cfg.output_dir / "cell_aggregate.csv"),
        "width_transfer_rules": str(cfg.output_dir / "width_transfer_rules.csv"),
        "summary": str(cfg.output_dir / "summary.json"),
        "events": str(cfg.output_dir / "events.jsonl"),
        "report": str(cfg.report_path),
    }
    write_csv(Path(artifacts["normalized_diagnostic_rows"]), all_normalized)
    write_csv(Path(artifacts["normalized_diagnostic_aggregate"]), normalized_agg)
    write_csv(Path(artifacts["matrix_geometry_aggregate"]), matrix_agg)
    write_csv(Path(artifacts["pairwise_update_cosines"]), all_pairwise)
    write_csv(Path(artifacts["pairwise_update_cosines_aggregate"]), pairwise_agg)
    write_csv(Path(artifacts["seed_batch_sidecar"]), all_cell)
    write_csv(Path(artifacts["cell_aggregate"]), cell_agg)
    write_csv(Path(artifacts["width_transfer_rules"]), transfer_rows)
    wall = time.perf_counter() - started
    summary = {
        "source": SOURCE,
        "run_id": cfg.run_id,
        "schema": SCHEMA,
        "command": command,
        "artifacts": artifacts,
        "gate": gate,
        "counts": {
            "normalized_rows": len(all_normalized),
            "normalized_aggregate_rows": len(normalized_agg),
            "matrix_rows": len(all_matrix),
            "pairwise_rows": len(all_pairwise),
            "cell_rows": len(all_cell),
            "width_transfer_rows": len(transfer_rows),
        },
        "runtime_sec": wall,
        "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "validation_tier": "no_training_minibatch_diagnostic",
    }
    Path(artifacts["summary"]).write_text(json.dumps(json_safe(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(cfg.report_path, cfg, command, artifacts, gate, matrix_agg, normalized_agg, transfer_rows, all_cell, wall)
    logger.write("run_end", "done", step, "completed", metrics={"runtime_sec": wall}, artifacts=artifacts, message=gate["decision"])
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", default=",".join(TASKS), type=parse_csv_tasks)
    parser.add_argument("--widths", default="32,128", type=parse_csv_ints)
    parser.add_argument("--seeds", default="0,1", type=parse_csv_ints)
    parser.add_argument("--batches-per-seed", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--rowcol-iters", type=int, default=6)
    parser.add_argument("--run-id", default="")
    parser.add_argument("--output-dir", type=Path, default=Path(""))
    parser.add_argument("--report-path", type=Path, default=Path("/workspace/reports/C69_rowcol_matrix_normalization.md"))
    parser.add_argument("--command-label", default="", help="Exact outer command to write into summary/report.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_id = args.run_id or f"C69_rowcol_matrix_normalization_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_diagnostic"
    output_dir = args.output_dir or Path("/workspace/research/cycle-rowcol-matrix-normalization/artifacts") / run_id
    cfg = Config(
        tasks=args.tasks,
        widths=args.widths,
        seeds=args.seeds,
        batches_per_seed=args.batches_per_seed,
        batch_size=args.batch_size,
        torch_threads=args.torch_threads,
        output_dir=output_dir,
        report_path=args.report_path,
        run_id=run_id,
        rowcol_iters=args.rowcol_iters,
    )
    if len(cfg.widths) < 2:
        raise ValueError("at least two widths are required")
    if cfg.batches_per_seed < 1:
        raise ValueError("--batches-per-seed must be positive")
    if cfg.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    command = args.command_label or " ".join(shlex.quote(part) for part in [sys.executable, *sys.argv])
    summary = run(cfg, command)
    print(json.dumps(json_safe({"run_id": cfg.run_id, "decision": summary["gate"]["decision"], "artifacts": summary["artifacts"]}), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
