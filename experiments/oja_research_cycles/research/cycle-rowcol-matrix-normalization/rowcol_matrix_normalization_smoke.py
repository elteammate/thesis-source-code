#!/usr/bin/env python3
"""C69 CPU smoke for row/column matrix-normalized updates.

The smoke is intentionally compact: sklearn digits MLP cells, matched seeds,
matched minibatch order, matched LR/WD grids, and no momentum for the
row/column, scalar, gradient-centralization, or trust-ratio candidates.
AdamW/C-AdamW are included as tuned prior-art controls.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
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
import torch.nn.functional as F


DIAG_PATH = Path(__file__).with_name("rowcol_matrix_normalization_diagnostic.py")
SPEC = importlib.util.spec_from_file_location("c69_diag", DIAG_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"could not load diagnostic helpers from {DIAG_PATH}")
diag = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = diag
SPEC.loader.exec_module(diag)


SCHEMA = "ml-pytorch-experiment-v1"
SOURCE = "C69"
EPS = 1.0e-12
METHODS = (
    "row_column_norm_proxy",
    "scalar_norm_control",
    "adamw",
    "cautious_adamw",
    "gradient_centralization_control",
    "trust_ratio_layerwise_control",
)
ROWCOL_METHOD = "row_column_norm_proxy"


@dataclass(frozen=True)
class SmokeCell:
    task: str
    width: int

    @property
    def name(self) -> str:
        return f"{self.task}_w{self.width}"


@dataclass(frozen=True)
class SmokeSpec:
    optimizer: str
    lr: float
    weight_decay: float
    beta1: float = 0.9
    beta2: float = 0.999

    @property
    def method_identity(self) -> str:
        return self.optimizer

    @property
    def config_id(self) -> str:
        return f"{self.optimizer}_lr{self.lr:g}_wd{self.weight_decay:g}"

    @property
    def normalization_axis(self) -> str:
        return {
            "row_column_norm_proxy": "row+column",
            "scalar_norm_control": "scalar",
            "adamw": "elementwise_adamw",
            "cautious_adamw": "elementwise_adamw_cautious_mask",
            "gradient_centralization_control": "row_mean_center",
            "trust_ratio_layerwise_control": "layerwise_scalar",
        }[self.optimizer]


@dataclass(frozen=True)
class SmokeConfig:
    cells: tuple[SmokeCell, ...]
    seeds: tuple[int, ...]
    lrs: tuple[float, ...]
    weight_decays: tuple[float, ...]
    train_size: int
    eval_size: int
    example_budget: int
    eval_every_examples: int
    batch_size: int
    torch_threads: int
    rowcol_iters: int
    output_dir: Path
    report_path: Path
    run_id: str
    command: str


class SmokeOptimizer:
    def __init__(self, params: Iterable[torch.nn.Parameter], spec: SmokeSpec, rowcol_iters: int) -> None:
        self.params = [p for p in params if p.requires_grad]
        self.spec = spec
        self.rowcol_iters = rowcol_iters
        self.step_idx = 0
        self.m = [torch.zeros_like(p) for p in self.params] if spec.optimizer in {"adamw", "cautious_adamw"} else []
        self.v = [torch.zeros_like(p) for p in self.params] if spec.optimizer in {"adamw", "cautious_adamw"} else []

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    def state_bytes(self) -> int:
        if self.spec.optimizer in {"adamw", "cautious_adamw"}:
            return int(sum((m.numel() + v.numel()) * m.element_size() for m, v in zip(self.m, self.v)))
        return 0

    def transient_bytes_upper(self) -> int:
        param_bytes = int(sum(p.numel() * p.element_size() for p in self.params))
        if self.spec.optimizer == "cautious_adamw":
            # AdamW update, bool mask, masked update, scaled update upper bound.
            return int(self.state_bytes() + 4 * param_bytes + sum(p.numel() for p in self.params))
        if self.spec.optimizer == "adamw":
            return int(self.state_bytes() + 2 * param_bytes)
        if self.spec.optimizer == "row_column_norm_proxy":
            matrix_aux = sum((p.shape[0] + p.reshape(p.shape[0], -1).shape[1]) * p.element_size() for p in self.params if p.ndim >= 2)
            return int(param_bytes + matrix_aux)
        if self.spec.optimizer == "gradient_centralization_control":
            matrix_aux = sum(p.shape[0] * p.element_size() for p in self.params if p.ndim >= 2)
            return int(param_bytes + matrix_aux)
        return int(param_bytes)

    def _adamw_update(self, idx: int, grad: torch.Tensor) -> torch.Tensor:
        b1 = self.spec.beta1
        b2 = self.spec.beta2
        b1_corr = max(1.0 - b1**self.step_idx, EPS)
        b2_corr = max(1.0 - b2**self.step_idx, EPS)
        m = self.m[idx]
        v = self.v[idx]
        m.mul_(b1).add_(grad, alpha=1.0 - b1)
        v.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
        return (m / b1_corr) / ((v / b2_corr).sqrt().add(1.0e-8))

    @staticmethod
    def _cautious(update: torch.Tensor, grad: torch.Tensor) -> tuple[torch.Tensor, float]:
        mask = update.mul(grad).gt(0)
        kept = int(mask.sum().item())
        if kept == 0:
            return torch.zeros_like(update), 0.0
        return update.mul(mask).mul(float(mask.numel()) / float(kept)), kept / float(mask.numel())

    def _proxy_update(self, p: torch.nn.Parameter, grad: torch.Tensor) -> torch.Tensor:
        if self.spec.optimizer == "row_column_norm_proxy":
            if grad.ndim >= 2:
                matrix = grad.reshape(grad.shape[0], -1)
                return diag.row_column_normalized(matrix, self.rowcol_iters).reshape_as(grad)
            return diag.unit_fro(grad)
        if self.spec.optimizer == "scalar_norm_control":
            return diag.unit_fro(grad)
        if self.spec.optimizer == "gradient_centralization_control":
            if grad.ndim >= 2:
                matrix = grad.reshape(grad.shape[0], -1)
                return diag.gradient_centralized(matrix).reshape_as(grad)
            return diag.unit_fro(grad)
        if self.spec.optimizer == "trust_ratio_layerwise_control":
            scale = float(p.detach().norm().item()) / max(float(grad.norm().item()), EPS)
            return grad * scale
        raise ValueError(self.spec.optimizer)

    @torch.no_grad()
    def step(self) -> dict[str, float]:
        self.step_idx += 1
        row_cvs: list[float] = []
        col_cvs: list[float] = []
        row_ratios: list[float] = []
        col_ratios: list[float] = []
        cos_scalar: list[float] = []
        cos_rowcol: list[float] = []
        cos_adamw: list[float] = []
        cos_gc: list[float] = []
        cos_trust: list[float] = []
        keep_fracs: list[float] = []
        update_norms: list[float] = []
        for idx, p in enumerate(self.params):
            if p.grad is None:
                continue
            grad = p.grad
            if not torch.isfinite(grad).all():
                raise FloatingPointError("nonfinite gradient")
            if self.spec.weight_decay:
                p.mul_(1.0 - self.spec.lr * self.spec.weight_decay)
            if self.spec.optimizer in {"adamw", "cautious_adamw"}:
                update = self._adamw_update(idx, grad)
                if self.spec.optimizer == "cautious_adamw":
                    update, keep = self._cautious(update, grad)
                    keep_fracs.append(keep)
            else:
                update = self._proxy_update(p, grad)

            if grad.ndim >= 2:
                gm = grad.reshape(grad.shape[0], -1)
                um = update.reshape(update.shape[0], -1)
                row_stats = diag.dispersion_stats(gm.norm(dim=1), "row")
                col_stats = diag.dispersion_stats(gm.norm(dim=0), "column")
                row_cvs.append(float(row_stats["row_norm_cv"]))
                col_cvs.append(float(col_stats["column_norm_cv"]))
                row_ratios.append(float(row_stats["row_norm_p90_p10_ratio"]))
                col_ratios.append(float(col_stats["column_norm_p90_p10_ratio"]))
                scalar = diag.unit_fro(gm)
                rowcol = diag.row_column_normalized(gm, self.rowcol_iters)
                adamw_first = diag.adamw_first_step(gm)
                gc = diag.gradient_centralized(gm)
                trust = gm * (float(p.detach().reshape(p.shape[0], -1).norm().item()) / max(float(gm.norm().item()), EPS))
                cos_scalar.append(diag.cosine(um, scalar))
                cos_rowcol.append(diag.cosine(um, rowcol))
                cos_adamw.append(diag.cosine(um, adamw_first))
                cos_gc.append(diag.cosine(um, gc))
                cos_trust.append(diag.cosine(um, trust))
            update_norms.append(float(update.norm().item()))
            p.add_(update, alpha=-self.spec.lr)
        return {
            "row_norm_cv_mean": diag.finite_mean(row_cvs),
            "column_norm_cv_mean": diag.finite_mean(col_cvs),
            "row_norm_p90_p10_ratio_mean": diag.finite_mean(row_ratios),
            "column_norm_p90_p10_ratio_mean": diag.finite_mean(col_ratios),
            "update_cosine_to_scalar_normalized_mean": diag.finite_mean(cos_scalar),
            "update_cosine_to_row_column_mean": diag.finite_mean(cos_rowcol),
            "update_cosine_to_adamw_style_mean": diag.finite_mean(cos_adamw),
            "update_cosine_to_gradient_centralized_mean": diag.finite_mean(cos_gc),
            "update_cosine_to_trust_ratio_mean": diag.finite_mean(cos_trust),
            "mask_keep_frac": diag.finite_mean(keep_fracs) if keep_fracs else float("nan"),
            "update_norm_mean": diag.finite_mean(update_norms),
        }


def parse_csv_floats(text: str) -> tuple[float, ...]:
    vals = tuple(float(part.strip()) for part in text.split(",") if part.strip())
    if not vals:
        raise ValueError("expected float CSV")
    return vals


def parse_csv_ints(text: str) -> tuple[int, ...]:
    vals = tuple(int(part.strip()) for part in text.split(",") if part.strip())
    if not vals:
        raise ValueError("expected int CSV")
    return vals


def parse_cells(text: str) -> tuple[SmokeCell, ...]:
    cells: list[SmokeCell] = []
    for part in text.split(","):
        item = part.strip()
        if not item:
            continue
        task, width = item.split(":")
        if task not in diag.TASKS:
            raise ValueError(f"unknown task {task}")
        cells.append(SmokeCell(task, int(width)))
    if len(cells) < 3:
        raise ValueError("expected at least three compact cells for the 2/3 decision rule")
    return tuple(cells)


def set_seed(seed: int, threads: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True, warn_only=True)


def split_task(task: object, seed: int, train_size: int, eval_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed * 97 + 11)
    idx = rng.permutation(int(task.x.shape[0]))
    n_train = min(train_size, len(idx) // 2)
    n_eval = min(eval_size, len(idx) - n_train)
    train_idx = torch.tensor(idx[:n_train], dtype=torch.long)
    eval_idx = torch.tensor(idx[n_train : n_train + n_eval], dtype=torch.long)
    return task.x[train_idx], task.y[train_idx], task.x[eval_idx], task.y[eval_idx]


def make_batches(num_examples: int, batch_size: int, steps: int, seed: int, salt: int) -> list[torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed * 1_000_003 + salt)
    return [torch.randint(0, num_examples, (batch_size,), generator=gen) for _ in range(steps)]


def evaluate(model: torch.nn.Module, x: torch.Tensor, y: torch.Tensor, batch_size: int = 512) -> tuple[float, float]:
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
            correct += int((logits.argmax(dim=1) == yb).sum().item())
            total += int(yb.numel())
    return loss_sum / max(total, 1), correct / max(total, 1)


def auc(points: list[tuple[int, float]], budget: int) -> float:
    pts = sorted((max(0, min(int(x), budget)), float(y)) for x, y in points if math.isfinite(float(y)))
    if not pts:
        return float("nan")
    if pts[0][0] > 0:
        pts.insert(0, (0, pts[0][1]))
    if pts[-1][0] < budget:
        pts.append((budget, pts[-1][1]))
    area = 0.0
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        area += 0.5 * (y0 + y1) * max(0, x1 - x0)
    return area / max(budget, 1)


def make_specs(cfg: SmokeConfig) -> list[SmokeSpec]:
    return [SmokeSpec(method, lr, wd) for method in METHODS for wd in cfg.weight_decays for lr in cfg.lrs]


def run_one(
    cfg: SmokeConfig,
    cell: SmokeCell,
    seed: int,
    spec: SmokeSpec,
    base_state: dict[str, torch.Tensor],
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_eval: torch.Tensor,
    y_eval: torch.Tensor,
    classes: int,
    batches: list[torch.Tensor],
) -> tuple[dict[str, object], list[dict[str, object]]]:
    set_seed(seed * 10_000 + cell.width, cfg.torch_threads)
    model = diag.TinyMLP(x_train.shape[1], cell.width, classes)
    model.load_state_dict({k: v.detach().clone() for k, v in base_state.items()})
    opt = SmokeOptimizer(model.parameters(), spec, cfg.rowcol_iters)
    eval_points: list[tuple[int, float]] = []
    curve_rows: list[dict[str, object]] = []
    step_stats: dict[str, list[float]] = {}
    nonfinite = 0
    examples = 0
    next_eval = 0
    started = time.perf_counter()
    for step, idx in enumerate(batches):
        if examples >= next_eval:
            loss_eval, acc_eval = evaluate(model, x_eval, y_eval)
            eval_points.append((examples, loss_eval))
            curve_rows.append({
                "source": SOURCE,
                "run_id": cfg.run_id,
                "task": cell.task,
                "architecture": "tiny_mlp_digits",
                "width": cell.width,
                "seed": seed,
                "optimizer": spec.optimizer,
                "method_identity": spec.method_identity,
                "config_id": spec.config_id,
                "lr": spec.lr,
                "weight_decay": spec.weight_decay,
                "examples_seen": examples,
                "eval_loss": loss_eval,
                "eval_acc": acc_eval,
            })
            next_eval += cfg.eval_every_examples
        model.train()
        opt.zero_grad()
        logits = model(x_train[idx])
        loss = F.cross_entropy(logits, y_train[idx])
        if not torch.isfinite(loss):
            nonfinite += 1
            break
        loss.backward()
        try:
            info = opt.step()
        except FloatingPointError:
            nonfinite += 1
            break
        for key, value in info.items():
            if math.isfinite(float(value)):
                step_stats.setdefault(key, []).append(float(value))
        examples += min(cfg.batch_size, cfg.example_budget - examples)
    final_loss, final_acc = evaluate(model, x_eval, y_eval)
    eval_points.append((examples, final_loss))
    curve_rows.append({
        "source": SOURCE,
        "run_id": cfg.run_id,
        "task": cell.task,
        "architecture": "tiny_mlp_digits",
        "width": cell.width,
        "seed": seed,
        "optimizer": spec.optimizer,
        "method_identity": spec.method_identity,
        "config_id": spec.config_id,
        "lr": spec.lr,
        "weight_decay": spec.weight_decay,
        "examples_seen": examples,
        "eval_loss": final_loss,
        "eval_acc": final_acc,
    })
    row: dict[str, object] = {
        "source": SOURCE,
        "run_id": cfg.run_id,
        "task": cell.task,
        "architecture": "tiny_mlp_digits",
        "width": cell.width,
        "cell": cell.name,
        "seed": seed,
        "optimizer": spec.optimizer,
        "method_identity": spec.method_identity,
        "is_proxy": "true",
        "proxy_target": "MOGA",
        "normalization_axis": spec.normalization_axis,
        "config_id": spec.config_id,
        "lr": spec.lr,
        "weight_decay": spec.weight_decay,
        "schedule": "constant",
        "example_budget": cfg.example_budget,
        "examples_seen": examples,
        "batch_size": cfg.batch_size,
        "final_loss": final_loss,
        "final_acc": final_acc,
        "early_loss_auc": auc(eval_points, cfg.example_budget),
        "nonfinite_count": nonfinite,
        "state_bytes_persistent": opt.state_bytes(),
        "state_bytes_transient_upper": opt.transient_bytes_upper(),
        "persistent_bytes": opt.state_bytes(),
        "transient_bytes": opt.transient_bytes_upper(),
        "wall_time_sec": time.perf_counter() - started,
        "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
    }
    for key, values in step_stats.items():
        out_key = key if key.endswith("_mean") else f"{key}_mean"
        row[out_key] = diag.finite_mean(values)
    return row, curve_rows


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
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def aggregate_config_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, int, str, str], list[dict[str, object]]] = {}
    for row in rows:
        groups.setdefault((str(row["task"]), int(row["width"]), str(row["optimizer"]), str(row["config_id"])), []).append(row)
    out: list[dict[str, object]] = []
    metrics = (
        "final_loss",
        "final_acc",
        "early_loss_auc",
        "wall_time_sec",
        "row_norm_cv_mean",
        "column_norm_cv_mean",
        "row_norm_p90_p10_ratio_mean",
        "column_norm_p90_p10_ratio_mean",
        "update_cosine_to_scalar_normalized_mean",
        "update_cosine_to_row_column_mean",
        "update_cosine_to_adamw_style_mean",
        "update_cosine_to_gradient_centralized_mean",
        "update_cosine_to_trust_ratio_mean",
        "mask_keep_frac_mean",
        "update_norm_mean_mean",
    )
    for _, group in sorted(groups.items(), key=lambda item: tuple(map(str, item[0]))):
        first = group[0]
        row: dict[str, object] = {
            "source": SOURCE,
            "run_id": first["run_id"],
            "task": first["task"],
            "architecture": first["architecture"],
            "width": first["width"],
            "cell": first["cell"],
            "optimizer": first["optimizer"],
            "method_identity": first["method_identity"],
            "is_proxy": "true",
            "proxy_target": "MOGA",
            "normalization_axis": first["normalization_axis"],
            "config_id": first["config_id"],
            "lr": first["lr"],
            "weight_decay": first["weight_decay"],
            "schedule": "constant",
            "n": len(group),
            "state_bytes_persistent": first["state_bytes_persistent"],
            "state_bytes_transient_upper": first["state_bytes_transient_upper"],
            "persistent_bytes": first["persistent_bytes"],
            "transient_bytes": first["transient_bytes"],
            "nonfinite_count": sum(int(r["nonfinite_count"]) for r in group),
        }
        for metric in metrics:
            vals = [float(r[metric]) for r in group if metric in r and math.isfinite(float(r[metric]))]
            row[f"{metric}_mean"] = diag.finite_mean(vals)
            row[f"{metric}_std"] = diag.finite_std(vals)
        out.append(row)
    return out


def best_by_method(aggregate: list[dict[str, object]]) -> dict[tuple[str, int, str], dict[str, object]]:
    best: dict[tuple[str, int, str], dict[str, object]] = {}
    for row in aggregate:
        key = (str(row["task"]), int(row["width"]), str(row["optimizer"]))
        rank = (
            int(row["nonfinite_count"]),
            float(row["final_loss_mean"]),
            -float(row["final_acc_mean"]),
            float(row["early_loss_auc_mean"]),
        )
        prior = best.get(key)
        if prior is None:
            best[key] = row
            continue
        prior_rank = (
            int(prior["nonfinite_count"]),
            float(prior["final_loss_mean"]),
            -float(prior["final_acc_mean"]),
            float(prior["early_loss_auc_mean"]),
        )
        if rank < prior_rank:
            best[key] = row
    return best


def normalized_rows(best: dict[tuple[str, int, str], dict[str, object]]) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for task, width in sorted({(task, width) for task, width, _ in best}):
        ref = best[(task, width, "adamw")]
        for method in METHODS:
            cand = best[(task, width, method)]
            loss_gap = (float(cand["final_loss_mean"]) - float(ref["final_loss_mean"])) / max(abs(float(ref["final_loss_mean"])), EPS)
            acc_gap = float(cand["final_acc_mean"]) - float(ref["final_acc_mean"])
            early_gap = (float(cand["early_loss_auc_mean"]) - float(ref["early_loss_auc_mean"])) / max(abs(float(ref["early_loss_auc_mean"])), EPS)
            out.append({
                "source": SOURCE,
                "task": task,
                "architecture": cand["architecture"],
                "width": width,
                "seed": "",
                "optimizer": cand["optimizer"],
                "method_identity": cand["method_identity"],
                "is_proxy": "true",
                "proxy_target": "MOGA",
                "normalization_axis": cand["normalization_axis"],
                "config_id": cand["config_id"],
                "lr": cand["lr"],
                "weight_decay": cand["weight_decay"],
                "schedule": "constant",
                "final_loss": cand["final_loss_mean"],
                "final_acc": cand["final_acc_mean"],
                "early_loss_auc": cand["early_loss_auc_mean"],
                "ref_optimizer": "adamw",
                "ref_final_loss": ref["final_loss_mean"],
                "ref_final_acc": ref["final_acc_mean"],
                "ref_early_loss_auc": ref["early_loss_auc_mean"],
                "state_bytes_persistent": cand["state_bytes_persistent"],
                "state_bytes_transient_upper": cand["state_bytes_transient_upper"],
                "persistent_bytes": cand["persistent_bytes"],
                "transient_bytes": cand["transient_bytes"],
                "state_saving_vs_ref": 1.0 - float(cand["state_bytes_persistent"]) / max(float(ref["state_bytes_persistent"]), EPS),
                "loss_gap_vs_ref": loss_gap,
                "acc_gap_vs_ref_pp": acc_gap * 100.0,
                "early_auc_gap_vs_ref_frac": early_gap,
                "loss_ok": str(loss_gap <= 0.0),
                "acc_ok": str(acc_gap >= -0.005),
                "early_ok": str(early_gap <= 0.0),
                "state_ok": str(int(cand["state_bytes_persistent"]) <= int(ref["state_bytes_persistent"])),
                "not_dominated": "",
                "dominated_by": "",
                "gate_pass": "",
                "row_norm_cv_mean": cand.get("row_norm_cv_mean_mean", ""),
                "column_norm_cv_mean": cand.get("column_norm_cv_mean_mean", ""),
                "update_cosine_to_scalar_normalized_mean": cand.get("update_cosine_to_scalar_normalized_mean_mean", ""),
                "update_cosine_to_row_column_mean": cand.get("update_cosine_to_row_column_mean_mean", ""),
                "update_cosine_to_adamw_style_mean": cand.get("update_cosine_to_adamw_style_mean_mean", ""),
                "update_cosine_to_gradient_centralized_mean": cand.get("update_cosine_to_gradient_centralized_mean_mean", ""),
                "update_cosine_to_trust_ratio_mean": cand.get("update_cosine_to_trust_ratio_mean_mean", ""),
                "mask_keep_frac_mean": cand.get("mask_keep_frac_mean_mean", ""),
                "no_training_diagnostic_label": "cpu_training_smoke",
            })
    return out


def seed_sidecar(rows: list[dict[str, object]], best: dict[tuple[str, int, str], dict[str, object]]) -> list[dict[str, object]]:
    by_key = {
        (str(r["task"]), int(r["width"]), str(r["optimizer"]), str(r["config_id"]), int(r["seed"])): r
        for r in rows
    }
    out: list[dict[str, object]] = []
    refs = ("adamw", "scalar_norm_control", "cautious_adamw")
    for task, width in sorted({(task, width) for task, width, _ in best}):
        for ref_method in refs:
            ref_best = best[(task, width, ref_method)]
            cand_best = best[(task, width, ROWCOL_METHOD)]
            loss_signs: list[str] = []
            acc_signs: list[str] = []
            early_signs: list[str] = []
            for seed in sorted({int(r["seed"]) for r in rows if str(r["task"]) == task and int(r["width"]) == width}):
                cand = by_key[(task, width, ROWCOL_METHOD, str(cand_best["config_id"]), seed)]
                ref = by_key[(task, width, ref_method, str(ref_best["config_id"]), seed)]
                loss_delta = float(cand["final_loss"]) - float(ref["final_loss"])
                acc_delta = (float(cand["final_acc"]) - float(ref["final_acc"])) * 100.0
                early_delta = (float(cand["early_loss_auc"]) - float(ref["early_loss_auc"])) / max(abs(float(ref["early_loss_auc"])), EPS)
                loss_signs.append("-" if loss_delta < 0 else "+" if loss_delta > 0 else "0")
                acc_signs.append("+" if acc_delta > 0 else "-" if acc_delta < 0 else "0")
                early_signs.append("-" if early_delta < 0 else "+" if early_delta > 0 else "0")
                out.append({
                    "source": SOURCE,
                    "task": task,
                    "architecture": "tiny_mlp_digits",
                    "width": width,
                    "seed": seed,
                    "optimizer": ROWCOL_METHOD,
                    "ref_optimizer": ref_method,
                    "candidate_config_id": cand_best["config_id"],
                    "ref_config_id": ref_best["config_id"],
                    "final_loss_delta": loss_delta,
                    "final_acc_delta_pp": acc_delta,
                    "early_auc_delta_frac": early_delta,
                })
            out.append({
                "source": SOURCE,
                "task": task,
                "architecture": "tiny_mlp_digits",
                "width": width,
                "seed": "signs",
                "optimizer": ROWCOL_METHOD,
                "ref_optimizer": ref_method,
                "candidate_config_id": cand_best["config_id"],
                "ref_config_id": ref_best["config_id"],
                "final_loss_delta": "".join(loss_signs),
                "final_acc_delta_pp": "".join(acc_signs),
                "early_auc_delta_frac": "".join(early_signs),
            })
    return out


def gate_rows(best: dict[tuple[str, int, str], dict[str, object]]) -> tuple[list[dict[str, object]], dict[str, object]]:
    rows: list[dict[str, object]] = []
    passed = 0
    cells = sorted({(task, width) for task, width, _ in best})
    for task, width in cells:
        rowcol = best[(task, width, ROWCOL_METHOD)]
        scalar = best[(task, width, "scalar_norm_control")]
        adamw = best[(task, width, "adamw")]
        cadam = best[(task, width, "cautious_adamw")]
        loss_better_scalar = float(rowcol["final_loss_mean"]) < float(scalar["final_loss_mean"])
        loss_better_adamw = float(rowcol["final_loss_mean"]) < float(adamw["final_loss_mean"])
        acc_no_harm_scalar = float(rowcol["final_acc_mean"]) >= float(scalar["final_acc_mean"]) - 0.005
        acc_no_harm_adamw = float(rowcol["final_acc_mean"]) >= float(adamw["final_acc_mean"]) - 0.005
        early_ok = float(rowcol["early_loss_auc_mean"]) <= min(float(scalar["early_loss_auc_mean"]), float(adamw["early_loss_auc_mean"]))
        cadam_metric_dominated = (
            float(cadam["final_loss_mean"]) <= float(rowcol["final_loss_mean"])
            and float(cadam["final_acc_mean"]) >= float(rowcol["final_acc_mean"]) - 1.0e-12
            and float(cadam["early_loss_auc_mean"]) <= float(rowcol["early_loss_auc_mean"])
        )
        cell_pass = bool(loss_better_scalar and loss_better_adamw and acc_no_harm_scalar and acc_no_harm_adamw and early_ok and not cadam_metric_dominated)
        passed += int(cell_pass)
        rows.append({
            "source": SOURCE,
            "task": task,
            "width": width,
            "cell": f"{task}_w{width}",
            "rowcol_config_id": rowcol["config_id"],
            "scalar_config_id": scalar["config_id"],
            "adamw_config_id": adamw["config_id"],
            "cautious_adamw_config_id": cadam["config_id"],
            "rowcol_final_loss": rowcol["final_loss_mean"],
            "scalar_final_loss": scalar["final_loss_mean"],
            "adamw_final_loss": adamw["final_loss_mean"],
            "cautious_adamw_final_loss": cadam["final_loss_mean"],
            "rowcol_final_acc": rowcol["final_acc_mean"],
            "scalar_final_acc": scalar["final_acc_mean"],
            "adamw_final_acc": adamw["final_acc_mean"],
            "cautious_adamw_final_acc": cadam["final_acc_mean"],
            "rowcol_early_loss_auc": rowcol["early_loss_auc_mean"],
            "scalar_early_loss_auc": scalar["early_loss_auc_mean"],
            "adamw_early_loss_auc": adamw["early_loss_auc_mean"],
            "cautious_adamw_early_loss_auc": cadam["early_loss_auc_mean"],
            "loss_better_scalar": loss_better_scalar,
            "loss_better_adamw": loss_better_adamw,
            "acc_no_harm_scalar": acc_no_harm_scalar,
            "acc_no_harm_adamw": acc_no_harm_adamw,
            "early_auc_no_harm_vs_scalar_and_adamw": early_ok,
            "cautious_adamw_metric_dominated": cadam_metric_dominated,
            "cell_pass": cell_pass,
        })
    required = math.ceil((2.0 / 3.0) * len(cells))
    decision = "continue_rowcol_smoke_signal" if passed >= required else "archive_rowcol_smoke"
    return rows, {
        "decision": decision,
        "passed_cells": passed,
        "total_cells": len(cells),
        "required_cells": required,
        "rule": "continue only if row+column beats scalar-normalized and tuned AdamW with no final accuracy harm and is not C-AdamW metric-dominated on at least 2/3 compact cells",
        "selected_candidate": ROWCOL_METHOD,
        "selection_reason": "The no-training diagnostic showed row+column had the lowest row/column-candidate cosine to scalar or AdamW controls in each compact cell.",
    }


def run_methodology_gate(normalized_path: Path, seed_path: Path, out_dir: Path) -> dict[str, object]:
    cmd = [
        sys.executable,
        "/workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py",
        "--normalized-csv",
        str(normalized_path),
        "--seed-csv",
        str(seed_path),
        "--source",
        SOURCE,
        "--out-dir",
        str(out_dir),
    ]
    proc = subprocess.run(cmd, check=False, text=True, capture_output=True)
    return {
        "command": " ".join(shlex.quote(part) for part in cmd),
        "returncode": proc.returncode,
        "stdout": proc.stdout[-2000:],
        "stderr": proc.stderr[-2000:],
        "summary_path": str(out_dir / "summary.json"),
    }


def md_table(rows: list[dict[str, object]], columns: list[tuple[str, str]]) -> list[str]:
    lines = [
        "| " + " | ".join(label for label, _ in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        vals: list[str] = []
        for _, key in columns:
            val = row.get(key, "")
            if isinstance(val, float):
                vals.append(f"{val:.4g}")
            else:
                vals.append(str(val))
        lines.append("| " + " | ".join(vals) + " |")
    return lines


def append_report(cfg: SmokeConfig, artifacts: dict[str, str], gate: dict[str, object], gate_rows_: list[dict[str, object]], normalized: list[dict[str, object]], sidecar: list[dict[str, object]], methodology: dict[str, object], wall: float) -> None:
    best_rows = sorted(normalized, key=lambda r: (str(r["task"]), int(r["width"]), str(r["optimizer"])))
    signs = [r for r in sidecar if str(r["seed"]) == "signs"]
    lines: list[str] = [
        "",
        "## Accepted CPU Training Smoke Addendum",
        "",
        f"Decision: **{gate['decision']}**.",
        f"Run ID: `{cfg.run_id}`. Runtime: `{wall:.2f}` seconds on CPU.",
        f"Selected candidate: `{gate['selected_candidate']}`. Reason: {gate['selection_reason']}",
        "This smoke used training updates, but the row/column, scalar, gradient-centralization, and trust-ratio methods used no momentum. AdamW and C-AdamW were included as tuned controls with matched LR/WD budget.",
        "",
        "### Commands",
        "",
        "```bash",
        "uv run python -m py_compile /workspace/research/cycle-rowcol-matrix-normalization/rowcol_matrix_normalization_smoke.py",
        cfg.command,
    ]
    if methodology.get("command"):
        lines.append(str(methodology["command"]).replace(sys.executable, "uv run python"))
    lines += [
        "```",
        "",
        "### Smoke Gate",
        "",
        f"- Rule: {gate['rule']}",
        f"- Passed cells: `{gate['passed_cells']}/{gate['total_cells']}`; required: `{gate['required_cells']}`.",
        "",
    ]
    lines += md_table(
        gate_rows_,
        [
            ("cell", "cell"),
            ("rowcol loss", "rowcol_final_loss"),
            ("scalar loss", "scalar_final_loss"),
            ("AdamW loss", "adamw_final_loss"),
            ("C-AdamW loss", "cautious_adamw_final_loss"),
            ("rowcol acc", "rowcol_final_acc"),
            ("AdamW acc", "adamw_final_acc"),
            ("rowcol AUC", "rowcol_early_loss_auc"),
            ("pass", "cell_pass"),
        ],
    )
    lines += ["", "### Winner Configs", ""]
    lines += md_table(
        best_rows,
        [
            ("task", "task"),
            ("width", "width"),
            ("method", "optimizer"),
            ("config", "config_id"),
            ("loss", "final_loss"),
            ("acc", "final_acc"),
            ("AUC", "early_loss_auc"),
            ("state", "state_bytes_persistent"),
            ("transient", "state_bytes_transient_upper"),
        ],
    )
    lines += ["", "### Seed Signs For Row+Column Candidate", ""]
    lines += md_table(
        signs,
        [
            ("task", "task"),
            ("width", "width"),
            ("ref", "ref_optimizer"),
            ("loss signs", "final_loss_delta"),
            ("acc signs", "final_acc_delta_pp"),
            ("AUC signs", "early_auc_delta_frac"),
        ],
    )
    lines += [
        "",
        "### Methodology Gate",
        "",
        f"- Output: `{artifacts['methodology_gate']}`",
        f"- Return code: `{methodology.get('returncode')}`",
        "",
        "### Smoke Artifacts",
        "",
    ]
    for name, value in artifacts.items():
        lines.append(f"- `{name}`: `{value}`")
    lines += [
        "",
        "### Smoke Recommendation",
        "",
    ]
    if gate["decision"] == "continue_rowcol_smoke_signal":
        lines.append("Continue only to a stricter pilot with more seeds and a wider fair-LR sidecar; this smoke is not enough for an optimizer claim.")
    else:
        lines.append("Archive the row/column-normalized training direction for now. It did not satisfy the accepted smoke gate against scalar-normalized, tuned AdamW, and C-AdamW controls.")
    lines += [
        "",
        "### Smoke Limitations",
        "",
        "- Compact sklearn digits cells only; no image CNN, transformer, GPU, or long-run convergence evidence.",
        "- The row/column candidate is a local proxy using per-matrix row+column norm equalization and scalar bias updates.",
        "- LR/WD budget is matched across methods, but the grid is intentionally small to keep the accepted smoke sub-minute.",
        "- C-AdamW dominance is evaluated by metrics, not by persistent bytes; row/column has lower persistent state.",
    ]
    marker = "\n## Accepted CPU Training Smoke Addendum\n"
    existing = cfg.report_path.read_text(encoding="utf-8") if cfg.report_path.exists() else ""
    if marker in existing:
        existing = existing.split(marker, 1)[0].rstrip() + "\n"
        text = existing + "\n".join(lines).lstrip() + "\n"
    else:
        text = existing.rstrip() + "\n" + "\n".join(lines) + "\n"
    cfg.report_path.write_text(text, encoding="utf-8")


def run(cfg: SmokeConfig) -> dict[str, object]:
    started = time.perf_counter()
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    logger = diag.JsonlLogger(cfg.output_dir / "events_smoke.jsonl", cfg.run_id)
    logger.write(
        "run_start",
        "setup",
        0,
        "starting",
        config={
            "cells": [c.name for c in cfg.cells],
            "seeds": cfg.seeds,
            "lrs": cfg.lrs,
            "weight_decays": cfg.weight_decays,
            "example_budget": cfg.example_budget,
            "batch_size": cfg.batch_size,
            "device": "cpu",
        },
        message="starting C69 accepted CPU training smoke",
    )
    specs = make_specs(cfg)
    raw_rows: list[dict[str, object]] = []
    curves: list[dict[str, object]] = []
    step = 0
    for cell in cfg.cells:
        task = diag.load_task(cell.task)
        for seed in cfg.seeds:
            set_seed(seed * 10_000 + cell.width, cfg.torch_threads)
            x_train, y_train, x_eval, y_eval = split_task(task, seed, cfg.train_size, cfg.eval_size)
            model = diag.TinyMLP(task.x.shape[1], cell.width, task.classes)
            base_state = {name: p.detach().clone() for name, p in model.state_dict().items()}
            steps = max(1, math.ceil(cfg.example_budget / cfg.batch_size))
            batches = make_batches(x_train.shape[0], cfg.batch_size, steps, seed, salt=cell.width + len(cell.task))
            for spec in specs:
                row, curve = run_one(cfg, cell, seed, spec, base_state, x_train, y_train, x_eval, y_eval, task.classes, batches)
                raw_rows.append(row)
                curves.extend(curve)
                step += 1
                logger.write(
                    "eval",
                    "eval",
                    step,
                    "ok" if int(row["nonfinite_count"]) == 0 else "warning",
                    metrics={
                        "task": cell.task,
                        "width": cell.width,
                        "seed": seed,
                        "optimizer": spec.optimizer,
                        "config_id": spec.config_id,
                        "final_loss": row["final_loss"],
                        "final_acc": row["final_acc"],
                        "early_loss_auc": row["early_loss_auc"],
                    },
                )
    config_agg = aggregate_config_rows(raw_rows)
    best = best_by_method(config_agg)
    normalized = normalized_rows(best)
    sidecar = seed_sidecar(raw_rows, best)
    gate_rows_, gate = gate_rows(best)
    artifacts = {
        "raw_seed_results": str(cfg.output_dir / "raw_seed_results.csv"),
        "eval_curves": str(cfg.output_dir / "eval_curves.csv"),
        "all_config_aggregate": str(cfg.output_dir / "all_config_aggregate.csv"),
        "normalized_smoke_aggregate": str(cfg.output_dir / "normalized_smoke_aggregate.csv"),
        "seed_sidecar": str(cfg.output_dir / "seed_sidecar.csv"),
        "smoke_gate": str(cfg.output_dir / "smoke_gate.csv"),
        "summary": str(cfg.output_dir / "summary_smoke.json"),
        "events": str(cfg.output_dir / "events_smoke.jsonl"),
        "methodology_gate": str(cfg.output_dir / "methodology_gate"),
        "report": str(cfg.report_path),
    }
    write_csv(Path(artifacts["raw_seed_results"]), raw_rows)
    write_csv(Path(artifacts["eval_curves"]), curves)
    write_csv(Path(artifacts["all_config_aggregate"]), config_agg)
    write_csv(Path(artifacts["normalized_smoke_aggregate"]), normalized)
    write_csv(Path(artifacts["seed_sidecar"]), sidecar)
    write_csv(Path(artifacts["smoke_gate"]), gate_rows_)
    methodology = run_methodology_gate(Path(artifacts["normalized_smoke_aggregate"]), Path(artifacts["seed_sidecar"]), Path(artifacts["methodology_gate"]))
    wall = time.perf_counter() - started
    summary = {
        "source": SOURCE,
        "run_id": cfg.run_id,
        "schema": SCHEMA,
        "command": cfg.command,
        "artifacts": artifacts,
        "gate": gate,
        "methodology_gate": methodology,
        "counts": {
            "raw_seed_rows": len(raw_rows),
            "all_config_aggregate_rows": len(config_agg),
            "normalized_rows": len(normalized),
            "seed_sidecar_rows": len(sidecar),
            "curve_rows": len(curves),
        },
        "runtime_sec": wall,
        "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "validation_tier": "cpu_training_smoke",
    }
    Path(artifacts["summary"]).write_text(json.dumps(diag.json_safe(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    append_report(cfg, artifacts, gate, gate_rows_, normalized, sidecar, methodology, wall)
    logger.write("run_end", "done", step, "completed", metrics={"runtime_sec": wall}, artifacts=artifacts, message=gate["decision"])
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", default="sklearn_digits10:32,sklearn_digits10:128,sklearn_digits_evenodd:128", type=parse_cells)
    parser.add_argument("--seeds", default="0,1", type=parse_csv_ints)
    parser.add_argument("--lrs", default="0.003,0.01,0.03", type=parse_csv_floats)
    parser.add_argument("--weight-decays", default="0,0.01", type=parse_csv_floats)
    parser.add_argument("--train-size", type=int, default=1024)
    parser.add_argument("--eval-size", type=int, default=512)
    parser.add_argument("--example-budget", type=int, default=512)
    parser.add_argument("--eval-every-examples", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--rowcol-iters", type=int, default=6)
    parser.add_argument("--run-id", default="")
    parser.add_argument("--output-dir", type=Path, default=Path(""))
    parser.add_argument("--report-path", type=Path, default=Path("/workspace/reports/C69_rowcol_matrix_normalization.md"))
    parser.add_argument("--command-label", default="")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_id = args.run_id or f"C69_rowcol_matrix_normalization_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_smoke"
    output_dir = args.output_dir or Path("/workspace/research/cycle-rowcol-matrix-normalization/artifacts") / run_id
    command = args.command_label or " ".join(shlex.quote(part) for part in [sys.executable, *sys.argv])
    cfg = SmokeConfig(
        cells=args.cells,
        seeds=args.seeds,
        lrs=args.lrs,
        weight_decays=args.weight_decays,
        train_size=args.train_size,
        eval_size=args.eval_size,
        example_budget=args.example_budget,
        eval_every_examples=args.eval_every_examples,
        batch_size=args.batch_size,
        torch_threads=args.torch_threads,
        rowcol_iters=args.rowcol_iters,
        output_dir=output_dir,
        report_path=args.report_path,
        run_id=run_id,
        command=command,
    )
    if len(cfg.seeds) < 2:
        raise ValueError("at least two paired seeds are required")
    if cfg.example_budget < cfg.batch_size:
        raise ValueError("example budget must cover at least one batch")
    summary = run(cfg)
    print(json.dumps(diag.json_safe({"run_id": cfg.run_id, "decision": summary["gate"]["decision"], "artifacts": summary["artifacts"]}), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
