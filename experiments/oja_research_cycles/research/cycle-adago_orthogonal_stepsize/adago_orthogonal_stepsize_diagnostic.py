#!/usr/bin/env python3
"""C86 AdaGO orthogonal-stepsize no-training diagnostic.

This diagnostic keeps parameters fixed, streams minibatch matrix gradients,
and compares Muon-family update directions plus scalar stepsize schedules.
The local AdaGO row is intentionally labeled as a proxy: it implements the
paper-level scalar accumulator equation but does not validate author code or
training behavior.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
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


SMALL = 1.0e-12
SOURCE_URL = "https://openreview.net/forum?id=280iEseqgx"
SOURCE_PDF_URL = "https://openreview.net/pdf?id=280iEseqgx"
SOURCE_TITLE = "AdaGrad Meets Muon: Adaptive Stepsizes for Orthogonal Updates"
SOURCE_PUBLISHED = "2025-09-22"
SOURCE_MODIFIED = "2025-12-01"
PROXY_WARNING = (
    "Local method is_proxy=true, proxy_target=AdaGO: this no-training diagnostic "
    "implements the paper-level scalar accumulator equation from the checked "
    "OpenReview source, but does not verify author code or train an optimizer."
)


@dataclass(frozen=True)
class Config:
    output_dir: Path
    report_path: Path
    run_id: str
    tasks: tuple[str, ...]
    seeds: tuple[int, ...]
    batches: int
    batch_size: int
    digits_train_size: int
    digits_eval_size: int
    hidden: int
    beta: float
    adam_beta1: float
    adam_beta2: float
    adam_eps: float
    adago_eta: float
    adago_eps_floor: float
    adago_v0: float
    adago_gamma: float
    muon_lr: float
    polar: str
    ns_steps: int
    torch_threads: int
    device: str
    analytic_noise: float
    analytic_spike: float


@dataclass
class MatrixState:
    adam_m: torch.Tensor
    adam_v: torch.Tensor
    muon_m: torch.Tensor
    adago_v2: float


@dataclass
class BatchRecord:
    task: str
    seed: int
    batch: int
    matrix: str
    shape: tuple[int, int]
    grad: torch.Tensor
    muon_unit: torch.Tensor
    updates: dict[str, torch.Tensor]
    adago_alpha: float
    adago_raw_alpha: float
    adago_v: float
    adago_grad_norm_clipped: float
    polar_rms: float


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


def utc_now_compact() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def parse_csv_ints(text: str) -> tuple[int, ...]:
    vals = tuple(int(x.strip()) for x in text.split(",") if x.strip())
    if not vals:
        raise ValueError("at least one seed is required")
    return vals


def parse_csv_strs(text: str) -> tuple[str, ...]:
    vals = tuple(x.strip() for x in text.split(",") if x.strip())
    if not vals:
        raise ValueError("at least one task is required")
    return vals


def set_deterministic(seed: int, torch_threads: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(torch_threads)
    torch.use_deterministic_algorithms(True)


def finite_values(values: Iterable[float]) -> list[float]:
    return [float(v) for v in values if math.isfinite(float(v))]


def finite_mean(values: Iterable[float]) -> float:
    vals = finite_values(values)
    return float(np.mean(vals)) if vals else float("nan")


def finite_median(values: Iterable[float]) -> float:
    vals = finite_values(values)
    return float(np.median(vals)) if vals else float("nan")


def finite_std(values: Iterable[float]) -> float:
    vals = finite_values(values)
    return float(np.std(vals, ddof=0)) if vals else float("nan")


def finite_cv(values: Iterable[float]) -> float:
    vals = finite_values(values)
    if not vals:
        return float("nan")
    mean = abs(float(np.mean(vals)))
    return float(np.std(vals, ddof=0) / max(mean, SMALL))


def flatten_dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.dot(a.reshape(-1), b.reshape(-1))


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    denom = torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b)
    if float(denom) <= SMALL or not torch.isfinite(denom):
        return float("nan")
    return float((flatten_dot(a, b) / denom).clamp(-1.0, 1.0).item())


def rms(x: torch.Tensor) -> float:
    if x.numel() == 0:
        return float("nan")
    return float(torch.sqrt(torch.mean(x.float().square())).item())


def safe_scale_to_rms(x: torch.Tensor, target_rms: float) -> torch.Tensor:
    current = torch.sqrt(torch.mean(x.float().square())).clamp_min(SMALL)
    return x * (float(target_rms) / current.to(dtype=x.dtype))


def safe_scale_to_norm(x: torch.Tensor, target_norm: float) -> torch.Tensor:
    current = torch.linalg.vector_norm(x).clamp_min(SMALL)
    return x * (float(target_norm) / current.to(dtype=x.dtype))


def sign_no_zero(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))


def zeropower_newton_schulz(g: torch.Tensor, steps: int) -> torch.Tensor:
    if steps <= 0:
        return g / torch.linalg.vector_norm(g).clamp_min(SMALL)
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.float()
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    x = x / torch.linalg.matrix_norm(x).clamp_min(SMALL)
    for _ in range(steps):
        aa = x @ x.T
        bb = b * aa + c * (aa @ aa)
        x = a * x + bb @ x
    if transposed:
        x = x.T
    return x.to(dtype=g.dtype)


def polar_factor(x: torch.Tensor, method: str, ns_steps: int) -> torch.Tensor:
    if method == "svd":
        u, _, vh = torch.linalg.svd(x.float(), full_matrices=False)
        return (u @ vh).to(dtype=x.dtype)
    if method == "newton_schulz":
        return zeropower_newton_schulz(x, ns_steps)
    raise ValueError(f"unknown polar method: {method}")


def polar_transient_bytes(shape: tuple[int, int], method: str) -> int:
    rows, cols = shape
    rank = min(rows, cols)
    numel = rows * cols
    if method == "svd":
        return int(4 * (3 * numel + rank + rows * rank + rank * cols))
    return int(4 * (3 * numel + 2 * rank * rank))


def scale_invariant_polar_residual(x: torch.Tensor) -> float:
    """Zero for any scalar multiple of a rectangular polar factor."""
    if x.ndim != 2 or min(x.shape) < 1:
        return float("nan")
    q = x.float()
    gram = q.T @ q if q.shape[0] >= q.shape[1] else q @ q.T
    diag_mean = torch.diagonal(gram).mean().clamp_min(SMALL)
    eye = torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
    residual = torch.linalg.matrix_norm(gram / diag_mean - eye) / math.sqrt(gram.shape[0])
    return float(residual.item())


def raw_orthogonality_residual(x: torch.Tensor) -> float:
    if x.ndim != 2 or min(x.shape) < 1:
        return float("nan")
    q = x.float()
    gram = q.T @ q if q.shape[0] >= q.shape[1] else q @ q.T
    eye = torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
    return float((torch.linalg.matrix_norm(gram - eye) / math.sqrt(gram.shape[0])).item())


def nonfinite_count(x: torch.Tensor) -> int:
    return int((~torch.isfinite(x)).sum().item())


def state_bytes(method: str, numel: int) -> int:
    matrix = numel * 4
    if method == "adamw_proxy":
        return int(2 * matrix)
    if method in {
        "muon_proxy",
        "sign_muon",
        "rms_rescaled_muon",
        "muon_fixed_adago_mean",
        "muon_fixed_adago_min",
        "muon_fixed_adago_max",
    }:
        return int(matrix)
    if method == "adago_proxy":
        return int(matrix + 8)
    if method.startswith("scalar_"):
        return 0
    return int(matrix)


def transient_bytes(method: str, shape: tuple[int, int], polar_method: str) -> int:
    numel = shape[0] * shape[1]
    base = numel * 4
    if method == "adamw_proxy":
        return int(3 * base)
    if method.startswith("scalar_"):
        return int(2 * base)
    if method in {
        "muon_proxy",
        "adago_proxy",
        "sign_muon",
        "rms_rescaled_muon",
        "muon_fixed_adago_mean",
        "muon_fixed_adago_min",
        "muon_fixed_adago_max",
    }:
        return int(base + polar_transient_bytes(shape, polar_method))
    return int(base)


def update_adam_state(
    state: MatrixState,
    grad: torch.Tensor,
    batch: int,
    beta1: float,
    beta2: float,
    eps: float,
) -> torch.Tensor:
    state.adam_m.mul_(beta1).add_(grad, alpha=1.0 - beta1)
    state.adam_v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
    m_hat = state.adam_m / max(1.0 - beta1**batch, SMALL)
    v_hat = state.adam_v / max(1.0 - beta2**batch, SMALL)
    return m_hat / (v_hat.sqrt() + eps)


def adago_alpha_update(state: MatrixState, grad: torch.Tensor, cfg: Config) -> tuple[float, float, float, float]:
    grad_norm = float(torch.linalg.vector_norm(grad).item())
    clipped = min(grad_norm, cfg.adago_gamma)
    state.adago_v2 += clipped * clipped
    v = math.sqrt(max(state.adago_v2, 0.0))
    raw_alpha = cfg.adago_eta * clipped / max(v, SMALL)
    alpha = max(cfg.adago_eps_floor, raw_alpha)
    return alpha, raw_alpha, v, clipped


def matrix_grads(model: nn.Module, loss: torch.Tensor) -> dict[str, torch.Tensor]:
    model.zero_grad(set_to_none=True)
    loss.backward()
    grads: dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        if param.grad is not None and param.ndim == 2 and min(param.shape) >= 2:
            grads[name] = param.grad.detach().cpu().clone()
    return grads


def sklearn_digits_stream(seed: int, cfg: Config) -> list[dict[str, torch.Tensor]]:
    device = torch.device(cfg.device)
    digits = load_digits()
    x = torch.tensor(digits.images, dtype=torch.float32).div_(16.0)
    y = torch.tensor(digits.target, dtype=torch.long)
    eval_n = min(cfg.digits_eval_size, max(1, len(y) // 5))
    train_n = min(cfg.digits_train_size, len(y) - eval_n)
    train_idx, _ = train_test_split(
        np.arange(len(y)),
        train_size=train_n,
        test_size=eval_n,
        stratify=y.numpy(),
        random_state=seed,
    )
    model = TinyMLP(in_dim=64, hidden=cfg.hidden).to(device)
    x_train = x[train_idx].to(device)
    y_train = y[train_idx].to(device)
    generator = torch.Generator(device="cpu").manual_seed(seed * 1_000_003 + 86)
    stream: list[dict[str, torch.Tensor]] = []
    for _ in range(cfg.batches):
        idx = torch.randint(0, x_train.shape[0], (cfg.batch_size,), generator=generator).to(device)
        logits = model(x_train[idx])
        loss = F.cross_entropy(logits, y_train[idx])
        stream.append(matrix_grads(model, loss))
    return stream


def analytic_spiked_stream(seed: int, cfg: Config) -> list[dict[str, torch.Tensor]]:
    gen = torch.Generator(device="cpu").manual_seed(seed * 1_000_003 + 8601)
    specs = {
        "analytic.square_32x32": (32, 32, 3),
        "analytic.wide_16x64": (16, 64, 4),
    }
    bases: dict[str, torch.Tensor] = {}
    for name, (rows, cols, rank) in specs.items():
        left = torch.randn(rows, rank, generator=gen)
        right = torch.randn(rank, cols, generator=gen)
        base = (left @ right) / math.sqrt(float(rank * rows * cols))
        bases[name] = base

    stream: list[dict[str, torch.Tensor]] = []
    for batch in range(1, cfg.batches + 1):
        grads: dict[str, torch.Tensor] = {}
        for name, base in bases.items():
            seasonal = 1.0 + 0.35 * math.sin(2.0 * math.pi * batch / max(cfg.batches, 2))
            spike = cfg.analytic_spike if batch in {3, max(4, cfg.batches // 2), cfg.batches} else 1.0
            noise = cfg.analytic_noise * torch.randn(base.shape, generator=gen)
            grads[name] = (seasonal * spike * base + noise).float()
        stream.append(grads)
    return stream


def gradient_stream(task: str, seed: int, cfg: Config) -> list[dict[str, torch.Tensor]]:
    if task == "sklearn_digits":
        return sklearn_digits_stream(seed, cfg)
    if task == "analytic_spiked":
        return analytic_spiked_stream(seed, cfg)
    raise ValueError(f"unsupported task: {task}")


def process_stream(task: str, seed: int, stream: list[dict[str, torch.Tensor]], cfg: Config) -> list[BatchRecord]:
    states: dict[str, MatrixState] = {}
    records: list[BatchRecord] = []
    for batch_idx, grads in enumerate(stream, start=1):
        for matrix, grad in grads.items():
            if matrix not in states:
                states[matrix] = MatrixState(
                    adam_m=torch.zeros_like(grad),
                    adam_v=torch.zeros_like(grad),
                    muon_m=torch.zeros_like(grad),
                    adago_v2=cfg.adago_v0 * cfg.adago_v0,
                )
            state = states[matrix]
            adamw = update_adam_state(
                state,
                grad,
                batch_idx,
                cfg.adam_beta1,
                cfg.adam_beta2,
                cfg.adam_eps,
            )
            state.muon_m.mul_(cfg.beta).add_(grad, alpha=1.0 - cfg.beta)
            muon_unit = polar_factor(state.muon_m, cfg.polar, cfg.ns_steps)
            polar_unit_rms = rms(muon_unit)
            alpha, raw_alpha, adago_v, clipped = adago_alpha_update(state, grad, cfg)
            adago = muon_unit * alpha
            sign_muon = polar_factor(sign_no_zero(state.muon_m), cfg.polar, cfg.ns_steps) * cfg.muon_lr
            muon = muon_unit * cfg.muon_lr
            grad_rms = rms(grad)
            rms_rescaled_muon = safe_scale_to_rms(muon_unit, grad_rms)
            scalar_grad_to_adago_norm = safe_scale_to_norm(grad, float(torch.linalg.vector_norm(adago).item()))
            scalar_grad_to_adamw_rms = safe_scale_to_rms(grad, rms(adamw))
            updates = {
                "adago_proxy": adago,
                "muon_proxy": muon,
                "rms_rescaled_muon": rms_rescaled_muon,
                "adamw_proxy": adamw,
                "sign_muon": sign_muon,
                "scalar_grad_to_adago_norm": scalar_grad_to_adago_norm,
                "scalar_grad_to_adamw_rms": scalar_grad_to_adamw_rms,
            }
            records.append(
                BatchRecord(
                    task=task,
                    seed=seed,
                    batch=batch_idx,
                    matrix=matrix,
                    shape=(int(grad.shape[0]), int(grad.shape[1])),
                    grad=grad,
                    muon_unit=muon_unit,
                    updates=updates,
                    adago_alpha=alpha,
                    adago_raw_alpha=raw_alpha,
                    adago_v=adago_v,
                    adago_grad_norm_clipped=clipped,
                    polar_rms=polar_unit_rms,
                )
            )
    return records


def add_fixed_scalar_controls(records: list[BatchRecord]) -> dict[tuple[str, int, str], dict[str, float]]:
    alpha_stats: dict[tuple[str, int, str], dict[str, float]] = {}
    grouped: dict[tuple[str, int, str], list[float]] = {}
    for rec in records:
        grouped.setdefault((rec.task, rec.seed, rec.matrix), []).append(rec.adago_alpha)
    for key, alphas in grouped.items():
        alpha_stats[key] = {
            "mean": finite_mean(alphas),
            "min": min(alphas),
            "max": max(alphas),
            "std": finite_std(alphas),
            "cv": finite_cv(alphas),
        }
    for rec in records:
        stats = alpha_stats[(rec.task, rec.seed, rec.matrix)]
        rec.updates["muon_fixed_adago_mean"] = rec.muon_unit * stats["mean"]
        rec.updates["muon_fixed_adago_min"] = rec.muon_unit * stats["min"]
        rec.updates["muon_fixed_adago_max"] = rec.muon_unit * stats["max"]
    return alpha_stats


def method_identity(method: str) -> tuple[str, bool, str]:
    identities = {
        "adago_proxy": ("AdaGO-like scalar accumulator proxy: alpha_t * polar(momentum)", True, "AdaGO"),
        "muon_proxy": ("Muon proxy: constant scalar times polar(momentum)", True, "Muon"),
        "rms_rescaled_muon": ("RMS-rescaled Muon: polar(momentum) scaled to current gradient RMS", True, "RMS-rescaled Muon"),
        "adamw_proxy": ("AdamW-style bias-corrected first/second moment proxy", True, "AdamW"),
        "sign_muon": ("sign-Muon control: polar(sign(momentum))", True, "sign-Muon"),
        "scalar_grad_to_adago_norm": ("scalar raw-gradient control matched to AdaGO update norm", False, ""),
        "scalar_grad_to_adamw_rms": ("scalar raw-gradient control matched to AdamW update RMS", False, ""),
        "muon_fixed_adago_mean": ("fixed scalar Muon control using AdaGO stream mean alpha", False, ""),
        "muon_fixed_adago_min": ("fixed scalar Muon control using AdaGO stream min alpha", False, ""),
        "muon_fixed_adago_max": ("fixed scalar Muon control using AdaGO stream max alpha", False, ""),
    }
    return identities[method]


def diagnostic_rows(
    records: list[BatchRecord],
    alpha_stats: dict[tuple[str, int, str], dict[str, float]],
    cfg: Config,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for rec in records:
        refs = rec.updates
        grad_norm = float(torch.linalg.vector_norm(rec.grad).item())
        grad_rms = rms(rec.grad)
        adago_norm = float(torch.linalg.vector_norm(refs["adago_proxy"]).item())
        adamw_rms = rms(refs["adamw_proxy"])
        adago_rms = rms(refs["adago_proxy"])
        stats = alpha_stats[(rec.task, rec.seed, rec.matrix)]
        for method, update in refs.items():
            identity, is_proxy, proxy_target = method_identity(method)
            update_norm = float(torch.linalg.vector_norm(update).item())
            update_rms = rms(update)
            dot = float(flatten_dot(rec.grad, update).item())
            descent_alignment = dot / max(grad_norm * update_norm, SMALL)
            effective_scalar = update_rms / max(rec.polar_rms, SMALL)
            row = {
                "run_id": cfg.run_id,
                "source_url": SOURCE_URL,
                "source_pdf_url": SOURCE_PDF_URL,
                "source_published_date": SOURCE_PUBLISHED,
                "source_modified_date": SOURCE_MODIFIED,
                "proxy_warning": PROXY_WARNING if method == "adago_proxy" else "",
                "method": method,
                "method_identity": identity,
                "is_proxy": is_proxy,
                "proxy_target": proxy_target,
                "task": rec.task,
                "cell": rec.task,
                "seed": rec.seed,
                "batch": rec.batch,
                "matrix": rec.matrix,
                "shape": "x".join(str(x) for x in rec.shape),
                "grad_norm": grad_norm,
                "grad_rms": grad_rms,
                "update_norm": update_norm,
                "update_rms": update_rms,
                "adamw_update_rms": adamw_rms,
                "adago_update_rms": adago_rms,
                "rms_to_gradient": update_rms / max(grad_rms, SMALL),
                "rms_to_adamw": update_rms / max(adamw_rms, SMALL),
                "rms_to_adago": update_rms / max(adago_rms, SMALL),
                "rms_rel_error_to_adago": abs(update_rms - adago_rms) / max(adago_rms, SMALL),
                "norm_rel_error_to_adago": abs(update_norm - adago_norm) / max(adago_norm, SMALL),
                "effective_scalar": effective_scalar,
                "adago_alpha": rec.adago_alpha,
                "adago_raw_alpha": rec.adago_raw_alpha,
                "adago_v": rec.adago_v,
                "adago_grad_norm_clipped": rec.adago_grad_norm_clipped,
                "adago_alpha_mean_for_stream": stats["mean"],
                "adago_alpha_min_for_stream": stats["min"],
                "adago_alpha_max_for_stream": stats["max"],
                "adago_alpha_cv_for_stream": stats["cv"],
                "update_cosine_to_adago": cosine(update, refs["adago_proxy"]),
                "update_cosine_to_muon": cosine(update, refs["muon_proxy"]),
                "update_cosine_to_rms_rescaled_muon": cosine(update, refs["rms_rescaled_muon"]),
                "update_cosine_to_adamw": cosine(update, refs["adamw_proxy"]),
                "update_cosine_to_sign_muon": cosine(update, refs["sign_muon"]),
                "update_cosine_to_scalar_grad_to_adago_norm": cosine(update, refs["scalar_grad_to_adago_norm"]),
                "update_cosine_to_fixed_adago_mean": cosine(update, refs["muon_fixed_adago_mean"]),
                "predicted_decrease": dot,
                "neg_grad_dot_parameter_delta": dot,
                "descent_alignment": descent_alignment,
                "decrease_per_update_norm": dot / max(update_norm, SMALL),
                "decrease_per_grad_norm": dot / max(grad_norm, SMALL),
                "polar_residual": scale_invariant_polar_residual(update),
                "raw_orthogonality_residual": raw_orthogonality_residual(update),
                "persistent_bytes": state_bytes(method, int(rec.grad.numel())),
                "transient_bytes": transient_bytes(method, rec.shape, cfg.polar),
                "nonfinite_count": nonfinite_count(update),
                "polar_method": cfg.polar,
                "ns_steps": cfg.ns_steps,
                "beta": cfg.beta,
                "adam_beta1": cfg.adam_beta1,
                "adam_beta2": cfg.adam_beta2,
                "adago_eta": cfg.adago_eta,
                "adago_eps_floor": cfg.adago_eps_floor,
                "adago_v0": cfg.adago_v0,
                "adago_gamma": cfg.adago_gamma,
            }
            rows.append(row)
    return rows


def sidecar_rows(records: list[BatchRecord], alpha_stats: dict[tuple[str, int, str], dict[str, float]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for rec in records:
        stats = alpha_stats[(rec.task, rec.seed, rec.matrix)]
        rows.append(
            {
                "run_id": "",
                "task": rec.task,
                "seed": rec.seed,
                "batch": rec.batch,
                "matrix": rec.matrix,
                "shape": "x".join(str(x) for x in rec.shape),
                "grad_norm": float(torch.linalg.vector_norm(rec.grad).item()),
                "grad_rms": rms(rec.grad),
                "polar_rms": rec.polar_rms,
                "adago_alpha": rec.adago_alpha,
                "adago_raw_alpha": rec.adago_raw_alpha,
                "adago_v": rec.adago_v,
                "adago_grad_norm_clipped": rec.adago_grad_norm_clipped,
                "stream_alpha_mean": stats["mean"],
                "stream_alpha_min": stats["min"],
                "stream_alpha_max": stats["max"],
                "stream_alpha_cv": stats["cv"],
            }
        )
    return rows


def aggregate_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, str, str], list[dict[str, object]]] = {}
    for row in rows:
        groups.setdefault((str(row["task"]), str(row["matrix"]), str(row["method"])), []).append(row)
    metric_names = [
        "update_cosine_to_adago",
        "update_cosine_to_muon",
        "update_cosine_to_rms_rescaled_muon",
        "update_cosine_to_adamw",
        "update_cosine_to_sign_muon",
        "update_cosine_to_scalar_grad_to_adago_norm",
        "update_cosine_to_fixed_adago_mean",
        "rms_to_gradient",
        "rms_to_adamw",
        "rms_to_adago",
        "rms_rel_error_to_adago",
        "norm_rel_error_to_adago",
        "effective_scalar",
        "adago_alpha",
        "adago_alpha_cv_for_stream",
        "predicted_decrease",
        "descent_alignment",
        "decrease_per_update_norm",
        "decrease_per_grad_norm",
        "polar_residual",
        "raw_orthogonality_residual",
        "update_rms",
        "grad_rms",
    ]
    out: list[dict[str, object]] = []
    for (task, matrix, method), items in sorted(groups.items()):
        row: dict[str, object] = {
            "task": task,
            "matrix": matrix,
            "shape": items[0]["shape"],
            "method": method,
            "method_identity": items[0]["method_identity"],
            "is_proxy": items[0]["is_proxy"],
            "proxy_target": items[0]["proxy_target"],
            "rows": len(items),
            "persistent_bytes": items[0]["persistent_bytes"],
            "transient_bytes": items[0]["transient_bytes"],
            "nonfinite_count": sum(int(x["nonfinite_count"]) for x in items),
        }
        for metric in metric_names:
            vals = [float(x[metric]) for x in items]
            row[f"{metric}_mean"] = finite_mean(vals)
            row[f"{metric}_median"] = finite_median(vals)
            row[f"{metric}_std"] = finite_std(vals)
            row[f"{metric}_cv"] = finite_cv(vals)
        out.append(row)
    return out


def make_gate_rows(agg: list[dict[str, object]]) -> list[dict[str, object]]:
    by_key = {(r["task"], r["matrix"], r["method"]): r for r in agg}
    keys = sorted({(r["task"], r["matrix"]) for r in agg})
    out: list[dict[str, object]] = []
    for task, matrix in keys:
        ada = by_key.get((task, matrix, "adago_proxy"))
        fixed_mean = by_key.get((task, matrix, "muon_fixed_adago_mean"))
        fixed_min = by_key.get((task, matrix, "muon_fixed_adago_min"))
        fixed_max = by_key.get((task, matrix, "muon_fixed_adago_max"))
        rms_muon = by_key.get((task, matrix, "rms_rescaled_muon"))
        muon = by_key.get((task, matrix, "muon_proxy"))
        if ada is None:
            continue
        ada_dec = float(ada["decrease_per_grad_norm_mean"])
        def rel_diff(row: dict[str, object] | None) -> float:
            if row is None:
                return float("nan")
            return abs(float(row["decrease_per_grad_norm_mean"]) - ada_dec) / max(abs(ada_dec), SMALL)
        out.append(
            {
                "task": task,
                "matrix": matrix,
                "shape": ada["shape"],
                "adago_cos_to_muon": ada["update_cosine_to_muon_median"],
                "adago_cos_to_rms_muon": ada["update_cosine_to_rms_rescaled_muon_median"],
                "adago_cos_to_fixed_mean": ada["update_cosine_to_fixed_adago_mean_median"],
                "adago_alpha_mean": ada["adago_alpha_mean"],
                "adago_alpha_min": float("nan"),
                "adago_alpha_max": float("nan"),
                "adago_alpha_cv": ada["effective_scalar_cv"],
                "adago_descent_alignment": ada["descent_alignment_mean"],
                "adago_decrease_per_grad_norm": ada_dec,
                "fixed_mean_rel_diff": rel_diff(fixed_mean),
                "fixed_min_rel_diff": rel_diff(fixed_min),
                "fixed_max_rel_diff": rel_diff(fixed_max),
                "rms_muon_rel_diff": rel_diff(rms_muon),
                "muon_rel_diff": rel_diff(muon),
                "adago_state_bytes": ada["persistent_bytes"],
                "muon_state_bytes": muon["persistent_bytes"] if muon is not None else float("nan"),
                "adamw_state_bytes": by_key[(task, matrix, "adamw_proxy")]["persistent_bytes"]
                if (task, matrix, "adamw_proxy") in by_key
                else float("nan"),
                "nonfinite": ada["nonfinite_count"],
            }
        )
    return out


def fix_gate_rows_minmax(gate_rows: list[dict[str, object]], sidecar: list[dict[str, object]]) -> None:
    grouped: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in sidecar:
        grouped.setdefault((str(row["task"]), str(row["matrix"])), []).append(row)
    for row in gate_rows:
        items = grouped[(str(row["task"]), str(row["matrix"]))]
        alphas = [float(x["adago_alpha"]) for x in items]
        row["adago_alpha_min"] = min(alphas)
        row["adago_alpha_max"] = max(alphas)


def gate_decision(gate_rows: list[dict[str, object]], agg: list[dict[str, object]]) -> dict[str, object]:
    if not gate_rows:
        return {"decision": "stop", "smoke_proposed": False, "reason": "no AdaGO proxy rows were produced"}
    cos_to_muon = finite_median(float(r["adago_cos_to_muon"]) for r in gate_rows)
    cos_to_rms = finite_median(float(r["adago_cos_to_rms_muon"]) for r in gate_rows)
    fixed_mean_rel = finite_median(float(r["fixed_mean_rel_diff"]) for r in gate_rows)
    rms_rel = finite_median(float(r["rms_muon_rel_diff"]) for r in gate_rows)
    alpha_cv = finite_median(float(r["adago_alpha_cv"]) for r in gate_rows)
    nonfinite = sum(int(r["nonfinite"]) for r in gate_rows)
    ada_rows = [r for r in agg if r["method"] == "adago_proxy"]
    polar_residual = finite_median(float(r["polar_residual_mean"]) for r in ada_rows)
    state_ratios = [
        float(r["adago_state_bytes"]) / max(float(r["muon_state_bytes"]), 1.0)
        for r in gate_rows
        if math.isfinite(float(r["muon_state_bytes"]))
    ]
    state_vs_muon = finite_median(state_ratios)

    if nonfinite:
        reason = "AdaGO proxy produced nonfinite updates in the no-training stream."
    elif cos_to_muon >= 0.999:
        reason = "AdaGO is directionally identical to Muon here; only the scalar schedule changes."
    elif fixed_mean_rel <= 0.05 and rms_rel <= 0.15:
        reason = "Fixed/RMS scalar controls match the no-training predicted-decrease signal."
    else:
        reason = "AdaGO shows a scalar schedule signal not matched by fixed/RMS controls."

    has_distinct_advantage = cos_to_muon < 0.999 and fixed_mean_rel > 0.05 and rms_rel > 0.15
    decision = "propose_tiny_smoke" if has_distinct_advantage and nonfinite == 0 else "stop"
    return {
        "decision": decision,
        "smoke_proposed": decision == "propose_tiny_smoke",
        "reason": reason,
        "median_adago_cos_to_muon": cos_to_muon,
        "median_adago_cos_to_rms_rescaled_muon": cos_to_rms,
        "median_fixed_mean_rel_diff": fixed_mean_rel,
        "median_rms_muon_rel_diff": rms_rel,
        "median_adago_alpha_cv": alpha_cv,
        "median_adago_polar_residual": polar_residual,
        "state_vs_muon_ratio": state_vs_muon,
        "nonfinite_count": nonfinite,
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def fmt(value: object, digits: int = 4) -> str:
    try:
        val = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(val):
        return "nan"
    return f"{val:.{digits}g}"


def markdown_table(rows: list[dict[str, object]], columns: list[tuple[str, str]], limit: int | None = None) -> list[str]:
    selected = rows[:limit] if limit is not None else rows
    lines = [
        "| " + " | ".join(title for title, _ in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in selected:
        lines.append("| " + " | ".join(fmt(row[key]) if isinstance(row.get(key), (int, float)) else str(row.get(key, "")) for _, key in columns) + " |")
    return lines


def write_source_notes(path: Path) -> None:
    lines = [
        "# C86 Source Notes",
        "",
        f"- Source: {SOURCE_TITLE}",
        f"- OpenReview URL: {SOURCE_URL}",
        f"- PDF URL checked: {SOURCE_PDF_URL}",
        f"- Published: {SOURCE_PUBLISHED}",
        f"- Modified: {SOURCE_MODIFIED}",
        "- Checked mechanism: Algorithm 1 updates momentum `M_t = mu M_(t-1) + (1 - mu) G_t`, accumulates `v_t^2 = v_(t-1)^2 + min(||G_t||^2, gamma^2)`, forms `O_t = Orth(M_t)`, and uses scalar step `max(eps, eta * min(||G_t||, gamma) / v_t) * O_t`.",
        "- Local boundary: this diagnostic is a proxy and does not train or validate official code.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def render_report(
    cfg: Config,
    elapsed_sec: float,
    command: str,
    artifacts: dict[str, str],
    agg: list[dict[str, object]],
    gate_rows: list[dict[str, object]],
    gate: dict[str, object],
) -> str:
    method_order = {
        "adago_proxy": 0,
        "muon_proxy": 1,
        "rms_rescaled_muon": 2,
        "muon_fixed_adago_mean": 3,
        "muon_fixed_adago_min": 4,
        "muon_fixed_adago_max": 5,
        "adamw_proxy": 6,
        "sign_muon": 7,
        "scalar_grad_to_adago_norm": 8,
        "scalar_grad_to_adamw_rms": 9,
    }
    selected_agg = sorted(
        agg,
        key=lambda r: (str(r["task"]), str(r["matrix"]), method_order.get(str(r["method"]), 99)),
    )
    lines = [
        "# C86 AdaGO Orthogonal-Stepsize Diagnostic",
        "",
        "## Source and Proxy Boundary",
        "",
        f"- Source: [{SOURCE_TITLE}]({SOURCE_URL}).",
        f"- Published: {SOURCE_PUBLISHED}; OpenReview modified date used: {SOURCE_MODIFIED}.",
        f"- Source notes artifact: `{artifacts['source_notes']}`.",
        f"- Proxy warning: {PROXY_WARNING}",
        "- The local AdaGO row is `is_proxy=true`, `proxy_target=AdaGO`.",
        "- No optimizer training, parameter update, official code check, or GPU run was performed.",
        "",
        "## Proxy Equation",
        "",
        "- Gradient stream: fixed sklearn digits MLP plus cheap analytic spiked matrix streams; parameters stay fixed.",
        f"- Shared Muon momentum: `M_t={cfg.beta} M_(t-1)+(1-{cfg.beta}) G_t`.",
        "- Orthogonal update: `O_t=polar(M_t)` using the rectangular SVD polar factor for this run.",
        f"- AdaGO proxy scalar accumulator: `v_t^2=v_(t-1)^2+min(||G_t||_F^2, gamma^2)`, with `v0={cfg.adago_v0}`, `gamma={cfg.adago_gamma}`.",
        f"- AdaGO proxy step: `alpha_t=max({cfg.adago_eps_floor}, {cfg.adago_eta} * min(||G_t||_F, gamma) / v_t)` and update direction to subtract is `alpha_t O_t`.",
        f"- Muon proxy: `{cfg.muon_lr} * O_t`; sign-Muon: `{cfg.muon_lr} * polar(sign(M_t))`.",
        "- RMS-rescaled Muon control: `O_t` scaled to the current raw-gradient RMS.",
        "- Fixed scalar controls: `O_t` scaled to AdaGO's per-stream mean, min, and max alpha.",
        "- Scalar/RMS controls: raw gradient scaled to AdaGO update norm or AdamW update RMS.",
        "- `predicted_decrease` is `<grad, update_to_subtract>`; equivalently it is `-<grad, parameter_delta>` for `parameter_delta=-update_to_subtract`.",
        "",
        "## Commands",
        "",
        "```bash",
        "uv run python -m py_compile research/cycle-adago_orthogonal_stepsize/adago_orthogonal_stepsize_diagnostic.py",
        command,
        "```",
        "",
        "## Run",
        "",
        f"- Run ID: `{cfg.run_id}`.",
        f"- Device: `{cfg.device}`; torch threads: {cfg.torch_threads}; elapsed: {elapsed_sec:.2f} sec.",
        f"- Tasks: {', '.join(cfg.tasks)}; seeds: {', '.join(str(s) for s in cfg.seeds)}; batches per seed: {cfg.batches}; batch size: {cfg.batch_size}.",
        f"- Normalized rows: {sum(int(r['rows']) for r in agg)}.",
        "",
        "## Gate Metrics",
        "",
    ]
    gate_cols = [
        ("task", "task"),
        ("matrix", "matrix"),
        ("cos Muon", "adago_cos_to_muon"),
        ("alpha mean", "adago_alpha_mean"),
        ("alpha min", "adago_alpha_min"),
        ("alpha max", "adago_alpha_max"),
        ("alpha CV", "adago_alpha_cv"),
        ("align", "adago_descent_alignment"),
        ("fixed mean diff", "fixed_mean_rel_diff"),
        ("RMS diff", "rms_muon_rel_diff"),
        ("state bytes", "adago_state_bytes"),
    ]
    lines.extend(markdown_table(gate_rows, gate_cols))
    lines.extend(
        [
            "",
            "## Method Aggregate",
            "",
        ]
    )
    agg_cols = [
        ("task", "task"),
        ("matrix", "matrix"),
        ("method", "method"),
        ("cos AdaGO", "update_cosine_to_adago_median"),
        ("cos Muon", "update_cosine_to_muon_median"),
        ("RMS/AdaGO", "rms_to_adago_mean"),
        ("dec/grad", "decrease_per_grad_norm_mean"),
        ("align", "descent_alignment_mean"),
        ("polar residual", "polar_residual_mean"),
        ("state bytes", "persistent_bytes"),
        ("nonfinite", "nonfinite_count"),
    ]
    lines.extend(markdown_table(selected_agg, agg_cols, limit=80))
    lines.extend(
        [
            "",
            "## Gate Decision",
            "",
            f"- Decision: **{gate['decision']}**.",
            f"- Smoke proposed: **{'yes' if gate['smoke_proposed'] else 'no'}**.",
            f"- Reason: {gate['reason']}",
            f"- Median AdaGO cosine to Muon: {fmt(gate['median_adago_cos_to_muon'])}.",
            f"- Median AdaGO cosine to RMS-rescaled Muon: {fmt(gate['median_adago_cos_to_rms_rescaled_muon'])}.",
            f"- Median fixed-mean relative predicted-decrease difference: {fmt(gate['median_fixed_mean_rel_diff'])}.",
            f"- Median RMS-rescaled relative predicted-decrease difference: {fmt(gate['median_rms_muon_rel_diff'])}.",
            f"- Median AdaGO alpha CV: {fmt(gate['median_adago_alpha_cv'])}.",
            f"- Median AdaGO polar residual: {fmt(gate['median_adago_polar_residual'])}.",
            f"- AdaGO persistent state vs Muon: {fmt(gate['state_vs_muon_ratio'])}x.",
            f"- Nonfinite count: {gate['nonfinite_count']}.",
            "",
            "## Artifacts",
            "",
        ]
    )
    for name, path in artifacts.items():
        lines.append(f"- `{name}`: `{path}`")
    lines.extend(
        [
            "",
            "## Changed Files",
            "",
            "- `research/cycle-adago_orthogonal_stepsize/adago_orthogonal_stepsize_diagnostic.py`",
            "- `reports/C86_adago_orthogonal_stepsize.md`",
            "- `research/cycle-adago_orthogonal_stepsize/C86_status.md`",
            "",
            "## Limitations",
            "",
            "- This is a no-training analytic/gradient-stream diagnostic; it cannot establish convergence, final loss, or tuned LR behavior.",
            "- The AdaGO row is a paper-equation proxy and is not an official implementation check.",
            "- SVD polar on CPU gives exact local geometry but does not test Newton-Schulz approximation, bf16, GPU kernels, distributed behavior, or large models.",
            "- AdamW and scalar controls are local direction proxies without weight decay or parameter-update side effects.",
            "",
            "## Recommendation",
            "",
        ]
    )
    if gate["smoke_proposed"]:
        lines.append("Propose only a tiny smoke because the scalar schedule signal was not matched by fixed/RMS controls in this diagnostic.")
    else:
        lines.append("Stop C86 at the diagnostic. AdaGO's local update is Muon with a one-scalar schedule; the no-training evidence does not justify a training smoke over fixed/RMS scalar controls.")
    lines.append("")
    return "\n".join(lines)


def write_status(path: Path, gate: dict[str, object], artifacts: dict[str, str]) -> None:
    lines = [
        "# C86 Status",
        "",
        f"- Decision: {gate['decision']}",
        f"- Smoke proposed: {'yes' if gate['smoke_proposed'] else 'no'}",
        f"- Reason: {gate['reason']}",
        f"- Summary: `{artifacts['summary']}`",
        f"- Report: `/workspace/reports/C86_adago_orthogonal_stepsize.md`",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def run_diagnostic(cfg: Config) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]], dict[str, object], float]:
    started = time.perf_counter()
    all_records: list[BatchRecord] = []
    for task in cfg.tasks:
        for seed in cfg.seeds:
            set_deterministic(seed, cfg.torch_threads)
            stream = gradient_stream(task, seed, cfg)
            all_records.extend(process_stream(task, seed, stream, cfg))
    alpha_stats = add_fixed_scalar_controls(all_records)
    rows = diagnostic_rows(all_records, alpha_stats, cfg)
    sidecar = sidecar_rows(all_records, alpha_stats)
    for row in sidecar:
        row["run_id"] = cfg.run_id
    agg = aggregate_rows(rows)
    gate_rows = make_gate_rows(agg)
    fix_gate_rows_minmax(gate_rows, sidecar)
    gate = gate_decision(gate_rows, agg)
    elapsed = time.perf_counter() - started
    return rows, sidecar, agg, {"gate_rows": gate_rows, "gate": gate}, elapsed


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/workspace/research/cycle-adago_orthogonal_stepsize"))
    parser.add_argument("--report-path", type=Path, default=Path("/workspace/reports/C86_adago_orthogonal_stepsize.md"))
    parser.add_argument("--run-id", default=f"C86_adago_orthogonal_stepsize_{utc_now_compact()}")
    parser.add_argument("--tasks", type=parse_csv_strs, default=parse_csv_strs("sklearn_digits,analytic_spiked"))
    parser.add_argument("--seeds", type=parse_csv_ints, default=parse_csv_ints("0,1,2"))
    parser.add_argument("--batches", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--digits-train-size", type=int, default=1200)
    parser.add_argument("--digits-eval-size", type=int, default=360)
    parser.add_argument("--hidden", type=int, default=96)
    parser.add_argument("--beta", type=float, default=0.95)
    parser.add_argument("--adam-beta1", type=float, default=0.9)
    parser.add_argument("--adam-beta2", type=float, default=0.95)
    parser.add_argument("--adam-eps", type=float, default=1.0e-8)
    parser.add_argument("--adago-eta", type=float, default=1.0)
    parser.add_argument("--adago-eps-floor", type=float, default=1.0e-8)
    parser.add_argument("--adago-v0", type=float, default=1.0e-8)
    parser.add_argument("--adago-gamma", type=float, default=float("inf"))
    parser.add_argument("--muon-lr", type=float, default=1.0)
    parser.add_argument("--polar", choices=("svd", "newton_schulz"), default="svd")
    parser.add_argument("--ns-steps", type=int, default=5)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--analytic-noise", type=float, default=0.03)
    parser.add_argument("--analytic-spike", type=float, default=4.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    cfg = Config(**vars(args))
    if cfg.device != "cpu":
        raise ValueError("C86 diagnostic is constrained to CPU only")
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    cfg.report_path.parent.mkdir(parents=True, exist_ok=True)

    rows, sidecar, agg, gate_bundle, elapsed_sec = run_diagnostic(cfg)
    gate_rows = list(gate_bundle["gate_rows"])  # type: ignore[index]
    gate = dict(gate_bundle["gate"])  # type: ignore[index]

    artifacts = {
        "normalized_rows": str(cfg.output_dir / "normalized_diagnostic_rows.csv"),
        "seed_batch_sidecar": str(cfg.output_dir / "seed_batch_sidecar.csv"),
        "aggregate_metrics": str(cfg.output_dir / "aggregate_metrics.csv"),
        "gate_metrics": str(cfg.output_dir / "gate_metrics.csv"),
        "summary": str(cfg.output_dir / "summary.json"),
        "source_notes": str(cfg.output_dir / "source_notes.md"),
        "status": str(cfg.output_dir / "C86_status.md"),
    }
    write_csv(Path(artifacts["normalized_rows"]), rows)
    write_csv(Path(artifacts["seed_batch_sidecar"]), sidecar)
    write_csv(Path(artifacts["aggregate_metrics"]), agg)
    write_csv(Path(artifacts["gate_metrics"]), gate_rows)
    write_source_notes(Path(artifacts["source_notes"]))

    command = "uv run python " + " ".join(shlex.quote(x) for x in sys.argv)
    summary = {
        "run_id": cfg.run_id,
        "source": {
            "title": SOURCE_TITLE,
            "url": SOURCE_URL,
            "pdf_url": SOURCE_PDF_URL,
            "published": SOURCE_PUBLISHED,
            "modified": SOURCE_MODIFIED,
        },
        "proxy_warning": PROXY_WARNING,
        "config": {
            "tasks": list(cfg.tasks),
            "seeds": list(cfg.seeds),
            "batches": cfg.batches,
            "batch_size": cfg.batch_size,
            "device": cfg.device,
            "torch_threads": cfg.torch_threads,
            "beta": cfg.beta,
            "adago_eta": cfg.adago_eta,
            "adago_eps_floor": cfg.adago_eps_floor,
            "adago_v0": cfg.adago_v0,
            "adago_gamma": cfg.adago_gamma if math.isfinite(cfg.adago_gamma) else "inf",
            "polar": cfg.polar,
            "ns_steps": cfg.ns_steps,
        },
        "elapsed_sec": elapsed_sec,
        "rows": len(rows),
        "artifacts": artifacts,
        "gate": gate,
        "command": command,
    }
    write_json(Path(artifacts["summary"]), summary)
    report = render_report(cfg, elapsed_sec, command, artifacts, agg, gate_rows, gate)
    cfg.report_path.write_text(report, encoding="utf-8")
    write_status(Path(artifacts["status"]), gate, artifacts)

    print(json.dumps({"run_id": cfg.run_id, "gate": gate, "artifacts": artifacts}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
