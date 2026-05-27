#!/usr/bin/env python3
"""C83 AdaMuon update-geometry no-training diagnostic.

This is a local proxy diagnostic, not an official AdaMuon implementation.
It keeps model parameters fixed, streams minibatch gradients through shadow
optimizer states, and measures whether an AdaMuon-like matrix update is
geometrically distinct from Muon/sign/RMS controls before spending training
budget.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shlex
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


EPS = 1.0e-12
SOURCE_URL = "https://openreview.net/forum?id=OpxVAHFmkL"
SOURCE_TITLE = "AdaMuon: Adaptive Muon Optimizer"
SOURCE_MODIFIED = "2026-02-11"
PROXY_WARNING = (
    "Local AdaMuon is_proxy=true: this diagnostic follows the public OpenReview "
    "algorithm text at a proxy level, but does not verify author code or exact "
    "implementation details."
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
    eps: float
    rms_target: float
    polar: str
    ns_steps: int
    torch_threads: int
    device: str


@dataclass(frozen=True)
class TaskData:
    name: str
    in_dim: int
    hidden: int
    x_train: torch.Tensor
    y_train: torch.Tensor
    source: str


@dataclass
class MatrixState:
    adam_m: torch.Tensor
    adam_v: torch.Tensor
    c_adam_m: torch.Tensor
    c_adam_v: torch.Tensor
    muon_m: torch.Tensor
    adamuon_m: torch.Tensor
    adamuon_v: torch.Tensor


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


def set_deterministic(seed: int, torch_threads: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(torch_threads)
    torch.use_deterministic_algorithms(True)


def parse_csv_ints(text: str) -> tuple[int, ...]:
    vals = tuple(int(p.strip()) for p in text.split(",") if p.strip())
    if not vals:
        raise ValueError("at least one seed is required")
    return vals


def parse_csv_strs(text: str) -> tuple[str, ...]:
    vals = tuple(p.strip() for p in text.split(",") if p.strip())
    if not vals:
        raise ValueError("at least one task is required")
    return vals


def finite_mean(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.mean(vals)) if vals else float("nan")


def finite_median(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.median(vals)) if vals else float("nan")


def flatten_dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.dot(a.reshape(-1), b.reshape(-1))


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    denom = torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b)
    if float(denom) <= EPS or not torch.isfinite(denom):
        return float("nan")
    return float((flatten_dot(a, b) / denom).clamp(-1.0, 1.0).item())


def rms(x: torch.Tensor) -> float:
    if x.numel() == 0:
        return float("nan")
    val = torch.sqrt(torch.mean(x.float().square()))
    return float(val.item())


def safe_scale_to_rms(x: torch.Tensor, target_rms: float) -> torch.Tensor:
    current = torch.sqrt(torch.mean(x.float().square())).clamp_min(EPS)
    return x * (float(target_rms) / current.to(dtype=x.dtype))


def safe_scale_to_norm(x: torch.Tensor, target_norm: torch.Tensor) -> torch.Tensor:
    return x * (target_norm.to(dtype=x.dtype) / torch.linalg.vector_norm(x).clamp_min(EPS))


def sign_no_zero(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))


def zeropower_newton_schulz(g: torch.Tensor, steps: int) -> torch.Tensor:
    if steps <= 0:
        return g / torch.linalg.vector_norm(g).clamp_min(EPS)
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.float()
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    x = x / torch.linalg.matrix_norm(x).clamp_min(EPS)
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
    r = min(rows, cols)
    n = rows * cols
    if method == "svd":
        return int(4 * (3 * n + r + rows * r + r * cols))
    return int(4 * (3 * n + 2 * r * r))


def scale_invariant_polar_residual(x: torch.Tensor) -> float:
    """Zero for any scalar multiple of a rectangular polar factor."""
    if x.ndim != 2 or min(x.shape) < 1:
        return float("nan")
    q = x.float()
    if q.shape[0] >= q.shape[1]:
        gram = q.T @ q
    else:
        gram = q @ q.T
    diag_mean = torch.diagonal(gram).mean().clamp_min(EPS)
    eye = torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
    residual = torch.linalg.matrix_norm(gram / diag_mean - eye) / math.sqrt(gram.shape[0])
    return float(residual.item())


def raw_orthogonality_residual(x: torch.Tensor) -> float:
    if x.ndim != 2 or min(x.shape) < 1:
        return float("nan")
    q = x.float()
    if q.shape[0] >= q.shape[1]:
        gram = q.T @ q
    else:
        gram = q @ q.T
    eye = torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
    return float((torch.linalg.matrix_norm(gram - eye) / math.sqrt(gram.shape[0])).item())


def nonfinite_count(x: torch.Tensor) -> int:
    return int((~torch.isfinite(x)).sum().item())


def state_bytes(method: str, numel: int) -> int:
    if method in {"adamw_proxy", "c_adamw_local", "adamuon_proxy"}:
        return int(2 * numel * 4)
    if method in {"muon_proxy", "sign_muon", "rms_rescaled_muon"}:
        return int(numel * 4)
    return 0


def transient_bytes(method: str, shape: tuple[int, int], polar_method: str) -> int:
    numel = shape[0] * shape[1]
    base = int(numel * 4)
    if method == "adamw_proxy":
        return int(3 * base)
    if method == "c_adamw_local":
        return int(4 * base)
    if method == "muon_proxy":
        return int(base + polar_transient_bytes(shape, polar_method))
    if method == "sign_muon":
        return int(2 * base + polar_transient_bytes(shape, polar_method))
    if method == "rms_rescaled_muon":
        return int(2 * base + polar_transient_bytes(shape, polar_method))
    if method == "adamuon_proxy":
        return int(5 * base + polar_transient_bytes(shape, polar_method))
    return int(base)


def load_digits_task(seed: int, cfg: Config) -> TaskData:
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
    return TaskData(
        name="sklearn_digits",
        in_dim=64,
        hidden=cfg.hidden,
        x_train=x[train_idx],
        y_train=y[train_idx],
        source="sklearn.datasets.load_digits",
    )


def load_task(name: str, seed: int, cfg: Config) -> TaskData:
    if name == "sklearn_digits":
        return load_digits_task(seed, cfg)
    raise ValueError(f"unsupported task for this CPU diagnostic: {name}")


def matrix_grads(model: nn.Module, loss: torch.Tensor) -> dict[str, torch.Tensor]:
    model.zero_grad(set_to_none=True)
    loss.backward()
    grads: dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        if param.grad is not None and param.ndim == 2 and min(param.shape) >= 2:
            grads[name] = param.grad.detach().cpu().clone()
    return grads


def update_adam_state(
    m: torch.Tensor,
    v: torch.Tensor,
    grad: torch.Tensor,
    batch: int,
    beta1: float,
    beta2: float,
    eps: float,
) -> torch.Tensor:
    m.mul_(beta1).add_(grad, alpha=1.0 - beta1)
    v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
    m_hat = m / max(1.0 - beta1**batch, EPS)
    v_hat = v / max(1.0 - beta2**batch, EPS)
    return m_hat / (v_hat.sqrt() + eps)


def make_method_rows(
    cfg: Config,
    task: str,
    seed: int,
    batch: int,
    matrix_name: str,
    grad: torch.Tensor,
    state: MatrixState,
) -> list[dict[str, object]]:
    shape = tuple(int(x) for x in grad.shape)
    numel = int(grad.numel())
    adamw = update_adam_state(
        state.adam_m, state.adam_v, grad, batch, cfg.adam_beta1, cfg.adam_beta2, cfg.eps
    )
    c_adamw_base = update_adam_state(
        state.c_adam_m, state.c_adam_v, grad, batch, cfg.adam_beta1, cfg.adam_beta2, cfg.eps
    )
    c_mask = (c_adamw_base * grad) > 0
    c_keep = float(c_mask.float().mean().item())
    c_adamw = torch.where(c_mask, c_adamw_base, torch.zeros_like(c_adamw_base))
    if c_keep > 0.0:
        c_adamw = c_adamw / c_keep

    state.muon_m.mul_(cfg.beta).add_(grad)
    muon = polar_factor(state.muon_m, cfg.polar, cfg.ns_steps)
    sign_muon = polar_factor(sign_no_zero(state.muon_m), cfg.polar, cfg.ns_steps)
    rms_rescaled_muon = safe_scale_to_rms(muon, cfg.rms_target)

    state.adamuon_m.mul_(cfg.beta).add_(grad)
    adamuon_o = polar_factor(sign_no_zero(state.adamuon_m), cfg.polar, cfg.ns_steps)
    state.adamuon_v.mul_(cfg.beta).addcmul_(adamuon_o, adamuon_o, value=1.0 - cfg.beta)
    adamuon_hat = adamuon_o / (state.adamuon_v.sqrt() + cfg.eps)
    adamuon = safe_scale_to_rms(adamuon_hat, cfg.rms_target)

    adamw_rms = rms(adamw)
    grad_rms = rms(grad)
    scalar_rms_grad = safe_scale_to_rms(grad, adamw_rms)
    scalar_norm_grad = safe_scale_to_norm(grad, torch.linalg.vector_norm(adamw))
    scalar_fixed_rms_grad = safe_scale_to_rms(grad, cfg.rms_target)

    updates = {
        "adamw_proxy": adamw,
        "c_adamw_local": c_adamw,
        "muon_proxy": muon,
        "sign_muon": sign_muon,
        "rms_rescaled_muon": rms_rescaled_muon,
        "scalar_rms_grad_to_adamw": scalar_rms_grad,
        "scalar_norm_grad_to_adamw": scalar_norm_grad,
        "scalar_fixed_rms_grad": scalar_fixed_rms_grad,
        "adamuon_proxy": adamuon,
    }
    identities = {
        "adamw_proxy": ("AdamW-style bias-corrected first/second moment proxy", False, ""),
        "c_adamw_local": ("local C-AdamW cautious mask over AdamW proxy", False, ""),
        "muon_proxy": ("Muon proxy: polar(momentum)", True, "Muon"),
        "sign_muon": ("sign-Muon control: polar(sign(momentum))", True, "sign-Muon"),
        "rms_rescaled_muon": ("RMS-rescaled Muon control", True, "RMS-rescaled Muon"),
        "scalar_rms_grad_to_adamw": ("scalar/RMS raw-gradient control matched to AdamW RMS", False, ""),
        "scalar_norm_grad_to_adamw": ("scalar raw-gradient control matched to AdamW norm", False, ""),
        "scalar_fixed_rms_grad": ("scalar/RMS raw-gradient control matched to fixed RMS target", False, ""),
        "adamuon_proxy": ("AdaMuon-like proxy", True, "AdaMuon"),
    }
    rows: list[dict[str, object]] = []
    for method, update in updates.items():
        update_norm = float(torch.linalg.vector_norm(update).item())
        adamw_norm = float(torch.linalg.vector_norm(adamw).item())
        row = {
            "run_id": cfg.run_id,
            "source_url": SOURCE_URL,
            "source_modified_date": SOURCE_MODIFIED,
            "proxy_warning": PROXY_WARNING if method == "adamuon_proxy" else "",
            "method": method,
            "method_identity": identities[method][0],
            "is_proxy": identities[method][1],
            "proxy_target": identities[method][2],
            "task": task,
            "cell": task,
            "seed": seed,
            "batch": batch,
            "matrix": matrix_name,
            "shape": "x".join(str(s) for s in shape),
            "grad_rms": grad_rms,
            "adamw_update_rms": adamw_rms,
            "update_rms": rms(update),
            "rms_to_gradient": rms(update) / max(grad_rms, EPS),
            "rms_to_adamw": rms(update) / max(adamw_rms, EPS),
            "update_norm": update_norm,
            "grad_norm": float(torch.linalg.vector_norm(grad).item()),
            "norm_ratio_to_adamw": update_norm / max(adamw_norm, EPS),
            "norm_error_to_adamw": abs(update_norm - adamw_norm) / max(adamw_norm, EPS),
            "update_cosine_to_adamw": cosine(update, adamw),
            "update_cosine_to_muon": cosine(update, muon),
            "update_cosine_to_sign_muon": cosine(update, sign_muon),
            "update_cosine_to_rms_rescaled_muon": cosine(update, rms_rescaled_muon),
            "update_cosine_to_scalar_rms_grad": cosine(update, scalar_rms_grad),
            "update_cosine_to_scalar_norm_grad": cosine(update, scalar_norm_grad),
            "update_cosine_to_c_adamw": cosine(update, c_adamw),
            "c_adamw_keep_fraction": c_keep,
            "polar_residual": scale_invariant_polar_residual(update),
            "raw_orthogonality_residual": raw_orthogonality_residual(update),
            "persistent_bytes": state_bytes(method, numel),
            "transient_bytes": transient_bytes(method, shape, cfg.polar),
            "nonfinite_count": nonfinite_count(update),
            "polar_method": cfg.polar,
            "ns_steps": cfg.ns_steps,
            "beta": cfg.beta,
            "adam_beta1": cfg.adam_beta1,
            "adam_beta2": cfg.adam_beta2,
            "rms_target": cfg.rms_target,
        }
        rows.append(row)
    return rows


def run_diagnostic(cfg: Config) -> tuple[list[dict[str, object]], float]:
    started = time.perf_counter()
    device = torch.device(cfg.device)
    all_rows: list[dict[str, object]] = []
    for task_name in cfg.tasks:
        for seed in cfg.seeds:
            set_deterministic(seed, cfg.torch_threads)
            task = load_task(task_name, seed, cfg)
            model = TinyMLP(task.in_dim, task.hidden).to(device)
            x_train = task.x_train.to(device)
            y_train = task.y_train.to(device)
            generator = torch.Generator(device="cpu").manual_seed(seed * 1_000_003 + 83)
            states: dict[str, MatrixState] = {}
            for batch in range(1, cfg.batches + 1):
                idx = torch.randint(0, x_train.shape[0], (cfg.batch_size,), generator=generator).to(device)
                logits = model(x_train[idx])
                loss = F.cross_entropy(logits, y_train[idx])
                grads = matrix_grads(model, loss)
                for name, grad in grads.items():
                    if name not in states:
                        states[name] = MatrixState(
                            adam_m=torch.zeros_like(grad),
                            adam_v=torch.zeros_like(grad),
                            c_adam_m=torch.zeros_like(grad),
                            c_adam_v=torch.zeros_like(grad),
                            muon_m=torch.zeros_like(grad),
                            adamuon_m=torch.zeros_like(grad),
                            adamuon_v=torch.zeros_like(grad),
                        )
                    all_rows.extend(make_method_rows(cfg, task.name, seed, batch, name, grad, states[name]))
    return all_rows, time.perf_counter() - started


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


def aggregate_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, str, str], list[dict[str, object]]] = {}
    for row in rows:
        groups.setdefault((str(row["task"]), str(row["matrix"]), str(row["method"])), []).append(row)
    out: list[dict[str, object]] = []
    metric_names = [
        "update_cosine_to_adamw",
        "update_cosine_to_muon",
        "update_cosine_to_sign_muon",
        "update_cosine_to_rms_rescaled_muon",
        "update_cosine_to_scalar_rms_grad",
        "update_cosine_to_c_adamw",
        "rms_to_gradient",
        "rms_to_adamw",
        "norm_ratio_to_adamw",
        "norm_error_to_adamw",
        "polar_residual",
        "raw_orthogonality_residual",
        "update_rms",
        "grad_rms",
    ]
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
        out.append(row)
    return out


def gate_decision(agg: list[dict[str, object]]) -> dict[str, object]:
    ada = [r for r in agg if r["method"] == "adamuon_proxy"]
    muon_by_matrix = {(r["task"], r["matrix"]): r for r in agg if r["method"] == "muon_proxy"}
    if not ada:
        return {"decision": "stop", "reason": "no AdaMuon proxy rows were produced"}
    max_control_cos = []
    residual_gaps = []
    state_ratios = []
    for row in ada:
        control_cos = max(
            abs(float(row["update_cosine_to_muon_mean"])),
            abs(float(row["update_cosine_to_sign_muon_mean"])),
            abs(float(row["update_cosine_to_rms_rescaled_muon_mean"])),
            abs(float(row["update_cosine_to_scalar_rms_grad_mean"])),
            abs(float(row["update_cosine_to_c_adamw_mean"])),
        )
        max_control_cos.append(control_cos)
        residual_gaps.append(float(row["polar_residual_mean"]))
        muon_row = muon_by_matrix.get((row["task"], row["matrix"]))
        muon_bytes = float(muon_row["persistent_bytes"]) if muon_row is not None else float("nan")
        state_ratios.append(float(row["persistent_bytes"]) / max(muon_bytes, 1.0))
    median_control_cos = finite_median(max_control_cos)
    median_polar_residual = finite_median(residual_gaps)
    has_distinction = median_control_cos < 0.98
    has_conditioning_signal = median_polar_residual < 0.10
    if median_control_cos >= 0.99:
        reason = "AdaMuon proxy is cosine-equivalent to at least one existing control."
    elif not has_conditioning_signal:
        reason = "AdaMuon proxy is directionally distinct, but its scale-invariant polar residual is worse than a Muon-like orthogonal update."
    else:
        reason = "AdaMuon proxy is distinct and retains a low polar residual in this no-training diagnostic."
    decision = "propose_tiny_smoke" if has_distinction and has_conditioning_signal else "stop"
    return {
        "decision": decision,
        "reason": reason,
        "median_max_control_cosine": median_control_cos,
        "median_adamuon_polar_residual": median_polar_residual,
        "state_vs_muon_ratio": finite_median(state_ratios),
    }


def fmt(value: object, digits: int = 4) -> str:
    try:
        val = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(val):
        return "nan"
    return f"{val:.{digits}g}"


def render_report(
    cfg: Config,
    rows: list[dict[str, object]],
    agg: list[dict[str, object]],
    gate: dict[str, object],
    artifacts: dict[str, str],
    command: str,
    elapsed_sec: float,
) -> str:
    ada = [r for r in agg if r["method"] == "adamuon_proxy"]
    selected_methods = {
        "adamw_proxy",
        "c_adamw_local",
        "muon_proxy",
        "sign_muon",
        "rms_rescaled_muon",
        "scalar_rms_grad_to_adamw",
        "adamuon_proxy",
    }
    lines = [
        "# C83 AdaMuon Update-Geometry Diagnostic",
        "",
        "## Source and Proxy Boundary",
        "",
        f"- Source: [{SOURCE_TITLE}]({SOURCE_URL}).",
        f"- OpenReview modified date used for this diagnostic: {SOURCE_MODIFIED}.",
        f"- Local PDF artifact: `{artifacts['source_pdf']}`.",
        f"- Proxy warning: {PROXY_WARNING}",
        "- No official AdaMuon code was verified. The proxy is not evidence of implementation faithfulness.",
        "",
        "## Proxy Equation",
        "",
        f"- Gradient stream: fixed tiny MLP on sklearn digits; no parameter updates are applied.",
        f"- AdamW proxy: `m_t={cfg.adam_beta1} m_(t-1)+(1-{cfg.adam_beta1}) g_t`, `v_t={cfg.adam_beta2} v_(t-1)+(1-{cfg.adam_beta2}) g_t^2`, then bias-corrected `m_hat/(sqrt(v_hat)+eps)`.",
        f"- Muon proxy: `M_t={cfg.beta} M_(t-1)+g_t`, then `polar(M_t)`.",
        f"- sign-Muon: `polar(sign(M_t))`, using +1 for zero entries.",
        f"- AdaMuon proxy: `M_t={cfg.beta} M_(t-1)+g_t`; `O_t=polar(sign(M_t))`; `V_t={cfg.beta} V_(t-1)+(1-{cfg.beta}) O_t^2`; `O_hat=O_t/(sqrt(V_t)+eps)`; update is RMS-scaled to `{cfg.rms_target}`.",
        f"- Polar method for this run: `{cfg.polar}`. SVD uses `U @ Vh`; Newton-Schulz uses the Muon zeropower coefficients with `{cfg.ns_steps}` steps when selected.",
        "- C-AdamW local control: AdamW proxy masked where `adamw_update * grad <= 0`, with surviving entries divided by keep fraction.",
        "- `polar_residual` is scale-invariant, so scalar RMS rescaling of an orthogonal matrix still has residual near zero.",
        "",
        "## Commands",
        "",
        "```bash",
        "uv run python -m py_compile research/cycle-adamuon_geometry_diagnostic/adamuon_geometry_diagnostic.py",
        command,
        "```",
        "",
        "## Run",
        "",
        f"- Run ID: `{cfg.run_id}`.",
        f"- Device: `{cfg.device}`; torch threads: {cfg.torch_threads}; elapsed: {elapsed_sec:.2f} sec.",
        f"- Tasks: {', '.join(cfg.tasks)}; seeds: {', '.join(map(str, cfg.seeds))}; batches per seed: {cfg.batches}; batch size: {cfg.batch_size}.",
        f"- Normalized rows: {len(rows)}.",
        "",
        "## AdaMuon Proxy Aggregate",
        "",
        "| matrix | shape | max control cosine | cos AdamW | cos Muon | cos sign-Muon | cos RMS-Muon | RMS/AdamW | polar residual | state bytes | transient bytes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in ada:
        max_cos = max(
            abs(float(row["update_cosine_to_muon_mean"])),
            abs(float(row["update_cosine_to_sign_muon_mean"])),
            abs(float(row["update_cosine_to_rms_rescaled_muon_mean"])),
            abs(float(row["update_cosine_to_scalar_rms_grad_mean"])),
            abs(float(row["update_cosine_to_c_adamw_mean"])),
        )
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["matrix"]),
                    str(row["shape"]),
                    fmt(max_cos, 4),
                    fmt(row["update_cosine_to_adamw_mean"], 4),
                    fmt(row["update_cosine_to_muon_mean"], 4),
                    fmt(row["update_cosine_to_sign_muon_mean"], 4),
                    fmt(row["update_cosine_to_rms_rescaled_muon_mean"], 4),
                    fmt(row["rms_to_adamw_mean"], 4),
                    fmt(row["polar_residual_mean"], 4),
                    str(row["persistent_bytes"]),
                    str(row["transient_bytes"]),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Main Control Table",
            "",
            "| matrix | method | cos AdamW | cos Muon | cos sign-Muon | RMS/AdamW | polar residual | norm err vs AdamW | nonfinite |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in agg:
        if row["method"] not in selected_methods:
            continue
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["matrix"]),
                    str(row["method"]),
                    fmt(row["update_cosine_to_adamw_mean"], 4),
                    fmt(row["update_cosine_to_muon_mean"], 4),
                    fmt(row["update_cosine_to_sign_muon_mean"], 4),
                    fmt(row["rms_to_adamw_mean"], 4),
                    fmt(row["polar_residual_mean"], 4),
                    fmt(row["norm_error_to_adamw_mean"], 4),
                    str(row["nonfinite_count"]),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Gate Decision",
            "",
            f"- Decision: **{gate['decision']}**.",
            f"- Reason: {gate['reason']}",
            f"- Median AdaMuon max-control cosine: {fmt(gate['median_max_control_cosine'], 4)}.",
            f"- Median AdaMuon scale-invariant polar residual: {fmt(gate['median_adamuon_polar_residual'], 4)}.",
            f"- Persistent state ratio vs Muon proxy: {fmt(gate['state_vs_muon_ratio'], 4)}x.",
            "- Smoke proposed: **yes**." if gate["decision"] == "propose_tiny_smoke" else "- Smoke proposed: **no**.",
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
            "- `research/cycle-adamuon_geometry_diagnostic/adamuon_geometry_diagnostic.py`",
            "- `reports/C83_adamuon_geometry_diagnostic.md`",
            "",
            "## Limitations",
            "",
            "- No parameter updates or training were run, so this only tests pre-training update geometry under fixed-model gradient streams.",
            "- The task is sklearn digits with a tiny MLP; no large-model, bf16, distributed, or GPU behavior is validated.",
            "- The AdaMuon row is a proxy derived from paper text/PDF extraction, not verified against official code.",
            "- SVD polar was used by default for a cheap exact local polar factor; Newton-Schulz approximation quality is not the default gate signal unless rerun with `--polar newton_schulz`.",
            "",
            "## Recommendation",
            "",
        ]
    )
    if gate["decision"] == "propose_tiny_smoke":
        lines.append("Promote only to a tiny CPU/GPU smoke with no more than local budget, because the no-training signal is distinct and low-residual.")
    else:
        lines.append("Stop C83 at this diagnostic. The proxy does not show a clean no-training conditioning advantage over the stopped Muon/sign/RMS control family sufficient to justify a training smoke.")
    lines.append("")
    return "\n".join(lines)


def save_outputs(cfg: Config, rows: list[dict[str, object]], elapsed_sec: float, command: str) -> dict[str, object]:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    cfg.report_path.parent.mkdir(parents=True, exist_ok=True)
    agg = aggregate_rows(rows)
    gate = gate_decision(agg)
    row_csv = cfg.output_dir / "normalized_diagnostic_rows.csv"
    agg_csv = cfg.output_dir / "aggregate_metrics.csv"
    summary_json = cfg.output_dir / "summary.json"
    write_csv(row_csv, rows)
    write_csv(agg_csv, agg)
    artifacts = {
        "normalized_rows": str(row_csv),
        "aggregate_metrics": str(agg_csv),
        "summary": str(summary_json),
        "source_pdf": str(cfg.output_dir / "openreview_adamuon_2026-02-11.pdf"),
        "source_text": str(cfg.output_dir / "openreview_adamuon_2026-02-11.txt"),
    }
    summary = {
        "run_id": cfg.run_id,
        "source_url": SOURCE_URL,
        "source_modified_date": SOURCE_MODIFIED,
        "proxy_warning": PROXY_WARNING,
        "config": {
            "tasks": cfg.tasks,
            "seeds": cfg.seeds,
            "batches": cfg.batches,
            "batch_size": cfg.batch_size,
            "beta": cfg.beta,
            "adam_beta1": cfg.adam_beta1,
            "adam_beta2": cfg.adam_beta2,
            "rms_target": cfg.rms_target,
            "polar": cfg.polar,
            "ns_steps": cfg.ns_steps,
            "device": cfg.device,
        },
        "gate": gate,
        "artifacts": artifacts,
        "elapsed_sec": elapsed_sec,
    }
    summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report = render_report(cfg, rows, agg, gate, artifacts, command, elapsed_sec)
    cfg.report_path.write_text(report, encoding="utf-8")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/workspace/research/cycle-adamuon_geometry_diagnostic"))
    parser.add_argument("--report-path", type=Path, default=Path("/workspace/reports/C83_adamuon_geometry_diagnostic.md"))
    parser.add_argument("--run-id", default=f"C83_adamuon_geometry_{utc_now_compact()}")
    parser.add_argument("--tasks", default="sklearn_digits")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--batches", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--digits-train-size", type=int, default=1200)
    parser.add_argument("--digits-eval-size", type=int, default=360)
    parser.add_argument("--hidden", type=int, default=96)
    parser.add_argument("--beta", type=float, default=0.95)
    parser.add_argument("--adam-beta1", type=float, default=0.9)
    parser.add_argument("--adam-beta2", type=float, default=0.95)
    parser.add_argument("--eps", type=float, default=1.0e-8)
    parser.add_argument("--rms-target", type=float, default=0.2)
    parser.add_argument("--polar", choices=("svd", "newton_schulz"), default="svd")
    parser.add_argument("--ns-steps", type=int, default=5)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    cfg = Config(
        output_dir=args.output_dir,
        report_path=args.report_path,
        run_id=args.run_id,
        tasks=parse_csv_strs(args.tasks),
        seeds=parse_csv_ints(args.seeds),
        batches=args.batches,
        batch_size=args.batch_size,
        digits_train_size=args.digits_train_size,
        digits_eval_size=args.digits_eval_size,
        hidden=args.hidden,
        beta=args.beta,
        adam_beta1=args.adam_beta1,
        adam_beta2=args.adam_beta2,
        eps=args.eps,
        rms_target=args.rms_target,
        polar=args.polar,
        ns_steps=args.ns_steps,
        torch_threads=args.torch_threads,
        device=args.device,
    )
    command = "uv run python " + " ".join(shlex.quote(part) for part in [
        "research/cycle-adamuon_geometry_diagnostic/adamuon_geometry_diagnostic.py",
        "--output-dir",
        str(cfg.output_dir),
        "--report-path",
        str(cfg.report_path),
        "--run-id",
        cfg.run_id,
        "--tasks",
        ",".join(cfg.tasks),
        "--seeds",
        ",".join(str(s) for s in cfg.seeds),
        "--batches",
        str(cfg.batches),
        "--batch-size",
        str(cfg.batch_size),
        "--digits-train-size",
        str(cfg.digits_train_size),
        "--digits-eval-size",
        str(cfg.digits_eval_size),
        "--hidden",
        str(cfg.hidden),
        "--polar",
        cfg.polar,
        "--ns-steps",
        str(cfg.ns_steps),
        "--torch-threads",
        str(cfg.torch_threads),
        "--beta",
        str(cfg.beta),
        "--adam-beta1",
        str(cfg.adam_beta1),
        "--adam-beta2",
        str(cfg.adam_beta2),
        "--eps",
        str(cfg.eps),
        "--rms-target",
        str(cfg.rms_target),
        "--device",
        cfg.device,
    ])
    rows, elapsed_sec = run_diagnostic(cfg)
    summary = save_outputs(cfg, rows, elapsed_sec, command)
    print(json.dumps({"run_id": cfg.run_id, "gate": summary["gate"], "artifacts": summary["artifacts"]}, indent=2))


if __name__ == "__main__":
    main()
