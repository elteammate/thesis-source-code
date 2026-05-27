#!/usr/bin/env python3
"""C81 IO-Adam moment-factorization no-update diagnostic.

Collects matrix-layer gradients, saved inputs, and output gradients from tiny
CPU MLPs on sklearn digits. It replays AdamW moments without optimizer updates
and compares IO-Adam-style factorized moment proxies and equal/lower-byte
controls against the AdamW update geometry.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import resource
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler


SOURCE = "C81"
PREFIX = "C81_io_adam_moment_factorization"
PROXY_TARGET = "IO-Adam"
DTYPE_BYTES = 4
EPS = 1e-8

METHOD_FULL = "full_adamw_m_v_reference"
METHOD_IO_V = "io_v_only_proxy_b4"
METHOD_IO_V_MEAN_SCALED = "io_v_only_proxy_v_mean_scaled_b4"
METHOD_IO_V_SOURCE_BIAS = "io_v_only_proxy_source_bias_b4"
METHOD_IO_MV = "io_m_v_proxy_b4"
METHOD_SCALAR_V = "scalar_v_control"
METHOD_FACTORED_V = "rowcol_factored_v_control"
METHOD_RANDOM_UPDATE = "random_low_rank_update_control"
METHOD_PERIODIC_SVD = "periodic_svd_update_control"

SOURCE_URL = "https://openreview.net/forum?id=iCT5xdOlJH"
SOURCE_VERSION = "submitted 2025-09-18; modified 2026-02-11; accessed 2026-05-01"
SOURCE_BOUND_NOTE = (
    "IO-Adam Algorithm 2 tracks full first moment M and buffered squared input/output-gradient "
    "statistics C,R, with V reconstructed as R @ C.T. This diagnostic tests that v proxy before "
    "optimizer training, plus a weak separately-factorized m proxy."
)


@dataclass(frozen=True)
class CellSpec:
    task: str
    model: str
    input_dim: int
    hidden_dim: int
    num_classes: int
    init_seed: int
    batch_order_seed: int


@dataclass
class StepTrace:
    grad: torch.Tensor
    input_sum_sq: torch.Tensor
    output_grad_sum_sq: torch.Tensor
    input_mean: torch.Tensor
    output_grad_mean: torch.Tensor
    factorized_grad: torch.Tensor
    factorization_rel_error: float


@dataclass
class LayerTrace:
    layer: str
    shape: tuple[int, int]
    steps: list[StepTrace]


class TinyMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def tensor_cosine(reference: torch.Tensor, candidate: torch.Tensor) -> float:
    ref = reference.reshape(-1).double()
    cand = candidate.reshape(-1).double()
    ref_norm = torch.linalg.vector_norm(ref)
    cand_norm = torch.linalg.vector_norm(cand)
    if ref_norm.item() == 0.0 and cand_norm.item() == 0.0:
        return 1.0
    if ref_norm.item() == 0.0 or cand_norm.item() == 0.0:
        return 0.0
    return float(torch.dot(ref, cand) / (ref_norm * cand_norm))


def relative_norm_error(reference: torch.Tensor, candidate: torch.Tensor) -> float:
    ref_norm = torch.linalg.vector_norm(reference.reshape(-1).double()).item()
    cand_norm = torch.linalg.vector_norm(candidate.reshape(-1).double()).item()
    if ref_norm == 0.0:
        return 0.0 if cand_norm == 0.0 else math.inf
    return abs(cand_norm - ref_norm) / ref_norm


def relative_l2_error(reference: torch.Tensor, candidate: torch.Tensor) -> float:
    ref_norm = torch.linalg.vector_norm(reference.reshape(-1).double())
    if ref_norm.item() == 0.0:
        return 0.0 if torch.linalg.vector_norm(candidate.reshape(-1).double()).item() == 0.0 else math.inf
    return float(torch.linalg.vector_norm((reference - candidate).reshape(-1).double()) / ref_norm)


def load_digits_batches(batch_count: int, batch_size: int, seed: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    data = load_digits()
    x = StandardScaler().fit_transform(data.data.astype(np.float32)).astype(np.float32)
    y = data.target.astype(np.int64)
    rng = np.random.default_rng(seed)
    needed = batch_count * batch_size
    order = rng.choice(len(x), size=needed, replace=needed > len(x))
    xs = torch.from_numpy(x[order])
    ys = torch.from_numpy(y[order])
    return [(xs[i * batch_size : (i + 1) * batch_size], ys[i * batch_size : (i + 1) * batch_size]) for i in range(batch_count)]


def collect_trace(cell: CellSpec, batch_count: int, batch_size: int) -> tuple[list[LayerTrace], dict[str, Any]]:
    torch.manual_seed(cell.init_seed)
    model = TinyMLP(cell.input_dim, cell.hidden_dim, cell.num_classes).cpu()
    model.train()
    batches = load_digits_batches(batch_count, batch_size, cell.batch_order_seed)
    module_by_name = {"fc1": model.fc1, "fc2": model.fc2}
    saved_inputs: dict[str, torch.Tensor] = {}
    saved_output_grads: dict[str, torch.Tensor] = {}

    def make_forward_hook(name: str):
        def hook(_module: nn.Module, inputs: tuple[torch.Tensor, ...], _output: torch.Tensor) -> None:
            saved_inputs[name] = inputs[0].detach().cpu().float().flatten(1).clone()

        return hook

    def make_backward_hook(name: str):
        def hook(_module: nn.Module, _grad_input: tuple[torch.Tensor, ...], grad_output: tuple[torch.Tensor, ...]) -> None:
            saved_output_grads[name] = grad_output[0].detach().cpu().float().flatten(1).clone()

        return hook

    handles = []
    for name, module in module_by_name.items():
        handles.append(module.register_forward_hook(make_forward_hook(name)))
        handles.append(module.register_full_backward_hook(make_backward_hook(name)))

    layer_steps: dict[str, list[StepTrace]] = {name: [] for name in module_by_name}
    losses: list[float] = []
    try:
        for xb, yb in batches:
            saved_inputs.clear()
            saved_output_grads.clear()
            model.zero_grad(set_to_none=True)
            logits = model(xb.float())
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            losses.append(float(loss.detach().item()))
            for name, module in module_by_name.items():
                grad = module.weight.grad
                if grad is None:
                    raise RuntimeError(f"missing gradient for {name}.weight")
                x = saved_inputs[name]
                dy = saved_output_grads[name]
                factorized_grad = dy.T @ x
                layer_steps[name].append(
                    StepTrace(
                        grad=grad.detach().cpu().float().clone(),
                        input_sum_sq=(x.square().sum(dim=0)).float(),
                        output_grad_sum_sq=(dy.square().sum(dim=0)).float(),
                        input_mean=x.mean(dim=0).float(),
                        output_grad_mean=dy.mean(dim=0).float(),
                        factorized_grad=factorized_grad.float(),
                        factorization_rel_error=relative_l2_error(grad.detach().cpu().float(), factorized_grad.float()),
                    )
                )
    finally:
        for handle in handles:
            handle.remove()

    traces = [
        LayerTrace(layer=f"{name}.weight", shape=tuple(module_by_name[name].weight.shape), steps=steps)
        for name, steps in layer_steps.items()
    ]
    return traces, {
        "initial_loss": losses[0],
        "final_no_update_loss": losses[-1],
        "mean_no_update_loss": float(np.mean(losses)),
        "max_factorization_rel_error": max(step.factorization_rel_error for trace in traces for step in trace.steps),
        "parameter_updates": 0,
        "no_optimizer_training": True,
    }


def replay_adamw_reference(trace: LayerTrace, beta1: float, beta2: float, eps: float) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    m = torch.zeros(trace.shape, dtype=torch.float32)
    v = torch.zeros(trace.shape, dtype=torch.float32)
    ms: list[torch.Tensor] = []
    vs: list[torch.Tensor] = []
    updates: list[torch.Tensor] = []
    for step in trace.steps:
        g = step.grad
        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * g.square()
        ms.append(m.clone())
        vs.append(v.clone())
        updates.append(m / (torch.sqrt(v) + eps))
    return ms, vs, updates


def replay_io_v(trace: LayerTrace, beta1: float, beta2: float, eps: float, buffer_size: int) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    out_dim, in_dim = trace.shape
    m = torch.zeros(trace.shape, dtype=torch.float32)
    c = torch.zeros(in_dim, buffer_size, dtype=torch.float32)
    r = torch.zeros(out_dim, buffer_size, dtype=torch.float32)
    ms: list[torch.Tensor] = []
    vs: list[torch.Tensor] = []
    updates: list[torch.Tensor] = []
    for idx, step in enumerate(trace.steps):
        slot = idx % buffer_size
        m = beta1 * m + (1.0 - beta1) * step.grad
        c = beta2 * c
        r = beta2 * r
        c[:, slot] = c[:, slot] + (1.0 - beta2) * step.input_sum_sq
        r[:, slot] = r[:, slot] + (1.0 - beta2) * step.output_grad_sum_sq
        v = r @ c.T
        ms.append(m.clone())
        vs.append(v.clone())
        updates.append(m / (torch.sqrt(v.clamp_min(0.0)) + eps))
    return ms, vs, updates


def replay_io_v_mean_scaled(
    ref_m: list[torch.Tensor],
    ref_v: list[torch.Tensor],
    cand_v: list[torch.Tensor],
    eps: float,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    scaled_vs: list[torch.Tensor] = []
    updates: list[torch.Tensor] = []
    for m, ref, cand in zip(ref_m, ref_v, cand_v):
        scale = float(ref.mean().double() / cand.mean().double().clamp_min(EPS))
        vhat = cand * scale
        scaled_vs.append(vhat)
        updates.append(m / (torch.sqrt(vhat.clamp_min(0.0)) + eps))
    return scaled_vs, updates


def replay_io_v_source_bias(
    ref_m: list[torch.Tensor],
    cand_v: list[torch.Tensor],
    beta1: float,
    beta2: float,
    eps: float,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    biased_m: list[torch.Tensor] = []
    biased_v: list[torch.Tensor] = []
    updates: list[torch.Tensor] = []
    for idx, (m, v) in enumerate(zip(ref_m, cand_v), start=1):
        mhat = m / max(1.0 - beta1**idx, EPS)
        vhat = v / max((1.0 - beta2**idx) ** 2, EPS)
        biased_m.append(mhat)
        biased_v.append(vhat)
        updates.append(mhat / (torch.sqrt(vhat.clamp_min(0.0)) + eps))
    return biased_m, biased_v, updates


def replay_io_mv(trace: LayerTrace, beta1: float, beta2: float, eps: float, buffer_size: int) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    out_dim, in_dim = trace.shape
    m_out = torch.zeros(out_dim, dtype=torch.float32)
    m_in = torch.zeros(in_dim, dtype=torch.float32)
    c = torch.zeros(in_dim, buffer_size, dtype=torch.float32)
    r = torch.zeros(out_dim, buffer_size, dtype=torch.float32)
    ms: list[torch.Tensor] = []
    vs: list[torch.Tensor] = []
    updates: list[torch.Tensor] = []
    for idx, step in enumerate(trace.steps):
        slot = idx % buffer_size
        m_out = beta1 * m_out + (1.0 - beta1) * step.output_grad_mean
        m_in = beta1 * m_in + (1.0 - beta1) * step.input_mean
        c = beta2 * c
        r = beta2 * r
        c[:, slot] = c[:, slot] + (1.0 - beta2) * step.input_sum_sq
        r[:, slot] = r[:, slot] + (1.0 - beta2) * step.output_grad_sum_sq
        m = torch.outer(m_out, m_in)
        v = r @ c.T
        ms.append(m.clone())
        vs.append(v.clone())
        updates.append(m / (torch.sqrt(v.clamp_min(0.0)) + eps))
    return ms, vs, updates


def replay_scalar_v(ms: list[torch.Tensor], vs: list[torch.Tensor], eps: float) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    recon_vs = [torch.full_like(v, float(v.mean().item())) for v in vs]
    return recon_vs, [m / (torch.sqrt(vhat.clamp_min(0.0)) + eps) for m, vhat in zip(ms, recon_vs)]


def factored_v(v: torch.Tensor) -> torch.Tensor:
    row = v.mean(dim=1, keepdim=True)
    col = v.mean(dim=0, keepdim=True)
    overall = v.mean().clamp_min(EPS)
    return (row @ col) / overall


def replay_factored_v(ms: list[torch.Tensor], vs: list[torch.Tensor], eps: float) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    recon_vs = [factored_v(v) for v in vs]
    return recon_vs, [m / (torch.sqrt(vhat.clamp_min(0.0)) + eps) for m, vhat in zip(ms, recon_vs)]


def orthonormal_random(rows: int, rank: int, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    raw = torch.randn(rows, rank, generator=gen, dtype=torch.float32)
    q, _ = torch.linalg.qr(raw, mode="reduced")
    return q[:, :rank].contiguous()


def replay_random_update(updates: list[torch.Tensor], rank: int, seed: int) -> list[torch.Tensor]:
    rows = updates[0].shape[0]
    basis = orthonormal_random(rows, rank, seed)
    return [basis @ (basis.T @ update) for update in updates]


def replay_periodic_svd_update(updates: list[torch.Tensor], rank: int, refresh_interval: int) -> list[torch.Tensor]:
    rows = updates[0].shape[0]
    basis = torch.eye(rows, rank, dtype=torch.float32)
    out: list[torch.Tensor] = []
    for idx, update in enumerate(updates, start=1):
        if idx == 1 or idx % refresh_interval == 0:
            u, _, _ = torch.linalg.svd(update, full_matrices=False)
            basis = u[:, :rank].contiguous()
        out.append(basis @ (basis.T @ update))
    return out


def rank_sweep(shape: tuple[int, int]) -> list[int]:
    max_rank = max(1, min(shape) // 4)
    candidates = {1, 2, 4, max_rank}
    return sorted(r for r in candidates if 1 <= r <= max_rank)


def method_bytes(method: str, shape: tuple[int, int], rank: int, buffer_size: int) -> tuple[int, int]:
    out_dim, in_dim = shape
    full_matrix = out_dim * in_dim * DTYPE_BYTES
    full_adam = 2 * full_matrix
    if method == METHOD_FULL:
        return full_adam, full_adam
    if method in {METHOD_IO_V, METHOD_IO_V_MEAN_SCALED, METHOD_IO_V_SOURCE_BIAS}:
        persistent = full_matrix + buffer_size * (out_dim + in_dim) * DTYPE_BYTES
        transient = persistent + full_matrix
        return persistent, transient
    if method == METHOD_IO_MV:
        persistent = (out_dim + in_dim) * DTYPE_BYTES + buffer_size * (out_dim + in_dim) * DTYPE_BYTES
        transient = persistent + 2 * full_matrix
        return persistent, transient
    if method == METHOD_SCALAR_V:
        persistent = full_matrix + DTYPE_BYTES
        return persistent, persistent
    if method == METHOD_FACTORED_V:
        persistent = full_matrix + (out_dim + in_dim) * DTYPE_BYTES
        return persistent, persistent
    if method in {METHOD_RANDOM_UPDATE, METHOD_PERIODIC_SVD}:
        persistent = rank * (out_dim + in_dim) * DTYPE_BYTES
        transient = persistent + full_matrix
        return persistent, transient
    raise ValueError(method)


def summarize_sequence(reference_updates: list[torch.Tensor], candidate_updates: list[torch.Tensor]) -> dict[str, float]:
    cosines = [tensor_cosine(a, b) for a, b in zip(reference_updates, candidate_updates)]
    norm_errors = [relative_norm_error(a, b) for a, b in zip(reference_updates, candidate_updates)]
    l2_errors = [relative_l2_error(a, b) for a, b in zip(reference_updates, candidate_updates)]
    return {
        "update_cosine": cosines[-1],
        "mean_update_cosine": float(np.mean(cosines)),
        "min_update_cosine": float(np.min(cosines)),
        "relative_update_norm_error": norm_errors[-1],
        "mean_relative_update_norm_error": float(np.mean(norm_errors)),
        "max_relative_update_norm_error": float(np.max(norm_errors)),
        "relative_update_l2_error": l2_errors[-1],
        "mean_relative_update_l2_error": float(np.mean(l2_errors)),
    }


def moment_metrics(ref_m: list[torch.Tensor], ref_v: list[torch.Tensor], cand_m: list[torch.Tensor], cand_v: list[torch.Tensor]) -> dict[str, float]:
    return {
        "m_cosine": tensor_cosine(ref_m[-1], cand_m[-1]),
        "m_relative_l2_error": relative_l2_error(ref_m[-1], cand_m[-1]),
        "v_cosine": tensor_cosine(ref_v[-1], cand_v[-1]),
        "v_relative_l2_error": relative_l2_error(ref_v[-1], cand_v[-1]),
        "v_mean_ratio": float(cand_v[-1].mean().double() / ref_v[-1].mean().double().clamp_min(EPS)),
    }


def make_layer_row(
    run_id: str,
    cell: CellSpec,
    trace: LayerTrace,
    method: str,
    rank: int,
    beta1: float,
    beta2: float,
    eps: float,
    buffer_size: int,
    refresh_interval: int,
    ref_m: list[torch.Tensor],
    ref_v: list[torch.Tensor],
    ref_updates: list[torch.Tensor],
    cand_m: list[torch.Tensor],
    cand_v: list[torch.Tensor],
    cand_updates: list[torch.Tensor],
) -> dict[str, Any]:
    update = summarize_sequence(ref_updates, cand_updates)
    moments = moment_metrics(ref_m, ref_v, cand_m, cand_v)
    persistent, transient = method_bytes(method, trace.shape, rank, buffer_size)
    full_persistent, _ = method_bytes(METHOD_FULL, trace.shape, 0, buffer_size)
    is_proxy = method in {METHOD_IO_V, METHOD_IO_V_MEAN_SCALED, METHOD_IO_V_SOURCE_BIAS, METHOD_IO_MV}
    proxy_faithfulness = ""
    if method == METHOD_IO_V:
        proxy_faithfulness = "medium_source_alg2_v_proxy_full_adamw_m_no_training"
    elif method == METHOD_IO_V_MEAN_SCALED:
        proxy_faithfulness = "medium_low_oracle_v_mean_scaled_source_alg2_v_proxy"
    elif method == METHOD_IO_V_SOURCE_BIAS:
        proxy_faithfulness = "medium_source_alg2_bias_correction_compared_to_uncorrected_adamw_replay"
    elif method == METHOD_IO_MV:
        proxy_faithfulness = "weak_mean_outer_first_moment_proxy_not_source_alg2"
    return {
        "run_id": run_id,
        "source": SOURCE,
        "source_url": SOURCE_URL,
        "source_version_date": SOURCE_VERSION,
        "task": cell.task,
        "model": cell.model,
        "layer": trace.layer,
        "method_identity": method,
        "optimizer": method,
        "is_proxy": str(is_proxy).lower(),
        "proxy_target": PROXY_TARGET if is_proxy else "",
        "proxy_faithfulness": proxy_faithfulness,
        "rank": rank,
        "buffer_size": buffer_size if method in {METHOD_IO_V, METHOD_IO_V_MEAN_SCALED, METHOD_IO_V_SOURCE_BIAS, METHOD_IO_MV} else "",
        "svd_refresh_interval": refresh_interval if method == METHOD_PERIODIC_SVD else "",
        "matrix_shape": f"{trace.shape[0]}x{trace.shape[1]}",
        "out_dim": trace.shape[0],
        "in_dim": trace.shape[1],
        "init_seed": cell.init_seed,
        "batch_order_seed": cell.batch_order_seed,
        "beta1": beta1,
        "beta2": beta2,
        "eps": eps,
        "update_cosine": update["update_cosine"],
        "mean_update_cosine": update["mean_update_cosine"],
        "min_update_cosine": update["min_update_cosine"],
        "relative_update_norm_error": update["relative_update_norm_error"],
        "mean_relative_update_norm_error": update["mean_relative_update_norm_error"],
        "max_relative_update_norm_error": update["max_relative_update_norm_error"],
        "relative_update_l2_error": update["relative_update_l2_error"],
        "mean_relative_update_l2_error": update["mean_relative_update_l2_error"],
        "m_cosine": moments["m_cosine"],
        "m_relative_l2_error": moments["m_relative_l2_error"],
        "v_cosine": moments["v_cosine"],
        "v_relative_l2_error": moments["v_relative_l2_error"],
        "v_mean_ratio": moments["v_mean_ratio"],
        "persistent_bytes": persistent,
        "transient_bytes": transient,
        "state_bytes_persistent": persistent,
        "state_bytes_transient_upper": transient,
        "full_adamw_persistent_bytes": full_persistent,
        "persistent_saving_vs_full_adamw": 1.0 - persistent / max(full_persistent, 1),
        "nonfinite_count": sum(int((~torch.isfinite(update_tensor)).sum().item()) for update_tensor in cand_updates),
        "same_or_lower_byte_dominance": "",
        "dominated_by_equal_or_lower_byte_control": "",
        "no_optimizer_training": "true",
        "parameter_updates": 0,
        "source_bound_note": SOURCE_BOUND_NOTE,
    }


def add_dominance(rows: list[dict[str, Any]]) -> None:
    control_methods = {METHOD_SCALAR_V, METHOD_FACTORED_V, METHOD_RANDOM_UPDATE, METHOD_PERIODIC_SVD}
    for row in rows:
        if row["method_identity"] not in {METHOD_IO_V, METHOD_IO_V_MEAN_SCALED, METHOD_IO_V_SOURCE_BIAS, METHOD_IO_MV}:
            continue
        controls = [
            other
            for other in rows
            if other["task"] == row["task"]
            and other["model"] == row["model"]
            and other["layer"] == row["layer"]
            and other["method_identity"] in control_methods
            and float(other["persistent_bytes"]) <= float(row["persistent_bytes"])
        ]
        dominators = [
            other["method_identity"]
            for other in controls
            if float(other["update_cosine"]) >= float(row["update_cosine"]) - 1e-12
            and float(other["relative_update_norm_error"]) <= float(row["relative_update_norm_error"]) + 1e-12
        ]
        row["dominated_by_equal_or_lower_byte_control"] = ";".join(sorted(dominators))
        row["same_or_lower_byte_dominance"] = str(len(dominators) == 0).lower()


def aggregate_rows(layer_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in layer_rows:
        grouped.setdefault((row["task"], row["model"], row["method_identity"]), []).append(row)
    out: list[dict[str, Any]] = []
    for (_task, _model, _method), rows in sorted(grouped.items()):
        first = rows[0]
        numeric = [
            "update_cosine",
            "relative_update_norm_error",
            "relative_update_l2_error",
            "m_cosine",
            "m_relative_l2_error",
            "v_cosine",
            "v_relative_l2_error",
            "v_mean_ratio",
            "persistent_saving_vs_full_adamw",
        ]
        agg = {
            "run_id": first["run_id"],
            "source": SOURCE,
            "source_url": SOURCE_URL,
            "source_version_date": SOURCE_VERSION,
            "task": first["task"],
            "model": first["model"],
            "layer": "__model_matrix_layers__",
            "method_identity": first["method_identity"],
            "optimizer": first["method_identity"],
            "is_proxy": first["is_proxy"],
            "proxy_target": first["proxy_target"],
            "proxy_faithfulness": first["proxy_faithfulness"],
            "rank": first["rank"],
            "buffer_size": first["buffer_size"],
            "matrix_shape": "all_matrix_layers",
            "init_seed": first["init_seed"],
            "batch_order_seed": first["batch_order_seed"],
            "beta1": first["beta1"],
            "beta2": first["beta2"],
            "eps": first["eps"],
            "persistent_bytes": sum(int(r["persistent_bytes"]) for r in rows),
            "transient_bytes": sum(int(r["transient_bytes"]) for r in rows),
            "state_bytes_persistent": sum(int(r["state_bytes_persistent"]) for r in rows),
            "state_bytes_transient_upper": sum(int(r["state_bytes_transient_upper"]) for r in rows),
            "same_or_lower_byte_dominance": str(all(str(r["same_or_lower_byte_dominance"]).lower() == "true" for r in rows)).lower()
            if first["method_identity"] in {METHOD_IO_V, METHOD_IO_V_MEAN_SCALED, METHOD_IO_V_SOURCE_BIAS, METHOD_IO_MV}
            else "",
            "dominated_by_equal_or_lower_byte_control": ";".join(
                sorted({token for r in rows for token in str(r["dominated_by_equal_or_lower_byte_control"]).split(";") if token})
            ),
            "no_optimizer_training": "true",
            "parameter_updates": 0,
        }
        for key in numeric:
            agg[f"{key}_mean"] = float(np.mean([float(r[key]) for r in rows]))
            agg[f"{key}_min"] = float(np.min([float(r[key]) for r in rows]))
            agg[f"{key}_max"] = float(np.max([float(r[key]) for r in rows]))
        out.append(agg)
    return out


def make_normalized_rows(aggregate: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in aggregate:
        rows.append(
            {
                "source": SOURCE,
                "task": row["task"],
                "model": row["model"],
                "optimizer": row["method_identity"],
                "method_identity": row["method_identity"],
                "is_proxy": row["is_proxy"],
                "proxy_target": row["proxy_target"],
                "proxy_faithfulness": row["proxy_faithfulness"],
                "rank": row["rank"],
                "matrix_shape": row["matrix_shape"],
                "lr": "",
                "final_loss": "",
                "final_acc": "",
                "early_loss_auc": "",
                "ref_optimizer": METHOD_FULL,
                "ref_final_loss": "",
                "ref_final_acc": "",
                "ref_early_loss_auc": "",
                "state_bytes_persistent": row["state_bytes_persistent"],
                "state_bytes_transient_upper": row["state_bytes_transient_upper"],
                "reconstruction_cosine": row["update_cosine_mean"],
                "update_norm_error": row["relative_update_norm_error_mean"],
                "not_dominated": row["same_or_lower_byte_dominance"],
                "same_or_lower_byte_dominance": row["same_or_lower_byte_dominance"],
                "gate_pass": "false",
                "no_optimizer_training": "true",
                "parameter_updates": 0,
            }
        )
    return rows


def build_gate(layer_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    candidate_rows = [r for r in layer_rows if r["method_identity"] == METHOD_IO_V_MEAN_SCALED]
    gate_rows: list[dict[str, Any]] = []
    pass_count = 0
    metric_pass_count = 0
    dominance_pass_count = 0
    tiny_pass_count = 0
    for row in sorted(candidate_rows, key=lambda r: (r["task"], r["model"], r["layer"])):
        metric_pass = float(row["update_cosine"]) >= 0.90 and float(row["relative_update_norm_error"]) <= 0.10
        dominance_pass = str(row["same_or_lower_byte_dominance"]).lower() == "true"
        credible_memory = float(row["persistent_saving_vs_full_adamw"]) > 0.0
        cell_pass = metric_pass and dominance_pass and credible_memory
        pass_count += int(cell_pass)
        metric_pass_count += int(metric_pass)
        dominance_pass_count += int(dominance_pass)
        tiny_pass_count += int(cell_pass and min(int(row["out_dim"]), int(row["in_dim"])) <= 16)
        gate_rows.append(
            {
                "task": row["task"],
                "model": row["model"],
                "layer": row["layer"],
                "method_identity": row["method_identity"],
                "matrix_shape": row["matrix_shape"],
                "update_cosine": row["update_cosine"],
                "relative_update_norm_error": row["relative_update_norm_error"],
                "metric_threshold_pass": str(metric_pass).lower(),
                "same_or_lower_byte_dominance": row["same_or_lower_byte_dominance"],
                "dominance_pass": str(dominance_pass).lower(),
                "dominated_by_equal_or_lower_byte_control": row["dominated_by_equal_or_lower_byte_control"],
                "persistent_bytes": row["persistent_bytes"],
                "full_adamw_persistent_bytes": row["full_adamw_persistent_bytes"],
                "persistent_saving_vs_full_adamw": row["persistent_saving_vs_full_adamw"],
                "credible_memory_saving": str(credible_memory).lower(),
                "cell_gate_pass": str(cell_pass).lower(),
                "proxy_faithfulness": row["proxy_faithfulness"],
                "stop_reason_if_fail": "" if cell_pass else "metric_threshold_or_control_dominance_or_memory_saving_failed",
            }
        )
    required = math.ceil((2.0 / 3.0) * len(candidate_rows))
    only_tiny_pass = pass_count > 0 and tiny_pass_count == pass_count
    proxy_too_weak = False
    overall = pass_count >= required and not only_tiny_pass and not proxy_too_weak
    primary_stop_reason = ""
    if not overall:
        if pass_count < required:
            primary_stop_reason = "io_v_only_proxy_v_mean_scaled_b4 did not pass 2/3 layer cells against metrics, controls, and memory"
        elif only_tiny_pass:
            primary_stop_reason = "only tiny layers passed"
        elif proxy_too_weak:
            primary_stop_reason = "proxy faithfulness too weak"
    summary = {
        "gate_subject": METHOD_IO_V_MEAN_SCALED,
        "layer_cell_count": len(candidate_rows),
        "required_pass_cells": required,
        "pass_cells": pass_count,
        "metric_pass_cells": metric_pass_count,
        "dominance_pass_cells": dominance_pass_count,
        "only_tiny_layers_pass": only_tiny_pass,
        "overall_gate_pass": overall,
        "recommendation": "continue_to_reviewed_training_probe" if overall else "stop_do_not_promote_to_training",
        "primary_stop_reason": primary_stop_reason,
    }
    gate_rows.append(
        {
            "task": "__overall__",
            "model": "__overall__",
            "layer": "__overall__",
            "method_identity": METHOD_IO_V_MEAN_SCALED,
            "matrix_shape": "",
            "update_cosine": "",
            "relative_update_norm_error": "",
            "metric_threshold_pass": "",
            "same_or_lower_byte_dominance": "",
            "dominance_pass": "",
            "dominated_by_equal_or_lower_byte_control": "",
            "persistent_bytes": "",
            "full_adamw_persistent_bytes": "",
            "persistent_saving_vs_full_adamw": "",
            "credible_memory_saving": "",
            "cell_gate_pass": str(overall).lower(),
            "proxy_faithfulness": "",
            "stop_reason_if_fail": primary_stop_reason,
        }
    )
    return gate_rows, summary


def run_methodology_gate(normalized_csv: Path, seed_csv: Path, out_dir: Path) -> dict[str, Any]:
    cli = Path("/workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py")
    cmd = [
        "uv",
        "run",
        "python",
        str(cli),
        "--normalized-csv",
        str(normalized_csv),
        "--seed-sidecar",
        str(seed_csv),
        "--source",
        SOURCE,
        "--out-dir",
        str(out_dir),
    ]
    result = subprocess.run(cmd, cwd="/workspace", text=True, capture_output=True, check=False)
    return {
        "command": " ".join(cmd),
        "returncode": result.returncode,
        "compatible": result.returncode == 0,
        "stdout_tail": result.stdout[-2000:],
        "stderr_tail": result.stderr[-2000:],
        "out_dir": str(out_dir),
        "note": "No-update geometry rows intentionally leave loss/accuracy fields blank; ingestion success does not imply optimizer benchmark validity.",
    }


def run_diagnostic(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    run_id = out_dir.name
    cells = [
        CellSpec("sklearn_digits", "mlp_h16", 64, 16, 10, args.init_seed, args.batch_order_seed),
        CellSpec("sklearn_digits", "mlp_h32", 64, 32, 10, args.init_seed + 1, args.batch_order_seed + 101),
        CellSpec("sklearn_digits", "mlp_h64", 64, 64, 10, args.init_seed + 2, args.batch_order_seed + 202),
    ]
    diagnostic_rows: list[dict[str, Any]] = []
    seed_rows: list[dict[str, Any]] = []
    cell_meta: list[dict[str, Any]] = []
    for cell in cells:
        traces, meta = collect_trace(cell, args.batch_count, args.batch_size)
        cell_meta.append({"task": cell.task, "model": cell.model, **meta})
        seed_rows.append(
            {
                "source": SOURCE,
                "task": cell.task,
                "model": cell.model,
                "seed": cell.init_seed,
                "init_seed": cell.init_seed,
                "batch_order_seed": cell.batch_order_seed,
                "batch_count": args.batch_count,
                "batch_size": args.batch_size,
                "initial_loss": meta["initial_loss"],
                "final_no_update_loss": meta["final_no_update_loss"],
                "mean_no_update_loss": meta["mean_no_update_loss"],
                "max_factorization_rel_error": meta["max_factorization_rel_error"],
                "optimizer_steps": 0,
                "parameter_updates": 0,
            }
        )
        for trace in traces:
            ref_m, ref_v, ref_updates = replay_adamw_reference(trace, args.beta1, args.beta2, args.eps)
            candidates: list[tuple[str, int, list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]] = []
            candidates.append((METHOD_FULL, 0, ref_m, ref_v, ref_updates))
            io_m, io_v, io_updates = replay_io_v(trace, args.beta1, args.beta2, args.eps, args.buffer_size)
            candidates.append((METHOD_IO_V, 0, io_m, io_v, io_updates))
            scaled_v, scaled_updates = replay_io_v_mean_scaled(ref_m, ref_v, io_v, args.eps)
            candidates.append((METHOD_IO_V_MEAN_SCALED, 0, ref_m, scaled_v, scaled_updates))
            source_m, source_v, source_updates = replay_io_v_source_bias(ref_m, io_v, args.beta1, args.beta2, args.eps)
            candidates.append((METHOD_IO_V_SOURCE_BIAS, 0, source_m, source_v, source_updates))
            iom_m, iom_v, iom_updates = replay_io_mv(trace, args.beta1, args.beta2, args.eps, args.buffer_size)
            candidates.append((METHOD_IO_MV, 0, iom_m, iom_v, iom_updates))
            scalar_v, scalar_updates = replay_scalar_v(ref_m, ref_v, args.eps)
            candidates.append((METHOD_SCALAR_V, 0, ref_m, scalar_v, scalar_updates))
            factored_v_seq, factored_updates = replay_factored_v(ref_m, ref_v, args.eps)
            candidates.append((METHOD_FACTORED_V, 0, ref_m, factored_v_seq, factored_updates))
            for rank in rank_sweep(trace.shape):
                random_updates = replay_random_update(ref_updates, rank, args.rank_seed + cell.init_seed + rank)
                candidates.append((METHOD_RANDOM_UPDATE, rank, ref_m, ref_v, random_updates))
                svd_updates = replay_periodic_svd_update(ref_updates, rank, args.svd_refresh_interval)
                candidates.append((METHOD_PERIODIC_SVD, rank, ref_m, ref_v, svd_updates))
            for method, rank, cand_m, cand_v, cand_updates in candidates:
                diagnostic_rows.append(
                    make_layer_row(
                        run_id,
                        cell,
                        trace,
                        method,
                        rank,
                        args.beta1,
                        args.beta2,
                        args.eps,
                        args.buffer_size,
                        args.svd_refresh_interval,
                        ref_m,
                        ref_v,
                        ref_updates,
                        cand_m,
                        cand_v,
                        cand_updates,
                    )
                )
    add_dominance(diagnostic_rows)
    diagnostic_rows = sorted(diagnostic_rows, key=lambda r: (r["task"], r["model"], r["layer"], r["method_identity"], int(r["rank"])))
    aggregate = aggregate_rows(diagnostic_rows)
    normalized = make_normalized_rows(aggregate)
    gate_rows, gate_summary = build_gate(diagnostic_rows)
    write_csv(out_dir / "diagnostic_rows.csv", diagnostic_rows)
    write_csv(out_dir / "aggregate.csv", aggregate)
    write_csv(out_dir / "gate.csv", gate_rows)
    write_csv(out_dir / "normalized_methodology.csv", normalized)
    write_csv(out_dir / "seed_sidecar.csv", seed_rows)
    methodology = run_methodology_gate(out_dir / "normalized_methodology.csv", out_dir / "seed_sidecar.csv", out_dir / "methodology_gate")
    max_rss_bytes = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    summary = {
        "run_id": run_id,
        "created_at": now_utc(),
        "prefix": PREFIX,
        "stage": "fast_lane_stage_2_no_training_diagnostic",
        "manager": "Planck",
        "source": {
            "name": "IO-Adam: Rethinking Memory-Efficient Adaptive Optimizers from Gradient Computation",
            "url": SOURCE_URL,
            "version_date": SOURCE_VERSION,
            "source_bound_note": SOURCE_BOUND_NOTE,
        },
        "commands": {
            "py_compile": f"uv run python -m py_compile {Path(__file__)}",
            "diagnostic": "uv run python "
            + str(Path(__file__))
            + " --out-dir "
            + str(out_dir)
            + f" --batch-count {args.batch_count} --batch-size {args.batch_size}",
            "methodology_gate": methodology["command"],
        },
        "beta1": args.beta1,
        "beta2": args.beta2,
        "eps": args.eps,
        "buffer_size": args.buffer_size,
        "batch_count": args.batch_count,
        "batch_size": args.batch_size,
        "no_optimizer_training": True,
        "parameter_updates": 0,
        "cell_metadata": cell_meta,
        "artifacts": {
            "diagnostic_rows_csv": str(out_dir / "diagnostic_rows.csv"),
            "aggregate_csv": str(out_dir / "aggregate.csv"),
            "gate_csv": str(out_dir / "gate.csv"),
            "normalized_methodology_csv": str(out_dir / "normalized_methodology.csv"),
            "seed_sidecar_csv": str(out_dir / "seed_sidecar.csv"),
            "summary_json": str(out_dir / "summary.json"),
            "methodology_gate_dir": str(out_dir / "methodology_gate"),
        },
        "gate": gate_summary,
        "methodology_gate": methodology,
        "max_rss_bytes": max_rss_bytes,
        "max_rss_mb": max_rss_bytes / (1024 * 1024),
        "limitations": [
            "No optimizer training, no parameter updates, and sklearn digits only; evidence is a source-bounded local proxy.",
            "The main proxy is faithful to IO-Adam Algorithm 2's second-moment factorization but uses full AdamW first moment.",
            "The weak IO m/v proxy uses EMA of mean input/output-gradient vectors and is not a faithful Algorithm 2 first moment.",
            "Low-rank update controls are diagnostic geometry controls, not full optimizer implementations.",
            "Memory accounting covers persistent optimizer state and transient reconstruction upper bounds for matrix weights only.",
        ],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--batch-count", type=int, default=48)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--buffer-size", type=int, default=4)
    parser.add_argument("--svd-refresh-interval", type=int, default=4)
    parser.add_argument("--init-seed", type=int, default=8101)
    parser.add_argument("--batch-order-seed", type=int, default=8111)
    parser.add_argument("--rank-seed", type=int, default=8121)
    args = parser.parse_args()
    summary = run_diagnostic(args)
    print(json.dumps({"out_dir": args.out_dir, "gate": summary["gate"], "max_rss_mb": summary["max_rss_mb"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
