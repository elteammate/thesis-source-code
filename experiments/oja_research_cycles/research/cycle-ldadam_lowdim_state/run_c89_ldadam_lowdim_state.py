#!/usr/bin/env python3
"""C89 LDAdam low-dimensional state no-training geometry diagnostic.

This script replays matrix-gradient streams and compares full AdamW update
geometry against low-dimensional projected Adam variants. It does not train a
model or apply parameter updates.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import resource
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


SOURCE = "C89"
PREFIX = "C89_ldadam_lowdim_state"
SOURCE_URL = "https://openreview.net/forum?id=Zkp1GuHerF"
SOURCE_VERSION = "ICLR 2025 poster; published 2025-01-22; modified 2025-03-01; accessed 2026-05-01"
PROXY_TARGET = "LDAdam"
DTYPE_BYTES = 4

METHOD_FULL = "full_adamw_reference"
METHOD_NAIVE = "naive_current_svd_projected_adam"
METHOD_PERIODIC = "periodic_svd_projected_adam"
METHOD_RANDOM = "random_fixed_subspace_projected_adam"
METHOD_LDADAM = "ldadam_like_projection_aware_ef_proxy"
METHOD_ROWCOL = "rowcol_factored_adam_control"

LOW_METHODS = {METHOD_NAIVE, METHOD_PERIODIC, METHOD_RANDOM, METHOD_LDADAM}


@dataclass(frozen=True)
class CellSpec:
    task: str
    model: str
    input_dim: int
    hidden_dim: int
    num_classes: int = 10


@dataclass
class LayerTrace:
    task: str
    model: str
    layer: str
    shape: tuple[int, int]
    init_seed: int
    batch_order_seed: int
    gradients: list[torch.Tensor]
    losses: list[float]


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


def tensor_cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    av = a.reshape(-1).double()
    bv = b.reshape(-1).double()
    an = torch.linalg.vector_norm(av)
    bn = torch.linalg.vector_norm(bv)
    if an.item() == 0.0 and bn.item() == 0.0:
        return 1.0
    if an.item() == 0.0 or bn.item() == 0.0:
        return 0.0
    return float(torch.dot(av, bv) / (an * bn))


def relative_l2_error(reference: torch.Tensor, candidate: torch.Tensor) -> float:
    ref_norm = torch.linalg.vector_norm(reference.reshape(-1).double())
    cand_norm = torch.linalg.vector_norm(candidate.reshape(-1).double())
    if ref_norm.item() == 0.0:
        return 0.0 if cand_norm.item() == 0.0 else math.inf
    return float(torch.linalg.vector_norm((reference - candidate).reshape(-1).double()) / ref_norm)


def safe_ratio(numer: float, denom: float) -> float:
    if denom == 0.0:
        return 0.0 if numer == 0.0 else math.inf
    return numer / denom


def finite_count(tensors: list[torch.Tensor]) -> tuple[int, int]:
    nonfinite = 0
    total = 0
    for tensor in tensors:
        total += tensor.numel()
        nonfinite += int((~torch.isfinite(tensor)).sum().item())
    return nonfinite, total


def load_digits_batches(batch_count: int, batch_size: int, seed: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    data = load_digits()
    x = data.data.astype(np.float32)
    x = StandardScaler().fit_transform(x).astype(np.float32)
    y = data.target.astype(np.int64)
    rng = np.random.default_rng(seed)
    needed = batch_count * batch_size
    order = rng.choice(len(x), size=needed, replace=needed > len(x))
    xt = torch.from_numpy(x[order])
    yt = torch.from_numpy(y[order])
    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    for i in range(batch_count):
        lo = i * batch_size
        hi = lo + batch_size
        batches.append((xt[lo:hi].contiguous(), yt[lo:hi].contiguous()))
    return batches


def collect_digits_traces(
    cells: list[CellSpec],
    batch_count: int,
    batch_size: int,
    seeds: list[int],
) -> tuple[list[LayerTrace], list[dict[str, Any]]]:
    traces: list[LayerTrace] = []
    sidecar: list[dict[str, Any]] = []
    for cell in cells:
        for seed_idx, seed in enumerate(seeds):
            init_seed = seed
            batch_order_seed = seed + 1000
            torch.manual_seed(init_seed)
            model = TinyMLP(cell.input_dim, cell.hidden_dim, cell.num_classes).cpu()
            model.train()
            batches = load_digits_batches(batch_count, batch_size, batch_order_seed)
            matrix_params = [(name, p) for name, p in model.named_parameters() if p.ndim == 2]
            grads: dict[str, list[torch.Tensor]] = {name: [] for name, _ in matrix_params}
            losses: list[float] = []
            for xb, yb in batches:
                model.zero_grad(set_to_none=True)
                logits = model(xb.float())
                loss = F.cross_entropy(logits, yb)
                loss.backward()
                losses.append(float(loss.detach().item()))
                for name, param in matrix_params:
                    if param.grad is None:
                        raise RuntimeError(f"missing gradient for {name}")
                    grads[name].append(param.grad.detach().cpu().float().clone())
            for name, layer_grads in grads.items():
                traces.append(
                    LayerTrace(
                        task=cell.task,
                        model=cell.model,
                        layer=name,
                        shape=tuple(layer_grads[0].shape),
                        init_seed=init_seed,
                        batch_order_seed=batch_order_seed,
                        gradients=layer_grads,
                        losses=losses,
                    )
                )
            sidecar.append(
                {
                    "source": SOURCE,
                    "task": cell.task,
                    "model": cell.model,
                    "seed_index": seed_idx,
                    "init_seed": init_seed,
                    "batch_order_seed": batch_order_seed,
                    "batch_count": batch_count,
                    "batch_size": batch_size,
                    "initial_no_update_loss": losses[0],
                    "final_no_update_loss": losses[-1],
                    "mean_no_update_loss": float(np.mean(losses)),
                    "parameter_updates": 0,
                }
            )
    return traces, sidecar


def orthonormal_random(rows: int, rank: int, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    raw = torch.randn(rows, rank, generator=gen, dtype=torch.float32)
    q, _ = torch.linalg.qr(raw, mode="reduced")
    return q[:, :rank].contiguous()


def align_basis_to_previous(basis: torch.Tensor, previous: torch.Tensor | None) -> torch.Tensor:
    if previous is None or previous.numel() == 0:
        return basis
    cols = min(basis.shape[1], previous.shape[1])
    out = basis.clone()
    for j in range(cols):
        if torch.dot(out[:, j], previous[:, j]).item() < 0.0:
            out[:, j].mul_(-1.0)
    return out


def svd_basis(matrix: torch.Tensor, rank: int, previous: torch.Tensor | None = None) -> torch.Tensor:
    u, _, _ = torch.linalg.svd(matrix.float(), full_matrices=False)
    basis = u[:, :rank].contiguous()
    return align_basis_to_previous(basis, previous)


def block_power_basis(matrix: torch.Tensor, previous: torch.Tensor | None, rank: int, seed: int) -> torch.Tensor:
    if previous is None or previous.numel() == 0:
        return svd_basis(matrix, rank)
    proposal = matrix @ (matrix.T @ previous)
    if torch.linalg.vector_norm(proposal).item() == 0.0:
        proposal = orthonormal_random(matrix.shape[0], rank, seed)
    q, _ = torch.linalg.qr(proposal.float(), mode="reduced")
    return align_basis_to_previous(q[:, :rank].contiguous(), previous)


def full_adamw_updates(
    grads: list[torch.Tensor],
    beta1: float,
    beta2: float,
    eps: float,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    m = torch.zeros_like(grads[0])
    v = torch.zeros_like(grads[0])
    updates: list[torch.Tensor] = []
    m_seq: list[torch.Tensor] = []
    v_seq: list[torch.Tensor] = []
    for step, grad in enumerate(grads, start=1):
        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * grad.square()
        m_hat = m / (1.0 - beta1**step)
        v_hat = v / (1.0 - beta2**step)
        updates.append(m_hat / (torch.sqrt(v_hat.clamp_min(0.0)) + eps))
        m_seq.append(m.clone())
        v_seq.append(v.clone())
    return updates, m_seq, v_seq


def low_state_bytes(shape: tuple[int, int], rank: int) -> int:
    rows, cols = shape
    return (rows * rank + 2 * rank * cols) * DTYPE_BYTES


def rowcol_state_bytes(shape: tuple[int, int]) -> int:
    rows, cols = shape
    return 2 * (rows + cols + 1) * DTYPE_BYTES


def full_state_bytes(shape: tuple[int, int]) -> int:
    rows, cols = shape
    return 2 * rows * cols * DTYPE_BYTES


def run_projected_adam(
    grads: list[torch.Tensor],
    rank: int,
    beta1: float,
    beta2: float,
    eps: float,
    method: str,
    seed: int,
    refresh_interval: int,
) -> dict[str, Any]:
    rows, cols = grads[0].shape
    basis: torch.Tensor | None = None
    if method == METHOD_RANDOM:
        basis = orthonormal_random(rows, rank, seed)
    m = torch.zeros(rank, cols, dtype=torch.float32)
    v = torch.zeros(rank, cols, dtype=torch.float32)
    updates: list[torch.Tensor] = []
    transition_errors: list[float] = []
    for step, grad in enumerate(grads, start=1):
        old_basis = basis
        old_m = m.clone()
        if method == METHOD_NAIVE:
            basis = svd_basis(grad, rank, previous=old_basis)
        elif method == METHOD_PERIODIC:
            if basis is None or step == 1 or ((step - 1) % refresh_interval == 0):
                basis = svd_basis(grad, rank, previous=old_basis)
        elif method == METHOD_RANDOM:
            assert basis is not None
        else:
            raise ValueError(method)
        assert basis is not None
        if old_basis is None:
            transition_errors.append(0.0)
        else:
            before = old_basis @ old_m
            after = basis @ old_m
            transition_errors.append(relative_l2_error(before, after))
        a = basis.T @ grad
        m = beta1 * m + (1.0 - beta1) * a
        v = beta2 * v + (1.0 - beta2) * a.square()
        m_hat = m / (1.0 - beta1**step)
        v_hat = v / (1.0 - beta2**step)
        updates.append(basis @ (m_hat / (torch.sqrt(v_hat.clamp_min(0.0)) + eps)))
    return {
        "updates": updates,
        "transition_errors": transition_errors,
        "residual_energies": [0.0 for _ in updates],
        "residual_growth_ratio": 0.0,
    }


def run_ldadam_proxy(
    grads: list[torch.Tensor],
    rank: int,
    beta1: float,
    beta2: float,
    eps: float,
    rho: float,
    seed: int,
) -> dict[str, Any]:
    rows, cols = grads[0].shape
    basis_prev: torch.Tensor | None = None
    m = torch.zeros(rank, cols, dtype=torch.float32)
    v = torch.zeros(rank, cols, dtype=torch.float32)
    xi = torch.zeros(rows, cols, dtype=torch.float32)
    updates: list[torch.Tensor] = []
    transition_errors: list[float] = []
    residual_energies: list[float] = []
    for step, grad in enumerate(grads, start=1):
        m_prev = m.clone()
        v_prev = v.clone()
        at_full = grad + xi
        if basis_prev is None:
            basis = svd_basis(at_full, rank)
            m_half = torch.zeros_like(m)
            v_half = torch.zeros_like(v)
            transition_loss = torch.zeros_like(grad)
        else:
            denom1_prev = max(1.0 - beta1 ** (step - 1), 1e-12)
            denom2_prev = max(1.0 - beta2 ** (step - 1), 1e-12)
            m_hat_prev = m_prev / denom1_prev
            v_hat_prev = v_prev / denom2_prev
            b = rho * (basis_prev @ m_hat_prev) + (1.0 - rho) * at_full
            basis = block_power_basis(b, basis_prev, rank, seed + step)
            change = basis.T @ basis_prev
            m_half = change @ m_prev
            transitioned_mean_hat = change @ m_hat_prev
            transitioned_var_hat = (change.square() @ (v_hat_prev - m_hat_prev.square())) + transitioned_mean_hat.square()
            v_half = (1.0 - beta2 ** (step - 1)) * transitioned_var_hat.abs()
            transition_loss = basis_prev @ m_prev - basis @ m_half
        a = basis.T @ at_full
        m = beta1 * m_half + (1.0 - beta1) * a
        v = (beta2 * v_half + (1.0 - beta2) * a.square()).clamp_min(0.0)
        m_hat = m / (1.0 - beta1**step)
        v_hat = v / (1.0 - beta2**step)
        updates.append(basis @ (m_hat / (torch.sqrt(v_hat) + eps)))
        projected_at = basis @ a
        xi = (at_full - projected_at) + (beta1 / (1.0 - beta1)) * transition_loss
        residual_energies.append(
            safe_ratio(
                float(torch.linalg.vector_norm(xi.reshape(-1).double())),
                float(torch.linalg.vector_norm(grad.reshape(-1).double())),
            )
        )
        if basis_prev is None:
            transition_errors.append(0.0)
        else:
            before_norm = float(torch.linalg.vector_norm((basis_prev @ m_prev).reshape(-1).double()))
            transition_errors.append(
                safe_ratio(float(torch.linalg.vector_norm(transition_loss.reshape(-1).double())), before_norm)
            )
        basis_prev = basis
    first = residual_energies[0] if residual_energies else 0.0
    last = residual_energies[-1] if residual_energies else 0.0
    return {
        "updates": updates,
        "transition_errors": transition_errors,
        "residual_energies": residual_energies,
        "residual_growth_ratio": safe_ratio(last, first) if first > 0.0 else last,
    }


def run_rowcol_control(
    grads: list[torch.Tensor],
    beta1: float,
    beta2: float,
    eps: float,
) -> dict[str, Any]:
    rows, cols = grads[0].shape
    row_m = torch.zeros(rows, 1, dtype=torch.float32)
    col_m = torch.zeros(1, cols, dtype=torch.float32)
    all_m = torch.zeros(1, 1, dtype=torch.float32)
    row_v = torch.zeros(rows, 1, dtype=torch.float32)
    col_v = torch.zeros(1, cols, dtype=torch.float32)
    all_v = torch.zeros(1, 1, dtype=torch.float32)
    updates: list[torch.Tensor] = []
    for step, grad in enumerate(grads, start=1):
        row_g = grad.mean(dim=1, keepdim=True)
        col_g = grad.mean(dim=0, keepdim=True)
        all_g = grad.mean().reshape(1, 1)
        g2 = grad.square()
        row_g2 = g2.mean(dim=1, keepdim=True)
        col_g2 = g2.mean(dim=0, keepdim=True)
        all_g2 = g2.mean().reshape(1, 1)
        row_m = beta1 * row_m + (1.0 - beta1) * row_g
        col_m = beta1 * col_m + (1.0 - beta1) * col_g
        all_m = beta1 * all_m + (1.0 - beta1) * all_g
        row_v = beta2 * row_v + (1.0 - beta2) * row_g2
        col_v = beta2 * col_v + (1.0 - beta2) * col_g2
        all_v = beta2 * all_v + (1.0 - beta2) * all_g2
        m_hat = (row_m + col_m - all_m) / (1.0 - beta1**step)
        row_v_hat = row_v / (1.0 - beta2**step)
        col_v_hat = col_v / (1.0 - beta2**step)
        all_v_hat = all_v / (1.0 - beta2**step)
        v_hat = (row_v_hat @ col_v_hat) / all_v_hat.clamp_min(1e-12)
        updates.append(m_hat / (torch.sqrt(v_hat) + eps))
    return {
        "updates": updates,
        "transition_errors": [0.0 for _ in updates],
        "residual_energies": [0.0 for _ in updates],
        "residual_growth_ratio": 0.0,
    }


def summarize_updates(
    reference: list[torch.Tensor],
    candidate: list[torch.Tensor],
    transition_errors: list[float],
    residual_energies: list[float],
) -> dict[str, float]:
    cosines = [tensor_cosine(a, b) for a, b in zip(reference, candidate)]
    norm_errors = [relative_l2_error(a, b) for a, b in zip(reference, candidate)]
    return {
        "update_cosine": cosines[-1],
        "mean_update_cosine": float(np.mean(cosines)),
        "min_update_cosine": float(np.min(cosines)),
        "relative_update_norm_error": norm_errors[-1],
        "mean_relative_update_norm_error": float(np.mean(norm_errors)),
        "max_relative_update_norm_error": float(np.max(norm_errors)),
        "subspace_transition_error": float(np.mean(transition_errors)) if transition_errors else 0.0,
        "max_subspace_transition_error": float(np.max(transition_errors)) if transition_errors else 0.0,
        "residual_energy": residual_energies[-1] if residual_energies else 0.0,
        "mean_residual_energy": float(np.mean(residual_energies)) if residual_energies else 0.0,
        "max_residual_energy": float(np.max(residual_energies)) if residual_energies else 0.0,
    }


def rank_sweep(shape: tuple[int, int], max_rank: int) -> list[int]:
    cap = min(min(shape), max_rank)
    candidates = {1, 2, 4, cap}
    return sorted(r for r in candidates if 1 <= r <= cap)


def method_state_bytes(method: str, shape: tuple[int, int], rank: int) -> int:
    if method == METHOD_FULL:
        return full_state_bytes(shape)
    if method == METHOD_ROWCOL:
        return rowcol_state_bytes(shape)
    if method in LOW_METHODS:
        return low_state_bytes(shape, rank)
    raise ValueError(method)


def method_transient_bytes(method: str, shape: tuple[int, int], rank: int) -> int:
    rows, cols = shape
    matrix = rows * cols * DTYPE_BYTES
    if method == METHOD_LDADAM:
        return matrix + low_state_bytes(shape, rank)
    if method == METHOD_PERIODIC:
        return matrix + low_state_bytes(shape, rank)
    if method in {METHOD_NAIVE, METHOD_RANDOM, METHOD_ROWCOL, METHOD_FULL}:
        return matrix
    return matrix


def make_row(
    run_id: str,
    trace: LayerTrace,
    method: str,
    rank: int,
    reference: list[torch.Tensor],
    result: dict[str, Any],
    beta1: float,
    beta2: float,
    eps: float,
    refresh_interval: int,
    rho: float,
) -> dict[str, Any]:
    updates = result["updates"]
    metrics = summarize_updates(reference, updates, result["transition_errors"], result["residual_energies"])
    nonfinite, total = finite_count(updates)
    full_bytes = full_state_bytes(trace.shape)
    persistent = method_state_bytes(method, trace.shape, rank)
    return {
        "run_id": run_id,
        "source": SOURCE,
        "task": trace.task,
        "model": trace.model,
        "layer": trace.layer,
        "cell_id": f"{trace.task}/{trace.model}/{trace.layer}",
        "row_type": "seed_layer",
        "method_identity": method,
        "optimizer": method,
        "is_proxy": "true" if method == METHOD_LDADAM else "false",
        "proxy_target": PROXY_TARGET if method == METHOD_LDADAM else "",
        "proxy_faithfulness": (
            "source_equation_proxy_no_training_block_power_projection_aware_state_transition_generalized_error_feedback"
            if method == METHOD_LDADAM
            else ""
        ),
        "rank": rank,
        "matrix_shape": f"{trace.shape[0]}x{trace.shape[1]}",
        "init_seed": trace.init_seed,
        "batch_order_seed": trace.batch_order_seed,
        "batch_count": len(trace.gradients),
        "beta1": beta1,
        "beta2": beta2,
        "eps": eps,
        "rho": rho if method == METHOD_LDADAM else "",
        "svd_refresh_interval": refresh_interval if method == METHOD_PERIODIC else "",
        "update_cosine": metrics["update_cosine"],
        "mean_update_cosine": metrics["mean_update_cosine"],
        "min_update_cosine": metrics["min_update_cosine"],
        "relative_update_norm_error": metrics["relative_update_norm_error"],
        "mean_relative_update_norm_error": metrics["mean_relative_update_norm_error"],
        "max_relative_update_norm_error": metrics["max_relative_update_norm_error"],
        "subspace_transition_error": metrics["subspace_transition_error"],
        "max_subspace_transition_error": metrics["max_subspace_transition_error"],
        "residual_energy": metrics["residual_energy"],
        "mean_residual_energy": metrics["mean_residual_energy"],
        "max_residual_energy": metrics["max_residual_energy"],
        "residual_growth_ratio": result["residual_growth_ratio"],
        "optimizer_state_persistent_bytes": persistent,
        "state_bytes_persistent": persistent,
        "full_adamw_reference_bytes": full_bytes,
        "state_saving_vs_full": 1.0 - (persistent / full_bytes),
        "ef_residual_reused_grad_bytes": trace.shape[0] * trace.shape[1] * DTYPE_BYTES if method == METHOD_LDADAM else 0,
        "state_bytes_transient_upper": method_transient_bytes(method, trace.shape, rank),
        "nonfinite_count": nonfinite,
        "tensor_value_count": total,
        "no_optimizer_training": "true",
        "parameter_updates": 0,
        "dominates_naive_same_rank": "",
        "dominates_random_same_rank": "",
        "dominates_periodic_svd_same_rank": "",
        "dominated_by_equal_or_lower_byte_control": "",
        "control_dominance_flags": "",
    }


def aggregate_rows(seed_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str, str, int], list[dict[str, Any]]] = {}
    for row in seed_rows:
        key = (row["task"], row["model"], row["layer"], row["method_identity"], int(row["rank"]))
        groups.setdefault(key, []).append(row)
    out: list[dict[str, Any]] = []
    metric_fields = [
        "update_cosine",
        "mean_update_cosine",
        "min_update_cosine",
        "relative_update_norm_error",
        "mean_relative_update_norm_error",
        "max_relative_update_norm_error",
        "subspace_transition_error",
        "max_subspace_transition_error",
        "residual_energy",
        "mean_residual_energy",
        "max_residual_energy",
        "residual_growth_ratio",
        "state_saving_vs_full",
    ]
    for key, rows in groups.items():
        first = rows[0].copy()
        first["row_type"] = "cell_aggregate"
        first["init_seed"] = "aggregate"
        first["batch_order_seed"] = "aggregate"
        first["seed_count"] = len(rows)
        for field in metric_fields:
            first[field] = float(np.mean([float(r[field]) for r in rows]))
        first["nonfinite_count"] = sum(int(r["nonfinite_count"]) for r in rows)
        first["tensor_value_count"] = sum(int(r["tensor_value_count"]) for r in rows)
        out.append(first)
    return sorted(out, key=lambda r: (r["task"], r["model"], r["layer"], int(r["rank"]), r["method_identity"]))


def dominates(candidate: dict[str, Any], control: dict[str, Any], tol: float = 1e-12) -> bool:
    return (
        float(control["state_bytes_persistent"]) <= float(candidate["state_bytes_persistent"]) + tol
        and float(control["update_cosine"]) >= float(candidate["update_cosine"]) - tol
        and float(control["relative_update_norm_error"]) <= float(candidate["relative_update_norm_error"]) + tol
    )


def candidate_beats(candidate: dict[str, Any], control: dict[str, Any], tol: float = 1e-12) -> bool:
    return (
        float(candidate["state_bytes_persistent"]) <= float(control["state_bytes_persistent"]) + tol
        and float(candidate["update_cosine"]) >= float(control["update_cosine"]) - tol
        and float(candidate["relative_update_norm_error"]) <= float(control["relative_update_norm_error"]) + tol
    )


def add_control_flags(rows: list[dict[str, Any]]) -> None:
    by_key: dict[tuple[str, str, str, str, int], dict[str, Any]] = {}
    for row in rows:
        by_key[(row["task"], row["model"], row["layer"], row["method_identity"], int(row["rank"]))] = row
    for row in rows:
        if row["method_identity"] != METHOD_LDADAM:
            continue
        base = (row["task"], row["model"], row["layer"])
        rank = int(row["rank"])
        flags: list[str] = []
        for method, field in [
            (METHOD_NAIVE, "dominates_naive_same_rank"),
            (METHOD_RANDOM, "dominates_random_same_rank"),
            (METHOD_PERIODIC, "dominates_periodic_svd_same_rank"),
        ]:
            control = by_key.get((*base, method, rank))
            value = candidate_beats(row, control) if control else False
            row[field] = str(value).lower()
            if not value:
                flags.append(f"not_beating_{method}")
        for control in rows:
            if control is row:
                continue
            if (control["task"], control["model"], control["layer"]) != base:
                continue
            if control["method_identity"] == METHOD_FULL:
                continue
            if dominates(row, control):
                flags.append(f"dominated_by_{control['method_identity']}_rank{control['rank']}")
        row["dominated_by_equal_or_lower_byte_control"] = str(any(f.startswith("dominated_by_") for f in flags)).lower()
        row["control_dominance_flags"] = ";".join(flags)


def make_gate_rows(aggregate: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    add_control_flags(aggregate)
    candidates = [r for r in aggregate if r["method_identity"] == METHOD_LDADAM]
    by_cell: dict[str, list[dict[str, Any]]] = {}
    for row in candidates:
        by_cell.setdefault(row["cell_id"], []).append(row)
    gate_rows: list[dict[str, Any]] = []
    passed = 0
    for cell_id, rows in sorted(by_cell.items()):
        best = sorted(
            rows,
            key=lambda r: (
                str(r["dominated_by_equal_or_lower_byte_control"]).lower() == "false",
                str(r["dominates_naive_same_rank"]).lower() == "true",
                str(r["dominates_random_same_rank"]).lower() == "true",
                str(r["dominates_periodic_svd_same_rank"]).lower() == "true",
                float(r["update_cosine"]),
                -float(r["relative_update_norm_error"]),
            ),
            reverse=True,
        )[0]
        residual_growth_ok = float(best["residual_growth_ratio"]) <= 1.25
        cell_pass = (
            float(best["update_cosine"]) >= 0.90
            and float(best["relative_update_norm_error"]) <= 0.10
            and str(best["dominates_naive_same_rank"]).lower() == "true"
            and str(best["dominates_random_same_rank"]).lower() == "true"
            and str(best["dominates_periodic_svd_same_rank"]).lower() == "true"
            and str(best["dominated_by_equal_or_lower_byte_control"]).lower() == "false"
            and residual_growth_ok
            and int(best["nonfinite_count"]) == 0
        )
        passed += int(cell_pass)
        gate_rows.append(
            {
                "cell_id": cell_id,
                "task": best["task"],
                "model": best["model"],
                "layer": best["layer"],
                "selected_rank": best["rank"],
                "update_cosine": best["update_cosine"],
                "relative_update_norm_error": best["relative_update_norm_error"],
                "subspace_transition_error": best["subspace_transition_error"],
                "residual_energy": best["residual_energy"],
                "residual_growth_ratio": best["residual_growth_ratio"],
                "optimizer_state_persistent_bytes": best["state_bytes_persistent"],
                "full_adamw_reference_bytes": best["full_adamw_reference_bytes"],
                "dominates_naive_same_rank": best["dominates_naive_same_rank"],
                "dominates_random_same_rank": best["dominates_random_same_rank"],
                "dominates_periodic_svd_same_rank": best["dominates_periodic_svd_same_rank"],
                "dominated_by_equal_or_lower_byte_control": best["dominated_by_equal_or_lower_byte_control"],
                "control_dominance_flags": best["control_dominance_flags"],
                "nonfinite_count": best["nonfinite_count"],
                "cell_gate_pass": str(cell_pass).lower(),
            }
        )
    total = len(by_cell)
    required = math.ceil((2.0 / 3.0) * total) if total else 0
    overall = passed >= required and total > 0
    stop_reasons: list[str] = []
    if not overall:
        stop_reasons.append(f"passed_{passed}_of_{total}_cells_required_{required}")
    if any(float(r["residual_growth_ratio"]) > 1.25 for r in gate_rows):
        stop_reasons.append("error_feedback_energy_growth")
    if any(str(r["dominates_periodic_svd_same_rank"]).lower() != "true" for r in gate_rows):
        stop_reasons.append("periodic_svd_explains_or_beats_geometry")
    if any(str(r["dominates_random_same_rank"]).lower() != "true" for r in gate_rows):
        stop_reasons.append("random_basis_matches_or_beats_geometry")
    summary = {
        "overall_gate_pass": overall,
        "passed_cells": passed,
        "total_cells": total,
        "required_cells": required,
        "gate_decision": "propose_tiny_smoke" if overall else "stop_do_not_promote_to_training",
        "stop_reasons": stop_reasons,
    }
    gate_rows.append(
        {
            "cell_id": "__overall__",
            "task": "all",
            "model": "all",
            "layer": "all",
            "selected_rank": "",
            "update_cosine": "",
            "relative_update_norm_error": "",
            "subspace_transition_error": "",
            "residual_energy": "",
            "residual_growth_ratio": "",
            "optimizer_state_persistent_bytes": "",
            "full_adamw_reference_bytes": "",
            "dominates_naive_same_rank": "",
            "dominates_random_same_rank": "",
            "dominates_periodic_svd_same_rank": "",
            "dominated_by_equal_or_lower_byte_control": "",
            "control_dominance_flags": ";".join(stop_reasons),
            "nonfinite_count": sum(int(r["nonfinite_count"]) for r in gate_rows if r["cell_id"] != "__overall__"),
            "cell_gate_pass": str(overall).lower(),
        }
    )
    return gate_rows, summary


def make_normalized_rows(aggregate: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in aggregate:
        rows.append(
            {
                "source": SOURCE,
                "task": row["task"],
                "model": row["model"],
                "layer": row["layer"],
                "optimizer": row["optimizer"],
                "method_identity": row["method_identity"],
                "is_proxy": row["is_proxy"],
                "proxy_target": row["proxy_target"],
                "rank": row["rank"],
                "matrix_shape": row["matrix_shape"],
                "config_id": f"{row['method_identity']}_r{row['rank']}",
                "final_loss": "",
                "final_acc": "",
                "early_loss_auc": "",
                "ref_optimizer": METHOD_FULL,
                "state_bytes_persistent": row["state_bytes_persistent"],
                "state_bytes_transient_upper": row["state_bytes_transient_upper"],
                "update_cosine_to_ref": row["update_cosine"],
                "relative_update_norm_error": row["relative_update_norm_error"],
                "subspace_transition_error": row["subspace_transition_error"],
                "residual_energy": row["residual_energy"],
                "nonfinite_count": row["nonfinite_count"],
                "same_or_lower_byte_dominance": row["dominated_by_equal_or_lower_byte_control"],
                "gate_pass": "false",
                "notes": "no-training gradient replay/update-geometry diagnostic",
            }
        )
    return rows


def parse_seeds(text: str) -> list[int]:
    seeds = [int(part.strip()) for part in text.split(",") if part.strip()]
    if not seeds:
        raise ValueError("at least one seed is required")
    return seeds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--batch-count", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seeds", type=str, default="8901,8902,8903")
    parser.add_argument("--hidden-dims", type=str, default="16,32,64")
    parser.add_argument("--max-rank", type=int, default=4)
    parser.add_argument("--refresh-interval", type=int, default=4)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.99)
    parser.add_argument("--eps", type=float, default=1e-8)
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = out_dir.name
    seeds = parse_seeds(args.seeds)
    hidden_dims = [int(part.strip()) for part in args.hidden_dims.split(",") if part.strip()]
    cells = [CellSpec(task="sklearn_digits", model=f"mlp_h{h}", input_dim=64, hidden_dim=h) for h in hidden_dims]
    rho = args.beta1

    traces, sidecar = collect_digits_traces(cells, args.batch_count, args.batch_size, seeds)
    seed_rows: list[dict[str, Any]] = []
    for trace in traces:
        reference, _, _ = full_adamw_updates(trace.gradients, args.beta1, args.beta2, args.eps)
        full_result = {
            "updates": reference,
            "transition_errors": [0.0 for _ in reference],
            "residual_energies": [0.0 for _ in reference],
            "residual_growth_ratio": 0.0,
        }
        seed_rows.append(
            make_row(
                run_id,
                trace,
                METHOD_FULL,
                min(trace.shape),
                reference,
                full_result,
                args.beta1,
                args.beta2,
                args.eps,
                args.refresh_interval,
                rho,
            )
        )
        rowcol = run_rowcol_control(trace.gradients, args.beta1, args.beta2, args.eps)
        seed_rows.append(
            make_row(
                run_id,
                trace,
                METHOD_ROWCOL,
                0,
                reference,
                rowcol,
                args.beta1,
                args.beta2,
                args.eps,
                args.refresh_interval,
                rho,
            )
        )
        for rank in rank_sweep(trace.shape, args.max_rank):
            for method in [METHOD_RANDOM, METHOD_NAIVE, METHOD_PERIODIC]:
                result = run_projected_adam(
                    trace.gradients,
                    rank,
                    args.beta1,
                    args.beta2,
                    args.eps,
                    method,
                    seed=trace.init_seed + rank * 17,
                    refresh_interval=args.refresh_interval,
                )
                seed_rows.append(
                    make_row(
                        run_id,
                        trace,
                        method,
                        rank,
                        reference,
                        result,
                        args.beta1,
                        args.beta2,
                        args.eps,
                        args.refresh_interval,
                        rho,
                    )
                )
            ldadam = run_ldadam_proxy(
                trace.gradients,
                rank,
                args.beta1,
                args.beta2,
                args.eps,
                rho,
                seed=trace.init_seed + rank * 31,
            )
            seed_rows.append(
                make_row(
                    run_id,
                    trace,
                    METHOD_LDADAM,
                    rank,
                    reference,
                    ldadam,
                    args.beta1,
                    args.beta2,
                    args.eps,
                    args.refresh_interval,
                    rho,
                )
            )

    add_control_flags(seed_rows)
    aggregate = aggregate_rows(seed_rows)
    gate_rows, gate_summary = make_gate_rows(aggregate)
    normalized = make_normalized_rows(aggregate)

    write_csv(out_dir / "diagnostic_rows.csv", seed_rows)
    write_csv(out_dir / "aggregate.csv", aggregate)
    write_csv(out_dir / "gate.csv", gate_rows)
    write_csv(out_dir / "normalized_methodology.csv", normalized)
    write_csv(out_dir / "seed_sidecar.csv", sidecar)

    summary = {
        "schema": "c89-ldadam-lowdim-state-diagnostic-v1",
        "run_id": run_id,
        "created_at": now_utc(),
        "source_url": SOURCE_URL,
        "source_version": SOURCE_VERSION,
        "proxy_target": PROXY_TARGET,
        "proxy_faithfulness": "source_equation_proxy_no_training_not_official_optimizer",
        "no_optimizer_training": True,
        "parameter_updates": 0,
        "config": {
            "batch_count": args.batch_count,
            "batch_size": args.batch_size,
            "seeds": seeds,
            "hidden_dims": hidden_dims,
            "max_rank": args.max_rank,
            "refresh_interval": args.refresh_interval,
            "beta1": args.beta1,
            "beta2": args.beta2,
            "eps": args.eps,
            "rho": rho,
        },
        "methods": {
            METHOD_FULL: "full-matrix AdamW gradient update reference with beta-corrected m/v and no decoupled weight decay term",
            METHOD_NAIVE: "current-gradient SVD basis each batch; projected Adam state kept in low coordinates without projection-aware transport",
            METHOD_PERIODIC: "GaLore-like periodic SVD basis refresh; projected Adam state kept in low coordinates without projection-aware transport",
            METHOD_RANDOM: "fixed random orthonormal left basis; projected Adam state in that basis",
            METHOD_LDADAM: (
                "proxy using At=g+xi, Bt=rho*U_prev*mhat_prev+(1-rho)*At, one block-power basis update, "
                "m_half=U.T@U_prev@m_prev, LDAdam-style v_half transition, and xi_next=(At-U@a)+beta1/(1-beta1)*(U_prev@m_prev-U@m_half)"
            ),
            METHOD_ROWCOL: "row/column additive factored Adam control for first and second moments",
        },
        "gate": gate_summary,
        "artifacts": {
            "diagnostic_rows_csv": str(out_dir / "diagnostic_rows.csv"),
            "aggregate_csv": str(out_dir / "aggregate.csv"),
            "gate_csv": str(out_dir / "gate.csv"),
            "normalized_methodology_csv": str(out_dir / "normalized_methodology.csv"),
            "seed_sidecar_csv": str(out_dir / "seed_sidecar.csv"),
        },
        "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    (out_dir / "commands_run.txt").write_text(
        "\n".join(
            [
                "uv run python -m py_compile /workspace/research/cycle-ldadam_lowdim_state/run_c89_ldadam_lowdim_state.py",
                f"uv run python /workspace/research/cycle-ldadam_lowdim_state/run_c89_ldadam_lowdim_state.py --out-dir {out_dir} --batch-count {args.batch_count} --batch-size {args.batch_size} --seeds {args.seeds} --hidden-dims {args.hidden_dims} --max-rank {args.max_rank} --refresh-interval {args.refresh_interval} --beta1 {args.beta1} --beta2 {args.beta2}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"out_dir": str(out_dir), "gate": gate_summary, "max_rss_mb": summary["max_rss_mb"]}, indent=2))


if __name__ == "__main__":
    main()
