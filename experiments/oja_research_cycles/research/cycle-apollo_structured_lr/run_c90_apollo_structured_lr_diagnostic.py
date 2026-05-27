#!/usr/bin/env python3
"""C90 APOLLO structured-LR no-training diagnostic.

This script collects deterministic no-update matrix gradients from a tiny MLP
on sklearn digits and from analytic matrix streams. It compares full AdamW
update geometry against low-memory structured learning-rate scaling controls.

The APOLLO rows are explicitly proxies: they approximate the source boundary
available for this cycle, namely random-projection auxiliary state used for
channel-wise LR scaling. They do not claim to match official APOLLO code.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import resource
import subprocess
from collections import defaultdict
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


SOURCE = "C90"
PREFIX = "C90_apollo_structured_lr"
ROOT = Path("/workspace")
WORKSPACE = ROOT / "research/cycle-apollo_structured_lr"
METHODOLOGY_CLI = ROOT / "research/cycle-methodology-gate-cli/methodology_gate_cli.py"
DTYPE_BYTES = 4

METHOD_REF = "full_adamw_m_v_reference"
METHOD_SCALAR = "scalar_v_tensorwise_control"
METHOD_ROW = "row_wise_v_control"
METHOD_COL = "column_wise_v_control"
METHOD_BLOCK = "blockwise_v_adam_mini_style_control"
METHOD_RANDOM_LR = "same_byte_random_low_rank_projection_control"
METHOD_SVD = "same_byte_periodic_svd_low_rank_control"
METHOD_APOLLO = "apollo_like_random_projection_structured_scaling_proxy"
METHOD_APOLLO_MINI = "apollo_mini_like_rank1_tensorwise_scaling_proxy"

SOURCE_URL = "https://openreview.net/forum?id=mJrPkdcZDj"
SOURCE_VERSION = "published 2025-02-11; modified 2025-05-13; accessed 2026-05-01"
SOURCE_BOUNDARY = (
    "APOLLO approximates channel-wise learning-rate scaling with a low-rank "
    "auxiliary state using random projection; APOLLO-MINI uses tensor-wise "
    "scaling/rank-1 auxiliary subspace. Official equations/code were not "
    "inspected here, so APOLLO-family rows are proxy rows."
)


@dataclass(frozen=True)
class Cell:
    task: str
    model: str
    layer: str
    shape: tuple[int, int]
    seed: int
    gradient_source: str


class TinyMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(64, 32)
        self.fc2 = nn.Linear(32, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = F.gelu(self.fc1(x.flatten(1)))
        return self.fc2(hidden)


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


def rel_norm_error(reference: torch.Tensor, candidate: torch.Tensor) -> float:
    ref_norm = torch.linalg.vector_norm(reference.reshape(-1).double()).item()
    cand_norm = torch.linalg.vector_norm(candidate.reshape(-1).double()).item()
    if ref_norm == 0.0:
        return 0.0 if cand_norm == 0.0 else math.inf
    return abs(cand_norm - ref_norm) / ref_norm


def pred_decrease_error(grad: torch.Tensor, reference: torch.Tensor, candidate: torch.Tensor) -> float:
    ref = float(torch.sum(grad.double() * reference.double()))
    cand = float(torch.sum(grad.double() * candidate.double()))
    denom = max(abs(ref), 1e-12)
    return abs(cand - ref) / denom


def geometry_score(cosine: float, norm_error: float, decrease_error: float) -> float:
    return (1.0 - cosine) + norm_error + decrease_error


def random_orthonormal(dim: int, rank: int, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    raw = torch.randn(dim, rank, generator=gen, dtype=torch.float64)
    q, _ = torch.linalg.qr(raw, mode="reduced")
    return q[:, :rank].contiguous()


def load_digits_batches(seed: int, batch_count: int, batch_size: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    data = load_digits()
    x = StandardScaler().fit_transform(data.data.astype(np.float32)).astype(np.float32)
    y = data.target.astype(np.int64)
    rng = np.random.default_rng(seed)
    needed = batch_count * batch_size
    order = rng.choice(len(x), size=needed, replace=needed > len(x))
    xs = torch.from_numpy(x[order])
    ys = torch.from_numpy(y[order])
    return [(xs[i * batch_size : (i + 1) * batch_size], ys[i * batch_size : (i + 1) * batch_size]) for i in range(batch_count)]


def collect_digits_gradients(seed: int, batch_count: int, batch_size: int) -> tuple[list[tuple[Cell, list[torch.Tensor]]], dict[str, Any]]:
    torch.manual_seed(seed)
    model = TinyMLP().cpu()
    model.train()
    batches = load_digits_batches(seed + 17, batch_count, batch_size)
    grads: dict[str, list[torch.Tensor]] = {"fc1.weight": [], "fc2.weight": []}
    losses: list[float] = []
    for x, y in batches:
        model.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        losses.append(float(loss.detach()))
        for name in grads:
            grad = dict(model.named_parameters())[name].grad
            assert grad is not None
            grads[name].append(grad.detach().double().clone())
    cells = [
        (
            Cell("sklearn_digits_no_update", "tiny_mlp_64_32_10", "fc1.weight", (32, 64), seed, "autograd_digits"),
            grads["fc1.weight"],
        ),
        (
            Cell("sklearn_digits_no_update", "tiny_mlp_64_32_10", "fc2.weight", (10, 32), seed, "autograd_digits"),
            grads["fc2.weight"],
        ),
    ]
    meta = {
        "seed": seed,
        "batch_order_seed": seed + 17,
        "batch_count": batch_count,
        "batch_size": batch_size,
        "initial_loss": losses[0],
        "final_no_update_loss": losses[-1],
        "mean_no_update_loss": float(np.mean(losses)),
        "parameter_updates": 0,
    }
    return cells, meta


def analytic_gradients(name: str, shape: tuple[int, int], seed: int, steps: int) -> list[torch.Tensor]:
    out_dim, in_dim = shape
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    row_scale = torch.linspace(0.55, 1.75, out_dim, dtype=torch.float64).unsqueeze(1)
    col_scale = torch.linspace(1.45, 0.65, in_dim, dtype=torch.float64).unsqueeze(0)
    left_a = torch.randn(out_dim, 3, generator=gen, dtype=torch.float64) / math.sqrt(out_dim)
    right_a = torch.randn(3, in_dim, generator=gen, dtype=torch.float64) / math.sqrt(in_dim)
    left_b = torch.randn(out_dim, 3, generator=gen, dtype=torch.float64) / math.sqrt(out_dim)
    right_b = torch.randn(3, in_dim, generator=gen, dtype=torch.float64) / math.sqrt(in_dim)
    grads: list[torch.Tensor] = []
    for step in range(steps):
        phase = 2.0 * math.pi * step / max(steps - 1, 1)
        noise = torch.randn(out_dim, in_dim, generator=gen, dtype=torch.float64)
        if name == "analytic_low_rank_stable":
            signal = (1.0 + 0.15 * math.sin(phase)) * (left_a @ right_a)
            grad = 5.0 * signal + 0.08 * row_scale * col_scale * noise
        elif name == "analytic_row_channel_drift":
            row_wave = 1.0 + 0.45 * torch.sin(torch.linspace(0.0, math.pi, out_dim, dtype=torch.float64) + phase).unsqueeze(1)
            grad = row_wave * row_scale * (0.35 * noise + 1.5 * (left_a @ right_a))
        elif name == "analytic_regime_shift":
            mix = 0.0 if step < steps // 2 else 1.0
            signal = (1.0 - mix) * (left_a @ right_a) + mix * (left_b @ right_b)
            grad = 4.0 * signal + 0.12 * row_scale * col_scale * noise
        else:
            raise ValueError(f"unknown analytic stream {name}")
        grads.append(grad.contiguous())
    return grads


def collect_all_cells(seeds: list[int], batch_count: int, batch_size: int, analytic_steps: int) -> tuple[list[tuple[Cell, list[torch.Tensor]]], list[dict[str, Any]]]:
    all_cells: list[tuple[Cell, list[torch.Tensor]]] = []
    seed_meta: list[dict[str, Any]] = []
    for seed in seeds:
        digit_cells, meta = collect_digits_gradients(seed, batch_count, batch_size)
        all_cells.extend(digit_cells)
        seed_meta.append({"source": SOURCE, "task": "sklearn_digits_no_update", **meta})
        for offset, name in enumerate(("analytic_low_rank_stable", "analytic_row_channel_drift", "analytic_regime_shift")):
            shape = (48, 24)
            stream_seed = seed + 1000 + 97 * offset
            cell = Cell(name, "analytic_matrix_stream", "matrix", shape, seed, "analytic")
            grads = analytic_gradients(name, shape, stream_seed, analytic_steps)
            all_cells.append((cell, grads))
            seed_meta.append(
                {
                    "source": SOURCE,
                    "task": name,
                    "model": "analytic_matrix_stream",
                    "seed": seed,
                    "stream_seed": stream_seed,
                    "batch_count": analytic_steps,
                    "batch_size": "",
                    "parameter_updates": 0,
                }
            )
    return all_cells, seed_meta


def adamw_reference(grads: list[torch.Tensor], beta1: float, beta2: float, eps: float) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    m = torch.zeros_like(grads[0], dtype=torch.float64)
    v = torch.zeros_like(grads[0], dtype=torch.float64)
    mhats: list[torch.Tensor] = []
    vhats: list[torch.Tensor] = []
    updates: list[torch.Tensor] = []
    for idx, grad in enumerate(grads, start=1):
        g = grad.double()
        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * g.square()
        mhat = m / (1.0 - beta1**idx)
        vhat = v / (1.0 - beta2**idx)
        update = mhat / (torch.sqrt(vhat) + eps)
        mhats.append(mhat.clone())
        vhats.append(vhat.clone())
        updates.append(update.clone())
    return mhats, vhats, updates


def expand_blockwise(vhat: torch.Tensor, block_rows: int, block_cols: int) -> tuple[torch.Tensor, int]:
    out_dim, in_dim = vhat.shape
    expanded = torch.empty_like(vhat)
    blocks = 0
    for row_start in range(0, out_dim, block_rows):
        for col_start in range(0, in_dim, block_cols):
            block = vhat[row_start : row_start + block_rows, col_start : col_start + block_cols]
            expanded[row_start : row_start + block_rows, col_start : col_start + block_cols] = block.mean()
            blocks += 1
    return expanded, blocks


def svd_rank_for_budget(shape: tuple[int, int], budget_bytes: int) -> int:
    out_dim, in_dim = shape
    floats = budget_bytes // DTYPE_BYTES
    return max(1, min(out_dim, in_dim, floats // max(out_dim + in_dim + 1, 1)))


def candidate_updates(
    grads: list[torch.Tensor],
    mhats: list[torch.Tensor],
    vhats: list[torch.Tensor],
    ref_updates: list[torch.Tensor],
    method: str,
    rank: int,
    beta2: float,
    eps: float,
    seed: int,
    svd_refresh: int,
) -> list[torch.Tensor]:
    out_dim, in_dim = grads[0].shape
    if method == METHOD_REF:
        return [u.clone() for u in ref_updates]
    if method == METHOD_SCALAR:
        return [m / (torch.sqrt(v.mean()).clamp_min(0.0) + eps) for m, v in zip(mhats, vhats)]
    if method == METHOD_ROW:
        return [m / (torch.sqrt(v.mean(dim=1, keepdim=True)) + eps) for m, v in zip(mhats, vhats)]
    if method == METHOD_COL:
        return [m / (torch.sqrt(v.mean(dim=0, keepdim=True)) + eps) for m, v in zip(mhats, vhats)]
    if method == METHOD_BLOCK:
        block_rows = min(8, out_dim)
        block_cols = min(8, in_dim)
        return [m / (torch.sqrt(expand_blockwise(v, block_rows, block_cols)[0]) + eps) for m, v in zip(mhats, vhats)]
    if method == METHOD_APOLLO:
        proj = random_orthonormal(in_dim, rank, seed)
        aux = torch.zeros(out_dim, rank, dtype=torch.float64)
        updates = []
        for idx, (grad, mhat) in enumerate(zip(grads, mhats), start=1):
            projected = grad.double() @ proj
            aux = beta2 * aux + (1.0 - beta2) * projected.square()
            aux_hat = aux / (1.0 - beta2**idx)
            row_v = aux_hat.mean(dim=1, keepdim=True).clamp_min(0.0)
            updates.append(mhat / (torch.sqrt(row_v) + eps))
        return updates
    if method == METHOD_APOLLO_MINI:
        proj = random_orthonormal(in_dim, 1, seed)
        aux = torch.zeros((), dtype=torch.float64)
        updates = []
        for idx, (grad, mhat) in enumerate(zip(grads, mhats), start=1):
            projected = grad.double() @ proj
            aux = beta2 * aux + (1.0 - beta2) * projected.square().mean()
            aux_hat = aux / (1.0 - beta2**idx)
            updates.append(mhat / (torch.sqrt(aux_hat) + eps))
        return updates
    if method == METHOD_RANDOM_LR:
        row_basis = random_orthonormal(out_dim, rank, seed + 1009)
        col_basis = random_orthonormal(in_dim, rank, seed + 2003)
        updates = []
        for update in ref_updates:
            coeff = row_basis.T @ update.double() @ col_basis
            updates.append(row_basis @ coeff @ col_basis.T)
        return updates
    if method == METHOD_SVD:
        updates = []
        basis_u = basis_s = basis_vh = None
        for idx, update in enumerate(ref_updates):
            if basis_u is None or (idx % max(svd_refresh, 1)) == 0:
                u, s, vh = torch.linalg.svd(update.double(), full_matrices=False)
                basis_u, basis_s, basis_vh = u[:, :rank], s[:rank], vh[:rank, :]
            assert basis_u is not None and basis_s is not None and basis_vh is not None
            coeff = basis_u.T @ update.double() @ basis_vh.T
            updates.append(basis_u @ coeff @ basis_vh)
        return updates
    raise ValueError(f"unknown method {method}")


def memory_bytes(method: str, shape: tuple[int, int], rank: int) -> tuple[int, int]:
    out_dim, in_dim = shape
    n = out_dim * in_dim
    if method == METHOD_REF:
        return 2 * n * DTYPE_BYTES, 0
    if method == METHOD_SCALAR:
        return DTYPE_BYTES, 0
    if method == METHOD_ROW:
        return out_dim * DTYPE_BYTES, 0
    if method == METHOD_COL:
        return in_dim * DTYPE_BYTES, 0
    if method == METHOD_BLOCK:
        blocks = math.ceil(out_dim / min(8, out_dim)) * math.ceil(in_dim / min(8, in_dim))
        return blocks * DTYPE_BYTES, 0
    if method == METHOD_APOLLO:
        return out_dim * rank * DTYPE_BYTES + 8, (in_dim * rank + out_dim * rank) * DTYPE_BYTES
    if method == METHOD_APOLLO_MINI:
        return DTYPE_BYTES + 8, in_dim * DTYPE_BYTES
    if method in {METHOD_RANDOM_LR, METHOD_SVD}:
        return rank * (out_dim + in_dim + 1) * DTYPE_BYTES, n * DTYPE_BYTES
    raise ValueError(f"unknown method {method}")


def proxy_fields(method: str) -> tuple[bool, str, str]:
    if method == METHOD_APOLLO:
        return (
            True,
            "APOLLO",
            "medium_proxy_random_projection_channelwise_lr_scaling_not_official_code",
        )
    if method == METHOD_APOLLO_MINI:
        return (
            True,
            "APOLLO-MINI",
            "low_proxy_rank1_tensorwise_scaling_not_official_code",
        )
    return False, "", "control_or_reference"


def make_row(
    run_id: str,
    cell: Cell,
    method: str,
    rank: int,
    grads: list[torch.Tensor],
    ref_updates: list[torch.Tensor],
    updates: list[torch.Tensor],
    full_bytes: int,
    seed: int,
) -> dict[str, Any]:
    cosines = [tensor_cosine(r, c) for r, c in zip(ref_updates, updates)]
    norm_errors = [rel_norm_error(r, c) for r, c in zip(ref_updates, updates)]
    decrease_errors = [pred_decrease_error(g, r, c) for g, r, c in zip(grads, ref_updates, updates)]
    final_cos = cosines[-1]
    final_norm = norm_errors[-1]
    final_dec = decrease_errors[-1]
    persistent, transient = memory_bytes(method, cell.shape, rank)
    is_proxy, proxy_target, faithfulness = proxy_fields(method)
    out_dim, in_dim = cell.shape
    return {
        "run_id": run_id,
        "source": SOURCE,
        "task": cell.task,
        "model": cell.model,
        "layer": cell.layer,
        "cell_id": f"{cell.task}/{cell.model}/{cell.layer}",
        "gradient_source": cell.gradient_source,
        "shape": f"{out_dim}x{in_dim}",
        "out_dim": out_dim,
        "in_dim": in_dim,
        "steps": len(grads),
        "method_identity": method,
        "optimizer": method,
        "ref_optimizer": METHOD_REF,
        "rank": rank,
        "cell_seed": cell.seed,
        "random_seed": seed,
        "is_proxy": str(is_proxy),
        "proxy_target": proxy_target,
        "proxy_faithfulness": faithfulness,
        "update_cosine": final_cos,
        "mean_update_cosine": float(np.mean(cosines)),
        "min_update_cosine": float(np.min(cosines)),
        "relative_update_norm_error": final_norm,
        "mean_relative_update_norm_error": float(np.mean(norm_errors)),
        "predicted_decrease_error_vs_adamw": final_dec,
        "mean_predicted_decrease_error_vs_adamw": float(np.mean(decrease_errors)),
        "geometry_error_score": geometry_score(final_cos, final_norm, final_dec),
        "persistent_bytes": persistent,
        "state_bytes_persistent": persistent,
        "transient_bytes": transient,
        "state_bytes_transient_upper": transient,
        "full_adamw_persistent_bytes": full_bytes,
        "persistent_saving_vs_full_adamw": 1.0 - persistent / max(full_bytes, 1),
        "same_byte_budget_reference": METHOD_APOLLO,
        "same_byte_or_lower_than_apollo": "",
        "dominated_by_equal_or_lower_byte_control": "",
        "same_or_lower_byte_dominance": "",
        "apollo_equal_byte_beat_flag": "",
    }


def add_dominance(rows: list[dict[str, Any]]) -> None:
    grouped: dict[tuple[str, str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["task"], row["model"], row["layer"], int(row["cell_seed"]))].append(row)
    for group in grouped.values():
        apollo_bytes = next(int(r["persistent_bytes"]) for r in group if r["method_identity"] == METHOD_APOLLO)
        for row in group:
            row["same_byte_or_lower_than_apollo"] = str(int(row["persistent_bytes"]) <= apollo_bytes)
            if row["method_identity"] == METHOD_REF:
                row["same_or_lower_byte_dominance"] = "reference"
                continue
            dominators = []
            for other in group:
                if other is row or other["method_identity"] == METHOD_REF:
                    continue
                if int(other["persistent_bytes"]) > int(row["persistent_bytes"]):
                    continue
                other_score = float(other["geometry_error_score"])
                row_score = float(row["geometry_error_score"])
                no_worse = (
                    float(other["update_cosine"]) >= float(row["update_cosine"]) - 1e-12
                    and float(other["relative_update_norm_error"]) <= float(row["relative_update_norm_error"]) + 1e-12
                    and float(other["predicted_decrease_error_vs_adamw"]) <= float(row["predicted_decrease_error_vs_adamw"]) + 1e-12
                    and other_score <= row_score + 1e-12
                )
                strict = (
                    int(other["persistent_bytes"]) < int(row["persistent_bytes"])
                    or float(other["update_cosine"]) > float(row["update_cosine"]) + 1e-12
                    or float(other["relative_update_norm_error"]) < float(row["relative_update_norm_error"]) - 1e-12
                    or float(other["predicted_decrease_error_vs_adamw"]) < float(row["predicted_decrease_error_vs_adamw"]) - 1e-12
                )
                if no_worse and strict:
                    dominators.append(other)
            if dominators:
                best = min(dominators, key=lambda r: (float(r["geometry_error_score"]), int(r["persistent_bytes"])))
                row["dominated_by_equal_or_lower_byte_control"] = best["method_identity"]
                row["same_or_lower_byte_dominance"] = "dominated"
            else:
                row["same_or_lower_byte_dominance"] = "not_dominated"
        apollo = next(r for r in group if r["method_identity"] == METHOD_APOLLO)
        controls = [
            r
            for r in group
            if r["method_identity"] not in {METHOD_REF, METHOD_APOLLO}
            and int(r["persistent_bytes"]) <= int(apollo["persistent_bytes"])
        ]
        best_control = min(controls, key=lambda r: float(r["geometry_error_score"])) if controls else None
        beat = bool(best_control) and float(apollo["geometry_error_score"]) < float(best_control["geometry_error_score"])
        apollo["apollo_equal_byte_beat_flag"] = str(beat)
        apollo["best_equal_or_lower_byte_control"] = best_control["method_identity"] if best_control else ""
        apollo["best_equal_or_lower_byte_control_score"] = best_control["geometry_error_score"] if best_control else ""


def aggregate_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["task"], row["model"], row["layer"], row["method_identity"])].append(row)
    out: list[dict[str, Any]] = []
    for (task, model, layer, method), group in sorted(groups.items()):
        numeric = [
            "update_cosine",
            "relative_update_norm_error",
            "predicted_decrease_error_vs_adamw",
            "geometry_error_score",
            "persistent_bytes",
            "transient_bytes",
            "persistent_saving_vs_full_adamw",
        ]
        row: dict[str, Any] = {
            "source": SOURCE,
            "task": task,
            "model": model,
            "layer": layer,
            "cell_id": f"{task}/{model}/{layer}",
            "method_identity": method,
            "optimizer": method,
            "ref_optimizer": METHOD_REF,
            "seed_count": len(group),
            "rank": group[0]["rank"],
            "shape": group[0]["shape"],
            "is_proxy": group[0]["is_proxy"],
            "proxy_target": group[0]["proxy_target"],
            "proxy_faithfulness": group[0]["proxy_faithfulness"],
        }
        for key in numeric:
            vals = np.asarray([float(r[key]) for r in group], dtype=np.float64)
            row[f"{key}_mean"] = float(vals.mean())
            row[f"{key}_std"] = float(vals.std(ddof=0))
        row["state_bytes_persistent"] = row["persistent_bytes_mean"]
        row["state_bytes_transient_upper"] = row["transient_bytes_mean"]
        row["dominated_seed_count"] = sum(1 for r in group if r["same_or_lower_byte_dominance"] == "dominated")
        if method == METHOD_APOLLO:
            beat_count = sum(1 for r in group if str(r.get("apollo_equal_byte_beat_flag")) == "True")
            row["apollo_equal_byte_beat_seed_count"] = beat_count
            row["apollo_equal_byte_beat_rate"] = beat_count / len(group)
            controls = [str(r.get("best_equal_or_lower_byte_control", "")) for r in group if r.get("best_equal_or_lower_byte_control")]
            row["best_equal_or_lower_byte_controls"] = ";".join(sorted(set(controls)))
        out.append(row)
    return out


def gate_rows(aggregate: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    by_cell: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in aggregate:
        by_cell[row["cell_id"]].append(row)
    rows: list[dict[str, Any]] = []
    pass_cells = 0
    stable_cells = 0
    for cell_id, group in sorted(by_cell.items()):
        apollo = next(r for r in group if r["method_identity"] == METHOD_APOLLO)
        controls = [
            r
            for r in group
            if r["method_identity"] not in {METHOD_REF, METHOD_APOLLO}
            and float(r["persistent_bytes_mean"]) <= float(apollo["persistent_bytes_mean"])
        ]
        best_control = min(controls, key=lambda r: float(r["geometry_error_score_mean"]))
        stable = (
            float(apollo["update_cosine_std"]) <= 0.05
            and float(apollo["relative_update_norm_error_std"]) <= 0.10
            and float(apollo["predicted_decrease_error_vs_adamw_std"]) <= 0.15
        )
        metric_ok = (
            float(apollo["update_cosine_mean"]) >= 0.98
            and float(apollo["relative_update_norm_error_mean"]) <= 0.15
            and float(apollo["predicted_decrease_error_vs_adamw_mean"]) <= 0.20
        )
        beat = float(apollo["geometry_error_score_mean"]) < float(best_control["geometry_error_score_mean"])
        matched = abs(float(apollo["geometry_error_score_mean"]) - float(best_control["geometry_error_score_mean"])) <= 0.02 * max(
            abs(float(best_control["geometry_error_score_mean"])), 1e-12
        )
        cell_pass = stable and metric_ok and beat and not matched
        pass_cells += int(cell_pass)
        stable_cells += int(stable)
        rows.append(
            {
                "cell_id": cell_id,
                "method_identity": METHOD_APOLLO,
                "shape": apollo["shape"],
                "seed_count": apollo["seed_count"],
                "apollo_update_cosine_mean": apollo["update_cosine_mean"],
                "apollo_update_cosine_std": apollo["update_cosine_std"],
                "apollo_relative_update_norm_error_mean": apollo["relative_update_norm_error_mean"],
                "apollo_predicted_decrease_error_mean": apollo["predicted_decrease_error_vs_adamw_mean"],
                "apollo_geometry_error_score_mean": apollo["geometry_error_score_mean"],
                "apollo_persistent_bytes": apollo["persistent_bytes_mean"],
                "best_equal_or_lower_byte_control": best_control["method_identity"],
                "best_control_geometry_error_score_mean": best_control["geometry_error_score_mean"],
                "best_control_update_cosine_mean": best_control["update_cosine_mean"],
                "stable_geometry": str(stable).lower(),
                "metric_threshold_pass": str(metric_ok).lower(),
                "apollo_beats_equal_byte_controls": str(beat and not matched).lower(),
                "matched_by_equal_byte_control": str(matched or not beat).lower(),
                "cell_gate_pass": str(cell_pass).lower(),
                "proxy_faithfulness": apollo["proxy_faithfulness"],
                "stop_reason_if_fail": ""
                if cell_pass
                else "unstable_or_metric_threshold_failed_or_matched_by_equal_byte_control",
            }
        )
    required = math.ceil((2.0 / 3.0) * len(by_cell))
    overall = pass_cells >= required
    if overall:
        recommendation = "continue_to_reviewed_training_probe"
        reason = ""
    else:
        recommendation = "stop_do_not_promote_to_training"
        reason = "APOLLO-like proxy did not beat equal/lower-byte controls in at least 2/3 cells with stable geometry"
    summary = {
        "gate_subject": METHOD_APOLLO,
        "cell_count": len(by_cell),
        "stable_cell_count": stable_cells,
        "required_pass_cells": required,
        "pass_cells": pass_cells,
        "overall_gate_pass": overall,
        "recommendation": recommendation,
        "primary_stop_reason": reason,
    }
    rows.append(
        {
            "cell_id": "__overall__",
            "method_identity": METHOD_APOLLO,
            "shape": "",
            "seed_count": "",
            "apollo_update_cosine_mean": "",
            "apollo_update_cosine_std": "",
            "apollo_relative_update_norm_error_mean": "",
            "apollo_predicted_decrease_error_mean": "",
            "apollo_geometry_error_score_mean": "",
            "apollo_persistent_bytes": "",
            "best_equal_or_lower_byte_control": "",
            "best_control_geometry_error_score_mean": "",
            "best_control_update_cosine_mean": "",
            "stable_geometry": "",
            "metric_threshold_pass": "",
            "apollo_beats_equal_byte_controls": "",
            "matched_by_equal_byte_control": "",
            "cell_gate_pass": str(overall).lower(),
            "proxy_faithfulness": "proxy_not_official_implementation",
            "stop_reason_if_fail": reason,
        }
    )
    return rows, summary


def normalized_rows(aggregate: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in aggregate:
        score = float(row["geometry_error_score_mean"])
        cosine = float(row["update_cosine_mean"])
        ref_score = 0.0 if row["method_identity"] != METHOD_REF else score
        out.append(
            {
                "source": SOURCE,
                "task": row["cell_id"],
                "optimizer": row["method_identity"],
                "method_identity": row["method_identity"],
                "is_proxy": row["is_proxy"],
                "proxy_target": row["proxy_target"],
                "lr": "",
                "final_loss": score,
                "final_acc": cosine,
                "early_loss_auc": score,
                "ref_optimizer": METHOD_REF,
                "ref_final_loss": ref_score,
                "ref_final_acc": 1.0,
                "ref_early_loss_auc": ref_score,
                "loss_gap_vs_ref": score - ref_score,
                "acc_gap_vs_ref_pp": cosine - 1.0,
                "early_auc_gap_vs_ref_frac": score - ref_score,
                "state_bytes_persistent": row["persistent_bytes_mean"],
                "state_bytes_transient_upper": row["transient_bytes_mean"],
                "state_saving_vs_ref": row["persistent_saving_vs_full_adamw_mean"],
                "loss_ok": str(score <= 0.20),
                "acc_ok": str(cosine >= 0.98),
                "early_ok": str(score <= 0.20),
                "state_ok": str(float(row["persistent_saving_vs_full_adamw_mean"]) >= 0.50),
                "not_dominated": str(int(row["dominated_seed_count"]) == 0),
                "gate_pass": str(score <= 0.20 and cosine >= 0.98 and int(row["dominated_seed_count"]) == 0),
                "dominated_by": "",
                "metric_note": "No-training geometry proxy: final_loss/early_loss_auc encode geometry_error_score; final_acc encodes update cosine.",
            }
        )
    return out


def seed_sidecar_rows(rows: list[dict[str, Any]], seed_meta: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for meta in seed_meta:
        out.append(meta)
    for row in rows:
        if row["method_identity"] == METHOD_REF:
            continue
        out.append(
            {
                "source": SOURCE,
                "task": row["cell_id"],
                "optimizer": row["method_identity"],
                "ref_optimizer": METHOD_REF,
                "seed": row["random_seed"],
                "final_loss_delta": row["geometry_error_score"],
                "final_acc_delta_pp": float(row["update_cosine"]) - 1.0,
                "early_auc_delta_frac": row["geometry_error_score"],
                "update_cosine": row["update_cosine"],
                "relative_update_norm_error": row["relative_update_norm_error"],
                "predicted_decrease_error_vs_adamw": row["predicted_decrease_error_vs_adamw"],
                "state_bytes_persistent": row["persistent_bytes"],
                "parameter_updates": 0,
            }
        )
    return out


def run_methodology_gate(normalized_csv: Path, seed_csv: Path, out_dir: Path) -> dict[str, Any]:
    if not METHODOLOGY_CLI.exists():
        return {"compatible": False, "returncode": None, "command": "", "out_dir": str(out_dir), "note": "methodology CLI not found"}
    cmd = [
        "uv",
        "run",
        "python",
        str(METHODOLOGY_CLI),
        "--normalized-csv",
        str(normalized_csv),
        "--seed-sidecar",
        str(seed_csv),
        "--source",
        SOURCE,
        "--out-dir",
        str(out_dir),
    ]
    result = subprocess.run(cmd, cwd=str(ROOT), text=True, capture_output=True, check=False)
    return {
        "command": " ".join(cmd),
        "returncode": result.returncode,
        "compatible": result.returncode == 0,
        "stdout_tail": result.stdout[-2000:],
        "stderr_tail": result.stderr[-2000:],
        "out_dir": str(out_dir),
        "note": "Methodology rows encode no-training geometry metrics, not trained optimizer loss/accuracy.",
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    run_id = out_dir.name
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    cells, seed_meta = collect_all_cells(seeds, args.batch_count, args.batch_size, args.analytic_steps)
    diagnostic: list[dict[str, Any]] = []
    for cell, grads in cells:
        mhats, vhats, ref_updates = adamw_reference(grads, args.beta1, args.beta2, args.eps)
        full_bytes = memory_bytes(METHOD_REF, cell.shape, 0)[0]
        apollo_rank = min(args.apollo_rank, cell.shape[1])
        apollo_bytes = memory_bytes(METHOD_APOLLO, cell.shape, apollo_rank)[0]
        svd_rank = svd_rank_for_budget(cell.shape, apollo_bytes)
        methods = [
            (METHOD_REF, 0, cell.seed),
            (METHOD_SCALAR, 0, cell.seed),
            (METHOD_ROW, 0, cell.seed),
            (METHOD_COL, 0, cell.seed),
            (METHOD_BLOCK, 0, cell.seed),
            (METHOD_RANDOM_LR, svd_rank, args.random_projection_seed + cell.seed),
            (METHOD_SVD, svd_rank, args.svd_seed + cell.seed),
            (METHOD_APOLLO, apollo_rank, args.apollo_seed + cell.seed),
            (METHOD_APOLLO_MINI, 1, args.apollo_seed + 5000 + cell.seed),
        ]
        for method, rank, seed in methods:
            updates = candidate_updates(grads, mhats, vhats, ref_updates, method, rank, args.beta2, args.eps, seed, args.svd_refresh)
            diagnostic.append(make_row(run_id, cell, method, rank, grads, ref_updates, updates, full_bytes, seed))
    add_dominance(diagnostic)
    diagnostic = sorted(diagnostic, key=lambda r: (r["task"], r["model"], r["layer"], int(r["cell_seed"]), r["method_identity"]))
    aggregate = aggregate_rows(diagnostic)
    gates, gate_summary = gate_rows(aggregate)
    normalized = normalized_rows(aggregate)
    seed_sidecar = seed_sidecar_rows(diagnostic, seed_meta)

    write_csv(out_dir / "diagnostic_rows.csv", diagnostic)
    write_csv(out_dir / "aggregate.csv", aggregate)
    write_csv(out_dir / "gate.csv", gates)
    write_csv(out_dir / "normalized_methodology.csv", normalized)
    write_csv(out_dir / "seed_sidecar.csv", seed_sidecar)
    methodology = run_methodology_gate(out_dir / "normalized_methodology.csv", out_dir / "seed_sidecar.csv", out_dir / "methodology_gate")
    max_rss_bytes = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024

    summary = {
        "run_id": run_id,
        "created_at": now_utc(),
        "prefix": PREFIX,
        "stage": "fast_lane_stage_2_cpu_no_training_proxy",
        "manager": "Planck",
        "source": {
            "name": "APOLLO: SGD-like Memory, AdamW-level Performance",
            "url": SOURCE_URL,
            "version_date": SOURCE_VERSION,
            "source_boundary": SOURCE_BOUNDARY,
        },
        "commands": {
            "py_compile": f"uv run python -m py_compile {Path(__file__)}",
            "diagnostic": "uv run python "
            + str(Path(__file__))
            + " --out-dir "
            + str(out_dir)
            + f" --seeds {args.seeds} --batch-count {args.batch_count} --batch-size {args.batch_size} --analytic-steps {args.analytic_steps}",
            "methodology_gate": methodology["command"],
        },
        "settings": {
            "seeds": seeds,
            "beta1": args.beta1,
            "beta2": args.beta2,
            "eps": args.eps,
            "apollo_rank": args.apollo_rank,
            "svd_refresh": args.svd_refresh,
            "batch_count": args.batch_count,
            "batch_size": args.batch_size,
            "analytic_steps": args.analytic_steps,
            "no_optimizer_training": True,
            "parameter_updates": 0,
        },
        "artifacts": {
            "script": str(Path(__file__)),
            "summary_json": str(out_dir / "summary.json"),
            "diagnostic_rows_csv": str(out_dir / "diagnostic_rows.csv"),
            "aggregate_csv": str(out_dir / "aggregate.csv"),
            "gate_csv": str(out_dir / "gate.csv"),
            "normalized_methodology_csv": str(out_dir / "normalized_methodology.csv"),
            "seed_sidecar_csv": str(out_dir / "seed_sidecar.csv"),
            "methodology_gate_dir": str(out_dir / "methodology_gate"),
        },
        "row_counts": {
            "diagnostic_rows": len(diagnostic),
            "aggregate_rows": len(aggregate),
            "gate_rows": len(gates),
            "normalized_rows": len(normalized),
            "seed_sidecar_rows": len(seed_sidecar),
        },
        "gate": gate_summary,
        "methodology_gate": methodology,
        "max_rss_bytes": max_rss_bytes,
        "max_rss_mb": max_rss_bytes / (1024 * 1024),
        "limitations": [
            "APOLLO and APOLLO-MINI rows are source-boundary proxies, not official-code matches.",
            "All non-reference denominator controls reuse the full AdamW first-moment numerator to isolate LR-scaling geometry.",
            "No optimizer training, parameter updates, validation accuracy, GPU behavior, or convergence was tested.",
            "Periodic-SVD control is an oracle no-training geometry control with transient full-matrix access.",
        ],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        default=str(WORKSPACE / "artifacts/C90_apollo_structured_lr_20260501T_stage2_cpu_proxy"),
    )
    parser.add_argument("--seeds", default="9001,9002,9003")
    parser.add_argument("--batch-count", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--analytic-steps", type=int, default=24)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--apollo-rank", type=int, default=8)
    parser.add_argument("--apollo-seed", type=int, default=41000)
    parser.add_argument("--random-projection-seed", type=int, default=51000)
    parser.add_argument("--svd-seed", type=int, default=61000)
    parser.add_argument("--svd-refresh", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    summary = run(parse_args())
    print(json.dumps({"run_id": summary["run_id"], "gate": summary["gate"], "artifacts": summary["artifacts"]}, indent=2))


if __name__ == "__main__":
    main()
