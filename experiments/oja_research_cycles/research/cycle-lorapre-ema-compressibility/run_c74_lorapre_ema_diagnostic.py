#!/usr/bin/env python3
"""C74 no-update EMA low-rank compressibility diagnostic.

This script collects deterministic gradient streams from tiny CPU MLP cells,
replays AdamW first-moment EMA for matrix parameters, and compares low-rank
reconstructions without applying optimizer or parameter updates.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import resource
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_from_disk
from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler


PREFIX = "C74_lorapre_ema_compressibility"
SOURCE = "C74"
METHOD_FULL = "full_ema_reference"
METHOD_CANDIDATE = "lorapre_low_rank_proxy"
METHOD_RANDOM = "random_fixed_basis_control"
METHOD_PERIODIC = "periodic_svd_control"
METHOD_FACTORED = "scalar_factored_memory_proxy"
PROXY_TARGET = "LoRA-Pre"
DTYPE_BYTES = 4


@dataclass(frozen=True)
class CellSpec:
    task: str
    model: str
    input_dim: int
    num_classes: int
    data_kind: str
    data_path: str


class TinyMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


@dataclass
class LayerTrace:
    layer: str
    shape: tuple[int, int]
    gradients: list[torch.Tensor]
    ema: list[torch.Tensor]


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


def relative_l2_error(reference: torch.Tensor, recon: torch.Tensor) -> float:
    ref_norm = torch.linalg.vector_norm(reference.reshape(-1).double())
    if ref_norm.item() == 0.0:
        return 0.0 if torch.linalg.vector_norm(recon.reshape(-1).double()).item() == 0.0 else math.inf
    return float(torch.linalg.vector_norm((reference - recon).reshape(-1).double()) / ref_norm)


def finite_count(tensors: list[torch.Tensor]) -> tuple[int, int]:
    nonfinite = 0
    total = 0
    for tensor in tensors:
        total += tensor.numel()
        nonfinite += int((~torch.isfinite(tensor)).sum().item())
    return nonfinite, total


def orthonormal_random(rows: int, rank: int, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    raw = torch.randn(rows, rank, generator=gen, dtype=torch.float32)
    q, _ = torch.linalg.qr(raw, mode="reduced")
    return q[:, :rank].contiguous()


def factored_mean_reconstruction(matrix: torch.Tensor) -> torch.Tensor:
    row = matrix.mean(dim=1, keepdim=True)
    col = matrix.mean(dim=0, keepdim=True)
    overall = matrix.mean()
    return row + col - overall


def load_digits_cell(batch_count: int, batch_size: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    data = load_digits()
    x = data.data.astype(np.float32)
    x = StandardScaler().fit_transform(x).astype(np.float32)
    y = data.target.astype(np.int64)
    rng = np.random.default_rng(seed)
    needed = batch_count * batch_size
    order = rng.choice(len(x), size=needed, replace=needed > len(x))
    return torch.from_numpy(x[order]), torch.from_numpy(y[order])


def load_image_cell(path: str, batch_count: int, batch_size: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    ds = load_from_disk(path)["train"]
    needed = batch_count * batch_size
    rng = np.random.default_rng(seed)
    order = rng.choice(len(ds), size=needed, replace=False if needed <= len(ds) else True)
    images: list[np.ndarray] = []
    labels: list[int] = []
    for idx in order.tolist():
        item = ds[int(idx)]
        image = item.get("image")
        if hasattr(image, "convert"):
            arr = np.asarray(image.convert("L"), dtype=np.float32)
        else:
            arr = np.asarray(image, dtype=np.float32)
            if arr.ndim == 3:
                arr = arr[..., 0]
        images.append((arr.reshape(-1) / 255.0).astype(np.float32))
        labels.append(int(item["label"]))
    return torch.from_numpy(np.stack(images, axis=0)), torch.tensor(labels, dtype=torch.long)


def make_batches(x: torch.Tensor, y: torch.Tensor, batch_count: int, batch_size: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    batches = []
    for i in range(batch_count):
        lo = i * batch_size
        hi = lo + batch_size
        batches.append((x[lo:hi].contiguous(), y[lo:hi].contiguous()))
    return batches


def collect_gradient_stream(
    cell: CellSpec,
    hidden_dim: int,
    batch_count: int,
    batch_size: int,
    init_seed: int,
    batch_order_seed: int,
    beta1: float,
) -> tuple[list[LayerTrace], dict[str, Any]]:
    torch.manual_seed(init_seed)
    model = TinyMLP(cell.input_dim, hidden_dim, cell.num_classes).cpu()
    model.train()
    if cell.data_kind == "digits":
        x, y = load_digits_cell(batch_count, batch_size, batch_order_seed)
    elif cell.data_kind == "image":
        x, y = load_image_cell(cell.data_path, batch_count, batch_size, batch_order_seed)
    else:
        raise ValueError(f"unknown data_kind={cell.data_kind}")
    batches = make_batches(x, y, batch_count, batch_size)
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
                raise RuntimeError(f"missing grad for {name}")
            grads[name].append(param.grad.detach().cpu().float().clone())
    traces: list[LayerTrace] = []
    for name, layer_grads in grads.items():
        ema: list[torch.Tensor] = []
        current = torch.zeros_like(layer_grads[0])
        for grad in layer_grads:
            current = beta1 * current + (1.0 - beta1) * grad
            ema.append(current.clone())
        traces.append(LayerTrace(layer=name, shape=tuple(layer_grads[0].shape), gradients=layer_grads, ema=ema))
    meta = {
        "initial_loss": losses[0],
        "final_no_update_loss": losses[-1],
        "mean_no_update_loss": float(np.mean(losses)),
        "matrix_layers": [t.layer for t in traces],
        "no_optimizer_steps": True,
        "parameter_updates": 0,
    }
    return traces, meta


def reconstruct_random_fixed(grads: list[torch.Tensor], beta1: float, rank: int, seed: int) -> list[torch.Tensor]:
    rows, cols = grads[0].shape
    basis = orthonormal_random(rows, rank, seed)
    coeff = torch.zeros(rank, cols, dtype=torch.float32)
    out: list[torch.Tensor] = []
    for grad in grads:
        coeff = beta1 * coeff + (1.0 - beta1) * (basis.T @ grad)
        out.append(basis @ coeff)
    return out


def reconstruct_oja_proxy(grads: list[torch.Tensor], beta1: float, rank: int, seed: int, oja_lr: float) -> list[torch.Tensor]:
    rows, cols = grads[0].shape
    basis = orthonormal_random(rows, rank, seed)
    coeff = torch.zeros(rank, cols, dtype=torch.float32)
    out: list[torch.Tensor] = []
    eps = 1e-12
    for grad in grads:
        old_basis = basis
        cov_step = grad @ (grad.T @ basis)
        scale = float(torch.linalg.vector_norm(grad).square().item()) + eps
        proposal = basis + (oja_lr / scale) * cov_step
        basis, _ = torch.linalg.qr(proposal, mode="reduced")
        basis = basis[:, :rank].contiguous()
        transported = basis.T @ old_basis @ coeff
        coeff = beta1 * transported + (1.0 - beta1) * (basis.T @ grad)
        out.append(basis @ coeff)
    return out


def reconstruct_periodic_svd(
    grads: list[torch.Tensor],
    ema: list[torch.Tensor],
    beta1: float,
    rank: int,
    refresh_interval: int,
) -> list[torch.Tensor]:
    rows, cols = grads[0].shape
    basis = torch.zeros(rows, rank, dtype=torch.float32)
    coeff = torch.zeros(rank, cols, dtype=torch.float32)
    out: list[torch.Tensor] = []
    for step, grad in enumerate(grads, start=1):
        if step == 1 or (step % refresh_interval) == 0:
            u, _, _ = torch.linalg.svd(ema[step - 1], full_matrices=False)
            basis = u[:, :rank].contiguous()
            coeff = basis.T @ ema[step - 1]
        else:
            coeff = beta1 * coeff + (1.0 - beta1) * (basis.T @ grad)
        out.append(basis @ coeff)
    return out


def rank_sweep(shape: tuple[int, int]) -> list[int]:
    max_rank = max(1, min(shape) // 4)
    candidates = {1, 2, 4, 8, max_rank}
    return sorted(r for r in candidates if 1 <= r <= max_rank)


def persistent_bytes(method: str, shape: tuple[int, int], rank: int) -> int:
    rows, cols = shape
    if method == METHOD_FULL:
        return rows * cols * DTYPE_BYTES
    if method == METHOD_FACTORED:
        return (rows + cols + 1) * DTYPE_BYTES
    if method == METHOD_PERIODIC:
        return (rows * rank + rank * cols) * DTYPE_BYTES
    if method in {METHOD_CANDIDATE, METHOD_RANDOM}:
        return (rows * rank + rank * cols) * DTYPE_BYTES
    raise ValueError(method)


def transient_bytes(method: str, shape: tuple[int, int], rank: int) -> int:
    rows, cols = shape
    matrix_bytes = rows * cols * DTYPE_BYTES
    if method == METHOD_PERIODIC:
        return matrix_bytes + (rows * rank + rank * cols) * DTYPE_BYTES
    if method == METHOD_CANDIDATE:
        return matrix_bytes + rows * rank * DTYPE_BYTES
    if method in {METHOD_FULL, METHOD_RANDOM, METHOD_FACTORED}:
        return matrix_bytes
    return matrix_bytes


def summarize_sequence(reference: list[torch.Tensor], recon: list[torch.Tensor]) -> dict[str, float]:
    cosines = [tensor_cosine(a, b) for a, b in zip(reference, recon)]
    errors = [relative_l2_error(a, b) for a, b in zip(reference, recon)]
    return {
        "reconstruction_cosine": cosines[-1],
        "mean_reconstruction_cosine": float(np.mean(cosines)),
        "min_reconstruction_cosine": float(np.min(cosines)),
        "update_norm_error": errors[-1],
        "mean_update_norm_error": float(np.mean(errors)),
        "max_update_norm_error": float(np.max(errors)),
    }


def layer_rows_for_method(
    cell: CellSpec,
    trace: LayerTrace,
    method: str,
    rank: int,
    init_seed: int,
    batch_order_seed: int,
    recon: list[torch.Tensor],
    full_reference_id: str,
    run_id: str,
    beta1: float,
    proxy_faithfulness: str,
    refresh_interval: int,
) -> dict[str, Any]:
    metrics = summarize_sequence(trace.ema, recon)
    nonfinite, total = finite_count(recon)
    gate_rank_limit = max(1, min(trace.shape) // 8)
    return {
        "run_id": run_id,
        "source": SOURCE,
        "task": cell.task,
        "model": cell.model,
        "layer": trace.layer,
        "row_type": "layer",
        "method_identity": method,
        "optimizer": method,
        "is_proxy": "true" if method == METHOD_CANDIDATE else "false",
        "proxy_target": PROXY_TARGET if method == METHOD_CANDIDATE else "",
        "rank": rank,
        "rank_label": "full" if method == METHOD_FULL else str(rank),
        "matrix_shape": f"{trace.shape[0]}x{trace.shape[1]}",
        "full_ema_reference_id": full_reference_id,
        "beta1": beta1,
        "init_seed": init_seed,
        "batch_order_seed": batch_order_seed,
        "batch_count": "",
        "batch_size": "",
        "reconstruction_cosine": metrics["reconstruction_cosine"],
        "mean_reconstruction_cosine": metrics["mean_reconstruction_cosine"],
        "min_reconstruction_cosine": metrics["min_reconstruction_cosine"],
        "update_norm_error": metrics["update_norm_error"],
        "mean_update_norm_error": metrics["mean_update_norm_error"],
        "max_update_norm_error": metrics["max_update_norm_error"],
        "persistent_bytes": persistent_bytes(method, trace.shape, max(1, rank)),
        "state_bytes_persistent": persistent_bytes(method, trace.shape, max(1, rank)),
        "transient_bytes": transient_bytes(method, trace.shape, max(1, rank)),
        "state_bytes_transient_upper": transient_bytes(method, trace.shape, max(1, rank)),
        "low_rank_gate_rank": str(method != METHOD_FULL and rank <= gate_rank_limit).lower(),
        "gate_rank_limit_min_dim_over_8": gate_rank_limit,
        "min_dim_over_4_rank_limit": max(1, min(trace.shape) // 4),
        "proxy_faithfulness": proxy_faithfulness if method == METHOD_CANDIDATE else "",
        "svd_refresh_interval": refresh_interval if method == METHOD_PERIODIC else "",
        "nonfinite_count": nonfinite,
        "tensor_value_count": total,
        "same_or_lower_byte_dominance": "",
        "dominates_random_same_rank": "",
        "dominates_periodic_svd_same_rank": "",
        "no_optimizer_training": "true",
        "parameter_updates": 0,
    }


def cell_aggregate_row(
    cell: CellSpec,
    rank: int,
    method: str,
    layer_rows: list[dict[str, Any]],
    reference_by_layer: dict[str, list[torch.Tensor]],
    recon_by_layer: dict[str, list[torch.Tensor]],
    init_seed: int,
    batch_order_seed: int,
    run_id: str,
    beta1: float,
    proxy_faithfulness: str,
    refresh_interval: int,
) -> dict[str, Any]:
    steps = len(next(iter(reference_by_layer.values())))
    ref_seq: list[torch.Tensor] = []
    recon_seq: list[torch.Tensor] = []
    for step in range(steps):
        ref_seq.append(torch.cat([reference_by_layer[name][step].reshape(-1) for name in sorted(reference_by_layer)]))
        recon_seq.append(torch.cat([recon_by_layer[name][step].reshape(-1) for name in sorted(recon_by_layer)]))
    metrics = summarize_sequence(ref_seq, recon_seq)
    total_persistent = sum(int(r["persistent_bytes"]) for r in layer_rows)
    total_transient = sum(int(r["transient_bytes"]) for r in layer_rows)
    nonfinite = sum(int(r["nonfinite_count"]) for r in layer_rows)
    total_values = sum(int(r["tensor_value_count"]) for r in layer_rows)
    min_gate_limit = min(int(r["gate_rank_limit_min_dim_over_8"]) for r in layer_rows)
    min_quarter_limit = min(int(r["min_dim_over_4_rank_limit"]) for r in layer_rows)
    return {
        "run_id": run_id,
        "source": SOURCE,
        "task": cell.task,
        "model": cell.model,
        "layer": "__cell_aggregate__",
        "row_type": "cell",
        "method_identity": method,
        "optimizer": method,
        "is_proxy": "true" if method == METHOD_CANDIDATE else "false",
        "proxy_target": PROXY_TARGET if method == METHOD_CANDIDATE else "",
        "rank": rank,
        "rank_label": "full" if method == METHOD_FULL else str(rank),
        "matrix_shape": "concatenated_matrix_layers",
        "full_ema_reference_id": f"{cell.task}/{cell.model}/all_matrix_layers/{METHOD_FULL}",
        "beta1": beta1,
        "init_seed": init_seed,
        "batch_order_seed": batch_order_seed,
        "batch_count": "",
        "batch_size": "",
        "reconstruction_cosine": metrics["reconstruction_cosine"],
        "mean_reconstruction_cosine": metrics["mean_reconstruction_cosine"],
        "min_reconstruction_cosine": metrics["min_reconstruction_cosine"],
        "update_norm_error": metrics["update_norm_error"],
        "mean_update_norm_error": metrics["mean_update_norm_error"],
        "max_update_norm_error": metrics["max_update_norm_error"],
        "persistent_bytes": total_persistent,
        "state_bytes_persistent": total_persistent,
        "transient_bytes": total_transient,
        "state_bytes_transient_upper": total_transient,
        "low_rank_gate_rank": str(method != METHOD_FULL and rank <= min_gate_limit).lower(),
        "gate_rank_limit_min_dim_over_8": min_gate_limit,
        "min_dim_over_4_rank_limit": min_quarter_limit,
        "proxy_faithfulness": proxy_faithfulness if method == METHOD_CANDIDATE else "",
        "svd_refresh_interval": refresh_interval if method == METHOD_PERIODIC else "",
        "nonfinite_count": nonfinite,
        "tensor_value_count": total_values,
        "same_or_lower_byte_dominance": "",
        "dominates_random_same_rank": "",
        "dominates_periodic_svd_same_rank": "",
        "no_optimizer_training": "true",
        "parameter_updates": 0,
    }


def dominates(candidate: dict[str, Any], control: dict[str, Any], tol: float = 1e-12) -> bool:
    return (
        float(candidate["persistent_bytes"]) <= float(control["persistent_bytes"]) + tol
        and float(candidate["reconstruction_cosine"]) >= float(control["reconstruction_cosine"]) - tol
        and float(candidate["update_norm_error"]) <= float(control["update_norm_error"]) + tol
    )


def add_control_comparisons(rows: list[dict[str, Any]]) -> None:
    index: dict[tuple[str, str, str, str, int], dict[str, Any]] = {}
    for row in rows:
        key = (
            str(row["task"]),
            str(row["model"]),
            str(row["layer"]),
            str(row["method_identity"]),
            int(row["rank"]),
        )
        index[key] = row
    for row in rows:
        if row["method_identity"] != METHOD_CANDIDATE:
            continue
        base = (str(row["task"]), str(row["model"]), str(row["layer"]))
        rank = int(row["rank"])
        random_row = index.get((*base, METHOD_RANDOM, rank))
        periodic_row = index.get((*base, METHOD_PERIODIC, rank))
        beats_random = dominates(row, random_row) if random_row else False
        beats_periodic = dominates(row, periodic_row) if periodic_row else False
        row["dominates_random_same_rank"] = str(beats_random).lower()
        row["dominates_periodic_svd_same_rank"] = str(beats_periodic).lower()
        row["same_or_lower_byte_dominance"] = str(beats_random and beats_periodic).lower()


def make_normalized_rows(aggregate_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in aggregate_rows:
        if row["row_type"] != "cell":
            continue
        ref = "full_ema_reference"
        rows.append(
            {
                "source": SOURCE,
                "task": row["task"],
                "model": row["model"],
                "optimizer": row["method_identity"],
                "method_identity": row["method_identity"],
                "is_proxy": row["is_proxy"],
                "proxy_target": row["proxy_target"],
                "rank": row["rank"],
                "matrix_shape": row["matrix_shape"],
                "lr": "",
                "config_id": f"{row['method_identity']}_rank{row['rank']}",
                "final_loss": "",
                "final_acc": "",
                "early_loss_auc": "",
                "ref_optimizer": ref,
                "ref_final_loss": "",
                "ref_final_acc": "",
                "ref_early_loss_auc": "",
                "state_bytes_persistent": row["state_bytes_persistent"],
                "state_bytes_transient_upper": row["state_bytes_transient_upper"],
                "state_saving_vs_ref": "",
                "loss_gap_vs_ref": "",
                "acc_gap_vs_ref_pp": "",
                "early_auc_gap_vs_ref_frac": "",
                "reconstruction_cosine": row["reconstruction_cosine"],
                "update_norm_error": row["update_norm_error"],
                "low_rank_gate_rank": row["low_rank_gate_rank"],
                "same_or_lower_byte_dominance": row["same_or_lower_byte_dominance"],
                "proxy_faithfulness": row["proxy_faithfulness"],
                "gate_pass": "false",
                "not_dominated": row["same_or_lower_byte_dominance"] if row["method_identity"] == METHOD_CANDIDATE else "",
                "no_optimizer_training": "true",
                "parameter_updates": 0,
            }
        )
    return rows


def build_gate_rows(aggregate_rows: list[dict[str, Any]], cell_count: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    candidate_rows = [
        r
        for r in aggregate_rows
        if r["row_type"] == "cell"
        and r["method_identity"] == METHOD_CANDIDATE
        and str(r["low_rank_gate_rank"]).lower() == "true"
    ]
    gate_rows: list[dict[str, Any]] = []
    pass_cells = 0
    for task_model in sorted({(r["task"], r["model"]) for r in candidate_rows}):
        cell_rows = [r for r in candidate_rows if (r["task"], r["model"]) == task_model]
        best = max(cell_rows, key=lambda r: (float(r["reconstruction_cosine"]), -float(r["update_norm_error"])))
        metric_pass = float(best["reconstruction_cosine"]) >= 0.90 and float(best["update_norm_error"]) <= 0.10
        beats_random = str(best["dominates_random_same_rank"]).lower() == "true"
        beats_periodic = str(best["dominates_periodic_svd_same_rank"]).lower() == "true"
        cell_pass = metric_pass and beats_random and beats_periodic
        pass_cells += int(cell_pass)
        gate_rows.append(
            {
                "task": best["task"],
                "model": best["model"],
                "rank": best["rank"],
                "low_rank_gate_rank": best["low_rank_gate_rank"],
                "candidate_reconstruction_cosine": best["reconstruction_cosine"],
                "candidate_update_norm_error": best["update_norm_error"],
                "metric_threshold_pass": str(metric_pass).lower(),
                "beats_random_fixed_basis_control": str(beats_random).lower(),
                "beats_periodic_svd_control": str(beats_periodic).lower(),
                "cell_gate_pass": str(cell_pass).lower(),
                "proxy_faithfulness": best["proxy_faithfulness"],
                "stop_reason_if_fail": "" if cell_pass else "candidate_failed_metric_or_control_dominance",
            }
        )
    required = math.ceil((2.0 / 3.0) * cell_count)
    overall_pass = pass_cells >= required and cell_count >= 3
    summary = {
        "cell_count": cell_count,
        "required_pass_cells": required,
        "pass_cells": pass_cells,
        "overall_gate_pass": overall_pass,
        "recommendation": "continue_to_larger_reviewed_probe" if overall_pass else "stop_do_not_promote_lorapre_optimizer_claim",
        "primary_stop_reason": "" if overall_pass else "low-rank proxy did not pass 2/3 cells against metric and periodic-SVD/random controls",
    }
    gate_rows.append(
        {
            "task": "__overall__",
            "model": "__overall__",
            "rank": "",
            "low_rank_gate_rank": "",
            "candidate_reconstruction_cosine": "",
            "candidate_update_norm_error": "",
            "metric_threshold_pass": "",
            "beats_random_fixed_basis_control": "",
            "beats_periodic_svd_control": "",
            "cell_gate_pass": str(overall_pass).lower(),
            "proxy_faithfulness": "",
            "stop_reason_if_fail": summary["primary_stop_reason"],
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
        "stdout_tail": result.stdout[-2000:],
        "stderr_tail": result.stderr[-2000:],
        "compatible": result.returncode == 0,
        "out_dir": str(out_dir),
        "note": "CLI ingested normalized diagnostic rows, but optimizer-loss gate fields are intentionally blank for this no-update proxy diagnostic.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--batch-count", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--init-seed", type=int, default=7401)
    parser.add_argument("--batch-order-seed", type=int, default=7411)
    parser.add_argument("--rank-seed", type=int, default=7421)
    parser.add_argument("--oja-lr", type=float, default=0.75)
    parser.add_argument("--svd-refresh-interval", type=int, default=4)
    parser.add_argument("--run-methodology-gate", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    run_id = out_dir.name
    process = psutil.Process(os.getpid())
    cells = [
        CellSpec("sklearn_digits", f"mlp_h{args.hidden_dim}", 64, 10, "digits", ""),
        CellSpec("mnist", f"mlp_h{args.hidden_dim}", 784, 10, "image", "/data/vision/mnist"),
        CellSpec("fashion_mnist", f"mlp_h{args.hidden_dim}", 784, 10, "image", "/data/vision/fashion_mnist"),
    ]
    diagnostic_rows: list[dict[str, Any]] = []
    aggregate_rows: list[dict[str, Any]] = []
    seed_rows: list[dict[str, Any]] = []
    cell_metadata: list[dict[str, Any]] = []
    proxy_faithfulness = "medium_proxy_online_left_oja_subspace_compressed_ema_no_parameter_update"

    for cell_index, cell in enumerate(cells):
        traces, meta = collect_gradient_stream(
            cell=cell,
            hidden_dim=args.hidden_dim,
            batch_count=args.batch_count,
            batch_size=args.batch_size,
            init_seed=args.init_seed,
            batch_order_seed=args.batch_order_seed + cell_index,
            beta1=args.beta1,
        )
        cell_metadata.append({"task": cell.task, "model": cell.model, **meta})
        seed_rows.append(
            {
                "source": SOURCE,
                "task": cell.task,
                "model": cell.model,
                "init_seed": args.init_seed,
                "batch_order_seed": args.batch_order_seed + cell_index,
                "batch_count": args.batch_count,
                "batch_size": args.batch_size,
                "initial_loss": meta["initial_loss"],
                "final_no_update_loss": meta["final_no_update_loss"],
                "mean_no_update_loss": meta["mean_no_update_loss"],
                "parameter_updates": 0,
                "optimizer_steps": 0,
            }
        )
        reference_by_layer = {trace.layer: trace.ema for trace in traces}
        per_cell_recons: dict[tuple[str, int], dict[str, list[torch.Tensor]]] = {}
        full_layer_rows: list[dict[str, Any]] = []
        for trace in traces:
            full_ref_id = f"{cell.task}/{cell.model}/{trace.layer}/{METHOD_FULL}/beta1={args.beta1}"
            full_recon = [x.clone() for x in trace.ema]
            row = layer_rows_for_method(
                cell,
                trace,
                METHOD_FULL,
                0,
                args.init_seed,
                args.batch_order_seed + cell_index,
                full_recon,
                full_ref_id,
                run_id,
                args.beta1,
                "",
                args.svd_refresh_interval,
            )
            row["batch_count"] = args.batch_count
            row["batch_size"] = args.batch_size
            diagnostic_rows.append(row)
            full_layer_rows.append(row)
            for rank in rank_sweep(trace.shape):
                reconstructions = {
                    METHOD_RANDOM: reconstruct_random_fixed(trace.gradients, args.beta1, rank, args.rank_seed + cell_index * 1000 + rank),
                    METHOD_CANDIDATE: reconstruct_oja_proxy(
                        trace.gradients,
                        args.beta1,
                        rank,
                        args.rank_seed + cell_index * 1000 + rank,
                        args.oja_lr,
                    ),
                    METHOD_PERIODIC: reconstruct_periodic_svd(
                        trace.gradients,
                        trace.ema,
                        args.beta1,
                        rank,
                        args.svd_refresh_interval,
                    ),
                    METHOD_FACTORED: [factored_mean_reconstruction(m) for m in trace.ema] if rank == 1 else [],
                }
                for method, recon in reconstructions.items():
                    if not recon:
                        continue
                    method_rows = per_cell_recons.setdefault((method, rank), {})
                    method_rows[trace.layer] = recon
                    row = layer_rows_for_method(
                        cell,
                        trace,
                        method,
                        rank,
                        args.init_seed,
                        args.batch_order_seed + cell_index,
                        recon,
                        full_ref_id,
                        run_id,
                        args.beta1,
                        proxy_faithfulness,
                        args.svd_refresh_interval,
                    )
                    row["batch_count"] = args.batch_count
                    row["batch_size"] = args.batch_size
                    diagnostic_rows.append(row)
        for (method, rank), recon_by_layer in sorted(per_cell_recons.items()):
            if set(recon_by_layer) != set(reference_by_layer):
                continue
            layer_rows = [
                r
                for r in diagnostic_rows
                if r["task"] == cell.task
                and r["model"] == cell.model
                and r["method_identity"] == method
                and int(r["rank"]) == rank
                and r["row_type"] == "layer"
            ]
            aggregate_rows.append(
                cell_aggregate_row(
                    cell,
                    rank,
                    method,
                    layer_rows,
                    reference_by_layer,
                    recon_by_layer,
                    args.init_seed,
                    args.batch_order_seed + cell_index,
                    run_id,
                    args.beta1,
                    proxy_faithfulness,
                    args.svd_refresh_interval,
                )
            )
        aggregate_rows.append(
            cell_aggregate_row(
                cell,
                0,
                METHOD_FULL,
                full_layer_rows,
                reference_by_layer,
                {name: [x.clone() for x in seq] for name, seq in reference_by_layer.items()},
                args.init_seed,
                args.batch_order_seed + cell_index,
                run_id,
                args.beta1,
                "",
                args.svd_refresh_interval,
            )
        )

    all_rows = diagnostic_rows + aggregate_rows
    add_control_comparisons(all_rows)
    add_control_comparisons(aggregate_rows)
    aggregate_rows = sorted(aggregate_rows, key=lambda r: (r["task"], r["model"], r["method_identity"], int(r["rank"])))
    diagnostic_rows = sorted(diagnostic_rows, key=lambda r: (r["task"], r["model"], r["layer"], r["method_identity"], int(r["rank"])))
    gate_rows, gate_summary = build_gate_rows(aggregate_rows, cell_count=len(cells))
    normalized_rows = make_normalized_rows(aggregate_rows)

    write_csv(out_dir / "diagnostic_rows.csv", diagnostic_rows)
    write_csv(out_dir / "aggregate.csv", aggregate_rows)
    write_csv(out_dir / "seed_sidecar.csv", seed_rows)
    write_csv(out_dir / "normalized_methodology.csv", normalized_rows)
    write_csv(out_dir / "gate.csv", gate_rows)

    methodology_result: dict[str, Any] | None = None
    if args.run_methodology_gate:
        methodology_result = run_methodology_gate(
            out_dir / "normalized_methodology.csv",
            out_dir / "seed_sidecar.csv",
            out_dir / "methodology_gate",
        )

    max_rss_bytes = max(
        int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024,
        int(process.memory_info().rss),
    )
    summary = {
        "run_id": run_id,
        "created_at": now_utc(),
        "prefix": PREFIX,
        "stage": "fast_lane_stage_2_no_update_proxy_diagnostic",
        "manager": "Planck",
        "is_proxy": True,
        "proxy_target": PROXY_TARGET,
        "no_optimizer_training": True,
        "parameter_updates": 0,
        "beta1": args.beta1,
        "batch_count": args.batch_count,
        "batch_size": args.batch_size,
        "hidden_dim": args.hidden_dim,
        "init_seed": args.init_seed,
        "batch_order_seed_base": args.batch_order_seed,
        "rank_seed": args.rank_seed,
        "oja_lr": args.oja_lr,
        "svd_refresh_interval": args.svd_refresh_interval,
        "cells": cell_metadata,
        "artifacts": {
            "diagnostic_rows_csv": str(out_dir / "diagnostic_rows.csv"),
            "aggregate_csv": str(out_dir / "aggregate.csv"),
            "seed_sidecar_csv": str(out_dir / "seed_sidecar.csv"),
            "normalized_methodology_csv": str(out_dir / "normalized_methodology.csv"),
            "gate_csv": str(out_dir / "gate.csv"),
            "summary_json": str(out_dir / "summary.json"),
        },
        "gate": gate_summary,
        "methodology_gate": methodology_result
        or {
            "compatible": False,
            "note": "not run; pass --run-methodology-gate to attempt ingestion of normalized diagnostic rows",
        },
        "max_rss_bytes": max_rss_bytes,
        "max_rss_mb": max_rss_bytes / (1024 * 1024),
        "nonfinite_counts": {
            "diagnostic_rows_total_nonfinite": sum(int(r["nonfinite_count"]) for r in diagnostic_rows),
            "aggregate_rows_total_nonfinite": sum(int(r["nonfinite_count"]) for r in aggregate_rows),
        },
        "limitations": [
            "CPU-only local proxy diagnostic; no optimizer training, no parameter updates, and no LoRA-Pre superiority claim.",
            "LoRA-Pre-like candidate uses an online left-subspace Oja proxy for compressed first-moment EMA, not a validated LoRA-Pre optimizer implementation.",
            "Periodic-SVD control refreshes exact left singular subspaces every 4 no-update gradient batches and is not treated as the candidate.",
            "Only MLP matrix parameters are evaluated; convolutional kernels and bias vectors are out of scope.",
        ],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"out_dir": str(out_dir), "gate": gate_summary, "max_rss_mb": summary["max_rss_mb"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
