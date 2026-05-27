#!/usr/bin/env python3
"""C4 curvature-covariance alignment audit.

This diagnostic trains a tiny Fashion-MNIST CNN briefly only to obtain real
gradients, then compares small gradient-covariance subspaces with exact
block-Hessian subspaces for selected parameter tensors.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import random
import resource
import shlex
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_from_disk
from torch.utils.data import DataLoader, Dataset


SCHEMA = "C4-curvature-covariance-alignment-v1"
MONITOR_SCHEMA = "ml-pytorch-experiment-v1"
WORKSPACE = Path("/workspace/research/cycle-curvature-covariance-alignment")
LOG_DIR = WORKSPACE / "logs"
MAIN_REPORT = Path("/workspace/reports/C4_curvature_covariance_alignment.md")


@dataclass(frozen=True)
class Config:
    run_id: str
    dataset_path: str = "/data/vision/fashion_mnist"
    seed: int = 20260501
    batch_size: int = 64
    dataset_limit: int = 4096
    train_steps: int = 70
    phase_steps: tuple[int, ...] = (10, 70)
    lr: float = 1.0e-3
    topk: int = 3
    grad_window: int = 14
    hessian_batch_size: int = 64
    eval_batch_size: int = 128
    lanczos_steps: int = 10
    step_scale: float = 1.0e-3
    random_controls: int = 4
    torch_num_threads: int = 4
    max_wall_time_sec: float = 2700.0
    selected_tensors: tuple[str, ...] = ("conv4.weight", "fc2.weight", "fc3.weight")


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
            "schema": MONITOR_SCHEMA,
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
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")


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


class TinyHybridCnn(nn.Module):
    """Small CNN/MLP hybrid with compact matrix tensors for Hessian probes."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(6, 8, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(8, 10, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(10, 10, kernel_size=1)
        self.fc1 = nn.Linear(10 * 7 * 7, 48)
        self.fc2 = nn.Linear(48, 24)
        self.fc3 = nn.Linear(24, 10)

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


def utc_run_id(prefix: str = "C4_curvature_covariance_audit") -> str:
    return f"{prefix}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"


def choose_dataset(path: str) -> str:
    if Path(path).exists():
        return path
    for candidate in ("/data/vision/fashion_mnist", "/data/vision/mnist"):
        if Path(candidate).exists():
            return candidate
    return path


def next_batch(iterator: object, loader: DataLoader) -> tuple[object, torch.Tensor, torch.Tensor]:
    try:
        images, labels = next(iterator)  # type: ignore[arg-type]
    except StopIteration:
        iterator = iter(loader)
        images, labels = next(iterator)
    return iterator, images, labels


def flatten_param_grad(param: nn.Parameter) -> torch.Tensor:
    if param.grad is None:
        raise RuntimeError("missing gradient for selected parameter")
    return param.grad.detach().flatten().to(dtype=torch.float64, device="cpu")


def covariance_basis(gradients: torch.Tensor, topk: int) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Return top right singular vectors of uncentered E[gg^T]."""
    gradients = gradients.to(dtype=torch.float64, device="cpu")
    gram = gradients @ gradients.T / max(gradients.shape[0], 1)
    evals, evecs = torch.linalg.eigh(gram)
    order = torch.argsort(evals, descending=True)
    evals = evals[order].clamp_min(0.0)
    evecs = evecs[:, order]
    keep = min(topk, int((evals > 1.0e-14).sum().item()), gradients.shape[1])
    if keep == 0:
        basis = torch.empty(gradients.shape[1], 0, dtype=torch.float64)
        values = torch.empty(0, dtype=torch.float64)
    else:
        singular = (evals[:keep] * max(gradients.shape[0], 1)).sqrt().clamp_min(1.0e-12)
        basis = gradients.T @ (evecs[:, :keep] / singular.unsqueeze(0))
        basis, _ = torch.linalg.qr(basis, mode="reduced")
        values = evals[:keep]
    total = float(gradients.square().sum(dim=1).mean().clamp_min(1.0e-12).item())
    captured = float((values.sum() / max(total, 1.0e-12)).clamp(0.0, 1.0).item()) if values.numel() else 0.0
    return basis[:, :topk].contiguous(), values[:topk].contiguous(), captured


def make_block_hvp(
    model: nn.Module,
    param: nn.Parameter,
    images: torch.Tensor,
    labels: torch.Tensor,
) -> Callable[[torch.Tensor], torch.Tensor]:
    def hvp(vector_cpu: torch.Tensor) -> torch.Tensor:
        vector = vector_cpu.to(device=param.device, dtype=param.dtype).reshape_as(param)
        model.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(images), labels)
        grad = torch.autograd.grad(loss, param, create_graph=True)[0]
        dot = (grad * vector).sum()
        hv = torch.autograd.grad(dot, param, retain_graph=False)[0]
        return hv.detach().flatten().to(dtype=torch.float64, device="cpu")

    return hvp


def lanczos_topk(
    hvp: Callable[[torch.Tensor], torch.Tensor],
    dim: int,
    topk: int,
    steps: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn(dim, generator=generator, dtype=torch.float64)
    q = q / q.norm().clamp_min(1.0e-12)
    q_prev = torch.zeros_like(q)
    beta_prev = torch.tensor(0.0, dtype=torch.float64)
    basis: list[torch.Tensor] = []
    alphas: list[torch.Tensor] = []
    betas: list[torch.Tensor] = []

    for index in range(max(1, steps)):
        z = hvp(q)
        if index > 0:
            z = z - beta_prev * q_prev
        alpha = torch.dot(q, z)
        z = z - alpha * q
        for previous in basis:
            z = z - torch.dot(previous, z) * previous
        beta = z.norm()
        basis.append(q)
        alphas.append(alpha)
        if beta <= 1.0e-10 or index == steps - 1:
            break
        betas.append(beta)
        q_prev = q
        q = z / beta
        beta_prev = beta

    qmat = torch.stack(basis, dim=1)
    tri = torch.diag(torch.stack(alphas))
    if betas:
        off = torch.stack(betas)
        tri = tri + torch.diag(off, diagonal=1) + torch.diag(off, diagonal=-1)
    evals, evecs = torch.linalg.eigh(tri)
    order = torch.argsort(evals, descending=True)
    keep = min(topk, len(order))
    values = evals[order[:keep]].contiguous()
    vectors = qmat @ evecs[:, order[:keep]]
    vectors, _ = torch.linalg.qr(vectors, mode="reduced")
    return values, vectors[:, :keep].contiguous(), len(basis)


def projector_overlap(a: torch.Tensor, b: torch.Tensor) -> float | None:
    rank = min(a.shape[1], b.shape[1])
    if rank <= 0:
        return None
    return float(((a[:, :rank].T @ b[:, :rank]).square().sum() / rank).clamp(0.0, 1.0).item())


def mean_rayleigh(basis: torch.Tensor, hvp: Callable[[torch.Tensor], torch.Tensor]) -> float | None:
    if basis.numel() == 0:
        return None
    values = []
    for idx in range(basis.shape[1]):
        vector = basis[:, idx]
        values.append(float(torch.dot(vector, hvp(vector)).item()))
    return sum(values) / len(values)


def vector_normed(vector: torch.Tensor) -> torch.Tensor | None:
    norm = vector.norm()
    if not torch.isfinite(norm) or norm <= 1.0e-12:
        return None
    return vector / norm


def projected_gradient_direction(gradient: torch.Tensor, basis: torch.Tensor) -> torch.Tensor | None:
    if basis.numel() == 0:
        return None
    projected = basis @ (basis.T @ gradient)
    return vector_normed(-projected)


def random_subspace_direction(gradient: torch.Tensor, dim: int, rank: int, seed: int) -> torch.Tensor | None:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    basis = torch.randn(dim, rank, generator=generator, dtype=torch.float64)
    basis, _ = torch.linalg.qr(basis, mode="reduced")
    return projected_gradient_direction(gradient, basis[:, :rank])


def loss_on_batch(model: nn.Module, images: torch.Tensor, labels: torch.Tensor) -> float:
    with torch.no_grad():
        return float(F.cross_entropy(model(images), labels).detach().cpu().item())


def perturb_loss_change(
    model: nn.Module,
    param: nn.Parameter,
    direction_cpu: torch.Tensor | None,
    images: torch.Tensor,
    labels: torch.Tensor,
    step_norm: float,
) -> float | None:
    if direction_cpu is None:
        return None
    direction = direction_cpu.to(device=param.device, dtype=param.dtype).reshape_as(param)
    base = loss_on_batch(model, images, labels)
    with torch.no_grad():
        param.add_(direction, alpha=step_norm)
    changed = loss_on_batch(model, images, labels)
    with torch.no_grad():
        param.add_(direction, alpha=-step_norm)
    return changed - base


def gradient_for_param(
    model: nn.Module,
    param: nn.Parameter,
    images: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[float, torch.Tensor]:
    model.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(images), labels)
    loss.backward()
    return float(loss.detach().cpu().item()), flatten_param_grad(param)


def collect_gradient_windows(
    model: nn.Module,
    selected: dict[str, nn.Parameter],
    loader: DataLoader,
    window: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    batches = []
    iterator = iter(loader)
    for _ in range(window):
        iterator, images, labels = next_batch(iterator, loader)
        batches.append((images.to(device=device), labels.to(device=device)))

    by_tensor = {name: [] for name in selected}
    for images, labels in batches:
        model.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(images), labels)
        loss.backward()
        for name, param in selected.items():
            by_tensor[name].append(flatten_param_grad(param))
    return {name: torch.stack(values, dim=0) for name, values in by_tensor.items()}


def train_to_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    loader: DataLoader,
    iterator: object,
    current_step: int,
    target_step: int,
    device: torch.device,
    logger: JsonlLogger,
    start_time: float,
    max_wall_time_sec: float,
) -> tuple[object, int, list[float], bool]:
    losses: list[float] = []
    stopped_for_budget = False
    while current_step < target_step:
        if time.perf_counter() - start_time > max_wall_time_sec:
            stopped_for_budget = True
            break
        iterator, images, labels = next_batch(iterator, loader)
        images = images.to(device=device)
        labels = labels.to(device=device)
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(images), labels)
        loss.backward()
        optimizer.step()
        current_step += 1
        losses.append(float(loss.detach().cpu().item()))
        if current_step == 1 or current_step % 10 == 0 or current_step == target_step:
            logger.emit(
                "train_step",
                "train",
                current_step,
                "running",
                metrics={"loss": losses[-1], "elapsed_sec": time.perf_counter() - start_time},
                message="training tiny CNN as gradient source",
            )
    return iterator, current_step, losses, stopped_for_budget


def finite_mean(values: list[float | None]) -> float | None:
    valid = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return sum(valid) / len(valid) if valid else None


def finite_min(values: list[float | None]) -> float | None:
    valid = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return min(valid) if valid else None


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


def audit_phase(
    model: nn.Module,
    selected: dict[str, nn.Parameter],
    train_loader: DataLoader,
    hessian_batch: tuple[torch.Tensor, torch.Tensor],
    eval_batch: tuple[torch.Tensor, torch.Tensor],
    phase_name: str,
    step: int,
    config: Config,
    logger: JsonlLogger,
    device: torch.device,
) -> list[dict[str, object]]:
    model.eval()
    windows = collect_gradient_windows(model, selected, train_loader, config.grad_window, device)
    h_images, h_labels = hessian_batch
    e_images, e_labels = eval_batch
    h_images = h_images.to(device=device)
    h_labels = h_labels.to(device=device)
    e_images = e_images.to(device=device)
    e_labels = e_labels.to(device=device)

    rows: list[dict[str, object]] = []
    for tensor_index, (name, param) in enumerate(selected.items()):
        gradients = windows[name]
        cov_basis, cov_evals, cov_captured = covariance_basis(gradients, config.topk)
        dim = int(param.numel())
        hvp = make_block_hvp(model, param, h_images, h_labels)
        hessian_evals, hessian_basis, lanczos_iters = lanczos_topk(
            hvp,
            dim,
            config.topk,
            config.lanczos_steps,
            config.seed + step * 997 + tensor_index * 31,
        )
        overlap = projector_overlap(cov_basis, hessian_basis)
        cov_rayleigh = mean_rayleigh(cov_basis, hvp)
        hessian_rayleigh = mean_rayleigh(hessian_basis, hvp)
        eval_loss, eval_grad = gradient_for_param(model, param, e_images, e_labels)
        diag_second = gradients.square().mean(dim=0).clamp_min(1.0e-12)
        param_norm = float(param.detach().flatten().norm().cpu().item())
        step_norm = config.step_scale * max(param_norm, 1.0)
        directions: dict[str, torch.Tensor | None] = {
            "covariance_projected": projected_gradient_direction(eval_grad, cov_basis),
            "curvature_projected": projected_gradient_direction(eval_grad, hessian_basis),
            "raw_gradient": vector_normed(-eval_grad),
            "diagonal_adam_like": vector_normed(-(eval_grad / diag_second.sqrt())),
        }
        loss_changes = {
            key: perturb_loss_change(model, param, direction, e_images, e_labels, step_norm)
            for key, direction in directions.items()
        }
        random_changes = [
            perturb_loss_change(
                model,
                param,
                random_subspace_direction(eval_grad, dim, min(config.topk, dim), config.seed + step * 101 + tensor_index * 17 + idx),
                e_images,
                e_labels,
                step_norm,
            )
            for idx in range(config.random_controls)
        ]
        loss_changes["random_subspace_mean"] = finite_mean(random_changes)
        loss_changes["random_subspace_best"] = min([v for v in random_changes if v is not None], default=None)
        row = {
            "phase": phase_name,
            "step": step,
            "tensor": name,
            "shape": list(param.shape),
            "dim": dim,
            "topk": config.topk,
            "grad_window": config.grad_window,
            "covariance_topk_eigenvalues": [float(v) for v in cov_evals.tolist()],
            "covariance_topk_energy": cov_captured,
            "hessian_topk_eigenvalues": [float(v) for v in hessian_evals.tolist()],
            "hessian_lanczos_iterations": lanczos_iters,
            "subspace_overlap": overlap,
            "covariance_mean_hessian_rayleigh": cov_rayleigh,
            "curvature_mean_hessian_rayleigh": hessian_rayleigh,
            "rayleigh_ratio_cov_to_curv": cov_rayleigh / hessian_rayleigh
            if cov_rayleigh is not None and hessian_rayleigh not in (None, 0.0)
            else None,
            "eval_loss_before_steps": eval_loss,
            "step_norm": step_norm,
            "loss_change": loss_changes,
            "random_subspace_loss_changes": random_changes,
        }
        rows.append(row)
        logger.emit(
            "eval",
            "eval",
            step,
            "ok",
            metrics={
                "subspace_overlap": overlap,
                "covariance_rayleigh": cov_rayleigh,
                "curvature_rayleigh": hessian_rayleigh,
                "covariance_step_loss_change": loss_changes["covariance_projected"],
                "curvature_step_loss_change": loss_changes["curvature_projected"],
                "raw_step_loss_change": loss_changes["raw_gradient"],
                "diagonal_step_loss_change": loss_changes["diagonal_adam_like"],
            },
            message=f"phase={phase_name} tensor={name}",
            extra={"tensor": name, "phase_name": phase_name},
        )
    model.train()
    return rows


def aggregate(rows: list[dict[str, object]]) -> dict[str, object]:
    by_tensor: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        by_tensor.setdefault(str(row["tensor"]), []).append(row)

    per_tensor = {}
    stable_candidates = []
    for tensor, tensor_rows in sorted(by_tensor.items()):
        overlaps = [row["subspace_overlap"] for row in tensor_rows]  # type: ignore[index]
        cov_changes = [row["loss_change"]["covariance_projected"] for row in tensor_rows]  # type: ignore[index]
        raw_changes = [row["loss_change"]["raw_gradient"] for row in tensor_rows]  # type: ignore[index]
        diag_changes = [row["loss_change"]["diagonal_adam_like"] for row in tensor_rows]  # type: ignore[index]
        curv_changes = [row["loss_change"]["curvature_projected"] for row in tensor_rows]  # type: ignore[index]
        min_overlap = finite_min(overlaps)  # type: ignore[arg-type]
        mean_cov = finite_mean(cov_changes)  # type: ignore[arg-type]
        mean_raw = finite_mean(raw_changes)  # type: ignore[arg-type]
        mean_diag = finite_mean(diag_changes)  # type: ignore[arg-type]
        mean_curv = finite_mean(curv_changes)  # type: ignore[arg-type]
        cov_beats_simple = (
            mean_cov is not None
            and mean_raw is not None
            and mean_diag is not None
            and mean_cov < mean_raw
            and mean_cov < mean_diag
        )
        stable = min_overlap is not None and min_overlap >= 0.70
        if stable and cov_beats_simple:
            stable_candidates.append(tensor)
        per_tensor[tensor] = {
            "phases": len(tensor_rows),
            "mean_overlap": finite_mean(overlaps),  # type: ignore[arg-type]
            "min_overlap": min_overlap,
            "mean_covariance_step_loss_change": mean_cov,
            "mean_curvature_step_loss_change": mean_curv,
            "mean_raw_step_loss_change": mean_raw,
            "mean_diagonal_step_loss_change": mean_diag,
            "stable_overlap_ge_0p7": stable,
            "covariance_step_beats_raw_and_diagonal": cov_beats_simple,
        }

    all_overlaps = [row["subspace_overlap"] for row in rows]  # type: ignore[index]
    decision = "go" if stable_candidates else "stop"
    reasons = (
        [f"{tensor} had min overlap >=0.7 across phases and covariance-projected steps beat raw+diagonal means" for tensor in stable_candidates]
        if stable_candidates
        else ["no tensor had stable overlap >=0.7 across phases with covariance-projected steps beating raw and diagonal baselines"]
    )
    return {
        "overall": {
            "rows": len(rows),
            "mean_overlap": finite_mean(all_overlaps),  # type: ignore[arg-type]
            "min_overlap": finite_min(all_overlaps),  # type: ignore[arg-type]
            "mean_covariance_rayleigh": finite_mean([row["covariance_mean_hessian_rayleigh"] for row in rows]),  # type: ignore[arg-type]
            "mean_curvature_rayleigh": finite_mean([row["curvature_mean_hessian_rayleigh"] for row in rows]),  # type: ignore[arg-type]
            "mean_covariance_step_loss_change": finite_mean([row["loss_change"]["covariance_projected"] for row in rows]),  # type: ignore[index,arg-type]
            "mean_curvature_step_loss_change": finite_mean([row["loss_change"]["curvature_projected"] for row in rows]),  # type: ignore[index,arg-type]
            "mean_raw_step_loss_change": finite_mean([row["loss_change"]["raw_gradient"] for row in rows]),  # type: ignore[index,arg-type]
            "mean_diagonal_step_loss_change": finite_mean([row["loss_change"]["diagonal_adam_like"] for row in rows]),  # type: ignore[index,arg-type]
            "mean_random_subspace_loss_change": finite_mean([row["loss_change"]["random_subspace_mean"] for row in rows]),  # type: ignore[index,arg-type]
        },
        "per_tensor": per_tensor,
        "decision": {"recommendation": decision, "reasons": reasons},
    }


def render_report(output: dict[str, object]) -> str:
    config = output["config"]
    summary = output["summary"]
    agg = output["aggregate"]
    selected_text = ", ".join(f"`{name}`" for name in config["selected_tensors"])
    lines = [
        "# C4 Curvature-Covariance Alignment Audit",
        "",
        "## Summary",
        "",
        "This cheap diagnostic tests whether gradient-covariance top modes align with exact block-Hessian top modes in a tiny Fashion-MNIST CNN. It is a CPU single-seed audit for direction quality, not an optimizer or convergence claim.",
        "",
        f"Recommendation: **{agg['decision']['recommendation']}**. " + "; ".join(agg["decision"]["reasons"]),
        "",
        "## Method",
        "",
        f"- Run ID: `{config['run_id']}`.",
        f"- Command: `{output['command']}`.",
        f"- Dataset: `{config['dataset_path']}` train split, local `/data` copy.",
        f"- Model: tiny CNN/MLP hybrid with selected tensors {selected_text}.",
        f"- Phases: checkpoints at optimizer steps `{', '.join(str(v) for v in config['phase_steps'])}`.",
        f"- Gradient covariance: uncentered SVD of `{config['grad_window']}` minibatch gradients, top-k `{config['topk']}`.",
        f"- Curvature: exact selected-block Hessian-vector products on one `{config['hessian_batch_size']}`-example batch, Lanczos steps `{config['lanczos_steps']}`.",
        f"- Step probe: same-norm perturbations with norm `{config['step_scale']} * max(||param||, 1)` on a held-out audit batch.",
        f"- Device: `{summary['device']}`; CPU-only: `{summary['cpu_only']}`.",
        "",
        "## Aggregate Results",
        "",
        "| Scope | Rows | Mean overlap | Min overlap | Cov Rayleigh | Curv Rayleigh | Cov step dL | Curv step dL | Raw dL | Diag dL | Random mean dL |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        "| overall | "
        + " | ".join(
            [
                str(agg["overall"]["rows"]),
                fmt(agg["overall"]["mean_overlap"]),
                fmt(agg["overall"]["min_overlap"]),
                fmt(agg["overall"]["mean_covariance_rayleigh"]),
                fmt(agg["overall"]["mean_curvature_rayleigh"]),
                fmt(agg["overall"]["mean_covariance_step_loss_change"]),
                fmt(agg["overall"]["mean_curvature_step_loss_change"]),
                fmt(agg["overall"]["mean_raw_step_loss_change"]),
                fmt(agg["overall"]["mean_diagonal_step_loss_change"]),
                fmt(agg["overall"]["mean_random_subspace_loss_change"]),
            ]
        )
        + " |",
        "",
        "## Per Tensor Summary",
        "",
        "| Tensor | Phases | Mean overlap | Min overlap | Stable >=0.7 | Cov dL | Curv dL | Raw dL | Diag dL | Cov beats raw+diag |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tensor, item in agg["per_tensor"].items():
        lines.append(
            "| "
            + " | ".join(
                [
                    tensor,
                    str(item["phases"]),
                    fmt(item["mean_overlap"]),
                    fmt(item["min_overlap"]),
                    str(item["stable_overlap_ge_0p7"]),
                    fmt(item["mean_covariance_step_loss_change"]),
                    fmt(item["mean_curvature_step_loss_change"]),
                    fmt(item["mean_raw_step_loss_change"]),
                    fmt(item["mean_diagonal_step_loss_change"]),
                    str(item["covariance_step_beats_raw_and_diagonal"]),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Per Phase And Layer",
            "",
            "| Phase | Step | Tensor | Dim | Overlap | Cov Rayleigh | Curv Rayleigh | Ratio | Cov dL | Curv dL | Raw dL | Diag dL | Random mean dL |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in output["rows"]:
        loss = row["loss_change"]
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["phase"]),
                    str(row["step"]),
                    str(row["tensor"]),
                    str(row["dim"]),
                    fmt(row["subspace_overlap"]),
                    fmt(row["covariance_mean_hessian_rayleigh"]),
                    fmt(row["curvature_mean_hessian_rayleigh"]),
                    fmt(row["rayleigh_ratio_cov_to_curv"]),
                    fmt(loss["covariance_projected"]),
                    fmt(loss["curvature_projected"]),
                    fmt(loss["raw_gradient"]),
                    fmt(loss["diagonal_adam_like"]),
                    fmt(loss["random_subspace_mean"]),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Negative And Null Findings",
            "",
            "- Low or unstable overlap is sufficient to reject the C4 go rule even when a single projected step happens to reduce loss.",
            "- Loss-step probes are local finite perturbations on one audit batch. They diagnose directional usefulness at each checkpoint only.",
            "",
            "## Runtime And Artifacts",
            "",
            f"- Wall time: `{fmt(summary['wall_time_sec'])}` sec.",
            f"- Peak RSS: `{fmt(summary['peak_rss_mb'])}` MB.",
            f"- GPU peak memory: `{fmt(summary['gpu_peak_memory_mb'])}` MB (`0` means no CUDA allocation was used).",
            f"- Metrics JSON: `{output['metrics_path']}`.",
            f"- JSONL log: `{output['log_path']}`.",
            f"- Report copy: `{output['report_path']}`.",
            f"- Main report: `{output['main_report_path']}`.",
            "",
            "## Limitations",
            "",
            "- Single seed, tiny Fashion-MNIST model, two phases, and selected tensors only.",
            "- Curvature is the exact block Hessian for the selected tensor on one minibatch, not the full-model Hessian and not a multi-batch GGN average.",
            "- The Hessian may include negative-curvature effects from the network; Lanczos uses the largest algebraic eigenvectors.",
            "- The audit does not validate Oja optimizer convergence, GPU behavior, or distributed behavior.",
            "",
        ]
    )
    return "\n".join(lines)


def run(config: Config) -> dict[str, object]:
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    MAIN_REPORT.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, config.torch_num_threads))
    torch.manual_seed(config.seed)
    np.random.seed(config.seed % (2**32))
    random.seed(config.seed)
    dataset_path = choose_dataset(config.dataset_path)
    if dataset_path != config.dataset_path:
        config = Config(**{**asdict(config), "dataset_path": dataset_path})

    device = torch.device("cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    log_path = LOG_DIR / f"{config.run_id}.jsonl"
    metrics_path = WORKSPACE / f"{config.run_id}_metrics.json"
    report_path = WORKSPACE / f"{config.run_id}_report.md"
    logger = JsonlLogger(log_path, config.run_id, config)
    start_time = time.perf_counter()

    dataset = VisionDiskDataset(config.dataset_path, "train", config.dataset_limit)
    train_generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, num_workers=0, generator=train_generator)
    audit_generator = torch.Generator().manual_seed(config.seed + 17)
    audit_loader = DataLoader(dataset, batch_size=max(config.eval_batch_size, config.hessian_batch_size), shuffle=True, num_workers=0, generator=audit_generator)
    audit_iter = iter(audit_loader)
    _, audit_images, audit_labels = next_batch(audit_iter, audit_loader)
    hessian_batch = (audit_images[: config.hessian_batch_size], audit_labels[: config.hessian_batch_size])
    eval_batch = (audit_images[: config.eval_batch_size], audit_labels[: config.eval_batch_size])

    model = TinyHybridCnn().to(device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    named_params = dict(model.named_parameters())
    selected = {name: named_params[name] for name in config.selected_tensors if name in named_params}
    missing = [name for name in config.selected_tensors if name not in named_params]
    if missing:
        raise ValueError(f"selected tensors not found: {missing}")

    logger.emit(
        "run_start",
        "setup",
        0,
        "starting",
        message="C4 curvature-covariance alignment audit",
        extra={
            "config": {
                **asdict(config),
                "device": str(device),
                "python": platform.python_version(),
                "torch": torch.__version__,
                "cuda_available": torch.cuda.is_available(),
                "selected_tensors": {name: list(param.shape) for name, param in selected.items()},
            }
        },
    )

    rows: list[dict[str, object]] = []
    train_iter = iter(train_loader)
    current_step = 0
    train_losses: list[float] = []
    stopped_for_budget = False
    for target in config.phase_steps:
        train_iter, current_step, losses, stopped = train_to_step(
            model,
            optimizer,
            train_loader,
            train_iter,
            current_step,
            target,
            device,
            logger,
            start_time,
            config.max_wall_time_sec,
        )
        train_losses.extend(losses)
        stopped_for_budget = stopped_for_budget or stopped
        if stopped_for_budget:
            break
        phase_name = f"step_{current_step}"
        rows.extend(
            audit_phase(
                model,
                selected,
                train_loader,
                hessian_batch,
                eval_batch,
                phase_name,
                current_step,
                config,
                logger,
                device,
            )
        )

    wall_time = time.perf_counter() - start_time
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    gpu_peak_memory_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0) if torch.cuda.is_available() else 0.0
    agg = aggregate(rows)
    output: dict[str, object] = {
        "schema": SCHEMA,
        "config": asdict(config),
        "summary": {
            "device": str(device),
            "cpu_only": True,
            "steps_completed": current_step,
            "train_loss_initial": train_losses[0] if train_losses else None,
            "train_loss_final": train_losses[-1] if train_losses else None,
            "wall_time_sec": wall_time,
            "peak_rss_mb": peak_rss_mb,
            "gpu_peak_memory_mb": gpu_peak_memory_mb,
            "stopped_for_budget": stopped_for_budget,
            "selected_tensors": {name: list(param.shape) for name, param in selected.items()},
        },
        "aggregate": agg,
        "rows": rows,
        "log_path": str(log_path),
        "metrics_path": str(metrics_path),
        "report_path": str(report_path),
        "main_report_path": str(MAIN_REPORT),
        "command": "uv run python " + " ".join(shlex.quote(arg) for arg in sys.argv),
    }
    metrics_path.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report_text = render_report(output)
    report_path.write_text(report_text, encoding="utf-8")
    MAIN_REPORT.write_text(report_text, encoding="utf-8")
    logger.emit(
        "run_end",
        "done",
        current_step,
        "completed" if not stopped_for_budget else "stopped",
        metrics={"wall_time_sec": wall_time, "peak_rss_mb": peak_rss_mb, "gpu_peak_memory_mb": gpu_peak_memory_mb},
        message="C4 audit complete",
        extra={"artifacts": {"metrics": str(metrics_path), "report": str(report_path), "main_report": str(MAIN_REPORT)}},
    )
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=utc_run_id())
    parser.add_argument("--dataset-path", default="/data/vision/fashion_mnist")
    parser.add_argument("--seed", type=int, default=20260501)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--dataset-limit", type=int, default=4096)
    parser.add_argument("--train-steps", type=int, default=70)
    parser.add_argument("--phase-steps", default="10,70")
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--grad-window", type=int, default=14)
    parser.add_argument("--hessian-batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--lanczos-steps", type=int, default=10)
    parser.add_argument("--step-scale", type=float, default=1.0e-3)
    parser.add_argument("--random-controls", type=int, default=4)
    parser.add_argument("--torch-num-threads", type=int, default=4)
    parser.add_argument("--max-wall-time-sec", type=float, default=2700.0)
    parser.add_argument("--selected-tensors", default="conv4.weight,fc2.weight,fc3.weight")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    phase_steps = tuple(int(part) for part in args.phase_steps.split(",") if part.strip())
    selected = tuple(part.strip() for part in args.selected_tensors.split(",") if part.strip())
    train_steps = max(args.train_steps, max(phase_steps) if phase_steps else args.train_steps)
    config = Config(
        run_id=args.run_id,
        dataset_path=args.dataset_path,
        seed=args.seed,
        batch_size=args.batch_size,
        dataset_limit=args.dataset_limit,
        train_steps=train_steps,
        phase_steps=phase_steps,
        lr=args.lr,
        topk=args.topk,
        grad_window=args.grad_window,
        hessian_batch_size=args.hessian_batch_size,
        eval_batch_size=args.eval_batch_size,
        lanczos_steps=args.lanczos_steps,
        step_scale=args.step_scale,
        random_controls=args.random_controls,
        torch_num_threads=args.torch_num_threads,
        max_wall_time_sec=args.max_wall_time_sec,
        selected_tensors=selected,
    )
    output = run(config)
    print(json.dumps({"run_id": config.run_id, "summary": output["summary"], "aggregate": output["aggregate"]}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
