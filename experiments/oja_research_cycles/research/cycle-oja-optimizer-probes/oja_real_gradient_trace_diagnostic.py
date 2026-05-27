#!/usr/bin/env python3
"""Real-gradient trace diagnostic for online Oja rank behavior.

This C2 fast-lane probe trains a tiny classifier only to obtain realistic
gradient traces. It is not an optimizer comparison.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import resource
import time
from collections import deque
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
LOG_DIR = Path("/workspace/logs")


@dataclass(frozen=True)
class Config:
    run_id: str
    dataset_path: str = "/data/vision/mnist"
    steps: int = 200
    batch_size: int = 64
    hidden_dim: int = 64
    rank: int = 8
    svd_window: int = 32
    svd_period: int = 20
    energy_threshold: float = 0.80
    optimizer: str = "adam"
    lr: float = 1.0e-3
    seed: int = 20260501
    device: str = "cpu"
    dtype: str = "float32"
    oja_lr: float = 0.20
    oja_beta: float = 0.95
    oja_update_scale: str = "none"
    max_wall_time_sec: float = 1200.0
    selected_tensors: tuple[str, ...] = ("fc1.weight", "fc2.weight")
    log_every: int = 25


@dataclass
class Snapshot:
    step: int
    tensor: str
    oja_residual_fraction: float
    oja_current_captured_energy: float
    svd_current_captured_energy: float
    svd_window_topk_energy: float
    oja_window_topk_energy: float
    projector_overlap: float
    projector_distance: float
    captured_energy_abs_diff: float
    oja_useful_rank: int
    svd_useful_rank: int
    oja_label: str
    svd_label: str
    false_low_rank_positive: bool
    oja_eigenvalues: list[float]
    svd_eigenvalues: list[float]
    coeff_cov_spectrum: list[float]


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
    def __init__(self, dataset_path: str, split: str = "train", limit: int | None = None) -> None:
        self.dataset = load_from_disk(dataset_path)[split]
        if limit is not None:
            self.dataset = self.dataset.select(range(min(limit, len(self.dataset))))

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        item = self.dataset[index]
        image = item["image"].convert("L")
        pixels = torch.from_numpy(np.asarray(image, dtype=np.float32)).unsqueeze(0) / 255.0
        pixels = (pixels - 0.1307) / 0.3081
        return pixels, int(item["label"])


class TinyMlp(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(28 * 28, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.flatten(1)
        return self.fc2(F.relu(self.fc1(x)))


class OjaTraceState:
    def __init__(
        self,
        dim: int,
        rank: int,
        dtype: torch.dtype,
        device: torch.device,
        seed: int,
        lr: float,
        beta: float,
        window: int,
        update_scale: str,
    ) -> None:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        init = torch.randn(dim, rank, generator=gen, dtype=dtype).to(device)
        self.vectors, _ = torch.linalg.qr(init, mode="reduced")
        self.eigenvalues = torch.zeros(rank, dtype=dtype, device=device)
        self.tail_energy = torch.tensor(0.0, dtype=dtype, device=device)
        self.steps = 0
        self.lr = lr
        self.beta = beta
        self.update_scale = update_scale
        self.eps = 1.0e-12
        self.grad_window: deque[torch.Tensor] = deque(maxlen=window)
        self.residuals: list[float] = []
        self.captured: list[float] = []
        self.update_wall_sec = 0.0
        self.svd_wall_sec = 0.0
        self.snapshots: list[Snapshot] = []

    def corrected_eigenvalues(self) -> torch.Tensor:
        correction = 1.0 - self.beta**max(self.steps, 1)
        return self.eigenvalues / max(correction, self.eps)

    def corrected_tail_energy(self) -> torch.Tensor:
        correction = 1.0 - self.beta**max(self.steps, 1)
        return self.tail_energy / max(correction, self.eps)

    def update(self, grad: torch.Tensor) -> tuple[float, float]:
        grad = grad.detach().flatten()
        start = time.perf_counter()
        with torch.no_grad():
            norm_sq = grad.square().sum().clamp_min(self.eps)
            coeff = self.vectors.T @ grad
            projected = self.vectors @ coeff
            residual_vec = grad - projected
            captured = float((coeff.square().sum() / norm_sq).clamp(0.0, 1.0).item())
            residual = float(max(0.0, 1.0 - captured))
            self.steps += 1
            self.eigenvalues.mul_(self.beta).add_(coeff.square(), alpha=1.0 - self.beta)
            self.tail_energy.mul_(self.beta).add_(residual_vec.square().sum(), alpha=1.0 - self.beta)
            scale = norm_sq if self.update_scale == "energy" else torch.ones_like(norm_sq)
            candidate = self.vectors + self.lr * torch.outer(grad, coeff) / scale
            self.vectors, _ = torch.linalg.qr(candidate, mode="reduced")
            self.grad_window.append(grad.detach().clone())
            self.residuals.append(residual)
            self.captured.append(captured)
        self.update_wall_sec += time.perf_counter() - start
        return residual, captured

    def maybe_snapshot(self, step: int, tensor_name: str, config: Config) -> Snapshot | None:
        if len(self.grad_window) < max(config.rank + 1, 2):
            return None
        if step % config.svd_period != 0 and step != config.steps:
            return None

        start = time.perf_counter()
        with torch.no_grad():
            gradients = torch.stack(tuple(self.grad_window), dim=0)
            _, singular_values, vh = torch.linalg.svd(gradients, full_matrices=False)
            svd_vectors = vh[: config.rank].T.contiguous()
            svd_values = singular_values.square() / max(gradients.shape[0], 1)
            total_window_energy = gradients.square().sum(dim=1).mean().clamp_min(1.0e-12)
            svd_topk_energy = float((svd_values[: config.rank].sum() / total_window_energy).clamp(0.0, 1.0).item())
            current = gradients[-1]
            current_norm = current.square().sum().clamp_min(1.0e-12)
            oja_coeff = self.vectors.T @ current
            svd_coeff = svd_vectors.T @ current
            oja_current_energy = float((oja_coeff.square().sum() / current_norm).clamp(0.0, 1.0).item())
            svd_current_energy = float((svd_coeff.square().sum() / current_norm).clamp(0.0, 1.0).item())
            overlap_raw = (self.vectors.T @ svd_vectors).square().sum()
            projector_overlap = float((overlap_raw / config.rank).clamp(0.0, 1.0).item())
            projector_distance = float(math.sqrt(max(0.0, 1.0 - projector_overlap)))

            oja_values = self.corrected_eigenvalues()
            oja_tail = self.corrected_tail_energy()
            oja_total = (oja_values.sum() + oja_tail).clamp_min(1.0e-12)
            oja_window_topk_energy = float((oja_values.sum() / oja_total).clamp(0.0, 1.0).item())
            coeffs = gradients @ self.vectors
            coeff_cov = coeffs.T @ coeffs / max(coeffs.shape[0], 1)
            coeff_spectrum = torch.linalg.eigvalsh(coeff_cov).flip(0).clamp_min(0.0)

            oja_rank = useful_rank_from_values(
                oja_values.detach().cpu().tolist(),
                float(oja_tail.detach().cpu().item()),
                config.energy_threshold,
            )
            svd_rank = useful_rank_from_values(
                svd_values.detach().cpu().tolist(),
                float((total_window_energy - svd_values.sum()).clamp_min(0.0).cpu().item()),
                config.energy_threshold,
            )
            oja_label = label_from_energy(oja_window_topk_energy, oja_current_energy, config.energy_threshold)
            svd_label = label_from_energy(svd_topk_energy, svd_current_energy, config.energy_threshold)
            snapshot = Snapshot(
                step=step,
                tensor=tensor_name,
                oja_residual_fraction=float(1.0 - oja_current_energy),
                oja_current_captured_energy=oja_current_energy,
                svd_current_captured_energy=svd_current_energy,
                svd_window_topk_energy=svd_topk_energy,
                oja_window_topk_energy=oja_window_topk_energy,
                projector_overlap=projector_overlap,
                projector_distance=projector_distance,
                captured_energy_abs_diff=abs(oja_current_energy - svd_current_energy),
                oja_useful_rank=oja_rank,
                svd_useful_rank=svd_rank,
                oja_label=oja_label,
                svd_label=svd_label,
                false_low_rank_positive=oja_label == "use_low_rank" and svd_label == "skip_low_rank",
                oja_eigenvalues=[float(v) for v in oja_values.detach().cpu().tolist()],
                svd_eigenvalues=[float(v) for v in svd_values[: config.rank].detach().cpu().tolist()],
                coeff_cov_spectrum=[float(v) for v in coeff_spectrum.detach().cpu().tolist()],
            )
            self.snapshots.append(snapshot)
        self.svd_wall_sec += time.perf_counter() - start
        return snapshot


def useful_rank_from_values(values: Iterable[float], tail_energy: float, threshold: float) -> int:
    vals = [max(0.0, float(v)) for v in values if math.isfinite(float(v))]
    vals.sort(reverse=True)
    total = sum(vals) + max(0.0, tail_energy)
    if total <= 0.0:
        return len(vals) + 1
    running = 0.0
    for idx, value in enumerate(vals, start=1):
        running += value
        if running / total >= threshold:
            return idx
    return len(vals) + 1


def label_from_energy(window_energy: float, current_energy: float, threshold: float) -> str:
    return "use_low_rank" if max(window_energy, current_energy) >= threshold else "skip_low_rank"


def finite_mean(values: Iterable[float | None]) -> float | None:
    vals = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    if not vals:
        return None
    return float(torch.tensor(vals, dtype=torch.float64).mean().item())


def quantile(values: Iterable[float | None], q: float) -> float | None:
    vals = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    if not vals:
        return None
    return float(torch.tensor(vals, dtype=torch.float64).quantile(q).item())


def fmt(value: object, precision: int = 4) -> str:
    if value is None:
        return "n/a"
    number = float(value)
    if not math.isfinite(number):
        return "n/a"
    return f"{number:.{precision}g}"


def make_optimizer(model: nn.Module, config: Config) -> torch.optim.Optimizer:
    if config.optimizer == "sgd":
        return torch.optim.SGD(model.parameters(), lr=config.lr)
    if config.optimizer == "adam":
        return torch.optim.Adam(model.parameters(), lr=config.lr)
    raise ValueError(f"unsupported trace optimizer {config.optimizer!r}; use adam or sgd")


def peak_vram_gb(device: torch.device) -> float | None:
    if device.type != "cuda":
        return None
    return float(torch.cuda.max_memory_allocated(device) / (1024**3))


def run_diagnostic(config: Config, *, write_report: bool, append_main_report: bool) -> dict[str, object]:
    torch.manual_seed(config.seed)
    np.random.seed(config.seed % (2**32))
    dtype = getattr(torch, config.dtype)
    device = torch.device(config.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)

    log_path = LOG_DIR / f"C2_{config.run_id}.jsonl"
    logger = JsonlLogger(log_path, config.run_id, config)
    metrics_path = WORKSPACE / f"{config.run_id}_metrics.json"
    report_path = WORKSPACE / f"{config.run_id}_report.md"

    dataset_limit = max(config.steps * config.batch_size * 2, config.batch_size)
    dataset = VisionDiskDataset(config.dataset_path, split="train", limit=dataset_limit)
    generator = torch.Generator().manual_seed(config.seed)
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, num_workers=0, generator=generator)

    model = TinyMlp(config.hidden_dim).to(device=device, dtype=dtype)
    optimizer = make_optimizer(model, config)
    named_params = dict(model.named_parameters())
    missing = [name for name in config.selected_tensors if name not in named_params]
    if missing:
        raise ValueError(f"selected tensors not found: {missing}")

    states: dict[str, OjaTraceState] = {}
    for idx, name in enumerate(config.selected_tensors):
        dim = int(named_params[name].numel())
        if config.rank >= dim:
            raise ValueError(f"rank {config.rank} must be smaller than tensor {name} dim {dim}")
        states[name] = OjaTraceState(
            dim,
            config.rank,
            dtype,
            device,
            config.seed + 17_000 + idx,
            config.oja_lr,
            config.oja_beta,
            config.svd_window,
            config.oja_update_scale,
        )

    logger.emit(
        "run_start",
        "setup",
        0,
        "starting",
        message="real-gradient Oja rank/residual diagnostic",
        extra={
            "config": {
                **asdict(config),
                "python": platform.python_version(),
                "torch": torch.__version__,
                "cuda_available": torch.cuda.is_available(),
            }
        },
    )

    losses: list[float] = []
    nonfinite = False
    oom = False
    steps_completed = 0
    start = time.perf_counter()
    data_iter = iter(loader)

    try:
        for step in range(1, config.steps + 1):
            if time.perf_counter() - start > config.max_wall_time_sec:
                logger.emit("warning", "train", step, "warning", message="wall-time budget reached")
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
                logger.emit(
                    "warning",
                    "train",
                    step,
                    "warning",
                    metrics={"loss": float(loss.detach().cpu().item())},
                    message="nonfinite loss before backward",
                )
                break
            loss.backward()

            step_snapshot_count = 0
            for name, state in states.items():
                grad = named_params[name].grad
                if grad is None:
                    continue
                residual, captured = state.update(grad)
                snapshot = state.maybe_snapshot(step, name, config)
                if snapshot is not None:
                    step_snapshot_count += 1
                    logger.emit(
                        "eval",
                        "eval",
                        step,
                        "ok",
                        metrics={
                            "oja_residual_fraction": snapshot.oja_residual_fraction,
                            "oja_current_captured_energy": snapshot.oja_current_captured_energy,
                            "svd_current_captured_energy": snapshot.svd_current_captured_energy,
                            "projector_overlap": snapshot.projector_overlap,
                            "captured_energy_abs_diff": snapshot.captured_energy_abs_diff,
                            "false_low_rank_positive": int(snapshot.false_low_rank_positive),
                        },
                        message=f"SVD snapshot tensor={name}",
                        extra={
                            "tensor": name,
                            "oja_label": snapshot.oja_label,
                            "svd_label": snapshot.svd_label,
                            "oja_useful_rank": snapshot.oja_useful_rank,
                            "svd_useful_rank": snapshot.svd_useful_rank,
                        },
                    )
                if step % config.log_every == 0 or step == 1:
                    logger.emit(
                        "train_step",
                        "train",
                        step,
                        "running",
                        metrics={
                            "loss": float(loss.detach().cpu().item()),
                            "tensor_oja_residual_fraction": residual,
                            "tensor_current_captured_energy": captured,
                        },
                        message=f"trace step tensor={name}",
                        extra={"tensor": name},
                    )

            optimizer.step()
            loss_value = float(loss.detach().cpu().item())
            losses.append(loss_value)
            steps_completed = step
            if not all(torch.isfinite(p).all() for p in model.parameters()):
                nonfinite = True
                logger.emit("warning", "train", step, "warning", metrics={"loss": loss_value}, message="nonfinite parameter")
                break
            if step % config.log_every == 0 or step == 1 or step == config.steps or step_snapshot_count:
                logger.emit(
                    "heartbeat",
                    "train",
                    step,
                    "running",
                    metrics={
                        "loss": loss_value,
                        "elapsed_sec": time.perf_counter() - start,
                        "peak_vram_gb": peak_vram_gb(device),
                    },
                    message="real-gradient trace progressing",
                )
    except torch.cuda.OutOfMemoryError:
        oom = True
        logger.emit("error", "train", steps_completed, "error", message="CUDA out of memory")

    wall_time = time.perf_counter() - start
    summary = summarize(config, states, losses, wall_time, steps_completed, nonfinite, oom, device)
    output: dict[str, object] = {
        "schema": SCHEMA,
        "run_id": config.run_id,
        "config": asdict(config),
        "log_path": str(log_path),
        "metrics_path": str(metrics_path),
        "report_path": str(report_path),
        "summary": summary,
        "per_step": {
            name: [
                {
                    "step": idx,
                    "oja_residual_fraction": residual,
                    "current_gradient_captured_energy": captured,
                }
                for idx, (residual, captured) in enumerate(zip(state.residuals, state.captured), start=1)
            ]
            for name, state in states.items()
        },
        "snapshots": {
            name: [asdict(snapshot) for snapshot in state.snapshots]
            for name, state in states.items()
        },
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if write_report:
        report = make_report(config, output)
        report_path.write_text(report, encoding="utf-8")
        if append_main_report:
            append_update(config, report_path, summary)

    logger.emit(
        "run_end",
        "done",
        steps_completed,
        "completed" if not (nonfinite or oom) else "stopped",
        metrics={
            "wall_time_sec": wall_time,
            "optimizer_steps": steps_completed,
            "peak_vram_gb": peak_vram_gb(device),
            "nonfinite": int(nonfinite),
            "oom": int(oom),
        },
        message="real-gradient diagnostic complete",
        extra={"artifacts": {"metrics": str(metrics_path), "report": str(report_path) if write_report else None}},
    )
    return output


def summarize(
    config: Config,
    states: dict[str, OjaTraceState],
    losses: list[float],
    wall_time: float,
    steps_completed: int,
    nonfinite: bool,
    oom: bool,
    device: torch.device,
) -> dict[str, object]:
    tensor_summaries: dict[str, object] = {}
    all_snapshots: list[Snapshot] = []
    for name, state in states.items():
        snaps = state.snapshots
        all_snapshots.extend(snaps)
        agreement = finite_mean([1.0 if s.oja_label == s.svd_label else 0.0 for s in snaps])
        false_pos = sum(1 for s in snaps if s.false_low_rank_positive)
        false_pos_rate = false_pos / len(snaps) if snaps else None
        final_oja_values = snaps[-1].oja_eigenvalues if snaps else [float(v) for v in state.corrected_eigenvalues().cpu().tolist()]
        final_coeff_spectrum = snaps[-1].coeff_cov_spectrum if snaps else []
        tensor_summaries[name] = {
            "steps_observed": state.steps,
            "mean_oja_residual_fraction": finite_mean(state.residuals),
            "p90_oja_residual_fraction": quantile(state.residuals, 0.90),
            "mean_current_captured_energy": finite_mean(state.captured),
            "snapshots": len(snaps),
            "label_agreement": agreement,
            "false_low_rank_positives": false_pos,
            "false_low_rank_positive_rate": false_pos_rate,
            "mean_projector_overlap": finite_mean([s.projector_overlap for s in snaps]),
            "mean_projector_distance": finite_mean([s.projector_distance for s in snaps]),
            "mean_captured_energy_abs_diff": finite_mean([s.captured_energy_abs_diff for s in snaps]),
            "mean_oja_useful_rank": finite_mean([float(s.oja_useful_rank) for s in snaps]),
            "mean_svd_useful_rank": finite_mean([float(s.svd_useful_rank) for s in snaps]),
            "final_oja_eigenvalue_estimates": final_oja_values,
            "final_coeff_cov_spectrum": final_coeff_spectrum,
            "oja_update_wall_sec": state.update_wall_sec,
            "svd_snapshot_wall_sec": state.svd_wall_sec,
            "svd_to_oja_time_ratio": state.svd_wall_sec / max(state.update_wall_sec, 1.0e-12),
        }

    overall_agreement = finite_mean([1.0 if s.oja_label == s.svd_label else 0.0 for s in all_snapshots])
    overall_false_pos = sum(1 for s in all_snapshots if s.false_low_rank_positive)
    overall_false_pos_rate = overall_false_pos / len(all_snapshots) if all_snapshots else None
    oja_time = sum(state.update_wall_sec for state in states.values())
    svd_time = sum(state.svd_wall_sec for state in states.values())
    stable = bool(all_snapshots) and (overall_agreement is not None and overall_agreement >= 0.80) and (
        overall_false_pos_rate is not None and overall_false_pos_rate <= 0.20
    )
    cheaper = oja_time < svd_time
    decision = "continue" if stable and cheaper and not (nonfinite or oom) else "stop/revise"
    reasons: list[str] = []
    if not all_snapshots:
        reasons.append("no SVD snapshots were collected")
    if overall_agreement is None or overall_agreement < 0.80:
        reasons.append(f"Oja/SVD skip-use agreement {fmt(overall_agreement)} < 0.80")
    if overall_false_pos_rate is None or overall_false_pos_rate > 0.20:
        reasons.append(f"false low-rank positive rate {fmt(overall_false_pos_rate)} > 0.20")
    if not cheaper:
        reasons.append(f"Oja update wall {oja_time:.4f}s was not cheaper than SVD snapshot wall {svd_time:.4f}s")
    if nonfinite:
        reasons.append("nonfinite status observed")
    if oom:
        reasons.append("OOM status observed")
    if decision == "continue":
        reasons.append("Oja diagnostics met agreement, false-positive, stability, and cost gates")

    return {
        "decision": decision,
        "decision_reasons": reasons,
        "steps_completed": steps_completed,
        "wall_time_sec": wall_time,
        "loss_initial": losses[0] if losses else None,
        "loss_final": losses[-1] if losses else None,
        "loss_mean": finite_mean(losses),
        "device": str(device),
        "cpu_only": device.type == "cpu",
        "peak_vram_gb": peak_vram_gb(device),
        "nonfinite": nonfinite,
        "oom": oom,
        "snapshot_count": len(all_snapshots),
        "overall_label_agreement": overall_agreement,
        "overall_false_low_rank_positives": overall_false_pos,
        "overall_false_low_rank_positive_rate": overall_false_pos_rate,
        "total_oja_update_wall_sec": oja_time,
        "total_svd_snapshot_wall_sec": svd_time,
        "svd_to_oja_time_ratio": svd_time / max(oja_time, 1.0e-12),
        "tensors": tensor_summaries,
    }


def make_report(config: Config, output: dict[str, object]) -> str:
    summary = output["summary"]
    tensors = summary["tensors"]
    lines = [
        f"# C2 Real-Gradient Oja Trace Diagnostic: `{config.run_id}`",
        "",
        "## Summary",
        "This fast-lane diagnostic trained a tiny MLP only to generate real MNIST gradient traces. Adam/SGD are not compared as optimizers here; the trace optimizer is only the gradient source.",
        "",
        f"Decision: **{summary['decision']}**. " + "; ".join(summary["decision_reasons"]),
        "",
        "## Method",
        f"- Run ID: `{config.run_id}`",
        f"- Script: `{Path(__file__).resolve()}`",
        f"- Dataset: `{config.dataset_path}` train split, read from `/data`",
        f"- Model: tiny MLP, `784 -> {config.hidden_dim} -> 10`",
        f"- Trace optimizer: `{config.optimizer}`, lr `{config.lr}`; used only to generate gradients",
        f"- Device: `{summary['device']}`; CPU-only: `{summary['cpu_only']}`; peak VRAM: `{fmt(summary['peak_vram_gb'])}` GB",
        f"- Steps completed: `{summary['steps_completed']}` / `{config.steps}`; batch size `{config.batch_size}`",
        f"- Selected tensors: `{', '.join(config.selected_tensors)}`",
        f"- Oja rank: `{config.rank}`; Oja beta `{config.oja_beta}`; Oja lr `{config.oja_lr}`",
        f"- Oja basis update scale: `{config.oja_update_scale}` (`none` is raw covariance Oja; `energy` normalizes the outer-product update by current gradient energy)",
        f"- SVD snapshots: rolling window `{config.svd_window}`, period `{config.svd_period}`, snapshots `{summary['snapshot_count']}`",
        f"- Low-rank label: `use_low_rank` when current or window captured energy >= `{config.energy_threshold}`; otherwise `skip_low_rank`",
        f"- JSONL log: `{output['log_path']}`",
        f"- Metrics artifact: `{output['metrics_path']}`",
        "- Metrics artifact includes full per-step Oja residual fraction and current-gradient captured-energy arrays for each selected tensor.",
        "",
        "## Metrics Summary",
        "| Tensor | Mean Oja residual | P90 Oja residual | Mean captured energy | Snapshots | Oja/SVD label agreement | False low-rank positives | Mean projector overlap | Mean captured-energy diff | Oja wall (s) | SVD wall (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, item in tensors.items():
        lines.append(
            "| "
            + " | ".join(
                [
                    name,
                    fmt(item["mean_oja_residual_fraction"]),
                    fmt(item["p90_oja_residual_fraction"]),
                    fmt(item["mean_current_captured_energy"]),
                    str(item["snapshots"]),
                    fmt(item["label_agreement"]),
                    f"{item['false_low_rank_positives']} ({fmt(item['false_low_rank_positive_rate'])})",
                    fmt(item["mean_projector_overlap"]),
                    fmt(item["mean_captured_energy_abs_diff"]),
                    fmt(item["oja_update_wall_sec"]),
                    fmt(item["svd_snapshot_wall_sec"]),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Spectrum And Rank Snapshot",
            "| Tensor | Final Oja eigenvalue estimates | Final coefficient-covariance spectrum | Mean Oja useful rank | Mean SVD useful rank |",
            "| --- | --- | --- | ---: | ---: |",
        ]
    )
    for name, item in tensors.items():
        lines.append(
            f"| {name} | `{compact_list(item['final_oja_eigenvalue_estimates'])}` | `{compact_list(item['final_coeff_cov_spectrum'])}` | {fmt(item['mean_oja_useful_rank'])} | {fmt(item['mean_svd_useful_rank'])} |"
        )
    lines.extend(
        [
            "",
            "## Overall Gate",
            f"- Oja/SVD skip-use agreement: `{fmt(summary['overall_label_agreement'])}` (gate >= `0.80`)",
            f"- False low-rank positives: `{summary['overall_false_low_rank_positives']}` / `{summary['snapshot_count']}`; rate `{fmt(summary['overall_false_low_rank_positive_rate'])}`",
            f"- Total Oja update wall time: `{fmt(summary['total_oja_update_wall_sec'])}` sec",
            f"- Total SVD snapshot wall time: `{fmt(summary['total_svd_snapshot_wall_sec'])}` sec",
            f"- SVD/Oja diagnostic time ratio: `{fmt(summary['svd_to_oja_time_ratio'])}`",
            f"- Nonfinite: `{summary['nonfinite']}`; OOM: `{summary['oom']}`",
            "",
            "## Interpretation",
            "The SVD comparator is a rolling-window diagnostic, not a competing optimizer. Its cost is paid only at sampled windows, so the cost comparison here is diagnostic overhead rather than a full optimizer wall-clock claim.",
            "",
            "## Next Gate Recommendation",
            f"**{summary['decision']}**: " + "; ".join(summary["decision_reasons"]),
            "",
        ]
    )
    return "\n".join(lines)


def compact_list(values: object, limit: int = 8) -> str:
    if not isinstance(values, list):
        return "n/a"
    shown = [fmt(v, 3) for v in values[:limit]]
    if len(values) > limit:
        shown.append("...")
    return "[" + ", ".join(shown) + "]"


def append_update(config: Config, report_path: Path, summary: dict[str, object]) -> None:
    text = (
        "\n"
        "## Real-Gradient Oja Trace Diagnostic Update\n"
        f"- Real-gradient trace report `{report_path}` from run `{config.run_id}`.\n"
        f"- Gate recommendation: **{summary['decision']}**. {'; '.join(summary['decision_reasons'])}\n"
    )
    with MAIN_REPORT.open("a", encoding="utf-8") as f:
        f.write(text)


def run_self_test() -> None:
    torch.manual_seed(123)
    rank = 3
    dim = 16
    dtype = torch.float32
    device = torch.device("cpu")
    state = OjaTraceState(dim, rank, dtype, device, 1234, 0.25, 0.9, 20, "none")
    basis, _ = torch.linalg.qr(torch.randn(dim, rank, dtype=dtype))
    cfg = Config(run_id="selftest", steps=40, rank=rank, svd_window=20, svd_period=10)
    for step in range(1, 41):
        coeff = torch.randn(rank, dtype=dtype)
        grad = basis @ coeff + 0.02 * torch.randn(dim, dtype=dtype)
        residual, captured = state.update(grad)
        assert 0.0 <= residual <= 1.0
        assert 0.0 <= captured <= 1.0
        state.maybe_snapshot(step, "synthetic.weight", cfg)
    if not state.snapshots:
        raise AssertionError("self-test expected at least one SVD snapshot")
    last = state.snapshots[-1]
    if last.projector_overlap < 0.15:
        raise AssertionError(f"unexpectedly low projector overlap in self-test: {last.projector_overlap}")
    if last.svd_useful_rank > rank:
        raise AssertionError(f"low-rank synthetic trace should be useful by rank {rank}: {last.svd_useful_rank}")
    print("self-test passed")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=f"C2_real_gradient_oja_trace_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}")
    parser.add_argument("--dataset-path", default="/data/vision/mnist")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--svd-window", type=int, default=32)
    parser.add_argument("--svd-period", type=int, default=20)
    parser.add_argument("--energy-threshold", type=float, default=0.80)
    parser.add_argument("--optimizer", choices=("adam", "sgd"), default="adam")
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--seed", type=int, default=20260501)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="float32")
    parser.add_argument("--oja-lr", type=float, default=0.20)
    parser.add_argument("--oja-beta", type=float, default=0.95)
    parser.add_argument("--oja-update-scale", choices=("none", "energy"), default="none")
    parser.add_argument("--max-wall-time-sec", type=float, default=1200.0)
    parser.add_argument("--selected-tensors", default="fc1.weight,fc2.weight")
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--write-report", action="store_true")
    parser.add_argument("--append-main-report", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.self_test:
        run_self_test()
        return
    selected = tuple(part.strip() for part in args.selected_tensors.split(",") if part.strip())
    if not selected:
        raise ValueError("at least one selected tensor is required")
    config = Config(
        run_id=args.run_id,
        dataset_path=args.dataset_path,
        steps=args.steps,
        batch_size=args.batch_size,
        hidden_dim=args.hidden_dim,
        rank=args.rank,
        svd_window=args.svd_window,
        svd_period=args.svd_period,
        energy_threshold=args.energy_threshold,
        optimizer=args.optimizer,
        lr=args.lr,
        seed=args.seed,
        device=args.device,
        dtype=args.dtype,
        oja_lr=args.oja_lr,
        oja_beta=args.oja_beta,
        oja_update_scale=args.oja_update_scale,
        max_wall_time_sec=args.max_wall_time_sec,
        selected_tensors=selected,
        log_every=args.log_every,
    )
    output = run_diagnostic(config, write_report=args.write_report, append_main_report=args.append_main_report)
    print(json.dumps(output["summary"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
