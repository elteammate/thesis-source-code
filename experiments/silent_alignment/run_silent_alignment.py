from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import torch
from torch import nn
import torch.nn.functional as F


SCHEMA = "ml-pytorch-experiment-v1"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def append_jsonl(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("a") as f:
        f.write(json.dumps(payload, sort_keys=True) + "\n")


def log_event(
    path: str | Path,
    run_id: str,
    event: str,
    phase: str,
    step: int,
    status: str,
    *,
    metrics: dict[str, float] | None = None,
    config: dict[str, Any] | None = None,
    message: str | None = None,
    artifacts: dict[str, str] | None = None,
) -> None:
    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "run_id": run_id,
        "timestamp": utc_now(),
        "event": event,
        "phase": phase,
        "step": int(step),
        "epoch": None,
        "status": status,
    }
    if metrics is not None:
        payload["metrics"] = {k: float(v) for k, v in metrics.items() if math.isfinite(float(v))}
    if config is not None:
        payload["config"] = config
    if message is not None:
        payload["message"] = message
    if artifacts is not None:
        payload["artifacts"] = artifacts
    append_jsonl(path, payload)


@dataclass(frozen=True)
class ExperimentConfig:
    artifact_dir: str = "finale/drafts/silent_alignment/artifacts"
    seed: int = 3100
    runs: int = 5
    data_seed: int = 20260527
    pilot_seeds: int = 2
    steps: int = 240
    n_points: int = 96
    input_dim: int = 16
    hidden_dim: int = 32
    depth: int = 3
    init_scale: float = 0.035
    measure_steps: str = "0:20:1,25:80:5,90:240:15"
    device: str = "cpu"
    clean: bool = False


class DeepLinearNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, depth: int, init_scale: float) -> None:
        super().__init__()
        if depth < 2:
            raise ValueError("depth must be at least 2")
        dims = [input_dim] + [hidden_dim] * (depth - 1) + [1]
        self.layers = nn.ModuleList([nn.Linear(dims[i], dims[i + 1], bias=False) for i in range(len(dims) - 1)])
        with torch.no_grad():
            for layer in self.layers:
                nn.init.normal_(layer.weight, mean=0.0, std=init_scale / math.sqrt(layer.weight.shape[1]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x
        for layer in self.layers:
            out = layer(out)
        return out.squeeze(-1)


def whiten_columns(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x = x - x.mean(dim=0, keepdim=True)
    cov = x.T @ x / x.shape[0]
    eigvals, eigvecs = torch.linalg.eigh(cov)
    inv_sqrt = eigvecs @ torch.diag(torch.rsqrt(eigvals.clamp_min(eps))) @ eigvecs.T
    return x @ inv_sqrt


def make_data(cfg: ExperimentConfig, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(cfg.data_seed)
    x = torch.randn(cfg.n_points, cfg.input_dim, generator=gen, dtype=torch.float64)
    x = whiten_columns(x).to(dtype=torch.float32)
    y = torch.randint(0, 2, (cfg.n_points,), generator=gen, dtype=torch.int64).float().mul(2.0).sub(1.0)
    y = y - y.mean()
    y = y / y.std(unbiased=False).clamp_min(1e-8)
    return x.to(device), y.to(device)


def orthogonalize_svd(g: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    if g.ndim != 2 or g.norm() <= eps or not torch.isfinite(g).all():
        return torch.zeros_like(g)
    u, _, vh = torch.linalg.svd(g.float(), full_matrices=False)
    return (u @ vh).to(dtype=g.dtype)


def orthogonalize_newton_schulz(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    if g.ndim != 2:
        raise ValueError("Muon-style orthogonalization expects a matrix")
    transposed = g.shape[0] < g.shape[1]
    x = g.T if transposed else g
    x = x.float()
    norm = x.norm()
    if norm <= eps or not torch.isfinite(norm):
        out = torch.zeros_like(x)
    else:
        x = x / (norm + eps)
        eye = torch.eye(x.shape[1], device=x.device, dtype=x.dtype)
        for _ in range(steps):
            x = 0.5 * x @ (3.0 * eye - x.T @ x)
        out = x
    out = out.T if transposed else out
    return out.to(dtype=g.dtype)


class ExactSpectralGD(torch.optim.Optimizer):
    """Exact SVD version of Muon-style spectral gradient descent, without momentum."""

    def __init__(self, params: Iterable[torch.nn.Parameter], lr: float) -> None:
        super().__init__(list(params), {"lr": lr})

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        lr = self.param_groups[0]["lr"]
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.ndim == 2:
                    p.add_(orthogonalize_svd(p.grad), alpha=-lr)
                else:
                    p.add_(p.grad, alpha=-lr)
        return loss


class MuonLike(torch.optim.Optimizer):
    """Small local Muon implementation for bias-free matrix-only networks."""

    def __init__(self, params: Iterable[torch.nn.Parameter], lr: float, momentum: float = 0.9, ns_steps: int = 5) -> None:
        super().__init__(list(params), {"lr": lr, "momentum": momentum, "ns_steps": ns_steps})

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        group = self.param_groups[0]
        lr = group["lr"]
        momentum = group["momentum"]
        ns_steps = group["ns_steps"]
        for p in group["params"]:
            if p.grad is None:
                continue
            if momentum:
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = p.grad.detach().clone()
                else:
                    state["momentum_buffer"].mul_(momentum).add_(p.grad.detach())
                g = state["momentum_buffer"]
            else:
                g = p.grad.detach()
            if p.ndim == 2:
                p.add_(orthogonalize_newton_schulz(g, steps=ns_steps), alpha=-lr)
            else:
                p.add_(g, alpha=-lr)
        return loss


def make_optimizer(name: str, params: Iterable[torch.nn.Parameter], lr: float) -> torch.optim.Optimizer:
    params = list(params)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.0)
    if name == "muon":
        return MuonLike(params, lr=lr, momentum=0.9, ns_steps=5)
    if name == "spectral_gd":
        return ExactSpectralGD(params, lr=lr)
    raise ValueError(f"unknown optimizer: {name}")


def loss_value(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return 0.5 * F.mse_loss(model(x), y)


def flatten_grads(model: nn.Module) -> torch.Tensor:
    parts = []
    for p in model.parameters():
        if p.grad is not None:
            parts.append(p.grad.detach().reshape(-1))
        else:
            parts.append(torch.zeros(p.numel(), device=next(model.parameters()).device, dtype=next(model.parameters()).dtype))
    return torch.cat(parts)


def empirical_ntk(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    rows = []
    model.zero_grad(set_to_none=True)
    for i in range(x.shape[0]):
        model.zero_grad(set_to_none=True)
        out = model(x[i : i + 1]).sum()
        out.backward()
        rows.append(flatten_grads(model))
    jac = torch.stack(rows).float()
    model.zero_grad(set_to_none=True)
    return jac @ jac.T


@torch.no_grad()
def kernel_metrics(k: torch.Tensor, y: torch.Tensor) -> dict[str, float]:
    y = y.float()
    yy = torch.outer(y, y)
    fro = torch.linalg.matrix_norm(k.float(), ord="fro")
    yy_fro = torch.linalg.matrix_norm(yy, ord="fro")
    alignment = torch.sum(k * yy) / (fro * yy_fro + 1e-12)
    trace = torch.trace(k)
    eigvals, eigvecs = torch.linalg.eigh(k.float())
    top = eigvecs[:, -1]
    yhat = y / (y.norm() + 1e-12)
    top_label_cos = torch.abs(torch.dot(top, yhat))
    return {
        "kernel_fro": float(fro.cpu()),
        "kernel_trace": float(trace.cpu()),
        "target_alignment": float(alignment.cpu()),
        "top_eigenvalue": float(eigvals[-1].cpu()),
        "top_label_cos": float(top_label_cos.cpu()),
    }


def parse_measure_steps(spec: str, total_steps: int) -> list[int]:
    steps: set[int] = {0, total_steps}
    for part in spec.split(","):
        bits = [int(x) for x in part.split(":")]
        if len(bits) == 1:
            steps.add(bits[0])
        elif len(bits) == 3:
            start, stop, stride = bits
            steps.update(range(start, stop + 1, stride))
        else:
            raise ValueError(f"bad measure step spec: {part!r}")
    return sorted(s for s in steps if 0 <= s <= total_steps)


def train_without_ntk(cfg: ExperimentConfig, optimizer_name: str, lr: float, seed: int, device: torch.device) -> float:
    set_seed(seed)
    x, y = make_data(cfg, device)
    model = DeepLinearNet(cfg.input_dim, cfg.hidden_dim, cfg.depth, cfg.init_scale).to(device)
    opt = make_optimizer(optimizer_name, model.parameters(), lr)
    final = math.inf
    for _ in range(cfg.steps):
        opt.zero_grad(set_to_none=True)
        loss = loss_value(model, x, y)
        if not torch.isfinite(loss):
            return math.inf
        loss.backward()
        opt.step()
        final = float(loss_value(model, x, y).detach().cpu())
        if not math.isfinite(final) or final > 1e6:
            return math.inf
    return final


def tune_lrs(cfg: ExperimentConfig, out: Path, device: torch.device) -> dict[str, float]:
    candidates = {
        "sgd": [0.03, 0.1, 0.3, 1.0, 3.0],
        "muon": [0.0003, 0.001, 0.003, 0.01, 0.03],
        "spectral_gd": [0.0003, 0.001, 0.003, 0.01, 0.03],
    }
    rows = []
    selected: dict[str, float] = {}
    for optimizer, lrs in candidates.items():
        best_score = math.inf
        best_lr = lrs[0]
        for lr in lrs:
            losses = []
            for offset in range(cfg.pilot_seeds):
                losses.append(train_without_ntk(cfg, optimizer, lr, cfg.seed + 100_000 + offset, device))
            finite = [v for v in losses if math.isfinite(v)]
            score = float(np.mean(finite)) if finite else math.inf
            rows.append(
                {
                    "optimizer": optimizer,
                    "lr": lr,
                    "mean_final_loss": score,
                    "finite_runs": len(finite),
                    "pilot_seeds": cfg.pilot_seeds,
                }
            )
            if score < best_score:
                best_score = score
                best_lr = lr
        selected[optimizer] = best_lr
    pd.DataFrame(rows).to_csv(out / "lr_pilot.csv", index=False)
    pd.DataFrame([{"optimizer": k, "lr": v} for k, v in selected.items()]).to_csv(out / "selected_lrs.csv", index=False)
    return selected


def run_one(
    cfg: ExperimentConfig,
    out: Path,
    optimizer_name: str,
    lr: float,
    seed: int,
    device: torch.device,
    measure_steps: set[int],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    set_seed(seed)
    x, y = make_data(cfg, device)
    model = DeepLinearNet(cfg.input_dim, cfg.hidden_dim, cfg.depth, cfg.init_scale).to(device)
    opt = make_optimizer(optimizer_name, model.parameters(), lr)
    run_id = f"silent_{optimizer_name}_seed{seed}"
    log_path = out / "runs" / f"{run_id}.jsonl"
    if log_path.exists():
        log_path.unlink()
    config = asdict(cfg) | {"optimizer": optimizer_name, "lr": lr, "run_seed": seed, "device_resolved": str(device)}
    log_event(log_path, run_id, "run_start", "setup", 0, "starting", config=config)

    rows: list[dict[str, Any]] = []
    kernels: dict[int, torch.Tensor] = {}
    losses: dict[int, float] = {}
    start = time.time()
    for step in range(cfg.steps + 1):
        if step in measure_steps:
            current_loss = float(loss_value(model, x, y).detach().cpu())
            k = empirical_ntk(model, x).detach().cpu()
            km = kernel_metrics(k, y.detach().cpu())
            kernels[step] = k
            losses[step] = current_loss
            rows.append(
                {
                    "run_id": run_id,
                    "optimizer": optimizer_name,
                    "seed": seed,
                    "step": step,
                    "lr": lr,
                    "loss": current_loss,
                    **km,
                }
            )
            log_event(
                log_path,
                run_id,
                "eval",
                "eval",
                step,
                "ok",
                metrics={"loss": current_loss, **km, "elapsed_sec": time.time() - start},
            )
        if step == cfg.steps:
            break
        opt.zero_grad(set_to_none=True)
        loss = loss_value(model, x, y)
        if not torch.isfinite(loss):
            log_event(log_path, run_id, "error", "train", step, "error", message="nonfinite loss")
            raise FloatingPointError(f"nonfinite loss in {run_id} at step {step}")
        loss.backward()
        opt.step()

    final_step = max(kernels)
    k_final = kernels[final_step].float()
    k_final_unit = k_final / (torch.linalg.matrix_norm(k_final, ord="fro") + 1e-12)
    for row in rows:
        k = kernels[int(row["step"])].float()
        k_unit = k / (torch.linalg.matrix_norm(k, ord="fro") + 1e-12)
        row["kernel_shape_cos_to_final"] = float(torch.sum(k_unit * k_final_unit).cpu())

    run_df = pd.DataFrame(rows).sort_values("step")
    initial_loss = float(run_df["loss"].iloc[0])
    final_loss = float(run_df["loss"].iloc[-1])
    initial_align = float(run_df["target_alignment"].iloc[0])
    max_align = float(run_df["target_alignment"].max())
    final_align = float(run_df["target_alignment"].iloc[-1])
    denom = max(max_align - initial_align, 1e-12)
    run_df["loss_ratio"] = run_df["loss"] / max(initial_loss, 1e-12)
    run_df["loss_drop_fraction"] = (initial_loss - run_df["loss"]) / max(initial_loss - final_loss, 1e-12)
    run_df["alignment_gain_fraction"] = (run_df["target_alignment"] - initial_align) / denom
    run_df["alignment_gain_fraction"] = run_df["alignment_gain_fraction"].clip(lower=0.0, upper=1.0)

    five_loss = run_df[run_df["loss"] <= 0.95 * initial_loss]
    reached_5pct_loss_drop = not five_loss.empty
    threshold_row = five_loss.iloc[0] if reached_5pct_loss_drop else run_df.iloc[-1]
    align90 = run_df[run_df["alignment_gain_fraction"] >= 0.90]
    align90_row = align90.iloc[0] if not align90.empty else run_df.iloc[-1]
    summary = {
        "run_id": run_id,
        "optimizer": optimizer_name,
        "seed": seed,
        "lr": lr,
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "initial_alignment": initial_align,
        "max_alignment": max_align,
        "final_alignment": final_align,
        "step_5pct_loss_drop": int(threshold_row["step"]),
        "reached_5pct_loss_drop": bool(reached_5pct_loss_drop),
        "alignment_gain_at_5pct_loss_drop": float(threshold_row["alignment_gain_fraction"]),
        "kernel_norm_ratio_at_5pct_loss_drop": float(threshold_row["kernel_fro"] / max(float(run_df["kernel_fro"].iloc[0]), 1e-12)),
        "step_90pct_alignment_gain": int(align90_row["step"]),
        "loss_drop_at_90pct_alignment_gain": float(align90_row["loss_drop_fraction"]),
        "loss_ratio_at_90pct_alignment_gain": float(align90_row["loss_ratio"]),
        "final_kernel_shape_cos_from_initial": float(run_df["kernel_shape_cos_to_final"].iloc[0]),
        "elapsed_sec": time.time() - start,
        "log_path": str(log_path),
    }
    log_event(
        log_path,
        run_id,
        "run_end",
        "done",
        cfg.steps,
        "completed",
        metrics={k: float(v) for k, v in summary.items() if isinstance(v, (int, float))},
    )
    return run_df.to_dict("records"), summary


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    ensure_dir(path.parent)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def analyze_and_plot(out: Path) -> None:
    metrics = pd.read_csv(out / "ntk_metrics.csv")
    summaries = pd.read_csv(out / "run_summaries.csv")
    mean = (
        metrics.groupby(["optimizer", "step"], as_index=False)
        .agg(
            loss=("loss", "mean"),
            loss_ratio=("loss_ratio", "mean"),
            target_alignment=("target_alignment", "mean"),
            alignment_gain_fraction=("alignment_gain_fraction", "mean"),
            kernel_fro=("kernel_fro", "mean"),
            top_label_cos=("top_label_cos", "mean"),
            kernel_shape_cos_to_final=("kernel_shape_cos_to_final", "mean"),
            n=("run_id", "nunique"),
        )
    )
    mean.to_csv(out / "mean_ntk_metrics.csv", index=False)
    summary_mean = (
        summaries.groupby("optimizer", as_index=False)
        .agg(
            runs=("run_id", "nunique"),
            mean_final_loss=("final_loss", "mean"),
            mean_initial_alignment=("initial_alignment", "mean"),
            mean_max_alignment=("max_alignment", "mean"),
            mean_final_alignment=("final_alignment", "mean"),
            mean_step_5pct_loss_drop=("step_5pct_loss_drop", "mean"),
            reached_5pct_loss_drop=("reached_5pct_loss_drop", "sum"),
            mean_alignment_gain_at_5pct_loss_drop=("alignment_gain_at_5pct_loss_drop", "mean"),
            mean_step_90pct_alignment_gain=("step_90pct_alignment_gain", "mean"),
            mean_loss_drop_at_90pct_alignment_gain=("loss_drop_at_90pct_alignment_gain", "mean"),
            mean_loss_ratio_at_90pct_alignment_gain=("loss_ratio_at_90pct_alignment_gain", "mean"),
            mean_final_kernel_shape_cos_from_initial=("final_kernel_shape_cos_from_initial", "mean"),
        )
    )
    summary_mean.to_csv(out / "optimizer_silent_alignment_summary.csv", index=False)

    plots = ensure_dir(out / "plots")
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    for optimizer, part in mean.groupby("optimizer"):
        part = part.sort_values("step")
        fig.add_trace(
            go.Scatter(x=part["step"], y=part["target_alignment"], mode="lines+markers", name=f"{optimizer} alignment"),
            secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(x=part["step"], y=part["loss_ratio"], mode="lines", name=f"{optimizer} loss ratio", line=dict(dash="dash")),
            secondary_y=True,
        )
    fig.update_layout(title="Silent Alignment Probe: Label-Kernel Alignment vs Loss", hovermode="x unified")
    fig.update_xaxes(title_text="optimizer step")
    fig.update_yaxes(title_text="target alignment", secondary_y=False)
    fig.update_yaxes(title_text="loss / initial loss", secondary_y=True)
    fig.write_html(plots / "alignment_vs_loss.html")

    norm_fig = go.Figure()
    for optimizer, part in mean.groupby("optimizer"):
        part = part.sort_values("step")
        base = float(part["kernel_fro"].iloc[0])
        norm_fig.add_trace(go.Scatter(x=part["step"], y=part["kernel_fro"] / max(base, 1e-12), mode="lines+markers", name=optimizer))
    norm_fig.update_layout(
        title="Empirical NTK Frobenius Norm Growth",
        xaxis_title="optimizer step",
        yaxis_title="kernel Frobenius norm / initial",
    )
    norm_fig.write_html(plots / "kernel_norm_growth.html")

    shape_fig = go.Figure()
    for optimizer, part in mean.groupby("optimizer"):
        part = part.sort_values("step")
        shape_fig.add_trace(go.Scatter(x=part["step"], y=part["kernel_shape_cos_to_final"], mode="lines+markers", name=optimizer))
    shape_fig.update_layout(
        title="Normalized Kernel Shape Cosine To Final Kernel",
        xaxis_title="optimizer step",
        yaxis_title="<K/||K||, K_final/||K_final||>",
    )
    shape_fig.write_html(plots / "kernel_shape_to_final.html")

    bar = go.Figure()
    bar.add_trace(
        go.Bar(
            x=summary_mean["optimizer"],
            y=summary_mean["mean_alignment_gain_at_5pct_loss_drop"],
            name="alignment gain by 5% loss drop",
        )
    )
    bar.add_trace(
        go.Bar(
            x=summary_mean["optimizer"],
            y=summary_mean["mean_loss_drop_at_90pct_alignment_gain"],
            name="loss drop by 90% alignment gain",
        )
    )
    bar.update_layout(
        title="Silent-Alignment Timing Indices",
        yaxis_title="fraction",
        barmode="group",
    )
    bar.write_html(plots / "silent_alignment_indices.html")

    write_report(out, summary_mean)


def write_report(out: Path, summary_mean: pd.DataFrame) -> None:
    selected = pd.read_csv(out / "selected_lrs.csv")
    rows = "\n".join(
        f"| {r.optimizer} | {r.runs:.0f} | {r.reached_5pct_loss_drop:.0f}/{r.runs:.0f} | {r.mean_final_loss:.4g} | {r.mean_initial_alignment:.4f} | "
        f"{r.mean_max_alignment:.4f} | {r.mean_alignment_gain_at_5pct_loss_drop:.3f} | "
        f"{r.mean_loss_drop_at_90pct_alignment_gain:.3f} | {r.mean_step_90pct_alignment_gain:.1f} |"
        for r in summary_mean.sort_values("optimizer").itertuples()
    )
    lr_rows = "\n".join(f"| {r.optimizer} | {r.lr:.6g} |" for r in selected.sort_values("optimizer").itertuples())
    text = f"""# Silent Alignment Probe On Synthetic Random Data

## Research Basis
- Atanasov, Bordelon, and Pehlevan, *Neural Networks as Kernel Learners: The Silent Alignment Effect*, arXiv:2111.00034v2 / ICLR 2022, define silent alignment as tangent-kernel eigenstructure aligning while the kernel is still small and before the loss appreciably decreases; after that the kernel mainly grows in scale. Source checked 2026-05-27: https://arxiv.org/abs/2111.00034
- Dragutinovic and Ranganath, *To Use or not to Use Muon: How Simplicity Bias in Optimizers Matters*, arXiv:2603.00742v1, frame Muon as orthogonalized momentum and analyze exact spectral GD as the SVD-orthogonalized, no-momentum abstraction. Their theory predicts spectral GD learns modes more uniformly than SGD, which motivates checking whether the early NTK-alignment phase is changed by Muon-style optimizers. Source checked 2026-05-27: https://arxiv.org/abs/2603.00742

## Experiment
- Data: one whitened synthetic Gaussian training set with random Rademacher labels, reused across optimizers.
- Model: small bias-free deep linear network, trained full-batch with MSE from small initialization.
- Optimizers: SGD, Muon-like Newton-Schulz orthogonalized momentum, and exact SVD spectral GD.
- Measurement: empirical train-set NTK `K = J J^T` at scheduled steps. Target alignment is `<K, yy^T> / (||K||_F ||yy^T||_F)`.
- Silent-alignment timing indices:
  - `alignment gain by 5% loss drop`: fraction of the run's maximum alignment gain already present when loss first falls by 5%.
  - `loss drop by 90% alignment gain`: fraction of total loss reduction already spent when the run first reaches 90% of its maximum alignment gain.

## Selected Learning Rates
| optimizer | lr |
| --- | ---: |
{lr_rows}

## Results
| optimizer | runs | reached 5% loss drop | final loss | initial align | max align | align gain by 5% loss drop | loss drop by 90% align gain | step to 90% align gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{rows}

## Interpretation
The strongest silent-alignment signature is high alignment gain by the first 5% loss drop together with low loss drop at 90% alignment gain. On this random-label synthetic task, the metric should be read as a mechanistic probe rather than evidence of useful feature learning: labels contain no generalizable structure, so alignment means the empirical NTK is rotating toward memorization directions.

## Artifacts
- Raw NTK metrics: `ntk_metrics.csv`
- Per-run summaries: `run_summaries.csv`
- Optimizer aggregate summary: `optimizer_silent_alignment_summary.csv`
- Mean curves: `mean_ntk_metrics.csv`
- Plots: `plots/alignment_vs_loss.html`, `plots/kernel_norm_growth.html`, `plots/kernel_shape_to_final.html`, `plots/silent_alignment_indices.html`
"""
    (out / "silent_alignment_report.md").write_text(text)


def run_all(cfg: ExperimentConfig) -> None:
    out = ensure_dir(cfg.artifact_dir)
    if cfg.clean and out.exists():
        shutil.rmtree(out)
        out = ensure_dir(cfg.artifact_dir)
    ensure_dir(out / "runs")
    device = torch.device(cfg.device if cfg.device == "cuda" and torch.cuda.is_available() else "cpu")
    measure_steps = set(parse_measure_steps(cfg.measure_steps, cfg.steps))

    lrs = tune_lrs(cfg, out, device)
    all_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for optimizer, lr in lrs.items():
        for seed in range(cfg.seed, cfg.seed + cfg.runs):
            print(f"run optimizer={optimizer} seed={seed} lr={lr:g}", flush=True)
            rows, summary = run_one(cfg, out, optimizer, lr, seed, device, measure_steps)
            all_rows.extend(rows)
            summaries.append(summary)
    write_csv(out / "ntk_metrics.csv", all_rows)
    write_csv(out / "run_summaries.csv", summaries)
    analyze_and_plot(out)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Measure silent-alignment dynamics for SGD, Muon, and spectral GD.")
    parser.add_argument("--artifact-dir", default=ExperimentConfig.artifact_dir)
    parser.add_argument("--seed", type=int, default=ExperimentConfig.seed)
    parser.add_argument("--runs", type=int, default=ExperimentConfig.runs)
    parser.add_argument("--data-seed", type=int, default=ExperimentConfig.data_seed)
    parser.add_argument("--pilot-seeds", type=int, default=ExperimentConfig.pilot_seeds)
    parser.add_argument("--steps", type=int, default=ExperimentConfig.steps)
    parser.add_argument("--n-points", type=int, default=ExperimentConfig.n_points)
    parser.add_argument("--input-dim", type=int, default=ExperimentConfig.input_dim)
    parser.add_argument("--hidden-dim", type=int, default=ExperimentConfig.hidden_dim)
    parser.add_argument("--depth", type=int, default=ExperimentConfig.depth)
    parser.add_argument("--init-scale", type=float, default=ExperimentConfig.init_scale)
    parser.add_argument("--measure-steps", default=ExperimentConfig.measure_steps)
    parser.add_argument("--device", default=ExperimentConfig.device, choices=["cpu", "cuda"])
    parser.add_argument("--clean", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    cfg = ExperimentConfig(**vars(args))
    run_all(cfg)


if __name__ == "__main__":
    main()
