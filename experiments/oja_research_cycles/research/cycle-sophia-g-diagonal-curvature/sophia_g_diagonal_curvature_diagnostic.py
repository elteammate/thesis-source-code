#!/usr/bin/env python3
"""C62 Sophia-G diagonal curvature diagnostic.

No-training diagnostic for diagonal Hessian/Gauss-Newton-style denominator
stability before admitting any Sophia-G/Sophia-H proxy optimizer training.
Local curvature estimates are proxy semantics, not official Sophia code.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import resource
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


SCHEMA = "ml-pytorch-experiment-v1"
TASKS = ("sklearn_digits", "fashion_mnist")
EPS = 1e-12


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def json_safe(value: object) -> object:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


class JsonlLogger:
    def __init__(self, path: Path, run_id: str) -> None:
        self.path = path
        self.run_id = run_id
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, event: str, phase: str, step: int, status: str, **payload: object) -> None:
        row = {
            "schema": SCHEMA,
            "run_id": self.run_id,
            "timestamp": utc_now(),
            "event": event,
            "phase": phase,
            "step": int(step),
            "epoch": payload.pop("epoch", None),
            "status": status,
        }
        row.update(payload)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(json_safe(row), sort_keys=True, allow_nan=False) + "\n")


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


class TinyCNN(nn.Module):
    def __init__(self, classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.head = nn.Linear(16 * 4 * 4, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x.view(x.shape[0], 1, 28, 28)).flatten(1))


@dataclass(frozen=True)
class TaskData:
    name: str
    architecture: str
    in_dim: int
    hidden: int
    x_train: torch.Tensor
    y_train: torch.Tensor
    source: str


@dataclass(frozen=True)
class Config:
    tasks: tuple[str, ...]
    seed: int
    num_batches: int
    batch_size: int
    digits_train_size: int
    image_train_size: int
    beta1: float
    beta2: float
    sophia_rho: float
    stale_cadences: tuple[int, ...]
    hutchinson_samples: int
    device: str
    torch_threads: int
    output_dir: Path
    report_path: Path
    run_id: str
    include_image: bool


def parse_csv_ints(text: str) -> tuple[int, ...]:
    vals = tuple(int(part.strip()) for part in text.split(",") if part.strip())
    if not vals:
        raise ValueError("expected at least one integer")
    return vals


def parse_csv_tasks(text: str) -> tuple[str, ...]:
    vals = tuple(part.strip() for part in text.split(",") if part.strip())
    unknown = sorted(set(vals) - set(TASKS))
    if unknown:
        raise ValueError(f"unknown tasks: {unknown}")
    return vals


def set_deterministic(seed: int, torch_threads: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(torch_threads)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False


def finite_mean(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.mean(vals)) if vals else float("nan")


def finite_std(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.std(vals)) if vals else float("nan")


def percentile(values: torch.Tensor, q: float) -> float:
    if values.numel() == 0:
        return float("nan")
    return float(torch.quantile(values.detach().float().flatten().cpu(), q).item())


def pearson(x: torch.Tensor, y: torch.Tensor) -> float:
    x = x.detach().float().flatten()
    y = y.detach().float().flatten()
    mask = torch.isfinite(x) & torch.isfinite(y)
    x = x[mask]
    y = y[mask]
    if x.numel() < 2:
        return float("nan")
    x = x - x.mean()
    y = y - y.mean()
    denom = x.norm() * y.norm()
    if float(denom.item()) <= EPS:
        return float("nan")
    return float((x @ y / denom).item())


def image_to_tensor(image: object) -> torch.Tensor:
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[..., 0]
    return torch.from_numpy(arr).div(255.0)


def load_digits_task(seed: int, cfg: Config) -> TaskData:
    digits = load_digits()
    x = torch.tensor(digits.images, dtype=torch.float32).div_(16.0)
    y = torch.tensor(digits.target, dtype=torch.long)
    train_n = min(cfg.digits_train_size, len(y) - 1)
    train_idx, _ = train_test_split(np.arange(len(y)), train_size=train_n, stratify=y.numpy(), random_state=seed)
    return TaskData("sklearn_digits", "tiny_mlp", 64, 96, x[train_idx], y[train_idx], "sklearn.datasets.load_digits")


def load_fashion_task(seed: int, cfg: Config) -> TaskData:
    from datasets import load_from_disk

    path = Path("/data/vision/fashion_mnist")
    ds = load_from_disk(str(path))
    train_ds = ds["train"]
    rng = np.random.default_rng(seed + 17_017)
    train_idx = rng.choice(len(train_ds), size=min(cfg.image_train_size, len(train_ds)), replace=False)
    x_train = torch.stack([image_to_tensor(train_ds[int(i)]["image"]) for i in train_idx])
    y_train = torch.tensor([int(train_ds[int(i)]["label"]) for i in train_idx], dtype=torch.long)
    return TaskData("fashion_mnist", "tiny_cnn", 28 * 28, 128, x_train, y_train, f"datasets.load_from_disk({path})")


def load_task(task_name: str, seed: int, cfg: Config) -> TaskData:
    if task_name == "sklearn_digits":
        return load_digits_task(seed, cfg)
    if task_name == "fashion_mnist":
        return load_fashion_task(seed, cfg)
    raise ValueError(task_name)


def make_model(task: TaskData, device: torch.device) -> nn.Module:
    if task.architecture == "tiny_cnn":
        return TinyCNN().to(device)
    return TinyMLP(task.in_dim, task.hidden).to(device)


def make_indices(num_examples: int, batch_size: int, seed: int, salt: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed * 1_000_003 + salt)
    return torch.randint(0, num_examples, (batch_size,), generator=gen)


def flatten_tensors(tensors: Iterable[torch.Tensor]) -> torch.Tensor:
    return torch.cat([t.reshape(-1) for t in tensors])


def param_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def curvature_diag_hutchinson(loss: torch.Tensor, params: list[nn.Parameter], samples: int) -> tuple[torch.Tensor, torch.Tensor, float]:
    grads = torch.autograd.grad(loss, params, create_graph=True, retain_graph=True)
    grad_flat = flatten_tensors(grads)
    diag_accum = torch.zeros_like(grad_flat)
    negative_fracs: list[float] = []
    for sample in range(samples):
        gen = torch.Generator(device="cpu").manual_seed(123_457 + sample)
        vec_parts = []
        for p in params:
            cpu = torch.randint(0, 2, p.shape, generator=gen, device="cpu", dtype=torch.int8)
            vec_parts.append(cpu.to(p.device, dtype=p.dtype).mul_(2).sub_(1))
        dot = sum((g * v).sum() for g, v in zip(grads, vec_parts))
        hvp = torch.autograd.grad(dot, params, retain_graph=True)
        hv_flat = flatten_tensors(hvp).detach()
        v_flat = flatten_tensors(vec_parts).detach()
        diag = hv_flat * v_flat
        diag_accum.add_(diag)
        negative_fracs.append(float(diag.lt(0).float().mean().item()))
    diag_est = diag_accum.div(max(samples, 1))
    return grad_flat.detach(), diag_est.detach(), finite_mean(negative_fracs)


def diagnostic_task(task: TaskData, cfg: Config, logger: JsonlLogger) -> tuple[list[dict[str, object]], dict[str, object]]:
    device = torch.device(cfg.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = make_model(task, device)
    params = [p for p in model.parameters() if p.requires_grad]
    x = task.x_train.to(device)
    y = task.y_train.to(device)
    n_params = param_count(model)
    adam_v = torch.zeros(n_params, device=device)
    sophia_h = torch.zeros(n_params, device=device)
    adam_m = torch.zeros(n_params, device=device)
    stale_h = {cadence: torch.zeros(n_params, device=device) for cadence in cfg.stale_cadences}
    last_h = {cadence: torch.zeros(n_params, device=device) for cadence in cfg.stale_cadences}
    adam_denoms: list[torch.Tensor] = []
    curv_denoms: list[torch.Tensor] = []
    rows: list[dict[str, object]] = []
    grad_only_times: list[float] = []
    curvature_times: list[float] = []
    for step in range(1, cfg.num_batches + 1):
        idx = make_indices(x.shape[0], cfg.batch_size, cfg.seed, step).to(device)
        model.zero_grad(set_to_none=True)
        t0 = time.perf_counter()
        loss_grad = F.cross_entropy(model(x[idx]), y[idx])
        grads_plain = torch.autograd.grad(loss_grad, params)
        grad_plain_flat = flatten_tensors(grads_plain).detach()
        grad_only_times.append(time.perf_counter() - t0)

        model.zero_grad(set_to_none=True)
        t1 = time.perf_counter()
        loss = F.cross_entropy(model(x[idx]), y[idx])
        grad_flat, hdiag_raw, neg_frac = curvature_diag_hutchinson(loss, params, cfg.hutchinson_samples)
        curvature_times.append(time.perf_counter() - t1)
        hdiag_abs = hdiag_raw.abs().clamp_min(EPS)
        adam_v.mul_(cfg.beta2).addcmul_(grad_flat, grad_flat, value=1.0 - cfg.beta2)
        sophia_h.mul_(cfg.beta2).add_(hdiag_abs, alpha=1.0 - cfg.beta2)
        adam_m.mul_(cfg.beta1).add_(grad_flat, alpha=1.0 - cfg.beta1)
        adam_bias = max(1.0 - cfg.beta2**step, EPS)
        m_bias = max(1.0 - cfg.beta1**step, EPS)
        adam_denom = (adam_v / adam_bias).sqrt().add(1e-8)
        curv_denom = sophia_h / adam_bias + 1e-8
        m_hat = adam_m / m_bias
        ratio = m_hat.abs() / (cfg.sophia_rho * curv_denom).clamp_min(EPS)
        ratio_clip_frac = float(ratio.gt(1.0).float().mean().item())
        ratio_clip_only_frac = float((m_hat.abs() / (cfg.sophia_rho * adam_denom).clamp_min(EPS)).gt(1.0).float().mean().item())
        corr = pearson(adam_denom.log(), curv_denom.log())
        adam_denoms.append(adam_denom.detach().cpu())
        curv_denoms.append(curv_denom.detach().cpu())
        stale_drifts: dict[str, float] = {}
        for cadence, state in stale_h.items():
            if step == 1 or (step - 1) % cadence == 0:
                state.copy_(sophia_h)
                last_h[cadence].copy_(curv_denom)
            stale_denom = state / adam_bias + 1e-8
            drift = (stale_denom - curv_denom).abs() / curv_denom.abs().clamp_min(EPS)
            stale_drifts[f"stale_drift_cadence_{cadence}"] = percentile(drift, 0.5)
        row = {
            "source": "C62",
            "task": task.name,
            "architecture": task.architecture,
            "step": step,
            "loss": float(loss.detach().item()),
            "grad_plain_match_l2": float((grad_plain_flat - grad_flat).norm().item()),
            "adam_denom_median": percentile(adam_denom, 0.5),
            "curvature_denom_median": percentile(curv_denom, 0.5),
            "raw_hessian_negative_frac": neg_frac,
            "log_denom_corr_adam_curv": corr,
            "ratio_clip_frac": ratio_clip_frac,
            "ratio_clip_only_no_curvature_frac": ratio_clip_only_frac,
            "grad_only_wall_sec": grad_only_times[-1],
            "curvature_wall_sec": curvature_times[-1],
            "equal_backward_cost_multiplier": curvature_times[-1] / max(grad_only_times[-1], EPS),
            "state_bytes_adamw": n_params * 2 * 4,
            "state_bytes_cautious_adamw": n_params * 2 * 4,
            "state_bytes_sophia_proxy": n_params * 2 * 4,
            "state_bytes_ratio_clip_only": n_params * 4,
            "transient_bytes_hvp_proxy": n_params * 4,
            "peak_gpu_mem_mb": float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0,
            "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        }
        row.update(stale_drifts)
        rows.append(row)
        logger.write("eval", "eval", step, "ok", metrics=row, config={"task": task.name, "device": cfg.device})
    adam_stack = torch.stack(adam_denoms)
    curv_stack = torch.stack(curv_denoms)
    adam_cv = adam_stack.std(dim=0) / adam_stack.mean(dim=0).abs().clamp_min(EPS)
    curv_cv = curv_stack.std(dim=0) / curv_stack.mean(dim=0).abs().clamp_min(EPS)
    stale_keys = [k for k in rows[0] if k.startswith("stale_drift_")] if rows else []
    summary = {
        "source": "C62",
        "task": task.name,
        "architecture": task.architecture,
        "num_batches": cfg.num_batches,
        "adam_denom_cv_median": percentile(adam_cv, 0.5),
        "adam_denom_cv_p90": percentile(adam_cv, 0.9),
        "curvature_denom_cv_median": percentile(curv_cv, 0.5),
        "curvature_denom_cv_p90": percentile(curv_cv, 0.9),
        "log_denom_corr_adam_curv_mean": finite_mean(float(r["log_denom_corr_adam_curv"]) for r in rows),
        "ratio_clip_frac_mean": finite_mean(float(r["ratio_clip_frac"]) for r in rows),
        "ratio_clip_only_no_curvature_frac_mean": finite_mean(float(r["ratio_clip_only_no_curvature_frac"]) for r in rows),
        "raw_hessian_negative_frac_mean": finite_mean(float(r["raw_hessian_negative_frac"]) for r in rows),
        "equal_backward_cost_multiplier_mean": finite_mean(float(r["equal_backward_cost_multiplier"]) for r in rows),
        "grad_only_wall_sec_mean": finite_mean(float(r["grad_only_wall_sec"]) for r in rows),
        "curvature_wall_sec_mean": finite_mean(float(r["curvature_wall_sec"]) for r in rows),
        "state_bytes_adamw": n_params * 2 * 4,
        "state_bytes_cautious_adamw": n_params * 2 * 4,
        "state_bytes_sophia_proxy": n_params * 2 * 4,
        "state_bytes_ratio_clip_only": n_params * 4,
        "transient_bytes_hvp_proxy": n_params * 4,
        "peak_gpu_mem_mb_max": max(float(r["peak_gpu_mem_mb"]) for r in rows) if rows else 0.0,
    }
    for key in stale_keys:
        summary[f"{key}_mean"] = finite_mean(float(r[key]) for r in rows)
    stable = summary["curvature_denom_cv_median"] <= 1.0 and summary["curvature_denom_cv_p90"] <= 3.0
    not_ratio_dominated = summary["ratio_clip_frac_mean"] <= 0.5
    stale_ok = all(float(summary[f"{key}_mean"]) <= 0.5 for key in stale_keys)
    finite_ok = all(math.isfinite(float(v)) for k, v in summary.items() if isinstance(v, (float, int)))
    summary["stable_enough"] = stable
    summary["not_ratio_clip_dominated"] = not_ratio_dominated
    summary["stale_curvature_ok"] = stale_ok
    summary["finite_ok"] = finite_ok
    summary["task_continue_ok"] = bool(stable and not_ratio_dominated and stale_ok and finite_ok)
    return rows, summary


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def write_report(path: Path, cfg: Config, command: str, task_summaries: list[dict[str, object]], artifacts: dict[str, str], decision: str, total_wall: float) -> None:
    lines = [
        "# C62 Sophia-G Diagonal Curvature Diagnostic",
        "",
        "## Summary",
        "",
        f"Decision: **{decision}**.",
        "This run performed the required no-training/tiny-batch diagnostic before any Sophia-G/Sophia-H proxy optimizer training.",
        "No optimizer training smoke was admitted unless curvature denominators were stable, not ratio-clipping dominated, and not too stale under cadence ablation.",
        "",
        "## Method",
        "",
        f"- Run ID: `{cfg.run_id}`",
        f"- Command: `{command}`",
        f"- Device: `{cfg.device}`; runtime: {total_wall:.2f} sec",
        f"- Tasks: {', '.join(cfg.tasks)}; seed: {cfg.seed}; batches: {cfg.num_batches}; batch size: {cfg.batch_size}",
        f"- Hessian/Gauss-Newton proxy: Hutchinson diagonal Hessian estimate with `{cfg.hutchinson_samples}` sample(s), absolute-value clamped into a Sophia-style curvature EMA.",
        f"- Sophia ratio clip rho: `{cfg.sophia_rho}`; stale cadences: `{','.join(map(str, cfg.stale_cadences))}`.",
        "- Control context: AdamW RMS denominator, exact C-AdamW state-byte context, Sophia-G/H proxy labels, ratio-clipping-only no-curvature activation, stale-curvature cadence drift, equal-backward/equal-wall timing.",
        "",
        "## Diagnostics",
        "",
        "| task | curv CV median | curv CV p90 | Adam CV median | log corr | ratio clip | ratio-only clip | stale drift c2 | cost x | negative hdiag | continue |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in task_summaries:
        lines.append(
            "| {task} | {curv_cv:.3f} | {curv_p90:.3f} | {adam_cv:.3f} | {corr:.3f} | {clip:.3f} | {clip_only:.3f} | {stale:.3f} | {cost:.2f} | {neg:.3f} | {cont} |".format(
                task=row["task"],
                curv_cv=float(row["curvature_denom_cv_median"]),
                curv_p90=float(row["curvature_denom_cv_p90"]),
                adam_cv=float(row["adam_denom_cv_median"]),
                corr=float(row["log_denom_corr_adam_curv_mean"]),
                clip=float(row["ratio_clip_frac_mean"]),
                clip_only=float(row["ratio_clip_only_no_curvature_frac_mean"]),
                stale=float(row.get("stale_drift_cadence_2_mean", float("nan"))),
                cost=float(row["equal_backward_cost_multiplier_mean"]),
                neg=float(row["raw_hessian_negative_frac_mean"]),
                cont=row["task_continue_ok"],
            )
        )
    lines += [
        "",
        "## State And Transient Bytes",
        "",
        "| task | AdamW state | C-AdamW state | Sophia proxy state | ratio-clip-only state | HVP transient | peak GPU MB |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in task_summaries:
        lines.append(
            f"| {row['task']} | {row['state_bytes_adamw']} | {row['state_bytes_cautious_adamw']} | {row['state_bytes_sophia_proxy']} | {row['state_bytes_ratio_clip_only']} | {row['transient_bytes_hvp_proxy']} | {float(row['peak_gpu_mem_mb_max']):.2f} |"
        )
    lines += ["", "## Artifacts", ""]
    for name, artifact_path in artifacts.items():
        lines.append(f"- `{name}`: `{artifact_path}`")
    lines += [
        "",
        "## Recommendation",
        "",
    ]
    if decision.startswith("continue"):
        lines.append("A tiny optimizer smoke may be admitted, but only as a proxy and with ratio-clipping-only and stale-cadence controls retained.")
    else:
        lines.append("Do not admit Sophia-G/Sophia-H proxy optimizer training from this diagnostic. The curvature denominator failed the pre-training gate.")
    lines += [
        "",
        "## Limitations",
        "",
        "- Hutchinson diagonal Hessian is a local proxy, not exact Sophia-G/Sophia-H code.",
        "- The diagnostic uses a randomly initialized tiny model and cached small tasks; it tests denominator behavior, not optimizer quality.",
        "- Equal-backward accounting is wall-clock timing in this process, not a profiler-level FLOP count.",
        "- If only sklearn_digits was run, image-task curvature behavior remains untested by design.",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(cfg: Config, command: str) -> dict[str, object]:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    logger = JsonlLogger(cfg.output_dir / "events.jsonl", cfg.run_id)
    logger.write("run_start", "setup", 0, "starting", config={"tasks": cfg.tasks, "seed": cfg.seed, "device": cfg.device}, message="C62 Sophia-G diagonal curvature diagnostic starting")
    started = time.perf_counter()
    all_rows: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []
    for task_name in cfg.tasks:
        set_deterministic(cfg.seed, cfg.torch_threads)
        task = load_task(task_name, cfg.seed, cfg)
        rows, summary = diagnostic_task(task, cfg, logger)
        all_rows.extend(rows)
        summaries.append(summary)
    decision = "continue_to_optimizer_smoke" if summaries and all(bool(s["task_continue_ok"]) for s in summaries) else "stop_before_training"
    total_wall = time.perf_counter() - started
    artifacts = {
        "batch_diagnostics": str(cfg.output_dir / "batch_diagnostics.csv"),
        "summary_csv": str(cfg.output_dir / "curvature_summary.csv"),
        "summary_json": str(cfg.output_dir / "summary.json"),
        "events": str(cfg.output_dir / "events.jsonl"),
        "report": str(cfg.report_path),
    }
    write_csv(Path(artifacts["batch_diagnostics"]), all_rows)
    write_csv(Path(artifacts["summary_csv"]), summaries)
    payload = {"run_id": cfg.run_id, "decision": decision, "tasks": cfg.tasks, "seed": cfg.seed, "command": command, "artifacts": artifacts, "task_summaries": summaries, "total_wall_sec": total_wall}
    Path(artifacts["summary_json"]).write_text(json.dumps(json_safe(payload), indent=2, sort_keys=True), encoding="utf-8")
    write_report(cfg.report_path, cfg, command, summaries, artifacts, decision, total_wall)
    logger.write("run_end", "done", 0, "completed", metrics={"total_wall_sec": total_wall, "decision": decision}, artifacts=artifacts)
    return payload


def default_run_id() -> str:
    return f"C62_sophia_g_diagonal_curvature_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_diagnostic"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", default="sklearn_digits")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-batches", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--digits-train-size", type=int, default=1200)
    parser.add_argument("--image-train-size", type=int, default=1024)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--sophia-rho", type=float, default=0.04)
    parser.add_argument("--stale-cadences", default="2,4")
    parser.add_argument("--hutchinson-samples", type=int, default=1)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--report-path", type=Path, default=Path("/workspace/reports/C62_sophia_g_diagonal_curvature.md"))
    parser.add_argument("--run-id", default="")
    args = parser.parse_args(argv)
    run_id = args.run_id or default_run_id()
    output_dir = args.output_dir or Path("/workspace/research/cycle-sophia-g-diagonal-curvature/artifacts") / run_id
    cfg = Config(
        tasks=parse_csv_tasks(args.tasks),
        seed=args.seed,
        num_batches=args.num_batches,
        batch_size=args.batch_size,
        digits_train_size=args.digits_train_size,
        image_train_size=args.image_train_size,
        beta1=args.beta1,
        beta2=args.beta2,
        sophia_rho=args.sophia_rho,
        stale_cadences=parse_csv_ints(args.stale_cadences),
        hutchinson_samples=args.hutchinson_samples,
        device=args.device,
        torch_threads=args.torch_threads,
        output_dir=output_dir,
        report_path=args.report_path,
        run_id=run_id,
        include_image="fashion_mnist" in parse_csv_tasks(args.tasks),
    )
    command = "uv run python " + " ".join(shlex.quote(part) for part in [str(Path(__file__)), *sys.argv[1:]])
    print(json.dumps(json_safe(run(cfg, command)), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
