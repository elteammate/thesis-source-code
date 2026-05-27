#!/usr/bin/env python3
"""C29 Oja/covariance regime taxonomy.

Builds a small task/seed classification dataset from read-only historical
optimizer outcomes, recreates C15-style cheap gradient features, adds short
Oja/covariance logging features, and evaluates whether those logging features
improve held-out risk classification enough to justify promotion.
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
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, LeaveOneOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.nn.utils import parameters_to_vector


SCHEMA = "ml-pytorch-experiment-v1"
EPS = 1.0e-12
ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.999
ADAM_EPS = 1.0e-8
TASKS = ("sklearn_digits", "mnist", "fashion_mnist")

C15_CELLS = Path(
    "/workspace/research/cycle-first-moment-utility-diagnostic/artifacts/"
    "C15_first_moment_utility_diagnostic_20260501T000600Z/"
    "C15_first_moment_utility_diagnostic_20260501T000600Z_cells.csv"
)
C18B_SEED = Path(
    "/workspace/research/cycle-memory-efficient-state-pareto/artifacts/"
    "C18b_pareto_confirmation_20260501T000000Z/"
    "C18b_pareto_confirmation_20260501T000000Z_seed.csv"
)
C24_NOISE = Path(
    "/workspace/research/cycle-gradient-noise-schedule-probe/"
    "C24_gradient_noise_20260501T_online_exact_budget/noise_estimates.csv"
)
C27_TRACE = Path(
    "/workspace/research/cycle-replayable-optimizer-stress/artifacts/"
    "C27_replayable_optimizer_stress_20260501T000000Z/trace_summaries.csv"
)
C2_CALIBRATION = Path(
    "/workspace/research/cycle-oja-optimizer-probes/"
    "C2_broader_trace_calibration_sweep_20260501T023408Z_metrics.json"
)
C12_SUMMARY = Path(
    "/workspace/research/cycle-vonly-adamw-audit/artifacts/"
    "C12_vonly_adamw_audit_20260501T033500Z/"
    "C12_vonly_adamw_audit_20260501T033500Z_summary.json"
)
C19_REPORT = Path("/workspace/reports/C19_sign_lion_one_state_audit.md")

MEMORY_EFFICIENT_OPTIMIZERS = {
    "vonly_adamw",
    "adafactor_factored_v_proxy",
    "quantized_v_proxy",
    "nesterov",
    "sgd_momentum",
    "lion_sign_proxy",
}

CHEAP_FEATURES = [
    "grad_cosine_adjacent_mean",
    "grad_cosine_adjacent_std",
    "sign_persistence_mean",
    "grad_norm_cv",
    "batch_noise_proxy",
    "mean_grad_norm_ratio",
    "adamw_vonly_update_cosine_mean",
    "adamw_update_cosine_to_grad_mean",
    "vonly_update_cosine_to_grad_mean",
    "matrix_top_energy_mean",
    "matrix_stable_rank_mean",
    "matrix_effective_rank_mean",
]
EARLY_FEATURES = [
    "stat_loss_initial",
    "stat_loss_final",
    "stat_loss_delta",
    "stat_loss_slope",
    "adamw_best_initial_loss",
    "adamw_best_early_loss_auc",
    "adamw_best_full_loss_auc",
    "adamw_best_early_minus_initial",
]
OJA_FEATURES = [
    "cov_top1_energy",
    "cov_topk_energy",
    "cov_residual_fraction",
    "cov_stable_rank",
    "cov_effective_rank",
    "cov_eigengap_1_2",
    "cov_eigengap_k_tail",
    "current_grad_topk_energy",
    "centered_cov_topk_energy",
    "centered_cov_effective_rank",
    "oja_topk_captured_energy",
    "oja_residual_fraction",
    "oja_svd_overlap",
    "oja_current_grad_energy",
    "oja_final_basis_drift",
]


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
        self.path.write_text("", encoding="utf-8")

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


@dataclass(frozen=True)
class TaskData:
    name: str
    in_dim: int
    hidden: int
    x_train: torch.Tensor
    y_train: torch.Tensor
    source: str


@dataclass(frozen=True)
class Config:
    run_id: str
    tasks: tuple[str, ...]
    seeds: tuple[int, ...]
    stat_steps: int
    batch_size: int
    rank: int
    oja_lr: float
    digits_train_size: int
    image_train_size: int
    torch_threads: int
    output_dir: Path
    report_path: Path
    skip_trace: bool


def parse_csv_ints(text: str) -> tuple[int, ...]:
    vals = tuple(int(part.strip()) for part in text.split(",") if part.strip())
    if not vals:
        raise ValueError("at least one seed is required")
    return vals


def parse_csv_strings(text: str) -> tuple[str, ...]:
    vals = tuple(part.strip() for part in text.split(",") if part.strip())
    unknown = sorted(set(vals) - set(TASKS))
    if unknown:
        raise ValueError(f"unknown tasks: {unknown}")
    return vals


def set_deterministic(seed: int, torch_threads: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(torch_threads)
    torch.use_deterministic_algorithms(True)


def finite_mean(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.mean(vals)) if vals else float("nan")


def finite_std(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.std(vals)) if vals else float("nan")


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    aa = a.detach().reshape(-1).float()
    bb = b.detach().reshape(-1).float()
    denom = torch.linalg.vector_norm(aa) * torch.linalg.vector_norm(bb)
    if float(denom.item()) <= EPS:
        return float("nan")
    return float(torch.dot(aa, bb).div(denom).item())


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
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def image_to_tensor(image: object) -> torch.Tensor:
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[..., 0]
    return torch.from_numpy(arr).div(255.0)


def load_digits_task(seed: int, cfg: Config) -> TaskData:
    from sklearn.model_selection import train_test_split

    digits = load_digits()
    x = torch.tensor(digits.images, dtype=torch.float32).div_(16.0)
    y = torch.tensor(digits.target, dtype=torch.long)
    all_idx = np.arange(len(y))
    eval_n = min(360, max(1, len(y) // 5))
    train_n = min(cfg.digits_train_size, len(y) - eval_n)
    train_idx, _ = train_test_split(
        all_idx,
        train_size=train_n,
        test_size=eval_n,
        stratify=y.numpy(),
        random_state=seed,
    )
    return TaskData(
        name="sklearn_digits",
        in_dim=64,
        hidden=96,
        x_train=x[train_idx],
        y_train=y[train_idx],
        source="sklearn.datasets.load_digits",
    )


def load_hf_image_task(name: str, path: Path, seed: int, cfg: Config) -> TaskData:
    from datasets import load_from_disk

    ds = load_from_disk(str(path))
    train_ds = ds["train"]
    rng = np.random.default_rng(seed + (13_003 if name == "mnist" else 17_017))
    train_n = min(cfg.image_train_size, len(train_ds))
    train_idx = rng.choice(len(train_ds), size=train_n, replace=False)
    x_train = torch.stack([image_to_tensor(train_ds[int(i)]["image"]) for i in train_idx])
    y_train = torch.tensor([int(train_ds[int(i)]["label"]) for i in train_idx], dtype=torch.long)
    return TaskData(
        name=name,
        in_dim=28 * 28,
        hidden=128,
        x_train=x_train,
        y_train=y_train,
        source=f"datasets.load_from_disk({path})",
    )


def load_task(task_name: str, seed: int, cfg: Config) -> TaskData:
    if task_name == "sklearn_digits":
        return load_digits_task(seed, cfg)
    if task_name == "mnist":
        return load_hf_image_task("mnist", Path("/data/vision/mnist"), seed, cfg)
    if task_name == "fashion_mnist":
        return load_hf_image_task("fashion_mnist", Path("/data/vision/fashion_mnist"), seed, cfg)
    raise ValueError(f"unknown task: {task_name}")


def make_batches(num_examples: int, steps: int, batch_size: int, seed: int, salt: int) -> list[torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed + salt)
    return [torch.randint(0, num_examples, (batch_size,), generator=gen) for _ in range(steps)]


def grad_vector(model: nn.Module) -> torch.Tensor:
    grads = [torch.zeros_like(p) if p.grad is None else p.grad.detach() for p in model.parameters()]
    return parameters_to_vector(grads).detach().clone()


def matrix_grad_spectrum_stats(model: nn.Module) -> tuple[float, float, float]:
    top_energies: list[float] = []
    stable_ranks: list[float] = []
    effective_ranks: list[float] = []
    for p in model.parameters():
        if p.grad is None or p.grad.ndim < 2:
            continue
        g = p.grad.detach().float()
        try:
            s = torch.linalg.svdvals(g)
        except RuntimeError:
            continue
        energy = s.square()
        total = float(energy.sum().item())
        if total <= EPS or not math.isfinite(total):
            continue
        p_energy = energy / total
        top = float(p_energy.max().item())
        entropy = float((-(p_energy * p_energy.clamp_min(EPS).log()).sum()).item())
        top_energies.append(top)
        stable_ranks.append(1.0 / max(top, EPS))
        effective_ranks.append(float(math.exp(entropy)))
    return finite_mean(top_energies), finite_mean(stable_ranks), finite_mean(effective_ranks)


def covariance_stats(grads: list[torch.Tensor], rank: int, oja_lr: float, seed: int) -> dict[str, float]:
    if not grads:
        return {name: float("nan") for name in OJA_FEATURES}

    g = torch.stack([x.float() for x in grads])
    steps, dim = g.shape
    k = min(rank, steps, dim)
    gram = g @ g.T / max(steps, 1)
    evals, evecs = torch.linalg.eigh(gram)
    order = torch.argsort(evals, descending=True)
    evals = evals[order].clamp_min(0.0)
    evecs = evecs[:, order]
    total = float(evals.sum().item())
    top1 = float(evals[0].item() / max(total, EPS)) if len(evals) else float("nan")
    topk = float(evals[:k].sum().item() / max(total, EPS)) if k else float("nan")
    probs = (evals / max(total, EPS)).clamp_min(EPS)
    effective = float(torch.exp(-(probs * probs.log()).sum()).item())
    stable = float(total / max(float(evals[0].item()), EPS)) if len(evals) else float("nan")
    eigengap_1_2 = float(evals[0].item() / max(float(evals[1].item()), EPS)) if len(evals) > 1 else float("nan")
    eigengap_k_tail = float(evals[k - 1].item() / max(float(evals[k].item()), EPS)) if k < len(evals) else float("nan")

    top_evecs = evecs[:, :k]
    denom = torch.sqrt((evals[:k] * steps).clamp_min(EPS)).view(1, -1)
    exact_basis = g.T @ top_evecs / denom
    exact_basis, _ = torch.linalg.qr(exact_basis, mode="reduced")
    current = g[-1]
    current_energy = float((current @ exact_basis).square().sum().div(current.square().sum().clamp_min(EPS)).item())

    centered = g - g.mean(dim=0, keepdim=True)
    cgram = centered @ centered.T / max(steps, 1)
    cevals = torch.linalg.eigvalsh(cgram).clamp_min(0.0).flip(0)
    ctotal = float(cevals.sum().item())
    ctopk = float(cevals[:k].sum().item() / max(ctotal, EPS)) if k else float("nan")
    cprobs = (cevals / max(ctotal, EPS)).clamp_min(EPS)
    ceffective = float(torch.exp(-(cprobs * cprobs.log()).sum()).item())

    gen = torch.Generator(device="cpu").manual_seed(seed + 91_337)
    q = torch.randn(dim, k, generator=gen, dtype=torch.float32)
    q, _ = torch.linalg.qr(q, mode="reduced")
    initial_q = q.clone()
    for t, grad in enumerate(g, start=1):
        norm = torch.linalg.vector_norm(grad).clamp_min(EPS)
        x = grad / norm
        y = q.T @ x
        residual = x - q @ y
        q = q + (oja_lr / math.sqrt(t)) * residual.view(-1, 1) @ y.view(1, -1)
        q, _ = torch.linalg.qr(q, mode="reduced")

    projected = g @ q
    cov_q_energy = float(projected.square().sum().div(max(steps, 1)).div(max(total, EPS)).item())
    overlap = float(torch.linalg.matrix_norm(q.T @ exact_basis, ord="fro").square().div(max(k, 1)).item())
    oja_current = float((current @ q).square().sum().div(current.square().sum().clamp_min(EPS)).item())
    basis_drift = 1.0 - float(torch.linalg.matrix_norm(q.T @ initial_q, ord="fro").square().div(max(k, 1)).item())

    return {
        "cov_top1_energy": top1,
        "cov_topk_energy": topk,
        "cov_residual_fraction": 1.0 - topk,
        "cov_stable_rank": stable,
        "cov_effective_rank": effective,
        "cov_eigengap_1_2": eigengap_1_2,
        "cov_eigengap_k_tail": eigengap_k_tail,
        "current_grad_topk_energy": current_energy,
        "centered_cov_topk_energy": ctopk,
        "centered_cov_effective_rank": ceffective,
        "oja_topk_captured_energy": cov_q_energy,
        "oja_residual_fraction": 1.0 - cov_q_energy,
        "oja_svd_overlap": overlap,
        "oja_current_grad_energy": oja_current,
        "oja_final_basis_drift": basis_drift,
    }


def collect_trace_features(task_name: str, seed: int, cfg: Config) -> dict[str, object]:
    set_deterministic(seed, cfg.torch_threads)
    task = load_task(task_name, seed, cfg)
    model = TinyMLP(task.in_dim, task.hidden)
    x_train = task.x_train
    y_train = task.y_train
    batches = make_batches(x_train.shape[0], cfg.stat_steps, cfg.batch_size, seed, 29_123)
    grads: list[torch.Tensor] = []
    losses: list[float] = []
    matrix_top: list[float] = []
    matrix_stable: list[float] = []
    matrix_effective: list[float] = []
    started = time.perf_counter()

    for idx_cpu in batches:
        model.zero_grad(set_to_none=True)
        model.train()
        loss = F.cross_entropy(model(x_train[idx_cpu]), y_train[idx_cpu])
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite loss for {task_name} seed {seed}: {float(loss.item())}")
        loss.backward()
        grads.append(grad_vector(model).cpu())
        losses.append(float(loss.item()))
        top, stable, effective = matrix_grad_spectrum_stats(model)
        matrix_top.append(top)
        matrix_stable.append(stable)
        matrix_effective.append(effective)

    grad_norms = [float(torch.linalg.vector_norm(g).item()) for g in grads]
    adjacent_cos = [cosine(a, b) for a, b in zip(grads[:-1], grads[1:])]
    sign_persistence: list[float] = []
    for a, b in zip(grads[:-1], grads[1:]):
        aa = torch.sign(a)
        bb = torch.sign(b)
        active = (aa != 0) | (bb != 0)
        if int(active.sum().item()) > 0:
            sign_persistence.append(float((aa[active] == bb[active]).float().mean().item()))

    g_stack = torch.stack(grads).float()
    g_mean = g_stack.mean(dim=0)
    mean_norm = float(torch.linalg.vector_norm(g_mean).item())
    noise_proxy = float(torch.linalg.vector_norm(g_stack - g_mean, dim=1).mean().div(max(mean_norm, EPS)).item())
    mean_grad_norm_ratio = mean_norm / max(finite_mean(grad_norms), EPS)

    m = torch.zeros_like(grads[0])
    v = torch.zeros_like(grads[0])
    update_cos: list[float] = []
    adamw_grad_cos: list[float] = []
    vonly_grad_cos: list[float] = []
    for step, grad in enumerate(grads, start=1):
        m.mul_(ADAM_BETA1).add_(grad, alpha=1.0 - ADAM_BETA1)
        v.mul_(ADAM_BETA2).addcmul_(grad, grad, value=1.0 - ADAM_BETA2)
        m_hat = m / max(1.0 - ADAM_BETA1**step, EPS)
        v_hat = v / max(1.0 - ADAM_BETA2**step, EPS)
        denom = v_hat.sqrt().add(ADAM_EPS)
        adam_dir = m_hat / denom
        vonly_dir = grad / denom
        update_cos.append(cosine(adam_dir, vonly_dir))
        adamw_grad_cos.append(cosine(adam_dir, grad))
        vonly_grad_cos.append(cosine(vonly_dir, grad))

    norm_mean = finite_mean(grad_norms)
    cov = covariance_stats(grads, cfg.rank, cfg.oja_lr, seed)
    wall = time.perf_counter() - started
    stat_delta = losses[-1] - losses[0]
    row: dict[str, object] = {
        "task": task_name,
        "seed": seed,
        "source": task.source,
        "stat_steps": len(grads),
        "stat_loss_initial": losses[0],
        "stat_loss_final": losses[-1],
        "stat_loss_delta": stat_delta,
        "stat_loss_slope": stat_delta / max(len(losses) - 1, 1),
        "grad_cosine_adjacent_mean": finite_mean(adjacent_cos),
        "grad_cosine_adjacent_std": finite_std(adjacent_cos),
        "sign_persistence_mean": finite_mean(sign_persistence),
        "grad_norm_mean": norm_mean,
        "grad_norm_std": finite_std(grad_norms),
        "grad_norm_cv": finite_std(grad_norms) / max(norm_mean, EPS),
        "batch_noise_proxy": noise_proxy,
        "mean_grad_norm_ratio": mean_grad_norm_ratio,
        "adamw_vonly_update_cosine_mean": finite_mean(update_cos),
        "adamw_update_cosine_to_grad_mean": finite_mean(adamw_grad_cos),
        "vonly_update_cosine_to_grad_mean": finite_mean(vonly_grad_cos),
        "matrix_top_energy_mean": finite_mean(matrix_top),
        "matrix_stable_rank_mean": finite_mean(matrix_stable),
        "matrix_effective_rank_mean": finite_mean(matrix_effective),
        "trace_wall_time_sec": wall,
        "param_elements": int(grads[0].numel()),
    }
    row.update(cov)
    return row


def build_labels(c18b_seed: Path, tasks: tuple[str, ...], seeds: tuple[int, ...]) -> pd.DataFrame:
    seed_df = pd.read_csv(c18b_seed)
    rows: list[dict[str, object]] = []
    for (task, seed), group in seed_df.groupby(["task", "seed"], sort=True):
        if task not in tasks or int(seed) not in seeds:
            continue
        adam_rows = group[group["optimizer"] == "adamw"]
        if adam_rows.empty:
            continue
        adam = adam_rows.sort_values("final_loss", kind="mergesort").iloc[0]
        candidates = group[group["optimizer"].isin(MEMORY_EFFICIENT_OPTIMIZERS)].copy()
        if candidates.empty:
            continue
        candidates["loss_gap_vs_adamw"] = (candidates["final_loss"] - adam["final_loss"]) / max(adam["final_loss"], EPS)
        candidates["acc_gap_vs_adamw"] = candidates["final_acc"] - adam["final_acc"]
        candidates["quality_match"] = (candidates["loss_gap_vs_adamw"] <= 0.03) & (
            candidates["acc_gap_vs_adamw"] >= -0.005
        )
        best_loss = candidates.sort_values("loss_gap_vs_adamw", kind="mergesort").iloc[0]
        best_acc = candidates.sort_values("acc_gap_vs_adamw", ascending=False, kind="mergesort").iloc[0]
        rows.append(
            {
                "task": task,
                "seed": int(seed),
                "risk_label": int(not bool(candidates["quality_match"].any())),
                "label_rule": (
                    "risk=1 when no non-AdamW memory-efficient/one-state candidate in C18b "
                    "has final loss within 3% of tuned AdamW and final accuracy no more than 0.5 pp lower"
                ),
                "adamw_best_lr": float(adam["lr"]),
                "adamw_best_initial_loss": float(adam["initial_loss"]),
                "adamw_best_early_loss_auc": float(adam["early_loss_auc"]),
                "adamw_best_full_loss_auc": float(adam["full_loss_auc"]),
                "adamw_best_final_loss": float(adam["final_loss"]),
                "adamw_best_final_acc": float(adam["final_acc"]),
                "adamw_best_early_minus_initial": float(adam["early_loss_auc"] - adam["initial_loss"]),
                "best_mem_loss_optimizer": str(best_loss["optimizer"]),
                "best_mem_loss_gap": float(best_loss["loss_gap_vs_adamw"]),
                "best_mem_acc_optimizer": str(best_acc["optimizer"]),
                "best_mem_acc_gap": float(best_acc["acc_gap_vs_adamw"]),
                "any_mem_quality_match": bool(candidates["quality_match"].any()),
            }
        )
    return pd.DataFrame(rows).sort_values(["task", "seed"], kind="mergesort").reset_index(drop=True)


def add_historical_overlaps(dataset: pd.DataFrame) -> pd.DataFrame:
    out = dataset.copy()
    if C15_CELLS.exists():
        c15 = pd.read_csv(C15_CELLS)
        cols = ["task", "seed", "first_moment_useful_label", "relative_loss_gap_vonly_minus_adamw"]
        out = out.merge(c15[cols], how="left", on=["task", "seed"])
    if C24_NOISE.exists():
        c24 = pd.read_csv(C24_NOISE)
        cols = ["task", "seed", "noise_scale_median", "noise_to_signal_mean", "chosen_policy"]
        out = out.merge(c24[cols], how="left", on=["task", "seed"])
    if C27_TRACE.exists():
        c27 = pd.read_csv(C27_TRACE)
        cols = ["task", "seed", "noise_to_mean", "lag_autocorr", "eigengap", "drift_cosine", "tail_var"]
        out = out.merge(c27[cols], how="left", on=["task", "seed"], suffixes=("", "_c27"))
    return out


def prepare_matrix(dataset: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
    cols: list[pd.Series] = []
    names: list[str] = []
    for feature in features:
        if feature == "task_identity":
            for task in TASKS:
                cols.append((dataset["task"] == task).astype(float))
                names.append(f"task_is_{task}")
        else:
            cols.append(pd.to_numeric(dataset[feature], errors="coerce").astype(float))
            names.append(feature)
    x = pd.concat(cols, axis=1)
    x.columns = names
    return x, dataset["risk_label"].to_numpy(dtype=np.int64)


def evaluate_feature_set(
    dataset: pd.DataFrame,
    feature_set: str,
    features: list[str],
    protocol: str,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    x_df, y = prepare_matrix(dataset, features)
    if protocol == "leave_one_cell":
        splitter = LeaveOneOut().split(x_df, y)
    elif protocol == "leave_one_seed":
        if dataset["seed"].nunique() < 2:
            return (
                {
                    "feature_set": feature_set,
                    "protocol": protocol,
                    "n": int(len(y)),
                    "positives": int(y.sum()),
                    "macro_f1": float("nan"),
                    "roc_auc": float("nan"),
                    "features": ",".join(features),
                },
                [],
            )
        splitter = LeaveOneGroupOut().split(x_df, y, groups=dataset["seed"].to_numpy())
    elif protocol == "leave_one_task":
        if dataset["task"].nunique() < 2:
            return (
                {
                    "feature_set": feature_set,
                    "protocol": protocol,
                    "n": int(len(y)),
                    "positives": int(y.sum()),
                    "macro_f1": float("nan"),
                    "roc_auc": float("nan"),
                    "features": ",".join(features),
                },
                [],
            )
        splitter = LeaveOneGroupOut().split(x_df, y, groups=dataset["task"].to_numpy())
    else:
        raise ValueError(f"unknown protocol: {protocol}")

    preds = np.zeros(len(y), dtype=np.int64)
    probs = np.zeros(len(y), dtype=np.float64)
    fold_rows: list[dict[str, object]] = []
    for fold_idx, (train_idx, test_idx) in enumerate(splitter, start=1):
        x_train = x_df.iloc[train_idx].to_numpy(dtype=np.float64)
        x_test = x_df.iloc[test_idx].to_numpy(dtype=np.float64)
        y_train = y[train_idx]
        train_means = np.nanmean(x_train, axis=0)
        train_means = np.where(np.isfinite(train_means), train_means, 0.0)
        x_train = np.where(np.isfinite(x_train), x_train, train_means)
        x_test = np.where(np.isfinite(x_test), x_test, train_means)

        if len(np.unique(y_train)) < 2:
            p = np.full(len(test_idx), float(np.mean(y_train)) if len(y_train) else 0.0)
        else:
            clf = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    solver="liblinear",
                    class_weight="balanced",
                    random_state=0,
                    max_iter=1000,
                ),
            )
            clf.fit(x_train, y_train)
            p = clf.predict_proba(x_test)[:, 1]
        probs[test_idx] = p
        preds[test_idx] = (p >= 0.5).astype(np.int64)
        for local_idx, row_idx in enumerate(test_idx):
            fold_rows.append(
                {
                    "feature_set": feature_set,
                    "protocol": protocol,
                    "fold": fold_idx,
                    "task": dataset.iloc[row_idx]["task"],
                    "seed": int(dataset.iloc[row_idx]["seed"]),
                    "label": int(y[row_idx]),
                    "prob_risky": float(p[local_idx]),
                    "pred_risky": int(preds[row_idx]),
                }
            )

    macro_f1 = float(f1_score(y, preds, average="macro", zero_division=0))
    if len(np.unique(y)) < 2:
        auc = float("nan")
    else:
        auc = float(roc_auc_score(y, probs))
    return (
        {
            "feature_set": feature_set,
            "protocol": protocol,
            "n": int(len(y)),
            "positives": int(y.sum()),
            "macro_f1": macro_f1,
            "roc_auc": auc,
            "features": ",".join(features),
        },
        fold_rows,
    )


def evaluate_all(dataset: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    feature_sets = {
        "task_identity": ["task_identity"],
        "early_loss_control": EARLY_FEATURES,
        "c15_cheap_recreated": CHEAP_FEATURES,
        "cheap_plus_early": CHEAP_FEATURES + EARLY_FEATURES,
        "oja_cov_only": OJA_FEATURES,
        "oja_cov_plus_cheap": CHEAP_FEATURES + OJA_FEATURES,
        "oja_cov_plus_cheap_early": CHEAP_FEATURES + EARLY_FEATURES + OJA_FEATURES,
    }
    metric_rows: list[dict[str, object]] = []
    pred_rows: list[dict[str, object]] = []
    for protocol in ("leave_one_cell", "leave_one_seed", "leave_one_task"):
        for name, features in feature_sets.items():
            metrics, preds = evaluate_feature_set(dataset, name, features, protocol)
            metric_rows.append(metrics)
            pred_rows.extend(preds)
    return pd.DataFrame(metric_rows), pd.DataFrame(pred_rows)


def source_inventory() -> list[dict[str, object]]:
    sources = {
        "C15 cells": (
            C15_CELLS,
            "cheap-feature baseline definition and overlapping seed 0-2 auxiliary labels",
        ),
        "C18b seed labels": (
            C18B_SEED,
            "primary task/seed risk labels and AdamW early-loss controls",
        ),
        "C24 noise estimates": (
            C24_NOISE,
            "read-only auxiliary overlap columns for seeds 0-1",
        ),
        "C27 trace summaries": (
            C27_TRACE,
            "read-only auxiliary overlap columns for seeds 0-1 and prior negative stress result",
        ),
        "C2 calibration metrics": (
            C2_CALIBRATION,
            "context-only prior Oja diagnostic failure; not relabelled into C29 cells",
        ),
        "C12 summary": (
            C12_SUMMARY,
            "context-only v-only AdamW audit; C18b supersedes for seed-level labels",
        ),
        "C19 report": (
            C19_REPORT,
            "context-only sign/Lion audit; C18b supersedes for seed-level labels",
        ),
    }
    rows = []
    for name, (path, role) in sources.items():
        rows.append(
            {
                "source": name,
                "role": role,
                "path": str(path),
                "present": path.exists(),
                "bytes": path.stat().st_size if path.exists() else 0,
            }
        )
    return rows


def gate_assessment(metrics: pd.DataFrame) -> dict[str, object]:
    primary = metrics[metrics["protocol"] == "leave_one_seed"].copy()
    controls = primary[primary["feature_set"].isin(["task_identity", "early_loss_control", "c15_cheap_recreated"])]
    oja_sets = primary[primary["feature_set"].str.startswith("oja_cov")]
    best_control_auc = float(controls["roc_auc"].max())
    best_control_f1 = float(controls["macro_f1"].max())
    best_oja_auc = float(oja_sets["roc_auc"].max())
    best_oja_f1 = float(oja_sets["macro_f1"].max())
    auc_gain = best_oja_auc - best_control_auc
    f1_gain = best_oja_f1 - best_control_f1
    promote = bool((auc_gain >= 0.10) or (f1_gain >= 0.10))
    best_oja_auc_row = oja_sets.sort_values("roc_auc", ascending=False, kind="mergesort").iloc[0].to_dict()
    best_oja_f1_row = oja_sets.sort_values("macro_f1", ascending=False, kind="mergesort").iloc[0].to_dict()
    return {
        "primary_protocol": "leave_one_seed",
        "rule": (
            "promote only if an Oja/covariance feature set improves held-out "
            "macro-F1 or ROC-AUC by >=0.10 over C15 cheap, task identity, and early-loss controls"
        ),
        "best_control_roc_auc": best_control_auc,
        "best_control_macro_f1": best_control_f1,
        "best_oja_roc_auc": best_oja_auc,
        "best_oja_macro_f1": best_oja_f1,
        "roc_auc_gain": auc_gain,
        "macro_f1_gain": f1_gain,
        "promote": promote,
        "recommendation": "promote_logging_taxonomy" if promote else "stop_non_actionable_logging",
        "best_oja_auc_row": best_oja_auc_row,
        "best_oja_f1_row": best_oja_f1_row,
    }


def write_report(
    cfg: Config,
    dataset: pd.DataFrame,
    metrics: pd.DataFrame,
    gate: dict[str, object],
    artifacts: dict[str, Path],
    started: float,
) -> None:
    elapsed = time.perf_counter() - started
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    source_rows = source_inventory()
    label_counts = dataset["risk_label"].value_counts().sort_index().to_dict()
    primary = metrics[metrics["protocol"] == "leave_one_seed"].copy()
    primary = primary.sort_values(["feature_set"], kind="mergesort")

    lines: list[str] = []
    lines.append("# C29 Oja/Covariance Regime Taxonomy")
    lines.append("")
    lines.append("## Summary")
    lines.append(
        f"Run `{cfg.run_id}` tested whether short Oja/covariance logging adds held-out "
        f"classification value for identifying task/seed regimes where memory-efficient "
        f"or one-state optimizers are risky. Primary gate result: "
        f"**{gate['recommendation']}**."
    )
    lines.append(
        f"On the primary leave-one-seed protocol, best control ROC-AUC was "
        f"`{gate['best_control_roc_auc']:.4f}` and best Oja/covariance ROC-AUC was "
        f"`{gate['best_oja_roc_auc']:.4f}`; best control macro-F1 was "
        f"`{gate['best_control_macro_f1']:.4f}` and best Oja/covariance macro-F1 was "
        f"`{gate['best_oja_macro_f1']:.4f}`. Gains were ROC-AUC "
        f"`{gate['roc_auc_gain']:.4f}` and macro-F1 `{gate['macro_f1_gain']:.4f}`."
    )
    lines.append("")
    lines.append("## Method")
    lines.append(
        f"- Cells: `{len(dataset)}` task/seed cells over tasks `{','.join(cfg.tasks)}` "
        f"and seeds `{','.join(str(s) for s in cfg.seeds)}`."
    )
    lines.append(
        "- Label: `risk_label=1` when no non-AdamW memory-efficient or one-state candidate "
        "in C18b matched tuned AdamW within 3% final loss and no more than 0.5 percentage "
        "point lower final accuracy on the same task/seed."
    )
    lines.append(
        f"- Short traces: CPU `TinyMLP`, `{cfg.stat_steps}` gradient batches, batch "
        f"`{cfg.batch_size}`, rank `{cfg.rank}`, scaled Oja lr `{cfg.oja_lr}`; raw "
        "gradient vectors were not saved."
    )
    lines.append("- Primary held-out protocol: leave-one-seed. Secondary audits: leave-one-cell and leave-one-task.")
    lines.append("")
    lines.append("## Commands")
    lines.append("```bash")
    lines.append(" ".join(shlex.quote(part) for part in cfg.command))
    lines.append("```")
    lines.append("")
    lines.append("## Artifacts")
    for name, path in artifacts.items():
        size = path.stat().st_size if path.exists() else 0
        lines.append(f"- `{name}`: `{path}` ({size} bytes)")
    lines.append("")
    lines.append("## Data Sources")
    lines.append("| source | role | present | bytes | path |")
    lines.append("| --- | --- | ---: | ---: | --- |")
    for row in source_rows:
        lines.append(
            f"| {row['source']} | {row['role']} | {row['present']} | {row['bytes']} | `{row['path']}` |"
        )
    lines.append("")
    lines.append("## Label Counts")
    lines.append(f"- Safe/non-risk cells: `{int(label_counts.get(0, 0))}`")
    lines.append(f"- Risk cells: `{int(label_counts.get(1, 0))}`")
    lines.append("")
    lines.append("## Primary Metrics")
    lines.append("| feature set | macro-F1 | ROC-AUC |")
    lines.append("| --- | ---: | ---: |")
    for _, row in primary.iterrows():
        lines.append(f"| {row['feature_set']} | {row['macro_f1']:.4f} | {row['roc_auc']:.4f} |")
    lines.append("")
    lines.append("## Gate")
    lines.append(f"- Rule: {gate['rule']}.")
    lines.append(f"- Promote: `{gate['promote']}`.")
    lines.append(f"- Recommendation: **{gate['recommendation']}**.")
    lines.append("")
    lines.append("## Runtime")
    lines.append(f"- Device: `cpu`; torch threads `{cfg.torch_threads}`.")
    lines.append(f"- Wall time: `{elapsed:.2f}` sec.")
    lines.append(f"- Peak RSS: `{rss_mb:.1f}` MB.")
    lines.append("- CUDA/GPU memory: not used.")
    lines.append("")
    lines.append("## Negative And Null Findings")
    if gate["promote"]:
        lines.append("- The gate passed, but the sample is still small and should be treated as a logging-taxonomy pilot only.")
    else:
        lines.append(
            "- Oja/covariance logging did not clear the required >=0.10 held-out improvement "
            "over the C15-style cheap-feature, task-identity, and early-loss controls."
        )
    lines.append("- Historical C2 Oja diagnostic artifacts remain negative for optimizer/control use; this run tested logging-only classification.")
    lines.append("")
    lines.append("## Limitations")
    lines.append("- Small MLPs and short CPU traces only; no convolutional, transformer, GPU, or full convergence validation.")
    lines.append("- Labels inherit C18b's compact optimizer grids and thresholds; a broader tuning sweep could relabel some cells.")
    lines.append("- Task/seed count is small, so ROC-AUC and macro-F1 have high variance.")
    lines.append("- Oja features use a scaled streaming subspace logger and exact Gram/SVD summaries; they are not optimizer interventions.")
    lines.append("")
    lines.append("## Recommendation")
    if gate["promote"]:
        lines.append("Promote only as a cheap logging taxonomy candidate, then verify on a larger set of architectures and tasks before using it for decisions.")
    else:
        lines.append("Stop as non-actionable logging for now; retain C29 artifacts as a reproducible negative screen.")
    cfg.report_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> Config:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="C29_oja_covariance_regime_taxonomy_20260501T000000Z")
    parser.add_argument("--tasks", default="sklearn_digits,mnist,fashion_mnist")
    parser.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--stat-steps", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--oja-lr", type=float, default=0.5)
    parser.add_argument("--digits-train-size", type=int, default=1400)
    parser.add_argument("--image-train-size", type=int, default=2048)
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/workspace/research/cycle-oja-covariance-regime-taxonomy/artifacts"),
    )
    parser.add_argument("--report-path", type=Path, default=Path("/workspace/reports/C29_oja_covariance_regime_taxonomy.md"))
    parser.add_argument("--skip-trace", action="store_true", help="reuse an existing trace_features.csv in the run directory")
    args = parser.parse_args()
    cfg = Config(
        run_id=args.run_id,
        tasks=parse_csv_strings(args.tasks),
        seeds=parse_csv_ints(args.seeds),
        stat_steps=args.stat_steps,
        batch_size=args.batch_size,
        rank=args.rank,
        oja_lr=args.oja_lr,
        digits_train_size=args.digits_train_size,
        image_train_size=args.image_train_size,
        torch_threads=args.torch_threads,
        output_dir=args.output_dir,
        report_path=args.report_path,
        skip_trace=bool(args.skip_trace),
    )
    command = [
        "uv",
        "run",
        "--with",
        "torch",
        "--with",
        "scikit-learn",
        "--with",
        "numpy",
        "--with",
        "pandas",
        "--with",
        "datasets",
        "--with",
        "pillow",
        "python",
        str(Path(__file__).resolve()),
        *sys.argv[1:],
    ]
    object.__setattr__(cfg, "command", command)
    return cfg


def main() -> None:
    cfg = parse_args()
    started = time.perf_counter()
    run_dir = cfg.output_dir / cfg.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = JsonlLogger(run_dir / "events.jsonl", cfg.run_id)
    logger.write("run_start", "setup", 0, "starting", config=json_safe(cfg.__dict__), sources=source_inventory())
    torch.set_num_threads(cfg.torch_threads)

    labels = build_labels(C18B_SEED, cfg.tasks, cfg.seeds)
    if labels.empty:
        raise RuntimeError("no labels were built from C18b seed artifact")

    trace_path = run_dir / "trace_features.csv"
    if cfg.skip_trace:
        trace_features = pd.read_csv(trace_path)
    else:
        trace_rows: list[dict[str, object]] = []
        for _, label_row in labels.iterrows():
            task_name = str(label_row["task"])
            seed = int(label_row["seed"])
            logger.write("heartbeat", "setup", len(trace_rows), "running", message=f"collecting {task_name} seed {seed}")
            trace_rows.append(collect_trace_features(task_name, seed, cfg))
        write_csv(trace_path, trace_rows)
        trace_features = pd.DataFrame(trace_rows)

    dataset = labels.merge(trace_features, how="inner", on=["task", "seed"])
    dataset = add_historical_overlaps(dataset)
    dataset_path = run_dir / "classification_dataset.csv"
    dataset.to_csv(dataset_path, index=False)

    metrics, predictions = evaluate_all(dataset)
    metrics_path = run_dir / "feature_set_metrics.csv"
    predictions_path = run_dir / "heldout_predictions.csv"
    metrics.to_csv(metrics_path, index=False)
    predictions.to_csv(predictions_path, index=False)

    gate = gate_assessment(metrics)
    summary = {
        "run_id": cfg.run_id,
        "gate": gate,
        "n_cells": int(len(dataset)),
        "risk_label_counts": {str(k): int(v) for k, v in dataset["risk_label"].value_counts().sort_index().items()},
        "runtime_sec": time.perf_counter() - started,
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "device": "cpu",
        "torch_threads": cfg.torch_threads,
        "artifact_paths": {
            "trace_features": str(trace_path),
            "classification_dataset": str(dataset_path),
            "feature_set_metrics": str(metrics_path),
            "heldout_predictions": str(predictions_path),
        },
    }
    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps(json_safe(summary), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    artifacts = {
        "events_jsonl": run_dir / "events.jsonl",
        "trace_features_csv": trace_path,
        "classification_dataset_csv": dataset_path,
        "feature_set_metrics_csv": metrics_path,
        "heldout_predictions_csv": predictions_path,
        "summary_json": summary_path,
    }
    write_report(cfg, dataset, metrics, gate, artifacts, started)
    logger.write("run_end", "done", int(len(dataset)), "completed", metrics=summary, artifacts=json_safe(artifacts))
    print(json.dumps(json_safe(summary), indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
