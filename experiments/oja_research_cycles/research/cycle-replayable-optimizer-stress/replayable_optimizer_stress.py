#!/usr/bin/env python3
"""C27 replayable optimizer stress tests from short real-gradient traces."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import resource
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
from torch.nn.utils import parameters_to_vector


SCHEMA = "ml-pytorch-experiment-v1"
TASKS = ("sklearn_digits", "mnist", "fashion_mnist")
EPS = 1.0e-12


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
    trace_seeds: tuple[int, ...]
    replay_seeds: tuple[int, ...]
    trace_steps: int
    replay_steps: int
    early_steps: int
    batch_size: int
    rank: int
    digits_train_size: int
    image_train_size: int
    torch_threads: int
    output_dir: Path
    report_path: Path
    smoke_report_path: Path | None


@dataclass
class TraceSummary:
    task: str
    seed: int
    source: str
    dim: int
    steps: int
    mean: torch.Tensor
    first_mean: torch.Tensor
    second_mean: torch.Tensor
    basis: torch.Tensor
    eigvals: torch.Tensor
    tail_var: float
    lag_autocorr: float
    sign_persistence: float
    mean_norm: float
    noise_rms: float
    noise_to_mean: float
    eigengap: float
    drift_cosine: float


OPTIMIZER_LRS: dict[str, tuple[float, ...]] = {
    "adamw": (0.001, 0.003, 0.01, 0.03),
    "vonly_adamw": (0.001, 0.003, 0.01),
    "nesterov": (0.03, 0.1, 0.3),
    "sgd_momentum": (0.03, 0.1, 0.3),
    "sign_lion_proxy": (0.0003, 0.001, 0.003, 0.01),
    "adafactor_block_proxy": (0.001, 0.003, 0.01),
}


SCENARIOS = (
    "stationary_mean_noise",
    "high_noise",
    "drift_switch",
    "mean_covariance_mismatch",
    "low_rank_covariance_tail",
)


HISTORICAL_SOURCES = {
    "C18b": Path(
        "/workspace/research/cycle-memory-efficient-state-pareto/artifacts/"
        "C18b_pareto_confirmation_20260501T000000Z/"
        "C18b_pareto_confirmation_20260501T000000Z_best.csv"
    ),
    "C19": Path(
        "/workspace/research/cycle-sign-lion-one-state-audit/artifacts/"
        "C19_sign_lion_full_20260501T035800Z/by_optimizer.csv"
    ),
    "C16": Path(
        "/workspace/research/cycle-fair-lr-c10-replay/artifacts/"
        "C16_fair_lr_c10_replay_20260501T000000Z/"
        "C16_fair_lr_c10_replay_20260501T000000Z_config_means.csv"
    ),
    "C24": Path(
        "/workspace/research/cycle-gradient-noise-schedule-probe/"
        "C24_gradient_noise_20260501T_online_exact_budget/policy_results.csv"
    ),
}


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


def finite_median(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.median(vals)) if vals else float("nan")


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json_safe(row.get(k, "")) for k in fields})


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def image_to_tensor(image: object) -> torch.Tensor:
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[..., 0]
    return torch.from_numpy(arr).div(255.0)


def load_hf_image_task(name: str, path: Path, seed: int, cfg: Config) -> TaskData:
    from datasets import load_from_disk

    ds = load_from_disk(str(path))
    train_ds = ds["train"]
    rng = np.random.default_rng(seed + (13_003 if name == "mnist" else 17_017))
    train_n = min(cfg.image_train_size, len(train_ds))
    train_idx = rng.choice(len(train_ds), size=train_n, replace=False)
    x_train = torch.stack([image_to_tensor(train_ds[int(i)]["image"]) for i in train_idx])
    y_train = torch.tensor([int(train_ds[int(i)]["label"]) for i in train_idx], dtype=torch.long)
    return TaskData(name, 28 * 28, 128, x_train, y_train, f"datasets.load_from_disk({path})")


def load_digits_task(seed: int, cfg: Config) -> TaskData:
    digits = load_digits()
    x = torch.tensor(digits.images, dtype=torch.float32).div_(16.0)
    y = torch.tensor(digits.target, dtype=torch.long)
    all_idx = np.arange(len(y))
    train_n = min(cfg.digits_train_size, int(len(y) * 0.8))
    train_idx, _ = train_test_split(
        all_idx,
        train_size=train_n,
        test_size=min(360, len(y) - train_n),
        stratify=y.numpy(),
        random_state=seed,
    )
    return TaskData("sklearn_digits", 64, 96, x[train_idx], y[train_idx], "sklearn.datasets.load_digits")


def load_task(task: str, seed: int, cfg: Config) -> TaskData:
    if task == "sklearn_digits":
        return load_digits_task(seed, cfg)
    if task == "mnist":
        return load_hf_image_task("mnist", Path("/data/vision/mnist"), seed, cfg)
    if task == "fashion_mnist":
        return load_hf_image_task("fashion_mnist", Path("/data/vision/fashion_mnist"), seed, cfg)
    raise ValueError(f"unknown task: {task}")


def grad_vector(model: nn.Module) -> torch.Tensor:
    grads = [torch.zeros_like(p) if p.grad is None else p.grad.detach() for p in model.parameters()]
    return parameters_to_vector(grads).detach().cpu().clone()


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    denom = torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b)
    if float(denom.item()) <= EPS:
        return float("nan")
    return float(torch.dot(a, b).div(denom).item())


def fit_trace_summary(task: str, seed: int, cfg: Config) -> TraceSummary:
    set_deterministic(10_000 + seed, cfg.torch_threads)
    data = load_task(task, seed, cfg)
    model = TinyMLP(data.in_dim, data.hidden)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.01)
    generator = torch.Generator().manual_seed(20_000 + seed)
    grads: list[torch.Tensor] = []
    n = data.x_train.shape[0]

    for _ in range(cfg.trace_steps):
        idx = torch.randint(n, (cfg.batch_size,), generator=generator)
        xb = data.x_train[idx]
        yb = data.y_train[idx]
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(xb), yb)
        loss.backward()
        grads.append(grad_vector(model))
        optimizer.step()

    trace = torch.stack(grads).to(torch.float32)
    mean = trace.mean(dim=0)
    first_mean = trace[: max(1, cfg.trace_steps // 2)].mean(dim=0)
    second_mean = trace[max(1, cfg.trace_steps // 2) :].mean(dim=0)
    centered = trace - mean
    rank = min(cfg.rank, max(1, trace.shape[0] - 1), trace.shape[1])
    _, s, vh = torch.linalg.svd(centered, full_matrices=False)
    basis = vh[:rank].contiguous()
    eigvals = (s[:rank] ** 2 / max(trace.shape[0] - 1, 1)).contiguous()
    total_var = float(centered.pow(2).sum(dim=1).mean().item())
    top_var = float(eigvals.sum().item())
    tail_var = max(total_var - top_var, 0.0) / max(int(trace.shape[1]) - rank, 1)

    lag_cos = [cosine(centered[i - 1], centered[i]) for i in range(1, trace.shape[0])]
    sign_same = (torch.sign(trace[:-1]) == torch.sign(trace[1:])).to(torch.float32).mean().item()
    mean_norm = float(torch.linalg.vector_norm(mean).item())
    noise_rms = math.sqrt(max(total_var, 0.0))
    eigengap = float((eigvals[0] / eigvals[1].clamp_min(EPS)).item()) if eigvals.numel() > 1 else float("inf")
    return TraceSummary(
        task=task,
        seed=seed,
        source=data.source,
        dim=int(trace.shape[1]),
        steps=int(trace.shape[0]),
        mean=mean,
        first_mean=first_mean,
        second_mean=second_mean,
        basis=basis,
        eigvals=eigvals,
        tail_var=float(tail_var),
        lag_autocorr=float(np.clip(finite_mean(lag_cos), -0.95, 0.95)),
        sign_persistence=float(sign_same),
        mean_norm=mean_norm,
        noise_rms=float(noise_rms),
        noise_to_mean=float(noise_rms / max(mean_norm, EPS)),
        eigengap=eigengap,
        drift_cosine=cosine(first_mean, second_mean),
    )


def summary_metric_row(summary: TraceSummary) -> dict[str, object]:
    return {
        "task": summary.task,
        "seed": summary.seed,
        "source": summary.source,
        "dim": summary.dim,
        "trace_steps": summary.steps,
        "mean_norm": summary.mean_norm,
        "noise_rms": summary.noise_rms,
        "noise_to_mean": summary.noise_to_mean,
        "lag_autocorr": summary.lag_autocorr,
        "sign_persistence": summary.sign_persistence,
        "eigengap": summary.eigengap,
        "drift_cosine": summary.drift_cosine,
        "tail_var": summary.tail_var,
    }


def scenario_means(summary: TraceSummary, scenario: str, steps: int) -> tuple[torch.Tensor, torch.Tensor]:
    mean = summary.mean
    means = mean.repeat(steps, 1)
    if scenario == "drift_switch":
        first = summary.first_mean
        second = summary.second_mean
        if torch.linalg.vector_norm(second).item() <= EPS or cosine(first, second) > 0.98:
            second = -0.25 * first + 0.75 * mean
        means = torch.cat(
            [first.repeat(steps // 2, 1), second.repeat(steps - steps // 2, 1)],
            dim=0,
        )
    elif scenario == "mean_covariance_mismatch" and summary.basis.numel() > 0:
        top = summary.basis[0]
        mismatch = mean - torch.dot(mean, top) * top
        if torch.linalg.vector_norm(mismatch).item() <= 0.1 * max(summary.mean_norm, EPS):
            mismatch = mean + 0.35 * summary.noise_rms * top
        means = mismatch.repeat(steps, 1)
    return means, means.clone()


def generate_stream(summary: TraceSummary, scenario: str, steps: int, replay_seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    scenario_offset = sum((i + 1) * ord(ch) for i, ch in enumerate(scenario))
    generator = torch.Generator().manual_seed(30_000 + 997 * summary.seed + 101 * replay_seed + scenario_offset)
    true_means, means_for_grads = scenario_means(summary, scenario, steps)
    basis = summary.basis
    eigvals = summary.eigvals.clone()
    tail_var = summary.tail_var
    rho = float(np.clip(summary.lag_autocorr, 0.0, 0.9))
    noise_mult = 1.0
    if scenario == "high_noise":
        noise_mult = 3.0
    elif scenario == "low_rank_covariance_tail":
        noise_mult = 1.25
        tail_var *= 0.25
        eigvals = eigvals * 2.0
    elif scenario == "mean_covariance_mismatch":
        noise_mult = 1.5

    coeff = torch.zeros(basis.shape[0], dtype=torch.float32)
    grads = []
    for step in range(steps):
        innovation = torch.randn(basis.shape[0], generator=generator)
        coeff = rho * coeff + math.sqrt(max(1.0 - rho * rho, 0.0)) * innovation
        low_rank = (coeff * torch.sqrt(eigvals.clamp_min(0.0)) * noise_mult) @ basis
        tail = torch.randn(summary.dim, generator=generator) * math.sqrt(max(tail_var, 0.0)) * noise_mult
        grads.append(means_for_grads[step] + low_rank + tail)
    return torch.stack(grads), true_means


class ReplayOptimizer:
    def __init__(self, name: str, lr: float, dim: int) -> None:
        self.name = name
        self.lr = lr
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.eps = 1.0e-8
        self.t = 0
        self.x = torch.zeros(dim, dtype=torch.float32)
        self.m = torch.zeros(dim, dtype=torch.float32) if name != "adafactor_block_proxy" else None
        self.v = torch.zeros(dim, dtype=torch.float32) if name in {"adamw", "vonly_adamw"} else None
        blocks = math.ceil(dim / 1024)
        self.block_v = torch.zeros(blocks, dtype=torch.float32) if name == "adafactor_block_proxy" else None

    def step(self, grad: torch.Tensor) -> torch.Tensor:
        self.t += 1
        old = self.x.clone()
        if self.name == "adamw":
            assert self.m is not None and self.v is not None
            self.m.mul_(self.beta1).add_(grad, alpha=1.0 - self.beta1)
            self.v.mul_(self.beta2).addcmul_(grad, grad, value=1.0 - self.beta2)
            mhat = self.m / (1.0 - self.beta1**self.t)
            vhat = self.v / (1.0 - self.beta2**self.t)
            self.x.addcdiv_(mhat, vhat.sqrt().add_(self.eps), value=-self.lr)
        elif self.name == "vonly_adamw":
            assert self.v is not None
            self.v.mul_(self.beta2).addcmul_(grad, grad, value=1.0 - self.beta2)
            vhat = self.v / (1.0 - self.beta2**self.t)
            self.x.addcdiv_(grad, vhat.sqrt().add_(self.eps), value=-self.lr)
        elif self.name == "sgd_momentum":
            assert self.m is not None
            self.m.mul_(self.beta1).add_(grad)
            self.x.add_(self.m, alpha=-self.lr)
        elif self.name == "nesterov":
            assert self.m is not None
            self.m.mul_(self.beta1).add_(grad)
            direction = grad + self.beta1 * self.m
            self.x.add_(direction, alpha=-self.lr)
        elif self.name == "sign_lion_proxy":
            assert self.m is not None
            self.m.mul_(self.beta1).add_(grad, alpha=1.0 - self.beta1)
            self.x.add_(self.m.sign(), alpha=-self.lr)
        elif self.name == "adafactor_block_proxy":
            assert self.block_v is not None
            flat = grad.reshape(-1)
            out = torch.empty_like(flat)
            self.block_v.mul_(self.beta2)
            for block in range(self.block_v.numel()):
                start = block * 1024
                end = min(start + 1024, flat.numel())
                rms2 = flat[start:end].pow(2).mean()
                self.block_v[block].add_(rms2, alpha=1.0 - self.beta2)
                denom = math.sqrt(float((self.block_v[block] / (1.0 - self.beta2**self.t)).item())) + self.eps
                out[start:end] = flat[start:end] / denom
            self.x.add_(out, alpha=-self.lr)
        else:
            raise ValueError(f"unknown replay optimizer {self.name}")
        return self.x - old


def replay_one(grads: torch.Tensor, true_means: torch.Tensor, optimizer: str, lr: float, early_steps: int) -> dict[str, float]:
    opt = ReplayOptimizer(optimizer, lr, grads.shape[1])
    losses: list[float] = []
    alignments: list[float] = []
    update_norms: list[float] = []
    cumulative = 0.0
    for step in range(grads.shape[0]):
        delta = opt.step(grads[step])
        true_mean = true_means[step]
        mean_norm = float(torch.linalg.vector_norm(true_mean).item())
        step_descent = float(torch.dot(delta, true_mean).item() / max(mean_norm, EPS))
        step_risk = 0.05 * float(torch.dot(delta, delta).item())
        cumulative += step_descent + step_risk
        losses.append(cumulative)
        alignments.append(float(-torch.dot(delta, true_mean).item() / max(torch.linalg.vector_norm(delta).item() * mean_norm, EPS)))
        update_norms.append(float(torch.linalg.vector_norm(delta).item()))
    early = losses[: max(1, min(early_steps, len(losses)))]
    return {
        "early_proxy_auc": float(np.mean(early)),
        "final_proxy_loss": float(losses[-1]),
        "alignment_mean": finite_mean(alignments),
        "update_norm_mean": finite_mean(update_norms),
        "nonfinite": float(not all(math.isfinite(v) for v in losses)),
    }


def run_replays(summaries: list[TraceSummary], cfg: Config, logger: JsonlLogger) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for summary in summaries:
        for scenario in SCENARIOS:
            for replay_seed in cfg.replay_seeds:
                grads, means = generate_stream(summary, scenario, cfg.replay_steps, replay_seed)
                for optimizer, lrs in OPTIMIZER_LRS.items():
                    for lr in lrs:
                        metrics = replay_one(grads, means, optimizer, lr, cfg.early_steps)
                        row = {
                            "task": summary.task,
                            "trace_seed": summary.seed,
                            "replay_seed": replay_seed,
                            "scenario": scenario,
                            "optimizer": optimizer,
                            "lr": lr,
                            **metrics,
                        }
                        rows.append(row)
                logger.write(
                    "eval",
                    "eval",
                    len(rows),
                    "ok",
                    metrics={"task": summary.task, "scenario": scenario, "replay_seed": replay_seed},
                )
    return rows


def aggregate_replay(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, str, str, float], list[dict[str, object]]] = {}
    for row in rows:
        key = (str(row["task"]), str(row["scenario"]), str(row["optimizer"]), float(row["lr"]))
        groups.setdefault(key, []).append(row)
    config_rows = []
    for (task, scenario, optimizer, lr), vals in groups.items():
        config_rows.append(
            {
                "task": task,
                "scenario": scenario,
                "optimizer": optimizer,
                "lr": lr,
                "n": len(vals),
                "early_proxy_auc_mean": finite_mean(float(v["early_proxy_auc"]) for v in vals),
                "final_proxy_loss_mean": finite_mean(float(v["final_proxy_loss"]) for v in vals),
                "alignment_mean": finite_mean(float(v["alignment_mean"]) for v in vals),
                "update_norm_mean": finite_mean(float(v["update_norm_mean"]) for v in vals),
                "nonfinite_count": int(sum(int(float(v["nonfinite"]) != 0.0) for v in vals)),
            }
        )

    best_rows: list[dict[str, object]] = []
    by_task_opt: dict[tuple[str, str], list[dict[str, object]]] = {}
    by_task_opt_scenario: dict[tuple[str, str, str], list[dict[str, object]]] = {}
    for row in config_rows:
        by_task_opt.setdefault((str(row["task"]), str(row["optimizer"])), []).append(row)
        by_task_opt_scenario.setdefault((str(row["task"]), str(row["scenario"]), str(row["optimizer"])), []).append(row)

    scenario_rank_rows: list[dict[str, object]] = []
    for (task, scenario), opts in group_by(config_rows, ["task", "scenario"]).items():
        best_by_opt = {}
        for row in opts:
            opt = str(row["optimizer"])
            old = best_by_opt.get(opt)
            if old is None or float(row["early_proxy_auc_mean"]) < float(old["early_proxy_auc_mean"]):
                best_by_opt[opt] = row
        ranked = sorted(best_by_opt.values(), key=lambda r: float(r["early_proxy_auc_mean"]))
        for rank, row in enumerate(ranked, start=1):
            scenario_rank_rows.append({**row, "scenario_rank": rank})

    rank_lookup: dict[tuple[str, str], list[float]] = {}
    for row in scenario_rank_rows:
        rank_lookup.setdefault((str(row["task"]), str(row["optimizer"])), []).append(float(row["scenario_rank"]))
    for (task, optimizer), vals in by_task_opt.items():
        best_early = min(vals, key=lambda r: float(r["early_proxy_auc_mean"]))
        best_final = min(vals, key=lambda r: float(r["final_proxy_loss_mean"]))
        best_rows.append(
            {
                "task": task,
                "optimizer": optimizer,
                "best_early_lr": best_early["lr"],
                "best_early_scenario": best_early["scenario"],
                "best_early_proxy_auc_mean": best_early["early_proxy_auc_mean"],
                "best_final_lr": best_final["lr"],
                "best_final_scenario": best_final["scenario"],
                "best_final_proxy_loss_mean": best_final["final_proxy_loss_mean"],
                "mean_scenario_rank": finite_mean(rank_lookup.get((task, optimizer), [])),
                "alignment_mean": finite_mean(float(v["alignment_mean"]) for v in vals),
                "update_norm_mean": finite_mean(float(v["update_norm_mean"]) for v in vals),
                "nonfinite_count": int(sum(int(v["nonfinite_count"]) for v in vals)),
            }
        )
    return config_rows + [{"__section__": "best"}] + best_rows + [{"__section__": "scenario_ranks"}] + scenario_rank_rows


def group_by(rows: list[dict[str, object]], keys: list[str]) -> dict[tuple[str, ...], list[dict[str, object]]]:
    groups: dict[tuple[str, ...], list[dict[str, object]]] = {}
    for row in rows:
        groups.setdefault(tuple(str(row[k]) for k in keys), []).append(row)
    return groups


def split_aggregate_sections(rows: list[dict[str, object]]) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    config_rows: list[dict[str, object]] = []
    best_rows: list[dict[str, object]] = []
    scenario_rows: list[dict[str, object]] = []
    section = "config"
    for row in rows:
        marker = row.get("__section__")
        if marker == "best":
            section = "best"
            continue
        if marker == "scenario_ranks":
            section = "scenario"
            continue
        if section == "config":
            config_rows.append(row)
        elif section == "best":
            best_rows.append(row)
        else:
            scenario_rows.append(row)
    return config_rows, best_rows, scenario_rows


def rank_values(scores: dict[str, float]) -> dict[str, float]:
    ordered = sorted((score, key) for key, score in scores.items() if math.isfinite(score))
    ranks: dict[str, float] = {}
    i = 0
    while i < len(ordered):
        j = i + 1
        while j < len(ordered) and ordered[j][0] == ordered[i][0]:
            j += 1
        rank = (i + 1 + j) / 2.0
        for _, key in ordered[i:j]:
            ranks[key] = rank
        i = j
    return ranks


def spearman_from_ranks(a: list[float], b: list[float]) -> float:
    if len(a) < 2:
        return float("nan")
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    if float(np.std(aa)) <= EPS or float(np.std(bb)) <= EPS:
        return float("nan")
    return float(np.corrcoef(aa, bb)[0, 1])


def normalize_optimizer(name: str) -> str:
    mapping = {
        "adam": "adamw",
        "adamw": "adamw",
        "adamw_vonly": "vonly_adamw",
        "vonly": "vonly_adamw",
        "vonly_adamw": "vonly_adamw",
        "lion_like": "sign_lion_proxy",
        "lion_sign_proxy": "sign_lion_proxy",
        "sign_momentum": "sign_lion_proxy",
        "nesterov": "nesterov",
        "sgd_momentum": "sgd_momentum",
        "adafactor_factored_v_proxy": "adafactor_block_proxy",
    }
    return mapping.get(name, name)


def load_historical_rankings() -> tuple[list[dict[str, object]], list[str]]:
    rows: list[dict[str, object]] = []
    missing: list[str] = []
    for source, path in HISTORICAL_SOURCES.items():
        if not path.exists():
            missing.append(f"{source}: {path}")
            continue
        if source == "C18b":
            for row in read_csv_rows(path):
                opt = normalize_optimizer(row["optimizer"])
                if opt in OPTIMIZER_LRS:
                    rows.append(
                        {
                            "source": source,
                            "task": row["task"],
                            "optimizer": opt,
                            "metric": "early_loss_auc",
                            "score": float(row["best_early_loss_auc_mean"]),
                        }
                    )
        elif source == "C19":
            for row in read_csv_rows(path):
                opt = normalize_optimizer(row["optimizer"])
                if opt in OPTIMIZER_LRS:
                    rows.append(
                        {
                            "source": source,
                            "task": row["task"],
                            "optimizer": opt,
                            "metric": "early_loss_auc",
                            "score": float(row["best_early_loss_auc_mean"]),
                        }
                    )
        elif source == "C16":
            for row in read_csv_rows(path):
                if row.get("weight_decay") != "0.0":
                    continue
                opt = normalize_optimizer(row["optimizer"])
                if opt in OPTIMIZER_LRS:
                    rows.append(
                        {
                            "source": source,
                            "task": "sklearn_digits",
                            "optimizer": opt,
                            "metric": "early_loss_auc",
                            "score": float(row["early_loss_auc_mean"]),
                        }
                    )
        elif source == "C24":
            for row in read_csv_rows(path):
                rows.append(
                    {
                        "source": source,
                        "task": row["task"],
                        "optimizer": row["effective_policy"],
                        "metric": "policy_eval_loss_auc",
                        "score": float(row["eval_loss_auc"]),
                        "selected": row["policy"] == "noise_selected",
                    }
                )
    return rows, missing


def compare_rankings(best_rows: list[dict[str, object]], historical_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    replay_scores = {
        (str(row["task"]), str(row["optimizer"])): float(row["mean_scenario_rank"])
        for row in best_rows
        if str(row["optimizer"]) in OPTIMIZER_LRS
    }
    comparisons: list[dict[str, object]] = []
    for (source, task), hist_group in group_by(historical_rows, ["source", "task"]).items():
        if source == "C24":
            continue
        hist_scores: dict[str, float] = {}
        for row in hist_group:
            opt = str(row["optimizer"])
            if (task, opt) in replay_scores:
                old = hist_scores.get(opt)
                score = float(row["score"])
                if old is None or score < old:
                    hist_scores[opt] = score
        if len(hist_scores) < 3:
            continue
        hist_ranks = rank_values(hist_scores)
        replay_ranks = {opt: replay_scores[(task, opt)] for opt in hist_scores}
        opts = sorted(hist_scores)
        corr = spearman_from_ranks([hist_ranks[o] for o in opts], [replay_ranks[o] for o in opts])
        comparisons.append(
            {
                "source": source,
                "task": task,
                "n_optimizers": len(opts),
                "spearman_rank_correlation": corr,
                "common_optimizers": ",".join(opts),
            }
        )
    all_hist: list[float] = []
    all_replay: list[float] = []
    for row in comparisons:
        pass
    # Pooled rank correlation over source/task-local ranks.
    for (source, task), hist_group in group_by(historical_rows, ["source", "task"]).items():
        if source == "C24":
            continue
        hist_scores: dict[str, float] = {}
        for r in hist_group:
            opt = str(r["optimizer"])
            if (task, opt) not in replay_scores:
                continue
            score = float(r["score"])
            old = hist_scores.get(opt)
            if old is None or score < old:
                hist_scores[opt] = score
        if len(hist_scores) < 3:
            continue
        hist_ranks = rank_values(hist_scores)
        replay_ranks = rank_values({opt: replay_scores[(task, opt)] for opt in hist_scores})
        for opt in hist_scores:
            all_hist.append(hist_ranks[opt])
            all_replay.append(replay_ranks[opt])
    comparisons.append(
        {
            "source": "pooled",
            "task": "all_comparable",
            "n_optimizers": len(all_hist),
            "spearman_rank_correlation": spearman_from_ranks(all_hist, all_replay),
            "common_optimizers": "task-local pooled ranks",
        }
    )
    return comparisons


def failure_flags(best_rows: list[dict[str, object]], historical_rows: list[dict[str, object]], summaries: list[TraceSummary]) -> list[dict[str, object]]:
    by_task_opt = {(str(r["task"]), str(r["optimizer"])): r for r in best_rows}
    flags: list[dict[str, object]] = []
    for task in sorted({str(r["task"]) for r in best_rows}):
        adam = by_task_opt.get((task, "adamw"))
        if not adam:
            continue
        adam_early = float(adam["best_early_proxy_auc_mean"])
        adam_final = float(adam["best_final_proxy_loss_mean"])
        for opt, label in [
            ("vonly_adamw", "v-only failure"),
            ("sign_lion_proxy", "sign/Lion early-AUC harm"),
            ("adafactor_block_proxy", "proxy frontier task dependence"),
        ]:
            row = by_task_opt.get((task, opt))
            if not row:
                continue
            early_gap = (float(row["best_early_proxy_auc_mean"]) - adam_early) / max(abs(adam_early), 1.0)
            final_gap = (float(row["best_final_proxy_loss_mean"]) - adam_final) / max(abs(adam_final), 1.0)
            if opt == "sign_lion_proxy":
                predicted = early_gap > 0.03
            elif opt == "vonly_adamw":
                predicted = early_gap > 0.03 or final_gap > 0.01
            else:
                predicted = early_gap > 0.03 or final_gap > 0.03
            hist_present = any(str(r["task"]) == task and str(r["optimizer"]) == opt for r in historical_rows)
            flags.append(
                {
                    "failure": label,
                    "task": task,
                    "predicted_failure": bool(predicted),
                    "historical_source_present": hist_present,
                    "early_gap_vs_adamw": early_gap,
                    "final_gap_vs_adamw": final_gap,
                }
            )

    # C24 schedule collapse proxy: uses fitted noise summaries only, not task labels.
    c24_rows = [r for r in historical_rows if r["source"] == "C24"]
    if c24_rows:
        selector_rows = [r for r in c24_rows if r.get("selected")]
        by_task_noise = {
            task: finite_median(s.noise_to_mean for s in vals)
            for task, vals in group_summary_by_task(summaries).items()
        }
        selected = {
            task: ("scheduled_batch" if 8.0 <= noise <= 80.0 else ("fixed_small" if noise > 80.0 else "fixed_large"))
            for task, noise in by_task_noise.items()
        }
        collapsed = len(set(selected.values())) == 1 and next(iter(selected.values()), "") == "scheduled_batch"
        historical_collapsed = len({str(r["optimizer"]) for r in selector_rows}) == 1 and bool(selector_rows)
        flags.append(
            {
                "failure": "noise-schedule selector collapse",
                "task": "all",
                "predicted_failure": bool(collapsed),
                "historical_source_present": True,
                "early_gap_vs_adamw": float("nan"),
                "final_gap_vs_adamw": float("nan"),
                "predicted_selected_policies": json.dumps(selected, sort_keys=True),
                "historical_collapsed_to_scheduled_batch": bool(historical_collapsed),
            }
        )
    return flags


def group_summary_by_task(summaries: list[TraceSummary]) -> dict[str, list[TraceSummary]]:
    groups: dict[str, list[TraceSummary]] = {}
    for s in summaries:
        groups.setdefault(s.task, []).append(s)
    return groups


def render_report(
    cfg: Config,
    artifact_dir: Path,
    summary_rows: list[dict[str, object]],
    best_rows: list[dict[str, object]],
    comparison_rows: list[dict[str, object]],
    flag_rows: list[dict[str, object]],
    missing_sources: list[str],
    runtime_sec: float,
    max_rss_mb: float,
    artifact_sizes: dict[str, int],
    commands: list[str],
) -> str:
    pooled = next((r for r in comparison_rows if r["source"] == "pooled"), None)
    pooled_corr = float(pooled["spearman_rank_correlation"]) if pooled else float("nan")
    caught_task_flags = sum(1 for r in flag_rows if bool(r["predicted_failure"]) and bool(r.get("historical_source_present", False)))
    caught_categories = {
        str(r["failure"])
        for r in flag_rows
        if bool(r["predicted_failure"]) and bool(r.get("historical_source_present", False))
    }
    caught = len(caught_categories)
    promote = bool(math.isfinite(pooled_corr) and pooled_corr >= 0.5 and caught >= 2)
    lines = [
        "# C27 Replayable Optimizer Stress Tests",
        "",
        "## Summary",
        (
            f"Decision: **{'PROMOTE' if promote else 'STOP'}**. "
            f"The pooled task-local rank correlation was `{pooled_corr:.3f}` and the replay flags caught "
            f"`{caught}` distinct historical failure categories (`{caught_task_flags}` task-level flags). "
            "Promotion required correlation `>=0.5` and at least two caught failure categories."
        ),
        "",
        "## Method",
        f"- Run ID: `{cfg.run_id}`.",
        f"- Tasks: `{','.join(cfg.tasks)}` using sklearn digits and local HF datasets under `/data/vision`.",
        f"- Trace seeds: `{','.join(map(str, cfg.trace_seeds))}`; replay seeds: `{','.join(map(str, cfg.replay_seeds))}`.",
        f"- Short trace: `{cfg.trace_steps}` real gradient steps per task/seed from `TinyMLP` with AdamW trace motion, batch `{cfg.batch_size}`.",
        f"- Fitted stream parameters: mean direction, low-rank covariance rank `{cfg.rank}`, residual tail variance, lag autocorrelation, sign persistence, drift cosine, eigengap.",
        f"- Replay scenarios: `{', '.join(SCENARIOS)}`.",
        "- Replay update rules: AdamW, v-only AdamW, SGD momentum, Nesterov, sign/Lion-like, block-Adafactor-like proxy.",
        "",
        "## Commands",
        "```bash",
        *commands,
        "```",
        "",
        "## Results",
        f"- Runtime/device: CPU, torch threads `{cfg.torch_threads}`, elapsed `{runtime_sec:.2f}` sec, peak RSS `{max_rss_mb:.1f}` MB, CUDA memory `0 GB`.",
        f"- Artifact directory: `{artifact_dir}`.",
    ]
    for name, size in sorted(artifact_sizes.items()):
        lines.append(f"- `{name}`: `{size}` bytes")
    lines.extend(["", "### Trace Summary"])
    lines.append("| task | seed | mean norm | noise/mean | lag autocorr | sign persistence | eigengap | drift cosine |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in summary_rows:
        lines.append(
            f"| {row['task']} | {row['seed']} | {float(row['mean_norm']):.4f} | {float(row['noise_to_mean']):.3f} | "
            f"{float(row['lag_autocorr']):.3f} | {float(row['sign_persistence']):.3f} | "
            f"{float(row['eigengap']):.3f} | {float(row['drift_cosine']):.3f} |"
        )
    lines.extend(["", "### Replay Best Rows"])
    lines.append("| task | optimizer | mean scenario rank | best early scenario | early AUC | best final scenario | final proxy loss |")
    lines.append("| --- | --- | ---: | --- | ---: | --- | ---: |")
    for row in sorted(best_rows, key=lambda r: (str(r["task"]), float(r["mean_scenario_rank"]), str(r["optimizer"]))):
        lines.append(
            f"| {row['task']} | {row['optimizer']} | {float(row['mean_scenario_rank']):.2f} | "
            f"{row['best_early_scenario']}@{float(row['best_early_lr']):g} | {float(row['best_early_proxy_auc_mean']):.4f} | "
            f"{row['best_final_scenario']}@{float(row['best_final_lr']):g} | {float(row['best_final_proxy_loss_mean']):.4f} |"
        )
    lines.extend(["", "### Rank Correlations"])
    lines.append("| source | task | n | Spearman rho | common optimizers |")
    lines.append("| --- | --- | ---: | ---: | --- |")
    for row in comparison_rows:
        corr = float(row["spearman_rank_correlation"])
        corr_text = f"{corr:.3f}" if math.isfinite(corr) else "nan"
        lines.append(f"| {row['source']} | {row['task']} | {row['n_optimizers']} | {corr_text} | {row['common_optimizers']} |")
    lines.extend(["", "### Caught And Missed Failure Flags"])
    lines.append("| failure | task | predicted | source present | early gap vs AdamW | final gap vs AdamW | notes |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | --- |")
    for row in flag_rows:
        eg = float(row["early_gap_vs_adamw"]) if "early_gap_vs_adamw" in row else float("nan")
        fg = float(row["final_gap_vs_adamw"]) if "final_gap_vs_adamw" in row else float("nan")
        eg_text = f"{eg:.3f}" if math.isfinite(eg) else ""
        fg_text = f"{fg:.3f}" if math.isfinite(fg) else ""
        notes = row.get("predicted_selected_policies", "")
        lines.append(
            f"| {row['failure']} | {row['task']} | {row['predicted_failure']} | {row['historical_source_present']} | "
            f"{eg_text} | {fg_text} | {notes} |"
        )
    if missing_sources:
        lines.extend(["", "## Missing Historical Sources"])
        for item in missing_sources:
            lines.append(f"- `{item}`")
    else:
        lines.extend(["", "## Missing Historical Sources", "- None. C16, C18b, C19, and C24 artifact sources were present."])
    lines.extend(
        [
            "",
            "## Negative And Null Findings",
            "- The replay score is a proxy local-update loss, not a real training loss. It can flag optimizer dynamics but cannot certify convergence rankings.",
            "- The synthetic stress did not encode task labels; however, the C24 schedule-collapse check uses a hand-written noise-band selector over fitted noise/mean ratios, so it is weaker evidence than optimizer replay rankings.",
            "",
            "## Recommendation",
            (
                "Promote this as a cheap preflight only if the gate above passes. "
                if promote
                else "Stop as an unfaithful synthetic stress for decision-making until the proxy loss is better calibrated against real early-loss AUC."
            ),
            "",
            "## Limitations",
            "- CPU-only short traces with small MLPs; no GPU kernels, convolutional models, transformers, or full-dataset convergence were validated.",
            "- Replay streams keep only low-rank covariance plus isotropic tail and approximate autocorrelation; minibatch-label structure is discarded.",
            "- Rank correlations are based on available historical artifacts and task-local early-AUC rankings. A missing or changed historical artifact would change the comparison set.",
        ]
    )
    return "\n".join(lines) + "\n"


def run(cfg: Config, commands: list[str]) -> dict[str, object]:
    start = time.perf_counter()
    artifact_dir = cfg.output_dir / cfg.run_id
    artifact_dir.mkdir(parents=True, exist_ok=True)
    events_path = artifact_dir / "events.jsonl"
    if events_path.exists():
        events_path.unlink()
    logger = JsonlLogger(events_path, cfg.run_id)
    logger.write(
        "run_start",
        "setup",
        0,
        "starting",
        config={
            "tasks": cfg.tasks,
            "trace_seeds": cfg.trace_seeds,
            "replay_seeds": cfg.replay_seeds,
            "trace_steps": cfg.trace_steps,
            "replay_steps": cfg.replay_steps,
            "rank": cfg.rank,
        },
    )
    summaries = [fit_trace_summary(task, seed, cfg) for task in cfg.tasks for seed in cfg.trace_seeds]
    summary_rows = [summary_metric_row(s) for s in summaries]
    write_csv(artifact_dir / "trace_summaries.csv", summary_rows)
    logger.write("eval", "eval", 1, "ok", metrics={"trace_count": len(summaries)})

    replay_rows = run_replays(summaries, cfg, logger)
    write_csv(artifact_dir / "replay_raw.csv", replay_rows)
    aggregate_rows = aggregate_replay(replay_rows)
    config_rows, best_rows, scenario_rows = split_aggregate_sections(aggregate_rows)
    write_csv(artifact_dir / "replay_config_means.csv", config_rows)
    write_csv(artifact_dir / "replay_best.csv", best_rows)
    write_csv(artifact_dir / "replay_scenario_ranks.csv", scenario_rows)

    historical_rows, missing_sources = load_historical_rankings()
    write_csv(artifact_dir / "historical_rank_inputs.csv", historical_rows)
    comparison_rows = compare_rankings(best_rows, historical_rows)
    flag_rows = failure_flags(best_rows, historical_rows, summaries)
    write_csv(artifact_dir / "rank_correlations.csv", comparison_rows)
    write_csv(artifact_dir / "failure_flags.csv", flag_rows)

    runtime_sec = time.perf_counter() - start
    max_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    summary_json = {
        "run_id": cfg.run_id,
        "runtime_sec": runtime_sec,
        "max_rss_mb": max_rss_mb,
        "missing_sources": missing_sources,
        "rank_correlations": comparison_rows,
        "failure_flags": flag_rows,
    }
    (artifact_dir / "summary.json").write_text(json.dumps(json_safe(summary_json), indent=2, sort_keys=True), encoding="utf-8")
    artifact_sizes = {p.name: p.stat().st_size for p in artifact_dir.iterdir() if p.is_file()}
    report = render_report(
        cfg,
        artifact_dir,
        summary_rows,
        best_rows,
        comparison_rows,
        flag_rows,
        missing_sources,
        runtime_sec,
        max_rss_mb,
        artifact_sizes,
        commands,
    )
    cfg.report_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.report_path.write_text(report, encoding="utf-8")
    if cfg.smoke_report_path is not None:
        cfg.smoke_report_path.parent.mkdir(parents=True, exist_ok=True)
        cfg.smoke_report_path.write_text(report, encoding="utf-8")
    logger.write("run_end", "done", cfg.replay_steps, "completed", metrics={"runtime_sec": runtime_sec, "max_rss_mb": max_rss_mb})
    return summary_json


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=f"C27_replayable_optimizer_stress_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}")
    parser.add_argument("--tasks", default="sklearn_digits,mnist,fashion_mnist")
    parser.add_argument("--trace-seeds", default="0,1")
    parser.add_argument("--replay-seeds", default="0,1")
    parser.add_argument("--trace-steps", type=int, default=24)
    parser.add_argument("--replay-steps", type=int, default=80)
    parser.add_argument("--early-steps", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--digits-train-size", type=int, default=1400)
    parser.add_argument("--image-train-size", type=int, default=2048)
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=Path("/workspace/research/cycle-replayable-optimizer-stress/artifacts"))
    parser.add_argument("--report-path", type=Path, default=Path("/workspace/reports/C27_replayable_optimizer_stress.md"))
    parser.add_argument("--smoke-report-path", type=Path, default=None)
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    cfg = Config(
        run_id=args.run_id,
        tasks=parse_csv_strings(args.tasks),
        trace_seeds=parse_csv_ints(args.trace_seeds),
        replay_seeds=parse_csv_ints(args.replay_seeds),
        trace_steps=args.trace_steps,
        replay_steps=args.replay_steps,
        early_steps=args.early_steps,
        batch_size=args.batch_size,
        rank=args.rank,
        digits_train_size=args.digits_train_size,
        image_train_size=args.image_train_size,
        torch_threads=args.torch_threads,
        output_dir=args.output_dir,
        report_path=args.report_path,
        smoke_report_path=args.smoke_report_path,
    )
    command = "uv run --with torch --with scikit-learn --with numpy --with datasets --with pillow python " + " ".join(
        shlex.quote(part) for part in [str(Path(__file__).resolve()), *list(__import__("sys").argv[1:])]
    )
    result = run(cfg, commands=[command])
    print(json.dumps(json_safe(result), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
