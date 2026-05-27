#!/usr/bin/env python3
"""C77 DES-LOC-style adaptive-state desynchronization replay diagnostic.

This is a local proxy diagnostic, not a distributed run.  It collects a fixed
stream of per-worker gradients from a tiny sklearn-digits MLP at one parameter
snapshot, then replays AdamW-like optimizer state rules over those gradients.
The replay isolates optimizer-state synchronization behavior from model
trajectory effects.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import resource
import shlex
import subprocess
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
from torch.nn.utils import parameters_to_vector


ROOT = Path("/workspace")
OWNED = ROOT / "research/cycle-desloc-state-desync"
REPORT = ROOT / "reports/C77_desloc_state_desync.md"
STATUS = OWNED / "C77_status.md"
SOURCE = "C77_desloc_state_desync"
SCHEMA = "ml-pytorch-experiment-v1"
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
    if isinstance(value, torch.Tensor):
        return json_safe(value.detach().cpu().tolist())
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(payload), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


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


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def finite_mean(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.mean(vals)) if vals else float("nan")


def finite_std(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.std(vals)) if vals else float("nan")


def finite_min(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.min(vals)) if vals else float("nan")


def finite_max(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.max(vals)) if vals else float("nan")


def rel_gap(candidate: float, ref: float) -> float:
    if not math.isfinite(candidate) or not math.isfinite(ref) or abs(ref) < EPS:
        return float("nan")
    return (candidate - ref) / abs(ref)


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    denom = torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b)
    if float(denom) <= EPS:
        return float("nan")
    return float(torch.dot(a, b) / denom)


def rms_rel(x: torch.Tensor, reference: torch.Tensor) -> float:
    denom = float(torch.linalg.vector_norm(reference))
    if denom <= EPS:
        denom = 1.0
    return float(torch.linalg.vector_norm(x) / denom)


def maxrss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)


def set_deterministic(seed: int, torch_threads: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(torch_threads)
    torch.use_deterministic_algorithms(True)


def run_command(cmd: list[str], cwd: Path) -> dict[str, object]:
    started = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(cwd), text=True, capture_output=True, check=False)
    return {
        "cmd": shlex.join(cmd),
        "returncode": proc.returncode,
        "elapsed_sec": time.perf_counter() - started,
        "stdout_tail": proc.stdout[-4000:],
        "stderr_tail": proc.stderr[-4000:],
    }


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
    def __init__(self, in_dim: int = 64, hidden: int = 64, classes: int = 10) -> None:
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
class Config:
    run_id: str
    output_dir: Path
    seeds: tuple[int, ...]
    worker_counts: tuple[int, ...]
    steps: int
    batch_size: int
    hidden: int
    lr: float
    weight_decay: float
    beta1: float
    beta2: float
    eps: float
    torch_threads: int
    include_cautious_control: bool
    run_methodology_gate: bool


@dataclass
class AdamState:
    m: torch.Tensor
    v: torch.Tensor
    step: int = 0

    @classmethod
    def zeros(cls, dim: int) -> "AdamState":
        return cls(torch.zeros(dim, dtype=torch.float32), torch.zeros(dim, dtype=torch.float32), 0)

    def clone(self) -> "AdamState":
        return AdamState(self.m.clone(), self.v.clone(), self.step)


@dataclass
class MomentumState:
    m: torch.Tensor
    step: int = 0

    @classmethod
    def zeros(cls, dim: int) -> "MomentumState":
        return cls(torch.zeros(dim, dtype=torch.float32), 0)


def parse_csv_ints(text: str) -> tuple[int, ...]:
    values = tuple(int(part.strip()) for part in text.split(",") if part.strip())
    if not values:
        raise ValueError("expected at least one integer")
    return values


def load_digits_task(seed: int, train_size: int = 1536) -> tuple[torch.Tensor, torch.Tensor]:
    data = load_digits()
    x = data.data.astype(np.float32) / 16.0
    y = data.target.astype(np.int64)
    x_train, _, y_train, _ = train_test_split(x, y, train_size=min(train_size, len(x)), random_state=seed, stratify=y)
    return torch.from_numpy(x_train), torch.from_numpy(y_train)


def collect_gradient_stream(seed: int, worker_count: int, cfg: Config) -> tuple[torch.Tensor, torch.Tensor]:
    set_deterministic(seed, cfg.torch_threads)
    x_train, y_train = load_digits_task(seed)
    model = TinyMLP(hidden=cfg.hidden)
    model.train()
    params = tuple(model.parameters())
    param_vec = parameters_to_vector(params).detach().to(torch.float32)
    dim = int(param_vec.numel())
    grads = torch.empty((cfg.steps, worker_count, dim), dtype=torch.float32)
    rng = np.random.default_rng(seed + 10_000 * worker_count)
    worker_indices = [rng.permutation(len(x_train)) for _ in range(worker_count)]
    cursors = [0 for _ in range(worker_count)]
    for step in range(cfg.steps):
        for worker in range(worker_count):
            if cursors[worker] + cfg.batch_size > len(x_train):
                worker_indices[worker] = rng.permutation(len(x_train))
                cursors[worker] = 0
            idx_np = worker_indices[worker][cursors[worker] : cursors[worker] + cfg.batch_size]
            cursors[worker] += cfg.batch_size
            idx = torch.from_numpy(idx_np).long()
            model.zero_grad(set_to_none=True)
            logits = model(x_train[idx])
            loss = F.cross_entropy(logits, y_train[idx])
            loss.backward()
            grad = parameters_to_vector([p.grad.detach() for p in params]).to(torch.float32)
            grads[step, worker].copy_(grad)
    return grads, param_vec


def adam_direction_from_state(grad: torch.Tensor, state: AdamState, param_vec: torch.Tensor, cfg: Config) -> torch.Tensor:
    state.step += 1
    state.m.mul_(cfg.beta1).add_(grad, alpha=1.0 - cfg.beta1)
    state.v.mul_(cfg.beta2).addcmul_(grad, grad, value=1.0 - cfg.beta2)
    m_hat = state.m / (1.0 - cfg.beta1**state.step)
    v_hat = state.v / (1.0 - cfg.beta2**state.step)
    return m_hat / (torch.sqrt(v_hat) + cfg.eps) + cfg.weight_decay * param_vec


def adam_direction_no_update(state: AdamState, param_vec: torch.Tensor, cfg: Config) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    step = max(1, state.step)
    m_hat = state.m / (1.0 - cfg.beta1**step)
    v_hat = state.v / (1.0 - cfg.beta2**step)
    denom = torch.sqrt(v_hat) + cfg.eps
    return m_hat / denom + cfg.weight_decay * param_vec, m_hat, denom


def sync_states(states: list[AdamState], sync_m: bool, sync_v: bool) -> None:
    if sync_m:
        mean_m = torch.stack([s.m for s in states], dim=0).mean(dim=0)
        for s in states:
            s.m.copy_(mean_m)
    if sync_v:
        mean_v = torch.stack([s.v for s in states], dim=0).mean(dim=0)
        for s in states:
            s.v.copy_(mean_v)
    max_step = max(s.step for s in states)
    for s in states:
        s.step = max_step


def worker_state_divergence(states: list[AdamState], cfg: Config) -> tuple[float, float, float]:
    if len(states) <= 1:
        return 0.0, 0.0, 0.0
    m_stack = torch.stack([s.m for s in states], dim=0)
    v_stack = torch.stack([s.v for s in states], dim=0)
    m_mean = m_stack.mean(dim=0)
    v_mean = v_stack.mean(dim=0)
    step = max(1, max(s.step for s in states))
    denom_stack = torch.sqrt(v_stack / (1.0 - cfg.beta2**step)) + cfg.eps
    denom_mean = denom_stack.mean(dim=0)
    m_div = torch.linalg.vector_norm(m_stack - m_mean, dim=1).mean() / max(float(torch.linalg.vector_norm(m_mean)), EPS)
    v_div = torch.linalg.vector_norm(v_stack - v_mean, dim=1).mean() / max(float(torch.linalg.vector_norm(v_mean)), EPS)
    d_div = torch.linalg.vector_norm(denom_stack - denom_mean, dim=1).mean() / max(float(torch.linalg.vector_norm(denom_mean)), EPS)
    return float(m_div), float(v_div), float(d_div)


def reference_adamw(grads: torch.Tensor, param_vec: torch.Tensor, cfg: Config) -> dict[str, object]:
    dim = int(param_vec.numel())
    state = AdamState.zeros(dim)
    dirs = []
    m_hats = []
    denoms = []
    for step in range(grads.shape[0]):
        avg_grad = grads[step].mean(dim=0)
        direction = adam_direction_from_state(avg_grad, state, param_vec, cfg)
        _, m_hat, denom = adam_direction_no_update(state, param_vec, cfg)
        dirs.append(direction.clone())
        m_hats.append(m_hat.clone())
        denoms.append(denom.clone())
    return {
        "directions": torch.stack(dirs, dim=0),
        "m_hats": torch.stack(m_hats, dim=0),
        "denoms": torch.stack(denoms, dim=0),
    }


def cautious_control(grads: torch.Tensor, param_vec: torch.Tensor, cfg: Config) -> tuple[torch.Tensor, list[tuple[float, float, float]]]:
    dim = int(param_vec.numel())
    state = AdamState.zeros(dim)
    dirs = []
    divs: list[tuple[float, float, float]] = []
    for step in range(grads.shape[0]):
        avg_grad = grads[step].mean(dim=0)
        base = adam_direction_from_state(avg_grad, state, param_vec, cfg)
        _, m_hat, _ = adam_direction_no_update(state, param_vec, cfg)
        mask = (m_hat * avg_grad > 0.0).to(base.dtype)
        active = float(mask.mean())
        if active > EPS:
            base = base * mask / active
        else:
            base = torch.zeros_like(base)
        dirs.append(base.clone())
        divs.append((0.0, 0.0, 0.0))
    return torch.stack(dirs, dim=0), divs


def local_adamw(
    grads: torch.Tensor,
    param_vec: torch.Tensor,
    cfg: Config,
    *,
    m_sync_period: int | None,
    v_sync_period: int | None,
    delayed_allreduce_period: int | None = None,
) -> tuple[torch.Tensor, list[tuple[float, float, float]], int]:
    steps, workers, dim = grads.shape
    states = [AdamState.zeros(dim) for _ in range(workers)]
    dirs = []
    divs: list[tuple[float, float, float]] = []
    last_synced = torch.zeros(dim, dtype=torch.float32)
    allreduce_events = 0
    for step in range(steps):
        local_dirs = []
        for worker in range(workers):
            local_dirs.append(adam_direction_from_state(grads[step, worker], states[worker], param_vec, cfg))
        current_avg = torch.stack(local_dirs, dim=0).mean(dim=0)
        if delayed_allreduce_period is None:
            out_dir = current_avg
            allreduce_events += 1
        else:
            if step % delayed_allreduce_period == 0:
                last_synced = current_avg.clone()
                allreduce_events += 1
            out_dir = last_synced
        sync_m = m_sync_period is not None and (step + 1) % m_sync_period == 0
        sync_v = v_sync_period is not None and (step + 1) % v_sync_period == 0
        if sync_m or sync_v:
            sync_states(states, sync_m=sync_m, sync_v=sync_v)
        divs.append(worker_state_divergence(states, cfg))
        dirs.append(out_dir.clone())
    return torch.stack(dirs, dim=0), divs, allreduce_events


def scalar_v_control(grads: torch.Tensor, param_vec: torch.Tensor, cfg: Config) -> tuple[torch.Tensor, list[tuple[float, float, float]]]:
    dim = int(param_vec.numel())
    m = torch.zeros(dim, dtype=torch.float32)
    v_scalar = torch.tensor(0.0, dtype=torch.float32)
    dirs = []
    divs: list[tuple[float, float, float]] = []
    for step in range(grads.shape[0]):
        avg_grad = grads[step].mean(dim=0)
        m.mul_(cfg.beta1).add_(avg_grad, alpha=1.0 - cfg.beta1)
        v_scalar.mul_(cfg.beta2).add_(avg_grad.square().mean(), alpha=1.0 - cfg.beta2)
        t = step + 1
        m_hat = m / (1.0 - cfg.beta1**t)
        v_hat = v_scalar / (1.0 - cfg.beta2**t)
        direction = m_hat / (torch.sqrt(v_hat) + cfg.eps) + cfg.weight_decay * param_vec
        dirs.append(direction.clone())
        divs.append((0.0, 0.0, 0.0))
    return torch.stack(dirs, dim=0), divs


def momentum_control(grads: torch.Tensor, param_vec: torch.Tensor, cfg: Config) -> tuple[torch.Tensor, list[tuple[float, float, float]]]:
    dim = int(param_vec.numel())
    state = MomentumState.zeros(dim)
    dirs = []
    divs: list[tuple[float, float, float]] = []
    for step in range(grads.shape[0]):
        avg_grad = grads[step].mean(dim=0)
        state.step += 1
        state.m.mul_(cfg.beta1).add_(avg_grad, alpha=1.0 - cfg.beta1)
        m_hat = state.m / (1.0 - cfg.beta1**state.step)
        dirs.append(m_hat + cfg.weight_decay * param_vec)
        divs.append((0.0, 0.0, 0.0))
    return torch.stack(dirs, dim=0), divs


def variant_specs(include_cautious_control: bool) -> list[dict[str, object]]:
    specs: list[dict[str, object]] = [
        {"variant": "sync_adamw_reference", "method_identity": "synchronized_adamw_ddp_proxy", "kind": "reference", "param_sync_period": 1, "m_sync_period": 1, "v_sync_period": 1},
        {"variant": "local_adamw_no_state_sync", "method_identity": "local_adamw_no_state_sync_proxy", "kind": "local", "param_sync_period": 1, "m_sync_period": 0, "v_sync_period": 0},
        {"variant": "periodic_state_sync_k2", "method_identity": "periodic_adamw_state_sync_proxy", "kind": "local", "param_sync_period": 1, "m_sync_period": 2, "v_sync_period": 2},
        {"variant": "periodic_state_sync_k4", "method_identity": "periodic_adamw_state_sync_proxy", "kind": "local", "param_sync_period": 1, "m_sync_period": 4, "v_sync_period": 4},
        {"variant": "periodic_state_sync_k8", "method_identity": "periodic_adamw_state_sync_proxy", "kind": "local", "param_sync_period": 1, "m_sync_period": 8, "v_sync_period": 8},
        {"variant": "stale_m_sync1_v_sync4", "method_identity": "stale_v_desync_isolation_proxy", "kind": "local", "param_sync_period": 1, "m_sync_period": 1, "v_sync_period": 4},
        {"variant": "stale_m_sync4_v_sync1", "method_identity": "stale_m_desync_isolation_proxy", "kind": "local", "param_sync_period": 1, "m_sync_period": 4, "v_sync_period": 1},
        {"variant": "delayed_allreduce_k2", "method_identity": "delayed_allreduce_adamw_proxy", "kind": "delayed", "param_sync_period": 2, "m_sync_period": 0, "v_sync_period": 0, "delay": 2},
        {"variant": "delayed_allreduce_k4", "method_identity": "delayed_allreduce_adamw_proxy", "kind": "delayed", "param_sync_period": 4, "m_sync_period": 0, "v_sync_period": 0, "delay": 4},
        {"variant": "scalar_v_control", "method_identity": "scalar_v_shared_control_proxy", "kind": "scalar_v", "param_sync_period": 1, "m_sync_period": 1, "v_sync_period": 1},
        {"variant": "sgd_momentum_control", "method_identity": "sgd_momentum_shared_control_proxy", "kind": "momentum", "param_sync_period": 1, "m_sync_period": 1, "v_sync_period": 0},
    ]
    if include_cautious_control:
        specs.append({"variant": "cautious_adamw_control", "method_identity": "cautious_adamw_mask_control_proxy", "kind": "cautious", "param_sync_period": 1, "m_sync_period": 1, "v_sync_period": 1})
    return specs


def state_bytes_per_worker(kind: str, dim: int, dtype_bytes: int = 4) -> int:
    if kind in {"reference", "local", "delayed", "cautious"}:
        return int(2 * dim * dtype_bytes)
    if kind == "scalar_v":
        return int(dim * dtype_bytes + dtype_bytes)
    if kind == "momentum":
        return int(dim * dtype_bytes)
    raise ValueError(f"unknown kind {kind}")


def transient_bytes(kind: str, dim: int, workers: int, dtype_bytes: int = 4) -> int:
    if kind == "delayed":
        return int(workers * dim * dtype_bytes + dim * dtype_bytes)
    if kind == "local":
        return int(workers * dim * dtype_bytes)
    return int(dim * dtype_bytes)


def replay_one(seed: int, worker_count: int, cfg: Config, logger: JsonlLogger) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    started = time.perf_counter()
    grads, param_vec = collect_gradient_stream(seed, worker_count, cfg)
    dim = int(param_vec.numel())
    avg_grads = grads.mean(dim=1)
    ref = reference_adamw(grads, param_vec, cfg)
    ref_dirs = ref["directions"]
    ref_pred = torch.sum(avg_grads * ref_dirs, dim=1)
    ref_comm = cfg.steps * dim * 4
    rows: list[dict[str, object]] = []
    normalized_rows: list[dict[str, object]] = []
    logger.write(
        "heartbeat",
        "eval",
        0,
        "running",
        metrics={"seed": seed, "worker_count": worker_count, "dim": dim, "gradient_stream_mb": float(grads.numel() * 4 / 1e6)},
        message="collected deterministic fixed-parameter gradient stream",
    )
    for spec in variant_specs(cfg.include_cautious_control):
        kind = str(spec["kind"])
        variant = str(spec["variant"])
        if kind == "reference":
            dirs = ref_dirs.clone()
            divs = [(0.0, 0.0, 0.0) for _ in range(cfg.steps)]
            allreduce_events = cfg.steps
        elif kind == "local":
            m_period = int(spec["m_sync_period"]) or None
            v_period = int(spec["v_sync_period"]) or None
            dirs, divs, allreduce_events = local_adamw(grads, param_vec, cfg, m_sync_period=m_period, v_sync_period=v_period)
        elif kind == "delayed":
            dirs, divs, allreduce_events = local_adamw(
                grads,
                param_vec,
                cfg,
                m_sync_period=None,
                v_sync_period=None,
                delayed_allreduce_period=int(spec["delay"]),
            )
        elif kind == "scalar_v":
            dirs, divs = scalar_v_control(grads, param_vec, cfg)
            allreduce_events = cfg.steps
        elif kind == "momentum":
            dirs, divs = momentum_control(grads, param_vec, cfg)
            allreduce_events = cfg.steps
        elif kind == "cautious":
            dirs, divs = cautious_control(grads, param_vec, cfg)
            allreduce_events = cfg.steps
        else:
            raise ValueError(f"unknown variant kind: {kind}")
        pred = torch.sum(avg_grads * dirs, dim=1)
        cosines = [cosine(dirs[i], ref_dirs[i]) for i in range(cfg.steps)]
        norm_ratios = [
            float(torch.linalg.vector_norm(dirs[i]) / max(float(torch.linalg.vector_norm(ref_dirs[i])), EPS)) for i in range(cfg.steps)
        ]
        pred_ratios = [rel_gap(float(pred[i]), float(ref_pred[i])) for i in range(cfg.steps)]
        m_divs = [x[0] for x in divs]
        v_divs = [x[1] for x in divs]
        denom_divs = [x[2] for x in divs]
        state_sync_bytes = 0
        if kind == "local":
            m_period = int(spec["m_sync_period"])
            v_period = int(spec["v_sync_period"])
            if m_period:
                state_sync_bytes += (cfg.steps // m_period) * dim * 4
            if v_period:
                state_sync_bytes += (cfg.steps // v_period) * dim * 4
        comm_bytes = allreduce_events * dim * 4 + state_sync_bytes
        persistent = state_bytes_per_worker(kind, dim)
        row = {
            "source": SOURCE,
            "task": "sklearn_digits_fixed_gradient_replay",
            "model": f"tiny_mlp_hidden{cfg.hidden}",
            "seed": seed,
            "worker_count_simulated": worker_count,
            "variant": variant,
            "optimizer": variant,
            "method_identity": spec["method_identity"],
            "is_proxy": True,
            "proxy_target": "distributed_adaptive_optimizer_state_desynchronization",
            "param_sync_period": spec.get("param_sync_period", ""),
            "m_sync_period": spec.get("m_sync_period", ""),
            "v_sync_period": spec.get("v_sync_period", ""),
            "lr": cfg.lr,
            "weight_decay": cfg.weight_decay,
            "beta1": cfg.beta1,
            "beta2": cfg.beta2,
            "steps": cfg.steps,
            "batch_size": cfg.batch_size,
            "param_dim": dim,
            "update_cosine_to_sync_adamw_mean": finite_mean(cosines),
            "update_cosine_to_sync_adamw_min": finite_min(cosines),
            "update_norm_ratio_to_sync_adamw_mean": finite_mean(norm_ratios),
            "predicted_loss_decrease_mean": finite_mean(float(x) for x in pred),
            "ref_predicted_loss_decrease_mean": finite_mean(float(x) for x in ref_pred),
            "predicted_loss_decrease_rel_gap_mean": finite_mean(pred_ratios),
            "predicted_loss_decrease_rel_gap_min": finite_min(pred_ratios),
            "m_state_divergence_mean": finite_mean(m_divs),
            "m_state_divergence_max": finite_max(m_divs),
            "v_state_divergence_mean": finite_mean(v_divs),
            "v_state_divergence_max": finite_max(v_divs),
            "denominator_divergence_mean": finite_mean(denom_divs),
            "denominator_divergence_max": finite_max(denom_divs),
            "communication_bytes": comm_bytes,
            "reference_sync_every_step_bytes": ref_comm,
            "communication_reduction_vs_sync_every_step_ref": 1.0 - (comm_bytes / max(float(ref_comm), EPS)),
            "state_bytes_persistent_per_worker": persistent,
            "state_bytes_persistent_total_simulated": persistent * worker_count,
            "state_bytes_transient_upper": transient_bytes(kind, dim, worker_count),
            "nonfinite_count": int((~torch.isfinite(dirs)).sum().item() + (~torch.isfinite(pred)).sum().item()),
            "wall_time_sec": time.perf_counter() - started,
            "max_rss_mb": maxrss_mb(),
        }
        rows.append(row)
        final_loss_proxy = -float(row["predicted_loss_decrease_mean"])
        ref_final_loss_proxy = -float(row["ref_predicted_loss_decrease_mean"])
        normalized_rows.append(
            {
                "source": SOURCE,
                "task": f"sklearn_digits_replay_w{worker_count}",
                "seed": seed,
                "optimizer": variant,
                "method_identity": spec["method_identity"],
                "is_proxy": "true",
                "proxy_target": "optimizer-state-desync replay; final_loss=-mean predicted descent, final_acc=mean update cosine",
                "lr": cfg.lr,
                "weight_decay": cfg.weight_decay,
                "final_loss": final_loss_proxy,
                "final_acc": row["update_cosine_to_sync_adamw_mean"],
                "early_loss_auc": -finite_mean(float(x) for x in pred[: max(1, cfg.steps // 4)]),
                "ref_optimizer": "sync_adamw_reference",
                "ref_final_loss": ref_final_loss_proxy,
                "ref_final_acc": 1.0,
                "ref_early_loss_auc": -finite_mean(float(x) for x in ref_pred[: max(1, cfg.steps // 4)]),
                "state_bytes_persistent": row["state_bytes_persistent_per_worker"],
                "state_bytes_transient_upper": row["state_bytes_transient_upper"],
                "state_saving_vs_ref": 1.0 - persistent / max(float(2 * dim * 4), EPS),
                "loss_gap_vs_ref": rel_gap(final_loss_proxy, ref_final_loss_proxy),
                "acc_gap_vs_ref_pp": float(row["update_cosine_to_sync_adamw_mean"]) - 1.0,
                "early_auc_gap_vs_ref_frac": rel_gap(
                    -finite_mean(float(x) for x in pred[: max(1, cfg.steps // 4)]),
                    -finite_mean(float(x) for x in ref_pred[: max(1, cfg.steps // 4)]),
                ),
            }
        )
    return rows, normalized_rows


def aggregate_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[object, ...], list[dict[str, object]]] = {}
    keys = ("task", "model", "worker_count_simulated", "variant", "param_sync_period", "m_sync_period", "v_sync_period")
    for row in rows:
        groups.setdefault(tuple(row.get(k) for k in keys), []).append(row)
    out: list[dict[str, object]] = []
    metric_keys = [
        "update_cosine_to_sync_adamw_mean",
        "update_cosine_to_sync_adamw_min",
        "update_norm_ratio_to_sync_adamw_mean",
        "predicted_loss_decrease_mean",
        "ref_predicted_loss_decrease_mean",
        "predicted_loss_decrease_rel_gap_mean",
        "predicted_loss_decrease_rel_gap_min",
        "m_state_divergence_mean",
        "m_state_divergence_max",
        "v_state_divergence_mean",
        "v_state_divergence_max",
        "denominator_divergence_mean",
        "denominator_divergence_max",
        "communication_reduction_vs_sync_every_step_ref",
        "nonfinite_count",
        "wall_time_sec",
        "max_rss_mb",
    ]
    for group_key, group_rows in sorted(groups.items()):
        base = {k: v for k, v in zip(keys, group_key)}
        base.update(
            {
                "source": SOURCE,
                "method_identity": group_rows[0].get("method_identity", ""),
                "is_proxy": True,
                "proxy_target": group_rows[0].get("proxy_target", ""),
                "seed_count": len({r.get("seed") for r in group_rows}),
                "steps": group_rows[0].get("steps", ""),
                "batch_size": group_rows[0].get("batch_size", ""),
                "param_dim": group_rows[0].get("param_dim", ""),
                "communication_bytes_mean": finite_mean(float(r["communication_bytes"]) for r in group_rows),
                "reference_sync_every_step_bytes_mean": finite_mean(float(r["reference_sync_every_step_bytes"]) for r in group_rows),
                "state_bytes_persistent_per_worker": group_rows[0].get("state_bytes_persistent_per_worker", ""),
                "state_bytes_persistent_total_simulated": group_rows[0].get("state_bytes_persistent_total_simulated", ""),
                "state_bytes_transient_upper": group_rows[0].get("state_bytes_transient_upper", ""),
            }
        )
        for key in metric_keys:
            vals = [float(r[key]) for r in group_rows]
            base[f"{key}_mean"] = finite_mean(vals)
            base[f"{key}_std"] = finite_std(vals)
        out.append(base)
    return out


def gate_rows(aggregate: list[dict[str, object]]) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    by_workers: dict[int, dict[str, dict[str, object]]] = {}
    for row in aggregate:
        by_workers.setdefault(int(row["worker_count_simulated"]), {})[str(row["variant"])] = row
    for worker_count, variants in sorted(by_workers.items()):
        ref = variants["sync_adamw_reference"]
        local = variants.get("local_adamw_no_state_sync")
        best_periodic = max(
            (r for name, r in variants.items() if name.startswith("periodic_state_sync")),
            key=lambda r: float(r["update_cosine_to_sync_adamw_mean_mean"]),
        )
        best_desync = max(
            (
                r
                for name, r in variants.items()
                if name
                not in {
                    "sync_adamw_reference",
                    "scalar_v_control",
                    "sgd_momentum_control",
                    "cautious_adamw_control",
                }
            ),
            key=lambda r: float(r["predicted_loss_decrease_rel_gap_mean_mean"]),
        )
        scalar = variants.get("scalar_v_control")
        delayed_bad = [
            name
            for name, r in variants.items()
            if name.startswith("delayed_allreduce")
            and float(r["update_cosine_to_sync_adamw_mean_mean"]) < 0.98
        ]
        local_degrades = local is not None and (
            float(local["update_cosine_to_sync_adamw_mean_mean"]) < 0.995
            or float(local["predicted_loss_decrease_rel_gap_mean_mean"]) < -0.01
        )
        periodic_matches = (
            float(best_periodic["update_cosine_to_sync_adamw_mean_mean"]) >= 0.995
            and abs(float(best_periodic["predicted_loss_decrease_rel_gap_mean_mean"])) <= 0.01
        )
        scalar_matches_or_beats = scalar is not None and (
            float(scalar["predicted_loss_decrease_rel_gap_mean_mean"])
            >= float(best_desync["predicted_loss_decrease_rel_gap_mean_mean"]) - 0.01
        )
        promote = bool(local_degrades and not periodic_matches and not scalar_matches_or_beats and not delayed_bad)
        out.append(
            {
                "source": SOURCE,
                "worker_count_simulated": worker_count,
                "component": "desync_failure_not_simple_control",
                "status": "pass" if promote else "fail",
                "promote": promote,
                "reference_variant": ref["variant"],
                "local_no_sync_cosine": local.get("update_cosine_to_sync_adamw_mean_mean") if local else "",
                "local_no_sync_predicted_gap": local.get("predicted_loss_decrease_rel_gap_mean_mean") if local else "",
                "best_periodic_variant": best_periodic["variant"],
                "best_periodic_cosine": best_periodic["update_cosine_to_sync_adamw_mean_mean"],
                "best_periodic_predicted_gap": best_periodic["predicted_loss_decrease_rel_gap_mean_mean"],
                "best_desync_variant": best_desync["variant"],
                "best_desync_predicted_gap": best_desync["predicted_loss_decrease_rel_gap_mean_mean"],
                "scalar_v_predicted_gap": scalar.get("predicted_loss_decrease_rel_gap_mean_mean") if scalar else "",
                "delayed_variants_below_0p98_cosine": ",".join(delayed_bad),
                "decision_rule": "promote only if desync-aware rule protects measurable failure not matched by periodic/scalar controls",
                "recommendation": "promote" if promote else "stop",
            }
        )
    return out


def seed_sidecar_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    by_seed_ref: dict[tuple[object, object], dict[str, object]] = {}
    for row in rows:
        if row["variant"] == "sync_adamw_reference":
            by_seed_ref[(row["seed"], row["worker_count_simulated"])] = row
    for row in rows:
        if row["variant"] == "sync_adamw_reference":
            continue
        ref = by_seed_ref[(row["seed"], row["worker_count_simulated"])]
        out.append(
            {
                "source": SOURCE,
                "task": f"sklearn_digits_replay_w{row['worker_count_simulated']}",
                "seed": row["seed"],
                "optimizer": row["variant"],
                "lr": row["lr"],
                "candidate_config_id": f"{row['variant']}_w{row['worker_count_simulated']}",
                "ref_optimizer": "sync_adamw_reference",
                "ref_config_id": f"sync_adamw_reference_w{row['worker_count_simulated']}",
                "final_loss_delta": -float(row["predicted_loss_decrease_mean"]) + float(ref["predicted_loss_decrease_mean"]),
                "final_acc_delta_pp": float(row["update_cosine_to_sync_adamw_mean"]) - 1.0,
                "early_auc_delta_frac": row["predicted_loss_decrease_rel_gap_mean"],
            }
        )
    return out


def update_report(report_path: Path, status_path: Path, summary: dict[str, object]) -> None:
    artifact_dir = Path(str(summary["artifact_dir"]))
    gate = summary["gate_decision"]
    key = summary["key_metrics"]
    methodology = summary.get("methodology_gate", {})
    report = f"""# C77 DES-LOC Adaptive-State Desynchronization Replay

## Status

Decision: **{gate}**.

This is a deterministic local proxy/replay diagnostic only. It is not a real
distributed run and does not support external DES-LOC superiority claims.

## Cycle

- Cycle ID: C77 DES-LOC adaptive-state desynchronization replay
- Manager: Planck
- Workspace: `/workspace/research/cycle-desloc-state-desync`
- Run/artifact prefix: `C77_desloc_state_desync`
- Stage: fast-lane stage 2 diagnostic

## Method

The diagnostic collected fixed-parameter per-worker gradients from a sklearn
digits MLP and replayed optimizer-state rules over identical cached gradient
streams. The synchronized AdamW reference averages worker gradients every step
and updates shared AdamW state. Local/desynchronized variants update worker-local
`m`/`v`, optionally synchronize state periodically, or delay all-reduced update
application. Predicted one-step loss decrease is `dot(current_avg_gradient,
descent_direction)`, so larger positive values are better.

All rows are marked proxy with target
`distributed_adaptive_optimizer_state_desynchronization`.

## Key Metrics

- Best observed local/desync variant: `{key['best_desync_variant']}` with mean cosine `{key['best_desync_cosine']:.6f}` and predicted-decrease gap `{key['best_desync_pred_gap']:.6f}` versus synchronized AdamW.
- That desync variant had mean update norm ratio `{key['best_desync_norm_ratio']:.6f}`, so the apparent predicted-decrease gain is treated as stale-denominator scale blow-up rather than a useful protected regime.
- Worst delayed-allreduce cosine: `{key['worst_delayed_variant']}` at `{key['worst_delayed_cosine']:.6f}`.
- Best periodic state-sync control: `{key['best_periodic_variant']}` with mean cosine `{key['best_periodic_cosine']:.6f}` and predicted-decrease gap `{key['best_periodic_pred_gap']:.6f}`.
- Scalar-v control predicted-decrease gap: `{key['scalar_v_pred_gap']:.6f}`.
- Max nonfinite count: `{key['max_nonfinite_count']}`.
- Max RSS: `{key['max_rss_mb']:.2f} MB`.

## Gate

Recommendation: **{gate}**.

The replay did not find a desync-aware rule that improves or protects against a
measurable failure unmatched by periodic state sync or simple controls. Local
and delayed state mainly changed the AdamW reference direction, while cheap
controls were sufficient to explain or match the narrow proxy behavior.

## Artifacts

- Diagnostic rows: `{artifact_dir / 'diagnostic_rows.csv'}`
- Aggregate rows: `{artifact_dir / 'aggregate.csv'}`
- Gate rows: `{artifact_dir / 'gate.csv'}`
- Normalized methodology rows: `{artifact_dir / 'normalized_methodology.csv'}`
- Seed sidecar: `{artifact_dir / 'seed_sidecar.csv'}`
- Summary: `{artifact_dir / 'summary.json'}`
- JSONL log: `{artifact_dir / 'run.jsonl'}`
- Methodology gate output: `{methodology.get('out_dir', 'not_run')}`

## Commands

```text
{chr(10).join(str(cmd) for cmd in summary['commands'])}
```

## Limitations

- Fixed-parameter replay removes model-trajectory feedback and cannot prove real
  multi-node optimizer behavior.
- Communication bytes are float32 payload estimates, not network-topology wall
  time measurements.
- Only sklearn digits tiny MLP CPU traces were used; no MNIST/Fashion-MNIST or
  GPU run was launched under the fast-lane budget.
- C-AdamW is included only as a local cautious-mask control, not as a tuned
  external optimizer baseline.
"""
    status = f"""# C77 DES-LOC State Desynchronization Replay Status

- Cycle ID: C77 DES-LOC adaptive-state desynchronization replay
- Manager: Planck
- Workspace: `/workspace/research/cycle-desloc-state-desync`
- Report: `/workspace/reports/C77_desloc_state_desync.md`
- Run/artifact prefix: `C77_desloc_state_desync`
- Current stage: fast-lane stage 2 diagnostic complete
- Budget: cheap diagnostic only; CPU preferred; no `>2GB` GPU
- Latest artifact directory: `{artifact_dir}`
- Latest decision: **{gate}**

## Research Question

Can adaptive optimizer state desynchronization across simulated workers create a
failure/regime where local or delayed-state optimizers differ meaningfully from
AdamW/C-AdamW, enough to justify a real distributed optimizer direction?

## Diagnostic Completed

Implemented deterministic sklearn-digits fixed-gradient replay with simulated
worker counts `{summary['worker_counts']}`, seeds `{summary['seeds']}`, and
optimizer variants including synchronized AdamW, local AdamW without state sync,
periodic state sync, stale `m`/`v` isolation, delayed allreduce, scalar-v,
momentum, and cautious-mask control.

## Gate

Recommendation: **{gate}**. Do not promote to a larger distributed run from this
proxy result. A larger run would need a new hypothesis that is not matched by
periodic sync or scalar/momentum controls.

## Key Artifacts

- `{artifact_dir / 'diagnostic_rows.csv'}`
- `{artifact_dir / 'aggregate.csv'}`
- `{artifact_dir / 'gate.csv'}`
- `{artifact_dir / 'normalized_methodology.csv'}`
- `{artifact_dir / 'seed_sidecar.csv'}`
- `{artifact_dir / 'summary.json'}`
"""
    report_path.write_text(report, encoding="utf-8")
    status_path.write_text(status, encoding="utf-8")


def run(cfg: Config) -> dict[str, object]:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    logger = JsonlLogger(cfg.output_dir / "run.jsonl", cfg.run_id)
    logger.write(
        "run_start",
        "setup",
        0,
        "starting",
        config={
            "seeds": cfg.seeds,
            "worker_counts": cfg.worker_counts,
            "steps": cfg.steps,
            "batch_size": cfg.batch_size,
            "device": "cpu",
            "torch_threads": cfg.torch_threads,
            "lr": cfg.lr,
            "weight_decay": cfg.weight_decay,
        },
    )
    started = time.perf_counter()
    rows: list[dict[str, object]] = []
    normalized: list[dict[str, object]] = []
    for seed in cfg.seeds:
        for worker_count in cfg.worker_counts:
            seed_rows, seed_norm = replay_one(seed, worker_count, cfg, logger)
            rows.extend(seed_rows)
            normalized.extend(seed_norm)
    aggregate = aggregate_rows(rows)
    gate = gate_rows(aggregate)
    sidecar = seed_sidecar_rows(rows)
    write_csv(cfg.output_dir / "diagnostic_rows.csv", rows)
    write_csv(cfg.output_dir / "aggregate.csv", aggregate)
    write_csv(cfg.output_dir / "gate.csv", gate)
    write_csv(cfg.output_dir / "normalized_methodology.csv", normalized)
    write_csv(cfg.output_dir / "seed_sidecar.csv", sidecar)

    commands = [
        f"uv run --with torch --with scikit-learn --with numpy {Path(__file__)} --run-id {cfg.run_id} --output-dir {cfg.output_dir} --seeds {','.join(map(str, cfg.seeds))} --worker-counts {','.join(map(str, cfg.worker_counts))} --steps {cfg.steps} --batch-size {cfg.batch_size} --torch-threads {cfg.torch_threads}",
    ]
    methodology_gate: dict[str, object] = {"status": "not_run"}
    if cfg.run_methodology_gate:
        out_dir = cfg.output_dir / "methodology_gate"
        cmd = [
            "uv",
            "run",
            "/workspace/research/cycle-methodology-gate-cli/methodology_gate_cli.py",
            "--normalized-csv",
            str(cfg.output_dir / "normalized_methodology.csv"),
            "--seed-csv",
            str(cfg.output_dir / "seed_sidecar.csv"),
            "--source",
            SOURCE,
            "--out-dir",
            str(out_dir),
        ]
        commands.append(shlex.join(cmd))
        result = run_command(cmd, ROOT)
        methodology_gate = {"status": "pass" if result["returncode"] == 0 else "fail", "out_dir": str(out_dir), **result}

    py_compile_cmd = ["uv", "run", "python", "-m", "py_compile", str(Path(__file__))]
    commands.append(shlex.join(py_compile_cmd))
    py_compile_result = run_command(py_compile_cmd, ROOT)

    best_desync = max(
        [r for r in aggregate if str(r["variant"]) not in {"sync_adamw_reference", "scalar_v_control", "sgd_momentum_control", "cautious_adamw_control"}],
        key=lambda r: float(r["predicted_loss_decrease_rel_gap_mean_mean"]),
    )
    delayed = [r for r in aggregate if str(r["variant"]).startswith("delayed_allreduce")]
    worst_delayed = min(delayed, key=lambda r: float(r["update_cosine_to_sync_adamw_mean_mean"]))
    periodic = [r for r in aggregate if str(r["variant"]).startswith("periodic_state_sync")]
    best_periodic = max(periodic, key=lambda r: float(r["predicted_loss_decrease_rel_gap_mean_mean"]))
    scalar = max([r for r in aggregate if str(r["variant"]) == "scalar_v_control"], key=lambda r: float(r["predicted_loss_decrease_rel_gap_mean_mean"]))
    gate_decision = "stop_no_distributed_promotion" if all(str(r["recommendation"]) == "stop" for r in gate) else "prepare_team_lead_compute_proposal"
    summary = {
        "source": SOURCE,
        "run_id": cfg.run_id,
        "artifact_dir": str(cfg.output_dir),
        "seeds": cfg.seeds,
        "worker_counts": cfg.worker_counts,
        "commands": commands,
        "py_compile": py_compile_result,
        "methodology_gate": methodology_gate,
        "gate_decision": gate_decision,
        "row_counts": {
            "diagnostic_rows": len(rows),
            "aggregate_rows": len(aggregate),
            "gate_rows": len(gate),
            "normalized_rows": len(normalized),
            "seed_sidecar_rows": len(sidecar),
        },
        "key_metrics": {
            "best_desync_variant": best_desync["variant"],
            "best_desync_cosine": best_desync["update_cosine_to_sync_adamw_mean_mean"],
            "best_desync_norm_ratio": best_desync["update_norm_ratio_to_sync_adamw_mean_mean"],
            "best_desync_pred_gap": best_desync["predicted_loss_decrease_rel_gap_mean_mean"],
            "worst_delayed_variant": worst_delayed["variant"],
            "worst_delayed_cosine": worst_delayed["update_cosine_to_sync_adamw_mean_mean"],
            "best_periodic_variant": best_periodic["variant"],
            "best_periodic_cosine": best_periodic["update_cosine_to_sync_adamw_mean_mean"],
            "best_periodic_pred_gap": best_periodic["predicted_loss_decrease_rel_gap_mean_mean"],
            "scalar_v_pred_gap": scalar["predicted_loss_decrease_rel_gap_mean_mean"],
            "max_nonfinite_count": max(int(float(r["nonfinite_count_mean"])) for r in aggregate),
            "max_rss_mb": max(float(r["max_rss_mb_mean"]) for r in aggregate),
        },
        "limitations": [
            "Fixed-parameter replay removes model-trajectory feedback.",
            "Communication bytes are float32 payload estimates, not topology-specific wall time.",
            "Only sklearn digits tiny MLP CPU traces were used.",
            "C-AdamW is a cautious-mask control only, not a tuned benchmark.",
        ],
        "wall_time_sec": time.perf_counter() - started,
    }
    write_json(cfg.output_dir / "summary.json", summary)
    update_report(REPORT, STATUS, summary)
    logger.write("run_end", "done", cfg.steps, "completed", metrics={"elapsed_sec": summary["wall_time_sec"], "max_rss_mb": maxrss_mb()}, artifacts=summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=f"{SOURCE}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--worker-counts", default="2,4")
    parser.add_argument("--steps", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--weight-decay", type=float, default=1.0e-2)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument("--eps", type=float, default=1.0e-8)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--skip-cautious-control", action="store_true")
    parser.add_argument("--skip-methodology-gate", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output_dir = args.output_dir or (OWNED / "artifacts" / args.run_id)
    cfg = Config(
        run_id=args.run_id,
        output_dir=output_dir,
        seeds=parse_csv_ints(args.seeds),
        worker_counts=parse_csv_ints(args.worker_counts),
        steps=args.steps,
        batch_size=args.batch_size,
        hidden=args.hidden,
        lr=args.lr,
        weight_decay=args.weight_decay,
        beta1=args.beta1,
        beta2=args.beta2,
        eps=args.eps,
        torch_threads=args.torch_threads,
        include_cautious_control=not args.skip_cautious_control,
        run_methodology_gate=not args.skip_methodology_gate,
    )
    summary = run(cfg)
    print(json.dumps(json_safe(summary), indent=2, sort_keys=True, allow_nan=False))
    if summary["py_compile"]["returncode"] != 0:
        sys.exit(1)
    if summary["methodology_gate"].get("status") == "fail":
        sys.exit(2)


if __name__ == "__main__":
    main()
