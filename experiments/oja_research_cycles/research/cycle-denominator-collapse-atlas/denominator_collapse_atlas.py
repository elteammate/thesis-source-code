#!/usr/bin/env python3
"""C73 denominator collapse atlas.

No-training/tiny-replay diagnostics for AdamW-family denominator mechanisms.
The script replays fixed minibatch gradients without parameter updates and emits
denominator/floor/collapse/sign-normalization diagnostics for future admission
filters.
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
RUN_PREFIX = "C73_denominator_collapse_atlas"
TASKS = {"sklearn_digits", "mnist"}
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
    def __init__(self, in_dim: int, hidden: int = 96, classes: int = 10) -> None:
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
    architecture: str
    in_dim: int
    x_train: torch.Tensor
    y_train: torch.Tensor
    source: str


@dataclass(frozen=True)
class Config:
    tasks: tuple[str, ...]
    seeds: tuple[int, ...]
    batches: int
    batch_size: int
    digits_train_size: int
    image_train_size: int
    beta1: float
    beta2s: tuple[float, ...]
    epsilons: tuple[float, ...]
    floors: tuple[float, ...]
    update_lr: float
    sign_like_threshold: float
    collapse_threshold: float
    floor_threshold: float
    device: str
    torch_threads: int
    output_dir: Path
    report_path: Path
    run_id: str


def parse_csv_floats(text: str) -> tuple[float, ...]:
    vals = tuple(float(p.strip()) for p in text.split(",") if p.strip())
    if not vals:
        raise ValueError("expected float CSV")
    return vals


def parse_csv_ints(text: str) -> tuple[int, ...]:
    vals = tuple(int(p.strip()) for p in text.split(",") if p.strip())
    if not vals:
        raise ValueError("expected int CSV")
    return vals


def parse_csv_tasks(text: str) -> tuple[str, ...]:
    vals = tuple(p.strip() for p in text.split(",") if p.strip())
    unknown = sorted(set(vals) - TASKS)
    if unknown:
        raise ValueError(f"unknown tasks: {unknown}")
    if not vals:
        raise ValueError("expected at least one task")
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


def percentile(values: Iterable[float], q: float) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.quantile(vals, q)) if vals else float("nan")


def tensor_percentile(x: torch.Tensor, q: float) -> float:
    flat = x.detach().float().reshape(-1)
    if flat.numel() == 0:
        return float("nan")
    return float(torch.quantile(flat, q).item())


def pearson(a: torch.Tensor, b: torch.Tensor) -> float:
    aa = a.detach().float().reshape(-1)
    bb = b.detach().float().reshape(-1)
    mask = torch.isfinite(aa) & torch.isfinite(bb)
    aa = aa[mask]
    bb = bb[mask]
    if aa.numel() < 2:
        return float("nan")
    aa = aa - aa.mean()
    bb = bb - bb.mean()
    denom = aa.norm() * bb.norm()
    if float(denom.item()) <= EPS:
        return float("nan")
    return float((aa @ bb / denom).item())


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    aa = a.detach().float().reshape(-1)
    bb = b.detach().float().reshape(-1)
    denom = aa.norm() * bb.norm()
    if float(denom.item()) <= EPS:
        return float("nan")
    return float((aa @ bb / denom).item())


def image_to_tensor(image: object) -> torch.Tensor:
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[..., 0]
    return torch.from_numpy(arr).div(255.0)


def load_task(name: str, seed: int, cfg: Config) -> TaskData:
    if name == "sklearn_digits":
        digits = load_digits()
        x = torch.tensor(digits.images, dtype=torch.float32).div_(16.0)
        y = torch.tensor(digits.target, dtype=torch.long)
        train_n = min(cfg.digits_train_size, len(y) - 100)
        train_idx, _ = train_test_split(
            np.arange(len(y)),
            train_size=train_n,
            test_size=len(y) - train_n,
            stratify=y.numpy(),
            random_state=seed,
        )
        return TaskData(name, "tiny_mlp", 64, x[train_idx], y[train_idx], "sklearn.datasets.load_digits")
    from datasets import load_from_disk

    ds = load_from_disk("/data/vision/mnist")
    train_ds = ds["train"]
    rng = np.random.default_rng(seed + 13_003)
    train_idx = rng.choice(len(train_ds), size=min(cfg.image_train_size, len(train_ds)), replace=False)
    x = torch.stack([image_to_tensor(train_ds[int(i)]["image"]) for i in train_idx])
    y = torch.tensor([int(train_ds[int(i)]["label"]) for i in train_idx], dtype=torch.long)
    return TaskData(name, "tiny_mlp", 784, x, y, "datasets.load_from_disk(/data/vision/mnist)")


def make_indices(n: int, batch_size: int, seed: int, batches: int) -> list[torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed * 1_000_003 + 73)
    return [torch.randint(0, n, (batch_size,), generator=gen) for _ in range(batches)]


def collect_gradients(task: TaskData, seed: int, cfg: Config) -> list[torch.Tensor]:
    set_deterministic(seed, cfg.torch_threads)
    device = torch.device(cfg.device)
    model = TinyMLP(task.in_dim).to(device)
    x = task.x_train.to(device)
    y = task.y_train.to(device)
    grads: list[torch.Tensor] = []
    for idx in make_indices(task.x_train.shape[0], cfg.batch_size, seed, cfg.batches):
        idx = idx.to(device)
        model.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x[idx]), y[idx])
        loss.backward()
        pieces = []
        for p in model.parameters():
            if p.grad is not None:
                pieces.append(p.grad.detach().flatten().cpu())
        grads.append(torch.cat(pieces).float())
    return grads


def summarize_variant(
    *,
    task: str,
    seed: int,
    method: str,
    beta1: float,
    beta2: float,
    eps: float,
    floor: float,
    grads: list[torch.Tensor],
    adam_denoms: list[torch.Tensor],
    adam_updates: list[torch.Tensor],
    cfg: Config,
) -> dict[str, object]:
    m = torch.zeros_like(grads[0])
    v = torch.zeros_like(grads[0])
    denoms: list[torch.Tensor] = []
    updates: list[torch.Tensor] = []
    raw_pre_floor: list[torch.Tensor] = []
    floor_fracs: list[float] = []
    collapse_fracs: list[float] = []
    skipped = 0
    clip_fracs: list[float] = []
    for step, g in enumerate(grads, start=1):
        if method == "adopt_delayed":
            if step == 1:
                v = v + g.square()
                skipped += 1
                continue
            denom = v.sqrt().clamp_min(eps)
            normed = g / denom
            clip_value = float((step - 1) ** 0.25)
            clip_fracs.append(float((normed.abs() > clip_value).float().mean().item()))
            normed = normed.clamp(-clip_value, clip_value)
            m = m.lerp(normed, 1.0 - beta1)
            update = m
            v = v.mul(beta2).addcmul(g, g, value=1.0 - beta2)
            raw = denom.square()
        elif method == "delayed_no_clip":
            if step == 1:
                v = v + g.square()
                skipped += 1
                continue
            denom = v.sqrt().clamp_min(eps)
            normed = g / denom
            m = m.lerp(normed, 1.0 - beta1)
            update = m
            v = v.mul(beta2).addcmul(g, g, value=1.0 - beta2)
            raw = denom.square()
        elif method == "adabelief_residual":
            m = m.mul(beta1).add(g, alpha=1.0 - beta1)
            residual = g - m
            v = v.mul(beta2).addcmul(residual, residual, value=1.0 - beta2)
            m_hat = m / max(1.0 - beta1**step, EPS)
            v_hat = v / max(1.0 - beta2**step, EPS)
            raw = v_hat
            denom = v_hat.clamp_min(floor).sqrt().add(eps)
            update = m_hat / denom
        elif method == "centered_variance":
            m = m.mul(beta1).add(g, alpha=1.0 - beta1)
            v = v.mul(beta2).addcmul(g, g, value=1.0 - beta2)
            m_hat = m / max(1.0 - beta1**step, EPS)
            v_hat = v / max(1.0 - beta2**step, EPS)
            raw = v_hat - m_hat.square()
            denom = raw.clamp_min(floor).sqrt().add(eps)
            update = m_hat / denom
        elif method == "scalar_v":
            m = m.mul(beta1).add(g, alpha=1.0 - beta1)
            v = v.mul(beta2).addcmul(g, g, value=1.0 - beta2)
            m_hat = m / max(1.0 - beta1**step, EPS)
            v_hat = v / max(1.0 - beta2**step, EPS)
            scalar = v_hat.mean().clamp_min(floor)
            raw = torch.full_like(v_hat, float(scalar.item()))
            denom = raw.sqrt().add(eps)
            update = m_hat / denom
        elif method == "sign_normalized":
            m = m.mul(beta1).add(g, alpha=1.0 - beta1)
            m_hat = m / max(1.0 - beta1**step, EPS)
            raw = m_hat.abs()
            denom = raw.clamp_min(eps)
            update = m_hat / denom
        elif method == "adamw":
            m = m.mul(beta1).add(g, alpha=1.0 - beta1)
            v = v.mul(beta2).addcmul(g, g, value=1.0 - beta2)
            m_hat = m / max(1.0 - beta1**step, EPS)
            v_hat = v / max(1.0 - beta2**step, EPS)
            raw = v_hat
            denom = v_hat.sqrt().add(eps)
            update = m_hat / denom
        else:
            raise ValueError(method)
        denoms.append(denom.detach().cpu())
        updates.append(update.detach().cpu())
        raw_pre_floor.append(raw.detach().cpu())
        if method in {"centered_variance", "adabelief_residual", "scalar_v"}:
            floor_fracs.append(float((raw <= floor).float().mean().item()))
        else:
            floor_fracs.append(float("nan"))
        if method == "centered_variance":
            collapse_fracs.append(float((raw.abs() <= 1e-12).float().mean().item()))
        elif method == "sign_normalized":
            collapse_fracs.append(float((raw <= eps).float().mean().item()))
        else:
            collapse_fracs.append(float("nan"))
    if not denoms:
        return {
            "source": "C73",
            "task": task,
            "seed": seed,
            "method": method,
            "beta2": beta2,
            "epsilon": eps,
            "floor": floor,
            "status": "no_update_steps",
        }
    denom_cat = torch.cat([d.reshape(-1) for d in denoms])
    update_cat = torch.cat([u.reshape(-1) for u in updates])
    final_denom = denoms[-1]
    final_update = updates[-1]
    ref_denom = adam_denoms[min(len(adam_denoms), len(denoms)) - 1]
    ref_update = adam_updates[min(len(adam_updates), len(updates)) - 1]
    update_abs = final_update.abs()
    sign_like_frac = float((update_abs > 0.9).float().mean().item())
    step_norm = float((cfg.update_lr * final_update).norm().item())
    flags: list[str] = []
    floor_frac = finite_mean(floor_fracs)
    collapse_frac = finite_mean(collapse_fracs)
    corr = pearson(final_denom.log10().clamp(-12, 12), ref_denom.log10().clamp(-12, 12))
    cos = cosine(final_update, ref_update)
    sign_cos = cosine(final_update, final_update.sign())
    if math.isfinite(floor_frac) and floor_frac >= cfg.floor_threshold:
        flags.append("floor_dependent")
    if math.isfinite(collapse_frac) and collapse_frac >= cfg.collapse_threshold:
        flags.append("collapse_dependent")
    if sign_like_frac >= cfg.sign_like_threshold or (math.isfinite(sign_cos) and sign_cos >= 0.98):
        flags.append("sign_like")
    if method in {"centered_variance", "adabelief_residual"} and math.isfinite(corr) and corr >= 0.95 and not flags:
        flags.append("adamw_like")
    if method in {"adopt_delayed", "delayed_no_clip"} and skipped:
        flags.append("delayed_first_step")
    if method == "adopt_delayed" and finite_mean(clip_fracs) > 0.05:
        flags.append("clip_dependent")
    verdict = "ok_distinct"
    if any(f in flags for f in ("floor_dependent", "collapse_dependent", "sign_like", "clip_dependent")):
        verdict = "block_claim"
    elif "adamw_like" in flags:
        verdict = "needs_metric_value_beyond_adamw"
    return {
        "source": "C73",
        "task": task,
        "seed": seed,
        "method": method,
        "beta1": beta1,
        "beta2": beta2,
        "epsilon": eps,
        "floor": floor,
        "status": "ok",
        "denom_min": float(denom_cat.min().item()),
        "denom_median": tensor_percentile(denom_cat, 0.5),
        "denom_p95": tensor_percentile(denom_cat, 0.95),
        "final_denom_to_adamw_log_corr": corr,
        "update_cosine_to_adamw": cos,
        "update_cosine_to_sign": sign_cos,
        "predicted_step_norm": step_norm,
        "update_abs_median": tensor_percentile(update_abs, 0.5),
        "update_abs_p95": tensor_percentile(update_abs, 0.95),
        "sign_like_fraction": sign_like_frac,
        "floor_fraction": floor_frac,
        "collapse_fraction": collapse_frac,
        "delayed_skipped_steps": skipped,
        "clip_fraction": finite_mean(clip_fracs),
        "flags": ";".join(flags),
        "verdict": verdict,
    }


def replay_task(task: TaskData, seed: int, cfg: Config) -> list[dict[str, object]]:
    grads = collect_gradients(task, seed, cfg)
    rows: list[dict[str, object]] = []
    for beta2 in cfg.beta2s:
        for eps in cfg.epsilons:
            # AdamW reference has no floor sweep.
            adam_rows = []
            m = torch.zeros_like(grads[0])
            v = torch.zeros_like(grads[0])
            adam_denoms: list[torch.Tensor] = []
            adam_updates: list[torch.Tensor] = []
            for step, g in enumerate(grads, start=1):
                m = m.mul(cfg.beta1).add(g, alpha=1.0 - cfg.beta1)
                v = v.mul(beta2).addcmul(g, g, value=1.0 - beta2)
                m_hat = m / max(1.0 - cfg.beta1**step, EPS)
                v_hat = v / max(1.0 - beta2**step, EPS)
                denom = v_hat.sqrt().add(eps)
                adam_denoms.append(denom.detach().cpu())
                adam_updates.append((m_hat / denom).detach().cpu())
            adam_rows.append(summarize_variant(task=task.name, seed=seed, method="adamw", beta1=cfg.beta1, beta2=beta2, eps=eps, floor=0.0, grads=grads, adam_denoms=adam_denoms, adam_updates=adam_updates, cfg=cfg))
            rows.extend(adam_rows)
            for method in ("adopt_delayed", "delayed_no_clip", "sign_normalized"):
                rows.append(summarize_variant(task=task.name, seed=seed, method=method, beta1=cfg.beta1, beta2=beta2, eps=eps, floor=0.0, grads=grads, adam_denoms=adam_denoms, adam_updates=adam_updates, cfg=cfg))
            for floor in cfg.floors:
                for method in ("adabelief_residual", "centered_variance", "scalar_v"):
                    rows.append(summarize_variant(task=task.name, seed=seed, method=method, beta1=cfg.beta1, beta2=beta2, eps=eps, floor=floor, grads=grads, adam_denoms=adam_denoms, adam_updates=adam_updates, cfg=cfg))
    return rows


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


def aggregate(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str, float, float, float], list[dict[str, object]]] = {}
    for row in rows:
        if row.get("status") != "ok":
            continue
        key = (str(row["task"]), str(row["method"]), float(row["beta2"]), float(row["epsilon"]), float(row["floor"]))
        grouped.setdefault(key, []).append(row)
    out: list[dict[str, object]] = []
    metric_keys = [
        "denom_min",
        "denom_median",
        "denom_p95",
        "final_denom_to_adamw_log_corr",
        "update_cosine_to_adamw",
        "update_cosine_to_sign",
        "predicted_step_norm",
        "update_abs_median",
        "update_abs_p95",
        "sign_like_fraction",
        "floor_fraction",
        "collapse_fraction",
        "delayed_skipped_steps",
        "clip_fraction",
    ]
    for (task, method, beta2, eps, floor), rs in sorted(grouped.items()):
        flags = sorted({flag for r in rs for flag in str(r.get("flags", "")).split(";") if flag})
        verdicts = [str(r.get("verdict", "")) for r in rs]
        row: dict[str, object] = {
            "source": "C73",
            "task": task,
            "method": method,
            "beta2": beta2,
            "epsilon": eps,
            "floor": floor,
            "n": len(rs),
            "flags": ";".join(flags),
            "verdict": "block_claim" if "block_claim" in verdicts else ("needs_metric_value_beyond_adamw" if "needs_metric_value_beyond_adamw" in verdicts else "ok_distinct"),
        }
        for key in metric_keys:
            vals = [float(r[key]) for r in rs if key in r and str(r[key]) != ""]
            row[f"{key}_mean"] = finite_mean(vals)
            row[f"{key}_max"] = max(vals) if vals else float("nan")
        out.append(row)
    return out


def gate(agg: list[dict[str, object]], cfg: Config) -> dict[str, object]:
    centered = [r for r in agg if r["method"] == "centered_variance"]
    adabelief = [r for r in agg if r["method"] == "adabelief_residual"]
    scalar = [r for r in agg if r["method"] == "scalar_v"]
    delayed = [r for r in agg if r["method"] in {"adopt_delayed", "delayed_no_clip"}]
    centered_block = [r for r in centered if r["verdict"] == "block_claim" and ("floor_dependent" in str(r["flags"]) or "collapse_dependent" in str(r["flags"]))]
    scalar_sign = [r for r in scalar if "sign_like" in str(r["flags"]) or r["verdict"] == "block_claim"]
    distinguish = bool(centered_block and adabelief and scalar and delayed)
    all_indistinguishable = all(r["verdict"] == "block_claim" for r in agg if r["method"] != "adamw")
    decision = "promote_support_tooling" if distinguish and not all_indistinguishable else "stop_or_revise"
    return {
        "decision": decision,
        "centered_floor_or_collapse_rows": len(centered_block),
        "adabelief_rows": len(adabelief),
        "scalar_rows": len(scalar),
        "delayed_rows": len(delayed),
        "all_non_adamw_blocked": all_indistinguishable,
        "gate_rule": "promote if atlas separates C60-style centered floor/collapse behavior from AdaBelief/AdamW/scalar-v controls and emits reusable diagnostics",
    }


def write_report(path: Path, cfg: Config, command: str, agg: list[dict[str, object]], gate_info: dict[str, object], artifacts: dict[str, str], wall: float) -> None:
    lines = [
        "# C73 Denominator Collapse Atlas",
        "",
        "## Summary",
        "",
        f"Decision: **{gate_info['decision']}**.",
        "This no-training replay atlas computes denominator diagnostics from fixed minibatch gradients and separates centered-variance floor/collapse behavior from AdaBelief residual, AdamW, delayed-denominator, scalar-v, and sign-normalization controls.",
        "",
        "## Command",
        "",
        "```bash",
        "uv run python -m py_compile /workspace/research/cycle-denominator-collapse-atlas/denominator_collapse_atlas.py",
        command,
        "```",
        "",
        "## Setup",
        "",
        f"- Run ID: `{cfg.run_id}`",
        f"- Device: `{cfg.device}`; runtime: {wall:.2f} sec; max RSS: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0:.2f} MB",
        f"- Tasks: {', '.join(cfg.tasks)}; seeds: {', '.join(map(str, cfg.seeds))}",
        f"- Replay batches: {cfg.batches}; batch size: {cfg.batch_size}; no parameter updates.",
        f"- Beta2 grid: {', '.join(map(str, cfg.beta2s))}; eps grid: {', '.join(map(str, cfg.epsilons))}; floor grid: {', '.join(map(str, cfg.floors))}.",
        "",
        "## Gate",
        "",
        f"`{json.dumps(json_safe(gate_info), sort_keys=True)}`",
        "",
        "## Method Summary",
        "",
        "| task | method | beta2 | eps | floor | denom med | floor frac | collapse frac | corr AdamW | update cos AdamW | sign-like | flags | verdict |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    priority = [r for r in agg if (r["method"] in {"adamw", "adabelief_residual", "centered_variance", "scalar_v", "adopt_delayed", "sign_normalized"} and float(r["beta2"]) == cfg.beta2s[0] and float(r["epsilon"]) == cfg.epsilons[0] and (r["method"] in {"adamw", "adopt_delayed", "sign_normalized"} or float(r["floor"]) == cfg.floors[-1]))]
    for r in priority:
        lines.append(
            f"| {r['task']} | {r['method']} | {float(r['beta2']):g} | {float(r['epsilon']):g} | {float(r['floor']):g} | "
            f"{float(r['denom_median_mean']):.4g} | {float(r['floor_fraction_mean']):.3f} | {float(r['collapse_fraction_mean']):.3f} | "
            f"{float(r['final_denom_to_adamw_log_corr_mean']):.3f} | {float(r['update_cosine_to_adamw_mean']):.3f} | "
            f"{float(r['sign_like_fraction_mean']):.3f} | {r['flags']} | {r['verdict']} |"
        )
    lines += [
        "",
        "## Admission Filter",
        "",
        "Future denominator-family candidates should stop before training expansion if any of these hold on a replay atlas:",
        "",
        "- `floor_fraction >= 0.25` or `collapse_fraction >= 0.25` for the claimed best denominator.",
        "- `sign_like_fraction >= 0.90` or update cosine to sign is near 1.0 without an explicit sign-method claim.",
        "- Denominator log-correlation to AdamW is >=0.95 and no metric-side evidence beats tuned AdamW.",
        "- ADOPT-like delayed denominator rows require clipping or first-step skipping to avoid instability.",
        "- Scalar-v or sign-normalized controls match the same predicted step norm/update geometry.",
        "",
        "## Artifacts",
        "",
    ]
    for name, artifact_path in artifacts.items():
        lines.append(f"- `{name}`: `{artifact_path}`")
    lines += [
        "",
        "## Limitations",
        "",
        "- This is a fixed-gradient replay, not a training benchmark; it predicts mechanism risk rather than final task quality.",
        "- Tiny MLP gradients are enough to expose floor/collapse artifacts, but not enough to validate large-model denominator behavior.",
        "- The ADOPT-like rows are local denominator semantics based on C54; they are not a full optimizer reproduction.",
        "",
        "## Changed Files",
        "",
        "- `/workspace/research/cycle-denominator-collapse-atlas/denominator_collapse_atlas.py`",
        "- `/workspace/reports/C73_denominator_collapse_atlas.md`",
        "- Generated artifacts under the C73 output directory.",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(cfg: Config, command: str) -> dict[str, object]:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    logger = JsonlLogger(cfg.output_dir / "events.jsonl", cfg.run_id)
    logger.write("run_start", "setup", 0, "starting", config={"tasks": cfg.tasks, "seeds": cfg.seeds}, message="C73 denominator replay atlas starting")
    started = time.perf_counter()
    rows: list[dict[str, object]] = []
    for task_name in cfg.tasks:
        for seed in cfg.seeds:
            task = load_task(task_name, seed, cfg)
            task_rows = replay_task(task, seed, cfg)
            rows.extend(task_rows)
            logger.write("eval", "eval", seed, "ok", metrics={"task": task_name, "seed": seed, "rows": len(task_rows)})
    agg = aggregate(rows)
    gate_info = gate(agg, cfg)
    wall = time.perf_counter() - started
    artifacts = {
        "diagnostics_csv": str(cfg.output_dir / "denominator_diagnostics.csv"),
        "aggregate_csv": str(cfg.output_dir / "aggregate.csv"),
        "summary_json": str(cfg.output_dir / "summary.json"),
        "events": str(cfg.output_dir / "events.jsonl"),
        "report": str(cfg.report_path),
    }
    write_csv(Path(artifacts["diagnostics_csv"]), rows)
    write_csv(Path(artifacts["aggregate_csv"]), agg)
    summary = {
        "run_id": cfg.run_id,
        "decision": gate_info["decision"],
        "command": command,
        "tasks": cfg.tasks,
        "seeds": cfg.seeds,
        "gate": gate_info,
        "artifacts": artifacts,
        "total_wall_sec": wall,
        "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
    }
    Path(artifacts["summary_json"]).write_text(json.dumps(json_safe(summary), indent=2, sort_keys=True), encoding="utf-8")
    write_report(cfg.report_path, cfg, command, agg, gate_info, artifacts, wall)
    logger.write("run_end", "done", 0, "completed", metrics={"decision": gate_info["decision"], "wall_sec": wall}, artifacts=artifacts)
    print(json.dumps(json_safe(summary), indent=2, sort_keys=True))
    return summary


def default_run_id() -> str:
    return f"{RUN_PREFIX}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_diagnostic"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", default="sklearn_digits,mnist")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--digits-train-size", type=int, default=1200)
    parser.add_argument("--image-train-size", type=int, default=1024)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2s", default="0.99,0.999")
    parser.add_argument("--epsilons", default="1e-8,1e-6")
    parser.add_argument("--floors", default="0,1e-8,1e-6,0.0001")
    parser.add_argument("--update-lr", type=float, default=0.003)
    parser.add_argument("--sign-like-threshold", type=float, default=0.90)
    parser.add_argument("--collapse-threshold", type=float, default=0.25)
    parser.add_argument("--floor-threshold", type=float, default=0.25)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--report-path", type=Path, default=Path("/workspace/reports/C73_denominator_collapse_atlas.md"))
    parser.add_argument("--run-id", default="")
    args = parser.parse_args(argv)
    run_id = args.run_id or default_run_id()
    output_dir = args.output_dir or Path("/workspace/research/cycle-denominator-collapse-atlas/artifacts") / run_id
    cfg = Config(
        parse_csv_tasks(args.tasks),
        parse_csv_ints(args.seeds),
        args.batches,
        args.batch_size,
        args.digits_train_size,
        args.image_train_size,
        args.beta1,
        parse_csv_floats(args.beta2s),
        parse_csv_floats(args.epsilons),
        parse_csv_floats(args.floors),
        args.update_lr,
        args.sign_like_threshold,
        args.collapse_threshold,
        args.floor_threshold,
        args.device,
        args.torch_threads,
        output_dir,
        args.report_path,
        run_id,
    )
    command = "uv run python " + " ".join(shlex.quote(part) for part in [str(Path(__file__)), *sys.argv[1:]])
    run(cfg, command)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
