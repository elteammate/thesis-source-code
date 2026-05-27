#!/usr/bin/env python3
"""C6 scalar Adam nonstationarity probe.

Tests whether cheap scalar signals can reset or reheat Adam moments after a
nonstationary label-permutation switch on a small local sklearn-digits task.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import resource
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
VARIANTS = (
    "adam",
    "adam_linear_warmup",
    "oracle_reset_at_switch",
    "scheduled_reset_at_switch",
    "random_reset_control",
    "innov_beta1_reset",
    "vlag_beta2_floor",
    "loss_spike_reset",
)

SIMPLE_CONTROLS = {
    "adam",
    "adam_linear_warmup",
    "oracle_reset_at_switch",
    "scheduled_reset_at_switch",
    "random_reset_control",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def finite_mean(values: Iterable[float]) -> float | None:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    if not vals:
        return None
    return float(np.mean(vals))


def finite_std(values: Iterable[float]) -> float | None:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    if not vals:
        return None
    return float(np.std(vals))


def robust_threshold(values: list[float], min_threshold: float) -> float:
    clean = np.asarray([v for v in values if math.isfinite(v)], dtype=np.float64)
    if clean.size == 0:
        return float(min_threshold)
    median = float(np.median(clean))
    mad = float(np.median(np.abs(clean - median)))
    return float(max(min_threshold, median + 4.0 * 1.4826 * mad))


class JsonlLogger:
    def __init__(self, path: Path, run_id: str) -> None:
        self.path = path
        self.run_id = run_id
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, event: str, phase: str, step: int, status: str, **payload: object) -> None:
        record = {
            "schema": SCHEMA,
            "run_id": self.run_id,
            "timestamp": utc_now(),
            "event": event,
            "phase": phase,
            "step": int(step),
            "epoch": payload.pop("epoch", None),
            "status": status,
        }
        record.update(payload)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")


class TinyMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.view(x.shape[0], -1))


@dataclass(frozen=True)
class ProbeConfig:
    seeds: tuple[int, ...]
    steps: int
    switch_step: int
    batch_size: int
    lr: float
    beta1: float
    beta2: float
    eps: float
    weight_decay: float
    detector_warmup: int
    calibration_skip: int
    cooldown: int
    adaptation_window: int
    early_window: int
    train_size: int
    eval_size: int
    device: str
    output_dir: Path
    report_path: Path
    run_id: str
    log_every: int


def parse_seeds(text: str) -> tuple[int, ...]:
    return tuple(int(part.strip()) for part in text.split(",") if part.strip())


def set_deterministic(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)


def load_digits_tensors(seed: int, train_size: int, eval_size: int) -> tuple[torch.Tensor, ...]:
    digits = load_digits()
    x = torch.tensor(digits.images, dtype=torch.float32).div_(16.0)
    y = torch.tensor(digits.target, dtype=torch.long)
    idx = np.arange(len(y))
    train_idx, eval_idx = train_test_split(
        idx,
        test_size=min(eval_size, max(1, len(idx) // 5)),
        train_size=min(train_size, len(idx) - min(eval_size, max(1, len(idx) // 5))),
        stratify=y.numpy(),
        random_state=seed,
    )
    return x[train_idx], y[train_idx], x[eval_idx], y[eval_idx]


def make_batches(num_examples: int, steps: int, batch_size: int, seed: int) -> list[torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed + 100_003)
    return [torch.randint(0, num_examples, (batch_size,), generator=gen) for _ in range(steps)]


def random_reset_step(seed: int, detector_warmup: int, switch_step: int, steps: int) -> int:
    choices = [step for step in range(detector_warmup, steps) if step != switch_step]
    if not choices:
        raise ValueError("random reset control requires at least one non-switch reset candidate")
    gen = torch.Generator(device="cpu").manual_seed(seed + 707_071)
    return choices[int(torch.randint(0, len(choices), (1,), generator=gen).item())]


def label_permutation(seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed + 17_171)
    perm = torch.randperm(10, generator=gen)
    if bool(torch.all(perm == torch.arange(10))):
        perm = torch.roll(perm, shifts=1)
    return perm


def grad_stats(model: nn.Module, optimizer: torch.optim.Optimizer, step_idx: int) -> dict[str, float]:
    grad_sq = 0.0
    innov_sq = 0.0
    v_sq_mean_sum = 0.0
    elem_count = 0
    correction2 = 1.0 - 0.999**max(1, step_idx)
    for group in optimizer.param_groups:
        beta2 = float(group["betas"][1])
        correction2 = 1.0 - beta2**max(1, step_idx)
        break

    for p in model.parameters():
        if p.grad is None:
            continue
        grad = p.grad.detach()
        state = optimizer.state.get(p, {})
        exp_avg = state.get("exp_avg")
        exp_avg_sq = state.get("exp_avg_sq")
        if exp_avg is None:
            exp_avg = torch.zeros_like(grad)
        if exp_avg_sq is None:
            exp_avg_sq = torch.zeros_like(grad)
        grad_sq += float(torch.sum(grad * grad).item())
        innov = grad - exp_avg
        innov_sq += float(torch.sum(innov * innov).item())
        if correction2 > 0.0:
            v_hat = exp_avg_sq / correction2
        else:
            v_hat = exp_avg_sq
        v_sq_mean_sum += float(torch.sum(v_hat).item())
        elem_count += grad.numel()

    grad_norm = math.sqrt(max(0.0, grad_sq))
    innov_ratio = math.sqrt(max(0.0, innov_sq)) / max(grad_norm, 1.0e-12)
    grad_rms = math.sqrt(max(0.0, grad_sq) / max(1, elem_count))
    v_rms = math.sqrt(max(0.0, v_sq_mean_sum) / max(1, elem_count))
    v_lag_ratio = grad_rms / max(v_rms, 1.0e-12)
    return {
        "grad_norm": grad_norm,
        "innov_ratio": innov_ratio,
        "v_lag_ratio": v_lag_ratio,
        "grad_rms": grad_rms,
        "v_rms": v_rms,
    }


@torch.no_grad()
def reset_exp_avg(optimizer: torch.optim.Optimizer) -> None:
    for state in optimizer.state.values():
        exp_avg = state.get("exp_avg")
        if exp_avg is not None:
            exp_avg.zero_()


@torch.no_grad()
def reset_all_moments(optimizer: torch.optim.Optimizer) -> None:
    for state in optimizer.state.values():
        exp_avg = state.get("exp_avg")
        exp_avg_sq = state.get("exp_avg_sq")
        if exp_avg is not None:
            exp_avg.zero_()
        if exp_avg_sq is not None:
            exp_avg_sq.zero_()


@torch.no_grad()
def floor_exp_avg_sq_to_current_grad(optimizer: torch.optim.Optimizer) -> None:
    for group in optimizer.param_groups:
        beta2 = float(group["betas"][1])
        for p in group["params"]:
            if p.grad is None:
                continue
            state = optimizer.state.get(p, {})
            exp_avg_sq = state.get("exp_avg_sq")
            if exp_avg_sq is not None:
                floor = p.grad.detach().pow(2).mul(1.0 - beta2)
                torch.maximum(exp_avg_sq, floor, out=exp_avg_sq)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    x_eval: torch.Tensor,
    y_eval: torch.Tensor,
    perm: torch.Tensor,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    x = x_eval.to(device)
    y = perm[y_eval].to(device)
    logits = model(x)
    loss = F.cross_entropy(logits, y)
    pred = torch.argmax(logits, dim=1)
    acc = (pred == y).float().mean()
    model.train()
    return {"final_loss": float(loss.item()), "final_accuracy": float(acc.item())}


def lr_multiplier(variant: str, step: int, warmup: int) -> float:
    if variant != "adam_linear_warmup":
        return 1.0
    return min(1.0, float(step + 1) / max(1, warmup))


def scheduled_trigger_step(variant: str, seed: int, config: ProbeConfig) -> int | None:
    if variant in {"oracle_reset_at_switch", "scheduled_reset_at_switch"}:
        return config.switch_step
    if variant == "random_reset_control":
        return random_reset_step(seed, config.detector_warmup, config.switch_step, config.steps)
    return None


def run_variant(
    variant: str,
    seed: int,
    config: ProbeConfig,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_eval: torch.Tensor,
    y_eval: torch.Tensor,
    batches: list[torch.Tensor],
    perm: torch.Tensor,
    logger: JsonlLogger,
) -> dict[str, object]:
    set_deterministic(seed)
    device = torch.device(config.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = TinyMLP().to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.lr,
        betas=(config.beta1, config.beta2),
        eps=config.eps,
        weight_decay=config.weight_decay,
    )
    start = time.perf_counter()
    losses: list[float] = []
    calibration: dict[str, list[float]] = {"innov": [], "vlag": [], "loss_ratio": []}
    thresholds: dict[str, float | None] = {"innov": None, "vlag": None, "loss_ratio": None}
    trigger_steps: list[int] = []
    nonfinite = False
    cooldown_until = -1
    loss_ema: float | None = None
    fixed_trigger_step = scheduled_trigger_step(variant, seed, config)

    logger.write(
        "run_start",
        "setup",
        0,
        "starting",
        config={
            "variant": variant,
            "seed": seed,
            "dataset": "sklearn_digits",
            "nonstationarity": "fixed_label_permutation_switch",
            "steps": config.steps,
            "switch_step": config.switch_step,
            "lr": config.lr,
            "betas": [config.beta1, config.beta2],
            "device": config.device,
        },
    )

    try:
        for step in range(config.steps):
            for group in optimizer.param_groups:
                group["lr"] = config.lr * lr_multiplier(variant, step, config.detector_warmup)
            batch_idx = batches[step]
            xb = x_train[batch_idx].to(device)
            yb_cpu = y_train[batch_idx]
            if step >= config.switch_step:
                yb_cpu = perm[yb_cpu]
            yb = yb_cpu.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            if not torch.isfinite(loss):
                nonfinite = True
                break
            loss.backward()
            stats = grad_stats(model, optimizer, step + 1)
            loss_value = float(loss.item())
            if loss_ema is None:
                loss_ratio = 1.0
                loss_ema = loss_value
            else:
                loss_ratio = loss_value / max(loss_ema, 1.0e-12)
                loss_ema = 0.98 * loss_ema + 0.02 * loss_value

            if config.calibration_skip <= step < config.detector_warmup:
                calibration["innov"].append(stats["innov_ratio"])
                calibration["vlag"].append(stats["v_lag_ratio"])
                calibration["loss_ratio"].append(loss_ratio)
            if step == config.detector_warmup:
                thresholds["innov"] = robust_threshold(calibration["innov"], min_threshold=1.20)
                thresholds["vlag"] = robust_threshold(calibration["vlag"], min_threshold=1.35)
                thresholds["loss_ratio"] = robust_threshold(calibration["loss_ratio"], min_threshold=1.10)

            triggered = False
            if fixed_trigger_step is not None and step == fixed_trigger_step:
                reset_all_moments(optimizer)
                triggered = True
            elif step >= config.detector_warmup and step >= cooldown_until:
                if variant == "innov_beta1_reset" and stats["innov_ratio"] > float(thresholds["innov"]):
                    reset_exp_avg(optimizer)
                    triggered = True
                elif variant == "vlag_beta2_floor" and stats["v_lag_ratio"] > float(thresholds["vlag"]):
                    floor_exp_avg_sq_to_current_grad(optimizer)
                    triggered = True
                elif variant == "loss_spike_reset" and loss_ratio > float(thresholds["loss_ratio"]):
                    reset_all_moments(optimizer)
                    triggered = True
            if triggered:
                trigger_steps.append(step)
                cooldown_until = step + config.cooldown

            optimizer.step()
            losses.append(loss_value)
            if not math.isfinite(loss_value):
                nonfinite = True
                break
            if step == 0 or (step + 1) % config.log_every == 0 or step + 1 == config.steps:
                logger.write(
                    "train_step",
                    "train",
                    step + 1,
                    "running",
                    metrics={
                        "loss": loss_value,
                        "grad_norm": stats["grad_norm"],
                        "innov_ratio": stats["innov_ratio"],
                        "v_lag_ratio": stats["v_lag_ratio"],
                        "loss_ratio": loss_ratio,
                        "trigger_count": len(trigger_steps),
                        "lr": optimizer.param_groups[0]["lr"],
                        "elapsed_sec": time.perf_counter() - start,
                    },
                )
    except Exception as exc:
        nonfinite = True
        logger.write(
            "error",
            "train",
            len(losses),
            "error",
            exception={"type": type(exc).__name__, "message": str(exc)},
        )

    eval_metrics = evaluate(model, x_eval, y_eval, perm, device)
    elapsed = time.perf_counter() - start
    early_auc = float(np.mean(losses[: config.early_window])) if losses else float("inf")
    post_start = min(config.switch_step, len(losses))
    post_end = min(len(losses), post_start + config.adaptation_window)
    post_switch_auc = float(np.mean(losses[post_start:post_end])) if post_end > post_start else float("inf")
    post_switch_triggers = [step for step in trigger_steps if step >= config.switch_step]
    trigger_latency = min((step - config.switch_step for step in post_switch_triggers), default=None)
    false_triggers_before_switch = sum(1 for step in trigger_steps if step < config.switch_step)
    peak_gpu_gb = None
    if device.type == "cuda":
        peak_gpu_gb = float(torch.cuda.max_memory_allocated(device) / (1024**3))
    peak_rss_mb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)
    result = {
        "variant": variant,
        "seed": seed,
        "early_loss_auc": early_auc,
        "post_switch_loss_auc": post_switch_auc,
        "final_loss": eval_metrics["final_loss"],
        "final_accuracy": eval_metrics["final_accuracy"],
        "trigger_count": len(trigger_steps),
        "trigger_rate": len(trigger_steps) / max(1, len(losses)),
        "trigger_steps": trigger_steps,
        "trigger_latency": trigger_latency,
        "false_triggers_before_switch": false_triggers_before_switch,
        "thresholds": thresholds,
        "nonfinite": nonfinite,
        "wall_time_sec": elapsed,
        "device": config.device,
        "peak_gpu_gb": peak_gpu_gb,
        "peak_rss_mb": peak_rss_mb,
        "completed_steps": len(losses),
    }
    logger.write(
        "eval",
        "eval",
        len(losses),
        "ok" if not nonfinite else "warning",
        metrics={
            "early_loss_auc": early_auc,
            "post_switch_loss_auc": post_switch_auc,
            "final_loss": eval_metrics["final_loss"],
            "final_accuracy": eval_metrics["final_accuracy"],
            "trigger_count": len(trigger_steps),
            "wall_time_sec": elapsed,
            "gpu_memory_gb": peak_gpu_gb,
        },
    )
    logger.write("run_end", "done", len(losses), "completed" if not nonfinite else "warning")
    return result


def aggregate(results: list[dict[str, object]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    by_variant = {variant: [r for r in results if r["variant"] == variant] for variant in VARIANTS}
    adam_auc = finite_mean(float(r["post_switch_loss_auc"]) for r in by_variant["adam"])
    warmup_auc = finite_mean(float(r["post_switch_loss_auc"]) for r in by_variant["adam_linear_warmup"])
    adam_loss = finite_mean(float(r["final_loss"]) for r in by_variant["adam"])
    adam_acc = finite_mean(float(r["final_accuracy"]) for r in by_variant["adam"])
    warmup_loss = finite_mean(float(r["final_loss"]) for r in by_variant["adam_linear_warmup"])
    warmup_acc = finite_mean(float(r["final_accuracy"]) for r in by_variant["adam_linear_warmup"])
    simple_loss_candidates = [
        finite_mean(float(r["final_loss"]) for r in by_variant[variant])
        for variant in SIMPLE_CONTROLS
    ]
    simple_acc_candidates = [
        finite_mean(float(r["final_accuracy"]) for r in by_variant[variant])
        for variant in SIMPLE_CONTROLS
    ]
    simple_loss = min((v for v in simple_loss_candidates if v is not None), default=None)
    simple_acc = max((v for v in simple_acc_candidates if v is not None), default=None)
    for variant in VARIANTS:
        items = by_variant[variant]
        mean_post_auc = finite_mean(float(r["post_switch_loss_auc"]) for r in items)
        mean_early_auc = finite_mean(float(r["early_loss_auc"]) for r in items)
        mean_final_loss = finite_mean(float(r["final_loss"]) for r in items)
        mean_final_acc = finite_mean(float(r["final_accuracy"]) for r in items)
        rel_vs_adam = None
        rel_vs_warmup = None
        if adam_auc and mean_post_auc:
            rel_vs_adam = (adam_auc - mean_post_auc) / adam_auc
        if warmup_auc and mean_post_auc:
            rel_vs_warmup = (warmup_auc - mean_post_auc) / warmup_auc
        hurts_final = False
        if adam_loss is not None and mean_final_loss is not None and mean_final_loss > adam_loss * 1.02:
            hurts_final = True
        if adam_acc is not None and mean_final_acc is not None and mean_final_acc < adam_acc - 0.01:
            hurts_final = True
        hurts_warmup = False
        if warmup_loss is not None and mean_final_loss is not None and mean_final_loss > warmup_loss * 1.02:
            hurts_warmup = True
        if warmup_acc is not None and mean_final_acc is not None and mean_final_acc < warmup_acc - 0.01:
            hurts_warmup = True
        hurts_simple = False
        if simple_loss is not None and mean_final_loss is not None and mean_final_loss > simple_loss * 1.02:
            hurts_simple = True
        if simple_acc is not None and mean_final_acc is not None and mean_final_acc < simple_acc - 0.01:
            hurts_simple = True
        rows.append(
            {
                "variant": variant,
                "seeds": len(items),
                "post_switch_loss_auc_mean": mean_post_auc,
                "post_switch_loss_auc_std": finite_std(float(r["post_switch_loss_auc"]) for r in items),
                "early_loss_auc_mean": mean_early_auc,
                "final_loss_mean": mean_final_loss,
                "final_accuracy_mean": mean_final_acc,
                "trigger_count_mean": finite_mean(float(r["trigger_count"]) for r in items),
                "trigger_latency_mean": finite_mean(float(r["trigger_latency"]) for r in items if r["trigger_latency"] is not None),
                "false_triggers_before_switch_mean": finite_mean(float(r["false_triggers_before_switch"]) for r in items),
                "trigger_rate_mean": finite_mean(float(r["trigger_rate"]) for r in items),
                "wall_time_sec_mean": finite_mean(float(r["wall_time_sec"]) for r in items),
                "rel_post_auc_gain_vs_adam": rel_vs_adam,
                "rel_post_auc_gain_vs_warmup": rel_vs_warmup,
                "nonfinite_count": sum(1 for r in items if bool(r["nonfinite"])),
                "hurts_final_vs_adam": hurts_final,
                "hurts_final_vs_warmup": hurts_warmup,
                "hurts_final_vs_simple_control": hurts_simple,
            }
        )
    return rows


def decision(agg: list[dict[str, object]]) -> tuple[str, str]:
    by_variant = {str(r["variant"]): r for r in agg}
    row = by_variant["loss_spike_reset"]
    gain_adam = row["rel_post_auc_gain_vs_adam"]
    gain_warmup = row["rel_post_auc_gain_vs_warmup"]
    clears_auc = (
        gain_adam is not None
        and gain_warmup is not None
        and float(gain_adam) >= 0.05
        and float(gain_warmup) >= 0.05
    )
    no_final_harm = (
        not bool(row["hurts_final_vs_adam"])
        and not bool(row["hurts_final_vs_warmup"])
        and not bool(row["hurts_final_vs_simple_control"])
        and int(row["nonfinite_count"]) == 0
    )
    loss_auc = float(row["post_switch_loss_auc_mean"] or float("inf"))
    matched_controls = []
    for control in ("oracle_reset_at_switch", "scheduled_reset_at_switch"):
        control_auc = by_variant.get(control, {}).get("post_switch_loss_auc_mean")
        if control_auc is not None and float(control_auc) <= loss_auc * 1.01:
            matched_controls.append(control)
    matched_text = ", ".join(matched_controls) if matched_controls else "none"

    if clears_auc and no_final_harm and not matched_controls:
        return "go", (
            "loss_spike_reset passed the strict >=5% post-switch AUC gate vs Adam and warmup, "
            "had no meaningful final-metric harm, and was not matched by the switch-reset controls."
        )
    if clears_auc and no_final_harm and matched_controls:
        return "revise", (
            "loss_spike_reset cleared Adam and warmup on post-switch AUC without final-metric harm, "
            f"but was matched by {', '.join(matched_controls)}, so this confirms reset value more than detector value."
        )
    return "stop", (
        "loss_spike_reset did not clear the strict decision rule: "
        f"gain vs Adam={fmt(gain_adam)}, gain vs warmup={fmt(gain_warmup)}, "
        f"final-harm flags adam/warmup/simple={row['hurts_final_vs_adam']}/"
        f"{row['hurts_final_vs_warmup']}/{row['hurts_final_vs_simple_control']}, "
        f"matched switch-reset controls={matched_text}, nonfinite={row['nonfinite_count']}."
    )


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: object) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def write_report(
    path: Path,
    config: ProbeConfig,
    results_path: Path,
    csv_path: Path,
    log_path: Path,
    rows: list[dict[str, object]],
    all_results: list[dict[str, object]],
    verdict: str,
    verdict_reason: str,
    command: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    total_wall = sum(float(r["wall_time_sec"]) for r in all_results)
    max_rss_mb = max(float(r["peak_rss_mb"]) for r in all_results)
    gpu_peaks = [float(r["peak_gpu_gb"]) for r in all_results if r["peak_gpu_gb"] is not None]
    max_gpu_gb = max(gpu_peaks) if gpu_peaks else None
    artifact_bytes = sum(
        p.stat().st_size
        for p in [results_path, csv_path, log_path]
        if p.exists()
    )
    lines = [
        "# C6 Scalar Adam Nonstationarity Probe",
        "",
        f"Run ID: `{config.run_id}`",
        f"Command: `{command}`",
        "",
        "## Setup",
        "",
        "- Dataset: local `sklearn.datasets.load_digits`, stratified split, 64 input pixels, 10 classes.",
        f"- Nonstationarity: fixed seed-dependent label permutation starts at optimizer step {config.switch_step}.",
        "- Controls: Adam, linear warmup, oracle/scheduled reset at the switch, and a seed-deterministic random reset control.",
        f"- Seeds: `{','.join(str(s) for s in config.seeds)}`.",
        f"- Device: `{config.device}`; max RSS observed by process: {max_rss_mb:.1f} MB; peak GPU memory: {fmt(max_gpu_gb)} GB.",
        f"- Steps per run: {config.steps}; detector calibration uses steps {config.calibration_skip}-{config.detector_warmup - 1}.",
        "- Threshold rule: median + 4 * 1.4826 * MAD from warmup statistic, with fixed minimum floors.",
        "- Primary gate: post-switch early-loss AUC over the adaptation window; lower is better.",
        "- Final harm A/W/S means meaningful final loss or accuracy harm versus Adam, warmup, or the best simple control.",
        "",
        "## Aggregate Metrics",
        "",
        "| variant | post-switch AUC | early AUC | final loss | final acc | triggers | latency | false pre | trigger rate | gain vs Adam | gain vs warmup | final harm A/W/S | nonfinite | wall sec |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {variant} | {post} | {early} | {loss} | {acc} | {trig} | {lat} | {false} | {rate} | {ga} | {gw} | {harm} | {nf} | {wall} |".format(
                variant=row["variant"],
                post=fmt(row["post_switch_loss_auc_mean"]),
                early=fmt(row["early_loss_auc_mean"]),
                loss=fmt(row["final_loss_mean"]),
                acc=fmt(row["final_accuracy_mean"]),
                trig=fmt(row["trigger_count_mean"]),
                lat=fmt(row["trigger_latency_mean"]),
                false=fmt(row["false_triggers_before_switch_mean"]),
                rate=fmt(row["trigger_rate_mean"]),
                ga=fmt(row["rel_post_auc_gain_vs_adam"]),
                gw=fmt(row["rel_post_auc_gain_vs_warmup"]),
                harm="{}/{}/{}".format(
                    row["hurts_final_vs_adam"],
                    row["hurts_final_vs_warmup"],
                    row["hurts_final_vs_simple_control"],
                ),
                nf=row["nonfinite_count"],
                wall=fmt(row["wall_time_sec_mean"]),
            )
        )
    lines.extend(
        [
            "",
            "## Seed-Level Results",
            "",
            "| seed | variant | post-switch AUC | final loss | final acc | triggers | latency | false pre | trigger rate | trigger steps | nonfinite | wall sec |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|",
        ]
    )
    for item in sorted(all_results, key=lambda r: (int(r["seed"]), str(r["variant"]))):
        lines.append(
            "| {seed} | {variant} | {post} | {loss} | {acc} | {trig} | {lat} | {false} | {rate} | `{steps}` | {nf} | {wall} |".format(
                seed=item["seed"],
                variant=item["variant"],
                post=fmt(item["post_switch_loss_auc"]),
                loss=fmt(item["final_loss"]),
                acc=fmt(item["final_accuracy"]),
                trig=item["trigger_count"],
                lat=fmt(item["trigger_latency"]),
                false=fmt(item["false_triggers_before_switch"]),
                rate=fmt(item["trigger_rate"]),
                steps=",".join(str(s) for s in item["trigger_steps"]),
                nf=item["nonfinite"],
                wall=fmt(item["wall_time_sec"]),
            )
        )
    lines.extend(
        [
            "",
            "## Decision",
            "",
            f"Recommendation: **{verdict}**.",
            "",
            verdict_reason,
            "",
            "This is a bounded CPU confirmatory probe, not a convergence claim. It can justify only the next local step.",
            "",
            "## Artifacts",
            "",
            f"- Script: `{Path(__file__).resolve()}`",
            f"- Results JSON: `{results_path}`",
            f"- Aggregate CSV: `{csv_path}`",
            f"- JSONL log: `{log_path}`",
            f"- Main report: `{path}`",
            f"- Total measured training/eval wall time across variants: {total_wall:.2f} sec.",
            f"- Artifact size for JSON/CSV/log: {artifact_bytes} bytes.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="")
    parser.add_argument("--output-dir", type=Path, default=Path("/workspace/research/cycle-scalar-adam-nonstationarity/logs"))
    parser.add_argument("--report-path", type=Path, default=Path("/workspace/reports/C6_scalar_adam_nonstationarity.md"))
    parser.add_argument("--seeds", default="0,1")
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--switch-step", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3.0e-3)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument("--eps", type=float, default=1.0e-8)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--detector-warmup", type=int, default=40)
    parser.add_argument("--calibration-skip", type=int, default=8)
    parser.add_argument("--cooldown", type=int, default=20)
    parser.add_argument("--adaptation-window", type=int, default=60)
    parser.add_argument("--early-window", type=int, default=60)
    parser.add_argument("--train-size", type=int, default=1200)
    parser.add_argument("--eval-size", type=int, default=360)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--log-every", type=int, default=60)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("requested cuda but torch.cuda.is_available() is false")
    run_id = args.run_id or f"C6_scalar_adam_nonstationarity_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    config = ProbeConfig(
        seeds=parse_seeds(args.seeds),
        steps=args.steps,
        switch_step=args.switch_step,
        batch_size=args.batch_size,
        lr=args.lr,
        beta1=args.beta1,
        beta2=args.beta2,
        eps=args.eps,
        weight_decay=args.weight_decay,
        detector_warmup=args.detector_warmup,
        calibration_skip=args.calibration_skip,
        cooldown=args.cooldown,
        adaptation_window=args.adaptation_window,
        early_window=args.early_window,
        train_size=args.train_size,
        eval_size=args.eval_size,
        device=args.device,
        output_dir=output_dir,
        report_path=args.report_path,
        run_id=run_id,
        log_every=args.log_every,
    )
    if not (0 < config.detector_warmup < config.switch_step < config.steps):
        raise ValueError("expected detector_warmup < switch_step < steps")

    log_path = output_dir / f"{run_id}.jsonl"
    results_path = output_dir / f"{run_id}_results.json"
    csv_path = output_dir / f"{run_id}_aggregate.csv"
    logger = JsonlLogger(log_path, run_id)
    all_results: list[dict[str, object]] = []

    for seed in config.seeds:
        x_train, y_train, x_eval, y_eval = load_digits_tensors(seed, config.train_size, config.eval_size)
        batches = make_batches(x_train.shape[0], config.steps, config.batch_size, seed)
        perm = label_permutation(seed)
        for variant in VARIANTS:
            all_results.append(
                run_variant(
                    variant,
                    seed,
                    config,
                    x_train,
                    y_train,
                    x_eval,
                    y_eval,
                    batches,
                    perm,
                    logger,
                )
            )

    agg_rows = aggregate(all_results)
    verdict, verdict_reason = decision(agg_rows)
    payload = {
        "run_id": run_id,
        "config": {
            "seeds": list(config.seeds),
            "steps": config.steps,
            "switch_step": config.switch_step,
            "device": config.device,
            "variants": list(VARIANTS),
        },
        "aggregate": agg_rows,
        "results": all_results,
        "decision": {"recommendation": verdict, "reason": verdict_reason},
    }
    results_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_csv(csv_path, agg_rows)
    command = "uv run python research/cycle-scalar-adam-nonstationarity/scalar_adam_nonstationarity_probe.py " + " ".join(
        [
            f"--run-id {run_id}",
            f"--seeds {args.seeds}",
            f"--steps {config.steps}",
            f"--switch-step {config.switch_step}",
            f"--device {config.device}",
        ]
    )
    write_report(config.report_path, config, results_path, csv_path, log_path, agg_rows, all_results, verdict, verdict_reason, command)
    logger.write(
        "run_end",
        "done",
        config.steps,
        "completed",
        metrics={"variants": len(VARIANTS), "seeds": len(config.seeds)},
        artifacts={"results_json": str(results_path), "aggregate_csv": str(csv_path), "report": str(config.report_path)},
        message=f"overall recommendation: {verdict}",
    )
    print(json.dumps({"run_id": run_id, "decision": verdict, "report": str(config.report_path)}, sort_keys=True))


if __name__ == "__main__":
    main()
