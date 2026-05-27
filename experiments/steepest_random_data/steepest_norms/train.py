from __future__ import annotations

import csv
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR

from .data import MnistData, make_condition_dataset, make_loader
from .model import MnistMLP
from .optimizers import make_optimizer
from .utils import ensure_dir, hardware_summary, log_event, set_seed


@dataclass(frozen=True)
class TrainConfig:
    optimizer: str
    condition: str
    seed: int
    lr: float
    steps: int
    batch_size: int = 512
    label_seed: int = 12345
    data_seed: int = 54321
    ns_steps: int = 20
    momentum: float = 0.9
    device: str = "cuda"


def _next_batch(loader, iterator):
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(loader)
        return next(iterator), iterator


def run_training(
    data: MnistData,
    cfg: TrainConfig,
    out_dir: str | Path,
    run_id: str,
    *,
    save_curve: bool = True,
) -> dict[str, float | str | int]:
    device = torch.device(cfg.device if cfg.device == "cuda" and torch.cuda.is_available() else "cpu")
    set_seed(cfg.seed)
    dataset = make_condition_dataset(data, cfg.condition, cfg.label_seed)
    loader = make_loader(dataset, cfg.batch_size, cfg.data_seed + cfg.seed)
    iterator = iter(loader)
    model = MnistMLP().to(device)
    optimizer = make_optimizer(cfg.optimizer, model.parameters(), lr=cfg.lr, ns_steps=cfg.ns_steps, momentum=cfg.momentum)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.steps, eta_min=0.0)
    out_dir = ensure_dir(out_dir)
    curve_path = out_dir / f"{run_id}_loss.csv"
    log_path = out_dir / f"{run_id}.jsonl"
    if curve_path.exists():
        curve_path.unlink()
    if log_path.exists():
        log_path.unlink()

    config = asdict(cfg)
    config["device_resolved"] = str(device)
    config["hardware"] = hardware_summary()
    log_event(log_path, run_id, "run_start", "setup", 0, "starting", config=config)

    losses: list[float] = []
    lrs: list[float] = []
    start = time.time()
    if save_curve:
        with curve_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["run_id", "step", "loss", "lr"])
            writer.writeheader()

    for step in range(cfg.steps):
        (x, y), iterator = _next_batch(loader, iterator)
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        if not torch.isfinite(loss):
            log_event(log_path, run_id, "error", "train", step, "error", message="nonfinite loss")
            raise FloatingPointError(f"nonfinite loss at step {step}")
        loss.backward()
        optimizer.step()
        scheduler.step()
        loss_value = float(loss.detach().cpu())
        lr_value = float(scheduler.get_last_lr()[0])
        losses.append(loss_value)
        lrs.append(lr_value)
        if save_curve:
            with curve_path.open("a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["run_id", "step", "loss", "lr"])
                writer.writerow({"run_id": run_id, "step": step, "loss": loss_value, "lr": lr_value})
        if step == 0 or (step + 1) % 50 == 0 or step + 1 == cfg.steps:
            log_event(
                log_path,
                run_id,
                "train_step",
                "train",
                step + 1,
                "running",
                metrics={
                    "loss": loss_value,
                    "lr": lr_value,
                    "elapsed_sec": time.time() - start,
                    "samples_seen": (step + 1) * cfg.batch_size,
                },
            )

    total = time.time() - start
    metrics = summarize_losses(losses)
    metrics["elapsed_sec"] = total
    metrics["samples_per_sec"] = cfg.steps * cfg.batch_size / max(total, 1e-9)
    log_event(
        log_path,
        run_id,
        "run_end",
        "done",
        cfg.steps,
        "completed",
        metrics=metrics,
        artifacts={"loss_curve": str(curve_path)},
    )
    return {
        **metrics,
        "run_id": run_id,
        "optimizer": cfg.optimizer,
        "condition": cfg.condition,
        "seed": cfg.seed,
        "lr": cfg.lr,
        "steps": cfg.steps,
        "batch_size": cfg.batch_size,
        "curve_path": str(curve_path),
        "log_path": str(log_path),
    }


def summarize_losses(losses: list[float]) -> dict[str, float]:
    if len(losses) == 0:
        raise ValueError("cannot summarize empty loss list")
    import numpy as np

    arr = np.asarray(losses, dtype=np.float64)
    late_start = min(100, len(arr) - 1)
    early_end = min(100, len(arr))
    final_window = min(20, len(arr))
    return {
        "early_avg_loss": float(arr[:early_end].mean()),
        "late_avg_loss": float(arr[late_start:].mean()),
        "final_avg_loss": float(arr[-final_window:].mean()),
        "full_auc": float(arr.mean()),
        "initial_loss": float(arr[0]),
        "final_loss": float(arr[-1]),
    }
