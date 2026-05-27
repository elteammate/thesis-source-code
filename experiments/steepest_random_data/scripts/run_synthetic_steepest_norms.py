from __future__ import annotations

import argparse
import csv
import math
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import optuna
import plotly.graph_objects as go
import torch
from torch import nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from steepest_norms.cli import OPTIMIZERS
from steepest_norms.optimizers import make_optimizer
from steepest_norms.utils import ensure_dir, hardware_summary, log_event, set_seed, write_json


optuna.logging.set_verbosity(optuna.logging.WARNING)


LR_BOUNDS: dict[str, tuple[float, float]] = {
    "l2": (0.01, 1.0),
    "sign": (0.0002, 0.01),
    "nuclear": (0.003, 0.5),
    "spectral_exact": (0.003, 0.5),
    "spectral": (0.02, 0.8),
    "adam": (0.0005, 0.05),
    "sgd": (0.2, 5.0),
    "muon": (0.003, 0.3),
}


@dataclass(frozen=True)
class SyntheticConfig:
    optimizer: str
    seed: int
    lr: float
    steps: int
    data_seed: int = 20260518
    n_points: int = 1024
    input_dim: int = 16
    hidden_dim: int = 64
    hidden_layers: int = 2
    activation: str = "relu"
    loss: str = "bce"
    trainable_params: str = "all"
    ns_steps: int = 20
    momentum: float = 0.9
    device: str = "cuda"


@dataclass(frozen=True)
class TrialConfig:
    target_accuracy: float
    max_steps: int
    penalty_scale: float


class SyntheticMLP(nn.Module):
    def __init__(
        self,
        input_dim: int = 16,
        hidden_dim: int = 64,
        activation: str = "relu",
        hidden_layers: int = 2,
    ) -> None:
        super().__init__()
        if hidden_layers < 1:
            raise ValueError(f"hidden_layers must be >= 1, got {hidden_layers}")
        activation_module: type[nn.Module] | None
        if activation == "relu":
            activation_module = nn.ReLU
        elif activation == "leaky_relu":
            activation_module = nn.LeakyReLU
        elif activation == "linear":
            activation_module = None
        else:
            raise ValueError(f"unknown activation: {activation}")
        layers: list[nn.Module] = []
        in_dim = input_dim
        for _ in range(hidden_layers):
            layers.append(nn.Linear(in_dim, hidden_dim))
            if activation_module is not None:
                layers.append(activation_module())
            in_dim = hidden_dim
        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def trainable_suffix(activation: str, loss: str, trainable_params: str, hidden_layers: int) -> str:
    activation_part = "" if activation == "relu" else f"_{activation}"
    loss_part = "" if loss == "bce" else f"_{loss}"
    trainable_part = "" if trainable_params == "all" else f"_{trainable_params.replace('-', '_')}"
    depth_part = "" if hidden_layers == 2 else f"_hidden_layers_{hidden_layers}"
    return f"{activation_part}{loss_part}{trainable_part}{depth_part}"


def configure_trainable_parameters(model: nn.Module, cfg: SyntheticConfig) -> dict[str, Any]:
    if cfg.trainable_params == "all":
        for param in model.parameters():
            param.requires_grad_(True)
    elif cfg.trainable_params == "middle-weight-only":
        for param in model.parameters():
            param.requires_grad_(False)
        linear_layers = [module for module in model.net if isinstance(module, nn.Linear)]
        if len(linear_layers) != 3:
            raise ValueError(f"expected exactly three Linear layers, found {len(linear_layers)}")
        middle_weight = linear_layers[1].weight
        if tuple(middle_weight.shape) != (cfg.hidden_dim, cfg.hidden_dim):
            raise ValueError(
                f"expected middle weight shape {(cfg.hidden_dim, cfg.hidden_dim)}, found {tuple(middle_weight.shape)}"
            )
        middle_weight.requires_grad_(True)
    elif cfg.trainable_params == "hidden-64x64-weights-only":
        for param in model.parameters():
            param.requires_grad_(False)
        selected = 0
        for module in model.net:
            if not isinstance(module, nn.Linear):
                continue
            if tuple(module.weight.shape) == (cfg.hidden_dim, cfg.hidden_dim):
                module.weight.requires_grad_(True)
                selected += 1
        expected = max(0, cfg.hidden_layers - 1)
        if selected != expected:
            raise ValueError(
                f"expected {expected} hidden {cfg.hidden_dim}x{cfg.hidden_dim} weights, selected {selected}"
            )
    else:
        raise ValueError(f"unknown trainable_params: {cfg.trainable_params}")

    trainable_named = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    if not trainable_named:
        raise ValueError("no trainable parameters selected")
    return {
        "trainable_param_names": [name for name, _ in trainable_named],
        "trainable_param_count": int(sum(param.numel() for _, param in trainable_named)),
        "total_param_count": int(sum(param.numel() for param in model.parameters())),
    }


def make_synthetic_data(cfg: SyntheticConfig, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(cfg.data_seed)
    x = torch.randn(cfg.n_points, cfg.input_dim, generator=generator)
    y = torch.randint(0, 2, (cfg.n_points, 1), generator=generator).float()
    if cfg.loss == "mse":
        y = y.mul(2.0).sub(1.0)
    elif cfg.loss != "bce":
        raise ValueError(f"unknown loss: {cfg.loss}")
    return x.to(device), y.to(device)


def training_loss(logits: torch.Tensor, y: torch.Tensor, loss: str) -> torch.Tensor:
    if loss == "bce":
        return F.binary_cross_entropy_with_logits(logits, y)
    if loss == "mse":
        return F.mse_loss(logits, y)
    raise ValueError(f"unknown loss: {loss}")


@torch.no_grad()
def full_metrics(model: nn.Module, x: torch.Tensor, y: torch.Tensor, loss_name: str) -> tuple[float, float]:
    logits = model(x)
    loss = training_loss(logits, y, loss_name)
    if loss_name == "bce":
        target_positive = y >= 0.5
    elif loss_name == "mse":
        target_positive = y >= 0.0
    else:
        raise ValueError(f"unknown loss: {loss_name}")
    acc = ((logits >= 0) == target_positive).float().mean()
    return float(loss.detach().cpu()), float(acc.detach().cpu())


@torch.no_grad()
def update_rank_metrics(
    model: nn.Module,
    before: dict[str, torch.Tensor],
    *,
    run_id: str,
    optimizer: str,
    seed: int,
    step: int,
    rank_every: int,
) -> dict[str, Any]:
    metrics = []
    for name, param in model.named_parameters():
        if param.ndim != 2 or not param.requires_grad:
            continue
        delta = (param.detach() - before[name]).float()
        s = torch.linalg.svdvals(delta)
        if s.numel() == 0 or not torch.isfinite(s).all() or float(s[0].detach().cpu()) <= 0.0:
            stable_rank = 0.0
            participation_ratio = 0.0
            fro_norm = 0.0
            spectral_norm = 0.0
        else:
            s2 = s.square()
            fro2 = s2.sum()
            s4 = s2.square().sum()
            stable_rank = float((fro2 / s2[0]).detach().cpu())
            participation_ratio = float(((fro2.square()) / s4).detach().cpu()) if float(s4.detach().cpu()) > 0.0 else 0.0
            fro_norm = float(torch.sqrt(fro2).detach().cpu())
            spectral_norm = float(s[0].detach().cpu())
        metrics.append(
            {
                "stable_rank": stable_rank,
                "participation_ratio": participation_ratio,
                "fro_norm": fro_norm,
                "spectral_norm": spectral_norm,
            }
        )
    count = len(metrics)
    return {
        "run_id": run_id,
        "optimizer": optimizer,
        "seed": seed,
        "step": step,
        "rank_every": rank_every,
        "matrix_count": count,
        "stable_rank": sum(float(r["stable_rank"]) for r in metrics) / count if count else 0.0,
        "participation_ratio": sum(float(r["participation_ratio"]) for r in metrics) / count if count else 0.0,
        "fro_norm": sum(float(r["fro_norm"]) for r in metrics) / count if count else 0.0,
        "spectral_norm": sum(float(r["spectral_norm"]) for r in metrics) / count if count else 0.0,
    }


def write_rows(path: Path, rows: list[dict[str, Any]], *, append: bool = True) -> None:
    if not rows:
        return
    ensure_dir(path.parent)
    exists = path.exists() and append
    with path.open("a" if append else "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def save_checkpoint(
    path: Path,
    *,
    run_id: str,
    step: int,
    accuracy: float,
    loss: float,
    cfg: SyntheticConfig,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: CosineAnnealingLR,
    threshold: float | str,
) -> str:
    ensure_dir(path.parent)
    torch.save(
        {
            "run_id": run_id,
            "step": step,
            "accuracy": accuracy,
            "loss": loss,
            "threshold": threshold,
            "config": asdict(cfg),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
        },
        path,
    )
    return str(path)


def run_training(
    cfg: SyntheticConfig,
    out_dir: str | Path,
    run_id: str,
    *,
    save_curves: bool = True,
    save_update_ranks: bool = True,
    rank_every: int = 1,
    log_every: int = 100,
) -> dict[str, Any]:
    device = torch.device(cfg.device if cfg.device == "cuda" and torch.cuda.is_available() else "cpu")
    set_seed(cfg.seed)
    x, y = make_synthetic_data(cfg, device)
    model = SyntheticMLP(cfg.input_dim, cfg.hidden_dim, cfg.activation, cfg.hidden_layers).to(device)
    trainable_info = configure_trainable_parameters(model, cfg)
    optimizer = make_optimizer(
        cfg.optimizer,
        (param for param in model.parameters() if param.requires_grad),
        lr=cfg.lr,
        ns_steps=cfg.ns_steps,
        momentum=cfg.momentum,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.steps, eta_min=0.0)

    out_dir = ensure_dir(out_dir)
    curve_path = out_dir / f"{run_id}_loss.csv"
    log_path = out_dir / f"{run_id}.jsonl"
    for path in [curve_path, log_path]:
        if path.exists():
            path.unlink()

    config = asdict(cfg)
    config["device_resolved"] = str(device)
    config["hardware"] = hardware_summary()
    config.update(trainable_info)
    log_event(log_path, run_id, "run_start", "setup", 0, "starting", config=config)

    initial_loss, initial_acc = full_metrics(model, x, y, cfg.loss)
    losses = [initial_loss]
    accuracies = [initial_acc]
    lrs = [cfg.lr]
    curve_rows: list[dict[str, Any]] = [
        {
            "run_id": run_id,
            "optimizer": cfg.optimizer,
            "seed": cfg.seed,
            "step": 0,
            "loss": initial_loss,
            "accuracy": initial_acc,
            "lr": cfg.lr,
        }
    ]
    rank_metrics: list[dict[str, Any]] = []
    first_memorization_step: int | None = 0 if initial_acc == 1.0 else None
    checkpoint_thresholds = [0.25, 0.5, 0.8, 0.9, 0.95]
    checkpoint_paths: dict[str, str] = {}
    start = time.time()

    for step in range(1, cfg.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = training_loss(logits, y, cfg.loss)
        if not torch.isfinite(loss):
            log_event(log_path, run_id, "error", "train", step, "error", message="nonfinite loss")
            raise FloatingPointError(f"nonfinite loss at step {step} in {run_id}")
        should_measure_rank = save_update_ranks and (step == 1 or step == cfg.steps or step % rank_every == 0)
        before = {
            name: param.detach().clone()
            for name, param in model.named_parameters()
            if should_measure_rank and param.ndim == 2 and param.requires_grad
        }
        loss.backward()
        optimizer.step()
        scheduler.step()

        post_loss, post_acc = full_metrics(model, x, y, cfg.loss)
        lr_value = float(scheduler.get_last_lr()[0])
        losses.append(post_loss)
        accuracies.append(post_acc)
        lrs.append(lr_value)
        for threshold in checkpoint_thresholds:
            key = f"acc{int(threshold * 100)}"
            if key not in checkpoint_paths and post_acc >= threshold:
                checkpoint_paths[key] = save_checkpoint(
                    out_dir / "checkpoints" / f"{run_id}_{key}_step{step}.pt",
                    run_id=run_id,
                    step=step,
                    accuracy=post_acc,
                    loss=post_loss,
                    cfg=cfg,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    threshold=threshold,
                )
        if first_memorization_step is None and post_acc == 1.0:
            first_memorization_step = step

        if save_curves:
            curve_rows.append(
                {
                    "run_id": run_id,
                    "optimizer": cfg.optimizer,
                    "seed": cfg.seed,
                    "step": step,
                    "loss": post_loss,
                    "accuracy": post_acc,
                    "lr": lr_value,
                }
            )
        if should_measure_rank:
            rank_metrics.append(
                update_rank_metrics(
                    model,
                    before,
                    run_id=run_id,
                    optimizer=cfg.optimizer,
                    seed=cfg.seed,
                    step=step,
                    rank_every=rank_every,
                )
            )
        if step == 1 or step % log_every == 0 or step == cfg.steps:
            log_event(
                log_path,
                run_id,
                "train_step",
                "train",
                step,
                "running",
                metrics={
                    "loss": post_loss,
                    "accuracy": post_acc,
                    "lr": lr_value,
                    "elapsed_sec": time.time() - start,
                    "optimizer_steps": step,
                    "samples_seen": step * cfg.n_points,
                },
            )

    if save_curves:
        write_rows(curve_path, curve_rows, append=False)
    final_checkpoint_path = save_checkpoint(
        out_dir / "checkpoints" / f"{run_id}_final_step{cfg.steps}.pt",
        run_id=run_id,
        step=cfg.steps,
        accuracy=accuracies[-1],
        loss=losses[-1],
        cfg=cfg,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        threshold="final",
    )
    elapsed = time.time() - start
    final_window = min(100, len(losses))
    late_start = min(100, len(losses) - 1)
    result = {
        "run_id": run_id,
        "optimizer": cfg.optimizer,
        "seed": cfg.seed,
        "lr": cfg.lr,
        "steps": cfg.steps,
        "data_seed": cfg.data_seed,
        "n_points": cfg.n_points,
        "input_dim": cfg.input_dim,
        "hidden_dim": cfg.hidden_dim,
        "hidden_layers": cfg.hidden_layers,
        "momentum": cfg.momentum,
        "activation": cfg.activation,
        "loss": cfg.loss,
        "trainable_params": cfg.trainable_params,
        "trainable_param_names": ";".join(trainable_info["trainable_param_names"]),
        "trainable_param_count": trainable_info["trainable_param_count"],
        "total_param_count": trainable_info["total_param_count"],
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "late_avg_loss": sum(losses[late_start:]) / max(len(losses[late_start:]), 1),
        "final_avg_loss": sum(losses[-final_window:]) / final_window,
        "initial_accuracy": accuracies[0],
        "final_accuracy": accuracies[-1],
        "first_memorization_step": first_memorization_step if first_memorization_step is not None else math.nan,
        "memorized": first_memorization_step is not None,
        "elapsed_sec": elapsed,
        "steps_per_sec": cfg.steps / max(elapsed, 1e-9),
        "curve_path": str(curve_path) if save_curves else "",
        "checkpoint_acc25_path": checkpoint_paths.get("acc25", ""),
        "checkpoint_acc50_path": checkpoint_paths.get("acc50", ""),
        "checkpoint_acc80_path": checkpoint_paths.get("acc80", ""),
        "checkpoint_acc90_path": checkpoint_paths.get("acc90", ""),
        "checkpoint_acc95_path": checkpoint_paths.get("acc95", ""),
        "checkpoint_final_path": final_checkpoint_path,
        "log_path": str(log_path),
        "_rank_metrics": rank_metrics,
    }
    log_event(
        log_path,
        run_id,
        "run_end",
        "done",
        cfg.steps,
        "completed",
        metrics={
            "loss": result["final_loss"],
            "accuracy": result["final_accuracy"],
            "first_memorization_step": (
                float(first_memorization_step) if first_memorization_step is not None else float("nan")
            ),
            "elapsed_sec": elapsed,
        },
        artifacts={"loss_curve": str(curve_path), "checkpoints": str(out_dir / "checkpoints")},
    )
    return result


def run_lr_trial(cfg: SyntheticConfig, trial_cfg: TrialConfig) -> dict[str, Any]:
    device = torch.device(cfg.device if cfg.device == "cuda" and torch.cuda.is_available() else "cpu")
    set_seed(cfg.seed)
    x, y = make_synthetic_data(cfg, device)
    model = SyntheticMLP(cfg.input_dim, cfg.hidden_dim, cfg.activation, cfg.hidden_layers).to(device)
    configure_trainable_parameters(model, cfg)
    optimizer = make_optimizer(
        cfg.optimizer,
        (param for param in model.parameters() if param.requires_grad),
        lr=cfg.lr,
        ns_steps=cfg.ns_steps,
        momentum=cfg.momentum,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.steps, eta_min=0.0)

    first_target_step: int | None = None
    final_loss = math.inf
    final_accuracy = 0.0
    for step in range(1, cfg.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = training_loss(logits, y, cfg.loss)
        if not torch.isfinite(loss):
            return {
                "objective": trial_cfg.max_steps + trial_cfg.penalty_scale,
                "first_target_step": math.nan,
                "final_loss": math.inf,
                "final_accuracy": 0.0,
                "reached_target": False,
                "error": "nonfinite loss",
            }
        loss.backward()
        optimizer.step()
        scheduler.step()
        final_loss, final_accuracy = full_metrics(model, x, y, cfg.loss)
        if final_accuracy >= trial_cfg.target_accuracy:
            first_target_step = step
            break

    if first_target_step is not None:
        objective = float(first_target_step)
    else:
        shortfall = max(0.0, trial_cfg.target_accuracy - final_accuracy)
        objective = float(trial_cfg.max_steps + trial_cfg.penalty_scale * shortfall)
    return {
        "objective": objective,
        "first_target_step": first_target_step if first_target_step is not None else math.nan,
        "final_loss": final_loss,
        "final_accuracy": final_accuracy,
        "reached_target": first_target_step is not None,
        "error": "",
    }


def tune_learning_rates(args: argparse.Namespace) -> pd.DataFrame:
    if args.trials > args.max_trials_per_optimizer:
        raise ValueError("--max-trials-per-optimizer must be at least --trials to keep tuning seeds disjoint")
    out = ensure_dir(args.artifact_dir)
    optuna_dir = ensure_dir(out / "optuna")
    trial_rows: list[dict[str, Any]] = []
    validation_rows: list[dict[str, Any]] = []
    best_rows: list[dict[str, Any]] = []
    optimizers = args.optimizers if args.optimizers else OPTIMIZERS
    trial_cfg = TrialConfig(
        target_accuracy=args.tune_target_accuracy,
        max_steps=args.tune_steps,
        penalty_scale=args.tune_penalty_scale if args.tune_penalty_scale is not None else args.tune_steps,
    )
    for optimizer_index, optimizer in enumerate(optimizers):
        study_name = (
            f"synthetic_{optimizer}"
            f"{trainable_suffix(args.activation, args.loss, args.trainable_params, args.hidden_layers)}"
        )
        storage = f"sqlite:///{optuna_dir / (study_name + '.db')}"
        low, high = LR_BOUNDS[optimizer]
        study = optuna.create_study(
            study_name=study_name,
            storage=storage,
            load_if_exists=True,
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=args.optuna_seed + optimizer_index, n_startup_trials=args.startup_trials),
        )

        def objective(trial: optuna.Trial) -> float:
            seed = args.tune_seed + optimizer_index * args.max_trials_per_optimizer + trial.number
            lr = trial.suggest_float("lr", low, high, log=True)
            cfg = SyntheticConfig(
                optimizer=optimizer,
                seed=seed,
                lr=lr,
                steps=args.tune_steps,
                data_seed=args.data_seed,
                n_points=args.n_points,
                input_dim=args.input_dim,
                hidden_dim=args.hidden_dim,
                hidden_layers=args.hidden_layers,
                activation=args.activation,
                loss=args.loss,
                trainable_params=args.trainable_params,
                ns_steps=args.ns_steps,
                momentum=args.momentum,
                device=args.device,
            )
            result = run_lr_trial(cfg, trial_cfg)
            trial.set_user_attr("seed", seed)
            trial.set_user_attr("first_target_step", result["first_target_step"])
            trial.set_user_attr("final_loss", result["final_loss"])
            trial.set_user_attr("final_accuracy", result["final_accuracy"])
            trial.set_user_attr("reached_target", result["reached_target"])
            trial.set_user_attr("error", result["error"])
            print(
                f"tune {optimizer:8s} trial={trial.number:03d} seed={seed} lr={lr:.6g} "
                f"score={result['objective']:.3f} step80={result['first_target_step']} "
                f"final_acc={result['final_accuracy']:.4f}",
                flush=True,
            )
            return float(result["objective"])

        remaining = max(0, args.trials - len(study.trials))
        if remaining:
            study.optimize(objective, n_trials=remaining)
        for trial in study.trials:
            trial_rows.append(
                {
                    "optimizer": optimizer,
                    "study_name": study_name,
                    "number": trial.number,
                    "state": str(trial.state),
                    "lr": trial.params.get("lr"),
                    "value": trial.value,
                    "seed": trial.user_attrs.get("seed"),
                    "first_target_step": trial.user_attrs.get("first_target_step"),
                    "final_loss": trial.user_attrs.get("final_loss"),
                    "final_accuracy": trial.user_attrs.get("final_accuracy"),
                    "reached_target": trial.user_attrs.get("reached_target"),
                    "target_accuracy": args.tune_target_accuracy,
                    "tune_steps": args.tune_steps,
                    "activation": args.activation,
                    "loss": args.loss,
                    "trainable_params": args.trainable_params,
                    "hidden_layers": args.hidden_layers,
                    "storage": storage,
                }
            )
        complete_trials = [t for t in study.trials if t.value is not None and t.params.get("lr") is not None]
        candidates: list[optuna.trial.FrozenTrial] = []
        seen_lrs: set[float] = set()
        for candidate in sorted(complete_trials, key=lambda t: float(t.value)):
            lr_key = round(float(candidate.params["lr"]), 12)
            if lr_key in seen_lrs:
                continue
            candidates.append(candidate)
            seen_lrs.add(lr_key)
            if len(candidates) >= args.validate_top_k:
                break
        if not candidates:
            raise RuntimeError(f"Optuna produced no complete trials for {optimizer}")

        candidate_summaries: list[dict[str, Any]] = []
        for candidate_rank, candidate in enumerate(candidates):
            lr = float(candidate.params["lr"])
            candidate_results = []
            for validation_index in range(args.validate_seeds):
                seed = (
                    args.validation_seed
                    + optimizer_index * args.max_trials_per_optimizer
                    + candidate_rank * args.validate_seeds
                    + validation_index
                )
                cfg = SyntheticConfig(
                    optimizer=optimizer,
                    seed=seed,
                    lr=lr,
                    steps=args.tune_steps,
                    data_seed=args.data_seed,
                    n_points=args.n_points,
                    input_dim=args.input_dim,
                    hidden_dim=args.hidden_dim,
                    hidden_layers=args.hidden_layers,
                    activation=args.activation,
                    loss=args.loss,
                    trainable_params=args.trainable_params,
                    ns_steps=args.ns_steps,
                    momentum=args.momentum,
                    device=args.device,
                )
                result = run_lr_trial(cfg, trial_cfg)
                candidate_results.append(result)
                validation_rows.append(
                    {
                        "optimizer": optimizer,
                        "candidate_rank": candidate_rank,
                        "source_trial": candidate.number,
                        "lr": lr,
                        "seed": seed,
                        "objective": result["objective"],
                        "first_target_step": result["first_target_step"],
                        "final_loss": result["final_loss"],
                        "final_accuracy": result["final_accuracy"],
                        "reached_target": result["reached_target"],
                        "target_accuracy": args.tune_target_accuracy,
                        "tune_steps": args.tune_steps,
                        "activation": args.activation,
                        "loss": args.loss,
                        "trainable_params": args.trainable_params,
                        "hidden_layers": args.hidden_layers,
                    }
                )
            mean_objective = sum(float(r["objective"]) for r in candidate_results) / len(candidate_results)
            reached_count = sum(1 for r in candidate_results if bool(r["reached_target"]))
            mean_first_step = (
                sum(float(r["first_target_step"]) for r in candidate_results if bool(r["reached_target"])) / reached_count
                if reached_count
                else math.nan
            )
            mean_final_accuracy = sum(float(r["final_accuracy"]) for r in candidate_results) / len(candidate_results)
            mean_final_loss = sum(float(r["final_loss"]) for r in candidate_results) / len(candidate_results)
            candidate_summaries.append(
                {
                    "optimizer": optimizer,
                    "lr": lr,
                    "mean_objective": mean_objective,
                    "reached_count": reached_count,
                    "validate_seeds": args.validate_seeds,
                    "mean_first_target_step": mean_first_step,
                    "mean_final_accuracy": mean_final_accuracy,
                    "mean_final_loss": mean_final_loss,
                    "source_trial": candidate.number,
                    "source_value": candidate.value,
                    "source_seed": candidate.user_attrs.get("seed"),
                }
            )
            print(
                f"validate {optimizer:8s} rank={candidate_rank} lr={lr:.6g} "
                f"mean_score={mean_objective:.3f} reached={reached_count}/{args.validate_seeds}",
                flush=True,
            )

        selected = sorted(candidate_summaries, key=lambda r: (float(r["mean_objective"]), -int(r["reached_count"])))[0]
        best_rows.append(
            {
                "optimizer": optimizer,
                "lr": selected["lr"],
                "best_value": selected["mean_objective"],
                "best_trial": selected["source_trial"],
                "best_seed": selected["source_seed"],
                "first_target_step": selected["mean_first_target_step"],
                "final_loss": selected["mean_final_loss"],
                "final_accuracy": selected["mean_final_accuracy"],
                "reached_target": selected["reached_count"] == args.validate_seeds,
                "validated_reached": selected["reached_count"],
                "validate_seeds": args.validate_seeds,
                "source_value": selected["source_value"],
                "target_accuracy": args.tune_target_accuracy,
                "tune_steps": args.tune_steps,
                "activation": args.activation,
                "loss": args.loss,
                "trainable_params": args.trainable_params,
                "hidden_layers": args.hidden_layers,
                "n_trials": len(study.trials),
                "study_name": study_name,
                "storage": storage,
            }
        )
        print(
            f"best {optimizer:8s} lr={selected['lr']:.6g} validated_score={selected['mean_objective']:.3f} "
            f"source_trial={selected['source_trial']} source_seed={selected['source_seed']}",
            flush=True,
        )

    df = pd.DataFrame(trial_rows)
    df.to_csv(out / "tuning_results.csv", index=False)
    pd.DataFrame(validation_rows).to_csv(out / "tuning_validation_results.csv", index=False)
    best_df = pd.DataFrame(best_rows)
    best_df.to_csv(out / "best_lrs.csv", index=False)
    return best_df


def run_experiment(args: argparse.Namespace) -> pd.DataFrame:
    if args.rank_every < 1:
        raise ValueError("--rank-every must be >= 1")
    out = ensure_dir(args.artifact_dir)
    if args.clean_eval:
        for path in [
            out / "runs",
            out / "plots",
            out / "experiment_summaries.csv",
            out / "loss_curves.csv",
            out / "update_rank_curves.csv",
            out / "mean_loss_curves.csv",
            out / "mean_update_rank_curves.csv",
            out / "speed_comparison.csv",
            out / "analysis_summary.json",
            out / "final_report.md",
        ]:
            if path.is_dir():
                shutil.rmtree(path)
            elif path.exists():
                path.unlink()
    best_path = out / "best_lrs.csv"
    best = pd.read_csv(best_path) if best_path.exists() else tune_learning_rates(args)
    if "activation" in best:
        best = best[best["activation"] == args.activation]
        if best.empty:
            raise ValueError(f"{best_path} contains no learning rates for activation={args.activation!r}")
    elif args.activation != "relu":
        raise ValueError(f"{best_path} has no activation column; retune in a clean artifact dir for activation={args.activation!r}")
    if "loss" in best:
        best = best[best["loss"] == args.loss]
        if best.empty:
            raise ValueError(f"{best_path} contains no learning rates for loss={args.loss!r}")
    elif args.loss != "bce":
        raise ValueError(f"{best_path} has no loss column; retune in a clean artifact dir for loss={args.loss!r}")
    if "trainable_params" in best:
        best = best[best["trainable_params"] == args.trainable_params]
        if best.empty:
            raise ValueError(f"{best_path} contains no learning rates for trainable_params={args.trainable_params!r}")
    elif args.trainable_params != "all":
        raise ValueError(
            f"{best_path} has no trainable_params column; retune in a clean artifact dir for "
            f"trainable_params={args.trainable_params!r}"
        )
    if "hidden_layers" in best:
        best = best[best["hidden_layers"] == args.hidden_layers]
        if best.empty:
            raise ValueError(f"{best_path} contains no learning rates for hidden_layers={args.hidden_layers!r}")
    elif args.hidden_layers != 2:
        raise ValueError(f"{best_path} has no hidden_layers column; retune in a clean artifact dir for hidden_layers={args.hidden_layers!r}")
    lr_map = {r["optimizer"]: float(r["lr"]) for r in best.to_dict("records")}
    optimizers = args.optimizers if args.optimizers else OPTIMIZERS
    summaries: list[dict[str, Any]] = []
    rank_metrics: list[dict[str, Any]] = []
    for optimizer in optimizers:
        for seed in range(args.seed, args.seed + args.runs):
            cfg = SyntheticConfig(
                optimizer=optimizer,
                seed=seed,
                lr=lr_map[optimizer],
                steps=args.steps,
                data_seed=args.data_seed,
                n_points=args.n_points,
                input_dim=args.input_dim,
                hidden_dim=args.hidden_dim,
                hidden_layers=args.hidden_layers,
                activation=args.activation,
                loss=args.loss,
                trainable_params=args.trainable_params,
                ns_steps=args.ns_steps,
                momentum=args.momentum,
                device=args.device,
            )
            run_id = f"exp_{optimizer}_seed{seed}"
            print(f"run {run_id} lr={cfg.lr:g}", flush=True)
            result = run_training(cfg, out / "runs", run_id, rank_every=args.rank_every, log_every=args.log_every)
            rank_metrics.extend(result.pop("_rank_metrics"))
            summaries.append(result)
    df = pd.DataFrame(summaries)
    df.to_csv(out / "experiment_summaries.csv", index=False)

    curves = pd.concat([pd.read_csv(path) for path in df["curve_path"]], ignore_index=True)
    curves.to_csv(out / "loss_curves.csv", index=False)
    pd.DataFrame(rank_metrics).to_csv(out / "update_rank_curves.csv", index=False)
    return df


def analyze(args: argparse.Namespace) -> dict[str, str]:
    out = Path(args.artifact_dir)
    plots_dir = ensure_dir(out / "plots")
    summaries = pd.read_csv(out / "experiment_summaries.csv")
    curves = pd.read_csv(out / "loss_curves.csv")
    ranks = pd.read_csv(out / "update_rank_curves.csv")

    mean_loss = (
        curves.groupby(["optimizer", "step"], as_index=False)
        .agg(mean_loss=("loss", "mean"), std_loss=("loss", "std"), n=("run_id", "nunique"), mean_accuracy=("accuracy", "mean"))
    )
    mean_loss["sem"] = mean_loss["std_loss"] / mean_loss["n"].pow(0.5)
    mean_loss["ci95"] = 1.96 * mean_loss["sem"].fillna(0.0)
    mean_loss.to_csv(out / "mean_loss_curves.csv", index=False)

    rank_mean = (
        ranks.groupby(["optimizer", "step"], as_index=False)
        .agg(
            mean_stable_rank=("stable_rank", "mean"),
            mean_participation_ratio=("participation_ratio", "mean"),
            mean_update_fro_norm=("fro_norm", "mean"),
            n=("run_id", "nunique"),
        )
    )
    rank_mean.to_csv(out / "mean_update_rank_curves.csv", index=False)

    speed = (
        summaries.groupby("optimizer", as_index=False)
        .agg(
            runs=("run_id", "nunique"),
            memorized=("memorized", "sum"),
            mean_memorization_step=("first_memorization_step", "mean"),
            median_memorization_step=("first_memorization_step", "median"),
            std_memorization_step=("first_memorization_step", "std"),
            mean_final_loss=("final_loss", "mean"),
            mean_final_accuracy=("final_accuracy", "mean"),
            mean_elapsed_sec=("elapsed_sec", "mean"),
        )
        .sort_values("mean_memorization_step")
    )
    speed.to_csv(out / "speed_comparison.csv", index=False)

    loss_fig = go.Figure()
    for optimizer, part in mean_loss.groupby("optimizer"):
        part = part.sort_values("step")
        loss_fig.add_trace(go.Scatter(x=part["step"], y=part["mean_loss"], mode="lines", name=optimizer))
        loss_fig.add_trace(
            go.Scatter(
                x=pd.concat([part["step"], part["step"][::-1]]),
                y=pd.concat([part["mean_loss"] + part["ci95"], (part["mean_loss"] - part["ci95"])[::-1]]),
                fill="toself",
                line=dict(width=0),
                opacity=0.14,
                showlegend=False,
                hoverinfo="skip",
                name=f"{optimizer} 95% CI",
            )
        )
    loss_fig.update_layout(
        title="Synthetic Random-Label Mean Training Loss",
        xaxis_title="optimizer step",
        yaxis_title=f"{str(summaries['loss'].iloc[0]).upper() if 'loss' in summaries else 'BCE'} loss",
    )
    loss_path = plots_dir / "mean_loss_curves.html"
    loss_fig.write_html(loss_path)

    rank_fig = go.Figure()
    for optimizer, part in rank_mean.groupby("optimizer"):
        part = part.sort_values("step")
        rank_fig.add_trace(go.Scatter(x=part["step"], y=part["mean_stable_rank"], mode="lines", name=optimizer))
    rank_fig.update_layout(
        title="Mean Stable Rank Of Weight Updates",
        xaxis_title="optimizer step",
        yaxis_title="stable rank",
    )
    stable_path = plots_dir / "mean_update_stable_rank.html"
    rank_fig.write_html(stable_path)

    pr_fig = go.Figure()
    for optimizer, part in rank_mean.groupby("optimizer"):
        part = part.sort_values("step")
        pr_fig.add_trace(go.Scatter(x=part["step"], y=part["mean_participation_ratio"], mode="lines", name=optimizer))
    pr_fig.update_layout(
        title="Mean Participation Ratio Of Weight Updates",
        xaxis_title="optimizer step",
        yaxis_title="participation ratio",
    )
    pr_path = plots_dir / "mean_update_participation_ratio.html"
    pr_fig.write_html(pr_path)

    write_json(
        out / "analysis_summary.json",
        {
            "all_runs_memorized": bool(summaries["memorized"].all()),
            "n_runs": int(len(summaries)),
            "plots": {
                "mean_loss_curves": str(loss_path),
                "mean_update_stable_rank": str(stable_path),
                "mean_update_participation_ratio": str(pr_path),
            },
        },
    )
    report_path = write_report(out)
    return {
        "speed_comparison": str(out / "speed_comparison.csv"),
        "mean_loss_curves": str(loss_path),
        "mean_update_stable_rank": str(stable_path),
        "mean_update_participation_ratio": str(pr_path),
        "report": str(report_path),
    }


def write_report(artifact_dir: str | Path) -> Path:
    artifact_dir = Path(artifact_dir)
    best = pd.read_csv(artifact_dir / "best_lrs.csv")
    speed = pd.read_csv(artifact_dir / "speed_comparison.csv")
    summaries = pd.read_csv(artifact_dir / "experiment_summaries.csv")
    rank_mean = pd.read_csv(artifact_dir / "mean_update_rank_curves.csv")
    ranks = pd.read_csv(artifact_dir / "update_rank_curves.csv")
    report_path = artifact_dir / "final_report.md"
    rank_every = int(ranks["rank_every"].dropna().iloc[0]) if "rank_every" in ranks and not ranks.empty else 1

    best_rows = "\n".join(
        f"| {r['optimizer']} | {r['lr']:.6g} | {r['best_value']:.3f} | "
        f"{r['first_target_step']:.1f} | {r['final_accuracy']:.4f} | {r['final_loss']:.4g} | "
        f"{int(r['validated_reached'])}/{int(r['validate_seeds'])} | {int(r['best_trial'])} | {int(r['best_seed'])} | {int(r['n_trials'])} |"
        for r in best.sort_values("optimizer").to_dict("records")
    )

    def fmt_optional_float(value: Any, digits: int = 1) -> str:
        numeric = float(value)
        return "n/a" if math.isnan(numeric) else f"{numeric:.{digits}f}"

    speed_rows = "\n".join(
        f"| {r['optimizer']} | {int(r['memorized'])}/{int(r['runs'])} | {fmt_optional_float(r['mean_memorization_step'])} | "
        f"{fmt_optional_float(r['median_memorization_step'])} | {fmt_optional_float(r['std_memorization_step'])} | "
        f"{r['mean_final_loss']:.4g} | {r['mean_elapsed_sec']:.2f} |"
        for r in speed.to_dict("records")
    )
    rank_summary = (
        rank_mean[rank_mean["step"] >= max(1, int(rank_mean["step"].max() * 0.5))]
        .groupby("optimizer", as_index=False)
        .agg(
            late_stable_rank=("mean_stable_rank", "mean"),
            late_participation_ratio=("mean_participation_ratio", "mean"),
            late_update_fro_norm=("mean_update_fro_norm", "mean"),
        )
        .sort_values("optimizer")
    )
    rank_rows = "\n".join(
        f"| {r['optimizer']} | {r['late_stable_rank']:.3f} | {r['late_participation_ratio']:.3f} | {r['late_update_fro_norm']:.4g} |"
        for r in rank_summary.to_dict("records")
    )
    failures = summaries[~summaries["memorized"]]
    failure_counts = (
        failures.groupby("optimizer", as_index=False)
        .agg(failed_runs=("run_id", "nunique"), mean_final_accuracy=("final_accuracy", "mean"))
        .sort_values("optimizer")
    )
    negative = (
        "All optimizer runs reached 100% training accuracy within the configured step budget."
        if failures.empty
        else "Some runs did not reach 100% training accuracy:\n\n"
        + "\n".join(
            f"- `{r['optimizer']}`: {int(r['failed_runs'])} failed runs, mean final accuracy {r['mean_final_accuracy']:.4f}"
            for r in failure_counts.to_dict("records")
        )
    )

    finite_speed = speed.dropna(subset=["mean_memorization_step"])
    fastest = finite_speed.iloc[0].to_dict() if not finite_speed.empty else {"optimizer": "none", "mean_memorization_step": math.nan}
    slowest = finite_speed.iloc[-1].to_dict() if not finite_speed.empty else {"optimizer": "none", "mean_memorization_step": math.nan}
    all_memorized = bool(summaries["memorized"].all())
    run_count = int(speed["runs"].iloc[0])
    memorization_sentence = (
        f"every optimizer from the original `steepest_norms` experiment reached 100% training accuracy in all {run_count} runs"
        if all_memorized
        else f"{int(summaries['memorized'].sum())}/{len(summaries)} runs reached 100% training accuracy"
    )
    activation = str(summaries["activation"].iloc[0]) if "activation" in summaries else "relu"
    activation_descriptions = {
        "relu": "with ReLU activations",
        "leaky_relu": "with LeakyReLU activations",
        "linear": "with no activation functions between linear layers",
    }
    activation_description = activation_descriptions.get(activation, f"with `{activation}` activations")
    loss_name = str(summaries["loss"].iloc[0]) if "loss" in summaries else "bce"
    if loss_name == "bce":
        label_description = "Bernoulli coinflip labels in `{0, 1}`"
        loss_description = "`BCEWithLogitsLoss`"
    elif loss_name == "mse":
        label_description = "Bernoulli coinflip labels encoded as `{-1, 1}`"
        loss_description = "`MSELoss` on raw scalar outputs"
    else:
        label_description = f"Bernoulli coinflip labels for loss mode `{loss_name}`"
        loss_description = f"loss mode `{loss_name}`"
    trainable_params = str(summaries["trainable_params"].iloc[0]) if "trainable_params" in summaries else "all"
    hidden_layers = int(summaries["hidden_layers"].iloc[0]) if "hidden_layers" in summaries else 2
    input_dim = int(summaries["input_dim"].iloc[0])
    hidden_dim = int(summaries["hidden_dim"].iloc[0])
    architecture = " -> ".join([str(input_dim)] + [str(hidden_dim)] * hidden_layers + ["1"])
    if trainable_params == "all":
        trainable_description = "all parameters were trainable"
    elif trainable_params == "middle-weight-only":
        trainable_names = str(summaries["trainable_param_names"].iloc[0])
        trainable_count = int(summaries["trainable_param_count"].iloc[0])
        total_count = int(summaries["total_param_count"].iloc[0])
        trainable_description = (
            f"only the middle `{summaries['hidden_dim'].iloc[0]}x{summaries['hidden_dim'].iloc[0]}` weight matrix "
            f"(`{trainable_names}`, {trainable_count}/{total_count} parameters) was trainable"
        )
    elif trainable_params == "hidden-64x64-weights-only":
        trainable_names = str(summaries["trainable_param_names"].iloc[0])
        trainable_count = int(summaries["trainable_param_count"].iloc[0])
        total_count = int(summaries["total_param_count"].iloc[0])
        matrix_count = len([name for name in trainable_names.split(";") if name])
        trainable_description = (
            f"only the {matrix_count} hidden `{hidden_dim}x{hidden_dim}` weight matrices "
            f"(`{trainable_names}`, {trainable_count}/{total_count} parameters) were trainable"
        )
    else:
        trainable_description = f"trainable parameter mode `{trainable_params}` was used"
    if finite_speed.empty:
        speed_sentence = "No optimizer reached 100% accuracy within the configured step budget."
    elif len(finite_speed) == 1:
        speed_sentence = (
            f"Only `{fastest['optimizer']}` reached 100% accuracy within the step budget, averaging "
            f"{fastest['mean_memorization_step']:.1f} steps among memorized runs."
        )
    else:
        speed_sentence = (
            f"Among optimizers that reached 100% accuracy within the step budget, `{fastest['optimizer']}` was fastest at "
            f"{fastest['mean_memorization_step']:.1f} steps, while `{slowest['optimizer']}` was slowest at "
            f"{slowest['mean_memorization_step']:.1f} steps."
        )
    text = f"""# Synthetic Random-Label Steepest-Norm Optimizer Experiment

## Summary
On a fixed synthetic binary memorization task with 1024 Gaussian 16-dimensional points, {memorization_sentence}. {speed_sentence} Loss curves and update-rank curves are in `plots/`.

## Method
- Dataset: one fixed synthetic dataset, `x ~ N(0, I_16)`, `n=1024`, with {label_description}; `data_seed={int(summaries['data_seed'].iloc[0])}`.
- Model: `{architecture}` parameterized network {activation_description} and {loss_description}; {trainable_description}.
- Optimizers: the original `steepest_norms` optimizer set, `l2`, `sign`, `nuclear`, `spectral`, `adam`, `sgd`, and `muon`, via `steepest_norms.optimizers.make_optimizer`.
- Tuning: Optuna TPESampler, log-uniform learning-rate search, objective `first_step_at_80pct_accuracy`; misses score as `tune_steps + tune_steps * (0.8 - final_accuracy)`. The top Optuna candidates were re-scored on fresh validation seeds, and the selected LR is the best validation mean. Tuning, validation, and final experiment seeds were disjoint.
- Schedule: cosine learning-rate decay to zero over {int(summaries['steps'].iloc[0])} full-batch optimizer steps; because every step uses all 1024 examples, one step is one epoch. Custom optimizers used momentum `{float(summaries['momentum'].iloc[0]):.1f}`; vanilla SGD used the original zero-momentum implementation.
- Runs: {int(speed['runs'].iloc[0])} independent initialization seeds per optimizer. The synthetic dataset was fixed across optimizers and seeds.
- Update metrics: every {rank_every} optimizer steps plus step 1 and the final step, for each trainable weight matrix update `Delta W`, stable rank was `sum(s_i^2) / s_1^2`; participation ratio was `(sum(s_i^2))^2 / sum(s_i^4)`. Bias-vector and frozen-matrix updates were excluded from singular-value metrics, and only aggregate per-run update metrics were stored.

## Learning-Rate Tuning
| optimizer | selected lr | validation objective | mean step to 80% acc | mean final acc | mean final loss | validation reached | source trial | source seed | optuna trials |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{best_rows}

## Speed Results
| optimizer | memorized runs | mean steps to 100% train acc | median steps | std steps | mean final loss | mean wall sec/run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{speed_rows}

## Update Rank Results
Late-window averages over the second half of training, using the per-step mean across weight matrices:

| optimizer | stable rank | participation ratio | update Frobenius norm |
| --- | ---: | ---: | ---: |
{rank_rows}

## Plots And Artifacts
- Mean loss plot: `plots/mean_loss_curves.html`
- Mean update stable-rank plot: `plots/mean_update_stable_rank.html`
- Mean update participation-ratio plot: `plots/mean_update_participation_ratio.html`
- Per-run summaries: `experiment_summaries.csv`
- Raw loss curves: `loss_curves.csv`
- Aggregate update rank curves: `update_rank_curves.csv`
- Threshold and final checkpoints: `runs/checkpoints/*.pt`
- Speed table: `speed_comparison.csv`
- Optuna trial table: `tuning_results.csv`
- Tuning validation table: `tuning_validation_results.csv`
- Run logs: `runs/*.jsonl`

## Negative And Null Findings
{negative}

## Analysis
The task is a pure memorization benchmark: labels are independent of inputs, so lower loss and earlier 100% training accuracy measure optimization speed and capacity use rather than generalization. The selected learning rates make all optimizers viable on the same step budget, which keeps the speed comparison from being dominated by under-tuned runs. Update stable rank and participation ratio separate optimizers that use dense, higher-rank matrix deltas from optimizers whose matrix deltas are intentionally low-rank or sign-like.

## Limitations
- Learning-rate tuning optimized one seed per trial; the selected LR is the best observed setting, not an estimate averaged over multiple seeds.
- The experiment is full-batch on one fixed random dataset; it does not measure minibatch noise sensitivity or dataset-to-dataset variance.
- The report compares speed to exact training memorization, not held-out accuracy, because the labels are coinflips.
"""
    report_path.write_text(text)
    return report_path


def run_all(args: argparse.Namespace) -> None:
    if args.clean and Path(args.artifact_dir).exists():
        shutil.rmtree(args.artifact_dir)
    tune_learning_rates(args)
    run_experiment(args)
    paths = analyze(args)
    for key, value in paths.items():
        print(f"{key}: {value}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Synthetic random-label steepest-norm optimizer experiment.")
    parser.add_argument("--artifact-dir", default="artifacts/synthetic_steepest_norms")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--optimizers", nargs="+", choices=OPTIMIZERS, default=OPTIMIZERS)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--tune-seed", type=int, default=1_000_000)
    parser.add_argument("--validation-seed", type=int, default=2_000_000)
    parser.add_argument("--optuna-seed", type=int, default=20260518)
    parser.add_argument("--data-seed", type=int, default=20260518)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--trials", type=int, default=80)
    parser.add_argument("--startup-trials", type=int, default=20)
    parser.add_argument("--validate-top-k", type=int, default=8)
    parser.add_argument("--validate-seeds", type=int, default=3)
    parser.add_argument("--max-trials-per-optimizer", type=int, default=100_000)
    parser.add_argument("--tune-target-accuracy", type=float, default=0.8)
    parser.add_argument("--tune-penalty-scale", type=float)
    parser.add_argument("--tune-steps", type=int, default=1200)
    parser.add_argument("--n-points", type=int, default=1024)
    parser.add_argument("--input-dim", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--hidden-layers", type=int, default=2)
    parser.add_argument("--activation", choices=["relu", "leaky_relu", "linear"], default="relu")
    parser.add_argument("--loss", choices=["bce", "mse"], default="bce")
    parser.add_argument(
        "--trainable-params",
        choices=["all", "middle-weight-only", "hidden-64x64-weights-only"],
        default="all",
    )
    parser.add_argument("--ns-steps", type=int, default=20)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--rank-every", type=int, default=10)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--clean-eval", action="store_true")
    parser.add_argument("--clean", action="store_true")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("tune")
    sub.add_parser("experiment")
    sub.add_parser("analyze")
    sub.add_parser("all")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.cmd == "tune":
        tune_learning_rates(args)
    elif args.cmd == "experiment":
        run_experiment(args)
    elif args.cmd == "analyze":
        paths = analyze(args)
        for key, value in paths.items():
            print(f"{key}: {value}")
    elif args.cmd == "all":
        run_all(args)
    else:
        parser.error(f"unknown command: {args.cmd}")


if __name__ == "__main__":
    main()
