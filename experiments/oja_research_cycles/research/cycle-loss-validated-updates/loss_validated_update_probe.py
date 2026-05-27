#!/usr/bin/env python3
"""C7 cheap probe for held-out loss-validated update selection.

The probe keeps the update norm fixed across candidate families. At each step it
computes all candidate directions from the same training microbatch, scores
shadow deltas on a held-out microbatch, and uses apply/revert evaluation to
compare that ranking against a separate held-out microbatch and next-train
microbatch. Trajectories are trained from the same initial seed schedule:
shadow-selected, fixed simple directions, a deterministic fixed mixture, and a
random-candidate selector.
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
from torch.nn.utils import parameters_to_vector, vector_to_parameters


SCHEMA = "ml-pytorch-experiment-v1"
CANDIDATES = (
    "adam",
    "diag_adam",
    "full_grad",
    "lowrank_svd",
    "random_subspace",
    "sign",
    "momentum",
    "polar_momentum",
)
FIXED_BASELINE_POLICIES = (
    "always_adam",
    "always_full_grad",
    "always_momentum",
    "fixed_mix_full_momentum",
)
POLICIES = ("shadow_selected", *FIXED_BASELINE_POLICIES, "random_selector")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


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
    def __init__(self, in_dim: int = 64, hidden: int = 96, classes: int = 10) -> None:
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
    seeds: tuple[int, ...]
    steps: int
    batch_size: int
    shadow_batch_size: int
    eval_batch_size: int
    train_size: int
    eval_size: int
    step_norm: float
    beta1: float
    beta2: float
    momentum_beta: float
    eps: float
    lowrank_rank: int
    random_rank: int
    device: str
    output_dir: Path
    report_path: Path
    run_id: str
    log_every: int


@dataclass
class CandidatePack:
    deltas: dict[str, torch.Tensor]
    next_m: torch.Tensor
    next_v: torch.Tensor
    next_momentum: torch.Tensor


@dataclass
class PolicyState:
    model: nn.Module
    m: torch.Tensor
    v: torch.Tensor
    momentum: torch.Tensor
    random_q: torch.Tensor
    rng: torch.Generator
    step_idx: int = 0


def parse_seeds(text: str) -> tuple[int, ...]:
    return tuple(int(part.strip()) for part in text.split(",") if part.strip())


def set_deterministic(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)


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


def load_digits_tensors(seed: int, train_size: int, eval_size: int) -> tuple[str, torch.Tensor, ...]:
    digits = load_digits()
    x = torch.tensor(digits.images, dtype=torch.float32).div_(16.0)
    y = torch.tensor(digits.target, dtype=torch.long)
    all_idx = np.arange(len(y))
    holdout_n = min(eval_size, max(1, len(y) // 5))
    train_n = min(train_size, len(y) - holdout_n)
    train_idx, eval_idx = train_test_split(
        all_idx,
        train_size=train_n,
        test_size=holdout_n,
        stratify=y.numpy(),
        random_state=seed,
    )
    return "sklearn_digits", x[train_idx], y[train_idx], x[eval_idx], y[eval_idx]


def make_batches(num_examples: int, steps: int, batch_size: int, seed: int, salt: int) -> list[torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed + salt)
    return [torch.randint(0, num_examples, (batch_size,), generator=gen) for _ in range(steps)]


def evaluate(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
    model.eval()
    with torch.no_grad():
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        acc = (logits.argmax(dim=1) == y).float().mean()
    return float(loss.item()), float(acc.item())


def grad_for_batch(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor], float]:
    model.train()
    model.zero_grad(set_to_none=True)
    logits = model(x)
    loss = F.cross_entropy(logits, y)
    loss.backward()
    grad_tensors: list[torch.Tensor] = []
    for p in model.parameters():
        if p.grad is None:
            grad_tensors.append(torch.zeros_like(p))
        else:
            grad_tensors.append(p.grad.detach().clone())
    grad_vec = parameters_to_vector(grad_tensors).detach()
    return grad_vec, grad_tensors, float(loss.item())


def vector_chunks(vec: torch.Tensor, params: list[nn.Parameter]) -> list[torch.Tensor]:
    chunks: list[torch.Tensor] = []
    offset = 0
    for p in params:
        n = p.numel()
        chunks.append(vec[offset : offset + n].view_as(p))
        offset += n
    return chunks


def vector_from_tensors(tensors: list[torch.Tensor]) -> torch.Tensor:
    return parameters_to_vector([t.detach() for t in tensors]).detach()


def normalize_delta(direction: torch.Tensor, target_norm: float) -> torch.Tensor:
    norm = torch.linalg.vector_norm(direction)
    if not torch.isfinite(norm) or float(norm.item()) <= 1.0e-12:
        return torch.zeros_like(direction)
    return direction * (target_norm / norm.clamp_min(1.0e-12))


def make_random_q(dim: int, rank: int, seed: int, device: torch.device) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed + 919_391)
    raw = torch.randn((dim, min(rank, dim)), generator=gen, dtype=torch.float32)
    q, _ = torch.linalg.qr(raw, mode="reduced")
    return q.to(device=device)


def lowrank_svd_direction(grad_tensors: list[torch.Tensor], rank: int) -> torch.Tensor:
    out: list[torch.Tensor] = []
    for grad in grad_tensors:
        if grad.ndim == 2 and min(grad.shape) >= 2:
            r = max(1, min(rank, grad.shape[0], grad.shape[1]))
            u, s, vh = torch.linalg.svd(grad, full_matrices=False)
            approx = (u[:, :r] * s[:r]) @ vh[:r, :]
            out.append(-approx)
        else:
            out.append(-grad)
    return vector_from_tensors(out)


def polar_momentum_direction(momentum_vec: torch.Tensor, params: list[nn.Parameter]) -> torch.Tensor:
    out: list[torch.Tensor] = []
    for tensor in vector_chunks(momentum_vec, params):
        if tensor.ndim == 2 and min(tensor.shape) >= 2:
            u, _, vh = torch.linalg.svd(tensor, full_matrices=False)
            out.append(-(u @ vh))
        else:
            out.append(-tensor)
    return vector_from_tensors(out)


def make_candidates(
    grad_vec: torch.Tensor,
    grad_tensors: list[torch.Tensor],
    state: PolicyState,
    cfg: Config,
) -> CandidatePack:
    params = list(state.model.parameters())
    next_step = state.step_idx + 1
    next_m = cfg.beta1 * state.m + (1.0 - cfg.beta1) * grad_vec
    next_v = cfg.beta2 * state.v + (1.0 - cfg.beta2) * grad_vec.square()
    next_momentum = cfg.momentum_beta * state.momentum + (1.0 - cfg.momentum_beta) * grad_vec
    m_hat = next_m / (1.0 - cfg.beta1**next_step)
    v_hat = next_v / (1.0 - cfg.beta2**next_step)
    denom = v_hat.sqrt().add(cfg.eps)

    raw: dict[str, torch.Tensor] = {
        "adam": -(m_hat / denom),
        "diag_adam": -(grad_vec / denom),
        "full_grad": -grad_vec,
        "lowrank_svd": lowrank_svd_direction(grad_tensors, cfg.lowrank_rank),
        "random_subspace": -(state.random_q @ (state.random_q.T @ grad_vec)),
        "sign": -torch.sign(grad_vec),
        "momentum": -next_momentum,
        "polar_momentum": polar_momentum_direction(next_momentum, params),
    }
    deltas = {name: normalize_delta(direction, cfg.step_norm) for name, direction in raw.items()}
    return CandidatePack(deltas=deltas, next_m=next_m, next_v=next_v, next_momentum=next_momentum)


def evaluate_with_delta(model: nn.Module, delta: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> float:
    params = list(model.parameters())
    base = parameters_to_vector(params).detach().clone()
    with torch.no_grad():
        vector_to_parameters(base + delta, params)
    loss, _ = evaluate(model, x, y)
    with torch.no_grad():
        vector_to_parameters(base, params)
    return loss


def apply_delta_and_state(state: PolicyState, pack: CandidatePack, selected: str) -> None:
    params = list(state.model.parameters())
    base = parameters_to_vector(params).detach()
    with torch.no_grad():
        vector_to_parameters(base + pack.deltas[selected], params)
    state.m = pack.next_m.detach()
    state.v = pack.next_v.detach()
    state.momentum = pack.next_momentum.detach()
    state.step_idx += 1


def ranks(values: dict[str, float]) -> dict[str, float]:
    ordered = sorted(values.items(), key=lambda kv: (kv[1], kv[0]))
    result: dict[str, float] = {}
    i = 0
    while i < len(ordered):
        j = i + 1
        while j < len(ordered) and math.isclose(ordered[j][1], ordered[i][1], rel_tol=0.0, abs_tol=1.0e-12):
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            result[ordered[k][0]] = avg_rank
        i = j
    return result


def spearman(a: dict[str, float], b: dict[str, float]) -> float:
    keys = [k for k in CANDIDATES if k in a and k in b]
    if len(keys) < 2:
        return float("nan")
    ra = ranks({k: a[k] for k in keys})
    rb = ranks({k: b[k] for k in keys})
    va = np.asarray([ra[k] for k in keys], dtype=np.float64)
    vb = np.asarray([rb[k] for k in keys], dtype=np.float64)
    if float(np.std(va)) == 0.0 or float(np.std(vb)) == 0.0:
        return float("nan")
    return float(np.corrcoef(va, vb)[0, 1])


def kendall_tau(a: dict[str, float], b: dict[str, float]) -> float:
    keys = [k for k in CANDIDATES if k in a and k in b]
    concordant = 0
    discordant = 0
    for i, ki in enumerate(keys):
        for kj in keys[i + 1 :]:
            da = a[ki] - a[kj]
            db = b[ki] - b[kj]
            if abs(da) <= 1.0e-12 or abs(db) <= 1.0e-12:
                continue
            if da * db > 0.0:
                concordant += 1
            else:
                discordant += 1
    total = concordant + discordant
    if total == 0:
        return float("nan")
    return float((concordant - discordant) / total)


def auc(values: list[float]) -> float:
    if not values:
        return float("nan")
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def init_policy_states(seed: int, cfg: Config, device: torch.device) -> dict[str, PolicyState]:
    set_deterministic(seed)
    base_model = TinyMLP().to(device)
    base_params = parameters_to_vector(list(base_model.parameters())).detach().clone()
    dim = base_params.numel()
    states: dict[str, PolicyState] = {}
    for i, policy in enumerate(POLICIES):
        model = TinyMLP().to(device)
        with torch.no_grad():
            vector_to_parameters(base_params.clone(), list(model.parameters()))
        q = make_random_q(dim, cfg.random_rank, seed + i * 10_000, device)
        states[policy] = PolicyState(
            model=model,
            m=torch.zeros(dim, dtype=base_params.dtype, device=device),
            v=torch.zeros(dim, dtype=base_params.dtype, device=device),
            momentum=torch.zeros(dim, dtype=base_params.dtype, device=device),
            random_q=q,
            rng=torch.Generator(device="cpu").manual_seed(seed + 818_181 + i),
        )
    return states


def batch(x: torch.Tensor, y: torch.Tensor, idx: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    return x[idx].to(device), y[idx].to(device)


def run_seed(
    seed: int,
    cfg: Config,
    logger: JsonlLogger,
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, object]]:
    set_deterministic(seed)
    device = torch.device(cfg.device)
    dataset_name, x_train, y_train, x_eval, y_eval = load_digits_tensors(seed, cfg.train_size, cfg.eval_size)
    split = max(cfg.shadow_batch_size, min(x_eval.shape[0] // 2, x_eval.shape[0] - cfg.eval_batch_size))
    x_shadow_pool, y_shadow_pool = x_eval[:split], y_eval[:split]
    x_actual_pool, y_actual_pool = x_eval[split:], y_eval[split:]
    if x_actual_pool.shape[0] < cfg.eval_batch_size:
        x_actual_pool, y_actual_pool = x_eval, y_eval

    train_batches = make_batches(x_train.shape[0], cfg.steps, cfg.batch_size, seed, 10_001)
    next_train_batches = make_batches(x_train.shape[0], cfg.steps, cfg.eval_batch_size, seed, 20_002)
    shadow_batches = make_batches(x_shadow_pool.shape[0], cfg.steps, cfg.shadow_batch_size, seed, 30_003)
    actual_batches = make_batches(x_actual_pool.shape[0], cfg.steps, cfg.eval_batch_size, seed, 40_004)
    states = init_policy_states(seed, cfg, device)

    policy_rows: list[dict[str, object]] = []
    ranking_rows: list[dict[str, object]] = []
    eval_curves: dict[str, list[float]] = {policy: [] for policy in POLICIES}
    train_curves: dict[str, list[float]] = {policy: [] for policy in POLICIES}
    selection_counts: dict[str, dict[str, int]] = {
        policy: {candidate: 0 for candidate in CANDIDATES} for policy in POLICIES
    }

    full_eval_x = x_eval.to(device)
    full_eval_y = y_eval.to(device)
    initial_eval_loss, initial_eval_acc = evaluate(states["shadow_selected"].model, full_eval_x, full_eval_y)
    for policy in POLICIES:
        eval_curves[policy].append(initial_eval_loss)
        train_curves[policy].append(float("nan"))
    logger.write(
        "eval",
        "eval",
        0,
        "ok",
        metrics={"seed": seed, "initial_eval_loss": initial_eval_loss, "initial_eval_acc": initial_eval_acc},
        message=f"{dataset_name} initial evaluation",
    )

    for step in range(cfg.steps):
        train_x, train_y = batch(x_train, y_train, train_batches[step], device)
        next_train_x, next_train_y = batch(x_train, y_train, next_train_batches[step], device)
        shadow_x, shadow_y = batch(x_shadow_pool, y_shadow_pool, shadow_batches[step], device)
        actual_x, actual_y = batch(x_actual_pool, y_actual_pool, actual_batches[step], device)

        for policy, state in states.items():
            grad_vec, grad_tensors, train_loss = grad_for_batch(state.model, train_x, train_y)
            if not torch.isfinite(grad_vec).all():
                raise FloatingPointError(f"nonfinite gradient for seed={seed} policy={policy} step={step}")
            pack = make_candidates(grad_vec, grad_tensors, state, cfg)

            if policy == "shadow_selected":
                shadow_losses = {
                    name: evaluate_with_delta(state.model, delta, shadow_x, shadow_y)
                    for name, delta in pack.deltas.items()
                }
                actual_eval_losses = {
                    name: evaluate_with_delta(state.model, delta, actual_x, actual_y)
                    for name, delta in pack.deltas.items()
                }
                actual_train_losses = {
                    name: evaluate_with_delta(state.model, delta, next_train_x, next_train_y)
                    for name, delta in pack.deltas.items()
                }
                best_shadow = min(shadow_losses, key=shadow_losses.get)
                best_actual = min(actual_eval_losses, key=actual_eval_losses.get)
                ranking_rows.append(
                    {
                        "seed": seed,
                        "step": step,
                        "shadow_selected": best_shadow,
                        "actual_eval_best": best_actual,
                        "shadow_vs_actual_eval_kendall": kendall_tau(shadow_losses, actual_eval_losses),
                        "shadow_vs_actual_eval_spearman": spearman(shadow_losses, actual_eval_losses),
                        "shadow_vs_actual_train_kendall": kendall_tau(shadow_losses, actual_train_losses),
                        "shadow_vs_actual_train_spearman": spearman(shadow_losses, actual_train_losses),
                        "shadow_selected_actual_eval_loss": actual_eval_losses[best_shadow],
                        "adam_actual_eval_loss": actual_eval_losses["adam"],
                        "shadow_selected_actual_train_loss": actual_train_losses[best_shadow],
                        "adam_actual_train_loss": actual_train_losses["adam"],
                        **{f"shadow_loss_{name}": shadow_losses[name] for name in CANDIDATES},
                        **{f"actual_eval_loss_{name}": actual_eval_losses[name] for name in CANDIDATES},
                    }
                )
                selected = best_shadow
            elif policy == "always_adam":
                selected = "adam"
            elif policy == "always_full_grad":
                selected = "full_grad"
            elif policy == "always_momentum":
                selected = "momentum"
            elif policy == "fixed_mix_full_momentum":
                selected = "full_grad" if step % 5 == 0 else "momentum"
            else:
                selected = CANDIDATES[int(torch.randint(0, len(CANDIDATES), (1,), generator=state.rng).item())]

            apply_delta_and_state(state, pack, selected)
            eval_loss, eval_acc = evaluate(state.model, full_eval_x, full_eval_y)
            selection_counts[policy][selected] += 1
            eval_curves[policy].append(eval_loss)
            train_curves[policy].append(train_loss)
            policy_rows.append(
                {
                    "seed": seed,
                    "step": step,
                    "policy": policy,
                    "selected": selected,
                    "train_loss": train_loss,
                    "eval_loss": eval_loss,
                    "eval_acc": eval_acc,
                    "grad_norm": float(torch.linalg.vector_norm(grad_vec).item()),
                    "update_norm": cfg.step_norm,
                }
            )

        if step % cfg.log_every == 0 or step == cfg.steps - 1:
            logger.write(
                "train_step",
                "train",
                step + 1,
                "ok",
                metrics={
                    "seed": seed,
                    "shadow_eval_loss": eval_curves["shadow_selected"][-1],
                    "adam_eval_loss": eval_curves["always_adam"][-1],
                    "full_grad_eval_loss": eval_curves["always_full_grad"][-1],
                    "momentum_eval_loss": eval_curves["always_momentum"][-1],
                    "fixed_mix_eval_loss": eval_curves["fixed_mix_full_momentum"][-1],
                    "random_eval_loss": eval_curves["random_selector"][-1],
                },
            )

    seed_summary: dict[str, object] = {
        "seed": seed,
        "dataset": dataset_name,
        "initial_eval_loss": initial_eval_loss,
        "initial_eval_acc": initial_eval_acc,
    }
    for policy in POLICIES:
        final_loss, final_acc = evaluate(states[policy].model, full_eval_x, full_eval_y)
        seed_summary[f"{policy}_eval_auc"] = auc(eval_curves[policy])
        seed_summary[f"{policy}_final_eval_loss"] = final_loss
        seed_summary[f"{policy}_final_eval_acc"] = final_acc
        for candidate in CANDIDATES:
            seed_summary[f"{policy}_selected_{candidate}"] = selection_counts[policy][candidate]
    return policy_rows, ranking_rows, seed_summary


def summarize(
    cfg: Config,
    seed_summaries: list[dict[str, object]],
    ranking_rows: list[dict[str, object]],
    elapsed: float,
    max_rss_mb: float,
) -> dict[str, object]:
    summary: dict[str, object] = {
        "run_id": cfg.run_id,
        "seeds": list(cfg.seeds),
        "steps": cfg.steps,
        "candidate_count": len(CANDIDATES),
        "candidates": list(CANDIDATES),
        "policies": list(POLICIES),
        "fixed_baseline_policies": list(FIXED_BASELINE_POLICIES),
        "step_norm": cfg.step_norm,
        "device": cfg.device,
        "elapsed_sec": elapsed,
        "max_rss_mb": max_rss_mb,
        "nonfinite_count": 0,
        "selector_extra_shadow_evals_per_step": len(CANDIDATES),
        "ranking_audit_extra_evals_per_step": 2 * len(CANDIDATES),
        "selector_plus_audit_extra_evals_total": len(cfg.seeds) * cfg.steps * 3 * len(CANDIDATES),
    }
    for metric in (
        "shadow_vs_actual_eval_kendall",
        "shadow_vs_actual_eval_spearman",
        "shadow_vs_actual_train_kendall",
        "shadow_vs_actual_train_spearman",
    ):
        vals = [float(row[metric]) for row in ranking_rows]
        summary[f"{metric}_mean"] = finite_mean(vals)
        summary[f"{metric}_std"] = finite_std(vals)

    for policy in POLICIES:
        auc_vals = [float(s[f"{policy}_eval_auc"]) for s in seed_summaries]
        final_losses = [float(s[f"{policy}_final_eval_loss"]) for s in seed_summaries]
        final_accs = [float(s[f"{policy}_final_eval_acc"]) for s in seed_summaries]
        summary[f"{policy}_eval_auc_mean"] = finite_mean(auc_vals)
        summary[f"{policy}_eval_auc_std"] = finite_std(auc_vals)
        summary[f"{policy}_final_eval_loss_mean"] = finite_mean(final_losses)
        summary[f"{policy}_final_eval_acc_mean"] = finite_mean(final_accs)
        total = sum(int(s[f"{policy}_selected_{candidate}"]) for s in seed_summaries for candidate in CANDIDATES)
        for candidate in CANDIDATES:
            count = sum(int(s[f"{policy}_selected_{candidate}"]) for s in seed_summaries)
            summary[f"{policy}_selection_freq_{candidate}"] = count / total if total else float("nan")

    selected_auc = float(summary["shadow_selected_eval_auc_mean"])
    adam_auc = float(summary["always_adam_eval_auc_mean"])
    random_auc = float(summary["random_selector_eval_auc_mean"])
    fixed_auc_by_policy = {
        policy: float(summary[f"{policy}_eval_auc_mean"]) for policy in FIXED_BASELINE_POLICIES
    }
    best_fixed_policy = min(fixed_auc_by_policy, key=fixed_auc_by_policy.get)
    best_fixed_auc = fixed_auc_by_policy[best_fixed_policy]
    selected_final_loss = float(summary["shadow_selected_final_eval_loss_mean"])
    selected_final_acc = float(summary["shadow_selected_final_eval_acc_mean"])
    best_fixed_final_loss = float(summary[f"{best_fixed_policy}_final_eval_loss_mean"])
    best_fixed_final_acc = float(summary[f"{best_fixed_policy}_final_eval_acc_mean"])
    selector_max_freq = max(
        float(summary[f"shadow_selected_selection_freq_{candidate}"]) for candidate in CANDIDATES
    )
    summary["selected_vs_adam_auc_improvement_pct"] = 100.0 * (adam_auc - selected_auc) / adam_auc
    summary["selected_vs_random_auc_improvement_pct"] = 100.0 * (random_auc - selected_auc) / random_auc
    summary["best_fixed_baseline_policy"] = best_fixed_policy
    summary["best_fixed_baseline_eval_auc_mean"] = best_fixed_auc
    summary["best_fixed_baseline_final_eval_loss_mean"] = best_fixed_final_loss
    summary["best_fixed_baseline_final_eval_acc_mean"] = best_fixed_final_acc
    summary["selected_vs_best_fixed_auc_improvement_pct"] = 100.0 * (best_fixed_auc - selected_auc) / best_fixed_auc
    summary["selected_final_loss_no_harm_vs_best_fixed"] = selected_final_loss <= best_fixed_final_loss
    summary["selected_final_acc_no_harm_vs_best_fixed"] = selected_final_acc >= best_fixed_final_acc
    summary["selector_single_policy_max_freq"] = selector_max_freq
    summary["selector_not_single_fixed_policy"] = selector_max_freq < 0.95
    summary["decision_rule_pass"] = bool(
        float(summary["selected_vs_best_fixed_auc_improvement_pct"]) >= 3.0
        and bool(summary["selected_final_loss_no_harm_vs_best_fixed"])
        and bool(summary["selected_final_acc_no_harm_vs_best_fixed"])
        and bool(summary["selector_not_single_fixed_policy"])
    )
    return summary


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_report(
    cfg: Config,
    summary: dict[str, object],
    seed_summaries: list[dict[str, object]],
    result_paths: dict[str, Path],
) -> None:
    cfg.report_path.parent.mkdir(parents=True, exist_ok=True)
    sel = "PASS" if summary["decision_rule_pass"] else "FAIL"
    best_fixed = str(summary["best_fixed_baseline_policy"])
    lines = [
        "# C7 Loss-Validated Update Selection Probe",
        "",
        f"Run ID: `{cfg.run_id}`",
        "",
        "## Setup",
        "",
        "- Task: test whether held-out microbatch shadow loss ranks same-norm update families well enough to select useful updates.",
        f"- Dataset/model: local `sklearn_digits`, tiny 2-hidden-layer MLP, seeds `{','.join(map(str, cfg.seeds))}`.",
        f"- Device: `{cfg.device}`; step norm `{cfg.step_norm}`; steps per seed `{cfg.steps}`; batch `{cfg.batch_size}`; shadow batch `{cfg.shadow_batch_size}`.",
        f"- Candidates: `{', '.join(CANDIDATES)}`.",
        f"- Policies: `{', '.join(POLICIES)}`.",
        "- Fixed mixture baseline: `fixed_mix_full_momentum` selects `full_grad` every fifth step and `momentum` otherwise.",
        "- Method: compute candidate directions from one train batch, evaluate same-norm apply/revert deltas on a shadow held-out microbatch for the selector, compare the selector ranking to apply/revert actual held-out and next-train microbatches, then train selected, fixed-baseline, mixture, and random-selector trajectories.",
        "",
        "## Metrics",
        "",
        f"- Shadow vs actual held-out Kendall tau: `{summary['shadow_vs_actual_eval_kendall_mean']:.4f}` +/- `{summary['shadow_vs_actual_eval_kendall_std']:.4f}`.",
        f"- Shadow vs actual held-out Spearman rho: `{summary['shadow_vs_actual_eval_spearman_mean']:.4f}` +/- `{summary['shadow_vs_actual_eval_spearman_std']:.4f}`.",
        f"- Shadow vs next-train Kendall tau: `{summary['shadow_vs_actual_train_kendall_mean']:.4f}` +/- `{summary['shadow_vs_actual_train_kendall_std']:.4f}`.",
        f"- Selected eval-loss AUC: `{summary['shadow_selected_eval_auc_mean']:.4f}`; best fixed baseline `{best_fixed}` AUC: `{summary['best_fixed_baseline_eval_auc_mean']:.4f}`.",
        f"- Fixed AUCs: always-Adam `{summary['always_adam_eval_auc_mean']:.4f}`, always-full-gradient `{summary['always_full_grad_eval_auc_mean']:.4f}`, always-momentum `{summary['always_momentum_eval_auc_mean']:.4f}`, fixed mixture `{summary['fixed_mix_full_momentum_eval_auc_mean']:.4f}`.",
        f"- Random-selector AUC: `{summary['random_selector_eval_auc_mean']:.4f}`.",
        f"- Selected vs best fixed AUC improvement: `{summary['selected_vs_best_fixed_auc_improvement_pct']:.2f}%`.",
        f"- Selected vs Adam AUC improvement: `{summary['selected_vs_adam_auc_improvement_pct']:.2f}%`.",
        f"- Selected final eval loss / acc: `{summary['shadow_selected_final_eval_loss_mean']:.4f}` / `{summary['shadow_selected_final_eval_acc_mean']:.4f}`.",
        f"- Best fixed final eval loss / acc: `{summary['best_fixed_baseline_final_eval_loss_mean']:.4f}` / `{summary['best_fixed_baseline_final_eval_acc_mean']:.4f}`.",
        f"- No-final-harm checks vs best fixed: loss `{summary['selected_final_loss_no_harm_vs_best_fixed']}`, accuracy `{summary['selected_final_acc_no_harm_vs_best_fixed']}`.",
        "",
        "## Shadow Selection Frequencies",
        "",
    ]
    for candidate in CANDIDATES:
        lines.append(
            f"- `{candidate}`: `{100.0 * float(summary[f'shadow_selected_selection_freq_{candidate}']):.1f}%`"
        )
    lines.extend(
        [
            "",
            "## Decision",
            "",
            "- Decision rule: continue only if selected update beats the best fixed baseline by >= 3% eval-loss AUC, has no final loss/accuracy harm, and the gain is not just choosing one fixed policy.",
            f"- Result: `{sel}`.",
            f"- Recommendation: `{'continue' if summary['decision_rule_pass'] else 'stop'}` under the strict fixed-baseline gate.",
            "",
            "## Runtime And Artifacts",
            "",
            f"- Wall time: `{summary['elapsed_sec']:.2f}` sec.",
            f"- Peak RSS: `{summary['max_rss_mb']:.1f}` MB. CUDA was not used.",
            f"- Nonfinite/instability count: `{summary['nonfinite_count']}`.",
            f"- Selector extra cost: `{summary['selector_extra_shadow_evals_per_step']}` shadow apply/revert evals per step; ranking audit adds `{summary['ranking_audit_extra_evals_per_step']}` evals per step; selector plus audit total `{summary['selector_plus_audit_extra_evals_total']}` evals.",
            f"- Summary JSON: `{result_paths['summary']}`.",
            f"- Ranking CSV: `{result_paths['ranking_csv']}`.",
            f"- Policy CSV: `{result_paths['policy_csv']}`.",
            f"- JSONL log: `{result_paths['log']}`.",
            "",
            "## Seed Summaries",
            "",
        ]
    )
    for seed_summary in seed_summaries:
        fixed_seed_aucs = {
            policy: float(seed_summary[f"{policy}_eval_auc"]) for policy in FIXED_BASELINE_POLICIES
        }
        best_seed_fixed = min(fixed_seed_aucs, key=fixed_seed_aucs.get)
        lines.append(
            "- "
            f"seed `{seed_summary['seed']}`: selected AUC `{seed_summary['shadow_selected_eval_auc']:.4f}`, "
            f"best fixed `{best_seed_fixed}` AUC `{fixed_seed_aucs[best_seed_fixed]:.4f}`, "
            f"random-selector AUC `{seed_summary['random_selector_eval_auc']:.4f}`, "
            f"selected final acc `{seed_summary['shadow_selected_final_eval_acc']:.4f}`."
        )
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "- This is a cheap CPU digits probe, not a Fashion-MNIST or GPU benchmark.",
            "- All candidates are normalized to the same parameter update norm, so this tests update direction selection rather than each optimizer's native learning-rate schedule.",
            "- The one-step ranking comparison uses microbatches; it is decision-relevant for the local probe but not enough to claim robust generalization.",
        ]
    )
    cfg.report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> Config:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--shadow-batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--train-size", type=int, default=1200)
    parser.add_argument("--eval-size", type=int, default=360)
    parser.add_argument("--step-norm", type=float, default=0.08)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.99)
    parser.add_argument("--momentum-beta", type=float, default=0.9)
    parser.add_argument("--eps", type=float, default=1.0e-8)
    parser.add_argument("--lowrank-rank", type=int, default=4)
    parser.add_argument("--random-rank", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", type=Path, default=Path("/workspace/research/cycle-loss-validated-updates/results"))
    parser.add_argument("--report-path", type=Path, default=Path("/workspace/reports/C7_loss_validated_updates.md"))
    parser.add_argument("--run-id", default=f"C7_loss_validated_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}")
    parser.add_argument("--log-every", type=int, default=5)
    args = parser.parse_args()
    if args.device != "cpu" and not torch.cuda.is_available():
        raise RuntimeError(f"requested device {args.device}, but CUDA is unavailable")
    return Config(
        seeds=parse_seeds(args.seeds),
        steps=args.steps,
        batch_size=args.batch_size,
        shadow_batch_size=args.shadow_batch_size,
        eval_batch_size=args.eval_batch_size,
        train_size=args.train_size,
        eval_size=args.eval_size,
        step_norm=args.step_norm,
        beta1=args.beta1,
        beta2=args.beta2,
        momentum_beta=args.momentum_beta,
        eps=args.eps,
        lowrank_rank=args.lowrank_rank,
        random_rank=args.random_rank,
        device=args.device,
        output_dir=args.output_dir,
        report_path=args.report_path,
        run_id=args.run_id,
        log_every=args.log_every,
    )


def main() -> None:
    cfg = parse_args()
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = cfg.output_dir.parent / "logs" / f"{cfg.run_id}.jsonl"
    logger = JsonlLogger(log_path, cfg.run_id)
    start = time.time()
    logger.write(
        "run_start",
        "setup",
        0,
        "starting",
        config={
            "seeds": list(cfg.seeds),
            "steps": cfg.steps,
            "batch_size": cfg.batch_size,
            "shadow_batch_size": cfg.shadow_batch_size,
            "eval_batch_size": cfg.eval_batch_size,
            "step_norm": cfg.step_norm,
            "device": cfg.device,
            "candidates": list(CANDIDATES),
            "policies": list(POLICIES),
            "fixed_baseline_policies": list(FIXED_BASELINE_POLICIES),
        },
    )
    policy_rows: list[dict[str, object]] = []
    ranking_rows: list[dict[str, object]] = []
    seed_summaries: list[dict[str, object]] = []
    try:
        for seed in cfg.seeds:
            p_rows, r_rows, seed_summary = run_seed(seed, cfg, logger)
            policy_rows.extend(p_rows)
            ranking_rows.extend(r_rows)
            seed_summaries.append(seed_summary)
    except Exception as exc:
        logger.write(
            "error",
            "train",
            0,
            "error",
            exception={"type": type(exc).__name__, "message": str(exc)},
        )
        raise

    elapsed = time.time() - start
    max_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    summary = summarize(cfg, seed_summaries, ranking_rows, elapsed, max_rss_mb)
    summary_path = cfg.output_dir / f"{cfg.run_id}_summary.json"
    ranking_csv = cfg.output_dir / f"{cfg.run_id}_ranking.csv"
    policy_csv = cfg.output_dir / f"{cfg.run_id}_policy.csv"
    seed_csv = cfg.output_dir / f"{cfg.run_id}_seed_summary.csv"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_csv(ranking_csv, ranking_rows)
    write_csv(policy_csv, policy_rows)
    write_csv(seed_csv, seed_summaries)
    result_paths = {
        "summary": summary_path,
        "ranking_csv": ranking_csv,
        "policy_csv": policy_csv,
        "seed_csv": seed_csv,
        "log": log_path,
    }
    write_report(cfg, summary, seed_summaries, result_paths)
    logger.write(
        "run_end",
        "done",
        cfg.steps,
        "completed",
        metrics={
            "elapsed_sec": elapsed,
            "max_rss_mb": max_rss_mb,
            "shadow_vs_actual_eval_kendall_mean": summary["shadow_vs_actual_eval_kendall_mean"],
            "selected_vs_adam_auc_improvement_pct": summary["selected_vs_adam_auc_improvement_pct"],
            "selected_vs_best_fixed_auc_improvement_pct": summary["selected_vs_best_fixed_auc_improvement_pct"],
            "decision_rule_pass": float(summary["decision_rule_pass"]),
        },
        artifacts={key: str(path) for key, path in result_paths.items()},
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
