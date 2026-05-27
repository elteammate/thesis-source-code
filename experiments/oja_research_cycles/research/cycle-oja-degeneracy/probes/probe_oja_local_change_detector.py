#!/usr/bin/env python3
"""Oja-local change detectors for reset/reheat under covariance shifts.

This CPU-only toy probe tests low-constant detectors that inspect only the
current gradient, current Oja state, and detector-local EWMA history. Rolling
SVD/eigendecompositions are used only for the periodic SVD baseline, the prior
SVD-triggered comparator, and diagnostic metrics.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import torch


Tensor = torch.Tensor

ALL_STREAMS = ["stationary", "abrupt_switch", "equal_eigs", "tail_energy", "rotating"]
ALL_METHODS = [
    "galore_svd",
    "oja_qr",
    "oja_adaptive_svd_spike",
    "local_residual_reheat",
    "local_cosine_reheat",
    "local_oja_delta_reheat",
    "local_combined_reheat",
    "local_residual_mix_reset",
]
LOCAL_METHODS = {
    "local_residual_reheat",
    "local_cosine_reheat",
    "local_oja_delta_reheat",
    "local_combined_reheat",
    "local_residual_mix_reset",
}
METHOD_COST_NOTES = {
    "galore_svd": "rolling covariance eig/SVD every refresh_period; oracle periodic SVD baseline",
    "oja_qr": "plain O(dk) Oja update plus per-step QR cleanup",
    "oja_adaptive_svd_spike": "previous C3 comparator: Oja update plus rolling-SVD projector-distance trigger",
    "local_residual_reheat": "Oja-local EWMA residual-fraction spike; reheats Oja LR only",
    "local_cosine_reheat": "Oja-local projected-update/coefficient cosine drop; reheats Oja LR only",
    "local_oja_delta_reheat": "Oja-local Oja-step norm proxy spike; reheats Oja LR only",
    "local_combined_reheat": "Oja-local EWMA residual, cosine/drop, and delta votes with cooldown; reheats Oja LR only",
    "local_residual_mix_reset": "Oja-local residual-spike detector; partially replaces one column with the normalized residual direction",
}


def canonical_qr(x: Tensor) -> Tensor:
    q, r = torch.linalg.qr(x, mode="reduced")
    signs = torch.sign(torch.diag(r))
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    return q * signs.unsqueeze(0)


def projector(q: Tensor) -> Tensor:
    return q @ q.T


def projector_distance(q_a: Tensor, q_b: Tensor) -> float:
    k = q_a.shape[1]
    return ((projector(q_a) - projector(q_b)).norm() / math.sqrt(k)).item()


def cosine(a: Tensor, b: Tensor, eps: float = 1e-12) -> float:
    denom = a.norm() * b.norm()
    if denom.item() < eps:
        return 1.0
    return (torch.dot(a, b) / denom.clamp_min(eps)).item()


def rel_error(a: Tensor, b: Tensor, eps: float = 1e-12) -> float:
    return ((a - b).norm() / b.norm().clamp_min(eps)).item()


def mean(values: Iterable[float]) -> float:
    xs = list(values)
    return float(sum(xs) / len(xs)) if xs else float("nan")


def percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    xs = sorted(values)
    idx = min(len(xs) - 1, max(0, round((len(xs) - 1) * q)))
    return float(xs[idx])


def topk_eigh_from_buffer(buffer: list[Tensor], rank: int) -> tuple[Tensor, Tensor]:
    g = torch.stack(buffer, dim=0)
    cov = g.T @ g / max(1, g.shape[0])
    evals, evecs = torch.linalg.eigh(cov)
    return canonical_qr(evecs[:, -rank:]), evals


def covariance_from_basis(d: int, basis: Tensor, strengths: Tensor, isotropic: float = 0.05) -> Tensor:
    cov = isotropic * torch.eye(d, dtype=torch.float64)
    for i in range(basis.shape[1]):
        cov = cov + strengths[i] * torch.outer(basis[:, i], basis[:, i])
    return cov


def sample_from_basis(d: int, basis: Tensor, strengths: Tensor, isotropic: float, gen: torch.Generator) -> Tensor:
    coeff = torch.randn(basis.shape[1], generator=gen, dtype=torch.float64) * strengths.sqrt()
    noise = torch.randn(d, generator=gen, dtype=torch.float64) * math.sqrt(isotropic)
    return basis @ coeff + noise


def stream_step(name: str, step: int, steps: int, d: int, rank: int, gen: torch.Generator) -> dict[str, Tensor | float | int | None]:
    eye = torch.eye(d, dtype=torch.float64)
    isotropic = 0.05
    event_step: int | None = None

    if name == "stationary":
        basis = eye[:, :rank]
        strengths = torch.linspace(5.0, 3.0, rank, dtype=torch.float64)
        target = basis
    elif name == "abrupt_switch":
        event_step = steps // 2
        cols = [0, 1] if step < event_step else [2, 3]
        basis = eye[:, cols[:rank]]
        strengths = torch.tensor([5.0, 3.0], dtype=torch.float64)[:rank]
        target = basis
    elif name == "equal_eigs":
        degenerate_dim = min(max(2 * rank, rank), d)
        basis = eye[:, :degenerate_dim]
        strengths = torch.full((degenerate_dim,), 3.0, dtype=torch.float64)
        target = basis
    elif name == "tail_energy":
        basis = eye[:, : min(rank + 2, d)]
        strengths = torch.tensor([4.0, 3.0, 2.6, 1.8][: basis.shape[1]], dtype=torch.float64)
        target = basis[:, :rank]
    elif name == "rotating":
        theta = 0.5 * math.pi * step / max(1, steps - 1)
        basis = torch.zeros(d, rank, dtype=torch.float64)
        basis[:, 0] = math.cos(theta) * eye[:, 0] + math.sin(theta) * eye[:, 2]
        basis[:, 1] = math.cos(theta) * eye[:, 1] + math.sin(theta) * eye[:, 3]
        strengths = torch.tensor([5.0, 3.0], dtype=torch.float64)[:rank]
        target = basis
        event_step = 0
    else:
        raise ValueError(f"unknown stream: {name}")

    g = sample_from_basis(d, basis, strengths, isotropic, gen)
    cov = covariance_from_basis(d, basis, strengths, isotropic)
    if name == "equal_eigs":
        top_energy = float(rank * (3.0 + isotropic))
    else:
        top_energy = float((strengths[:rank] + isotropic).sum().item())
    return {"g": g, "cov": cov, "target": target, "top_energy": top_energy, "event_step": event_step}


def target_distance(q: Tensor, target: Tensor) -> float:
    k = q.shape[1]
    if target.shape[1] == k:
        return projector_distance(q, target)
    leakage = q - target @ (target.T @ q)
    return (leakage.norm() / math.sqrt(k)).item()


def init_q(d: int, rank: int, seed: int) -> Tensor:
    gen = torch.Generator().manual_seed(10_000 + seed)
    return canonical_qr(torch.randn(d, rank, generator=gen, dtype=torch.float64))


def summarize_tail(values: list[float], burn_in: int) -> dict[str, float]:
    tail = values[burn_in:] if burn_in < len(values) else values
    return {
        "mean": mean(tail),
        "final": float(values[-1]),
        "max": float(max(tail)),
        "p10": percentile(tail, 0.10),
        "p90": percentile(tail, 0.90),
    }


def adaptation_lag(captured: list[float], event_step: int | None, threshold: float = 0.90) -> int | None:
    if event_step is None:
        return None
    for step in range(event_step, len(captured)):
        if captured[step] >= threshold:
            return step - event_step
    return None


@dataclass
class EwmaSignal:
    beta: float
    value: float | None = None

    def previous(self, default: float) -> float:
        return default if self.value is None else self.value

    def update(self, x: float) -> None:
        if self.value is None:
            self.value = x
        else:
            self.value = self.beta * self.value + (1.0 - self.beta) * x


@dataclass
class MethodState:
    method: str
    q: Tensor
    rank: int
    d: int
    svd_window: int
    refresh_period: int
    oja_rho: float
    adaptive_lr: float
    adaptive_threshold: float
    adaptive_boost_steps: int
    local_lr: float
    local_boost_steps: int
    local_warmup_steps: int
    local_cooldown: int
    residual_ratio_trigger: float
    residual_min_fraction: float
    proj_drop_ratio: float
    cosine_trigger: float
    delta_ratio_trigger: float
    combined_votes: int
    residual_mix_weight: float
    residual_mix_cooldown: int
    ewma_beta: float
    buffer: list[Tensor] = field(default_factory=list)
    boost_left: int = 0
    cooldown_left: int = 0
    trigger_count: int = 0
    reset_count: int = 0
    local_steps: int = 0
    detector_seconds: float = 0.0
    nonfinite_count: int = 0
    explosion_count: int = 0
    residual_ewma: EwmaSignal = field(init=False)
    proj_frac_ewma: EwmaSignal = field(init=False)
    delta_ewma: EwmaSignal = field(init=False)
    grad_norm_ewma: EwmaSignal = field(init=False)
    prev_projected: Tensor | None = None
    prev_coeff: Tensor | None = None

    def __post_init__(self) -> None:
        self.q = canonical_qr(self.q)
        self.residual_ewma = EwmaSignal(self.ewma_beta)
        self.proj_frac_ewma = EwmaSignal(self.ewma_beta)
        self.delta_ewma = EwmaSignal(self.ewma_beta)
        self.grad_norm_ewma = EwmaSignal(self.ewma_beta)

    def append_gradient(self, g: Tensor) -> None:
        self.buffer.append(g.detach().clone())
        if len(self.buffer) > self.svd_window:
            self.buffer = self.buffer[-self.svd_window :]

    def set_q(self, new_q: Tensor) -> None:
        self.q = canonical_qr(new_q)

    def q_eval(self) -> Tensor:
        return canonical_qr(self.q)

    def maybe_pre_refresh(self, step: int) -> None:
        if self.method == "galore_svd" and len(self.buffer) >= self.rank and step % self.refresh_period == 0:
            q_ref, _ = topk_eigh_from_buffer(self.buffer, self.rank)
            self.set_q(q_ref)
            self.trigger_count += 1

    def projected_update(self, g: Tensor) -> Tensor:
        return self.q @ (self.q.T @ g)

    def local_signals(self, g: Tensor) -> dict[str, float | Tensor]:
        coeff = self.q.T @ g
        projected = self.q @ coeff
        residual = g - projected
        g_norm = g.norm().clamp_min(1e-12)
        proj_norm = projected.norm()
        coeff_norm = coeff.norm()
        residual_fraction = (residual.norm() / g_norm).item()
        proj_fraction = (proj_norm / g_norm).item()
        delta_proxy = (self.oja_rho * g_norm * coeff_norm / self.q.norm().clamp_min(1e-12)).item()
        prev_residual = self.residual_ewma.previous(residual_fraction)
        prev_proj = self.proj_frac_ewma.previous(proj_fraction)
        prev_delta = self.delta_ewma.previous(delta_proxy)
        prev_grad = self.grad_norm_ewma.previous(g_norm.item())
        residual_ratio = residual_fraction / max(prev_residual, 1e-12)
        proj_drop_ratio = proj_fraction / max(prev_proj, 1e-12)
        delta_ratio = delta_proxy / max(prev_delta, 1e-12)
        grad_ratio = g_norm.item() / max(prev_grad, 1e-12)
        projected_cosine = 1.0 if self.prev_projected is None else cosine(projected, self.prev_projected)
        coeff_cosine = 1.0 if self.prev_coeff is None else cosine(coeff, self.prev_coeff)
        return {
            "coeff": coeff,
            "projected": projected,
            "residual": residual,
            "residual_fraction": residual_fraction,
            "proj_fraction": proj_fraction,
            "delta_proxy": delta_proxy,
            "grad_norm": g_norm.item(),
            "residual_ratio": residual_ratio,
            "proj_drop_ratio": proj_drop_ratio,
            "delta_ratio": delta_ratio,
            "grad_ratio": grad_ratio,
            "projected_cosine": projected_cosine,
            "coeff_cosine": coeff_cosine,
        }

    def should_trigger_local(self, signals: dict[str, float | Tensor]) -> bool:
        if self.local_steps < self.local_warmup_steps or self.cooldown_left > 0:
            return False

        residual_spike = (
            signals["residual_fraction"] >= self.residual_min_fraction
            and signals["residual_ratio"] >= self.residual_ratio_trigger
        )
        cosine_drop = (
            min(signals["projected_cosine"], signals["coeff_cosine"]) <= self.cosine_trigger
            and signals["proj_drop_ratio"] <= self.proj_drop_ratio
            and signals["residual_fraction"] >= 0.45
        )
        delta_spike = (
            signals["delta_ratio"] >= self.delta_ratio_trigger
            and signals["residual_fraction"] >= 0.35
        )

        if self.method == "local_residual_reheat":
            return bool(residual_spike)
        if self.method == "local_cosine_reheat":
            return bool(cosine_drop)
        if self.method == "local_oja_delta_reheat":
            return bool(delta_spike)
        if self.method == "local_combined_reheat":
            votes = int(residual_spike) + int(cosine_drop) + int(delta_spike)
            return votes >= self.combined_votes
        if self.method == "local_residual_mix_reset":
            strong_residual_spike = (
                signals["residual_fraction"] >= max(self.residual_min_fraction, 0.75)
                and signals["residual_ratio"] >= max(self.residual_ratio_trigger, 1.80)
            )
            return bool(strong_residual_spike)
        return False

    def finish_signal_step(self, signals: dict[str, float | Tensor]) -> None:
        self.residual_ewma.update(float(signals["residual_fraction"]))
        self.proj_frac_ewma.update(float(signals["proj_fraction"]))
        self.delta_ewma.update(float(signals["delta_proxy"]))
        self.grad_norm_ewma.update(float(signals["grad_norm"]))
        self.prev_projected = signals["projected"].detach().clone()
        self.prev_coeff = signals["coeff"].detach().clone()
        self.local_steps += 1
        if self.cooldown_left > 0:
            self.cooldown_left -= 1

    def residual_mix(self, signals: dict[str, float | Tensor]) -> None:
        residual = signals["residual"]
        residual_norm = residual.norm()
        if residual_norm.item() < 1e-12:
            return
        direction = residual / residual_norm
        coeff = signals["coeff"]
        replace_idx = int(torch.argmin(coeff.abs()).item())
        mixed = self.q.clone()
        mixed[:, replace_idx] = (
            (1.0 - self.residual_mix_weight) * mixed[:, replace_idx]
            + self.residual_mix_weight * direction
        )
        self.set_q(mixed)
        self.reset_count += 1

    def update_after_step(self, g: Tensor, step: int) -> None:
        if self.method == "galore_svd":
            return

        if self.method == "oja_adaptive_svd_spike":
            if len(self.buffer) >= self.rank:
                q_ref, _ = topk_eigh_from_buffer(self.buffer, self.rank)
                signal = projector_distance(self.q_eval(), q_ref)
                if signal >= self.adaptive_threshold and self.boost_left == 0:
                    self.boost_left = self.adaptive_boost_steps
                    self.trigger_count += 1
            lr = self.adaptive_lr if self.boost_left > 0 else self.oja_rho
            self.set_q(self.q + lr * torch.outer(g, self.q.T @ g))
            self.boost_left = max(0, self.boost_left - 1)
            return

        if self.method == "oja_qr":
            self.set_q(self.q + self.oja_rho * torch.outer(g, self.q.T @ g))
            return

        if self.method in LOCAL_METHODS:
            detector_start = time.perf_counter()
            signals = self.local_signals(g)
            triggered = self.should_trigger_local(signals)
            if triggered:
                self.trigger_count += 1
                if self.method == "local_residual_mix_reset":
                    self.residual_mix(signals)
                    self.cooldown_left = self.residual_mix_cooldown
                else:
                    self.boost_left = self.local_boost_steps
                    self.cooldown_left = self.local_cooldown
            self.finish_signal_step(signals)
            self.detector_seconds += time.perf_counter() - detector_start

            lr = self.local_lr if self.boost_left > 0 else self.oja_rho
            self.set_q(self.q + lr * torch.outer(g, self.q.T @ g))
            self.boost_left = max(0, self.boost_left - 1)
            return

        raise ValueError(f"unknown method: {self.method}")


def method_state(method: str, q0: Tensor, args: argparse.Namespace) -> MethodState:
    return MethodState(
        method=method,
        q=q0.clone(),
        rank=args.rank,
        d=args.d,
        svd_window=args.svd_window,
        refresh_period=args.refresh_period,
        oja_rho=args.oja_rho,
        adaptive_lr=args.adaptive_lr,
        adaptive_threshold=args.adaptive_threshold,
        adaptive_boost_steps=args.adaptive_boost_steps,
        local_lr=args.local_lr,
        local_boost_steps=args.local_boost_steps,
        local_warmup_steps=args.local_warmup_steps,
        local_cooldown=args.local_cooldown,
        residual_ratio_trigger=args.residual_ratio_trigger,
        residual_min_fraction=args.residual_min_fraction,
        proj_drop_ratio=args.proj_drop_ratio,
        cosine_trigger=args.cosine_trigger,
        delta_ratio_trigger=args.delta_ratio_trigger,
        combined_votes=args.combined_votes,
        residual_mix_weight=args.residual_mix_weight,
        residual_mix_cooldown=args.residual_mix_cooldown,
        ewma_beta=args.ewma_beta,
    )


def run_one(stream: str, seed: int, args: argparse.Namespace) -> dict:
    gen = torch.Generator().manual_seed(1_729 + 101 * seed + 7 * ALL_STREAMS.index(stream))
    q0 = init_q(args.d, args.rank, seed)
    states = {method: method_state(method, q0, args) for method in args.methods}
    histories = {
        method: {
            "captured_energy": [],
            "target_distance": [],
            "projector_distance_to_rolling_svd": [],
            "projector_drift": [],
            "residual_fraction": [],
            "update_norm": [],
            "orthogonality_error": [],
            "nonfinite_count": [],
            "explosion_count": [],
        }
        for method in args.methods
    }
    pair_histories: dict[str, dict[str, list[float]]] = {}
    method_seconds = {method: 0.0 for method in args.methods}
    global_buffer: list[Tensor] = []
    prev_q_eval = {method: states[method].q_eval() for method in args.methods}
    event_step: int | None = None

    for step in range(args.steps):
        payload = stream_step(stream, step, args.steps, args.d, args.rank, gen)
        g = payload["g"]
        cov = payload["cov"]
        target = payload["target"]
        top_energy = float(payload["top_energy"])
        event_step = payload["event_step"] if payload["event_step"] is not None else event_step
        global_buffer.append(g.detach().clone())
        global_buffer = global_buffer[-args.svd_window :]
        rolling_q, _ = topk_eigh_from_buffer(global_buffer, args.rank)

        for method, state in states.items():
            state.append_gradient(g)
            start = time.perf_counter()
            state.maybe_pre_refresh(step)
            method_seconds[method] += time.perf_counter() - start

        updates: dict[str, Tensor] = {}
        for method, state in states.items():
            start = time.perf_counter()
            update = state.projected_update(g)
            method_seconds[method] += time.perf_counter() - start
            updates[method] = update

            q_eval = state.q_eval()
            captured = torch.trace(q_eval.T @ cov @ q_eval).item() / top_energy
            residual = g - update
            orth_error = (state.q.T @ state.q - torch.eye(args.rank, dtype=state.q.dtype)).norm().item()
            if not torch.isfinite(state.q).all() or not torch.isfinite(update).all():
                state.nonfinite_count += 1
            if update.norm().item() > args.explosion_norm_ratio * g.norm().clamp_min(1e-12).item():
                state.explosion_count += 1
            histories[method]["captured_energy"].append(float(captured))
            histories[method]["target_distance"].append(target_distance(q_eval, target))
            histories[method]["projector_distance_to_rolling_svd"].append(projector_distance(q_eval, rolling_q))
            histories[method]["projector_drift"].append(projector_distance(prev_q_eval[method], q_eval))
            histories[method]["residual_fraction"].append((residual.norm() / g.norm().clamp_min(1e-12)).item())
            histories[method]["update_norm"].append(float(update.norm().item()))
            histories[method]["orthogonality_error"].append(float(orth_error))
            histories[method]["nonfinite_count"].append(float(state.nonfinite_count))
            histories[method]["explosion_count"].append(float(state.explosion_count))
            prev_q_eval[method] = q_eval

        for a, b in itertools.combinations(args.methods, 2):
            key = f"{a}__vs__{b}"
            if key not in pair_histories:
                pair_histories[key] = {"update_cosine": [], "relative_update_error": []}
            pair_histories[key]["update_cosine"].append(cosine(updates[a], updates[b]))
            pair_histories[key]["relative_update_error"].append(rel_error(updates[a], updates[b]))

        for method, state in states.items():
            start = time.perf_counter()
            state.update_after_step(g, step)
            method_seconds[method] += time.perf_counter() - start

    method_summary = {}
    for method, values in histories.items():
        method_summary[method] = {
            metric: summarize_tail(metric_values, args.burn_in)
            for metric, metric_values in values.items()
        }
        method_summary[method]["adaptation_lag_steps_captured_energy_ge_0.90"] = adaptation_lag(
            values["captured_energy"], event_step
        )
        method_summary[method]["runtime_seconds"] = method_seconds[method]
        method_summary[method]["detector_seconds"] = states[method].detector_seconds
        method_summary[method]["trigger_count"] = states[method].trigger_count
        method_summary[method]["reset_count"] = states[method].reset_count
        method_summary[method]["final_nonfinite_count"] = states[method].nonfinite_count
        method_summary[method]["final_explosion_count"] = states[method].explosion_count

    pair_summary = {
        pair: {metric: summarize_tail(values, args.burn_in) for metric, values in metrics.items()}
        for pair, metrics in pair_histories.items()
    }
    return {
        "stream": stream,
        "seed": seed,
        "event_step": event_step,
        "method_summary": method_summary,
        "pair_summary": pair_summary,
    }


def aggregate_runs(runs: list[dict], args: argparse.Namespace) -> dict:
    by_stream: dict[str, list[dict]] = {}
    for run in runs:
        by_stream.setdefault(run["stream"], []).append(run)
    aggregate: dict[str, dict] = {}
    for stream, stream_runs in by_stream.items():
        method_summary: dict[str, dict] = {}
        for method in args.methods:
            method_summary[method] = {}
            metric_names = stream_runs[0]["method_summary"][method].keys()
            for metric in metric_names:
                if metric == "adaptation_lag_steps_captured_energy_ge_0.90":
                    lags = [r["method_summary"][method][metric] for r in stream_runs]
                    finite = [float(x) for x in lags if x is not None]
                    method_summary[method][metric] = mean(finite) if finite else None
                elif metric in {
                    "runtime_seconds",
                    "detector_seconds",
                    "trigger_count",
                    "reset_count",
                    "final_nonfinite_count",
                    "final_explosion_count",
                }:
                    method_summary[method][metric] = mean([r["method_summary"][method][metric] for r in stream_runs])
                else:
                    method_summary[method][metric] = {
                        stat: mean([r["method_summary"][method][metric][stat] for r in stream_runs])
                        for stat in ["mean", "final", "max", "p10", "p90"]
                    }

        pair_summary: dict[str, dict] = {}
        for pair in stream_runs[0]["pair_summary"].keys():
            pair_summary[pair] = {}
            for metric in stream_runs[0]["pair_summary"][pair].keys():
                pair_summary[pair][metric] = {
                    stat: mean([r["pair_summary"][pair][metric][stat] for r in stream_runs])
                    for stat in ["mean", "final", "max", "p10", "p90"]
                }
        aggregate[stream] = {
            "seeds": [r["seed"] for r in stream_runs],
            "event_step": stream_runs[0]["event_step"],
            "method_summary": method_summary,
            "pair_summary": pair_summary,
        }
    return aggregate


def pair_lookup(pair_summary: dict, a: str, b: str) -> dict | None:
    return pair_summary.get(f"{a}__vs__{b}") or pair_summary.get(f"{b}__vs__{a}")


def decision_table(aggregate: dict, methods: list[str], stationary_tolerance: float = 0.02) -> dict[str, dict]:
    abrupt = aggregate["abrupt_switch"]["method_summary"]
    stationary = aggregate["stationary"]["method_summary"]
    equal = aggregate["equal_eigs"]["method_summary"]
    tail = aggregate["tail_energy"]["method_summary"]
    oja_lag = abrupt["oja_qr"]["adaptation_lag_steps_captured_energy_ge_0.90"]
    oja_stationary = stationary["oja_qr"]["captured_energy"]["mean"]
    galore_runtime_total = sum(aggregate[s]["method_summary"]["galore_svd"]["runtime_seconds"] for s in aggregate)
    svd_spike_churn = mean(
        [
            equal["oja_adaptive_svd_spike"]["trigger_count"],
            tail["oja_adaptive_svd_spike"]["trigger_count"],
        ]
    )
    churn_limit = min(12.0, 0.60 * svd_spike_churn)

    decisions: dict[str, dict] = {}
    for method in methods:
        if method not in LOCAL_METHODS:
            continue
        lag = abrupt[method]["adaptation_lag_steps_captured_energy_ge_0.90"]
        runtime_total = sum(aggregate[s]["method_summary"][method]["runtime_seconds"] for s in aggregate)
        detector_runtime_total = sum(aggregate[s]["method_summary"][method]["detector_seconds"] for s in aggregate)
        false_churn = mean([equal[method]["trigger_count"], tail[method]["trigger_count"]])
        cuts_lag = lag is not None and oja_lag is not None and lag <= 0.5 * oja_lag
        stationary_ok = stationary[method]["captured_energy"]["mean"] >= oja_stationary - stationary_tolerance
        stable = (
            equal[method]["final_nonfinite_count"] == 0
            and equal[method]["final_explosion_count"] == 0
            and tail[method]["final_nonfinite_count"] == 0
            and tail[method]["final_explosion_count"] == 0
            and equal[method]["orthogonality_error"]["max"] <= 1e-2
            and tail[method]["orthogonality_error"]["max"] <= 1e-2
        )
        churn_ok = false_churn <= churn_limit
        cost_ok = runtime_total <= galore_runtime_total
        decisions[method] = {
            "abrupt_lag": lag,
            "plain_oja_abrupt_lag": oja_lag,
            "cuts_lag_2x_vs_oja": cuts_lag,
            "stationary_captured_energy_mean": stationary[method]["captured_energy"]["mean"],
            "stationary_drop_vs_oja": oja_stationary - stationary[method]["captured_energy"]["mean"],
            "stationary_ok_abs_drop_le_0.02": stationary_ok,
            "stable_equal_tail": stable,
            "equal_tail_trigger_mean": false_churn,
            "svd_spike_equal_tail_trigger_mean": svd_spike_churn,
            "churn_limit": churn_limit,
            "churn_materially_lower_than_svd_spike": churn_ok,
            "runtime_seconds_total": runtime_total,
            "detector_seconds_total": detector_runtime_total,
            "galore_svd_runtime_seconds_total": galore_runtime_total,
            "runtime_le_galore_svd": cost_ok,
            "passes_decision_rule": bool(cuts_lag and stationary_ok and stable and churn_ok and cost_ok),
        }
    return decisions


def write_markdown(payload: dict, path: Path) -> None:
    cfg = payload["config"]
    decisions = payload["decision_rule_results"]
    lines = [
        "# Oja-Local Change Detector Probe",
        "",
        "CPU-only vector-gradient toy probe for Oja-local reset/reheat triggers. Local detector triggers do not inspect rolling SVD, eigengaps, or eigenvalues.",
        "",
        "## Configuration",
        "",
        f"- `d={cfg['d']}`, `rank={cfg['rank']}`, `steps={cfg['steps']}`, `burn_in={cfg['burn_in']}`",
        f"- seeds: `{cfg['seeds']}`",
        f"- streams: `{cfg['streams']}`",
        f"- methods: `{cfg['methods']}`",
        f"- rolling SVD window `{cfg['svd_window']}`, periodic SVD refresh period `{cfg['refresh_period']}`",
        f"- local EWMA beta `{cfg['ewma_beta']}`, warmup `{cfg['local_warmup_steps']}`, cooldown `{cfg['local_cooldown']}`",
        f"- residual trigger: fraction >= `{cfg['residual_min_fraction']}` and ratio >= `{cfg['residual_ratio_trigger']}`",
        f"- cosine trigger: min projected/coef cosine <= `{cfg['cosine_trigger']}` and projected-fraction ratio <= `{cfg['proj_drop_ratio']}`",
        f"- delta trigger: Oja-step proxy ratio >= `{cfg['delta_ratio_trigger']}`",
        f"- local reheat LR `{cfg['local_lr']}` for `{cfg['local_boost_steps']}` steps",
        f"- residual-mix reset weight `{cfg['residual_mix_weight']}`, cooldown `{cfg['residual_mix_cooldown']}`",
        "",
        "## Method Metrics",
        "",
        "| Stream | Method | Captured energy mean | Lag >=0.90 | Dist to rolling SVD | Residual fraction | Drift mean | Orth err max | Runtime s | Detector s | Triggers | Resets |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for stream, result in payload["aggregate"].items():
        for method, metrics in result["method_summary"].items():
            lag = metrics["adaptation_lag_steps_captured_energy_ge_0.90"]
            lag_s = "" if lag is None else f"{lag:.1f}"
            lines.append(
                "| {stream} | {method} | {cap:.4f} | {lag} | {dist:.4f} | {res:.4f} | {drift:.4f} | {orth:.2e} | {sec:.4f} | {det:.4f} | {trig:.1f} | {resets:.1f} |".format(
                    stream=stream,
                    method=method,
                    cap=metrics["captured_energy"]["mean"],
                    lag=lag_s,
                    dist=metrics["projector_distance_to_rolling_svd"]["mean"],
                    res=metrics["residual_fraction"]["mean"],
                    drift=metrics["projector_drift"]["mean"],
                    orth=metrics["orthogonality_error"]["max"],
                    sec=metrics["runtime_seconds"],
                    det=metrics["detector_seconds"],
                    trig=metrics["trigger_count"],
                    resets=metrics["reset_count"],
                )
            )

    lines += [
        "",
        "## Pairwise Update Metrics",
        "",
        "| Stream | Method | Cos vs Oja | Rel err vs Oja | Cos vs periodic SVD | Rel err vs periodic SVD | Cos vs SVD-trigger | Rel err vs SVD-trigger |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for stream, result in payload["aggregate"].items():
        pairs = result["pair_summary"]
        for method in cfg["methods"]:
            if method in {"oja_qr", "galore_svd", "oja_adaptive_svd_spike"}:
                continue
            vs_oja = pair_lookup(pairs, method, "oja_qr")
            vs_galore = pair_lookup(pairs, method, "galore_svd")
            vs_svd_spike = pair_lookup(pairs, method, "oja_adaptive_svd_spike")
            lines.append(
                "| {stream} | {method} | {co:.4f} | {eo:.4f} | {cg:.4f} | {eg:.4f} | {cs:.4f} | {es:.4f} |".format(
                    stream=stream,
                    method=method,
                    co=vs_oja["update_cosine"]["mean"],
                    eo=vs_oja["relative_update_error"]["mean"],
                    cg=vs_galore["update_cosine"]["mean"],
                    eg=vs_galore["relative_update_error"]["mean"],
                    cs=vs_svd_spike["update_cosine"]["mean"],
                    es=vs_svd_spike["relative_update_error"]["mean"],
                )
            )

    lines += [
        "",
        "## Decision Rule",
        "",
        "Pass requires abrupt-switch lag at least 2x lower than plain Oja/QR, stationary captured-energy drop <= 0.02, stable orthogonality/nonfinite/explosion checks on equal-eigs and tail-energy streams, equal/tail trigger churn materially below the previous SVD-triggered reset comparator, and total method-local toy runtime not above periodic SVD.",
        "",
        "| Method | Lag | 2x lag cut | Stationary drop | Stable | Equal/tail triggers | Churn ok | Runtime <= SVD | Pass |",
        "| --- | ---: | --- | ---: | --- | ---: | --- | --- | --- |",
    ]
    for method, row in decisions.items():
        lag = row["abrupt_lag"]
        lag_s = "" if lag is None else f"{lag:.1f}"
        lines.append(
            "| {method} | {lag} | {cut} | {drop:.4f} | {stable} | {churn:.1f} | {churn_ok} | {cost} | {passed} |".format(
                method=method,
                lag=lag_s,
                cut="yes" if row["cuts_lag_2x_vs_oja"] else "no",
                drop=row["stationary_drop_vs_oja"],
                stable="yes" if row["stable_equal_tail"] else "no",
                churn=row["equal_tail_trigger_mean"],
                churn_ok="yes" if row["churn_materially_lower_than_svd_spike"] else "no",
                cost="yes" if row["runtime_le_galore_svd"] else "no",
                passed="yes" if row["passes_decision_rule"] else "no",
            )
        )

    lines += [
        "",
        "## Cost Notes",
        "",
    ]
    for method in cfg["methods"]:
        lines.append(f"- `{method}`: {METHOD_COST_NOTES[method]}.")
    lines += [
        "- Rolling SVD is used as a diagnostic metric for all methods, but that diagnostic cost is not charged to local detectors.",
        "- Runtime is Python CPU wall time for each method's update path. Detector-only time is reported separately for local methods.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--d", type=int, default=16)
    parser.add_argument("--rank", type=int, default=2)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--burn-in", type=int, default=100)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--streams", nargs="+", default=ALL_STREAMS, choices=ALL_STREAMS)
    parser.add_argument("--methods", nargs="+", default=ALL_METHODS, choices=ALL_METHODS)
    parser.add_argument("--svd-window", type=int, default=8)
    parser.add_argument("--refresh-period", type=int, default=20)
    parser.add_argument("--oja-rho", type=float, default=0.025)
    parser.add_argument("--adaptive-lr", type=float, default=0.12)
    parser.add_argument("--adaptive-threshold", type=float, default=0.55)
    parser.add_argument("--adaptive-boost-steps", type=int, default=25)
    parser.add_argument("--local-lr", type=float, default=0.12)
    parser.add_argument("--local-boost-steps", type=int, default=25)
    parser.add_argument("--local-warmup-steps", type=int, default=100)
    parser.add_argument("--local-cooldown", type=int, default=25)
    parser.add_argument("--ewma-beta", type=float, default=0.96)
    parser.add_argument("--residual-ratio-trigger", type=float, default=1.45)
    parser.add_argument("--residual-min-fraction", type=float, default=0.68)
    parser.add_argument("--proj-drop-ratio", type=float, default=0.60)
    parser.add_argument("--cosine-trigger", type=float, default=0.10)
    parser.add_argument("--delta-ratio-trigger", type=float, default=2.00)
    parser.add_argument("--combined-votes", type=int, default=2)
    parser.add_argument("--residual-mix-weight", type=float, default=0.85)
    parser.add_argument("--residual-mix-cooldown", type=int, default=4)
    parser.add_argument("--explosion-norm-ratio", type=float, default=100.0)
    parser.add_argument("--output-dir", type=Path, default=Path("/workspace/research/cycle-oja-degeneracy"))
    args = parser.parse_args()
    if args.d < 4:
        raise ValueError("--d must be >= 4")
    if not 1 <= args.rank <= min(4, args.d):
        raise ValueError("--rank must be in [1, min(4, d)]")
    if args.steps > 3000:
        raise ValueError("--steps must be <= 3000 for this CPU toy probe")
    if not 0 <= args.burn_in < args.steps:
        raise ValueError("--burn-in must be in [0, steps)")
    if args.svd_window < args.rank + 1:
        raise ValueError("--svd-window must be >= rank + 1")
    if args.refresh_period < 1:
        raise ValueError("--refresh-period must be positive")
    if not 0.0 < args.ewma_beta < 1.0:
        raise ValueError("--ewma-beta must be in (0, 1)")
    if args.combined_votes < 1 or args.combined_votes > 3:
        raise ValueError("--combined-votes must be in [1, 3]")
    return args


def main() -> None:
    args = parse_args()
    torch.set_num_threads(1)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    runs = [run_one(stream, seed, args) for stream in args.streams for seed in args.seeds]
    aggregate = aggregate_runs(runs, args)
    payload = {
        "probe": "oja_local_change_detector",
        "device": "cpu",
        "dtype": "float64",
        "config": {
            "d": args.d,
            "rank": args.rank,
            "steps": args.steps,
            "burn_in": args.burn_in,
            "seeds": args.seeds,
            "streams": args.streams,
            "methods": args.methods,
            "svd_window": args.svd_window,
            "refresh_period": args.refresh_period,
            "oja_rho": args.oja_rho,
            "adaptive_lr": args.adaptive_lr,
            "adaptive_threshold": args.adaptive_threshold,
            "adaptive_boost_steps": args.adaptive_boost_steps,
            "local_lr": args.local_lr,
            "local_boost_steps": args.local_boost_steps,
            "local_warmup_steps": args.local_warmup_steps,
            "local_cooldown": args.local_cooldown,
            "ewma_beta": args.ewma_beta,
            "residual_ratio_trigger": args.residual_ratio_trigger,
            "residual_min_fraction": args.residual_min_fraction,
            "proj_drop_ratio": args.proj_drop_ratio,
            "cosine_trigger": args.cosine_trigger,
            "delta_ratio_trigger": args.delta_ratio_trigger,
            "combined_votes": args.combined_votes,
            "residual_mix_weight": args.residual_mix_weight,
            "residual_mix_cooldown": args.residual_mix_cooldown,
        },
        "metric_definitions": {
            "captured_energy": "trace(Q_eval^T C_t Q_eval) divided by the rank-k optimum under the known synthetic covariance",
            "projector_distance_to_rolling_svd": "Frobenius projector distance to the top-k rolling-SVD reference from the recent gradient buffer; metric only for local detectors",
            "projector_drift": "one-step projector distance for each method's evaluated subspace",
            "residual_fraction": "||g - update|| / ||g|| for the method's actual low-rank update",
            "adaptation_lag": "steps after the stream event until captured_energy >= 0.90; None means threshold was not reached",
            "trigger_count": "local detector trigger count, SVD-spike trigger count, or periodic SVD refresh count depending on method",
        },
        "method_cost_notes": METHOD_COST_NOTES,
        "local_trigger_rule_note": "Methods prefixed local_ use only current Q, current g, previous projected/coefficient signals, and EWMA local scalars to trigger.",
        "runs": runs,
        "aggregate": aggregate,
        "decision_rule_results": decision_table(aggregate, args.methods),
    }
    json_path = args.output_dir / "probe_oja_local_change_detector_results.json"
    md_path = args.output_dir / "probe_oja_local_change_detector_summary.md"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    write_markdown(payload, md_path)
    print(
        json.dumps(
            {
                "json": str(json_path),
                "markdown": str(md_path),
                "decision_rule_results": payload["decision_rule_results"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
