#!/usr/bin/env python3
"""Toy projector state-machine probe for GaLore/OSD/Ori/Oja variants.

This is a CPU-only synthetic probe. It compares state dynamics for vector
gradients, not a production implementation of any named optimizer.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import torch


Tensor = torch.Tensor


ALL_STREAMS = ["stationary", "rotating", "abrupt_switch", "equal_eigs", "tail_energy"]
ALL_METHODS = ["galore_svd", "osd_sgd", "ori_oja_pp", "oja_qr", "gha", "oja_qr_tail"]


def normalize(x: Tensor, eps: float = 1e-12) -> Tensor:
    return x / x.norm().clamp_min(eps)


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


def target_distance(q: Tensor, target: Tensor) -> float:
    k = q.shape[1]
    if target.shape[1] == k:
        return projector_distance(q, target)
    leakage = q - target @ (target.T @ q)
    return (leakage.norm() / math.sqrt(k)).item()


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


def topk_eigh_from_buffer(buffer: list[Tensor], rank: int) -> Tensor:
    g = torch.stack(buffer, dim=0)
    cov = g.T @ g / max(1, g.shape[0])
    evals, evecs = torch.linalg.eigh(cov)
    return canonical_qr(evecs[:, -rank:])


def gha_update(q: Tensor, g: Tensor, rho: float) -> Tensor:
    y = q.T @ g
    lower = torch.tril(torch.outer(y, y))
    return canonical_qr(q + rho * (torch.outer(g, y) - q @ lower))


@dataclass
class MethodState:
    method: str
    q: Tensor
    rank: int
    svd_window: int
    refresh_period: int
    tail_scale: float
    beta: float = 0.9
    oja_rho: float = 0.025
    osd_lr: float = 0.08
    ori_rho: float = 0.04
    ori_passes: int = 2
    gha_rho: float = 0.025
    m_low: Tensor = field(init=False)
    buffer: list[Tensor] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.q = canonical_qr(self.q)
        self.m_low = torch.zeros(self.rank, dtype=self.q.dtype)

    def set_q(self, new_q: Tensor) -> None:
        new_q = canonical_qr(new_q)
        ambient_m = self.q @ self.m_low
        self.q = new_q
        self.m_low = self.q.T @ ambient_m

    def append_gradient(self, g: Tensor) -> None:
        self.buffer.append(g.detach().clone())
        if len(self.buffer) > self.svd_window:
            self.buffer = self.buffer[-self.svd_window :]

    def maybe_pre_refresh(self, step: int) -> None:
        if self.method == "galore_svd" and self.buffer and step % self.refresh_period == 0:
            self.set_q(topk_eigh_from_buffer(self.buffer, self.rank))

    def update_after_step(self, g: Tensor, step: int) -> None:
        if self.method in {"oja_qr", "oja_qr_tail"}:
            y = self.q.T @ g
            self.set_q(self.q + self.oja_rho * torch.outer(g, y))
        elif self.method == "gha":
            self.set_q(gha_update(self.q, g, self.gha_rho))
        elif self.method == "osd_sgd":
            gn = normalize(g)
            y = self.q.T @ gn
            self.set_q(self.q + self.osd_lr * torch.outer(gn, y))
        elif self.method == "ori_oja_pp" and self.buffer and (step + 1) % self.refresh_period == 0:
            q = self.q
            for _ in range(self.ori_passes):
                for gb in self.buffer:
                    gn = normalize(gb)
                    y = q.T @ gn
                    q = canonical_qr(q + self.ori_rho * torch.outer(gn, y))
            self.set_q(q)

    def compute_updates(self, g: Tensor) -> dict[str, Tensor | float]:
        r = self.q.T @ g
        projected = self.q @ r
        residual = g - projected
        self.m_low = self.beta * self.m_low + (1.0 - self.beta) * r
        momentum_update = self.q @ self.m_low
        if self.method == "oja_qr_tail":
            identity_update = projected + self.tail_scale * residual
        else:
            identity_update = projected
        tail_one_update = projected + residual
        return {
            "identity_update": identity_update,
            "projected_update": projected,
            "momentum_update": momentum_update,
            "tail_scale_one_error": rel_error(tail_one_update, g),
            "residual_fraction": (residual.norm() / g.norm().clamp_min(1e-12)).item(),
        }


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
        g = sample_from_basis(d, basis, strengths, isotropic, gen)
        cov = covariance_from_basis(d, basis, strengths, isotropic)
        top_energy = float((strengths + isotropic).sum().item())
        target = basis
    elif name == "rotating":
        theta = 0.5 * math.pi * step / max(1, steps - 1)
        basis = torch.zeros(d, rank, dtype=torch.float64)
        basis[:, 0] = math.cos(theta) * eye[:, 0] + math.sin(theta) * eye[:, 2]
        basis[:, 1] = math.cos(theta) * eye[:, 1] + math.sin(theta) * eye[:, 3]
        strengths = torch.tensor([5.0, 3.0], dtype=torch.float64)[:rank]
        g = sample_from_basis(d, basis, strengths, isotropic, gen)
        cov = covariance_from_basis(d, basis, strengths, isotropic)
        top_energy = float((strengths + isotropic).sum().item())
        target = basis
        event_step = 0
    elif name == "abrupt_switch":
        event_step = steps // 2
        cols = [0, 1] if step < event_step else [2, 3]
        basis = eye[:, cols[:rank]]
        strengths = torch.tensor([5.0, 3.0], dtype=torch.float64)[:rank]
        g = sample_from_basis(d, basis, strengths, isotropic, gen)
        cov = covariance_from_basis(d, basis, strengths, isotropic)
        top_energy = float((strengths + isotropic).sum().item())
        target = basis
    elif name == "equal_eigs":
        degenerate_dim = min(max(2 * rank, rank), d)
        basis = eye[:, :degenerate_dim]
        strengths = torch.full((degenerate_dim,), 3.0, dtype=torch.float64)
        g = sample_from_basis(d, basis, strengths, isotropic, gen)
        cov = covariance_from_basis(d, basis, strengths, isotropic)
        top_energy = float(rank * (3.0 + isotropic))
        target = basis
    elif name == "tail_energy":
        basis = eye[:, : min(rank + 2, d)]
        base_strengths = [4.0, 3.0, 2.6, 1.8]
        strengths = torch.tensor(base_strengths[: basis.shape[1]], dtype=torch.float64)
        g = sample_from_basis(d, basis, strengths, isotropic, gen)
        cov = covariance_from_basis(d, basis, strengths, isotropic)
        top_energy = float((strengths[:rank] + isotropic).sum().item())
        target = basis[:, :rank]
    else:
        raise ValueError(f"unknown stream: {name}")

    return {
        "g": g,
        "cov": cov,
        "target": target,
        "top_energy": top_energy,
        "event_step": event_step,
    }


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


def run_one(stream: str, seed: int, args: argparse.Namespace) -> dict:
    gen = torch.Generator().manual_seed(1_729 + 101 * seed + 7 * ALL_STREAMS.index(stream))
    q0 = init_q(args.d, args.rank, seed)
    states = {
        method: MethodState(
            method=method,
            q=q0.clone(),
            rank=args.rank,
            svd_window=args.svd_window,
            refresh_period=args.refresh_period,
            tail_scale=args.tail_scale,
        )
        for method in args.methods
    }

    histories: dict[str, dict[str, list[float]]] = {
        method: {
            "captured_energy": [],
            "target_distance": [],
            "residual_fraction": [],
            "update_norm": [],
            "momentum_cosine_vs_identity": [],
            "tail_scale_one_error": [],
        }
        for method in args.methods
    }
    pair_histories: dict[str, dict[str, list[float]]] = {}
    sample_every = max(1, args.steps // 60)
    sampled: dict[str, dict[str, list[float]]] = {method: {"step": [], "captured_energy": [], "target_distance": []} for method in args.methods}
    event_step: int | None = None

    for step in range(args.steps):
        stream_payload = stream_step(stream, step, args.steps, args.d, args.rank, gen)
        g = stream_payload["g"]
        cov = stream_payload["cov"]
        target = stream_payload["target"]
        top_energy = float(stream_payload["top_energy"])
        event_step = stream_payload["event_step"] if stream_payload["event_step"] is not None else event_step

        for state in states.values():
            state.append_gradient(g)
            state.maybe_pre_refresh(step)

        updates: dict[str, dict[str, Tensor | float]] = {}
        q_before: dict[str, Tensor] = {}
        for method, state in states.items():
            q_before[method] = state.q.clone()
            updates[method] = state.compute_updates(g)
            q = state.q
            captured = torch.trace(q.T @ cov @ q).item() / top_energy
            histories[method]["captured_energy"].append(float(captured))
            histories[method]["target_distance"].append(target_distance(q, target))
            histories[method]["residual_fraction"].append(float(updates[method]["residual_fraction"]))
            histories[method]["update_norm"].append(float(updates[method]["identity_update"].norm().item()))
            histories[method]["momentum_cosine_vs_identity"].append(
                cosine(updates[method]["momentum_update"], updates[method]["identity_update"])
            )
            histories[method]["tail_scale_one_error"].append(float(updates[method]["tail_scale_one_error"]))
            if step % sample_every == 0 or step == args.steps - 1:
                sampled[method]["step"].append(step)
                sampled[method]["captured_energy"].append(float(captured))
                sampled[method]["target_distance"].append(target_distance(q, target))

        for a, b in itertools.combinations(args.methods, 2):
            key = f"{a}__vs__{b}"
            if key not in pair_histories:
                pair_histories[key] = {"update_cosine": [], "relative_update_error": [], "projector_distance": []}
            pair_histories[key]["update_cosine"].append(cosine(updates[a]["identity_update"], updates[b]["identity_update"]))
            pair_histories[key]["relative_update_error"].append(
                rel_error(updates[a]["identity_update"], updates[b]["identity_update"])
            )
            pair_histories[key]["projector_distance"].append(projector_distance(q_before[a], q_before[b]))

        for state in states.values():
            state.update_after_step(g, step)

    method_summary = {
        method: {
            metric: summarize_tail(values, args.burn_in)
            for metric, values in method_histories.items()
        }
        | {"adaptation_lag_steps_captured_energy_ge_0.90": adaptation_lag(method_histories["captured_energy"], event_step)}
        for method, method_histories in histories.items()
    }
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
        "sampled_trajectories": sampled,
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

        trajectories: dict[str, dict] = {}
        for method in args.methods:
            steps = stream_runs[0]["sampled_trajectories"][method]["step"]
            trajectories[method] = {"step": steps, "captured_energy": [], "target_distance": []}
            for idx in range(len(steps)):
                trajectories[method]["captured_energy"].append(
                    mean([r["sampled_trajectories"][method]["captured_energy"][idx] for r in stream_runs])
                )
                trajectories[method]["target_distance"].append(
                    mean([r["sampled_trajectories"][method]["target_distance"][idx] for r in stream_runs])
                )

        aggregate[stream] = {
            "seeds": [r["seed"] for r in stream_runs],
            "event_step": stream_runs[0]["event_step"],
            "method_summary": method_summary,
            "pair_summary": pair_summary,
            "sampled_trajectories_mean": trajectories,
        }
    return aggregate


def selected_pair(pair_summary: dict, a: str, b: str) -> dict | None:
    key = f"{a}__vs__{b}"
    rev = f"{b}__vs__{a}"
    return pair_summary.get(key) or pair_summary.get(rev)


def write_markdown(payload: dict, path: Path) -> None:
    cfg = payload["config"]
    lines = [
        "# Projector State-Machine Probe",
        "",
        "CPU-only vector-gradient toy probe. Primary updates use identity projected SGD; the compressed momentum diagnostic transports the low-rank state through projector changes.",
        "",
        "## Configuration",
        "",
        f"- `d={cfg['d']}`, `rank={cfg['rank']}`, `steps={cfg['steps']}`, `burn_in={cfg['burn_in']}`",
        f"- seeds: `{cfg['seeds']}`",
        f"- streams: `{cfg['streams']}`",
        f"- methods: `{cfg['methods']}`",
        f"- `svd_window={cfg['svd_window']}`, `refresh_period={cfg['refresh_period']}`, `tail_scale={cfg['tail_scale']}`",
        "",
        "## Method Metrics",
        "",
        "| Stream | Method | Captured energy mean | Target distance mean | Residual fraction mean | Momentum cos vs identity | Tail=1 rel err max/final | Adapt lag |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for stream, result in payload["aggregate"].items():
        for method, metrics in result["method_summary"].items():
            lag = metrics["adaptation_lag_steps_captured_energy_ge_0.90"]
            lag_s = "" if lag is None else f"{lag:.1f}"
            lines.append(
                "| {stream} | {method} | {cap:.4f} | {td:.4f} | {res:.4f} | {mom:.4f} | {tail_max:.2e}/{tail_final:.2e} | {lag} |".format(
                    stream=stream,
                    method=method,
                    cap=metrics["captured_energy"]["mean"],
                    td=metrics["target_distance"]["mean"],
                    res=metrics["residual_fraction"]["mean"],
                    mom=metrics["momentum_cosine_vs_identity"]["mean"],
                    tail_max=metrics["tail_scale_one_error"]["max"],
                    tail_final=metrics["tail_scale_one_error"]["final"],
                    lag=lag_s,
                )
            )

    selected_pairs = [
        ("galore_svd", "oja_qr"),
        ("galore_svd", "ori_oja_pp"),
        ("osd_sgd", "oja_qr"),
        ("oja_qr", "gha"),
        ("oja_qr", "oja_qr_tail"),
    ]
    lines += [
        "",
        "## Selected Pairwise Metrics",
        "",
        "| Stream | Pair | Update cosine mean | Relative update error mean | Projector distance mean |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for stream, result in payload["aggregate"].items():
        for a, b in selected_pairs:
            pair = selected_pair(result["pair_summary"], a, b)
            if pair is None:
                continue
            lines.append(
                "| {stream} | {a} vs {b} | {cos:.4f} | {err:.4f} | {pd:.4f} |".format(
                    stream=stream,
                    a=a,
                    b=b,
                    cos=pair["update_cosine"]["mean"],
                    err=pair["relative_update_error"]["mean"],
                    pd=pair["projector_distance"]["mean"],
                )
            )

    lines += [
        "",
        "## Notes",
        "",
        "- `tail_scale=1` is reported as a diagnostic only: with identity projected SGD, `P g + (I-P) g` collapses to full SGD up to floating-point error.",
        "- `equal_eigs` has a degenerate top eigenspace, so low target leakage can coexist with large pairwise projector distance.",
        "- `ori_oja_pp` and `osd_sgd` are abstract projector updates for state-dynamics comparison, not exact implementations of Ori, Oja++, or OSD.",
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
    parser.add_argument("--tail-scale", type=float, default=0.1)
    parser.add_argument("--output-dir", type=Path, default=Path("/workspace/research/cycle-oja-degeneracy"))
    args = parser.parse_args()
    if args.d < 4:
        raise ValueError("--d must be >= 4 for the rotating and switch streams")
    if not 1 <= args.rank <= min(4, args.d):
        raise ValueError("--rank must be in [1, min(4, d)]")
    if args.steps > 3000:
        raise ValueError("--steps must be <= 3000 for this CPU toy probe")
    if not 0 <= args.burn_in < args.steps:
        raise ValueError("--burn-in must be in [0, steps)")
    if args.svd_window < args.rank:
        raise ValueError("--svd-window must be >= rank")
    if args.refresh_period < 1:
        raise ValueError("--refresh-period must be positive")
    return args


def main() -> None:
    args = parse_args()
    torch.set_num_threads(1)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    runs = [run_one(stream, seed, args) for stream in args.streams for seed in args.seeds]
    payload = {
        "probe": "projector_state_machine",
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
            "tail_scale": args.tail_scale,
        },
        "metric_definitions": {
            "captured_energy": "trace(Q^T C_t Q) divided by the rank-k optimum under the known synthetic covariance",
            "target_distance": "projector Frobenius distance to the instantaneous target subspace, or leakage outside a degenerate target subspace",
            "residual_fraction": "||(I-P)g|| / ||g|| for the current gradient",
            "relative_update_error": "||u_a-u_b|| / ||u_b|| for identity projected updates",
            "adaptation_lag": "steps after the stream event until captured_energy >= 0.90; None means threshold was not reached",
        },
        "runs": runs,
        "aggregate": aggregate_runs(runs, args),
    }
    json_path = args.output_dir / "probe_projector_state_machine_results.json"
    md_path = args.output_dir / "probe_projector_state_machine_summary.md"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    write_markdown(payload, md_path)
    print(json.dumps({"json": str(json_path), "markdown": str(md_path), "aggregate": payload["aggregate"]}, indent=2))


if __name__ == "__main__":
    main()
