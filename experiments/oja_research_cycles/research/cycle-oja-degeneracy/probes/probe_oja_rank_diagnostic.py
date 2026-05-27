#!/usr/bin/env python3
"""Streaming Oja rank-diagnostic toy probe.

This CPU-only probe asks whether Oja/GHA online eigenspectrum diagnostics can
identify when low-rank projection is useful, harmful, or stale on synthetic
gradient streams with known covariance structure.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import torch


Tensor = torch.Tensor

DEFAULT_OUTPUT_DIR = Path("/workspace/research/cycle-oja-degeneracy")
DEFAULT_RESULTS = DEFAULT_OUTPUT_DIR / "probe_oja_rank_diagnostic_results.json"
DEFAULT_SUMMARY = DEFAULT_OUTPUT_DIR / "probe_oja_rank_diagnostic_summary.md"
ALL_CASES = ["stable_low_rank", "high_tail_full_ish", "abrupt_switch", "equal_eigs_isotropic"]


def safe_float(x: float | Tensor | None) -> float | None:
    if x is None:
        return None
    if isinstance(x, Tensor):
        if x.numel() != 1:
            raise ValueError("safe_float expects a scalar")
        x = float(x.detach().cpu().item())
    x = float(x)
    if not math.isfinite(x):
        return None
    return x


def mean(xs: Iterable[float]) -> float:
    vals = [float(x) for x in xs if math.isfinite(float(x))]
    return float(sum(vals) / len(vals)) if vals else float("nan")


def percentile(xs: list[float], q: float) -> float:
    vals = sorted(float(x) for x in xs if math.isfinite(float(x)))
    if not vals:
        return float("nan")
    idx = min(len(vals) - 1, max(0, round((len(vals) - 1) * q)))
    return float(vals[idx])


def mean_or_none(xs: Iterable[float | None]) -> float | None:
    vals = [float(x) for x in xs if x is not None and math.isfinite(float(x))]
    return float(sum(vals) / len(vals)) if vals else None


def format_float(x: float | None, digits: int = 4) -> str:
    if x is None or not math.isfinite(float(x)):
        return "n/a"
    return f"{float(x):.{digits}f}"


def canonical_qr(x: Tensor) -> Tensor:
    q, r = torch.linalg.qr(x, mode="reduced")
    signs = torch.sign(torch.diag(r))
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    return q * signs.unsqueeze(0)


def projector_distance(q_a: Tensor, q_b: Tensor) -> float:
    k = min(q_a.shape[1], q_b.shape[1])
    pa = q_a[:, :k] @ q_a[:, :k].T
    pb = q_b[:, :k] @ q_b[:, :k].T
    return safe_float((pa - pb).norm() / math.sqrt(k)) or float("nan")


def captured_fraction(q: Tensor, g: Tensor, rank: int | None = None) -> float:
    if rank is None:
        rank = q.shape[1]
    qk = q[:, :rank]
    denom = g.dot(g).clamp_min(1e-30)
    return safe_float((qk.T @ g).square().sum() / denom) or float("nan")


def rank_for_threshold(eigs_desc: Tensor, threshold: float, cap: int) -> int:
    eigs_desc = torch.sort(eigs_desc.clamp_min(0), descending=True).values
    total = eigs_desc.sum()
    if total <= 1e-30:
        return cap + 1
    csum = torch.cumsum(eigs_desc.clamp_min(0), dim=0) / total
    hits = torch.nonzero(csum >= threshold, as_tuple=False)
    if hits.numel() == 0:
        return cap + 1
    rank = int(hits[0].item()) + 1
    return rank if rank <= cap else cap + 1


def rank_for_threshold_with_residual(eigs: Tensor, residual: Tensor, threshold: float, cap: int) -> int:
    eigs_desc = torch.sort(eigs.clamp_min(0), descending=True).values
    total = eigs_desc.sum() + residual.clamp_min(0)
    if total <= 1e-30:
        return cap + 1
    csum = torch.cumsum(eigs_desc, dim=0) / total
    hits = torch.nonzero(csum >= threshold, as_tuple=False)
    if hits.numel() == 0:
        return cap + 1
    rank = int(hits[0].item()) + 1
    return rank if rank <= cap else cap + 1


def capped_rank(rank: int, cap: int) -> int:
    return rank if rank <= cap else cap + 1


def full_cov_eigs(case: str, step: int, steps: int, d: int) -> Tensor:
    if case == "stable_low_rank":
        eigs = torch.full((d,), 0.02, dtype=torch.float64)
        eigs[:3] = torch.tensor([9.0, 4.0, 1.5], dtype=torch.float64)
    elif case == "high_tail_full_ish":
        # Slow tail: no rank <= 8 explains 90% of the energy.
        idx = torch.arange(d, dtype=torch.float64)
        eigs = 2.0 * torch.exp(-idx / 18.0) + 0.35
    elif case == "abrupt_switch":
        eigs = torch.full((d,), 0.02, dtype=torch.float64)
        if step < steps // 2:
            eigs[:3] = torch.tensor([9.0, 4.0, 1.5], dtype=torch.float64)
        else:
            eigs[8:11] = torch.tensor([9.0, 4.0, 1.5], dtype=torch.float64)
    elif case == "equal_eigs_isotropic":
        eigs = torch.ones(d, dtype=torch.float64)
    else:
        raise ValueError(f"unknown case: {case}")
    return eigs


def known_rank(case: str, step: int, steps: int, d: int, threshold: float, cap: int) -> int:
    eigs = full_cov_eigs(case, step, steps, d)
    return capped_rank(rank_for_threshold(eigs, threshold, d), cap)


def stream_gradient(case: str, step: int, steps: int, d: int, gen: torch.Generator) -> Tensor:
    eigs = full_cov_eigs(case, step, steps, d)
    return torch.randn(d, generator=gen, dtype=torch.float64) * eigs.sqrt()


def rolling_svd(buffer: list[Tensor], threshold: float, kmax: int) -> dict[str, Any]:
    g = torch.stack(buffer, dim=0)
    cov = g.T @ g / max(1, g.shape[0])
    evals, evecs = torch.linalg.eigh(cov)
    order = torch.argsort(evals, descending=True)
    evals = evals[order].clamp_min(0)
    evecs = evecs[:, order]
    total = evals.sum().clamp_min(1e-30)
    rank90_full = rank_for_threshold(evals, threshold, evals.numel())
    rank90_capped = capped_rank(rank90_full, kmax)
    resid_kmax = safe_float(1.0 - evals[:kmax].sum() / total)
    return {
        "rank90_full": rank90_full,
        "rank90_capped": rank90_capped,
        "residual_at_kmax": resid_kmax,
        "q_kmax": canonical_qr(evecs[:, :kmax]),
        "eigenvalues": evals,
    }


@dataclass
class OjaDiagnosticState:
    q: Tensor
    coeff_cov_ewma: Tensor
    residual_ewma: Tensor
    total_ewma: Tensor
    ewma_beta: float
    rho: float

    @classmethod
    def make(cls, d: int, kmax: int, seed: int, ewma_beta: float, rho: float) -> "OjaDiagnosticState":
        gen = torch.Generator().manual_seed(10_000 + seed)
        q = canonical_qr(torch.randn(d, kmax, generator=gen, dtype=torch.float64))
        return cls(
            q=q,
            coeff_cov_ewma=torch.zeros(kmax, kmax, dtype=torch.float64),
            residual_ewma=torch.tensor(0.0, dtype=torch.float64),
            total_ewma=torch.tensor(0.0, dtype=torch.float64),
            ewma_beta=ewma_beta,
            rho=rho,
        )

    def diagnostics_before_update(
        self,
        g: Tensor,
        threshold: float,
        residual_threshold: float,
        eigengap_threshold: float,
        warm: bool,
    ) -> dict[str, Any]:
        coeff = self.q.T @ g
        projected_energy = coeff.square().sum()
        total = g.dot(g).clamp_min(1e-30)
        residual_inst = ((total - projected_energy).clamp_min(0) / total).item()

        eig_energy = torch.linalg.eigvalsh(self.coeff_cov_ewma).clamp_min(0)
        diag_total = eig_energy.sum() + self.residual_ewma.clamp_min(0)
        if diag_total <= 1e-30:
            rank90 = self.q.shape[1] + 1
            explained = 0.0
            residual_frac = 1.0
        else:
            rank90 = rank_for_threshold_with_residual(
                eig_energy, self.residual_ewma, threshold, self.q.shape[1]
            )
            explained = safe_float(eig_energy.sum() / diag_total) or 0.0
            residual_frac = safe_float(self.residual_ewma.clamp_min(0) / diag_total) or 1.0

        eig_energy_sorted = torch.sort(eig_energy, descending=True).values
        gaps = eig_energy_sorted[:-1] / eig_energy_sorted[1:].clamp_min(1e-30)
        max_gap = safe_float(gaps.max()) if gaps.numel() > 0 else None
        gap_rank = int(torch.argmax(gaps).item()) + 1 if gaps.numel() > 0 else self.q.shape[1] + 1
        concentrated = bool(max_gap is not None and max_gap >= eigengap_threshold and gap_rank <= self.q.shape[1])
        skip = bool((not warm) or residual_frac > residual_threshold or rank90 > self.q.shape[1])
        useful = bool((not skip) and explained >= threshold)

        return {
            "coeff": coeff,
            "projected_energy": projected_energy,
            "total_energy": total,
            "residual_inst": residual_inst,
            "rank90": rank90,
            "explained": explained,
            "residual_frac": residual_frac,
            "max_eigengap": max_gap,
            "gap_rank": gap_rank,
            "concentrated": concentrated,
            "skip": skip,
            "useful": useful,
        }

    def update(self, g: Tensor, coeff: Tensor) -> float:
        prev_q = self.q
        projected = prev_q @ coeff
        total = g.dot(g).clamp_min(1e-30)
        residual_energy = (total - coeff.square().sum()).clamp_min(0)
        beta = self.ewma_beta
        self.coeff_cov_ewma = beta * self.coeff_cov_ewma + (1.0 - beta) * torch.outer(coeff, coeff)
        self.residual_ewma = beta * self.residual_ewma + (1.0 - beta) * residual_energy
        self.total_ewma = beta * self.total_ewma + (1.0 - beta) * total

        lower = torch.tril(torch.outer(coeff, coeff))
        self.q = canonical_qr(prev_q + self.rho * (torch.outer(g, coeff) - prev_q @ lower))
        return projector_distance(prev_q, self.q)


def random_basis(d: int, kmax: int, seed: int) -> Tensor:
    gen = torch.Generator().manual_seed(50_000 + seed)
    return canonical_qr(torch.randn(d, kmax, generator=gen, dtype=torch.float64))


def ordered_oja_basis(state: OjaDiagnosticState) -> Tensor:
    evals, evecs = torch.linalg.eigh(state.coeff_cov_ewma)
    order = torch.argsort(evals, descending=True)
    return canonical_qr(state.q @ evecs[:, order])


def summarize_binary(pred: list[bool], target: list[bool]) -> dict[str, float]:
    tp = sum(int(p and t) for p, t in zip(pred, target))
    fp = sum(int(p and not t) for p, t in zip(pred, target))
    tn = sum(int((not p) and (not t)) for p, t in zip(pred, target))
    fn = sum(int((not p) and t) for p, t in zip(pred, target))
    n = max(1, len(pred))
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    return {
        "accuracy": (tp + tn) / n,
        "precision": precision,
        "recall": recall,
        "false_positive_rate": fp / max(1, fp + tn),
        "false_negative_rate": fn / max(1, fn + tp),
        "tp": float(tp),
        "fp": float(fp),
        "tn": float(tn),
        "fn": float(fn),
    }


def run_case(
    case: str,
    seed: int,
    args: argparse.Namespace,
) -> dict[str, Any]:
    gen = torch.Generator().manual_seed(seed)
    state = OjaDiagnosticState.make(args.d, args.kmax, seed, args.ewma_beta, args.oja_rho)
    q_random = random_basis(args.d, args.kmax, seed)
    buffer: list[Tensor] = []
    prev_residual_ewma: float | None = None
    first_refresh_after_event: int | None = None
    event_step = args.steps // 2 if case == "abrupt_switch" else None

    rows: list[dict[str, Any]] = []
    timings = {
        "stream_sec": 0.0,
        "oja_diag_update_sec": 0.0,
        "rolling_svd_sec": 0.0,
        "random_projection_sec": 0.0,
        "fixed_projection_sec": 0.0,
    }

    for step in range(args.steps):
        t0 = time.perf_counter()
        g = stream_gradient(case, step, args.steps, args.d, gen)
        timings["stream_sec"] += time.perf_counter() - t0

        buffer.append(g.detach().clone())
        if len(buffer) > args.window:
            buffer = buffer[-args.window :]

        warm = step >= max(args.window, args.burn_in)

        t0 = time.perf_counter()
        oracle = rolling_svd(buffer, args.rank_threshold, args.kmax)
        timings["rolling_svd_sec"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        rand_captured = captured_fraction(q_random, g)
        timings["random_projection_sec"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        diag = state.diagnostics_before_update(
            g,
            args.rank_threshold,
            args.residual_threshold,
            args.eigengap_threshold,
            warm,
        )
        timings["oja_diag_update_sec"] += time.perf_counter() - t0

        fixed_rank = min(args.fixed_rank, args.kmax)
        t0 = time.perf_counter()
        fixed_captured = captured_fraction(ordered_oja_basis(state), g, fixed_rank)
        timings["fixed_projection_sec"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        residual_jump = False
        if prev_residual_ewma is not None and warm:
            residual_jump = bool(
                diag["residual_inst"] > max(args.refresh_residual_floor, args.refresh_spike * prev_residual_ewma)
            )
        q_delta = state.update(g, diag["coeff"])
        timings["oja_diag_update_sec"] += time.perf_counter() - t0

        prev_residual_ewma = float(diag["residual_frac"])
        oracle_q = oracle["q_kmax"]
        dist_to_oracle = projector_distance(state.q, oracle_q)
        oracle_captured = captured_fraction(oracle_q, g)
        oja_captured = safe_float(1.0 - diag["residual_inst"]) or 0.0
        oracle_use = bool(warm and oracle["residual_at_kmax"] is not None and oracle["residual_at_kmax"] <= args.residual_threshold)
        oracle_skip = bool(warm and not oracle_use)
        oracle_refresh = bool(
            warm
            and oracle_use
            and diag["residual_inst"] > args.residual_threshold
            and (oracle_captured - oja_captured) > args.refresh_capture_gap
        )
        oja_refresh = bool(
            warm and diag["explained"] > args.rank_threshold and (residual_jump or q_delta > args.refresh_q_delta)
        )
        if case == "abrupt_switch" and event_step is not None and step >= event_step and first_refresh_after_event is None:
            if oja_refresh:
                first_refresh_after_event = step - event_step

        known = known_rank(case, step, args.steps, args.d, args.rank_threshold, args.kmax)
        row = {
            "step": step,
            "warm": warm,
            "known_rank_capped": known,
            "oja_rank90": int(diag["rank90"]),
            "oracle_rank90_capped": int(oracle["rank90_capped"]),
            "oracle_rank90_full": int(oracle["rank90_full"]),
            "oja_residual_fraction": safe_float(diag["residual_frac"]),
            "oja_residual_instant": safe_float(diag["residual_inst"]),
            "oja_explained_variance": safe_float(diag["explained"]),
            "oja_max_eigengap": safe_float(diag["max_eigengap"]),
            "oja_gap_rank": int(diag["gap_rank"]),
            "oja_projector_delta": safe_float(q_delta),
            "oja_projector_distance_to_oracle": safe_float(dist_to_oracle),
            "oja_captured_energy": safe_float(1.0 - diag["residual_inst"]),
            "random_captured_energy": safe_float(rand_captured),
            "fixed_rank_captured_energy": safe_float(fixed_captured),
            "oracle_captured_energy": safe_float(oracle_captured),
            "oracle_residual_at_kmax": safe_float(oracle["residual_at_kmax"]),
            "oracle_use_low_rank": oracle_use,
            "oracle_skip_low_rank": oracle_skip,
            "oracle_refresh_needed": oracle_refresh,
            "oja_policy_use_low_rank": bool(diag["useful"]),
            "oja_policy_skip_low_rank": bool(diag["skip"]),
            "oja_policy_refresh": oja_refresh,
            "residual_jump": residual_jump,
        }
        rows.append(row)

    warm_rows = [r for r in rows if r["warm"]]
    if not warm_rows:
        warm_rows = rows

    rank_errors_known = [abs(r["oja_rank90"] - r["known_rank_capped"]) for r in warm_rows]
    rank_errors_oracle = [abs(r["oja_rank90"] - r["oracle_rank90_capped"]) for r in warm_rows]
    oracle_rank_errors_known = [abs(r["oracle_rank90_capped"] - r["known_rank_capped"]) for r in warm_rows]
    false_low_rank_positive = [
        bool(r["oja_policy_use_low_rank"] and r["known_rank_capped"] > args.kmax) for r in warm_rows
    ]
    harmful_known = [bool(r["known_rank_capped"] > args.kmax) for r in warm_rows]
    skip_quality = summarize_binary(
        [bool(r["oja_policy_skip_low_rank"]) for r in warm_rows],
        [bool(r["oracle_skip_low_rank"]) for r in warm_rows],
    )
    refresh_quality = summarize_binary(
        [bool(r["oja_policy_refresh"]) for r in warm_rows],
        [bool(r["oracle_refresh_needed"]) for r in warm_rows],
    )

    nsteps = max(1, args.steps)
    summary = {
        "case": case,
        "seed": seed,
        "known_harmful_low_rank": bool(any(harmful_known)),
        "mean_oja_rank_error_vs_known_capped": mean(rank_errors_known),
        "mean_oja_rank_error_vs_oracle_capped": mean(rank_errors_oracle),
        "mean_oracle_rank_error_vs_known_capped": mean(oracle_rank_errors_known),
        "false_low_rank_positive_rate_vs_known": mean(false_low_rank_positive),
        "mean_oja_residual_fraction": mean([r["oja_residual_fraction"] for r in warm_rows]),
        "p90_oja_residual_fraction": percentile([r["oja_residual_fraction"] for r in warm_rows], 0.9),
        "mean_oja_captured_energy": mean([r["oja_captured_energy"] for r in warm_rows]),
        "mean_random_captured_energy": mean([r["random_captured_energy"] for r in warm_rows]),
        "mean_fixed_rank_captured_energy": mean([r["fixed_rank_captured_energy"] for r in warm_rows]),
        "mean_oracle_residual_at_kmax": mean([r["oracle_residual_at_kmax"] for r in warm_rows]),
        "skip_decision_quality_vs_rolling_svd": skip_quality,
        "refresh_decision_quality_vs_rolling_svd": refresh_quality,
        "first_oja_refresh_lag_after_event": first_refresh_after_event,
        "oja_policy_use_rate": mean([r["oja_policy_use_low_rank"] for r in warm_rows]),
        "oracle_use_rate": mean([r["oracle_use_low_rank"] for r in warm_rows]),
        "timing_sec": timings,
        "timing_usec_per_step": {k: 1.0e6 * v / nsteps for k, v in timings.items()},
    }
    return {"summary": summary, "rows": rows}


def aggregate(results: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    config = {key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()}
    by_case: dict[str, list[dict[str, Any]]] = {}
    for item in results:
        by_case.setdefault(item["summary"]["case"], []).append(item["summary"])

    case_summaries: dict[str, dict[str, Any]] = {}
    for case, entries in by_case.items():
        case_summaries[case] = {
            "seeds": [e["seed"] for e in entries],
            "mean_oja_rank_error_vs_known_capped": mean(
                [e["mean_oja_rank_error_vs_known_capped"] for e in entries]
            ),
            "mean_oja_rank_error_vs_oracle_capped": mean(
                [e["mean_oja_rank_error_vs_oracle_capped"] for e in entries]
            ),
            "mean_oracle_rank_error_vs_known_capped": mean(
                [e["mean_oracle_rank_error_vs_known_capped"] for e in entries]
            ),
            "false_low_rank_positive_rate_vs_known": mean(
                [e["false_low_rank_positive_rate_vs_known"] for e in entries]
            ),
            "mean_oja_residual_fraction": mean([e["mean_oja_residual_fraction"] for e in entries]),
            "mean_oja_captured_energy": mean([e["mean_oja_captured_energy"] for e in entries]),
            "mean_random_captured_energy": mean([e["mean_random_captured_energy"] for e in entries]),
            "mean_fixed_rank_captured_energy": mean([e["mean_fixed_rank_captured_energy"] for e in entries]),
            "mean_oracle_residual_at_kmax": mean([e["mean_oracle_residual_at_kmax"] for e in entries]),
            "oja_policy_use_rate": mean([e["oja_policy_use_rate"] for e in entries]),
            "oracle_use_rate": mean([e["oracle_use_rate"] for e in entries]),
            "skip_accuracy_vs_rolling_svd": mean(
                [e["skip_decision_quality_vs_rolling_svd"]["accuracy"] for e in entries]
            ),
            "skip_false_positive_rate_vs_rolling_svd": mean(
                [e["skip_decision_quality_vs_rolling_svd"]["false_positive_rate"] for e in entries]
            ),
            "refresh_recall_vs_rolling_svd": mean(
                [e["refresh_decision_quality_vs_rolling_svd"]["recall"] for e in entries]
            ),
            "refresh_false_positive_rate_vs_rolling_svd": mean(
                [e["refresh_decision_quality_vs_rolling_svd"]["false_positive_rate"] for e in entries]
            ),
            "first_oja_refresh_lag_after_event": mean_or_none(
                [
                    e["first_oja_refresh_lag_after_event"]
                    for e in entries
                    if e["first_oja_refresh_lag_after_event"] is not None
                ]
            ),
            "timing_usec_per_step": {
                key: mean([e["timing_usec_per_step"][key] for e in entries])
                for key in entries[0]["timing_usec_per_step"].keys()
            },
        }

    stable = case_summaries.get("stable_low_rank", {})
    high_tail = case_summaries.get("high_tail_full_ish", {})
    equal = case_summaries.get("equal_eigs_isotropic", {})
    abrupt = case_summaries.get("abrupt_switch", {})
    oja_time = mean([c["timing_usec_per_step"]["oja_diag_update_sec"] for c in case_summaries.values()])
    svd_time = mean([c["timing_usec_per_step"]["rolling_svd_sec"] for c in case_summaries.values()])
    cheaper_than_svd = bool(oja_time < svd_time)

    recommendation_pass = bool(
        stable.get("mean_oja_rank_error_vs_oracle_capped", 999) <= 1.0
        and stable.get("oja_policy_use_rate", 0.0) >= 0.8
        and high_tail.get("false_low_rank_positive_rate_vs_known", 1.0) <= 0.1
        and equal.get("false_low_rank_positive_rate_vs_known", 1.0) <= 0.1
        and (
            abrupt.get("first_oja_refresh_lag_after_event")
            if abrupt.get("first_oja_refresh_lag_after_event") is not None
            else 999
        )
        <= args.window
        and abrupt.get("refresh_recall_vs_rolling_svd", 0.0) >= 0.5
        and cheaper_than_svd
    )
    decision = (
        "recommend_as_diagnostic_gate"
        if recommendation_pass
        else "narrow_use_only_do_not_promote_without_stronger_gate"
    )

    return {
        "config": config,
        "cases": case_summaries,
        "overall": {
            "decision": decision,
            "recommendation_pass": recommendation_pass,
            "mean_oja_usec_per_step": oja_time,
            "mean_rolling_svd_usec_per_step": svd_time,
            "oja_cheaper_than_rolling_svd": cheaper_than_svd,
        },
    }


def write_summary(path: Path, aggregate_summary: dict[str, Any]) -> None:
    cases = aggregate_summary["cases"]
    overall = aggregate_summary["overall"]
    lines: list[str] = []
    lines.append("# Oja Rank Diagnostic Probe")
    lines.append("")
    lines.append(
        "CPU-only toy diagnostic for streaming Oja/GHA eigenvalue and residual-energy signals as a low-rank projection gate."
    )
    lines.append("")
    lines.append("## Decision")
    lines.append("")
    if overall["recommendation_pass"]:
        lines.append(
            "Recommend only as a diagnostic gate: the toy criteria passed, but this is not optimizer benchmark evidence."
        )
    else:
        lines.append(
            "Do not promote as a standalone C2 recommendation. Use narrowly as a skip/refresh diagnostic candidate because at least one toy gate failed."
        )
    lines.append("")
    lines.append(
        f"Oja diagnostic cost averaged {format_float(overall['mean_oja_usec_per_step'], 2)} us/step versus rolling SVD {format_float(overall['mean_rolling_svd_usec_per_step'], 2)} us/step."
    )
    lines.append("")
    lines.append("## Aggregate Metrics")
    lines.append("")
    lines.append(
        "| Case | Oja rank err vs oracle | False low-rank positive | Oja residual | Oja captured | Random captured | Oja use rate | Oracle use rate | Skip acc vs SVD | Refresh recall | Event lag |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for case in aggregate_summary["config"]["cases"]:
        c = cases[case]
        lines.append(
            "| "
            + " | ".join(
                [
                    case,
                    format_float(c["mean_oja_rank_error_vs_oracle_capped"]),
                    format_float(c["false_low_rank_positive_rate_vs_known"]),
                    format_float(c["mean_oja_residual_fraction"]),
                    format_float(c["mean_oja_captured_energy"]),
                    format_float(c["mean_random_captured_energy"]),
                    format_float(c["oja_policy_use_rate"]),
                    format_float(c["oracle_use_rate"]),
                    format_float(c["skip_accuracy_vs_rolling_svd"]),
                    format_float(c["refresh_recall_vs_rolling_svd"]),
                    format_float(c["first_oja_refresh_lag_after_event"]),
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append("## Interpretation")
    lines.append("")
    lines.append(
        "- `stable_low_rank` checks whether Oja residual/eigenvalue EWMAs recover a useful small rank and beat a random subspace on captured energy."
    )
    lines.append(
        "- `high_tail_full_ish` and `equal_eigs_isotropic` are false-positive tests: a low-rank gate should skip because residual energy remains high."
    )
    lines.append(
        "- `abrupt_switch` tests whether residual spikes or projector drift can request refresh soon after the covariance subspace moves."
    )
    lines.append(
        "- The rolling SVD oracle is a toy label over a short gradient window, not a production baseline or training metric."
    )
    lines.append("")
    lines.append("## Limitations")
    lines.append("")
    lines.append("- Synthetic coordinate-aligned Gaussian streams only; no neural-network gradients or loss curves.")
    lines.append("- Oja `rho`, EWMA beta, thresholds, and `kmax` are fixed except for CLI overrides.")
    lines.append("- Equal-eigen behavior is intentionally degenerate: any selected basis is arbitrary even when metrics look stable.")
    lines.append("- Timing is Python-level CPU wall time and should be treated as relative probe evidence only.")
    path.write_text("\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--burn-in", type=int, default=80)
    parser.add_argument("--window", type=int, default=64)
    parser.add_argument("--d", type=int, default=64)
    parser.add_argument("--kmax", type=int, default=8)
    parser.add_argument("--fixed-rank", type=int, default=3)
    parser.add_argument("--oja-rho", type=float, default=0.02)
    parser.add_argument("--ewma-beta", type=float, default=0.97)
    parser.add_argument("--rank-threshold", type=float, default=0.90)
    parser.add_argument("--residual-threshold", type=float, default=0.25)
    parser.add_argument("--eigengap-threshold", type=float, default=1.5)
    parser.add_argument("--refresh-spike", type=float, default=1.7)
    parser.add_argument("--refresh-residual-floor", type=float, default=0.45)
    parser.add_argument("--refresh-q-delta", type=float, default=0.08)
    parser.add_argument("--refresh-projector-distance", type=float, default=0.45)
    parser.add_argument("--refresh-capture-gap", type=float, default=0.20)
    parser.add_argument("--cases", nargs="+", default=ALL_CASES, choices=ALL_CASES)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_num_threads(1)
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.summary.parent.mkdir(parents=True, exist_ok=True)

    runs: list[dict[str, Any]] = []
    for case in args.cases:
        for seed in args.seeds:
            runs.append(run_case(case, seed, args))

    aggregate_summary = aggregate(runs, args)
    payload = {"aggregate": aggregate_summary, "runs": runs}
    args.results.write_text(json.dumps(payload, indent=2) + "\n")
    write_summary(args.summary, aggregate_summary)

    print(json.dumps(aggregate_summary["overall"], indent=2))
    for case, summary in aggregate_summary["cases"].items():
        print(
            f"{case}: rank_err_oracle={summary['mean_oja_rank_error_vs_oracle_capped']:.3f} "
            f"false_low_rank={summary['false_low_rank_positive_rate_vs_known']:.3f} "
            f"oja_resid={summary['mean_oja_residual_fraction']:.3f} "
            f"use_rate={summary['oja_policy_use_rate']:.3f}"
        )


if __name__ == "__main__":
    main()
