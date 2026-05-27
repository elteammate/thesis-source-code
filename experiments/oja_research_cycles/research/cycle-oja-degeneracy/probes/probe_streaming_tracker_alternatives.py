#!/usr/bin/env python3
"""Compare streaming low-rank trackers on synthetic rank diagnostics.

This CPU-only fast-lane probe keeps rolling-window SVD as an evaluation oracle
only. Oja/GHA, PAST, and a small decayed SVD row sketch make
skip/use and rank decisions from their own streaming state plus the current
gradient.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Protocol

import torch

from probe_oja_rank_diagnostic import (
    ALL_CASES,
    OjaDiagnosticState,
    Tensor,
    canonical_qr,
    captured_fraction,
    format_float,
    known_rank,
    mean,
    percentile,
    projector_distance,
    rank_for_threshold_with_residual,
    rolling_svd,
    safe_float,
    stream_gradient,
)


DEFAULT_OUTPUT_DIR = Path("/workspace/research/cycle-oja-degeneracy")
DEFAULT_RESULTS = DEFAULT_OUTPUT_DIR / "probe_streaming_tracker_alternatives_results.json"
DEFAULT_SUMMARY = DEFAULT_OUTPUT_DIR / "probe_streaming_tracker_alternatives_summary.md"
DEFAULT_REPORT = Path("/workspace/reports/C3_degeneracy_analysis.md")


def finite_mean_or_none(xs: Iterable[float | None]) -> float | None:
    vals = [float(x) for x in xs if x is not None and math.isfinite(float(x))]
    return float(sum(vals) / len(vals)) if vals else None


def balanced_binary(pred: list[bool], target: list[bool]) -> dict[str, Any]:
    tp = sum(int(p and t) for p, t in zip(pred, target))
    fp = sum(int(p and not t) for p, t in zip(pred, target))
    tn = sum(int((not p) and (not t)) for p, t in zip(pred, target))
    fn = sum(int((not p) and t) for p, t in zip(pred, target))
    tpr = tp / (tp + fn) if (tp + fn) > 0 else None
    tnr = tn / (tn + fp) if (tn + fp) > 0 else None
    bacc = finite_mean_or_none([tpr, tnr])
    return {
        "balanced_accuracy": bacc,
        "accuracy": (tp + tn) / max(1, len(pred)),
        "true_positive_rate": tpr,
        "true_negative_rate": tnr,
        "false_positive_rate": fp / (fp + tn) if (fp + tn) > 0 else None,
        "false_negative_rate": fn / (fn + tp) if (fn + tp) > 0 else None,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def sorted_basis_from_coeff_cov(q: Tensor, coeff_cov: Tensor) -> Tensor:
    coeff_cov = 0.5 * (coeff_cov + coeff_cov.T)
    if not torch.isfinite(coeff_cov).all():
        return canonical_qr(q)
    evals, evecs = torch.linalg.eigh(coeff_cov)
    order = torch.argsort(evals, descending=True)
    return canonical_qr(q @ evecs[:, order])


def clamp_symmetric_psd(x: Tensor, min_eval: float, max_eval: float) -> Tensor:
    x = 0.5 * (x + x.T)
    if not torch.isfinite(x).all():
        return torch.eye(x.shape[0], dtype=x.dtype) * max_eval
    evals, evecs = torch.linalg.eigh(x)
    evals = evals.clamp(min_eval, max_eval)
    return (evecs * evals.unsqueeze(0)) @ evecs.T


def tracker_diagnostics(
    q: Tensor,
    eigs: Tensor,
    residual_energy: Tensor,
    threshold: float,
    residual_threshold: float,
    warm: bool,
) -> dict[str, Any]:
    eigs = torch.sort(eigs.clamp_min(0), descending=True).values
    residual_energy = residual_energy.clamp_min(0)
    total = eigs.sum() + residual_energy
    if total <= 1e-30:
        residual_frac = 1.0
        explained = 0.0
        rank90 = q.shape[1] + 1
    else:
        residual_frac = safe_float(residual_energy / total) or 1.0
        explained = safe_float(eigs.sum() / total) or 0.0
        rank90 = rank_for_threshold_with_residual(eigs, residual_energy, threshold, q.shape[1])
    use_low_rank = bool(warm and rank90 <= q.shape[1] and residual_frac <= residual_threshold)
    return {
        "basis": q,
        "eigenvalues": eigs,
        "residual_fraction": residual_frac,
        "explained": explained,
        "rank90": int(rank90),
        "use_low_rank": use_low_rank,
    }


class StreamingTracker(Protocol):
    name: str

    def diagnostics_before_update(
        self,
        g: Tensor,
        threshold: float,
        residual_threshold: float,
        warm: bool,
    ) -> dict[str, Any]:
        ...

    def update(self, g: Tensor) -> None:
        ...

    def state_floats(self) -> int:
        ...


@dataclass
class OjaTracker:
    state: OjaDiagnosticState
    name: str = "oja_gha"

    @classmethod
    def make(cls, d: int, kmax: int, seed: int, beta: float, rho: float) -> "OjaTracker":
        return cls(OjaDiagnosticState.make(d, kmax, seed, beta, rho))

    def diagnostics_before_update(
        self,
        g: Tensor,
        threshold: float,
        residual_threshold: float,
        warm: bool,
    ) -> dict[str, Any]:
        raw = self.state.diagnostics_before_update(
            g,
            threshold,
            residual_threshold,
            eigengap_threshold=1.5,
            warm=warm,
        )
        return {
            "basis": sorted_basis_from_coeff_cov(self.state.q, self.state.coeff_cov_ewma),
            "coeff": raw["coeff"],
            "rank90": int(raw["rank90"]),
            "residual_fraction": safe_float(raw["residual_frac"]),
            "explained": safe_float(raw["explained"]),
            "use_low_rank": bool(raw["useful"]),
        }

    def update_with_diag(self, g: Tensor, diag: dict[str, Any]) -> None:
        self.state.update(g, diag["coeff"])

    def update(self, g: Tensor) -> None:
        coeff = self.state.q.T @ g
        self.state.update(g, coeff)

    def state_floats(self) -> int:
        k = self.state.q.shape[1]
        d = self.state.q.shape[0]
        return d * k + k * k + 2


@dataclass
class PASTTracker:
    q: Tensor
    p: Tensor
    coeff_cov_ewma: Tensor
    residual_ewma: Tensor
    beta: float
    name: str = "past"

    @classmethod
    def make(cls, d: int, kmax: int, seed: int, beta: float, p0: float) -> "PASTTracker":
        gen = torch.Generator().manual_seed(20_000 + seed)
        q = canonical_qr(torch.randn(d, kmax, generator=gen, dtype=torch.float64))
        return cls(
            q=q,
            p=torch.eye(kmax, dtype=torch.float64) * p0,
            coeff_cov_ewma=torch.zeros(kmax, kmax, dtype=torch.float64),
            residual_ewma=torch.tensor(0.0, dtype=torch.float64),
            beta=beta,
        )

    def diagnostics_before_update(
        self,
        g: Tensor,
        threshold: float,
        residual_threshold: float,
        warm: bool,
    ) -> dict[str, Any]:
        q_ordered = sorted_basis_from_coeff_cov(self.q, self.coeff_cov_ewma)
        evals = torch.linalg.eigvalsh(self.coeff_cov_ewma)
        return tracker_diagnostics(q_ordered, evals, self.residual_ewma, threshold, residual_threshold, warm)

    def update(self, g: Tensor) -> None:
        y = self.q.T @ g
        h = self.p @ y
        denom = self.beta + y.dot(h)
        e = g - self.q @ y
        q_raw = self.q + torch.outer(e, h) / denom.clamp_min(1e-12)
        q_next, r = torch.linalg.qr(q_raw, mode="reduced")
        signs = torch.sign(torch.diag(r))
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        q_next = q_next * signs.unsqueeze(0)
        r = signs.unsqueeze(1) * r
        p_next = (self.p - torch.outer(h, h) / denom.clamp_min(1e-12)) / self.beta
        self.q = q_next
        self.p = clamp_symmetric_psd(r @ p_next @ r.T, 1e-6, 1e6)

        coeff = self.q.T @ g
        projected = coeff.square().sum()
        total = g.dot(g).clamp_min(1e-30)
        residual = (total - projected).clamp_min(0)
        self.coeff_cov_ewma = self.beta * self.coeff_cov_ewma + (1.0 - self.beta) * torch.outer(coeff, coeff)
        self.residual_ewma = self.beta * self.residual_ewma + (1.0 - self.beta) * residual

    def state_floats(self) -> int:
        d, k = self.q.shape
        return d * k + 2 * k * k + 1


@dataclass
class DecayedSvdSketchTracker:
    sketch: Tensor
    total_energy: Tensor
    beta: float
    kmax: int
    name: str = "decayed_svd_sketch"

    @classmethod
    def make(cls, d: int, kmax: int, sketch_rows: int, seed: int, beta: float) -> "DecayedSvdSketchTracker":
        del seed
        return cls(
            sketch=torch.zeros(sketch_rows, d, dtype=torch.float64),
            total_energy=torch.tensor(0.0, dtype=torch.float64),
            beta=beta,
            kmax=kmax,
        )

    def _svd(self) -> tuple[Tensor, Tensor]:
        _, singulars, vh = torch.linalg.svd(self.sketch, full_matrices=False)
        return singulars, vh

    def _basis_and_eigs(self) -> tuple[Tensor, Tensor]:
        singulars, vh = self._svd()
        eigs_all = singulars.square().clamp_min(0)
        nonzero = int((singulars > 1e-12).sum().item())
        top_rows = vh[: min(self.kmax, nonzero)].T
        if top_rows.shape[1] < self.kmax:
            eye_pad = torch.eye(self.sketch.shape[1], self.kmax, dtype=torch.float64)
            merged = torch.cat([top_rows, eye_pad], dim=1)
            q = canonical_qr(merged)[:, : self.kmax]
        else:
            q = canonical_qr(top_rows[:, : self.kmax])
        eigs = torch.zeros(self.kmax, dtype=torch.float64)
        ncopy = min(self.kmax, eigs_all.numel())
        eigs[:ncopy] = eigs_all[:ncopy]
        return q, eigs

    def diagnostics_before_update(
        self,
        g: Tensor,
        threshold: float,
        residual_threshold: float,
        warm: bool,
    ) -> dict[str, Any]:
        q, eigs = self._basis_and_eigs()
        residual = (self.total_energy - eigs.sum()).clamp_min(0)
        return tracker_diagnostics(q, eigs, residual, threshold, residual_threshold, warm)

    def update(self, g: Tensor) -> None:
        self.sketch.mul_(math.sqrt(self.beta))
        self.total_energy = self.beta * self.total_energy + g.dot(g)

        row_norms = self.sketch.square().sum(dim=1)
        empty = torch.nonzero(row_norms <= 1e-24, as_tuple=False)
        if empty.numel() > 0:
            self.sketch[int(empty[0].item())] = g
            return

        self.sketch[-1] = g
        u, singulars, vh = torch.linalg.svd(self.sketch, full_matrices=False)
        del u
        self.sketch = torch.diag(singulars) @ vh

    def state_floats(self) -> int:
        rows, d = self.sketch.shape
        return rows * d + 1


@dataclass(frozen=True)
class Trace:
    case: str
    seed: int
    gradients: list[Tensor]


def make_trace(case: str, seed: int, steps: int, d: int) -> Trace:
    gen = torch.Generator().manual_seed(seed)
    gradients = [stream_gradient(case, step, steps, d, gen) for step in range(steps)]
    return Trace(case=case, seed=seed, gradients=gradients)


def make_trackers(args: argparse.Namespace, seed: int) -> list[StreamingTracker]:
    return [
        OjaTracker.make(args.d, args.kmax, seed, args.ewma_beta, args.oja_rho),
        PASTTracker.make(args.d, args.kmax, seed, args.past_beta, args.past_p0),
        DecayedSvdSketchTracker.make(args.d, args.kmax, args.fd_rows, seed, args.fd_beta),
    ]


def build_oracle_rows(trace: Trace, args: argparse.Namespace) -> tuple[list[dict[str, Any]], float]:
    buffer: list[Tensor] = []
    rows: list[dict[str, Any]] = []
    elapsed = 0.0
    for g in trace.gradients:
        buffer.append(g)
        if len(buffer) > args.window:
            buffer = buffer[-args.window:]
        t0 = time.perf_counter()
        rows.append(rolling_svd(buffer, args.rank_threshold, args.kmax))
        elapsed += time.perf_counter() - t0
    return rows, elapsed


def run_trace(trace: Trace, oracle_rows: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    trackers = make_trackers(args, trace.seed)
    timing = {tracker.name: 0.0 for tracker in trackers}
    rows: list[dict[str, Any]] = []
    warm_start = max(args.window, args.burn_in)

    for step, (g, oracle) in enumerate(zip(trace.gradients, oracle_rows)):
        warm = step >= warm_start
        oracle_use = bool(
            warm
            and oracle["residual_at_kmax"] is not None
            and oracle["residual_at_kmax"] <= args.residual_threshold
        )
        oracle_rank = int(oracle["rank90_capped"])
        oracle_q = oracle["q_kmax"]
        oracle_captured = captured_fraction(oracle_q, g, args.kmax)
        known = known_rank(trace.case, step, len(trace.gradients), args.d, args.rank_threshold, args.kmax)

        for tracker in trackers:
            t0 = time.perf_counter()
            diag = tracker.diagnostics_before_update(g, args.rank_threshold, args.residual_threshold, warm)
            if isinstance(tracker, OjaTracker):
                tracker.update_with_diag(g, diag)
            else:
                tracker.update(g)
            timing[tracker.name] += time.perf_counter() - t0

            basis = diag["basis"]
            captured = captured_fraction(basis, g, args.kmax)
            rows.append(
                {
                    "case": trace.case,
                    "seed": trace.seed,
                    "step": step,
                    "warm": warm,
                    "tracker": tracker.name,
                    "tracker_rank90": int(diag["rank90"]),
                    "tracker_use_low_rank": bool(diag["use_low_rank"]),
                    "tracker_residual_fraction": safe_float(diag["residual_fraction"]),
                    "tracker_explained": safe_float(diag["explained"]),
                    "tracker_captured_energy": safe_float(captured),
                    "oracle_use_low_rank": oracle_use,
                    "oracle_rank90_capped": oracle_rank,
                    "oracle_captured_energy": safe_float(oracle_captured),
                    "oracle_residual_at_kmax": safe_float(oracle["residual_at_kmax"]),
                    "known_rank_capped": int(known),
                    "false_low_rank_positive_vs_known": bool(diag["use_low_rank"] and known > args.kmax),
                    "captured_energy_abs_error_vs_oracle": abs(captured - oracle_captured),
                    "projector_distance_to_oracle": safe_float(projector_distance(basis, oracle_q)),
                }
            )

    state_sizes = {tracker.name: tracker.state_floats() for tracker in trackers}
    for row in rows:
        row["tracker_timing_usec_per_step"] = 1.0e6 * timing[row["tracker"]] / max(1, len(trace.gradients))
        row["tracker_state_floats"] = state_sizes[row["tracker"]]
        row["tracker_state_bytes_float64"] = 8 * state_sizes[row["tracker"]]
    return rows


def aggregate_rows(rows: list[dict[str, Any]], args: argparse.Namespace, oracle_sec: float) -> dict[str, Any]:
    warm_rows = [r for r in rows if r["warm"]]
    trackers = sorted({r["tracker"] for r in rows})
    cases = args.cases

    by_tracker: dict[str, Any] = {}
    for tracker in trackers:
        trows = [r for r in warm_rows if r["tracker"] == tracker]
        use_quality = balanced_binary(
            [bool(r["tracker_use_low_rank"]) for r in trows],
            [bool(r["oracle_use_low_rank"]) for r in trows],
        )
        case_summaries: dict[str, Any] = {}
        for case in cases:
            crows = [r for r in trows if r["case"] == case]
            case_quality = balanced_binary(
                [bool(r["tracker_use_low_rank"]) for r in crows],
                [bool(r["oracle_use_low_rank"]) for r in crows],
            )
            case_summaries[case] = {
                "skip_use_balanced_accuracy_vs_oracle": case_quality["balanced_accuracy"],
                "skip_use_accuracy_vs_oracle": case_quality["accuracy"],
                "use_rate": mean([r["tracker_use_low_rank"] for r in crows]),
                "oracle_use_rate": mean([r["oracle_use_low_rank"] for r in crows]),
                "false_low_rank_positive_rate_vs_known": mean(
                    [r["false_low_rank_positive_vs_known"] for r in crows]
                ),
                "rank_mae_vs_oracle": mean(
                    [abs(r["tracker_rank90"] - r["oracle_rank90_capped"]) for r in crows]
                ),
                "captured_energy_abs_error_vs_oracle": mean(
                    [r["captured_energy_abs_error_vs_oracle"] for r in crows]
                ),
                "p90_captured_energy_abs_error_vs_oracle": percentile(
                    [r["captured_energy_abs_error_vs_oracle"] for r in crows], 0.9
                ),
                "mean_projector_distance_to_oracle": mean([r["projector_distance_to_oracle"] for r in crows]),
                "mean_residual_fraction": mean([r["tracker_residual_fraction"] for r in crows]),
                "mean_captured_energy": mean([r["tracker_captured_energy"] for r in crows]),
                "mean_oracle_captured_energy": mean([r["oracle_captured_energy"] for r in crows]),
            }
        negative_cases = ["high_tail_full_ish", "equal_eigs_isotropic"]
        negative_rows = [r for r in trows if r["case"] in negative_cases]
        by_tracker[tracker] = {
            "skip_use_balanced_accuracy_vs_oracle": use_quality["balanced_accuracy"],
            "skip_use_accuracy_vs_oracle": use_quality["accuracy"],
            "false_low_rank_positive_rate_vs_known_negative_cases": mean(
                [r["false_low_rank_positive_vs_known"] for r in negative_rows]
            ),
            "rank_mae_vs_oracle": mean(
                [abs(r["tracker_rank90"] - r["oracle_rank90_capped"]) for r in trows]
            ),
            "captured_energy_abs_error_vs_oracle": mean(
                [r["captured_energy_abs_error_vs_oracle"] for r in trows]
            ),
            "mean_projector_distance_to_oracle": mean([r["projector_distance_to_oracle"] for r in trows]),
            "timing_usec_per_step": mean([r["tracker_timing_usec_per_step"] for r in trows]),
            "state_floats": int(trows[0]["tracker_state_floats"]) if trows else 0,
            "state_bytes_float64": int(trows[0]["tracker_state_bytes_float64"]) if trows else 0,
            "cases": case_summaries,
        }

    oja = by_tracker["oja_gha"]
    alternatives = [name for name in trackers if name != "oja_gha"]
    pivot_candidates: list[dict[str, Any]] = []
    for name in alternatives:
        alt = by_tracker[name]
        state_ratio = alt["state_floats"] / max(1, oja["state_floats"])
        time_ratio = alt["timing_usec_per_step"] / max(1e-12, oja["timing_usec_per_step"])
        bacc_gain = (alt["skip_use_balanced_accuracy_vs_oracle"] or 0.0) - (
            oja["skip_use_balanced_accuracy_vs_oracle"] or 0.0
        )
        rank_mae_gain = oja["rank_mae_vs_oracle"] - alt["rank_mae_vs_oracle"]
        similar_cost = bool(state_ratio <= args.similar_state_ratio and time_ratio <= args.similar_time_ratio)
        material = bool(
            similar_cost
            and (
                bacc_gain >= args.material_bacc_gain
                or rank_mae_gain >= args.material_rank_mae_gain
            )
        )
        pivot_candidates.append(
            {
                "tracker": name,
                "similar_cost": similar_cost,
                "state_ratio_vs_oja": state_ratio,
                "time_ratio_vs_oja": time_ratio,
                "balanced_accuracy_gain_vs_oja": bacc_gain,
                "rank_mae_gain_vs_oja": rank_mae_gain,
                "material_improvement": material,
            }
        )

    pivot = [c for c in pivot_candidates if c["material_improvement"]]
    decision = "propose_tracker_pivot" if pivot else "stop_streaming_tracker_diagnostics"
    return {
        "config": {
            "cases": args.cases,
            "seeds": args.seeds,
            "steps": args.steps,
            "burn_in": args.burn_in,
            "window": args.window,
            "d": args.d,
            "kmax": args.kmax,
            "rank_threshold": args.rank_threshold,
            "residual_threshold": args.residual_threshold,
            "oja_rho": args.oja_rho,
            "ewma_beta": args.ewma_beta,
            "past_beta": args.past_beta,
            "past_p0": args.past_p0,
            "fd_beta": args.fd_beta,
            "fd_rows": args.fd_rows,
            "results": str(args.results),
            "summary": str(args.summary),
        },
        "trackers": by_tracker,
        "overall": {
            "decision": decision,
            "pivot_candidates": pivot_candidates,
            "mean_rolling_svd_oracle_usec_per_step": 1.0e6
            * oracle_sec
            / max(1, len(args.cases) * len(args.seeds) * args.steps),
        },
    }


def write_summary(path: Path, aggregate: dict[str, Any]) -> None:
    lines: list[str] = []
    lines.append("# Streaming Tracker Alternatives")
    lines.append("")
    lines.append(
        "CPU-only synthetic comparison of Oja/GHA against PAST and a simple decayed SVD row sketch."
    )
    lines.append("Rolling-window SVD is used only as the evaluation oracle.")
    lines.append("")
    lines.append("## Decision")
    lines.append("")
    if aggregate["overall"]["decision"] == "propose_tracker_pivot":
        lines.append(
            "A non-Oja tracker met the material-improvement rule at similar state/cost; propose a narrow pivot before more Oja-specific diagnostics."
        )
    else:
        lines.append(
            "No non-Oja tracker materially improved skip/use balanced accuracy or rank MAE at similar state/cost. Stop broad streaming-tracker diagnostics for this cycle."
        )
    lines.append("")
    lines.append("## Overall Metrics")
    lines.append("")
    lines.append(
        "| Tracker | BAcc vs oracle | Rank MAE | Captured error | Projector dist | False low-rank neg cases | us/step | State floats | State bytes |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, stats in aggregate["trackers"].items():
        lines.append(
            "| "
            + " | ".join(
                [
                    name,
                    format_float(stats["skip_use_balanced_accuracy_vs_oracle"]),
                    format_float(stats["rank_mae_vs_oracle"]),
                    format_float(stats["captured_energy_abs_error_vs_oracle"]),
                    format_float(stats["mean_projector_distance_to_oracle"]),
                    format_float(stats["false_low_rank_positive_rate_vs_known_negative_cases"]),
                    format_float(stats["timing_usec_per_step"], 2),
                    str(stats["state_floats"]),
                    str(stats["state_bytes_float64"]),
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append(
        f"Rolling-SVD oracle construction averaged {format_float(aggregate['overall']['mean_rolling_svd_oracle_usec_per_step'], 2)} us/step."
    )
    lines.append("")
    lines.append("## Case Metrics")
    lines.append("")
    lines.append("| Tracker | Case | BAcc | Use rate | Oracle use | False low-rank | Rank MAE | Captured error |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, stats in aggregate["trackers"].items():
        for case in aggregate["config"]["cases"]:
            c = stats["cases"][case]
            lines.append(
                "| "
                + " | ".join(
                    [
                        name,
                        case,
                        format_float(c["skip_use_balanced_accuracy_vs_oracle"]),
                        format_float(c["use_rate"]),
                        format_float(c["oracle_use_rate"]),
                        format_float(c["false_low_rank_positive_rate_vs_known"]),
                        format_float(c["rank_mae_vs_oracle"]),
                        format_float(c["captured_energy_abs_error_vs_oracle"]),
                    ]
                )
                + " |"
            )
    lines.append("")
    lines.append("## Pivot Check")
    lines.append("")
    lines.append("| Tracker | Similar cost | BAcc gain | Rank MAE gain | State ratio | Time ratio | Material |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for candidate in aggregate["overall"]["pivot_candidates"]:
        lines.append(
            "| "
            + " | ".join(
                [
                    candidate["tracker"],
                    str(candidate["similar_cost"]).lower(),
                    format_float(candidate["balanced_accuracy_gain_vs_oja"]),
                    format_float(candidate["rank_mae_gain_vs_oja"]),
                    format_float(candidate["state_ratio_vs_oja"]),
                    format_float(candidate["time_ratio_vs_oja"]),
                    str(candidate["material_improvement"]).lower(),
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append("## Limitations")
    lines.append("")
    lines.append("- Synthetic coordinate-aligned Gaussian streams only; no optimizer or loss evidence.")
    lines.append("- PAST and sketch thresholds are lightly matched to the accepted skip/use diagnostic, not fully calibrated.")
    lines.append("- The sketch comparator is a simple decayed SVD row sketch, not a production fused Frequent Directions implementation.")
    lines.append("- Timing is Python CPU wall time and should be treated as relative fast-lane evidence.")
    path.write_text("\n".join(lines) + "\n")


def append_report(path: Path, aggregate: dict[str, Any]) -> None:
    lines: list[str] = []
    lines.append("")
    lines.append("## Stage 2 Fast-Lane Follow-Up: Streaming Tracker Alternatives")
    lines.append("")
    lines.append(
        "Added `/workspace/research/cycle-oja-degeneracy/probes/probe_streaming_tracker_alternatives.py` to compare Oja/GHA against PAST and a simple decayed SVD row sketch on the same synthetic diagnostic cases. Rolling-window SVD remained an evaluation oracle only; tracker policies used their own streaming state and the current gradient."
    )
    lines.append("")
    lines.append("Artifacts:")
    lines.append("")
    lines.append("- `/workspace/research/cycle-oja-degeneracy/probe_streaming_tracker_alternatives_results.json`")
    lines.append("- `/workspace/research/cycle-oja-degeneracy/probe_streaming_tracker_alternatives_summary.md`")
    lines.append("")
    lines.append("Aggregate metrics on seeds `0 1 2`, `d=64`, `kmax=8`, `steps=600`, `window=64`:")
    lines.append("")
    lines.append(
        "| Tracker | BAcc vs oracle | Rank MAE | Captured error | False low-rank neg cases | us/step | State floats |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, stats in aggregate["trackers"].items():
        lines.append(
            "| "
            + " | ".join(
                [
                    name,
                    format_float(stats["skip_use_balanced_accuracy_vs_oracle"]),
                    format_float(stats["rank_mae_vs_oracle"]),
                    format_float(stats["captured_energy_abs_error_vs_oracle"]),
                    format_float(stats["false_low_rank_positive_rate_vs_known_negative_cases"]),
                    format_float(stats["timing_usec_per_step"], 2),
                    str(stats["state_floats"]),
                ]
            )
            + " |"
        )
    lines.append("")
    if aggregate["overall"]["decision"] == "propose_tracker_pivot":
        lines.append(
            "Decision: propose a narrow tracker pivot because at least one non-Oja comparator materially improved skip/use balanced accuracy or rank error at similar state/cost."
        )
    else:
        lines.append(
            "Decision: no pivot. Neither non-Oja comparator materially improved skip/use balanced accuracy or rank error at similar state/cost, so this gate stops broad streaming-tracker diagnostics for C3."
        )
    lines.append("")
    lines.append(
        "Limitations: this remains a synthetic diagnostic gate, not production optimizer evidence; the sketch comparator is a simple decayed SVD sketch and the alternative thresholds were lightly matched rather than exhaustively calibrated."
    )
    with path.open("a") as f:
        f.write("\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--burn-in", type=int, default=80)
    parser.add_argument("--window", type=int, default=64)
    parser.add_argument("--d", type=int, default=64)
    parser.add_argument("--kmax", type=int, default=8)
    parser.add_argument("--rank-threshold", type=float, default=0.85)
    parser.add_argument("--residual-threshold", type=float, default=0.40)
    parser.add_argument("--oja-rho", type=float, default=0.04)
    parser.add_argument("--ewma-beta", type=float, default=0.95)
    parser.add_argument("--past-beta", type=float, default=0.95)
    parser.add_argument("--past-p0", type=float, default=1.0)
    parser.add_argument("--fd-beta", type=float, default=0.95)
    parser.add_argument("--fd-rows", type=int, default=16)
    parser.add_argument("--similar-state-ratio", type=float, default=2.5)
    parser.add_argument("--similar-time-ratio", type=float, default=2.5)
    parser.add_argument("--material-bacc-gain", type=float, default=0.05)
    parser.add_argument("--material-rank-mae-gain", type=float, default=0.5)
    parser.add_argument("--cases", nargs="+", choices=ALL_CASES, default=ALL_CASES)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--append-report", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_num_threads(1)
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.summary.parent.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict[str, Any]] = []
    oracle_sec = 0.0
    for case in args.cases:
        for seed in args.seeds:
            trace = make_trace(case, seed, args.steps, args.d)
            oracle_rows, elapsed = build_oracle_rows(trace, args)
            oracle_sec += elapsed
            all_rows.extend(run_trace(trace, oracle_rows, args))

    aggregate = aggregate_rows(all_rows, args, oracle_sec)
    payload = {"aggregate": aggregate, "rows": all_rows}
    args.results.write_text(json.dumps(payload, indent=2) + "\n")
    write_summary(args.summary, aggregate)
    if args.append_report:
        append_report(args.report, aggregate)

    print(json.dumps(aggregate["overall"], indent=2))
    for name, stats in aggregate["trackers"].items():
        print(
            f"{name}: bacc={stats['skip_use_balanced_accuracy_vs_oracle']:.3f} "
            f"rank_mae={stats['rank_mae_vs_oracle']:.3f} "
            f"cap_err={stats['captured_energy_abs_error_vs_oracle']:.3f} "
            f"false_low_rank_neg={stats['false_low_rank_positive_rate_vs_known_negative_cases']:.3f} "
            f"time_us={stats['timing_usec_per_step']:.2f} "
            f"state_floats={stats['state_floats']}"
        )


if __name__ == "__main__":
    main()
