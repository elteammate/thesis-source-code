#!/usr/bin/env python3
"""Threshold calibration sweep for the Oja rank diagnostic probe.

The online policy uses only Oja state, current gradients, and its own small
state. Rolling-SVD windows are cached as oracle labels for calibration and
evaluation only.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Iterable

import torch

from probe_oja_rank_diagnostic import (
    ALL_CASES,
    OjaDiagnosticState,
    Tensor,
    captured_fraction,
    format_float,
    known_rank,
    mean,
    mean_or_none,
    percentile,
    projector_distance,
    rolling_svd,
    safe_float,
    stream_gradient,
    summarize_binary,
)


DEFAULT_OUTPUT_DIR = Path("/workspace/research/cycle-oja-degeneracy")
DEFAULT_RESULTS = DEFAULT_OUTPUT_DIR / "probe_oja_rank_diagnostic_sweep_results.json"
DEFAULT_SUMMARY = DEFAULT_OUTPUT_DIR / "probe_oja_rank_diagnostic_sweep_summary.md"
DEFAULT_REPORT = Path("/workspace/reports/C3_degeneracy_analysis.md")


@dataclass(frozen=True)
class Candidate:
    rank_threshold: float
    residual_threshold: float
    kmax: int
    oja_rho: float
    ewma_beta: float
    window: int
    refresh_current_threshold: float
    refresh_spike: float
    refresh_q_delta: float
    stale_capture_gap: float

    def key(self) -> str:
        parts = [
            f"e{self.rank_threshold:.2f}",
            f"r{self.residual_threshold:.2f}",
            f"k{self.kmax}",
            f"rho{self.oja_rho:.3f}",
            f"b{self.ewma_beta:.2f}",
            f"w{self.window}",
            f"crt{self.refresh_current_threshold:.2f}",
            f"sp{self.refresh_spike:.1f}",
            f"qd{self.refresh_q_delta:.2f}",
            f"gap{self.stale_capture_gap:.2f}",
        ]
        return "_".join(parts)


@dataclass
class Trace:
    case: str
    seed: int
    steps: int
    d: int
    gradients: list[Tensor]


def finite_min(xs: Iterable[float]) -> float:
    vals = [float(x) for x in xs if math.isfinite(float(x))]
    return min(vals) if vals else float("nan")


def finite_max(xs: Iterable[float]) -> float:
    vals = [float(x) for x in xs if math.isfinite(float(x))]
    return max(vals) if vals else float("nan")


def make_trace(case: str, seed: int, steps: int, d: int) -> Trace:
    gen = torch.Generator().manual_seed(seed)
    gradients = [stream_gradient(case, step, steps, d, gen) for step in range(steps)]
    return Trace(case=case, seed=seed, steps=steps, d=d, gradients=gradients)


def oracle_cache_key(case: str, seed: int, window: int, kmax: int, rank_threshold: float) -> str:
    return f"{case}/seed{seed}/w{window}/k{kmax}/e{rank_threshold:.4f}"


def build_oracle_cache(
    traces: dict[tuple[str, int], Trace],
    candidates: list[Candidate],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, float]]:
    cache: dict[str, list[dict[str, Any]]] = {}
    timings: dict[str, float] = {}
    combos = sorted(
        {
            (c.window, c.kmax, c.rank_threshold)
            for c in candidates
        }
    )
    for (case, seed), trace in traces.items():
        for window, kmax, rank_threshold in combos:
            key = oracle_cache_key(case, seed, window, kmax, rank_threshold)
            rows: list[dict[str, Any]] = []
            buffer: list[Tensor] = []
            elapsed = 0.0
            for g in trace.gradients:
                buffer.append(g)
                if len(buffer) > window:
                    buffer = buffer[-window:]
                t0 = time.perf_counter()
                oracle = rolling_svd(buffer, rank_threshold, kmax)
                elapsed += time.perf_counter() - t0
                rows.append(oracle)
            cache[key] = rows
            timings[key] = elapsed
    return cache, timings


def make_base_grid(smoke: bool) -> list[Candidate]:
    if smoke:
        rank_thresholds = [0.90]
        residual_thresholds = [0.25, 0.40]
        kmax_values = [8]
        rhos = [0.02]
        betas = [0.97]
        windows = [32]
    else:
        rank_thresholds = [0.85, 0.90, 0.95]
        residual_thresholds = [0.10, 0.25, 0.40]
        kmax_values = [4, 8]
        rhos = [0.02, 0.04]
        betas = [0.95, 0.97]
        windows = [32, 64]

    return [
        Candidate(
            rank_threshold=rank_threshold,
            residual_threshold=residual_threshold,
            kmax=kmax,
            oja_rho=oja_rho,
            ewma_beta=ewma_beta,
            window=window,
            refresh_current_threshold=0.30,
            refresh_spike=1.5,
            refresh_q_delta=0.06,
            stale_capture_gap=0.20,
        )
        for rank_threshold, residual_threshold, kmax, oja_rho, ewma_beta, window in itertools.product(
            rank_thresholds,
            residual_thresholds,
            kmax_values,
            rhos,
            betas,
            windows,
        )
    ]


def expand_refresh_grid(base: list[Candidate], smoke: bool) -> list[Candidate]:
    if smoke:
        current_thresholds = [0.30]
        spikes = [1.5]
        q_deltas = [0.06]
        stale_gaps = [0.20]
    else:
        current_thresholds = [0.20, 0.30, 0.45]
        spikes = [1.2, 1.5, 1.7]
        q_deltas = [0.04, 0.08]
        stale_gaps = [0.10, 0.20]

    expanded: dict[str, Candidate] = {}
    for cand in base:
        for current_threshold, spike, q_delta, stale_gap in itertools.product(
            current_thresholds, spikes, q_deltas, stale_gaps
        ):
            next_cand = replace(
                cand,
                refresh_current_threshold=current_threshold,
                refresh_spike=spike,
                refresh_q_delta=q_delta,
                stale_capture_gap=stale_gap,
            )
            expanded[next_cand.key()] = next_cand
    return list(expanded.values())


def run_candidate_case(
    candidate: Candidate,
    trace: Trace,
    oracle_rows: list[dict[str, Any]],
    burn_in: int,
) -> dict[str, Any]:
    state = OjaDiagnosticState.make(
        trace.d,
        candidate.kmax,
        trace.seed,
        candidate.ewma_beta,
        candidate.oja_rho,
    )
    warm_start = max(candidate.window, burn_in)
    event_step = trace.steps // 2 if trace.case == "abrupt_switch" else None
    first_refresh_after_event: int | None = None
    prev_residual_frac: float | None = None
    last_low_rank_confident_step: int | None = None
    refresh_memory = max(4, candidate.window)

    rows: list[dict[str, Any]] = []
    timing_oja = 0.0
    for step, g in enumerate(trace.gradients):
        warm = step >= warm_start
        oracle = oracle_rows[step]

        t0 = time.perf_counter()
        diag = state.diagnostics_before_update(
            g,
            candidate.rank_threshold,
            candidate.residual_threshold,
            eigengap_threshold=1.5,
            warm=warm,
        )
        explained_ok = bool(diag["explained"] >= candidate.rank_threshold)
        residual_ok = bool(diag["residual_frac"] <= candidate.residual_threshold)
        rank_ok = bool(diag["rank90"] <= candidate.kmax)
        low_rank_confident = bool(warm and explained_ok and residual_ok and rank_ok)
        if low_rank_confident:
            last_low_rank_confident_step = step

        residual_jump = False
        if prev_residual_frac is not None and warm:
            residual_jump = bool(
                diag["residual_inst"]
                >= max(candidate.refresh_current_threshold, candidate.refresh_spike * prev_residual_frac)
            )
        q_delta = state.update(g, diag["coeff"])
        timing_oja += time.perf_counter() - t0

        recent_low_rank_confident = bool(
            last_low_rank_confident_step is not None
            and step - last_low_rank_confident_step <= refresh_memory
        )
        oja_refresh = bool(
            warm
            and recent_low_rank_confident
            and (
                diag["residual_inst"] >= candidate.refresh_current_threshold
                or residual_jump
                or q_delta >= candidate.refresh_q_delta
            )
        )
        if (
            trace.case == "abrupt_switch"
            and event_step is not None
            and step >= event_step
            and first_refresh_after_event is None
            and oja_refresh
        ):
            first_refresh_after_event = step - event_step

        oracle_q = oracle["q_kmax"]
        oracle_captured = captured_fraction(oracle_q, g)
        oja_captured = safe_float(1.0 - diag["residual_inst"]) or 0.0
        oracle_use = bool(
            warm
            and oracle["residual_at_kmax"] is not None
            and oracle["residual_at_kmax"] <= candidate.residual_threshold
        )
        oracle_skip = bool(warm and not oracle_use)
        oracle_refresh = bool(
            warm
            and oracle_use
            and diag["residual_inst"] > candidate.residual_threshold
            and (oracle_captured - oja_captured) > candidate.stale_capture_gap
        )
        known = known_rank(
            trace.case,
            step,
            trace.steps,
            trace.d,
            candidate.rank_threshold,
            candidate.kmax,
        )
        use_low_rank = bool(low_rank_confident)
        prev_residual_frac = float(diag["residual_frac"])
        rows.append(
            {
                "warm": warm,
                "known_rank_capped": known,
                "oja_rank90": int(diag["rank90"]),
                "oracle_rank90_capped": int(oracle["rank90_capped"]),
                "false_low_rank_positive": bool(use_low_rank and known > candidate.kmax),
                "oracle_skip_low_rank": oracle_skip,
                "oja_policy_skip_low_rank": bool(warm and not use_low_rank),
                "oracle_refresh_needed": oracle_refresh,
                "oja_policy_refresh": oja_refresh,
                "oja_residual_fraction": safe_float(diag["residual_frac"]),
                "oja_residual_instant": safe_float(diag["residual_inst"]),
                "oja_captured_energy": safe_float(oja_captured),
                "oracle_captured_energy": safe_float(oracle_captured),
                "projector_distance_to_oracle": safe_float(projector_distance(state.q, oracle_q)),
                "q_delta": safe_float(q_delta),
            }
        )

    warm_rows = [r for r in rows if r["warm"]] or rows
    skip_quality = summarize_binary(
        [bool(r["oja_policy_skip_low_rank"]) for r in warm_rows],
        [bool(r["oracle_skip_low_rank"]) for r in warm_rows],
    )
    refresh_quality = summarize_binary(
        [bool(r["oja_policy_refresh"]) for r in warm_rows],
        [bool(r["oracle_refresh_needed"]) for r in warm_rows],
    )
    return {
        "case": trace.case,
        "seed": trace.seed,
        "skip_accuracy": skip_quality["accuracy"],
        "skip_false_positive_rate": skip_quality["false_positive_rate"],
        "false_low_rank_positive_rate": mean([r["false_low_rank_positive"] for r in warm_rows]),
        "refresh_recall": refresh_quality["recall"],
        "refresh_false_positive_rate": refresh_quality["false_positive_rate"],
        "refresh_precision": refresh_quality["precision"],
        "refresh_rate": mean([r["oja_policy_refresh"] for r in warm_rows]),
        "oracle_refresh_rate": mean([r["oracle_refresh_needed"] for r in warm_rows]),
        "first_refresh_lag_after_event": first_refresh_after_event,
        "mean_rank_error_vs_oracle": mean(
            [abs(r["oja_rank90"] - r["oracle_rank90_capped"]) for r in warm_rows]
        ),
        "mean_rank_error_vs_known": mean(
            [abs(r["oja_rank90"] - r["known_rank_capped"]) for r in warm_rows]
        ),
        "mean_oja_residual_fraction": mean([r["oja_residual_fraction"] for r in warm_rows]),
        "p90_oja_residual_instant": percentile([r["oja_residual_instant"] for r in warm_rows], 0.9),
        "mean_oja_captured_energy": mean([r["oja_captured_energy"] for r in warm_rows]),
        "mean_oracle_captured_energy": mean([r["oracle_captured_energy"] for r in warm_rows]),
        "mean_projector_distance_to_oracle": mean(
            [r["projector_distance_to_oracle"] for r in warm_rows]
        ),
        "mean_q_delta": mean([r["q_delta"] for r in warm_rows]),
        "oja_timing_usec_per_step": 1.0e6 * timing_oja / max(1, trace.steps),
    }


def aggregate_candidate(
    candidate: Candidate,
    traces: dict[tuple[str, int], Trace],
    oracle_cache: dict[str, list[dict[str, Any]]],
    oracle_timings: dict[str, float],
    burn_in: int,
) -> dict[str, Any]:
    case_seed_summaries: list[dict[str, Any]] = []
    for trace in traces.values():
        key = oracle_cache_key(
            trace.case,
            trace.seed,
            candidate.window,
            candidate.kmax,
            candidate.rank_threshold,
        )
        case_seed_summaries.append(
            run_candidate_case(candidate, trace, oracle_cache[key], burn_in)
        )

    by_case: dict[str, list[dict[str, Any]]] = {}
    for row in case_seed_summaries:
        by_case.setdefault(row["case"], []).append(row)

    cases: dict[str, dict[str, Any]] = {}
    for case, rows in by_case.items():
        oracle_keys = [
            oracle_cache_key(case, row["seed"], candidate.window, candidate.kmax, candidate.rank_threshold)
            for row in rows
        ]
        cases[case] = {
            "seeds": [row["seed"] for row in rows],
            "skip_accuracy": mean([row["skip_accuracy"] for row in rows]),
            "skip_false_positive_rate": mean([row["skip_false_positive_rate"] for row in rows]),
            "false_low_rank_positive_rate": mean(
                [row["false_low_rank_positive_rate"] for row in rows]
            ),
            "refresh_recall": mean([row["refresh_recall"] for row in rows]),
            "refresh_false_positive_rate": mean(
                [row["refresh_false_positive_rate"] for row in rows]
            ),
            "refresh_precision": mean([row["refresh_precision"] for row in rows]),
            "refresh_rate": mean([row["refresh_rate"] for row in rows]),
            "oracle_refresh_rate": mean([row["oracle_refresh_rate"] for row in rows]),
            "first_refresh_lag_after_event": mean_or_none(
                [row["first_refresh_lag_after_event"] for row in rows]
            ),
            "mean_rank_error_vs_oracle": mean([row["mean_rank_error_vs_oracle"] for row in rows]),
            "mean_rank_error_vs_known": mean([row["mean_rank_error_vs_known"] for row in rows]),
            "mean_oja_residual_fraction": mean(
                [row["mean_oja_residual_fraction"] for row in rows]
            ),
            "p90_oja_residual_instant": mean([row["p90_oja_residual_instant"] for row in rows]),
            "mean_oja_captured_energy": mean([row["mean_oja_captured_energy"] for row in rows]),
            "mean_oracle_captured_energy": mean(
                [row["mean_oracle_captured_energy"] for row in rows]
            ),
            "mean_projector_distance_to_oracle": mean(
                [row["mean_projector_distance_to_oracle"] for row in rows]
            ),
            "mean_q_delta": mean([row["mean_q_delta"] for row in rows]),
            "oja_timing_usec_per_step": mean([row["oja_timing_usec_per_step"] for row in rows]),
            "rolling_svd_usec_per_step": mean(
                [
                    1.0e6 * oracle_timings[key] / max(1, traces[(case, row["seed"])].steps)
                    for key, row in zip(oracle_keys, rows)
                ]
            ),
        }

    stable_skip = cases.get("stable_low_rank", {}).get("skip_accuracy", 0.0)
    high_skip = cases.get("high_tail_full_ish", {}).get("skip_accuracy", 0.0)
    equal_skip = cases.get("equal_eigs_isotropic", {}).get("skip_accuracy", 0.0)
    abrupt = cases.get("abrupt_switch", {})
    high_fp = cases.get("high_tail_full_ish", {}).get("false_low_rank_positive_rate", 1.0)
    equal_fp = cases.get("equal_eigs_isotropic", {}).get("false_low_rank_positive_rate", 1.0)
    min_required_skip_accuracy = finite_min([stable_skip, high_skip, equal_skip])
    max_false_low_rank_positive = finite_max([high_fp, equal_fp])
    abrupt_refresh_recall = abrupt.get("refresh_recall", 0.0)
    passed_decision_rule = bool(
        abrupt_refresh_recall >= 0.5
        and min_required_skip_accuracy >= 0.8
        and max_false_low_rank_positive <= 0.05
    )
    refresh_fpr_mean = mean(
        [case_summary["refresh_false_positive_rate"] for case_summary in cases.values()]
    )
    rank_error_mean = mean(
        [case_summary["mean_rank_error_vs_oracle"] for case_summary in cases.values()]
    )
    score = (
        abrupt_refresh_recall
        + 0.25 * min_required_skip_accuracy
        - 2.0 * max(0.0, max_false_low_rank_positive - 0.05)
        - 0.20 * refresh_fpr_mean
        - 0.02 * rank_error_mean
    )
    return {
        "candidate": asdict(candidate),
        "candidate_key": candidate.key(),
        "cases": cases,
        "overall": {
            "passed_decision_rule": passed_decision_rule,
            "score": score,
            "abrupt_refresh_recall": abrupt_refresh_recall,
            "min_required_skip_accuracy": min_required_skip_accuracy,
            "max_false_low_rank_positive": max_false_low_rank_positive,
            "mean_refresh_false_positive_rate": refresh_fpr_mean,
            "mean_rank_error_vs_oracle": rank_error_mean,
            "mean_oja_usec_per_step": mean(
                [case_summary["oja_timing_usec_per_step"] for case_summary in cases.values()]
            ),
            "mean_rolling_svd_usec_per_step": mean(
                [case_summary["rolling_svd_usec_per_step"] for case_summary in cases.values()]
            ),
        },
    }


def rank_candidates(summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        summaries,
        key=lambda item: (
            not item["overall"]["passed_decision_rule"],
            -item["overall"]["score"],
            -item["overall"]["abrupt_refresh_recall"],
            item["overall"]["max_false_low_rank_positive"],
        ),
    )


def evaluate_candidates(
    candidates: list[Candidate],
    cases: list[str],
    seeds: list[int],
    steps: int,
    d: int,
    burn_in: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    traces = {
        (case, seed): make_trace(case, seed, steps, d)
        for case in cases
        for seed in seeds
    }
    t0 = time.perf_counter()
    oracle_cache, oracle_timings = build_oracle_cache(traces, candidates)
    oracle_build_sec = time.perf_counter() - t0
    summaries = [
        aggregate_candidate(candidate, traces, oracle_cache, oracle_timings, burn_in)
        for candidate in candidates
    ]
    diagnostics = {
        "steps": steps,
        "d": d,
        "cases": cases,
        "seeds": seeds,
        "candidate_count": len(candidates),
        "oracle_cache_entries": len(oracle_cache),
        "oracle_build_sec": oracle_build_sec,
    }
    return rank_candidates(summaries), diagnostics


def select_unique_candidates(summaries: list[dict[str, Any]], limit: int) -> list[Candidate]:
    selected: list[Candidate] = []
    seen: set[str] = set()
    for item in summaries:
        cand = Candidate(**item["candidate"])
        base_key = (
            cand.rank_threshold,
            cand.residual_threshold,
            cand.kmax,
            cand.oja_rho,
            cand.ewma_beta,
            cand.window,
        )
        if str(base_key) in seen:
            continue
        seen.add(str(base_key))
        selected.append(cand)
        if len(selected) >= limit:
            break
    return selected


def run_sweep(args: argparse.Namespace) -> dict[str, Any]:
    torch.set_num_threads(1)
    smoke = args.mode == "smoke"
    base_candidates = make_base_grid(smoke)
    base_ranked, base_diag = evaluate_candidates(
        base_candidates,
        args.cases,
        args.stage_seeds,
        args.stage_steps,
        args.d,
        args.burn_in,
    )

    top_base = select_unique_candidates(base_ranked, args.top_n_base)
    expanded_candidates = expand_refresh_grid(top_base, smoke)
    expanded_ranked, expanded_diag = evaluate_candidates(
        expanded_candidates,
        args.cases,
        args.stage_seeds,
        args.stage_steps,
        args.d,
        args.burn_in,
    )

    final_candidates = [Candidate(**item["candidate"]) for item in expanded_ranked[: args.top_n_final]]
    final_ranked, final_diag = evaluate_candidates(
        final_candidates,
        args.cases,
        args.final_seeds,
        args.final_steps,
        args.d,
        args.burn_in,
    )
    best = final_ranked[0]
    pass_count = sum(int(item["overall"]["passed_decision_rule"]) for item in final_ranked)
    decision = "propose_defaults_to_C2" if best["overall"]["passed_decision_rule"] else "no_pass"
    return {
        "config": {
            "mode": args.mode,
            "cases": args.cases,
            "stage_seeds": args.stage_seeds,
            "final_seeds": args.final_seeds,
            "stage_steps": args.stage_steps,
            "final_steps": args.final_steps,
            "d": args.d,
            "burn_in": args.burn_in,
            "top_n_base": args.top_n_base,
            "top_n_final": args.top_n_final,
            "decision_rule": {
                "abrupt_refresh_recall_min": 0.5,
                "stable_high_tail_equal_skip_accuracy_min": 0.8,
                "high_tail_equal_false_low_rank_positive_max": 0.05,
            },
        },
        "strategy": {
            "base_grid": "rank_threshold x residual_threshold x kmax x oja_rho x ewma_beta x window",
            "refresh_grid": "top base candidates expanded over refresh_current_threshold x refresh_spike x refresh_q_delta x stale_capture_gap",
            "final_rerun": "top expanded candidates rerun on final seeds",
            "online_policy_note": "policy uses Oja EWMA spectrum/residuals, current-gradient residual, Oja update drift, and recent low-rank confidence only; rolling SVD is used only for labels",
        },
        "diagnostics": {
            "base": base_diag,
            "expanded": expanded_diag,
            "final": final_diag,
        },
        "decision": decision,
        "passed_candidate_count": pass_count,
        "best": best,
        "final_ranked": final_ranked,
        "stage_top_base": base_ranked[: min(10, len(base_ranked))],
        "stage_top_expanded": expanded_ranked[: min(10, len(expanded_ranked))],
    }


def table_row_for_candidate(idx: int, item: dict[str, Any]) -> str:
    cand = item["candidate"]
    overall = item["overall"]
    return (
        f"| {idx} | {format_float(overall['score'], 3)} | "
        f"{'yes' if overall['passed_decision_rule'] else 'no'} | "
        f"{format_float(overall['abrupt_refresh_recall'])} | "
        f"{format_float(overall['min_required_skip_accuracy'])} | "
        f"{format_float(overall['max_false_low_rank_positive'])} | "
        f"{format_float(overall['mean_refresh_false_positive_rate'])} | "
        f"{cand['rank_threshold']:.2f} | {cand['residual_threshold']:.2f} | "
        f"{cand['kmax']} | {cand['oja_rho']:.3f} | {cand['ewma_beta']:.2f} | "
        f"{cand['window']} | {cand['refresh_current_threshold']:.2f} | "
        f"{cand['refresh_spike']:.1f} | {cand['refresh_q_delta']:.2f} | "
        f"{cand['stale_capture_gap']:.2f} |"
    )


def write_summary(path: Path, payload: dict[str, Any]) -> None:
    best = payload["best"]
    overall = best["overall"]
    cand = best["candidate"]
    cases = best["cases"]
    lines: list[str] = []
    lines.append("# Oja Rank Diagnostic Threshold Sweep")
    lines.append("")
    lines.append("## Decision")
    lines.append("")
    if payload["decision"] == "propose_defaults_to_C2":
        lines.append(
            "Decision rule passed. Propose this threshold family to C2 as a toy-calibrated diagnostic default, not as optimizer convergence evidence."
        )
    else:
        lines.append(
            "Decision rule did not pass. Do not propose defaults to C2; report the least-bad threshold family below."
        )
    lines.append("")
    lines.append(
        "Best thresholds: "
        f"energy `{cand['rank_threshold']:.2f}`, residual `{cand['residual_threshold']:.2f}`, "
        f"kmax `{cand['kmax']}`, Oja rho `{cand['oja_rho']:.3f}`, EWMA beta `{cand['ewma_beta']:.2f}`, "
        f"window `{cand['window']}`, refresh current residual `{cand['refresh_current_threshold']:.2f}`, "
        f"refresh spike `{cand['refresh_spike']:.1f}`, refresh q-delta `{cand['refresh_q_delta']:.2f}`, "
        f"stale capture gap `{cand['stale_capture_gap']:.2f}`."
    )
    lines.append("")
    lines.append(
        f"Best decision metrics: abrupt refresh recall `{format_float(overall['abrupt_refresh_recall'])}`, "
        f"minimum stable/high-tail/equal skip accuracy `{format_float(overall['min_required_skip_accuracy'])}`, "
        f"maximum high-tail/equal false low-rank positives `{format_float(overall['max_false_low_rank_positive'])}`."
    )
    lines.append("")
    lines.append(
        f"Cost: Oja diagnostic `{format_float(overall['mean_oja_usec_per_step'], 2)}` us/step; "
        f"cached rolling-SVD oracle `{format_float(overall['mean_rolling_svd_usec_per_step'], 2)}` us/step."
    )
    lines.append("")
    lines.append("## Best Candidate By Case")
    lines.append("")
    lines.append(
        "| Case | Skip acc | False low-rank positive | Refresh recall | Refresh FPR | Event lag | Rank err vs oracle | Oja captured | Oracle captured |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for case in payload["config"]["cases"]:
        c = cases[case]
        lines.append(
            f"| `{case}` | {format_float(c['skip_accuracy'])} | "
            f"{format_float(c['false_low_rank_positive_rate'])} | "
            f"{format_float(c['refresh_recall'])} | "
            f"{format_float(c['refresh_false_positive_rate'])} | "
            f"{format_float(c['first_refresh_lag_after_event'])} | "
            f"{format_float(c['mean_rank_error_vs_oracle'])} | "
            f"{format_float(c['mean_oja_captured_energy'])} | "
            f"{format_float(c['mean_oracle_captured_energy'])} |"
        )
    lines.append("")
    lines.append("## Final Candidate Ranking")
    lines.append("")
    lines.append(
        "| # | Score | Pass | Abrupt recall | Min skip acc | Max false low-rank | Refresh FPR | Energy | Residual | kmax | rho | beta | window | Cur resid | Spike | q-delta | Stale gap |"
    )
    lines.append("| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for idx, item in enumerate(payload["final_ranked"][:10], start=1):
        lines.append(table_row_for_candidate(idx, item))
    lines.append("")
    lines.append("## Strategy")
    lines.append("")
    lines.append(
        "The full Cartesian sweep was intentionally avoided. The staged grid first swept energy/residual thresholds, kmax, Oja rho, EWMA beta, and rolling-label window on seed 0, then expanded the best base families over refresh thresholds and stale-label capture gap, and finally reran the top candidates on seeds 0, 1, and 2."
    )
    lines.append("")
    lines.append(
        "Oja-policy decisions used only the Oja coefficient/residual EWMA, current-gradient residual, Oja update drift, and a recent low-rank-confidence memory. Rolling SVD supplied only oracle skip/refresh labels and rank-error measurements."
    )
    lines.append("")
    lines.append("## Limitations")
    lines.append("")
    lines.append("- Synthetic coordinate-aligned Gaussian streams only; no neural-network gradients or training losses.")
    lines.append("- Calibration optimizes against a rolling-SVD toy oracle, so label definitions affect the conclusion.")
    lines.append("- Timing is Python CPU wall time for relative probe cost, not a fused optimizer benchmark.")
    lines.append("- Passing this gate, if it passes, supports only a diagnostic default for further C2 testing.")
    path.write_text("\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["smoke", "main"], default="main")
    parser.add_argument("--cases", nargs="+", default=ALL_CASES, choices=ALL_CASES)
    parser.add_argument("--stage-seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--final-seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--stage-steps", type=int, default=240)
    parser.add_argument("--final-steps", type=int, default=600)
    parser.add_argument("--burn-in", type=int, default=80)
    parser.add_argument("--d", type=int, default=64)
    parser.add_argument("--top-n-base", type=int, default=4)
    parser.add_argument("--top-n-final", type=int, default=8)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    payload = run_sweep(args)
    payload["wall_clock_sec"] = time.perf_counter() - t0
    args.results.write_text(json.dumps(payload, indent=2) + "\n")
    write_summary(args.summary, payload)
    print(
        json.dumps(
            {
                "decision": payload["decision"],
                "passed_candidate_count": payload["passed_candidate_count"],
                "best_candidate": payload["best"]["candidate"],
                "best_overall": payload["best"]["overall"],
                "wall_clock_sec": payload["wall_clock_sec"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
