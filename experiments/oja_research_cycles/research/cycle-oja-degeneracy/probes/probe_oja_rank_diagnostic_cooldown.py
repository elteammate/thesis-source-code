#!/usr/bin/env python3
"""Refresh-budget/cooldown ablation for the best Oja rank diagnostic family.

The online policy uses only Oja state, current gradients, and its own recent
trigger/refresh history. Rolling-SVD windows are used only for oracle labels.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from collections import deque
from dataclasses import asdict, dataclass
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
DEFAULT_RESULTS = DEFAULT_OUTPUT_DIR / "probe_oja_rank_diagnostic_cooldown_results.json"
DEFAULT_SUMMARY = DEFAULT_OUTPUT_DIR / "probe_oja_rank_diagnostic_cooldown_summary.md"


@dataclass(frozen=True)
class BaseThresholds:
    rank_threshold: float = 0.85
    residual_threshold: float = 0.40
    kmax: int = 8
    oja_rho: float = 0.04
    ewma_beta: float = 0.95
    window: int = 64
    refresh_current_threshold: float = 0.30
    refresh_spike: float = 1.2
    refresh_q_delta: float = 0.08
    stale_capture_gap: float = 0.10


@dataclass(frozen=True)
class Policy:
    cooldown_steps: int
    max_refreshes_per_100: int
    consecutive_votes: int
    require_residual_qdelta: bool
    stable_suppression_window: int
    stable_suppression_residual: float
    stable_suppression_min_good: int

    def key(self) -> str:
        conj = "rq" if self.require_residual_qdelta else "any"
        suppress = (
            "nosup"
            if self.stable_suppression_window <= 0
            else f"sup{self.stable_suppression_window}x{self.stable_suppression_min_good}"
        )
        return (
            f"cd{self.cooldown_steps}_b{self.max_refreshes_per_100}_"
            f"v{self.consecutive_votes}_{conj}_{suppress}"
        )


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
    base: BaseThresholds,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, float]]:
    cache: dict[str, list[dict[str, Any]]] = {}
    timings: dict[str, float] = {}
    for (case, seed), trace in traces.items():
        key = oracle_cache_key(case, seed, base.window, base.kmax, base.rank_threshold)
        rows: list[dict[str, Any]] = []
        buffer: list[Tensor] = []
        elapsed = 0.0
        for g in trace.gradients:
            buffer.append(g)
            if len(buffer) > base.window:
                buffer = buffer[-base.window:]
            t0 = time.perf_counter()
            rows.append(rolling_svd(buffer, base.rank_threshold, base.kmax))
            elapsed += time.perf_counter() - t0
        cache[key] = rows
        timings[key] = elapsed
    return cache, timings


def make_policy_grid(mode: str) -> list[Policy]:
    if mode == "smoke":
        policies = [
            Policy(0, 100, 1, False, 0, 0.25, 0),
            Policy(8, 20, 2, True, 16, 0.22, 12),
        ]
    else:
        cooldowns = [0, 4, 8, 12, 16]
        budgets = [12, 16, 20, 30, 100]
        consecutive_votes = [1, 2]
        conjunctions = [False, True]
        suppressions = [
            (0, 0.25, 0),
            (8, 0.18, 6),
            (16, 0.20, 12),
            (32, 0.22, 24),
        ]
        policies = [
            Policy(cooldown, budget, votes, conjunction, sw, sr, sg)
            for cooldown, budget, votes, conjunction, (sw, sr, sg) in itertools.product(
                cooldowns, budgets, consecutive_votes, conjunctions, suppressions
            )
        ]
    return list({policy.key(): policy for policy in policies}.values())


def run_policy_case(
    policy: Policy,
    trace: Trace,
    oracle_rows: list[dict[str, Any]],
    base: BaseThresholds,
    burn_in: int,
) -> dict[str, Any]:
    state = OjaDiagnosticState.make(trace.d, base.kmax, trace.seed, base.ewma_beta, base.oja_rho)
    warm_start = max(base.window, burn_in)
    event_step = trace.steps // 2 if trace.case == "abrupt_switch" else None
    first_refresh_after_event: int | None = None
    prev_residual_frac: float | None = None
    last_low_rank_confident_step: int | None = None
    refresh_memory = max(4, base.window)
    vote_streak = 0
    last_refresh_step = -10**9
    refresh_steps: deque[int] = deque()
    recent_good_capture: deque[bool] = deque(maxlen=max(1, policy.stable_suppression_window))

    rows: list[dict[str, Any]] = []
    timing_oja = 0.0
    for step, g in enumerate(trace.gradients):
        warm = step >= warm_start
        oracle = oracle_rows[step]

        t0 = time.perf_counter()
        diag = state.diagnostics_before_update(
            g,
            base.rank_threshold,
            base.residual_threshold,
            eigengap_threshold=1.5,
            warm=warm,
        )
        explained_ok = bool(diag["explained"] >= base.rank_threshold)
        residual_ok = bool(diag["residual_frac"] <= base.residual_threshold)
        rank_ok = bool(diag["rank90"] <= base.kmax)
        low_rank_confident = bool(warm and explained_ok and residual_ok and rank_ok)
        if low_rank_confident:
            last_low_rank_confident_step = step

        residual_jump = False
        if prev_residual_frac is not None and warm:
            residual_jump = bool(
                diag["residual_inst"]
                >= max(base.refresh_current_threshold, base.refresh_spike * prev_residual_frac)
            )
        q_delta = state.update(g, diag["coeff"])
        timing_oja += time.perf_counter() - t0

        residual_vote = bool(diag["residual_inst"] >= base.refresh_current_threshold or residual_jump)
        q_delta_vote = bool(q_delta >= base.refresh_q_delta)
        if policy.require_residual_qdelta:
            trigger_vote = bool(residual_vote and q_delta_vote)
        else:
            trigger_vote = bool(residual_vote or q_delta_vote)

        current_good_capture = bool(warm and low_rank_confident and diag["residual_inst"] <= policy.stable_suppression_residual)
        if warm and policy.stable_suppression_window > 0:
            recent_good_capture.append(current_good_capture)
        stable_suppression = bool(
            warm
            and policy.stable_suppression_window > 0
            and len(recent_good_capture) == policy.stable_suppression_window
            and sum(int(x) for x in recent_good_capture) >= policy.stable_suppression_min_good
            and not residual_jump
        )

        recent_low_rank_confident = bool(
            last_low_rank_confident_step is not None
            and step - last_low_rank_confident_step <= refresh_memory
        )
        raw_refresh_vote = bool(warm and recent_low_rank_confident and trigger_vote and not stable_suppression)
        if raw_refresh_vote:
            vote_streak += 1
        else:
            vote_streak = 0

        while refresh_steps and step - refresh_steps[0] >= 100:
            refresh_steps.popleft()
        cooldown_ok = bool(step - last_refresh_step > policy.cooldown_steps)
        budget_ok = bool(len(refresh_steps) < policy.max_refreshes_per_100)
        oja_refresh = bool(
            raw_refresh_vote
            and vote_streak >= policy.consecutive_votes
            and cooldown_ok
            and budget_ok
        )
        if oja_refresh:
            last_refresh_step = step
            refresh_steps.append(step)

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
            and oracle["residual_at_kmax"] <= base.residual_threshold
        )
        oracle_skip = bool(warm and not oracle_use)
        oracle_refresh = bool(
            warm
            and oracle_use
            and diag["residual_inst"] > base.residual_threshold
            and (oracle_captured - oja_captured) > base.stale_capture_gap
        )
        known = known_rank(trace.case, step, trace.steps, trace.d, base.rank_threshold, base.kmax)
        use_low_rank = bool(low_rank_confident)
        prev_residual_frac = float(diag["residual_frac"])
        rows.append(
            {
                "warm": warm,
                "known_rank_capped": known,
                "oja_rank90": int(diag["rank90"]),
                "oracle_rank90_capped": int(oracle["rank90_capped"]),
                "false_low_rank_positive": bool(use_low_rank and known > base.kmax),
                "oracle_skip_low_rank": oracle_skip,
                "oja_policy_skip_low_rank": bool(warm and not use_low_rank),
                "oracle_refresh_needed": oracle_refresh,
                "oja_policy_refresh": oja_refresh,
                "raw_refresh_vote": raw_refresh_vote,
                "stable_suppression": stable_suppression,
                "budget_blocked": bool(raw_refresh_vote and not budget_ok),
                "cooldown_blocked": bool(raw_refresh_vote and not cooldown_ok),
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
        "raw_refresh_vote_rate": mean([r["raw_refresh_vote"] for r in warm_rows]),
        "oracle_refresh_rate": mean([r["oracle_refresh_needed"] for r in warm_rows]),
        "stable_suppression_rate": mean([r["stable_suppression"] for r in warm_rows]),
        "budget_block_rate": mean([r["budget_blocked"] for r in warm_rows]),
        "cooldown_block_rate": mean([r["cooldown_blocked"] for r in warm_rows]),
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


def aggregate_policy(
    policy: Policy,
    traces: dict[tuple[str, int], Trace],
    oracle_cache: dict[str, list[dict[str, Any]]],
    oracle_timings: dict[str, float],
    base: BaseThresholds,
    burn_in: int,
) -> dict[str, Any]:
    case_seed_summaries: list[dict[str, Any]] = []
    for trace in traces.values():
        key = oracle_cache_key(trace.case, trace.seed, base.window, base.kmax, base.rank_threshold)
        case_seed_summaries.append(run_policy_case(policy, trace, oracle_cache[key], base, burn_in))

    by_case: dict[str, list[dict[str, Any]]] = {}
    for row in case_seed_summaries:
        by_case.setdefault(row["case"], []).append(row)

    cases: dict[str, dict[str, Any]] = {}
    for case, rows in by_case.items():
        oracle_keys = [
            oracle_cache_key(case, row["seed"], base.window, base.kmax, base.rank_threshold)
            for row in rows
        ]
        cases[case] = {
            "seeds": [row["seed"] for row in rows],
            "skip_accuracy": mean([row["skip_accuracy"] for row in rows]),
            "skip_false_positive_rate": mean([row["skip_false_positive_rate"] for row in rows]),
            "false_low_rank_positive_rate": mean([row["false_low_rank_positive_rate"] for row in rows]),
            "refresh_recall": mean([row["refresh_recall"] for row in rows]),
            "refresh_false_positive_rate": mean([row["refresh_false_positive_rate"] for row in rows]),
            "refresh_precision": mean([row["refresh_precision"] for row in rows]),
            "refresh_rate": mean([row["refresh_rate"] for row in rows]),
            "raw_refresh_vote_rate": mean([row["raw_refresh_vote_rate"] for row in rows]),
            "oracle_refresh_rate": mean([row["oracle_refresh_rate"] for row in rows]),
            "stable_suppression_rate": mean([row["stable_suppression_rate"] for row in rows]),
            "budget_block_rate": mean([row["budget_block_rate"] for row in rows]),
            "cooldown_block_rate": mean([row["cooldown_block_rate"] for row in rows]),
            "first_refresh_lag_after_event": mean_or_none(
                [row["first_refresh_lag_after_event"] for row in rows]
            ),
            "mean_rank_error_vs_oracle": mean([row["mean_rank_error_vs_oracle"] for row in rows]),
            "mean_rank_error_vs_known": mean([row["mean_rank_error_vs_known"] for row in rows]),
            "mean_oja_residual_fraction": mean([row["mean_oja_residual_fraction"] for row in rows]),
            "p90_oja_residual_instant": mean([row["p90_oja_residual_instant"] for row in rows]),
            "mean_oja_captured_energy": mean([row["mean_oja_captured_energy"] for row in rows]),
            "mean_oracle_captured_energy": mean([row["mean_oracle_captured_energy"] for row in rows]),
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
    max_refresh_fpr = finite_max(
        [case_summary["refresh_false_positive_rate"] for case_summary in cases.values()]
    )
    mean_refresh_fpr = mean(
        [case_summary["refresh_false_positive_rate"] for case_summary in cases.values()]
    )
    rank_error_mean = mean(
        [case_summary["mean_rank_error_vs_oracle"] for case_summary in cases.values()]
    )
    passed_decision_rule = bool(
        max_refresh_fpr <= 0.15
        and abrupt_refresh_recall >= 0.8
        and min_required_skip_accuracy >= 0.8
        and max_false_low_rank_positive <= 0.05
    )
    score = (
        abrupt_refresh_recall
        + 0.25 * min_required_skip_accuracy
        - 1.5 * max(0.0, max_refresh_fpr - 0.15)
        - 0.75 * mean_refresh_fpr
        - 2.0 * max(0.0, max_false_low_rank_positive - 0.05)
        - 0.02 * rank_error_mean
    )
    return {
        "policy": asdict(policy),
        "policy_key": policy.key(),
        "cases": cases,
        "overall": {
            "passed_decision_rule": passed_decision_rule,
            "score": score,
            "abrupt_refresh_recall": abrupt_refresh_recall,
            "abrupt_event_lag": abrupt.get("first_refresh_lag_after_event"),
            "min_required_skip_accuracy": min_required_skip_accuracy,
            "max_false_low_rank_positive": max_false_low_rank_positive,
            "max_refresh_false_positive_rate": max_refresh_fpr,
            "mean_refresh_false_positive_rate": mean_refresh_fpr,
            "mean_rank_error_vs_oracle": rank_error_mean,
            "mean_oja_usec_per_step": mean(
                [case_summary["oja_timing_usec_per_step"] for case_summary in cases.values()]
            ),
            "mean_rolling_svd_usec_per_step": mean(
                [case_summary["rolling_svd_usec_per_step"] for case_summary in cases.values()]
            ),
        },
    }


def rank_policies(summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        summaries,
        key=lambda item: (
            not item["overall"]["passed_decision_rule"],
            -item["overall"]["score"],
            item["overall"]["max_refresh_false_positive_rate"],
            -item["overall"]["abrupt_refresh_recall"],
        ),
    )


def evaluate_policies(
    policies: list[Policy],
    cases: list[str],
    seeds: list[int],
    steps: int,
    d: int,
    burn_in: int,
    base: BaseThresholds,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    traces = {
        (case, seed): make_trace(case, seed, steps, d)
        for case in cases
        for seed in seeds
    }
    t0 = time.perf_counter()
    oracle_cache, oracle_timings = build_oracle_cache(traces, base)
    oracle_build_sec = time.perf_counter() - t0
    summaries = [
        aggregate_policy(policy, traces, oracle_cache, oracle_timings, base, burn_in)
        for policy in policies
    ]
    diagnostics = {
        "steps": steps,
        "d": d,
        "cases": cases,
        "seeds": seeds,
        "policy_count": len(policies),
        "oracle_cache_entries": len(oracle_cache),
        "oracle_build_sec": oracle_build_sec,
    }
    return rank_policies(summaries), diagnostics


def select_final_policies(stage_ranked: list[dict[str, Any]], limit: int) -> list[Policy]:
    selected: list[Policy] = []
    seen: set[str] = set()
    required_keys = {
        Policy(0, 100, 1, False, 0, 0.25, 0).key(),
        Policy(8, 20, 2, False, 0, 0.25, 0).key(),
        Policy(8, 20, 2, True, 0, 0.25, 0).key(),
        Policy(8, 20, 2, True, 16, 0.20, 12).key(),
    }
    for item in stage_ranked:
        policy = Policy(**item["policy"])
        if policy.key() in seen:
            continue
        if len(selected) < limit or policy.key() in required_keys:
            selected.append(policy)
            seen.add(policy.key())
        if len(selected) >= limit and required_keys.issubset(seen):
            break
    return selected[: max(limit, len(selected))]


def run_sweep(args: argparse.Namespace) -> dict[str, Any]:
    torch.set_num_threads(1)
    base = BaseThresholds()
    policies = make_policy_grid(args.mode)
    stage_ranked, stage_diag = evaluate_policies(
        policies,
        args.cases,
        args.stage_seeds,
        args.stage_steps,
        args.d,
        args.burn_in,
        base,
    )
    final_policies = select_final_policies(stage_ranked, args.top_n_final)
    final_ranked, final_diag = evaluate_policies(
        final_policies,
        args.cases,
        args.final_seeds,
        args.final_steps,
        args.d,
        args.burn_in,
        base,
    )
    best = final_ranked[0]
    pass_count = sum(int(item["overall"]["passed_decision_rule"]) for item in final_ranked)
    decision = "propose_defaults" if best["overall"]["passed_decision_rule"] else "no_pass"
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
            "top_n_final": args.top_n_final,
            "base_thresholds": asdict(base),
            "decision_rule": {
                "max_refresh_false_positive_rate_max": 0.15,
                "abrupt_refresh_recall_min": 0.8,
                "stable_high_tail_equal_skip_accuracy_min": 0.8,
                "high_tail_equal_false_low_rank_positive_max": 0.05,
            },
        },
        "strategy": {
            "stage_grid": "cooldown_steps x max_refreshes_per_100 x consecutive_votes x trigger conjunction x stable-good-capture suppression",
            "final_rerun": "top staged policies rerun on final seeds",
            "online_policy_note": "refresh gating uses Oja residuals, current-gradient residual, q-delta, low-rank confidence, and policy history only; rolling SVD is evaluation-only",
        },
        "diagnostics": {"stage": stage_diag, "final": final_diag},
        "decision": decision,
        "passed_policy_count": pass_count,
        "best": best,
        "final_ranked": final_ranked,
        "stage_top": stage_ranked[: min(20, len(stage_ranked))],
    }


def table_row_for_policy(idx: int, item: dict[str, Any]) -> str:
    policy = item["policy"]
    overall = item["overall"]
    return (
        f"| {idx} | {format_float(overall['score'], 3)} | "
        f"{'yes' if overall['passed_decision_rule'] else 'no'} | "
        f"{format_float(overall['abrupt_refresh_recall'])} | "
        f"{format_float(overall['abrupt_event_lag'])} | "
        f"{format_float(overall['max_refresh_false_positive_rate'])} | "
        f"{format_float(overall['mean_refresh_false_positive_rate'])} | "
        f"{format_float(overall['min_required_skip_accuracy'])} | "
        f"{format_float(overall['max_false_low_rank_positive'])} | "
        f"{policy['cooldown_steps']} | {policy['max_refreshes_per_100']} | "
        f"{policy['consecutive_votes']} | {str(policy['require_residual_qdelta']).lower()} | "
        f"{policy['stable_suppression_window']} | {policy['stable_suppression_residual']:.2f} | "
        f"{policy['stable_suppression_min_good']} |"
    )


def write_summary(path: Path, payload: dict[str, Any]) -> None:
    best = payload["best"]
    overall = best["overall"]
    policy = best["policy"]
    cases = best["cases"]
    base = payload["config"]["base_thresholds"]
    lines: list[str] = []
    lines.append("# Oja Rank Diagnostic Cooldown/Budget Sweep")
    lines.append("")
    lines.append("## Decision")
    lines.append("")
    if payload["decision"] == "propose_defaults":
        lines.append(
            "Decision rule passed. Propose the refresh-gated policy below as a toy-calibrated default for the best threshold family."
        )
    else:
        lines.append(
            "Decision rule did not pass. Do not propose refresh defaults; the least-bad policy family is reported below."
        )
    lines.append("")
    lines.append(
        "Base thresholds held fixed at "
        f"energy `{base['rank_threshold']:.2f}`, residual `{base['residual_threshold']:.2f}`, "
        f"kmax `{base['kmax']}`, Oja rho `{base['oja_rho']:.3f}`, beta `{base['ewma_beta']:.2f}`, "
        f"window `{base['window']}`, current residual `{base['refresh_current_threshold']:.2f}`, "
        f"spike `{base['refresh_spike']:.1f}`, q-delta `{base['refresh_q_delta']:.2f}`, "
        f"stale gap `{base['stale_capture_gap']:.2f}`."
    )
    lines.append("")
    lines.append(
        "Best policy: "
        f"cooldown `{policy['cooldown_steps']}`, max refreshes/100 `{policy['max_refreshes_per_100']}`, "
        f"consecutive votes `{policy['consecutive_votes']}`, residual+qdelta conjunction "
        f"`{str(policy['require_residual_qdelta']).lower()}`, stable suppression window "
        f"`{policy['stable_suppression_window']}`, suppression residual `{policy['stable_suppression_residual']:.2f}`, "
        f"suppression min-good `{policy['stable_suppression_min_good']}`."
    )
    lines.append("")
    lines.append(
        f"Best decision metrics: max refresh FPR `{format_float(overall['max_refresh_false_positive_rate'])}`, "
        f"abrupt recall `{format_float(overall['abrupt_refresh_recall'])}`, event lag "
        f"`{format_float(overall['abrupt_event_lag'])}`, min stable/high-tail/equal skip accuracy "
        f"`{format_float(overall['min_required_skip_accuracy'])}`, max false low-rank positives "
        f"`{format_float(overall['max_false_low_rank_positive'])}`."
    )
    lines.append("")
    lines.append(
        f"Cost: Oja policy `{format_float(overall['mean_oja_usec_per_step'], 2)}` us/step; "
        f"cached rolling-SVD oracle `{format_float(overall['mean_rolling_svd_usec_per_step'], 2)}` us/step."
    )
    lines.append("")
    lines.append("## Best Policy By Case")
    lines.append("")
    lines.append(
        "| Case | Skip acc | False low-rank positive | Refresh recall | Refresh FPR | Event lag | Refresh rate | Raw vote rate | Rank err vs oracle | Oja captured | Oracle captured |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for case in payload["config"]["cases"]:
        c = cases[case]
        lines.append(
            f"| `{case}` | {format_float(c['skip_accuracy'])} | "
            f"{format_float(c['false_low_rank_positive_rate'])} | "
            f"{format_float(c['refresh_recall'])} | "
            f"{format_float(c['refresh_false_positive_rate'])} | "
            f"{format_float(c['first_refresh_lag_after_event'])} | "
            f"{format_float(c['refresh_rate'])} | "
            f"{format_float(c['raw_refresh_vote_rate'])} | "
            f"{format_float(c['mean_rank_error_vs_oracle'])} | "
            f"{format_float(c['mean_oja_captured_energy'])} | "
            f"{format_float(c['mean_oracle_captured_energy'])} |"
        )
    lines.append("")
    lines.append("## Final Policy Ranking")
    lines.append("")
    lines.append(
        "| # | Score | Pass | Abrupt recall | Lag | Max FPR | Mean FPR | Min skip | Max false low-rank | Cooldown | Budget/100 | Votes | Resid+qdelta | Supp win | Supp resid | Supp good |"
    )
    lines.append("| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |")
    for idx, item in enumerate(payload["final_ranked"][:12], start=1):
        lines.append(table_row_for_policy(idx, item))
    lines.append("")
    lines.append("## Strategy")
    lines.append("")
    lines.append(
        "The sweep kept the previous best threshold family fixed and ablated only the online refresh gate. The compact grid covered cooldown windows, rolling max refreshes per 100 steps, one- versus two-vote confirmation, any-signal versus residual+q-delta conjunction, and stable-low-rank suppression after recent good current-gradient capture."
    )
    lines.append("")
    lines.append(
        "Rolling SVD supplied skip/refresh labels and rank-error measurements only. The online policy used Oja EWMA spectrum/residuals, current-gradient residual, Oja projector drift, low-rank confidence, and the policy's own trigger/refresh history."
    )
    lines.append("")
    lines.append("## Limitations")
    lines.append("")
    lines.append("- Synthetic coordinate-aligned Gaussian streams only; no neural-network gradients or losses.")
    lines.append("- Refresh FPR/recall are per-step against a rolling-SVD toy oracle; event-level usefulness may differ.")
    lines.append("- The policy does not simulate downstream basis refresh/reset effects after a trigger.")
    lines.append("- Timing is Python CPU wall time, not fused optimizer overhead.")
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
    parser.add_argument("--top-n-final", type=int, default=16)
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
                "passed_policy_count": payload["passed_policy_count"],
                "best_policy": payload["best"]["policy"],
                "best_overall": payload["best"]["overall"],
                "wall_clock_sec": payload["wall_clock_sec"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
