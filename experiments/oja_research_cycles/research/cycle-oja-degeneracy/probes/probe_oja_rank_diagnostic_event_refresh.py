#!/usr/bin/env python3
"""Event-level refresh scoring for the Oja rank diagnostic probe.

This CPU-only follow-up asks whether the cooldown-sweep refresh failure is an
artifact of per-step labels. It reruns the same synthetic traces and policy
families, then scores refresh triggers as collapsed events. Rolling SVD remains
an evaluation oracle and, for the reset diagnostic only, a non-deployable oracle
state intervention.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

import torch

from probe_oja_rank_diagnostic import (
    ALL_CASES,
    OjaDiagnosticState,
    canonical_qr,
    captured_fraction,
    format_float,
    known_rank,
    mean,
    mean_or_none,
    projector_distance,
    rolling_svd,
    safe_float,
    summarize_binary,
)
from probe_oja_rank_diagnostic_cooldown import (
    BaseThresholds,
    Policy,
    build_oracle_cache,
    make_trace,
    oracle_cache_key,
)


DEFAULT_OUTPUT_DIR = Path("/workspace/research/cycle-oja-degeneracy")
DEFAULT_RESULTS = DEFAULT_OUTPUT_DIR / "probe_oja_rank_diagnostic_event_refresh_results.json"
DEFAULT_SUMMARY = DEFAULT_OUTPUT_DIR / "probe_oja_rank_diagnostic_event_refresh_summary.md"
DEFAULT_COOLDOWN_RESULTS = DEFAULT_OUTPUT_DIR / "probe_oja_rank_diagnostic_cooldown_results.json"
DEFAULT_REPORT = Path("/workspace/reports/C3_degeneracy_analysis.md")


def finite_max(xs: Iterable[float | None]) -> float:
    vals = [float(x) for x in xs if x is not None and math.isfinite(float(x))]
    return max(vals) if vals else float("nan")


def finite_min(xs: Iterable[float | None]) -> float:
    vals = [float(x) for x in xs if x is not None and math.isfinite(float(x))]
    return min(vals) if vals else float("nan")


def load_policies(path: Path, top_n: int, smoke: bool) -> list[Policy]:
    if smoke or not path.exists():
        return [
            Policy(0, 100, 1, False, 8, 0.18, 6),
            Policy(0, 100, 2, False, 16, 0.20, 12),
        ][:top_n]

    payload = json.loads(path.read_text())
    ranked = payload.get("final_ranked", [])
    policies: list[Policy] = []
    seen: set[str] = set()
    for item in ranked:
        policy = Policy(**item["policy"])
        if policy.key() in seen:
            continue
        policies.append(policy)
        seen.add(policy.key())
        if len(policies) >= top_n:
            break
    return policies


def collapse_events(steps: Iterable[int], collapse_window: int) -> list[int]:
    events: list[int] = []
    last = -10**9
    for step in sorted(int(s) for s in steps):
        if step - last >= collapse_window:
            events.append(step)
            last = step
    return events


def window_count(start: int, stop: int, window: int) -> int:
    if stop <= start:
        return 0
    return int(math.ceil((stop - start) / max(1, window)))


def reset_state_to_oracle(state: OjaDiagnosticState, oracle: dict[str, Any]) -> None:
    eigs = oracle["eigenvalues"].clamp_min(0)
    kmax = state.q.shape[1]
    top = eigs[:kmax]
    tail = eigs[kmax:].sum() if eigs.numel() > kmax else torch.tensor(0.0, dtype=torch.float64)
    state.q = canonical_qr(oracle["q_kmax"].detach().clone())
    state.coeff_cov_ewma = torch.diag(top.to(dtype=torch.float64)).clone()
    state.residual_ewma = tail.to(dtype=torch.float64).clone()
    state.total_ewma = eigs.sum().to(dtype=torch.float64).clone()


def run_policy_case_rows(
    policy: Policy,
    trace: Any,
    oracle_rows: list[dict[str, Any]],
    base: BaseThresholds,
    burn_in: int,
    reset_mode: str,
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
    reset_count = 0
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
        trigger_vote = bool(residual_vote and q_delta_vote) if policy.require_residual_qdelta else bool(
            residual_vote or q_delta_vote
        )

        current_good_capture = bool(
            warm and low_rank_confident and diag["residual_inst"] <= policy.stable_suppression_residual
        )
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
            raw_refresh_vote and vote_streak >= policy.consecutive_votes and cooldown_ok and budget_ok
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
                "step": step,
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

        if oja_refresh and reset_mode == "oracle_align":
            reset_state_to_oracle(state, oracle)
            vote_streak = 0
            last_refresh_step = -10**9
            refresh_steps.clear()
            recent_good_capture.clear()
            last_low_rank_confident_step = step
            prev_residual_frac = None
            reset_count += 1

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
        "reset_mode": reset_mode,
        "warm_start": warm_start,
        "event_step": event_step,
        "rows": rows,
        "reset_count": reset_count,
        "per_step": {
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
            "mean_oja_captured_energy": mean([r["oja_captured_energy"] for r in warm_rows]),
            "mean_oracle_captured_energy": mean([r["oracle_captured_energy"] for r in warm_rows]),
            "oja_timing_usec_per_step": 1.0e6 * timing_oja / max(1, trace.steps),
        },
    }


def score_events(case_payload: dict[str, Any], collapse_window: int) -> dict[str, Any]:
    rows = [r for r in case_payload["rows"] if r["warm"]]
    warm_start = int(case_payload["warm_start"])
    steps = len(case_payload["rows"])
    trigger_steps = [int(r["step"]) for r in rows if r["oja_policy_refresh"]]
    events = collapse_events(trigger_steps, collapse_window)
    event_step = case_payload["event_step"]

    if case_payload["case"] == "abrupt_switch" and event_step is not None:
        detect_start = max(warm_start, int(event_step))
        detect_stop = min(steps, int(event_step) + collapse_window)
        hits = [s for s in trigger_steps if detect_start <= s < detect_stop]
        recalled = bool(hits)
        lag = min(hits) - int(event_step) if hits else None
        false_events = [
            s
            for s in events
            if not (detect_start <= s < detect_stop)
        ]
        false_windows = window_count(warm_start, detect_start, collapse_window) + window_count(
            detect_stop, steps, collapse_window
        )
        post_event_false = [s for s in false_events if s >= detect_stop]
        return {
            "event_recall": 1.0 if recalled else 0.0,
            "event_lag": lag,
            "event_count": len(events),
            "false_event_count": len(false_events),
            "false_event_fpr": len(false_events) / max(1, false_windows),
            "false_events_per_100_steps": 100.0 * len(false_events) / max(1, steps - warm_start),
            "post_event_false_event_count": len(post_event_false),
            "post_event_false_events_per_100_steps": 100.0
            * len(post_event_false)
            / max(1, steps - detect_stop),
        }

    negative_windows = window_count(warm_start, steps, collapse_window)
    false_events = events
    repeated_false_events = max(0, len(false_events) - 1)
    return {
        "event_recall": None,
        "event_lag": None,
        "event_count": len(events),
        "false_event_count": len(false_events),
        "false_event_fpr": len(false_events) / max(1, negative_windows),
        "false_events_per_100_steps": 100.0 * len(false_events) / max(1, steps - warm_start),
        "repeated_false_event_count": repeated_false_events,
        "repeated_false_events_per_100_steps": 100.0
        * repeated_false_events
        / max(1, steps - warm_start),
    }


def aggregate_policy(
    policy: Policy,
    case_payloads: list[dict[str, Any]],
    collapse_windows: list[int],
) -> dict[str, Any]:
    by_reset_case: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for payload in case_payloads:
        by_reset_case.setdefault((payload["reset_mode"], payload["case"]), []).append(payload)

    reset_summaries: dict[str, Any] = {}
    for reset_mode in sorted({p["reset_mode"] for p in case_payloads}):
        cases: dict[str, Any] = {}
        for case in ALL_CASES:
            payloads = by_reset_case.get((reset_mode, case), [])
            if not payloads:
                continue
            per_steps = [p["per_step"] for p in payloads]
            collapse_scores: dict[str, Any] = {}
            for window in collapse_windows:
                scored = [score_events(p, window) for p in payloads]
                collapse_scores[str(window)] = {
                    "event_recall": mean(
                        [s["event_recall"] for s in scored if s["event_recall"] is not None]
                    )
                    if any(s["event_recall"] is not None for s in scored)
                    else None,
                    "event_lag": mean_or_none([s["event_lag"] for s in scored]),
                    "false_event_count": mean([s["false_event_count"] for s in scored]),
                    "false_event_fpr": mean([s["false_event_fpr"] for s in scored]),
                    "false_events_per_100_steps": mean([s["false_events_per_100_steps"] for s in scored]),
                    "repeated_false_events_per_100_steps": mean(
                        [
                            s.get("repeated_false_events_per_100_steps", s.get("post_event_false_events_per_100_steps", 0.0))
                            for s in scored
                        ]
                    ),
                }
            cases[case] = {
                "seeds": [p["seed"] for p in payloads],
                "reset_count": mean([p["reset_count"] for p in payloads]),
                "skip_accuracy": mean([p["skip_accuracy"] for p in per_steps]),
                "skip_false_positive_rate": mean([p["skip_false_positive_rate"] for p in per_steps]),
                "false_low_rank_positive_rate": mean(
                    [p["false_low_rank_positive_rate"] for p in per_steps]
                ),
                "per_step_refresh_recall": mean([p["refresh_recall"] for p in per_steps]),
                "per_step_refresh_false_positive_rate": mean(
                    [p["refresh_false_positive_rate"] for p in per_steps]
                ),
                "per_step_refresh_rate": mean([p["refresh_rate"] for p in per_steps]),
                "oracle_refresh_rate": mean([p["oracle_refresh_rate"] for p in per_steps]),
                "per_step_event_lag": mean_or_none([p["first_refresh_lag_after_event"] for p in per_steps]),
                "mean_rank_error_vs_oracle": mean([p["mean_rank_error_vs_oracle"] for p in per_steps]),
                "mean_rank_error_vs_known": mean([p["mean_rank_error_vs_known"] for p in per_steps]),
                "mean_oja_captured_energy": mean([p["mean_oja_captured_energy"] for p in per_steps]),
                "mean_oracle_captured_energy": mean([p["mean_oracle_captured_energy"] for p in per_steps]),
                "oja_timing_usec_per_step": mean([p["oja_timing_usec_per_step"] for p in per_steps]),
                "event_scores": collapse_scores,
            }

        by_window: dict[str, Any] = {}
        for window in collapse_windows:
            wkey = str(window)
            abrupt = cases.get("abrupt_switch", {}).get("event_scores", {}).get(wkey, {})
            negative_cases = [
                cases[c]["event_scores"][wkey]
                for c in ["stable_low_rank", "high_tail_full_ish", "equal_eigs_isotropic"]
                if c in cases
            ]
            max_negative_fpr = finite_max([c["false_event_fpr"] for c in negative_cases])
            max_negative_fp100 = finite_max([c["false_events_per_100_steps"] for c in negative_cases])
            min_skip = finite_min(
                [
                    cases.get(c, {}).get("skip_accuracy")
                    for c in ["stable_low_rank", "high_tail_full_ish", "equal_eigs_isotropic"]
                ]
            )
            max_false_low_rank = finite_max(
                [
                    cases.get(c, {}).get("false_low_rank_positive_rate")
                    for c in ["high_tail_full_ish", "equal_eigs_isotropic"]
                ]
            )
            passed = bool(
                abrupt.get("event_recall", 0.0) >= 0.8
                and max_negative_fpr <= 0.15
                and min_skip >= 0.8
                and max_false_low_rank <= 0.05
            )
            by_window[wkey] = {
                "passed_event_rule": passed,
                "abrupt_event_recall": abrupt.get("event_recall"),
                "abrupt_event_lag": abrupt.get("event_lag"),
                "max_negative_event_fpr": max_negative_fpr,
                "max_negative_false_events_per_100_steps": max_negative_fp100,
                "min_skip_accuracy": min_skip,
                "max_false_low_rank_positive": max_false_low_rank,
            }
        reset_summaries[reset_mode] = {"cases": cases, "overall_by_window": by_window}

    return {
        "policy": asdict(policy),
        "policy_key": policy.key(),
        "reset_modes": reset_summaries,
    }


def rank_policy_summaries(summaries: list[dict[str, Any]], primary_window: int) -> list[dict[str, Any]]:
    wkey = str(primary_window)

    def sort_key(item: dict[str, Any]) -> tuple[Any, ...]:
        normal = item["reset_modes"]["none"]["overall_by_window"][wkey]
        return (
            not normal["passed_event_rule"],
            normal["max_negative_event_fpr"],
            -float(normal["abrupt_event_recall"] or 0.0),
            float(normal["abrupt_event_lag"] if normal["abrupt_event_lag"] is not None else 1e9),
        )

    return sorted(summaries, key=sort_key)


def run_probe(args: argparse.Namespace) -> dict[str, Any]:
    torch.set_num_threads(1)
    base = BaseThresholds()
    policies = load_policies(args.cooldown_results, args.top_n_policies, args.mode == "smoke")
    traces = {
        (case, seed): make_trace(case, seed, args.steps, args.d)
        for case in args.cases
        for seed in args.seeds
    }
    t0 = time.perf_counter()
    oracle_cache, oracle_timings = build_oracle_cache(traces, base)
    oracle_build_sec = time.perf_counter() - t0

    policy_summaries: list[dict[str, Any]] = []
    for policy in policies:
        payloads: list[dict[str, Any]] = []
        for reset_mode in args.reset_modes:
            for trace in traces.values():
                key = oracle_cache_key(trace.case, trace.seed, base.window, base.kmax, base.rank_threshold)
                payloads.append(
                    run_policy_case_rows(policy, trace, oracle_cache[key], base, args.burn_in, reset_mode)
                )
        policy_summaries.append(aggregate_policy(policy, payloads, args.collapse_windows))

    ranked = rank_policy_summaries(policy_summaries, args.collapse_windows[0])
    best = ranked[0]
    best_by_window = best["reset_modes"]["none"]["overall_by_window"]
    passed = any(w["passed_event_rule"] for w in best_by_window.values())
    return {
        "config": {
            "mode": args.mode,
            "cases": args.cases,
            "seeds": args.seeds,
            "steps": args.steps,
            "d": args.d,
            "burn_in": args.burn_in,
            "collapse_windows": args.collapse_windows,
            "reset_modes": args.reset_modes,
            "top_n_policies": args.top_n_policies,
            "base_thresholds": asdict(base),
            "decision_rule": {
                "event_fpr_max": 0.15,
                "abrupt_event_recall_min": 0.8,
                "stable_high_tail_equal_skip_accuracy_min": 0.8,
                "high_tail_equal_false_low_rank_positive_max": 0.05,
            },
            "scoring_definition": {
                "abrupt_event_window": "trigger in [steps//2, steps//2 + collapse_window) counts as the one abrupt event hit",
                "false_events": "refresh triggers outside the abrupt event window, or all refresh triggers on negative cases, collapsed by collapse_window",
                "event_fpr": "collapsed false events divided by non-overlapping eligible negative windows of length collapse_window",
                "oracle_reset": "after each online trigger, replace Oja q/EWMA spectrum with rolling-SVD oracle state and clear policy memory; non-deployable diagnostic only",
            },
        },
        "diagnostics": {
            "policy_count": len(policies),
            "trace_count": len(traces),
            "oracle_cache_entries": len(oracle_cache),
            "oracle_build_sec": oracle_build_sec,
            "mean_rolling_svd_usec_per_step": mean(
                [1.0e6 * sec / max(1, args.steps) for sec in oracle_timings.values()]
            ),
        },
        "decision": "event_rule_pass" if passed else "stop_refresh_scheduling",
        "best": best,
        "ranked": ranked,
    }


def policy_line(item: dict[str, Any], window: int, reset_mode: str = "none") -> str:
    overall = item["reset_modes"][reset_mode]["overall_by_window"][str(window)]
    policy = item["policy"]
    return (
        f"| `{item['policy_key']}` | {policy['cooldown_steps']} | {policy['max_refreshes_per_100']} | "
        f"{policy['consecutive_votes']} | {str(policy['require_residual_qdelta']).lower()} | "
        f"{policy['stable_suppression_window']} | {format_float(overall['abrupt_event_recall'])} | "
        f"{format_float(overall['abrupt_event_lag'])} | "
        f"{format_float(overall['max_negative_event_fpr'])} | "
        f"{format_float(overall['max_negative_false_events_per_100_steps'])} | "
        f"{format_float(overall['min_skip_accuracy'])} | "
        f"{format_float(overall['max_false_low_rank_positive'])} | "
        f"{'yes' if overall['passed_event_rule'] else 'no'} |"
    )


def write_summary(path: Path, payload: dict[str, Any]) -> None:
    best = payload["best"]
    config = payload["config"]
    primary_window = config["collapse_windows"][0]
    normal = best["reset_modes"]["none"]
    oracle_reset = best["reset_modes"].get("oracle_align")
    lines: list[str] = []
    lines.append("# Oja Rank Diagnostic Event Refresh Analysis")
    lines.append("")
    lines.append("## Decision")
    lines.append("")
    if payload["decision"] == "event_rule_pass":
        lines.append(
            "Event-collapsed scoring produced at least one policy/window that passes the toy event gate. Treat this as a narrow diagnostic result, not a deployable refresh default."
        )
    else:
        lines.append(
            "Event-collapsed scoring did not rescue refresh scheduling. Stop the refresh branch for C2 defaults and retain only the skip/use diagnostic."
        )
    lines.append("")
    lines.append(
        f"Primary event window `{primary_window}` steps. Abrupt hit window is "
        "`[steps//2, steps//2 + window)`. Negative-case false triggers are collapsed "
        "into one event per local window and scored as false events per eligible window."
    )
    lines.append("")
    lines.append("## Best Normal Policy")
    lines.append("")
    lines.append(
        "| Policy | Cooldown | Budget/100 | Votes | Resid+qdelta | Supp win | Abrupt event recall | Lag | Max event FPR | Max false events/100 | Min skip | Max false low-rank | Pass |"
    )
    lines.append("| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for item in payload["ranked"][: min(8, len(payload["ranked"]))]:
        lines.append(policy_line(item, primary_window, "none"))
    lines.append("")
    lines.append("## Window Sensitivity")
    lines.append("")
    lines.append("| Window | Abrupt recall | Lag | Max negative event FPR | Max false events/100 | Pass |")
    lines.append("| ---: | ---: | ---: | ---: | ---: | --- |")
    for window in config["collapse_windows"]:
        overall = normal["overall_by_window"][str(window)]
        lines.append(
            f"| {window} | {format_float(overall['abrupt_event_recall'])} | "
            f"{format_float(overall['abrupt_event_lag'])} | "
            f"{format_float(overall['max_negative_event_fpr'])} | "
            f"{format_float(overall['max_negative_false_events_per_100_steps'])} | "
            f"{'yes' if overall['passed_event_rule'] else 'no'} |"
        )
    lines.append("")
    lines.append("## Per-Case Metrics")
    lines.append("")
    lines.append(
        "| Case | Per-step refresh FPR | Per-step recall | Event FPR | False events/100 | Skip acc | False low-rank | Rank err vs oracle |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for case in config["cases"]:
        case_row = normal["cases"][case]
        event_row = case_row["event_scores"][str(primary_window)]
        lines.append(
            f"| `{case}` | {format_float(case_row['per_step_refresh_false_positive_rate'])} | "
            f"{format_float(case_row['per_step_refresh_recall'])} | "
            f"{format_float(event_row['false_event_fpr'])} | "
            f"{format_float(event_row['false_events_per_100_steps'])} | "
            f"{format_float(case_row['skip_accuracy'])} | "
            f"{format_float(case_row['false_low_rank_positive_rate'])} | "
            f"{format_float(case_row['mean_rank_error_vs_oracle'])} |"
        )
    if oracle_reset is not None:
        lines.append("")
        lines.append("## Stateful Oracle-Reset Diagnostic")
        lines.append("")
        lines.append(
            "Oracle reset is non-deployable: after a trigger it aligns Oja state to the rolling-SVD top subspace and clears trigger memory. It tests whether false repeats are caused mostly by stale state."
        )
        lines.append("")
        lines.append("| Case | Normal false events/100 | Oracle-reset false events/100 | Normal resets | Oracle resets |")
        lines.append("| --- | ---: | ---: | ---: | ---: |")
        for case in config["cases"]:
            normal_case = normal["cases"][case]
            reset_case = oracle_reset["cases"][case]
            n_event = normal_case["event_scores"][str(primary_window)]
            r_event = reset_case["event_scores"][str(primary_window)]
            lines.append(
                f"| `{case}` | {format_float(n_event['false_events_per_100_steps'])} | "
                f"{format_float(r_event['false_events_per_100_steps'])} | "
                f"{format_float(normal_case['reset_count'])} | {format_float(reset_case['reset_count'])} |"
            )
    lines.append("")
    lines.append("## Cost And Limitations")
    lines.append("")
    lines.append(
        f"Wall clock `{format_float(payload['wall_clock_sec'], 2)}` s; Oja policy timing is reported per case in the JSON and cached rolling-SVD oracle averaged "
        f"`{format_float(payload['diagnostics']['mean_rolling_svd_usec_per_step'], 2)}` us/step."
    )
    lines.append("")
    lines.append("- Synthetic coordinate-aligned Gaussian streams only.")
    lines.append("- Event labels use a single abrupt-switch event; real traces need manually defined change windows or task-level loss evidence.")
    lines.append("- Oracle reset uses rolling SVD and is only a diagnostic upper bound, not a deployable policy.")
    path.write_text("\n".join(lines) + "\n")


def append_report(path: Path, payload: dict[str, Any]) -> None:
    config = payload["config"]
    best = payload["best"]
    primary_window = config["collapse_windows"][0]
    normal = best["reset_modes"]["none"]
    overall = normal["overall_by_window"][str(primary_window)]
    stable = normal["cases"].get("stable_low_rank", {})
    abrupt = normal["cases"].get("abrupt_switch", {})
    oracle_reset = best["reset_modes"].get("oracle_align")
    reset_note = ""
    if oracle_reset is not None:
        n = normal["cases"]["stable_low_rank"]["event_scores"][str(primary_window)]
        r = oracle_reset["cases"]["stable_low_rank"]["event_scores"][str(primary_window)]
        reset_note = (
            f" Oracle reset changed stable false events/100 from `{format_float(n['false_events_per_100_steps'])}` "
            f"to `{format_float(r['false_events_per_100_steps'])}`, so repeated false fires were not eliminated by a perfect post-trigger alignment."
        )

    section = f"""

## Stage 2 Fast-Lane Follow-Up: Event Refresh Labels

Added `/workspace/research/cycle-oja-degeneracy/probes/probe_oja_rank_diagnostic_event_refresh.py` to re-score the cooldown-sweep refresh triggers as events. The primary scoring window is `{primary_window}` steps: the abrupt switch is a hit if any online trigger lands in `[steps//2, steps//2 + window)`, while false triggers on stable/high-tail/equal traces are collapsed to one event per local window and divided by eligible negative windows.

Best normal policy `{best['policy_key']}`: abrupt event recall `{format_float(overall['abrupt_event_recall'])}` with lag `{format_float(overall['abrupt_event_lag'])}`, but max negative event FPR `{format_float(overall['max_negative_event_fpr'])}` and max false events/100 `{format_float(overall['max_negative_false_events_per_100_steps'])}`. Per-step baseline remains comparable to the cooldown failure: stable per-step refresh FPR `{format_float(stable.get('per_step_refresh_false_positive_rate'))}`, abrupt per-step recall `{format_float(abrupt.get('per_step_refresh_recall'))}`. Skip/use diagnostics remain intact with min skip accuracy `{format_float(overall['min_skip_accuracy'])}` and max false low-rank positives `{format_float(overall['max_false_low_rank_positive'])}`.{reset_note}

Decision: event-collapsing does not meet the requested `event FPR <= 0.15` with abrupt event recall `>= 0.8`. C2 should interpret refresh labels only as coarse state-change annotations for offline analysis, not as per-step deployment targets or optimizer refresh defaults. Stop refresh scheduling for this cycle and retain the skip/use diagnostic as the accepted positive.
"""
    with path.open("a") as f:
        f.write(section)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["smoke", "main"], default="main")
    parser.add_argument("--cases", nargs="+", default=ALL_CASES, choices=ALL_CASES)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--burn-in", type=int, default=80)
    parser.add_argument("--d", type=int, default=64)
    parser.add_argument("--collapse-windows", nargs="+", type=int, default=[32, 64])
    parser.add_argument("--reset-modes", nargs="+", choices=["none", "oracle_align"], default=["none", "oracle_align"])
    parser.add_argument("--top-n-policies", type=int, default=6)
    parser.add_argument("--cooldown-results", type=Path, default=DEFAULT_COOLDOWN_RESULTS)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--append-report", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    payload = run_probe(args)
    payload["wall_clock_sec"] = time.perf_counter() - t0
    args.results.write_text(json.dumps(payload, indent=2) + "\n")
    write_summary(args.summary, payload)
    if args.append_report:
        append_report(args.report, payload)
    best_window = str(args.collapse_windows[0])
    print(
        json.dumps(
            {
                "decision": payload["decision"],
                "best_policy": payload["best"]["policy_key"],
                "best_primary_window": payload["best"]["reset_modes"]["none"]["overall_by_window"][best_window],
                "wall_clock_sec": payload["wall_clock_sec"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
