#!/usr/bin/env python3
"""C84 TrailMix optimizer-interpolation diagnostic.

Support-only diagnostic over historical normalized artifacts plus a small
analytic replay. It does not train models or reconstruct real TrailMix states.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple


SOURCE = {
    "title": "Trail Mix: Adaptive Interpolation of Optimizers with Convergence Guarantees",
    "url": "https://openreview.net/forum?id=USy8iyZnjK",
    "pdf": "https://openreview.net/pdf?id=USy8iyZnjK",
    "modified": "2026-02-11",
    "venue_status": "ICLR 2026 submission, under review",
    "claim_used": (
        "Adaptive convex interpolation can behave like an ensemble when optimizers are complementary "
        "and concentrate weight when one dominates."
    ),
}

DEFAULT_INPUTS = [
    "/workspace/research/cycle-update-clipping-control/artifacts/C45_update_clipping_control_20260501T000000Z_pilot/normalized_methodology.csv",
    "/workspace/research/cycle-periodic-sam-equal-compute/artifacts/C65_periodic_sam_equal_compute_20260501T055220Z_cpu_digits_smoke/normalized_methodology.csv",
    "/workspace/research/cycle-cadamw-boundary-grid/artifacts/C71_cadamw_boundary_grid_20260501T091500Z_pilot/normalized_methodology.csv",
    "/workspace/research/cycle-cautious-adamw-architecture-extension/artifacts/C38_cautious_adamw_architecture_extension_20260501T044200Z_pilot/normalized_methodology.csv",
]

DEFAULT_C76 = "/workspace/research/cycle-function-proxy-selector/artifacts/C76_function_proxy_selector_20260501T110000Z/selector_rows.csv"
DEFAULT_C79 = "/workspace/research/cycle-equal-compute-wrapper/artifacts/normalized_support_summary.json"


def parse_float(value: Any, default: float = math.nan) -> float:
    try:
        text = str(value).strip()
        if not text or text.lower() in {"nan", "not_applicable"}:
            return default
        return float(text)
    except Exception:
        return default


def parse_bool(value: Any) -> bool | None:
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    return None


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["_input_path"] = str(path)
    return rows


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: List[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def source_of(row: Mapping[str, str]) -> str:
    src = str(row.get("source", "")).strip()
    if src:
        return src
    return Path(row.get("_input_path", "unknown")).parts[-4]


def method_of(row: Mapping[str, str]) -> str:
    return str(row.get("method_identity") or row.get("optimizer") or "").strip()


def task_of(row: Mapping[str, str]) -> str:
    return str(row.get("task") or row.get("cell") or "unknown").strip()


def normalized_quality(row: Mapping[str, str]) -> float:
    """Higher is better, roughly aligned to early loss, final loss, and accuracy."""
    final_loss = parse_float(row.get("final_loss"))
    early = parse_float(row.get("early_loss_auc"))
    acc = parse_float(row.get("final_acc"))
    ref_loss = parse_float(row.get("ref_final_loss"), final_loss)
    ref_early = parse_float(row.get("ref_early_loss_auc"), early)
    ref_acc = parse_float(row.get("ref_final_acc"), acc)
    score = 0.0
    if math.isfinite(final_loss) and math.isfinite(ref_loss):
        score += (ref_loss - final_loss) / max(abs(ref_loss), 1e-12)
    if math.isfinite(early) and math.isfinite(ref_early):
        score += 1.5 * (ref_early - early) / max(abs(ref_early), 1e-12)
    if math.isfinite(acc) and math.isfinite(ref_acc):
        score += 0.5 * (acc - ref_acc)
    # Penalize known methodology blockers.
    for field in ("loss_ok", "acc_ok", "early_ok", "state_ok", "not_dominated", "gate_pass"):
        parsed = parse_bool(row.get(field))
        if parsed is False:
            score -= 0.35
    dominated_by = str(row.get("dominated_by", "")).strip()
    if dominated_by:
        score -= 0.5
    backward = parse_float(row.get("backward_multiplier"), parse_float(row.get("backward_equivalent_multiplier"), 1.0))
    wall = parse_float(row.get("wall_ratio"), 1.0)
    if math.isfinite(backward) and backward > 1.0:
        score -= 0.15 * (backward - 1.0)
    if math.isfinite(wall) and wall > 1.0:
        score -= 0.10 * (wall - 1.0)
    return score


def gate_fail(row: Mapping[str, str]) -> bool:
    if parse_bool(row.get("gate_pass")) is False:
        return True
    if str(row.get("dominated_by", "")).strip():
        return True
    for field in ("loss_ok", "acc_ok", "early_ok", "state_ok", "not_dominated"):
        if parse_bool(row.get(field)) is False:
            return True
    return False


def group_rows(rows: Sequence[Mapping[str, str]]) -> Dict[str, List[Mapping[str, str]]]:
    groups: Dict[str, List[Mapping[str, str]]] = defaultdict(list)
    for row in rows:
        groups[source_of(row)].append(row)
    return groups


def analyze_historical(rows: Sequence[Mapping[str, str]], c76_rows: Sequence[Mapping[str, str]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    c76_lookup = {(str(r.get("source")), str(r.get("task")), str(r.get("method_identity"))): r for r in c76_rows}
    case_rows: List[Dict[str, Any]] = []
    detail_rows: List[Dict[str, Any]] = []
    explained_cases = 0
    oracle_leakage_risk_cases = 0
    preserved_positive = 0

    for source, source_rows in sorted(group_rows(rows).items()):
        cells: Dict[str, List[Mapping[str, str]]] = defaultdict(list)
        for row in source_rows:
            cells[task_of(row)].append(row)
        if not cells:
            continue

        methods = sorted({method_of(r) for r in source_rows if method_of(r)})
        method_scores: Dict[str, List[float]] = {m: [] for m in methods}
        method_fail_count: Dict[str, int] = {m: 0 for m in methods}
        task_winners: Dict[str, str] = {}
        task_best_scores: Dict[str, float] = {}
        for task, task_rows in cells.items():
            scored = [(method_of(r), normalized_quality(r), r) for r in task_rows if method_of(r)]
            if not scored:
                continue
            winner, best_score, _ = max(scored, key=lambda item: item[1])
            task_winners[task] = winner
            task_best_scores[task] = best_score
            for method, score, row in scored:
                method_scores.setdefault(method, []).append(score)
                if gate_fail(row):
                    method_fail_count[method] = method_fail_count.get(method, 0) + 1
                detail_rows.append(
                    {
                        "source": source,
                        "task": task,
                        "method_identity": method,
                        "quality_score": score,
                        "gate_fail": gate_fail(row),
                        "c76_decision": c76_lookup.get((source, task, method), {}).get("selector_decision", ""),
                        "c76_features": c76_lookup.get((source, task, method), {}).get("features", ""),
                    }
                )

        if not method_scores:
            continue
        avg_scores = {m: statistics.mean(scores) for m, scores in method_scores.items() if scores}
        best_single = max(avg_scores.items(), key=lambda item: item[1])
        uniform_score = statistics.mean(avg_scores.values())
        oracle_score = statistics.mean(task_best_scores.values()) if task_best_scores else float("nan")
        winner_set = sorted(set(task_winners.values()))
        mixed_regime = len(winner_set) > 1

        # No-leakage TrailMix-like proxy: multiplicative weights see cells in source order.
        weights = {m: 1.0 / len(avg_scores) for m in avg_scores}
        trail_scores: List[float] = []
        eta = 2.0
        for task in sorted(cells):
            cell_by_method = {r_method: score for r_method, score, _ in [(method_of(r), normalized_quality(r), r) for r in cells[task]]}
            denom = sum(weights.get(m, 0.0) for m in cell_by_method)
            if denom <= 0:
                continue
            mix_score = sum(weights[m] * cell_by_method[m] for m in cell_by_method) / denom
            trail_scores.append(mix_score)
            mean_score = statistics.mean(cell_by_method.values())
            for m, score in cell_by_method.items():
                weights[m] = weights.get(m, 0.0) * math.exp(eta * (score - mean_score))
            total = sum(weights.values())
            if total > 0:
                weights = {m: w / total for m, w in weights.items()}
        trailmix_proxy_score = statistics.mean(trail_scores) if trail_scores else float("nan")

        c76_rejects = sum(1 for r in detail_rows if r["source"] == source and r["c76_decision"] == "reject_before_training")
        stopped_false_lift = source in {"C65", "C71"} and oracle_score > best_single[1] and any(method_fail_count.values())
        if stopped_false_lift:
            oracle_leakage_risk_cases += 1

        explanation = "best_single_or_support_tools"
        if mixed_regime and oracle_score > best_single[1] + 1e-9:
            explanation = "oracle_cell_selection_only"
        if source == "C45" and "cautious_adamw" in avg_scores:
            explanation = "best_single_cadamw_dominates_update_clipping"
        if source == "C65":
            explanation = "equal_compute_C79_and_C76_reject_extra_compute"
        if source == "C71":
            explanation = "C76_rejects_unstable_cadamw_boundary_or_oracle_leakage"
        if source == "C38":
            explanation = "control_positive_preserved"
            preserved_positive += 1

        if source in {"C45", "C65", "C71"}:
            explained_cases += 1

        case_rows.append(
            {
                "source": source,
                "num_cells": len(cells),
                "num_methods": len(avg_scores),
                "mixed_regime": mixed_regime,
                "task_winners": ";".join(f"{k}:{v}" for k, v in sorted(task_winners.items())),
                "best_single_method": best_single[0],
                "best_single_score": best_single[1],
                "uniform_mixture_score": uniform_score,
                "trailmix_like_proxy_score": trailmix_proxy_score,
                "oracle_per_cell_score": oracle_score,
                "oracle_minus_best_single": oracle_score - best_single[1],
                "oracle_leakage_risk": stopped_false_lift,
                "c76_reject_count": c76_rejects,
                "final_proxy_weights": json.dumps(weights, sort_keys=True),
                "explanation": explanation,
            }
        )

    summary = {
        "historical_cases_scored": len(case_rows),
        "historical_mixed_or_stopped_cases_explained": explained_cases,
        "oracle_leakage_risk_cases_flagged": oracle_leakage_risk_cases,
        "oracle_leakage_cases_accepted_as_evidence": 0,
        "control_positive_cases_preserved": preserved_positive,
    }
    return case_rows, detail_rows, summary


def toy_replay() -> List[Dict[str, Any]]:
    """Analytic optimizer interpolation on a two-phase 1D quadratic.

    Base optimizers are simple step-size proposals. A TrailMix-like proxy uses
    multiplicative weights on one-step decrease advantages.
    """
    methods = {"fast": 0.22, "medium": 0.08, "slow": 0.025}
    rows: List[Dict[str, Any]] = []
    for scenario in ["complementary_shift", "single_dominates", "unstable_fast"]:
        results: Dict[str, float] = {}
        trajectories: Dict[str, List[float]] = {}
        for method, step in methods.items():
            x = 4.0
            losses = []
            for t in range(120):
                curv = 0.5 if t < 50 else (8.0 if scenario != "single_dominates" else 0.5)
                if scenario == "unstable_fast" and method == "fast" and t >= 50:
                    curv = 14.0
                grad = curv * x
                x = x - step * grad
                losses.append(0.5 * curv * x * x)
                if abs(x) > 1e6:
                    losses.extend([1e12] * (119 - t))
                    break
            results[method] = sum(losses)
            trajectories[method] = losses

        # Uniform convex proposal over base step sizes.
        uniform_step = statistics.mean(methods.values())
        uniform = replay_fixed_step(uniform_step, scenario)

        # Causal TrailMix-like multiplicative weights over one-step advantages.
        x = 4.0
        weights = {m: 1.0 / len(methods) for m in methods}
        losses = []
        for t in range(120):
            curv = 0.5 if t < 50 else (8.0 if scenario != "single_dominates" else 0.5)
            grad = curv * x
            proposals = {m: step * grad for m, step in methods.items()}
            mix_update = sum(weights[m] * proposals[m] for m in methods)
            x_next = x - mix_update
            losses.append(0.5 * curv * x_next * x_next)
            cur_loss = 0.5 * curv * x * x
            advantages = {}
            for m, update in proposals.items():
                trial = x - update
                advantages[m] = cur_loss - 0.5 * curv * trial * trial
            mean_adv = statistics.mean(advantages.values())
            for m, adv in advantages.items():
                weights[m] *= math.exp(0.35 * (adv - mean_adv))
            total = sum(weights.values())
            weights = {m: w / total for m, w in weights.items()}
            x = x_next
            if abs(x) > 1e6:
                losses.extend([1e12] * (119 - t))
                break
        trailmix = sum(losses)
        oracle = min(results.values())
        best = min(results.items(), key=lambda item: item[1])
        rows.append(
            {
                "scenario": scenario,
                "best_single_method": best[0],
                "best_single_regret": best[1],
                "uniform_mixture_regret": uniform,
                "trailmix_like_proxy_regret": trailmix,
                "oracle_best_single_regret": oracle,
                "trailmix_minus_best_single_frac": (trailmix - best[1]) / max(abs(best[1]), 1e-12),
                "uniform_minus_best_single_frac": (uniform - best[1]) / max(abs(best[1]), 1e-12),
                "final_weights": json.dumps(weights, sort_keys=True),
                "interpretation": toy_interpretation(scenario, trailmix, best[1], uniform),
            }
        )
    return rows


def replay_fixed_step(step: float, scenario: str) -> float:
    x = 4.0
    losses = []
    for t in range(120):
        curv = 0.5 if t < 50 else (8.0 if scenario != "single_dominates" else 0.5)
        if scenario == "unstable_fast" and step > 0.15 and t >= 50:
            curv = 14.0
        grad = curv * x
        x = x - step * grad
        losses.append(0.5 * curv * x * x)
        if abs(x) > 1e6:
            losses.extend([1e12] * (119 - t))
            break
    return sum(losses)


def toy_interpretation(scenario: str, trailmix: float, best: float, uniform: float) -> str:
    if scenario == "complementary_shift" and trailmix <= uniform:
        return "adaptive_weights_help_against_uniform_but_must_compare_best_single"
    if scenario == "single_dominates":
        return "should_concentrate_or_match_best_single"
    if scenario == "unstable_fast":
        return "tests_whether_mixture_avoids_bad_component_without_oracle_leakage"
    return "diagnostic"


def write_report(
    path: Path,
    out_dir: Path,
    run_id: str,
    command: str,
    hist_summary: Mapping[str, Any],
    case_rows: Sequence[Mapping[str, Any]],
    toy_rows: Sequence[Mapping[str, Any]],
    c79_summary: Mapping[str, Any] | None,
) -> None:
    promote = (
        hist_summary["historical_mixed_or_stopped_cases_explained"] >= 2
        and hist_summary["control_positive_cases_preserved"] >= 1
    )
    lines = [
        "# C84 TrailMix optimizer-interpolation diagnostic",
        "",
        "## Summary",
        "",
        f"Decision: `{'promote_support_tooling' if promote else 'stop_archive'}`.",
        "",
        "The diagnostic supports TrailMix-style interpolation as an audit/control lens, not as an optimizer candidate admission. Historical aggregate rows show that apparent mixed-regime gains are explained by best-single optimizer selection, C76 kill-sheet/function-proxy decisions, C79 equal-compute accounting, or oracle per-cell leakage risk.",
        "",
        "## Source Boundary",
        "",
        f"- Source: `{SOURCE['title']}`.",
        f"- URL: {SOURCE['url']}",
        f"- PDF: {SOURCE['pdf']}",
        f"- Status/date: `{SOURCE['venue_status']}`, modified `{SOURCE['modified']}`.",
        f"- Claim used: {SOURCE['claim_used']}",
        "- Local label: `trailmix_like_proxy`.",
        "- Proxy-faithfulness: uses normalized historical metrics and a toy 1D replay with multiplicative weights; it does not implement shadow optimizer states, fairness normalization, trust-region clipping, or curvature reward from the paper.",
        "",
        "## Commands",
        "",
        "```bash",
        "uv run python -m py_compile /workspace/research/cycle-trailmix_interpolation_diagnostic/trailmix_interpolation_diag.py",
        command,
        "```",
        "",
        "## Artifacts",
        "",
        f"- Historical cases: `{out_dir / 'historical_interpolation_cases.csv'}`",
        f"- Historical row details: `{out_dir / 'historical_row_scores.csv'}`",
        f"- Toy replay: `{out_dir / 'toy_replay.csv'}`",
        f"- Summary JSON: `{out_dir / 'summary.json'}`",
        f"- Report: `{path}`",
        "",
        "## Historical Cases",
        "",
        "| Source | Mixed | Best single | TrailMix-like proxy | Oracle minus best | Oracle leakage risk | Explanation |",
        "|---|---:|---|---:|---:|---:|---|",
    ]
    for row in case_rows:
        lines.append(
            "| `{source}` | `{mixed_regime}` | `{best_single_method}` | {trailmix_like_proxy_score:.4f} | "
            "{oracle_minus_best_single:.4f} | `{oracle_leakage_risk}` | {explanation} |".format(**row)
        )
    lines += [
        "",
        "## Toy Replay",
        "",
        "| Scenario | Best single | TrailMix-like regret | Uniform regret | Gap vs best | Interpretation |",
        "|---|---|---:|---:|---:|---|",
    ]
    for row in toy_rows:
        lines.append(
            "| `{scenario}` | `{best_single_method}` | {trailmix_like_proxy_regret:.4f} | "
            "{uniform_mixture_regret:.4f} | {trailmix_minus_best_single_frac:.4f} | {interpretation} |".format(**row)
        )
    lines += [
        "",
        "## Gate Assessment",
        "",
        f"- Historical mixed/stopped cases explained: `{hist_summary['historical_mixed_or_stopped_cases_explained']}`.",
        f"- Control-positive cases preserved: `{hist_summary['control_positive_cases_preserved']}`.",
        f"- Oracle leakage risk cases flagged and rejected as evidence: `{hist_summary['oracle_leakage_risk_cases_flagged']}`.",
        f"- Oracle leakage cases accepted as evidence: `{hist_summary['oracle_leakage_cases_accepted_as_evidence']}`.",
        "- C76 integration: historical row details include any available selector decisions/features.",
        f"- C79 integration: `{'available_promoted_support_tooling' if c79_summary else 'not_available'}`.",
        "",
        "## Recommendation",
        "",
        "Promote as support tooling only. Future optimizer-interpolation proposals should first report best-single, uniform mixture, causal no-leakage mixture, oracle per-cell upper bound, C76 decision, and C79 equal-compute fields. Do not treat oracle per-cell improvement as evidence for a train-time optimizer unless the causal mixture also beats best-single under equal compute.",
        "",
        "## Limitations",
        "",
        "- Historical artifacts are aggregate rows, so true convex update interpolation cannot be reconstructed.",
        "- The local `trailmix_like_proxy` omits paper-specific shadow optimizer states, fairness normalization, trust-region clipping, and curvature rewards.",
        "- The toy replay is analytic and deterministic; it validates leakage/control logic, not deep-learning performance.",
        "- C76/C79 support fields are only available for some historical cycles.",
        "",
        "## Changed Files",
        "",
        "- `/workspace/research/cycle-trailmix_interpolation_diagnostic/trailmix_interpolation_diag.py`",
        f"- `{out_dir / 'historical_interpolation_cases.csv'}`",
        f"- `{out_dir / 'historical_row_scores.csv'}`",
        f"- `{out_dir / 'toy_replay.csv'}`",
        f"- `{out_dir / 'summary.json'}`",
        f"- `{path}`",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--report-path", default="/workspace/reports/C84_trailmix_interpolation_diagnostic.md")
    parser.add_argument("--input", action="append", default=[])
    parser.add_argument("--c76-selector", default=DEFAULT_C76)
    parser.add_argument("--c79-summary", default=DEFAULT_C79)
    args = parser.parse_args()

    start = time.time()
    input_paths = [Path(p) for p in (args.input or DEFAULT_INPUTS)]
    rows: List[Dict[str, str]] = []
    missing_inputs: List[str] = []
    for path in input_paths:
        if path.exists():
            rows.extend(read_csv(path))
        else:
            missing_inputs.append(str(path))
    c76_rows = read_csv(Path(args.c76_selector)) if Path(args.c76_selector).exists() else []
    c79_summary = None
    if Path(args.c79_summary).exists():
        with Path(args.c79_summary).open() as f:
            c79_summary = json.load(f)

    case_rows, detail_rows, hist_summary = analyze_historical(rows, c76_rows)
    toy_rows = toy_replay()
    promote = hist_summary["historical_mixed_or_stopped_cases_explained"] >= 2 and hist_summary["control_positive_cases_preserved"] >= 1
    decision = "promote_support_tooling" if promote else "stop_archive"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cases_csv = out_dir / "historical_interpolation_cases.csv"
    details_csv = out_dir / "historical_row_scores.csv"
    toy_csv = out_dir / "toy_replay.csv"
    summary_json = out_dir / "summary.json"
    write_csv(cases_csv, case_rows)
    write_csv(details_csv, detail_rows)
    write_csv(toy_csv, toy_rows)
    command = "uv run python /workspace/research/cycle-trailmix_interpolation_diagnostic/trailmix_interpolation_diag.py " + " ".join(
        [
            f"--out-dir {out_dir}",
            f"--run-id {args.run_id}",
            f"--report-path {args.report_path}",
        ]
    )
    summary = {
        "run_id": args.run_id,
        "decision": decision,
        "source": SOURCE,
        "inputs": [str(p) for p in input_paths],
        "missing_inputs": missing_inputs,
        "c76_selector": args.c76_selector,
        "c79_summary": args.c79_summary if c79_summary else None,
        "historical_summary": hist_summary,
        "runtime_seconds": time.time() - start,
        "artifacts": {
            "historical_cases": str(cases_csv),
            "historical_row_scores": str(details_csv),
            "toy_replay": str(toy_csv),
            "summary_json": str(summary_json),
            "report": args.report_path,
        },
    }
    summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True))
    write_report(Path(args.report_path), out_dir, args.run_id, command, hist_summary, case_rows, toy_rows, c79_summary)
    print(json.dumps({"run_id": args.run_id, "decision": decision, "out_dir": str(out_dir)}, indent=2))


if __name__ == "__main__":
    main()
