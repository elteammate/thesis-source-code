#!/usr/bin/env python3
"""CPU-only calibration sweep for the broader real-gradient trace diagnostic."""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from broader_static_real_gradient_trace import (  # noqa: E402
    LABEL_AMBIGUOUS,
    LABEL_SKIP,
    LABEL_USE,
    MAIN_REPORT,
    WORKSPACE,
    Config,
    fmt,
    run,
    utc_run_id,
)


DEFAULT_RANKS = (4, 8, 16)
DEFAULT_OJA_LRS = (0.01, 0.04, 0.10, 0.30)
DEFAULT_RHOS = (0.01, 0.04, 0.10, 0.30)
DEFAULT_PRED_USE_THRESHOLDS = (0.75, 0.80, 0.85, 0.90)
DEFAULT_PRED_RESIDUAL_THRESHOLDS = (0.30, 0.40, 0.50, 0.60)
TRUTH_USE_THRESHOLD = 0.85
TRUTH_RESIDUAL_THRESHOLD = 0.40
DECISION_MIN_BALANCED_ACCURACY = 0.70
DECISION_MAX_FALSE_USE_RATE = 0.05
DECISION_MAX_FALSE_SKIP_RATE = 0.25


def parse_float_list(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def parse_int_list(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def label_from_signal(signal: float, use_threshold: float, residual_threshold: float) -> str:
    if signal >= use_threshold:
        return LABEL_USE
    if (1.0 - signal) > residual_threshold:
        return LABEL_SKIP
    return LABEL_AMBIGUOUS


def signal(row: dict[str, object], prefix: str) -> float:
    return max(float(row[f"{prefix}_window_topk_energy"]), float(row[f"{prefix}_current_captured_energy"]))


def score_rows(
    rows: Iterable[dict[str, object]],
    *,
    pred_use_threshold: float,
    pred_residual_threshold: float,
) -> dict[str, object]:
    tp = tn = fp = fn = ambiguous_truth = 0
    for row in rows:
        truth = label_from_signal(signal(row, "svd"), TRUTH_USE_THRESHOLD, TRUTH_RESIDUAL_THRESHOLD)
        if truth == LABEL_AMBIGUOUS:
            ambiguous_truth += 1
            continue
        pred = label_from_signal(signal(row, "oja"), pred_use_threshold, pred_residual_threshold)
        truth_use = truth == LABEL_USE
        pred_use = pred == LABEL_USE
        if pred_use and truth_use:
            tp += 1
        elif pred_use and not truth_use:
            fp += 1
        elif (not pred_use) and truth_use:
            fn += 1
        else:
            tn += 1

    positive_count = tp + fn
    negative_count = tn + fp
    tpr = tp / positive_count if positive_count else None
    tnr = tn / negative_count if negative_count else None
    if tpr is None and tnr is None:
        balanced_accuracy = None
    elif tpr is None:
        balanced_accuracy = tnr
    elif tnr is None:
        balanced_accuracy = tpr
    else:
        balanced_accuracy = 0.5 * (tpr + tnr)
    false_use_rate = fp / negative_count if negative_count else 0.0
    false_skip_rate = fn / positive_count if positive_count else 0.0
    pass_rule = (
        balanced_accuracy is not None
        and balanced_accuracy >= DECISION_MIN_BALANCED_ACCURACY
        and false_use_rate <= DECISION_MAX_FALSE_USE_RATE
        and false_skip_rate <= DECISION_MAX_FALSE_SKIP_RATE
    )
    return {
        "balanced_accuracy": balanced_accuracy,
        "false_use_rate": false_use_rate,
        "false_skip_rate": false_skip_rate,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "positive_count": positive_count,
        "negative_count": negative_count,
        "definite_n": positive_count + negative_count,
        "ambiguous_truth": ambiguous_truth,
        "pass_decision_rule": pass_rule,
    }


def flatten_snapshots(trace_output: dict[str, object], scope: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    snapshots = trace_output["snapshots"]
    if not isinstance(snapshots, dict):
        raise TypeError("trace output snapshots must be a dict")
    for key, key_rows in snapshots.items():
        _, mode = str(key).split("|", 1)
        if scope != "combined" and mode != scope:
            continue
        rows.extend(key_rows)
    return rows


def metric_sort_key(item: dict[str, object]) -> tuple[float, float, float, int]:
    score = item["score"]
    ba = score["balanced_accuracy"]
    return (
        -float(ba) if ba is not None and math.isfinite(float(ba)) else float("inf"),
        float(score["false_use_rate"]),
        float(score["false_skip_rate"]),
        -int(score["definite_n"]),
    )


def run_sweep(args: argparse.Namespace) -> dict[str, object]:
    run_id = args.run_id
    start = time.perf_counter()
    ranks = parse_int_list(args.ranks)
    oja_lrs = parse_float_list(args.oja_lrs)
    rhos = parse_float_list(args.rhos)
    pred_use_thresholds = parse_float_list(args.pred_use_thresholds)
    pred_residual_thresholds = parse_float_list(args.pred_residual_thresholds)

    trace_summaries: list[dict[str, object]] = []
    scored: list[dict[str, object]] = []
    commands = ["uv run --with torch --with datasets --with numpy python " + shlex.join([str(Path(__file__)), *sys.argv[1:]])]

    reduced_grid = False
    for rank in ranks:
        for oja_lr in oja_lrs:
            for rho in rhos:
                elapsed = time.perf_counter() - start
                if elapsed >= args.max_total_wall_time_sec:
                    reduced_grid = True
                    break
                trace_run_id = f"{run_id}_rank{rank}_oja{oja_lr:g}_rho{rho:g}".replace(".", "p")
                config = Config(
                    run_id=trace_run_id,
                    dataset_path=args.dataset_path,
                    steps=args.steps,
                    batch_size=args.batch_size,
                    rank=rank,
                    svd_window=args.svd_window,
                    svd_period=args.svd_period,
                    energy_threshold=TRUTH_USE_THRESHOLD,
                    residual_threshold=TRUTH_RESIDUAL_THRESHOLD,
                    kmax=rank,
                    rho=rho,
                    beta=args.beta,
                    oja_lr=oja_lr,
                    optimizer=args.optimizer,
                    lr=args.lr,
                    seed=args.seed,
                    dtype="float32",
                    max_wall_time_sec=max(1.0, args.max_total_wall_time_sec - elapsed),
                    dataset_limit=args.dataset_limit,
                    min_eligible_tensors=args.min_eligible_tensors,
                    log_every=args.log_every,
                    torch_num_threads=args.torch_num_threads,
                    store_factors=False,
                )
                trace_output = run(config, write_report=False, append_main_report=False)
                if trace_output.get("factor_artifact") is not None:
                    raise RuntimeError(f"factor artifact unexpectedly written for {trace_run_id}")

                trace_summary = {
                    "trace_run_id": trace_run_id,
                    "rank": rank,
                    "oja_lr": oja_lr,
                    "rho": rho,
                    "metrics_path": trace_output["metrics_path"],
                    "log_path": trace_output["log_path"],
                    "wall_time_sec": trace_output["summary"]["wall_time_sec"],
                    "steps_completed": trace_output["summary"]["steps_completed"],
                    "snapshot_count": trace_output["summary"]["snapshot_count"],
                    "factor_artifact": trace_output["factor_artifact"],
                }
                trace_summaries.append(trace_summary)

                for scope in ("raw", "row_norm", "combined"):
                    rows = flatten_snapshots(trace_output, scope)
                    for pred_use_threshold in pred_use_thresholds:
                        for pred_residual_threshold in pred_residual_thresholds:
                            result = {
                                **trace_summary,
                                "scope": scope,
                                "pred_use_threshold": pred_use_threshold,
                                "pred_residual_threshold": pred_residual_threshold,
                                "truth_use_threshold": TRUTH_USE_THRESHOLD,
                                "truth_residual_threshold": TRUTH_RESIDUAL_THRESHOLD,
                                "score": score_rows(
                                    rows,
                                    pred_use_threshold=pred_use_threshold,
                                    pred_residual_threshold=pred_residual_threshold,
                                ),
                            }
                            scored.append(result)
            if reduced_grid:
                break
        if reduced_grid:
            break

    scored.sort(key=metric_sort_key)
    passing = [item for item in scored if item["score"]["pass_decision_rule"]]
    total_wall_time = time.perf_counter() - start
    metrics_path = WORKSPACE / f"{run_id}_metrics.json"
    report_path = WORKSPACE / f"{run_id}_report.md"
    output = {
        "schema": "C2-broader-trace-calibration-sweep-v1",
        "run_id": run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "metrics_path": str(metrics_path),
        "report_path": str(report_path),
        "decision": {
            "calibration_rescuable": bool(passing),
            "recommendation": "calibration_rescuable" if passing else "structural_stop_for_oja_diagnostics_on_this_trace",
            "decision_rule": {
                "balanced_accuracy_min": DECISION_MIN_BALANCED_ACCURACY,
                "false_use_rate_max": DECISION_MAX_FALSE_USE_RATE,
                "false_skip_rate_max": DECISION_MAX_FALSE_SKIP_RATE,
                "truth_labels": "exact SVD labels with C1/C3 thresholds; ambiguous truth rows excluded",
            },
        },
        "grid": {
            "ranks": ranks,
            "oja_lrs": oja_lrs,
            "rhos": rhos,
            "scopes": ["raw", "row_norm", "combined"],
            "pred_use_thresholds": pred_use_thresholds,
            "pred_residual_thresholds": pred_residual_thresholds,
            "truth_use_threshold": TRUTH_USE_THRESHOLD,
            "truth_residual_threshold": TRUTH_RESIDUAL_THRESHOLD,
            "reduced_grid": reduced_grid,
            "store_factors": False,
        },
        "runtime": {
            "total_wall_time_sec": total_wall_time,
            "trace_runs_completed": len(trace_summaries),
            "scored_configs": len(scored),
        },
        "commands": commands,
        "trace_summaries": trace_summaries,
        "best": scored[0] if scored else None,
        "passing_configs": passing[:25],
        "top_configs": scored[:25],
        "all_scored_configs": scored,
    }
    metrics_path.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report_path.write_text(render_report(output), encoding="utf-8")
    if args.append_main_report:
        append_main_report(output)
    return output


def render_score_row(item: dict[str, object]) -> str:
    score = item["score"]
    return (
        "| "
        + " | ".join(
            [
                str(item["rank"]),
                fmt(item["oja_lr"]),
                fmt(item["rho"]),
                str(item["scope"]),
                fmt(item["pred_use_threshold"]),
                fmt(item["pred_residual_threshold"]),
                fmt(score["balanced_accuracy"]),
                fmt(score["false_use_rate"]),
                fmt(score["false_skip_rate"]),
                f"{score['tp']}/{score['tn']}/{score['fp']}/{score['fn']}",
                str(score["definite_n"]),
                str(score["pass_decision_rule"]),
            ]
        )
        + " |"
    )


def render_report(output: dict[str, object]) -> str:
    best = output["best"]
    decision = output["decision"]
    runtime = output["runtime"]
    grid = output["grid"]
    lines = [
        f"# C2 Broader Trace Calibration Sweep: `{output['run_id']}`",
        "",
        "## Summary",
        "",
        "This is a CPU-only static diagnostic sweep over the broader Fashion-MNIST hybrid-model gradient trace. It does not train or evaluate an Oja optimizer and makes no convergence claim.",
        "",
        f"Decision: **{decision['recommendation']}**.",
    ]
    if best is not None:
        score = best["score"]
        lines.extend(
            [
                f"Best predeclared config reached balanced accuracy `{fmt(score['balanced_accuracy'])}`, false-use rate `{fmt(score['false_use_rate'])}`, and false-skip rate `{fmt(score['false_skip_rate'])}` on non-ambiguous exact-SVD labels.",
                "",
            ]
        )
    lines.extend(
        [
            "## Grid",
            "",
            f"- Ranks: `{grid['ranks']}`.",
            f"- Oja learning rates: `{grid['oja_lrs']}`.",
            f"- Lazy-SVD rho values: `{grid['rhos']}`.",
            f"- Scoring scopes: `{grid['scopes']}`.",
            f"- Oja prediction use thresholds: `{grid['pred_use_thresholds']}`.",
            f"- Oja prediction residual thresholds: `{grid['pred_residual_thresholds']}`.",
            f"- Truth labels: exact SVD labels at use `{grid['truth_use_threshold']}` and residual `{grid['truth_residual_threshold']}`; ambiguous truth labels are excluded.",
            f"- Grid reduced for runtime: `{grid['reduced_grid']}`.",
            f"- Factor storage: `{grid['store_factors']}`.",
            "",
            "## Top Scored Configs",
            "",
            "| Rank | Oja lr | Rho | Scope | Use th. | Residual th. | Bal. acc. | False-use | False-skip | TP/TN/FP/FN | Definite n | Pass |",
            "|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for item in output["top_configs"][:12]:
        lines.append(render_score_row(item))
    lines.extend(
        [
            "",
            "## Runtime And Artifacts",
            "",
            f"- Total wall time: `{fmt(runtime['total_wall_time_sec'])}` sec.",
            f"- Trace runs completed: `{runtime['trace_runs_completed']}`.",
            f"- Scored configs: `{runtime['scored_configs']}`.",
            f"- Metrics JSON: `{output['metrics_path']}`.",
            f"- Report: `{output['report_path']}`.",
            f"- Per-run trace metrics/logs are listed in the metrics JSON; no factor `.pt` artifacts were written by this sweep.",
            "",
            "## Commands",
            "",
            "```bash",
            *output["commands"],
            "```",
            "",
            "## Limitations",
            "",
            "- Predictor thresholds were calibrated against fixed C1/C3 exact-SVD labels from the same static trace protocol.",
            "- This is still a static diagnostic over gradient traces from Adam as a gradient source, not an optimizer training test.",
            "- Single seed and one Fashion-MNIST hybrid model; results decide only the next C2 gate on this trace.",
            "",
            "## Next Gate Recommendation",
            "",
        ]
    )
    if decision["calibration_rescuable"]:
        lines.append("Calibration-rescuable: hand the passing configs to critic review or a narrower follow-up trace before any optimizer claim.")
    else:
        lines.append("Structural stop for Oja diagnostics on this trace: the predeclared calibration grid did not satisfy the false-use/false-skip decision rule.")
    lines.append("")
    return "\n".join(lines)


def append_main_report(output: dict[str, object]) -> None:
    best = output["best"]
    decision = output["decision"]
    runtime = output["runtime"]
    with MAIN_REPORT.open("a", encoding="utf-8") as f:
        f.write("\n\n")
        f.write(f"## C2 Broader Trace Calibration Sweep Update: {output['run_id']}\n\n")
        f.write(f"- Report: `{output['report_path']}`\n")
        f.write(f"- Metrics: `{output['metrics_path']}`\n")
        f.write(f"- Decision: `{decision['recommendation']}`; calibration-rescuable: `{decision['calibration_rescuable']}`\n")
        if best is not None:
            score = best["score"]
            f.write(
                "- Best config: "
                f"rank `{best['rank']}`, oja_lr `{fmt(best['oja_lr'])}`, rho `{fmt(best['rho'])}`, scope `{best['scope']}`, "
                f"use threshold `{fmt(best['pred_use_threshold'])}`, residual threshold `{fmt(best['pred_residual_threshold'])}`; "
                f"balanced accuracy `{fmt(score['balanced_accuracy'])}`, false-use `{fmt(score['false_use_rate'])}`, false-skip `{fmt(score['false_skip_rate'])}`.\n"
            )
        f.write(
            f"- Runtime: `{fmt(runtime['total_wall_time_sec'])}` sec for `{runtime['trace_runs_completed']}` trace runs and `{runtime['scored_configs']}` scored configs; factor storage disabled.\n"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=utc_run_id("C2_broader_trace_calibration_sweep"))
    parser.add_argument("--dataset-path", default="/data/vision/fashion_mnist")
    parser.add_argument("--ranks", default=",".join(str(v) for v in DEFAULT_RANKS))
    parser.add_argument("--oja-lrs", default=",".join(str(v) for v in DEFAULT_OJA_LRS))
    parser.add_argument("--rhos", default=",".join(str(v) for v in DEFAULT_RHOS))
    parser.add_argument("--pred-use-thresholds", default=",".join(str(v) for v in DEFAULT_PRED_USE_THRESHOLDS))
    parser.add_argument("--pred-residual-thresholds", default=",".join(str(v) for v in DEFAULT_PRED_RESIDUAL_THRESHOLDS))
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--svd-window", type=int, default=32)
    parser.add_argument("--svd-period", type=int, default=20)
    parser.add_argument("--beta", type=float, default=0.95)
    parser.add_argument("--optimizer", choices=("adam", "sgd"), default="adam")
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--seed", type=int, default=20260501)
    parser.add_argument("--dataset-limit", type=int, default=20000)
    parser.add_argument("--min-eligible-tensors", type=int, default=6)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--torch-num-threads", type=int, default=4)
    parser.add_argument("--max-total-wall-time-sec", type=float, default=2700.0)
    parser.add_argument("--append-main-report", action="store_true")
    return parser.parse_args()


def main() -> None:
    output = run_sweep(parse_args())
    best = output["best"]
    printable = {
        "run_id": output["run_id"],
        "decision": output["decision"],
        "best": best,
        "runtime": output["runtime"],
        "metrics_path": output["metrics_path"],
        "report_path": output["report_path"],
    }
    print(json.dumps(printable, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
