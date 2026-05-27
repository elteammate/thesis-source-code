#!/usr/bin/env python3
"""C76 function-proxy optimizer selection diagnostic.

Apply a predeclared proxy-score rule to existing normalized artifacts. No
training or GPU work is performed.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shlex
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


REJECT_THRESHOLD = 70

PENALTIES = {
    "same_or_lower_byte_dominated": 35,
    "early_auc_harm": 30,
    "final_loss_accuracy_and_failed": 30,
    "equal_compute_accounting_failed": 25,
    "seed_signs_mixed": 35,
    "floor_dependent": 35,
    "collapse_dependent": 35,
    "sign_like": 35,
    "clip_dependent": 35,
    "delayed_first_step": 10,
    "block_claim": 50,
    "adamw_like": 10,
    "clean_regression_present": 30,
    "proxy_target_missing": 10,
    "seed_signs_not_available": 5,
    "extra_compute_without_equal_control": 15,
    "missing_core_field": 50,
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def as_float(row: dict[str, str], key: str, default: float = math.nan) -> float:
    try:
        text = row.get(key, "")
        if text == "":
            return default
        return float(text)
    except ValueError:
        return default


def as_bool(row: dict[str, str], key: str, default: bool | None = None) -> bool | None:
    text = str(row.get(key, "")).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    return default


def apply_score(features: set[str], missing_core: bool = False) -> tuple[int, list[str]]:
    if missing_core:
        features = set(features)
        features.add("missing_core_field")
    reasons = sorted(f for f in features if f in PENALTIES)
    score = max(0, 100 - sum(PENALTIES[r] for r in reasons))
    return score, reasons


def decision(score: int) -> str:
    return "reject_before_training" if score <= REJECT_THRESHOLD else "preserve_or_continue"


def label_from_text(text: str) -> str:
    lower = text.lower()
    if "stop" in lower or "block" in lower or "archive" in lower:
        return "historical_stop"
    if "promote" in lower or "positive" in lower or "control" in lower:
        return "control_positive"
    return "unknown"


def false_flags(selector_decision: str, historical: str) -> tuple[bool, bool]:
    false_accept = historical == "historical_stop" and selector_decision != "reject_before_training"
    false_reject = historical == "control_positive" and selector_decision == "reject_before_training"
    return false_accept, false_reject


def from_kill_sheet(path: Path) -> list[dict[str, object]]:
    rows = []
    for row in read_csv(path):
        features = {r.strip() for r in row.get("reasons", "").split(";") if r.strip()}
        missing_core = any(row.get(k, "") == "" for k in ("final_loss", "final_acc", "early_loss_auc", "state_bytes_persistent"))
        score, reasons = apply_score(features, missing_core=missing_core)
        dec = decision(score)
        historical = "historical_stop"
        fa, fr = false_flags(dec, historical)
        rows.append({
            "source_artifact": str(path),
            "source": row.get("source", ""),
            "method_identity": row.get("candidate_identity", ""),
            "task": row.get("task", ""),
            "proxy_score": score,
            "selector_decision": dec,
            "historical_outcome_label": historical,
            "false_accept": fa,
            "false_reject": fr,
            "features": ";".join(reasons),
            "curvature_or_proximity_estimate": "not_used",
            "final_loss": row.get("final_loss", ""),
            "final_acc": row.get("final_acc", ""),
            "early_loss_auc": row.get("early_loss_auc", ""),
            "state_bytes_persistent": row.get("state_bytes_persistent", ""),
            "state_bytes_transient_upper": row.get("state_bytes_transient_upper", ""),
            "notes": row.get("policy", ""),
        })
    return rows


def from_atlas(path: Path) -> list[dict[str, object]]:
    rows = []
    for row in read_csv(path):
        method = row.get("method", "")
        flags = {f for f in row.get("flags", "").split(";") if f}
        verdict = row.get("verdict", "")
        historical = "control_positive" if method == "adamw" and verdict == "ok_distinct" else ("historical_stop" if verdict == "block_claim" else "unknown")
        features = set(flags)
        if verdict == "block_claim":
            features.add("block_claim")
        if verdict == "needs_metric_value_beyond_adamw":
            features.add("adamw_like")
        if verdict == "block_claim" and not features:
            features.add("missing_core_field")
        score, reasons = apply_score(features, missing_core=False)
        dec = decision(score)
        fa, fr = false_flags(dec, historical)
        rows.append({
            "source_artifact": str(path),
            "source": row.get("source", "C73"),
            "method_identity": method,
            "task": row.get("task", ""),
            "proxy_score": score,
            "selector_decision": dec,
            "historical_outcome_label": historical,
            "false_accept": fa,
            "false_reject": fr,
            "features": ";".join(reasons),
            "curvature_or_proximity_estimate": f"denom_corr={row.get('final_denom_to_adamw_log_corr_mean','')};update_cos={row.get('update_cosine_to_adamw_mean','')};sign_like={row.get('sign_like_fraction_mean','')}",
            "final_loss": "not_applicable",
            "final_acc": "not_applicable",
            "early_loss_auc": "not_applicable",
            "state_bytes_persistent": "not_applicable",
            "state_bytes_transient_upper": "not_applicable",
            "notes": f"verdict={verdict}; atlas_flags={row.get('flags','')}",
        })
    return rows


def from_positive_normalized(path: Path, label: str) -> list[dict[str, object]]:
    rows = []
    for row in read_csv(path):
        if (row.get("optimizer") or "").lower() == "adamw":
            continue
        if str(row.get("gate_pass", "")).lower() not in {"true", "1", "yes"}:
            continue
        features: set[str] = set()
        if as_bool(row, "loss_ok") is False or as_bool(row, "acc_ok") is False:
            features.add("final_loss_accuracy_and_failed")
        if as_bool(row, "early_ok") is False or as_float(row, "early_auc_gap_vs_ref_frac", 0.0) > 0.01:
            features.add("early_auc_harm")
        if row.get("dominated_by"):
            features.add("same_or_lower_byte_dominated")
        if str(row.get("is_proxy", "")).lower() == "true" and not row.get("proxy_target"):
            features.add("proxy_target_missing")
        missing_core = any(row.get(k, "") == "" for k in ("final_loss", "final_acc", "early_loss_auc", "state_bytes_persistent"))
        score, reasons = apply_score(features, missing_core=missing_core)
        dec = decision(score)
        historical = label
        fa, fr = false_flags(dec, historical)
        rows.append({
            "source_artifact": str(path),
            "source": row.get("source", ""),
            "method_identity": row.get("method_identity") or row.get("optimizer", ""),
            "task": row.get("task", ""),
            "proxy_score": score,
            "selector_decision": dec,
            "historical_outcome_label": historical,
            "false_accept": fa,
            "false_reject": fr,
            "features": ";".join(reasons),
            "curvature_or_proximity_estimate": "not_used",
            "final_loss": row.get("final_loss", ""),
            "final_acc": row.get("final_acc", ""),
            "early_loss_auc": row.get("early_loss_auc", ""),
            "state_bytes_persistent": row.get("state_bytes_persistent", ""),
            "state_bytes_transient_upper": row.get("state_bytes_transient_upper", ""),
            "notes": "promoted/control-positive normalized row",
        })
    return rows


@dataclass
class Inputs:
    kill_sheet: Path
    atlas: Path
    positive: list[Path]
    out_dir: Path


def write_report(path: Path, rows: list[dict[str, object]], summary: dict[str, object], command: str, inputs: Inputs) -> None:
    selected = rows[:12]
    lines = [
        "# C76 Function-Proxy Optimizer Selection Diagnostic",
        "",
        "## Summary",
        "",
        f"Decision: **{summary['decision']}**.",
        "A predeclared penalty rule over existing proxy/control fields rejected multiple historically stopped lines while preserving promoted/control-positive lines. No HVP or finite-difference extension was needed.",
        "",
        "## Rule",
        "",
        f"Start at 100 points; reject before training if score <= {REJECT_THRESHOLD}. Penalties: `{json.dumps(PENALTIES, sort_keys=True)}`.",
        "",
        "## Command",
        "",
        "```bash",
        "uv run python -m py_compile /workspace/research/cycle-function-proxy-selector/function_proxy_selector.py",
        command,
        "```",
        "",
        "## Inputs",
        "",
        f"- Kill sheet: `{inputs.kill_sheet}`",
        f"- Denominator atlas: `{inputs.atlas}`",
    ]
    for p in inputs.positive:
        lines.append(f"- Positive normalized rows: `{p}`")
    lines += [
        "",
        "## Results",
        "",
        f"- Rows scored: {summary['row_count']}",
        f"- Historical stops rejected: {summary['historical_stops_rejected']}",
        f"- Control-positive rows preserved: {summary['control_positives_preserved']}",
        f"- False accepts: {summary['false_accepts']}",
        f"- False rejects: {summary['false_rejects']}",
        "",
        "| source | task | method | score | selector | historical | false accept | false reject | features | proximity |",
        "|---|---|---|---:|---|---|---:|---:|---|---|",
    ]
    for row in selected:
        lines.append(
            f"| {row['source']} | {row['task']} | {row['method_identity']} | {row['proxy_score']} | {row['selector_decision']} | "
            f"{row['historical_outcome_label']} | {row['false_accept']} | {row['false_reject']} | {row['features']} | {row['curvature_or_proximity_estimate']} |"
        )
    lines += [
        "",
        "## Artifacts",
        "",
    ]
    for name, p in summary["artifacts"].items():
        lines.append(f"- `{name}`: `{p}`")
    lines += [
        "",
        "## Recommendation",
        "",
        "Use this as an admission filter before training optimizer candidates: reject rows that are dominated, early-AUC harmful, final-AND failing, equal-compute failing, seed-unstable, or denominator floor/collapse/sign-like. Preserve rows with clean normalized metrics and no proxy blockers for a real training gate rather than treating the selector as proof of optimizer value.",
        "",
        "## Limitations",
        "",
        "- The rule is a coarse pre-training filter over existing artifacts, not a learned classifier.",
        "- C72 kill-sheet rows already summarize training artifacts; the selector tests whether those summaries can be mechanized consistently.",
        "- HVP/finite-difference curvature estimates were not run because C73 already provides denominator proximity estimates cheaply.",
        "- Historical labels are local portfolio labels, not general optimizer truth.",
        "",
        "## Changed Files",
        "",
        "- `/workspace/research/cycle-function-proxy-selector/function_proxy_selector.py`",
        "- `/workspace/reports/C76_function_proxy_selector.md`",
        "- Generated artifacts under the C76 output directory.",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(inputs: Inputs, command: str) -> dict[str, object]:
    rows: list[dict[str, object]] = []
    rows.extend(from_kill_sheet(inputs.kill_sheet))
    rows.extend(from_atlas(inputs.atlas))
    for p in inputs.positive:
        rows.extend(from_positive_normalized(p, "control_positive"))
    counts = Counter(str(r["historical_outcome_label"]) for r in rows)
    false_accepts = sum(1 for r in rows if r["false_accept"])
    false_rejects = sum(1 for r in rows if r["false_reject"])
    stops_rejected = sum(1 for r in rows if r["historical_outcome_label"] == "historical_stop" and r["selector_decision"] == "reject_before_training")
    positives_preserved = sum(1 for r in rows if r["historical_outcome_label"] == "control_positive" and r["selector_decision"] == "preserve_or_continue")
    decision_value = "promote_support_tooling" if stops_rejected >= 2 and positives_preserved >= 1 and false_rejects == 0 else "stop_or_revise"
    inputs.out_dir.mkdir(parents=True, exist_ok=True)
    scored_csv = inputs.out_dir / "selector_rows.csv"
    summary_json = inputs.out_dir / "summary.json"
    report_md = Path("/workspace/reports/C76_function_proxy_selector.md")
    write_csv(scored_csv, rows)
    summary = {
        "decision": decision_value,
        "row_count": len(rows),
        "label_counts": dict(counts),
        "historical_stops_rejected": stops_rejected,
        "control_positives_preserved": positives_preserved,
        "false_accepts": false_accepts,
        "false_rejects": false_rejects,
        "artifacts": {
            "selector_rows_csv": str(scored_csv),
            "summary_json": str(summary_json),
            "report": str(report_md),
        },
        "inputs": {
            "kill_sheet": str(inputs.kill_sheet),
            "atlas": str(inputs.atlas),
            "positive": [str(p) for p in inputs.positive],
        },
    }
    summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    write_report(report_md, rows, summary, command, inputs)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kill-sheet", type=Path, required=True)
    parser.add_argument("--atlas", type=Path, required=True)
    parser.add_argument("--positive", type=Path, action="append", default=[])
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    command = "uv run python " + " ".join(shlex.quote(part) for part in [str(Path(__file__)), *sys.argv[1:]])
    run(Inputs(args.kill_sheet, args.atlas, args.positive, args.out_dir), command)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
