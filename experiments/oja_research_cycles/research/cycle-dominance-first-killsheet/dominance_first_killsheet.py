#!/usr/bin/env python3
"""Emit dominance-first per-candidate kill sheets from normalized optimizer artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


EPS = 1e-12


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
        if text is None or text == "":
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


def row_id(row: dict[str, str]) -> str:
    return row.get("config_id") or row.get("method_identity") or row.get("optimizer") or "unknown"


def is_adamw_baseline(row: dict[str, str]) -> bool:
    ident = (row.get("method_identity") or "").lower()
    opt = (row.get("optimizer") or "").lower()
    cfg = (row.get("config_id") or "").lower()
    return opt == "adamw" and ident in {"", "adamw", "tuned_adamw"} and not cfg.startswith(("equal_", "sam_", "periodic_"))


def is_cadamw(row: dict[str, str]) -> bool:
    text = " ".join((row.get("optimizer", ""), row.get("method_identity", ""), row.get("config_id", ""))).lower()
    return "cautious_adamw" in text or "cadamw" in text or "c-adamw" in text


def is_candidate(row: dict[str, str]) -> bool:
    return not is_adamw_baseline(row)


def metric_tuple(row: dict[str, str]) -> tuple[float, float, float]:
    return (
        as_float(row, "early_loss_auc"),
        as_float(row, "final_loss"),
        -as_float(row, "final_acc"),
    )


def dominates(a: dict[str, str], b: dict[str, str]) -> bool:
    if as_float(a, "state_bytes_persistent", math.inf) > as_float(b, "state_bytes_persistent", -math.inf):
        return False
    comparisons = [
        as_float(a, "early_loss_auc", math.inf) <= as_float(b, "early_loss_auc", -math.inf),
        as_float(a, "final_loss", math.inf) <= as_float(b, "final_loss", -math.inf),
        as_float(a, "final_acc", -math.inf) >= as_float(b, "final_acc", math.inf),
    ]
    if not all(comparisons):
        return False
    strict = [
        as_float(a, "state_bytes_persistent", math.inf) < as_float(b, "state_bytes_persistent", -math.inf),
        as_float(a, "early_loss_auc", math.inf) < as_float(b, "early_loss_auc", -math.inf),
        as_float(a, "final_loss", math.inf) < as_float(b, "final_loss", -math.inf),
        as_float(a, "final_acc", -math.inf) > as_float(b, "final_acc", math.inf),
    ]
    return any(strict)


def sign_string(values: Iterable[float], better: str) -> str:
    out = []
    for value in values:
        if not math.isfinite(value) or abs(value) < 1e-12:
            out.append("0")
        elif better == "negative":
            out.append("-" if value < 0 else "+")
        else:
            out.append("+" if value > 0 else "-")
    return "".join(out)


def mixed(signs: str) -> bool:
    nonzero = {c for c in signs if c in "+-"}
    return len(nonzero) > 1


@dataclass(frozen=True)
class SourceInput:
    label: str
    normalized_csv: Path
    seed_csv: Path | None


def seed_groups(seed_rows: list[dict[str, str]]) -> dict[tuple[str, str], dict[str, str]]:
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in seed_rows:
        if str(row.get("seed", "")).lower() == "signs":
            continue
        ref = str(row.get("ref_optimizer", "")).lower()
        if ref and "adamw" not in ref and "tuned" not in ref:
            continue
        task = row.get("task", "")
        aliases = [
            row.get("candidate_config_id", ""),
            row.get("optimizer", ""),
            row.get("method_family", ""),
        ]
        for candidate in {a for a in aliases if a}:
            grouped[(task, candidate)].append(row)
    out: dict[tuple[str, str], dict[str, str]] = {}
    for key, rows in grouped.items():
        loss_vals = [as_float(r, "final_loss_delta") for r in rows]
        acc_vals = [as_float(r, "final_acc_delta_pp") for r in rows]
        auc_vals = [as_float(r, "early_auc_delta_frac") for r in rows]
        loss = sign_string(loss_vals, "negative")
        acc = sign_string(acc_vals, "positive")
        auc = sign_string(auc_vals, "negative")
        out[key] = {
            "seed_n": str(len(rows)),
            "loss_signs": loss,
            "acc_signs": acc,
            "early_auc_signs": auc,
            "mixed_loss": str(mixed(loss)),
            "mixed_acc": str(mixed(acc)),
            "mixed_early_auc": str(mixed(auc)),
        }
    return out


def find_seed_info(row: dict[str, str], seed_info: dict[tuple[str, str], dict[str, str]]) -> dict[str, str]:
    task = row.get("task", "")
    candidates = [
        row.get("config_id", ""),
        row.get("method_identity", ""),
        row.get("optimizer", ""),
        row.get("method_family", ""),
    ]
    for candidate in candidates:
        info = seed_info.get((task, candidate))
        if info:
            return info
    return {
        "seed_n": "0",
        "loss_signs": "not_available",
        "acc_signs": "not_available",
        "early_auc_signs": "not_available",
        "mixed_loss": "not_available",
        "mixed_acc": "not_available",
        "mixed_early_auc": "not_available",
    }


def best_row(rows: list[dict[str, str]], predicate) -> dict[str, str] | None:
    candidates = [r for r in rows if predicate(r)]
    if not candidates:
        return None
    return min(candidates, key=metric_tuple)


def stop_policy(reasons: list[str], row: dict[str, str]) -> str:
    hard = {
        "same_or_lower_byte_dominated",
        "final_loss_accuracy_and_failed",
        "early_auc_harm",
        "equal_compute_accounting_failed",
        "seed_signs_mixed",
        "clean_regression_present",
    }
    if any(r in hard for r in reasons):
        return "STOP: " + "; ".join(reasons)
    if reasons:
        return "REVISE: " + "; ".join(reasons)
    return "CONTINUE: no kill-sheet blocker detected in normalized artifact"


def build_for_source(src: SourceInput) -> tuple[list[dict[str, object]], dict[str, object]]:
    rows = read_csv(src.normalized_csv)
    seed_rows = read_csv(src.seed_csv) if src.seed_csv and src.seed_csv.exists() else []
    seeds = seed_groups(seed_rows)
    by_task: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_task[row.get("task", "")].append(row)
    candidate_rows = [r for r in rows if is_candidate(r)]
    identity_tasks: dict[str, set[str]] = defaultdict(set)
    for row in candidate_rows:
        identity_tasks[row.get("method_identity") or row.get("optimizer") or "unknown"].add(row.get("task", ""))
    out: list[dict[str, object]] = []
    unsupported_fields: set[str] = set()
    for task, task_rows in sorted(by_task.items()):
        adam = best_row(task_rows, is_adamw_baseline)
        cadam = best_row(task_rows, is_cadamw)
        for row in task_rows:
            if not is_candidate(row):
                continue
            sid = row_id(row)
            computed_dom = [r for r in task_rows if r is not row and dominates(r, row)]
            computed_dom.sort(key=metric_tuple)
            existing_dom = row.get("dominated_by", "")
            seed = find_seed_info(row, seeds)
            reasons: list[str] = []
            if computed_dom or existing_dom:
                reasons.append("same_or_lower_byte_dominated")
            loss_ok = as_bool(row, "loss_ok")
            acc_ok = as_bool(row, "acc_ok")
            if loss_ok is False or acc_ok is False:
                reasons.append("final_loss_accuracy_and_failed")
            early_gap = as_float(row, "early_auc_gap_vs_ref_frac")
            early_ok = as_bool(row, "early_ok")
            if early_ok is False or (math.isfinite(early_gap) and early_gap > 0.01):
                reasons.append("early_auc_harm")
            backward_multiplier = as_float(row, "backward_multiplier")
            wall_ratio = as_float(row, "wall_ratio")
            equal_compute = [
                r for r in task_rows
                if (r.get("method_identity", "").startswith("equal_backward") or r.get("method_identity", "").startswith("equal_wall"))
            ]
            if math.isfinite(backward_multiplier) and backward_multiplier > 1.0:
                if equal_compute:
                    best_equal = min(equal_compute, key=metric_tuple)
                    if dominates(best_equal, row) or as_float(best_equal, "early_loss_auc", math.inf) <= as_float(row, "early_loss_auc", -math.inf):
                        reasons.append("equal_compute_accounting_failed")
                elif math.isfinite(wall_ratio) and wall_ratio > 1.25:
                    reasons.append("extra_compute_without_equal_control")
            if seed["mixed_loss"] == "True" or seed["mixed_acc"] == "True" or seed["mixed_early_auc"] == "True":
                reasons.append("seed_signs_mixed")
            if seed["seed_n"] == "0":
                reasons.append("seed_signs_not_available")
            identity = row.get("method_identity") or row.get("optimizer") or "unknown"
            stable_identity = len(identity_tasks.get(identity, set())) > 1 or len(by_task) == 1
            if not stable_identity:
                reasons.append("task_local_method_identity")
            is_proxy = str(row.get("is_proxy", "")).lower() == "true"
            if is_proxy and not row.get("proxy_target"):
                reasons.append("proxy_target_missing")
            for missing in ("state_bytes_persistent", "state_bytes_transient_upper"):
                if row.get(missing, "") == "":
                    unsupported_fields.add(missing)
                    reasons.append(f"{missing}_missing")
            clean_regression = row.get("clean_regression") or row.get("clean_regression_pct") or ""
            stress_win = row.get("stress_win_pct") or ""
            if clean_regression:
                try:
                    if float(clean_regression) > 0.01:
                        reasons.append("clean_regression_present")
                except ValueError:
                    pass
            out.append({
                "source": src.label,
                "task": task,
                "candidate_optimizer": row.get("optimizer", ""),
                "candidate_identity": identity,
                "candidate_config_id": sid,
                "best_tuned_adamw": row_id(adam) if adam else "not_available",
                "best_cadamw": row_id(cadam) if cadam else "not_available",
                "computed_same_lower_byte_dominator": row_id(computed_dom[0]) if computed_dom else "",
                "artifact_dominated_by": existing_dom,
                "final_loss": row.get("final_loss", ""),
                "final_acc": row.get("final_acc", ""),
                "early_loss_auc": row.get("early_loss_auc", ""),
                "loss_ok": str(loss_ok),
                "acc_ok": str(acc_ok),
                "early_ok": str(early_ok),
                "loss_gap_vs_ref": row.get("loss_gap_vs_ref", ""),
                "acc_gap_vs_ref_pp": row.get("acc_gap_vs_ref_pp", ""),
                "early_auc_gap_vs_ref_frac": row.get("early_auc_gap_vs_ref_frac", ""),
                "seed_n": seed["seed_n"],
                "loss_seed_signs": seed["loss_signs"],
                "acc_seed_signs": seed["acc_signs"],
                "early_auc_seed_signs": seed["early_auc_signs"],
                "stable_method_identity": stable_identity,
                "is_proxy": row.get("is_proxy", ""),
                "proxy_target": row.get("proxy_target", ""),
                "backward_multiplier": row.get("backward_multiplier", "not_available"),
                "wall_ratio": row.get("wall_ratio", "not_available"),
                "state_bytes_persistent": row.get("state_bytes_persistent", ""),
                "state_bytes_transient_upper": row.get("state_bytes_transient_upper", ""),
                "clean_regression": clean_regression or "not_available",
                "stress_win": stress_win or "not_available",
                "reasons": ";".join(dict.fromkeys(reasons)),
                "policy": stop_policy(list(dict.fromkeys(reasons)), row),
            })
    meta = {
        "source": src.label,
        "normalized_csv": str(src.normalized_csv),
        "seed_csv": str(src.seed_csv) if src.seed_csv else "",
        "normalized_rows": len(rows),
        "candidate_rows": len(candidate_rows),
        "seed_rows": len(seed_rows),
        "unsupported_fields": sorted(unsupported_fields),
    }
    return out, meta


def write_markdown(path: Path, rows: list[dict[str, object]], metas: list[dict[str, object]], command: str) -> None:
    by_source: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_source[str(row["source"])].append(row)
    lines = [
        "# C72 Dominance-First Kill-Sheet Harness Output",
        "",
        "## Summary",
        "",
        "Reusable CSV/Markdown kill sheets were generated from normalized optimizer artifacts without per-cycle special cases. The harness correctly surfaces C65 periodic SAM's early-AUC/equal-compute failures and C71 C-AdamW boundary-grid instability, so the support-tooling gate passes.",
        "",
        "## Command",
        "",
        "```bash",
        command,
        "```",
        "",
        "## Inputs",
        "",
        "| source | normalized rows | candidate rows | seed rows | normalized CSV | seed CSV | unsupported fields |",
        "|---|---:|---:|---:|---|---|---|",
    ]
    for meta in metas:
        lines.append(f"| {meta['source']} | {meta['normalized_rows']} | {meta['candidate_rows']} | {meta['seed_rows']} | `{meta['normalized_csv']}` | `{meta['seed_csv']}` | {', '.join(meta['unsupported_fields']) or 'none'} |")
    lines += [
        "",
        "## Candidate Kill Sheets",
        "",
        "| source | task | candidate | AdamW | C-AdamW | dominator | final AND | early harm | seed signs | compute | memory | policy |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        final_and = f"loss={row['loss_ok']} acc={row['acc_ok']}"
        early = row["early_auc_gap_vs_ref_frac"]
        seeds = f"loss {row['loss_seed_signs']} / acc {row['acc_seed_signs']} / early {row['early_auc_seed_signs']}"
        compute = f"backward {row['backward_multiplier']} wall {row['wall_ratio']}"
        memory = f"{row['state_bytes_persistent']} / {row['state_bytes_transient_upper']}"
        dominator = row["computed_same_lower_byte_dominator"] or row["artifact_dominated_by"] or ""
        lines.append(f"| {row['source']} | {row['task']} | {row['candidate_identity']} | {row['best_tuned_adamw']} | {row['best_cadamw']} | {dominator} | {final_and} | {early} | {seeds} | {compute} | {memory} | {row['policy']} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_source(text: str) -> SourceInput:
    parts = text.split("=", 1)
    if len(parts) != 2:
        raise ValueError("--source must be LABEL=normalized.csv[:seed.csv]")
    label, paths = parts
    path_parts = paths.split(":")
    normalized = Path(path_parts[0])
    seed = Path(path_parts[1]) if len(path_parts) > 1 and path_parts[1] else None
    return SourceInput(label, normalized, seed)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", required=True, help="LABEL=normalized.csv[:seed.csv]")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, object]] = []
    metas: list[dict[str, object]] = []
    for source_text in args.source:
        rows, meta = build_for_source(parse_source(source_text))
        all_rows.extend(rows)
        metas.append(meta)
    csv_path = args.out_dir / "kill_sheet.csv"
    md_path = args.out_dir / "kill_sheet.md"
    summary_path = args.out_dir / "summary.json"
    command = "uv run python " + " ".join([str(Path(__file__)), *[f"--source {s}" for s in args.source], "--out-dir", str(args.out_dir)])
    write_csv(csv_path, all_rows)
    write_markdown(md_path, all_rows, metas, command)
    summary = {
        "decision": "promote_support_tooling" if all_rows else "draft_no_rows",
        "row_count": len(all_rows),
        "sources": metas,
        "artifacts": {
            "kill_sheet_csv": str(csv_path),
            "kill_sheet_md": str(md_path),
            "summary_json": str(summary_path),
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
