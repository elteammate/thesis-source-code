#!/usr/bin/env python3
"""Normalize optimizer probe artifacts for equal-compute diagnostics.

The adapter intentionally uses column synonyms and within-artifact controls
instead of cycle-specific parsing code. A tiny JSON input manifest may point it
at historical row tables; future cycles can pass their own CSV files directly.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = ROOT / "historical_inputs.json"
DEFAULT_OUTDIR = ROOT / "artifacts"

LOWER_BETTER = ("early_loss_auc", "wall_normalized_early_loss_auc", "final_loss")
HIGHER_BETTER = ("final_acc",)
TOL = 1e-12


def first_present(row: dict[str, str], names: tuple[str, ...]) -> str | None:
    for name in names:
        if name in row and row[name] not in ("", "nan", "NaN", "None", "null"):
            return row[name]
    return None


def parse_float(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        parsed = float(value)
    except ValueError:
        return None
    if math.isnan(parsed) or math.isinf(parsed):
        return None
    return parsed


def parse_bool(value: str | None) -> bool | None:
    if value is None:
        return None
    lowered = value.strip().lower()
    if lowered in {"true", "1", "yes", "y"}:
        return True
    if lowered in {"false", "0", "no", "n"}:
        return False
    return None


def norm_text(value: str | None) -> str:
    return "" if value is None else value.strip()


def role_from(row: dict[str, str]) -> str:
    family = norm_text(first_present(row, ("method_family", "optimizer", "method_identity"))).lower()
    optimizer = norm_text(first_present(row, ("optimizer", "method_family", "method_identity"))).lower()
    identity = norm_text(first_present(row, ("method_identity", "config_id", "optimizer"))).lower()
    config = norm_text(first_present(row, ("config_id",))).lower()
    joined = " ".join([family, optimizer, identity, config])
    if "equal_backward" in joined:
        return "equal_backward_control"
    if "equal_wall" in joined:
        return "equal_wall_control"
    if family == "adamw" or optimizer == "adamw" or identity == "adamw":
        return "tuned_adamw_control"
    if "cautious_adamw" in joined or "c-adamw" in joined or "cadamw" in joined:
        return "c_adamw_control"
    if "random_filter" in joined or "scalar_norm_control" in joined or "lr_mult" in joined:
        return "other_control"
    return "candidate"


@dataclass
class NormalizedRow:
    source: str
    input_label: str
    input_path: str
    row_index: int
    group_key: str
    task: str
    cell: str
    architecture: str
    method_family: str
    optimizer: str
    method_identity: str
    config_id: str
    control_role: str
    control_of_config_id: str
    is_proxy: bool | None
    proxy_target: str
    lr: float | None
    weight_decay: float | None
    backward_equivalent_units: float | None
    backward_equivalent_multiplier: float | None
    wall_time_sec: float | None
    wall_ratio_vs_tuned_adamw: float | None
    early_loss_auc: float | None
    wall_normalized_early_loss_auc: float | None
    final_loss: float | None
    final_acc: float | None
    persistent_state_bytes: float | None
    transient_state_bytes: float | None
    dominated_by_tuned_adamw: bool
    dominated_by_c_adamw: bool
    dominated_by_same_or_lower_byte_control: bool
    dominated_by_equal_compute_control: bool
    dominance_reasons: str
    missing_fields: str
    adapter_notes: str


def make_group_key(row: dict[str, str]) -> tuple[str, str, str, str, str, str]:
    source = norm_text(first_present(row, ("source", "run_id"))) or "unknown_source"
    cell = norm_text(first_present(row, ("cell", "task_order", "task"))) or "unknown_cell"
    task = norm_text(first_present(row, ("task", "base_task", "cell"))) or "unknown_task"
    condition = norm_text(first_present(row, ("condition", "order_mode"))) or "-"
    architecture = norm_text(first_present(row, ("architecture",))) or "-"
    width = norm_text(first_present(row, ("width",))) or "-"
    return (source, cell, task, condition, architecture, width)


def normalize_csv(path: Path, label: str) -> tuple[list[NormalizedRow], dict[str, Any]]:
    rows: list[NormalizedRow] = []
    diagnostics: dict[str, Any] = {
        "label": label,
        "path": str(path),
        "status": "ok",
        "row_count": 0,
        "adapted_rows": 0,
        "missing_common_columns": [],
        "missing_normalized_outputs": Counter(),
    }
    if not path.exists():
        diagnostics["status"] = "missing_file"
        return rows, diagnostics

    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            diagnostics["status"] = "empty_or_not_csv"
            return rows, diagnostics
        fields = set(reader.fieldnames)
        common_groups = [
            ("method", ("optimizer", "method_family", "method_identity", "config_id")),
            ("metric", ("early_loss_auc", "early_loss_auc_mean", "final_loss", "final_loss_mean")),
            ("state", ("state_bytes_persistent", "state_bytes_persistent_mean", "persistent_bytes")),
        ]
        for group_name, options in common_groups:
            if not any(name in fields for name in options):
                diagnostics["missing_common_columns"].append(group_name)

        for idx, raw in enumerate(reader, start=1):
            diagnostics["row_count"] += 1
            if diagnostics["missing_common_columns"]:
                continue
            source = norm_text(first_present(raw, ("source", "run_id"))) or "unknown_source"
            task = norm_text(first_present(raw, ("task", "base_task", "cell"))) or ""
            cell = norm_text(first_present(raw, ("cell", "task_order", "task"))) or task
            architecture = norm_text(first_present(raw, ("architecture",))) or ""
            method_family = norm_text(first_present(raw, ("method_family", "optimizer", "method_identity")))
            optimizer = norm_text(first_present(raw, ("optimizer", "method_family", "method_identity")))
            method_identity = norm_text(first_present(raw, ("method_identity", "method_family", "optimizer")))
            config_id = norm_text(first_present(raw, ("config_id", "method_identity", "optimizer")))
            group_key = "|".join(make_group_key(raw))
            persistent = parse_float(first_present(raw, ("state_bytes_persistent", "state_bytes_persistent_mean", "persistent_bytes")))
            transient = parse_float(first_present(raw, ("state_bytes_transient_upper", "state_bytes_transient_upper_mean", "transient_bytes")))
            backward_units = parse_float(first_present(raw, ("backward_equivalent_units", "backward_units", "total_backward_calls_mean", "total_backward_calls", "backward_calls")))
            backward_multiplier = parse_float(first_present(raw, ("backward_equivalent_multiplier", "backward_multiplier_mean", "backward_multiplier", "compute_multiplier_mean", "compute_multiplier")))
            wall_time = parse_float(first_present(raw, ("wall_time_sec_mean", "wall_time_sec")))
            wall_ratio = parse_float(first_present(raw, ("wall_ratio_vs_tuned_adamw", "wall_target_ratio_mean", "wall_ratio")))
            early_auc = parse_float(first_present(raw, ("early_loss_auc_mean", "early_loss_auc")))
            wall_norm_auc = parse_float(first_present(raw, ("wall_normalized_early_loss_auc_mean", "wall_normalized_early_loss_auc", "candidate_wall_norm_auc")))
            normalized = NormalizedRow(
                source=source,
                input_label=label,
                input_path=str(path),
                row_index=idx,
                group_key=group_key,
                task=task,
                cell=cell,
                architecture=architecture,
                method_family=method_family,
                optimizer=optimizer,
                method_identity=method_identity,
                config_id=config_id,
                control_role=role_from(raw),
                control_of_config_id=norm_text(first_present(raw, ("control_of_config_id",))),
                is_proxy=parse_bool(first_present(raw, ("is_proxy",))),
                proxy_target=norm_text(first_present(raw, ("proxy_target",))),
                lr=parse_float(first_present(raw, ("lr",))),
                weight_decay=parse_float(first_present(raw, ("weight_decay",))),
                backward_equivalent_units=backward_units,
                backward_equivalent_multiplier=backward_multiplier,
                wall_time_sec=wall_time,
                wall_ratio_vs_tuned_adamw=wall_ratio,
                early_loss_auc=early_auc,
                wall_normalized_early_loss_auc=wall_norm_auc,
                final_loss=parse_float(first_present(raw, ("final_loss_mean", "final_loss"))),
                final_acc=parse_float(first_present(raw, ("final_acc_mean", "final_acc"))),
                persistent_state_bytes=persistent,
                transient_state_bytes=transient,
                dominated_by_tuned_adamw=False,
                dominated_by_c_adamw=False,
                dominated_by_same_or_lower_byte_control=False,
                dominated_by_equal_compute_control=False,
                dominance_reasons="",
                missing_fields="",
                adapter_notes="",
            )
            rows.append(normalized)
            diagnostics["adapted_rows"] += 1
    return rows, diagnostics


def comparison_score(row: NormalizedRow) -> tuple[float, float, float]:
    primary = row.wall_normalized_early_loss_auc
    if primary is None:
        primary = row.early_loss_auc
    if primary is None:
        primary = row.final_loss
    if primary is None:
        primary = float("inf")
    final_loss = row.final_loss if row.final_loss is not None else float("inf")
    acc = row.final_acc if row.final_acc is not None else -float("inf")
    return (primary, final_loss, -acc)


def choose_best(rows: list[NormalizedRow]) -> NormalizedRow | None:
    if not rows:
        return None
    return sorted(rows, key=comparison_score)[0]


def no_worse_than(control: NormalizedRow, row: NormalizedRow, require_bytes: bool = False) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    comparable = False
    for field in LOWER_BETTER:
        c = getattr(control, field)
        r = getattr(row, field)
        if c is None or r is None:
            continue
        comparable = True
        if c <= r + TOL:
            if c < r - TOL:
                reasons.append(f"{field}:{c:.6g}<={r:.6g}")
        else:
            return False, []
    for field in HIGHER_BETTER:
        c = getattr(control, field)
        r = getattr(row, field)
        if c is None or r is None:
            continue
        comparable = True
        if c + TOL >= r:
            if c > r + TOL:
                reasons.append(f"{field}:{c:.6g}>={r:.6g}")
        else:
            return False, []
    if require_bytes:
        for field in ("persistent_state_bytes", "transient_state_bytes"):
            c = getattr(control, field)
            r = getattr(row, field)
            if c is None or r is None:
                continue
            if c <= r + TOL:
                if c < r - TOL:
                    reasons.append(f"{field}:{c:.0f}<={r:.0f}")
            else:
                return False, []
    return comparable and bool(reasons), reasons


def fill_derived_and_flags(rows: list[NormalizedRow]) -> None:
    groups: dict[str, list[NormalizedRow]] = defaultdict(list)
    for row in rows:
        groups[row.group_key].append(row)

    for group_rows in groups.values():
        tuned = choose_best([r for r in group_rows if r.control_role == "tuned_adamw_control"])
        cadamw = choose_best([r for r in group_rows if r.control_role == "c_adamw_control"])
        equal_controls = [r for r in group_rows if r.control_role in {"equal_backward_control", "equal_wall_control"}]

        if tuned is not None:
            for row in group_rows:
                if row.backward_equivalent_multiplier is None and row.backward_equivalent_units is not None and tuned.backward_equivalent_units:
                    row.backward_equivalent_multiplier = row.backward_equivalent_units / tuned.backward_equivalent_units
                if row.wall_ratio_vs_tuned_adamw is None and row.wall_time_sec is not None and tuned.wall_time_sec:
                    row.wall_ratio_vs_tuned_adamw = row.wall_time_sec / tuned.wall_time_sec
                if row.wall_normalized_early_loss_auc is None and row.early_loss_auc is not None and row.wall_ratio_vs_tuned_adamw is not None:
                    row.wall_normalized_early_loss_auc = row.early_loss_auc * row.wall_ratio_vs_tuned_adamw

        for row in group_rows:
            reasons: list[str] = []
            if tuned is not None and row is not tuned:
                ok, why = no_worse_than(tuned, row, require_bytes=True)
                row.dominated_by_tuned_adamw = ok
                if ok:
                    reasons.append("tuned_adamw[" + ";".join(why) + "]")
            if cadamw is not None and row is not cadamw:
                ok, why = no_worse_than(cadamw, row, require_bytes=True)
                row.dominated_by_c_adamw = ok
                if ok:
                    reasons.append("c_adamw[" + ";".join(why) + "]")

            byte_controls = [r for r in group_rows if r is not row]
            for other in byte_controls:
                ok, why = no_worse_than(other, row, require_bytes=True)
                if ok:
                    row.dominated_by_same_or_lower_byte_control = True
                    reasons.append(f"same_or_lower_byte:{other.config_id or other.method_identity}[" + ";".join(why) + "]")
                    break

            for control in equal_controls:
                if control is row:
                    continue
                if control.control_of_config_id and row.config_id and control.control_of_config_id != row.config_id:
                    continue
                if not control.control_of_config_id and control.backward_equivalent_units and row.backward_equivalent_units:
                    if control.backward_equivalent_units > row.backward_equivalent_units + TOL:
                        continue
                ok, why = no_worse_than(control, row, require_bytes=True)
                if ok:
                    row.dominated_by_equal_compute_control = True
                    reasons.append(f"equal_compute:{control.config_id or control.method_identity}[" + ";".join(why) + "]")
                    break

            missing = []
            if row.backward_equivalent_units is None:
                missing.append("backward_equivalent_units")
            if row.backward_equivalent_multiplier is None:
                missing.append("backward_equivalent_multiplier")
            if row.wall_normalized_early_loss_auc is None:
                missing.append("wall_normalized_early_loss_auc")
            if row.persistent_state_bytes is None:
                missing.append("persistent_state_bytes")
            if row.transient_state_bytes is None:
                missing.append("transient_state_bytes")
            if not (tuned or cadamw or equal_controls):
                missing.append("dominance_control_rows")
            row.missing_fields = ";".join(missing)
            row.dominance_reasons = " | ".join(reasons)
            if row.wall_normalized_early_loss_auc is not None and "wall_normalized_early_loss_auc" not in missing:
                if row.wall_ratio_vs_tuned_adamw is not None and row.early_loss_auc is not None:
                    row.adapter_notes = "wall-normalized AUC present or derived from early_loss_auc*wall_ratio"


def load_manifest(path: Path) -> list[dict[str, str]]:
    with path.open() as handle:
        data = json.load(handle)
    inputs = data.get("inputs", [])
    if not isinstance(inputs, list):
        raise ValueError(f"manifest inputs must be a list: {path}")
    return inputs


def write_csv(path: Path, rows: list[NormalizedRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(asdict(rows[0]).keys()) if rows else list(NormalizedRow.__dataclass_fields__.keys())
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def summarize(rows: list[NormalizedRow], diagnostics: list[dict[str, Any]]) -> dict[str, Any]:
    role_counts = Counter(row.control_role for row in rows)
    cycle_counts = Counter(row.source for row in rows)
    missing_counts: Counter[str] = Counter()
    for row in rows:
        for field in row.missing_fields.split(";"):
            if field:
                missing_counts[field] += 1
    caught = [
        row
        for row in rows
        if row.control_role == "candidate"
        and (
            row.dominated_by_tuned_adamw
            or row.dominated_by_c_adamw
            or row.dominated_by_same_or_lower_byte_control
            or row.dominated_by_equal_compute_control
        )
    ]
    extra_compute_caught = [
        row
        for row in caught
        if (row.backward_equivalent_multiplier is not None and row.backward_equivalent_multiplier > 1.0 + TOL)
        or row.control_role in {"equal_backward_control", "equal_wall_control"}
        or (row.wall_ratio_vs_tuned_adamw is not None and row.wall_ratio_vs_tuned_adamw > 1.05)
    ]
    preserved = [
        row
        for row in rows
        if row.control_role in {"tuned_adamw_control", "c_adamw_control", "equal_backward_control", "equal_wall_control"}
        and not (
            row.dominated_by_tuned_adamw
            or row.dominated_by_c_adamw
            or row.dominated_by_same_or_lower_byte_control
            or row.dominated_by_equal_compute_control
        )
    ]
    caught_cycles = sorted({row.source for row in caught})
    recommendation = "promote_support_tooling_only"
    if len(caught_cycles) < 2 or not preserved:
        recommendation = "stop_missing_reuse_or_controls"
    return {
        "row_count": len(rows),
        "input_count": len(diagnostics),
        "role_counts": dict(role_counts),
        "cycle_counts": dict(cycle_counts),
        "missing_field_counts": dict(missing_counts),
        "caught_failure_count": len(caught),
        "caught_failure_cycles": caught_cycles,
        "extra_compute_or_equal_wall_caught_count": len(extra_compute_caught),
        "preserved_control_positive_count": len(preserved),
        "recommendation": recommendation,
        "caught_failures": [
            {
                "source": row.source,
                "task": row.task,
                "config_id": row.config_id,
                "method_family": row.method_family,
                "backward_multiplier": row.backward_equivalent_multiplier,
                "wall_ratio": row.wall_ratio_vs_tuned_adamw,
                "reasons": row.dominance_reasons,
            }
            for row in caught[:40]
        ],
        "preserved_controls": [
            {
                "source": row.source,
                "task": row.task,
                "config_id": row.config_id,
                "role": row.control_role,
            }
            for row in preserved[:40]
        ],
        "input_diagnostics": diagnostics,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--input", action="append", default=[], help="Additional CSV input path. May be repeated.")
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--summary-name", default="normalized_support_summary")
    args = parser.parse_args()

    specs: list[dict[str, str]] = []
    if args.manifest:
        specs.extend(load_manifest(args.manifest))
    for item in args.input:
        specs.append({"label": Path(item).name, "path": item})

    all_rows: list[NormalizedRow] = []
    diagnostics: list[dict[str, Any]] = []
    for spec in specs:
        path = Path(spec["path"])
        label = spec.get("label", path.name)
        rows, diag = normalize_csv(path, label)
        all_rows.extend(rows)
        diagnostics.append(diag)

    fill_derived_and_flags(all_rows)
    summary = summarize(all_rows, diagnostics)

    outdir = args.outdir
    csv_path = outdir / f"{args.summary_name}.csv"
    json_path = outdir / f"{args.summary_name}.json"
    write_csv(csv_path, all_rows)
    with json_path.open("w") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")

    print(json.dumps({
        "rows": len(all_rows),
        "csv": str(csv_path),
        "json": str(json_path),
        "caught_failure_count": summary["caught_failure_count"],
        "caught_failure_cycles": summary["caught_failure_cycles"],
        "preserved_control_positive_count": summary["preserved_control_positive_count"],
        "recommendation": summary["recommendation"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
