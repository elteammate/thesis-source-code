#!/usr/bin/env python3
"""Derive C42-compatible methodology inputs from completed C41 artifacts."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any


FIELDS = [
    "source",
    "task",
    "seed",
    "optimizer",
    "method_identity",
    "is_proxy",
    "proxy_target",
    "lr",
    "weight_decay",
    "schedule",
    "config_id",
    "final_loss",
    "final_acc",
    "early_loss_auc",
    "ref_optimizer",
    "ref_final_loss",
    "ref_final_acc",
    "ref_early_loss_auc",
    "state_bytes_persistent",
    "state_bytes_transient_upper",
    "state_saving_vs_ref",
    "loss_gap_vs_ref",
    "acc_gap_vs_ref_pp",
    "early_auc_gap_vs_ref_frac",
    "loss_ok",
    "acc_ok",
    "early_ok",
    "state_ok",
    "not_dominated",
    "dominated_by",
    "gate_pass",
]

SEED_FIELDS = [
    "source",
    "task",
    "seed",
    "optimizer",
    "ref_optimizer",
    "candidate_config_id",
    "baseline_config_id",
    "final_loss_delta",
    "final_acc_delta_pp",
    "early_auc_delta_frac",
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def as_float(text: str) -> float:
    try:
        return float(text)
    except (TypeError, ValueError):
        return float("nan")


def config_lr(config_id: str) -> str:
    for piece in config_id.split("_"):
        if piece.startswith("lr"):
            return piece[2:]
    return ""


def aggregate_by_config(aggregate: list[dict[str, str]]) -> dict[tuple[str, str], dict[str, str]]:
    return {(r["task"], r["config_id"]): r for r in aggregate}


def normalized_rows(gate: list[dict[str, str]], aggregate: list[dict[str, str]]) -> list[dict[str, Any]]:
    by_config = aggregate_by_config(aggregate)
    rows: list[dict[str, Any]] = []
    seen_baselines: set[tuple[str, str, str]] = set()
    for r in gate:
        task = r["task"]
        cand_cfg = r["candidate_config_id"]
        base_cfg = r["matched_baseline_config_id"]
        cand = by_config[(task, cand_cfg)]
        base = by_config[(task, base_cfg)]
        cand_state = as_float(r["candidate_state_bytes_persistent"])
        base_state = as_float(r["baseline_state_bytes_persistent"])
        state_saving = 1.0 - cand_state / max(base_state, 1.0)

        base_key = (task, r["baseline_family"], base_cfg)
        if base_key not in seen_baselines:
            seen_baselines.add(base_key)
            rows.append(
                {
                    "source": "C41",
                    "task": task,
                    "seed": "",
                    "optimizer": r["baseline_family"],
                    "method_identity": r["baseline_family"],
                    "is_proxy": "false",
                    "proxy_target": "",
                    "lr": base.get("lr", config_lr(base_cfg)),
                    "weight_decay": base.get("weight_decay", ""),
                    "schedule": base.get("schedule", ""),
                    "config_id": base_cfg,
                    "final_loss": r["matched_baseline_final_loss"],
                    "final_acc": r["matched_baseline_final_acc"],
                    "early_loss_auc": r["matched_baseline_early_loss_auc"],
                    "ref_optimizer": r["baseline_family"],
                    "ref_final_loss": r["matched_baseline_final_loss"],
                    "ref_final_acc": r["matched_baseline_final_acc"],
                    "ref_early_loss_auc": r["matched_baseline_early_loss_auc"],
                    "state_bytes_persistent": r["baseline_state_bytes_persistent"],
                    "state_bytes_transient_upper": base.get("state_bytes_transient_upper", ""),
                    "state_saving_vs_ref": "0.0",
                    "loss_gap_vs_ref": "0.0",
                    "acc_gap_vs_ref_pp": "0.0",
                    "early_auc_gap_vs_ref_frac": "0.0",
                    "loss_ok": "true",
                    "acc_ok": "true",
                    "early_ok": "true",
                    "state_ok": "true",
                    "not_dominated": "true",
                    "dominated_by": "",
                    "gate_pass": "true",
                }
            )

        rows.append(
            {
                "source": "C41",
                "task": task,
                "seed": "",
                "optimizer": r["candidate_family"],
                "method_identity": r["candidate_family"],
                "is_proxy": "false",
                "proxy_target": "",
                "lr": cand.get("lr", config_lr(cand_cfg)),
                "weight_decay": cand.get("weight_decay", ""),
                "schedule": cand.get("schedule", ""),
                "config_id": cand_cfg,
                "final_loss": r["candidate_final_loss"],
                "final_acc": r["candidate_final_acc"],
                "early_loss_auc": r["candidate_early_loss_auc"],
                "ref_optimizer": r["baseline_family"],
                "ref_final_loss": r["matched_baseline_final_loss"],
                "ref_final_acc": r["matched_baseline_final_acc"],
                "ref_early_loss_auc": r["matched_baseline_early_loss_auc"],
                "state_bytes_persistent": r["candidate_state_bytes_persistent"],
                "state_bytes_transient_upper": r["candidate_state_bytes_transient_upper"],
                "state_saving_vs_ref": f"{state_saving:.12g}",
                "loss_gap_vs_ref": r["matched_loss_gap_frac"],
                "acc_gap_vs_ref_pp": str(as_float(r["matched_acc_gap_pp"]) / 100.0),
                "early_auc_gap_vs_ref_frac": r["matched_early_auc_gap_frac"],
                "loss_ok": r["loss_ok"],
                "acc_ok": r["acc_ok"],
                "early_ok": str(as_float(r["matched_early_auc_gap_frac"]) <= 0.03),
                "state_ok": "true" if state_saving >= 0.0 else "false",
                "not_dominated": "",
                "dominated_by": "",
                "gate_pass": r["task_pass"],
            }
        )
    return rows


def normalized_seed_rows(seed_pairs: list[dict[str, str]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for r in seed_pairs:
        rows.append(
            {
                "source": "C41",
                "task": r["task"],
                "seed": r["seed"],
                "optimizer": r["candidate_family"],
                "ref_optimizer": r["baseline_family"],
                "candidate_config_id": r["candidate_config_id"],
                "baseline_config_id": r["baseline_config_id"],
                "final_loss_delta": r["candidate_final_loss_minus_baseline"],
                "final_acc_delta_pp": r["candidate_final_acc_delta_pp"],
                "early_auc_delta_frac": r["candidate_early_auc_minus_baseline_frac"],
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    args = parser.parse_args()
    artifact_dir = args.artifact_dir
    gate = read_csv(artifact_dir / "gate.csv")
    aggregate = read_csv(artifact_dir / "aggregate.csv")
    seed_pairs = read_csv(artifact_dir / "seed_pairs.csv")
    write_csv(artifact_dir / "normalized_methodology.csv", normalized_rows(gate, aggregate), FIELDS)
    write_csv(artifact_dir / "normalized_seed_pairs.csv", normalized_seed_rows(seed_pairs), SEED_FIELDS)
    print(artifact_dir / "normalized_methodology.csv")
    print(artifact_dir / "normalized_seed_pairs.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
