#!/usr/bin/env python3
"""Reusable methodology gate CLI for optimizer probe artifacts.

The CLI can audit a normalized aggregate CSV or adapt known local artifacts from
C13/C16/C18/C18b/C19/C24/C25/C26/C27/C39. It is deliberately stdlib-only so future
probes can run the post-processing step without adding training dependencies.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable


ROOT = Path("/workspace")
OWNED = ROOT / "research/cycle-methodology-gate-cli"
DEFAULT_C18 = ROOT / "research/cycle-memory-efficient-state-pareto/artifacts/C18_memory_efficient_state_pareto_20260501T035400Z"
DEFAULT_C18B = ROOT / "research/cycle-memory-efficient-state-pareto/artifacts/C18b_pareto_confirmation_20260501T000000Z"
DEFAULT_C19 = ROOT / "research/cycle-sign-lion-one-state-audit/artifacts/C19_sign_lion_full_20260501T035800Z"
DEFAULT_C13 = ROOT / "research/cycle-adamw-discrepancy-audit/artifacts/C13_adamw_discrepancy_audit_20260501T000000Z"
DEFAULT_C16 = ROOT / "research/cycle-fair-lr-c10-replay/artifacts/C16_fair_lr_c10_replay_20260501T000000Z"
DEFAULT_C24 = ROOT / "research/cycle-gradient-noise-schedule-probe/C24_gradient_noise_20260501T_online_exact_budget"
DEFAULT_C25 = ROOT / "research/cycle-layerwise-oracle-controls/results/C25_layerwise_oracle_controls_20260501T041000Z"
DEFAULT_C26 = ROOT / "research/cycle-schedule-free-controls/artifacts/C26_schedule_free_controls_20260501T002000Z"
DEFAULT_C27 = ROOT / "research/cycle-replayable-optimizer-stress/artifacts/C27_replayable_optimizer_stress_20260501T000000Z"
DEFAULT_C39 = ROOT / "research/cycle-cautious-adamw-fairlr-stress/artifacts/C39_cautious_adamw_fairlr_stress_20260501T045000Z_pilot"

LOSS_TOL = 0.01
ACC_TOL_PP = -0.005
EARLY_AUC_HARM_TOL = 0.03
STATE_SAVING_TOL = 0.50
PROXY_TOKENS = ("_proxy", "lion_like", "lion_sign", "sign_momentum", "grouped_", "quantized_", "sm3_lite")


@dataclass
class ArtifactRows:
    source: str
    rows: list[dict[str, Any]]
    seed_rows: list[dict[str, Any]]
    metadata: dict[str, Any]
    extra_flags: list[dict[str, Any]] = field(default_factory=list)


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_json(path: Path) -> Any:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def as_float(value: Any, default: float = math.nan) -> float:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def as_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if value is None or value == "":
        return None
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y"}:
        return True
    if text in {"false", "0", "no", "n"}:
        return False
    return None


def finite(value: Any) -> bool:
    return math.isfinite(as_float(value))


def pct(value: float) -> str:
    return f"{100.0 * value:.2f}%"


def is_proxy_name(name: str) -> bool:
    lowered = name.lower()
    return any(token in lowered for token in PROXY_TOKENS)


def flag(
    out: list[dict[str, Any]],
    source: str,
    check: str,
    status: str,
    evidence: str,
    affected: str,
    severity: str = "high",
    artifact: str = "",
) -> None:
    out.append(
        {
            "source": source,
            "check": check,
            "status": status,
            "severity": severity,
            "affected_claim_or_method": affected,
            "evidence": evidence,
            "artifact": artifact,
        }
    )


def find_single(path: Path, suffix: str) -> Path:
    matches = sorted(path.glob(f"*{suffix}"))
    if not matches:
        raise FileNotFoundError(f"no *{suffix} under {path}")
    return matches[-1]


def make_flag(
    source: str,
    check: str,
    status: str,
    evidence: str,
    affected: str,
    severity: str = "high",
    artifact: str = "",
) -> dict[str, Any]:
    row: list[dict[str, Any]] = []
    flag(row, source, check, status, evidence, affected, severity, artifact)
    return row[0]


def family_for_optimizer(name: str) -> str:
    lowered = name.lower()
    if lowered in {"adam", "adamw"}:
        return "full_adam"
    if "vonly" in lowered or "v-only" in lowered:
        return "vonly"
    if "nesterov" in lowered:
        return "nesterov"
    if "sgd_momentum" in lowered:
        return "sgd_momentum"
    if "sign" in lowered or "lion" in lowered:
        return "sign_lion_like"
    if "schedule_free" in lowered:
        return "schedule_free_proxy"
    if "dog" in lowered or "parameter_free" in lowered:
        return "parameter_free_proxy"
    return lowered or "unknown"


def best_control_by_task(rows: list[dict[str, str]], task: str, metric_key: str) -> dict[str, str] | None:
    candidates = [r for r in rows if r.get("task") == task and r.get("policy") != "noise_selected"]
    if not candidates:
        return None
    return min(candidates, key=lambda r: as_float(r.get(metric_key), math.inf))


def normalize_c13(path: Path) -> ArtifactRows:
    attribution_path = find_single(path, "_attribution.csv")
    attribution = read_csv(attribution_path)
    lr_rows = [r for r in attribution if r.get("factor") == "lr_grid"]
    max_flip = max((as_float(r.get("flip_rate"), 0.0) for r in lr_rows), default=0.0)
    simple_to_adam = sum(int(as_float(r.get("simple_to_full_adam"), 0.0)) for r in lr_rows)
    extra_flags = []
    if max_flip >= 0.8 and simple_to_adam > 0:
        extra_flags.append(
            make_flag(
                "C13",
                "fair-LR baseline reversal",
                "caught",
                f"lr_grid max flip_rate={max_flip:.4f}; simple_to_full_adam flips={simple_to_adam}",
                "C10/C11-style optimizer-family ranking",
                artifact=str(attribution_path),
            )
        )
    else:
        extra_flags.append(
            make_flag(
                "C13",
                "fair-LR baseline reversal",
                "clear",
                f"lr_grid max flip_rate={max_flip:.4f}; simple_to_full_adam flips={simple_to_adam}",
                "optimizer-family ranking",
                "low",
                str(attribution_path),
            )
        )
    rows = []
    for r in lr_rows:
        rows.append(
            {
                "source": "C13",
                "task": "sklearn_digits",
                "optimizer": "lr_grid_factor",
                "method_identity": "fair_lr_factor_audit",
                "is_proxy": "False",
                "proxy_target": "",
                "lr": "",
                "final_loss": "",
                "final_acc": "",
                "early_loss_auc": "",
                "ref_optimizer": "matched_anchor",
                "state_bytes_persistent": "",
                "state_bytes_transient_upper": "",
                "artifact_attribution_csv": str(attribution_path),
                "ranking_metric": r.get("ranking_metric", ""),
                "flip_rate": r.get("flip_rate", ""),
                "simple_to_full_adam": r.get("simple_to_full_adam", ""),
            }
        )
    return ArtifactRows("C13", rows, [], {"attribution_csv": str(attribution_path)}, extra_flags)


def normalize_c16(path: Path) -> ArtifactRows:
    winners_path = find_single(path, "_winners.csv")
    config_path = find_single(path, "_config_means.csv")
    winners = read_csv(winners_path)
    config = read_csv(config_path)
    wd0 = [r for r in winners if as_float(r.get("weight_decay"), math.nan) == 0.0]
    early = [r for r in wd0 if r.get("metric") == "early_loss_auc"]
    final = [r for r in wd0 if r.get("metric") == "final_loss"]
    early_full = sum(1 for r in early if r.get("winner_family") == "full_adam")
    final_full = sum(1 for r in final if r.get("winner_family") == "full_adam")
    extra_flags = []
    if early and early_full / len(early) >= 0.8:
        extra_flags.append(
            make_flag(
                "C16",
                "fair-LR baseline reversal",
                "caught",
                f"fair Adam LR grid: full-Adam early-AUC wins {early_full}/{len(early)}; final-loss wins {final_full}/{len(final)}",
                "C10 all-vonly/momentum interpretation",
                artifact=str(winners_path),
            )
        )
    rows = []
    for r in config:
        if as_float(r.get("weight_decay"), math.nan) != 0.0:
            continue
        opt = r.get("optimizer", "")
        rows.append(
            {
                "source": "C16",
                "task": "sklearn_digits",
                "optimizer": opt,
                "method_identity": family_for_optimizer(opt),
                "is_proxy": is_proxy_name(opt),
                "proxy_target": proxy_target(opt),
                "lr": r.get("lr", ""),
                "final_loss": r.get("final_loss_mean", ""),
                "final_acc": r.get("final_acc_mean", ""),
                "early_loss_auc": r.get("early_loss_auc_mean", ""),
                "ref_optimizer": "adamw",
                "state_bytes_persistent": r.get("state_bytes_fp32_mean", ""),
                "state_bytes_transient_upper": r.get("state_bytes_fp32_mean", ""),
                "nonfinite_count": r.get("nonfinite_count", ""),
                "artifact_config_csv": str(config_path),
            }
        )
    ref = min(
        (r for r in rows if r.get("optimizer") == "adamw" and finite(r.get("early_loss_auc"))),
        key=lambda r: as_float(r.get("early_loss_auc"), math.inf),
        default={},
    )
    ref_loss = min(
        (r for r in rows if r.get("optimizer") == "adamw" and finite(r.get("final_loss"))),
        key=lambda r: as_float(r.get("final_loss"), math.inf),
        default=ref,
    )
    ref_acc = max(
        (r for r in rows if r.get("optimizer") == "adamw" and finite(r.get("final_acc"))),
        key=lambda r: as_float(r.get("final_acc"), -math.inf),
        default=ref,
    )
    for r in rows:
        r["ref_final_loss"] = ref_loss.get("final_loss", "")
        r["ref_final_acc"] = ref_acc.get("final_acc", "")
        r["ref_early_loss_auc"] = ref.get("early_loss_auc", "")
        ref_bytes = as_float(ref.get("state_bytes_persistent"), math.nan)
        if math.isfinite(ref_bytes) and ref_bytes:
            r["state_saving_vs_ref"] = (ref_bytes - as_float(r.get("state_bytes_persistent"))) / ref_bytes
    return ArtifactRows("C16", rows, [], {"winners_csv": str(winners_path), "config_csv": str(config_path)}, extra_flags)


def normalize_c18(path: Path) -> ArtifactRows:
    best_path = find_single(path, "_best.csv")
    seed_path = find_single(path, "_seed.csv")
    best = read_csv(best_path)
    seed = read_csv(seed_path)
    refs = {r["task"]: r for r in best if r.get("optimizer") == "adamw"}
    rows: list[dict[str, Any]] = []
    for r in best:
        task = r.get("task", "")
        ref = refs.get(task, {})
        opt = r.get("optimizer", "")
        rows.append(
            {
                "source": "C18",
                "task": task,
                "optimizer": opt,
                "method_identity": opt,
                "is_proxy": is_proxy_name(opt),
                "proxy_target": proxy_target(opt),
                "lr": r.get("best_loss_lr", ""),
                "final_loss": r.get("best_final_loss_mean", ""),
                "final_acc": r.get("best_acc_final_acc_mean", ""),
                "early_loss_auc": r.get("best_loss_early_auc_mean", ""),
                "ref_optimizer": "adamw",
                "ref_final_loss": ref.get("best_final_loss_mean", ""),
                "ref_final_acc": ref.get("best_acc_final_acc_mean", ""),
                "ref_early_loss_auc": ref.get("best_loss_early_auc_mean", ""),
                "state_bytes_persistent": r.get("state_bytes_persistent", ""),
                "state_bytes_transient_upper": r.get("state_bytes_transient_upper", ""),
                "state_saving_vs_ref": r.get("state_saving_vs_adamw", ""),
                "nonfinite_count": r.get("nonfinite_count", ""),
                "artifact_best_csv": str(best_path),
                "artifact_seed_csv": str(seed_path),
            }
        )
    seed_rows = []
    for r in seed:
        seed_rows.append(
            {
                "source": "C18",
                "task": r.get("task", ""),
                "seed": r.get("seed", ""),
                "optimizer": r.get("optimizer", ""),
                "lr": r.get("lr", ""),
                "final_loss": r.get("final_loss", ""),
                "final_acc": r.get("final_acc", ""),
                "early_loss_auc": r.get("early_loss_auc", ""),
            }
        )
    return ArtifactRows("C18", rows, seed_rows, {"best_csv": str(best_path), "seed_csv": str(seed_path)})


def normalize_c18b(path: Path) -> ArtifactRows:
    gate_path = find_single(path, "_gate.csv")
    gate = read_csv(gate_path)
    rows: list[dict[str, Any]] = []
    refs: dict[str, dict[str, Any]] = {}
    summary = read_json(find_single(path, "_summary.json")) or {}
    for task_row in summary.get("gate", {}).get("task_assessments", []):
        refs[task_row.get("task", "")] = task_row
    for r in gate:
        task = r.get("task", "")
        ref = refs.get(task, {})
        rows.append(
            {
                "source": "C18b",
                "task": task,
                "optimizer": r.get("optimizer", ""),
                "method_identity": r.get("optimizer", ""),
                "is_proxy": is_proxy_name(r.get("optimizer", "")),
                "proxy_target": proxy_target(r.get("optimizer", "")),
                "lr": r.get("lr", ""),
                "final_loss": r.get("final_loss", ""),
                "final_acc": r.get("final_acc", ""),
                "early_loss_auc": r.get("early_loss_auc", ""),
                "ref_optimizer": "adamw",
                "ref_final_loss": ref.get("adamw_final_loss", ""),
                "ref_final_acc": ref.get("adamw_final_acc", ""),
                "ref_early_loss_auc": ref.get("adamw_early_loss_auc", ""),
                "loss_gap_vs_ref": r.get("loss_gap_vs_adamw", ""),
                "acc_gap_vs_ref_pp": r.get("acc_gap_vs_adamw", ""),
                "early_auc_gap_vs_ref_frac": r.get("early_auc_gap_vs_adamw", ""),
                "state_bytes_persistent": r.get("state_bytes_persistent", ""),
                "state_bytes_transient_upper": r.get("state_bytes_transient_upper", ""),
                "state_saving_vs_ref": r.get("state_saving_vs_adamw", ""),
                "loss_ok": r.get("loss_ok", ""),
                "acc_ok": r.get("acc_ok", ""),
                "early_ok": str(not (as_bool(r.get("early_auc_harm_gt_3pct")) is True)),
                "state_ok": r.get("state_ok", ""),
                "not_dominated": r.get("not_dominated", ""),
                "dominated_by": r.get("dominated_by", ""),
                "gate_pass": r.get("pass", ""),
                "artifact_gate_csv": str(gate_path),
            }
        )
    return ArtifactRows("C18b", rows, [], {"gate_csv": str(gate_path), "summary_json": str(find_single(path, "_summary.json"))})


def normalize_c19(path: Path) -> ArtifactRows:
    gate_path = path / "gate.json"
    by_optimizer_path = path / "by_optimizer.csv"
    traj_path = path / "trajectory_summaries.csv"
    gate = read_json(gate_path) or {}
    by_optimizer = read_csv(by_optimizer_path)
    by_task_opt = {(r.get("task", ""), r.get("optimizer", "")): r for r in by_optimizer}
    rows: list[dict[str, Any]] = []
    for task_row in gate.get("task_assessments", []):
        task = task_row.get("task", "")
        opt = str(task_row.get("sign_best_loss_optimizer", "sign_momentum"))
        opt_row = by_task_opt.get((task, opt), {})
        rows.append(
            {
                "source": "C19",
                "task": task,
                "optimizer": opt,
                "method_identity": "sign_or_lion_one_state",
                "is_proxy": True,
                "proxy_target": "Lion/sign one-state local proxy",
                "lr": task_row.get("sign_best_loss_lr", ""),
                "weight_decay": task_row.get("sign_best_loss_wd", ""),
                "final_loss": task_row.get("sign_best_final_loss", ""),
                "final_acc": task_row.get("sign_best_final_acc", ""),
                "early_loss_auc": task_row.get("sign_best_early_auc", ""),
                "ref_optimizer": "adamw",
                "ref_final_loss": task_row.get("adamw_best_final_loss", ""),
                "ref_final_acc": task_row.get("adamw_best_final_acc", ""),
                "ref_early_loss_auc": task_row.get("adamw_best_early_auc", ""),
                "loss_gap_vs_ref": task_row.get("loss_gap_vs_adamw", ""),
                "acc_gap_vs_ref_pp": task_row.get("acc_gap_vs_adamw", ""),
                "early_auc_gap_vs_ref_frac": task_row.get("early_auc_gap_vs_adamw", ""),
                "state_bytes_persistent": opt_row.get("state_bytes_fp32", ""),
                "state_bytes_transient_upper": opt_row.get("state_bytes_fp32", ""),
                "state_saving_vs_ref": opt_row.get("state_saving_vs_adamw", ""),
                "loss_ok": str(as_float(task_row.get("loss_gap_vs_adamw")) <= LOSS_TOL),
                "acc_ok": str(as_float(task_row.get("acc_gap_vs_adamw")) >= ACC_TOL_PP),
                "early_ok": str(task_row.get("early_ok", "")),
                "state_ok": str(task_row.get("state_ok", "")),
                "not_dominated": str(task_row.get("beats_sgd_nesterov_and_vonly", "")),
                "dominated_by": "" if task_row.get("beats_sgd_nesterov_and_vonly") else "sgd/nesterov/vonly control",
                "gate_pass": str(task_row.get("pass", "")),
                "artifact_gate_json": str(gate_path),
            }
        )
    seed_rows = []
    for r in read_csv(traj_path):
        seed_rows.append(
            {
                "source": "C19",
                "task": r.get("task", ""),
                "seed": r.get("seed", ""),
                "optimizer": r.get("optimizer", ""),
                "lr": r.get("lr", ""),
                "weight_decay": r.get("weight_decay", ""),
                "final_loss": r.get("final_loss", ""),
                "final_acc": r.get("final_acc", ""),
                "early_loss_auc": r.get("early_loss_auc", ""),
            }
        )
    return ArtifactRows("C19", rows, seed_rows, {"gate_json": str(gate_path), "by_optimizer_csv": str(by_optimizer_path), "trajectory_csv": str(traj_path)})


def normalize_c24(path: Path) -> ArtifactRows:
    summary_path = path / "summary.json"
    aggregate_path = path / "aggregate_metrics.csv"
    results_path = path / "policy_results.csv"
    summary = read_json(summary_path) or {}
    aggregate = read_csv(aggregate_path)
    by_task_policy = {(r.get("task", ""), r.get("policy", "")): r for r in aggregate}
    rows: list[dict[str, Any]] = []
    extra_flags: list[dict[str, Any]] = []
    collapsed = []
    harmed = []
    for task_row in summary.get("gate", {}).get("task_decisions", []):
        task = task_row.get("task", "")
        selected = by_task_policy.get((task, "noise_selected"), {})
        best_auc_policy = task_row.get("best_control_policy_by_auc", "")
        best = by_task_policy.get((task, best_auc_policy), best_control_by_task(aggregate, task, "mean_eval_loss_auc") or {})
        effective = selected.get("effective_policy_mode") or task_row.get("best_control_policy_by_auc", "")
        if effective == "scheduled_batch":
            collapsed.append(task)
        if not task_row.get("no_final_metric_harm", True) or as_float(task_row.get("relative_auc_gain_vs_best_control"), 0.0) < 0.03:
            harmed.append(task)
        rows.append(
            {
                "source": "C24",
                "task": task,
                "optimizer": "noise_selected",
                "method_identity": "gradient_noise_schedule_selector",
                "is_proxy": "False",
                "proxy_target": "",
                "lr": "",
                "final_loss": task_row.get("selected_final_loss", selected.get("mean_final_eval_loss", "")),
                "final_acc": task_row.get("selected_final_accuracy", selected.get("mean_final_eval_accuracy", "")),
                "early_loss_auc": task_row.get("selected_auc", selected.get("mean_eval_loss_auc", "")),
                "ref_optimizer": f"best_control:{best_auc_policy}",
                "ref_final_loss": task_row.get("best_control_final_loss", best.get("mean_final_eval_loss", "")),
                "ref_final_acc": "",
                "ref_early_loss_auc": task_row.get("best_control_auc", best.get("mean_eval_loss_auc", "")),
                "loss_gap_vs_ref": "",
                "acc_gap_vs_ref_pp": task_row.get("final_accuracy_delta_vs_best_control_max", ""),
                "early_auc_gap_vs_ref_frac": -as_float(task_row.get("relative_auc_gain_vs_best_control"), 0.0),
                "loss_ok": str(as_float(task_row.get("final_loss_delta_vs_best_control"), math.inf) <= 0.0),
                "acc_ok": str(as_float(task_row.get("final_accuracy_delta_vs_best_control_max"), -math.inf) >= 0.0),
                "early_ok": str(as_float(task_row.get("relative_auc_gain_vs_best_control"), -math.inf) >= 0.03),
                "state_ok": "True",
                "not_dominated": str(task_row.get("promote_task", False)),
                "dominated_by": "" if task_row.get("promote_task", False) else best_auc_policy,
                "gate_pass": str(task_row.get("promote_task", False)),
                "artifact_summary_json": str(summary_path),
            }
        )
    if collapsed:
        extra_flags.append(
            make_flag(
                "C24",
                "selector collapse",
                "caught",
                f"noise_selected effective policy collapsed to scheduled_batch on {collapsed}",
                "gradient-noise-conditioned schedule claim",
                artifact=str(summary_path),
            )
        )
    if harmed:
        extra_flags.append(
            make_flag(
                "C24",
                "control beats selector",
                "caught",
                f"selector failed >=3% AUC/no-final-harm gate on tasks {harmed}",
                "noise-conditioned policy promotion",
                artifact=str(summary_path),
            )
        )
    return ArtifactRows("C24", rows, [], {"summary_json": str(summary_path), "aggregate_csv": str(aggregate_path), "results_csv": str(results_path)}, extra_flags)


def normalize_c25(path: Path) -> ArtifactRows:
    gate_path = find_single(path, "_gate.csv")
    summary_path = find_single(path, "_summary.json")
    gate = read_csv(gate_path)
    rows: list[dict[str, Any]] = []
    extra_flags: list[dict[str, Any]] = []
    control_fail = []
    predictor_fail = []
    for r in gate:
        task = r.get("task", "")
        control_gain = as_float(r.get("oracle_gain_over_best_control_pct"), 0.0)
        recovered = as_float(r.get("predictor_recovered_oracle_gain"), math.nan)
        if control_gain < 3.0:
            control_fail.append(f"{task}:{control_gain:.2f}%")
        if not math.isfinite(recovered) or recovered < 0.5:
            predictor_fail.append(f"{task}:{fmt_float(recovered)}")
        signature = r.get("oracle_signature", "")
        rows.append(
            {
                "source": "C25",
                "task": task,
                "optimizer": r.get("oracle_assignment", "oracle_assignment"),
                "method_identity": "layerwise_static_oracle",
                "is_proxy": str("proxy" in signature),
                "proxy_target": "layerwise oracle may include local optimizer proxies" if "proxy" in signature else "",
                "lr": r.get("oracle_run_spec", ""),
                "final_loss": r.get("oracle_final_loss", ""),
                "final_acc": r.get("oracle_final_acc", ""),
                "early_loss_auc": r.get("oracle_early_auc", ""),
                "ref_optimizer": "best_same_budget_control",
                "ref_final_loss": r.get("best_same_budget_control_final_loss", ""),
                "ref_final_acc": "",
                "ref_early_loss_auc": "",
                "loss_gap_vs_ref": -control_gain / 100.0,
                "acc_gap_vs_ref_pp": "",
                "early_auc_gap_vs_ref_frac": "",
                "loss_ok": str(control_gain >= 3.0),
                "acc_ok": "True",
                "early_ok": "True",
                "state_ok": "True",
                "not_dominated": str(control_gain >= 3.0),
                "dominated_by": "" if control_gain >= 3.0 else r.get("random_best_run_spec") or r.get("size_only_run_spec") or "best_same_budget_control",
                "gate_pass": str(control_gain >= 3.0 and math.isfinite(recovered) and recovered >= 0.5),
                "state_bytes_persistent": r.get("oracle_state_bytes", ""),
                "state_bytes_transient_upper": r.get("oracle_state_bytes", ""),
                "artifact_gate_csv": str(gate_path),
            }
        )
    if control_fail:
        extra_flags.append(
            make_flag(
                "C25",
                "oracle control failure",
                "caught",
                f"oracle gain over best size/random/uniform same-budget control below 3%: {control_fail}",
                "layerwise allocator claim",
                artifact=str(gate_path),
            )
        )
    if predictor_fail:
        extra_flags.append(
            make_flag(
                "C25",
                "predictor regret",
                "caught",
                f"first-window predictor recovered <50% oracle gain: {predictor_fail}",
                "deployable layerwise selector claim",
                "medium-high",
                str(gate_path),
            )
        )
    return ArtifactRows("C25", rows, [], {"gate_csv": str(gate_path), "summary_json": str(summary_path)}, extra_flags)


def normalize_c26(path: Path) -> ArtifactRows:
    gate_path = path / "gate.csv"
    aggregate_path = path / "aggregate.csv"
    seed_pairs_path = path / "seed_pairs.csv"
    gate = read_csv(gate_path)
    aggregate = read_csv(aggregate_path)
    by_config = {(r.get("task", ""), r.get("config_id", "")): r for r in aggregate}
    rows: list[dict[str, Any]] = []
    seed_rows: list[dict[str, Any]] = []
    for r in gate:
        task = r.get("task", "")
        cfg = r.get("candidate_config_id", "")
        agg = by_config.get((task, cfg), {})
        acc_gap_fraction = as_float(r.get("acc_gap_pp"), math.nan) / 100.0
        state_bytes = r.get("state_bytes_persistent", "")
        adamw_bytes = as_float(r.get("adamw_state_bytes_persistent"), math.nan)
        state_saving = (adamw_bytes - as_float(state_bytes)) / adamw_bytes if math.isfinite(adamw_bytes) and adamw_bytes else math.nan
        rows.append(
            {
                "source": "C26",
                "task": task,
                "optimizer": agg.get("optimizer", r.get("method_identity", "")),
                "method_identity": r.get("method_identity", r.get("method_family", "")),
                "is_proxy": r.get("is_proxy", ""),
                "proxy_target": r.get("proxy_target", ""),
                "lr": agg.get("lr", ""),
                "weight_decay": agg.get("weight_decay", ""),
                "final_loss": agg.get("final_loss_mean", ""),
                "final_acc": agg.get("final_acc_mean", ""),
                "early_loss_auc": agg.get("early_loss_auc_mean", ""),
                "ref_optimizer": "adamw",
                "loss_gap_vs_ref": r.get("loss_gap_frac", ""),
                "acc_gap_vs_ref_pp": acc_gap_fraction,
                "early_auc_gap_vs_ref_frac": r.get("early_auc_gap_frac", ""),
                "loss_ok": r.get("loss_ok", ""),
                "acc_ok": r.get("acc_ok", ""),
                "early_ok": r.get("early_ok", ""),
                "state_ok": str(state_saving >= STATE_SAVING_TOL),
                "not_dominated": r.get("budget_ok", ""),
                "gate_pass": r.get("task_pass", ""),
                "state_bytes_persistent": state_bytes,
                "state_bytes_transient_upper": state_bytes,
                "state_saving_vs_ref": state_saving,
                "artifact_gate_csv": str(gate_path),
            }
        )
    for r in read_csv(seed_pairs_path):
        seed_rows.append(
            {
                "source": "C26",
                "task": r.get("task", ""),
                "seed": r.get("seed", ""),
                "optimizer": r.get("method_family", ""),
                "lr": r.get("candidate_config_id", ""),
                "final_loss": r.get("final_loss_delta", ""),
                "final_acc": r.get("final_acc_delta_pp", ""),
                "early_loss_auc": r.get("early_auc_delta_frac", ""),
            }
        )
    proxy_families = sorted({r.get("method_identity", "") for r in rows if as_bool(r.get("is_proxy")) is True})
    extra_flags = []
    if proxy_families:
        extra_flags.append(
            make_flag(
                "C26",
                "proxy limitations",
                "caught",
                f"schedule-free/parameter-free controls are local proxies: {proxy_families}",
                "faithful Schedule-Free/DoG/D-Adaptation baseline claim",
                artifact=str(gate_path),
            )
        )
    return ArtifactRows("C26", rows, seed_rows, {"gate_csv": str(gate_path), "aggregate_csv": str(aggregate_path), "seed_pairs_csv": str(seed_pairs_path)}, extra_flags)


def normalize_c27(path: Path) -> ArtifactRows:
    summary_path = path / "summary.json"
    failure_path = path / "failure_flags.csv"
    corr_path = path / "rank_correlations.csv"
    replay_best_path = path / "replay_best.csv"
    summary = read_json(summary_path) or {}
    rows = []
    for r in read_csv(replay_best_path):
        opt = r.get("optimizer", "")
        rows.append(
            {
                "source": "C27",
                "task": r.get("task", ""),
                "optimizer": opt,
                "method_identity": family_for_optimizer(opt),
                "is_proxy": str(is_proxy_name(opt) or "proxy" in opt),
                "proxy_target": proxy_target(opt) or ("replay stress local proxy" if "proxy" in opt else ""),
                "lr": r.get("best_early_lr", ""),
                "final_loss": r.get("best_final_proxy_loss_mean", ""),
                "final_acc": "",
                "early_loss_auc": r.get("best_early_proxy_auc_mean", ""),
                "ref_optimizer": "real_training_rank",
                "state_bytes_persistent": "",
                "state_bytes_transient_upper": "",
                "artifact_replay_best_csv": str(replay_best_path),
            }
        )
    flags = read_csv(failure_path)
    predicted_categories = sorted({r.get("failure", "") for r in flags if as_bool(r.get("predicted_failure")) is True})
    missed = [r.get("failure", "") for r in flags if as_bool(r.get("historical_source_present")) is True and as_bool(r.get("predicted_failure")) is False]
    pooled = next((r for r in read_csv(corr_path) if r.get("source") == "pooled"), {})
    rho = as_float(pooled.get("spearman_rank_correlation"), math.nan)
    extra_flags = [
        make_flag(
            "C27",
            "proxy/replay limitation",
            "caught",
            f"pooled rank correlation={fmt_float(rho)}; replay proxy loss cannot certify optimizer ranking",
            "replay stress benchmark claim",
            artifact=str(corr_path),
        )
    ]
    if missed:
        extra_flags.append(
            make_flag(
                "C27",
                "missed historical failure",
                "caught",
                f"historical failures not predicted by replay: {sorted(set(missed))}",
                "replay stress suite coverage claim",
                "medium-high",
                str(failure_path),
            )
        )
    if len(predicted_categories) >= 2:
        extra_flags.append(
            make_flag(
                "C27",
                "historical failure catch",
                "caught",
                f"replay flags caught categories: {predicted_categories}",
                "stress-test falsification utility",
                "medium",
                str(failure_path),
            )
        )
    return ArtifactRows("C27", rows, [], {"summary_json": str(summary_path), "failure_flags_csv": str(failure_path), "rank_correlations_csv": str(corr_path)}, extra_flags)


def config_lr(config_id: str) -> str:
    for part in str(config_id).split("_"):
        if part.startswith("lr") and len(part) > 2:
            return part[2:]
    return ""


def normalize_c39(path: Path) -> ArtifactRows:
    gate_path = path / "gate.csv"
    aggregate_path = path / "aggregate.csv"
    seed_pairs_path = path / "seed_pairs.csv"
    rows: list[dict[str, Any]] = []
    for r in read_csv(gate_path):
        task = r.get("task", "")
        cautious_config = r.get("cautious_config_id", "")
        challenger_config = r.get("adamw_challenger_config_id", "")
        cautious_state = r.get("cautious_state_bytes", "")
        challenger_state = r.get("adamw_challenger_state_bytes", "")
        cautious_early = r.get("cautious_early_loss_auc", "")
        cautious_loss = r.get("cautious_final_loss", "")
        cautious_acc = r.get("cautious_final_acc", "")
        challenger_early = r.get("adamw_challenger_early_loss_auc", "")
        challenger_loss = r.get("adamw_challenger_final_loss", "")
        challenger_acc = r.get("adamw_challenger_final_acc", "")
        early_gap = (
            (as_float(challenger_early) - as_float(cautious_early)) / max(as_float(cautious_early), 1e-12)
            if finite(challenger_early) and finite(cautious_early)
            else ""
        )
        state_saving = (
            1.0 - as_float(challenger_state) / max(as_float(cautious_state), 1e-12)
            if finite(challenger_state) and finite(cautious_state)
            else ""
        )
        rows.append(
            {
                "source": "C39",
                "task": task,
                "optimizer": "cautious_adamw",
                "method_identity": "cautious_adamw_prior_art_control",
                "is_proxy": "false",
                "proxy_target": "",
                "lr": config_lr(cautious_config),
                "config_id": cautious_config,
                "final_loss": cautious_loss,
                "final_acc": cautious_acc,
                "early_loss_auc": cautious_early,
                "ref_optimizer": "cautious_adamw",
                "ref_final_loss": cautious_loss,
                "ref_final_acc": cautious_acc,
                "ref_early_loss_auc": cautious_early,
                "state_bytes_persistent": cautious_state,
                "state_bytes_transient_upper": "",
                "state_saving_vs_ref": "0.0",
                "loss_gap_vs_ref": "0.0",
                "acc_gap_vs_ref_pp": "0.0",
                "early_auc_gap_vs_ref_frac": "0.0",
                "loss_ok": "true",
                "acc_ok": "true",
                "early_ok": "true",
                "state_ok": "true",
                "not_dominated": "true",
                "gate_pass": "true",
                "artifact_gate_csv": str(gate_path),
            }
        )
        rows.append(
            {
                "source": "C39",
                "task": task,
                "optimizer": r.get("adamw_challenger_family", "adamw_challenger"),
                "method_identity": "adamw_challenger",
                "is_proxy": "false",
                "proxy_target": "",
                "lr": config_lr(challenger_config),
                "config_id": challenger_config,
                "final_loss": challenger_loss,
                "final_acc": challenger_acc,
                "early_loss_auc": challenger_early,
                "ref_optimizer": "cautious_adamw",
                "ref_final_loss": cautious_loss,
                "ref_final_acc": cautious_acc,
                "ref_early_loss_auc": cautious_early,
                "state_bytes_persistent": challenger_state,
                "state_bytes_transient_upper": "",
                "state_saving_vs_ref": state_saving,
                "loss_gap_vs_ref": r.get("adamw_final_loss_harm_vs_cautious_frac", ""),
                "acc_gap_vs_ref_pp": as_float(r.get("adamw_final_acc_delta_vs_cautious_pp")) / 100.0 if finite(r.get("adamw_final_acc_delta_vs_cautious_pp")) else "",
                "early_auc_gap_vs_ref_frac": early_gap,
                "loss_ok": str(as_float(r.get("adamw_final_loss_harm_vs_cautious_frac")) <= LOSS_TOL) if finite(r.get("adamw_final_loss_harm_vs_cautious_frac")) else "",
                "acc_ok": str(as_float(r.get("adamw_final_acc_delta_vs_cautious_pp")) / 100.0 >= ACC_TOL_PP) if finite(r.get("adamw_final_acc_delta_vs_cautious_pp")) else "",
                "early_ok": str(as_float(early_gap) <= EARLY_AUC_HARM_TOL) if finite(early_gap) else "",
                "state_ok": str(as_float(state_saving) >= 0.0) if finite(state_saving) else "",
                "not_dominated": "true",
                "gate_pass": r.get("closes_without_harm", ""),
                "artifact_gate_csv": str(gate_path),
            }
        )
    seed_rows = load_seed_sidecar(seed_pairs_path, "C39")
    metadata = {"gate_csv": str(gate_path), "aggregate_csv": str(aggregate_path), "seed_pairs_csv": str(seed_pairs_path)}
    return ArtifactRows("C39", rows, seed_rows, metadata)


def proxy_target(opt: str) -> str:
    if "adafactor" in opt:
        return "Adafactor factored-v local proxy"
    if "sm3" in opt:
        return "SM3-lite sketch local proxy"
    if "quantized" in opt:
        return "Quantized-v local proxy"
    if "grouped" in opt:
        return "Grouped-v local proxy"
    if "lion" in opt or "sign" in opt:
        return "Lion/sign local proxy"
    return ""


def seed_sidecar_optimizer(row: dict[str, Any]) -> str:
    return str(row.get("optimizer") or row.get("method_family") or row.get("adamw_family") or "").strip()


def seed_sidecar_lr(row: dict[str, Any]) -> str:
    return str(row.get("lr") or row.get("candidate_config_id") or row.get("adamw_config_id") or "").strip()


def seed_sidecar_ref_optimizer(row: dict[str, Any]) -> str:
    if row.get("ref_optimizer"):
        return str(row.get("ref_optimizer")).strip()
    if row.get("cautious_config_id") and row.get("adamw_family"):
        return "cautious_adamw"
    return "adamw"


def canonical_seed_sidecar_row(row: dict[str, Any], source: str) -> dict[str, Any]:
    out = dict(row)
    out["source"] = str(out.get("source") or source)
    out["optimizer"] = seed_sidecar_optimizer(out)
    out["lr"] = seed_sidecar_lr(out)
    out["ref_optimizer"] = seed_sidecar_ref_optimizer(out)
    if "final_loss_delta" not in out and "adamw_final_loss_minus_cautious" in out:
        out["final_loss_delta"] = out.get("adamw_final_loss_minus_cautious", "")
    if "final_acc_delta_pp" not in out and "adamw_final_acc_delta_pp" in out:
        out["final_acc_delta_pp"] = out.get("adamw_final_acc_delta_pp", "")
    if "early_auc_delta_frac" not in out and "adamw_early_auc_minus_cautious_frac" in out:
        out["early_auc_delta_frac"] = out.get("adamw_early_auc_minus_cautious_frac", "")
    return out


def load_seed_sidecar(path: Path, source: str) -> list[dict[str, Any]]:
    return [canonical_seed_sidecar_row(r, source) for r in read_csv(path)]


def load_normalized(path: Path, source: str = "", seed_path: Path | None = None) -> ArtifactRows:
    rows = read_csv(path)
    row_sources = sorted({str(r.get("source") or "") for r in rows if str(r.get("source") or "").strip()})
    source_label = source or (row_sources[0] if len(row_sources) == 1 else "normalized")
    for r in rows:
        if source:
            r["source"] = source_label
        else:
            r.setdefault("source", source_label)
        r.setdefault("method_identity", r.get("optimizer", ""))
        if "is_proxy" not in r:
            r["is_proxy"] = str(is_proxy_name(r.get("optimizer", "")))
        if "proxy_target" not in r:
            r["proxy_target"] = proxy_target(r.get("optimizer", ""))
    seed_rows = load_seed_sidecar(seed_path, source_label) if seed_path else []
    if source:
        for r in seed_rows:
            r["source"] = source_label
    metadata = {"normalized_csv": str(path)}
    if seed_path:
        metadata["seed_csv"] = str(seed_path)
    return ArtifactRows(source_label, rows, seed_rows, metadata)


def add_derived_fields(rows: list[dict[str, Any]]) -> None:
    for r in rows:
        if not finite(r.get("loss_gap_vs_ref")) and finite(r.get("final_loss")) and finite(r.get("ref_final_loss")):
            r["loss_gap_vs_ref"] = (as_float(r["final_loss"]) - as_float(r["ref_final_loss"])) / max(as_float(r["ref_final_loss"]), 1e-12)
        if not finite(r.get("acc_gap_vs_ref_pp")) and finite(r.get("final_acc")) and finite(r.get("ref_final_acc")):
            r["acc_gap_vs_ref_pp"] = as_float(r["final_acc"]) - as_float(r["ref_final_acc"])
        if not finite(r.get("early_auc_gap_vs_ref_frac")) and finite(r.get("early_loss_auc")) and finite(r.get("ref_early_loss_auc")):
            r["early_auc_gap_vs_ref_frac"] = (as_float(r["early_loss_auc"]) - as_float(r["ref_early_loss_auc"])) / max(as_float(r["ref_early_loss_auc"]), 1e-12)
        if as_bool(r.get("loss_ok")) is None and finite(r.get("loss_gap_vs_ref")):
            r["loss_ok"] = str(as_float(r["loss_gap_vs_ref"]) <= LOSS_TOL)
        if as_bool(r.get("acc_ok")) is None and finite(r.get("acc_gap_vs_ref_pp")):
            r["acc_ok"] = str(as_float(r["acc_gap_vs_ref_pp"]) >= ACC_TOL_PP)
        if as_bool(r.get("early_ok")) is None and finite(r.get("early_auc_gap_vs_ref_frac")):
            r["early_ok"] = str(as_float(r["early_auc_gap_vs_ref_frac"]) <= EARLY_AUC_HARM_TOL)
        if as_bool(r.get("state_ok")) is None and finite(r.get("state_saving_vs_ref")):
            r["state_ok"] = str(as_float(r["state_saving_vs_ref"]) >= STATE_SAVING_TOL)
        if as_bool(r.get("not_dominated")) is None:
            r["not_dominated"] = "True" if not r.get("dominated_by") else "False"
        if as_bool(r.get("gate_pass")) is None:
            gate_pass = all(as_bool(r.get(k)) is True for k in ("loss_ok", "acc_ok", "early_ok", "state_ok", "not_dominated"))
            r["gate_pass"] = str(gate_pass)


def compute_dominance(rows: list[dict[str, Any]]) -> None:
    by_source_task: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_source_task[(str(r.get("source", "")), str(r.get("task", "")))].append(r)
    for _, group in by_source_task.items():
        for r in group:
            if str(r.get("optimizer")) == str(r.get("ref_optimizer", "adamw")):
                continue
            if r.get("dominated_by"):
                continue
            dominators = []
            for other in group:
                if other is r or other.get("optimizer") == r.get("optimizer"):
                    continue
                if not all(finite(other.get(k)) and finite(r.get(k)) for k in ("state_bytes_persistent", "final_loss", "final_acc")):
                    continue
                same_or_lower_byte = as_float(other["state_bytes_persistent"]) <= as_float(r["state_bytes_persistent"])
                loss_no_worse = as_float(other["final_loss"]) <= as_float(r["final_loss"])
                acc_no_worse = as_float(other["final_acc"]) >= as_float(r["final_acc"])
                strict = (
                    as_float(other["state_bytes_persistent"]) < as_float(r["state_bytes_persistent"])
                    or as_float(other["final_loss"]) < as_float(r["final_loss"])
                    or as_float(other["final_acc"]) > as_float(r["final_acc"])
                )
                if same_or_lower_byte and loss_no_worse and acc_no_worse and strict:
                    dominators.append(other)
            if dominators:
                best = sorted(dominators, key=lambda x: (as_float(x["state_bytes_persistent"]), as_float(x["final_loss"])))[0]
                r["dominated_by"] = f"{best.get('optimizer')}@task={best.get('task')}"
                r["not_dominated"] = "False"


def seed_sign_summary(rows: list[dict[str, Any]], seed_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not seed_rows:
        return []
    delta_rows = [r for r in seed_rows if any(k in r for k in ("final_loss_delta", "final_acc_delta_pp", "early_auc_delta_frac"))]
    if delta_rows:
        out = []
        seen: set[tuple[str, str, str]] = set()
        for row in rows:
            opt = str(row.get("optimizer") or "")
            task = str(row.get("task") or "")
            ref = str(row.get("ref_optimizer") or "adamw")
            if not opt or opt == ref:
                continue
            matches = [
                r
                for r in delta_rows
                if str(r.get("task") or "") == task
                and str(r.get("optimizer") or "") == opt
                and str(r.get("ref_optimizer") or ref) == ref
            ]
            config_id = str(row.get("config_id") or row.get("candidate_config_id") or "")
            if config_id:
                exact = [r for r in matches if str(r.get("candidate_config_id") or r.get("adamw_config_id") or "") == config_id]
                if exact:
                    matches = exact
            if not matches:
                continue
            key = (task, opt, config_id)
            if key in seen:
                continue
            seen.add(key)
            signs_row = next((r for r in matches if str(r.get("seed")) == "signs"), None)
            if signs_row:
                loss_signs = str(signs_row.get("final_loss_delta") or "")
                acc_signs = str(signs_row.get("final_acc_delta_pp") or "")
                early_signs = str(signs_row.get("early_auc_delta_frac") or "")
            else:
                loss_signs = "".join(delta_sign(r.get("final_loss_delta"), lower_is_better=True) for r in matches)
                acc_signs = "".join(delta_sign(r.get("final_acc_delta_pp"), lower_is_better=False) for r in matches)
                early_signs = "".join(delta_sign(r.get("early_auc_delta_frac"), lower_is_better=True) for r in matches)
            if loss_signs or acc_signs or early_signs:
                out.append(
                    {
                        "source": row.get("source"),
                        "task": task,
                        "optimizer": opt,
                        "loss_delta_signs": loss_signs,
                        "acc_delta_signs": acc_signs,
                        "early_auc_delta_signs": early_signs,
                    }
                )
        return out
    best_lr = {(r.get("task"), r.get("optimizer")): as_float(r.get("lr")) for r in rows if r.get("optimizer")}
    out = []
    for row in rows:
        opt = row.get("optimizer")
        task = row.get("task")
        ref = row.get("ref_optimizer") or "adamw"
        if not opt or opt == ref:
            continue
        opt_lr = best_lr.get((task, opt), as_float(row.get("lr")))
        ref_lr = best_lr.get((task, ref), math.nan)
        opt_rows = {
            str(r.get("seed")): r
            for r in seed_rows
            if r.get("task") == task and r.get("optimizer") == opt and lr_matches(r.get("lr"), opt_lr)
        }
        ref_rows = {
            str(r.get("seed")): r
            for r in seed_rows
            if r.get("task") == task and r.get("optimizer") == ref and (math.isnan(ref_lr) or lr_matches(r.get("lr"), ref_lr))
        }
        signs = []
        acc_signs = []
        early_signs = []
        for seed in sorted(set(opt_rows) & set(ref_rows), key=lambda s: as_float(s, 0.0)):
            loss_delta = as_float(opt_rows[seed].get("final_loss")) - as_float(ref_rows[seed].get("final_loss"))
            acc_delta = as_float(opt_rows[seed].get("final_acc")) - as_float(ref_rows[seed].get("final_acc"))
            early_delta = as_float(opt_rows[seed].get("early_loss_auc")) - as_float(ref_rows[seed].get("early_loss_auc"))
            if math.isfinite(loss_delta):
                signs.append("+" if loss_delta > 0 else "-" if loss_delta < 0 else "0")
            if math.isfinite(acc_delta):
                acc_signs.append("+" if acc_delta > 0 else "-" if acc_delta < 0 else "0")
            if math.isfinite(early_delta):
                early_signs.append("+" if early_delta > 0 else "-" if early_delta < 0 else "0")
        if signs:
            out.append(
                {
                    "source": row.get("source"),
                    "task": task,
                    "optimizer": opt,
                    "loss_delta_signs": ",".join(signs),
                    "acc_delta_signs": ",".join(acc_signs),
                    "early_auc_delta_signs": ",".join(early_signs),
                }
            )
    return out


def delta_sign(value: Any, lower_is_better: bool) -> str:
    delta = as_float(value)
    if not math.isfinite(delta):
        return ""
    if delta == 0:
        return "0"
    if lower_is_better:
        return "-" if delta < 0 else "+"
    return "+" if delta > 0 else "-"


def lr_matches(value: Any, target: float) -> bool:
    if math.isnan(target):
        return True
    return abs(as_float(value) - target) <= max(1e-12, abs(target) * 1e-9)


def audit_artifacts(artifacts: list[ArtifactRows]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seed_rows: list[dict[str, Any]] = []
    metadata: dict[str, Any] = {}
    for artifact in artifacts:
        rows.extend(artifact.rows)
        seed_rows.extend(artifact.seed_rows)
        metadata[artifact.source] = artifact.metadata
    add_derived_fields(rows)
    compute_dominance(rows)
    add_derived_fields(rows)

    flags: list[dict[str, Any]] = []
    for artifact in artifacts:
        source_rows = [r for r in rows if r.get("source") == artifact.source]
        source_seed = [r for r in seed_rows if r.get("source") == artifact.source]
        audit_source(source_rows, source_seed, flags, artifact.source)
        flags.extend(artifact.extra_flags)

    caught = [r for r in flags if r["status"] == "caught"]
    clear = [r for r in flags if r["status"] == "clear"]
    not_available = [r for r in flags if r["status"] == "not_available"]
    summary = {
        "decision": "promote_support_tooling" if has_required_catches(flags) else "draft",
        "caught_flag_count": len(caught),
        "clear_check_count": len(clear),
        "not_available_check_count": len(not_available),
        "caught_check_counts": dict(Counter(r["check"] for r in caught)),
        "sources": sorted({str(r.get("source")) for r in rows}),
        "normalized_rows": len(rows),
        "seed_rows": len(seed_rows),
        "metadata": metadata,
        "rule": "promote support tooling if adapters reproduce C23/C31 key historical risk classes and emit schema/checklist",
    }
    return rows, {"flags": flags, "summary": summary, "seed_signs": seed_sign_summary(rows, seed_rows)}


def has_required_catches(flags: list[dict[str, Any]]) -> bool:
    caught_by_source = defaultdict(set)
    for row in flags:
        if row["status"] == "caught":
            caught_by_source[row["source"]].add(row["check"])
    present_sources = set(caught_by_source)
    c28_ok = (
        bool(caught_by_source["C18"] & {"loss+accuracy AND gate", "same-or-lower-byte dominance", "early-AUC harm"})
        and bool(caught_by_source["C18b"] & {"final loss+accuracy AND gate", "early-AUC harm", "composite gate failure"})
        and bool(caught_by_source["C19"] & {"early-AUC harm"})
    )
    expanded_sources_present = bool(present_sources & {"C13", "C16", "C24", "C25", "C26", "C27"})
    if not expanded_sources_present:
        return c28_ok
    additional_checks = set()
    for source in ("C13", "C16", "C24", "C25", "C26", "C27"):
        additional_checks.update(caught_by_source[source])
    has_fair_lr = "fair-LR baseline reversal" in additional_checks
    has_replay_proxy = bool({"proxy/replay limitation", "proxy limitations"} & additional_checks)
    c31_ok = has_fair_lr and has_replay_proxy and len(additional_checks) >= 4
    return (c28_ok and c31_ok) or (c31_ok and not (present_sources & {"C18", "C18b", "C19"}))


def audit_source(rows: list[dict[str, Any]], seed_rows: list[dict[str, Any]], flags: list[dict[str, Any]], source: str) -> None:
    if not rows:
        flag(flags, source, "input rows", "not_available", "No normalized rows were available.", "all claims", "high")
        return
    if source not in {"C13", "C16"}:
        flag(flags, source, "fair-LR baseline reversal", "not_available", "No LR-budget reversal sidecar was provided for this artifact.", "optimizer-family ranking", "medium")

    or_rows = [
        r
        for r in rows
        if str(r.get("optimizer")) != str(r.get("ref_optimizer", "adamw"))
        and as_bool(r.get("state_ok")) is True
        and (as_bool(r.get("loss_ok")) is True or as_bool(r.get("acc_ok")) is True)
    ]
    and_rows = [r for r in or_rows if as_bool(r.get("loss_ok")) is True and as_bool(r.get("acc_ok")) is True]
    if or_rows and len(and_rows) < len(or_rows):
        examples = "; ".join(f"{r.get('task')}:{r.get('optimizer')} loss_ok={r.get('loss_ok')} acc_ok={r.get('acc_ok')}" for r in or_rows if r not in and_rows)[:500]
        flag(flags, source, "loss+accuracy AND gate", "caught", examples, "OR-gated final metric claims")
    else:
        flag(flags, source, "loss+accuracy AND gate", "clear", f"AND rows={len(and_rows)} OR rows={len(or_rows)}", "final metric claims", "low")

    gate_fail = [r for r in rows if str(r.get("optimizer")) != str(r.get("ref_optimizer", "adamw")) and (as_bool(r.get("loss_ok")) is False or as_bool(r.get("acc_ok")) is False)]
    if gate_fail:
        examples = "; ".join(f"{r.get('task')}:{r.get('optimizer')} loss_gap={fmt_float(r.get('loss_gap_vs_ref'))} acc_gap={fmt_float(r.get('acc_gap_vs_ref_pp'))}" for r in gate_fail[:6])
        flag(flags, source, "final loss+accuracy AND gate", "caught", examples, "candidate quality claims", "high")

    dominated = [r for r in rows if str(r.get("optimizer")) != str(r.get("ref_optimizer", "adamw")) and r.get("dominated_by")]
    if dominated:
        examples = "; ".join(f"{r.get('task')}:{r.get('optimizer')} by {r.get('dominated_by')}" for r in dominated[:8])
        flag(flags, source, "same-or-lower-byte dominance", "caught", examples, "memory frontier claims")
    else:
        flag(flags, source, "same-or-lower-byte dominance", "clear", "No same/lower persistent-byte dominators found in normalized rows.", "memory frontier claims", "low")

    early_harm = [r for r in rows if str(r.get("optimizer")) != str(r.get("ref_optimizer", "adamw")) and finite(r.get("early_auc_gap_vs_ref_frac")) and as_float(r.get("early_auc_gap_vs_ref_frac")) > EARLY_AUC_HARM_TOL]
    if early_harm:
        examples = "; ".join(f"{r.get('task')}:{r.get('optimizer')} +{pct(as_float(r.get('early_auc_gap_vs_ref_frac')))}" for r in early_harm[:8])
        flag(flags, source, "early-AUC harm", "caught", examples, "final-only or low-state near-positives", "medium-high")
    else:
        flag(flags, source, "early-AUC harm", "clear", "No candidate exceeded the early-AUC harm threshold.", "training-speed claims", "low")

    signs = seed_sign_summary(rows, seed_rows)
    mixed = [r for r in signs if "+" in r["loss_delta_signs"] and "-" in r["loss_delta_signs"]]
    if mixed:
        examples = "; ".join(
            f"{r['task']}:{r['optimizer']} loss signs {r['loss_delta_signs']} early signs {r.get('early_auc_delta_signs', '')}"
            for r in mixed[:8]
        )
        flag(flags, source, "seed sign consistency", "caught", examples, "few-seed optimizer ranking", "medium")
    elif signs:
        examples = "; ".join(
            f"{r['task']}:{r['optimizer']} loss {r.get('loss_delta_signs', '')} early {r.get('early_auc_delta_signs', '')}"
            for r in signs[:8]
        )
        flag(flags, source, "seed sign consistency", "clear", f"Seed-pair signs available for {len(signs)} task-method rows; no mixed loss signs. {examples}", "few-seed optimizer ranking", "low")
    else:
        flag(flags, source, "seed sign consistency", "not_available", "No paired seed rows were provided.", "few-seed optimizer ranking", "medium")

    early_seed_signs = [r for r in signs if r.get("early_auc_delta_signs")]
    mixed_early = [r for r in early_seed_signs if "+" in r["early_auc_delta_signs"] and "-" in r["early_auc_delta_signs"]]
    if mixed_early:
        examples = "; ".join(f"{r['task']}:{r['optimizer']} early signs {r['early_auc_delta_signs']}" for r in mixed_early[:8])
        flag(flags, source, "early-AUC seed sign consistency", "caught", examples, "few-seed training-speed claims", "medium")
    elif early_seed_signs:
        examples = "; ".join(f"{r['task']}:{r['optimizer']} early signs {r['early_auc_delta_signs']}" for r in early_seed_signs[:8])
        flag(flags, source, "early-AUC seed sign consistency", "clear", examples, "few-seed training-speed claims", "low")
    else:
        flag(flags, source, "early-AUC seed sign consistency", "not_available", "No paired early-AUC seed rows were provided.", "few-seed training-speed claims", "medium")

    pass_rows = [r for r in rows if str(r.get("optimizer")) != str(r.get("ref_optimizer", "adamw")) and as_bool(r.get("gate_pass")) is True]
    identity_rows = pass_rows if pass_rows else or_rows
    by_method = defaultdict(set)
    for r in identity_rows:
        by_method[str(r.get("method_identity") or r.get("optimizer"))].add(str(r.get("task")))
    if identity_rows and len({str(r.get("optimizer")) for r in identity_rows}) > 1:
        flag(
            flags,
            source,
            "stable method identity",
            "caught",
            f"Different OR/pass optimizer identities by task: {dict((k, sorted(v)) for k, v in by_method.items())}",
            "broad optimizer method claim",
            "high",
        )
    elif identity_rows and max((len(v) for v in by_method.values()), default=0) < 2:
        flag(flags, source, "stable method identity", "caught", f"Task-local identity: {dict((k, sorted(v)) for k, v in by_method.items())}", "broad optimizer method claim")
    elif identity_rows:
        flag(flags, source, "stable method identity", "clear", f"Method identities: {dict((k, sorted(v)) for k, v in by_method.items())}", "single-method optimizer claim", "low")
    else:
        flag(flags, source, "stable method identity", "clear", "No passing non-reference method rows.", "single-method optimizer claim", "low")

    proxies = [r for r in rows if as_bool(r.get("is_proxy")) is True]
    if proxies:
        names = sorted({str(r.get("optimizer")) for r in proxies})
        unlabeled = [r for r in proxies if not str(r.get("proxy_target", "")).strip()]
        status = "caught"
        evidence = f"Proxy/local methods present: {names}" if not unlabeled else f"Proxy rows missing proxy_target: {sorted({str(r.get('optimizer')) for r in unlabeled})}"
        flag(flags, source, "proxy labels", status, evidence, "external optimizer superiority claims", "medium")
    else:
        flag(flags, source, "proxy labels", "clear", "No proxy-labeled method rows.", "external optimizer superiority claims", "low")

    missing_persistent = [r for r in rows if not finite(r.get("state_bytes_persistent"))]
    missing_transient = [r for r in rows if not finite(r.get("state_bytes_transient_upper"))]
    transient_equal_or_more = [
        r
        for r in rows
        if str(r.get("optimizer")) != str(r.get("ref_optimizer", "adamw"))
        and finite(r.get("state_bytes_persistent"))
        and finite(r.get("state_bytes_transient_upper"))
        and as_float(r.get("state_bytes_transient_upper")) > as_float(r.get("state_bytes_persistent"))
    ]
    if missing_persistent or missing_transient:
        flag(flags, source, "persistent/transient memory fields", "caught", f"missing persistent={len(missing_persistent)} transient={len(missing_transient)}", "memory-saving claims")
    elif transient_equal_or_more:
        examples = "; ".join(f"{r.get('task')}:{r.get('optimizer')} persistent={int(as_float(r.get('state_bytes_persistent')))} transient={int(as_float(r.get('state_bytes_transient_upper')))}" for r in transient_equal_or_more[:8])
        flag(flags, source, "persistent/transient memory fields", "caught", examples, "persistent-only memory claims")
    else:
        flag(flags, source, "persistent/transient memory fields", "clear", "Persistent and transient state fields are present.", "memory-saving claims", "low")

    if source == "C18b" and not pass_rows:
        flag(flags, source, "composite gate failure", "caught", "No non-reference candidate passed the tightened C18b gate.", "C18 manager promotion")


def fmt_float(value: Any) -> str:
    v = as_float(value)
    return f"{v:.4f}" if math.isfinite(v) else "nan"


def write_checklist(path: Path) -> None:
    text = """# C28 Methodology Gate Checklist

Required inputs:

- Prefer `normalized_optimizer_probe_schema.csv`; adapters exist for C13, C16, C18, C18b, C19, C24, C25, C26, C27, and C39 historical artifacts.
- Include one aggregate row per `{source, task, optimizer, lr/config}`.
- Pass optional paired seed rows with `--seed-csv`/`--seed-sidecar` when using a normalized CSV, or use an adapter that loads its seed sidecar.
- Include tuned AdamW reference metrics or precomputed gaps for final loss, final accuracy, and early loss AUC.
- Include `state_bytes_persistent` and `state_bytes_transient_upper`.
- Mark local approximations with `is_proxy=true` and `proxy_target`.

Promotion-blocking checks:

- No fair-LR baseline reversal when a fair-LR sidecar is available.
- Final loss and final accuracy must both pass; OR gates are exploratory only.
- Candidate must not be dominated by any same-or-lower persistent-byte method on final loss and accuracy.
- Early loss AUC harm must be <=3% unless time-to-quality is predeclared irrelevant.
- Paired final-loss and early-AUC seed signs should be stable enough for the claim strength.
- A method-level claim needs stable method identity across the required tasks.
- Proxy rows cannot support external optimizer superiority claims without faithfulness tests.
- Memory claims must report persistent and transient workspace fields.
"""
    path.write_text(text, encoding="utf-8")


def write_schema_templates(out_dir: Path) -> None:
    csv_path = out_dir / "normalized_optimizer_probe_schema.csv"
    seed_csv_path = out_dir / "normalized_seed_sidecar_schema.csv"
    json_path = out_dir / "normalized_optimizer_probe_schema.json"
    rows = [
        {
            "source": "example_cycle",
            "task": "mnist",
            "seed": "",
            "optimizer": "candidate_optimizer",
            "method_identity": "candidate_optimizer",
            "is_proxy": "false",
            "proxy_target": "",
            "lr": "0.001",
            "weight_decay": "0.01",
            "final_loss": "0.41",
            "final_acc": "0.89",
            "early_loss_auc": "1.10",
            "ref_optimizer": "adamw",
            "ref_final_loss": "0.40",
            "ref_final_acc": "0.90",
            "ref_early_loss_auc": "1.00",
            "state_bytes_persistent": "473128",
            "state_bytes_transient_upper": "473128",
            "state_saving_vs_ref": "0.50",
            "dominated_by": "",
            "gate_pass": "",
        }
    ]
    write_csv(csv_path, rows)
    seed_rows = [
        {
            "source": "example_cycle",
            "task": "mnist",
            "seed": "0",
            "optimizer": "candidate_optimizer",
            "lr": "0.001",
            "candidate_config_id": "candidate_optimizer_lr0.001",
            "ref_optimizer": "adamw",
            "ref_config_id": "adamw_lr0.001",
            "final_loss_delta": "-0.02",
            "final_acc_delta_pp": "1.2",
            "early_auc_delta_frac": "-0.05",
        },
        {
            "source": "example_cycle",
            "task": "mnist",
            "seed": "signs",
            "optimizer": "candidate_optimizer",
            "lr": "0.001",
            "candidate_config_id": "candidate_optimizer_lr0.001",
            "ref_optimizer": "adamw",
            "ref_config_id": "adamw_lr0.001",
            "final_loss_delta": "-----",
            "final_acc_delta_pp": "+++++",
            "early_auc_delta_frac": "-----",
        },
    ]
    write_csv(seed_csv_path, seed_rows)
    schema = {
        "description": "Normalized aggregate rows for methodology_gate_cli.py",
        "required_for_core_gates": [
            "source",
            "task",
            "optimizer",
            "final_loss",
            "final_acc",
            "early_loss_auc",
            "ref_optimizer",
            "ref_final_loss",
            "ref_final_acc",
            "ref_early_loss_auc",
            "state_bytes_persistent",
            "state_bytes_transient_upper",
            "is_proxy",
        ],
        "optional_precomputed": [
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
        ],
        "sidecar_seed_rows": {
            "raw_metric_rows": ["source", "task", "seed", "optimizer", "lr", "final_loss", "final_acc", "early_loss_auc"],
            "paired_delta_rows": ["source", "task", "seed", "optimizer", "lr", "candidate_config_id", "ref_optimizer", "ref_config_id", "final_loss_delta", "final_acc_delta_pp", "early_auc_delta_frac"],
            "sign_row": "Use seed=signs with compact sign strings in final_loss_delta/final_acc_delta_pp/early_auc_delta_frac, or provide numeric per-seed deltas and let the CLI derive signs.",
            "lower_is_better": ["final_loss_delta", "early_auc_delta_frac"],
            "higher_is_better": ["final_acc_delta_pp"],
        },
        "template_paths": {
            "aggregate_csv": str(csv_path),
            "seed_sidecar_csv": str(seed_csv_path),
        },
        "thresholds": {
            "loss_gap_vs_ref_max": LOSS_TOL,
            "acc_gap_vs_ref_min_pp": ACC_TOL_PP,
            "early_auc_gap_vs_ref_max": EARLY_AUC_HARM_TOL,
            "state_saving_vs_ref_min": STATE_SAVING_TOL,
        },
    }
    json_path.write_text(json.dumps(schema, indent=2, sort_keys=True), encoding="utf-8")


def build_artifacts(args: argparse.Namespace) -> list[ArtifactRows]:
    artifacts: list[ArtifactRows] = []
    if args.normalized_csv:
        seed_path = Path(args.seed_csv) if args.seed_csv else None
        artifacts.append(load_normalized(Path(args.normalized_csv), source=args.source, seed_path=seed_path))
    if args.example_historical:
        artifacts.extend([normalize_c18(DEFAULT_C18), normalize_c18b(DEFAULT_C18B), normalize_c19(DEFAULT_C19)])
    if args.example_expanded:
        artifacts.extend(
            [
                normalize_c13(DEFAULT_C13),
                normalize_c16(DEFAULT_C16),
                normalize_c18(DEFAULT_C18),
                normalize_c18b(DEFAULT_C18B),
                normalize_c19(DEFAULT_C19),
                normalize_c24(DEFAULT_C24),
                normalize_c25(DEFAULT_C25),
                normalize_c26(DEFAULT_C26),
                normalize_c27(DEFAULT_C27),
            ]
        )
    for item in args.adapter or []:
        name, sep, path_text = item.partition(":")
        if not sep:
            raise ValueError("--adapter expects name:/path, e.g. c18:/artifact/dir")
        path = Path(path_text)
        if name == "c13":
            artifacts.append(normalize_c13(path))
        elif name == "c16":
            artifacts.append(normalize_c16(path))
        elif name == "c18":
            artifacts.append(normalize_c18(path))
        elif name == "c18b":
            artifacts.append(normalize_c18b(path))
        elif name == "c19":
            artifacts.append(normalize_c19(path))
        elif name == "c24":
            artifacts.append(normalize_c24(path))
        elif name == "c25":
            artifacts.append(normalize_c25(path))
        elif name == "c26":
            artifacts.append(normalize_c26(path))
        elif name == "c27":
            artifacts.append(normalize_c27(path))
        elif name == "c39":
            artifacts.append(normalize_c39(path))
        else:
            raise ValueError(f"unknown adapter {name!r}")
    if not artifacts:
        raise ValueError("provide --normalized-csv, --example-historical, --example-expanded, or --adapter")
    return artifacts


def run(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts = build_artifacts(args)
    normalized_rows, audit = audit_artifacts(artifacts)
    paths = {
        "normalized_csv": out_dir / "normalized_rows.csv",
        "risk_flags_csv": out_dir / "risk_flags.csv",
        "summary_json": out_dir / "summary.json",
        "checklist_md": out_dir / "methodology_gate_checklist.md",
        "schema_csv": out_dir / "normalized_optimizer_probe_schema.csv",
        "seed_schema_csv": out_dir / "normalized_seed_sidecar_schema.csv",
        "schema_json": out_dir / "normalized_optimizer_probe_schema.json",
    }
    write_csv(paths["normalized_csv"], normalized_rows)
    write_csv(paths["risk_flags_csv"], audit["flags"])
    write_checklist(paths["checklist_md"])
    write_schema_templates(out_dir)
    result = {
        **audit["summary"],
        "paths": {k: str(v) for k, v in paths.items()},
    }
    paths["summary_json"].write_text(json.dumps({**audit, "summary": result}, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--normalized-csv", help="Path to normalized aggregate CSV.")
    parser.add_argument("--seed-csv", "--seed-sidecar", dest="seed_csv", default="", help="Optional paired seed sidecar for --normalized-csv.")
    parser.add_argument("--source", default="", help="Source label for --normalized-csv.")
    parser.add_argument("--adapter", action="append", default=[], help="Adapter in the form c13:/path, c16:/path, c18:/path, c18b:/path, c19:/path, c24:/path, c25:/path, c26:/path, c27:/path, or c39:/path.")
    parser.add_argument("--example-historical", action="store_true", help="Run built-in C18/C18b/C19 adapters.")
    parser.add_argument("--example-expanded", action="store_true", help="Run built-in C13/C16/C18/C18b/C19/C24/C25/C26/C27 adapters.")
    parser.add_argument("--out-dir", default=str(OWNED / "outputs/C28_methodology_gate_cli_historical"))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run(args)


if __name__ == "__main__":
    main()
