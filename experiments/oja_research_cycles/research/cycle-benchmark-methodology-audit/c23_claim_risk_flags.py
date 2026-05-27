#!/usr/bin/env python3
"""C23 read-only methodology audit over historical optimizer artifacts."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


OUT = Path("/workspace/research/cycle-benchmark-methodology-audit")

C13 = Path(
    "/workspace/research/cycle-adamw-discrepancy-audit/artifacts/"
    "C13_adamw_discrepancy_audit_20260501T000000Z"
)
C16 = Path(
    "/workspace/research/cycle-fair-lr-c10-replay/artifacts/"
    "C16_fair_lr_c10_replay_20260501T000000Z"
)
C18 = Path(
    "/workspace/research/cycle-memory-efficient-state-pareto/artifacts/"
    "C18_memory_efficient_state_pareto_20260501T035400Z"
)
C18B = Path(
    "/workspace/research/cycle-memory-efficient-state-pareto/artifacts/"
    "C18b_pareto_confirmation_20260501T000000Z"
)
C19 = Path(
    "/workspace/research/cycle-sign-lion-one-state-audit/artifacts/"
    "C19_sign_lion_full_20260501T035800Z"
)
C21 = Path("/workspace/research/cycle-memory-efficient-frontier-audit")


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_json(path: Path) -> Any:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def f(row: dict[str, str], key: str, default: float = 0.0) -> float:
    try:
        return float(row.get(key, default) or default)
    except ValueError:
        return default


def flag(
    rows: list[dict[str, Any]],
    source: str,
    gate: str,
    status: str,
    evidence: str,
    affected: str,
    severity: str = "high",
) -> None:
    rows.append(
        {
            "source": source,
            "gate": gate,
            "status": status,
            "affected_claim_or_method": affected,
            "severity": severity,
            "evidence": evidence,
        }
    )


def summarize_c13(rows: list[dict[str, Any]]) -> dict[str, Any]:
    path = C13 / "C13_adamw_discrepancy_audit_20260501T000000Z_attribution.csv"
    attr = read_csv(path)
    lr_rows = [r for r in attr if r.get("factor") == "lr_grid"]
    max_flip = max((f(r, "flip_rate") for r in lr_rows), default=0.0)
    simple_to_adam = sum(int(f(r, "simple_to_full_adam")) for r in lr_rows)
    if max_flip >= 1.0 and simple_to_adam:
        flag(
            rows,
            "C13",
            "LR budget flips",
            "caught",
            f"lr_grid max flip_rate={max_flip:.4f}; simple_to_full_adam flips={simple_to_adam}",
            "C10/C11-style optimizer-family ranking",
        )
    return {"lr_grid_rows": lr_rows, "max_lr_grid_flip_rate": max_flip, "simple_to_full_adam": simple_to_adam}


def summarize_c16(rows: list[dict[str, Any]]) -> dict[str, Any]:
    winners = read_csv(C16 / "C16_fair_lr_c10_replay_20260501T000000Z_winners.csv")
    wd0 = [r for r in winners if r.get("weight_decay") in {"0.0", "0"}]
    early = [r for r in wd0 if r.get("metric") == "early_loss_auc"]
    final = [r for r in wd0 if r.get("metric") == "final_loss"]
    early_full = sum(1 for r in early if r.get("winner_family") == "full_adam")
    final_full = sum(1 for r in final if r.get("winner_family") == "full_adam")
    n_early = len(early)
    n_final = len(final)
    if n_early and early_full / n_early >= 0.8:
        flag(
            rows,
            "C16",
            "LR budget flips",
            "caught",
            f"fair Adam LR grid: full-Adam early-AUC wins {early_full}/{n_early}; final-loss wins {final_full}/{n_final}",
            "C10 all-vonly/momentum interpretation",
        )
    return {
        "wd0_early_full_wins": early_full,
        "wd0_early_total": n_early,
        "wd0_final_full_wins": final_full,
        "wd0_final_total": n_final,
    }


def summarize_c18(rows: list[dict[str, Any]]) -> dict[str, Any]:
    best = read_csv(C18 / "C18_memory_efficient_state_pareto_20260501T035400Z_best.csv")
    seed = read_csv(C18 / "C18_memory_efficient_state_pareto_20260501T035400Z_seed.csv")
    by_task = defaultdict(list)
    for r in best:
        by_task[r["task"]].append(r)

    or_passes: dict[str, list[str]] = defaultdict(list)
    and_passes: dict[str, list[str]] = defaultdict(list)
    dominated_or: list[dict[str, Any]] = []
    early_harm_or: list[dict[str, Any]] = []
    transient_erased: list[dict[str, Any]] = []

    for task, group in by_task.items():
        adam = next((r for r in group if r.get("optimizer") == "adamw"), None)
        if not adam:
            continue
        adam_loss = f(adam, "best_final_loss_mean")
        adam_acc = f(adam, "best_acc_final_acc_mean")
        adam_auc = f(adam, "best_loss_early_auc_mean")
        for r in group:
            opt = r.get("optimizer", "")
            if opt == "adamw":
                continue
            loss_gap = (f(r, "best_final_loss_mean") - adam_loss) / adam_loss
            acc_gap = f(r, "best_acc_final_acc_mean") - adam_acc
            state_ok = f(r, "state_saving_vs_adamw") >= 0.5
            loss_ok = state_ok and loss_gap <= 0.01
            acc_ok = state_ok and acc_gap >= -0.005
            or_ok = loss_ok or acc_ok
            and_ok = loss_ok and acc_ok
            if or_ok:
                or_passes[opt].append(task)
            if and_ok:
                and_passes[opt].append(task)
            lower_dominators = [
                o
                for o in group
                if o.get("optimizer") != opt
                and f(o, "state_bytes_persistent") <= f(r, "state_bytes_persistent")
                and f(o, "best_final_loss_mean") <= f(r, "best_final_loss_mean")
                and f(o, "best_acc_final_acc_mean") >= f(r, "best_acc_final_acc_mean")
                and (
                    f(o, "state_bytes_persistent") < f(r, "state_bytes_persistent")
                    or f(o, "best_final_loss_mean") < f(r, "best_final_loss_mean")
                    or f(o, "best_acc_final_acc_mean") > f(r, "best_acc_final_acc_mean")
                )
            ]
            if or_ok and lower_dominators:
                dominated_or.append({"task": task, "optimizer": opt, "dominated_by": lower_dominators[0]["optimizer"]})
            if or_ok and adam_auc and (f(r, "best_loss_early_auc_mean") / adam_auc - 1.0) > 0.03:
                early_harm_or.append(
                    {
                        "task": task,
                        "optimizer": opt,
                        "early_harm_pct": round((f(r, "best_loss_early_auc_mean") / adam_auc - 1.0) * 100, 2),
                    }
                )
            if or_ok and f(r, "state_bytes_transient_upper") >= f(adam, "state_bytes_transient_upper"):
                transient_erased.append({"task": task, "optimizer": opt})

    if or_passes.get("vonly_adamw") and len(and_passes.get("vonly_adamw", [])) < len(or_passes["vonly_adamw"]):
        flag(
            rows,
            "C18/C21",
            "loss+accuracy AND gates",
            "caught",
            f"vonly_adamw OR passes={or_passes['vonly_adamw']}; AND passes={and_passes.get('vonly_adamw', [])}",
            "C18 promoted vonly_adamw claim",
        )
    if dominated_or:
        examples = "; ".join(f"{d['task']}:{d['optimizer']} by {d['dominated_by']}" for d in dominated_or[:4])
        flag(rows, "C18/C21", "same-or-lower-byte dominance", "caught", examples, "C18 permissive memory-frontier passes")
    if early_harm_or:
        examples = "; ".join(f"{d['task']}:{d['optimizer']} +{d['early_harm_pct']}%" for d in early_harm_or[:5])
        flag(rows, "C18/C21", "early-AUC harm", "caught", examples, "C18 low-state near-positives", "medium-high")
    if transient_erased:
        examples = "; ".join(f"{d['task']}:{d['optimizer']}" for d in transient_erased[:5])
        flag(
            rows,
            "C18/C21",
            "persistent-vs-transient/total-memory accounting",
            "caught",
            examples,
            "C18 persistent-only proxy memory claims",
        )

    seed_signs = seed_sign_summary(seed, best)
    mixed = [r for r in seed_signs if "," in r["loss_delta_signs"] and "+" in r["loss_delta_signs"] and "-" in r["loss_delta_signs"]]
    if mixed:
        flag(
            rows,
            "C18/C21",
            "seed sign consistency",
            "caught",
            "; ".join(f"{r['task']}:{r['optimizer']} loss signs {r['loss_delta_signs']}" for r in mixed[:4]),
            "single-run or few-seed optimizer ranking",
            "medium",
        )

    return {
        "or_passes": dict(or_passes),
        "and_passes": dict(and_passes),
        "dominated_or": dominated_or,
        "early_harm_or": early_harm_or,
        "transient_erased": transient_erased,
        "seed_sign_summary": seed_signs,
    }


def seed_sign_summary(seed: list[dict[str, str]], best: list[dict[str, str]]) -> list[dict[str, str]]:
    best_lr = {(r["task"], r["optimizer"]): f(r, "best_loss_lr") for r in best}
    seed_groups = defaultdict(list)
    for r in seed:
        seed_groups[(r["task"], r["optimizer"], f(r, "lr"))].append(r)
    out = []
    for (task, opt), lr in best_lr.items():
        if opt == "adamw":
            continue
        adam_lr = best_lr.get((task, "adamw"))
        opt_rows = {r["seed"]: r for r in seed_groups.get((task, opt, lr), [])}
        adam_rows = {r["seed"]: r for r in seed_groups.get((task, "adamw", adam_lr), [])}
        signs = []
        acc_signs = []
        for s in sorted(set(opt_rows) & set(adam_rows), key=lambda x: int(float(x))):
            loss_delta = f(opt_rows[s], "final_loss") - f(adam_rows[s], "final_loss")
            acc_delta = f(opt_rows[s], "final_acc") - f(adam_rows[s], "final_acc")
            signs.append("+" if loss_delta > 0 else "-")
            acc_signs.append("+" if acc_delta > 0 else "-")
        if signs:
            out.append(
                {
                    "task": task,
                    "optimizer": opt,
                    "loss_delta_signs": ",".join(signs),
                    "acc_delta_signs": ",".join(acc_signs),
                }
            )
    return out


def summarize_c18b(rows: list[dict[str, Any]]) -> dict[str, Any]:
    gate = read_csv(C18B / "C18b_pareto_confirmation_20260501T000000Z_gate.csv")
    pass_count = sum(1 for r in gate if r.get("pass") == "True")
    early_harm = sum(1 for r in gate if r.get("early_auc_harm_gt_3pct") == "True")
    if pass_count == 0:
        flag(
            rows,
            "C18b",
            "stricter composite gate",
            "caught",
            f"candidate passes={pass_count}; early-AUC-harm rows={early_harm}/{len(gate)}",
            "C18 manager-encoded promotion",
        )
    return {"candidate_pass_count": pass_count, "early_auc_harm_rows": early_harm, "gate_rows": len(gate)}


def summarize_c19(rows: list[dict[str, Any]]) -> dict[str, Any]:
    gate = read_json(C19 / "gate.json") or {}
    tasks = gate.get("task_assessments", [])
    early_fail = [t["task"] for t in tasks if not t.get("early_ok")]
    near = [t["task"] for t in tasks if t.get("adamw_match") and t.get("beats_sgd_nesterov_and_vonly")]
    if early_fail:
        flag(
            rows,
            "C19",
            "early-AUC harm",
            "caught",
            f"early_ok false on {early_fail}; AdamW/control near-positive tasks={near}",
            "sign/Lion one-state near-positive",
            "medium-high",
        )
    return {"pass_count": gate.get("pass_count"), "early_fail_tasks": early_fail, "near_positive_tasks": near}


def summarize_c21(rows: list[dict[str, Any]]) -> dict[str, Any]:
    method = read_csv(C21 / "c21_c18_method_gate_summary.csv")
    c = {r["optimizer"]: r for r in method}
    unstable = [
        opt
        for opt, r in c.items()
        if int(f(r, "or_gate_pass_count")) > 0 and int(f(r, "and_gate_pass_count")) < int(f(r, "or_gate_pass_count"))
    ]
    if unstable:
        flag(
            rows,
            "C21",
            "task identity / no stable method identity",
            "caught",
            f"OR-gate-only or task-local methods: {unstable}",
            "broad memory-efficient optimizer claim",
        )
    return {"method_gate_summary": method}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    flags: list[dict[str, Any]] = []
    summary = {
        "C13": summarize_c13(flags),
        "C16": summarize_c16(flags),
        "C18": summarize_c18(flags),
        "C18b": summarize_c18b(flags),
        "C19": summarize_c19(flags),
        "C21": summarize_c21(flags),
    }
    gate_counter = Counter(row["gate"] for row in flags if row["status"] == "caught")
    decision = "promote" if len(flags) >= 3 else "stop"
    summary["C23_gate"] = {
        "decision": decision,
        "caught_flag_count": len(flags),
        "caught_gate_counts": dict(gate_counter),
        "rule": "promote if methodology downgrades at least 3 historical false positives/near-positives and yields concrete future gates",
    }

    fieldnames = ["source", "gate", "status", "affected_claim_or_method", "severity", "evidence"]
    with (OUT / "claim_risk_flags.csv").open("w", newline="", encoding="utf-8") as f_out:
        writer = csv.DictWriter(f_out, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(flags)
    (OUT / "claim_risk_flags.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["C23_gate"], indent=2))


if __name__ == "__main__":
    main()
