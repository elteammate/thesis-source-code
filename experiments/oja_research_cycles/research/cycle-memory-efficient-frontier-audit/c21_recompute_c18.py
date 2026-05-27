#!/usr/bin/env python3
"""C21 read-only audit recomputations for C18 memory-efficient state probe."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


RUN = "C18_memory_efficient_state_pareto_20260501T035400Z"
ART = Path("/workspace/research/cycle-memory-efficient-state-pareto/artifacts") / RUN
OUT = Path("/workspace/research/cycle-memory-efficient-frontier-audit")


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    best = pd.read_csv(ART / f"{RUN}_best.csv")
    config = pd.read_csv(ART / f"{RUN}_config.csv")
    seed = pd.read_csv(ART / f"{RUN}_seed.csv")
    for df in (best, config, seed):
        df["task"] = df["task"].astype(str)
        df["optimizer"] = df["optimizer"].astype(str)
    return best, config, seed


def dominates(other: pd.Series, row: pd.Series, memory_col: str, metric_mode: str) -> bool:
    lower_or_equal_memory = int(other[memory_col]) <= int(row[memory_col])
    if not lower_or_equal_memory:
        return False
    loss_ok = float(other["best_final_loss_mean"]) <= float(row["best_final_loss_mean"])
    acc_ok = float(other["best_acc_final_acc_mean"]) >= float(row["best_acc_final_acc_mean"])
    if metric_mode == "loss":
        quality_ok = loss_ok
    elif metric_mode == "acc":
        quality_ok = acc_ok
    elif metric_mode == "both":
        quality_ok = loss_ok and acc_ok
    else:
        raise ValueError(metric_mode)
    if not quality_ok:
        return False
    strict_memory = int(other[memory_col]) < int(row[memory_col])
    strict_loss = float(other["best_final_loss_mean"]) < float(row["best_final_loss_mean"])
    strict_acc = float(other["best_acc_final_acc_mean"]) > float(row["best_acc_final_acc_mean"])
    if metric_mode == "loss":
        return strict_memory or strict_loss
    if metric_mode == "acc":
        return strict_memory or strict_acc
    return strict_memory or strict_loss or strict_acc


def recompute_dominance(best: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for task, group in best.groupby("task", sort=True):
        group = group[group["nonfinite_count"] == 0].copy()
        for _, row in group.iterrows():
            item = {
                "task": task,
                "optimizer": row["optimizer"],
                "loss": float(row["best_final_loss_mean"]),
                "acc": float(row["best_acc_final_acc_mean"]),
                "persistent_bytes": int(row["state_bytes_persistent"]),
                "transient_upper_bytes": int(row["state_bytes_transient_upper"]),
            }
            for memory_col, label in [
                ("state_bytes_persistent", "persistent"),
                ("state_bytes_transient_upper", "transient_upper"),
            ]:
                for mode in ("loss", "acc", "both"):
                    dom = group[group.apply(lambda other: dominates(other, row, memory_col, mode), axis=1)]
                    item[f"dominated_{label}_{mode}"] = bool(len(dom))
                    item[f"dominator_{label}_{mode}"] = ";".join(dom["optimizer"].tolist()[:5])
            rows.append(item)
    return pd.DataFrame(rows)


def gate_variants(best: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for task, group in best.groupby("task", sort=True):
        adam = group[group["optimizer"] == "adamw"].iloc[0]
        for _, row in group[group["optimizer"] != "adamw"].iterrows():
            loss_gap = (float(row["best_final_loss_mean"]) - float(adam["best_final_loss_mean"])) / float(
                adam["best_final_loss_mean"]
            )
            acc_gap = float(row["best_acc_final_acc_mean"]) - float(adam["best_acc_final_acc_mean"])
            state_ok = float(row["state_saving_vs_adamw"]) >= 0.5
            lower = group[
                (group["optimizer"] != row["optimizer"])
                & (group["state_bytes_persistent"] <= row["state_bytes_persistent"])
            ]
            lower_both_dom = lower[
                (lower["best_final_loss_mean"] <= row["best_final_loss_mean"])
                & (lower["best_acc_final_acc_mean"] >= row["best_acc_final_acc_mean"])
                & (
                    (lower["state_bytes_persistent"] < row["state_bytes_persistent"])
                    | (lower["best_final_loss_mean"] < row["best_final_loss_mean"])
                    | (lower["best_acc_final_acc_mean"] > row["best_acc_final_acc_mean"])
                )
            ]
            rows.append(
                {
                    "task": task,
                    "optimizer": row["optimizer"],
                    "loss_gap_vs_adamw_frac": loss_gap,
                    "acc_gap_vs_adamw_pp": acc_gap * 100,
                    "state_saving_vs_adamw": float(row["state_saving_vs_adamw"]),
                    "loss_only_ok": bool(state_ok and loss_gap <= 0.01),
                    "acc_only_ok": bool(state_ok and acc_gap >= -0.005),
                    "or_gate_ok": bool(state_ok and (loss_gap <= 0.01 or acc_gap >= -0.005)),
                    "and_gate_ok": bool(state_ok and loss_gap <= 0.01 and acc_gap >= -0.005),
                    "same_or_lower_both_dominated": bool(len(lower_both_dom)),
                    "same_or_lower_both_dominator": ";".join(lower_both_dom["optimizer"].tolist()[:5]),
                }
            )
    return pd.DataFrame(rows)


def early_auc(best: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for task, group in best.groupby("task", sort=True):
        adam = group[group["optimizer"] == "adamw"].iloc[0]
        adam_auc = float(adam["best_loss_early_auc_mean"])
        for _, row in group.iterrows():
            auc = float(row["best_loss_early_auc_mean"])
            rows.append(
                {
                    "task": task,
                    "optimizer": row["optimizer"],
                    "best_loss_early_auc": auc,
                    "adamw_best_loss_early_auc": adam_auc,
                    "auc_delta_vs_adamw": auc - adam_auc,
                    "auc_delta_vs_adamw_pct": (auc / adam_auc - 1.0) * 100.0,
                }
            )
    return pd.DataFrame(rows)


def seed_uncertainty(best: pd.DataFrame, seed: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, b in best.iterrows():
        task = b["task"]
        opt = b["optimizer"]
        lr = float(b["best_loss_lr"])
        adam_lr = float(best[(best["task"] == task) & (best["optimizer"] == "adamw")].iloc[0]["best_loss_lr"])
        opt_seeds = seed[(seed["task"] == task) & (seed["optimizer"] == opt) & (seed["lr"].astype(float) == lr)]
        adam_seeds = seed[(seed["task"] == task) & (seed["optimizer"] == "adamw") & (seed["lr"].astype(float) == adam_lr)]
        merged = opt_seeds.merge(
            adam_seeds[["seed", "final_loss", "final_acc", "early_loss_auc"]],
            on="seed",
            suffixes=("", "_adamw"),
        )
        if len(merged) == 0:
            continue
        rows.append(
            {
                "task": task,
                "optimizer": opt,
                "best_loss_lr": lr,
                "n_seed_pairs": int(len(merged)),
                "loss_delta_mean": float((merged["final_loss"] - merged["final_loss_adamw"]).mean()),
                "loss_delta_signs": ",".join("+" if x > 0 else "-" for x in merged["final_loss"] - merged["final_loss_adamw"]),
                "acc_delta_pp_mean": float(((merged["final_acc"] - merged["final_acc_adamw"]) * 100).mean()),
                "acc_delta_pp_signs": ",".join("+" if x > 0 else "-" for x in merged["final_acc"] - merged["final_acc_adamw"]),
                "early_auc_delta_mean": float((merged["early_loss_auc"] - merged["early_loss_auc_adamw"]).mean()),
                "early_auc_delta_signs": ",".join(
                    "+" if x > 0 else "-" for x in merged["early_loss_auc"] - merged["early_loss_auc_adamw"]
                ),
            }
        )
    return pd.DataFrame(rows)


def method_summary(gates: pd.DataFrame) -> pd.DataFrame:
    records = []
    for opt, group in gates.groupby("optimizer", sort=True):
        records.append(
            {
                "optimizer": opt,
                "loss_only_pass_tasks": ",".join(group[group["loss_only_ok"]]["task"]),
                "loss_only_pass_count": int(group["loss_only_ok"].sum()),
                "acc_only_pass_tasks": ",".join(group[group["acc_only_ok"]]["task"]),
                "acc_only_pass_count": int(group["acc_only_ok"].sum()),
                "or_gate_pass_tasks": ",".join(group[group["or_gate_ok"]]["task"]),
                "or_gate_pass_count": int(group["or_gate_ok"].sum()),
                "and_gate_pass_tasks": ",".join(group[group["and_gate_ok"]]["task"]),
                "and_gate_pass_count": int(group["and_gate_ok"].sum()),
            }
        )
    return pd.DataFrame(records)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    best, config, seed = load()
    dominance = recompute_dominance(best)
    gates = gate_variants(best)
    auc = early_auc(best)
    seeds = seed_uncertainty(best, seed)
    methods = method_summary(gates)
    dominance.to_csv(OUT / "c21_c18_dominance.csv", index=False)
    gates.to_csv(OUT / "c21_c18_gate_variants.csv", index=False)
    auc.to_csv(OUT / "c21_c18_early_auc.csv", index=False)
    seeds.to_csv(OUT / "c21_c18_seed_uncertainty.csv", index=False)
    methods.to_csv(OUT / "c21_c18_method_gate_summary.csv", index=False)
    summary = {
        "run": RUN,
        "rows": {"best": len(best), "config": len(config), "seed": len(seed)},
        "method_gate_summary": methods.to_dict(orient="records"),
        "same_or_lower_both_dominated_promoted": gates[
            gates["optimizer"].isin(["vonly_adamw", "nesterov", "adafactor_factored_v_proxy", "quantized_v_proxy", "sgd_momentum"])
            & gates["or_gate_ok"]
            & gates["same_or_lower_both_dominated"]
        ].to_dict(orient="records"),
        "transient_loss_frontier": dominance[~dominance["dominated_transient_upper_loss"]][
            ["task", "optimizer", "loss", "acc", "transient_upper_bytes"]
        ].to_dict(orient="records"),
        "transient_acc_frontier": dominance[~dominance["dominated_transient_upper_acc"]][
            ["task", "optimizer", "loss", "acc", "transient_upper_bytes"]
        ].to_dict(orient="records"),
    }
    (OUT / "c21_c18_recompute_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
