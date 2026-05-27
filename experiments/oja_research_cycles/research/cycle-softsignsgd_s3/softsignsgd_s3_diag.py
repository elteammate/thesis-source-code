#!/usr/bin/env python3
"""C95 SoftSignSGD/S3 dynamics diagnostic."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch


METHODS = [
    "sgd_momentum",
    "nesterov",
    "adamw",
    "rmsprop_beta1_0",
    "sign_momentum",
    "adamw_update_clip",
    "s3_proxy_p1",
    "s3_proxy_p2",
    "s3_proxy_p4_nag",
]
SOURCE = "C95"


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


def grad_at(x: torch.Tensor, scenario: str, step: int, gen: torch.Generator) -> torch.Tensor:
    if scenario == "stationary_quadratic":
        curv = torch.tensor([1.0, 12.0], dtype=torch.float64)
        return curv * x
    if scenario == "spiky_quadratic":
        curv = torch.tensor([1.0, 8.0], dtype=torch.float64)
        g = curv * x
        if step % 17 == 0:
            g = g + torch.tensor([0.0, 45.0], dtype=torch.float64) * torch.sign(torch.randn((), generator=gen, dtype=torch.float64))
        return g
    if scenario == "nonstationary_curvature":
        curv = torch.tensor([1.0, 4.0 if step < 90 else 24.0], dtype=torch.float64)
        return curv * x
    raise ValueError(scenario)


def objective(x: torch.Tensor, scenario: str, step: int) -> float:
    if scenario == "stationary_quadratic":
        curv = torch.tensor([1.0, 12.0], dtype=torch.float64)
    elif scenario == "spiky_quadratic":
        curv = torch.tensor([1.0, 8.0], dtype=torch.float64)
    elif scenario == "nonstationary_curvature":
        curv = torch.tensor([1.0, 4.0 if step < 90 else 24.0], dtype=torch.float64)
    else:
        raise ValueError(scenario)
    return float(0.5 * torch.sum(curv * x * x))


def run_method(scenario: str, method: str, lr: float, steps: int, seed: int, beta: float, beta2: float, eps: float) -> dict[str, Any]:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    x = torch.tensor([3.0, -2.0], dtype=torch.float64)
    m = torch.zeros_like(x)
    v = torch.zeros_like(x)
    losses: list[float] = []
    update_norms: list[float] = []
    nonfinite = 0
    spike_updates = 0
    for t in range(1, steps + 1):
        g = grad_at(x, scenario, t, gen)
        if method in {"sgd_momentum", "nesterov"}:
            m = beta * m + g
            direction = beta * m + g if method == "nesterov" else m
            upd = direction
        elif method == "adamw":
            m = beta * m + (1.0 - beta) * g
            v = beta2 * v + (1.0 - beta2) * (g * g)
            upd = (m / (1.0 - beta**t)) / (torch.sqrt(v / (1.0 - beta2**t)) + eps)
        elif method == "rmsprop_beta1_0":
            v = beta2 * v + (1.0 - beta2) * (g * g)
            upd = g / (torch.sqrt(v / (1.0 - beta2**t)) + eps)
        elif method == "sign_momentum":
            m = beta * m + (1.0 - beta) * g
            upd = torch.sign(m)
        elif method == "adamw_update_clip":
            m = beta * m + (1.0 - beta) * g
            v = beta2 * v + (1.0 - beta2) * (g * g)
            raw = (m / (1.0 - beta**t)) / (torch.sqrt(v / (1.0 - beta2**t)) + eps)
            upd = raw * torch.clamp(torch.tensor(1.0, dtype=torch.float64) / (torch.linalg.vector_norm(raw) + eps), max=1.0)
        elif method.startswith("s3_proxy"):
            p = 1.0 if method == "s3_proxy_p1" else 2.0 if method == "s3_proxy_p2" else 4.0
            m = beta * m + (1.0 - beta) * g
            v = beta * v + (1.0 - beta) * torch.abs(g).pow(p)
            numerator = beta * m + (1.0 - beta) * g if method.endswith("_nag") else m
            denom = v.clamp_min(eps).pow(1.0 / p)
            upd = torch.clamp(numerator / (denom + eps), min=-1.0, max=1.0)
        else:
            raise ValueError(method)
        if not torch.isfinite(upd).all():
            nonfinite += 1
            upd = torch.nan_to_num(upd, nan=0.0, posinf=0.0, neginf=0.0)
        update_norms.append(float(torch.linalg.vector_norm(lr * upd)))
        if update_norms[-1] > 2.0:
            spike_updates += 1
        x = x - lr * upd
        losses.append(objective(x, scenario, t))
        if not math.isfinite(losses[-1]) or losses[-1] > 1e8:
            nonfinite += 1
            break
    tail = losses[-20:] if len(losses) >= 20 else losses
    return {
        "source": SOURCE,
        "scenario": scenario,
        "method_identity": method,
        "lr": lr,
        "seed": seed,
        "final_objective": losses[-1] if losses else math.inf,
        "cumulative_regret": float(np.sum(losses)) if losses else math.inf,
        "tail_range": float(max(tail) - min(tail)) if tail else math.inf,
        "max_update_norm": float(max(update_norms)) if update_norms else math.inf,
        "spike_update_count": spike_updates,
        "nonfinite_count": nonfinite,
        "classification": "failed" if nonfinite else "near_converged" if losses and losses[-1] < 1e-4 else "unsettled",
        "is_proxy": str(method.startswith("s3_proxy")),
        "proxy_target": "SoftSignSGD/S3" if method.startswith("s3_proxy") else "",
        "proxy_faithfulness": "abstract_level_p_denominator_bounded_update_proxy" if method.startswith("s3_proxy") else "control",
    }


def gate(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    by_scenario: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_scenario[r["scenario"]].append(r)
    gate_rows: list[dict[str, Any]] = []
    passes = 0
    stationary_regression = False
    for scenario, group in sorted(by_scenario.items()):
        best_s3 = min([r for r in group if str(r["method_identity"]).startswith("s3_proxy")], key=lambda r: float(r["cumulative_regret"]))
        controls = [r for r in group if not str(r["method_identity"]).startswith("s3_proxy")]
        best_control = min(controls, key=lambda r: float(r["cumulative_regret"]))
        spike_control = min(controls, key=lambda r: (int(r["spike_update_count"]), float(r["cumulative_regret"])))
        no_spike_gain = int(best_s3["spike_update_count"]) <= int(spike_control["spike_update_count"])
        regret_ok = float(best_s3["cumulative_regret"]) <= 0.95 * float(best_control["cumulative_regret"])
        scenario_pass = no_spike_gain and regret_ok
        if scenario != "stationary_quadratic" and scenario_pass:
            passes += 1
        if scenario == "stationary_quadratic" and float(best_s3["cumulative_regret"]) > 1.05 * float(best_control["cumulative_regret"]):
            stationary_regression = True
        gate_rows.append(
            {
                "scenario": scenario,
                "best_s3": best_s3["method_identity"],
                "best_s3_lr": best_s3["lr"],
                "best_s3_regret": best_s3["cumulative_regret"],
                "best_s3_spike_updates": best_s3["spike_update_count"],
                "best_control": best_control["method_identity"],
                "best_control_regret": best_control["cumulative_regret"],
                "spike_control": spike_control["method_identity"],
                "spike_control_spike_updates": spike_control["spike_update_count"],
                "scenario_pass": str(scenario_pass).lower(),
            }
        )
    required = 2
    ok = passes >= required and not stationary_regression
    return gate_rows, {
        "decision": "continue_proposal" if ok else "stop_archive",
        "nonstationary_or_spike_passes": passes,
        "required_passes": required,
        "stationary_regression": stationary_regression,
        "rule": "continue only if S3 proxy beats best-control regret by >=5% without worse spike counts in both spike/nonstationary scenarios and no stationary regression",
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for scenario in ["stationary_quadratic", "spiky_quadratic", "nonstationary_curvature"]:
        for method in METHODS:
            for lr in [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]:
                rows.append(run_method(scenario, method, lr, args.steps, args.seed, args.beta, args.beta2, args.eps))
    gate_rows, summary_gate = gate(rows)
    write_csv(out / "dynamics_rows.csv", rows)
    write_csv(out / "gate.csv", gate_rows)
    summary = {
        "run_id": out.name,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": {
            "name": "SoftSignSGD(S3): An Enhanced Optimizer for Practical DNN Training and Loss Spikes Minimization Beyond Adam",
            "url": "https://arxiv.org/abs/2507.06464",
            "version": "arXiv:2507.06464v1; submitted 2025-07-09; accessed 2026-05-01",
            "source_boundary": "Abstract-level p-th order denominator, unified EMA, bounded update in [-1,1], and NAG module.",
        },
        "gate": summary_gate,
        "artifacts": {
            "dynamics_rows": str(out / "dynamics_rows.csv"),
            "gate": str(out / "gate.csv"),
            "summary": str(out / "summary.json"),
        },
        "settings": vars(args),
        "limitations": [
            "S3 rows are abstract-level proxies, not official equations/code.",
            "Only deterministic scalar/2D dynamics were tested.",
            "Spike count and cumulative regret are proxy metrics, not training loss.",
        ],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="/workspace/research/cycle-softsignsgd_s3/artifacts/C95_softsignsgd_s3_local_proxy")
    p.add_argument("--steps", type=int, default=180)
    p.add_argument("--seed", type=int, default=9501)
    p.add_argument("--beta", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.99)
    p.add_argument("--eps", type=float, default=1e-8)
    return p.parse_args()


if __name__ == "__main__":
    result = run(parse_args())
    print(json.dumps({"run_id": result["run_id"], "gate": result["gate"], "artifacts": result["artifacts"]}, indent=2))
