#!/usr/bin/env python3
"""C94 SAGE sparse-gradient no-training diagnostic."""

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


ROOT = Path("/workspace")
WORKSPACE = ROOT / "research/cycle-sage_sparse_gradient"
SOURCE = "C94"
METHODS = [
    "adamw_reference",
    "sign_grad",
    "lion_sign_momentum",
    "grams_like_sign_adam_magnitude",
    "cadamw_like_agreement_mask",
    "update_rms_clip",
    "scalar_v_sign_control",
    "sage_like_bounded_sign_adaptive_proxy",
]


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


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


def sparse_stream(scenario: str, seed: int, steps: int, rows: int, dim: int) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    grads: list[torch.Tensor] = []
    outlier_masks: list[torch.Tensor] = []
    row_prob = torch.ones(rows, dtype=torch.float64)
    if scenario == "zipf_sparse_embedding":
        row_prob = 1.0 / torch.arange(1, rows + 1, dtype=torch.float64).sqrt()
    row_prob = row_prob / row_prob.sum()
    high_var_rows = torch.arange(0, rows, 17)
    for step in range(steps):
        if scenario == "dense_control":
            g = 0.08 * torch.randn(rows, dim, generator=gen, dtype=torch.float64)
            out = torch.zeros(rows, dim, dtype=torch.bool)
        else:
            active_count = 10 if scenario == "zipf_sparse_embedding" else 8
            active = torch.multinomial(row_prob, active_count, replacement=False, generator=gen)
            g = torch.zeros(rows, dim, dtype=torch.float64)
            out = torch.zeros(rows, dim, dtype=torch.bool)
            base = 0.12 * torch.randn(active_count, dim, generator=gen, dtype=torch.float64)
            g[active] = base
            burst_rows = active[torch.isin(active, high_var_rows)]
            if step % 7 == 0 and len(burst_rows) > 0:
                burst = burst_rows[: max(1, len(burst_rows) // 2)]
                g[burst] += 3.5 * torch.randn(len(burst), dim, generator=gen, dtype=torch.float64)
                out[burst] = True
            if scenario == "bursty_sparse_embedding" and step % 11 == 0:
                idx = active[:2]
                g[idx] += 2.0 * torch.sign(torch.randn(2, dim, generator=gen, dtype=torch.float64))
                out[idx] = True
        grads.append(g)
        outlier_masks.append(out)
    return grads, outlier_masks


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    av = a.reshape(-1)
    bv = b.reshape(-1)
    an = torch.linalg.vector_norm(av)
    bn = torch.linalg.vector_norm(bv)
    if an.item() == 0.0 or bn.item() == 0.0:
        return 0.0
    return float(torch.dot(av, bv) / (an * bn))


def method_updates(
    grads: list[torch.Tensor],
    method: str,
    beta1: float,
    beta2: float,
    eps: float,
) -> list[torch.Tensor]:
    m = torch.zeros_like(grads[0])
    v = torch.zeros_like(grads[0])
    updates: list[torch.Tensor] = []
    clip_ema = torch.tensor(0.0, dtype=torch.float64)
    for t, g in enumerate(grads, start=1):
        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * (g * g)
        mhat = m / (1.0 - beta1**t)
        vhat = v / (1.0 - beta2**t)
        adam = mhat / (torch.sqrt(vhat) + eps)
        if method == "adamw_reference":
            u = adam
        elif method == "sign_grad":
            u = torch.sign(g)
        elif method == "lion_sign_momentum":
            u = torch.sign(m)
        elif method == "grams_like_sign_adam_magnitude":
            u = torch.sign(g) * torch.abs(adam)
        elif method == "cadamw_like_agreement_mask":
            agree = (torch.sign(g) == torch.sign(mhat)).to(torch.float64)
            u = adam * agree
        elif method == "scalar_v_sign_control":
            scalar = torch.sqrt(vhat.mean()) + eps
            u = torch.sign(m) * torch.clamp(torch.sqrt(vhat.mean()) / scalar, max=1.0)
        elif method == "sage_like_bounded_sign_adaptive_proxy":
            active = vhat[vhat > 0]
            tau = torch.quantile(torch.sqrt(active), 0.50) if active.numel() else torch.tensor(1.0, dtype=torch.float64)
            damper = torch.clamp(tau / (torch.sqrt(vhat) + eps), max=1.0)
            u = torch.sign(m) * damper
        elif method == "update_rms_clip":
            rms = torch.sqrt((adam * adam).mean())
            clip_ema = 0.9 * clip_ema + 0.1 * rms
            scale = torch.clamp((1.25 * clip_ema) / (rms + eps), max=1.0)
            u = adam * scale
        else:
            raise ValueError(method)
        updates.append(torch.nan_to_num(u, nan=0.0, posinf=0.0, neginf=0.0))
    return updates


def summarize(
    scenario: str,
    seed: int,
    grads: list[torch.Tensor],
    outliers: list[torch.Tensor],
    updates_by_method: dict[str, list[torch.Tensor]],
) -> list[dict[str, Any]]:
    ref = updates_by_method["adamw_reference"]
    rows: list[dict[str, Any]] = []
    dense = scenario == "dense_control"
    for method, updates in updates_by_method.items():
        cosines = [cosine(a, b) for a, b in zip(ref, updates)]
        decreases = [float((g * u).sum()) for g, u in zip(grads, updates)]
        norms = [float(torch.linalg.vector_norm(u)) for u in updates]
        outlier_updates = []
        normal_updates = []
        for u, mask, g in zip(updates, outliers, grads):
            active = g != 0
            if mask.any():
                outlier_updates.append(float(torch.mean(torch.abs(u[mask]))))
            normal_mask = active & ~mask
            if normal_mask.any():
                normal_updates.append(float(torch.mean(torch.abs(u[normal_mask]))))
        out_mean = float(np.mean(outlier_updates)) if outlier_updates else 0.0
        normal_mean = float(np.mean(normal_updates)) if normal_updates else float(np.mean([torch.mean(torch.abs(u)).item() for u in updates]))
        overshoot = out_mean / max(normal_mean, 1e-12)
        rows.append(
            {
                "source": SOURCE,
                "scenario": scenario,
                "seed": seed,
                "method_identity": method,
                "is_proxy": str(method == "sage_like_bounded_sign_adaptive_proxy"),
                "proxy_target": "SAGE" if method == "sage_like_bounded_sign_adaptive_proxy" else "",
                "proxy_faithfulness": "low_source_boundary_lion_direction_bounded_od_scale" if method == "sage_like_bounded_sign_adaptive_proxy" else "control",
                "mean_cosine_to_adamw": float(np.mean(cosines)),
                "min_cosine_to_adamw": float(np.min(cosines)),
                "mean_predicted_decrease": float(np.mean(decreases)),
                "mean_update_norm": float(np.mean(norms)),
                "outlier_to_normal_update_ratio": overshoot,
                "active_outlier_update_mean": out_mean,
                "active_normal_update_mean": normal_mean,
                "state_bytes_persistent": 8 * grads[0].numel() if method == "adamw_reference" else 4 * grads[0].numel(),
                "dense_regime": str(dense),
            }
        )
    return rows


def gate(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    by_scenario: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_scenario[row["scenario"]].append(row)
    gate_rows: list[dict[str, Any]] = []
    pass_count = 0
    sparse_count = 0
    dense_regression = False
    for scenario, group in sorted(by_scenario.items()):
        sage = [r for r in group if r["method_identity"] == "sage_like_bounded_sign_adaptive_proxy"]
        if not sage:
            continue
        sparse = scenario != "dense_control"
        if sparse:
            sparse_count += 1
        sage_overshoot = float(np.mean([float(r["outlier_to_normal_update_ratio"]) for r in sage]))
        sage_dec = float(np.mean([float(r["mean_predicted_decrease"]) for r in sage]))
        controls = [r for r in group if r["method_identity"] != "sage_like_bounded_sign_adaptive_proxy"]
        best_overshoot = min(float(r["outlier_to_normal_update_ratio"]) for r in controls)
        best_dec = max(float(r["mean_predicted_decrease"]) for r in controls)
        best_control = min(controls, key=lambda r: float(r["outlier_to_normal_update_ratio"]))
        stress_pass = sparse and sage_overshoot <= best_overshoot * 1.05 and sage_dec >= 0.80 * best_dec
        if sparse and stress_pass:
            pass_count += 1
        if not sparse and sage_dec < 0.90 * best_dec:
            dense_regression = True
        gate_rows.append(
            {
                "scenario": scenario,
                "sage_overshoot_ratio": sage_overshoot,
                "best_control_overshoot_ratio": best_overshoot,
                "best_overshoot_control": best_control["method_identity"],
                "sage_predicted_decrease": sage_dec,
                "best_control_predicted_decrease": best_dec,
                "stress_pass": str(stress_pass).lower(),
                "dense_regression": str((not sparse) and sage_dec < 0.90 * best_dec).lower(),
            }
        )
    required = max(1, math.ceil((2.0 / 3.0) * sparse_count))
    ok = pass_count >= required and not dense_regression
    return gate_rows, {
        "decision": "continue_proposal" if ok else "stop_archive",
        "sparse_pass_count": pass_count,
        "sparse_required": required,
        "dense_regression": dense_regression,
        "rule": "continue only if SAGE-like proxy matches best overshoot control within 5%, keeps >=80% best predicted decrease on >=2/3 sparse scenarios, and has no dense-regime regression",
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    all_rows: list[dict[str, Any]] = []
    for scenario in ["bursty_sparse_embedding", "zipf_sparse_embedding", "dense_control"]:
        for seed in [int(x) for x in args.seeds.split(",") if x]:
            grads, masks = sparse_stream(scenario, seed, args.steps, args.rows, args.dim)
            updates = {m: method_updates(grads, m, args.beta1, args.beta2, args.eps) for m in METHODS}
            all_rows.extend(summarize(scenario, seed, grads, masks, updates))
    gates, summary_gate = gate(all_rows)
    write_csv(out_dir / "diagnostic_rows.csv", all_rows)
    write_csv(out_dir / "gate.csv", gates)
    summary = {
        "run_id": out_dir.name,
        "created_at": now(),
        "source": {
            "name": "SAGE: Sign-Adaptive Gradient for Memory-Efficient LLM Optimization",
            "url": "https://openreview.net/forum?id=CKOJlBPqyU",
            "version": "ACL ARR 2026 January submission; dated 2026-01-02; modified 2026-03-20; accessed 2026-05-01",
            "source_boundary": "Abstract claims Lion-style direction plus O(d) adaptive scale bounded by 1.0 to tame sparse high-variance embedding gradients.",
        },
        "gate": summary_gate,
        "artifacts": {
            "diagnostic_rows": str(out_dir / "diagnostic_rows.csv"),
            "gate": str(out_dir / "gate.csv"),
            "summary": str(out_dir / "summary.json"),
        },
        "settings": vars(args),
        "limitations": [
            "Local SAGE row is a source-boundary proxy, not official equations or code.",
            "No neural-network training or parameter update was run.",
            "Stress streams are synthetic sparse embedding gradients designed to test the abstract's mechanism claim.",
        ],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default=str(WORKSPACE / "artifacts/C94_sage_sparse_gradient_local_proxy"))
    p.add_argument("--seeds", default="9401,9402,9403")
    p.add_argument("--steps", type=int, default=96)
    p.add_argument("--rows", type=int, default=256)
    p.add_argument("--dim", type=int, default=32)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.99)
    p.add_argument("--eps", type=float, default=1e-8)
    return p.parse_args()


if __name__ == "__main__":
    result = run(parse_args())
    print(json.dumps({"run_id": result["run_id"], "gate": result["gate"], "artifacts": result["artifacts"]}, indent=2))
