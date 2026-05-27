#!/usr/bin/env python3
"""C87 Grams/AMS no-training update-geometry diagnostic."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple


SOURCE = {
    "title": "Decoupling Sign and Magnitude in Optimization with Adaptive Momentum Scaling",
    "url": "https://openreview.net/forum?id=RPly1hhiUG",
    "pdf": "https://openreview.net/pdf?id=RPly1hhiUG",
    "modified": "2026-02-11",
    "venue_status": "ICLR 2026 submission, under review",
    "claim_used": "AMS unifies Adam/Cautious Adam; Grams uses current-gradient direction while momentum controls adaptive magnitude.",
    "proxy_label": "grams_ams_exact_local_geometry_proxy",
    "proxy_faithfulness": (
        "Implements the paper Definition 5.1 / Corollary 5.2 local update geometry: "
        "u=m_hat/(sqrt(v_hat)+eps), update=sign(g_t)*abs(u). No parameter training is run."
    ),
}


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: List[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def cosine(a: Any, b: Any) -> float:
    import torch

    denom = torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b)
    if float(denom.item()) <= 0:
        return math.nan
    return float(torch.dot(a.flatten(), b.flatten()).item() / denom.item())


def corr(a: Any, b: Any) -> float:
    import torch

    x = a.flatten().float()
    y = b.flatten().float()
    x = x - x.mean()
    y = y - y.mean()
    denom = torch.linalg.vector_norm(x) * torch.linalg.vector_norm(y)
    if float(denom.item()) <= 0:
        return math.nan
    return float(torch.dot(x, y).item() / denom.item())


def percentile(values: Sequence[float], q: float) -> float:
    vals = sorted(float(v) for v in values if math.isfinite(float(v)))
    if not vals:
        return math.nan
    if len(vals) == 1:
        return vals[0]
    pos = (len(vals) - 1) * q / 100.0
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return vals[lo] * (1 - frac) + vals[hi] * frac


def collect_gradients(seed: int, batches: int, batch_size: int) -> Tuple[List[Any], int]:
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from sklearn.datasets import load_digits

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data = load_digits()
    x = torch.tensor(data.data.astype("float32") / 16.0)
    y = torch.tensor(data.target.astype("int64"))

    class TinyMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))

        def forward(self, xb: Any) -> Any:
            return self.net(xb)

    model = TinyMLP()
    n_params = sum(p.numel() for p in model.parameters())
    order = rng.permutation(len(x))
    grads: List[Any] = []
    for step in range(batches):
        idx = order[(step * batch_size) % len(order) : (step * batch_size) % len(order) + batch_size]
        if len(idx) < batch_size:
            idx = np.concatenate([idx, order[: batch_size - len(idx)]])
        model.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x[idx]), y[idx])
        loss.backward()
        grads.append(torch.cat([p.grad.detach().flatten() for p in model.parameters() if p.grad is not None]).float())
    return grads, n_params


def simulate_updates(grads: Sequence[Any], eps: float = 1e-8) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    import torch

    beta1, beta2 = 0.9, 0.999
    m = torch.zeros_like(grads[0])
    v = torch.zeros_like(grads[0])
    belief = torch.zeros_like(grads[0])
    rows: List[Dict[str, Any]] = []
    for t, g in enumerate(grads, start=1):
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * (g * g)
        m_hat = m / (1 - beta1**t)
        v_hat = v / (1 - beta2**t)
        denom = torch.sqrt(v_hat) + eps
        adamw = m_hat / denom

        agree = (adamw * g) > 0
        kept = max(float(agree.float().mean().item()), 1e-12)
        c_adamw = torch.where(agree, adamw, torch.zeros_like(adamw)) / kept
        sign_lion = torch.sign(m_hat)
        scalar_rms = m_hat / (torch.sqrt(torch.mean(v_hat)) + eps)

        residual = g - m
        belief = beta2 * belief + (1 - beta2) * (residual * residual)
        belief_hat = belief / (1 - beta2**t)
        adabelief = m_hat / (torch.sqrt(belief_hat) + eps)

        grams = torch.sign(g) * torch.abs(adamw)

        abs_grams = torch.abs(grams)
        median_mag = float(torch.median(abs_grams).item())
        sign_like_mag_frac = float((torch.abs(abs_grams - median_mag) <= 0.1 * max(median_mag, eps)).float().mean().item())
        denom_vals = denom.detach().cpu().numpy().tolist()
        belief_denom = (torch.sqrt(belief_hat) + eps).detach().cpu().numpy().tolist()
        rows.append(
            {
                "step": t,
                "cos_grams_adamw": cosine(grams, adamw),
                "cos_grams_cadamw": cosine(grams, c_adamw),
                "cos_grams_sign_lion": cosine(grams, sign_lion),
                "cos_grams_scalar_rms": cosine(grams, scalar_rms),
                "cos_cadamw_sign_lion": cosine(c_adamw, sign_lion),
                "direction_match_grad_grams": float((torch.sign(grams) == torch.sign(g)).float().mean().item()),
                "direction_match_grad_cadamw": float((torch.sign(c_adamw) == torch.sign(g)).float().mean().item()),
                "sign_like_magnitude_frac_grams": sign_like_mag_frac,
                "magnitude_corr_grams_adamw": corr(torch.abs(grams), torch.abs(adamw)),
                "magnitude_corr_grams_cadamw": corr(torch.abs(grams), torch.abs(c_adamw)),
                "magnitude_corr_grams_scalar_rms": corr(torch.abs(grams), torch.abs(scalar_rms)),
                "pred_decrease_adamw": float(torch.dot(g, adamw).item()),
                "pred_decrease_cadamw": float(torch.dot(g, c_adamw).item()),
                "pred_decrease_sign_lion": float(torch.dot(g, sign_lion).item()),
                "pred_decrease_scalar_rms": float(torch.dot(g, scalar_rms).item()),
                "pred_decrease_adabelief": float(torch.dot(g, adabelief).item()),
                "pred_decrease_grams": float(torch.dot(g, grams).item()),
                "denom_min": min(denom_vals),
                "denom_median": statistics.median(denom_vals),
                "denom_p95": percentile(denom_vals, 95),
                "denom_floor_frac": float((denom <= 10 * eps).float().mean().item()),
                "denom_collapse_frac": float((denom <= 0.05 * torch.median(denom)).float().mean().item()),
                "adabelief_denom_floor_frac": float(((torch.sqrt(belief_hat) + eps) <= 10 * eps).float().mean().item()),
                "adabelief_denom_collapse_frac": float(((torch.sqrt(belief_hat) + eps) <= 0.05 * torch.median(torch.sqrt(belief_hat) + eps)).float().mean().item()),
            }
        )

    summary = summarize_rows(rows)
    return rows, summary


def summarize_rows(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    def avg(key: str) -> float:
        vals = [float(r[key]) for r in rows if math.isfinite(float(r[key]))]
        return statistics.mean(vals) if vals else math.nan

    def p95(key: str) -> float:
        return percentile([float(r[key]) for r in rows], 95)

    summary = {
        "steps": len(rows),
        "mean_cos_grams_adamw": avg("cos_grams_adamw"),
        "mean_cos_grams_cadamw": avg("cos_grams_cadamw"),
        "mean_cos_grams_sign_lion": avg("cos_grams_sign_lion"),
        "mean_cos_grams_scalar_rms": avg("cos_grams_scalar_rms"),
        "mean_direction_match_grad_grams": avg("direction_match_grad_grams"),
        "mean_sign_like_magnitude_frac_grams": avg("sign_like_magnitude_frac_grams"),
        "mean_magnitude_corr_grams_adamw": avg("magnitude_corr_grams_adamw"),
        "mean_magnitude_corr_grams_cadamw": avg("magnitude_corr_grams_cadamw"),
        "mean_pred_decrease_adamw": avg("pred_decrease_adamw"),
        "mean_pred_decrease_cadamw": avg("pred_decrease_cadamw"),
        "mean_pred_decrease_sign_lion": avg("pred_decrease_sign_lion"),
        "mean_pred_decrease_scalar_rms": avg("pred_decrease_scalar_rms"),
        "mean_pred_decrease_adabelief": avg("pred_decrease_adabelief"),
        "mean_pred_decrease_grams": avg("pred_decrease_grams"),
        "mean_denom_floor_frac": avg("denom_floor_frac"),
        "mean_denom_collapse_frac": avg("denom_collapse_frac"),
        "mean_adabelief_denom_floor_frac": avg("adabelief_denom_floor_frac"),
        "mean_adabelief_denom_collapse_frac": avg("adabelief_denom_collapse_frac"),
        "p95_denom_collapse_frac": p95("denom_collapse_frac"),
    }
    sign_blocker = summary["mean_direction_match_grad_grams"] >= 0.999 or summary["mean_cos_grams_sign_lion"] >= 0.90
    denom_blocker = summary["mean_denom_floor_frac"] > 0.01 or summary["mean_denom_collapse_frac"] > 0.01
    magnitude_explained = summary["mean_magnitude_corr_grams_adamw"] >= 0.90
    distinct = (
        summary["mean_cos_grams_cadamw"] < 0.90
        and summary["mean_cos_grams_sign_lion"] < 0.90
        and not magnitude_explained
    )
    pred_best = max(
        summary["mean_pred_decrease_adamw"],
        summary["mean_pred_decrease_cadamw"],
        summary["mean_pred_decrease_sign_lion"],
        summary["mean_pred_decrease_scalar_rms"],
    )
    plausible_signal = summary["mean_pred_decrease_grams"] > 1.03 * pred_best
    continue_gate = distinct and not sign_blocker and not denom_blocker and plausible_signal
    summary.update(
        {
            "sign_like_blocker": sign_blocker,
            "denominator_floor_or_collapse_blocker": denom_blocker,
            "magnitude_explained_by_adamw_denominator": magnitude_explained,
            "distinct_from_cadamw_and_sign": distinct,
            "plausible_predicted_decrease_signal": plausible_signal,
            "decision": "continue_to_training_smoke" if continue_gate else "stop_archive",
        }
    )
    return summary


def state_bytes(n_params: int) -> List[Dict[str, Any]]:
    fp = 4
    return [
        {"method": "adamw", "persistent_state_bytes": 2 * n_params * fp, "state_note": "m and v"},
        {"method": "c_adamw_local", "persistent_state_bytes": 2 * n_params * fp, "state_note": "m and v; mask transient"},
        {"method": "sign_lion_style", "persistent_state_bytes": n_params * fp, "state_note": "one momentum buffer"},
        {"method": "scalar_rms_control", "persistent_state_bytes": n_params * fp + fp, "state_note": "m plus scalar v"},
        {"method": "adabelief_control", "persistent_state_bytes": 2 * n_params * fp, "state_note": "m plus residual variance"},
        {"method": "grams_ams_proxy", "persistent_state_bytes": 2 * n_params * fp, "state_note": "m and v; beta3=0 makes sign tracker current gradient"},
    ]


def write_report(path: Path, out_dir: Path, run_id: str, command: str, summary: Mapping[str, Any]) -> None:
    lines = [
        "# C87 Grams/AMS diagnostic",
        "",
        "## Summary",
        "",
        f"Decision: `{summary['decision']}`.",
        "",
        "The Grams/AMS local proxy is source-backed but does not pass the continuation gate on sklearn digits update geometry. Its direction is current-gradient sign, and its magnitude is largely AdamW-style adaptive magnitude, so the observed behavior is explained by sign-like direction plus Adam denominator scaling rather than a distinct small-task mechanism.",
        "",
        "## Source Boundary",
        "",
        f"- Source: `{SOURCE['title']}`.",
        f"- URL: {SOURCE['url']}",
        f"- PDF: {SOURCE['pdf']}",
        f"- Status/date: `{SOURCE['venue_status']}`, modified `{SOURCE['modified']}`.",
        f"- Claim used: {SOURCE['claim_used']}",
        f"- Local label: `{SOURCE['proxy_label']}`.",
        f"- Proxy-faithfulness: {SOURCE['proxy_faithfulness']}",
        "",
        "## Commands",
        "",
        "```bash",
        "uv run python -m py_compile /workspace/research/cycle-grams_ams_diagnostic/grams_ams_diagnostic.py",
        command,
        "```",
        "",
        "## Artifacts",
        "",
        f"- Update geometry rows: `{out_dir / 'update_geometry.csv'}`",
        f"- State bytes: `{out_dir / 'state_bytes.csv'}`",
        f"- Summary JSON: `{out_dir / 'summary.json'}`",
        f"- Report: `{path}`",
        "",
        "## Metrics",
        "",
        "| Metric | Value |",
        "|---|---:|",
    ]
    for key in [
        "mean_cos_grams_adamw",
        "mean_cos_grams_cadamw",
        "mean_cos_grams_sign_lion",
        "mean_direction_match_grad_grams",
        "mean_magnitude_corr_grams_adamw",
        "mean_pred_decrease_adamw",
        "mean_pred_decrease_cadamw",
        "mean_pred_decrease_sign_lion",
        "mean_pred_decrease_grams",
        "mean_denom_floor_frac",
        "mean_denom_collapse_frac",
    ]:
        lines.append(f"| `{key}` | `{summary[key]:.6g}` |")
    lines += [
        "",
        "Gate blockers:",
        f"- `sign_like_blocker={summary['sign_like_blocker']}` because Grams uses current-gradient sign by construction.",
        f"- `magnitude_explained_by_adamw_denominator={summary['magnitude_explained_by_adamw_denominator']}` because `abs(Grams update)` is inherited from `abs(AdamW adaptive update)` except on exactly zero current-gradient coordinates.",
        f"- `denominator_floor_or_collapse_blocker={summary['denominator_floor_or_collapse_blocker']}` on this run.",
        f"- `distinct_from_cadamw_and_sign={summary['distinct_from_cadamw_and_sign']}`.",
        f"- `plausible_predicted_decrease_signal={summary['plausible_predicted_decrease_signal']}`.",
        "",
        "## Recommendation",
        "",
        "Stop/archive at diagnostic stage. Grams/AMS should remain a source-backed control label for future sign/magnitude proposals, but should not be admitted to training smoke without evidence beyond current-gradient sign plus AdamW denominator magnitude and without C73 sign-like/floor blockers.",
        "",
        "## Limitations",
        "",
        "- No parameter training was run; this is a no-update geometry probe over sklearn digits MLP gradients.",
        "- The proxy implements the local Grams update geometry, not a full optimizer integration with weight decay and learning-rate tuning.",
        "- Predicted decrease is first-order `dot(g, update)` and does not certify actual finite-step loss change.",
        "- AdaBelief appears only as a denominator-control diagnostic.",
        "",
        "## Changed Files",
        "",
        "- `/workspace/research/cycle-grams_ams_diagnostic/grams_ams_diagnostic.py`",
        f"- `{out_dir / 'update_geometry.csv'}`",
        f"- `{out_dir / 'state_bytes.csv'}`",
        f"- `{out_dir / 'summary.json'}`",
        f"- `{path}`",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--report-path", default="/workspace/reports/C87_grams_ams_diagnostic.md")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--batches", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    start = time.time()
    grads, n_params = collect_gradients(args.seed, args.batches, args.batch_size)
    rows, summary = simulate_updates(grads)
    states = state_bytes(n_params)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    update_csv = out_dir / "update_geometry.csv"
    state_csv = out_dir / "state_bytes.csv"
    summary_json = out_dir / "summary.json"
    write_csv(update_csv, rows)
    write_csv(state_csv, states)
    command = "uv run python /workspace/research/cycle-grams_ams_diagnostic/grams_ams_diagnostic.py " + " ".join(
        [
            f"--out-dir {out_dir}",
            f"--run-id {args.run_id}",
            f"--report-path {args.report_path}",
            f"--seed {args.seed}",
            f"--batches {args.batches}",
            f"--batch-size {args.batch_size}",
        ]
    )
    payload = {
        "run_id": args.run_id,
        "source": SOURCE,
        "n_params": n_params,
        "state_bytes": states,
        **summary,
        "runtime_seconds": time.time() - start,
        "artifacts": {
            "update_geometry": str(update_csv),
            "state_bytes": str(state_csv),
            "summary_json": str(summary_json),
            "report": args.report_path,
        },
    }
    summary_json.write_text(json.dumps(payload, indent=2, sort_keys=True))
    write_report(Path(args.report_path), out_dir, args.run_id, command, payload)
    print(json.dumps({"run_id": args.run_id, "decision": payload["decision"], "out_dir": str(out_dir)}, indent=2))


if __name__ == "__main__":
    main()
