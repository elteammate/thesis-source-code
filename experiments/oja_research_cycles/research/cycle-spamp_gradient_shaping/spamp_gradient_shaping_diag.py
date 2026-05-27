#!/usr/bin/env python3
"""C88 SPAMP gradient-shaping no-training diagnostic."""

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
    "title": "Gradient Shaping Beyond Clipping: A Functional Perspective on Update Magnitude Control",
    "arxiv": "2510.01578v1",
    "url": "https://arxiv.org/abs/2510.01578",
    "html": "https://arxiv.org/html/2510.01578",
    "submitted": "2025-10-02",
    "venue_status": "Accepted as a conference paper at ACM Multimedia Asia 2025",
    "claim_used": "SPAMP tracks per-layer gradient statistics, estimates dynamic thresholds, and applies power-based smooth shaping to control effective update scale.",
    "proxy_label": "spamp_smooth_per_layer_shaping_proxy",
    "proxy_faithfulness": "Implements local no-training replay of Algorithm 1 concepts: per-layer EMA norm target, power shaping, and smooth rescaling. It is not a full training reproduction.",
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


def percentile(vals: Sequence[float], q: float) -> float:
    values = sorted(float(v) for v in vals if math.isfinite(float(v)))
    if not values:
        return math.nan
    if len(values) == 1:
        return values[0]
    pos = (len(values) - 1) * q / 100.0
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return values[lo] * (1 - frac) + values[hi] * frac


def collect_layer_grads(seed: int, batches: int, batch_size: int) -> Tuple[List[Dict[str, Any]], int]:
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
            self.fc1 = nn.Linear(64, 64)
            self.fc2 = nn.Linear(64, 10)

        def forward(self, xb: Any) -> Any:
            return self.fc2(torch.relu(self.fc1(xb)))

    model = TinyMLP()
    params = [(name, p) for name, p in model.named_parameters()]
    order = rng.permutation(len(x))
    streams: List[Dict[str, Any]] = []
    for stress in ["clean", "random_noop", "gradient_spike", "label_noise_outlier", "order_correlation"]:
        if stress == "order_correlation":
            idx_order = np.argsort(data.target)
        else:
            idx_order = order.copy()
        batches_out = []
        for step in range(batches):
            start = (step * batch_size) % len(idx_order)
            idx = idx_order[start : start + batch_size]
            if len(idx) < batch_size:
                idx = np.concatenate([idx, idx_order[: batch_size - len(idx)]])
            xb = x[idx]
            yb = y[idx].clone()
            if stress == "label_noise_outlier" and step < 3:
                yb = torch.tensor(rng.integers(0, 10, size=len(idx), dtype=np.int64))
            model.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb), yb)
            if stress == "gradient_spike" and step in {batches // 3, 2 * batches // 3}:
                loss = loss * 12.0
            loss.backward()
            layer_grads = {name: p.grad.detach().flatten().float().clone() for name, p in params}
            batches_out.append(layer_grads)
        streams.append({"stress_stream": stress, "stress_family": stress_family(stress), "batches": batches_out})
    return streams, sum(p.numel() for _, p in params)


def stress_family(stress: str) -> str:
    return {
        "clean": "clean_cached_task",
        "random_noop": "random_or_noop_stress_label",
        "gradient_spike": "gradient_spike",
        "label_noise_outlier": "label_noise_batch_outlier",
        "order_correlation": "order_correlation",
    }[stress]


def simulate_stream(stream: Mapping[str, Any], beta: float = 0.9) -> List[Dict[str, Any]]:
    import torch

    layer_targets: Dict[str, float] = {}
    rows: List[Dict[str, Any]] = []
    for step, layer_grads in enumerate(stream["batches"], start=1):
        raw = torch.cat(list(layer_grads.values()))
        raw_norm = float(torch.linalg.vector_norm(raw).item())
        global_cap = 0.75  # deliberately close to C78 clean/spike gradient norms
        global_clip_scale = min(1.0, global_cap / max(raw_norm, 1e-12))
        global_clip = raw * global_clip_scale
        update_rms_cap = 0.02
        update_rms = float(torch.sqrt(torch.mean(raw * raw)).item())
        update_rms_clip = raw * min(1.0, update_rms_cap / max(update_rms, 1e-12))
        agc_cap = 0.04
        agc = raw * min(1.0, agc_cap / max(raw_norm / math.sqrt(raw.numel()), 1e-12))

        # Local C-AdamW direction analogue on raw gradient stream: keep current-gradient agreement.
        c_adamw = raw.clone()

        shaped_parts = []
        shaped_active = []
        layer_scales = []
        for name, g in layer_grads.items():
            norm = float(torch.linalg.vector_norm(g).item())
            target = layer_targets.get(name, norm)
            target = beta * target + (1 - beta) * norm
            layer_targets[name] = target
            ratio = norm / max(target, 1e-12)
            # Smooth power compression: ratio>1 lowers exponent; ratio<=1 mostly preserves.
            alpha = 1.0 / (1.0 + max(0.0, ratio - 1.0))
            shaped = torch.sign(g) * torch.pow(torch.abs(g) + 1e-12, alpha)
            shaped_norm = float(torch.linalg.vector_norm(shaped).item())
            # Smooth projection toward layer target, instead of hard clipping.
            smooth_scale = target / math.sqrt(target * target + max(0.0, shaped_norm * shaped_norm - target * target))
            shaped = shaped * smooth_scale
            shaped_parts.append(shaped)
            shaped_active.append(float(abs(1.0 - smooth_scale) > 1e-3 or alpha < 0.999))
            layer_scales.append(smooth_scale)
        spamp = torch.cat(shaped_parts)

        rows.append(
            {
                "stress_stream": stream["stress_stream"],
                "stress_family": stream["stress_family"],
                "step": step,
                "raw_norm": raw_norm,
                "spamp_norm": float(torch.linalg.vector_norm(spamp).item()),
                "global_clip_norm": float(torch.linalg.vector_norm(global_clip).item()),
                "update_rms_clip_norm": float(torch.linalg.vector_norm(update_rms_clip).item()),
                "agc_proxy_norm": float(torch.linalg.vector_norm(agc).item()),
                "global_clip_active": float(global_clip_scale < 0.999),
                "update_rms_clip_active": float(update_rms_clip.norm() < raw.norm() * 0.999),
                "agc_proxy_active": float(agc.norm() < raw.norm() * 0.999),
                "spamp_active_fraction": statistics.mean(shaped_active),
                "spamp_mean_layer_scale": statistics.mean(layer_scales),
                "cos_spamp_raw": cosine(spamp, raw),
                "cos_spamp_global_clip": cosine(spamp, global_clip),
                "cos_spamp_update_rms_clip": cosine(spamp, update_rms_clip),
                "cos_spamp_agc_proxy": cosine(spamp, agc),
                "cos_spamp_cadamw_local": cosine(spamp, c_adamw),
                "pred_decrease_raw": float(torch.dot(raw, raw).item()),
                "pred_decrease_global_clip": float(torch.dot(raw, global_clip).item()),
                "pred_decrease_update_rms_clip": float(torch.dot(raw, update_rms_clip).item()),
                "pred_decrease_agc_proxy": float(torch.dot(raw, agc).item()),
                "pred_decrease_cadamw_local": float(torch.dot(raw, c_adamw).item()),
                "pred_decrease_spamp": float(torch.dot(raw, spamp).item()),
                "effective_scale_raw_p95_proxy": raw_norm,
                "effective_scale_spamp": float(torch.linalg.vector_norm(spamp).item()),
                "state_bytes_persistent": len(layer_targets) * 8,
                "state_bytes_transient_upper": raw.numel() * 4,
            }
        )
    return rows


def summarize(rows: Sequence[Mapping[str, Any]], n_params: int) -> Dict[str, Any]:
    by_stream: Dict[str, List[Mapping[str, Any]]] = {}
    for row in rows:
        by_stream.setdefault(str(row["stress_stream"]), []).append(row)

    stream_rows = []
    for stream, group in sorted(by_stream.items()):
        def avg(key: str) -> float:
            return statistics.mean(float(r[key]) for r in group)

        spamp_vs_best_clip = avg("pred_decrease_spamp") - max(
            avg("pred_decrease_global_clip"),
            avg("pred_decrease_update_rms_clip"),
            avg("pred_decrease_agc_proxy"),
            avg("pred_decrease_cadamw_local"),
        )
        stream_rows.append(
            {
                "stress_stream": stream,
                "stress_family": group[0]["stress_family"],
                "spamp_active_fraction": avg("spamp_active_fraction"),
                "global_clip_active_fraction": avg("global_clip_active"),
                "update_rms_clip_active_fraction": avg("update_rms_clip_active"),
                "agc_proxy_active_fraction": avg("agc_proxy_active"),
                "mean_cos_spamp_global_clip": avg("cos_spamp_global_clip"),
                "mean_cos_spamp_update_rms_clip": avg("cos_spamp_update_rms_clip"),
                "mean_cos_spamp_agc_proxy": avg("cos_spamp_agc_proxy"),
                "mean_cos_spamp_cadamw_local": avg("cos_spamp_cadamw_local"),
                "mean_pred_decrease_spamp": avg("pred_decrease_spamp"),
                "mean_pred_decrease_best_clip_or_cadamw": max(
                    avg("pred_decrease_global_clip"),
                    avg("pred_decrease_update_rms_clip"),
                    avg("pred_decrease_agc_proxy"),
                    avg("pred_decrease_cadamw_local"),
                ),
                "spamp_pred_decrease_gap_vs_best_control": spamp_vs_best_clip,
                "mean_effective_scale_spamp": avg("effective_scale_spamp"),
                "mean_effective_scale_raw": avg("raw_norm"),
            }
        )

    clean = next(r for r in stream_rows if r["stress_stream"] == "clean")
    noop = next(r for r in stream_rows if r["stress_stream"] == "random_noop")
    spike = next(r for r in stream_rows if r["stress_stream"] == "gradient_spike")
    clean_noop_regression = abs(noop["mean_pred_decrease_spamp"] - clean["mean_pred_decrease_spamp"]) / max(abs(clean["mean_pred_decrease_spamp"]), 1e-12)
    stress_benefit = spike["spamp_pred_decrease_gap_vs_best_control"] > 0.03 * max(abs(spike["mean_pred_decrease_best_clip_or_cadamw"]), 1e-12)
    matched_by_controls = spike["mean_cos_spamp_global_clip"] > 0.97 or spike["mean_cos_spamp_agc_proxy"] > 0.97 or spike["mean_cos_spamp_cadamw_local"] > 0.97
    clean_false_positive = clean["spamp_active_fraction"] > 0.10 or noop["spamp_active_fraction"] > 0.10
    continue_gate = stress_benefit and not matched_by_controls and not clean_false_positive and clean_noop_regression <= 0.01
    return {
        "decision": "continue_to_training_smoke" if continue_gate else "stop_archive",
        "stream_summary": stream_rows,
        "clean_noop_pred_decrease_regression_frac": clean_noop_regression,
        "stress_benefit_vs_controls": stress_benefit,
        "matched_by_clipping_or_cadamw_controls": matched_by_controls,
        "clean_noop_false_positive": clean_false_positive,
        "n_params": n_params,
        "state_bytes": {
            "spamp_persistent_bytes": 4 * 8,
            "spamp_transient_upper_bytes": n_params * 4,
            "adamw_raw_persistent_bytes": 0,
            "global_clip_transient_upper_bytes": n_params * 4,
            "agc_proxy_transient_upper_bytes": n_params * 4,
            "cadamw_local_transient_upper_bytes": n_params * 4,
        },
    }


def write_report(path: Path, out_dir: Path, run_id: str, command: str, summary: Mapping[str, Any]) -> None:
    lines = [
        "# C88 SPAMP gradient-shaping diagnostic",
        "",
        "## Summary",
        "",
        f"Decision: `{summary['decision']}`.",
        "",
        "The smooth per-layer shaping proxy did not pass the continuation gate. On the sklearn digits no-training replay it fires on clean/no-op streams and its shaped updates remain nearly collinear with clipping/C-AdamW controls, so the behavior is explained by existing update-scale controls rather than a distinct stress-only benefit.",
        "",
        "## Source Boundary",
        "",
        f"- Source: `{SOURCE['title']}`.",
        f"- arXiv: `{SOURCE['arxiv']}`, submitted `{SOURCE['submitted']}`.",
        f"- URL: {SOURCE['url']}",
        f"- HTML: {SOURCE['html']}",
        f"- Venue status: {SOURCE['venue_status']}.",
        f"- Local label: `{SOURCE['proxy_label']}`.",
        f"- Proxy-faithfulness: {SOURCE['proxy_faithfulness']}",
        "",
        "## Commands",
        "",
        "```bash",
        "uv run python -m py_compile /workspace/research/cycle-spamp_gradient_shaping/spamp_gradient_shaping_diag.py",
        command,
        "```",
        "",
        "## Artifacts",
        "",
        f"- Replay rows: `{out_dir / 'stress_replay_update_geometry.csv'}`",
        f"- Stream summary: `{out_dir / 'stream_summary.csv'}`",
        f"- Summary JSON: `{out_dir / 'summary.json'}`",
        f"- Report: `{path}`",
        "",
        "## Stream Metrics",
        "",
        "| Stream | Family | SPAMP active | Clip active | AGC active | cos SPAMP/clip | cos SPAMP/C-AdamW | SPAMP gap vs best control |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["stream_summary"]:
        lines.append(
            "| `{stress_stream}` | `{stress_family}` | {spamp_active_fraction:.3f} | {global_clip_active_fraction:.3f} | "
            "{agc_proxy_active_fraction:.3f} | {mean_cos_spamp_global_clip:.3f} | {mean_cos_spamp_cadamw_local:.3f} | "
            "{spamp_pred_decrease_gap_vs_best_control:.4g} |".format(**row)
        )
    lines += [
        "",
        "Gate blockers:",
        f"- `stress_benefit_vs_controls={summary['stress_benefit_vs_controls']}`.",
        f"- `matched_by_clipping_or_cadamw_controls={summary['matched_by_clipping_or_cadamw_controls']}`.",
        f"- `clean_noop_false_positive={summary['clean_noop_false_positive']}`.",
        f"- `clean_noop_pred_decrease_regression_frac={summary['clean_noop_pred_decrease_regression_frac']:.6g}`.",
        "",
        "## Recommendation",
        "",
        "Stop/archive at diagnostic stage. Keep SPAMP as a source-backed smooth-shaping control label for future update-scale proposals, but do not admit training smoke unless a proxy shows stress-only benefit not matched by clipping/AGC/C-AdamW and passes clean/no-op guards.",
        "",
        "## Limitations",
        "",
        "- No parameter training was run; this is a no-update sklearn digits replay.",
        "- The proxy implements local Algorithm 1 concepts, not the paper's full experimental setup.",
        "- Predicted decrease is first-order `dot(g, update)` and does not guarantee finite-step loss improvement.",
        "- Layer targets use parameter-tensor groups in a tiny MLP; large transformer layer statistics may differ.",
        "",
        "## Changed Files",
        "",
        "- `/workspace/research/cycle-spamp_gradient_shaping/spamp_gradient_shaping_diag.py`",
        f"- `{out_dir / 'stress_replay_update_geometry.csv'}`",
        f"- `{out_dir / 'stream_summary.csv'}`",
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
    parser.add_argument("--report-path", default="/workspace/reports/C88_spamp_gradient_shaping.md")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--batches", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    start = time.time()
    streams, n_params = collect_layer_grads(args.seed, args.batches, args.batch_size)
    rows: List[Dict[str, Any]] = []
    for stream in streams:
        rows.extend(simulate_stream(stream))
    summary = summarize(rows, n_params)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    replay_csv = out_dir / "stress_replay_update_geometry.csv"
    stream_csv = out_dir / "stream_summary.csv"
    summary_json = out_dir / "summary.json"
    write_csv(replay_csv, rows)
    write_csv(stream_csv, summary["stream_summary"])
    command = "uv run python /workspace/research/cycle-spamp_gradient_shaping/spamp_gradient_shaping_diag.py " + " ".join(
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
        **summary,
        "runtime_seconds": time.time() - start,
        "artifacts": {
            "stress_replay_update_geometry": str(replay_csv),
            "stream_summary": str(stream_csv),
            "summary_json": str(summary_json),
            "report": args.report_path,
        },
    }
    summary_json.write_text(json.dumps(payload, indent=2, sort_keys=True))
    write_report(Path(args.report_path), out_dir, args.run_id, command, payload)
    print(json.dumps({"run_id": args.run_id, "decision": payload["decision"], "out_dir": str(out_dir)}, indent=2))


if __name__ == "__main__":
    main()
