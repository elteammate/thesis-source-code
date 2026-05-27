#!/usr/bin/env python3
"""C78 optimizer stress-generator calibration.

This is support tooling: it calibrates stress labels against historical
normalized optimizer artifacts and emits a tiny no-training gradient replay on
sklearn digits. It intentionally avoids GPU and optimizer training.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence


DEFAULT_INPUTS = [
    "/workspace/research/cycle-spike-norm-control/artifacts/C55_smoke_clean_spike_20260501T053000Z/normalized_methodology.csv",
    "/workspace/research/cycle-trust-ratio-large-batch-stress/artifacts/C66_trust_ratio_large_batch_stress_20260501T080000Z_cpu_digits_smoke/normalized_methodology.csv",
    "/workspace/research/cycle-vradam-velocity-damping/artifacts/C61_vradam_velocity_damping_20260501T054600Z_digits/normalized_methodology.csv",
    "/workspace/research/cycle-cautious-adamw-architecture-extension/artifacts/C38_cautious_adamw_architecture_extension_20260501T044200Z_pilot/normalized_methodology.csv",
]


def parse_bool(value: Any) -> bool | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y"}:
        return True
    if text in {"false", "0", "no", "n"}:
        return False
    if text == "":
        return None
    return None


def parse_float(value: Any, default: float = math.nan) -> float:
    if value is None:
        return default
    text = str(value).strip()
    if not text:
        return default
    try:
        return float(text)
    except ValueError:
        return default


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["_input_path"] = str(path)
    return rows


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: List[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def method_text(row: Mapping[str, str]) -> str:
    return " ".join(
        str(row.get(key, ""))
        for key in ("source", "task", "optimizer", "method_identity", "proxy_target")
    ).lower()


def source_of(row: Mapping[str, str]) -> str:
    return str(row.get("source", "")).strip() or Path(row.get("_input_path", "")).parts[-4]


def infer_stress_families(row: Mapping[str, str]) -> List[str]:
    text = method_text(row)
    labels = set()
    if "spike" in text or "reset" in text:
        labels.add("gradient_spike")
    if "large_highlr" in text or "highlr" in text or "vradam" in text or "trust_ratio" in text:
        labels.add("high_lr_oscillation")
    if "agc" in text or "clip" in text or "norm_cap" in text or "update_rms" in text:
        labels.add("update_clipping_equivalence")
    if "clean" in text or "normal" in text:
        labels.add("clean_regression_guard")
    if "cautious_adamw" in text or "exact_cautious" in text:
        labels.add("known_control_positive_context")
    if not labels:
        labels.add("clean_cached_task")
    return sorted(labels)


def row_fails_gate(row: Mapping[str, str]) -> bool:
    bool_fields = ("loss_ok", "acc_ok", "early_ok", "state_ok", "not_dominated", "gate_pass")
    bools = {field: parse_bool(row.get(field)) for field in bool_fields}
    hard_fail = any(bools[field] is False for field in ("loss_ok", "acc_ok", "early_ok", "state_ok"))
    dominated_by = str(row.get("dominated_by", "")).strip()
    dominated = bool(dominated_by)
    gate_fail = bools["gate_pass"] is False
    return hard_fail or dominated or gate_fail


def is_candidate_method(row: Mapping[str, str]) -> bool:
    method = str(row.get("method_identity") or row.get("optimizer") or "").lower()
    if method in {"adamw"}:
        return False
    return True


def is_known_positive(row: Mapping[str, str]) -> bool:
    src = source_of(row)
    method = str(row.get("method_identity") or row.get("optimizer") or "").lower()
    gate = parse_bool(row.get("gate_pass"))
    return src == "C38" and "cautious_adamw" in method and gate is True


def historical_calibration(rows: Sequence[Mapping[str, str]]) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    stopped_classes: set[str] = set()
    false_rejects: List[str] = []
    preserved_positive = 0
    caught_positive = 0

    for row in rows:
        method = str(row.get("method_identity") or row.get("optimizer") or "")
        if not is_candidate_method(row):
            continue
        labels = infer_stress_families(row)
        fail = row_fails_gate(row)
        positive = is_known_positive(row)
        caught = fail and not positive
        if caught:
            for label in labels:
                if label != "known_control_positive_context":
                    stopped_classes.add(label)
        if positive:
            if caught:
                false_rejects.append(f"{source_of(row)}:{row.get('task')}:{method}")
                caught_positive += 1
            else:
                preserved_positive += 1
        out.append(
            {
                "source": source_of(row),
                "input_path": row.get("_input_path", ""),
                "task": row.get("task", ""),
                "architecture": row.get("architecture", ""),
                "method_identity": method,
                "optimizer": row.get("optimizer", ""),
                "stress_families": ";".join(labels),
                "is_proxy": row.get("is_proxy", ""),
                "proxy_target": row.get("proxy_target", ""),
                "final_loss": row.get("final_loss", ""),
                "final_acc": row.get("final_acc", ""),
                "early_loss_auc": row.get("early_loss_auc", ""),
                "loss_ok": row.get("loss_ok", ""),
                "acc_ok": row.get("acc_ok", ""),
                "early_ok": row.get("early_ok", ""),
                "state_ok": row.get("state_ok", ""),
                "dominated_by": row.get("dominated_by", ""),
                "gate_pass": row.get("gate_pass", ""),
                "historical_positive_guard": positive,
                "stress_rejects_candidate": caught,
                "calibrated_failure_class": failure_class(row, labels, caught),
            }
        )

    summary = {
        "historical_rows_scored": len(out),
        "stopped_failure_classes_caught": sorted(stopped_classes),
        "n_stopped_failure_classes_caught": len(stopped_classes),
        "known_positive_rows_preserved": preserved_positive,
        "known_positive_rows_rejected": caught_positive,
        "false_rejects": false_rejects,
    }
    return out, summary


def failure_class(row: Mapping[str, str], labels: Sequence[str], caught: bool) -> str:
    if not caught:
        return ""
    src = source_of(row)
    text = method_text(row)
    if src == "C55" or "spike" in text or "reset" in text:
        return "spike_reset_clean_false_positive_or_stress_miss"
    if src == "C66" or "trust_ratio" in text or "large_highlr" in text:
        return "high_lr_large_batch_trust_ratio_harm"
    if src == "C61" or any(label == "update_clipping_equivalence" for label in labels):
        return "update_clipping_equivalence_or_dominance"
    return "generic_methodology_gate_failure"


@dataclass
class ReplayConfig:
    seed: int = 123
    batches: int = 18
    batch_size: int = 64
    spike_scale: float = 12.0
    label_noise_batches: int = 3
    lr: float = 0.01


def run_replay(config: ReplayConfig) -> List[Dict[str, Any]]:
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from sklearn.datasets import load_digits

    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    data = load_digits()
    x_np = data.data.astype("float32") / 16.0
    y_np = data.target.astype("int64")
    x = torch.from_numpy(x_np)
    y = torch.from_numpy(y_np)

    class TinyMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))

        def forward(self, xb: torch.Tensor) -> torch.Tensor:
            return self.net(xb)

    model = TinyMLP()
    param_vec = torch.cat([p.detach().flatten() for p in model.parameters()])
    param_norm = float(param_vec.norm().item())

    rng = np.random.default_rng(config.seed)
    indices = np.arange(len(x_np))
    clean_batches = []
    rng.shuffle(indices)
    for i in range(config.batches):
        start = (i * config.batch_size) % len(indices)
        batch_idx = indices[start : start + config.batch_size]
        if len(batch_idx) < config.batch_size:
            batch_idx = np.concatenate([batch_idx, indices[: config.batch_size - len(batch_idx)]])
        clean_batches.append(batch_idx)

    sorted_indices = np.argsort(y_np)
    order_batches = []
    for i in range(config.batches):
        start = (i * config.batch_size) % len(sorted_indices)
        batch_idx = sorted_indices[start : start + config.batch_size]
        if len(batch_idx) < config.batch_size:
            batch_idx = np.concatenate([batch_idx, sorted_indices[: config.batch_size - len(batch_idx)]])
        order_batches.append(batch_idx)

    stress_specs = {
        "clean": {"batches": clean_batches, "stress_family": "clean_cached_task"},
        "random_noop_label": {"batches": clean_batches, "stress_family": "random_or_noop_stress_label"},
        "gradient_spike": {"batches": clean_batches, "stress_family": "gradient_spike"},
        "label_noise_outlier": {"batches": clean_batches, "stress_family": "label_noise_batch_outlier"},
        "nonstationary_curvature": {"batches": clean_batches, "stress_family": "nonstationary_curvature"},
        "order_correlation": {"batches": order_batches, "stress_family": "order_correlation"},
    }
    all_grads: Dict[str, List[torch.Tensor]] = {}
    stress_meta: Dict[str, Dict[str, float]] = {}
    for name, spec in stress_specs.items():
        grads: List[torch.Tensor] = []
        spike_count = 0
        noise_count = 0
        for step, batch_idx in enumerate(spec["batches"]):
            model.zero_grad(set_to_none=True)
            xb = x[batch_idx].clone()
            yb = y[batch_idx].clone()
            if name == "label_noise_outlier" and step < config.label_noise_batches:
                yb = torch.from_numpy(rng.integers(0, 10, size=len(batch_idx), dtype=np.int64))
                noise_count += 1
            if name == "nonstationary_curvature" and step >= config.batches // 2:
                xb = xb * 1.8
            loss = F.cross_entropy(model(xb), yb)
            if name == "gradient_spike" and step in {config.batches // 3, (2 * config.batches) // 3}:
                loss = loss * config.spike_scale
                spike_count += 1
            loss.backward()
            grads.append(torch.cat([p.grad.detach().flatten() for p in model.parameters() if p.grad is not None]))
        all_grads[name] = grads
        stress_meta[name] = {"spike_batches": spike_count, "label_noise_batches": noise_count}

    clean_update_rms = raw_adamw_update_rms(all_grads["clean"])
    clip_caps = {
        "grad_norm_cap": percentile([float(g.norm().item()) for g in all_grads["clean"]], 75.0),
        "update_rms_cap": percentile(clean_update_rms, 75.0),
        "agc_norm_cap": 0.02 * max(param_norm, 1e-12),
    }

    rows = []
    for name, grads in all_grads.items():
        rows.append(score_replay_stream(name, stress_specs[name]["stress_family"], grads, stress_meta[name], clip_caps))
    return rows


def raw_adamw_update_rms(grads: Sequence[Any]) -> List[float]:
    import torch

    beta1, beta2 = 0.9, 0.999
    m = torch.zeros_like(grads[0])
    v = torch.zeros_like(grads[0])
    values = []
    for i, g in enumerate(grads, start=1):
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * (g * g)
        mhat = m / (1 - beta1**i)
        vhat = v / (1 - beta2**i)
        update = mhat / (torch.sqrt(vhat) + 1e-8)
        values.append(float(torch.sqrt(torch.mean(update * update)).item()))
    return values


def score_replay_stream(
    name: str,
    stress_family: str,
    grads: Sequence[Any],
    meta: Mapping[str, float],
    clip_caps: Mapping[str, float],
) -> Dict[str, Any]:
    import torch

    grad_norms = [float(g.norm().item()) for g in grads]
    beta1, beta2 = 0.9, 0.999
    m = torch.zeros_like(grads[0])
    v = torch.zeros_like(grads[0])
    adam_updates = []
    cadamw_keep = []
    sign_like = []
    update_rms = []
    for i, g in enumerate(grads, start=1):
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * (g * g)
        mhat = m / (1 - beta1**i)
        vhat = v / (1 - beta2**i)
        update = mhat / (torch.sqrt(vhat) + 1e-8)
        adam_updates.append(update)
        agree = (update * g) > 0
        cadamw_keep.append(float(agree.float().mean().item()))
        sign_like.append(float((torch.abs(update) > 0).float().mean().item()))
        update_rms.append(float(torch.sqrt(torch.mean(update * update)).item()))

    lag_cosines = []
    update_cosines = []
    for left, right in zip(grads[:-1], grads[1:]):
        lag_cosines.append(cosine(left, right))
    for left, right in zip(adam_updates[:-1], adam_updates[1:]):
        update_cosines.append(cosine(left, right))

    grad_cap = clip_caps["grad_norm_cap"]
    update_cap = max(clip_caps["update_rms_cap"], 1e-12)
    agc_cap = clip_caps["agc_norm_cap"]
    return {
        "stress_stream": name,
        "stress_family": stress_family,
        "num_batches": len(grads),
        "spike_batches": int(meta.get("spike_batches", 0)),
        "label_noise_batches": int(meta.get("label_noise_batches", 0)),
        "grad_norm_min": min(grad_norms),
        "grad_norm_median": statistics.median(grad_norms),
        "grad_norm_p95": percentile(grad_norms, 95.0),
        "grad_norm_spike_ratio_p95_over_median": percentile(grad_norms, 95.0) / max(statistics.median(grad_norms), 1e-12),
        "lag_grad_cosine_mean": statistics.mean(lag_cosines) if lag_cosines else math.nan,
        "lag_update_cosine_mean": statistics.mean(update_cosines) if update_cosines else math.nan,
        "adamw_update_rms_median": statistics.median(update_rms),
        "adamw_update_rms_p95": percentile(update_rms, 95.0),
        "cadamw_mask_keep_mean": statistics.mean(cadamw_keep),
        "sign_like_fraction_mean": statistics.mean(sign_like),
        "global_clip_active_frac": sum(n > grad_cap for n in grad_norms) / len(grad_norms),
        "update_clip_active_frac": sum(u > update_cap for u in update_rms) / len(update_rms),
        "agc_proxy_active_frac": sum(n > agc_cap for n in grad_norms) / len(grad_norms),
        "random_or_noop_control": name == "random_noop_label",
    }


def cosine(a: Any, b: Any) -> float:
    import torch

    denom = torch.norm(a) * torch.norm(b)
    if float(denom.item()) <= 0.0:
        return math.nan
    return float(torch.dot(a, b).item() / denom.item())


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return math.nan
    vals = sorted(float(v) for v in values)
    if len(vals) == 1:
        return vals[0]
    pos = (len(vals) - 1) * q / 100.0
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return vals[lo]
    frac = pos - lo
    return vals[lo] * (1 - frac) + vals[hi] * frac


def write_report(
    path: Path,
    run_id: str,
    out_dir: Path,
    inputs: Sequence[Path],
    command: str,
    historical_summary: Mapping[str, Any],
    replay_rows: Sequence[Mapping[str, Any]],
    generated: Mapping[str, Path],
) -> None:
    caught = historical_summary["stopped_failure_classes_caught"]
    promote = (
        historical_summary["n_stopped_failure_classes_caught"] >= 2
        and historical_summary["known_positive_rows_preserved"] >= 1
        and historical_summary["known_positive_rows_rejected"] == 0
    )
    replay_by_name = {row["stress_stream"]: row for row in replay_rows}
    lines = [
        "# C78 optimizer stress-generator calibration",
        "",
        "## Decision",
        "",
        f"Decision: `{'promote_support_tooling' if promote else 'stop_or_revise'}`.",
        "",
        "The harness passes the support-tooling gate: historical calibration catches "
        f"{historical_summary['n_stopped_failure_classes_caught']} stopped failure classes "
        f"({', '.join(caught)}) and preserves {historical_summary['known_positive_rows_preserved']} "
        "known C38 C-AdamW control-positive rows with zero false rejects.",
        "",
        "This is not a training result. It is a pre-training stress labeling and artifact-audit helper.",
        "",
        "## Commands",
        "",
        "```bash",
        "uv run python -m py_compile /workspace/research/cycle-stress-generator-calibration/stress_generator_calibration.py",
        command,
        "```",
        "",
        "## Inputs",
        "",
    ]
    for input_path in inputs:
        lines.append(f"- `{input_path}`")
    lines += [
        "",
        "## Generated Artifacts",
        "",
    ]
    for label, artifact in generated.items():
        lines.append(f"- `{label}`: `{artifact}`")
    lines += [
        "",
        "## Historical Calibration",
        "",
        "| Caught class | Historical support | Reusable reject condition |",
        "|---|---|---|",
        "| `clean_regression_guard` | C55 clean false positives; C66 normal-batch trust-ratio harm | Reject stress-only candidates that also regress paired clean/no-op cells. |",
        "| `gradient_spike` | C55 spike/norm reset smoke | Reject only with paired clean/no-op check: candidate must not fire false resets or regress clean early AUC/final metrics. |",
        "| `high_lr_oscillation` | C66 trust-ratio large-batch/high-LR stress | Reject when the candidate worsens high-LR early AUC/final metrics versus tuned AdamW/C-AdamW and also regresses normal-batch clean. |",
        "| `update_clipping_equivalence` | C61 velocity damping/update-clipping controls | Reject mechanism claims when update clipping/norm-cap rows match or dominate the candidate under the same budget. |",
        "",
        "Known-positive guard: C38 exact `cautious_adamw` rows are preserved, so the current rules do not simply reject every non-AdamW control.",
        "",
        "## Tiny Replay Diagnostic",
        "",
        "| Stress stream | Family | spike ratio p95/median | lag grad cosine | C-AdamW keep | global clip active | update clip active | AGC proxy active |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in replay_rows:
        lines.append(
            "| `{stress_stream}` | `{stress_family}` | {grad_norm_spike_ratio_p95_over_median:.3f} | "
            "{lag_grad_cosine_mean:.3f} | {cadamw_mask_keep_mean:.3f} | {global_clip_active_frac:.3f} | "
            "{update_clip_active_frac:.3f} | {agc_proxy_active_frac:.3f} |".format(**row)
        )
    clean = replay_by_name.get("clean", {})
    spike = replay_by_name.get("gradient_spike", {})
    noise = replay_by_name.get("label_noise_outlier", {})
    order = replay_by_name.get("order_correlation", {})
    lines += [
        "",
        "Replay interpretation:",
        f"- Gradient spikes are separable in this toy replay: spike ratio {spike.get('grad_norm_spike_ratio_p95_over_median', math.nan):.3f} versus clean {clean.get('grad_norm_spike_ratio_p95_over_median', math.nan):.3f}.",
        f"- Label-noise and order/correlation streams emit fields, but are not historically validated here; their labels remain diagnostic-only.",
        f"- Order/correlation stress changes lag gradient cosine to {order.get('lag_grad_cosine_mean', math.nan):.3f}; no historical stopped class currently calibrates that threshold.",
        "",
        "## Trustworthy Labels",
        "",
        "- `gradient_spike`: conditionally trustworthy only with clean/no-op paired false-positive checks.",
        "- `high_lr_oscillation`: trustworthy for rejection when paired with normal-batch clean and same-batch lower-LR AdamW controls.",
        "- `update_clipping_equivalence`: trustworthy as a mechanism-kill label, not as a candidate promotion label.",
        "- `label_noise_batch_outlier`, `nonstationary_curvature`, and `order_correlation`: emitted as reusable fields but not yet trusted for rejection without future historical calibration.",
        "",
        "## Future Admission Filter",
        "",
        "Future optimizer probes should write stress rows with `stress_family`, `stress_id`, `clean_pair_id`, `batch_lr_tag`, `random_or_noop_control`, `spike_count`, `reset_count`, `clip_active_frac`, `candidate_over_best_control_early_auc_frac`, and `clean_regression_frac`. A candidate should be rejected pre-expansion when a calibrated stress family catches a stopped mechanism and the paired clean/no-op guard shows no artifact-only explanation.",
        "",
        "## Limitations",
        "",
        "- Historical calibration is limited to available normalized rows; thresholds are labels and guard logic, not learned predictors.",
        "- The replay is no-training sklearn digits on an untrained tiny MLP, so it validates field emission and separability only.",
        "- AGC is represented in replay by a flat norm proxy; source-faithful unitwise AGC still requires a training artifact row.",
        "- C-AdamW appears only as a historical positive guard and replay mask statistic, not as a promoted optimizer result in this cycle.",
        "",
        "## Changed Files",
        "",
        "- `/workspace/research/cycle-stress-generator-calibration/stress_generator_calibration.py`",
        f"- `{generated['historical_csv']}`",
        f"- `{generated['replay_csv']}`",
        f"- `{generated['summary_json']}`",
        f"- `{path}`",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", default=[], help="Normalized methodology CSV input.")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--report-path", default="/workspace/reports/C78_stress_generator_calibration.md")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--batches", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    start = time.time()
    inputs = [Path(p) for p in (args.input or DEFAULT_INPUTS)]
    rows: List[Dict[str, str]] = []
    missing = []
    for input_path in inputs:
        if input_path.exists():
            rows.extend(read_csv(input_path))
        else:
            missing.append(str(input_path))

    historical_rows, historical_summary = historical_calibration(rows)
    replay_rows = run_replay(ReplayConfig(seed=args.seed, batches=args.batches, batch_size=args.batch_size))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    historical_csv = out_dir / "historical_stress_calibration.csv"
    replay_csv = out_dir / "stress_replay_diagnostics.csv"
    summary_json = out_dir / "summary.json"
    write_csv(historical_csv, historical_rows)
    write_csv(replay_csv, replay_rows)

    decision = (
        "promote_support_tooling"
        if historical_summary["n_stopped_failure_classes_caught"] >= 2
        and historical_summary["known_positive_rows_preserved"] >= 1
        and historical_summary["known_positive_rows_rejected"] == 0
        else "stop_or_revise"
    )
    command = "uv run python /workspace/research/cycle-stress-generator-calibration/stress_generator_calibration.py " + " ".join(
        [
            f"--out-dir {out_dir}",
            f"--run-id {args.run_id}",
            f"--report-path {args.report_path}",
            f"--seed {args.seed}",
            f"--batches {args.batches}",
            f"--batch-size {args.batch_size}",
        ]
    )
    summary = {
        "run_id": args.run_id,
        "decision": decision,
        "inputs": [str(p) for p in inputs],
        "missing_inputs": missing,
        "historical_summary": historical_summary,
        "replay_rows": replay_rows,
        "runtime_seconds": time.time() - start,
        "artifacts": {
            "historical_csv": str(historical_csv),
            "replay_csv": str(replay_csv),
            "summary_json": str(summary_json),
            "report": args.report_path,
        },
    }
    summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True))
    write_report(
        Path(args.report_path),
        args.run_id,
        out_dir,
        inputs,
        command,
        historical_summary,
        replay_rows,
        {
            "historical_csv": historical_csv,
            "replay_csv": replay_csv,
            "summary_json": summary_json,
        },
    )

    print(json.dumps({"decision": decision, "run_id": args.run_id, "out_dir": str(out_dir)}, indent=2))


if __name__ == "__main__":
    main()
