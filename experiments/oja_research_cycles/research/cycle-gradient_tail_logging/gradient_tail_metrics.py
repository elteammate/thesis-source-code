#!/usr/bin/env python3
"""Compute simple gradient-tail metrics for optimizer probes."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


def metrics(values: np.ndarray) -> dict[str, float]:
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {k: float("nan") for k in ["n", "mean_abs", "p95_abs", "p99_abs", "tail_ratio_99_50", "excess_kurtosis"]}
    absx = np.abs(x)
    mean = float(np.mean(x))
    std = float(np.std(x))
    p50 = float(np.quantile(absx, 0.50))
    p95 = float(np.quantile(absx, 0.95))
    p99 = float(np.quantile(absx, 0.99))
    if std <= 1e-30:
        kurt = 0.0
    else:
        z = (x - mean) / std
        kurt = float(np.mean(z**4) - 3.0)
    return {
        "n": float(x.size),
        "mean_abs": float(np.mean(absx)),
        "p95_abs": p95,
        "p99_abs": p99,
        "tail_ratio_99_50": p99 / max(p50, 1e-30),
        "excess_kurtosis": kurt,
    }


def synthetic_rows(seed: int) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    streams = {
        "gaussian": rng.normal(0.0, 1.0, size=8192),
        "student_t_df3": rng.standard_t(3, size=8192),
        "spike_mixture": np.where(rng.random(8192) < 0.02, rng.normal(0.0, 25.0, 8192), rng.normal(0.0, 1.0, 8192)),
        "concentrated": rng.normal(0.0, 0.25, size=8192),
    }
    for name, values in streams.items():
        row = {"source": "C101", "stream": name, **metrics(values)}
        rows.append(row)
    return rows


def csv_rows(path: Path, value_column: str, group_column: str | None) -> list[dict[str, Any]]:
    groups: dict[str, list[float]] = {}
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            group = row[group_column] if group_column else path.stem
            try:
                val = float(row[value_column])
            except (KeyError, ValueError):
                continue
            groups.setdefault(group, []).append(val)
    return [{"source": "C101", "stream": group, **metrics(np.asarray(vals))} for group, vals in sorted(groups.items())]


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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-csv")
    p.add_argument("--value-column", default="gradient_value")
    p.add_argument("--group-column")
    p.add_argument("--out-csv", default="/workspace/research/cycle-gradient_tail_logging/artifacts/C101_gradient_tail_metrics_synthetic.csv")
    p.add_argument("--summary-json", default="/workspace/research/cycle-gradient_tail_logging/artifacts/C101_gradient_tail_metrics_summary.json")
    p.add_argument("--seed", type=int, default=101)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.input_csv:
        rows = csv_rows(Path(args.input_csv), args.value_column, args.group_column)
        mode = "csv"
    else:
        rows = synthetic_rows(args.seed)
        mode = "synthetic"
    write_csv(Path(args.out_csv), rows)
    summary = {
        "mode": mode,
        "rows": len(rows),
        "out_csv": args.out_csv,
        "metrics": ["mean_abs", "p95_abs", "p99_abs", "tail_ratio_99_50", "excess_kurtosis"],
        "recommendation": "Log these fields per layer/stream in future optimizer probes that make AdamW-vs-SGD or heavy-tail claims.",
    }
    Path(args.summary_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary_json).write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
