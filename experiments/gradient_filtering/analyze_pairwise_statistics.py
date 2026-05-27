#!/usr/bin/env python3
"""Pairwise stratified rank-sum tests for gradient-filtering seeded reruns."""

from __future__ import annotations

import argparse
import csv
import itertools
from collections import Counter, defaultdict
from pathlib import Path


DEFAULT_RAW = Path("/work/finale/drafts/multiseed_rerun/multiseed_raw_results.csv")
DEFAULT_OUT = Path("/work/finale/drafts/multiseed_rerun/multiseed_pairwise_statistics.csv")

OPTIMIZER_ORDER = ["Adam", "Momentum", "RMSProp", "FourierAdam", "DCTAdam", "HadamardAdam"]
OPT_LABELS = {
    "Adam": "Adam",
    "Momentum": "Momentum",
    "RMSProp": "RMSProp",
    "FourierAdam": "Fourier-Adam",
    "DCTAdam": "DCT-Adam",
    "HadamardAdam": "Hadamard-Adam",
}
TASK_NAMES = {
    ("XorProblem(dims=8)", "MLP_2layer"): "XOR-8 MLP-2",
    ("XorProblem(dims=8)", "MLP_3layer"): "XOR-8 MLP-3",
    ("MnistProblem", "MLP_2layer"): "MNIST MLP-2",
    ("MnistProblem", "CNN_4layer"): "MNIST CNN-4",
    ("LanguageModelProblem", "RNN_Small"): "LM RNN",
    ("CifarProblem", "ResNet_Tiny"): "CIFAR ResNet-Tiny",
}
TASK_ORDER = [
    "XOR-8 MLP-2",
    "XOR-8 MLP-3",
    "MNIST MLP-2",
    "MNIST CNN-4",
    "LM RNN",
    "CIFAR ResNet-Tiny",
]
PAIRWISE_TASK_ORDER = [task for task in TASK_ORDER if not task.startswith("XOR-")]


def read_losses(path: Path) -> dict[str, dict[str, list[float]]]:
    losses: dict[str, dict[str, list[float]]] = {
        task: {optimizer: [] for optimizer in OPTIMIZER_ORDER}
        for task in PAIRWISE_TASK_ORDER
    }
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            task = TASK_NAMES.get((row["problem"], row["model"]))
            optimizer = row["optimizer"]
            if (
                task in losses
                and optimizer in losses[task]
                and row.get("status") == "ok"
                and row.get("finite") == "True"
                and row.get("final_test_loss") not in {"", "nan", "NaN"}
            ):
                losses[task][optimizer].append(float(row["final_test_loss"]))

    missing = [
        f"{task}/{optimizer}"
        for task in PAIRWISE_TASK_ORDER
        for optimizer in OPTIMIZER_ORDER
        if not losses[task][optimizer]
    ]
    if missing:
        raise ValueError(f"Missing finite completed runs: {', '.join(missing)}")
    return losses


def task_u(row_losses: list[float], col_losses: list[float]) -> float:
    wins = 0.0
    for row_loss in row_losses:
        for col_loss in col_losses:
            if row_loss < col_loss:
                wins += 1.0
            elif row_loss == col_loss:
                wins += 0.5
    return wins


def task_null_distribution(n_a: int, n_b: int) -> Counter[int]:
    max_u = n_a * n_b
    dp = [
        [[0 for _ in range(max_u + 1)] for _ in range(n_b + 1)]
        for _ in range(n_a + 1)
    ]
    dp[0][0][0] = 1
    for a_seen in range(n_a + 1):
        for b_seen in range(n_b + 1):
            current = dp[a_seen][b_seen]
            if a_seen < n_a:
                target = dp[a_seen + 1][b_seen]
                for u_value, count in enumerate(current):
                    if count:
                        target[u_value] += count
            if b_seen < n_b:
                target = dp[a_seen][b_seen + 1]
                for u_value, count in enumerate(current):
                    if count:
                        target[u_value + a_seen] += count
    return Counter({u_value: count for u_value, count in enumerate(dp[n_a][n_b]) if count})


def combined_null_distribution(sample_sizes: list[tuple[int, int]]) -> Counter[int]:
    combined = Counter({0: 1})
    for n_a, n_b in sample_sizes:
        task_dist = task_null_distribution(n_a, n_b)
        next_combined: Counter[int] = Counter()
        for previous_u, previous_count in combined.items():
            for task_u_value, task_count in task_dist.items():
                next_combined[previous_u + task_u_value] += previous_count * task_count
        combined = next_combined
    return combined


def p_values(u: float, distribution: Counter[int], max_u: int) -> tuple[float, float]:
    total = sum(distribution.values())
    center = max_u / 2
    distance = abs(u - center)
    two_sided = sum(
        count
        for null_u, count in distribution.items()
        if abs(null_u - center) >= distance - 1e-12
    ) / total
    one_sided_better = sum(
        count
        for null_u, count in distribution.items()
        if null_u >= u - 1e-12
    ) / total
    return two_sided, one_sided_better


def holm_adjust(rows: list[dict[str, object]]) -> None:
    ordered = sorted(rows, key=lambda row: float(row["p_two_sided"]))
    m = len(ordered)
    previous = 0.0
    for index, row in enumerate(ordered):
        adjusted = min(1.0, (m - index) * float(row["p_two_sided"]))
        adjusted = max(previous, adjusted)
        row["p_holm"] = adjusted
        previous = adjusted


def analyze(path: Path) -> list[dict[str, object]]:
    losses = read_losses(path)
    rows: list[dict[str, object]] = []
    for left, right in itertools.combinations(OPTIMIZER_ORDER, 2):
        task_rows = []
        total_u = 0.0
        max_u = 0
        sample_sizes = []
        for task in PAIRWISE_TASK_ORDER:
            left_losses = losses[task][left]
            right_losses = losses[task][right]
            u_value = task_u(left_losses, right_losses)
            total_u += u_value
            pairs = len(left_losses) * len(right_losses)
            max_u += pairs
            sample_sizes.append((len(left_losses), len(right_losses)))
            task_rows.append((task, u_value, pairs))

        if total_u >= max_u / 2:
            better, worse = left, right
            oriented_u = total_u
            oriented_task_rows = task_rows
        else:
            better, worse = right, left
            oriented_u = max_u - total_u
            oriented_task_rows = [
                (task, pairs - u_value, pairs)
                for task, u_value, pairs in task_rows
            ]

        null = combined_null_distribution(sample_sizes)
        p_two_sided, p_one_sided = p_values(oriented_u, null, max_u)
        rows.append(
            {
                "better_optimizer": OPT_LABELS[better],
                "worse_optimizer": OPT_LABELS[worse],
                "u_statistic": f"{oriented_u:.1f}",
                "max_u": max_u,
                "win_probability": oriented_u / max_u,
                "p_one_sided": p_one_sided,
                "p_two_sided": p_two_sided,
                "p_holm": 1.0,
                "n_task_models": len(PAIRWISE_TASK_ORDER),
                "seeds_per_cell": min(
                    len(losses[task][optimizer])
                    for task in PAIRWISE_TASK_ORDER
                    for optimizer in (left, right)
                ),
                "task_win_probabilities": "; ".join(
                    f"{task}={u_value / pairs:.3f}"
                    for task, u_value, pairs in oriented_task_rows
                ),
            }
        )
    holm_adjust(rows)
    return sorted(rows, key=lambda row: (float(row["p_holm"]), -float(row["win_probability"])))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    fieldnames = [
        "better_optimizer",
        "worse_optimizer",
        "u_statistic",
        "max_u",
        "win_probability",
        "p_one_sided",
        "p_two_sided",
        "p_holm",
        "n_task_models",
        "seeds_per_cell",
        "task_win_probabilities",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    rows = analyze(args.raw)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.out, rows)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
